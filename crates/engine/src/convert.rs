//! Native multi-threaded `safetensors` converter for **`Yowie-2B`**.
//!
//! Converts `Qwen3.5-2B` (+ optional AWQ/GPTQ pre-quantization, `LT2` loop weights, and
//! System One `LoRA`) into a single unified `PRGRN\0\0\x02` file (`yowie-2b.bin`):
//! `INT4_G64` LM backbone + `INT3_G64` (`2+1` bit-plane) 24L `ViT` compressed with Zstd level 22.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::Error;
use crate::artifact::{RegionInput, TensorDescriptor, TensorDtype, write_yowie_artifact};
use crate::model::{LAYERS, WIDTH};
use crate::quant::{quantize_matrix_int3_g64, quantize_matrix_int4_g64};
use crate::tokenizer::Tokenizer;

/// Always use Zstd level 22 for maximum compression of the single-file `Yowie-2B` artifact.
pub const DEFAULT_ZSTD_LEVEL: i32 = 22;

/// Options for building a unified single-file `Yowie-2B` artifact.
#[derive(Clone, Debug)]
pub struct ConvertOptions {
    pub src_dir: PathBuf,
    pub out_path: PathBuf,
    pub prequant_path: Option<PathBuf>,
    pub lt2_path: Option<PathBuf>,
    pub aux_path: Option<PathBuf>,
    pub s1_lora_dir: Option<PathBuf>,
}

/// Summary JSON returned by [`convert_yowie_2b`].
#[derive(Clone, Debug, Serialize)]
pub struct ConvertSummary {
    pub out_path: String,
    pub zstd_level: i32,
    pub file_bytes: usize,
    pub file_mib: f64,
    pub lm_raw_mib: f64,
    pub aux_raw_mib: f64,
    pub vision_raw_mib: f64,
    pub tokenizer_bytes: usize,
    pub has_lt2: bool,
    pub has_s1_lora: bool,
    pub has_vision: bool,
    pub elapsed_s: f64,
}

// ============================================================================
// Minimal zero-copy Safetensors reader (F32 / BF16 / F16)
// ============================================================================

#[derive(Deserialize)]
struct StEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

impl StEntry {
    fn dtype_bytes(&self) -> Option<usize> {
        Some(match self.dtype.as_str() {
            "F64" | "I64" | "U64" => 8,
            "F32" | "I32" | "U32" => 4,
            "F16" | "BF16" | "I16" | "U16" => 2,
            "I8" | "U8" | "BOOL" => 1,
            _ => return None,
        })
    }
}

struct SafetensorsFile {
    mmap: Mmap,
    data_start: usize,
    entries: HashMap<String, StEntry>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> crate::Result<Self> {
        let file = File::open(path)?;
        #[expect(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 8 {
            return Err(Error::InvalidFormat(format!(
                "safetensors file too short: {}",
                path.display()
            )));
        }
        let header_len = u64::from_le_bytes([
            mmap[0], mmap[1], mmap[2], mmap[3], mmap[4], mmap[5], mmap[6], mmap[7],
        ]);
        let header_len = usize::try_from(header_len).map_err(|_| {
            Error::InvalidFormat(format!(
                "safetensors header length does not fit in usize in {}",
                path.display()
            ))
        })?;
        let data_start = 8_usize.checked_add(header_len).ok_or_else(|| {
            Error::InvalidFormat(format!(
                "safetensors header length overflow in {}",
                path.display()
            ))
        })?;
        if data_start > mmap.len() {
            return Err(Error::InvalidFormat(format!(
                "invalid safetensors header length in {}",
                path.display()
            )));
        }
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start])?;
        let mut entries = HashMap::with_capacity(raw_map.len());
        for (k, v) in raw_map {
            if k == "__metadata__" {
                continue;
            }
            let entry = serde_json::from_value::<StEntry>(v).map_err(|e| {
                Error::InvalidFormat(format!("invalid safetensors header entry {k}: {e}"))
            })?;
            if entry.shape.contains(&0) {
                return Err(Error::InvalidFormat(format!(
                    "safetensors tensor {k} has a zero-sized dimension"
                )));
            }
            let elems = entry
                .shape
                .iter()
                .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    Error::InvalidFormat(format!("safetensors tensor {k} shape product overflows"))
                })?;
            if let Some(elem_size) = entry.dtype_bytes()
                && elems
                    .checked_mul(elem_size)
                    .is_none_or(|bytes| bytes > isize::MAX as usize)
            {
                return Err(Error::InvalidFormat(format!(
                    "safetensors tensor {k} exceeds the addressable size limit"
                )));
            }
            entries.insert(k, entry);
        }
        Ok(Self {
            mmap,
            data_start,
            entries,
        })
    }

    fn read_bytes(&self, name: &str) -> crate::Result<(&[u8], Vec<usize>)> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::InvalidFormat(format!("missing tensor {name}")))?;
        let start = self
            .data_start
            .checked_add(e.data_offsets[0])
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} offset overflows")))?;
        let end = self
            .data_start
            .checked_add(e.data_offsets[1])
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} end overflows")))?;
        if end > self.mmap.len() || start > end {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} out of bounds in safetensors"
            )));
        }
        let elem_size = e.dtype_bytes().ok_or_else(|| {
            Error::InvalidFormat(format!(
                "unsupported safetensors dtype {} for {name}",
                e.dtype
            ))
        })?;
        let elems = checked_shape_elements(&e.shape, name)?;
        let expected = elems
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} byte length overflows")))?;
        if end - start != expected {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} byte length {} != shape product {} * dtype bytes",
                end - start,
                e.shape.iter().product::<usize>()
            )));
        }
        Ok((&self.mmap[start..end], e.shape.clone()))
    }

    fn read_f32(&self, name: &str) -> crate::Result<(Vec<f32>, Vec<usize>)> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| Error::InvalidFormat(format!("missing tensor {name}")))?;
        let start = self
            .data_start
            .checked_add(e.data_offsets[0])
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} offset overflows")))?;
        let end = self
            .data_start
            .checked_add(e.data_offsets[1])
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} end overflows")))?;
        if end > self.mmap.len() || start > end {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} out of bounds in safetensors"
            )));
        }
        let bytes = &self.mmap[start..end];
        let elem_size = match e.dtype.as_str() {
            "F32" => 4,
            "BF16" | "F16" => 2,
            other => {
                return Err(Error::InvalidFormat(format!(
                    "unsupported safetensors dtype {other} for {name}"
                )));
            }
        };
        if !bytes.len().is_multiple_of(elem_size) {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} byte length {} not a multiple of {elem_size}",
                bytes.len()
            )));
        }
        let expected = checked_shape_elements(&e.shape, name)?;
        if bytes.len() / elem_size != expected {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} element count {} != shape product {expected}",
                bytes.len() / elem_size
            )));
        }
        let vals = match e.dtype.as_str() {
            "F32" => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect(),
            "BF16" => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
                .collect(),
            _ => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| half::f16::from_le_bytes(c).to_f32())
                .collect(),
        };
        Ok((vals, e.shape.clone()))
    }
}

struct ShardedModel {
    shards: Vec<SafetensorsFile>,
    weight_map: HashMap<String, usize>,
}

/// Checked product of a safetensors tensor's shape, rejecting zero-sized dimensions and
/// element counts above `isize::MAX` (a `Vec`/slice can never hold more).
fn checked_shape_elements(shape: &[usize], name: &str) -> crate::Result<usize> {
    shape.iter().try_fold(1_usize, |acc, &d| {
        if d == 0 {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} has a zero-sized dimension"
            )));
        }
        acc.checked_mul(d)
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} shape product overflows")))
    })
}

/// Split a safetensors shape into `[rows, cols]`, flattening trailing dims.
fn matrix_shape(shape: &[usize], name: &str) -> crate::Result<[usize; 2]> {
    let mut dims = shape.iter();
    let rows = *dims
        .next()
        .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} has an empty shape")))?;
    if rows == 0 || dims.clone().any(|&d| d == 0) {
        return Err(Error::InvalidFormat(format!(
            "tensor {name} has a zero-sized dimension"
        )));
    }
    let cols = dims.try_fold(1_usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} shape product overflows")))
    })?;
    Ok([rows, cols])
}

/// Resolve a shard file name from `model.safetensors.index.json` against the model directory,
/// rejecting absolute paths, parent-directory components and anything else that could escape
/// the directory (including symlinked files whose canonical path lands outside it).
fn resolve_shard_path(dir: &Path, shard_file: &str) -> crate::Result<PathBuf> {
    let rel = Path::new(shard_file);
    let safe = rel
        .components()
        .all(|c| matches!(c, std::path::Component::Normal(_)));
    if !safe || rel.as_os_str().is_empty() {
        return Err(Error::InvalidFormat(format!(
            "unsafe shard path {shard_file:?} in safetensors index"
        )));
    }
    let dir_canon = dir.canonicalize().map_err(|e| {
        Error::InvalidFormat(format!(
            "cannot resolve model directory {}: {e}",
            dir.display()
        ))
    })?;
    let candidate = dir_canon.join(rel);
    let resolved = candidate
        .canonicalize()
        .map_err(|e| Error::InvalidFormat(format!("cannot resolve shard {shard_file:?}: {e}")))?;
    if !resolved.starts_with(&dir_canon) {
        return Err(Error::InvalidFormat(format!(
            "shard {shard_file:?} escapes the model directory"
        )));
    }
    Ok(resolved)
}

impl ShardedModel {
    fn open(dir: &Path) -> crate::Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        if index_path.is_file() {
            let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;
            let wm = idx
                .get("weight_map")
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| Error::InvalidFormat("missing weight_map in index.json".into()))?;
            let mut file_to_idx: HashMap<String, usize> = HashMap::new();
            let mut shards = Vec::new();
            let mut weight_map = HashMap::with_capacity(wm.len());
            for (tensor_name, shard_val) in wm {
                let shard_file = shard_val
                    .as_str()
                    .ok_or_else(|| Error::InvalidFormat("non-string shard name".into()))?;
                let shard_idx = if let Some(&existing) = file_to_idx.get(shard_file) {
                    existing
                } else {
                    let shard_path = resolve_shard_path(dir, shard_file)?;
                    let s = SafetensorsFile::open(&shard_path)?;
                    let id = shards.len();
                    shards.push(s);
                    file_to_idx.insert(shard_file.to_owned(), id);
                    id
                };
                weight_map.insert(tensor_name.clone(), shard_idx);
            }
            Ok(Self { shards, weight_map })
        } else {
            let single = SafetensorsFile::open(&dir.join("model.safetensors"))?;
            let weight_map = single.entries.keys().map(|k| (k.clone(), 0)).collect();
            Ok(Self {
                shards: vec![single],
                weight_map,
            })
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    fn read_f32(&self, name: &str) -> crate::Result<(Vec<f32>, Vec<usize>)> {
        let &idx = self
            .weight_map
            .get(name)
            .ok_or_else(|| Error::InvalidFormat(format!("missing tensor {name}")))?;
        self.shards[idx].read_f32(name)
    }
}

// ============================================================================
// PEFT LoRA loader (for packing swappable System One LoRA into Region "aux")
// ============================================================================

struct PeftLora {
    rank: u32,
    alpha: f32,
    file: SafetensorsFile,
}

impl PeftLora {
    fn open(dir: &Path) -> crate::Result<Self> {
        let cfg_bytes = std::fs::read(dir.join("adapter_config.json"))?;
        let cfg: serde_json::Value = serde_json::from_slice(&cfg_bytes)?;
        let rank = cfg
            .get("r")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(16) as u32;
        let alpha = cfg
            .get("lora_alpha")
            .and_then(serde_json::Value::as_f64)
            .map_or((rank * 2) as f32, |v| v as f32);
        let file = SafetensorsFile::open(&dir.join("adapter_model.safetensors"))?;
        Ok(Self { rank, alpha, file })
    }

    /// Find `(A, B)` matching a base weight name such as
    /// `model.language_model.layers.0.mlp.gate_proj.weight`.
    fn find_ab(&self, base_weight_name: &str) -> Option<(String, String)> {
        let stem = base_weight_name
            .strip_suffix(".weight")
            .unwrap_or(base_weight_name);
        let suffix_after_lm = stem.strip_prefix("model.language_model.").unwrap_or(stem);
        let candidates = [
            format!("base_model.model.{stem}"),
            format!("base_model.model.{suffix_after_lm}"),
            format!("base_model.model.model.{suffix_after_lm}"),
            stem.to_owned(),
            suffix_after_lm.to_owned(),
        ];
        for pref in candidates {
            let a = format!("{pref}.lora_A.weight");
            let b = format!("{pref}.lora_B.weight");
            if self.file.entries.contains_key(&a) && self.file.entries.contains_key(&b) {
                return Some((a, b));
            }
        }
        None
    }
}

// ============================================================================
// Region payload builder (64-byte aligned tensors)
// ============================================================================

struct RegionBuilder {
    tensors: BTreeMap<String, TensorDescriptor>,
    payload: Vec<u8>,
}

impl RegionBuilder {
    const fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
            payload: Vec::new(),
        }
    }

    fn align64(&mut self) {
        let rem = self.payload.len() % 64;
        if rem != 0 {
            self.payload.resize(self.payload.len() + (64 - rem), 0);
        }
    }

    fn push_raw(
        &mut self,
        name: String,
        dtype: TensorDtype,
        shape: [usize; 2],
        primary: &[u8],
        aux: Option<&[u8]>,
        rotated: bool,
    ) {
        self.align64();
        let offset = self.payload.len();
        self.payload.extend_from_slice(primary);
        let (aux_offset, aux_length) = if let Some(a) = aux {
            self.align64();
            let ao = self.payload.len();
            self.payload.extend_from_slice(a);
            (ao, a.len())
        } else {
            (0, 0)
        };
        self.tensors.insert(
            name,
            TensorDescriptor {
                dtype,
                shape,
                offset,
                length: primary.len(),
                aux_offset,
                aux_length,
                rotated,
                delta_from: None,
            },
        );
    }

    fn push_f32(&mut self, name: String, shape: [usize; 2], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(name, TensorDtype::F32, shape, &bytes, None, false);
    }

    fn push_bf16(&mut self, name: String, shape: [usize; 2], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            let bf = half::bf16::from_f32(v).to_bits();
            bytes.extend_from_slice(&bf.to_le_bytes());
        }
        self.push_raw(name, TensorDtype::Bf16, shape, &bytes, None, false);
    }

    fn finish(self, name: &str) -> RegionInput {
        RegionInput {
            name: name.to_owned(),
            tensors: self.tensors,
            payload: self.payload,
        }
    }
}

enum MatrixJob {
    Int4(String),
    Int3(String),
    Bf16(String),
}

struct EncodedTensor {
    name: String,
    dtype: TensorDtype,
    shape: [usize; 2],
    primary: Vec<u8>,
    aux: Option<Vec<u8>>,
    rotated: bool,
}

fn run_matrix_jobs(
    model: &ShardedModel,
    prequant: Option<&SafetensorsFile>,
    jobs: &[MatrixJob],
) -> crate::Result<Vec<EncodedTensor>> {
    let threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZero::get)
        .min(jobs.len().max(1));
    let next_idx = Mutex::new(0_usize);
    let results: Mutex<Vec<Option<EncodedTensor>>> =
        Mutex::new((0..jobs.len()).map(|_| None).collect());
    let first_err: Mutex<Option<Error>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..threads {
            let next_ref = &next_idx;
            let res_ref = &results;
            let err_ref = &first_err;
            s.spawn(move || loop {
                if err_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_some()
                {
                    return;
                }
                let idx = {
                    let mut guard = next_ref
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if *guard >= jobs.len() {
                        return;
                    }
                    let i = *guard;
                    *guard += 1;
                    i
                };
                let outcome = (|| -> crate::Result<EncodedTensor> {
                    match &jobs[idx] {
                        MatrixJob::Int4(name) => {
                            let codes_k = format!("{name}.codes");
                            let groups_k = format!("{name}.groups");
                            if let Some(pq) = prequant
                                && pq.entries.contains_key(&codes_k)
                                && pq.entries.contains_key(&groups_k)
                            {
                                let (codes, c_shape) = pq.read_bytes(&codes_k)?;
                                let (groups, _) = pq.read_bytes(&groups_k)?;
                                let [rows, c_cols] = matrix_shape(&c_shape, &codes_k)?;
                                let cols = c_cols.checked_mul(2).ok_or_else(|| {
                                    Error::InvalidFormat(format!(
                                        "prequant tensor {codes_k} shape product overflows"
                                    ))
                                })?;
                                if cols % 64 != 0 {
                                    return Err(Error::InvalidFormat(format!(
                                        "prequant tensor {codes_k} has {cols} columns, not a multiple of 64"
                                    )));
                                }
                                let expected_aux = rows
                                    .checked_mul(cols / 64)
                                    .and_then(|groups| groups.checked_mul(4))
                                    .ok_or_else(|| {
                                        Error::InvalidFormat(format!(
                                            "prequant tensor {groups_k} size overflows"
                                        ))
                                    })?;
                                if groups.len() != expected_aux {
                                    return Err(Error::InvalidFormat(format!(
                                        "prequant tensor {groups_k} holds {} bytes, expected {expected_aux} for shape [{rows}, {cols}]",
                                        groups.len()
                                    )));
                                }
                                return Ok(EncodedTensor {
                                    name: name.clone(),
                                    dtype: TensorDtype::Int4G64,
                                    shape: [rows, cols],
                                    primary: codes.to_vec(),
                                    aux: Some(groups.to_vec()),
                                    rotated: false,
                                });
                            }
                            let (w, shape) = model.read_f32(name)?;
                            let [rows, cols] = matrix_shape(&shape, name)?;
                            let (codes, groups) = quantize_matrix_int4_g64(&w, rows, cols);
                            Ok(EncodedTensor {
                                name: name.clone(),
                                dtype: TensorDtype::Int4G64,
                                shape: [rows, cols],
                                primary: codes,
                                aux: Some(groups),
                                rotated: false,
                            })
                        }
                        MatrixJob::Int3(name) => {
                            let (w, shape) = model.read_f32(name)?;
                            let [rows, cols] = matrix_shape(&shape, name)?;
                            let (codes, groups) = quantize_matrix_int3_g64(&w, rows, cols, None);
                            Ok(EncodedTensor {
                                name: name.clone(),
                                dtype: TensorDtype::Int3G64,
                                shape: [rows, cols],
                                primary: codes,
                                aux: Some(groups),
                                rotated: false,
                            })
                        }
                        MatrixJob::Bf16(name) => {
                            if let Some(pq) = prequant
                                && pq.entries.contains_key(name)
                            {
                                let (raw, shape) = pq.read_bytes(name)?;
                                let [rows, cols] = matrix_shape(&shape, name)?;
                                let expected = rows
                                    .checked_mul(cols)
                                    .and_then(|elems| elems.checked_mul(2))
                                    .ok_or_else(|| {
                                        Error::InvalidFormat(format!(
                                            "prequant tensor {name} size overflows"
                                        ))
                                    })?;
                                if raw.len() != expected {
                                    return Err(Error::InvalidFormat(format!(
                                        "prequant tensor {name} holds {} bytes, expected {expected} for shape [{rows}, {cols}]",
                                        raw.len()
                                    )));
                                }
                                return Ok(EncodedTensor {
                                    name: name.clone(),
                                    dtype: TensorDtype::Bf16,
                                    shape: [rows, cols],
                                    primary: raw.to_vec(),
                                    aux: None,
                                    rotated: false,
                                });
                            }
                            let (w, shape) = model.read_f32(name)?;
                            let [rows, cols] = matrix_shape(&shape, name)?;
                            let mut bytes = Vec::with_capacity(w.len() * 2);
                            for v in w {
                                bytes.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
                            }
                            Ok(EncodedTensor {
                                name: name.clone(),
                                dtype: TensorDtype::Bf16,
                                shape: [rows, cols],
                                primary: bytes,
                                aux: None,
                                rotated: false,
                            })
                        }
                    }
                })();
                match outcome {
                    Ok(enc) => {
                        res_ref
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)[idx] = Some(enc);
                    }
                    Err(e) => {
                        let mut eg = err_ref
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if eg.is_none() {
                            *eg = Some(e);
                        }
                        drop(eg);
                        return;
                    }
                }
            });
        }
    });

    if let Some(e) = first_err
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return Err(e);
    }
    Ok(results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .into_iter()
        .flatten()
        .collect())
}

/// Convert a `Qwen3.5-2B` HF checkpoint into a unified `PRGRN\0\0\x02` single-file `Yowie-2B` artifact.
///
/// Merges optional Kaggle backbone `LoRA` / `LT2` loop weights / System One `LoRA` and packs
/// embedded tokenizer + Regions `"lm"`, `"aux"`, and `"vision"` with Zstd compression.
pub fn convert_yowie_2b(opts: &ConvertOptions) -> crate::Result<ConvertSummary> {
    let t0 = Instant::now();
    let model = ShardedModel::open(&opts.src_dir)?;
    let prequant = opts
        .prequant_path
        .as_deref()
        .map(SafetensorsFile::open)
        .transpose()?;

    // 1. Compact binary tokenizer embedded directly inside `yowie-2b.bin`.
    let tok_json = opts.src_dir.join("tokenizer.json");
    let tokenizer_bin = Tokenizer::build_binary_from_json(&tok_json)?;

    // 2. Build Region `"lm"` (24-layer Yowie-2B hybrid backbone + optional LT2 loop weights).
    let mut lm_jobs = Vec::<MatrixJob>::new();
    let mut lm_builder = RegionBuilder::new();

    // Tied `embed_tokens.weight` (stored ONCE; `lm_head` reuses it!).
    lm_jobs.push(MatrixJob::Int4(
        "model.language_model.embed_tokens.weight".to_owned(),
    ));

    // Final norm: Yowie-2B zero-centered `(1.0 + w)`.
    {
        let (mut w, _) = model.read_f32("model.language_model.norm.weight")?;
        for v in &mut w {
            *v += 1.0;
        }
        lm_builder.push_f32("model.language_model.norm.weight".into(), [w.len(), 1], &w);
    }

    for layer in 0..LAYERS {
        let p = format!("model.language_model.layers.{layer}");
        for norm_suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
            let name = format!("{p}.{norm_suffix}");
            let w = if let Some(pq) = prequant.as_ref()
                && pq.entries.contains_key(&name)
            {
                pq.read_f32(&name)?.0
            } else {
                let (mut w, _) = model.read_f32(&name)?;
                for v in &mut w {
                    *v += 1.0;
                }
                w
            };
            lm_builder.push_f32(name, [w.len(), 1], &w);
        }

        let is_full = layer % 4 == 3;
        if is_full {
            for norm_suffix in ["self_attn.q_norm.weight", "self_attn.k_norm.weight"] {
                let name = format!("{p}.{norm_suffix}");
                let (mut w, _) = model.read_f32(&name)?;
                for v in &mut w {
                    *v += 1.0;
                }
                lm_builder.push_f32(name, [w.len(), 1], &w);
            }
            for proj in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
            ] {
                lm_jobs.push(MatrixJob::Int4(format!("{p}.{proj}")));
            }
        } else {
            // GDN small F32/BF16 parameters (`linear_attn.norm` is NOT zero-centered!).
            for small_f32 in [
                "linear_attn.conv1d.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
                "linear_attn.norm.weight",
            ] {
                let name = format!("{p}.{small_f32}");
                let (mut w, shape) = if small_f32 == "linear_attn.norm.weight"
                    && let Some(pq) = prequant.as_ref()
                    && pq.entries.contains_key(&name)
                {
                    pq.read_f32(&name)?
                } else {
                    model.read_f32(&name)?
                };
                if small_f32 == "linear_attn.A_log" {
                    // `mc_decay_impl` computes `exp(a[h] * softplus(alpha + dt))`, matching
                    // PyTorch Yowie-2B `g = -exp(A_log) * softplus(alpha + dt)`.
                    for v in &mut w {
                        *v = -v.exp();
                    }
                }
                let [rows, cols] = matrix_shape(&shape, name.as_str())?;
                lm_builder.push_f32(name, [rows, cols], &w);
            }
            for bf in [
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
            ] {
                lm_jobs.push(MatrixJob::Bf16(format!("{p}.{bf}")));
            }
            for proj in [
                "linear_attn.in_proj_qkv.weight",
                "linear_attn.in_proj_z.weight",
                "linear_attn.out_proj.weight",
            ] {
                lm_jobs.push(MatrixJob::Int4(format!("{p}.{proj}")));
            }
        }

        // MLP (`gate_proj`, `up_proj`, `down_proj`)
        for proj in [
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            lm_jobs.push(MatrixJob::Int4(format!("{p}.{proj}")));
        }
    }

    for enc in run_matrix_jobs(&model, prequant.as_ref(), &lm_jobs)? {
        lm_builder.push_raw(
            enc.name,
            enc.dtype,
            enc.shape,
            &enc.primary,
            enc.aux.as_deref(),
            enc.rotated,
        );
    }

    // Optional Yowie-2B native 1-layer Multi-Token Prediction (MTP) drafter (`mtp.*`).
    let has_mtp = if model.contains("mtp.fc.weight") {
        for norm_name in [
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.norm.weight",
        ] {
            let (mut w, _) = model.read_f32(norm_name)?;
            for v in &mut w {
                *v += 1.0;
            }
            lm_builder.push_f32(norm_name.to_owned(), [w.len(), 1], &w);
        }
        let mtp_jobs: Vec<MatrixJob> = [
            "mtp.fc.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.mlp.gate_proj.weight",
            "mtp.layers.0.mlp.up_proj.weight",
            "mtp.layers.0.mlp.down_proj.weight",
        ]
        .into_iter()
        .map(|s| MatrixJob::Int4(s.to_owned()))
        .collect();
        for enc in run_matrix_jobs(&model, None, &mtp_jobs)? {
            lm_builder.push_raw(
                enc.name,
                enc.dtype,
                enc.shape,
                &enc.primary,
                enc.aux.as_deref(),
                enc.rotated,
            );
        }
        true
    } else {
        false
    };

    // Optional LT2 adaptive middle-block looping weights (`yowie2b_lt2_loop.safetensors`).
    let has_lt2 = if let Some(lt2_path) = &opts.lt2_path {
        let lt2_st = SafetensorsFile::open(lt2_path)?;
        let read_lt2 = |key: &str| -> crate::Result<(Vec<f32>, Vec<usize>)> {
            lt2_st
                .read_f32(key)
                .or_else(|_| lt2_st.read_f32(&format!("lt2.{key}")))
        };
        let (bn, _) = read_lt2("bridge_norm")?;
        let (bd, bd_sh) = read_lt2("bridge_down.weight")?;
        let (bu, bu_sh) = read_lt2("bridge_up.weight")?;
        let (sg, sg_sh) = read_lt2("step_gate")?;
        let (hn, _) = read_lt2("halt_norm")?;
        let (hw, _) = read_lt2("halt_head.weight")?;
        let (hb, _) = read_lt2("halt_head.bias")?;

        lm_builder.push_f32("lt2.bridge_norm".into(), [bn.len(), 1], &bn);
        let bd_shape = matrix_shape(&bd_sh, "bridge_down.weight")?;
        let bu_shape = matrix_shape(&bu_sh, "bridge_up.weight")?;
        let [n_steps, step_dim] = matrix_shape(&sg_sh, "step_gate")?;
        let checked_elems = |shape: [usize; 2], key: &str| -> crate::Result<usize> {
            shape[0].checked_mul(shape[1]).ok_or_else(|| {
                Error::InvalidFormat(format!("tensor {key} shape product overflows"))
            })
        };
        if bd.len() != checked_elems(bd_shape, "bridge_down.weight")? {
            return Err(Error::InvalidFormat(format!(
                "lt2 bridge_down.weight holds {} elements, expected {}",
                bd.len(),
                checked_elems(bd_shape, "bridge_down.weight")?
            )));
        }
        if bu.len() != checked_elems(bu_shape, "bridge_up.weight")? {
            return Err(Error::InvalidFormat(format!(
                "lt2 bridge_up.weight holds {} elements, expected {}",
                bu.len(),
                checked_elems(bu_shape, "bridge_up.weight")?
            )));
        }
        if sg.len() != checked_elems([n_steps, step_dim], "step_gate")? {
            return Err(Error::InvalidFormat(format!(
                "lt2 step_gate holds {} elements, expected {}",
                sg.len(),
                checked_elems([n_steps, step_dim], "step_gate")?
            )));
        }
        lm_builder.push_bf16("lt2.bridge_down.weight".into(), bd_shape, &bd);
        lm_builder.push_bf16("lt2.bridge_up.weight".into(), bu_shape, &bu);
        for s_idx in 0..n_steps {
            lm_builder.push_f32(
                format!("lt2.step_gate.{s_idx}"),
                [step_dim, 1],
                &sg[s_idx * step_dim..(s_idx + 1) * step_dim],
            );
        }
        lm_builder.push_f32("lt2.halt_norm".into(), [hn.len(), 1], &hn);
        lm_builder.push_f32("lt2.halt_head.weight".into(), [hw.len(), 1], &hw);
        lm_builder.push_f32("lt2.halt_head.bias".into(), [hb.len(), 1], &hb);
        true
    } else {
        false
    };

    let lm_raw_bytes = lm_builder.payload.len();
    let mut regions = vec![lm_builder.finish("lm")];

    // 3. Build Region `"aux"` (`DecisionHead`, `EmbeddingHead`, optional swappable System One LoRA).
    let aux_file_path = opts
        .aux_path
        .clone()
        .unwrap_or_else(|| opts.src_dir.join("unimodel_aux.safetensors"));
    let aux_st = if aux_file_path.is_file() {
        Some(SafetensorsFile::open(&aux_file_path)?)
    } else {
        None
    };

    let mut aux_builder = RegionBuilder::new();
    let mut s1_meta = serde_json::json!({ "rank": 0, "alpha": 0.0 });
    let mut has_s1_lora = false;

    if let Some(st) = &aux_st {
        for key in [
            "unimodel.slot_pooler.decision_slot",
            "unimodel.decision_head.output.weight",
            "unimodel.slot_pooler.embedding_slot",
            "unimodel.embedding_head.weight",
        ] {
            if st.entries.contains_key(key) {
                let (vals, shape) = st.read_f32(key)?;
                let [rows, cols] = matrix_shape(&shape, key)?;
                aux_builder.push_bf16(key.to_owned(), [rows, cols], &vals);
            }
        }
    }

    if let Some(s1_dir) = &opts.s1_lora_dir {
        let s1 = PeftLora::open(s1_dir)?;
        s1_meta = serde_json::json!({
            "name": "yowie-2b-systemone",
            "rank": s1.rank,
            "alpha": s1.alpha,
        });
        let targets = [
            ("self_attn.q_proj.weight", "q_proj"),
            ("self_attn.k_proj.weight", "k_proj"),
            ("self_attn.v_proj.weight", "v_proj"),
            ("self_attn.o_proj.weight", "o_proj"),
            ("linear_attn.in_proj_qkv.weight", "in_proj_qkv"),
            ("linear_attn.in_proj_z.weight", "in_proj_z"),
            ("linear_attn.out_proj.weight", "out_proj"),
            ("mlp.gate_proj.weight", "gate_proj"),
            ("mlp.up_proj.weight", "up_proj"),
            ("mlp.down_proj.weight", "down_proj"),
        ];
        // When AWQ+GPTQ prequant is active, fold the exact AWQ input/output scales into System One
        // LoRA (`A *= s_in`, `B_up /= s_down`, `A_down *= s_down`) so `B @ A @ (x / s) == B @ A @ x`.
        let dequant_pq_int4 = |pq: &SafetensorsFile,
                               base_name: &str|
         -> crate::Result<Option<Vec<f32>>> {
            let ck = format!("{base_name}.codes");
            let gk = format!("{base_name}.groups");
            if !pq.entries.contains_key(&ck) || !pq.entries.contains_key(&gk) {
                return Ok(None);
            }
            let (codes, c_sh) = pq.read_bytes(&ck)?;
            let (groups, _) = pq.read_bytes(&gk)?;
            let [rows, c_cols] = matrix_shape(&c_sh, &ck)?;
            let cols = c_cols.checked_mul(2).ok_or_else(|| {
                Error::InvalidFormat(format!("prequant tensor {ck} shape product overflows"))
            })?;
            if cols % 64 != 0 {
                return Err(Error::InvalidFormat(format!(
                    "prequant tensor {ck} has {cols} columns, not a multiple of 64"
                )));
            }
            let ng = cols / 64;
            let expected_groups = rows
                .checked_mul(ng)
                .and_then(|groups| groups.checked_mul(4))
                .ok_or_else(|| {
                    Error::InvalidFormat(format!("prequant tensor {gk} size overflows"))
                })?;
            if groups.len() != expected_groups {
                return Err(Error::InvalidFormat(format!(
                    "prequant tensor {gk} holds {} bytes, expected {expected_groups} for shape [{rows}, {cols}]",
                    groups.len()
                )));
            }
            let elems = rows.checked_mul(cols).ok_or_else(|| {
                Error::InvalidFormat(format!("prequant tensor {ck} shape product overflows"))
            })?;
            let mut out = vec![0.0_f32; elems];
            for r in 0..rows {
                for g in 0..ng {
                    let g_off = (r * ng + g) * 4;
                    let sc = half::f16::from_le_bytes([groups[g_off], groups[g_off + 1]]).to_f32();
                    let bs =
                        half::f16::from_le_bytes([groups[g_off + 2], groups[g_off + 3]]).to_f32();
                    let c_base = r * (cols / 2) + g * 32;
                    let o_base = r * cols + g * 64;
                    for b in 0..32 {
                        let byte = codes[c_base + b];
                        out[o_base + b * 2] = f32::from(byte & 0x0F).mul_add(sc, bs);
                        out[o_base + b * 2 + 1] = f32::from(byte >> 4).mul_add(sc, bs);
                    }
                }
            }
            Ok(Some(out))
        };
        for layer in 0..LAYERS {
            let lp = format!("model.language_model.layers.{layer}");
            let (s_in, s_mlp, s_gdn, s_down) = if let Some(pq) = prequant.as_ref() {
                let norm_scale = |suffix: &str,
                                  zero_centered: bool|
                 -> crate::Result<Option<Vec<f32>>> {
                    let k = format!("{lp}.{suffix}");
                    if !pq.entries.contains_key(&k) {
                        return Ok(None);
                    }
                    let (mut orig, _) = model.read_f32(&k)?;
                    if zero_centered {
                        for v in &mut orig {
                            *v += 1.0;
                        }
                    }
                    let (awq, _) = pq.read_f32(&k)?;
                    if orig.len() != awq.len() {
                        return Err(Error::InvalidFormat(format!(
                            "prequant tensor {k} holds {} elements, expected {} to match the model tensor",
                            awq.len(),
                            orig.len()
                        )));
                    }
                    Ok(Some(
                        orig.iter()
                            .zip(&awq)
                            .map(|(&o, &a)| if a.abs() > 1e-6 { o / a } else { 1.0 })
                            .collect(),
                    ))
                };
                let s_in = norm_scale("input_layernorm.weight", true)?;
                let s_mlp = norm_scale("post_attention_layernorm.weight", true)?;
                let s_gdn = norm_scale("linear_attn.norm.weight", false)?;
                let up_name = format!("{lp}.mlp.up_proj.weight");
                let s_down = if let (Some(sm), Some(up_pq)) =
                    (s_mlp.as_deref(), dequant_pq_int4(pq, &up_name)?)
                {
                    let (up_orig, up_sh) = model.read_f32(&up_name)?;
                    let [ffn, cols] = matrix_shape(&up_sh, &up_name)?;
                    let expected_elems = ffn.checked_mul(cols).ok_or_else(|| {
                        Error::InvalidFormat(format!("tensor {up_name} shape product overflows"))
                    })?;
                    if up_orig.len() != expected_elems || up_pq.len() != expected_elems {
                        return Err(Error::InvalidFormat(format!(
                            "tensor {up_name} holds {} elements (prequant {}), expected {expected_elems} for shape [{ffn}, {cols}]",
                            up_orig.len(),
                            up_pq.len()
                        )));
                    }
                    if sm.len() < cols {
                        return Err(Error::InvalidFormat(format!(
                            "tensor {up_name} scale holds {} elements, expected at least {cols}",
                            sm.len()
                        )));
                    }
                    let mut sd = vec![1.0_f32; ffn];
                    for r in 0..ffn {
                        let mut num = 0.0_f64;
                        let mut den = 0.0_f64;
                        let base = r * cols;
                        for c in 0..cols {
                            let target = f64::from(up_orig[base + c] * sm[c]);
                            let got = f64::from(up_pq[base + c]);
                            num = target.mul_add(target, num);
                            den = got.mul_add(target, den);
                        }
                        if den.abs() > 1e-8 {
                            sd[r] = (num / den).clamp(0.05, 20.0) as f32;
                        }
                    }
                    Some(sd)
                } else {
                    None
                };
                (s_in, s_mlp, s_gdn, s_down)
            } else {
                (None, None, None, None)
            };

            for (hf_suffix, target_name) in targets {
                let full_base = format!("{lp}.{hf_suffix}");
                if let Some((a_key, b_key)) = s1.find_ab(&full_base) {
                    let (mut a_vals, a_sh) = s1.file.read_f32(&a_key)?;
                    let (b_vals, b_sh) = s1.file.read_f32(&b_key)?;
                    let [r, in_dim] = matrix_shape(&a_sh, &a_key)?;
                    let [out_dim, b_rank] = matrix_shape(&b_sh, &b_key)?;
                    if b_rank != r {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {b_key} shape [{out_dim}, {b_rank}] rank does not match {a_key} rank {r}"
                        )));
                    }
                    let a_elems = r.checked_mul(in_dim).ok_or_else(|| {
                        Error::InvalidFormat(format!("LoRA {a_key} shape product overflows"))
                    })?;
                    let b_elems = out_dim.checked_mul(r).ok_or_else(|| {
                        Error::InvalidFormat(format!("LoRA {b_key} shape product overflows"))
                    })?;
                    if a_vals.len() != a_elems {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {a_key} holds {} elements, expected {a_elems} for shape [{r}, {in_dim}]",
                            a_vals.len()
                        )));
                    }
                    if b_vals.len() != b_elems {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {b_key} holds {} elements, expected {b_elems} for shape [{out_dim}, {r}]",
                            b_vals.len()
                        )));
                    }
                    // Fold exact AWQ input scale into `A` columns (`x_awq = x / s`, so `A_awq = A * s`).
                    let in_scale: Option<&[f32]> = match target_name {
                        "q_proj" | "k_proj" | "v_proj" | "in_proj_qkv" | "in_proj_z" => {
                            s_in.as_deref()
                        }
                        "gate_proj" | "up_proj" => s_mlp.as_deref(),
                        "down_proj" => s_down.as_deref(),
                        "out_proj" => s_gdn.as_deref(),
                        _ => None,
                    };
                    if let Some(sc) = in_scale {
                        let slen = sc.len();
                        if slen == 0 {
                            return Err(Error::InvalidFormat(format!(
                                "LoRA {a_key} input scale for {target_name} is empty"
                            )));
                        }
                        for k in 0..r {
                            for c in 0..in_dim {
                                a_vals[k * in_dim + c] *= sc[c % slen];
                            }
                        }
                    }
                    // Transpose B from `[out_dim, r]` to `B_T: [r, out_dim]` for `lora_up_add_bf16`,
                    // folding `1 / s_down` into `up_proj`'s output rows when AWQ smoothed `up/down`.
                    let out_div = if target_name == "up_proj" {
                        s_down.as_deref()
                    } else {
                        None
                    };
                    if let Some(sd) = out_div
                        && sd.len() < out_dim
                    {
                        return Err(Error::InvalidFormat(format!(
                            "LoRA {b_key} output scale holds {} elements, expected at least {out_dim}",
                            sd.len()
                        )));
                    }
                    let mut b_t = vec![0.0_f32; b_elems];
                    for o in 0..out_dim {
                        let div = out_div.map_or(1.0, |sd| sd[o]);
                        for k in 0..r {
                            b_t[k * out_dim + o] = b_vals[o * r + k] / div;
                        }
                    }
                    aux_builder.push_bf16(
                        format!("layers.{layer}.{target_name}.lora_a"),
                        [r, in_dim],
                        &a_vals,
                    );
                    aux_builder.push_bf16(
                        format!("layers.{layer}.{target_name}.lora_b_t"),
                        [r, out_dim],
                        &b_t,
                    );
                    has_s1_lora = true;
                }
            }
        }
    }

    let aux_raw_bytes = aux_builder.payload.len();
    if !aux_builder.tensors.is_empty() {
        regions.push(aux_builder.finish("aux"));
    }

    // 4. Build Region `"vision"` (Yowie-2B 24L ViT + 2×2 Merger + MGVB, dropping training-only reconstruction_*).
    let mut vision_raw_bytes = 0_usize;
    let has_vision = if model.contains("model.visual.patch_embed.proj.weight") {
        let mut vis_builder = RegionBuilder::new();
        let mut vis_jobs = Vec::<MatrixJob>::new();

        // Patch embedding (`[1024, 1536]`) + bias (`F32`) + 48×48 `pos_embed` (`BF16`)
        vis_jobs.push(MatrixJob::Int4(
            "model.visual.patch_embed.proj.weight".into(),
        ));
        {
            let (b, _) = model.read_f32("model.visual.patch_embed.proj.bias")?;
            vis_builder.push_f32(
                "model.visual.patch_embed.proj.bias".into(),
                [b.len(), 1],
                &b,
            );
            let (pe, pe_sh) = model.read_f32("model.visual.pos_embed.weight")?;
            let pe_shape = matrix_shape(&pe_sh, "model.visual.pos_embed.weight")?;
            vis_builder.push_bf16("model.visual.pos_embed.weight".into(), pe_shape, &pe);
        }

        // 24 Yowie-2B ViT blocks: INT4_G64 for fused `attn.qkv`, INT3_G64 (`3.50 bpw`) for proj/MLP.
        for layer in 0..24 {
            let p = format!("model.visual.blocks.{layer}");
            for f32_name in [
                "norm1.weight",
                "norm1.bias",
                "norm2.weight",
                "norm2.bias",
                "attn.qkv.bias",
                "attn.proj.bias",
                "mlp.linear_fc1.bias",
                "mlp.linear_fc2.bias",
            ] {
                let name = format!("{p}.{f32_name}");
                let (vals, _) = model.read_f32(&name)?;
                vis_builder.push_f32(name, [vals.len(), 1], &vals);
            }
            for mat_name in [
                "attn.qkv.weight",
                "attn.proj.weight",
                "mlp.linear_fc1.weight",
                "mlp.linear_fc2.weight",
            ] {
                let name = format!("{p}.{mat_name}");
                if mat_name == "attn.qkv.weight" {
                    vis_jobs.push(MatrixJob::Int4(name));
                } else {
                    vis_jobs.push(MatrixJob::Int3(name));
                }
            }
        }

        // 2×2 Spatial Merger
        for f32_name in [
            "model.visual.merger.norm.weight",
            "model.visual.merger.norm.bias",
            "model.visual.merger.linear_fc1.bias",
            "model.visual.merger.linear_fc2.bias",
        ] {
            let (vals, _) = model.read_f32(f32_name)?;
            vis_builder.push_f32(f32_name.to_owned(), [vals.len(), 1], &vals);
        }
        for mat_name in [
            "model.visual.merger.linear_fc1.weight",
            "model.visual.merger.linear_fc2.weight",
        ] {
            vis_jobs.push(MatrixJob::Int4(mat_name.to_owned()));
        }

        for enc in run_matrix_jobs(&model, None, &vis_jobs)? {
            vis_builder.push_raw(
                enc.name,
                enc.dtype,
                enc.shape,
                &enc.primary,
                enc.aux.as_deref(),
                enc.rotated,
            );
        }

        vision_raw_bytes = vis_builder.payload.len();
        regions.push(vis_builder.finish("vision"));
        true
    } else {
        false
    };

    if let Some(parent) = opts.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let config = serde_json::json!({
        "architecture": "yowie-2b",
        "license": "Apache-2.0",
        "quant": "int4-vit3",
        "hidden_size": WIDTH,
        "num_hidden_layers": LAYERS,
        "max_context_tokens": crate::model::MAX_CONTEXT_TOKENS,
        "has_mtp": has_mtp,
        "has_lt2": has_lt2,
        "has_vision": has_vision,
        "system_one_lora": s1_meta,
    });

    let file_bytes = write_yowie_artifact(
        &opts.out_path,
        config,
        &tokenizer_bin,
        regions,
        DEFAULT_ZSTD_LEVEL,
    )?;

    Ok(ConvertSummary {
        out_path: opts.out_path.display().to_string(),
        zstd_level: DEFAULT_ZSTD_LEVEL,
        file_bytes,
        file_mib: (file_bytes as f64) / (1024.0 * 1024.0),
        lm_raw_mib: (lm_raw_bytes as f64) / (1024.0 * 1024.0),
        aux_raw_mib: (aux_raw_bytes as f64) / (1024.0 * 1024.0),
        vision_raw_mib: (vision_raw_bytes as f64) / (1024.0 * 1024.0),
        tokenizer_bytes: tokenizer_bin.len(),
        has_lt2,
        has_s1_lora,
        has_vision,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

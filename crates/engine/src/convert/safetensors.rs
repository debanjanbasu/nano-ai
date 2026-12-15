use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::Deserialize;

use crate::Error;

// ============================================================================
// Minimal zero-copy Safetensors reader (F32 / BF16 / F16)
// ============================================================================

#[derive(Deserialize)]
pub(super) struct StEntry {
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) data_offsets: [usize; 2],
}

impl StEntry {
    pub(super) fn dtype_bytes(&self) -> Option<usize> {
        Some(match self.dtype.as_str() {
            "F64" | "I64" | "U64" => 8,
            "F32" | "I32" | "U32" => 4,
            "F16" | "BF16" | "I16" | "U16" => 2,
            "I8" | "U8" | "BOOL" => 1,
            _ => return None,
        })
    }
}

pub(super) struct SafetensorsFile {
    mmap: Mmap,
    data_start: usize,
    pub(super) entries: HashMap<String, StEntry>,
}

impl SafetensorsFile {
    pub(super) fn open(path: &Path) -> crate::Result<Self> {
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

    pub(super) fn read_bytes(&self, name: &str) -> crate::Result<(&[u8], Vec<usize>)> {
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

    pub(super) fn read_f32(&self, name: &str) -> crate::Result<(Vec<f32>, Vec<usize>)> {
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

pub(super) struct ShardedModel {
    shards: Vec<SafetensorsFile>,
    weight_map: HashMap<String, usize>,
}

/// Checked product of a safetensors tensor's shape, rejecting zero-sized dimensions and
/// element counts above `isize::MAX` (a `Vec`/slice can never hold more).
pub(super) fn checked_shape_elements(shape: &[usize], name: &str) -> crate::Result<usize> {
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
pub(super) fn matrix_shape(shape: &[usize], name: &str) -> crate::Result<[usize; 2]> {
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
    pub(super) fn open(dir: &Path) -> crate::Result<Self> {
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

    pub(super) fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    pub(super) fn read_f32(&self, name: &str) -> crate::Result<(Vec<f32>, Vec<usize>)> {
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

pub(super) struct PeftLora {
    pub(super) rank: u32,
    pub(super) alpha: f32,
    pub(super) file: SafetensorsFile,
}

impl PeftLora {
    pub(super) fn open(dir: &Path) -> crate::Result<Self> {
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
    pub(super) fn find_ab(&self, base_weight_name: &str) -> Option<(String, String)> {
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

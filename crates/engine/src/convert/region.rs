use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::Error;
use crate::artifact::{RegionInput, TensorDescriptor, TensorDtype};
use crate::quant::{quantize_matrix_int3_g64, quantize_matrix_int4_g64};

use super::safetensors::{SafetensorsFile, ShardedModel, matrix_shape};

// ============================================================================
// Region payload builder (64-byte aligned tensors)
// ============================================================================

pub(super) struct RegionBuilder {
    pub(super) tensors: BTreeMap<String, TensorDescriptor>,
    pub(super) payload: Vec<u8>,
}

impl RegionBuilder {
    pub(super) const fn new() -> Self {
        Self {
            tensors: BTreeMap::new(),
            payload: Vec::new(),
        }
    }

    pub(super) fn align64(&mut self) {
        let rem = self.payload.len() % 64;
        if rem != 0 {
            self.payload.resize(self.payload.len() + (64 - rem), 0);
        }
    }

    pub(super) fn push_raw(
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

    pub(super) fn push_f32(&mut self, name: String, shape: [usize; 2], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(name, TensorDtype::F32, shape, &bytes, None, false);
    }

    pub(super) fn push_bf16(&mut self, name: String, shape: [usize; 2], values: &[f32]) {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values {
            let bf = half::bf16::from_f32(v).to_bits();
            bytes.extend_from_slice(&bf.to_le_bytes());
        }
        self.push_raw(name, TensorDtype::Bf16, shape, &bytes, None, false);
    }

    pub(super) fn finish(self, name: &str) -> RegionInput {
        RegionInput {
            name: name.to_owned(),
            tensors: self.tensors,
            payload: self.payload,
        }
    }
}

pub(super) enum MatrixJob {
    Int4(String),
    Int3(String),
    Bf16(String),
}

pub(super) struct EncodedTensor {
    pub(super) name: String,
    pub(super) dtype: TensorDtype,
    pub(super) shape: [usize; 2],
    pub(super) primary: Vec<u8>,
    pub(super) aux: Option<Vec<u8>>,
    pub(super) rotated: bool,
}

pub(super) fn run_matrix_jobs(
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

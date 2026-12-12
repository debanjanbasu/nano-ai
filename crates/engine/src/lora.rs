//! Swappable dynamic `LoRA` adapters plus System One `DecisionHead` and Matryoshka `EmbeddingHead`.
//!
//! Covers `NCLRA` / Region `"aux"` of `yowie-2b.bin`, the `J`-slot + `[256, 2048]`
//! `DecisionHead`, and `E`-slot + `[2048, 2048]` `EmbeddingHead`.
//!
//! Adapters live outside the base quantized LM weights (`Region "aux"` is lazy-loaded on first
//! `system_one` or `embed` call) and apply on the fly during Metal forward passes
//! (`y += (alpha / rank) * B @ (A @ x)`) with zero overhead during standard generation.

use std::path::Path;

use nano_metal::context::MetalContext;
use nano_metal::lora::{LORA_MAX_RANK, LoraMatrix};

use crate::Error;
use crate::artifact::{LORA_MAGIC, MappedArtifact, PRGRN_MAGIC, TensorDtype};
use crate::model::{LAYERS, WIDTH};

/// Projection targets supported by dynamic `LoRA` adapters on `Yowie-2B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraTarget {
    QProj,
    KProj,
    VProj,
    OProj,
    InProjQkv,
    InProjZ,
    GdnOutProj,
    GateProj,
    UpProj,
    DownProj,
}

impl LoraTarget {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::QProj => "q_proj",
            Self::KProj => "k_proj",
            Self::VProj => "v_proj",
            Self::OProj => "o_proj",
            Self::InProjQkv => "in_proj_qkv",
            Self::InProjZ => "in_proj_z",
            Self::GdnOutProj => "out_proj",
            Self::GateProj => "gate_proj",
            Self::UpProj => "up_proj",
            Self::DownProj => "down_proj",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LoraSlot {
    a_offset: usize,
    b_t_offset: usize,
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    scale: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct LayerLora {
    q: Option<LoraSlot>,
    k: Option<LoraSlot>,
    v: Option<LoraSlot>,
    o: Option<LoraSlot>,
    in_proj_qkv: Option<LoraSlot>,
    in_proj_z: Option<LoraSlot>,
    gdn_out: Option<LoraSlot>,
    gate: Option<LoraSlot>,
    up: Option<LoraSlot>,
    down: Option<LoraSlot>,
}

/// Direct `Yowie-2B` System One `J`-slot + `[256, 2048]` linear classifier head.
#[derive(Clone, Debug)]
pub struct DecisionHead {
    pub decision_slot: Vec<f32>, // [WIDTH=2048]
    pub output_weight: Vec<f32>, // [num_classes=256, WIDTH=2048]
    pub num_classes: usize,
}

impl DecisionHead {
    /// Score candidate indices `0..num_options` from the normalized hidden state at the `J`-slot.
    #[must_use]
    pub fn probabilities(&self, h_decision: &[f32], num_options: usize) -> Vec<f32> {
        let k = num_options.min(self.num_classes);
        let mut logits = Vec::with_capacity(k);
        for i in 0..k {
            let row = &self.output_weight[i * WIDTH..(i + 1) * WIDTH];
            let mut sum = 0.0_f32;
            for (w, x) in row.iter().zip(h_decision.iter().take(WIDTH)) {
                sum = w.mul_add(*x, sum);
            }
            logits.push(sum);
        }
        softmax_f32(&logits)
    }
}

/// `Yowie-2B` Matryoshka (`64..=2048d`) Multimodal Embedding head (`E`-slot + `[2048, 2048]`).
#[derive(Clone, Debug)]
pub struct EmbeddingHead {
    pub embedding_slot: Vec<f32>, // [WIDTH=2048]
    pub proj_weight: Vec<f32>,    // [WIDTH=2048, WIDTH=2048]
}

impl EmbeddingHead {
    /// Compute L2-normalized Matryoshka embedding truncated to `dim` (`64..=2048`).
    #[must_use]
    pub fn project(&self, h_embed: &[f32], dim: usize) -> Vec<f32> {
        let d = dim.clamp(1, WIDTH);
        let mut out = Vec::with_capacity(d);
        let mut norm_sq = 0.0_f64;
        for r in 0..d {
            let row = &self.proj_weight[r * WIDTH..(r + 1) * WIDTH];
            let mut sum = 0.0_f32;
            for (w, x) in row.iter().zip(h_embed.iter().take(WIDTH)) {
                sum = w.mul_add(*x, sum);
            }
            out.push(sum);
            norm_sq = f64::from(sum).mul_add(f64::from(sum), norm_sq);
        }
        let inv = if norm_sq > 1e-24 {
            (1.0 / norm_sq.sqrt()) as f32
        } else {
            1.0
        };
        for v in &mut out {
            *v *= inv;
        }
        out
    }
}

#[must_use]
pub(crate) fn softmax_f32(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_z = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&z| (z - max_z).exp()).collect();
    let sum: f32 = probs.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for p in &mut probs {
            *p /= sum;
        }
    } else {
        let u = 1.0 / probs.len() as f32;
        probs.fill(u);
    }
    probs
}

fn read_tensor_as_f32(artifact: &MappedArtifact, name: &str) -> crate::Result<Vec<f32>> {
    let d = artifact.descriptor(name)?;
    crate::artifact::validate_tensor_descriptor(name, d)?;
    let elem_size = match d.dtype {
        TensorDtype::F32 => 4_usize,
        TensorDtype::Bf16 => 2,
        _ => {
            return Err(Error::InvalidFormat(format!(
                "aux tensor {name} must be F32 or BF16"
            )));
        }
    };
    let n = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
        Error::InvalidFormat(format!("aux tensor {name} shape product overflows"))
    })?;
    let expected_bytes = n
        .checked_mul(elem_size)
        .ok_or_else(|| Error::InvalidFormat(format!("aux tensor {name} byte size overflows")))?;
    let end = d
        .offset
        .checked_add(d.length)
        .ok_or_else(|| Error::InvalidFormat(format!("aux tensor {name} range overflows")))?;
    #[expect(unsafe_code)]
    let bytes = unsafe {
        artifact
            .payload_buffer
            .as_slice::<u8>()
            .get(d.offset..end)
            .ok_or_else(|| {
                Error::InvalidFormat(format!("aux tensor {name} out of payload bounds"))
            })?
    };
    if bytes.len() != expected_bytes {
        return Err(Error::InvalidFormat(format!(
            "aux tensor {name} holds {} bytes, expected {expected_bytes} for shape {:?}",
            bytes.len(),
            d.shape
        )));
    }
    match d.dtype {
        TensorDtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()),
        TensorDtype::Bf16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32::from_bits(u32::from(u16::from_le_bytes(c)) << 16))
            .collect()),
        _ => unreachable!("dtype checked above"),
    }
}

/// Loaded `Region "aux"` (or standalone `NCLRA`) holding swappable System One `LoRA`,
/// direct `DecisionHead`, and Matryoshka `EmbeddingHead`.
pub struct LoraAdapter {
    artifact: MappedArtifact,
    pub name: String,
    pub rank: u32,
    pub alpha: f32,
    pub scale: f32,
    pub fingerprint: u64,
    layers: Vec<LayerLora>,
    pub has_lora: bool,
    pub has_mlp: bool,
    pub has_gate_up: bool,
    pub decision_head: Option<DecisionHead>,
    pub embedding_head: Option<EmbeddingHead>,
}

impl LoraAdapter {
    /// Load standalone `NCLRA` `LoRA` file.
    pub fn open(ctx: &MetalContext, path: &Path) -> crate::Result<Self> {
        let artifact = MappedArtifact::open(ctx, path, LORA_MAGIC)?;
        let fallback = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("systemone-lora");
        Self::from_artifact(artifact, fallback)
    }

    /// Lazily open Region `"aux"` from a unified `yowie-2b.bin` artifact!
    pub fn open_aux_region(ctx: &MetalContext, path: &Path) -> crate::Result<Self> {
        let artifact = MappedArtifact::open_region(ctx, path, PRGRN_MAGIC, "aux")?;
        Self::from_artifact(artifact, "yowie-2b-aux")
    }

    pub fn from_artifact(artifact: MappedArtifact, fallback_name: &str) -> crate::Result<Self> {
        let cfg = &artifact.header.config;
        let lora_cfg = cfg.get("system_one_lora").unwrap_or(cfg);
        let has_explicit_rank = lora_cfg.get("rank").is_some();
        let explicit_rank = lora_cfg
            .get("rank")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(16);
        let rank = u32::try_from(explicit_rank)
            .map_err(|_| Error::InvalidFormat("LoRA rank does not fit in u32".into()))?;
        let alpha = lora_cfg
            .get("alpha")
            .and_then(serde_json::Value::as_f64)
            .map_or((2 * rank) as f32, |v| v as f32);
        let scale = if rank > 0 { alpha / rank as f32 } else { 0.0 };
        let name = lora_cfg
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| fallback_name.to_owned(), ToOwned::to_owned);

        let mut layers = vec![LayerLora::default(); LAYERS];
        let mut has_lora = false;
        let mut has_mlp = false;
        let mut has_gate_up = false;

        for (l, slot_layer) in layers.iter_mut().enumerate() {
            let resolve = |target: LoraTarget| -> crate::Result<Option<LoraSlot>> {
                let a_name = format!("layers.{l}.{}.lora_a", target.name());
                let b_name = format!("layers.{l}.{}.lora_b_t", target.name());
                if !artifact.header.tensors.contains_key(&a_name) {
                    return Ok(None);
                }
                let a_td = artifact.descriptor(&a_name)?;
                let b_td = artifact.descriptor(&b_name)?;
                crate::artifact::validate_tensor_descriptor(&a_name, a_td)?;
                crate::artifact::validate_tensor_descriptor(&b_name, b_td)?;
                if a_td.dtype != TensorDtype::Bf16 || b_td.dtype != TensorDtype::Bf16 {
                    return Err(Error::InvalidFormat(format!(
                        "{a_name}/{b_name} must be bf16"
                    )));
                }
                let fit_u32 = |v: usize, what: &str, td_name: &str| -> crate::Result<u32> {
                    u32::try_from(v).map_err(|_| {
                        Error::InvalidFormat(format!("{td_name} {what} does not fit in u32"))
                    })
                };
                let r = fit_u32(a_td.shape[0], "rank", &a_name)?;
                let in_dim = fit_u32(a_td.shape[1], "in_dim", &a_name)?;
                let out_dim = fit_u32(b_td.shape[1], "out_dim", &b_name)?;
                if b_td.shape[0] != r as usize || r == 0 || r > LORA_MAX_RANK {
                    return Err(Error::InvalidFormat(format!(
                        "{a_name}/{b_name} rank mismatch ({:?} vs {:?})",
                        a_td.shape, b_td.shape
                    )));
                }
                if has_explicit_rank && explicit_rank != 0 && explicit_rank != u64::from(r) {
                    return Err(Error::InvalidFormat(format!(
                        "{a_name} rank {r} does not match configured LoRA rank {explicit_rank}"
                    )));
                }
                let bf16_bytes = |rows: u32, cols: u32, td_name: &str| -> crate::Result<usize> {
                    (rows as usize)
                        .checked_mul(cols as usize)
                        .and_then(|n| n.checked_mul(2))
                        .ok_or_else(|| {
                            Error::InvalidFormat(format!("{td_name} byte size overflows"))
                        })
                };
                if a_td.length != bf16_bytes(r, in_dim, &a_name)? {
                    return Err(Error::InvalidFormat(format!(
                        "{a_name} holds {} bytes, expected {} for rank {r} x in_dim {in_dim}",
                        a_td.length,
                        bf16_bytes(r, in_dim, &a_name)?
                    )));
                }
                if b_td.length != bf16_bytes(r, out_dim, &b_name)? {
                    return Err(Error::InvalidFormat(format!(
                        "{b_name} holds {} bytes, expected {} for rank {r} x out_dim {out_dim}",
                        b_td.length,
                        bf16_bytes(r, out_dim, &b_name)?
                    )));
                }
                Ok(Some(LoraSlot {
                    a_offset: a_td.offset,
                    b_t_offset: b_td.offset,
                    in_dim,
                    out_dim,
                    rank: r,
                    scale: alpha / r as f32,
                }))
            };
            slot_layer.q = resolve(LoraTarget::QProj)?;
            slot_layer.k = resolve(LoraTarget::KProj)?;
            slot_layer.v = resolve(LoraTarget::VProj)?;
            slot_layer.o = resolve(LoraTarget::OProj)?;
            slot_layer.in_proj_qkv = resolve(LoraTarget::InProjQkv)?;
            slot_layer.in_proj_z = resolve(LoraTarget::InProjZ)?;
            slot_layer.gdn_out = resolve(LoraTarget::GdnOutProj)?;
            slot_layer.gate = resolve(LoraTarget::GateProj)?;
            slot_layer.up = resolve(LoraTarget::UpProj)?;
            slot_layer.down = resolve(LoraTarget::DownProj)?;

            if slot_layer.q.is_some()
                || slot_layer.k.is_some()
                || slot_layer.v.is_some()
                || slot_layer.o.is_some()
                || slot_layer.in_proj_qkv.is_some()
                || slot_layer.in_proj_z.is_some()
                || slot_layer.gdn_out.is_some()
            {
                has_lora = true;
            }
            if slot_layer.gate.is_some() || slot_layer.up.is_some() {
                has_gate_up = true;
                has_mlp = true;
                has_lora = true;
            }
            if slot_layer.down.is_some() {
                has_mlp = true;
                has_lora = true;
            }
        }

        let decision_head = if artifact
            .header
            .tensors
            .contains_key("unimodel.slot_pooler.decision_slot")
            && artifact
                .header
                .tensors
                .contains_key("unimodel.decision_head.output.weight")
        {
            let slot = read_tensor_as_f32(&artifact, "unimodel.slot_pooler.decision_slot")?;
            if slot.len() != WIDTH {
                return Err(Error::InvalidFormat(format!(
                    "unimodel.slot_pooler.decision_slot holds {} elements, expected {WIDTH}",
                    slot.len()
                )));
            }
            let w = read_tensor_as_f32(&artifact, "unimodel.decision_head.output.weight")?;
            let td = artifact.descriptor("unimodel.decision_head.output.weight")?;
            let num_classes = td.shape[0];
            let expected = num_classes.checked_mul(WIDTH).ok_or_else(|| {
                Error::InvalidFormat("decision head output size overflows".to_owned())
            })?;
            if w.len() != expected {
                return Err(Error::InvalidFormat(format!(
                    "unimodel.decision_head.output.weight holds {} elements, expected {expected} \
                     for {num_classes} classes x {WIDTH}",
                    w.len()
                )));
            }
            Some(DecisionHead {
                decision_slot: slot,
                output_weight: w,
                num_classes,
            })
        } else {
            None
        };

        let embedding_head = if artifact
            .header
            .tensors
            .contains_key("unimodel.slot_pooler.embedding_slot")
            && artifact
                .header
                .tensors
                .contains_key("unimodel.embedding_head.weight")
        {
            let slot = read_tensor_as_f32(&artifact, "unimodel.slot_pooler.embedding_slot")?;
            if slot.len() != WIDTH {
                return Err(Error::InvalidFormat(format!(
                    "unimodel.slot_pooler.embedding_slot holds {} elements, expected {WIDTH}",
                    slot.len()
                )));
            }
            let w = read_tensor_as_f32(&artifact, "unimodel.embedding_head.weight")?;
            let expected = WIDTH
                .checked_mul(WIDTH)
                .ok_or_else(|| Error::InvalidFormat("embedding head size overflows".to_owned()))?;
            if w.len() != expected {
                return Err(Error::InvalidFormat(format!(
                    "unimodel.embedding_head.weight holds {} elements, expected {expected} \
                     for {WIDTH} x {WIDTH}",
                    w.len()
                )));
            }
            Some(EmbeddingHead {
                embedding_slot: slot,
                proj_weight: w,
            })
        } else {
            None
        };

        let fingerprint = fingerprint_from_hex(&artifact.header.payload_sha256);

        Ok(Self {
            artifact,
            name,
            rank,
            alpha,
            scale,
            fingerprint,
            layers,
            has_lora,
            has_mlp,
            has_gate_up,
            decision_head,
            embedding_head,
        })
    }

    /// Look up the GPU `LoraMatrix` for `(layer, target)` in O(1), returning `None` if untouched.
    #[must_use]
    pub fn matrix(&self, layer: usize, target: LoraTarget) -> Option<LoraMatrix<'_>> {
        let ll = self.layers.get(layer)?;
        let slot = match target {
            LoraTarget::QProj => ll.q,
            LoraTarget::KProj => ll.k,
            LoraTarget::VProj => ll.v,
            LoraTarget::OProj => ll.o,
            LoraTarget::InProjQkv => ll.in_proj_qkv,
            LoraTarget::InProjZ => ll.in_proj_z,
            LoraTarget::GdnOutProj => ll.gdn_out,
            LoraTarget::GateProj => ll.gate,
            LoraTarget::UpProj => ll.up,
            LoraTarget::DownProj => ll.down,
        }?;
        let buf = &self.artifact.payload_buffer;
        Some(LoraMatrix {
            a: buf,
            a_offset: slot.a_offset,
            b_t: buf,
            b_t_offset: slot.b_t_offset,
            in_dim: slot.in_dim,
            out_dim: slot.out_dim,
            rank: slot.rank,
            scale: slot.scale,
        })
    }
}

fn fingerprint_from_hex(sha_hex: &str) -> u64 {
    let prefix = sha_hex.get(..16).unwrap_or(sha_hex);
    let parsed = u64::from_str_radix(prefix, 16).unwrap_or(1);
    if parsed == 0 { 1 } else { parsed }
}

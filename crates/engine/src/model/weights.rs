use super::{
    AnyMatrix, CONV_CHANNELS, Error, FFN, FULL_INTERVAL, GDN_DIM, GDN_HEADS, GDN_OUT_WIDTH,
    HEAD_DIM, KV_HEADS, LT2_MAX_EXTRA_PASSES, MAX_VERIFY_TOKENS, MappedArtifact, MatrixHandle,
    MetalBuffer, MetalContext, WIDTH,
};

pub(super) struct RecurrentState {
    /// F32 state `[16 * 128][128]` (1,048,576 bytes)
    pub(super) state: MetalBuffer,
    /// F32 rollback state for copy-free speculative verification
    pub(super) rollback_state: MetalBuffer,
    /// F32 conv history `[6144 * 3]` (73,728 bytes)
    pub(super) history: MetalBuffer,
    /// F32 rollback conv history
    pub(super) rollback_history: MetalBuffer,
    /// Recorded verify block `qkv` `[8 * 6144]` (196,608 B) for exact conv history replay
    pub(super) tape_qkv: MetalBuffer,
    /// Recorded verify block `convolved` `[8 * 6144]` (196,608 B) for zero-pass partial acceptance replay
    pub(super) tape_convolved: MetalBuffer,
    /// Recorded verify block `decay` `[8 * 16]` (512 B)
    pub(super) tape_decay: MetalBuffer,
    /// Recorded verify block `beta` `[8 * 16]` (512 B)
    pub(super) tape_beta: MetalBuffer,
}

impl RecurrentState {
    pub(super) fn new(ctx: &MetalContext) -> crate::Result<Self> {
        let dev = ctx.device();
        let state_bytes = (GDN_HEADS * GDN_DIM * GDN_DIM) as usize * 4;
        let hist_bytes = (CONV_CHANNELS as usize) * 3 * 4;
        let s = MetalBuffer::empty(dev, state_bytes)?;
        s.clear();
        let rs = MetalBuffer::empty(dev, state_bytes)?;
        rs.clear();
        let h = MetalBuffer::empty(dev, hist_bytes)?;
        h.clear();
        let rh = MetalBuffer::empty(dev, hist_bytes)?;
        rh.clear();
        Ok(Self {
            state: s,
            rollback_state: rs,
            history: h,
            rollback_history: rh,
            tape_qkv: MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * CONV_CHANNELS as usize * 4)?,
            tape_convolved: MetalBuffer::empty(
                dev,
                MAX_VERIFY_TOKENS * CONV_CHANNELS as usize * 4,
            )?,
            tape_decay: MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * GDN_HEADS as usize * 4)?,
            tape_beta: MetalBuffer::empty(dev, MAX_VERIFY_TOKENS * GDN_HEADS as usize * 4)?,
        })
    }

    pub(super) fn clear(&self) {
        self.state.clear();
        self.history.clear();
    }
}

pub(super) struct FullAttentionCache {
    pub(super) k_cache: MetalBuffer,
    pub(super) v_cache: MetalBuffer,
}

/// Optional `LT2` middle-block looping weights (`layers 4..16`, `T = 1..3`) stored inside Region `"lm"`.
#[derive(Clone, Copy)]
pub(super) struct Lt2Weights {
    pub(super) bridge_norm: usize,
    pub(super) bridge_down: MatrixHandle,
    pub(super) bridge_up: MatrixHandle,
    pub(super) step_gate: [usize; LT2_MAX_EXTRA_PASSES],
    pub(super) halt_norm: usize,
    pub(super) halt_w: usize,
    pub(super) halt_b: usize,
    pub(super) rank: usize,
}

impl Lt2Weights {
    pub(super) fn try_resolve(artifact: &MappedArtifact) -> Option<Self> {
        let bridge_norm = artifact.f32_slice("lt2.bridge_norm").ok()?.1;
        let bridge_down = artifact.matrix_handle("lt2.bridge_down.weight").ok()?;
        let bridge_up = artifact.matrix_handle("lt2.bridge_up.weight").ok()?;
        let step_gate_0 = artifact.f32_slice("lt2.step_gate.0").ok()?.1;
        let step_gate_1 = artifact
            .f32_slice("lt2.step_gate.1")
            .ok()
            .map_or(step_gate_0, |x| x.1);
        let halt_norm = artifact.f32_slice("lt2.halt_norm").ok()?.1;
        let halt_w = artifact.f32_slice("lt2.halt_head.weight").ok()?.1;
        let halt_b = artifact.f32_slice("lt2.halt_head.bias").ok()?.1;
        let rank = artifact.matrix_at(bridge_down).0.rows() as usize;
        Some(Self {
            bridge_norm,
            bridge_down,
            bridge_up,
            step_gate: [step_gate_0, step_gate_1],
            halt_norm,
            halt_w,
            halt_b,
            rank,
        })
    }
}

/// One layer's weights, resolved by name once at open so encoding a step does no lookups.
/// Norm and per-channel vectors are byte offsets of F32 tensors in the artifact payload.
#[derive(Clone, Copy)]
pub(super) struct LayerWeights {
    pub(super) input_norm: usize,
    pub(super) post_norm: usize,
    pub(super) mixer: Mixer,
    pub(super) gate: MatrixHandle,
    pub(super) up: MatrixHandle,
    pub(super) down: MatrixHandle,
}

#[derive(Clone, Copy)]
pub(super) enum Mixer {
    Attention {
        q: MatrixHandle,
        k: MatrixHandle,
        v: MatrixHandle,
        o: MatrixHandle,
        q_norm_at: usize,
        k_norm_at: usize,
    },
    Recurrent {
        qkv: MatrixHandle,
        z: MatrixHandle,
        a: MatrixHandle,
        b: MatrixHandle,
        out: MatrixHandle,
        conv_at: usize,
        a_log_at: usize,
        dt_bias_at: usize,
        norm_at: usize,
    },
}

impl LayerWeights {
    pub(super) fn resolve(artifact: &MappedArtifact, layer: usize) -> crate::Result<Self> {
        let prefix = format!("model.language_model.layers.{layer}");
        let full = |name: &str| format!("{prefix}.{name}");
        // Shape-check every tensor resolve() dereferences against model geometry before
        // any handle reaches GPU dispatch: a crafted descriptor must fail at load, not
        // read/write out of bounds in kernels that trust descriptor rows/columns.
        let attn = layer % FULL_INTERVAL == FULL_INTERVAL - 1;
        let kv_dim = (KV_HEADS * HEAD_DIM) as usize;
        let mut expected: Vec<(String, [usize; 2])> = vec![
            (full("mlp.gate_proj.weight"), [FFN, WIDTH]),
            (full("mlp.up_proj.weight"), [FFN, WIDTH]),
            (full("mlp.down_proj.weight"), [WIDTH, FFN]),
        ];
        if attn {
            expected.extend([
                // Q projection rows are 4096 in the shipped artifact (2 * WIDTH).
                (full("self_attn.q_proj.weight"), [2 * WIDTH, WIDTH]),
                (full("self_attn.k_proj.weight"), [kv_dim, WIDTH]),
                (full("self_attn.v_proj.weight"), [kv_dim, WIDTH]),
                (full("self_attn.o_proj.weight"), [WIDTH, WIDTH]),
            ]);
        } else {
            expected.extend([
                (
                    full("linear_attn.in_proj_qkv.weight"),
                    [CONV_CHANNELS as usize, WIDTH],
                ),
                (
                    full("linear_attn.in_proj_z.weight"),
                    [GDN_OUT_WIDTH as usize, WIDTH],
                ),
                (
                    full("linear_attn.in_proj_a.weight"),
                    [GDN_HEADS as usize, WIDTH],
                ),
                (
                    full("linear_attn.in_proj_b.weight"),
                    [GDN_HEADS as usize, WIDTH],
                ),
                (
                    full("linear_attn.out_proj.weight"),
                    [WIDTH, GDN_OUT_WIDTH as usize],
                ),
            ]);
        }
        let expected_refs: Vec<(&str, [usize; 2])> =
            expected.iter().map(|(n, s)| (n.as_str(), *s)).collect();
        crate::artifact::validate_expected_shapes(&artifact.header, &expected_refs)?;
        // F32 vectors: check element counts only (descriptor orientation [n, 1] vs
        // [1, n] differs between the shipped artifact and synthetic fixtures).
        let mut f32_expected: Vec<(String, usize)> = vec![
            (full("input_layernorm.weight"), WIDTH),
            (full("post_attention_layernorm.weight"), WIDTH),
        ];
        if attn {
            f32_expected.extend([
                (full("self_attn.q_norm.weight"), HEAD_DIM as usize),
                (full("self_attn.k_norm.weight"), HEAD_DIM as usize),
            ]);
        } else {
            f32_expected.extend([
                (
                    full("linear_attn.conv1d.weight"),
                    CONV_CHANNELS as usize * 4,
                ),
                (full("linear_attn.A_log"), GDN_HEADS as usize),
                (full("linear_attn.dt_bias"), GDN_HEADS as usize),
                (full("linear_attn.norm.weight"), GDN_DIM as usize),
            ]);
        }
        for (name, elems) in &f32_expected {
            let d = artifact.descriptor(name)?;
            let actual = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
                Error::InvalidFormat(format!("tensor {name} shape product overflows"))
            })?;
            if actual != *elems {
                return Err(Error::InvalidFormat(format!(
                    "tensor {name} has {actual} elements, expected {elems}"
                )));
            }
        }
        let m = |name: &str| artifact.matrix_handle(&full(name));
        let f = |name: &str| Ok::<_, Error>(artifact.f32_slice(&full(name))?.1);
        let mixer = if attn {
            Mixer::Attention {
                q: m("self_attn.q_proj.weight")?,
                k: m("self_attn.k_proj.weight")?,
                v: m("self_attn.v_proj.weight")?,
                o: m("self_attn.o_proj.weight")?,
                q_norm_at: f("self_attn.q_norm.weight")?,
                k_norm_at: f("self_attn.k_norm.weight")?,
            }
        } else {
            Mixer::Recurrent {
                qkv: m("linear_attn.in_proj_qkv.weight")?,
                z: m("linear_attn.in_proj_z.weight")?,
                a: m("linear_attn.in_proj_a.weight")?,
                b: m("linear_attn.in_proj_b.weight")?,
                out: m("linear_attn.out_proj.weight")?,
                conv_at: f("linear_attn.conv1d.weight")?,
                a_log_at: f("linear_attn.A_log")?,
                dt_bias_at: f("linear_attn.dt_bias")?,
                norm_at: f("linear_attn.norm.weight")?,
            }
        };
        Ok(Self {
            input_norm: f("input_layernorm.weight")?,
            post_norm: f("post_attention_layernorm.weight")?,
            mixer,
            gate: m("mlp.gate_proj.weight")?,
            up: m("mlp.up_proj.weight")?,
            down: m("mlp.down_proj.weight")?,
        })
    }
}

/// Native Yowie-2B 1-layer Multi-Token Prediction (MTP) drafter bundled in Region `"lm"`.
#[derive(Clone, Copy)]
pub(super) struct MtpWeights {
    pub(super) pre_fc_norm_embed: usize,
    pub(super) pre_fc_norm_hidden: usize,
    pub(super) fc: MatrixHandle,
    pub(super) input_norm: usize,
    pub(super) post_norm: usize,
    pub(super) q: MatrixHandle,
    pub(super) k: MatrixHandle,
    pub(super) v: MatrixHandle,
    pub(super) o: MatrixHandle,
    pub(super) q_norm_at: usize,
    pub(super) k_norm_at: usize,
    pub(super) gate: MatrixHandle,
    pub(super) up: MatrixHandle,
    pub(super) down: MatrixHandle,
    pub(super) norm: usize,
}

pub(super) struct PendingDrafts {
    pub(super) tokens: Vec<u32>,
    pub(super) dists: Vec<Vec<(u32, f32)>>,
    pub(super) is_mtp: bool,
    pub(super) pre_verified: bool,
}

impl MtpWeights {
    pub(super) fn try_resolve(artifact: &MappedArtifact) -> Option<Self> {
        let m = |name: &str| artifact.matrix_handle(name).ok();
        let f = |name: &str| artifact.f32_slice(name).ok().map(|(_, off, _)| off);
        Some(Self {
            pre_fc_norm_embed: f("mtp.pre_fc_norm_embedding.weight")?,
            pre_fc_norm_hidden: f("mtp.pre_fc_norm_hidden.weight")?,
            fc: m("mtp.fc.weight")?,
            input_norm: f("mtp.layers.0.input_layernorm.weight")?,
            post_norm: f("mtp.layers.0.post_attention_layernorm.weight")?,
            q: m("mtp.layers.0.self_attn.q_proj.weight")?,
            k: m("mtp.layers.0.self_attn.k_proj.weight")?,
            v: m("mtp.layers.0.self_attn.v_proj.weight")?,
            o: m("mtp.layers.0.self_attn.o_proj.weight")?,
            q_norm_at: f("mtp.layers.0.self_attn.q_norm.weight")?,
            k_norm_at: f("mtp.layers.0.self_attn.k_norm.weight")?,
            gate: m("mtp.layers.0.mlp.gate_proj.weight")?,
            up: m("mtp.layers.0.mlp.up_proj.weight")?,
            down: m("mtp.layers.0.mlp.down_proj.weight")?,
            norm: f("mtp.norm.weight")?,
        })
    }
}

pub(super) fn slice_any_matrix(mat: AnyMatrix<'_>, max_rows: u32) -> AnyMatrix<'_> {
    match mat {
        AnyMatrix::Int4(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Int4(m)
        }
        AnyMatrix::Int3(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Int3(m)
        }
        AnyMatrix::Bf16(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Bf16(m)
        }
        AnyMatrix::Int8(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Int8(m)
        }
        AnyMatrix::Ptq1(mut m) => {
            m.rows = m.rows.min(max_rows);
            AnyMatrix::Ptq1(m)
        }
    }
}

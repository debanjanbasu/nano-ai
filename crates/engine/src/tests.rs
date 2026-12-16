//! Unit & Metal 4 kernel parity tests for **`Yowie-2B`**.

use std::collections::BTreeMap;

use half::f16;
use yowie_metal::batch::CommandBatch;
use yowie_metal::buffer::MetalBuffer;
use yowie_metal::context::MetalContext;
use yowie_metal::lora::{LoraKernels, LoraMatrix};
use yowie_metal::nvme_kv::{
    PageCentroid, QSA_PAGE_TOKENS, QSA_SUBBLOCK_TOKENS, QSA_SUBBLOCKS_PER_PAGE, QsaNvmeKvStore,
};
use yowie_metal::ops::{KvFormat, YowieOps};
use yowie_metal::projection::INT3_GROUP_BYTES;
use yowie_metal::projection::{AnyMatrix, Int3Matrix, ProjectionKernels, SignedHadamard512};
use yowie_metal::shaders::ShaderLibrary;

use crate::artifact::{
    MappedArtifact, PRGRN_MAGIC, RegionInput, TensorDescriptor, TensorDtype, byte_shuffle4_encode,
    col_delta_post_decode_in_place, col_delta_pre_encode_in_place, http_zstd_dict,
    transpose_2d_bytes, unshuffle4_and_untranspose_2d, write_synthetic_lm_artifact,
    write_yowie_artifact, zstd_compress_with_dict, zstd_decompress_with_dict,
};
use crate::drafter::{detect_degenerate_cycle, lookup_ngram_draft_adaptive};
use crate::lora::{DecisionHead, EmbeddingHead};
use crate::model::{AsyncEngineHandle, MemoryProfile, YowieEngine, WIDTH};
use crate::quant::{
    deterministic_signs, fwht512_inverse_row, pack_int3_g64_codes, quantize_matrix_int3_g64,
    quantize_matrix_int4_g64, unpack_int3_g64_codes,
};
use crate::sampler::SamplingParams;
use crate::system_one::{
    SystemOneQuestion, SystemOneRequest, choice_confidence, prepare_request,
    render_systemone_lm_head, score_confidence, softmax_logits,
};
use crate::vision::{
    EncodedImage, IMAGE_TOKEN_ID, VISION_END_ID, VISION_START_ID, compute_mrope_positions,
};
/// GPU tests skip instead of failing on machines without a Metal device
/// (e.g. GitHub-hosted CI runners have no GPU).
fn gpu_available() -> bool {
    match MetalContext::new() {
        Ok(_) => true,
        Err(e) => {
            eprintln!("skipping GPU test (no Metal device): {e:?}");
            false
        }
    }
}
/// Dequantize a single `INT3_G64` row (`columns` multiple of 64) to `f32`.
#[must_use]
fn dequantize_int3_g64_row(codes: &[u8], groups: &[u8], columns: usize) -> Vec<f32> {
    let num_groups = columns.div_ceil(64);
    let mut out = vec![0.0_f32; columns];
    for g in 0..num_groups {
        let sb = &groups[g * 4..g * 4 + 4];
        let sc = f16::from_le_bytes([sb[0], sb[1]]).to_f32();
        let bs = f16::from_le_bytes([sb[2], sb[3]]).to_f32();
        let mut packed = [0_u8; INT3_GROUP_BYTES];
        packed.copy_from_slice(&codes[g * INT3_GROUP_BYTES..(g + 1) * INT3_GROUP_BYTES]);
        let q = unpack_int3_g64_codes(&packed);
        let base = g * 64;
        let len = (columns - base).min(64);
        for i in 0..len {
            out[base + i] = f32::from(q[i]).mul_add(sc, bs);
        }
    }
    out
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*seed >> 40) as u32) as f32 / ((1_u32 << 24) as f32);
    bits.mul_add(2.0, -1.0)
}

fn cpu_gemm(w: &[f32], x: &[f32], tokens: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; tokens * rows];
    for t in 0..tokens {
        for r in 0..rows {
            let mut acc = 0.0_f32;
            for c in 0..cols {
                acc = w[r * cols + c].mul_add(x[t * cols + c], acc);
            }
            out[t * rows + r] = acc;
        }
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
#[expect(unsafe_code)]
fn int3_g64_pack_dequant_gpu_decode_prefill_swiglu_and_embed_parity() {
    // 1. Asymmetric bit-packing round-trip across all 8 3-bit code values.
    let mut q = [0_u8; 64];
    for (i, slot) in q.iter_mut().enumerate() {
        *slot = ((i * 5 + 3) % 8) as u8;
    }
    let packed = pack_int3_g64_codes(&q);
    assert_eq!(unpack_int3_g64_codes(&packed), q);

    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().expect("metal context");
    let shaders = ShaderLibrary::new(ctx.device()).expect("shaders");
    let proj = ProjectionKernels::new(&shaders).expect("proj");
    let dev = ctx.device();

    let rows = 128_usize;
    let cols = 512_usize;
    let mut seed = 0x1337_cafe_u64;
    let w_gate: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed) * 0.4).collect();
    let w_up: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed) * 0.4).collect();
    let (cg, gg) = quantize_matrix_int3_g64(&w_gate, rows, cols, None);
    let (cu, gu) = quantize_matrix_int3_g64(&w_up, rows, cols, None);

    // Build exact CPU dequantized reference.
    let mut deq_g = vec![0.0_f32; rows * cols];
    let mut deq_u = vec![0.0_f32; rows * cols];
    let code_row_bytes = (cols / 64) * 24;
    let grp_row_bytes = (cols / 64) * 4;
    for r in 0..rows {
        let dg = dequantize_int3_g64_row(
            &cg[r * code_row_bytes..(r + 1) * code_row_bytes],
            &gg[r * grp_row_bytes..(r + 1) * grp_row_bytes],
            cols,
        );
        let du = dequantize_int3_g64_row(
            &cu[r * code_row_bytes..(r + 1) * code_row_bytes],
            &gu[r * grp_row_bytes..(r + 1) * grp_row_bytes],
            cols,
        );
        deq_g[r * cols..(r + 1) * cols].copy_from_slice(&dg);
        deq_u[r * cols..(r + 1) * cols].copy_from_slice(&du);
    }

    let cg_buf = MetalBuffer::from_slice(dev, &cg).unwrap();
    let gg_buf = MetalBuffer::from_slice(dev, &gg).unwrap();
    let cu_buf = MetalBuffer::from_slice(dev, &cu).unwrap();
    let gu_buf = MetalBuffer::from_slice(dev, &gu).unwrap();
    let mg = Int3Matrix {
        codes: &cg_buf,
        codes_offset: 0,
        groups: &gg_buf,
        groups_offset: 0,
        rows: rows as u32,
        columns: cols as u32,
    };
    let mu = Int3Matrix {
        codes: &cu_buf,
        codes_offset: 0,
        groups: &gu_buf,
        groups_offset: 0,
        rows: rows as u32,
        columns: cols as u32,
    };

    // 2. Test decode (1, 2, 3, 4) and prefill (8, 64 — hitting MPP path) matmul + SwiGLU parity!
    for tokens in [1_usize, 2, 3, 4, 8, 64] {
        let x: Vec<f32> = (0..tokens * cols).map(|_| lcg(&mut seed) * 0.5).collect();
        let x_buf = MetalBuffer::from_slice(dev, &x).unwrap();
        let y_buf = MetalBuffer::empty(dev, tokens * rows * 4).unwrap();
        let sw_buf = MetalBuffer::empty(dev, tokens * rows * 4).unwrap();

        let mut batch = CommandBatch::new(&ctx).unwrap();
        proj.matmul(
            &mut batch,
            AnyMatrix::Int3(mg),
            &x_buf,
            &y_buf,
            tokens as u32,
        )
        .unwrap();
        proj.matmul_swiglu(
            &mut batch,
            AnyMatrix::Int3(mg),
            AnyMatrix::Int3(mu),
            &x_buf,
            &sw_buf,
            tokens as u32,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let ref_g = cpu_gemm(&deq_g, &x, tokens, rows, cols);
        let ref_u = cpu_gemm(&deq_u, &x, tokens, rows, cols);
        let ref_sw: Vec<f32> = ref_g
            .iter()
            .zip(&ref_u)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let got_g = unsafe { y_buf.as_slice::<f32>() };
        let got_sw = unsafe { sw_buf.as_slice::<f32>() };
        let tol = if tokens >= 64 { 0.03 } else { 1e-3 };
        assert!(
            max_abs_diff(got_g, &ref_g) < tol,
            "INT3 matmul mismatch at tokens={tokens}: {}",
            max_abs_diff(got_g, &ref_g)
        );
        assert!(
            max_abs_diff(got_sw, &ref_sw) < tol,
            "INT3 SwiGLU mismatch at tokens={tokens}: {}",
            max_abs_diff(got_sw, &ref_sw)
        );
    }

    // 2b. Verify INT4 fused multi-token SIMD kernels (`tokens = 1, 2, 3, 4`) for `mv`, `mv3`, `mv_gdn`, `mv_swiglu`!
    let (c4g, g4g) = quantize_matrix_int4_g64(&w_gate, rows, cols);
    let (c4u, g4u) = quantize_matrix_int4_g64(&w_up, rows, cols);
    let c4g_buf = MetalBuffer::from_slice(dev, &c4g).unwrap();
    let g4g_buf = MetalBuffer::from_slice(dev, &g4g).unwrap();
    let c4u_buf = MetalBuffer::from_slice(dev, &c4u).unwrap();
    let g4u_buf = MetalBuffer::from_slice(dev, &g4u).unwrap();
    let m4g = yowie_metal::projection::Int4Matrix {
        codes: &c4g_buf,
        codes_offset: 0,
        groups: &g4g_buf,
        groups_offset: 0,
        rows: rows as u32,
        columns: cols as u32,
    };
    let m4u = yowie_metal::projection::Int4Matrix {
        codes: &c4u_buf,
        codes_offset: 0,
        groups: &g4u_buf,
        groups_offset: 0,
        rows: rows as u32,
        columns: cols as u32,
    };
    let ab_rows = 16_usize;
    let w_a: Vec<u16> = (0..ab_rows * cols)
        .map(|_| half::bf16::from_f32(lcg(&mut seed) * 0.3).to_bits())
        .collect();
    let w_b: Vec<u16> = (0..ab_rows * cols)
        .map(|_| half::bf16::from_f32(lcg(&mut seed) * 0.3).to_bits())
        .collect();
    let wa_buf = MetalBuffer::from_slice(dev, &w_a).unwrap();
    let wb_buf = MetalBuffer::from_slice(dev, &w_b).unwrap();
    let ma = yowie_metal::projection::Bf16Matrix {
        buffer: &wa_buf,
        offset: 0,
        rows: ab_rows as u32,
        columns: cols as u32,
    };
    let mb = yowie_metal::projection::Bf16Matrix {
        buffer: &wb_buf,
        offset: 0,
        rows: ab_rows as u32,
        columns: cols as u32,
    };
    // Compare `tokens = 3, 4` against `tokens = 1` row-by-row for all 4 INT4 multi-token kernels!
    for tokens in [2_usize, 3, 4] {
        let x: Vec<f32> = (0..tokens * cols).map(|_| lcg(&mut seed) * 0.5).collect();
        let x_buf = MetalBuffer::from_slice(dev, &x).unwrap();
        let out_mv = MetalBuffer::empty(dev, tokens * rows * 4).unwrap();
        let out_sw = MetalBuffer::empty(dev, tokens * rows * 4).unwrap();
        let out_q = MetalBuffer::empty(dev, tokens * rows * 4).unwrap();
        let out_z = MetalBuffer::empty(dev, tokens * rows * 4).unwrap();
        let out_a = MetalBuffer::empty(dev, tokens * ab_rows * 4).unwrap();
        let out_b = MetalBuffer::empty(dev, tokens * ab_rows * 4).unwrap();
        let mut batch = CommandBatch::new(&ctx).unwrap();
        proj.matmul(
            &mut batch,
            AnyMatrix::Int4(m4g),
            &x_buf,
            &out_mv,
            tokens as u32,
        )
        .unwrap();
        proj.matmul_swiglu(
            &mut batch,
            AnyMatrix::Int4(m4g),
            AnyMatrix::Int4(m4u),
            &x_buf,
            &out_sw,
            tokens as u32,
        )
        .unwrap();
        proj.int4_matmul_gdn(
            &mut batch,
            m4g,
            m4u,
            ma,
            mb,
            &x_buf,
            &out_q,
            &out_z,
            &out_a,
            &out_b,
            tokens as u32,
        )
        .unwrap();
        batch.commit_and_wait().unwrap();

        let ref_mv = MetalBuffer::empty(dev, rows * 4).unwrap();
        let ref_sw = MetalBuffer::empty(dev, rows * 4).unwrap();
        let ref_q = MetalBuffer::empty(dev, rows * 4).unwrap();
        let ref_z = MetalBuffer::empty(dev, rows * 4).unwrap();
        let ref_a = MetalBuffer::empty(dev, ab_rows * 4).unwrap();
        let ref_b = MetalBuffer::empty(dev, ab_rows * 4).unwrap();
        for t in 0..tokens {
            let xt = MetalBuffer::from_slice(dev, &x[t * cols..(t + 1) * cols]).unwrap();
            let mut b1 = CommandBatch::new(&ctx).unwrap();
            proj.matmul(&mut b1, AnyMatrix::Int4(m4g), &xt, &ref_mv, 1)
                .unwrap();
            proj.matmul_swiglu(
                &mut b1,
                AnyMatrix::Int4(m4g),
                AnyMatrix::Int4(m4u),
                &xt,
                &ref_sw,
                1,
            )
            .unwrap();
            proj.int4_matmul_gdn(
                &mut b1, m4g, m4u, ma, mb, &xt, &ref_q, &ref_z, &ref_a, &ref_b, 1,
            )
            .unwrap();
            b1.commit_and_wait().unwrap();
            let got_mv = unsafe { &out_mv.as_slice::<f32>()[t * rows..(t + 1) * rows] };
            let got_sw = unsafe { &out_sw.as_slice::<f32>()[t * rows..(t + 1) * rows] };
            let got_q = unsafe { &out_q.as_slice::<f32>()[t * rows..(t + 1) * rows] };
            let got_z = unsafe { &out_z.as_slice::<f32>()[t * rows..(t + 1) * rows] };
            let got_a = unsafe { &out_a.as_slice::<f32>()[t * ab_rows..(t + 1) * ab_rows] };
            let got_b = unsafe { &out_b.as_slice::<f32>()[t * ab_rows..(t + 1) * ab_rows] };
            let exp_mv = unsafe { ref_mv.as_slice::<f32>() };
            let exp_sw = unsafe { ref_sw.as_slice::<f32>() };
            let exp_q = unsafe { ref_q.as_slice::<f32>() };
            let exp_z = unsafe { ref_z.as_slice::<f32>() };
            let exp_a = unsafe { ref_a.as_slice::<f32>() };
            let exp_b = unsafe { ref_b.as_slice::<f32>() };
            assert!(
                max_abs_diff(got_mv, exp_mv) < 1e-4,
                "int4_mv_{tokens} t={t}"
            );
            assert!(
                max_abs_diff(got_sw, exp_sw) < 1e-4,
                "int4_mv_swiglu_{tokens} t={t}"
            );
            assert!(
                max_abs_diff(got_q, exp_q) < 1e-4,
                "int4_mv_gdn_{tokens} q t={t}"
            );
            assert!(
                max_abs_diff(got_z, exp_z) < 1e-4,
                "int4_mv_gdn_{tokens} z t={t}"
            );
            assert!(
                max_abs_diff(got_a, exp_a) < 1e-4,
                "int4_mv_gdn_{tokens} a t={t}"
            );
            assert!(
                max_abs_diff(got_b, exp_b) < 1e-4,
                "int4_mv_gdn_{tokens} b t={t}"
            );
        }
    }

    // 3. Test embed_gather_int3 + embed_gather_int3_fwht512 parity!
    let signs = deterministic_signs(cols);
    let rot = SignedHadamard512::new(&ctx, &signs).unwrap();
    let (cr, gr) = quantize_matrix_int3_g64(&w_gate, rows, cols, Some(&signs));
    let cr_buf = MetalBuffer::from_slice(dev, &cr).unwrap();
    let gr_buf = MetalBuffer::from_slice(dev, &gr).unwrap();
    let mr = Int3Matrix {
        codes: &cr_buf,
        codes_offset: 0,
        groups: &gr_buf,
        groups_offset: 0,
        rows: rows as u32,
        columns: cols as u32,
    };
    let ids = [3_u32, 17, 95];
    let ids_buf = MetalBuffer::from_slice(dev, &ids).unwrap();
    let emb_plain = MetalBuffer::empty(dev, ids.len() * cols * 4).unwrap();
    let emb_rot = MetalBuffer::empty(dev, ids.len() * cols * 4).unwrap();
    let mut batch = CommandBatch::new(&ctx).unwrap();
    proj.embed_gather_int3(&mut batch, mg, &ids_buf, &emb_plain, ids.len() as u32);
    proj.embed_gather_int3_fwht512(&mut batch, mr, &ids_buf, &rot, &emb_rot, ids.len() as u32);
    batch.commit_and_wait().unwrap();

    let got_plain = unsafe { emb_plain.as_slice::<f32>() };
    let got_rot = unsafe { emb_rot.as_slice::<f32>() };
    for (ti, &id) in ids.iter().enumerate() {
        let r = id as usize;
        assert!(
            max_abs_diff(
                &got_plain[ti * cols..(ti + 1) * cols],
                &deq_g[r * cols..(r + 1) * cols]
            ) < 1e-4
        );
        let mut ref_r = dequantize_int3_g64_row(
            &cr[r * code_row_bytes..(r + 1) * code_row_bytes],
            &gr[r * grp_row_bytes..(r + 1) * grp_row_bytes],
            cols,
        );
        fwht512_inverse_row(&mut ref_r, &signs);
        assert!(
            max_abs_diff(&got_rot[ti * cols..(ti + 1) * cols], &ref_r) < 1e-3,
            "embed_gather_int3_fwht512 mismatch: {}",
            max_abs_diff(&got_rot[ti * cols..(ti + 1) * cols], &ref_r)
        );
    }
}

#[test]
fn zstd_col_delta_int3_int4_and_three_region_artifact_roundtrip() {
    let mut seed = 0xfeed_face_u64;
    let rows = 64_usize;
    let cols = 256_usize;
    let w3: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed) * 0.25).collect();
    let w4: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed) * 0.25).collect();
    let (c3, g3) = quantize_matrix_int3_g64(&w3, rows, cols, None);
    let (c4, g4) = quantize_matrix_int4_g64(&w4, rows, cols);

    let mut payload = Vec::new();
    let mut tensors = BTreeMap::new();
    let o3 = payload.len();
    payload.extend_from_slice(&c3);
    let a3 = payload.len();
    payload.extend_from_slice(&g3);
    tensors.insert(
        "t3".into(),
        TensorDescriptor {
            dtype: TensorDtype::Int3G64,
            shape: [rows, cols],
            offset: o3,
            length: c3.len(),
            aux_offset: a3,
            aux_length: g3.len(),
            rotated: false,
            delta_from: None,
        },
    );
    let o4 = payload.len();
    payload.extend_from_slice(&c4);
    let a4 = payload.len();
    payload.extend_from_slice(&g4);
    tensors.insert(
        "t4".into(),
        TensorDescriptor {
            dtype: TensorDtype::Int4G64,
            shape: [rows, cols],
            offset: o4,
            length: c4.len(),
            aux_offset: a4,
            aux_length: g4.len(),
            rotated: false,
            delta_from: None,
        },
    );

    let orig = payload.clone();
    col_delta_pre_encode_in_place(&mut payload, &tensors);
    assert_ne!(
        payload, orig,
        "pre-encode transform should rearrange bit-planes"
    );
    col_delta_post_decode_in_place(&mut payload, &tensors).unwrap();
    assert_eq!(
        payload, orig,
        "col_delta INT3+INT4 round-trip must be 100% bit-exact"
    );

    // Verify 3-region Zstd artifact with embedded tokenizer!
    let tmp = std::env::temp_dir().join(format!("yowie_region_test_{}.bin", std::process::id()));
    let tok_bytes = b"PRTOK_TEST_PAYLOAD";
    let regions = vec![
        RegionInput {
            name: "lm".into(),
            tensors: tensors.clone(),
            payload: orig.clone(),
        },
        RegionInput {
            name: "aux".into(),
            tensors: BTreeMap::new(),
            payload: vec![42_u8; 64],
        },
        RegionInput {
            name: "vision".into(),
            tensors: BTreeMap::new(),
            payload: vec![7_u8; 64],
        },
    ];
    write_yowie_artifact(
        &tmp,
        serde_json::json!({"architecture": "yowie-2b"}),
        tok_bytes,
        regions,
        3,
    )
    .unwrap();

    assert!(MappedArtifact::has_region(&tmp, "lm").unwrap());
    assert!(MappedArtifact::has_region(&tmp, "aux").unwrap());
    assert!(MappedArtifact::has_region(&tmp, "vision").unwrap());
    assert!(!MappedArtifact::has_region(&tmp, "nonexistent").unwrap());
    assert_eq!(
        MappedArtifact::read_embedded_tokenizer(&tmp)
            .unwrap()
            .as_deref(),
        Some(tok_bytes.as_slice())
    );

    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let mapped_lm = MappedArtifact::open_region(&ctx, &tmp, PRGRN_MAGIC, "lm").unwrap();
    #[expect(unsafe_code)]
    let lm_bytes = unsafe { &mapped_lm.payload_buffer.as_slice::<u8>()[..orig.len()] };
    assert_eq!(lm_bytes, orig.as_slice());
    let _ = std::fs::remove_file(&tmp);

    // HTTP zstd-dict roundtrip
    let sample = br#"{"model":"yowie-2b","choices":[{"delta":{"content":"hello"}}]}"#;
    let comp = zstd_compress_with_dict(sample, http_zstd_dict(), 3).unwrap();
    let decomp = zstd_decompress_with_dict(&comp, http_zstd_dict(), 4096).unwrap();
    assert_eq!(decomp.as_slice(), sample);
}

#[test]
fn tampered_tensor_length_and_payload_sha256_reject_artifact_open() {
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let tmp = std::env::temp_dir().join(format!("yowie_tamper_test_{}.bin", std::process::id()));

    // Baseline: a well-formed single-region artifact opens.
    let (c3, g3) = {
        let seed = 7_u64;
        let mut w = Vec::new();
        let mut s = seed;
        for _ in 0..64 * 256 {
            let bits = ((s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407)
                >> 40) as u32) as f32
                / ((1_u32 << 24) as f32);
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            w.push(bits * 0.5);
        }
        quantize_matrix_int3_g64(&w, 64, 256, None)
    };
    let mut payload = Vec::new();
    let o3 = payload.len();
    payload.extend_from_slice(&c3);
    let a3 = payload.len();
    payload.extend_from_slice(&g3);
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "t3".into(),
        TensorDescriptor {
            dtype: TensorDtype::Int3G64,
            shape: [64, 256],
            offset: o3,
            length: c3.len(),
            aux_offset: a3,
            aux_length: g3.len(),
            rotated: false,
            delta_from: None,
        },
    );

    // 0. The writer must refuse to persist a descriptor whose length disagrees with
    // its dtype/shape-derived size.
    let mut bad_tensors = tensors.clone();
    bad_tensors.get_mut("t3").unwrap().length += 1;
    assert!(
        write_yowie_artifact(
            &tmp,
            serde_json::json!({"architecture": "yowie-2b"}),
            &[],
            vec![RegionInput {
                name: "lm".into(),
                tensors: bad_tensors,
                payload: payload.clone(),
            }],
            0,
        )
        .is_err(),
        "writer must reject tampered tensor length"
    );

    // 1. Tampered `length` on disk must fail open: write a good artifact, then patch
    // the `t3` descriptor's length digits in the header (same width, header stays valid).
    write_yowie_artifact(
        &tmp,
        serde_json::json!({"architecture": "yowie-2b"}),
        &[],
        vec![RegionInput {
            name: "lm".into(),
            tensors: tensors.clone(),
            payload: payload.clone(),
        }],
        0,
    )
    .unwrap();
    let mut file_bytes = std::fs::read(&tmp).unwrap();
    let needle = b"\"t3\"";
    let t3_at = file_bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("t3 descriptor in header");
    let key = b"\"length\":";
    let len_at = t3_at
        + file_bytes[t3_at..]
            .windows(key.len())
            .position(|w| w == key)
            .expect("t3 length field");
    let digits_at = len_at + key.len();
    let digits_end = digits_at
        + file_bytes[digits_at..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
    let value: usize = std::str::from_utf8(&file_bytes[digits_at..digits_end])
        .unwrap()
        .parse()
        .unwrap();
    let bumped = (value + 1).to_string();
    assert_eq!(
        bumped.len(),
        digits_end - digits_at,
        "same-width header patch"
    );
    file_bytes[digits_at..digits_end].copy_from_slice(bumped.as_bytes());
    std::fs::write(&tmp, &file_bytes).unwrap();
    let Err(err) = MappedArtifact::open_region(&ctx, &tmp, PRGRN_MAGIC, "lm") else {
        panic!("tampered tensor length must fail open");
    };
    assert!(
        err.to_string().contains("t3"),
        "tampered length must be rejected naming the tensor: {err}"
    );

    // 2. Tampered payload bytes on disk must fail the recorded payload sha256. (Writing a
    // tampered payload through the writer would just record the tampered hash.)
    write_yowie_artifact(
        &tmp,
        serde_json::json!({"architecture": "yowie-2b"}),
        &[],
        vec![RegionInput {
            name: "lm".into(),
            tensors: tensors.clone(),
            payload: payload.clone(),
        }],
        0,
    )
    .unwrap();
    let mut file_bytes = std::fs::read(&tmp).unwrap();
    let last = file_bytes.len() - 1; // final byte of the single region's padded payload
    file_bytes[last] ^= 0xff;
    std::fs::write(&tmp, &file_bytes).unwrap();
    let Err(err) = MappedArtifact::open_region(&ctx, &tmp, PRGRN_MAGIC, "lm") else {
        panic!("tampered payload must fail open");
    };
    assert!(
        err.to_string().contains("sha256 mismatch"),
        "tampered payload must fail sha256 verification: {err}"
    );

    // 3. The untouched artifact still opens cleanly.
    write_yowie_artifact(
        &tmp,
        serde_json::json!({"architecture": "yowie-2b"}),
        &[],
        vec![RegionInput {
            name: "lm".into(),
            tensors,
            payload,
        }],
        0,
    )
    .unwrap();
    MappedArtifact::open_region(&ctx, &tmp, PRGRN_MAGIC, "lm").unwrap();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn corrupt_aux_region_rejected_by_open_aux_region() {
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let tmp =
        std::env::temp_dir().join(format!("yowie_aux_corrupt_test_{}.bin", std::process::id()));
    write_yowie_artifact(
        &tmp,
        serde_json::json!({"architecture": "yowie-2b"}),
        &[],
        vec![
            RegionInput {
                name: "lm".into(),
                tensors: BTreeMap::new(),
                payload: vec![1_u8; 64],
            },
            RegionInput {
                name: "aux".into(),
                tensors: BTreeMap::new(),
                payload: vec![42_u8; 64],
            },
        ],
        0,
    )
    .unwrap();
    // Flip a byte in the trailing (aux) region payload on disk; its recorded sha256 no longer matches.
    let mut file_bytes = std::fs::read(&tmp).unwrap();
    let last = file_bytes.len() - 1;
    file_bytes[last] ^= 0xff;
    std::fs::write(&tmp, &file_bytes).unwrap();
    let Err(err) = crate::lora::LoraAdapter::open_aux_region(&ctx, &tmp) else {
        panic!("corrupt aux region must fail open");
    };
    assert!(
        err.to_string().contains("sha256 mismatch"),
        "corrupt aux must fail sha256 verification: {err}"
    );
    let _ = std::fs::remove_file(&tmp);
}

#[test]
#[expect(unsafe_code)]
fn lt2_bridge_and_halt_gate_gpu_matches_cpu() {
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let shaders = ShaderLibrary::new(ctx.device()).unwrap();
    let ops = YowieOps::new(&shaders).unwrap();
    let dev = ctx.device();

    let mut seed = 0x55aa_1234_u64;
    let dim = WIDTH;
    let tokens = 4_usize;
    let h_pre: Vec<f32> = (0..tokens * dim).map(|_| lcg(&mut seed)).collect();
    let delta: Vec<f32> = (0..tokens * dim).map(|_| lcg(&mut seed) * 0.3).collect();
    let gate: Vec<f32> = (0..dim).map(|_| lcg(&mut seed) * 2.0).collect();
    let h_norm: Vec<f32> = (0..dim).map(|_| lcg(&mut seed).mul_add(0.2, 1.0)).collect();
    let h_w: Vec<f32> = (0..dim).map(|_| lcg(&mut seed) * 0.1).collect();
    let h_b = [0.25_f32];

    let b_pre = MetalBuffer::from_slice(dev, &h_pre).unwrap();
    let b_delta = MetalBuffer::from_slice(dev, &delta).unwrap();
    let b_gate = MetalBuffer::from_slice(dev, &gate).unwrap();
    let b_out = MetalBuffer::empty(dev, tokens * dim * 4).unwrap();
    let b_hnorm = MetalBuffer::from_slice(dev, &h_norm).unwrap();
    let b_hw = MetalBuffer::from_slice(dev, &h_w).unwrap();
    let b_hb = MetalBuffer::from_slice(dev, &h_b).unwrap();
    let b_prob = MetalBuffer::empty(dev, 4).unwrap();

    let mut batch = CommandBatch::new(&ctx).unwrap();
    ops.lt2_bridge_mix(
        &mut batch,
        &b_pre,
        &b_delta,
        (&b_gate, 0),
        &b_out,
        dim as u32,
        tokens as u32,
    );
    ops.lt2_halt_score(
        &mut batch,
        (&b_out, (tokens - 1) * dim * 4),
        (&b_hnorm, 0),
        (&b_hw, 0),
        (&b_hb, 0),
        &b_prob,
        dim as u32,
        1e-6,
    );
    batch.commit_and_wait().unwrap();

    let mut ref_out = vec![0.0_f32; tokens * dim];
    for t in 0..tokens {
        for d in 0..dim {
            let g = 1.0 / (1.0 + (-gate[d]).exp());
            ref_out[t * dim + d] = g.mul_add(delta[t * dim + d], h_pre[t * dim + d]);
        }
    }
    let got_out = unsafe { b_out.as_slice::<f32>() };
    assert!(max_abs_diff(got_out, &ref_out) < 1e-5);

    let last = &ref_out[(tokens - 1) * dim..];
    let rms = (last.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6)
        .sqrt()
        .recip();
    let dot: f32 = (0..dim)
        .map(|d| last[d] * rms * h_norm[d] * h_w[d])
        .sum::<f32>()
        + h_b[0];
    let ref_prob = 1.0 / (1.0 + (-dot).exp());
    let got_prob = unsafe { b_prob.as_slice::<f32>()[0] };
    assert!(
        (got_prob - ref_prob).abs() < 1e-5,
        "halt prob {got_prob} vs {ref_prob}"
    );
}

#[test]
#[expect(unsafe_code)]
fn lora_bf16_apply_decision_head_and_mrl_embedding_parity() {
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let shaders = ShaderLibrary::new(ctx.device()).unwrap();
    let lora_k = LoraKernels::new(&shaders).unwrap();
    let dev = ctx.device();

    let mut seed = 0xabcd_9876_u64;
    let in_dim = 256_usize;
    let out_dim = 192_usize;
    let rank = 16_usize;
    let scale = 2.0_f32;
    let tokens = 8_usize;

    let a_f32: Vec<f32> = (0..rank * in_dim).map(|_| lcg(&mut seed) * 0.2).collect();
    let bt_f32: Vec<f32> = (0..rank * out_dim).map(|_| lcg(&mut seed) * 0.2).collect();
    let x: Vec<f32> = (0..tokens * in_dim).map(|_| lcg(&mut seed)).collect();
    let y0: Vec<f32> = (0..tokens * out_dim)
        .map(|_| lcg(&mut seed) * 0.5)
        .collect();

    let to_bf16 = |v: &[f32]| -> Vec<u16> {
        v.iter()
            .map(|&f| half::bf16::from_f32(f).to_bits())
            .collect()
    };
    let a_bf = to_bf16(&a_f32);
    let bt_bf = to_bf16(&bt_f32);
    let a_buf = MetalBuffer::from_slice(dev, &a_bf).unwrap();
    let bt_buf = MetalBuffer::from_slice(dev, &bt_bf).unwrap();
    let x_buf = MetalBuffer::from_slice(dev, &x).unwrap();
    let mid_buf = MetalBuffer::empty(dev, tokens * rank * 4).unwrap();
    let y_buf = MetalBuffer::from_slice(dev, &y0).unwrap();

    let mut batch = CommandBatch::new(&ctx).unwrap();
    lora_k.apply(
        &mut batch,
        LoraMatrix {
            a: &a_buf,
            a_offset: 0,
            b_t: &bt_buf,
            b_t_offset: 0,
            in_dim: in_dim as u32,
            out_dim: out_dim as u32,
            rank: rank as u32,
            scale,
        },
        &x_buf,
        &mid_buf,
        &y_buf,
        tokens as u32,
    );
    batch.commit_and_wait().unwrap();

    let mut y_ref = y0;
    for t in 0..tokens {
        let mut h = vec![0.0_f32; rank];
        for r in 0..rank {
            for c in 0..in_dim {
                let av = half::bf16::from_bits(a_bf[r * in_dim + c]).to_f32();
                h[r] = av.mul_add(x[t * in_dim + c], h[r]);
            }
        }
        for o in 0..out_dim {
            let mut sum = 0.0_f32;
            for r in 0..rank {
                let bv = half::bf16::from_bits(bt_bf[r * out_dim + o]).to_f32();
                sum = bv.mul_add(h[r], sum);
            }
            y_ref[t * out_dim + o] = scale.mul_add(sum, y_ref[t * out_dim + o]);
        }
    }
    let got = unsafe { y_buf.as_slice::<f32>() };
    assert!(max_abs_diff(got, &y_ref) < 1e-3);

    // DecisionHead & Matryoshka EmbeddingHead
    let mut w_dec = vec![0.0_f32; 4 * WIDTH];
    w_dec[2 * WIDTH] = 5.0; // option 2 strongly favored
    let dh = DecisionHead {
        decision_slot: vec![0.0; WIDTH],
        output_weight: w_dec,
        num_classes: 4,
    };
    let mut hj = vec![0.0_f32; WIDTH];
    hj[0] = 1.0;
    let probs = dh.probabilities(&hj, 4);
    assert!(probs[2] > 0.95);
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);

    let mut w_emb = vec![0.0_f32; WIDTH * WIDTH];
    for i in 0..WIDTH {
        w_emb[i * WIDTH + i] = 1.0;
    }
    let eh = EmbeddingHead {
        embedding_slot: vec![0.0; WIDTH],
        proj_weight: w_emb,
    };
    let he: Vec<f32> = (0..WIDTH).map(|i| (i as f32 + 1.0) * 0.01).collect();
    for dim in [64_usize, 256, 2048] {
        let e = eh.project(&he, dim);
        assert_eq!(e.len(), dim);
        let norm: f32 = e.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "MRL norm at dim={dim}: {norm}");
    }
}

#[test]
#[expect(unsafe_code)]
fn qsa_nvme_kv_spill_centroid_and_dma_fetch_roundtrip() {
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let shaders = ShaderLibrary::new(ctx.device()).unwrap();
    let ops = YowieOps::new(&shaders).unwrap();
    let dev = ctx.device();

    let mut store = QsaNvmeKvStore::new(&ctx, 1, KvFormat::Q4, 256, None).unwrap();
    assert!(!store.has_spilled());

    let page_bytes = QSA_PAGE_TOKENS as usize * KvFormat::Q4.token_bytes();
    let num_pages = 4_usize;
    let total_bytes = num_pages * page_bytes;
    let mut k_raw = vec![0_u8; total_bytes];
    let mut v_raw = vec![0_u8; total_bytes];
    for (i, b) in k_raw.iter_mut().enumerate() {
        *b = ((i * 37 + 11) % 251) as u8;
    }
    for (i, b) in v_raw.iter_mut().enumerate() {
        *b = ((i * 53 + 7) % 241) as u8;
    }
    let k_buf = MetalBuffer::from_slice(dev, &k_raw).unwrap();
    let v_buf = MetalBuffer::from_slice(dev, &v_raw).unwrap();
    let c_i8 = MetalBuffer::empty(dev, QSA_SUBBLOCKS_PER_PAGE * 512).unwrap();
    let c_sc = MetalBuffer::empty(dev, QSA_SUBBLOCKS_PER_PAGE * 8).unwrap();

    for p in 0..num_pages {
        let slot = (p * QSA_PAGE_TOKENS as usize) as u32;
        let mut batch = CommandBatch::new(&ctx).unwrap();
        for sb in 0..QSA_SUBBLOCKS_PER_PAGE {
            ops.kv_page_centroid_at(
                &mut batch,
                &k_buf,
                (&c_i8, sb * 512),
                (&c_sc, sb * 8),
                slot + (sb as u32) * QSA_SUBBLOCK_TOKENS,
                QSA_SUBBLOCK_TOKENS,
                KvFormat::Q4,
            );
        }
        batch.commit_and_wait().unwrap();
        let mut c = PageCentroid::default();
        unsafe {
            let qi = c_i8.as_slice::<i8>();
            let sc = c_sc.as_slice::<f32>();
            for sb in 0..QSA_SUBBLOCKS_PER_PAGE {
                c.blocks[sb]
                    .i8_vecs
                    .copy_from_slice(&qi[sb * 512..(sb + 1) * 512]);
                c.blocks[sb].scales[0] = sc[sb * 2];
                c.blocks[sb].scales[1] = sc[sb * 2 + 1];
            }
        }
        store.set_page_centroid(0, p as u32, c);
        store
            .spill_page(0, p as u32, &k_buf, &v_buf, slot, QSA_PAGE_TOKENS)
            .unwrap();
    }
    assert!(store.has_spilled());

    // Asymmetric 16-token needle test: give page 50 one sharp sub-block matching `q_needle` while
    // its other 3 sub-blocks oppose `q_needle` (mean would be negative, sub-block max wins!).
    let mut store2 = QsaNvmeKvStore::new(&ctx, 1, KvFormat::Q4, 256, None).unwrap();
    let mut q_needle = vec![0.0_f32; 8 * 256];
    for h in 0..8 {
        q_needle[h * 256] = 1.0;
    }
    for p in 0..64_u32 {
        let mut pc = PageCentroid::default();
        for sb in 0..QSA_SUBBLOCKS_PER_PAGE {
            pc.blocks[sb].scales = [1.0, 1.0];
            pc.blocks[sb].i8_vecs[0] = if p == 50 && sb == 2 {
                127
            } else if p == 50 {
                -100
            } else {
                20
            };
            pc.blocks[sb].i8_vecs[256] = if p == 50 && sb == 2 {
                127
            } else if p == 50 {
                -100
            } else {
                20
            };
        }
        store2.set_page_centroid(0, p, pc);
        store2
            .spill_page(0, p, &k_buf, &v_buf, 0, QSA_PAGE_TOKENS)
            .unwrap();
    }
    let ranked = store2.select_top_k_pages(0, &q_needle, 64);
    assert!(
        ranked.contains(&50),
        "fine 16-token sub-block centroid must rescue buried needle page 50 (got {ranked:?})"
    );
    assert_eq!(ranked.len(), yowie_metal::nvme_kv::QSA_DEFAULT_TOP_K_PAGES);

    let q_zero = vec![0.1_f32; 8 * 256];
    let picked = store.select_top_k_pages(0, &q_zero, num_pages as u32);
    assert_eq!(picked, vec![0, 1, 2, 3]);

    let mut dst_k = MetalBuffer::empty(dev, total_bytes).unwrap();
    let mut dst_v = MetalBuffer::empty(dev, total_bytes).unwrap();
    let loaded = store
        .fetch_pages_into(0, &picked, &mut dst_k, &mut dst_v)
        .unwrap();
    assert_eq!(loaded, (num_pages * QSA_PAGE_TOKENS as usize) as u32);
    assert_eq!(unsafe { dst_k.as_slice::<u8>() }, k_raw.as_slice());
    assert_eq!(unsafe { dst_v.as_slice::<u8>() }, v_raw.as_slice());

    store.reset();
    assert!(!store.has_spilled());
}

#[test]
#[expect(unsafe_code)]
fn qsa_nvme_kv_batched_spill_matches_per_page_layout() {
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let dev = ctx.device();
    let page_bytes = QSA_PAGE_TOKENS as usize * KvFormat::Q4.token_bytes();

    // One store spilled page-by-page, one spilled in a single batched burst.
    let mut per_page = QsaNvmeKvStore::new(&ctx, 1, KvFormat::Q4, 256, None).unwrap();
    let mut batched = QsaNvmeKvStore::new(&ctx, 1, KvFormat::Q4, 256, None).unwrap();

    let num_pages = 4_usize;
    let total_bytes = num_pages * page_bytes;
    let mut k_raw = vec![0_u8; total_bytes];
    let mut v_raw = vec![0_u8; total_bytes];
    for (i, b) in k_raw.iter_mut().enumerate() {
        *b = ((i * 29 + 5) % 251) as u8;
    }
    for (i, b) in v_raw.iter_mut().enumerate() {
        *b = ((i * 41 + 13) % 241) as u8;
    }
    let k_buf = MetalBuffer::from_slice(dev, &k_raw).unwrap();
    let v_buf = MetalBuffer::from_slice(dev, &v_raw).unwrap();

    let page_ids: Vec<u32> = (0..num_pages as u32).collect();
    for p in 0..num_pages {
        per_page
            .spill_page(0, p as u32, &k_buf, &v_buf, (p * QSA_PAGE_TOKENS as usize) as u32, QSA_PAGE_TOKENS)
            .unwrap();
    }
    batched
        .spill_pages_batched(0, &page_ids, &k_buf, &v_buf, 0, QSA_PAGE_TOKENS)
        .unwrap();

    assert_eq!(batched.pages_spilled, num_pages as u64);
    let picked = batched.select_top_k_pages(0, &vec![0.1_f32; 8 * 256], num_pages as u32);
    assert_eq!(picked, page_ids);

    // Fetch every page from both stores and confirm byte-identical DMA into shared Metal memory.
    let mut dst_k = MetalBuffer::empty(dev, total_bytes).unwrap();
    let mut dst_v = MetalBuffer::empty(dev, total_bytes).unwrap();
    batched
        .fetch_pages_into(0, &picked, &mut dst_k, &mut dst_v)
        .unwrap();
    let mut dst2_k = MetalBuffer::empty(dev, total_bytes).unwrap();
    let mut dst2_v = MetalBuffer::empty(dev, total_bytes).unwrap();
    per_page
        .fetch_pages_into(0, &picked, &mut dst2_k, &mut dst2_v)
        .unwrap();
    assert_eq!(unsafe { dst_k.as_slice::<u8>() }, unsafe { dst2_k.as_slice::<u8>() });
    assert_eq!(unsafe { dst_v.as_slice::<u8>() }, unsafe { dst2_v.as_slice::<u8>() });
    assert_eq!(unsafe { dst_k.as_slice::<u8>() }, k_raw.as_slice());
    assert_eq!(unsafe { dst_v.as_slice::<u8>() }, v_raw.as_slice());

    per_page.reset();
    batched.reset();
}

#[test]
fn mrope_system_one_confidence_and_ngram_drafter_invariants() {
    let img = EncodedImage {
        token_count: 4,
        embeddings: vec![0.0; 4 * WIDTH],
        positions: vec![[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]],
    };
    let ids = vec![
        10,
        VISION_START_ID,
        IMAGE_TOKEN_ID,
        IMAGE_TOKEN_ID,
        IMAGE_TOKEN_ID,
        IMAGE_TOKEN_ID,
        VISION_END_ID,
        20,
    ];
    let (pos, delta) = compute_mrope_positions(&ids, &[img]);
    assert_eq!(pos.len(), ids.len() * 4);
    // Token 0 at (0,0,0), VISION_START at (1,1,1), 4 image pads spanning 2..=3, VISION_END at 4, token 7 at 5 -> cur_pos=6, delta=-2
    assert_eq!(&pos[0..4], &[0, 0, 0, 0]);
    assert_eq!(&pos[4..8], &[1, 1, 1, 0]);
    assert_eq!(&pos[24..28], &[4, 4, 4, 0]);
    assert_eq!(delta, -2);

    assert!((choice_confidence(&[0.25, 0.25, 0.25, 0.25]) - 0.0).abs() < 1e-6);
    assert!((choice_confidence(&[0.0, 1.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);
    assert!((score_confidence(&[0.2, 0.2, 0.2, 0.2, 0.2]) - 0.0).abs() < 1e-6);
    assert!((score_confidence(&[0.0, 0.0, 1.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);

    let mut qs = std::collections::BTreeMap::new();
    qs.insert(
        "doc".into(),
        SystemOneQuestion::Choice {
            instructions: Some(serde_json::json!("Classify doc")),
            criteria: [
                ("invoice".into(), serde_json::json!("Invoice")),
                ("receipt".into(), serde_json::json!("Receipt")),
            ]
            .into_iter()
            .collect(),
        },
    );
    qs.insert(
        "ok".into(),
        SystemOneQuestion::Noul {
            instructions: Some(serde_json::json!("Is it valid?")),
            criteria: None,
        },
    );
    let req = SystemOneRequest {
        model: "yowie-2b-systemone".into(),
        state: serde_json::json!("Tax invoice #42"),
        questions: qs,
        images: Vec::new(),
    };
    let (state_txt, prepared) = prepare_request(&req).unwrap();
    let (p_choice, l_choice) = render_systemone_lm_head(&state_txt, &prepared[0]).unwrap();
    assert_eq!(l_choice, vec!["A", "B"]);
    assert!(p_choice.contains("A. invoice: Invoice") && p_choice.contains("B. receipt: Receipt"));
    let (p_noul, l_noul) = render_systemone_lm_head(&state_txt, &prepared[1]).unwrap();
    assert_eq!(l_noul, vec!["No", "Yes"]);
    assert!(p_noul.contains("Answer with ONLY Yes or No."));
    let sm = softmax_logits(&[1000.0, 1002.0, 998.0]);
    assert!((sm.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(sm[1] > 0.86 && sm[0] > sm[2]);

    let history = [10_u32, 20, 30, 40, 50, 60, 10, 20, 30];
    let draft = lookup_ngram_draft_adaptive(&history, 4, 0.8);
    assert_eq!(draft, vec![40, 50, 60, 10]);

    let mut cyc = Vec::new();
    for _ in 0..10 {
        cyc.extend_from_slice(&[7_u32, 8, 9]);
    }
    assert_eq!(detect_degenerate_cycle(&cyc), Some((3, 10)));
    // Paragraph-scale loops (period >> 32) must also be detected: a verbatim
    // block repeated every ~130 tokens is the classic degenerate spiral.
    let block130: Vec<u32> = (0..130).map(|i| 1000 + i as u32).collect();
    let mut para = Vec::new();
    for _ in 0..6 {
        para.extend_from_slice(&block130);
    }
    assert_eq!(detect_degenerate_cycle(&para), Some((130, 6)));
    let block390: Vec<u32> = (0..390).map(|i| 5000 + i as u32).collect();
    let mut para3 = Vec::new();
    for _ in 0..4 {
        para3.extend_from_slice(&block390);
    }
    assert_eq!(detect_degenerate_cycle(&para3), Some((390, 4)));
}

#[test]
fn synthetic_yowie_engine_prefill_decode_score_and_async_handle() {
    if !gpu_available() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("yowie_e2e_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("yowie-synth.bin");
    write_synthetic_lm_artifact(&path, false).unwrap();

    let mut profile = MemoryProfile::for_budget(4 << 30);
    profile.prefill_rows = 128;
    let mut engine = YowieEngine::open_with_profile(&path, profile).unwrap();
    let (pos, delta, resident, ckpts, prefill_rows) = engine.calibration_test_state();
    assert_eq!((pos, delta, resident, ckpts), (0, 0, 0, 0));
    assert_eq!(prefill_rows, 128);
    assert!(!engine.vision_loaded());

    // Verify deterministic greedy decode & scoring consistency.
    let prompt: Vec<u32> = (10..26).collect();
    let scores = engine.score_tokens(&prompt).unwrap();
    assert_eq!(scores.len(), prompt.len());
    let top_token = scores.last().unwrap().top;
    let mut eos_params = SamplingParams::greedy();
    eos_params.eos_tokens = vec![top_token];
    let rep = engine.generate_ids(&prompt, eos_params).unwrap();
    assert_eq!(
        rep.token_ids.last(),
        Some(&top_token),
        "generation must end by EOS, not a token count"
    );

    // Verify KV format switch resizes buffers cleanly.
    engine.set_kv_format(KvFormat::Q8);
    let (geom_q8, cap) = engine.kv_cache_geometry();
    assert_eq!(geom_q8[0].0, cap * KvFormat::Q8.token_bytes());
    engine.set_kv_format(KvFormat::Q4);
    let (geom_q4, cap4) = engine.kv_cache_geometry();
    assert_eq!(geom_q4[0].0, cap4 * KvFormat::Q4.token_bytes());

    // Verify AsyncEngineHandle on Tokio runtime.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let handle = AsyncEngineHandle::open(&path).await.unwrap();
        let st = handle.status().await.unwrap();
        assert!(!st.vision_loaded);
        assert_eq!(st.max_context_tokens, crate::model::MAX_CONTEXT_TOKENS);
        let mut handle_params = SamplingParams::greedy();
        handle_params.eos_tokens = vec![top_token];
        let r = handle
            .generate_ids(prompt, handle_params, None)
            .await
            .unwrap();
        assert_eq!(
            r.token_ids.last(),
            Some(&top_token),
            "generation must end by EOS, not a token count"
        );
    });

    // Verify 1M-context NVMe QSA overflow inside full 24-layer YowieEngine when prompt exceeds hot_kv_capacity!
    let mut nvme_prof = MemoryProfile::for_budget(4 << 30);
    nvme_prof.prefill_rows = 64;
    nvme_prof.hot_kv_capacity = 128;
    let mut nvme_eng = YowieEngine::open_with_profile(&path, nvme_prof).unwrap();
    assert!(!nvme_eng.nvme_spilled());
    let long_prompt: Vec<u32> = (0..192_u32).map(|i| 10 + (i % 50)).collect();
    let nvme_top = nvme_eng
        .score_tokens(&long_prompt)
        .unwrap()
        .last()
        .unwrap()
        .top;
    let mut nvme_params = SamplingParams::greedy();
    nvme_params.eos_tokens = vec![nvme_top];
    let nvme_rep = nvme_eng.generate_ids(&long_prompt, nvme_params).unwrap();
    assert!(
        nvme_eng.nvme_spilled(),
        "prompt exceeding hot_kv_capacity must spill cold KV pages to NVMe"
    );
    assert_eq!(
        nvme_rep.token_ids.last(),
        Some(&nvme_top),
        "generation must end by EOS, not a token count"
    );

    // GDN state is F32 end-to-end, so greedy results must not depend on prefill chunking.
    let chunk_prompt: Vec<u32> = (0..600_u32).map(|i| 10 + (i % 50)).collect();
    let mut chunk_tops = Vec::new();
    let mut chunk_gen = Vec::new();
    for rows in [128usize, 512] {
        let mut prof = MemoryProfile::for_budget(4 << 30);
        prof.prefill_rows = rows;
        let mut eng = YowieEngine::open_with_profile(&path, prof).unwrap();
        let scores = eng.score_tokens(&chunk_prompt).unwrap();
        chunk_tops.push(scores.iter().map(|s| s.top).collect::<Vec<_>>());
        let mut params = SamplingParams::greedy();
        params.max_new_tokens = 8;
        params.eos_tokens = vec![scores.last().unwrap().top];
        chunk_gen.push(eng.generate_ids(&chunk_prompt, params).unwrap().token_ids);
    }
    assert_eq!(
        chunk_tops[0], chunk_tops[1],
        "score tops diverged across prefill_rows"
    );
    assert_eq!(
        chunk_gen[0], chunk_gen[1],
        "greedy ids diverged across prefill_rows"
    );

    // Verify fused single-allocation `unshuffle4_and_untranspose_2d` matches reference bit-for-bit.
    for (rows, cols) in [(64_usize, 128_usize), (137, 251), (256, 512)] {
        let raw: Vec<u8> = (0..rows * cols)
            .map(|i| ((i * 131 + 17) & 0xFF) as u8)
            .collect();
        let expected = transpose_2d_bytes(&byte_shuffle4_encode(&raw), rows, cols);
        let got = unshuffle4_and_untranspose_2d(&raw, rows, cols);
        assert_eq!(
            got, expected,
            "fused unshuffle4+untranspose mismatch for {rows}x{cols}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[expect(unsafe_code)]
fn mtp_pre_fc_concat_and_leviathan_rejection_sampling_invariants() {
    use crate::sampler::Sampler;
    use yowie_metal::sampling::TopKCandidate;

    // 1. GPU vs CPU parity for `mc_mtp_pre_fc_concat` with non-zero input byte offsets and 3 rows.
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().expect("Metal device");
    let dev = ctx.device();
    let lib = ShaderLibrary::new(dev).expect("ShaderLibrary");
    let ops = YowieOps::new(&lib).expect("YowieOps");
    let dim = 2048_usize;
    let rows = 3_usize;
    let eps = 1e-6_f32;
    let emb_pad_rows = 1_usize;
    let hid_pad_rows = 2_usize;

    let mut emb_host = vec![0.0_f32; (rows + emb_pad_rows) * dim];
    let mut hid_host = vec![0.0_f32; (rows + hid_pad_rows) * dim];
    for r in 0..rows {
        for i in 0..dim {
            emb_host[(r + emb_pad_rows) * dim + i] =
                ((r * 37 + i * 13) as f32 * 0.017).sin().mul_add(1.3, -0.1);
            hid_host[(r + hid_pad_rows) * dim + i] =
                ((r * 53 + i * 7) as f32 * 0.023).cos().mul_add(0.9, 0.2);
        }
    }
    let emb_w: Vec<f32> = (0..dim)
        .map(|i| ((i as f32) * 0.011).sin().mul_add(0.25, 1.0))
        .collect();
    let hid_w: Vec<f32> = (0..dim)
        .map(|i| ((i as f32) * 0.019).cos().mul_add(0.30, 1.0))
        .collect();

    let emb_buf = MetalBuffer::from_slice(dev, &emb_host).unwrap();
    let hid_buf = MetalBuffer::from_slice(dev, &hid_host).unwrap();
    let ew_buf = MetalBuffer::from_slice(dev, &emb_w).unwrap();
    let hw_buf = MetalBuffer::from_slice(dev, &hid_w).unwrap();
    let out_buf = MetalBuffer::empty(dev, rows * 2 * dim * 4).unwrap();

    let mut batch = CommandBatch::new(&ctx).unwrap();
    ops.mtp_pre_fc_concat(
        &mut batch,
        (&emb_buf, emb_pad_rows * dim * 4),
        (&hid_buf, hid_pad_rows * dim * 4),
        (&ew_buf, 0),
        (&hw_buf, 0),
        &out_buf,
        dim as u32,
        rows as u32,
        eps,
    );
    batch.commit_and_wait().unwrap();

    let got = unsafe { out_buf.as_slice::<f32>() };
    let mut max_err = 0.0_f32;
    for r in 0..rows {
        let e = &emb_host[(r + emb_pad_rows) * dim..(r + emb_pad_rows + 1) * dim];
        let h = &hid_host[(r + hid_pad_rows) * dim..(r + hid_pad_rows + 1) * dim];
        let e_inv = (e.iter().map(|&v| v * v).sum::<f32>() / (dim as f32) + eps)
            .sqrt()
            .recip();
        let h_inv = (h.iter().map(|&v| v * v).sum::<f32>() / (dim as f32) + eps)
            .sqrt()
            .recip();
        let out_row = &got[r * 2 * dim..(r + 1) * 2 * dim];
        for i in 0..dim {
            let exp_e = e[i] * e_inv * emb_w[i];
            let exp_h = h[i] * h_inv * hid_w[i];
            max_err = max_err.max((out_row[i] - exp_e).abs());
            max_err = max_err.max((out_row[dim + i] - exp_h).abs());
        }
    }
    assert!(
        max_err < 1e-4,
        "mc_mtp_pre_fc_concat max abs error {max_err} >= 1e-4"
    );

    // 2. Exact Leviathan rejection sampling marginal invariance under temp=0.6, top_p=0.95, top_k=20.
    let cand = |token_id: u32, logit: f32| TopKCandidate { token_id, logit };
    let target_cands = vec![
        cand(10, 4.2),
        cand(11, 3.8),
        cand(12, 3.1),
        cand(13, 2.5),
        cand(14, 1.9),
    ];
    // Deliberately skewed draft distribution: includes token 99 (p=0), misses token 14 (q=0).
    let draft_cands = vec![
        cand(11, 4.5),
        cand(10, 3.4),
        cand(99, 3.2),
        cand(12, 2.7),
        cand(13, 2.6),
    ];

    let mut sampler = Sampler::new(SamplingParams::default());
    let target_dist = sampler.distribution(&target_cands);
    let draft_dist = sampler.distribution(&draft_cands);
    let target_map: std::collections::HashMap<u32, f32> = target_dist.iter().copied().collect();
    let draft_map: std::collections::HashMap<u32, f32> = draft_dist.iter().copied().collect();
    let expected_accept: f32 = target_map
        .iter()
        .map(|(id, &p)| p.min(draft_map.get(id).copied().unwrap_or(0.0)))
        .sum();

    let trials = 60_000_usize;
    let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut accepts = 0_usize;
    for _ in 0..trials {
        let (draft_res, q_dist) = sampler.sample_draft_with_dist(&draft_cands);
        let (accepted, final_res) =
            sampler.verify_draft(draft_res.token_id, &q_dist, &target_cands);
        if accepted {
            accepts += 1;
        }
        *counts.entry(final_res.token_id).or_default() += 1;
    }
    assert_eq!(
        counts.get(&99).copied().unwrap_or(0),
        0,
        "zero-probability target token must never be emitted"
    );
    let empirical_accept = (accepts as f32) / (trials as f32);
    assert!(
        (empirical_accept - expected_accept).abs() < 0.015,
        "empirical accept {empirical_accept:.4} vs theory {expected_accept:.4}"
    );
    for (&id, &expected_p) in &target_map {
        let emp_p = (counts.get(&id).copied().unwrap_or(0) as f32) / (trials as f32);
        assert!(
            (emp_p - expected_p).abs() < 0.008,
            "marginal mismatch for token {id}: got {emp_p:.4}, expected {expected_p:.4}"
        );
    }

    // 3. Greedy verify_draft exact-match check.
    let mut greedy = Sampler::new(SamplingParams::greedy());
    let (acc_ok, res_ok) = greedy.verify_draft(10, &[], &target_cands);
    assert!(acc_ok && res_ok.token_id == 10);
    let (acc_no, res_no) = greedy.verify_draft(11, &[], &target_cands);
    assert!(!acc_no && res_no.token_id == 10);
}

#[test]
#[expect(unsafe_code)]
fn int8_matmul_mpp_and_ane_stage_int3_int8_parity() {
    use yowie_metal::ane::{AneKernels, Surface, SurfaceLayout};
    use yowie_metal::projection::Int8Matrix;

    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let shaders = ShaderLibrary::new(ctx.device()).unwrap();
    let proj = ProjectionKernels::new(&shaders).unwrap();
    let ane = AneKernels::new(&shaders).unwrap();
    let dev = ctx.device();

    let (rows, cols) = (72_usize, 128_usize);
    let mut w_i8 = vec![0_i8; rows * cols];
    let mut scales = vec![0.0_f32; rows];
    for r in 0..rows {
        scales[r] = (r as f32).mul_add(0.0003, 0.005);
        for c in 0..cols {
            let v = (((r * 131 + c * 37 + 19) % 251) as u8)
                .cast_signed()
                .wrapping_sub(125);
            w_i8[r * cols + c] = v;
        }
    }
    let w_buf = MetalBuffer::from_slice(dev, &w_i8).unwrap();
    let s_buf = MetalBuffer::from_slice(dev, &scales).unwrap();
    let mat = Int8Matrix {
        weights: &w_buf,
        weights_offset: 0,
        scales: &s_buf,
        scales_offset: 0,
        rows: rows as u32,
        columns: cols as u32,
    };

    // Exercise 1, 2, 3, 4-token 2-SIMD-group kernels AND 24-token MPP dequant+matmul path.
    for tokens in [1_usize, 2, 3, 4, 24] {
        let mut x = vec![0.0_f32; tokens * cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 29 + 7) % 97) as f32 / 48.0 - 1.0;
        }
        let x_buf = MetalBuffer::from_slice(dev, &x).unwrap();
        let y_buf = MetalBuffer::empty(dev, tokens * rows * 4).unwrap();
        let mut batch = CommandBatch::new(&ctx).unwrap();
        proj.int8_matmul(&mut batch, mat, &x_buf, &y_buf, tokens as u32)
            .unwrap();
        batch.commit_and_wait().unwrap();
        let got = unsafe { y_buf.as_slice::<f32>() };
        let mut max_err = 0.0_f32;
        for t in 0..tokens {
            for r in 0..rows {
                let mut acc = 0.0_f64;
                for c in 0..cols {
                    acc = f64::from(w_i8[r * cols + c]).mul_add(f64::from(x[t * cols + c]), acc);
                }
                let expected = (acc * f64::from(scales[r])) as f32;
                let err = (got[t * rows + r] - expected).abs();
                max_err = max_err.max(err);
            }
        }
        let tol = if tokens >= 16 { 0.03 } else { 1e-4 };
        assert!(
            max_err < tol,
            "int8_matmul tokens={tokens} max_err={max_err:.6} >= {tol}"
        );
    }

    // Verify `stage_int8_half` exact fp16 dequantization.
    let s8_layout = SurfaceLayout::new(rows as u32, cols as u32, true);
    let s8_out = Surface::new(&ctx, s8_layout).unwrap();
    let mut batch = CommandBatch::new(&ctx).unwrap();
    ane.stage_int8_half(&mut batch, mat, &s8_out).unwrap();
    batch.commit_and_wait().unwrap();
    let stride_h = s8_out.layout().stride / 2;
    let out_h = unsafe { s8_out.buffer().as_slice::<half::f16>() };
    for r in 0..rows {
        for c in 0..cols {
            let expected = f32::from(w_i8[r * cols + c]) * scales[r];
            let got = out_h[r * stride_h + c].to_f32();
            assert!(
                (got - expected).abs() < 5e-3,
                "stage_int8_half ({r},{c}): got {got} vs expected {expected}"
            );
        }
    }

    // Verify `stage_int3` per-row int8 + fp16 scale staging (Vision ANE MLP).
    let mut w_f32 = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            w_f32[r * cols + c] = (((r * 17 + c * 41) % 89) as f32 - 44.0) * 0.015;
        }
    }
    let (codes, groups) = quantize_matrix_int3_g64(&w_f32, rows, cols, None);
    let c_buf = MetalBuffer::from_slice(dev, &codes).unwrap();
    let g_buf = MetalBuffer::from_slice(dev, &groups).unwrap();
    let m3 = Int3Matrix {
        codes: &c_buf,
        codes_offset: 0,
        groups: &g_buf,
        groups_offset: 0,
        rows: rows as u32,
        columns: cols as u32,
    };
    let s3_w = Surface::new(&ctx, SurfaceLayout::new(rows as u32, cols as u32, false)).unwrap();
    let s3_s = Surface::new(&ctx, SurfaceLayout::new(rows as u32, 1, true)).unwrap();
    let mut batch = CommandBatch::new(&ctx).unwrap();
    ane.stage_int3(&mut batch, m3, &s3_w, &s3_s).unwrap();
    batch.commit_and_wait().unwrap();
    let w_stride = s3_w.layout().stride;
    let s_stride = s3_s.layout().stride / 2;
    let staged_w = unsafe { s3_w.buffer().as_slice::<i8>() };
    let staged_s = unsafe { s3_s.buffer().as_slice::<half::f16>() };
    let row_c = (cols / 64) * yowie_metal::projection::INT3_GROUP_BYTES;
    let row_g = (cols / 64) * 4;
    for r in 0..rows {
        let row_ref = dequantize_int3_g64_row(
            &codes[r * row_c..(r + 1) * row_c],
            &groups[r * row_g..(r + 1) * row_g],
            cols,
        );
        let row_sc = staged_s[r * s_stride].to_f32() / 128.0;
        let mut max_e = 0.0_f32;
        for c in 0..cols {
            let got = f32::from(staged_w[r * w_stride + c]) * row_sc;
            max_e = max_e.max((got - row_ref[c]).abs());
        }
        assert!(max_e < 0.02, "stage_int3 row {r} max_e={max_e:.5}");
    }
}

/// Chunked prefill (32+32+32, state carried chunk-to-chunk) must match one
/// whole 96-token `mc_gdn_rows_4` run bitwise. Regression guard: a recurrence
/// layout bug once dropped 7/8 of state rows and no test caught it.
#[test]
#[expect(unsafe_code)]
fn gdn_recurrence_chunked_prefill_matches_whole_run() {
    const TOKENS: usize = 96;
    const HEADS: usize = 16;
    const DIM: usize = 128;
    const ROWS: usize = HEADS * DIM; // 2048 state rows / output cols per token
    const COLS: usize = 6144; // q(2048) + k(2048) + v(2048)
    if !gpu_available() {
        return;
    }
    let ctx = MetalContext::new().unwrap();
    let shaders = ShaderLibrary::new(ctx.device()).expect("shaders");
    let ops = YowieOps::new(&shaders).unwrap();
    let dev = ctx.device();
    let mut seed = 0x9e37_79b9_u64;
    let mut qkv: Vec<f32> = (0..TOKENS * COLS).map(|_| lcg(&mut seed) * 0.1).collect();
    // Distinct value per (token, v-row) so a dropped row cannot pass accidentally.
    for t in 0..TOKENS {
        for r in 0..ROWS {
            qkv[t * COLS + 4096 + r] = ((t * ROWS + r) % 997) as f32 / 997.0 - 0.5;
        }
    }
    let mut decay: Vec<f32> = (0..TOKENS * HEADS)
        .map(|_| 0.5_f32.mul_add(lcg(&mut seed), 0.5))
        .collect();
    for i in (0..decay.len()).step_by(97) {
        decay[i] = 0.001; // near-zero decay
    }
    let beta: Vec<f32> = (0..TOKENS * HEADS)
        .map(|_| 0.5_f32.mul_add(lcg(&mut seed), 0.5))
        .collect();
    let init: Vec<f32> = (0..HEADS * DIM * DIM)
        .map(|_| lcg(&mut seed) * 0.05)
        .collect();

    let sentinel_out = |dev: &_, n: usize| {
        let mut b = MetalBuffer::empty(dev, n * 4).unwrap();
        unsafe { b.as_mut_slice::<f32>().fill(f32::NAN) };
        b
    };
    let run = |qkv_b: &MetalBuffer,
               decay_b: &MetalBuffer,
               beta_b: &MetalBuffer,
               init_b: &MetalBuffer,
               final_b: &MetalBuffer,
               out_b: &MetalBuffer,
               tokens: u32| {
        let mut batch = CommandBatch::new(&ctx).unwrap();
        ops.gdn_recurrence(
            &mut batch, qkv_b, decay_b, beta_b, init_b, final_b, out_b, tokens, tokens,
        );
        batch.commit_and_wait().unwrap();
    };

    // Whole run.
    let qkv_b = MetalBuffer::from_slice(dev, &qkv).unwrap();
    let decay_b = MetalBuffer::from_slice(dev, &decay).unwrap();
    let beta_b = MetalBuffer::from_slice(dev, &beta).unwrap();
    let init_b = MetalBuffer::from_slice(dev, &init).unwrap();
    let whole_final = MetalBuffer::empty(dev, init.len() * 4).unwrap();
    let whole_out = sentinel_out(dev, TOKENS * ROWS);
    run(
        &qkv_b,
        &decay_b,
        &beta_b,
        &init_b,
        &whole_final,
        &whole_out,
        TOKENS as u32,
    );

    // Chunked: 32+32+32, each chunk's final_state feeds the next as initial_state.
    let mut chunk_outs = Vec::new();
    let mut state = &init_b;
    let mut chunk_finals: Vec<MetalBuffer> = Vec::new();
    for chunk in 0..3 {
        let at = chunk * 32;
        let q = MetalBuffer::from_slice(dev, &qkv[at * COLS..(at + 32) * COLS]).unwrap();
        let d = MetalBuffer::from_slice(dev, &decay[at * HEADS..(at + 32) * HEADS]).unwrap();
        let bt = MetalBuffer::from_slice(dev, &beta[at * HEADS..(at + 32) * HEADS]).unwrap();
        let fin = MetalBuffer::empty(dev, init.len() * 4).unwrap();
        let out = sentinel_out(dev, 32 * ROWS);
        run(&q, &d, &bt, state, &fin, &out, 32);
        chunk_outs.push(out);
        chunk_finals.push(fin);
        state = chunk_finals.last().unwrap();
    }

    let whole: &[f32] = unsafe { whole_out.as_slice() };
    // Every one of the 2048 rows x 96 tokens was written (sentinel fully overwritten).
    assert!(
        whole.iter().all(|v| v.is_finite()),
        "whole run left unwritten output rows"
    );
    let chunked: Vec<f32> = chunk_outs
        .iter()
        .flat_map(|b| unsafe { b.as_slice::<f32>() }.iter().copied())
        .collect();
    assert!(
        chunked.iter().all(|v| v.is_finite()),
        "chunked run left unwritten output rows"
    );
    assert_eq!(chunked, whole, "chunked outputs diverge from whole run");
    let chunked_final: &[f32] = unsafe { chunk_finals.last().unwrap().as_slice() };
    let whole_final_s: &[f32] = unsafe { whole_final.as_slice() };
    assert_eq!(
        chunked_final, whole_final_s,
        "chunked final state diverges from whole run"
    );
}

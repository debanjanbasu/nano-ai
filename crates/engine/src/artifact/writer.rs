use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use yowie_metal::projection::INT3_GROUP_BYTES;
use sha2::{Digest as _, Sha256};

use crate::Error;

use super::header::{validate_tensor_bounds, validate_writer_header};
use super::payload::encode_payload;
use super::{
    ArtifactHeader, METAL_PAGE, PRGRN_MAGIC, RegionDescriptor, TensorDescriptor, TensorDtype, hex,
};

/// Monotonic suffix so writers never share (or follow a symlink at) a temp file.
static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Create a uniquely-named temp sibling of `path` with `create_new` (never follows
/// a pre-planted symlink), retrying with the next counter value on collision.
fn create_tmp_file(path: &Path) -> std::io::Result<(File, std::path::PathBuf)> {
    loop {
        let tmp_path = path.with_extension(format!(
            "tmp.{}.{}",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((file, tmp_path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
}

/// Best-effort fsync of `path`'s parent directory so a rename into it is durable.
fn sync_parent_dir(path: &Path) {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
        && let Ok(dir) = File::open(parent)
    {
        let _ = dir.sync_all();
    }
}

/// Atomically write `magic`, `header` and the stored payload `body` to `path`; returns the file size.
/// The temp file is fsynced before the rename and the parent directory after it, so a
/// crash can never leave a truncated artifact at `path`.
fn write_artifact(
    path: &Path,
    magic: [u8; 8],
    header: &ArtifactHeader,
    body: &[u8],
) -> crate::Result<usize> {
    validate_writer_header(header)?;
    let header_bytes = serde_json::to_vec(header)?;
    let payload_start = (16 + header_bytes.len()).div_ceil(METAL_PAGE) * METAL_PAGE;
    let (mut out, tmp_path) = create_tmp_file(path)?;
    let written = (|| -> crate::Result<()> {
        out.write_all(&magic)?;
        out.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        out.write_all(&header_bytes)?;
        out.write_all(&vec![b' '; payload_start - 16 - header_bytes.len()])?;
        out.write_all(body)?;
        out.flush()?;
        out.sync_all()?;
        Ok(())
    })();
    drop(out);
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }
    match std::fs::rename(&tmp_path, path) {
        Ok(()) => {
            sync_parent_dir(path);
            Ok(payload_start + body.len())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_path);
            Err(e.into())
        }
    }
}

/// One uncompressed region input for `write_yowie_artifact`.
pub struct RegionInput {
    pub name: String,
    pub tensors: BTreeMap<String, TensorDescriptor>,
    /// 16-KiB-aligned canonical Metal payload bytes.
    pub payload: Vec<u8>,
}

/// Write a single unified `PRGRN\0\0\x02` file containing embedded compact tokenizer bytes +
/// independently `zstd_col_delta`-compressed regions (`"lm"`, `"aux"`, `"vision"`).
///
/// Pass `zstd_level = 22` for maximum compression (`0` for uncompressed raw regions).
pub fn write_yowie_artifact(
    path: &Path,
    config: serde_json::Value,
    tokenizer_bin: &[u8],
    regions: Vec<RegionInput>,
    zstd_level: i32,
) -> crate::Result<usize> {
    let mut body = Vec::<u8>::new();
    let tokenizer_offset = 0_u64;
    let tokenizer_length = tokenizer_bin.len() as u64;
    body.extend_from_slice(tokenizer_bin);

    let mut region_map = BTreeMap::<String, RegionDescriptor>::new();
    for mut reg in regions {
        let rem = reg.payload.len() % METAL_PAGE;
        if rem != 0 {
            reg.payload
                .resize(reg.payload.len() + (METAL_PAGE - rem), 0);
        }
        let payload_len = reg.payload.len() as u64;
        let sha_hex = hex(Sha256::digest(&reg.payload).as_slice());

        // Align uncompressed regions to 16 KiB so they can be mmap'd directly without copy.
        if zstd_level <= 0 {
            let pad = body.len() % METAL_PAGE;
            if pad != 0 {
                body.resize(body.len() + (METAL_PAGE - pad), 0);
            }
        }
        let body_offset = body.len() as u64;
        let mut temp_hdr = ArtifactHeader {
            format: "yowie-2b".into(),
            version: 2,
            config: serde_json::Value::Null,
            tensors: reg.tensors.clone(),
            payload_length: payload_len,
            payload_sha256: sha_hex.clone(),
            compression: None,
            zstd_dict_length: 0,
            zstd_frame_bytes: 0,
            zstd_frames: Vec::new(),
            tokenizer_offset: 0,
            tokenizer_length: 0,
            regions: BTreeMap::new(),
        };
        let payload_len_usize = usize::try_from(payload_len).map_err(|_| {
            Error::InvalidFormat("region payload length does not fit in usize".into())
        })?;
        validate_tensor_bounds(&temp_hdr, payload_len_usize)?;
        let stored = if zstd_level > 0 {
            encode_payload(&mut temp_hdr, reg.payload, zstd_level)?
        } else {
            reg.payload
        };
        let body_length = stored.len() as u64;
        body.extend_from_slice(&stored);
        region_map.insert(
            reg.name,
            RegionDescriptor {
                tensors: reg.tensors,
                body_offset,
                body_length,
                payload_length: payload_len,
                payload_sha256: sha_hex,
                compression: temp_hdr.compression,
                zstd_frame_bytes: temp_hdr.zstd_frame_bytes,
                zstd_frames: temp_hdr.zstd_frames,
            },
        );
    }

    let header = ArtifactHeader {
        format: "yowie-2b".into(),
        version: 2,
        config,
        tensors: BTreeMap::new(),
        payload_length: 0,
        payload_sha256: String::new(),
        compression: if zstd_level > 0 {
            Some("zstd_col_delta".into())
        } else {
            None
        },
        zstd_dict_length: 0,
        zstd_frame_bytes: 0,
        zstd_frames: Vec::new(),
        tokenizer_offset,
        tokenizer_length,
        regions: region_map,
    };
    write_artifact(path, PRGRN_MAGIC, &header, &body)
}

/// Write a synthetic 24-layer `yowie-2b` (`PRGRN\0\0\x02`) artifact for benchmarks and tests,
/// returning the total file size in bytes.
pub fn write_synthetic_lm_artifact(path: &Path, compress: bool) -> crate::Result<usize> {
    use crate::model::{FFN, LAYERS, VOCAB, WIDTH};

    fn align256(buf: &mut Vec<u8>) {
        let rem = buf.len() % 256;
        if rem != 0 {
            buf.resize(buf.len() + (256 - rem), 0);
        }
    }

    let mut payload = Vec::<u8>::new();
    let mut tensors = BTreeMap::<String, TensorDescriptor>::new();

    let add_int3 = |payload: &mut Vec<u8>,
                    tensors: &mut BTreeMap<String, TensorDescriptor>,
                    name: &str,
                    rows: usize,
                    cols: usize,
                    rotated: bool| {
        align256(payload);
        let offset = payload.len();
        let codes_len = rows * (cols / 64) * INT3_GROUP_BYTES;
        payload.resize(offset + codes_len, 0x55);
        align256(payload);
        let aux_offset = payload.len();
        let aux_len = rows * (cols / 64) * 4;
        payload.resize(aux_offset + aux_len, 0);
        tensors.insert(
            name.to_owned(),
            TensorDescriptor {
                dtype: TensorDtype::Int3G64,
                shape: [rows, cols],
                offset,
                length: codes_len,
                aux_offset,
                aux_length: aux_len,
                rotated,
                delta_from: None,
            },
        );
    };
    let add_int4 = |payload: &mut Vec<u8>,
                    tensors: &mut BTreeMap<String, TensorDescriptor>,
                    name: &str,
                    rows: usize,
                    cols: usize| {
        align256(payload);
        let offset = payload.len();
        let codes_len = rows * (cols / 2);
        payload.resize(offset + codes_len, 0x88);
        for (idx, b) in payload[offset..offset + codes_len.min(16_384)]
            .iter_mut()
            .enumerate()
        {
            *b = 0x70 | (((idx * 13 + cols) & 0x03) as u8);
        }
        align256(payload);
        let aux_offset = payload.len();
        let aux_len = rows * (cols / 64) * 4;
        payload.resize(aux_offset + aux_len, 0);
        tensors.insert(
            name.to_owned(),
            TensorDescriptor {
                dtype: TensorDtype::Int4G64,
                shape: [rows, cols],
                offset,
                length: codes_len,
                aux_offset,
                aux_length: aux_len,
                rotated: false,
                delta_from: None,
            },
        );
    };
    let add_bf16 = |payload: &mut Vec<u8>,
                    tensors: &mut BTreeMap<String, TensorDescriptor>,
                    name: &str,
                    rows: usize,
                    cols: usize| {
        align256(payload);
        let offset = payload.len();
        let bytes = rows * cols * 2;
        payload.resize(offset + bytes, 0);
        tensors.insert(
            name.to_owned(),
            TensorDescriptor {
                dtype: TensorDtype::Bf16,
                shape: [rows, cols],
                offset,
                length: bytes,
                aux_offset: 0,
                aux_length: 0,
                rotated: false,
                delta_from: None,
            },
        );
    };
    let add_f32 = |payload: &mut Vec<u8>,
                   tensors: &mut BTreeMap<String, TensorDescriptor>,
                   name: &str,
                   elements: usize,
                   val: f32| {
        align256(payload);
        let offset = payload.len();
        let bytes = elements * 4;
        for _ in 0..elements {
            payload.extend_from_slice(&val.to_le_bytes());
        }
        tensors.insert(
            name.to_owned(),
            TensorDescriptor {
                dtype: TensorDtype::F32,
                shape: [1, elements],
                offset,
                length: bytes,
                aux_offset: 0,
                aux_length: 0,
                rotated: false,
                delta_from: None,
            },
        );
    };

    add_int3(
        &mut payload,
        &mut tensors,
        "model.language_model.embed_tokens.weight",
        VOCAB,
        WIDTH,
        false,
    );
    if let Some(emb) = tensors
        .get("model.language_model.embed_tokens.weight")
        .cloned()
    {
        tensors.insert("lm_head.weight".into(), emb);
    }
    add_f32(
        &mut payload,
        &mut tensors,
        "model.language_model.norm.weight",
        WIDTH,
        1.0,
    );

    for layer in 0..LAYERS {
        let p = format!("model.language_model.layers.{layer}");
        add_f32(
            &mut payload,
            &mut tensors,
            &format!("{p}.input_layernorm.weight"),
            WIDTH,
            1.0,
        );
        add_f32(
            &mut payload,
            &mut tensors,
            &format!("{p}.post_attention_layernorm.weight"),
            WIDTH,
            1.0,
        );
        add_int3(
            &mut payload,
            &mut tensors,
            &format!("{p}.mlp.gate_proj.weight"),
            FFN,
            WIDTH,
            false,
        );
        add_int3(
            &mut payload,
            &mut tensors,
            &format!("{p}.mlp.up_proj.weight"),
            FFN,
            WIDTH,
            false,
        );
        add_int3(
            &mut payload,
            &mut tensors,
            &format!("{p}.mlp.down_proj.weight"),
            WIDTH,
            FFN,
            false,
        );
        if layer % 4 == 3 {
            add_int4(
                &mut payload,
                &mut tensors,
                &format!("{p}.self_attn.q_proj.weight"),
                4096,
                WIDTH,
            );
            add_int4(
                &mut payload,
                &mut tensors,
                &format!("{p}.self_attn.k_proj.weight"),
                512,
                WIDTH,
            );
            add_int4(
                &mut payload,
                &mut tensors,
                &format!("{p}.self_attn.v_proj.weight"),
                512,
                WIDTH,
            );
            add_int4(
                &mut payload,
                &mut tensors,
                &format!("{p}.self_attn.o_proj.weight"),
                WIDTH,
                2048,
            );
            add_f32(
                &mut payload,
                &mut tensors,
                &format!("{p}.self_attn.q_norm.weight"),
                256,
                1.0,
            );
            add_f32(
                &mut payload,
                &mut tensors,
                &format!("{p}.self_attn.k_norm.weight"),
                256,
                1.0,
            );
        } else {
            add_int4(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.in_proj_qkv.weight"),
                6144,
                WIDTH,
            );
            add_int4(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.in_proj_z.weight"),
                2048,
                WIDTH,
            );
            add_bf16(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.in_proj_a.weight"),
                16,
                WIDTH,
            );
            add_bf16(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.in_proj_b.weight"),
                16,
                WIDTH,
            );
            add_int4(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.out_proj.weight"),
                WIDTH,
                2048,
            );
            add_f32(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.conv1d.weight"),
                6144 * 4,
                0.01,
            );
            add_f32(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.A_log"),
                16,
                -2.0,
            );
            add_f32(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.dt_bias"),
                16,
                -1.0,
            );
            add_f32(
                &mut payload,
                &mut tensors,
                &format!("{p}.linear_attn.norm.weight"),
                128,
                1.0,
            );
        }
    }
    write_yowie_artifact(
        path,
        serde_json::json!({"hidden_size": WIDTH, "intermediate_size": FFN, "num_layers": LAYERS, "vocab_size": VOCAB}),
        &[],
        vec![RegionInput {
            name: "lm".into(),
            tensors,
            payload,
        }],
        if compress { 3 } else { 0 },
    )
}

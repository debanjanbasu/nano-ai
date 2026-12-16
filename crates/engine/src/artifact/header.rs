use std::path::Path;

use yowie_metal::projection::INT3_GROUP_BYTES;
use sha2::{Digest as _, Sha256};

use crate::Error;

use super::mapped::MappedArtifact;
use super::{ArtifactHeader, METAL_PAGE, TensorDescriptor, TensorDtype, hex};

/// Read magic, JSON header and payload start (16-KiB aligned) from an artifact file mapping.
pub(super) fn parse_header(
    map: &[u8],
    path: &Path,
) -> crate::Result<([u8; 8], ArtifactHeader, usize)> {
    let (Some(magic), Some(len_bytes)) = (map.first_chunk::<8>(), map.get(8..16)) else {
        return Err(Error::InvalidFormat(format!(
            "{}: truncated artifact",
            path.display()
        )));
    };
    let header_len = u64::from_le_bytes(
        len_bytes
            .try_into()
            .map_err(|_| Error::InvalidFormat("header length slice".into()))?,
    );
    let header_len = usize::try_from(header_len)
        .map_err(|_| Error::InvalidFormat("header length does not fit in usize".into()))?;
    let header_end = 16_usize
        .checked_add(header_len)
        .ok_or_else(|| Error::InvalidFormat("header length overflows".into()))?;
    let payload_start = header_end
        .checked_add(METAL_PAGE - 1)
        .map(|v| v / METAL_PAGE * METAL_PAGE)
        .ok_or_else(|| Error::InvalidFormat("payload start overflows".into()))?;
    if payload_start > map.len() {
        return Err(Error::InvalidFormat("header exceeds file length".into()));
    }
    let header: ArtifactHeader = serde_json::from_slice(&map[16..header_end])?;
    Ok((*magic, header, payload_start))
}

/// Expected primary/aux byte lengths for a tensor descriptor, mirroring exactly what the
/// writers in `convert.rs::push_raw` and `quant.rs::quantize_matrix_*_g64` emit for each dtype:
///
/// - `Int4G64`: codes `rows * div_ceil(cols, 64) * 32` (= `rows * cols / 2` when aligned), aux `rows * groups * 4`
/// - `Int3G64`: codes `rows * div_ceil(cols, 64) * INT3_GROUP_BYTES` (24), aux `rows * groups * 4`
/// - `Ptq1`: `rows * (cols / 128) * 28`, no aux
/// - `Int8Row`: `rows * cols`, aux `rows * 4`
/// - `Bf16`: `rows * cols * 2`
/// - `F32`: `rows * cols * 4`
fn expected_tensor_bytes(desc: &TensorDescriptor) -> Option<(usize, usize)> {
    let [rows, cols] = desc.shape;
    let mul = |a: usize, b: usize| a.checked_mul(b);
    if matches!(desc.dtype, TensorDtype::Int4G64 | TensorDtype::Int3G64) && cols % 2 != 0 {
        return None;
    }
    match desc.dtype {
        TensorDtype::Int4G64 => {
            let groups = cols.div_ceil(64);
            Some((mul(mul(rows, groups)?, 32)?, mul(mul(rows, groups)?, 4)?))
        }
        TensorDtype::Int3G64 => {
            let groups = cols.div_ceil(64);
            Some((
                mul(mul(rows, groups)?, INT3_GROUP_BYTES)?,
                mul(mul(rows, groups)?, 4)?,
            ))
        }
        TensorDtype::Ptq1 => Some((mul(mul(rows, cols / 128)?, 28)?, 0)),
        TensorDtype::Int8Row => Some((mul(rows, cols)?, mul(rows, 4)?)),
        TensorDtype::Bf16 => Some((mul(mul(rows, cols)?, 2)?, 0)),
        TensorDtype::F32 => Some((mul(mul(rows, cols)?, 4)?, 0)),
    }
}

/// Validate one descriptor's internal consistency.
///
/// Non-zero shape dimensions and `length`/`aux_length` matching the byte sizes
/// implied by its dtype and shape (see `expected_tensor_bytes`). Called for every
/// tensor at artifact open and at write time, so a corrupt or mismatched
/// descriptor never reaches GPU dispatch.
pub fn validate_tensor_descriptor(name: &str, desc: &TensorDescriptor) -> crate::Result<()> {
    if desc.shape.contains(&0) {
        return Err(Error::InvalidFormat(format!(
            "tensor {name} has a zero-sized dimension"
        )));
    }
    let (expected_len, expected_aux) = expected_tensor_bytes(desc)
        .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} size overflows usize")))?;
    if desc.length != expected_len {
        return Err(Error::InvalidFormat(format!(
            "tensor {name} length {} does not match {:?} shape {:?} (expected {expected_len})",
            desc.length, desc.dtype, desc.shape
        )));
    }
    if desc.aux_length != expected_aux {
        return Err(Error::InvalidFormat(format!(
            "tensor {name} aux length {} does not match {:?} shape {:?} (expected {expected_aux})",
            desc.aux_length, desc.dtype, desc.shape
        )));
    }
    Ok(())
}

/// Read an `F32`/`BF16` tensor (`[rows, cols]`) into floats, validating the descriptor,
/// bounds, and dtype. `label` prefixes error messages (e.g. `"aux"`, `"MGVB"`).
pub fn read_f32_tensor(
    artifact: &MappedArtifact,
    name: &str,
    label: &str,
) -> crate::Result<Vec<f32>> {
    let d = artifact.descriptor(name)?;
    validate_tensor_descriptor(name, d)?;
    let elem_size = match d.dtype {
        TensorDtype::F32 => 4_usize,
        TensorDtype::Bf16 => 2,
        _ => {
            return Err(Error::InvalidFormat(format!(
                "{label} tensor {name} must be F32 or BF16"
            )));
        }
    };
    let n = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
        Error::InvalidFormat(format!("{label} tensor {name} shape product overflows"))
    })?;
    let expected_bytes = n.checked_mul(elem_size).ok_or_else(|| {
        Error::InvalidFormat(format!("{label} tensor {name} byte size overflows"))
    })?;
    let end = d
        .offset
        .checked_add(d.length)
        .ok_or_else(|| Error::InvalidFormat(format!("{label} tensor {name} range overflows")))?;
    #[expect(unsafe_code)]
    let bytes = unsafe {
        artifact
            .payload_buffer
            .as_slice::<u8>()
            .get(d.offset..end)
            .ok_or_else(|| {
                Error::InvalidFormat(format!("{label} tensor {name} out of payload bounds"))
            })?
    };
    if bytes.len() != expected_bytes {
        return Err(Error::InvalidFormat(format!(
            "{label} tensor {name} holds {} bytes, expected {expected_bytes} for shape {:?}",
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

/// Validate `desc` against the shape the model geometry requires for `name`, plus
/// the internal consistency checks of [`validate_tensor_descriptor`].
pub fn validate_tensor_shape(
    name: &str,
    desc: &TensorDescriptor,
    expected: [usize; 2],
) -> crate::Result<()> {
    validate_tensor_descriptor(name, desc)?;
    if desc.shape != expected {
        return Err(Error::InvalidFormat(format!(
            "tensor {name} shape {:?} does not match expected model shape {expected:?}",
            desc.shape
        )));
    }
    Ok(())
}

/// Validate every `(name, expected_shape)` pair against a header's tensor table.
///
/// Entries not listed are not shape-checked (they still get the open-time bounds
/// checks); a listed name missing from the header is an error.
pub fn validate_expected_shapes(
    header: &ArtifactHeader,
    expected: &[(&str, [usize; 2])],
) -> crate::Result<()> {
    for &(name, shape) in expected {
        let desc = header
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidFormat(format!("missing tensor {name:?}")))?;
        validate_tensor_shape(name, desc, shape)?;
    }
    Ok(())
}

/// Writer-time validation: every tensor/region descriptor must agree with its
/// dtype/shape-implied byte sizes (aux included) and lie inside its payload, so a
/// mismatched aux can never be persisted as a silently "successful" artifact.
pub(super) fn validate_writer_header(header: &ArtifactHeader) -> crate::Result<()> {
    if !header.tensors.is_empty() {
        let payload_len = usize::try_from(header.payload_length)
            .map_err(|_| Error::InvalidFormat("payload length does not fit in usize".into()))?;
        validate_tensor_bounds(header, payload_len)?;
    }
    for region in header.regions.values() {
        let payload_len = usize::try_from(region.payload_length).map_err(|_| {
            Error::InvalidFormat("region payload length does not fit in usize".into())
        })?;
        for (name, desc) in &region.tensors {
            validate_tensor_descriptor(name, desc)?;
            let out_of_bounds = |offset: usize, length: usize| {
                offset
                    .checked_add(length)
                    .is_none_or(|end| end > payload_len)
            };
            if out_of_bounds(desc.offset, desc.length)
                || (desc.aux_length > 0 && out_of_bounds(desc.aux_offset, desc.aux_length))
            {
                return Err(Error::InvalidFormat(format!(
                    "tensor {name} out of payload bounds"
                )));
            }
        }
    }
    Ok(())
}

/// Check every tensor's primary and aux byte ranges against the payload length, and verify
/// each tensor's `length`/`aux_length` match the byte sizes implied by its dtype and shape.
pub(super) fn validate_tensor_bounds(
    header: &ArtifactHeader,
    payload_len: usize,
) -> crate::Result<()> {
    for (name, desc) in &header.tensors {
        validate_tensor_descriptor(name, desc)?;
        let out_of_bounds = |offset: usize, length: usize| {
            offset
                .checked_add(length)
                .is_none_or(|end| end > payload_len)
        };
        if out_of_bounds(desc.offset, desc.length)
            || (desc.aux_length > 0 && out_of_bounds(desc.aux_offset, desc.aux_length))
        {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} out of payload bounds"
            )));
        }
        let (expected_len, expected_aux) = expected_tensor_bytes(desc)
            .ok_or_else(|| Error::InvalidFormat(format!("tensor {name} size overflows usize")))?;
        if desc.length != expected_len {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} length {} does not match {:?} shape {:?} (expected {expected_len})",
                desc.length, desc.dtype, desc.shape
            )));
        }
        if desc.aux_length != expected_aux {
            return Err(Error::InvalidFormat(format!(
                "tensor {name} aux length {} does not match {:?} shape {:?} (expected {expected_aux})",
                desc.aux_length, desc.dtype, desc.shape
            )));
        }
    }
    Ok(())
}

/// Verify the payload bytes against `sha_hex` (the `payload_sha256` recorded at pack time).
/// A non-empty hash that does not match returns [`Error::InvalidFormat`]. An empty hash (legacy
/// artifacts written without one) is accepted.
///
/// Verifying hashes the payload, one full pass over the bytes — that cost is unavoidable.
pub(super) fn verify_sha256(
    sha_hex: &str,
    bytes: &[u8],
    expected_len: usize,
    context: &str,
) -> crate::Result<()> {
    if sha_hex.is_empty() {
        return Ok(());
    }
    let payload = &bytes[..expected_len.min(bytes.len())];
    let actual = hex(Sha256::digest(payload).as_slice());
    if actual != sha_hex {
        return Err(Error::InvalidFormat(format!(
            "{context} payload sha256 mismatch (expected {sha_hex}, got {actual})"
        )));
    }
    Ok(())
}

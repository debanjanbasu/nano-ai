use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

use memmap2::{Mmap, MmapMut};
use yowie_metal::buffer::MetalBuffer;
use yowie_metal::context::MetalContext;
use yowie_metal::projection::{
    AnyMatrix, Bf16Matrix, Int3Matrix, Int4Matrix, Int8Matrix, Ptq1Matrix,
};

use crate::Error;

use super::header::{
    parse_header, validate_tensor_bounds, validate_tensor_descriptor, verify_sha256,
};
use super::payload::decode_payload;
use super::{
    ArtifactHeader, METAL_PAGE, MatrixFormat, MatrixHandle, TensorDescriptor, TensorDtype,
};

#[derive(Clone)]
pub struct MappedArtifact {
    map: Arc<Mmap>,
    /// Shared with every `MappedArtifact::clone()` (`VisionEncoder`, `LoraAdapter`): cloning
    /// avoids copying the tensor table and JSON config.
    pub header: Arc<ArtifactHeader>,
    pub payload_buffer: MetalBuffer,
}

impl MappedArtifact {
    /// Open an artifact and expose its 16-KiB-aligned payload to Metal without copies:
    /// raw payloads stay file-backed; compressed ones are decoded on every core into anonymous
    /// memory (no on-disk cache).
    ///
    /// When the artifact records a `payload_sha256`, opening hashes the whole payload once to
    /// verify it — that pass is unavoidable for the guarantee.
    #[expect(unsafe_code)]
    pub fn open(ctx: &MetalContext, path: &Path, expected_magic: [u8; 8]) -> crate::Result<Self> {
        let file = File::open(path)?;
        let file_map = unsafe { Mmap::map(&file)? };
        drop(file);
        let (magic, header, file_payload_start) = parse_header(&file_map, path)?;
        if magic != expected_magic {
            return Err(Error::InvalidFormat(format!(
                "{}: bad magic",
                path.display()
            )));
        }
        let expected_len = usize::try_from(header.payload_length)
            .map_err(|_| Error::InvalidFormat("payload length does not fit in usize".into()))?;
        if !expected_len.is_multiple_of(METAL_PAGE) {
            return Err(Error::InvalidFormat(
                "payload length is not 16-KiB page aligned".into(),
            ));
        }
        if expected_len > isize::MAX as usize {
            return Err(Error::InvalidFormat(
                "payload length exceeds mappable size".into(),
            ));
        }
        validate_tensor_bounds(&header, expected_len)?;

        let (map, payload_start) = if header.compression.is_some() {
            let mut decoded = MmapMut::map_anon(expected_len)?;
            decode_payload(&header, &file_map[file_payload_start..], &mut decoded)?;
            verify_sha256(&header.payload_sha256, &decoded, expected_len, "payload")?;
            drop(file_map);
            (Arc::new(decoded.make_read_only()?), 0_usize)
        } else {
            let payload_len = file_map
                .len()
                .checked_sub(file_payload_start)
                .ok_or_else(|| Error::InvalidFormat("payload start exceeds file length".into()))?;
            if payload_len != expected_len {
                return Err(Error::InvalidFormat(format!(
                    "payload length mismatch: file has {payload_len}, header says {expected_len}"
                )));
            }
            verify_sha256(
                &header.payload_sha256,
                &file_map[file_payload_start..],
                expected_len,
                "payload",
            )?;
            (Arc::new(file_map), file_payload_start)
        };

        let payload = &map[payload_start..];
        let ptr = NonNull::new(payload.as_ptr().cast_mut())
            .ok_or_else(|| Error::InvalidFormat("null mmap pointer".into()))?;
        let owner: Arc<dyn Send + Sync> = Arc::clone(&map) as Arc<dyn Send + Sync>;
        let payload_buffer =
            unsafe { MetalBuffer::from_bytes_no_copy(ctx.device(), ptr, payload.len(), owner)? };
        let artifact = Self {
            map,
            header: Arc::new(header),
            payload_buffer,
        };
        artifact.prefetch();
        Ok(artifact)
    }

    /// Ask the kernel to read file-backed weights in ahead of use. Pages the OS dropped (cold
    /// start, or reclaimed while the app sat in the background) otherwise fault back in one by
    /// one from the GPU; measured on an iPhone SE 3 that ran decode at 3.4 instead of ~50 tok/s.
    pub fn prefetch(&self) {
        let _ = self.map.advise(memmap2::Advice::WillNeed);
    }

    pub fn descriptor(&self, name: &str) -> crate::Result<&TensorDescriptor> {
        self.header
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidFormat(format!("missing tensor {name:?}")))
    }

    pub fn matrix(&self, name: &str) -> crate::Result<(AnyMatrix<'_>, bool)> {
        Ok(self.matrix_at(self.matrix_handle(name)?))
    }

    /// Resolve a matrix tensor once, for hot paths that must not look names up.
    pub fn matrix_handle(&self, name: &str) -> crate::Result<MatrixHandle> {
        let d = self.descriptor(name)?;
        validate_tensor_descriptor(name, d)?;
        let format = match d.dtype {
            TensorDtype::Int4G64 => MatrixFormat::Int4,
            TensorDtype::Int3G64 => MatrixFormat::Int3,
            TensorDtype::Ptq1 => MatrixFormat::Ptq1,
            TensorDtype::Int8Row => MatrixFormat::Int8,
            TensorDtype::Bf16 => MatrixFormat::Bf16,
            TensorDtype::F32 => {
                return Err(Error::InvalidFormat(format!(
                    "tensor {name} is F32, not a quantized/BF16 matrix"
                )));
            }
        };
        let rows = u32::try_from(d.shape[0])
            .map_err(|_| Error::InvalidFormat(format!("tensor {name} rows do not fit in u32")))?;
        let columns = u32::try_from(d.shape[1]).map_err(|_| {
            Error::InvalidFormat(format!("tensor {name} columns do not fit in u32"))
        })?;
        Ok(MatrixHandle {
            format,
            offset: d.offset,
            aux_offset: d.aux_offset,
            rows,
            columns,
            rotated: d.rotated,
        })
    }

    /// Kernel operands of `handle` and whether it lives in the rotated basis.
    #[must_use]
    pub const fn matrix_at(&self, handle: MatrixHandle) -> (AnyMatrix<'_>, bool) {
        let MatrixHandle {
            format,
            offset,
            aux_offset,
            rows,
            columns,
            rotated,
        } = handle;
        let buffer = &self.payload_buffer;
        let mat = match format {
            MatrixFormat::Int4 => AnyMatrix::Int4(Int4Matrix {
                codes: buffer,
                codes_offset: offset,
                groups: buffer,
                groups_offset: aux_offset,
                rows,
                columns,
            }),
            MatrixFormat::Int3 => AnyMatrix::Int3(Int3Matrix {
                codes: buffer,
                codes_offset: offset,
                groups: buffer,
                groups_offset: aux_offset,
                rows,
                columns,
            }),
            MatrixFormat::Ptq1 => AnyMatrix::Ptq1(Ptq1Matrix {
                buffer,
                offset,
                rows,
                columns,
            }),
            MatrixFormat::Int8 => AnyMatrix::Int8(Int8Matrix {
                weights: buffer,
                weights_offset: offset,
                scales: buffer,
                scales_offset: aux_offset,
                rows,
                columns,
            }),
            MatrixFormat::Bf16 => AnyMatrix::Bf16(Bf16Matrix {
                buffer,
                offset,
                rows,
                columns,
            }),
        };
        (mat, rotated)
    }

    /// Open one named lazy-loadable region (`"lm"`, `"aux"`, `"vision"`) from a unified
    /// `PRGRN\0\0\x02` single-file artifact! Decompresses ONLY that region's frames in parallel
    /// into anonymous 16-KiB-aligned memory (`0 B` RAM for unloaded regions).
    ///
    /// When the region records a `payload_sha256`, opening hashes the whole region payload once
    /// to verify it — that pass is unavoidable for the guarantee.
    #[expect(unsafe_code)]
    pub fn open_region(
        ctx: &MetalContext,
        path: &Path,
        expected_magic: [u8; 8],
        region_name: &str,
    ) -> crate::Result<Self> {
        let file = File::open(path)?;
        let file_map = unsafe { Mmap::map(&file)? };
        drop(file);
        let (magic, header, file_payload_start) = parse_header(&file_map, path)?;
        if magic != expected_magic {
            return Err(Error::InvalidFormat(format!(
                "{}: bad magic",
                path.display()
            )));
        }
        let Some(region) = header.regions.get(region_name) else {
            // Backwards-compatible fallback when region is stored directly at top level.
            if region_name == "lm" && !header.tensors.is_empty() {
                drop(file_map);
                return Self::open(ctx, path, expected_magic);
            }
            return Err(Error::InvalidFormat(format!(
                "{}: missing region {region_name:?}",
                path.display()
            )));
        };
        let region_header = ArtifactHeader {
            format: header.format.clone(),
            version: header.version,
            config: header.config.clone(),
            tensors: region.tensors.clone(),
            payload_length: region.payload_length,
            payload_sha256: region.payload_sha256.clone(),
            compression: region.compression.clone(),
            zstd_dict_length: 0,
            zstd_frame_bytes: region.zstd_frame_bytes,
            zstd_frames: region.zstd_frames.clone(),
            tokenizer_offset: header.tokenizer_offset,
            tokenizer_length: header.tokenizer_length,
            regions: BTreeMap::new(),
        };
        let expected_len = usize::try_from(region.payload_length).map_err(|_| {
            Error::InvalidFormat(format!(
                "region {region_name} payload length does not fit in usize"
            ))
        })?;
        if !expected_len.is_multiple_of(METAL_PAGE) {
            return Err(Error::InvalidFormat(format!(
                "region {region_name} payload length is not 16-KiB page aligned"
            )));
        }
        if expected_len > isize::MAX as usize {
            return Err(Error::InvalidFormat(format!(
                "region {region_name} payload length exceeds mappable size"
            )));
        }
        validate_tensor_bounds(&region_header, expected_len)?;
        let body_offset = usize::try_from(region.body_offset).map_err(|_| {
            Error::InvalidFormat(format!(
                "region {region_name} body offset does not fit in usize"
            ))
        })?;
        let body_length = usize::try_from(region.body_length).map_err(|_| {
            Error::InvalidFormat(format!(
                "region {region_name} body length does not fit in usize"
            ))
        })?;
        let body_start = file_payload_start.checked_add(body_offset).ok_or_else(|| {
            Error::InvalidFormat(format!("region {region_name} body offset overflows"))
        })?;
        let body_end = body_start.checked_add(body_length).ok_or_else(|| {
            Error::InvalidFormat(format!("region {region_name} body length overflows"))
        })?;
        let body = file_map.get(body_start..body_end).ok_or_else(|| {
            Error::InvalidFormat(format!("region {region_name} body exceeds file"))
        })?;

        let (map, payload_start) = if region_header.compression.is_some() {
            let mut decoded = MmapMut::map_anon(expected_len)?;
            decode_payload(&region_header, body, &mut decoded)?;
            verify_sha256(
                &region_header.payload_sha256,
                &decoded,
                expected_len,
                region_name,
            )?;
            drop(file_map);
            (Arc::new(decoded.make_read_only()?), 0_usize)
        } else {
            if body.len() != expected_len {
                return Err(Error::InvalidFormat(format!(
                    "region {region_name} payload length mismatch"
                )));
            }
            verify_sha256(
                &region_header.payload_sha256,
                body,
                expected_len,
                region_name,
            )?;
            if body_start.is_multiple_of(METAL_PAGE) {
                (Arc::new(file_map), body_start)
            } else {
                let mut copied = MmapMut::map_anon(expected_len)?;
                copied.copy_from_slice(body);
                drop(file_map);
                (Arc::new(copied.make_read_only()?), 0_usize)
            }
        };

        let payload = &map[payload_start..payload_start + expected_len];
        let ptr = NonNull::new(payload.as_ptr().cast_mut())
            .ok_or_else(|| Error::InvalidFormat("null mmap pointer".into()))?;
        let owner: Arc<dyn Send + Sync> = Arc::clone(&map) as Arc<dyn Send + Sync>;
        let payload_buffer =
            unsafe { MetalBuffer::from_bytes_no_copy(ctx.device(), ptr, expected_len, owner)? };
        let artifact = Self {
            map,
            header: Arc::new(region_header),
            payload_buffer,
        };
        artifact.prefetch();
        Ok(artifact)
    }

    /// Check whether a unified artifact contains the named region (`"lm"`, `"aux"`, `"vision"`).
    #[expect(unsafe_code)]
    pub fn has_region(path: &Path, region_name: &str) -> crate::Result<bool> {
        let file = File::open(path)?;
        let file_map = unsafe { Mmap::map(&file)? };
        let (_, header, _) = parse_header(&file_map, path)?;
        Ok(header.regions.contains_key(region_name))
    }

    /// Extract the embedded compact `tokenizer.bin` bytes from a unified `PRGRN\0\0\x02` file.
    #[expect(unsafe_code)]
    pub fn read_embedded_tokenizer(path: &Path) -> crate::Result<Option<Vec<u8>>> {
        let file = File::open(path)?;
        let file_map = unsafe { Mmap::map(&file)? };
        let (_, header, file_payload_start) = parse_header(&file_map, path)?;
        if header.tokenizer_length == 0 {
            return Ok(None);
        }
        let tokenizer_offset = usize::try_from(header.tokenizer_offset)
            .map_err(|_| Error::InvalidFormat("tokenizer offset does not fit in usize".into()))?;
        let tokenizer_length = usize::try_from(header.tokenizer_length)
            .map_err(|_| Error::InvalidFormat("tokenizer length does not fit in usize".into()))?;
        let start = file_payload_start
            .checked_add(tokenizer_offset)
            .ok_or_else(|| Error::InvalidFormat("tokenizer offset overflows".into()))?;
        let end = start
            .checked_add(tokenizer_length)
            .ok_or_else(|| Error::InvalidFormat("tokenizer length overflows".into()))?;
        let bytes = file_map
            .get(start..end)
            .ok_or_else(|| Error::InvalidFormat("embedded tokenizer exceeds file".into()))?;
        Ok(Some(bytes.to_vec()))
    }

    pub fn f32_slice(&self, name: &str) -> crate::Result<(&MetalBuffer, usize, usize)> {
        let d = self.descriptor(name)?;
        if d.dtype != TensorDtype::F32 {
            return Err(Error::InvalidFormat(format!("tensor {name} is not F32")));
        }
        validate_tensor_descriptor(name, d)?;
        let elements = d.shape[0].checked_mul(d.shape[1]).ok_or_else(|| {
            Error::InvalidFormat(format!("tensor {name} shape product overflows"))
        })?;
        Ok((&self.payload_buffer, d.offset, elements))
    }
}

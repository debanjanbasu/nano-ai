//! `IOSurface`-backed zero-copy Metal surfaces.

use std::sync::Arc;

use objc2::rc::Retained;

use objc2_core_foundation::{CFDictionary, CFRetained, CFString};

use objc2_foundation::{NSDictionary, NSNumber, NSString};

use objc2_io_surface::{
    IOSurfaceRef, kIOSurfaceAllocSize, kIOSurfaceBytesPerElement, kIOSurfaceBytesPerRow,
    kIOSurfaceHeight, kIOSurfacePixelFormat, kIOSurfaceWidth,
};

use crate::buffer::MetalBuffer;

use crate::context::MetalContext;

use super::api::{PAGE, PIXEL_FP16, PIXEL_INT8, ane_error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceLayout {
    pub rows: u32,
    pub width: u32,
    pub fp16: bool,
    pub stride: usize,
    pub bytes: usize,
}

impl SurfaceLayout {
    #[must_use]
    pub const fn new(rows: u32, width: u32, fp16: bool) -> Self {
        let element = if fp16 { 2 } else { 1 };
        let stride = (width as usize * element).div_ceil(64) * 64;
        let bytes = (stride * rows as usize).div_ceil(PAGE) * PAGE;
        Self {
            rows,
            width,
            fp16,
            stride,
            bytes,
        }
    }

    #[must_use]
    pub const fn element_bytes(self) -> usize {
        if self.fp16 { 2 } else { 1 }
    }

    #[must_use]
    pub const fn mil_type(self) -> &'static str {
        if self.fp16 { "fp16" } else { "int8" }
    }

    #[must_use]
    pub fn strides(self) -> String {
        let stride = self.stride / self.element_bytes();
        let plane = stride * self.rows as usize;
        format!("[{plane}, {plane}, {stride}, 1]")
    }

    #[must_use]
    pub fn buffer_type(self, rows: u32, width: u32) -> String {
        format!(
            "tensor_buffer<{}, shape=[1, 1, {rows}, {width}], strides={}, interleave_factors=[1, 1, 1, 1]>",
            self.mil_type(),
            self.strides()
        )
    }
}

struct SurfaceRef(CFRetained<IOSurfaceRef>);

#[expect(unsafe_code, clippy::non_send_fields_in_send_ty)]
unsafe impl Send for SurfaceRef {}
#[expect(unsafe_code)]
unsafe impl Sync for SurfaceRef {}

pub struct Surface {
    owner: Arc<SurfaceRef>,
    buffer: MetalBuffer,
    layout: SurfaceLayout,
}

impl Surface {
    #[expect(unsafe_code)]
    pub fn new(context: &MetalContext, layout: SurfaceLayout) -> crate::Result<Self> {
        let pixel = if layout.fp16 { PIXEL_FP16 } else { PIXEL_INT8 };
        let values = [
            NSNumber::new_u32(layout.width),
            NSNumber::new_u32(layout.rows),
            NSNumber::new_u32(layout.element_bytes() as u32),
            NSNumber::new_usize(layout.stride),
            NSNumber::new_usize(layout.bytes),
            NSNumber::new_u32(pixel),
        ];
        let keys: [&NSString; 6] = unsafe {
            [
                kIOSurfaceWidth,
                kIOSurfaceHeight,
                kIOSurfaceBytesPerElement,
                kIOSurfaceBytesPerRow,
                kIOSurfaceAllocSize,
                kIOSurfacePixelFormat,
            ]
            .map(|key: &CFString| &*std::ptr::from_ref(key).cast::<NSString>())
        };
        let refs = values.iter().map(|value| &**value).collect::<Vec<_>>();
        let properties = NSDictionary::from_slices(&keys, &refs);
        let surface =
            unsafe { IOSurfaceRef::new(&*Retained::as_ptr(&properties).cast::<CFDictionary>()) }
                .ok_or_else(|| {
                    ane_error(format!(
                        "IOSurfaceCreate {}x{} failed",
                        layout.rows, layout.width
                    ))
                })?;
        if surface.bytes_per_row() != layout.stride || surface.alloc_size() < layout.bytes {
            return Err(ane_error("IOSurface took another row stride or size"));
        }
        let base = surface.base_address().cast::<u8>();
        let surface = Arc::new(SurfaceRef(surface));
        let owner: Arc<dyn Send + Sync> = surface.clone();
        let buffer = unsafe {
            MetalBuffer::from_bytes_no_copy(context.device(), base, layout.bytes, owner)?
        };
        Ok(Self {
            owner: surface,
            buffer,
            layout,
        })
    }

    #[must_use]
    pub const fn buffer(&self) -> &MetalBuffer {
        &self.buffer
    }

    #[must_use]
    pub const fn layout(&self) -> SurfaceLayout {
        self.layout
    }

    pub(super) fn raw(&self) -> &IOSurfaceRef {
        &self.owner.0
    }
}

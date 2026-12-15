//! Projection matrix formats and the signed Hadamard rotation.

use crate::Error;

use crate::buffer::MetalBuffer;

use crate::context::MetalContext;

pub const PTQ1_BLOCK_ELEMENTS: usize = 128;
pub const PTQ1_BLOCK_BYTES: usize = 28;
pub const INT4_GROUP: u32 = 64;
pub const INT3_GROUP_BYTES: usize = 24;
pub const HADAMARD_512: usize = 512;

#[derive(Clone, Copy)]
pub struct Bf16Matrix<'a> {
    pub buffer: &'a MetalBuffer,
    pub offset: usize,
    pub rows: u32,
    pub columns: u32,
}

#[derive(Clone, Copy)]
pub struct Int8Matrix<'a> {
    pub weights: &'a MetalBuffer,
    pub weights_offset: usize,
    pub scales: &'a MetalBuffer,
    pub scales_offset: usize,
    pub rows: u32,
    pub columns: u32,
}

#[derive(Clone, Copy)]
pub struct Int4Matrix<'a> {
    pub codes: &'a MetalBuffer,
    pub codes_offset: usize,
    pub groups: &'a MetalBuffer,
    pub groups_offset: usize,
    pub rows: u32,
    pub columns: u32,
}

/// Bit-plane `2+1` 3-bit group-64 matrix (`24B` codes + `4B` half2 `(scale, bias)` per 64 weights = 3.50 bpw).
#[derive(Clone, Copy)]
pub struct Int3Matrix<'a> {
    pub codes: &'a MetalBuffer,
    pub codes_offset: usize,
    pub groups: &'a MetalBuffer,
    pub groups_offset: usize,
    pub rows: u32,
    pub columns: u32,
}

#[derive(Clone, Copy)]
pub struct Ptq1Matrix<'a> {
    pub buffer: &'a MetalBuffer,
    pub offset: usize,
    pub rows: u32,
    pub columns: u32,
}

/// Any runtime projection matrix (4-bit, 3-bit bit-plane, ternary PTQ1, per-row int8, or BF16).
#[derive(Clone, Copy)]
pub enum AnyMatrix<'a> {
    Int4(Int4Matrix<'a>),
    Int3(Int3Matrix<'a>),
    Ptq1(Ptq1Matrix<'a>),
    Int8(Int8Matrix<'a>),
    Bf16(Bf16Matrix<'a>),
}

impl AnyMatrix<'_> {
    #[must_use]
    pub const fn rows(self) -> u32 {
        match self {
            Self::Int4(m) => m.rows,
            Self::Int3(m) => m.rows,
            Self::Ptq1(m) => m.rows,
            Self::Int8(m) => m.rows,
            Self::Bf16(m) => m.rows,
        }
    }

    #[must_use]
    pub const fn columns(self) -> u32 {
        match self {
            Self::Int4(m) => m.columns,
            Self::Int3(m) => m.columns,
            Self::Ptq1(m) => m.columns,
            Self::Int8(m) => m.columns,
            Self::Bf16(m) => m.columns,
        }
    }

    /// Return a zero-copy view of `row_count` rows starting at `first_row`.
    #[must_use]
    pub const fn slice_rows(self, first_row: u32, row_count: u32) -> Self {
        let r = first_row as usize;
        match self {
            Self::Int4(m) => {
                let row_groups = (m.columns as usize).div_ceil(64);
                Self::Int4(Int4Matrix {
                    codes: m.codes,
                    codes_offset: m.codes_offset + r * row_groups * 32,
                    groups: m.groups,
                    groups_offset: m.groups_offset + r * row_groups * 4,
                    rows: row_count,
                    columns: m.columns,
                })
            }
            Self::Int3(m) => {
                let row_groups = (m.columns as usize).div_ceil(64);
                Self::Int3(Int3Matrix {
                    codes: m.codes,
                    codes_offset: m.codes_offset + r * row_groups * INT3_GROUP_BYTES,
                    groups: m.groups,
                    groups_offset: m.groups_offset + r * row_groups * 4,
                    rows: row_count,
                    columns: m.columns,
                })
            }
            Self::Ptq1(m) => {
                let blocks = (m.columns as usize) / PTQ1_BLOCK_ELEMENTS;
                Self::Ptq1(Ptq1Matrix {
                    buffer: m.buffer,
                    offset: m.offset + r * blocks * PTQ1_BLOCK_BYTES,
                    rows: row_count,
                    columns: m.columns,
                })
            }
            Self::Int8(m) => Self::Int8(Int8Matrix {
                weights: m.weights,
                weights_offset: m.weights_offset + r * (m.columns as usize),
                scales: m.scales,
                scales_offset: m.scales_offset + r * 4,
                rows: row_count,
                columns: m.columns,
            }),
            Self::Bf16(m) => Self::Bf16(Bf16Matrix {
                buffer: m.buffer,
                offset: m.offset + r * (m.columns as usize) * 2,
                rows: row_count,
                columns: m.columns,
            }),
        }
    }
}

pub struct SignedHadamard512 {
    pub signs: MetalBuffer,
    pub columns: u32,
}

impl SignedHadamard512 {
    pub fn new(ctx: &MetalContext, signs: &[f32]) -> crate::Result<Self> {
        if signs.is_empty() || !signs.len().is_multiple_of(HADAMARD_512) {
            return Err(Error::InvalidArgument(
                "Hadamard512 signs must be a non-empty multiple of 512".into(),
            ));
        }
        Ok(Self {
            signs: MetalBuffer::from_slice(ctx.device(), signs)?,
            columns: signs.len() as u32,
        })
    }
}

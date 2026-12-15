//! Projection and rotation kernels (`shaders/projection.metal`):
//! - `Int4Matrix`: group-64 4-bit (`codes` + F16 `(scale, bias)`)
//! - `Int8Matrix`: per-row int8 (`weights` + F32 `scales`)
//! - `Ptq1Matrix`: ternary g128 (`PTQ1_0` 28-byte blocks)
//! - `Bf16Matrix`: raw BF16 (`ushort` rows)
//! - `SignedHadamard512`: 512-block signed Walsh-Hadamard transform
//!
//! INT4 GEMMs of `MPP_MIN_TOKENS`+ rows dequantize to a half scratch and run MPP `matmul2d`
//! (`shaders/mpp.metal`); smaller batches keep the int4 kernels.

mod dense;

mod embed;

mod int3;

mod int4;

mod kernels;

mod types;

pub use kernels::ProjectionKernels;

pub use types::{
    AnyMatrix, Bf16Matrix, HADAMARD_512, INT3_GROUP_BYTES, INT4_GROUP, Int3Matrix, Int4Matrix,
    Int8Matrix, PTQ1_BLOCK_BYTES, PTQ1_BLOCK_ELEMENTS, Ptq1Matrix, SignedHadamard512,
};

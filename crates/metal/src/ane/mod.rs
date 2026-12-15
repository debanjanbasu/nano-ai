//! Client of Apple's private `AppleNeuralEngine.framework`, the Neural Engine ("ANE"),
//! plus Metal pack/stage/join kernels (`shaders/ane.metal`) for Yowie-2B prefill & vision offload.
//!
//! Adapted from `local-ai/local-metal/src/ane.rs` and `bonsai_ane.rs` (Kapitsa / Splash Apache-2.0):
//! - Every selector is checked against its arm64 type encoding before the first call.
//! - Programs are MIL text whose weights are `IOSurface`-backed `tensor_buffer` inputs cached under
//!   `$(DARWIN_USER_CACHE_DIR)/<tag>/<hash>/`.
//! - `IOSurface`s are shared zero-copy with Metal ([`Surface`]).
//! - Evaluations are ordered with the GPU by two `MTLSharedEvent`s ([`Handoff`]) with a watchdog.

mod api;

mod handoff;

mod kernels;

mod program;

mod surface;

pub use api::{FNV_OFFSET, fnv1a, unavailable, user_cache_dir};

pub use handoff::Handoff;

pub use kernels::AneKernels;

pub use program::{Binding, Program, ProgramReport};

pub use surface::{Surface, SurfaceLayout};

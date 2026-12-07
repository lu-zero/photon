//! Backend-neutral GGUF (v2/v3) loader, GGML block layouts, f32 dequantization, and
//! strict error reporting.
//!
//! Vendored from burn-vllm; keep the upstream implementation style.
#![allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::identity_op,
    clippy::type_complexity
)]

pub mod error;
pub mod ggml;
pub mod gguf;
pub mod iq_grids;

pub use error::{Error, LayoutError, ParseError, Result, ValidationError, ValueKind};
pub use ggml::{BlockLayout, GgmlType, dequant, dequant_to_vec, ksign, q3k_scale};
pub use gguf::{Gguf, TensorInfo, TensorSession, Value};

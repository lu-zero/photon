//! Reference implementation of PHOTON.
//!
//! See `docs/design.md` for the architecture notes and the draft milestones.

pub mod attention;
pub mod block;
pub mod bundle;
pub mod config;
pub mod decoder;
pub mod encoder;
pub mod generate;
pub mod index;
pub mod layers;
pub mod loss;
pub mod model;

pub use burn_tensor;
pub use config::{LevelConfig, PhotonConfig};
pub use model::Photon;

/// Device used by unit tests.
///
/// The CubeCL CPU runtime links LLVM and cannot build on every host; when the
/// `cpu` feature is off we fall back to Burn's pure-Rust `flex` backend.
#[cfg(test)]
pub(crate) fn test_device() -> burn_tensor::Device {
    #[cfg(feature = "cpu")]
    {
        burn_tensor::Device::cpu()
    }
    #[cfg(all(not(feature = "cpu"), feature = "flex"))]
    {
        burn_tensor::Device::flex()
    }
    #[cfg(not(any(feature = "cpu", feature = "flex")))]
    {
        burn_tensor::Device::default()
    }
}

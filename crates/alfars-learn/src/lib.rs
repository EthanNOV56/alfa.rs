//! Pure numerical and tensor causal ML/DL engine (`L2a`) for `alfa.rs`.
//!
//! Depends strictly on L0a `alfars-core` (zero financial domain contracts, zero L1 I/O,
//! zero `unsafe`, zero disk I/O). Higher L2b domain layers (`alfars-strat`, `alfars-expr`,
//! `alfars-risk`, `alfars-book`, `alfars-executor`, `alfars-diag`) may consume `alfars-learn`
//! unidirectionally without cycles.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

pub mod error;

pub use error::LearnError;

/// Returns `true` when the optional pure-Rust Burn neural backend (`nn`) is compiled in.
#[must_use]
pub const fn nn_feature_enabled() -> bool {
    #[cfg(feature = "nn")]
    {
        // Keep `burn` bound cleanly under `unused_crate_dependencies` prior to Wave 1C `src/nn/`.
        let _ = core::mem::size_of::<burn::tensor::Device>();
        true
    }
    #[cfg(not(feature = "nn"))]
    {
        false
    }
}

/// Returns the build provenance hash from L0a `alfars-core` for deterministic model metadata.
#[must_use]
pub fn producer_code_hash() -> &'static str {
    alfars_core::provenance::git_hash()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nn_feature_flag_matches_cfg() {
        assert_eq!(nn_feature_enabled(), cfg!(feature = "nn"));
        assert!(!producer_code_hash().trim().is_empty());
    }

    #[test]
    fn feature_disabled_error_formats_cleanly() {
        let err = LearnError::feature_disabled("nn", "rebuild with --features nn");
        assert!(err.to_string().contains("nn"));
        assert!(err.to_string().contains("--features nn"));
        assert_eq!(
            err,
            LearnError::FeatureDisabled {
                feature: "nn",
                hint: "rebuild with --features nn",
            }
        );
    }

    #[cfg(feature = "nn")]
    #[test]
    fn burn_flex_autodiff_device_initializes_pure_rust() {
        let dev = burn::tensor::Device::flex().autodiff();
        let zeros: burn::tensor::Tensor<2> = burn::tensor::Tensor::zeros([2, 3], &dev);
        assert_eq!(zeros.dims(), [2, 3]);
    }
}

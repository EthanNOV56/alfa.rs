//! Lightweight runtime build provenance without compile-time full-tree hashing or `build.rs`.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
        missing_debug_implementations,
        clippy::derive_partial_eq_without_eq,
        clippy::trivially_copy_pass_by_ref,
        clippy::must_use_candidate,
        clippy::missing_const_for_fn,
    )
)]

use std::sync::OnceLock;

fn env_or_default(var: &str, default: impl FnOnce() -> String) -> String {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(default)
}

/// Build identifier used for cache/onboarding provenance.
///
/// Defaults to `alfars-<CARGO_PKG_VERSION>`. Override at runtime via
/// `ALFARS_BUILD_ID` when explicit artifact isolation is desired.
#[must_use]
pub fn source_build_id() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        env_or_default("ALFARS_BUILD_ID", || {
            format!("alfars-{}", env!("CARGO_PKG_VERSION"))
        })
    })
}

/// Optional git commit identifier, overridable via `ALFARS_GIT_HASH`.
///
/// Defaults to `"dev"`.
#[must_use]
pub fn git_hash() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| env_or_default("ALFARS_GIT_HASH", || "dev".to_string()))
}

/// Rust compiler version string when supplied at build/run time via `ALFARS_RUSTC_SEMVER`.
///
/// Defaults to `"rustc-workspace"`.
#[must_use]
pub fn rustc_semver() -> &'static str {
    static VER: OnceLock<String> = OnceLock::new();
    VER.get_or_init(|| env_or_default("ALFARS_RUSTC_SEMVER", || "rustc-workspace".to_string()))
}

#[cfg(test)]
mod tests {
    use super::{git_hash, rustc_semver, source_build_id};

    #[test]
    fn provenance_values_are_non_empty_and_stable() {
        let build_id = source_build_id();
        let hash = git_hash();
        let rustc = rustc_semver();

        assert!(!build_id.is_empty());
        assert!(!hash.is_empty());
        assert!(!rustc.is_empty());

        assert_eq!(source_build_id(), build_id);
        assert_eq!(git_hash(), hash);
        assert_eq!(rustc_semver(), rustc);

        if std::env::var("ALFARS_BUILD_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .is_none()
        {
            assert_eq!(build_id, format!("alfars-{}", env!("CARGO_PKG_VERSION")));
        }
        if std::env::var("ALFARS_GIT_HASH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .is_none()
        {
            assert_eq!(hash, "dev");
        }
        if std::env::var("ALFARS_RUSTC_SEMVER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .is_none()
        {
            assert_eq!(rustc, "rustc-workspace");
        }
    }
}

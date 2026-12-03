//! Lightweight runtime build provenance without compile-time full-tree hashing.

use std::sync::OnceLock;

/// Build identifier used for cache/onboarding provenance.
///
/// Defaults to `alfars-<CARGO_PKG_VERSION>`. Override at runtime via
/// `ALFARS_BUILD_ID` when explicit artifact isolation is desired.
pub fn source_build_id() -> &'static str {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| {
        std::env::var("ALFARS_BUILD_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("alfars-{}", env!("CARGO_PKG_VERSION")))
    })
}

/// Optional git commit identifier, overridable via `ALFARS_GIT_HASH`.
pub fn git_hash() -> &'static str {
    static HASH: OnceLock<String> = OnceLock::new();
    HASH.get_or_init(|| {
        std::env::var("ALFARS_GIT_HASH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "dev".to_string())
    })
}

/// Rust compiler version string when supplied at build/run time.
pub fn rustc_semver() -> &'static str {
    static VER: OnceLock<String> = OnceLock::new();
    VER.get_or_init(|| {
        std::env::var("ALFARS_RUSTC_SEMVER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "rustc-workspace".to_string())
    })
}

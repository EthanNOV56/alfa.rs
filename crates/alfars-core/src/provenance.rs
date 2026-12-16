//! Lightweight runtime build provenance without compile-time full-tree hashing or `build.rs`.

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

fn non_empty_trimmed(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn resolve_cargo_lock_sha256(runtime: Option<&str>, compile_time: Option<&str>) -> String {
    non_empty_trimmed(runtime)
        .or_else(|| non_empty_trimmed(compile_time))
        .unwrap_or_default()
        .to_string()
}

/// Optional `Cargo.lock` SHA-256 hex digest for distributed worker build
/// attestation.
///
/// Checks runtime environment variable `ALFARS_CARGO_LOCK_SHA256` first, then
/// compile-time `option_env!("ALFARS_CARGO_LOCK_SHA256")`, and defaults to `""`
/// so distributed worker registration fails closed when unset.
#[must_use]
pub fn cargo_lock_sha256() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let runtime = std::env::var("ALFARS_CARGO_LOCK_SHA256").ok();
        resolve_cargo_lock_sha256(runtime.as_deref(), option_env!("ALFARS_CARGO_LOCK_SHA256"))
    })
}

#[cfg(test)]
mod tests {
    use super::{
        cargo_lock_sha256, git_hash, resolve_cargo_lock_sha256, rustc_semver, source_build_id,
    };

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

    #[test]
    fn cargo_lock_sha256_precedence_and_fail_closed_default() {
        assert_eq!(
            resolve_cargo_lock_sha256(Some("  runtime-hash  "), Some("compile-hash")),
            "runtime-hash"
        );
        assert_eq!(
            resolve_cargo_lock_sha256(Some("   "), Some("  compile-hash  ")),
            "compile-hash"
        );
        assert_eq!(
            resolve_cargo_lock_sha256(None, Some("compile-hash")),
            "compile-hash"
        );
        assert_eq!(resolve_cargo_lock_sha256(None, Some("   ")), "");
        assert_eq!(resolve_cargo_lock_sha256(None, None), "");

        let expected = resolve_cargo_lock_sha256(
            std::env::var("ALFARS_CARGO_LOCK_SHA256").ok().as_deref(),
            option_env!("ALFARS_CARGO_LOCK_SHA256"),
        );
        let digest = cargo_lock_sha256();
        assert_eq!(digest, expected);
        assert_eq!(cargo_lock_sha256(), digest);
    }
}

//! Typed boundary for the Linux-only ResearchBundle transport profile.

use std::path::Path;

use super::{ResearchBundleError, ResearchBundleLimits};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResearchBundleArchiveMember {
    pub(super) name: String,
    pub(super) bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ValidatedResearchBundleArchive {
    pub(super) manifest_bytes: Vec<u8>,
    pub(super) blobs: Vec<(String, Vec<u8>)>,
}

pub(super) fn write_bundle_atomic(
    _destination: &Path,
    _members: &[ResearchBundleArchiveMember],
    _limits: &ResearchBundleLimits,
) -> Result<(), ResearchBundleError> {
    unsupported()
}

pub(super) fn read_validate_bundle<T>(
    _source: &Path,
    _limits: &ResearchBundleLimits,
    _manifest_preflight: impl FnOnce(&[u8]) -> Result<(T, Vec<String>), ResearchBundleError>,
) -> Result<(ValidatedResearchBundleArchive, T), ResearchBundleError> {
    unsupported()
}

fn unsupported<T>() -> Result<T, ResearchBundleError> {
    Err(ResearchBundleError::PlatformIncompatible {
        found: std::env::consts::OS.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> ResearchBundleLimits {
        ResearchBundleLimits {
            max_roots: 0,
            max_entries: 0,
            max_edges: 0,
            max_code_hashes: 0,
            max_depth: 0,
            max_name_bytes: 0,
            max_manifest_bytes: 0,
            max_blob_bytes: 0,
            max_archive_bytes: 0,
            max_payload_bytes: 0,
            max_task_allocation_bytes: 0,
        }
    }

    fn assert_platform_incompatible<T>(result: Result<T, ResearchBundleError>) {
        assert!(matches!(
            result,
            Err(ResearchBundleError::PlatformIncompatible { found })
                if found == std::env::consts::OS
        ));
    }

    #[test]
    fn research_bundle_transport_unsupported_precedes_io_limits_and_callback() {
        let directory = tempfile::tempdir().expect("create unsupported transport parent");
        let destination = directory.path().join("must-not-be-created.alfars-bundle");
        let source = directory.path().join("does-not-exist.alfars-bundle");

        assert_platform_incompatible(write_bundle_atomic(&destination, &[], &limits()));
        assert!(!destination.exists());

        assert_platform_incompatible(read_validate_bundle::<()>(&source, &limits(), |_| {
            panic!("unsupported manifest callback must not run")
        }));
    }
}

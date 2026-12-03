//! Typed boundary for the Linux-only ResearchBundle transport profile.

use std::path::Path;

use alfars_core::resource::AllocationLedger;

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

impl ValidatedResearchBundleArchive {
    pub(super) fn release_allocation_charge(&self, ledger: &mut AllocationLedger) {
        let mut bytes = self.manifest_bytes.capacity();
        bytes = bytes.saturating_add(
            self.blobs
                .capacity()
                .saturating_mul(std::mem::size_of::<(String, Vec<u8>)>()),
        );
        for (digest, payload) in &self.blobs {
            bytes = bytes.saturating_add(digest.capacity());
            bytes = bytes.saturating_add(payload.capacity());
        }
        ledger.release(bytes);
    }
}

pub(super) fn write_bundle_atomic(
    _destination: &Path,
    _members: &[ResearchBundleArchiveMember],
    _limits: &ResearchBundleLimits,
    _ledger: &mut AllocationLedger,
) -> Result<(), ResearchBundleError> {
    unsupported()
}

pub(super) fn read_validate_bundle<T>(
    _source: &Path,
    _limits: &ResearchBundleLimits,
    _ledger: &mut AllocationLedger,
    _manifest_preflight: impl FnOnce(
        &[u8],
        &mut AllocationLedger,
    ) -> Result<(T, Vec<String>), ResearchBundleError>,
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
        let mut ledger = AllocationLedger::new(0);

        assert_platform_incompatible(write_bundle_atomic(
            &destination,
            &[],
            &limits(),
            &mut ledger,
        ));
        assert!(!destination.exists());
        assert_eq!(ledger.current(), 0);
        assert_eq!(ledger.peak(), 0);

        assert_platform_incompatible(read_validate_bundle::<()>(
            &source,
            &limits(),
            &mut ledger,
            |_, _| panic!("unsupported manifest callback must not run"),
        ));
        assert_eq!(ledger.current(), 0);
        assert_eq!(ledger.peak(), 0);
    }
}

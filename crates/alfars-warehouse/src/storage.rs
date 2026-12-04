//! Durable factor-warehouse storage identities and bounded encoders (CR-074).
//!
//! Persistence deliberately treats semantic-owner payloads as canonical bytes.
//! It validates storage identities, bounds, and encodings without importing
//! Expr, Diag, Audit, or Lab owner types.

use std::io::{self, BufRead, BufReader, Read, Write};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use alfars_core::contracts::artifact_closure::WarehouseMode;
pub use alfars_core::contracts::warehouse_ids::{
    CanonicalFactorValueInput, CanonicalMissingReason, FactorValueContentId, FactorValueId,
    NamespaceHeadKey, PerformanceSnapshotId, WarehouseArtifactId, WarehouseBatchId,
    WarehouseDependencyEdgeId, WarehouseForeignId, WarehouseIdError,
};
use alfars_persistence::PersistenceError;

pub const WAREHOUSE_FORMAT_VERSION: u16 = 1;
#[path = "factor_warehouse_checkpoint.rs"]
mod checkpoint;
pub use checkpoint::{WarehouseCheckpoint, WarehouseCheckpointLease};
pub const ARTIFACT_STORAGE_FORMAT: &str = "warehouse-artifact-raw-sha256-8m";
pub const ARTIFACT_CHUNK_BYTES: usize = 8_388_608;
const QUERY_INDEX_FANOUT: usize = 128;
const QUERY_INDEX_SPLIT: usize = QUERY_INDEX_FANOUT / 2;

#[cfg(all(test, any(target_os = "linux", windows)))]
#[path = "factor_warehouse_local_mine_tests.rs"]
mod local_mine_query_tests;

#[cfg(test)]
#[derive(Clone, Debug, Default, Serialize)]
pub struct WarehouseQueryReadStats {
    pub generic_query_calls: usize,
    pub generic_query_requested_rows: usize,
    pub generic_query_returned_rows: usize,
    pub parquet_leaf_calls: usize,
    pub parquet_leaf_requested_rows: usize,
    pub parquet_leaf_returned_rows: usize,
    pub validated_nodes: usize,
    pub validated_leaves: usize,
    pub validated_leaf_entries: usize,
}

#[cfg(test)]
thread_local! {
    static QUERY_READ_STATS: std::cell::RefCell<WarehouseQueryReadStats> =
        std::cell::RefCell::new(WarehouseQueryReadStats::default());
}

#[cfg(test)]
pub fn reset_warehouse_query_read_stats() {
    QUERY_READ_STATS.with_borrow_mut(|stats| *stats = WarehouseQueryReadStats::default());
}

#[cfg(test)]
pub fn warehouse_query_read_stats() -> WarehouseQueryReadStats {
    QUERY_READ_STATS.with_borrow(Clone::clone)
}

#[cfg(all(test, any(target_os = "linux", windows)))]
mod local_parquet_tests {
    use std::cell::Cell;
    #[cfg(target_os = "linux")]
    use std::os::unix::fs::PermissionsExt;
    #[cfg(target_os = "linux")]
    use std::process::Command;
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    // All four tests require an earned, independently reviewed genuine Data capture.
    // The launcher must bind this receipt and its provenance before releasing tests.
    // Operational temporary roots and negative byte corruptions are not market data.
    const EXECUTION_REAL_FIXTURE_LIMIT: usize = 128 * 1024 * 1024;
    const EXECUTION_REAL_FAMILY_GRANT: usize = 2 * 1024 * 1024 * 1024;
    const EXECUTION_REAL_HARNESS_RESERVE: usize = 64 * 1024 * 1024;

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExecutionRealPin {
        path: PathBuf,
        sha256: String,
    }

    #[derive(Clone, Copy, serde::Deserialize)]
    #[serde(rename_all = "snake_case")]
    enum ExecutionCaptureOrigin {
        DataAttachment,
        N3Attachment,
        LabCheckpoint,
    }

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExecutionRealEntry {
        role: String,
        captured_e: ExecutionRealPin,
        bytes: usize,
        source_fingerprint: String,
        capture_origin: ExecutionCaptureOrigin,
        upstream_first_writer: Option<ArtifactWriteContext>,
        // This actual new I53 attempt is distinct from capture provenance.
        // Keep the internal field name used by the existing publication probes.
        #[serde(rename = "publication_context")]
        first_writer: ArtifactWriteContext,
    }

    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct ExecutionRealReceipt {
        schema: String,
        status: String,
        independent_source_acceptance: ExecutionRealPin,
        capture_receipt: ExecutionRealPin,
        fixtures: Vec<ExecutionRealEntry>,
    }

    struct ExecutionRealFixture {
        entry: ExecutionRealEntry,
        bytes: Vec<u8>,
    }

    impl ExecutionRealFixture {
        fn operation_grant(&self, retained: usize) -> usize {
            EXECUTION_REAL_FAMILY_GRANT
                .checked_sub(EXECUTION_REAL_HARNESS_RESERVE)
                .and_then(|value| value.checked_sub(self.bytes.capacity()))
                .and_then(|value| value.checked_sub(retained))
                .expect("real fixture and retained owners exceed the serial test grant")
        }
    }

    // These finite input reads precede the measured Persistence operation. The
    // launcher verifies the tiny receipt shape and actual source/capture acceptance;
    // hashing a referenced review is not itself a financial acceptance decision.
    fn execution_real_read(pin: &ExecutionRealPin, limit: usize) -> Vec<u8> {
        let expected_sha256 = pin.sha256.to_ascii_lowercase();
        validate_sha256_hex(&expected_sha256, "real fixture pin").unwrap();
        assert!(pin.path.is_absolute());
        let mut file = File::open(&pin.path).expect("earned fixture file is absent");
        let length = usize::try_from(file.metadata().unwrap().len()).unwrap();
        assert!(length != 0 && length <= limit);
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).unwrap();
        assert!(bytes.capacity() <= limit);
        bytes.resize(length, 0);
        file.read_exact(&mut bytes).unwrap();
        assert_eq!(file.read(&mut [0_u8; 1]).unwrap(), 0);
        assert_eq!(file.metadata().unwrap().len(), length as u64);
        assert!(execution_digest_matches(
            Sha256::digest(&bytes).into(),
            &expected_sha256
        ));
        bytes
    }

    fn execution_real_fixture(role: &str) -> ExecutionRealFixture {
        let pin = ExecutionRealPin {
            path: std::env::var_os("ALFARS_TEST_EXECUTION_RECEIPT")
                .map(PathBuf::from)
                .expect("reviewed genuine capture receipt required"),
            sha256: std::env::var("ALFARS_TEST_EXECUTION_RECEIPT_SHA256")
                .expect("launcher-pinned receipt SHA256 required"),
        };
        let receipt_bytes = execution_real_read(&pin, 16 * 1024);
        let receipt: ExecutionRealReceipt = serde_json::from_slice(&receipt_bytes).unwrap();
        assert_eq!(receipt.schema, "execution-artifact-genuine-fixtures.v2");
        assert_eq!(
            receipt.status,
            "released_for_serial_execution_artifact_probes"
        );
        assert_eq!(receipt.fixtures.len(), 2);
        assert_eq!(
            receipt
                .fixtures
                .iter()
                .filter(|entry| entry.role == "small")
                .count(),
            1
        );
        assert_eq!(
            receipt
                .fixtures
                .iter()
                .filter(|entry| entry.role == "multi_chunk")
                .count(),
            1
        );
        drop(execution_real_read(
            &receipt.independent_source_acceptance,
            1024 * 1024,
        ));
        drop(execution_real_read(&receipt.capture_receipt, 1024 * 1024));
        let entry = receipt
            .fixtures
            .into_iter()
            .find(|entry| entry.role == role)
            .unwrap();
        validate_sha256_hex(&entry.source_fingerprint, "real Data source").unwrap();
        entry.first_writer.validate().unwrap();
        match (entry.capture_origin, entry.upstream_first_writer.as_ref()) {
            (ExecutionCaptureOrigin::LabCheckpoint, Some(upstream)) => {
                upstream.validate().unwrap();
                assert_ne!(
                    &entry.first_writer, upstream,
                    "new I53 attempt must not impersonate the upstream writer"
                );
            }
            (
                ExecutionCaptureOrigin::DataAttachment | ExecutionCaptureOrigin::N3Attachment,
                None,
            ) => {}
            _ => panic!("capture origin and upstream first-writer provenance differ"),
        }
        assert!(entry.bytes != 0 && entry.bytes <= EXECUTION_REAL_FIXTURE_LIMIT);
        let bytes = execution_real_read(&entry.captured_e, EXECUTION_REAL_FIXTURE_LIMIT);
        assert_eq!(bytes.len(), entry.bytes);
        if role == "small" {
            assert!(bytes.len() < ARTIFACT_CHUNK_BYTES);
        } else {
            assert!(bytes.len() > ARTIFACT_CHUNK_BYTES);
            assert_ne!(
                bytes.len() % ARTIFACT_CHUNK_BYTES,
                0,
                "fixture must include a genuine final remainder after full chunks"
            );
        }
        ExecutionRealFixture { entry, bytes }
    }

    struct ExecutionRealEncoder<'a> {
        fixture: &'a ExecutionRealFixture,
        calls: Cell<usize>,
    }

    impl CanonicalArtifactEncoder for ExecutionRealEncoder<'_> {
        fn artifact_kind(&self) -> &str {
            EXECUTION_ARTIFACT_KIND
        }
        fn semantic_version(&self) -> &str {
            EXECUTION_ARTIFACT_VERSION
        }
        fn source_fingerprint(&self) -> &str {
            &self.fixture.entry.source_fingerprint
        }
        fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
            self.calls.set(self.calls.get().checked_add(1).unwrap());
            sink.write_all(&self.fixture.bytes).map_err(fs_error)
        }
    }

    fn execution_real_store(
        fixture: &ExecutionRealFixture,
        label: &str,
    ) -> (tempfile::TempDir, FactorWarehouseStore, WarehouseForeignId) {
        let directory = tempfile::tempdir().unwrap();
        let mut cfg = config(directory.path(), label);
        cfg.max_artifact_bytes = fixture.bytes.capacity().max(ARTIFACT_CHUNK_BYTES) as u64;
        let store = FactorWarehouseStore::open(&cfg).unwrap();
        store.initialize().unwrap();
        let key = WarehouseForeignId::parse(fixture.entry.source_fingerprint.clone()).unwrap();
        (directory, store, key)
    }

    // Test-only negative-fixture publication. Borrow payloads and admit the new
    // temporary owners before construction; the caller's retained owners and
    // unchanged harness reserve are already excluded from `grant`.
    fn execution_real_atomic_fixture(
        path: &Path,
        chunks: &[&[u8]],
        grant: usize,
    ) -> io::Result<()> {
        let parent = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
        let target_len = path.as_os_str().len();
        let temporary_len = parent
            .as_os_str()
            .len()
            .checked_add(11)
            .ok_or(io::ErrorKind::InvalidInput)?;
        // tempfile 3.27 uses a ten-byte ASCII leaf. The strict byte limits also
        // bound UTF-16 units and keep std's absolute-path conversion below 248
        // units including NUL; rustix/std Linux conversions stay on their stacks.
        if !path.is_absolute()
            || !parent.is_absolute()
            || path.file_name().is_none()
            || target_len >= 247
            || temporary_len >= 247
            || path.as_os_str().as_encoded_bytes().contains(&0)
            || path.components().any(|component| {
                matches!(component, Component::Prefix(prefix) if prefix.kind().is_verbatim())
            })
            || chunks.is_empty()
            || chunks.len() > 2
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let requested = (|| -> Result<usize, PersistenceError> {
            use std::mem::size_of;

            // Vec growth requests at most twice the final length here. Charge
            // old plus new through growth/shrink, and the temporary leaf owner.
            let path_capacity = execution_mul(2, temporary_len)?;
            let path_scratch = execution_add(10, execution_mul(2, path_capacity)?)?;
            // tempfile's PathError and std's io::Error::Custom are private;
            // their inspected fields use the existing padded-layout bound.
            let path_error = execution_layout(&[
                execution_layout_field::<PathBuf>(),
                execution_layout_field::<io::Error>(),
            ])?;
            let custom_error = execution_layout(&[
                execution_layout_field::<io::ErrorKind>(),
                execution_layout_field::<Box<dyn std::error::Error + Send + Sync>>(),
            ])?;
            let error_scratch = execution_sum(&[
                temporary_len,
                path_error,
                execution_mul(2, custom_error)?,
                size_of::<String>(),
                "too many temporary files exist".len(),
            ])?;
            #[cfg(windows)]
            let native_scratch = {
                let old_units = execution_mul(2, execution_add(temporary_len, 1)?)?;
                let new_units = execution_mul(2, execution_add(target_len, 1)?)?;
                execution_sum(&[
                    execution_mul(
                        execution_mul(2, size_of::<u16>())?,
                        execution_add(old_units, new_units)?,
                    )?,
                    // SECURITY_ATTRIBUTES, IO_STATUS_BLOCK, deletion flags.
                    execution_layout(&[
                        execution_layout_field::<u32>(),
                        execution_layout_field::<*mut core::ffi::c_void>(),
                        execution_layout_field::<i32>(),
                    ])?,
                    execution_layout(&[
                        execution_layout_field::<*mut core::ffi::c_void>(),
                        execution_layout_field::<usize>(),
                    ])?,
                    size_of::<u32>(),
                ])?
            };
            #[cfg(target_os = "linux")]
            let native_scratch = execution_add(
                execution_mul(2, size_of::<[u8; 256]>())?,
                size_of::<[u8; 384]>(),
            )?;
            let fixed = execution_sum(&[
                size_of::<tempfile::NamedTempFile>(),
                size_of::<tempfile::TempPath>(),
                size_of::<tempfile::PathPersistError>(),
                size_of::<tempfile::Builder<'_, '_>>(),
                size_of::<OpenOptions>(),
                size_of::<File>(),
                size_of::<PathBuf>(),
                size_of::<std::ffi::OsString>(),
                execution_mul(2, size_of::<Vec<u16>>())?,
                execution_mul(2, size_of::<io::Error>())?,
                size_of::<io::Result<()>>(),
                size_of::<std::path::Components<'_>>(),
                execution_mul(2, size_of::<&Path>())?,
                size_of::<&[&[u8]]>(),
                std::mem::size_of_val(chunks),
                size_of::<std::slice::Iter<'_, &[u8]>>(),
                // The already initialized tempfile RNG, reseed value, UTF-8 char.
                execution_mul(2, size_of::<u64>())?,
                size_of::<[u8; 4]>(),
            ])?;
            execution_sum(&[path_scratch, error_scratch, native_scratch, fixed])
        })()
        .map_err(|_| io::ErrorKind::OutOfMemory)?;
        if requested > grant {
            return Err(io::ErrorKind::OutOfMemory.into());
        }
        let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
        let written = (|| -> io::Result<()> {
            for chunk in chunks {
                temporary.as_file_mut().write_all(chunk)?;
            }
            temporary.as_file().sync_all()
        })();
        // into_temp_path closes the File before replacement or explicit cleanup.
        let temporary = temporary.into_temp_path();
        if let Err(error) = written {
            temporary.close()?;
            return Err(error);
        }
        match temporary.persist(path) {
            Ok(()) => Ok(()),
            Err(error) => {
                let tempfile::PathPersistError { error, path } = error;
                path.close()?;
                Err(error)
            }
        }
    }

    fn execution_real_prepare(
        store: &FactorWarehouseStore,
        fixture: &ExecutionRealFixture,
        retained: usize,
    ) -> PreparedArtifact {
        let plan = store
            .plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(retained),
            )
            .unwrap();
        assert!(plan.encoder_grant() >= fixture.bytes.capacity() + 65_536);
        let encoder = ExecutionRealEncoder {
            fixture,
            calls: Cell::new(0),
        };
        let prepared = store
            .put_execution_artifact(plan, &encoder, &fixture.bytes)
            .unwrap();
        assert_eq!(encoder.calls.get(), 1);
        assert!(
            prepared.manifest().validate().is_err(),
            "generic route must remain closed"
        );
        prepared
    }

    fn execution_real_compare(mut reader: WarehouseArtifactReader, expected: &[u8]) {
        let mut offset = 0_usize;
        let mut scratch = [0_u8; 4096];
        loop {
            let count = reader.read(&mut scratch).unwrap();
            if count == 0 {
                break;
            }
            let end = offset.checked_add(count).unwrap();
            assert_eq!(expected.get(offset..end).unwrap(), &scratch[..count]);
            offset = end;
        }
        assert_eq!(offset, expected.len());
        assert_eq!(reader.read(&mut scratch).unwrap(), 0);
    }

    fn execution_real_open_file(path: &Path) -> WarehouseFile {
        #[cfg(windows)]
        {
            windows::open_file(path).unwrap()
        }
        #[cfg(not(windows))]
        {
            File::open(path).unwrap()
        }
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_admission_real() {
        for role in ["small", "multi_chunk"] {
            let fixture = execution_real_fixture(role);
            let (_directory, store, _key) =
                execution_real_store(&fixture, "execution-real-admission");
            let encoder = ExecutionRealEncoder {
                fixture: &fixture,
                calls: Cell::new(0),
            };
            assert!(
                WarehouseArtifactManifest::plan(&encoder, store.inner.config.max_artifact_bytes)
                    .is_err()
            );
            assert_eq!(encoder.calls.get(), 0);
            let mut initialization =
                alfars_core::resource::AllocationLedger::new(fixture.operation_grant(0));
            store
                .execution_verify_initialized(&mut initialization)
                .unwrap();
            let exact = store
                .execution_publication_peak(fixture.bytes.capacity())
                .unwrap()
                .0
                .max(initialization.peak());
            assert!(exact <= fixture.operation_grant(0));
            let plan = store
                .plan_execution_artifact(
                    &fixture.entry.first_writer,
                    &fixture.entry.source_fingerprint,
                    exact,
                )
                .unwrap();
            assert!(plan.encoded_capacity >= fixture.bytes.capacity());
            drop(plan);
            match store.plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                exact - 1,
            ) {
                Err(PersistenceError::LimitExceeded(_)) => (),
                Ok(plan) => {
                    assert!(plan.encoded_capacity < fixture.bytes.capacity());
                    assert!(matches!(
                        store.put_execution_artifact(plan, &encoder, &fixture.bytes),
                        Err(PersistenceError::LimitExceeded(_))
                    ));
                }
                Err(error) => panic!("unexpected short-admission refusal: {error}"),
            }
            assert_eq!(encoder.calls.get(), 0);
            assert!(execution_groups(usize::MAX).is_err());
            assert!(execution_physical_bound(usize::MAX, usize::MAX).is_err());
            let (_other_dir, other, _other_key) =
                execution_real_store(&fixture, "execution-real-other");
            let crossed = store
                .plan_execution_artifact(
                    &fixture.entry.first_writer,
                    &fixture.entry.source_fingerprint,
                    exact,
                )
                .unwrap();
            assert!(
                other
                    .put_execution_artifact(crossed, &encoder, &fixture.bytes)
                    .is_err()
            );
            assert_eq!(encoder.calls.get(), 0);
            let exact_plan = store
                .plan_execution_artifact(
                    &fixture.entry.first_writer,
                    &fixture.entry.source_fingerprint,
                    exact,
                )
                .unwrap();
            let prepared = store
                .put_execution_artifact(exact_plan, &encoder, &fixture.bytes)
                .unwrap();
            assert_eq!(encoder.calls.get(), 1);
            assert!(
                prepared.manifest().validate().is_err(),
                "generic route must remain closed"
            );
            assert_eq!(
                prepared.manifest().total_uncompressed_bytes,
                fixture.bytes.len() as u64
            );
            assert_eq!(
                prepared.manifest().ordered_chunk_hashes.len(),
                fixture.bytes.len().div_ceil(ARTIFACT_CHUNK_BYTES)
            );
            for (bytes, hash) in fixture
                .bytes
                .chunks(ARTIFACT_CHUNK_BYTES)
                .zip(&prepared.manifest().ordered_chunk_hashes)
            {
                assert!(execution_digest_matches(Sha256::digest(bytes).into(), hash));
            }
            if role == "multi_chunk" {
                let limited_dir = tempfile::tempdir().unwrap();
                let mut cfg = config(limited_dir.path(), "execution-real-short-storage");
                cfg.max_artifact_bytes = (fixture.bytes.len() - 1) as u64;
                let limited = FactorWarehouseStore::open(&cfg).unwrap();
                limited.initialize().unwrap();
                let plan = limited
                    .plan_execution_artifact(
                        &fixture.entry.first_writer,
                        &fixture.entry.source_fingerprint,
                        fixture.operation_grant(prepared.retained_allocation_bytes().unwrap()),
                    )
                    .unwrap();
                let calls = encoder.calls.get();
                assert!(
                    limited
                        .put_execution_artifact(plan, &encoder, &fixture.bytes)
                        .is_err()
                );
                assert_eq!(encoder.calls.get(), calls);
            }
            drop(prepared);
            if role == "small" {
                execution_real_reuse_case(&fixture);
            }
        }
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_profile_rejections_real() {
        let fixture = execution_real_fixture("small");
        let (directory, store, _key) = execution_real_store(&fixture, "execution-real-profile");
        let prepared = execution_real_prepare(&store, &fixture, 0);
        let path = &prepared.object.staged_path;
        let physical_pin = ExecutionRealPin {
            path: path.clone(),
            sha256: prepared.object.file_sha256.clone(),
        };
        let mut physical = execution_real_read(&physical_pin, 32 * 1024 * 1024);
        let manifest = prepared.manifest().clone();
        let retained = prepared.retained_allocation_bytes().unwrap()
            + physical.capacity()
            + execution_manifest_heap(&manifest).unwrap()
            + std::mem::size_of::<WarehouseArtifactManifest>();
        let footer_len_at = physical.len() - 8;
        let footer_len = u32::from_le_bytes(
            physical[footer_len_at..footer_len_at + 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let footer = footer_len_at.checked_sub(footer_len).unwrap();
        assert_eq!(&physical[footer..footer + 3], &[0x15, 0x02, 0x19]);
        let negative_path = directory.path().join("profile-negative.parquet");
        // Each case alters framing of the genuine profile and restores it before
        // the next case. No synthetic positive Parquet or substitute E is produced.
        let cases: &[(&str, usize, &[u8])] = &[
            ("leading magic", 0, b"X"),
            ("trailing magic", physical.len() - 1, b"X"),
            ("oversized footer", footer_len_at, &[0xff, 0xff, 0xff, 0x7f]),
            ("unknown first footer field", footer, &[0x25]),
            ("reordered first footer field", footer, &[0x35]),
            ("duplicate first footer field", footer + 2, &[0x05]),
            ("schema list type", footer + 3, &[0xfd]),
            (
                "oversized schema list",
                footer + 4,
                &[0xfe, 0xff, 0xff, 0xff, 0x0f],
            ),
            (
                "overflow version varint",
                footer + 1,
                &[0xff, 0xff, 0xff, 0xff, 0x7f],
            ),
            ("dictionary first page", 5, &[0x04]),
            ("overflow page body", 7, &[0xff, 0xff, 0xff, 0xff, 0x7f]),
        ];
        for (label, at, replacement) in cases {
            let end = at.checked_add(replacement.len()).unwrap();
            let mut original = [0_u8; 8];
            original[..replacement.len()].copy_from_slice(&physical[*at..end]);
            physical[*at..end].copy_from_slice(replacement);
            execution_real_atomic_fixture(
                &negative_path,
                &[&physical],
                fixture.operation_grant(retained),
            )
            .unwrap();
            EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
            assert!(
                open_execution_artifact_file(
                    execution_real_open_file(&negative_path),
                    &manifest,
                    fixture.operation_grant(retained)
                )
                .is_err(),
                "{label}"
            );
            assert_eq!(
                EXECUTION_DECODER_ENTRIES.with(Cell::get),
                0,
                "{label} entered generic decoder"
            );
            physical[*at..end].copy_from_slice(&original[..replacement.len()]);
        }
        for keep in [4, footer, physical.len() - 1] {
            execution_real_atomic_fixture(
                &negative_path,
                &[&physical[..keep]],
                fixture.operation_grant(retained),
            )
            .unwrap();
            EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
            assert!(
                open_execution_artifact_file(
                    execution_real_open_file(&negative_path),
                    &manifest,
                    fixture.operation_grant(retained)
                )
                .is_err()
            );
            assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 0);
        }
        execution_real_atomic_fixture(
            &negative_path,
            &[&physical, &[0]],
            fixture.operation_grant(retained),
        )
        .unwrap();
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        assert!(
            open_execution_artifact_file(
                execution_real_open_file(&negative_path),
                &manifest,
                fixture.operation_grant(retained)
            )
            .is_err()
        );
        assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 0);
        // The unchanged genuine file must actually reach and survive the decoder.
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        let reader = open_execution_artifact_file(
            execution_real_open_file(path),
            &manifest,
            fixture.operation_grant(retained),
        )
        .unwrap();
        assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 1);
        execution_real_compare(reader, &fixture.bytes);
        drop(physical);
        drop(manifest);
        execution_real_additional_profile_cases(&fixture, &prepared);
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_handle_lifetime_real() {
        let fixture = execution_real_fixture("multi_chunk");
        let (directory, store, key) = execution_real_store(&fixture, "execution-real-handle");
        let prepared = execution_real_prepare(&store, &fixture, 0);
        let checkpoint = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(prepared.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        let path = prepared.object.final_path.clone();
        let id = prepared.id().clone();
        drop(prepared); // Only the reader's immutable handle should exclude replacement.
        let reader = store
            .open_execution_checkpoint_artifact(
                &checkpoint,
                &id,
                fixture.operation_grant(checkpoint.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        assert!(reader.retained_allocation_bytes().unwrap() > 0);
        #[cfg(windows)]
        {
            assert!(OpenOptions::new().write(true).open(&path).is_err());
            assert!(fs::remove_file(&path).is_err());
            assert!(fs::rename(&path, directory.path().join("held-move.parquet")).is_err());
        }
        #[cfg(target_os = "linux")]
        {
            fs::remove_file(&path).unwrap();
            assert!(!path.exists());
        }
        execution_real_compare(reader, &fixture.bytes);
        #[cfg(windows)]
        {
            let moved = directory.path().join("after-reader-drop.parquet");
            fs::rename(&path, &moved).unwrap();
            fs::rename(moved, &path).unwrap();
        }
        #[cfg(target_os = "linux")]
        assert!(
            store
                .open_execution_checkpoint_artifact(
                    &checkpoint,
                    &id,
                    fixture.operation_grant(checkpoint.retained_allocation_bytes().unwrap())
                )
                .is_err()
        );
        drop(checkpoint);
        drop(id);
        drop(path);
        drop(store);
        directory.close().unwrap();
    }

    #[test]
    #[ignore = "requires an independently accepted genuine Data carrier capture and serial resource release"]
    fn execution_artifact_checkpoint_reopen_real() {
        let fixture = execution_real_fixture("small");
        let (_directory, store, key) = execution_real_store(&fixture, "execution-real-checkpoint");
        let absent = store
            .execution_checkpoint(&key, fixture.operation_grant(0))
            .unwrap();
        assert!(absent.is_none());
        let absent_peak = checkpoint::EXECUTION_LOOKUP_PEAK.with(Cell::get);
        assert!(absent_peak != 0);
        assert!(
            store
                .execution_checkpoint(&key, absent_peak)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            store.execution_checkpoint(&key, absent_peak - 1),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert!(matches!(
            store.execution_checkpoint_lease(&key, 0),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert!(matches!(
            store.execution_checkpoint(&key, 0),
            Err(PersistenceError::LimitExceeded(_))
        ));
        let lease = store
            .execution_checkpoint_lease(&key, fixture.operation_grant(0))
            .unwrap();
        let lease_bytes = lease.retained_allocation_bytes().unwrap();
        assert!(matches!(
            store.execution_checkpoint_lease(&key, fixture.operation_grant(lease_bytes)),
            Err(PersistenceError::WriterBusy)
        ));
        let prepared = execution_real_prepare(&store, &fixture, lease_bytes);
        let owner_bytes = lease_bytes + prepared.retained_allocation_bytes().unwrap();
        // A staged genuine object alone is not a checkpoint or executable resume.
        assert!(
            store
                .execution_checkpoint(&key, fixture.operation_grant(owner_bytes))
                .unwrap()
                .is_none()
        );
        let first = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(owner_bytes),
            )
            .unwrap();
        let first_bytes = first.retained_allocation_bytes().unwrap();
        let identical = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(owner_bytes + first_bytes),
            )
            .unwrap();
        assert_eq!(first, identical);
        drop(identical);
        let loaded = store
            .execution_checkpoint(&key, fixture.operation_grant(owner_bytes + first_bytes))
            .unwrap()
            .unwrap();
        assert_eq!(loaded, first);
        let populated_peak = checkpoint::EXECUTION_LOOKUP_PEAK.with(Cell::get);
        drop(loaded);
        let exact_loaded = store
            .execution_checkpoint(&key, populated_peak)
            .unwrap()
            .unwrap();
        assert_eq!(exact_loaded, first);
        drop(exact_loaded);
        // The parser reserves half of the offered remaining grant plus its
        // overlap escrow. This successful high-water mark is not a minimal
        // grant oracle; its one-byte-short boundary remains a separate probe.
        checkpoint::execution_probe_genuine_decode_boundary(
            &store,
            &key,
            &first,
            fixture.operation_grant(owner_bytes + first_bytes),
        );
        checkpoint::EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT.with(|armed| armed.set(true));
        assert!(
            store
                .save_execution_checkpoint(
                    &key,
                    Some(&first.deterministic_fingerprint),
                    &prepared,
                    &[],
                    fixture.operation_grant(owner_bytes + first_bytes)
                )
                .is_err()
        );
        assert!(!checkpoint::EXECUTION_FAIL_BEFORE_HEAD_REPLACEMENT.with(Cell::get));
        let unchanged = store
            .execution_checkpoint(&key, fixture.operation_grant(owner_bytes + first_bytes))
            .unwrap()
            .unwrap();
        assert_eq!(unchanged, first);
        drop(unchanged);
        let second = store
            .save_execution_checkpoint(
                &key,
                Some(&first.deterministic_fingerprint),
                &prepared,
                &[],
                fixture.operation_grant(owner_bytes + first_bytes),
            )
            .unwrap();
        assert_eq!(second.revision, first.revision + 1);
        let retained = owner_bytes + first_bytes + second.retained_allocation_bytes().unwrap();
        assert!(
            store
                .open_execution_checkpoint_artifact(
                    &first,
                    prepared.id(),
                    fixture.operation_grant(retained)
                )
                .is_err()
        );
        let absent_id = WarehouseArtifactId::from_digest(Sha256::digest(&fixture.bytes).into());
        assert_ne!(&absent_id, prepared.id());
        assert!(matches!(
            store.open_execution_checkpoint_artifact(
                &second,
                &absent_id,
                fixture.operation_grant(retained)
            ),
            Err(PersistenceError::NotFound)
        ));
        let reader = store
            .open_execution_checkpoint_artifact(
                &second,
                prepared.id(),
                fixture.operation_grant(retained),
            )
            .unwrap();
        execution_real_compare(reader, &fixture.bytes);
        drop(lease);
        let new_lease = store
            .execution_checkpoint_lease(&key, fixture.operation_grant(retained - lease_bytes))
            .unwrap();
        let lease_peak = checkpoint::EXECUTION_LEASE_PEAK.with(Cell::get);
        drop(new_lease);
        assert!(lease_peak != 0);
        let exact_lease = store.execution_checkpoint_lease(&key, lease_peak).unwrap();
        drop(exact_lease);
        assert!(matches!(
            store.execution_checkpoint_lease(&key, lease_peak - 1),
            Err(PersistenceError::LimitExceeded(_))
        ));
        let uninitialized_dir = tempfile::tempdir().unwrap();
        let mut cfg = config(uninitialized_dir.path(), "execution-real-uninitialized");
        cfg.max_artifact_bytes = fixture.bytes.capacity().max(ARTIFACT_CHUNK_BYTES) as u64;
        let uninitialized = FactorWarehouseStore::open(&cfg).unwrap();
        assert!(
            uninitialized
                .execution_checkpoint_lease(&key, fixture.operation_grant(retained))
                .is_err()
        );
        assert!(
            uninitialized
                .execution_checkpoint(&key, fixture.operation_grant(retained))
                .is_err()
        );
        assert!(
            !uninitialized
                .inner
                .canonical_root
                .join("checkpoints")
                .exists()
        );
        drop(first);
        drop(second);
        drop(prepared);
        drop(store);
        drop(uninitialized);
        #[cfg(windows)]
        execution_real_postreplacement_recovery(&fixture);
        #[cfg(target_os = "linux")]
        execution_real_linux_native_gate(&fixture);
    }

    fn execution_real_unsigned(bytes: &[u8], cursor: &mut usize) -> u64 {
        let mut output = 0_u64;
        for index in 0..10 {
            let byte = bytes[*cursor];
            *cursor += 1;
            let low = u64::from(byte & 127);
            assert!(index != 9 || low <= 1);
            output |= low << (7 * index);
            if byte < 128 {
                return output;
            }
        }
        panic!("unchanged genuine footer contains an overflowing varint");
    }

    fn execution_real_patch_unsigned(
        bytes: &mut Vec<u8>,
        value_start: usize,
        value_end: usize,
        value: u64,
    ) {
        let original_footer_len =
            u32::from_le_bytes(bytes[bytes.len() - 8..bytes.len() - 4].try_into().unwrap())
                as usize;
        let mut encoded = [0_u8; 10];
        let mut remaining = value;
        let mut count = 0;
        loop {
            let low = (remaining & 127) as u8;
            remaining >>= 7;
            encoded[count] = low | if remaining == 0 { 0 } else { 128 };
            count += 1;
            if remaining == 0 {
                break;
            }
        }
        bytes.try_reserve_exact(10).unwrap();
        drop(bytes.splice(value_start..value_end, encoded[..count].iter().copied()));
        let updated = original_footer_len
            .checked_sub(value_end - value_start)
            .and_then(|length| length.checked_add(count))
            .unwrap();
        let end = bytes.len();
        bytes[end - 8..end - 4].copy_from_slice(&u32::try_from(updated).unwrap().to_le_bytes());
    }

    fn execution_real_corruption(
        fixture: &ExecutionRealFixture,
        manifest: &WarehouseArtifactManifest,
        physical: &[u8],
        retained: usize,
        label: &str,
        rejected_before_decoder: bool,
        mutate: impl FnOnce(&mut Vec<u8>),
    ) {
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("genuine-negative.parquet");
        let mut changed = Vec::new();
        changed.try_reserve_exact(physical.len() + 16).unwrap();
        changed.extend_from_slice(physical);
        mutate(&mut changed);
        let grant = fixture.operation_grant(execution_add(retained, changed.capacity()).unwrap());
        execution_real_atomic_fixture(&path, &[&changed], grant).unwrap();
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        let result = open_execution_artifact_file(execution_real_open_file(&path), manifest, grant)
            .and_then(|reader| execution_validate_reader(reader, None));
        assert!(result.is_err(), "{label} was accepted");
        assert_eq!(
            EXECUTION_DECODER_ENTRIES.with(Cell::get),
            usize::from(!rejected_before_decoder),
            "{label} reached the wrong validation phase"
        );
    }

    fn execution_real_additional_profile_cases(
        fixture: &ExecutionRealFixture,
        prepared: &PreparedArtifact,
    ) {
        let physical = execution_real_read(
            &ExecutionRealPin {
                path: prepared.object.staged_path.clone(),
                sha256: prepared.object.file_sha256.clone(),
            },
            32 * 1024 * 1024,
        );
        let retained = prepared.retained_allocation_bytes().unwrap() + physical.capacity();
        let end = physical.len();
        let footer_len =
            u32::from_le_bytes(physical[end - 8..end - 4].try_into().unwrap()) as usize;
        let footer_start = end - 8 - footer_len;
        let name = b"format_version";
        let mut marker = vec![0x19, 0x18, name.len() as u8];
        marker.extend_from_slice(name);
        let column_name_at = footer_start
            + physical[footer_start..end - 8]
                .windows(marker.len())
                .position(|window| window == marker)
                .unwrap();
        let codec = column_name_at + marker.len() + 1;
        assert_eq!(&physical[codec - 1..codec + 4], &[0x15, 0, 0x16, 2, 0x16]);
        let mut cursor = codec + 4;
        let span_start = cursor;
        let span = execution_real_unsigned(&physical, &mut cursor);
        let span_end = cursor;
        assert_eq!(physical[cursor], 0x16);
        cursor += 1;
        assert_eq!(execution_real_unsigned(&physical, &mut cursor), span);
        assert_eq!(physical[cursor], 0x26);
        cursor += 1;
        let offset_start = cursor;
        assert_eq!(execution_real_unsigned(&physical, &mut cursor), 8); // Zigzag: byte offset4.
        let offset_end = cursor;
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "compressed codec declaration",
            true,
            |bytes| bytes[codec] = 2,
        );
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "oversized column count",
            true,
            |bytes| execution_real_patch_unsigned(bytes, codec + 2, codec + 3, u64::MAX),
        );
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "unequal declared body sizes",
            true,
            |bytes| execution_real_patch_unsigned(bytes, span_start, span_end, span + 2),
        );
        for (label, offset) in [
            ("offset overlaps header", 3_u64),
            ("gap before first page", 5),
            ("offset reaches footer", footer_start as u64),
            ("offset overflow", i64::MAX as u64),
        ] {
            execution_real_corruption(
                fixture,
                prepared.manifest(),
                &physical,
                retained,
                label,
                true,
                |bytes| {
                    execution_real_patch_unsigned(
                        bytes,
                        offset_start,
                        offset_end,
                        offset.checked_mul(2).unwrap(),
                    )
                },
            );
        }
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "unsupported footer encryption field",
            true,
            |bytes| bytes[end - 9] = 0x8c,
        );
        for (label, text) in [
            (
                "changed source fingerprint",
                prepared.manifest().source_fingerprint.as_bytes(),
            ),
            (
                "changed complete hash",
                prepared.manifest().complete_payload_sha256.as_bytes(),
            ),
        ] {
            let at = physical[..footer_start]
                .windows(text.len())
                .position(|window| window == text)
                .unwrap();
            execution_real_corruption(
                fixture,
                prepared.manifest(),
                &physical,
                retained,
                label,
                false,
                |bytes| bytes[at] = if bytes[at] == b'0' { b'1' } else { b'0' },
            );
        }
        let payload_at = physical[..footer_start]
            .windows(fixture.bytes.len())
            .position(|window| window == fixture.bytes)
            .unwrap();
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "changed canonical content",
            false,
            |bytes| bytes[payload_at] ^= 1,
        );
        // A different created_by is valid Parquet metadata, but outside the closed
        // private profile. IDs and the genuine E remain unchanged. No Arrow/ZSTD
        // construction or fabricated positive market input is needed for collision.
        let creator = EXECUTION_CREATED_BY.as_bytes();
        let creator_at = footer_start
            + physical[footer_start..end - 8]
                .windows(creator.len())
                .position(|window| window == creator)
                .unwrap();
        execution_real_corruption(
            fixture,
            prepared.manifest(),
            &physical,
            retained,
            "same-ID nonprofile creator",
            true,
            |bytes| bytes[creator_at] ^= 1,
        );
        let (_collision_dir, collision, _key) =
            execution_real_store(fixture, "execution-real-profile-collision");
        let plan = collision
            .plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(retained),
            )
            .unwrap();
        let encoder = ExecutionRealEncoder {
            fixture,
            calls: Cell::new(0),
        };
        let collision_prepared = collision
            .put_execution_artifact(plan, &encoder, &fixture.bytes)
            .unwrap();
        let destination = collision_prepared.object.final_path.clone();
        drop(collision_prepared);
        fs::create_dir_all(destination.parent().unwrap()).unwrap();
        let mut changed = physical;
        changed[creator_at] ^= 1;
        execution_real_atomic_fixture(&destination, &[&changed], fixture.operation_grant(retained))
            .unwrap();
        let before_hash: [u8; 32] = Sha256::digest(&changed).into();
        let plan = collision
            .plan_execution_artifact(
                &fixture.entry.first_writer,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(retained),
            )
            .unwrap();
        EXECUTION_DECODER_ENTRIES.with(|count| count.set(0));
        assert!(
            collision
                .put_execution_artifact(plan, &encoder, &fixture.bytes)
                .is_err()
        );
        assert_eq!(EXECUTION_DECODER_ENTRIES.with(Cell::get), 0);
        let unchanged = execution_real_read(
            &ExecutionRealPin {
                path: destination,
                sha256: hex_digest(before_hash),
            },
            32 * 1024 * 1024,
        );
        assert_eq!(unchanged, changed);
    }

    fn execution_real_reuse_case(fixture: &ExecutionRealFixture) {
        let (_directory, store, key) = execution_real_store(fixture, "execution-real-first-writer");
        let prepared = execution_real_prepare(&store, fixture, 0);
        let first_bytes = prepared.retained_allocation_bytes().unwrap();
        let head = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(first_bytes),
            )
            .unwrap();
        let mut later = fixture.entry.first_writer.clone();
        later.attempted_at_micros = later.attempted_at_micros.checked_add(1).unwrap();
        let plan = store
            .plan_execution_artifact(
                &later,
                &fixture.entry.source_fingerprint,
                fixture.operation_grant(first_bytes + head.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        let encoder = ExecutionRealEncoder {
            fixture,
            calls: Cell::new(0),
        };
        let reused = store
            .put_execution_artifact(plan, &encoder, &fixture.bytes)
            .unwrap();
        assert_eq!(reused.id(), prepared.id());
        assert_eq!(reused.first_writer, fixture.entry.first_writer);
        assert_eq!(reused.object.file_sha256, prepared.object.file_sha256);
        assert_eq!(reused.object.byte_len, prepared.object.byte_len);
    }

    #[cfg(windows)]
    fn execution_real_postreplacement_recovery(fixture: &ExecutionRealFixture) {
        let (_directory, store, key) = execution_real_store(fixture, "execution-real-recovery");
        let prepared = execution_real_prepare(&store, fixture, 0);
        let retained = prepared.retained_allocation_bytes().unwrap();
        windows::execution_fail_after_next_head_replacement();
        assert!(
            store
                .save_execution_checkpoint(
                    &key,
                    None,
                    &prepared,
                    &[],
                    fixture.operation_grant(retained)
                )
                .is_err()
        );
        // A visible head is recovered using the real native path after the injected
        // replacement boundary, without fabricating a completed original call.
        let recovered = store
            .execution_checkpoint(&key, fixture.operation_grant(retained))
            .unwrap()
            .expect("head replacement must have become visible before injected failure");
        assert_eq!(recovered.revision, 1);
        let reader = store
            .open_execution_checkpoint_artifact(
                &recovered,
                prepared.id(),
                fixture.operation_grant(retained + recovered.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        execution_real_compare(reader, &fixture.bytes);
        let identical = store
            .save_execution_checkpoint(
                &key,
                None,
                &prepared,
                &[],
                fixture.operation_grant(retained + recovered.retained_allocation_bytes().unwrap()),
            )
            .unwrap();
        assert_eq!(identical, recovered);
    }

    #[cfg(target_os = "linux")]
    fn execution_real_linux_native_gate(fixture: &ExecutionRealFixture) {
        use std::os::unix::fs::symlink;
        struct ProbeChild(std::process::Child);
        impl Drop for ProbeChild {
            fn drop(&mut self) {
                if !matches!(self.0.try_wait(), Ok(Some(_))) {
                    let _ = self.0.kill();
                    let _ = self.0.wait();
                }
            }
        }
        fn external_lock(path: &Path) -> std::process::ExitStatus {
            let mut child = ProbeChild(
                Command::new("flock")
                    .args(["-n", "-E", "73"])
                    .arg(path)
                    .arg("true")
                    .spawn()
                    .unwrap(),
            );
            child.0.wait().unwrap()
        }
        let (directory, store, _) = execution_real_store(fixture, "execution-real-native-gate");
        let other = FactorWarehouseStore::open(store.config()).unwrap();
        let grant = fixture.operation_grant(0);
        let lock_path = store.root_join("locks/writer.lock");
        let alias_directory = tempfile::tempdir().unwrap();
        let alias_path = alias_directory.path().join("writer-alias");
        symlink(&lock_path, &alias_path).unwrap();
        let mut ledger = alfars_core::resource::AllocationLedger::new(grant);
        store
            .with_execution_writer_lock(&mut ledger, |held| {
                let mut nested =
                    alfars_core::resource::AllocationLedger::new(grant - held.current());
                assert!(matches!(
                    other.with_execution_writer_lock(&mut nested, |_| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                assert!(matches!(
                    other.with_writer_lock(|| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                let alias = File::open(&alias_path).unwrap();
                assert!(matches!(
                    alias.try_lock(),
                    Err(std::fs::TryLockError::WouldBlock)
                ));
                // A distinct process opens the same inode itself; no inherited lock
                // descriptor or process mutex can explain this refusal.
                let status = external_lock(&lock_path);
                assert_eq!(status.code(), Some(73));
                Ok(())
            })
            .unwrap();
        assert_eq!(ledger.current(), 0);
        let alias = File::open(&alias_path).unwrap();
        alias.try_lock().unwrap();
        drop(alias);
        assert!(external_lock(&lock_path).success());
        other
            .with_writer_lock(|| {
                let mut nested = alfars_core::resource::AllocationLedger::new(grant);
                assert!(matches!(
                    store.with_execution_writer_lock(&mut nested, |_| Ok(())),
                    Err(PersistenceError::WriterBusy)
                ));
                Ok(())
            })
            .unwrap();

        let authority_path = store.root_join("locks/distributed-authority.lock");
        let authority = File::open(&authority_path).unwrap();
        authority.try_lock().unwrap();
        let mut refused = alfars_core::resource::AllocationLedger::new(grant);
        assert!(matches!(
            store.with_execution_writer_lock(&mut refused, |_| Ok(())),
            Err(PersistenceError::AuthorityBusy)
        ));
        store
            .inner
            .coordinator_authority_state
            .store(1, Ordering::Release);
        let result = store.with_execution_writer_lock(&mut refused, |_| Ok(()));
        store
            .inner
            .coordinator_authority_state
            .store(0, Ordering::Release);
        assert!(matches!(result, Err(PersistenceError::AuthorityBusy)));
        store
            .inner
            .coordinator_authority_state
            .store(2, Ordering::Release);
        let result = store.with_execution_writer_lock(&mut refused, |_| Ok(()));
        store
            .inner
            .coordinator_authority_state
            .store(0, Ordering::Release);
        result.unwrap();
        drop(authority);

        let generation_temp = store.root_join("heads/.publication-generation.tmp");
        let namespace_temp = store.root_join("heads/.namespace-head.tmp");
        let target = alias_directory.path().join("unchanged-target");
        File::create(&generation_temp).unwrap().sync_all().unwrap();
        File::create(&target).unwrap().sync_all().unwrap();
        symlink(&target, &namespace_temp).unwrap();
        let mut cleanup = alfars_core::resource::AllocationLedger::new(grant);
        store
            .with_execution_writer_lock(&mut cleanup, |_| {
                assert_eq!(
                    fs::symlink_metadata(&generation_temp).unwrap_err().kind(),
                    io::ErrorKind::NotFound
                );
                assert_eq!(
                    fs::symlink_metadata(&namespace_temp).unwrap_err().kind(),
                    io::ErrorKind::NotFound
                );
                assert!(target.is_file());
                Ok(())
            })
            .unwrap();
        assert_eq!(cleanup.current(), 0);
        let foreign = store.root_join("heads/foreign-entry");
        File::create(&generation_temp).unwrap().sync_all().unwrap();
        File::create(&foreign).unwrap().sync_all().unwrap();
        let called = Cell::new(false);
        let mut rejected = alfars_core::resource::AllocationLedger::new(grant);
        assert!(
            store
                .with_execution_writer_lock(&mut rejected, |_| {
                    called.set(true);
                    Ok(())
                })
                .is_err()
        );
        assert!(!called.get());
        assert!(foreign.is_file() && generation_temp.is_file());
        fs::remove_file(foreign).unwrap();
        fs::remove_file(generation_temp).unwrap();

        // A fixed gate with unchanged initialized metadata has no adaptive
        // parser partition, so its observed request peak is a valid boundary.
        let mut measured = alfars_core::resource::AllocationLedger::new(grant);
        store
            .with_execution_writer_lock(&mut measured, |_| Ok(()))
            .unwrap();
        let exact = measured.peak();
        assert!(exact != 0);
        let mut enough = alfars_core::resource::AllocationLedger::new(exact);
        store
            .with_execution_writer_lock(&mut enough, |_| Ok(()))
            .unwrap();
        let mut short = alfars_core::resource::AllocationLedger::new(exact - 1);
        assert!(matches!(
            store.with_execution_writer_lock(&mut short, |_| Ok(())),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(short.current(), 0);
        drop(other);
        drop(store);
        directory.close().unwrap();
        alias_directory.close().unwrap();
    }

    struct BytesEncoder {
        kind: String,
        version: String,
        source: String,
        bytes: Vec<u8>,
    }

    impl CanonicalArtifactEncoder for BytesEncoder {
        fn artifact_kind(&self) -> &str {
            &self.kind
        }

        fn semantic_version(&self) -> &str {
            &self.version
        }

        fn source_fingerprint(&self) -> &str {
            &self.source
        }

        fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
            sink.write_all(&self.bytes)
                .map_err(|error| integrity(format!("test encoder failed: {error}")))
        }
    }

    fn hex(character: char) -> String {
        std::iter::repeat_n(character, 64).collect()
    }

    pub(super) fn context(attempted_at_micros: u64) -> ArtifactWriteContext {
        ArtifactWriteContext {
            attempted_at_micros,
            code_git_hash: "0123456789abcdef".to_string(),
        }
    }

    pub(super) fn config(root: &Path, namespace: &str) -> FactorWarehouseConfig {
        FactorWarehouseConfig {
            format_version: WAREHOUSE_FORMAT_VERSION,
            research_namespace: namespace.to_string(),
            root: root.to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        }
    }

    fn store(namespace: &str) -> (tempfile::TempDir, FactorWarehouseStore, WarehouseForeignId) {
        let directory = tempfile::tempdir().unwrap();
        let store = FactorWarehouseStore::open(&config(directory.path(), namespace)).unwrap();
        store.initialize().unwrap();
        let family = WarehouseForeignId::parse(hex('f')).unwrap();
        (directory, store, family)
    }

    #[cfg(target_os = "linux")]
    fn private_tempdir() -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        fs::set_permissions(directory.path(), fs::Permissions::from_mode(0o700)).unwrap();
        directory
    }

    #[cfg(target_os = "linux")]
    fn research_local_config(root: &Path) -> alfars_persistence::ResearchLocalPersistenceConfig {
        alfars_persistence::ResearchLocalPersistenceConfig {
            root: root.to_path_buf(),
            limits: alfars_persistence::PersistenceLimits {
                max_key_bytes: 256,
                max_record_bytes: 1024 * 1024,
                max_records: 32,
                max_state_bytes: 8 * 1024 * 1024,
                max_stale_tmp_entries: 16,
                max_task_allocation_bytes: 32 * 1024 * 1024,
            },
        }
    }

    #[cfg(target_os = "linux")]
    fn transfer_config(root: &Path) -> alfars_persistence::ResearchTransferStoreConfig {
        alfars_persistence::ResearchTransferStoreConfig {
            root: root.to_path_buf(),
            max_blob_bytes: 1024 * 1024,
            max_total_bytes: 8 * 1024 * 1024,
            max_blob_count: 32,
            buffer_bytes: 4096,
            max_task_allocation_bytes: 8 * 1024 * 1024,
        }
    }

    #[cfg(target_os = "linux")]
    fn authority_binding(
        journal: &alfars_persistence::ResearchLocalPersistenceStore,
        warehouse: &FactorWarehouseStore,
        transfer: &alfars_persistence::ResearchTransferStore,
    ) -> alfars_persistence::ResearchCoordinatorAuthorityBinding {
        alfars_persistence::ResearchCoordinatorAuthorityBinding::new(
            alfars_persistence::ResearchCoordinatorAuthorityBindingInput {
                journal_root: journal.root(),
                journal_schema: journal.schema(),
                warehouse_format_version: warehouse.config().format_version,
                warehouse_research_namespace: &warehouse.config().research_namespace,
                warehouse_root: &warehouse.config().root,
                transfer_root: transfer.root(),
                credential_set_fingerprint: hex('c'),
                worker_policy_fingerprint: hex('d'),
            },
        )
        .unwrap()
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn distributed_mining_second_authority_process_rejected() {
        const CHILD_ROOT: &str = "ALFARS_SECOND_AUTHORITY_WAREHOUSE_ROOT";
        const CHILD_JOURNAL: &str = "ALFARS_SECOND_AUTHORITY_JOURNAL_ROOT";
        const CHILD_TRANSFER: &str = "ALFARS_SECOND_AUTHORITY_TRANSFER_ROOT";
        const NAMESPACE: &str = "distributed-authority-test";

        if let (Ok(warehouse_root), Ok(journal_root), Ok(transfer_root)) = (
            std::env::var(CHILD_ROOT),
            std::env::var(CHILD_JOURNAL),
            std::env::var(CHILD_TRANSFER),
        ) {
            let warehouse =
                FactorWarehouseStore::open(&config(Path::new(&warehouse_root), NAMESPACE)).unwrap();
            let journal = alfars_persistence::ResearchLocalPersistenceStore::open(
                &research_local_config(Path::new(&journal_root)),
                "distributed-research-v1".into(),
            )
            .unwrap();
            let transfer = alfars_persistence::ResearchTransferStore::open(&transfer_config(
                Path::new(&transfer_root),
            ))
            .unwrap();
            let binding = authority_binding(&journal, &warehouse, &transfer);
            assert!(matches!(
                warehouse.open_coordinator_authority(&binding, &journal, &transfer),
                Err(PersistenceError::AuthorityBusy)
            ));
            return;
        }

        let warehouse_root = private_tempdir();
        let journal_root = private_tempdir();
        let second_journal_root = private_tempdir();
        let transfer_root = private_tempdir();
        let warehouse =
            FactorWarehouseStore::open(&config(warehouse_root.path(), NAMESPACE)).unwrap();
        warehouse.initialize().unwrap();
        let journal = alfars_persistence::ResearchLocalPersistenceStore::open(
            &research_local_config(journal_root.path()),
            "distributed-research-v1".into(),
        )
        .unwrap();
        let transfer =
            alfars_persistence::ResearchTransferStore::open(&transfer_config(transfer_root.path()))
                .unwrap();
        let binding = authority_binding(&journal, &warehouse, &transfer);
        let authority = warehouse
            .open_coordinator_authority(&binding, &journal, &transfer)
            .unwrap();
        assert_eq!(authority.binding(), &binding);

        let output = Command::new(std::env::current_exe().unwrap())
            .arg("persistence::factor_warehouse::local_parquet_tests::distributed_mining_second_authority_process_rejected")
            .arg("--exact")
            .arg("--test-threads=1")
            .env(CHILD_ROOT, warehouse_root.path())
            .env(CHILD_JOURNAL, second_journal_root.path())
            .env(CHILD_TRANSFER, transfer_root.path())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "second process did not reject the authority exactly: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let ordinary =
            FactorWarehouseStore::open(&config(warehouse_root.path(), NAMESPACE)).unwrap();
        let family = WarehouseForeignId::parse(hex('e')).unwrap();
        assert!(matches!(
            ordinary.claim_namespace(&family, &context(1)),
            Err(PersistenceError::AuthorityBusy)
        ));
        drop(authority);
        ordinary.claim_namespace(&family, &context(2)).unwrap();
    }

    pub(super) fn policy_batch(
        store: &FactorWarehouseStore,
        head: &NamespaceHeadRecord,
        family: &WarehouseForeignId,
        marker: char,
        attempted_at_micros: u64,
    ) -> WarehouseBatchDraft {
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::Definition,
            hex(marker),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            "definition-1",
            format!("policy-{marker}").into_bytes(),
            hex('a'),
            &context(attempted_at_micros),
        )
        .unwrap();
        WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap()
    }

    fn artifact_batch(
        store: &FactorWarehouseStore,
        head: &NamespaceHeadRecord,
        family: &WarehouseForeignId,
        artifact: &PreparedArtifact,
        attempted_at_micros: u64,
    ) -> WarehouseBatchDraft {
        let payload = serde_json::to_vec(&artifact.manifest).unwrap();
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::ArtifactCommit,
            artifact.id().as_str(),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            artifact.manifest.semantic_version.clone(),
            payload,
            artifact.manifest.source_fingerprint.clone(),
            &context(attempted_at_micros),
        )
        .unwrap();
        WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap()
    }

    pub(super) fn prepare_w1_batch(
        store: &FactorWarehouseStore,
        draft: WarehouseBatchDraft,
        artifacts: &[PreparedArtifact],
        context: &ArtifactWriteContext,
    ) -> Result<PreparedWarehouseBatch, PersistenceError> {
        let head = store.read_head()?.ok_or(PersistenceError::NotFound)?;
        let mut alias_entries = draft
            .rows
            .iter()
            .filter(|row| row.entity_kind == WarehouseEntityKind::CandidateAlias)
            .map(|row| {
                let mut key = row.subject_id.as_bytes().to_vec();
                key.extend_from_slice(row.entity_id.as_bytes());
                let value = FamilyQueryIndexValue::ImmutableRow {
                    entity_kind: row.entity_kind,
                    entity_id: row.entity_id.clone(),
                    payload_sha256: row.payload_sha256.clone(),
                }
                .encode()?;
                Ok(FamilyQueryIndexEntry { key, value })
            })
            .collect::<Result<Vec<_>, PersistenceError>>()?;
        alias_entries.sort_by(|left, right| left.key.cmp(&right.key));
        let projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, alias_entries)?;
        store.prepare_batch(draft, projection, artifacts, context)
    }

    fn policy_rows_batch(
        store: &FactorWarehouseStore,
        head: &NamespaceHeadRecord,
        family: &WarehouseForeignId,
        start: u64,
        count: usize,
        attempted_at_micros: u64,
    ) -> WarehouseBatchDraft {
        let rows = (0..count)
            .map(|offset| {
                let value = start + u64::try_from(offset).unwrap();
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    WarehouseEntityKind::Definition,
                    format!("{value:064x}"),
                    family.as_str(),
                    Some(family.as_str().to_string()),
                    None,
                    0,
                    "definition-1",
                    format!("policy-{value}").into_bytes(),
                    hex('a'),
                    &context(attempted_at_micros),
                )
                .unwrap()
            })
            .collect();
        WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap()
    }

    fn drain_orphan_session(
        store: &FactorWarehouseStore,
        limit: usize,
    ) -> (
        Vec<WarehouseOrphanObjectEntry>,
        Vec<WarehouseOrphanBatchEntry>,
        String,
    ) {
        let mut session = store.begin_orphan_audit().unwrap();
        let mut objects = Vec::new();
        let mut batches = Vec::new();
        let mut fingerprint = None;
        loop {
            let page = session.next_page(limit).unwrap();
            fingerprint.get_or_insert(page.snapshot_fingerprint.clone());
            objects.extend(page.orphan_objects);
            batches.extend(page.orphan_batches);
            if page.done {
                break;
            }
        }
        session.close().unwrap();
        (objects, batches, fingerprint.unwrap())
    }

    fn orphan_query_node(marker: char) -> FamilyQueryIndexNode {
        let value = FamilyQueryIndexValue::CurrentRelease {
            decision_event_id: hex(marker),
            decision_payload_sha256: hex('a'),
            alias_count: 1,
            display_candidate_id: hex('b'),
            sorted_tags: vec!["orphan-query-node".into()],
            alias_projection_fingerprint: hex('c'),
        }
        .encode()
        .unwrap();
        FamilyQueryIndexNode::leaf(
            FamilyQueryIndexKind::CurrentReleases,
            vec![hex(marker).into_bytes()],
            vec![value],
        )
        .unwrap()
    }

    fn publish_orphan_artifact(
        store: &FactorWarehouseStore,
        marker: char,
        attempted_at_micros: u64,
    ) -> WarehouseArtifactId {
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex(marker),
                    bytes: format!("orphan-{marker}").into_bytes(),
                },
                &context(attempted_at_micros),
            )
            .unwrap();
        let id = artifact.id().clone();
        promote_immutable(&artifact.object).unwrap();
        id
    }

    fn publish_orphan_query_node(
        store: &FactorWarehouseStore,
        marker: char,
        attempted_at_micros: u64,
    ) -> WarehouseArtifactId {
        let artifact = store
            .put_query_index_node(&orphan_query_node(marker), &context(attempted_at_micros))
            .unwrap();
        let id = artifact.id().clone();
        promote_immutable(&artifact.object).unwrap();
        id
    }

    fn collect_live_query_ids(
        store: &FactorWarehouseStore,
        id: &WarehouseArtifactId,
        kind: FamilyQueryIndexKind,
        out: &mut std::collections::HashSet<WarehouseArtifactId>,
    ) {
        if !out.insert(id.clone()) {
            return;
        }
        let node = read_committed_query_node(store, id, kind).unwrap();
        for child in node.ordered_children {
            collect_live_query_ids(store, &child, kind, out);
        }
    }

    fn write_crash_fixture(path: &Path, bytes: &[u8]) {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(path)
            .unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
    }

    fn value_input<'a>(
        values: &'a [Option<f64>],
        missing: &'a [Option<CanonicalMissingReason>],
    ) -> CanonicalFactorValueInput<'a> {
        CanonicalFactorValueInput {
            value_semantics_fingerprint: "direction=positive;pipeline=none",
            stable_panel_version: b"owner-panel-version-and-axes",
            quality_evidence: b"owner-quality-evidence",
            values,
            missing,
        }
    }

    fn overwrite_for_tamper(path: &Path, bytes: &[u8]) {
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    fn factor_warehouse_exact_value_aliases_same_panel_only() {
        let values = [Some(1.25), None, Some(-0.0)];
        let missing = [None, Some(CanonicalMissingReason::Missing), None];
        let left = FactorValueContentId::derive(&value_input(&values, &missing)).unwrap();
        let right = FactorValueContentId::derive(&value_input(&values, &missing)).unwrap();
        assert_eq!(left, right);

        let mut other_panel = value_input(&values, &missing);
        other_panel.stable_panel_version = b"different-owner-panel-version-and-axes";
        assert_ne!(left, FactorValueContentId::derive(&other_panel).unwrap());
    }

    #[test]
    fn factor_warehouse_missing_reason_change_distinct_content_id() {
        let missing_only = [None];
        let missing_reason = [Some(CanonicalMissingReason::Missing)];
        let outside_reason = [Some(CanonicalMissingReason::NotInUniverse)];
        assert_ne!(
            FactorValueContentId::derive(&value_input(&missing_only, &missing_reason)).unwrap(),
            FactorValueContentId::derive(&value_input(&missing_only, &outside_reason)).unwrap()
        );
    }

    #[test]
    fn factor_warehouse_nan_payload_same_reason_same_content_id() {
        let missing_reason = [Some(CanonicalMissingReason::Missing)];
        let first_nan = [Some(f64::from_bits(0x7ff8_0000_0000_0001))];
        let second_nan = [Some(f64::from_bits(0x7ff8_0000_0000_0011))];
        assert_eq!(
            FactorValueContentId::derive(&value_input(&first_nan, &missing_reason)).unwrap(),
            FactorValueContentId::derive(&value_input(&second_nan, &missing_reason)).unwrap()
        );
    }

    #[test]
    fn factor_warehouse_equal_values_opposite_direction_not_aliased() {
        let present = [Some(1.0), Some(2.0)];
        let present_reasons = [None, None];
        let positive =
            FactorValueContentId::derive(&value_input(&present, &present_reasons)).unwrap();
        let mut negative = value_input(&present, &present_reasons);
        negative.value_semantics_fingerprint = "direction=negative;pipeline=none";
        assert_ne!(positive, FactorValueContentId::derive(&negative).unwrap());
    }

    struct ChangingEncoder(Cell<u8>);

    impl CanonicalArtifactEncoder for ChangingEncoder {
        fn artifact_kind(&self) -> &str {
            "owner-record"
        }

        fn semantic_version(&self) -> &str {
            "owner-record-2"
        }

        fn source_fingerprint(&self) -> &str {
            "owner-source-fingerprint"
        }

        fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
            let value = self.0.get();
            self.0.set(value.wrapping_add(1));
            sink.write_all(&[value; 32])
                .map_err(|error| integrity(format!("changing encoder failed: {error}")))
        }
    }

    #[test]
    fn factor_warehouse_artifact_streaming_bounded_two_pass() {
        let stable = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-2".to_string(),
            source: "owner-source-fingerprint".to_string(),
            bytes: vec![7; ARTIFACT_CHUNK_BYTES + 1],
        };
        let manifest =
            WarehouseArtifactManifest::plan(&stable, 2 * ARTIFACT_CHUNK_BYTES as u64).unwrap();
        assert_eq!(manifest.ordered_chunk_hashes.len(), 2);
        manifest
            .verify_second_pass(&stable, 2 * ARTIFACT_CHUNK_BYTES as u64)
            .unwrap();

        let changing = ChangingEncoder(Cell::new(1));
        let manifest =
            WarehouseArtifactManifest::plan(&changing, ARTIFACT_CHUNK_BYTES as u64).unwrap();
        assert!(
            manifest
                .verify_second_pass(&changing, ARTIFACT_CHUNK_BYTES as u64)
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_artifact_identity_independent_of_physical_layout() {
        let (_directory, store, _family) = store("artifact-identity-layout");
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: vec![7; ARTIFACT_CHUNK_BYTES + 17],
        };
        let first = store.put_artifact(&encoder, &context(1)).unwrap();
        let second = store.put_artifact(&encoder, &context(2)).unwrap();
        assert_eq!(first.id(), second.id());
        assert_eq!(first.manifest, second.manifest);
        assert_ne!(first.attempt, second.attempt);
        assert_ne!(first.object.staged_path, second.object.staged_path);
    }

    #[test]
    fn factor_warehouse_artifact_delayed_retry_first_writer_provenance_stable() {
        let (_directory, store, family) = store("artifact-delayed-retry");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: b"owner bytes remain content addressed".to_vec(),
        };
        let first = store.put_artifact(&encoder, &context(2)).unwrap();
        let batch = artifact_batch(&store, &head, &family, &first, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&first), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();

        let delayed = store.put_artifact(&encoder, &context(99)).unwrap();
        assert_eq!(first.id(), delayed.id());
        assert_eq!(first.manifest, delayed.manifest);
        let mut reader = store.open_artifact(first.id()).unwrap();
        assert_eq!(reader.first_writer_context(), &context(2));
        let mut observed = Vec::new();
        reader.read_to_end(&mut observed).unwrap();
        assert_eq!(observed, encoder.bytes);
    }

    #[test]
    fn factor_warehouse_committed_owner_wrong_envelope_rejected() {
        let (_directory, store, family) = store("owner-envelope-binding");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let owner_id = hex('f');
        let payload = b"canonical owner payload".to_vec();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "wrong-release-envelope".into(),
                    version: "factor-release-input-1".into(),
                    source: owner_id.clone(),
                    bytes: payload.clone(),
                },
                &context(2),
            )
            .unwrap();
        let owner = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::Release,
            owner_id.clone(),
            owner_id.clone(),
            Some(family.as_str().to_string()),
            None,
            0,
            "factor-release-input-1",
            payload,
            owner_id.clone(),
            &context(2),
        )
        .unwrap();
        let commit = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::ArtifactCommit,
            artifact.id().as_str(),
            owner_id,
            Some(family.as_str().to_string()),
            None,
            0,
            artifact.manifest.semantic_version.clone(),
            serde_json::to_vec(&artifact.manifest).unwrap(),
            artifact.manifest.source_fingerprint.clone(),
            &context(2),
        )
        .unwrap();
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family,
            head.batch_id,
            head.deterministic_fingerprint,
            vec![owner, commit],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&artifact), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        assert!(matches!(
            store.open_owner_bound_artifact(
                artifact.id(),
                WarehouseEntityKind::Release,
                "factor-release-input",
                "factor-release-input-1",
            ),
            Err(PersistenceError::FingerprintMismatch)
        ));
    }

    #[test]
    fn factor_warehouse_artifact_commit_requires_prepared_or_predecessor_object() {
        let (_directory, store, family) = store("artifact-commit-reverse-set");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"prepared but deliberately omitted".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let batch = artifact_batch(&store, &head, &family, &artifact, 2);
        assert!(matches!(
            prepare_w1_batch(&store, batch, &[], &context(2)),
            Err(PersistenceError::Integrity(_))
        ));
    }

    #[test]
    fn factor_warehouse_noncanonical_chunk_writer_rejected() {
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: vec![1; ARTIFACT_CHUNK_BYTES + 1],
        };
        let manifest =
            WarehouseArtifactManifest::plan(&encoder, 2 * ARTIFACT_CHUNK_BYTES as u64).unwrap();
        let mut foreign_format = manifest.clone();
        foreign_format.storage_format = "warehouse-artifact-configurable-chunks".into();
        assert!(foreign_format.validate().is_err());
        let mut missing_chunk = manifest;
        missing_chunk.ordered_chunk_hashes.pop();
        assert!(missing_chunk.validate().is_err());
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_same_family_idempotent() {
        let (_directory, store, family) = store("claim-same-family");
        let first = store.claim_namespace(&family, &context(1)).unwrap();
        let second = store.claim_namespace(&family, &context(2)).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.sequence, 0);
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_different_family_rejected() {
        let (_directory, store, family) = store("claim-different-family");
        store.claim_namespace(&family, &context(1)).unwrap();
        let foreign = WarehouseForeignId::parse(hex('e')).unwrap();
        assert!(matches!(
            store.claim_namespace(&foreign, &context(2)),
            Err(PersistenceError::Conflict(_))
        ));
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_concurrent_different_family_one_winner() {
        let (_directory, store, family) = store("claim-concurrent-family");
        let foreign = WarehouseForeignId::parse(hex('e')).unwrap();
        let left = store.clone();
        let right = store.clone();
        let first = std::thread::spawn(move || left.claim_namespace(&family, &context(1)));
        let second = std::thread::spawn(move || right.claim_namespace(&foreign, &context(2)));
        let outcomes = [first.join().unwrap(), second.join().unwrap()];
        assert_eq!(outcomes.iter().filter(|result| result.is_ok()).count(), 1);
        assert_eq!(
            outcomes
                .iter()
                .filter(|result| matches!(
                    result,
                    Err(PersistenceError::WriterBusy | PersistenceError::Conflict(_))
                ))
                .count(),
            1
        );
    }

    #[test]
    fn factor_warehouse_parquet_namespace_claim_crash_and_lost_ack() {
        let (directory, store, family) = store("claim-restart");
        let expected = store.claim_namespace(&family, &context(1)).unwrap();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "claim-restart")).unwrap();
        let observed = reopened.claim_namespace(&family, &context(2)).unwrap();
        assert_eq!(expected, observed);
    }

    #[test]
    fn factor_warehouse_parquet_publish_requires_prepared_capability() {
        let (_directory, store, family) = store("prepared-capability");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        assert_eq!(store.committed_view().unwrap().head().sequence, 1);
    }

    #[test]
    fn factor_warehouse_parquet_prepared_handle_loss_reencodes_without_scan() {
        let (_directory, store, _family) = store("prepared-reencode");
        let encoder = BytesEncoder {
            kind: "owner-record".to_string(),
            version: "owner-record-1".to_string(),
            source: hex('a'),
            bytes: b"immutable owner bytes".to_vec(),
        };
        let first = store.put_artifact(&encoder, &context(1)).unwrap();
        let second = store.put_artifact(&encoder, &context(2)).unwrap();
        assert_eq!(first.id(), second.id());
        assert_ne!(first.attempt, second.attempt);
    }

    #[test]
    fn factor_warehouse_partial_artifact_invisible() {
        let (_directory, store, _family) = store("partial-invisible");
        let prepared = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"not committed".to_vec(),
                },
                &context(1),
            )
            .unwrap();
        assert!(matches!(
            store.open_artifact(prepared.id()),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    fn factor_warehouse_official_view_excludes_orphan_artifacts() {
        let (_directory, store, family) = store("orphan-invisible");
        store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"orphan bytes".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        promote_immutable(&prepared.object).unwrap();
        assert!(matches!(
            store.open_artifact(prepared.id()),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    fn factor_warehouse_orphan_audit_reference_safe() {
        let (_directory, store, family) = store("orphan-reference-safe");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let committed = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('a'),
                    bytes: b"committed bytes".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let committed_id = committed.id().clone();
        let batch = artifact_batch(&store, &head, &family, &committed, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&committed), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();

        let orphan = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".to_string(),
                    version: "owner-record-1".to_string(),
                    source: hex('b'),
                    bytes: b"orphan bytes".to_vec(),
                },
                &context(3),
            )
            .unwrap();
        let orphan_id = orphan.id().clone();
        promote_immutable(&orphan.object).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let mut session = store.begin_orphan_audit().unwrap();
        let report = session.next_page(64).unwrap();
        assert!(report.orphan_objects.iter().any(|entry| {
            entry.artifact_id == orphan_id
                && entry.kind == WarehouseOrphanObjectKind::OrdinaryArtifact
        }));
        assert!(
            !report
                .orphan_objects
                .iter()
                .any(|entry| entry.artifact_id == committed_id)
        );
        assert!(report.done);
        session.close().unwrap();
        let mut reader = store.open_artifact(&committed_id).unwrap();
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, b"committed bytes");
    }

    #[test]
    fn factor_warehouse_orphan_audit_interrupted_resume_bounded() {
        let (_directory, store, family) = store("orphan-resume");
        store.claim_namespace(&family, &context(1)).unwrap();
        let mut ids = Vec::new();
        for marker in [b'a', b'b', b'c'] {
            let artifact = store
                .put_artifact(
                    &BytesEncoder {
                        kind: "owner-record".to_string(),
                        version: "owner-record-1".to_string(),
                        source: hex(marker as char),
                        bytes: vec![marker; 8],
                    },
                    &context(u64::from(marker)),
                )
                .unwrap();
            ids.push(artifact.id().clone());
            promote_immutable(&artifact.object).unwrap();
        }
        std::thread::sleep(Duration::from_millis(2));
        let mut observed = std::collections::HashSet::new();
        let mut session = store.begin_orphan_audit().unwrap();
        let mut done = false;
        for _ in 0..8 {
            let page = session.next_page(2).unwrap();
            observed.extend(
                page.orphan_objects
                    .into_iter()
                    .map(|entry| entry.artifact_id),
            );
            done = page.done;
            if done {
                break;
            }
        }
        session.close().unwrap();
        assert!(ids.iter().all(|id| observed.contains(id)));
        assert!(done, "bounded orphan session did not terminate");
    }

    #[test]
    fn factor_warehouse_orphan_audit_four_domains_stable_complete() {
        let (_directory, store, family) = store("orphan-four-domains");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let ordinary = publish_orphan_artifact(&store, 'd', 2);
        let query = publish_orphan_query_node(&store, 'd', 3);
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 4),
            &[],
            &context(4),
        )
        .unwrap();
        let batch_id = prepared.batch.id.clone();
        promote_immutable(&prepared.batch_object).unwrap();
        promote_immutable(&prepared.manifest_object).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (objects, batches, _) = drain_orphan_session(&store, 2);
        assert!(objects.contains(&WarehouseOrphanObjectEntry {
            artifact_id: ordinary,
            kind: WarehouseOrphanObjectKind::OrdinaryArtifact,
        }));
        assert!(objects.contains(&WarehouseOrphanObjectEntry {
            artifact_id: query,
            kind: WarehouseOrphanObjectKind::QueryIndexNode,
        }));
        assert!(batches.contains(&WarehouseOrphanBatchEntry {
            batch_id,
            state: WarehouseOrphanBatchState::CompletePair,
        }));
    }

    #[test]
    fn factor_warehouse_orphan_shared_root_two_namespaces_reachability_exact() {
        let directory = tempfile::tempdir().unwrap();
        let left = FactorWarehouseStore::open(&config(directory.path(), "namespace-left")).unwrap();
        left.initialize().unwrap();
        let right =
            FactorWarehouseStore::open(&config(directory.path(), "namespace-right")).unwrap();
        right.initialize().unwrap();
        let left_family = WarehouseForeignId::parse(hex('a')).unwrap();
        let right_family = WarehouseForeignId::parse(hex('b')).unwrap();
        left.claim_namespace(&left_family, &context(1)).unwrap();
        right.claim_namespace(&right_family, &context(2)).unwrap();
        let mut session = left.begin_orphan_audit().unwrap();
        let page = session.next_page(64).unwrap();
        assert!(page.orphan_objects.is_empty());
        assert!(page.orphan_batches.is_empty());
        assert_eq!(page.referenced_query_index_node_count, 7);
        assert!(page.done);
        session.close().unwrap();
    }

    #[test]
    fn factor_warehouse_head_rejects_foreign_namespace_family_batch() {
        let directory = tempfile::tempdir().unwrap();
        let left =
            FactorWarehouseStore::open(&config(directory.path(), "head-owner-left")).unwrap();
        left.initialize().unwrap();
        let right =
            FactorWarehouseStore::open(&config(directory.path(), "head-owner-right")).unwrap();
        right.initialize().unwrap();
        let left_family = WarehouseForeignId::parse(hex('a')).unwrap();
        let right_family = WarehouseForeignId::parse(hex('b')).unwrap();
        let left_head = left.claim_namespace(&left_family, &context(1)).unwrap();
        let right_head = right.claim_namespace(&right_family, &context(2)).unwrap();
        let prepared = prepare_w1_batch(
            &right,
            policy_batch(&right, &right_head, &right_family, 'c', 3),
            &[],
            &context(3),
        )
        .unwrap();
        right.publish_batch(&prepared).unwrap();
        let right_head = right.committed_view().unwrap().head().clone();
        let forged = NamespaceHeadRecord::assemble(
            left_head.key,
            left_head.namespace,
            left_family,
            right_head.batch_id,
            right_head.sequence,
            right_head.query_roots,
        )
        .unwrap();
        write_crash_fixture(
            &left.head_path().unwrap(),
            &serde_json::to_vec(&forged).unwrap(),
        );
        assert!(matches!(
            left.committed_view(),
            Err(PersistenceError::FingerprintMismatch)
        ));
    }

    #[test]
    fn factor_warehouse_heads_foreign_entry_rejects_without_mutation() {
        let (directory, store, family) = store("heads-closed-shape");
        store.claim_namespace(&family, &context(1)).unwrap();
        let foreign = directory.path().join("heads/foreign-entry");
        write_crash_fixture(&foreign, b"must remain untouched");
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "heads-closed-shape")).unwrap();
        assert!(reopened.initialize().is_err());
        assert_eq!(fs::read(&foreign).unwrap(), b"must remain untouched");
        assert!(store.with_writer_lock(|| Ok(())).is_err());
        assert_eq!(fs::read(&foreign).unwrap(), b"must remain untouched");
    }

    #[test]
    fn factor_warehouse_orphan_query_index_node_kind_lossless() {
        let (_directory, store, family) = store("orphan-query-kind");
        store.claim_namespace(&family, &context(1)).unwrap();
        let query = publish_orphan_query_node(&store, 'd', 2);
        std::thread::sleep(Duration::from_millis(2));
        let (objects, _, _) = drain_orphan_session(&store, 1);
        assert_eq!(
            objects
                .into_iter()
                .find(|entry| entry.artifact_id == query)
                .unwrap()
                .kind,
            WarehouseOrphanObjectKind::QueryIndexNode
        );
    }

    #[test]
    fn factor_warehouse_orphan_session_observed_rows_no_page_skip() {
        let (_directory, store, family) = store("orphan-session-stable");
        store.claim_namespace(&family, &context(1)).unwrap();
        let first = publish_orphan_artifact(&store, 'a', 2);
        let second = publish_orphan_artifact(&store, 'b', 3);
        std::thread::sleep(Duration::from_millis(2));
        let mut session = store.begin_orphan_audit().unwrap();
        let later = publish_orphan_artifact(&store, 'c', 4);
        std::thread::sleep(Duration::from_millis(2));
        let mut observed = std::collections::HashSet::new();
        loop {
            let page = session.next_page(1).unwrap();
            observed.extend(
                page.orphan_objects
                    .into_iter()
                    .map(|entry| entry.artifact_id),
            );
            if page.done {
                break;
            }
        }
        session.close().unwrap();
        assert_eq!(
            observed,
            std::collections::HashSet::from([first.clone(), second.clone()])
        );
        assert!(!observed.contains(&later));
        let (next, _, _) = drain_orphan_session(&store, 2);
        let next = next
            .into_iter()
            .map(|entry| entry.artifact_id)
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            next,
            std::collections::HashSet::from([first, second, later])
        );
    }

    #[test]
    fn factor_warehouse_orphan_session_bounded_memory_spill_restart() {
        let directory = tempfile::tempdir().unwrap();
        let mut bounded = config(directory.path(), "orphan-spill-restart");
        bounded.max_query_rows = 2;
        let store = FactorWarehouseStore::open(&bounded).unwrap();
        store.initialize().unwrap();
        let family = WarehouseForeignId::parse(hex('f')).unwrap();
        store.claim_namespace(&family, &context(1)).unwrap();
        for (offset, marker) in ['1', '2', '3', '4', '5', '6', '7'].into_iter().enumerate() {
            publish_orphan_artifact(&store, marker, u64::try_from(offset + 2).unwrap());
        }
        std::thread::sleep(Duration::from_millis(2));
        let (first, _, first_fingerprint) = drain_orphan_session(&store, 2);
        assert_eq!(first.len(), 7);
        let reopened = FactorWarehouseStore::open(&bounded).unwrap();
        let (second, _, second_fingerprint) = drain_orphan_session(&reopened, 2);
        assert_eq!(first, second);
        assert_eq!(first_fingerprint, second_fingerprint);
        assert_eq!(
            fs::read_dir(directory.path().join("staging/maintenance"))
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn factor_warehouse_orphan_query_root_and_child_reachability_exact() {
        let (_directory, store, family) = store("orphan-live-query-tree");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_rows_batch(&store, &head, &family, 1, 130, 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&prepared).unwrap();
        let orphan = publish_orphan_query_node(&store, 'd', 3);
        std::thread::sleep(Duration::from_millis(2));
        let (objects, _, _) = drain_orphan_session(&store, 64);
        let head = store.committed_view().unwrap().head().clone();
        let mut live = std::collections::HashSet::new();
        for (root, kind) in [
            (
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
            ),
            (
                &head.query_roots.decision_history,
                FamilyQueryIndexKind::DecisionHistory,
            ),
            (
                &head.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
            ),
            (
                &head.query_roots.publication_order,
                FamilyQueryIndexKind::PublicationOrder,
            ),
            (
                &head.query_roots.entity_lookup,
                FamilyQueryIndexKind::EntityLookup,
            ),
            (
                &head.query_roots.dependency_reverse,
                FamilyQueryIndexKind::DependencyReverse,
            ),
            (
                &head.query_roots.reachable_artifacts,
                FamilyQueryIndexKind::ReachableArtifacts,
            ),
        ] {
            collect_live_query_ids(&store, root, kind, &mut live);
        }
        let query_orphans = objects
            .into_iter()
            .filter(|entry| entry.kind == WarehouseOrphanObjectKind::QueryIndexNode)
            .collect::<Vec<_>>();
        assert!(
            query_orphans
                .iter()
                .any(|entry| entry.artifact_id == orphan)
        );
        assert!(
            query_orphans
                .iter()
                .all(|entry| !live.contains(&entry.artifact_id))
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_orphan_staging_crash_cleanup_nofollow() {
        let (directory, store, family) = store("orphan-staging-cleanup");
        store.claim_namespace(&family, &context(1)).unwrap();
        let maintenance = directory.path().join("staging/maintenance");
        let abandoned = maintenance.join("audit-00000000-0000-4000-8000-000000000001");
        fs::create_dir(&abandoned).unwrap();
        write_crash_fixture(
            &abandoned.join("heads-empty.run"),
            b"partial maintenance state",
        );
        let session = store.begin_orphan_audit().unwrap();
        assert!(!abandoned.exists());
        session.close().unwrap();

        let target = directory.path().join("outside-maintenance-target");
        write_crash_fixture(&target, b"must survive");
        let symlink_attempt = maintenance.join("audit-00000000-0000-4000-8000-000000000002");
        fs::create_dir(&symlink_attempt).unwrap();
        std::os::unix::fs::symlink(&target, symlink_attempt.join("heads-empty.run")).unwrap();
        assert!(store.begin_orphan_audit().is_err());
        assert_eq!(fs::read(&target).unwrap(), b"must survive");
        assert!(symlink_attempt.join("heads-empty.run").exists());
        fs::remove_file(symlink_attempt.join("heads-empty.run")).unwrap();
        fs::remove_dir(&symlink_attempt).unwrap();

        let hardlink_attempt = maintenance.join("audit-00000000-0000-4000-8000-000000000003");
        fs::create_dir(&hardlink_attempt).unwrap();
        write_crash_fixture(&hardlink_attempt.join("heads-empty.run"), b"owner run");
        fs::hard_link(
            hardlink_attempt.join("heads-empty.run"),
            hardlink_attempt.join("reachable-query-empty.run"),
        )
        .unwrap();
        assert!(store.begin_orphan_audit().is_err());
        assert!(hardlink_attempt.join("heads-empty.run").exists());
        assert!(hardlink_attempt.join("reachable-query-empty.run").exists());
        fs::remove_file(hardlink_attempt.join("heads-empty.run")).unwrap();
        fs::remove_file(hardlink_attempt.join("reachable-query-empty.run")).unwrap();
        fs::remove_dir(&hardlink_attempt).unwrap();

        let foreign = maintenance.join("abandoned");
        fs::create_dir(&foreign).unwrap();
        write_crash_fixture(&foreign.join("heads-empty.run"), b"foreign attempt");
        assert!(store.begin_orphan_audit().is_err());
        assert!(foreign.exists(), "closed-shape failure must not mutate");
    }

    #[test]
    fn factor_warehouse_orphan_page_bounds_terminal_and_drop() {
        let (directory, store, family) = store("orphan-page-bounds");
        store.claim_namespace(&family, &context(1)).unwrap();
        for (offset, marker) in ['a', 'b', 'c'].into_iter().enumerate() {
            publish_orphan_artifact(&store, marker, u64::try_from(offset + 2).unwrap());
        }
        std::thread::sleep(Duration::from_millis(2));
        let mut session = store.begin_orphan_audit().unwrap();
        assert!(session.next_page(0).is_err());
        assert!(
            session
                .next_page(store.config().max_query_rows + 1)
                .is_err()
        );
        let first = session.next_page(2).unwrap();
        assert_eq!(first.orphan_objects.len(), 2);
        assert!(!first.done);
        drop(session);
        assert_eq!(
            fs::read_dir(directory.path().join("staging/maintenance"))
                .unwrap()
                .count(),
            0
        );
        let (_, _, _) = drain_orphan_session(&store, 3);
    }

    #[test]
    fn factor_warehouse_large_orphan_audit_publication_lock_sections_bounded() {
        let (_directory, store, family) = store("orphan-separate-lock");
        store.claim_namespace(&family, &context(1)).unwrap();
        for (offset, marker) in ['a', 'b', 'c', 'd'].into_iter().enumerate() {
            publish_orphan_artifact(&store, marker, u64::try_from(offset + 2).unwrap());
        }
        std::thread::sleep(Duration::from_millis(2));
        let session = store.begin_orphan_audit().unwrap();
        store.with_writer_lock(|| Ok(())).unwrap();
        session.close().unwrap();
    }

    #[test]
    fn factor_warehouse_publication_generation_precedes_final_path_mutation() {
        let (_directory, store, family) = store("generation-before-mutation");
        assert_eq!(store.read_publication_generation().unwrap().generation, 0);
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        assert_eq!(store.read_publication_generation().unwrap().generation, 1);
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        assert!(!prepared.batch_object.final_path.exists());
        store.publish_batch(&prepared).unwrap();
        assert!(prepared.batch_object.final_path.exists());
        assert_eq!(store.read_publication_generation().unwrap().generation, 2);
    }

    #[test]
    fn factor_warehouse_publication_generation_bootstrap_and_overflow_exact() {
        let directory = tempfile::tempdir().unwrap();
        let warehouse_config = config(directory.path(), "generation-bootstrap");
        let store = FactorWarehouseStore::open(&warehouse_config).unwrap();
        store.initialize().unwrap();
        assert_eq!(store.read_publication_generation().unwrap().generation, 0);
        fs::remove_file(store.publication_generation_path()).unwrap();
        let reopened = FactorWarehouseStore::open(&warehouse_config).unwrap();
        reopened.initialize().unwrap();
        assert_eq!(
            reopened.read_publication_generation().unwrap().generation,
            0
        );
        let maximum = WarehousePublicationGeneration::new(u64::MAX).unwrap();
        write_crash_fixture(
            &reopened.publication_generation_path(),
            &serde_json::to_vec(&maximum).unwrap(),
        );
        assert!(matches!(
            reopened.advance_publication_generation(),
            Err(PersistenceError::LimitExceeded(_))
        ));
        assert_eq!(
            reopened.read_publication_generation().unwrap().generation,
            u64::MAX
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_generation_and_head_temp_crash_recovery_nofollow() {
        let (directory, store, family) = store("generation-temp-recovery");
        store.claim_namespace(&family, &context(1)).unwrap();
        let heads = directory.path().join("heads");
        write_crash_fixture(
            &heads.join(".namespace-head.tmp"),
            b"crash-left partial head",
        );
        store.with_writer_lock(|| Ok(())).unwrap();
        assert!(!heads.join(".namespace-head.tmp").exists());

        let target = directory.path().join("temp-symlink-target");
        write_crash_fixture(&target, b"must remain unchanged");
        std::os::unix::fs::symlink(&target, heads.join(".publication-generation.tmp")).unwrap();
        store.with_writer_lock(|| Ok(())).unwrap();
        assert!(!heads.join(".publication-generation.tmp").exists());
        assert_eq!(fs::read(&target).unwrap(), b"must remain unchanged");
    }

    #[test]
    fn factor_warehouse_orphan_any_namespace_generation_change_discards_snapshot() {
        let directory = tempfile::tempdir().unwrap();
        let left =
            FactorWarehouseStore::open(&config(directory.path(), "generation-left")).unwrap();
        left.initialize().unwrap();
        let right =
            FactorWarehouseStore::open(&config(directory.path(), "generation-right")).unwrap();
        right.initialize().unwrap();
        left.claim_namespace(&WarehouseForeignId::parse(hex('a')).unwrap(), &context(1))
            .unwrap();
        let captured = left.read_publication_generation().unwrap().generation;
        right
            .claim_namespace(&WarehouseForeignId::parse(hex('b')).unwrap(), &context(2))
            .unwrap();
        assert!(matches!(
            left.validate_publication_generation_unchanged(captured),
            Err(PersistenceError::Conflict(_))
        ));
    }

    #[test]
    fn factor_warehouse_orphan_batch_manifest_pair_loss_exact() {
        let (_directory, store, family) = store("orphan-batch-halves");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch_only = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let manifest_only = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '2', 3),
            &[],
            &context(3),
        )
        .unwrap();
        promote_immutable(&batch_only.batch_object).unwrap();
        promote_immutable(&manifest_only.manifest_object).unwrap();
        std::thread::sleep(Duration::from_millis(2));
        let (_, batches, _) = drain_orphan_session(&store, 1);
        assert!(batches.contains(&WarehouseOrphanBatchEntry {
            batch_id: batch_only.batch.id,
            state: WarehouseOrphanBatchState::BatchOnly,
        }));
        assert!(batches.contains(&WarehouseOrphanBatchEntry {
            batch_id: manifest_only.batch.id,
            state: WarehouseOrphanBatchState::ManifestOnly,
        }));
    }

    #[test]
    fn factor_warehouse_orphan_cutoff_rollback_future_mtime_safe() {
        let (_directory, store, family) = store("orphan-future-mtime");
        store.claim_namespace(&family, &context(1)).unwrap();
        let id = publish_orphan_artifact(&store, 'a', 2);
        let path = store.artifact_path(&id, "owner-record");
        let future = std::time::SystemTime::now() + Duration::from_secs(3600);
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(future))
            .unwrap();
        let (objects, _, _) = drain_orphan_session(&store, 64);
        assert!(!objects.iter().any(|entry| entry.artifact_id == id));
        assert!(path.exists());
    }

    #[test]
    fn factor_warehouse_orphan_forward_clock_jump_advisory_only() {
        let (_directory, store, family) = store("orphan-forward-clock");
        store.claim_namespace(&family, &context(1)).unwrap();
        let id = publish_orphan_artifact(&store, 'a', 2);
        std::thread::sleep(Duration::from_millis(2));
        let (objects, _, _) = drain_orphan_session(&store, 64);
        assert!(objects.iter().any(|entry| entry.artifact_id == id));
        assert!(store.artifact_path(&id, "owner-record").exists());
        assert!(matches!(
            store.open_artifact(&id),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_internal_symlink_target_untouched() {
        factor_warehouse_path_escape_and_symlink_rejected();
    }

    #[test]
    fn factor_warehouse_parquet_crash_before_head_invisible() {
        let (_directory, store, family) = store("crash-before-head");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let _prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        assert_eq!(store.committed_view().unwrap().head().sequence, 0);
    }

    #[test]
    fn factor_warehouse_interrupted_batch_invisible() {
        factor_warehouse_parquet_crash_before_head_invisible();
    }

    #[test]
    fn factor_warehouse_parquet_crash_after_head_complete() {
        let (directory, store, family) = store("crash-after-head");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "crash-after-head")).unwrap();
        assert_eq!(reopened.committed_view().unwrap().head().sequence, 1);
    }

    #[test]
    fn factor_warehouse_parquet_lost_ack_retry_idempotent() {
        let (_directory, store, family) = store("lost-ack");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        store.publish_batch(&prepared).unwrap();
        assert_eq!(store.committed_view().unwrap().head().sequence, 1);
    }

    #[test]
    fn factor_warehouse_idempotent_retry_and_collision_reject() {
        let (_directory, store, family) = store("retry-collision");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".into(),
            version: "owner-record-1".into(),
            source: hex('a'),
            bytes: b"canonical owner bytes".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(2)).unwrap();
        let batch = artifact_batch(&store, &head, &family, &artifact, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&artifact), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        store.publish_batch(&prepared).unwrap();

        let conflicting = store.put_artifact(&encoder, &context(3)).unwrap();
        write_crash_fixture(&conflicting.object.staged_path, b"different parquet bytes");
        let conflicting_object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(&conflicting.object.staged_path).unwrap(),
            staged_path: conflicting.object.staged_path.clone(),
            final_path: conflicting.object.final_path.clone(),
            file_sha256: sha256_file(&conflicting.object.staged_path).unwrap(),
            byte_len: fs::metadata(&conflicting.object.staged_path).unwrap().len(),
        };
        assert!(matches!(
            promote_immutable(&conflicting_object),
            Err(PersistenceError::Collision(_))
        ));
    }

    #[test]
    fn factor_warehouse_nested_payload_tamper_rejected() {
        let (_directory, store, family) = store("nested-payload-tamper");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let mut batch = policy_batch(&store, &head, &family, '1', 2)
            .publish()
            .unwrap();
        batch.rows[0].payload[0] ^= 1;
        batch.rows[0].payload_sha256 = hex_digest(Sha256::digest(&batch.rows[0].payload).into());
        assert!(batch.validate().is_err());
    }

    #[test]
    fn factor_warehouse_policy_batch_has_no_fake_cohort() {
        let (_directory, store, family) = store("policy-no-fake-cohort");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::FamilyPolicy,
            hex('1'),
            family.as_str(),
            Some(family.as_str().to_string()),
            Some(hex('c')),
            0,
            "family-policy-1",
            b"policy".to_vec(),
            hex('a'),
            &context(2),
        )
        .unwrap();
        assert!(
            WarehouseBatchDraft::assemble(
                &store.config().research_namespace,
                WarehouseBatchTrigger::PolicyRevision,
                family,
                head.batch_id,
                head.deterministic_fingerprint,
                vec![row],
                store.config().max_batch_metadata_rows,
                store.config().max_batch_metadata_bytes,
            )
            .is_err()
        );
    }

    #[test]
    fn factor_warehouse_oversized_metadata_rejected_pre_evaluation() {
        let directory = tempfile::tempdir().unwrap();
        let mut bounded = config(directory.path(), "oversized-metadata");
        bounded.max_inline_metadata_bytes = 32;
        let store = FactorWarehouseStore::open(&bounded).unwrap();
        store.initialize().unwrap();
        let family = WarehouseForeignId::parse(hex('f')).unwrap();
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::FamilyPolicy,
            hex('1'),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            "family-policy-1",
            vec![7; 256],
            hex('a'),
            &context(2),
        )
        .unwrap();
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family,
            head.batch_id,
            head.deterministic_fingerprint,
            vec![row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        assert!(matches!(
            prepare_w1_batch(&store, batch, &[], &context(2)),
            Err(PersistenceError::LimitExceeded(_))
        ));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_parquet_concurrent_writer_rejected() {
        let (_directory, store, _family) = store("writer-busy");
        let (locked_tx, locked_rx) = mpsc::channel();
        let holder = store.clone();
        let thread = std::thread::spawn(move || {
            holder.with_writer_lock(|| {
                locked_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(100));
                Ok(())
            })
        });
        locked_rx.recv().unwrap();
        assert!(matches!(
            store.with_writer_lock(|| Ok(())),
            Err(PersistenceError::WriterBusy)
        ));
        thread.join().unwrap().unwrap();

        let ready = store.root_join("staging/process-writer-lock-ready");
        let mut process = std::process::Command::new("flock")
            .arg("-n")
            .arg(store.root_join("locks/writer.lock"))
            .arg("sh")
            .arg("-c")
            .arg("touch \"$1\"; sleep 2")
            .arg("factor-warehouse-lock-holder")
            .arg(&ready)
            .spawn()
            .expect("spawn a separate conforming lock holder");
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while !ready.exists() && std::time::Instant::now() < deadline {
            if process.try_wait().unwrap().is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(ready.exists(), "separate process never acquired the lock");
        let rejected = matches!(
            store.with_writer_lock(|| Ok(())),
            Err(PersistenceError::WriterBusy)
        );
        let _ = process.kill();
        process.wait().expect("wait for separate lock holder");
        assert!(
            rejected,
            "a separate same-host process must receive the lock"
        );
    }

    #[test]
    fn factor_warehouse_parquet_stale_predecessor_rejected() {
        let (_directory, store, family) = store("stale-predecessor");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let left = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let right = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '2', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&left).unwrap();
        assert!(matches!(
            store.publish_batch(&right),
            Err(PersistenceError::Conflict(_))
        ));
    }

    #[test]
    fn factor_warehouse_parquet_datafusion_committed_view_real_data() {
        let (_directory, store, family) = store("datafusion-view");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let expected_id = batch.rows[0].entity_id.clone();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let view = store.committed_view().unwrap();
        assert_eq!(view.head().sequence, 1);
        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::Definition),
                entity_id: Some(expected_id),
                subject_id: None,
                family_id: Some(family.as_str().to_string()),
                cohort_id: None,
                after: None,
                limit: 8,
            })
            .unwrap();
        assert_eq!(page.rows.len(), 1);
    }

    #[test]
    fn factor_warehouse_parquet_explicit_index_filter_projection_limit_real()
    -> Result<(), Box<dyn std::error::Error>> {
        let (_directory, store, family) = store("parquet-index-plan");
        let head = store.claim_namespace(&family, &context(1))?;
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let expected_id = batch.rows[0].entity_id.clone();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2))?;
        store.publish_batch(&prepared)?;
        let root = store
            .committed_view()?
            .head()
            .query_roots
            .entity_lookup
            .clone();
        let path = store.artifact_path(
            &root,
            &format!(
                "family-query-index-node-{}",
                FamilyQueryIndexKind::EntityLookup.tag()
            ),
        );
        let expected_key = {
            let mut key = WarehouseEntityKind::Definition.tag().to_be_bytes().to_vec();
            key.extend_from_slice(expected_id.as_bytes());
            key
        };
        let file = open_file(&path)?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        let schema = builder.schema();
        let row_kind_idx = schema.index_of("row_kind")?;
        let key_idx = schema.index_of("key")?;
        let value_idx = schema.index_of("value")?;
        let mask =
            ProjectionMask::roots(builder.parquet_schema(), [row_kind_idx, key_idx, value_idx]);
        let reader = builder.with_projection(mask).build()?;
        let mut matched = Vec::new();
        for batch in reader {
            let batch = batch?;
            assert_eq!(batch.num_columns(), 3);
            let batch_schema = batch.schema();
            let rk = batch_schema.index_of("row_kind")?;
            let k = batch_schema.index_of("key")?;
            let v = batch_schema.index_of("value")?;
            let row_kinds = batch
                .column(rk)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("row_kind column must be StringArray")?;
            let keys = batch
                .column(k)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or("key column must be BinaryArray")?;
            let values = batch
                .column(v)
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or("value column must be BinaryArray")?;
            for row in 0..batch.num_rows() {
                if row_kinds.value(row) != "leaf" {
                    continue;
                }
                let key = keys.value(row);
                let value = values.value(row);
                if key >= expected_key.as_slice() {
                    matched.push((key.to_vec(), value.to_vec()));
                }
            }
        }
        matched.sort_by(|a, b| a.0.cmp(&b.0));
        matched.truncate(1);
        assert_eq!(matched.len(), 1);
        assert!(matched[0].0.starts_with(&expected_key));
        let page = store.rows(&WarehouseQuery {
            entity_kind: Some(WarehouseEntityKind::Definition),
            entity_id: Some(expected_id),
            subject_id: None,
            family_id: Some(family.as_str().to_string()),
            cohort_id: None,
            after: None,
            limit: 1,
        })?;
        assert_eq!(page.rows.len(), 1);
        Ok(())
    }

    #[test]
    fn factor_warehouse_query_index_entity_lookup_tamper_rejected() {
        let (_directory, store, family) = store("query-index-entity-tamper");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2);
        let expected_id = batch.rows[0].entity_id.clone();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let root = store
            .committed_view()
            .unwrap()
            .head()
            .query_roots
            .entity_lookup
            .clone();
        let path = store.artifact_path(
            &root,
            &format!(
                "family-query-index-node-{}",
                FamilyQueryIndexKind::EntityLookup.tag()
            ),
        );
        // Simulate corruption after preparation capabilities have been dropped.
        // Live Windows capabilities deliberately deny mutation of these files.
        drop(prepared);
        overwrite_for_tamper(&path, b"not a query-index parquet object");

        assert!(
            store
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::Definition),
                    entity_id: Some(expected_id),
                    subject_id: None,
                    family_id: Some(family.as_str().to_string()),
                    cohort_id: None,
                    after: None,
                    limit: 1,
                })
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_query_index_path_copy_exact() {
        let (_directory, store, family) = store("query-path-copy");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let mut entries = Vec::new();
        for index in 0..130u64 {
            let release_id = format!("{index:064x}");
            let decision_event_id = format!("{:064x}", 10_000 + index);
            entries.push(FamilyQueryIndexEntry {
                key: release_id.into_bytes(),
                value: FamilyQueryIndexValue::CurrentRelease {
                    decision_event_id,
                    decision_payload_sha256: format!("{:064x}", 20_000 + index),
                    alias_count: index,
                    display_candidate_id: format!("{:064x}", 30_000 + index),
                    sorted_tags: vec![format!("tag-{index:03}")],
                    alias_projection_fingerprint: format!("{:064x}", 40_000 + index),
                }
                .encode()
                .unwrap(),
            });
        }
        let (current_root, artifacts) = store
            .path_copy_family_index(
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
                &entries,
                &context(2),
            )
            .unwrap();
        for artifact in &artifacts {
            store.validate_prepared_artifact(artifact).unwrap();
            promote_immutable(&artifact.object).unwrap();
        }
        let mut observed = Vec::new();
        collect_query_index_entries(
            &store,
            &current_root,
            FamilyQueryIndexKind::CurrentReleases,
            None,
            130,
            &mut observed,
        )
        .unwrap();
        assert_eq!(observed, entries);
    }

    #[test]
    fn factor_warehouse_all_query_roots_restart_and_keyset_1000x() {
        let (directory, store, family) = store("all-roots-1000x");
        let mut head = store.claim_namespace(&family, &context(1)).unwrap();
        for batch_index in 0..4u64 {
            let draft = policy_rows_batch(
                &store,
                &head,
                &family,
                batch_index * 250 + 1,
                250,
                batch_index + 2,
            );
            let prepared = prepare_w1_batch(&store, draft, &[], &context(batch_index + 2)).unwrap();
            store.publish_batch(&prepared).unwrap();
            head = store.committed_view().unwrap().head().clone();
        }
        let expected_roots = head.query_roots.clone();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "all-roots-1000x")).unwrap();
        let reopened_head = reopened.committed_view().unwrap().head().clone();
        assert_eq!(reopened_head.query_roots, expected_roots);
        let mut after = None;
        let mut observed_keys = Vec::new();
        let mut observed_ids = std::collections::BTreeSet::new();
        loop {
            let page = reopened
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::Definition),
                    entity_id: None,
                    subject_id: None,
                    family_id: Some(family.as_str().to_string()),
                    cohort_id: None,
                    after,
                    limit: 17,
                })
                .unwrap();
            for row in page.rows {
                observed_keys.push(row_query_key(
                    &row,
                    &WarehouseQuery {
                        entity_kind: Some(WarehouseEntityKind::Definition),
                        entity_id: None,
                        subject_id: None,
                        family_id: Some(family.as_str().to_string()),
                        cohort_id: None,
                        after: None,
                        limit: 17,
                    },
                ));
                assert!(observed_ids.insert(row.entity_id));
            }
            after = page.next;
            if after.is_none() {
                break;
            }
        }
        assert_eq!(observed_ids.len(), 1000);
        assert!(observed_keys.windows(2).all(|pair| pair[0] < pair[1]));
        let expected = (1..=1000)
            .map(|value| format!("{value:064x}"))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(observed_ids, expected);
    }

    #[test]
    fn factor_warehouse_seven_root_ids_restart_byte_exact() {
        let (directory, store, family) = store("seven-root-restart");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&prepared).unwrap();
        let roots = store.committed_view().unwrap().head().query_roots.clone();
        drop(store);
        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "seven-root-restart")).unwrap();
        assert_eq!(reopened.committed_view().unwrap().head().query_roots, roots);
        roots.validate().unwrap();
    }

    #[test]
    fn factor_warehouse_query_cursor_changed_filter_or_head_rejected() {
        let (_directory, store, family) = store("query-cursor-binding");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let draft = policy_rows_batch(&store, &head, &family, 1, 70, 2);
        let prepared = prepare_w1_batch(&store, draft, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let query = WarehouseQuery {
            entity_kind: Some(WarehouseEntityKind::Definition),
            entity_id: None,
            subject_id: None,
            family_id: Some(family.as_str().to_string()),
            cohort_id: None,
            after: None,
            limit: 2,
        };
        let cursor = store.rows(&query).unwrap().next.unwrap();
        let mut changed = query.clone();
        changed.family_id = Some(hex('e'));
        changed.after = Some(cursor.clone());
        assert!(store.rows(&changed).is_err());
        let current = store.committed_view().unwrap().head().clone();
        let next = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family, 'f', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&next).unwrap();
        let mut stale = query;
        stale.after = Some(cursor);
        assert!(store.rows(&stale).is_err());
    }

    #[test]
    fn factor_warehouse_family_cursor_changed_head_or_kind_rejected() {
        let (_directory, store, family) = store("family-cursor-binding");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let release = hex('1');
        let rows = (2..=4)
            .map(|marker| {
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    WarehouseEntityKind::CandidateAlias,
                    format!("{marker:064x}"),
                    release.clone(),
                    Some(family.as_str().to_string()),
                    None,
                    0,
                    "candidate-alias-1",
                    format!("alias-{marker}").into_bytes(),
                    hex('a'),
                    &context(2),
                )
                .unwrap()
            })
            .collect();
        let draft = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family.clone(),
            head.batch_id,
            head.deterministic_fingerprint,
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared = prepare_w1_batch(&store, draft, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let view = store.committed_view().unwrap();
        let cursor = view
            .query_family_index(&family, FamilyQueryIndexKind::CandidateAliases, None, 1)
            .unwrap()
            .next
            .unwrap();
        assert!(
            view.query_family_index(
                &family,
                FamilyQueryIndexKind::DecisionHistory,
                Some(&cursor),
                1,
            )
            .is_err()
        );
        let current = view.head().clone();
        drop(view);
        let next = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family, 'f', 3),
            &[],
            &context(3),
        )
        .unwrap();
        store.publish_batch(&next).unwrap();
        assert!(
            store
                .committed_view()
                .unwrap()
                .query_family_index(
                    &family,
                    FamilyQueryIndexKind::CandidateAliases,
                    Some(&cursor),
                    1,
                )
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_batch_identity_and_digest_root_independent() {
        let (_directory, store, family) = store("batch-root-independent");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let batch = policy_batch(&store, &head, &family, '1', 2)
            .publish()
            .unwrap();
        let left = WarehouseBatchCommit::from_batch(&batch, head.query_roots.clone()).unwrap();
        let roots = WarehouseQueryRoots::derive(
            WarehouseArtifactId::parse(hex('1')).unwrap(),
            WarehouseArtifactId::parse(hex('2')).unwrap(),
            WarehouseArtifactId::parse(hex('3')).unwrap(),
            WarehouseArtifactId::parse(hex('4')).unwrap(),
            WarehouseArtifactId::parse(hex('5')).unwrap(),
            WarehouseArtifactId::parse(hex('6')).unwrap(),
            WarehouseArtifactId::parse(hex('7')).unwrap(),
        )
        .unwrap();
        let right = WarehouseBatchCommit::from_batch(&batch, roots).unwrap();
        assert_eq!(left.batch_id, right.batch_id);
        assert_eq!(left.semantic_batch_digest, right.semantic_batch_digest);
        assert_ne!(left.query_roots, right.query_roots);
    }

    #[test]
    fn factor_warehouse_commit_envelope_outside_all_query_roots() {
        let (_directory, store, family) = store("commit-outside-roots");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let prepared = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        let semantic_count = prepared.batch.rows.len();
        assert_eq!(
            prepared.commit.expected_semantic_row_count as usize,
            semantic_count
        );
        assert!(
            prepared
                .batch
                .rows
                .iter()
                .all(|row| row.entity_kind != WarehouseEntityKind::ArtifactChunk)
        );
        store.publish_batch(&prepared).unwrap();
        assert_eq!(
            store
                .rows(&WarehouseQuery {
                    entity_kind: None,
                    entity_id: None,
                    subject_id: None,
                    family_id: None,
                    cohort_id: None,
                    after: None,
                    limit: 8,
                })
                .unwrap()
                .rows
                .len(),
            semantic_count
        );
    }

    #[test]
    fn factor_warehouse_query_index_restart_list_history_alias_bounded() {
        let (directory, store, family) = store("query-restart-all-roots");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let release_id = hex('1');
        let mut rows = Vec::new();
        for sequence in 1..=3u64 {
            let candidate_id = format!("{:064x}", 200 + sequence);
            let alias = WarehouseRow::draft(
                store.config().research_namespace.clone(),
                WarehouseEntityKind::CandidateAlias,
                candidate_id.clone(),
                release_id.clone(),
                Some(family.as_str().to_string()),
                None,
                0,
                "candidate-alias-1",
                format!("alias-{sequence}").into_bytes(),
                hex('b'),
                &context(2),
            )
            .unwrap();
            rows.push(alias);
        }
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family.clone(),
            head.batch_id,
            head.deterministic_fingerprint,
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        drop(store);

        let reopened =
            FactorWarehouseStore::open(&config(directory.path(), "query-restart-all-roots"))
                .unwrap();
        let view = reopened.committed_view().unwrap();
        let first = view
            .query_family_index(&family, FamilyQueryIndexKind::CandidateAliases, None, 2)
            .unwrap();
        assert_eq!(first.entries.len(), 2);
        let cursor = first.next.as_ref().expect("bounded first page cursor");
        let second = view
            .query_family_index(
                &family,
                FamilyQueryIndexKind::CandidateAliases,
                Some(cursor),
                2,
            )
            .unwrap();
        assert_eq!(second.entries.len(), 1);
        assert!(second.next.is_none());
        assert_eq!(
            view.query_family_index(&family, FamilyQueryIndexKind::CurrentReleases, None, 2,)
                .unwrap()
                .entries
                .len(),
            0
        );
    }

    #[test]
    fn factor_warehouse_family_reference_exact_seek_beyond_first_raw_page() {
        let (_directory, store, family) = store("family-reference-exact-seek");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let policies = prepare_w1_batch(
            &store,
            policy_rows_batch(&store, &head, &family, 1, 70, 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&policies).unwrap();

        let current = store.committed_view().unwrap().head().clone();
        let alias = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::CandidateAlias,
            hex('e'),
            hex('f'),
            Some(family.as_str().to_string()),
            None,
            0,
            "candidate-alias-1",
            b"late entity-index alias".to_vec(),
            hex('a'),
            &context(3),
        )
        .unwrap();
        let alias_batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family.clone(),
            current.batch_id,
            current.deterministic_fingerprint,
            vec![alias],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared_alias = prepare_w1_batch(&store, alias_batch, &[], &context(3)).unwrap();
        store.publish_batch(&prepared_alias).unwrap();

        let current = store.committed_view().unwrap().head().clone();
        let successor = prepare_w1_batch(
            &store,
            policy_batch(&store, &current, &family, 'd', 4),
            &[],
            &context(4),
        )
        .expect("committed alias must resolve by exact entity prefix, not page zero");
        store.publish_batch(&successor).unwrap();
    }

    #[test]
    fn factor_warehouse_w1_nonempty_audit_projection_rejected() {
        let (_directory, store, family) = store("w1-audit-rejected");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let release_id = hex('1');
        let decision_id = hex('2');
        let decision = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::DecisionEvent,
            decision_id.clone(),
            release_id.clone(),
            Some(family.as_str().to_string()),
            None,
            1,
            "decision-event-1",
            b"owner decision".to_vec(),
            hex('a'),
            &context(2),
        )
        .unwrap();
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family,
            head.batch_id,
            head.deterministic_fingerprint,
            vec![decision],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        assert!(matches!(
            prepare_w1_batch(&store, batch, &[], &context(2)),
            Err(PersistenceError::Integrity(_))
        ));
    }

    #[test]
    fn factor_warehouse_w1_empty_audit_projection_only() {
        let (_directory, store, family) = store("w1-empty-audit-only");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        assert_eq!(
            head.query_roots.current_releases,
            canonical_empty_query_root(FamilyQueryIndexKind::CurrentReleases).unwrap()
        );
        assert_eq!(
            head.query_roots.decision_history,
            canonical_empty_query_root(FamilyQueryIndexKind::DecisionHistory).unwrap()
        );
        let draft = policy_batch(&store, &head, &family, '1', 2);
        let projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, vec![]).unwrap();
        store
            .prepare_batch(draft, projection, &[], &context(2))
            .unwrap();
    }

    #[test]
    fn factor_warehouse_family_projection_stale_predecessor_rejected() {
        let (_directory, store, family) = store("stale-family-projection");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let stale_draft = policy_batch(&store, &head, &family, '2', 3);
        let stale_projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&stale_draft, &head, vec![]).unwrap();
        let first = prepare_w1_batch(
            &store,
            policy_batch(&store, &head, &family, '1', 2),
            &[],
            &context(2),
        )
        .unwrap();
        store.publish_batch(&first).unwrap();
        assert!(matches!(
            store.prepare_batch(stale_draft, stale_projection, &[], &context(3)),
            Err(PersistenceError::ConcurrentNamespaceUpdate)
        ));
    }

    #[test]
    fn factor_warehouse_filtered_zero_match_raw_cursor_progress_1000x() {
        let (_directory, store, family) = store("zero-match-progress");
        let mut head = store.claim_namespace(&family, &context(1)).unwrap();
        for batch_index in 0..4u64 {
            let draft = policy_rows_batch(
                &store,
                &head,
                &family,
                batch_index * 250 + 1,
                250,
                batch_index + 2,
            );
            let prepared = prepare_w1_batch(&store, draft, &[], &context(batch_index + 2)).unwrap();
            store.publish_batch(&prepared).unwrap();
            head = store.committed_view().unwrap().head().clone();
        }
        let mut after = None;
        let mut pages = 0usize;
        loop {
            let page = store
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::Definition),
                    entity_id: None,
                    subject_id: None,
                    family_id: Some(family.as_str().to_string()),
                    cohort_id: Some(hex('c')),
                    after,
                    limit: 5,
                })
                .unwrap();
            assert!(page.rows.is_empty());
            pages += 1;
            after = page.next;
            if after.is_none() {
                break;
            }
            assert!(pages < 20, "raw cursor failed to make bounded progress");
        }
        assert_eq!(pages, 16);
    }

    #[test]
    fn factor_warehouse_query_entity_subject_mutual_exclusion_retained() {
        let (_directory, store, family) = store("query-mutual-exclusion");
        store.claim_namespace(&family, &context(1)).unwrap();
        assert!(
            store
                .rows(&WarehouseQuery {
                    entity_kind: None,
                    entity_id: Some(hex('1')),
                    subject_id: Some(hex('2')),
                    family_id: None,
                    cohort_id: None,
                    after: None,
                    limit: 1,
                })
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_prepare_derives_exact_seven_root_delta() {
        let (_directory, store, family) = store("exact-seven-root-delta");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"owner payload".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let alias = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::CandidateAlias,
            hex('2'),
            hex('1'),
            Some(family.as_str().to_string()),
            None,
            0,
            "candidate-alias-1",
            b"alias".to_vec(),
            hex('a'),
            &context(2),
        )
        .unwrap();
        let artifact_row = WarehouseRow::draft(
            store.config().research_namespace.clone(),
            WarehouseEntityKind::ArtifactCommit,
            artifact.id().as_str(),
            family.as_str(),
            Some(family.as_str().to_string()),
            None,
            0,
            artifact.manifest.semantic_version.clone(),
            serde_json::to_vec(&artifact.manifest).unwrap(),
            artifact.manifest.source_fingerprint.clone(),
            &context(2),
        )
        .unwrap();
        let draft = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::AliasOnly,
            family,
            head.batch_id.clone(),
            head.deterministic_fingerprint.clone(),
            vec![alias, artifact_row],
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared =
            prepare_w1_batch(&store, draft, std::slice::from_ref(&artifact), &context(2)).unwrap();
        let roots = &prepared.successor.query_roots;
        assert_eq!(roots.current_releases, head.query_roots.current_releases);
        assert_eq!(roots.decision_history, head.query_roots.decision_history);
        assert_ne!(roots.candidate_aliases, head.query_roots.candidate_aliases);
        assert_ne!(roots.publication_order, head.query_roots.publication_order);
        assert_ne!(roots.entity_lookup, head.query_roots.entity_lookup);
        assert_ne!(
            roots.dependency_reverse,
            head.query_roots.dependency_reverse
        );
        assert_ne!(
            roots.reachable_artifacts,
            head.query_roots.reachable_artifacts
        );
    }

    #[test]
    fn factor_warehouse_seven_root_delta_domains_no_self_reachability() {
        let (_directory, store, family) = store("no-self-reachability");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"ordinary".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let draft = artifact_batch(&store, &head, &family, &artifact, 2);
        let prepared =
            prepare_w1_batch(&store, draft, std::slice::from_ref(&artifact), &context(2)).unwrap();
        for object in &prepared.artifacts {
            promote_prevalidated_immutable(object).unwrap();
        }
        let value = lookup_query_index_entry(
            &store,
            &prepared.successor.query_roots.reachable_artifacts,
            FamilyQueryIndexKind::ReachableArtifacts,
            artifact.id().as_str().as_bytes(),
        )
        .unwrap();
        assert!(value.is_some());
        for root in [
            &prepared.successor.query_roots.publication_order,
            &prepared.successor.query_roots.entity_lookup,
            &prepared.successor.query_roots.dependency_reverse,
            &prepared.successor.query_roots.reachable_artifacts,
        ] {
            assert!(
                lookup_query_index_entry(
                    &store,
                    &prepared.successor.query_roots.reachable_artifacts,
                    FamilyQueryIndexKind::ReachableArtifacts,
                    root.as_str().as_bytes(),
                )
                .unwrap()
                .is_none()
            );
        }
    }

    #[test]
    fn factor_warehouse_prepare_missing_extra_or_dropped_delta_rejected() {
        let (_directory, store, family) = store("missing-extra-delta");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"unreferenced".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let draft = policy_batch(&store, &head, &family, '1', 2);
        let projection =
            PreparedFamilyProjectionDelta::w1_empty_audit(&draft, &head, vec![]).unwrap();
        assert!(
            store
                .prepare_batch(draft, projection, &[artifact], &context(2))
                .is_err()
        );
    }

    #[test]
    fn factor_warehouse_artifact_reachability_uses_head_root_only() {
        let (_directory, store, family) = store("head-root-only");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let artifact = store
            .put_artifact(
                &BytesEncoder {
                    kind: "owner-record".into(),
                    version: "owner-record-1".into(),
                    source: hex('a'),
                    bytes: b"committed".to_vec(),
                },
                &context(2),
            )
            .unwrap();
        let prepared = prepare_w1_batch(
            &store,
            artifact_batch(&store, &head, &family, &artifact, 2),
            std::slice::from_ref(&artifact),
            &context(2),
        )
        .unwrap();
        store.publish_batch(&prepared).unwrap();
        let committed = store.committed_view().unwrap().head().clone();
        assert!(store.artifact_reachable(&committed, artifact.id()).unwrap());
        let mut severed = committed;
        severed.query_roots.reachable_artifacts =
            canonical_empty_query_root(FamilyQueryIndexKind::ReachableArtifacts).unwrap();
        severed.query_roots = WarehouseQueryRoots::derive(
            severed.query_roots.current_releases,
            severed.query_roots.decision_history,
            severed.query_roots.candidate_aliases,
            severed.query_roots.publication_order,
            severed.query_roots.entity_lookup,
            severed.query_roots.dependency_reverse,
            severed.query_roots.reachable_artifacts,
        )
        .unwrap();
        assert!(!store.artifact_reachable(&severed, artifact.id()).unwrap());
    }

    #[test]
    fn factor_warehouse_dependency_edges_complete_and_reverse_traversable() {
        let (_directory, store, family) = store("dependency-reverse");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let upstream = WarehouseForeignId::parse(hex('9')).unwrap();
        let mut expected = Vec::new();
        let mut rows = Vec::new();
        for marker in ['1', '2'] {
            let edge = WarehouseDependencyEdge::derive(
                WarehouseForeignId::parse(hex(marker)).unwrap(),
                upstream.clone(),
                "owner-input",
                hex('a'),
            )
            .unwrap();
            edge.validate().unwrap();
            let payload = serde_json::to_vec(&edge).unwrap();
            rows.push(
                WarehouseRow::draft(
                    store.config().research_namespace.clone(),
                    WarehouseEntityKind::DependencyEdge,
                    edge.id.as_str(),
                    edge.to_id.as_str(),
                    Some(family.as_str().to_string()),
                    None,
                    0,
                    "dependency-edge-1",
                    payload,
                    edge.owner_source_fingerprint.clone(),
                    &context(2),
                )
                .unwrap(),
            );
            expected.push(edge);
        }
        let batch = WarehouseBatchDraft::assemble(
            &store.config().research_namespace,
            WarehouseBatchTrigger::PolicyRevision,
            family.clone(),
            head.batch_id,
            head.deterministic_fingerprint,
            rows,
            store.config().max_batch_metadata_rows,
            store.config().max_batch_metadata_bytes,
        )
        .unwrap();
        let prepared = prepare_w1_batch(&store, batch, &[], &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();

        let page = store
            .rows(&WarehouseQuery {
                entity_kind: Some(WarehouseEntityKind::DependencyEdge),
                entity_id: None,
                subject_id: Some(upstream.as_str().to_string()),
                family_id: Some(family.as_str().to_string()),
                cohort_id: None,
                after: None,
                limit: 8,
            })
            .unwrap();
        assert_eq!(page.rows.len(), 2);
        let mut observed = page
            .rows
            .iter()
            .map(|row| {
                let edge: WarehouseDependencyEdge = serde_json::from_slice(&row.payload).unwrap();
                edge.validate().unwrap();
                assert_eq!(row.entity_id, edge.id.as_str());
                assert_eq!(row.subject_id, edge.to_id.as_str());
                edge
            })
            .collect::<Vec<_>>();
        expected.sort_by(|left, right| left.id.cmp(&right.id));
        observed.sort_by(|left, right| left.id.cmp(&right.id));
        assert_eq!(observed, expected);
    }

    #[test]
    fn factor_warehouse_unknown_format_rejected() {
        let (directory, store, _family) = store("unknown-format");
        write_crash_fixture(&directory.path().join("format"), b"unknown-format");
        assert!(store.initialize().is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn factor_warehouse_path_escape_and_symlink_rejected() {
        let directory = tempfile::tempdir().unwrap();
        assert!(matches!(
            FactorWarehouseStore::open(&config(Path::new("/"), "root-path")),
            Err(PersistenceError::InvalidWarehouseConfig(_))
        ));
        let escaped = directory.path().join("safe/../escape");
        let mut escaped_config = config(&escaped, "path-escape");
        escaped_config.root = escaped;
        assert!(matches!(
            FactorWarehouseStore::open(&escaped_config),
            Err(PersistenceError::InvalidWarehouseConfig(_))
        ));

        let real = directory.path().join("real-root");
        fs::create_dir_all(&real).unwrap();
        let linked = directory.path().join("linked-root");
        std::os::unix::fs::symlink(&real, &linked).unwrap();
        let linked_store = FactorWarehouseStore::open(&config(&linked, "symlink-root")).unwrap();
        assert!(matches!(
            linked_store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(!real.join("locks").exists());

        let (owned_directory, owned_store, _family) = store("internal-symlink");
        let redirected = owned_directory.path().join("redirected-artifacts");
        fs::create_dir_all(&redirected).unwrap();
        let artifact_directory = owned_directory.path().join("objects/artifacts");
        fs::remove_dir(&artifact_directory).unwrap();
        std::os::unix::fs::symlink(&redirected, &artifact_directory).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".into(),
            version: "owner-record-1".into(),
            source: hex('a'),
            bytes: b"must not escape through an internal symlink".to_vec(),
        };
        assert!(matches!(
            owned_store.put_artifact(&encoder, &context(2)),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert_eq!(fs::read_dir(&redirected).unwrap().count(), 0);
    }

    #[test]
    fn factor_warehouse_committed_artifact_tamper_rejected() {
        let (_directory, store, family) = store("artifact-tamper");
        let head = store.claim_namespace(&family, &context(1)).unwrap();
        let encoder = BytesEncoder {
            kind: "owner-record".into(),
            version: "owner-record-1".into(),
            source: hex('a'),
            bytes: b"immutable owner bytes".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(2)).unwrap();
        let batch = artifact_batch(&store, &head, &family, &artifact, 2);
        let prepared =
            prepare_w1_batch(&store, batch, std::slice::from_ref(&artifact), &context(2)).unwrap();
        store.publish_batch(&prepared).unwrap();
        let id = artifact.id().clone();
        let path = store.artifact_path(&id, "owner-record");
        drop(prepared);
        drop(artifact);
        overwrite_for_tamper(&path, b"not parquet");
        assert!(store.open_artifact(&id).is_err());
    }

    #[test]
    fn factor_warehouse_semantic_payload_ref_deterministic_roundtrip() {
        let (_directory, store, _family) = store("payload-ref-roundtrip");
        let encoder = BytesEncoder {
            kind: "factor-family".into(),
            version: "factor-family-1".into(),
            source: hex('a'),
            bytes: b"owner-complete-family-payload".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(1)).unwrap();
        let reference = WarehousePayloadRef::from_manifest(artifact.manifest(), hex('a')).unwrap();
        let bytes = reference.encode_canonical().unwrap();
        assert_eq!(
            WarehousePayloadRef::decode_canonical(&bytes).unwrap(),
            reference
        );
        let retried = store.put_artifact(&encoder, &context(2)).unwrap();
        let retried_reference =
            WarehousePayloadRef::from_manifest(retried.manifest(), hex('a')).unwrap();
        assert_eq!(reference, retried_reference);
    }

    #[test]
    fn factor_warehouse_semantic_payload_ref_inline_cutoff_invariant() {
        let (_directory, store, _family) = store("payload-ref-cutoff");
        let encoder = BytesEncoder {
            kind: "factor-cohort".into(),
            version: "factor-cohort-1".into(),
            source: hex('b'),
            bytes: b"owner-complete-cohort-payload".to_vec(),
        };
        let artifact = store.put_artifact(&encoder, &context(1)).unwrap();
        let low_cutoff = WarehousePayloadRef::from_manifest(artifact.manifest(), hex('b')).unwrap();
        let high_cutoff =
            WarehousePayloadRef::from_manifest(artifact.manifest(), hex('b')).unwrap();
        assert_eq!(low_cutoff, high_cutoff);
        assert_eq!(low_cutoff.artifact_id, artifact.id().clone());
        assert_eq!(
            low_cutoff.encode_canonical().unwrap(),
            high_cutoff.encode_canonical().unwrap()
        );
    }
}

#[cfg(all(test, not(any(target_os = "linux", windows))))]
mod non_linux_tests {
    use super::*;

    #[test]
    fn factor_warehouse_windows_unsupported_before_root_mutation() {
        let directory = tempfile::tempdir().expect("real temporary filesystem");
        let root = directory.path().join("warehouse-must-not-be-created");
        let config = FactorWarehouseConfig {
            format_version: 0,
            research_namespace: String::new(),
            root: root.clone(),
            max_artifact_bytes: 0,
            max_inline_metadata_bytes: 0,
            max_batch_metadata_bytes: 0,
            max_batch_metadata_rows: 0,
            max_batch_candidates: 0,
            max_query_rows: 0,
            orphan_grace_micros: 0,
        };

        assert!(matches!(
            FactorWarehouseStore::open(&config),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(!root.exists());

        let store = FactorWarehouseStore {
            inner: std::sync::Arc::new(LocalWarehouseInner {
                config,
                canonical_root: root.clone(),
                mode: WarehouseMode::ResearchRw,
                coordinator_authority_state: AtomicU8::new(0),
            }),
        };
        assert!(matches!(
            store.initialize(),
            Err(PersistenceError::UnsupportedFilesystem(_))
        ));
        assert!(!root.exists());
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StablePanelVersion {
    pub format_version: u16,
    pub canonical_owner_bytes: Vec<u8>,
    pub canonical_payload_sha256: String,
    pub owner_fingerprint: String,
}

impl StablePanelVersion {
    pub fn from_owner_bytes(
        canonical_owner_bytes: Vec<u8>,
        owner_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        if canonical_owner_bytes.is_empty() {
            return Err(integrity("stable panel owner bytes are empty"));
        }
        let owner_fingerprint = owner_fingerprint.into();
        validate_sha256_hex(&owner_fingerprint, "stable panel owner fingerprint")?;
        let version = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            canonical_payload_sha256: hex_digest(Sha256::digest(&canonical_owner_bytes).into()),
            canonical_owner_bytes,
            owner_fingerprint,
        };
        version.validate()?;
        Ok(version)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.canonical_owner_bytes.is_empty()
        {
            return Err(integrity("stable panel version has invalid format/payload"));
        }
        validate_sha256_hex(&self.owner_fingerprint, "stable panel owner fingerprint")?;
        if self.canonical_payload_sha256
            != hex_digest(Sha256::digest(&self.canonical_owner_bytes).into())
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorValueManifest {
    pub format_version: u16,
    pub id: FactorValueId,
    pub content_id: FactorValueContentId,
    pub release_id: WarehouseForeignId,
    pub value_semantics_fingerprint: String,
    pub factor_value_artifact_id: WarehouseArtifactId,
    pub factor_value_fingerprint: String,
    pub stable_panel_version: StablePanelVersion,
    pub revision_chain_fingerprint: String,
    pub quality_marks_fingerprint: String,
    pub build_fingerprint: String,
}

impl FactorValueManifest {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("unsupported factor-value manifest format"));
        }
        self.stable_panel_version.validate()?;
        for (name, value) in [
            (
                "value semantics fingerprint",
                &self.value_semantics_fingerprint,
            ),
            ("factor value fingerprint", &self.factor_value_fingerprint),
            (
                "revision chain fingerprint",
                &self.revision_chain_fingerprint,
            ),
            ("quality marks fingerprint", &self.quality_marks_fingerprint),
            ("build fingerprint", &self.build_fingerprint),
        ] {
            validate_sha256_hex(value, name)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerformanceSnapshot {
    pub format_version: u16,
    pub id: PerformanceSnapshotId,
    pub value_id: FactorValueId,
    pub backtest_artifact_id: WarehouseArtifactId,
    pub backtest_fingerprint: String,
    pub strict_report_artifact_id: WarehouseArtifactId,
    pub strict_report_fingerprint: String,
    pub strict_binding_artifact_id: WarehouseArtifactId,
    pub strict_binding_fingerprint: String,
    pub label_input_version: StablePanelVersion,
    pub test_declaration_fingerprint: String,
    pub build_fingerprint: String,
}

impl PerformanceSnapshot {
    #[allow(clippy::too_many_arguments)]
    pub fn derive(
        value_id: FactorValueId,
        backtest_artifact_id: WarehouseArtifactId,
        backtest_fingerprint: impl Into<String>,
        strict_report_artifact_id: WarehouseArtifactId,
        strict_report_fingerprint: impl Into<String>,
        strict_binding_artifact_id: WarehouseArtifactId,
        strict_binding_fingerprint: impl Into<String>,
        label_input_version: StablePanelVersion,
        test_declaration_fingerprint: impl Into<String>,
        build_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        let backtest_fingerprint = backtest_fingerprint.into();
        let strict_report_fingerprint = strict_report_fingerprint.into();
        let strict_binding_fingerprint = strict_binding_fingerprint.into();
        let test_declaration_fingerprint = test_declaration_fingerprint.into();
        let build_fingerprint = build_fingerprint.into();
        label_input_version.validate()?;
        for (name, value) in [
            ("backtest fingerprint", &backtest_fingerprint),
            ("strict report fingerprint", &strict_report_fingerprint),
            ("strict binding fingerprint", &strict_binding_fingerprint),
            (
                "test declaration fingerprint",
                &test_declaration_fingerprint,
            ),
            ("build fingerprint", &build_fingerprint),
        ] {
            validate_sha256_hex(value, name)?;
        }
        let label_bytes = serde_json::to_vec(&label_input_version)
            .map_err(|error| integrity(format!("label version encode failed: {error}")))?;
        let mut canonical = Canonical::domain(b"alfars.performance-snapshot\0");
        canonical.string(value_id.as_str())?;
        canonical.string(backtest_artifact_id.as_str())?;
        canonical.string(&backtest_fingerprint)?;
        canonical.string(strict_report_artifact_id.as_str())?;
        canonical.string(&strict_report_fingerprint)?;
        canonical.string(strict_binding_artifact_id.as_str())?;
        canonical.string(&strict_binding_fingerprint)?;
        canonical.bytes(&label_bytes)?;
        canonical.string(&test_declaration_fingerprint)?;
        canonical.string(&build_fingerprint)?;
        Ok(Self {
            format_version: 2,
            id: PerformanceSnapshotId::from_digest(canonical.finish()),
            value_id,
            backtest_artifact_id,
            backtest_fingerprint,
            strict_report_artifact_id,
            strict_report_fingerprint,
            strict_binding_artifact_id,
            strict_binding_fingerprint,
            label_input_version,
            test_declaration_fingerprint,
            build_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        let expected = Self::derive(
            self.value_id.clone(),
            self.backtest_artifact_id.clone(),
            self.backtest_fingerprint.clone(),
            self.strict_report_artifact_id.clone(),
            self.strict_report_fingerprint.clone(),
            self.strict_binding_artifact_id.clone(),
            self.strict_binding_fingerprint.clone(),
            self.label_input_version.clone(),
            self.test_declaration_fingerprint.clone(),
            self.build_fingerprint.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactWriteContext {
    pub attempted_at_micros: u64,
    pub code_git_hash: String,
}

impl ArtifactWriteContext {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.attempted_at_micros == 0 {
            return Err(integrity("artifact attempt time must be positive"));
        }
        validate_nonempty_canonical(&self.code_git_hash, "code git hash")
    }
}

pub trait CanonicalArtifactEncoder {
    fn artifact_kind(&self) -> &str;
    fn semantic_version(&self) -> &str;
    fn source_fingerprint(&self) -> &str;
    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseArtifactManifest {
    pub format_version: u16,
    pub id: WarehouseArtifactId,
    pub artifact_kind: String,
    pub semantic_version: String,
    pub storage_format: String,
    pub ordered_chunk_hashes: Vec<String>,
    pub total_uncompressed_bytes: u64,
    pub complete_payload_sha256: String,
    pub source_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehousePayloadRef {
    pub format_version: u16,
    pub owner_fingerprint: String,
    pub artifact_id: WarehouseArtifactId,
    pub artifact_kind: String,
    pub artifact_semantic_version: String,
    pub payload_len: u64,
    pub payload_sha256: String,
}

impl WarehousePayloadRef {
    pub fn from_manifest(
        manifest: &WarehouseArtifactManifest,
        owner_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        manifest.validate()?;
        let value = Self {
            format_version: 1,
            owner_fingerprint: owner_fingerprint.into(),
            artifact_id: manifest.id.clone(),
            artifact_kind: manifest.artifact_kind.clone(),
            artifact_semantic_version: manifest.semantic_version.clone(),
            payload_len: manifest.total_uncompressed_bytes,
            payload_sha256: manifest.complete_payload_sha256.clone(),
        };
        value.validate()?;
        Ok(value)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != 1 {
            return Err(integrity("unsupported warehouse payload-ref format"));
        }
        validate_sha256_hex(&self.owner_fingerprint, "payload-ref owner fingerprint")?;
        validate_nonempty_canonical(&self.artifact_kind, "payload-ref artifact kind")?;
        validate_nonempty_canonical(
            &self.artifact_semantic_version,
            "payload-ref semantic version",
        )?;
        validate_sha256_hex(&self.payload_sha256, "payload-ref payload hash")?;
        if self.payload_len == 0 {
            return Err(integrity("payload-ref payload length must be positive"));
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, PersistenceError> {
        self.validate()?;
        serde_json::to_vec(self)
            .map_err(|error| integrity(format!("payload-ref encode failed: {error}")))
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, PersistenceError> {
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("payload-ref decode failed: {error}")))?;
        value.validate()?;
        if value.encode_canonical()? != bytes {
            return Err(integrity("payload-ref bytes are not canonical"));
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseArtifactChunk {
    pub artifact_id: WarehouseArtifactId,
    pub artifact_kind: String,
    pub storage_format: String,
    pub chunk_index: u32,
    pub chunk_count: u32,
    pub payload: Vec<u8>,
    pub payload_sha256: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseEntityKind {
    ArtifactChunk,
    ArtifactCommit,
    QueryIndexNode,
    Definition,
    Release,
    CandidateAlias,
    ValueManifest,
    PerformanceSnapshot,
    Family,
    FamilyAlias,
    FamilyPolicy,
    Cohort,
    HypothesisAttempt,
    CohortAttemptLink,
    MultipleTestingSnapshot,
    OutOfSampleLedgerEntry,
    SimilaritySnapshot,
    DecisionEvent,
    DependencyEdge,
}

impl WarehouseEntityKind {
    pub fn tag(self) -> u16 {
        match self {
            Self::ArtifactChunk => 1,
            Self::ArtifactCommit => 2,
            Self::QueryIndexNode => 3,
            Self::Definition => 4,
            Self::Release => 5,
            Self::CandidateAlias => 6,
            Self::ValueManifest => 7,
            Self::PerformanceSnapshot => 8,
            Self::Family => 9,
            Self::FamilyAlias => 10,
            Self::FamilyPolicy => 11,
            Self::Cohort => 12,
            Self::HypothesisAttempt => 13,
            Self::CohortAttemptLink => 14,
            Self::MultipleTestingSnapshot => 15,
            Self::OutOfSampleLedgerEntry => 16,
            Self::SimilaritySnapshot => 17,
            Self::DecisionEvent => 18,
            Self::DependencyEdge => 19,
        }
    }

    fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::ArtifactChunk),
            2 => Ok(Self::ArtifactCommit),
            3 => Ok(Self::QueryIndexNode),
            4 => Ok(Self::Definition),
            5 => Ok(Self::Release),
            6 => Ok(Self::CandidateAlias),
            7 => Ok(Self::ValueManifest),
            8 => Ok(Self::PerformanceSnapshot),
            9 => Ok(Self::Family),
            10 => Ok(Self::FamilyAlias),
            11 => Ok(Self::FamilyPolicy),
            12 => Ok(Self::Cohort),
            13 => Ok(Self::HypothesisAttempt),
            14 => Ok(Self::CohortAttemptLink),
            15 => Ok(Self::MultipleTestingSnapshot),
            16 => Ok(Self::OutOfSampleLedgerEntry),
            17 => Ok(Self::SimilaritySnapshot),
            18 => Ok(Self::DecisionEvent),
            19 => Ok(Self::DependencyEdge),
            _ => Err(integrity("unknown warehouse entity-kind tag")),
        }
    }
}

fn w2_payload_dispatch(kind: WarehouseEntityKind) -> Option<(&'static str, &'static str)> {
    match kind {
        WarehouseEntityKind::Family => Some(("factor-family", "factor-family-1")),
        WarehouseEntityKind::FamilyAlias => Some(("factor-family-alias", "factor-family-alias-1")),
        WarehouseEntityKind::FamilyPolicy => {
            Some(("factor-family-policy", "factor-family-policy-1"))
        }
        WarehouseEntityKind::Cohort => Some(("factor-cohort", "factor-cohort-1")),
        WarehouseEntityKind::HypothesisAttempt => {
            Some(("factor-hypothesis-attempt", "factor-hypothesis-attempt-1"))
        }
        WarehouseEntityKind::CohortAttemptLink => {
            Some(("factor-cohort-attempt-link", "factor-cohort-attempt-link-1"))
        }
        WarehouseEntityKind::MultipleTestingSnapshot => Some((
            "factor-multiple-testing-snapshot",
            "factor-multiple-testing-snapshot-1",
        )),
        WarehouseEntityKind::OutOfSampleLedgerEntry => {
            Some(("factor-oos-ledger-entry", "factor-oos-ledger-entry-1"))
        }
        WarehouseEntityKind::SimilaritySnapshot => {
            Some(("factor-similarity-snapshot", "factor-similarity-snapshot-1"))
        }
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseDependencyEdge {
    pub format_version: u16,
    pub id: WarehouseDependencyEdgeId,
    pub from_id: WarehouseForeignId,
    pub to_id: WarehouseForeignId,
    pub owner_edge_kind: String,
    pub owner_source_fingerprint: String,
}

impl WarehouseDependencyEdge {
    pub fn derive(
        from_id: WarehouseForeignId,
        to_id: WarehouseForeignId,
        owner_edge_kind: impl Into<String>,
        owner_source_fingerprint: impl Into<String>,
    ) -> Result<Self, PersistenceError> {
        let owner_edge_kind = owner_edge_kind.into();
        let owner_source_fingerprint = owner_source_fingerprint.into();
        validate_nonempty_canonical(&owner_edge_kind, "owner edge kind")?;
        validate_nonempty_canonical(&owner_source_fingerprint, "owner source fingerprint")?;
        let mut canonical = Canonical::domain(b"alfars.warehouse-dependency-edge\0");
        canonical.string(from_id.as_str())?;
        canonical.string(to_id.as_str())?;
        canonical.string(&owner_edge_kind)?;
        canonical.string(&owner_source_fingerprint)?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            id: WarehouseDependencyEdgeId::from_digest(canonical.finish()),
            from_id,
            to_id,
            owner_edge_kind,
            owner_source_fingerprint,
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        let expected = Self::derive(
            self.from_id.clone(),
            self.to_id.clone(),
            self.owner_edge_kind.clone(),
            self.owner_source_fingerprint.clone(),
        )?;
        if self.format_version != WAREHOUSE_FORMAT_VERSION || *self != expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseQueryRoots {
    pub current_releases: WarehouseArtifactId,
    pub decision_history: WarehouseArtifactId,
    pub candidate_aliases: WarehouseArtifactId,
    pub publication_order: WarehouseArtifactId,
    pub entity_lookup: WarehouseArtifactId,
    pub dependency_reverse: WarehouseArtifactId,
    pub reachable_artifacts: WarehouseArtifactId,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexEntry {
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexCursor {
    inner: FamilyQueryIndexCursorInner,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FamilyQueryIndexCursorInner {
    query_fingerprint: String,
    kind: FamilyQueryIndexKind,
    exclusive_key: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyQueryIndexPage {
    pub entries: Vec<FamilyQueryIndexEntry>,
    pub next: Option<FamilyQueryIndexCursor>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FamilyQueryIndexKind {
    CurrentReleases,
    DecisionHistory,
    CandidateAliases,
    PublicationOrder,
    EntityLookup,
    DependencyReverse,
    ReachableArtifacts,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum FamilyQueryIndexValue {
    CurrentRelease {
        decision_event_id: String,
        decision_payload_sha256: String,
        alias_count: u64,
        display_candidate_id: String,
        sorted_tags: Vec<String>,
        alias_projection_fingerprint: String,
    },
    ImmutableRow {
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        payload_sha256: String,
    },
}

impl FamilyQueryIndexValue {
    pub fn encode(&self) -> Result<Vec<u8>, PersistenceError> {
        self.validate()?;
        serde_json::to_vec(self)
            .map_err(|error| integrity(format!("query-index value encode failed: {error}")))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, PersistenceError> {
        let value: Self = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("query-index value decode failed: {error}")))?;
        value.validate()?;
        if value.encode()?.as_slice() != bytes {
            return Err(integrity("query-index value is not canonically encoded"));
        }
        Ok(value)
    }

    fn validate(&self) -> Result<(), PersistenceError> {
        match self {
            Self::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                display_candidate_id,
                sorted_tags,
                alias_projection_fingerprint,
                ..
            } => {
                for (name, value) in [
                    ("decision event id", decision_event_id),
                    ("decision payload hash", decision_payload_sha256),
                    ("display candidate id", display_candidate_id),
                    ("alias projection fingerprint", alias_projection_fingerprint),
                ] {
                    validate_sha256_hex(value, name)?;
                }
                if sorted_tags
                    .iter()
                    .any(|tag| validate_nonempty_canonical(tag, "release tag").is_err())
                    || sorted_tags.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err(integrity(
                        "current-release tags must be canonical, sorted, and unique",
                    ));
                }
            }
            Self::ImmutableRow {
                entity_id,
                payload_sha256,
                ..
            } => {
                validate_sha256_hex(entity_id, "query-index entity id")?;
                validate_sha256_hex(payload_sha256, "query-index payload hash")?;
            }
        }
        Ok(())
    }
}

impl FamilyQueryIndexKind {
    fn tag(self) -> u16 {
        match self {
            Self::CurrentReleases => 1,
            Self::DecisionHistory => 2,
            Self::CandidateAliases => 3,
            Self::PublicationOrder => 4,
            Self::EntityLookup => 5,
            Self::DependencyReverse => 6,
            Self::ReachableArtifacts => 7,
        }
    }

    fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::CurrentReleases),
            2 => Ok(Self::DecisionHistory),
            3 => Ok(Self::CandidateAliases),
            4 => Ok(Self::PublicationOrder),
            5 => Ok(Self::EntityLookup),
            6 => Ok(Self::DependencyReverse),
            7 => Ok(Self::ReachableArtifacts),
            _ => Err(integrity("query-index kind tag is unknown")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyQueryIndexNode {
    pub format_version: u16,
    pub kind: FamilyQueryIndexKind,
    pub level: u16,
    pub ordered_keys: Vec<Vec<u8>>,
    pub ordered_values: Vec<Vec<u8>>,
    pub ordered_children: Vec<WarehouseArtifactId>,
    pub subtree_entry_count: u64,
    pub deterministic_fingerprint: String,
}

impl FamilyQueryIndexNode {
    pub fn empty(kind: FamilyQueryIndexKind) -> Self {
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(kind.tag());
        canonical.u16(0);
        canonical.u64(0);
        canonical.u64(0);
        canonical.u64(0);
        canonical.u64(0);
        Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            kind,
            level: 0,
            ordered_keys: Vec::new(),
            ordered_values: Vec::new(),
            ordered_children: Vec::new(),
            subtree_entry_count: 0,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        }
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION
            || self.ordered_keys.len() > QUERY_INDEX_FANOUT
            || self.ordered_keys.windows(2).any(|pair| pair[0] >= pair[1])
            || self
                .ordered_keys
                .iter()
                .any(|key| validate_query_index_key(self.kind, key).is_err())
        {
            return Err(integrity(
                "query-index node has invalid version/order/fanout",
            ));
        }
        if self.level == 0 {
            if self.ordered_values.len() != self.ordered_keys.len()
                || !self.ordered_children.is_empty()
                || self.subtree_entry_count != self.ordered_keys.len() as u64
                || self
                    .ordered_values
                    .iter()
                    .any(|value| validate_query_index_value(self.kind, value).is_err())
            {
                return Err(integrity("query-index leaf shape is invalid"));
            }
        } else if !self.ordered_values.is_empty()
            || self.ordered_children.len() != self.ordered_keys.len() + 1
            || self.ordered_children.len() > QUERY_INDEX_FANOUT
            || self.subtree_entry_count == 0
        {
            return Err(integrity("query-index branch shape is invalid"));
        }
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(self.kind.tag());
        canonical.u16(self.level);
        canonical.len(self.ordered_keys.len())?;
        for key in &self.ordered_keys {
            canonical.bytes(key)?;
        }
        canonical.len(self.ordered_values.len())?;
        for value in &self.ordered_values {
            canonical.bytes(value)?;
        }
        canonical.len(self.ordered_children.len())?;
        for child in &self.ordered_children {
            canonical.string(child.as_str())?;
        }
        canonical.u64(self.subtree_entry_count);
        if self.deterministic_fingerprint != hex_digest(canonical.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    fn leaf(
        kind: FamilyQueryIndexKind,
        ordered_keys: Vec<Vec<u8>>,
        ordered_values: Vec<Vec<u8>>,
    ) -> Result<Self, PersistenceError> {
        let subtree_entry_count = u64::try_from(ordered_keys.len()).map_err(|_| {
            PersistenceError::LimitExceeded("query-index leaf count overflow".into())
        })?;
        Self::assemble(
            kind,
            0,
            ordered_keys,
            ordered_values,
            Vec::new(),
            subtree_entry_count,
        )
    }

    fn branch(
        kind: FamilyQueryIndexKind,
        level: u16,
        ordered_keys: Vec<Vec<u8>>,
        ordered_children: Vec<WarehouseArtifactId>,
        subtree_entry_count: u64,
    ) -> Result<Self, PersistenceError> {
        if level == 0 {
            return Err(integrity("query-index branch level must be positive"));
        }
        Self::assemble(
            kind,
            level,
            ordered_keys,
            Vec::new(),
            ordered_children,
            subtree_entry_count,
        )
    }

    fn assemble(
        kind: FamilyQueryIndexKind,
        level: u16,
        ordered_keys: Vec<Vec<u8>>,
        ordered_values: Vec<Vec<u8>>,
        ordered_children: Vec<WarehouseArtifactId>,
        subtree_entry_count: u64,
    ) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.family-query-index-node\0");
        canonical.u16(kind.tag());
        canonical.u16(level);
        canonical.len(ordered_keys.len())?;
        for key in &ordered_keys {
            canonical.bytes(key)?;
        }
        canonical.len(ordered_values.len())?;
        for value in &ordered_values {
            canonical.bytes(value)?;
        }
        canonical.len(ordered_children.len())?;
        for child in &ordered_children {
            canonical.string(child.as_str())?;
        }
        canonical.u64(subtree_entry_count);
        let node = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            kind,
            level,
            ordered_keys,
            ordered_values,
            ordered_children,
            subtree_entry_count,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        };
        node.validate()?;
        Ok(node)
    }
}

struct FamilyQueryIndexNodeEncoder {
    kind: String,
    source_fingerprint: String,
    bytes: Vec<u8>,
}

impl FamilyQueryIndexNodeEncoder {
    fn new(node: &FamilyQueryIndexNode) -> Result<Self, PersistenceError> {
        node.validate()?;
        let bytes = serde_json::to_vec(node)
            .map_err(|error| integrity(format!("query-index node encode failed: {error}")))?;
        Ok(Self {
            kind: format!("family-query-index-node-{}", node.kind.tag()),
            source_fingerprint: node.deterministic_fingerprint.clone(),
            bytes,
        })
    }
}

impl CanonicalArtifactEncoder for FamilyQueryIndexNodeEncoder {
    fn artifact_kind(&self) -> &str {
        &self.kind
    }

    fn semantic_version(&self) -> &str {
        "family-query-index-node-v1"
    }

    fn source_fingerprint(&self) -> &str {
        &self.source_fingerprint
    }

    fn encode_canonical(&self, sink: &mut dyn Write) -> Result<(), PersistenceError> {
        sink.write_all(&self.bytes)
            .map_err(|error| integrity(format!("query-index node write failed: {error}")))
    }
}

struct StoredQueryIndexNode {
    id: WarehouseArtifactId,
    node: FamilyQueryIndexNode,
    first_key: Vec<u8>,
}

enum QueryIndexInsertResult {
    Single(StoredQueryIndexNode),
    Split {
        left: StoredQueryIndexNode,
        right: StoredQueryIndexNode,
    },
}

impl WarehouseQueryRoots {
    pub fn derive(
        current_releases: WarehouseArtifactId,
        decision_history: WarehouseArtifactId,
        candidate_aliases: WarehouseArtifactId,
        publication_order: WarehouseArtifactId,
        entity_lookup: WarehouseArtifactId,
        dependency_reverse: WarehouseArtifactId,
        reachable_artifacts: WarehouseArtifactId,
    ) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.warehouse-query-roots\0");
        canonical.string(current_releases.as_str())?;
        canonical.string(decision_history.as_str())?;
        canonical.string(candidate_aliases.as_str())?;
        canonical.string(publication_order.as_str())?;
        canonical.string(entity_lookup.as_str())?;
        canonical.string(dependency_reverse.as_str())?;
        canonical.string(reachable_artifacts.as_str())?;
        Ok(Self {
            current_releases,
            decision_history,
            candidate_aliases,
            publication_order,
            entity_lookup,
            dependency_reverse,
            reachable_artifacts,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        let expected = Self::derive(
            self.current_releases.clone(),
            self.decision_history.clone(),
            self.candidate_aliases.clone(),
            self.publication_order.clone(),
            self.entity_lookup.clone(),
            self.dependency_reverse.clone(),
            self.reachable_artifacts.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseRow {
    pub namespace: String,
    pub entity_kind: WarehouseEntityKind,
    pub entity_id: String,
    pub subject_id: String,
    pub family_id: Option<String>,
    pub cohort_id: Option<String>,
    pub event_sequence: u64,
    pub format_version: u16,
    pub semantic_version: String,
    pub payload: Vec<u8>,
    pub payload_sha256: String,
    pub source_fingerprint: String,
    pub publication_id: String,
    pub ordinal: u32,
    pub expected_row_count: u32,
    pub batch_digest: String,
    pub submitted_at_micros: u64,
    pub code_git_hash: String,
}

impl WarehouseRow {
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        namespace: impl Into<String>,
        entity_kind: WarehouseEntityKind,
        entity_id: impl Into<String>,
        subject_id: impl Into<String>,
        family_id: Option<String>,
        cohort_id: Option<String>,
        event_sequence: u64,
        semantic_version: impl Into<String>,
        payload: Vec<u8>,
        source_fingerprint: impl Into<String>,
        context: &ArtifactWriteContext,
    ) -> Result<Self, PersistenceError> {
        context.validate()?;
        let payload_sha256 = hex_digest(Sha256::digest(&payload).into());
        let row = Self {
            namespace: namespace.into(),
            entity_kind,
            entity_id: entity_id.into(),
            subject_id: subject_id.into(),
            family_id,
            cohort_id,
            event_sequence,
            format_version: WAREHOUSE_FORMAT_VERSION,
            semantic_version: semantic_version.into(),
            payload,
            payload_sha256,
            source_fingerprint: source_fingerprint.into(),
            publication_id: String::new(),
            ordinal: 0,
            expected_row_count: 0,
            batch_digest: String::new(),
            submitted_at_micros: context.attempted_at_micros,
            code_git_hash: context.code_git_hash.clone(),
        };
        row.validate_semantic_draft()?;
        Ok(row)
    }

    fn validate_semantic_draft(&self) -> Result<(), PersistenceError> {
        validate_nonempty_canonical(&self.namespace, "row namespace")?;
        validate_sha256_hex(&self.entity_id, "row entity id")?;
        validate_sha256_hex(&self.subject_id, "row subject id")?;
        if let Some(family_id) = &self.family_id {
            validate_sha256_hex(family_id, "row family id")?;
        }
        if let Some(cohort_id) = &self.cohort_id {
            validate_sha256_hex(cohort_id, "row cohort id")?;
        }
        validate_nonempty_canonical(&self.semantic_version, "row semantic version")?;
        validate_nonempty_canonical(&self.source_fingerprint, "row source fingerprint")?;
        if self.payload.is_empty() && self.entity_kind != WarehouseEntityKind::ArtifactChunk {
            return Err(integrity("warehouse metadata row payload is empty"));
        }
        let expected_payload_hash = hex_digest(Sha256::digest(&self.payload).into());
        if self.payload_sha256 != expected_payload_hash {
            return Err(PersistenceError::FingerprintMismatch);
        }
        if (self.entity_kind == WarehouseEntityKind::DecisionEvent) != (self.event_sequence > 0) {
            return Err(integrity(
                "only decision rows carry a positive event sequence",
            ));
        }
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("unsupported warehouse row format"));
        }
        Ok(())
    }

    pub fn validate_published(&self) -> Result<(), PersistenceError> {
        self.validate_semantic_draft()?;
        validate_sha256_hex(&self.publication_id, "row publication id")?;
        validate_sha256_hex(&self.batch_digest, "row batch digest")?;
        if self.expected_row_count == 0 || self.ordinal >= self.expected_row_count {
            return Err(integrity("published row ordinal/count is invalid"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseBatchTrigger {
    Cohort,
    PolicyRevision,
    AliasOnly,
}

impl WarehouseBatchTrigger {
    fn tag(self) -> u16 {
        match self {
            Self::Cohort => 1,
            Self::PolicyRevision => 2,
            Self::AliasOnly => 3,
        }
    }

    fn from_tag(tag: u16) -> Result<Self, PersistenceError> {
        match tag {
            1 => Ok(Self::Cohort),
            2 => Ok(Self::PolicyRevision),
            3 => Ok(Self::AliasOnly),
            _ => Err(integrity("unknown warehouse batch-trigger tag")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatchDraft {
    pub format_version: u16,
    pub trigger: WarehouseBatchTrigger,
    pub family_id: WarehouseForeignId,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub rows: Vec<WarehouseRow>,
}

impl WarehouseBatchDraft {
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        namespace: &str,
        trigger: WarehouseBatchTrigger,
        family_id: WarehouseForeignId,
        expected_prior_namespace_head: Option<WarehouseBatchId>,
        expected_prior_namespace_head_fingerprint: impl Into<String>,
        mut rows: Vec<WarehouseRow>,
        max_metadata_rows: usize,
        max_metadata_bytes: usize,
    ) -> Result<Self, PersistenceError> {
        validate_nonempty_canonical(namespace, "batch namespace")?;
        let prior_fingerprint = expected_prior_namespace_head_fingerprint.into();
        validate_sha256_hex(&prior_fingerprint, "prior namespace head fingerprint")?;
        if rows.is_empty() {
            return Err(integrity("warehouse batch requires semantic rows"));
        }
        rows.sort_by(|left, right| {
            (
                left.entity_kind.tag(),
                left.entity_id.as_bytes(),
                left.event_sequence,
                left.payload_sha256.as_bytes(),
            )
                .cmp(&(
                    right.entity_kind.tag(),
                    right.entity_id.as_bytes(),
                    right.event_sequence,
                    right.payload_sha256.as_bytes(),
                ))
        });
        for pair in rows.windows(2) {
            if pair[0].entity_kind == pair[1].entity_kind
                && pair[0].entity_id == pair[1].entity_id
                && pair[0].event_sequence == pair[1].event_sequence
            {
                return Err(PersistenceError::Collision(
                    "duplicate warehouse semantic row identity".to_string(),
                ));
            }
        }
        if rows.iter().any(|row| row.namespace != namespace) {
            return Err(integrity("batch contains a foreign namespace row"));
        }
        if rows.len() > max_metadata_rows || rows.len() > u32::MAX as usize {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_rows".to_string(),
            ));
        }
        let encoded_bytes = rows.iter().try_fold(0usize, |total, row| {
            row.validate_semantic_draft()?;
            let bytes = serde_json::to_vec(row)
                .map_err(|error| integrity(format!("row encode failed: {error}")))?;
            total
                .checked_add(bytes.len())
                .ok_or_else(|| PersistenceError::LimitExceeded("batch bytes overflow".into()))
        })?;
        if encoded_bytes > max_metadata_bytes {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_bytes".to_string(),
            ));
        }
        let draft = Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            trigger,
            family_id,
            expected_prior_namespace_head,
            expected_prior_namespace_head_fingerprint: prior_fingerprint,
            rows,
        };
        draft.validate()?;
        Ok(draft)
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.rows.is_empty() {
            return Err(integrity("unsupported or empty warehouse batch draft"));
        }
        validate_sha256_hex(
            &self.expected_prior_namespace_head_fingerprint,
            "prior namespace head fingerprint",
        )?;
        let namespace = self.rows[0].namespace.as_str();
        let submitted_at_micros = self.rows[0].submitted_at_micros;
        let code_git_hash = self.rows[0].code_git_hash.as_str();
        let cohort_id = self.rows[0].cohort_id.as_deref();
        let mut prior_key: Option<(u16, &[u8], u64, &[u8])> = None;
        for row in &self.rows {
            row.validate_semantic_draft()?;
            if row.namespace != namespace
                || row.family_id.as_deref() != Some(self.family_id.as_str())
                || row.submitted_at_micros != submitted_at_micros
                || row.code_git_hash != code_git_hash
                || !row.publication_id.is_empty()
                || row.ordinal != 0
                || row.expected_row_count != 0
                || !row.batch_digest.is_empty()
            {
                return Err(integrity("draft row does not join its semantic batch"));
            }
            let key = (
                row.entity_kind.tag(),
                row.entity_id.as_bytes(),
                row.event_sequence,
                row.payload_sha256.as_bytes(),
            );
            if prior_key.is_some_and(|prior| prior >= key) {
                return Err(integrity("batch semantic rows are not strictly canonical"));
            }
            prior_key = Some(key);
        }
        match self.trigger {
            WarehouseBatchTrigger::Cohort => {
                if cohort_id.is_none()
                    || self
                        .rows
                        .iter()
                        .any(|row| row.cohort_id.as_deref() != cohort_id)
                {
                    return Err(integrity(
                        "cohort batch rows require one exact nonempty cohort id",
                    ));
                }
            }
            WarehouseBatchTrigger::PolicyRevision | WarehouseBatchTrigger::AliasOnly => {
                if self.rows.iter().any(|row| row.cohort_id.is_some()) {
                    return Err(integrity(
                        "policy/alias-only batch rows cannot carry a cohort id",
                    ));
                }
            }
        }
        Ok(())
    }

    fn semantic_commitment(&self) -> Result<String, PersistenceError> {
        self.validate()?;
        let namespace = &self.rows[0].namespace;
        let mut digest = Canonical::domain(b"alfars.warehouse-semantic-batch\0");
        digest.string(namespace)?;
        digest.u16(self.trigger.tag());
        digest.string(self.family_id.as_str())?;
        digest.option_string(
            self.expected_prior_namespace_head
                .as_ref()
                .map(WarehouseBatchId::as_str),
        )?;
        digest.string(&self.expected_prior_namespace_head_fingerprint)?;
        digest.len(self.rows.len())?;
        for row in &self.rows {
            digest.u16(row.entity_kind.tag());
            digest.string(&row.entity_id)?;
            digest.u64(row.event_sequence);
            digest.string(&row.payload_sha256)?;
        }
        Ok(hex_digest(digest.finish()))
    }

    fn publish(self) -> Result<WarehouseBatch, PersistenceError> {
        self.validate()?;
        let namespace = self.rows[0].namespace.clone();
        let semantic_batch_digest = self.semantic_commitment()?;
        let mut identity = Canonical::domain(b"alfars.warehouse-batch\0");
        identity.string(&namespace)?;
        identity.string(&semantic_batch_digest)?;
        let id = WarehouseBatchId::from_digest(identity.finish());
        let expected_row_count = u32::try_from(self.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        let mut rows = self.rows;
        for (ordinal, row) in rows.iter_mut().enumerate() {
            row.publication_id = id.as_str().to_string();
            row.ordinal = u32::try_from(ordinal)
                .map_err(|_| PersistenceError::LimitExceeded("batch ordinal overflow".into()))?;
            row.expected_row_count = expected_row_count;
            row.batch_digest.clone_from(&semantic_batch_digest);
            row.validate_published()?;
        }
        let batch = WarehouseBatch {
            format_version: WAREHOUSE_FORMAT_VERSION,
            id,
            trigger: self.trigger,
            family_id: self.family_id,
            expected_prior_namespace_head: self.expected_prior_namespace_head,
            expected_prior_namespace_head_fingerprint: self
                .expected_prior_namespace_head_fingerprint,
            semantic_batch_digest,
            rows,
        };
        batch.validate()?;
        Ok(batch)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatch {
    pub format_version: u16,
    pub id: WarehouseBatchId,
    pub trigger: WarehouseBatchTrigger,
    pub family_id: WarehouseForeignId,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub semantic_batch_digest: String,
    pub rows: Vec<WarehouseRow>,
}

impl WarehouseBatch {
    pub fn digest(&self) -> &str {
        &self.semantic_batch_digest
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self.rows.is_empty() {
            return Err(integrity("unsupported or empty warehouse batch"));
        }
        validate_sha256_hex(&self.semantic_batch_digest, "semantic batch digest")?;
        validate_sha256_hex(
            &self.expected_prior_namespace_head_fingerprint,
            "prior namespace head fingerprint",
        )?;
        let namespace = self.rows[0].namespace.as_str();
        let expected_count = u32::try_from(self.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        let mut prior_key: Option<(u16, &[u8], u64, &[u8])> = None;
        for (ordinal, row) in self.rows.iter().enumerate() {
            row.validate_published()?;
            if row.namespace != namespace
                || row.publication_id != self.id.as_str()
                || row.expected_row_count != expected_count
                || row.batch_digest != self.semantic_batch_digest
                || row.family_id.as_deref() != Some(self.family_id.as_str())
                || u32::try_from(ordinal).ok() != Some(row.ordinal)
            {
                return Err(integrity("published row does not join its semantic batch"));
            }
            let key = (
                row.entity_kind.tag(),
                row.entity_id.as_bytes(),
                row.event_sequence,
                row.payload_sha256.as_bytes(),
            );
            if prior_key.is_some_and(|prior| prior >= key) {
                return Err(integrity("batch semantic rows are not strictly canonical"));
            }
            prior_key = Some(key);
        }
        let mut digest = Canonical::domain(b"alfars.warehouse-semantic-batch\0");
        digest.string(namespace)?;
        digest.u16(self.trigger.tag());
        digest.string(self.family_id.as_str())?;
        digest.option_string(
            self.expected_prior_namespace_head
                .as_ref()
                .map(WarehouseBatchId::as_str),
        )?;
        digest.string(&self.expected_prior_namespace_head_fingerprint)?;
        digest.len(self.rows.len())?;
        for row in &self.rows {
            digest.u16(row.entity_kind.tag());
            digest.string(&row.entity_id)?;
            digest.u64(row.event_sequence);
            digest.string(&row.payload_sha256)?;
        }
        if self.semantic_batch_digest != hex_digest(digest.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let mut identity = Canonical::domain(b"alfars.warehouse-batch\0");
        identity.string(namespace)?;
        identity.string(&self.semantic_batch_digest)?;
        if self.id != WarehouseBatchId::from_digest(identity.finish()) {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseBatchCommit {
    pub format_version: u16,
    pub batch_id: WarehouseBatchId,
    pub expected_semantic_row_count: u32,
    pub expected_prior_namespace_head: Option<WarehouseBatchId>,
    pub expected_prior_namespace_head_fingerprint: String,
    pub query_roots: WarehouseQueryRoots,
    pub semantic_batch_digest: String,
}

impl WarehouseBatchCommit {
    pub fn from_batch(
        batch: &WarehouseBatch,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        query_roots.validate()?;
        let semantic = u32::try_from(batch.rows.len())
            .map_err(|_| PersistenceError::LimitExceeded("batch row count overflow".into()))?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            batch_id: batch.id.clone(),
            expected_semantic_row_count: semantic,
            expected_prior_namespace_head: batch.expected_prior_namespace_head.clone(),
            expected_prior_namespace_head_fingerprint: batch
                .expected_prior_namespace_head_fingerprint
                .clone(),
            query_roots,
            semantic_batch_digest: batch.digest().to_string(),
        })
    }

    pub fn validate_for(&self, batch: &WarehouseBatch) -> Result<(), PersistenceError> {
        batch.validate()?;
        let expected = Self::from_batch(batch, self.query_roots.clone())?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamespaceHeadRecord {
    pub format_version: u16,
    pub key: NamespaceHeadKey,
    pub namespace: String,
    pub family_id: WarehouseForeignId,
    pub batch_id: Option<WarehouseBatchId>,
    pub sequence: u64,
    pub query_roots: WarehouseQueryRoots,
    pub deterministic_fingerprint: String,
}

impl NamespaceHeadRecord {
    pub fn bootstrap(
        namespace: impl Into<String>,
        family_id: WarehouseForeignId,
        empty_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        let namespace = namespace.into();
        empty_roots.validate()?;
        let key = NamespaceHeadKey::derive(&namespace)?;
        Self::assemble(key, namespace, family_id, None, 0, empty_roots)
    }

    pub fn successor(
        &self,
        batch: &WarehouseBatch,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        self.validate()?;
        if batch.family_id != self.family_id
            || batch.expected_prior_namespace_head != self.batch_id
            || batch.expected_prior_namespace_head_fingerprint != self.deterministic_fingerprint
        {
            return Err(PersistenceError::ConcurrentNamespaceUpdate);
        }
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| PersistenceError::LimitExceeded("head sequence overflow".into()))?;
        Self::assemble(
            self.key.clone(),
            self.namespace.clone(),
            self.family_id.clone(),
            Some(batch.id.clone()),
            sequence,
            query_roots,
        )
    }

    fn assemble(
        key: NamespaceHeadKey,
        namespace: String,
        family_id: WarehouseForeignId,
        batch_id: Option<WarehouseBatchId>,
        sequence: u64,
        query_roots: WarehouseQueryRoots,
    ) -> Result<Self, PersistenceError> {
        if (sequence == 0) != batch_id.is_none() {
            return Err(integrity("bootstrap/head batch identity mismatch"));
        }
        let mut canonical = Canonical::domain(b"alfars.namespace-head-record\0");
        canonical.string(key.as_str())?;
        canonical.string(&namespace)?;
        canonical.string(family_id.as_str())?;
        canonical.option_string(batch_id.as_ref().map(|id| id.as_str()))?;
        canonical.u64(sequence);
        canonical.string(&query_roots.deterministic_fingerprint)?;
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            key,
            namespace,
            family_id,
            batch_id,
            sequence,
            query_roots,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION
            || self.key != NamespaceHeadKey::derive(&self.namespace)?
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        self.query_roots.validate()?;
        let expected = Self::assemble(
            self.key.clone(),
            self.namespace.clone(),
            self.family_id.clone(),
            self.batch_id.clone(),
            self.sequence,
            self.query_roots.clone(),
        )?;
        if self != &expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

impl WarehouseArtifactManifest {
    pub fn plan(
        encoder: &dyn CanonicalArtifactEncoder,
        max_artifact_bytes: u64,
    ) -> Result<Self, PersistenceError> {
        refuse_ungranted_execution_artifact(encoder.artifact_kind())?;
        if max_artifact_bytes < ARTIFACT_CHUNK_BYTES as u64 {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "max_artifact_bytes must fit one canonical 8 MiB chunk".to_string(),
            ));
        }
        for (name, value) in [
            ("artifact kind", encoder.artifact_kind()),
            ("semantic version", encoder.semantic_version()),
            ("source fingerprint", encoder.source_fingerprint()),
        ] {
            validate_nonempty_canonical(value, name)?;
        }

        let mut sink = ArtifactPlanningSink::new(max_artifact_bytes);
        encoder.encode_canonical(&mut sink)?;
        let plan = sink.finish()?;
        let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
        canonical.string(encoder.artifact_kind())?;
        canonical.string(encoder.semantic_version())?;
        canonical.string(encoder.source_fingerprint())?;
        canonical.u64(plan.total_bytes);
        canonical.string(&plan.complete_hash)?;
        let id = WarehouseArtifactId::from_digest(canonical.finish());
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            id,
            artifact_kind: encoder.artifact_kind().to_string(),
            semantic_version: encoder.semantic_version().to_string(),
            storage_format: ARTIFACT_STORAGE_FORMAT.to_string(),
            ordered_chunk_hashes: plan.chunk_hashes,
            total_uncompressed_bytes: plan.total_bytes,
            complete_payload_sha256: plan.complete_hash,
            source_fingerprint: encoder.source_fingerprint().to_string(),
        })
    }

    pub fn validate(&self) -> Result<(), PersistenceError> {
        refuse_ungranted_execution_artifact(&self.artifact_kind)?;
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("unsupported artifact manifest format"));
        }
        if self.storage_format != ARTIFACT_STORAGE_FORMAT {
            return Err(integrity("noncanonical artifact storage format"));
        }
        if self.ordered_chunk_hashes.is_empty()
            || self
                .ordered_chunk_hashes
                .iter()
                .any(|hash| validate_sha256_hex(hash, "chunk hash").is_err())
        {
            return Err(integrity("invalid ordered artifact chunk hashes"));
        }
        validate_sha256_hex(&self.complete_payload_sha256, "complete payload hash")?;
        let expected_chunks = if self.total_uncompressed_bytes == 0 {
            1
        } else {
            self.total_uncompressed_bytes
                .div_ceil(ARTIFACT_CHUNK_BYTES as u64)
        };
        if u64::try_from(self.ordered_chunk_hashes.len()).ok() != Some(expected_chunks) {
            return Err(integrity("artifact chunk count does not match byte length"));
        }
        let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
        canonical.string(&self.artifact_kind)?;
        canonical.string(&self.semantic_version)?;
        canonical.string(&self.source_fingerprint)?;
        canonical.u64(self.total_uncompressed_bytes);
        canonical.string(&self.complete_payload_sha256)?;
        let expected = WarehouseArtifactId::from_digest(canonical.finish());
        if self.id != expected {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    /// Re-run the semantic owner encoder and require byte-identical length,
    /// complete hash, and canonical chunk hashes before publication.
    pub fn verify_second_pass(
        &self,
        encoder: &dyn CanonicalArtifactEncoder,
        max_artifact_bytes: u64,
    ) -> Result<(), PersistenceError> {
        self.validate()?;
        let reproduced = Self::plan(encoder, max_artifact_bytes)?;
        if self != &reproduced {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    pub fn emit_second_pass(
        &self,
        encoder: &dyn CanonicalArtifactEncoder,
        consumer: &mut dyn FnMut(WarehouseArtifactChunk) -> Result<(), PersistenceError>,
    ) -> Result<(), PersistenceError> {
        self.validate()?;
        if encoder.artifact_kind() != self.artifact_kind
            || encoder.semantic_version() != self.semantic_version
            || encoder.source_fingerprint() != self.source_fingerprint
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let chunk_count = u32::try_from(self.ordered_chunk_hashes.len())
            .map_err(|_| PersistenceError::LimitExceeded("artifact chunk count overflow".into()))?;
        let mut sink = ArtifactEmissionSink {
            manifest: self,
            consumer,
            complete: Sha256::new(),
            total_bytes: 0,
            chunk_payload: Vec::with_capacity(ARTIFACT_CHUNK_BYTES),
            chunk_index: 0,
            chunk_count,
            failure: None,
        };
        let encode_result = encoder.encode_canonical(&mut sink);
        if let Some(error) = sink.failure.take() {
            return Err(error);
        }
        encode_result?;
        sink.finish()
    }
}

// CR-075 local Parquet/DataFusion transport. Stable warehouse identities above
// remain backend-independent; only reachability and physical publication live
// in this section.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(any(target_os = "linux", windows))]
use std::sync::{Mutex as StdMutex, OnceLock};

#[cfg(windows)]
#[path = "factor_warehouse_windows.rs"]
mod windows;
#[cfg(windows)]
use windows::{
    WarehouseFile, cleanup_maintenance_attempts_nofollow, create_dirs, create_file, open_file,
    open_lock, promote_immutable, promote_prevalidated_immutable, remove_file,
    remove_maintenance_attempt_nofollow,
};
#[cfg(not(windows))]
type WarehouseFile = File;

use arrow::array::{
    Array, BinaryArray, BinaryViewArray, StringArray, StringViewArray, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

#[cfg(any(target_os = "linux", windows))]
const LOCAL_STORE_FORMAT: &str = "alfars-factor-warehouse-local-parquet-2";
const ARTIFACT_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.artifact-parquet-1";
const QUERY_INDEX_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.query-index-parquet-1";
const BATCH_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.batch-parquet-2";
const BATCH_COMMIT_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.batch-commit-parquet-2";
const ORPHAN_SNAPSHOT_PARQUET_SCHEMA: &str = "alfars.factor-warehouse.orphan-snapshot-parquet-1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorWarehouseConfig {
    pub format_version: u16,
    pub research_namespace: String,
    pub root: PathBuf,
    pub max_artifact_bytes: u64,
    pub max_inline_metadata_bytes: usize,
    pub max_batch_metadata_bytes: usize,
    pub max_batch_metadata_rows: usize,
    pub max_batch_candidates: usize,
    pub max_query_rows: usize,
    pub orphan_grace_micros: u64,
}

impl FactorWarehouseConfig {
    pub fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "unsupported format_version".to_string(),
            ));
        }
        validate_nonempty_canonical(&self.research_namespace, "research namespace")?;
        #[cfg(windows)]
        windows::normalize(&self.root)?;
        #[cfg(not(windows))]
        if !self.root.is_absolute()
            || self.root == Path::new("/")
            || self
                .root
                .components()
                .any(|component| !matches!(component, Component::RootDir | Component::Normal(_)))
        {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "root must be an absolute normalized local path".to_string(),
            ));
        }
        if self.max_artifact_bytes < ARTIFACT_CHUNK_BYTES as u64
            || self.max_inline_metadata_bytes == 0
            || self.max_batch_metadata_bytes < self.max_inline_metadata_bytes
            || self.max_batch_metadata_rows < 2
            || self.max_batch_candidates == 0
            || self.max_query_rows == 0
            || self.orphan_grace_micros == 0
        {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "all warehouse bounds must be positive and internally ordered".to_string(),
            ));
        }
        let chunk_count = self
            .max_artifact_bytes
            .div_ceil(ARTIFACT_CHUNK_BYTES as u64);
        if chunk_count > u64::from(u32::MAX) || self.max_batch_metadata_rows > u32::MAX as usize {
            return Err(PersistenceError::InvalidWarehouseConfig(
                "warehouse count bound exceeds its u32 carrier".to_string(),
            ));
        }
        Ok(())
    }
}

struct LocalWarehouseInner {
    config: FactorWarehouseConfig,
    canonical_root: PathBuf,
    mode: WarehouseMode,
    coordinator_authority_state: AtomicU8,
    #[cfg(windows)]
    windows_root: parking_lot::Mutex<
        Option<Arc<alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory>>,
    >,
}

#[derive(Clone)]
pub struct FactorWarehouseStore {
    inner: Arc<LocalWarehouseInner>,
}

pub struct FactorWarehouseCoordinatorAuthority {
    store: FactorWarehouseStore,
    lock_file: Option<File>,
    binding: alfars_persistence::ResearchCoordinatorAuthorityBinding,
}

impl Drop for FactorWarehouseCoordinatorAuthority {
    fn drop(&mut self) {
        drop(self.lock_file.take());
        self.store
            .inner
            .coordinator_authority_state
            .store(0, Ordering::Release);
    }
}

impl FactorWarehouseCoordinatorAuthority {
    pub fn binding(&self) -> &alfars_persistence::ResearchCoordinatorAuthorityBinding {
        &self.binding
    }
}

pub struct FactorWarehouseView {
    store: FactorWarehouseStore,
    head: NamespaceHeadRecord,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreparedObject {
    #[cfg(windows)]
    binding: windows::PreparedBinding,
    staged_path: PathBuf,
    final_path: PathBuf,
    file_sha256: String,
    byte_len: u64,
}

#[derive(Debug)]
pub struct PreparedArtifact {
    canonical_root: PathBuf,
    namespace: String,
    attempt: String,
    manifest: WarehouseArtifactManifest,
    first_writer: ArtifactWriteContext,
    object: PreparedObject,
    preparation_fingerprint: String,
}

impl PreparedArtifact {
    pub fn id(&self) -> &WarehouseArtifactId {
        &self.manifest.id
    }

    pub fn manifest(&self) -> &WarehouseArtifactManifest {
        &self.manifest
    }
}

/// Sealed owner projection consumed by `prepare_batch`. Its fields and
/// constructors are crate-private so Persistence never accepts caller-authored
/// roots or raw index entries.
#[derive(Debug)]
pub struct PreparedFamilyProjectionDelta {
    namespace: String,
    family_id: WarehouseForeignId,
    expected_predecessor_batch: Option<WarehouseBatchId>,
    expected_predecessor_head_fingerprint: String,
    predecessor_current_root: WarehouseArtifactId,
    predecessor_history_root: WarehouseArtifactId,
    predecessor_alias_root: WarehouseArtifactId,
    semantic_batch_commitment: String,
    current_release_entries: Vec<FamilyQueryIndexEntry>,
    decision_history_entries: Vec<FamilyQueryIndexEntry>,
    candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    audit_mode: FamilyProjectionAuditMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FamilyProjectionAuditMode {
    W1CanonicalEmpty,
    W3OwnerValidated,
}

impl PreparedFamilyProjectionDelta {
    pub fn w1_empty_audit(
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
        candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    ) -> Result<Self, PersistenceError> {
        draft.validate()?;
        predecessor.validate()?;
        if draft
            .rows
            .iter()
            .any(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        {
            return Err(integrity("W1 rejects every Audit decision row"));
        }
        for kind in [
            FamilyQueryIndexKind::CurrentReleases,
            FamilyQueryIndexKind::DecisionHistory,
        ] {
            let expected = canonical_empty_query_root(kind)?;
            let actual = match kind {
                FamilyQueryIndexKind::CurrentReleases => &predecessor.query_roots.current_releases,
                FamilyQueryIndexKind::DecisionHistory => &predecessor.query_roots.decision_history,
                _ => unreachable!(),
            };
            if actual != &expected {
                return Err(integrity(
                    "W1 requires canonical empty current/history predecessor roots",
                ));
            }
        }
        validate_candidate_alias_projection(&draft.rows, &candidate_alias_entries)?;
        Ok(Self {
            namespace: draft.rows[0].namespace.clone(),
            family_id: draft.family_id.clone(),
            expected_predecessor_batch: predecessor.batch_id.clone(),
            expected_predecessor_head_fingerprint: predecessor.deterministic_fingerprint.clone(),
            predecessor_current_root: predecessor.query_roots.current_releases.clone(),
            predecessor_history_root: predecessor.query_roots.decision_history.clone(),
            predecessor_alias_root: predecessor.query_roots.candidate_aliases.clone(),
            semantic_batch_commitment: draft.semantic_commitment()?,
            current_release_entries: Vec::new(),
            decision_history_entries: Vec::new(),
            candidate_alias_entries,
            audit_mode: FamilyProjectionAuditMode::W1CanonicalEmpty,
        })
    }

    pub fn w3_owner_validated(
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
        current_release_entries: Vec<FamilyQueryIndexEntry>,
        decision_history_entries: Vec<FamilyQueryIndexEntry>,
        candidate_alias_entries: Vec<FamilyQueryIndexEntry>,
    ) -> Result<Self, PersistenceError> {
        draft.validate()?;
        predecessor.validate()?;
        validate_w3_audit_projection(
            &draft.rows,
            &current_release_entries,
            &decision_history_entries,
        )?;
        validate_candidate_alias_projection(&draft.rows, &candidate_alias_entries)?;
        Ok(Self {
            namespace: draft.rows[0].namespace.clone(),
            family_id: draft.family_id.clone(),
            expected_predecessor_batch: predecessor.batch_id.clone(),
            expected_predecessor_head_fingerprint: predecessor.deterministic_fingerprint.clone(),
            predecessor_current_root: predecessor.query_roots.current_releases.clone(),
            predecessor_history_root: predecessor.query_roots.decision_history.clone(),
            predecessor_alias_root: predecessor.query_roots.candidate_aliases.clone(),
            semantic_batch_commitment: draft.semantic_commitment()?,
            current_release_entries,
            decision_history_entries,
            candidate_alias_entries,
            audit_mode: FamilyProjectionAuditMode::W3OwnerValidated,
        })
    }

    fn validate_for(
        &self,
        draft: &WarehouseBatchDraft,
        predecessor: &NamespaceHeadRecord,
    ) -> Result<(), PersistenceError> {
        if self.namespace != draft.rows[0].namespace
            || self.family_id != draft.family_id
            || self.expected_predecessor_batch != predecessor.batch_id
            || self.expected_predecessor_head_fingerprint != predecessor.deterministic_fingerprint
            || self.predecessor_current_root != predecessor.query_roots.current_releases
            || self.predecessor_history_root != predecessor.query_roots.decision_history
            || self.predecessor_alias_root != predecessor.query_roots.candidate_aliases
            || self.semantic_batch_commitment != draft.semantic_commitment()?
        {
            return Err(PersistenceError::ConcurrentNamespaceUpdate);
        }
        match self.audit_mode {
            FamilyProjectionAuditMode::W1CanonicalEmpty => {
                if draft
                    .rows
                    .iter()
                    .any(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
                    || predecessor.query_roots.current_releases
                        != canonical_empty_query_root(FamilyQueryIndexKind::CurrentReleases)?
                    || predecessor.query_roots.decision_history
                        != canonical_empty_query_root(FamilyQueryIndexKind::DecisionHistory)?
                    || !self.current_release_entries.is_empty()
                    || !self.decision_history_entries.is_empty()
                {
                    return Err(integrity("W1 Audit projection is not canonical empty"));
                }
            }
            FamilyProjectionAuditMode::W3OwnerValidated => validate_w3_audit_projection(
                &draft.rows,
                &self.current_release_entries,
                &self.decision_history_entries,
            )?,
        }
        validate_candidate_alias_projection(&draft.rows, &self.candidate_alias_entries)
    }
}

#[derive(Debug)]
pub struct PreparedWarehouseBatch {
    canonical_root: PathBuf,
    namespace: String,
    attempt: String,
    batch: WarehouseBatch,
    commit: WarehouseBatchCommit,
    successor: NamespaceHeadRecord,
    artifacts: Vec<PreparedObject>,
    batch_object: PreparedObject,
    manifest_object: PreparedObject,
    preparation_fingerprint: String,
}

impl PreparedWarehouseBatch {
    pub fn batch_id(&self) -> &WarehouseBatchId {
        &self.batch.id
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseQuery {
    pub entity_kind: Option<WarehouseEntityKind>,
    pub entity_id: Option<String>,
    pub subject_id: Option<String>,
    pub family_id: Option<String>,
    pub cohort_id: Option<String>,
    pub after: Option<WarehouseCursor>,
    pub limit: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseCursor {
    inner: WarehouseCursorInner,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum WarehouseCursorInner {
    Publication {
        query_fingerprint: String,
        publication_id: String,
        ordinal: u32,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        event_sequence: u64,
    },
    DependencyReverse {
        query_fingerprint: String,
        subject_id: String,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        publication_id: String,
        ordinal: u32,
    },
    EntityLookup {
        query_fingerprint: String,
        entity_kind: WarehouseEntityKind,
        entity_id: String,
        publication_id: String,
        ordinal: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehousePage {
    pub rows: Vec<WarehouseRow>,
    pub next: Option<WarehouseCursor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WarehousePublicationGeneration {
    format_version: u16,
    generation: u64,
    deterministic_fingerprint: String,
}

impl WarehousePublicationGeneration {
    fn new(generation: u64) -> Result<Self, PersistenceError> {
        let mut canonical = Canonical::domain(b"alfars.warehouse-publication-generation\0");
        canonical.u16(WAREHOUSE_FORMAT_VERSION);
        canonical.u64(generation);
        Ok(Self {
            format_version: WAREHOUSE_FORMAT_VERSION,
            generation,
            deterministic_fingerprint: hex_digest(canonical.finish()),
        })
    }

    fn validate(&self) -> Result<(), PersistenceError> {
        if self.format_version != WAREHOUSE_FORMAT_VERSION || self != &Self::new(self.generation)? {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

pub struct WarehouseOrphanAuditSession {
    snapshot_fingerprint: String,
    publication_generation: u64,
    head_set_fingerprint: String,
    scanned_candidate_count: u64,
    referenced_ordinary_artifact_count: u64,
    referenced_query_index_node_count: u64,
    total_orphan_ordinary_artifact_count: u64,
    total_orphan_query_index_node_count: u64,
    total_orphan_batch_count: u64,
    reader: Option<ParquetRecordBatchReader>,
    current_entries: Vec<WarehouseOrphanSnapshotEntry>,
    current_index: usize,
    cleanup_root: PathBuf,
    max_query_rows: usize,
    done: bool,
    maintenance_lock: Option<WarehouseFile>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarehouseOrphanAuditPage {
    pub snapshot_fingerprint: String,
    pub publication_generation: u64,
    pub head_set_fingerprint: String,
    pub scanned_candidate_count: u64,
    pub referenced_ordinary_artifact_count: u64,
    pub referenced_query_index_node_count: u64,
    pub total_orphan_ordinary_artifact_count: u64,
    pub total_orphan_query_index_node_count: u64,
    pub total_orphan_batch_count: u64,
    pub orphan_objects: Vec<WarehouseOrphanObjectEntry>,
    pub orphan_batches: Vec<WarehouseOrphanBatchEntry>,
    pub done: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseOrphanObjectEntry {
    pub artifact_id: WarehouseArtifactId,
    pub kind: WarehouseOrphanObjectKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseOrphanObjectKind {
    OrdinaryArtifact,
    QueryIndexNode,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarehouseOrphanBatchEntry {
    pub batch_id: WarehouseBatchId,
    pub state: WarehouseOrphanBatchState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarehouseOrphanBatchState {
    CompletePair,
    BatchOnly,
    ManifestOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "value")]
enum WarehouseOrphanSnapshotEntry {
    Object(WarehouseOrphanObjectEntry),
    Batch(WarehouseOrphanBatchEntry),
}

enum WarehouseArtifactReaderSource {
    Generic(ParquetRecordBatchReader),
    Execution {
        reader: parquet::file::serialized_reader::SerializedFileReader<ExecutionFile>,
        retained_decoder_heap: usize,
    },
}

pub struct WarehouseArtifactReader {
    reader: WarehouseArtifactReaderSource,
    manifest: WarehouseArtifactManifest,
    first_writer: ArtifactWriteContext,
    next_chunk: u32,
    current: io::Cursor<Vec<u8>>,
    delivered: u64,
    complete: Sha256,
    finished: bool,
}

#[cfg(any(target_os = "linux", windows))]
static LOCAL_WRITER_MUTEXES: OnceLock<StdMutex<HashMap<PathBuf, Arc<parking_lot::Mutex<()>>>>> =
    OnceLock::new();

struct ExternalLineSorter {
    directory: PathBuf,
    prefix: &'static str,
    capacity: usize,
    buffer: Vec<String>,
    runs: Vec<PathBuf>,
    sequence: usize,
}

impl ExternalLineSorter {
    fn new(directory: &Path, prefix: &'static str, capacity: usize) -> Self {
        Self {
            directory: directory.to_path_buf(),
            prefix,
            capacity: capacity.max(1),
            buffer: Vec::with_capacity(capacity.max(1)),
            runs: Vec::new(),
            sequence: 0,
        }
    }

    fn push(&mut self, line: String) -> Result<(), PersistenceError> {
        if line.contains(['\n', '\r']) {
            return Err(integrity("maintenance sort line contains a newline"));
        }
        self.buffer.push(line);
        if self.buffer.len() == self.capacity {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), PersistenceError> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        self.buffer.sort();
        self.buffer.dedup();
        let path = self
            .directory
            .join(format!("{}-{:08}.run", self.prefix, self.sequence));
        self.sequence += 1;
        let mut file = create_file(&path).map_err(fs_error)?;
        for line in &self.buffer {
            file.write_all(line.as_bytes()).map_err(fs_error)?;
            file.write_all(b"\n").map_err(fs_error)?;
        }
        file.sync_all().map_err(fs_error)?;
        self.buffer.clear();
        self.runs.push(path);
        Ok(())
    }

    fn finish(mut self) -> Result<PathBuf, PersistenceError> {
        self.flush()?;
        if self.runs.is_empty() {
            let path = self.directory.join(format!("{}-empty.run", self.prefix));
            let file = create_file(&path).map_err(fs_error)?;
            file.sync_all().map_err(fs_error)?;
            return Ok(path);
        }
        let mut generation = 0usize;
        while self.runs.len() > 1 {
            let mut next = Vec::new();
            for (group, inputs) in self.runs.chunks(16).enumerate() {
                let output = self.directory.join(format!(
                    "{}-merge-{generation:04}-{group:08}.run",
                    self.prefix
                ));
                merge_sorted_line_runs(inputs, &output)?;
                next.push(output);
            }
            for input in &self.runs {
                remove_file(input).map_err(fs_error)?;
            }
            self.runs = next;
            generation += 1;
        }
        Ok(self.runs.remove(0))
    }
}

fn merge_sorted_line_runs(inputs: &[PathBuf], output: &Path) -> Result<(), PersistenceError> {
    let mut readers = inputs
        .iter()
        .map(|path| open_file(path).map(BufReader::new).map_err(fs_error))
        .collect::<Result<Vec<_>, _>>()?;
    let mut heap = BinaryHeap::<Reverse<(String, usize)>>::new();
    for (index, reader) in readers.iter_mut().enumerate() {
        if let Some(line) = read_sort_line(reader)? {
            heap.push(Reverse((line, index)));
        }
    }
    let mut writer = create_file(output).map_err(fs_error)?;
    let mut previous = None::<String>;
    while let Some(Reverse((line, index))) = heap.pop() {
        if previous.as_deref() != Some(line.as_str()) {
            writer.write_all(line.as_bytes()).map_err(fs_error)?;
            writer.write_all(b"\n").map_err(fs_error)?;
            previous = Some(line);
        }
        if let Some(next) = read_sort_line(&mut readers[index])? {
            heap.push(Reverse((next, index)));
        }
    }
    writer.sync_all().map_err(fs_error)
}

fn read_sort_line(reader: &mut impl BufRead) -> Result<Option<String>, PersistenceError> {
    let mut line = String::new();
    if reader.read_line(&mut line).map_err(fs_error)? == 0 {
        return Ok(None);
    }
    while line.ends_with(['\n', '\r']) {
        line.pop();
    }
    Ok(Some(line))
}

impl FactorWarehouseStore {
    pub fn committed_batch(
        &self,
        id: &WarehouseBatchId,
    ) -> Result<WarehouseBatch, PersistenceError> {
        self.ensure_ready()?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        self.validate_head_chain(&head)?;
        let mut cursor = head.batch_id.clone();
        while let Some(batch_id) = cursor {
            let batch = self.load_batch(&batch_id)?;
            if &batch.id == id {
                return Ok(batch);
            }
            cursor = batch.expected_prior_namespace_head.clone();
        }
        Err(PersistenceError::NotFound)
    }

    pub fn open(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError> {
        Self::open_with_mode(config, WarehouseMode::ResearchRw)
    }

    pub fn open_research_rw(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError> {
        Self::open_with_mode(config, WarehouseMode::ResearchRw)
    }

    pub fn open_production_ro(config: &FactorWarehouseConfig) -> Result<Self, PersistenceError> {
        Self::open_with_mode(config, WarehouseMode::ProductionRo)
    }

    #[cfg(target_os = "linux")]
    pub fn open_with_mode(
        config: &FactorWarehouseConfig,
        mode: WarehouseMode,
    ) -> Result<Self, PersistenceError> {
        config.validate()?;
        Ok(Self {
            inner: Arc::new(LocalWarehouseInner {
                config: config.clone(),
                canonical_root: config.root.clone(),
                mode,
                coordinator_authority_state: AtomicU8::new(0),
            }),
        })
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn open_with_mode(
        _: &FactorWarehouseConfig,
        _: WarehouseMode,
    ) -> Result<Self, PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    pub fn config(&self) -> &FactorWarehouseConfig {
        &self.inner.config
    }

    pub fn mode(&self) -> WarehouseMode {
        self.inner.mode
    }

    pub(crate) fn require_writable(&self, op: &str) -> Result<(), PersistenceError> {
        if self.inner.mode.is_read_only() {
            return Err(PersistenceError::ReadOnlyViolation(format!(
                "operation `{op}` is forbidden on a ProductionRo warehouse store"
            )));
        }
        Ok(())
    }

    pub(crate) fn ensure_ready(&self) -> Result<(), PersistenceError> {
        if self.inner.mode.is_read_only() {
            self.validate_readonly_root()
        } else {
            self.initialize()
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn validate_readonly_root(&self) -> Result<(), PersistenceError> {
        self.inner.config.validate()?;
        preflight_root_before_creation(&self.inner.canonical_root)?;
        let root_metadata = fs::symlink_metadata(&self.inner.canonical_root).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                fs_error(error)
            }
        })?;
        if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
            return Err(PersistenceError::UnsupportedFilesystem(
                "warehouse root is not a real directory".to_string(),
            ));
        }
        let canonical = fs::canonicalize(&self.inner.canonical_root).map_err(fs_error)?;
        if canonical != self.inner.canonical_root {
            return Err(PersistenceError::UnsupportedFilesystem(
                "warehouse root must not traverse symbolic links".to_string(),
            ));
        }
        validate_local_filesystem(&canonical)?;
        let format_path = self.root_join("format");
        validate_owned_path(&self.inner.canonical_root, &format_path)?;
        let stored = fs::read_to_string(&format_path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                PersistenceError::NotFound
            } else {
                fs_error(error)
            }
        })?;
        if stored != LOCAL_STORE_FORMAT {
            return Err(integrity("unknown local factor-warehouse format"));
        }
        let heads_dir = self.root_join("heads");
        validate_owned_directory(&self.inner.canonical_root, &heads_dir)?;
        self.validate_heads_directory_shape()?;
        Ok(())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    pub(crate) fn validate_readonly_root(&self) -> Result<(), PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    #[cfg(target_os = "linux")]
    pub fn open_coordinator_authority(
        &self,
        binding: &alfars_persistence::ResearchCoordinatorAuthorityBinding,
        journal: &alfars_persistence::ResearchLocalPersistenceStore,
        transfer: &alfars_persistence::ResearchTransferStore,
    ) -> Result<FactorWarehouseCoordinatorAuthority, PersistenceError> {
        self.require_writable("open_coordinator_authority")?;
        self.initialize()?;
        self.inner
            .coordinator_authority_state
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| PersistenceError::AuthorityBusy)?;

        let opened = (|| {
            binding.validate()?;
            let expected = alfars_persistence::ResearchCoordinatorAuthorityBinding::new(
                alfars_persistence::ResearchCoordinatorAuthorityBindingInput {
                    journal_root: journal.root(),
                    journal_schema: journal.schema(),
                    warehouse_format_version: self.inner.config.format_version,
                    warehouse_research_namespace: &self.inner.config.research_namespace,
                    warehouse_root: &self.inner.canonical_root,
                    transfer_root: transfer.root(),
                    credential_set_fingerprint: binding.credential_set_fingerprint.clone(),
                    worker_policy_fingerprint: binding.worker_policy_fingerprint.clone(),
                },
            )?;
            if &expected != binding {
                return Err(PersistenceError::AuthorityBindingMismatch(
                    "binding roots or warehouse identity differ".into(),
                ));
            }

            let lock_path = self.root_join("locks/distributed-authority.lock");
            validate_owned_path(&self.inner.canonical_root, &lock_path)?;
            let lock_file = OpenOptions::new()
                .create(false)
                .read(true)
                .write(true)
                .open(lock_path)
                .map_err(fs_error)?;
            rustix::fs::flock(
                &lock_file,
                rustix::fs::FlockOperation::NonBlockingLockExclusive,
            )
            .map_err(|error| {
                if error == rustix::io::Errno::WOULDBLOCK {
                    PersistenceError::AuthorityBusy
                } else {
                    rustix_error(error)
                }
            })?;

            let bytes = serde_json::to_vec(binding).map_err(|error| {
                PersistenceError::Internal(format!("authority binding encode failed: {error}"))
            })?;
            let marker_path = self.root_join("distributed-authority-binding-v1");
            validate_owned_path(&self.inner.canonical_root, &marker_path)?;
            let warehouse_marker = match fs::symlink_metadata(&marker_path) {
                Ok(metadata) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        if !metadata.is_file()
                            || metadata.file_type().is_symlink()
                            || metadata.nlink() != 1
                        {
                            return Err(PersistenceError::AuthorityBindingMismatch(
                                "warehouse authority marker is not a private regular file".into(),
                            ));
                        }
                    }
                    Some(fs::read(&marker_path).map_err(fs_error)?)
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => return Err(fs_error(error)),
            };
            if warehouse_marker
                .as_ref()
                .is_some_and(|stored| stored.as_slice() != bytes)
            {
                return Err(PersistenceError::AuthorityBindingMismatch(
                    "warehouse authority marker contains a different binding".into(),
                ));
            }

            let checkpoints = alfars_persistence::CheckpointStore::from_research_local(journal);
            let owner_key =
                alfars_persistence::Checkpoint::new("distributed-research.authority-binding.v1");
            let journal_owner = match checkpoints.load(&owner_key) {
                Ok(stored) => Some(stored),
                Err(PersistenceError::NotFound) => None,
                Err(error) => return Err(error),
            };
            if journal_owner
                .as_ref()
                .is_some_and(|stored| stored.as_slice() != bytes)
            {
                return Err(PersistenceError::AuthorityBindingMismatch(
                    "journal authority owner contains a different binding".into(),
                ));
            }
            match (warehouse_marker.is_some(), journal_owner.is_some()) {
                (false, true) => {
                    return Err(PersistenceError::AuthorityBindingMismatch(
                        "journal authority owner exists without warehouse marker".into(),
                    ));
                }
                (false, false) => {
                    write_atomic_bytes(&marker_path, &bytes)?;
                    sync_dir(&self.inner.canonical_root)?;
                    checkpoints.insert_if_absent_exact(&owner_key, &bytes)?;
                }
                (true, false) => {
                    checkpoints.insert_if_absent_exact(&owner_key, &bytes)?;
                }
                (true, true) => {}
            }

            self.inner
                .coordinator_authority_state
                .store(2, Ordering::Release);
            Ok(FactorWarehouseCoordinatorAuthority {
                store: self.clone(),
                lock_file: Some(lock_file),
                binding: binding.clone(),
            })
        })();
        if opened.is_err() {
            self.inner
                .coordinator_authority_state
                .store(0, Ordering::Release);
        }
        opened
    }

    #[cfg(target_os = "linux")]
    pub fn initialize(&self) -> Result<(), PersistenceError> {
        self.require_writable("initialize")?;
        self.inner.config.validate()?;
        if cfg!(not(target_os = "linux")) {
            return Err(PersistenceError::UnsupportedFilesystem(
                "CR-075 supports one Linux host only".to_string(),
            ));
        }
        preflight_root_before_creation(&self.inner.canonical_root)?;
        create_dirs(&self.inner.canonical_root).map_err(fs_error)?;
        let canonical = fs::canonicalize(&self.inner.canonical_root).map_err(fs_error)?;
        if canonical != self.inner.canonical_root {
            return Err(PersistenceError::UnsupportedFilesystem(
                "warehouse root must not traverse symbolic links".to_string(),
            ));
        }
        validate_local_filesystem(&canonical)?;
        for relative in [
            "locks",
            "staging",
            "staging/maintenance",
            "objects/artifacts",
            "objects/index",
            "batches",
            "manifests",
            "heads",
        ] {
            let owned = self.root_join(relative);
            validate_owned_path(&self.inner.canonical_root, &owned)?;
            create_dirs(&owned).map_err(fs_error)?;
            validate_owned_directory(&self.inner.canonical_root, &owned)?;
        }
        let format_path = self.root_join("format");
        validate_owned_path(&self.inner.canonical_root, &format_path)?;
        if format_path.exists() {
            let stored = fs::read_to_string(&format_path).map_err(fs_error)?;
            if stored != LOCAL_STORE_FORMAT {
                return Err(integrity("unknown local factor-warehouse format"));
            }
        } else {
            write_atomic_bytes(&format_path, LOCAL_STORE_FORMAT.as_bytes())?;
            sync_dir(&self.inner.canonical_root)?;
        }
        let lock_path = self.root_join("locks/writer.lock");
        validate_owned_path(&self.inner.canonical_root, &lock_path)?;
        let lock = OpenOptions::new()
            .create(true)
            // The lock inode is durable coordination state; opening it must
            // never rewrite or truncate it.
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path)
            .map_err(fs_error)?;
        lock.sync_all().map_err(fs_error)?;
        let maintenance_lock_path = self.root_join("locks/maintenance.lock");
        validate_owned_path(&self.inner.canonical_root, &maintenance_lock_path)?;
        let maintenance_lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(maintenance_lock_path)
            .map_err(fs_error)?;
        maintenance_lock.sync_all().map_err(fs_error)?;
        let authority_lock_path = self.root_join("locks/distributed-authority.lock");
        validate_owned_path(&self.inner.canonical_root, &authority_lock_path)?;
        let authority_lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(authority_lock_path)
            .map_err(fs_error)?;
        authority_lock.sync_all().map_err(fs_error)?;
        self.validate_heads_directory_shape()?;
        let needs_head_reconciliation = self
            .read_heads_file_nofollow("publication-generation.meta")?
            .is_none()
            || self.head_entry_exists_nofollow(".publication-generation.tmp")?
            || self.head_entry_exists_nofollow(".namespace-head.tmp")?;
        if needs_head_reconciliation {
            self.with_writer_lock(|| self.initialize_publication_generation())?;
        } else {
            self.read_publication_generation()?;
        }
        Ok(())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    pub fn initialize(&self) -> Result<(), PersistenceError> {
        self.require_writable("initialize")?;
        Err(unsupported_factor_warehouse_filesystem())
    }

    pub fn claim_namespace(
        &self,
        family_id: &WarehouseForeignId,
        context: &ArtifactWriteContext,
    ) -> Result<NamespaceHeadRecord, PersistenceError> {
        self.require_writable("claim_namespace")?;
        self.initialize()?;
        context.validate()?;
        let empty_nodes = [
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::CurrentReleases),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::DecisionHistory),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::CandidateAliases),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::PublicationOrder),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::EntityLookup),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::DependencyReverse),
            FamilyQueryIndexNode::empty(FamilyQueryIndexKind::ReachableArtifacts),
        ];
        let mut prepared = Vec::with_capacity(7);
        for node in &empty_nodes {
            prepared.push(self.put_query_index_node(node, context)?);
        }
        let roots = WarehouseQueryRoots::derive(
            prepared[0].id().clone(),
            prepared[1].id().clone(),
            prepared[2].id().clone(),
            prepared[3].id().clone(),
            prepared[4].id().clone(),
            prepared[5].id().clone(),
            prepared[6].id().clone(),
        )?;
        let intended = NamespaceHeadRecord::bootstrap(
            self.inner.config.research_namespace.clone(),
            family_id.clone(),
            roots,
        )?;
        self.with_writer_lock(|| {
            if let Some(stored) = self.read_head()? {
                if stored.family_id == *family_id {
                    #[cfg(windows)]
                    sync_dir(&self.root_join("heads"))?;
                    return Ok(stored);
                }
                return Err(PersistenceError::Conflict(
                    "research namespace is already claimed by another family".to_string(),
                ));
            }
            self.advance_publication_generation()?;
            for artifact in &prepared {
                self.validate_prepared_artifact(artifact)?;
                promote_immutable(&artifact.object)?;
            }
            self.sync_object_directories(&prepared.iter().map(|p| &p.object).collect::<Vec<_>>())?;
            self.write_head(&intended)?;
            Ok(intended.clone())
        })
    }

    pub fn put_artifact(
        &self,
        encoder: &dyn CanonicalArtifactEncoder,
        context: &ArtifactWriteContext,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.require_writable("put_artifact")?;
        refuse_ungranted_execution_artifact(encoder.artifact_kind())?;
        self.initialize()?;
        context.validate()?;
        let manifest =
            WarehouseArtifactManifest::plan(encoder, self.inner.config.max_artifact_bytes)?;
        let final_path = self.artifact_path(&manifest.id, manifest.artifact_kind.as_str());
        let attempt = operational_attempt("artifact", manifest.id.as_str(), context)?;
        let attempt_dir = self.root_join(&format!("staging/{attempt}"));
        create_dirs(&attempt_dir).map_err(fs_error)?;
        let staged_path = attempt_dir.join("artifact.parquet");
        let first_writer = if final_path.exists() {
            validate_artifact_storage(&final_path, &manifest, None)?
        } else {
            write_artifact_parquet(&staged_path, &manifest, encoder, context)?;
            validate_artifact_storage(&staged_path, &manifest, Some(context))?
        };
        let actual_path = if staged_path.exists() {
            &staged_path
        } else {
            &final_path
        };
        let object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(actual_path)?,
            file_sha256: sha256_file(actual_path)?,
            byte_len: fs::metadata(actual_path).map_err(fs_error)?.len(),
            final_path,
            staged_path,
        };
        let preparation_fingerprint = prepared_artifact_fingerprint(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &manifest,
            &first_writer,
            &object,
        )?;
        Ok(PreparedArtifact {
            canonical_root: self.inner.canonical_root.clone(),
            namespace: self.inner.config.research_namespace.clone(),
            attempt,
            manifest,
            first_writer,
            object,
            preparation_fingerprint,
        })
    }

    fn put_query_index_node(
        &self,
        node: &FamilyQueryIndexNode,
        context: &ArtifactWriteContext,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.initialize()?;
        node.validate()?;
        context.validate()?;
        let encoder = FamilyQueryIndexNodeEncoder::new(node)?;
        let manifest =
            WarehouseArtifactManifest::plan(&encoder, self.inner.config.max_artifact_bytes)?;
        let final_path = self.artifact_path(&manifest.id, &manifest.artifact_kind);
        let attempt = operational_attempt("artifact", manifest.id.as_str(), context)?;
        let attempt_dir = self.root_join(&format!("staging/{attempt}"));
        create_dirs(&attempt_dir).map_err(fs_error)?;
        let staged_path = attempt_dir.join("artifact.parquet");
        let first_writer = if final_path.exists() {
            let (stored, writer) = read_query_index_storage(
                &final_path,
                &manifest,
                None,
                self.inner.config.max_artifact_bytes,
            )?;
            if &stored != node {
                return Err(PersistenceError::Collision(
                    "query-index id maps to different logical content".into(),
                ));
            }
            writer
        } else {
            write_query_index_parquet(&staged_path, &manifest, node, context)?;
            let (stored, writer) = read_query_index_storage(
                &staged_path,
                &manifest,
                Some(context),
                self.inner.config.max_artifact_bytes,
            )?;
            if &stored != node {
                return Err(PersistenceError::FingerprintMismatch);
            }
            writer
        };
        let actual_path = if staged_path.exists() {
            &staged_path
        } else {
            &final_path
        };
        let object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(actual_path)?,
            file_sha256: sha256_file(actual_path)?,
            byte_len: fs::metadata(actual_path).map_err(fs_error)?.len(),
            final_path,
            staged_path,
        };
        let preparation_fingerprint = prepared_artifact_fingerprint(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &manifest,
            &first_writer,
            &object,
        )?;
        Ok(PreparedArtifact {
            canonical_root: self.inner.canonical_root.clone(),
            namespace: self.inner.config.research_namespace.clone(),
            attempt,
            manifest,
            first_writer,
            object,
            preparation_fingerprint,
        })
    }

    pub fn prepare_batch(
        &self,
        draft: WarehouseBatchDraft,
        family_projection: PreparedFamilyProjectionDelta,
        artifacts: &[PreparedArtifact],
        context: &ArtifactWriteContext,
    ) -> Result<PreparedWarehouseBatch, PersistenceError> {
        self.require_writable("prepare_batch")?;
        self.initialize()?;
        context.validate()?;
        draft.validate()?;
        if draft.rows[0].namespace != self.inner.config.research_namespace {
            return Err(integrity("batch namespace does not match store"));
        }
        if draft
            .rows
            .iter()
            .any(|row| row.payload.len() > self.inner.config.max_inline_metadata_bytes)
        {
            return Err(PersistenceError::LimitExceeded(
                "metadata payload exceeds max_inline_metadata_bytes; use an artifact reference"
                    .to_string(),
            ));
        }
        if draft.rows.len() > self.inner.config.max_batch_metadata_rows {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_rows".to_string(),
            ));
        }
        let current = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        family_projection.validate_for(&draft, &current)?;
        let batch = draft.publish()?;
        for (kind, entries) in [
            (
                FamilyQueryIndexKind::CurrentReleases,
                family_projection.current_release_entries.as_slice(),
            ),
            (
                FamilyQueryIndexKind::DecisionHistory,
                family_projection.decision_history_entries.as_slice(),
            ),
            (
                FamilyQueryIndexKind::CandidateAliases,
                family_projection.candidate_alias_entries.as_slice(),
            ),
        ] {
            for entry in entries {
                validate_family_index_reference(
                    self,
                    kind,
                    &entry.key,
                    &entry.value,
                    Some(&batch),
                )?;
            }
        }
        for row in &batch.rows {
            let Some((expected_kind, expected_version)) = w2_payload_dispatch(row.entity_kind)
            else {
                continue;
            };
            let payload_ref = WarehousePayloadRef::decode_canonical(&row.payload)?;
            if row.semantic_version != expected_version
                || row.source_fingerprint != payload_ref.owner_fingerprint
                || payload_ref.artifact_kind != expected_kind
                || payload_ref.artifact_semantic_version != expected_version
            {
                return Err(integrity(
                    "W2 semantic row does not match the closed payload-ref dispatch",
                ));
            }
            let manifest = if let Some(prepared) = artifacts
                .iter()
                .find(|artifact| artifact.id() == &payload_ref.artifact_id)
            {
                self.validate_prepared_artifact(prepared)?;
                prepared.manifest.clone()
            } else if let Some(commit) = batch.rows.iter().find(|candidate| {
                candidate.entity_kind == WarehouseEntityKind::ArtifactCommit
                    && candidate.entity_id == payload_ref.artifact_id.as_str()
            }) {
                let manifest: WarehouseArtifactManifest = serde_json::from_slice(&commit.payload)
                    .map_err(|error| {
                    integrity(format!("W2 artifact manifest decode failed: {error}"))
                })?;
                manifest.validate()?;
                manifest
            } else {
                if !self.artifact_reachable(&current, &payload_ref.artifact_id)? {
                    return Err(integrity(
                        "W2 payload-ref artifact is neither prepared nor predecessor-reachable",
                    ));
                }
                self.open_artifact_unchecked(&payload_ref.artifact_id, &payload_ref.artifact_kind)?
                    .manifest
            };
            if manifest.id != payload_ref.artifact_id
                || manifest.artifact_kind != payload_ref.artifact_kind
                || manifest.semantic_version != payload_ref.artifact_semantic_version
                || manifest.source_fingerprint != payload_ref.owner_fingerprint
                || manifest.total_uncompressed_bytes != payload_ref.payload_len
                || manifest.complete_payload_sha256 != payload_ref.payload_sha256
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
        }
        for artifact in artifacts {
            self.validate_prepared_artifact(artifact)?;
            let referenced = batch.rows.iter().any(|row| {
                row.entity_kind == WarehouseEntityKind::ArtifactCommit
                    && row.entity_id == artifact.id().as_str()
            });
            if !referenced || is_query_index_artifact(&artifact.manifest.artifact_kind) {
                return Err(integrity(
                    "prepared ordinary artifact is not referenced exactly by the batch",
                ));
            }
        }
        for row in batch
            .rows
            .iter()
            .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload)
                .map_err(|error| {
                    integrity(format!("artifact-commit manifest decode failed: {error}"))
                })?;
            manifest.validate()?;
            let canonical = serde_json::to_vec(&manifest).map_err(|error| {
                integrity(format!("artifact-commit manifest encode failed: {error}"))
            })?;
            if canonical != row.payload
                || manifest.id.as_str() != row.entity_id
                || manifest.semantic_version != row.semantic_version
                || manifest.source_fingerprint != row.source_fingerprint
            {
                return Err(integrity(
                    "artifact-commit row does not canonically bind its manifest",
                ));
            }
            if let Some(prepared) = artifacts
                .iter()
                .find(|artifact| artifact.id() == &manifest.id)
            {
                if prepared.manifest != manifest {
                    return Err(PersistenceError::FingerprintMismatch);
                }
            } else {
                if !self.artifact_reachable(&current, &manifest.id)? {
                    return Err(integrity(
                        "artifact-commit is neither predecessor-reachable nor prepared",
                    ));
                }
                let stored = self.open_artifact_unchecked(&manifest.id, &manifest.artifact_kind)?;
                if stored.manifest != manifest {
                    return Err(PersistenceError::FingerprintMismatch);
                }
            }
        }

        let mut derived_nodes = Vec::<PreparedArtifact>::new();
        let candidate_aliases = if family_projection.candidate_alias_entries.is_empty() {
            current.query_roots.candidate_aliases.clone()
        } else {
            let (root, prepared) = self.path_copy_family_index(
                &current.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
                &family_projection.candidate_alias_entries,
                context,
            )?;
            derived_nodes.extend(prepared);
            root
        };
        let mut derived_root = |kind: FamilyQueryIndexKind,
                                predecessor: &WarehouseArtifactId,
                                entries: Vec<FamilyQueryIndexEntry>|
         -> Result<WarehouseArtifactId, PersistenceError> {
            if entries.is_empty() {
                return Ok(predecessor.clone());
            }
            let (root, prepared) =
                self.path_copy_family_index(predecessor, kind, &entries, context)?;
            derived_nodes.extend(prepared);
            Ok(root)
        };
        let current_releases = derived_root(
            FamilyQueryIndexKind::CurrentReleases,
            &current.query_roots.current_releases,
            family_projection.current_release_entries.clone(),
        )?;
        let decision_history = derived_root(
            FamilyQueryIndexKind::DecisionHistory,
            &current.query_roots.decision_history,
            family_projection.decision_history_entries.clone(),
        )?;
        let publication_order = derived_root(
            FamilyQueryIndexKind::PublicationOrder,
            &current.query_roots.publication_order,
            generic_row_index_entries(&batch.rows, FamilyQueryIndexKind::PublicationOrder)?,
        )?;
        let entity_lookup = derived_root(
            FamilyQueryIndexKind::EntityLookup,
            &current.query_roots.entity_lookup,
            generic_row_index_entries(&batch.rows, FamilyQueryIndexKind::EntityLookup)?,
        )?;
        let dependency_reverse = derived_root(
            FamilyQueryIndexKind::DependencyReverse,
            &current.query_roots.dependency_reverse,
            generic_row_index_entries(&batch.rows, FamilyQueryIndexKind::DependencyReverse)?,
        )?;
        let reachable_artifacts = derived_root(
            FamilyQueryIndexKind::ReachableArtifacts,
            &current.query_roots.reachable_artifacts,
            reachable_artifact_index_entries(&batch.rows)?,
        )?;
        let query_roots = WarehouseQueryRoots::derive(
            current_releases,
            decision_history,
            candidate_aliases,
            publication_order,
            entity_lookup,
            dependency_reverse,
            reachable_artifacts,
        )?;
        let successor = current.successor(&batch, query_roots.clone())?;
        let mut artifact_objects = artifacts
            .iter()
            .map(|artifact| artifact.object.clone())
            .collect::<Vec<_>>();
        artifact_objects.extend(derived_nodes.iter().map(|artifact| artifact.object.clone()));
        let attempt = operational_attempt("batch", batch.id.as_str(), context)?;
        let attempt_dir = self.root_join(&format!("staging/{attempt}"));
        create_dirs(&attempt_dir).map_err(fs_error)?;
        let batch_staged = attempt_dir.join("batch.parquet");
        let commit_staged = attempt_dir.join("manifest.parquet");
        let batch_bytes = serde_json::to_vec(&batch)
            .map_err(|error| integrity(format!("batch encode failed: {error}")))?;
        let commit = WarehouseBatchCommit::from_batch(&batch, query_roots)?;
        let commit_bytes = serde_json::to_vec(&commit)
            .map_err(|error| integrity(format!("batch commit encode failed: {error}")))?;
        let total = batch_bytes
            .len()
            .checked_add(commit_bytes.len())
            .ok_or_else(|| PersistenceError::LimitExceeded("batch bytes overflow".into()))?;
        if total > self.inner.config.max_batch_metadata_bytes {
            return Err(PersistenceError::LimitExceeded(
                "batch exceeds max_batch_metadata_bytes".to_string(),
            ));
        }
        write_batch_parquet(&batch_staged, &batch)?;
        write_batch_commit_parquet(&commit_staged, &batch.id, &commit)?;
        let decoded_batch = read_batch_parquet(
            &batch_staged,
            &batch.id,
            self.inner.config.max_batch_metadata_rows,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        let decoded_commit = read_batch_commit_parquet(
            &commit_staged,
            &batch.id,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        if decoded_batch != batch || decoded_commit != commit {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let batch_object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(&batch_staged)?,
            file_sha256: sha256_file(&batch_staged)?,
            byte_len: fs::metadata(&batch_staged).map_err(fs_error)?.len(),
            final_path: self.batch_path(&batch.id),
            staged_path: batch_staged,
        };
        let manifest_object = PreparedObject {
            #[cfg(windows)]
            binding: windows::PreparedBinding::open(&commit_staged)?,
            file_sha256: sha256_file(&commit_staged)?,
            byte_len: fs::metadata(&commit_staged).map_err(fs_error)?.len(),
            final_path: self.manifest_path(&batch.id),
            staged_path: commit_staged,
        };
        let preparation_fingerprint = prepared_batch_fingerprint(
            &self.inner.canonical_root,
            &self.inner.config.research_namespace,
            &attempt,
            &batch,
            &successor,
            &artifact_objects,
            &batch_object,
            &manifest_object,
        )?;
        Ok(PreparedWarehouseBatch {
            canonical_root: self.inner.canonical_root.clone(),
            namespace: self.inner.config.research_namespace.clone(),
            attempt,
            batch,
            commit,
            successor,
            artifacts: artifact_objects,
            batch_object,
            manifest_object,
            preparation_fingerprint,
        })
    }

    pub fn publish_batch(&self, prepared: &PreparedWarehouseBatch) -> Result<(), PersistenceError> {
        self.require_writable("publish_batch")?;
        self.initialize()?;
        self.validate_prepared_batch(prepared)?;
        self.with_writer_lock(|| {
            let current = self.read_head()?.ok_or(PersistenceError::NotFound)?;
            if current.batch_id.as_ref() == Some(&prepared.batch.id)
                && current.deterministic_fingerprint == prepared.successor.deterministic_fingerprint
            {
                self.validate_committed_batch(&prepared.batch.id)?;
                #[cfg(windows)]
                sync_dir(&self.root_join("heads"))?;
                return Ok(());
            }
            if current.batch_id != prepared.batch.expected_prior_namespace_head
                || current.deterministic_fingerprint
                    != prepared.batch.expected_prior_namespace_head_fingerprint
            {
                return Err(PersistenceError::Conflict(
                    "namespace head no longer matches prepared predecessor".to_string(),
                ));
            }
            self.advance_publication_generation()?;
            for object in &prepared.artifacts {
                promote_prevalidated_immutable(object)?;
            }
            promote_prevalidated_immutable(&prepared.batch_object)?;
            promote_prevalidated_immutable(&prepared.manifest_object)?;
            let mut all = prepared.artifacts.iter().collect::<Vec<_>>();
            all.push(&prepared.batch_object);
            all.push(&prepared.manifest_object);
            self.sync_object_directories(&all)?;
            self.write_head(&prepared.successor)?;
            Ok(())
        })
    }

    pub fn committed_view(&self) -> Result<FactorWarehouseView, PersistenceError> {
        self.ensure_ready()?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        self.validate_head_chain(&head)
            .map_err(|error| match error {
                PersistenceError::NotFound => {
                    integrity("committed head references a missing owner")
                }
                other => other,
            })?;
        Ok(FactorWarehouseView {
            store: self.clone(),
            head,
        })
    }

    pub fn path_copy_family_index(
        &self,
        root: &WarehouseArtifactId,
        kind: FamilyQueryIndexKind,
        entries: &[FamilyQueryIndexEntry],
        context: &ArtifactWriteContext,
    ) -> Result<(WarehouseArtifactId, Vec<PreparedArtifact>), PersistenceError> {
        self.require_writable("path_copy_family_index")?;
        context.validate()?;
        if entries.windows(2).any(|pair| pair[0].key >= pair[1].key) {
            return Err(integrity(
                "query-index delta keys must be strictly byte-sorted",
            ));
        }
        if entries.len() > self.inner.config.max_batch_metadata_rows {
            return Err(PersistenceError::LimitExceeded(
                "query-index delta exceeds the batch row bound".to_string(),
            ));
        }
        let mut builder = LocalQueryIndexBuilder {
            store: self,
            staged: HashMap::new(),
            committed: RefCell::new(HashMap::new()),
        };
        let mut current = root.clone();
        for entry in entries {
            validate_query_index_key(kind, &entry.key)?;
            validate_query_index_value(kind, &entry.value)?;
            current = match insert_local_query_index_entry(
                &mut builder,
                &current,
                kind,
                &entry.key,
                &entry.value,
                kind == FamilyQueryIndexKind::CurrentReleases,
            )? {
                QueryIndexInsertResult::Single(node) => node.id,
                QueryIndexInsertResult::Split { left, right } => {
                    let level = left
                        .node
                        .level
                        .checked_add(1)
                        .ok_or_else(|| integrity("query-index level overflow"))?;
                    build_local_query_index_branch(
                        &mut builder,
                        kind,
                        level,
                        vec![left.id, right.id],
                    )?
                    .id
                }
            };
        }
        let mut reachable = std::collections::HashSet::new();
        collect_staged_query_nodes(&current, &builder.staged, &mut reachable)?;
        let mut reachable_staged = reachable
            .into_iter()
            .filter(|id| builder.staged.contains_key(id))
            .collect::<Vec<_>>();
        reachable_staged.sort();
        let mut artifacts = Vec::with_capacity(reachable_staged.len());
        for id in reachable_staged {
            let node = builder
                .staged
                .get(&id)
                .ok_or_else(|| integrity("reachable staged query node disappeared"))?;
            let prepared = self.put_query_index_node(node, context)?;
            if prepared.id().as_str() != id {
                return Err(PersistenceError::FingerprintMismatch);
            }
            artifacts.push(prepared);
        }
        Ok((current, artifacts))
    }

    pub fn open_artifact(
        &self,
        id: &WarehouseArtifactId,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        let manifest = self
            .reachable_artifact_manifest(&head, id)?
            .ok_or(PersistenceError::NotFound)?;
        self.open_artifact_unchecked(id, &manifest.artifact_kind)
    }

    pub fn open_owner_bound_artifact(
        &self,
        id: &WarehouseArtifactId,
        owner_kind: WarehouseEntityKind,
        expected_artifact_kind: &str,
        expected_semantic_version: &str,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        refuse_ungranted_execution_artifact(expected_artifact_kind)?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        self.validate_head_chain(&head)?;
        let manifest = self
            .reachable_artifact_manifest(&head, id)?
            .ok_or(PersistenceError::NotFound)?;
        if manifest.artifact_kind != expected_artifact_kind
            || manifest.semantic_version != expected_semantic_version
        {
            return Err(PersistenceError::FingerprintMismatch);
        }

        let commit_rows = committed_entity_rows_exact_at_head(
            self,
            &head,
            WarehouseEntityKind::ArtifactCommit,
            id.as_str(),
            2,
        )?;
        if commit_rows.len() != 1 {
            return Err(integrity(
                "owner artifact does not have exactly one committed manifest row",
            ));
        }
        let commit = &commit_rows[0];
        let committed_manifest: WarehouseArtifactManifest = serde_json::from_slice(&commit.payload)
            .map_err(|error| {
                integrity(format!("artifact-commit manifest decode failed: {error}"))
            })?;
        if committed_manifest != manifest
            || commit.entity_id != id.as_str()
            || commit.semantic_version != manifest.semantic_version
            || commit.source_fingerprint != manifest.source_fingerprint
        {
            return Err(PersistenceError::FingerprintMismatch);
        }

        let owner_rows =
            committed_entity_rows_exact_at_head(self, &head, owner_kind, &commit.subject_id, 2)?;
        if owner_rows.len() != 1 {
            return Err(integrity(
                "owner artifact does not resolve to exactly one committed owner row",
            ));
        }
        let owner = &owner_rows[0];
        if owner.subject_id != commit.subject_id
            || owner.payload_sha256 != manifest.complete_payload_sha256
            || manifest.source_fingerprint != owner.entity_id
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        self.open_artifact_unchecked(id, &manifest.artifact_kind)
    }

    fn open_artifact_unchecked(
        &self,
        id: &WarehouseArtifactId,
        expected_artifact_kind: &str,
    ) -> Result<WarehouseArtifactReader, PersistenceError> {
        refuse_ungranted_execution_artifact(expected_artifact_kind)?;
        let ordinary = self.artifact_path(id, "artifact");
        let index = self.artifact_path(id, "family-query-index-node");
        let path = match (ordinary.exists(), index.exists()) {
            (true, false) => ordinary,
            (false, true) => index,
            (false, false) => return Err(PersistenceError::NotFound),
            (true, true) => return Err(integrity("artifact exists at two physical paths")),
        };
        open_artifact_reader(&path, id)
    }

    /// Resolve the zero, unique, or ambiguous owner through the existing exact
    /// identity index path, without paging across unrelated entity prefixes.
    pub fn committed_entity_rows_exact(
        &self,
        entity_kind: WarehouseEntityKind,
        entity_id: &str,
    ) -> Result<Vec<WarehouseRow>, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        let query = WarehouseQuery {
            entity_kind: Some(entity_kind),
            entity_id: Some(entity_id.to_string()),
            subject_id: None,
            family_id: None,
            cohort_id: None,
            after: None,
            limit: 2,
        };
        // Preserve the original Lab query's rejection when max_query_rows < 2.
        validate_query(&query, &self.inner.config)?;
        committed_entity_rows_exact(self, entity_kind, entity_id, 2)
    }

    pub fn rows(&self, query: &WarehouseQuery) -> Result<WarehousePage, PersistenceError> {
        if self.mode().is_read_only() {
            self.validate_readonly_root()?;
        }
        validate_query(query, &self.inner.config)?;
        let head = self.read_head()?.ok_or(PersistenceError::NotFound)?;
        let (kind, root) = selected_generic_root(query, &head)?;
        let query_fingerprint =
            warehouse_query_fingerprint(query, &self.inner.config.research_namespace, &head, kind)?;
        let after_key = match &query.after {
            Some(cursor) => {
                if cursor.query_fingerprint() != query_fingerprint || cursor.kind() != kind {
                    return Err(integrity(
                        "warehouse cursor does not bind the exact query and committed head",
                    ));
                }
                let key = cursor.key();
                validate_query_index_key(kind, &key)?;
                Some(key)
            }
            None => initial_query_seek_key(query),
        };
        let raw_budget = self.inner.config.max_query_rows;
        let entries = collect_generic_query_entries_parquet(
            self,
            root,
            kind,
            after_key.as_deref(),
            raw_budget,
        )?;
        let mut rows = Vec::with_capacity(query.limit.min(entries.len()));
        let mut last_raw = None;
        let mut has_more = false;
        for (index, entry) in entries.iter().enumerate() {
            let row: WarehouseRow = serde_json::from_slice(&entry.value)
                .map_err(|error| integrity(format!("indexed row decode failed: {error}")))?;
            row.validate_published()?;
            if serde_json::to_vec(&row)
                .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?
                != entry.value
                || row_query_key(&row, query) != entry.key
            {
                return Err(PersistenceError::FingerprintMismatch);
            }
            if rows.len() < query.limit && row_matches_query(&row, query)? {
                rows.push(row.clone());
            }
            last_raw = Some(row);
            if rows.len() == query.limit {
                has_more = index + 1 < entries.len() || entries.len() == raw_budget;
                break;
            }
        }
        if rows.len() < query.limit && entries.len() == raw_budget {
            has_more = true;
        }
        let next = has_more
            .then(|| {
                last_raw
                    .as_ref()
                    .map(|row| cursor_for_row(row, query, query_fingerprint.clone()))
            })
            .flatten();
        Ok(WarehousePage { rows, next })
    }

    pub fn begin_orphan_audit(&self) -> Result<WarehouseOrphanAuditSession, PersistenceError> {
        self.require_writable("begin_orphan_audit")?;
        self.initialize()?;
        let maintenance_lock =
            open_lock(&self.root_join("locks/maintenance.lock"), true).map_err(fs_error)?;
        maintenance_lock.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        self.cleanup_abandoned_maintenance()?;
        let attempt = format!("audit-{}", uuid::Uuid::new_v4());
        let cleanup_root = self.root_join(&format!("staging/maintenance/{attempt}"));
        validate_owned_path(&self.inner.canonical_root, &cleanup_root)?;
        create_dirs(&cleanup_root).map_err(fs_error)?;
        let captured = self.with_writer_lock(|| {
            let generation = self.read_publication_generation()?.generation;
            let now_micros = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|error| {
                    PersistenceError::Internal(format!("system clock before epoch: {error}"))
                })?
                .as_micros();
            Ok((generation, now_micros))
        });
        let (generation, now_micros) = match captured {
            Ok(value) => value,
            Err(error) => {
                let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
                return Err(error);
            }
        };
        let build = match build_orphan_snapshot(self, &cleanup_root, generation, now_micros) {
            Ok(build) => build,
            Err(error) => {
                let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
                return Err(error);
            }
        };
        let stable =
            self.with_writer_lock(|| self.validate_publication_generation_unchanged(generation));
        if let Err(error) = stable {
            let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
            return Err(error);
        }
        let reader =
            match open_orphan_snapshot(&build.snapshot_path, self.inner.config.max_query_rows) {
                Ok(reader) => reader,
                Err(error) => {
                    let _ = remove_maintenance_attempt_nofollow(&cleanup_root);
                    return Err(error);
                }
            };
        Ok(WarehouseOrphanAuditSession {
            snapshot_fingerprint: build.snapshot_fingerprint,
            publication_generation: generation,
            head_set_fingerprint: build.head_set_fingerprint,
            scanned_candidate_count: build.scanned_candidate_count,
            referenced_ordinary_artifact_count: build.referenced_ordinary_artifact_count,
            referenced_query_index_node_count: build.referenced_query_index_node_count,
            total_orphan_ordinary_artifact_count: build.total_orphan_ordinary_artifact_count,
            total_orphan_query_index_node_count: build.total_orphan_query_index_node_count,
            total_orphan_batch_count: build.total_orphan_batch_count,
            reader: Some(reader),
            current_entries: Vec::new(),
            current_index: 0,
            cleanup_root,
            max_query_rows: self.inner.config.max_query_rows,
            done: false,
            maintenance_lock: Some(maintenance_lock),
        })
    }

    fn root_join(&self, relative: &str) -> PathBuf {
        relative
            .split('/')
            .fold(self.inner.canonical_root.clone(), |path, member| {
                path.join(member)
            })
    }

    fn cleanup_abandoned_maintenance(&self) -> Result<(), PersistenceError> {
        let root = self.root_join("staging/maintenance");
        cleanup_maintenance_attempts_nofollow(&root, None)
    }

    fn artifact_path(&self, id: &WarehouseArtifactId, kind: &str) -> PathBuf {
        let directory = if is_query_index_artifact(kind) {
            "objects/index"
        } else {
            "objects/artifacts"
        };
        content_path(&self.root_join(directory), id.as_str())
    }

    fn batch_path(&self, id: &WarehouseBatchId) -> PathBuf {
        content_path(&self.root_join("batches"), id.as_str())
    }

    fn manifest_path(&self, id: &WarehouseBatchId) -> PathBuf {
        content_path(&self.root_join("manifests"), id.as_str())
    }

    fn head_path(&self) -> Result<PathBuf, PersistenceError> {
        let key = NamespaceHeadKey::derive(&self.inner.config.research_namespace)?;
        Ok(self.root_join(&format!("heads/{}.head", key.as_str())))
    }

    fn publication_generation_path(&self) -> PathBuf {
        self.root_join("heads/publication-generation.meta")
    }

    #[cfg(target_os = "linux")]
    fn initialize_publication_generation(&self) -> Result<(), PersistenceError> {
        if self
            .read_heads_file_nofollow("publication-generation.meta")?
            .is_some()
        {
            return self.read_publication_generation().map(|_| ());
        }
        let heads_fd = self.open_heads_directory()?;
        let mut heads = rustix::fs::Dir::read_from(&heads_fd).map_err(rustix_error)?;
        let mut has_namespace_head = false;
        for entry in &mut heads {
            let entry = entry.map_err(rustix_error)?;
            let name = entry
                .file_name()
                .to_str()
                .map_err(|_| integrity("heads entry name is not UTF-8"))?;
            has_namespace_head |= name.ends_with(".head");
        }
        let has_official_content = ["objects/artifacts", "objects/index", "batches", "manifests"]
            .iter()
            .try_fold(false, |found, relative| {
                Ok::<_, PersistenceError>(
                    found || content_domain_nonempty(&self.root_join(relative))?,
                )
            })?;
        if has_namespace_head || has_official_content {
            return Err(integrity(
                "nonempty warehouse is missing publication generation",
            ));
        }
        let generation = WarehousePublicationGeneration::new(0)?;
        let bytes = serde_json::to_vec(&generation)
            .map_err(|error| integrity(format!("generation encode failed: {error}")))?;
        match rustix::fs::openat(
            &heads_fd,
            "publication-generation.meta",
            rustix::fs::OFlags::WRONLY
                | rustix::fs::OFlags::CREATE
                | rustix::fs::OFlags::EXCL
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        ) {
            Ok(file_fd) => {
                let mut file = File::from(file_fd);
                file.write_all(&bytes).map_err(fs_error)?;
                file.sync_all().map_err(fs_error)?;
                drop(file);
                rustix::fs::fsync(&heads_fd).map_err(rustix_error)
            }
            Err(error) if error == rustix::io::Errno::EXIST => {
                self.read_publication_generation().map(|_| ())
            }
            Err(error) => Err(rustix_error(error)),
        }
    }

    fn read_publication_generation(
        &self,
    ) -> Result<WarehousePublicationGeneration, PersistenceError> {
        let bytes = self
            .read_heads_file_nofollow("publication-generation.meta")?
            .ok_or(PersistenceError::NotFound)?;
        let generation: WarehousePublicationGeneration = serde_json::from_slice(&bytes)
            .map_err(|error| integrity(format!("generation decode failed: {error}")))?;
        generation.validate()?;
        if serde_json::to_vec(&generation)
            .map_err(|error| integrity(format!("generation encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("publication generation is not canonical"));
        }
        Ok(generation)
    }

    fn advance_publication_generation(&self) -> Result<u64, PersistenceError> {
        let current = self.read_publication_generation()?;
        let next = current.generation.checked_add(1).ok_or_else(|| {
            PersistenceError::LimitExceeded("publication generation overflow".into())
        })?;
        let generation = WarehousePublicationGeneration::new(next)?;
        let bytes = serde_json::to_vec(&generation)
            .map_err(|error| integrity(format!("generation encode failed: {error}")))?;
        self.write_fixed_head_file(
            &self.publication_generation_path(),
            ".publication-generation.tmp",
            &bytes,
        )?;
        Ok(next)
    }

    fn validate_publication_generation_unchanged(
        &self,
        expected: u64,
    ) -> Result<(), PersistenceError> {
        if self.read_publication_generation()?.generation != expected {
            return Err(PersistenceError::Conflict(
                "publication generation changed during orphan audit".to_string(),
            ));
        }
        Ok(())
    }

    fn read_head(&self) -> Result<Option<NamespaceHeadRecord>, PersistenceError> {
        let name = self
            .head_path()?
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| integrity("namespace head name is not UTF-8"))?
            .to_string();
        let Some(bytes) = self.read_heads_file_nofollow(&name)? else {
            return Ok(None);
        };
        let head: NamespaceHeadRecord = serde_json::from_slice(&bytes)
            .map_err(|error| integrity(format!("namespace head decode failed: {error}")))?;
        head.validate()?;
        if head.namespace != self.inner.config.research_namespace {
            return Err(integrity("namespace head belongs to another namespace"));
        }
        let canonical = serde_json::to_vec(&head)
            .map_err(|error| integrity(format!("namespace head encode failed: {error}")))?;
        if canonical != bytes {
            return Err(integrity("namespace head encoding is noncanonical"));
        }
        Ok(Some(head))
    }

    fn write_head(&self, head: &NamespaceHeadRecord) -> Result<(), PersistenceError> {
        head.validate()?;
        let bytes = serde_json::to_vec(head)
            .map_err(|error| integrity(format!("namespace head encode failed: {error}")))?;
        self.write_fixed_head_file(&self.head_path()?, ".namespace-head.tmp", &bytes)
    }

    #[cfg(target_os = "linux")]
    fn write_fixed_head_file(
        &self,
        target: &Path,
        temporary_name: &str,
        bytes: &[u8],
    ) -> Result<(), PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        reconcile_reserved_temp_at(&heads_fd, temporary_name)?;
        let target_name = target
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| integrity("head target name is not UTF-8"))?;
        if target
            .parent()
            .is_none_or(|parent| parent != self.root_join("heads"))
        {
            return Err(integrity("head target escapes the owner directory"));
        }
        let file_fd = rustix::fs::openat(
            &heads_fd,
            temporary_name,
            rustix::fs::OFlags::WRONLY
                | rustix::fs::OFlags::CREATE
                | rustix::fs::OFlags::EXCL
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        )
        .map_err(rustix_error)?;
        let mut file = File::from(file_fd);
        file.write_all(bytes).map_err(fs_error)?;
        file.sync_all().map_err(fs_error)?;
        drop(file);
        rustix::fs::renameat(&heads_fd, temporary_name, &heads_fd, target_name)
            .map_err(rustix_error)?;
        rustix::fs::fsync(&heads_fd).map_err(rustix_error)
    }

    #[cfg(target_os = "linux")]
    fn reconcile_head_temps(&self) -> Result<(), PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        for name in [".publication-generation.tmp", ".namespace-head.tmp"] {
            reconcile_reserved_temp_at(&heads_fd, name)?;
        }
        rustix::fs::fsync(&heads_fd).map_err(rustix_error)
    }

    #[cfg(target_os = "linux")]
    fn with_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        let mutex = {
            let map = LOCAL_WRITER_MUTEXES.get_or_init(|| StdMutex::new(HashMap::new()));
            let mut map = map
                .lock()
                .map_err(|_| PersistenceError::Internal("writer mutex map poisoned".into()))?;
            map.entry(self.inner.canonical_root.clone())
                .or_insert_with(|| Arc::new(parking_lot::Mutex::new(())))
                .clone()
        };
        let _process_guard = mutex.try_lock().ok_or(PersistenceError::WriterBusy)?;
        let authority_state = self
            .inner
            .coordinator_authority_state
            .load(Ordering::Acquire);
        if authority_state == 1 {
            return Err(PersistenceError::AuthorityBusy);
        }
        let _authority_gate = if authority_state == 2 {
            None
        } else {
            let path = self.root_join("locks/distributed-authority.lock");
            let file = OpenOptions::new()
                .create(false)
                .read(true)
                .write(true)
                .open(path)
                .map_err(fs_error)?;
            rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockShared).map_err(
                |error| {
                    if error == rustix::io::Errno::WOULDBLOCK {
                        PersistenceError::AuthorityBusy
                    } else {
                        rustix_error(error)
                    }
                },
            )?;
            Some(file)
        };
        let lock_path = self.root_join("locks/writer.lock");
        let lock_file = OpenOptions::new()
            .create(true)
            // Preserve the stable lock inode and any filesystem metadata while
            // acquiring a nonblocking advisory lock.
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path)
            .map_err(fs_error)?;
        lock_file.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
            std::fs::TryLockError::Error(error) => fs_error(error),
        })?;
        // The sole nonduplicated descriptor owns the flock. It is released
        // only by this scope dropping the descriptor after the operation's
        // final fsync; no explicit unlock weakens that ordering.
        self.validate_heads_directory_shape()?;
        self.reconcile_head_temps()?;
        operation()
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    fn with_writer_lock<T>(
        &self,
        operation: impl FnOnce() -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        drop(operation);
        Err(unsupported_factor_warehouse_filesystem())
    }

    #[cfg(target_os = "linux")]
    fn validate_heads_directory_shape(&self) -> Result<(), PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        let mut directory = rustix::fs::Dir::read_from(&heads_fd).map_err(rustix_error)?;
        for entry in &mut directory {
            let entry = entry.map_err(rustix_error)?;
            let name = entry
                .file_name()
                .to_str()
                .map_err(|_| integrity("heads entry name is not UTF-8"))?;
            if name == "." || name == ".." {
                continue;
            }
            let stat = rustix::fs::statat(&heads_fd, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
                .map_err(rustix_error)?;
            let file_type = rustix::fs::FileType::from_raw_mode(stat.st_mode);
            if matches!(name, ".publication-generation.tmp" | ".namespace-head.tmp") {
                if file_type == rustix::fs::FileType::Symlink {
                    continue;
                }
                if file_type != rustix::fs::FileType::RegularFile || stat.st_nlink != 1 {
                    return Err(integrity("reserved head temp has a foreign shape"));
                }
                continue;
            }
            let official = name == "publication-generation.meta"
                || name
                    .strip_suffix(".head")
                    .is_some_and(|key| validate_sha256_hex(key, "namespace head key").is_ok());
            if !official || file_type != rustix::fs::FileType::RegularFile || stat.st_nlink != 1 {
                return Err(integrity("heads directory contains a foreign entry"));
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn open_heads_directory(&self) -> Result<std::os::fd::OwnedFd, PersistenceError> {
        open_directory_nofollow(&self.root_join("heads"))
    }

    #[cfg(target_os = "linux")]
    fn read_heads_file_nofollow(&self, name: &str) -> Result<Option<Vec<u8>>, PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        let file_fd = match rustix::fs::openat(
            &heads_fd,
            name,
            rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        ) {
            Ok(file) => file,
            Err(error) if error == rustix::io::Errno::NOENT => return Ok(None),
            Err(error) => return Err(rustix_error(error)),
        };
        let stat = rustix::fs::fstat(&file_fd).map_err(rustix_error)?;
        if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
            || stat.st_nlink != 1
            || stat.st_size < 0
            || u64::try_from(stat.st_size).ok().is_none_or(|size| {
                size > u64::try_from(self.inner.config.max_batch_metadata_bytes).unwrap_or(u64::MAX)
            })
        {
            return Err(integrity("head file has an invalid owner shape"));
        }
        let capacity = usize::try_from(stat.st_size)
            .map_err(|_| PersistenceError::LimitExceeded("head file size overflow".into()))?;
        let mut bytes = Vec::with_capacity(capacity);
        File::from(file_fd)
            .read_to_end(&mut bytes)
            .map_err(fs_error)?;
        Ok(Some(bytes))
    }

    #[cfg(target_os = "linux")]
    fn head_entry_exists_nofollow(&self, name: &str) -> Result<bool, PersistenceError> {
        let heads_fd = self.open_heads_directory()?;
        match rustix::fs::statat(&heads_fd, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => Ok(true),
            Err(error) if error == rustix::io::Errno::NOENT => Ok(false),
            Err(error) => Err(rustix_error(error)),
        }
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    fn write_fixed_head_file(&self, _: &Path, _: &str, _: &[u8]) -> Result<(), PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    #[cfg(not(any(target_os = "linux", windows)))]
    fn read_heads_file_nofollow(&self, _: &str) -> Result<Option<Vec<u8>>, PersistenceError> {
        Err(unsupported_factor_warehouse_filesystem())
    }

    fn validate_prepared_artifact(
        &self,
        prepared: &PreparedArtifact,
    ) -> Result<(), PersistenceError> {
        refuse_ungranted_execution_artifact(&prepared.manifest.artifact_kind)?;
        if prepared.canonical_root != self.inner.canonical_root
            || prepared.namespace != self.inner.config.research_namespace
            || prepared.attempt.is_empty()
        {
            return Err(integrity("prepared artifact belongs to another store"));
        }
        prepared.manifest.validate()?;
        validate_prepared_object(&prepared.object)?;
        let actual_path = if prepared.object.staged_path.exists() {
            &prepared.object.staged_path
        } else {
            &prepared.object.final_path
        };
        let stored_writer = if is_query_index_artifact(&prepared.manifest.artifact_kind) {
            read_query_index_storage(
                actual_path,
                &prepared.manifest,
                Some(&prepared.first_writer),
                self.inner.config.max_artifact_bytes,
            )?
            .1
        } else {
            validate_artifact_storage(
                actual_path,
                &prepared.manifest,
                Some(&prepared.first_writer),
            )?
        };
        if stored_writer != prepared.first_writer {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let expected = prepared_artifact_fingerprint(
            &prepared.canonical_root,
            &prepared.namespace,
            &prepared.attempt,
            &prepared.manifest,
            &prepared.first_writer,
            &prepared.object,
        )?;
        if expected != prepared.preparation_fingerprint {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    fn validate_prepared_batch(
        &self,
        prepared: &PreparedWarehouseBatch,
    ) -> Result<(), PersistenceError> {
        if prepared.canonical_root != self.inner.canonical_root
            || prepared.namespace != self.inner.config.research_namespace
            || prepared.attempt.is_empty()
        {
            return Err(integrity("prepared batch belongs to another store"));
        }
        prepared.batch.validate()?;
        prepared.commit.validate_for(&prepared.batch)?;
        prepared.successor.validate()?;
        if prepared.commit.query_roots != prepared.successor.query_roots
            || prepared.commit.batch_id.as_str()
                != prepared
                    .successor
                    .batch_id
                    .as_ref()
                    .map(WarehouseBatchId::as_str)
                    .unwrap_or("")
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        for object in &prepared.artifacts {
            validate_prepared_object(object)?;
        }
        validate_prepared_object(&prepared.batch_object)?;
        validate_prepared_object(&prepared.manifest_object)?;
        let expected = prepared_batch_fingerprint(
            &prepared.canonical_root,
            &prepared.namespace,
            &prepared.attempt,
            &prepared.batch,
            &prepared.successor,
            &prepared.artifacts,
            &prepared.batch_object,
            &prepared.manifest_object,
        )?;
        if expected != prepared.preparation_fingerprint {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    fn sync_object_directories(&self, objects: &[&PreparedObject]) -> Result<(), PersistenceError> {
        let mut directories = Vec::<PathBuf>::new();
        for object in objects {
            let parent = object
                .final_path
                .parent()
                .ok_or_else(|| integrity("final object has no parent"))?
                .to_path_buf();
            if !directories.contains(&parent) {
                directories.push(parent);
            }
        }
        for directory in directories {
            sync_dir(&directory)?;
        }
        Ok(())
    }

    fn load_batch(&self, id: &WarehouseBatchId) -> Result<WarehouseBatch, PersistenceError> {
        let path = self.batch_path(id);
        // The bounded native decoder must inspect physical size/footer rows
        // before constructing the full-batch Parquet validator reader.
        let batch = read_batch_parquet(
            &path,
            id,
            self.inner.config.max_batch_metadata_rows,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        validate_explicit_parquet(&path)?;
        batch.validate()?;
        if batch.id != *id {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let commit = read_batch_commit_parquet(
            &self.manifest_path(id),
            id,
            self.inner.config.max_batch_metadata_bytes,
        )?;
        commit.validate_for(&batch)?;
        Ok(batch)
    }

    fn validate_committed_batch(&self, id: &WarehouseBatchId) -> Result<(), PersistenceError> {
        self.load_batch(id).map(|_| ())
    }

    fn validate_head_chain(&self, head: &NamespaceHeadRecord) -> Result<(), PersistenceError> {
        head.validate()?;
        if let Some(batch_id) = &head.batch_id {
            let batch = self.load_batch(batch_id)?;
            self.validate_batch_head_owner(&batch, head)?;
            let commit = read_batch_commit_parquet(
                &self.manifest_path(batch_id),
                batch_id,
                self.inner.config.max_batch_metadata_bytes,
            )?;
            commit.validate_for(&batch)?;
            if commit.query_roots != head.query_roots {
                return Err(PersistenceError::FingerprintMismatch);
            }
        }
        for root in [
            (
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
            ),
            (
                &head.query_roots.decision_history,
                FamilyQueryIndexKind::DecisionHistory,
            ),
            (
                &head.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
            ),
            (
                &head.query_roots.publication_order,
                FamilyQueryIndexKind::PublicationOrder,
            ),
            (
                &head.query_roots.entity_lookup,
                FamilyQueryIndexKind::EntityLookup,
            ),
            (
                &head.query_roots.dependency_reverse,
                FamilyQueryIndexKind::DependencyReverse,
            ),
            (
                &head.query_roots.reachable_artifacts,
                FamilyQueryIndexKind::ReachableArtifacts,
            ),
        ] {
            validate_committed_query_tree(self, root.0, root.1)?;
        }
        let mut expected = head.batch_id.clone();
        let mut remaining = head.sequence;
        while let Some(id) = expected {
            if remaining == 0 {
                return Err(integrity("head sequence is shorter than batch chain"));
            }
            let batch = self.load_batch(&id)?;
            self.validate_batch_head_owner(&batch, head)?;
            expected = batch.expected_prior_namespace_head;
            remaining -= 1;
        }
        if remaining != 0 {
            return Err(integrity("head sequence is longer than batch chain"));
        }
        Ok(())
    }

    fn validate_batch_head_owner(
        &self,
        batch: &WarehouseBatch,
        head: &NamespaceHeadRecord,
    ) -> Result<(), PersistenceError> {
        if batch.family_id != head.family_id
            || batch
                .rows
                .first()
                .is_none_or(|row| row.namespace != head.namespace)
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }

    fn artifact_reachable(
        &self,
        head: &NamespaceHeadRecord,
        wanted: &WarehouseArtifactId,
    ) -> Result<bool, PersistenceError> {
        self.reachable_artifact_manifest(head, wanted)
            .map(|manifest| manifest.is_some())
    }

    fn reachable_artifact_manifest(
        &self,
        head: &NamespaceHeadRecord,
        wanted: &WarehouseArtifactId,
    ) -> Result<Option<WarehouseArtifactManifest>, PersistenceError> {
        let Some(value) = lookup_query_index_entry(
            self,
            &head.query_roots.reachable_artifacts,
            FamilyQueryIndexKind::ReachableArtifacts,
            wanted.as_str().as_bytes(),
        )?
        else {
            return Ok(None);
        };
        let manifest: WarehouseArtifactManifest = serde_json::from_slice(&value)
            .map_err(|error| integrity(format!("reachable manifest decode failed: {error}")))?;
        manifest.validate()?;
        if manifest.id != *wanted {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(Some(manifest))
    }
}

fn initial_query_seek_key(query: &WarehouseQuery) -> Option<Vec<u8>> {
    if let Some(subject_id) = query.subject_id.as_deref() {
        let mut prefix = subject_id.as_bytes().to_vec();
        if let Some(entity_kind) = query.entity_kind {
            prefix.extend_from_slice(&entity_kind.tag().to_be_bytes());
        }
        // Dependency-reverse keys append either the entity-kind tag or the
        // entity id. A zero byte after the selected prefix is strictly before
        // every canonical continuation while still seeking past unrelated
        // subjects.
        prefix.push(0);
        return Some(prefix);
    }
    match (query.entity_kind, query.entity_id.as_deref()) {
        (Some(entity_kind), Some(entity_id)) => {
            let mut prefix = entity_kind.tag().to_be_bytes().to_vec();
            prefix.extend_from_slice(entity_id.as_bytes());
            // Entity keys continue with a lowercase-hex publication id.
            prefix.push(0);
            Some(prefix)
        }
        _ => None,
    }
}

struct OrphanSnapshotBuild {
    snapshot_path: PathBuf,
    snapshot_fingerprint: String,
    head_set_fingerprint: String,
    scanned_candidate_count: u64,
    referenced_ordinary_artifact_count: u64,
    referenced_query_index_node_count: u64,
    total_orphan_ordinary_artifact_count: u64,
    total_orphan_query_index_node_count: u64,
    total_orphan_batch_count: u64,
}

fn build_orphan_snapshot(
    store: &FactorWarehouseStore,
    directory: &Path,
    generation: u64,
    now_micros: u128,
) -> Result<OrphanSnapshotBuild, PersistenceError> {
    let capacity = store.inner.config.max_query_rows;
    let mut heads = ExternalLineSorter::new(directory, "heads", capacity);
    collect_namespace_heads(store, &mut heads)?;
    let heads_path = heads.finish()?;

    let mut ordinary_reachable = ExternalLineSorter::new(directory, "reachable-ordinary", capacity);
    let mut query_reachable = ExternalLineSorter::new(directory, "reachable-query", capacity);
    let mut batch_reachable = ExternalLineSorter::new(directory, "reachable-batch", capacity);
    let mut head_hasher = Canonical::domain(b"alfars.warehouse-orphan-head-set\0");
    let mut head_reader = BufReader::new(open_file(&heads_path).map_err(fs_error)?);
    while let Some(line) = read_sort_line(&mut head_reader)? {
        head_hasher.string(&line)?;
        let (_, json) = line
            .split_once('\t')
            .ok_or_else(|| integrity("maintenance head line is malformed"))?;
        let head: NamespaceHeadRecord = serde_json::from_str(json)
            .map_err(|error| integrity(format!("maintenance head decode failed: {error}")))?;
        for (root, kind) in [
            (
                &head.query_roots.current_releases,
                FamilyQueryIndexKind::CurrentReleases,
            ),
            (
                &head.query_roots.decision_history,
                FamilyQueryIndexKind::DecisionHistory,
            ),
            (
                &head.query_roots.candidate_aliases,
                FamilyQueryIndexKind::CandidateAliases,
            ),
            (
                &head.query_roots.publication_order,
                FamilyQueryIndexKind::PublicationOrder,
            ),
            (
                &head.query_roots.entity_lookup,
                FamilyQueryIndexKind::EntityLookup,
            ),
            (
                &head.query_roots.dependency_reverse,
                FamilyQueryIndexKind::DependencyReverse,
            ),
            (
                &head.query_roots.reachable_artifacts,
                FamilyQueryIndexKind::ReachableArtifacts,
            ),
        ] {
            collect_reachable_query_tree(
                store,
                root,
                kind,
                &mut query_reachable,
                &mut ordinary_reachable,
            )?;
        }
        let mut next = head.batch_id.clone();
        while let Some(batch_id) = next {
            batch_reachable.push(batch_id.as_str().to_string())?;
            next = store.load_batch(&batch_id)?.expected_prior_namespace_head;
        }
    }
    checkpoint::collect_reachable_checkpoints(store, &mut ordinary_reachable, &mut head_hasher)?;
    let head_set_fingerprint = hex_digest(head_hasher.finish());
    let ordinary_reachable_path = ordinary_reachable.finish()?;
    let query_reachable_path = query_reachable.finish()?;
    let batch_reachable_path = batch_reachable.finish()?;

    let cutoff_micros =
        now_micros.saturating_sub(u128::from(store.inner.config.orphan_grace_micros));
    let mut ordinary_physical = ExternalLineSorter::new(directory, "physical-ordinary", capacity);
    let mut query_physical = ExternalLineSorter::new(directory, "physical-query", capacity);
    let mut batch_physical = ExternalLineSorter::new(directory, "physical-batch", capacity);
    collect_physical_object_domain(
        &store.root_join("objects/artifacts"),
        false,
        now_micros,
        cutoff_micros,
        &mut ordinary_physical,
    )?;
    collect_physical_object_domain(
        &store.root_join("objects/index"),
        true,
        now_micros,
        cutoff_micros,
        &mut query_physical,
    )?;
    collect_physical_batch_domain(
        &store.root_join("batches"),
        'b',
        now_micros,
        cutoff_micros,
        &mut batch_physical,
    )?;
    collect_physical_batch_domain(
        &store.root_join("manifests"),
        'm',
        now_micros,
        cutoff_micros,
        &mut batch_physical,
    )?;
    let ordinary_physical_path = ordinary_physical.finish()?;
    let query_physical_path = query_physical.finish()?;
    let batch_physical_path = batch_physical.finish()?;

    let snapshot_path = directory.join("snapshot.parquet");
    let mut writer = OrphanSnapshotWriter::new(&snapshot_path, capacity)?;
    let ordinary = merge_object_reachability(
        &ordinary_physical_path,
        &ordinary_reachable_path,
        WarehouseOrphanObjectKind::OrdinaryArtifact,
        &mut writer,
    )?;
    let query = merge_object_reachability(
        &query_physical_path,
        &query_reachable_path,
        WarehouseOrphanObjectKind::QueryIndexNode,
        &mut writer,
    )?;
    let batches =
        merge_batch_reachability(&batch_physical_path, &batch_reachable_path, &mut writer)?;
    writer.finish()?;

    let mut snapshot = Canonical::domain(b"alfars.warehouse-orphan-snapshot\0");
    snapshot.u16(WAREHOUSE_FORMAT_VERSION);
    snapshot.u64(generation);
    snapshot.string(&head_set_fingerprint)?;
    snapshot.string(&sha256_file(&ordinary_physical_path)?)?;
    snapshot.string(&sha256_file(&query_physical_path)?)?;
    snapshot.string(&sha256_file(&batch_physical_path)?)?;
    snapshot.string(&sha256_file(&snapshot_path)?)?;
    let snapshot_fingerprint = hex_digest(snapshot.finish());
    sync_dir(directory)?;
    Ok(OrphanSnapshotBuild {
        snapshot_path,
        snapshot_fingerprint,
        head_set_fingerprint,
        scanned_candidate_count: ordinary.scanned + query.scanned + batches.scanned,
        referenced_ordinary_artifact_count: ordinary.referenced,
        referenced_query_index_node_count: query.referenced,
        total_orphan_ordinary_artifact_count: ordinary.orphans,
        total_orphan_query_index_node_count: query.orphans,
        total_orphan_batch_count: batches.orphans,
    })
}

fn collect_namespace_heads(
    store: &FactorWarehouseStore,
    sorter: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    #[cfg(windows)]
    let heads_guard = alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(
        &store.root_join("heads"),
    )
    .map_err(|e| fs_error(io::Error::other(e)))?;
    for entry in fs::read_dir(store.root_join("heads")).map_err(fs_error)? {
        let entry = entry.map_err(fs_error)?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| integrity("head filename is not UTF-8"))?;
        if matches!(
            name.as_str(),
            "publication-generation.meta" | ".publication-generation.tmp" | ".namespace-head.tmp"
        ) {
            continue;
        }
        let Some(key) = name.strip_suffix(".head") else {
            return Err(integrity("unknown entry in warehouse heads directory"));
        };
        let metadata = fs::symlink_metadata(entry.path()).map_err(fs_error)?;
        if !metadata.is_file() || metadata.file_type().is_symlink() {
            return Err(integrity("namespace head is not a no-follow regular file"));
        }
        let bytes = store
            .read_heads_file_nofollow(&name)?
            .ok_or(PersistenceError::NotFound)?;
        let head: NamespaceHeadRecord = serde_json::from_slice(&bytes)
            .map_err(|error| integrity(format!("namespace head decode failed: {error}")))?;
        head.validate()?;
        if head.key.as_str() != key
            || serde_json::to_vec(&head)
                .map_err(|error| integrity(format!("namespace head encode failed: {error}")))?
                != bytes
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        store.validate_head_chain(&head)?;
        let json = String::from_utf8(bytes)
            .map_err(|_| integrity("namespace head bytes are not UTF-8"))?;
        sorter.push(format!("{key}\t{json}"))?;
    }
    #[cfg(windows)]
    heads_guard
        .revalidate()
        .map_err(|e| fs_error(io::Error::other(e)))?;
    Ok(())
}

fn collect_reachable_query_tree(
    store: &FactorWarehouseStore,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    query_nodes: &mut ExternalLineSorter,
    ordinary_artifacts: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    query_nodes.push(id.as_str().to_string())?;
    let node = read_committed_query_node(store, id, kind)?;
    if node.level == 0 && kind == FamilyQueryIndexKind::ReachableArtifacts {
        for (key, value) in node.ordered_keys.iter().zip(&node.ordered_values) {
            let manifest: WarehouseArtifactManifest =
                serde_json::from_slice(value).map_err(|error| {
                    integrity(format!(
                        "reachable artifact manifest decode failed: {error}"
                    ))
                })?;
            manifest.validate()?;
            if key.as_slice() != manifest.id.as_str().as_bytes() {
                return Err(PersistenceError::FingerprintMismatch);
            }
            ordinary_artifacts.push(manifest.id.as_str().to_string())?;
        }
    }
    for child in &node.ordered_children {
        collect_reachable_query_tree(store, child, kind, query_nodes, ordinary_artifacts)?;
    }
    Ok(())
}

fn collect_physical_object_domain(
    root: &Path,
    query_node: bool,
    now_micros: u128,
    cutoff_micros: u128,
    sorter: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    collect_content_files(root, |id, modified| {
        WarehouseArtifactId::parse(id.to_string())?;
        let eligible = modified.is_some_and(|value| value <= now_micros && value <= cutoff_micros);
        sorter.push(format!("{id}\t{}", u8::from(eligible)))
    })?;
    let _ = query_node;
    Ok(())
}

fn collect_physical_batch_domain(
    root: &Path,
    half: char,
    now_micros: u128,
    cutoff_micros: u128,
    sorter: &mut ExternalLineSorter,
) -> Result<(), PersistenceError> {
    collect_content_files(root, |id, modified| {
        WarehouseBatchId::parse(id.to_string())?;
        let eligible = modified.is_some_and(|value| value <= now_micros && value <= cutoff_micros);
        sorter.push(format!("{id}\t{half}\t{}", u8::from(eligible)))
    })
}

fn collect_content_files(
    root: &Path,
    mut observe: impl FnMut(&str, Option<u128>) -> Result<(), PersistenceError>,
) -> Result<(), PersistenceError> {
    #[cfg(windows)]
    let root_guard = alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(root)
        .map_err(|e| fs_error(io::Error::other(e)))?;
    for prefix in fs::read_dir(root).map_err(fs_error)? {
        let prefix = prefix.map_err(fs_error)?;
        #[cfg(windows)]
        let prefix_guard =
            alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(&prefix.path())
                .map_err(|e| fs_error(io::Error::other(e)))?;
        let metadata = fs::symlink_metadata(prefix.path()).map_err(fs_error)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(integrity("content prefix is not a no-follow directory"));
        }
        for file in fs::read_dir(prefix.path()).map_err(fs_error)? {
            let file = file.map_err(fs_error)?;
            let metadata = open_file(file.path())
                .map_err(fs_error)?
                .metadata()
                .map_err(fs_error)?;
            if !metadata.is_file() || metadata.file_type().is_symlink() {
                return Err(integrity("content object is not a no-follow regular file"));
            }
            let name = file
                .file_name()
                .into_string()
                .map_err(|_| integrity("content filename is not UTF-8"))?;
            let id = name
                .strip_suffix(".parquet")
                .ok_or_else(|| integrity("content object has an unknown suffix"))?;
            let modified = metadata
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_micros());
            observe(id, modified)?;
        }
        #[cfg(windows)]
        prefix_guard
            .revalidate()
            .map_err(|e| fs_error(io::Error::other(e)))?;
    }
    #[cfg(windows)]
    root_guard
        .revalidate()
        .map_err(|e| fs_error(io::Error::other(e)))?;
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn content_domain_nonempty(root: &Path) -> Result<bool, PersistenceError> {
    #[cfg(windows)]
    let root_guard = alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(root)
        .map_err(|e| fs_error(io::Error::other(e)))?;
    for prefix in fs::read_dir(root).map_err(fs_error)? {
        let prefix = prefix.map_err(fs_error)?;
        #[cfg(windows)]
        let prefix_guard =
            alfars_core::fs_util::windows_worker_fs::WindowsStableDirectory::open(&prefix.path())
                .map_err(|e| fs_error(io::Error::other(e)))?;
        let metadata = fs::symlink_metadata(prefix.path()).map_err(fs_error)?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(integrity("content prefix is not a no-follow directory"));
        }
        if fs::read_dir(prefix.path())
            .map_err(fs_error)?
            .next()
            .is_some()
        {
            return Ok(true);
        }
        #[cfg(windows)]
        prefix_guard
            .revalidate()
            .map_err(|e| fs_error(io::Error::other(e)))?;
    }
    #[cfg(windows)]
    root_guard
        .revalidate()
        .map_err(|e| fs_error(io::Error::other(e)))?;
    Ok(false)
}

fn orphan_snapshot_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("entry_kind", DataType::Utf8, false),
            Field::new("payload", DataType::Binary, false),
        ],
        schema_metadata(ORPHAN_SNAPSHOT_PARQUET_SCHEMA),
    ))
}

struct OrphanSnapshotWriter {
    writer: Option<ArrowWriter<WarehouseFile>>,
    entries: Vec<WarehouseOrphanSnapshotEntry>,
    capacity: usize,
}

impl OrphanSnapshotWriter {
    fn new(path: &Path, capacity: usize) -> Result<Self, PersistenceError> {
        let file = create_file(path).map_err(fs_error)?;
        let writer = ArrowWriter::try_new(
            file,
            orphan_snapshot_schema(),
            Some(parquet_writer_properties(ORPHAN_SNAPSHOT_PARQUET_SCHEMA)),
        )
        .map_err(|error| integrity(format!("orphan snapshot writer failed: {error}")))?;
        Ok(Self {
            writer: Some(writer),
            entries: Vec::with_capacity(capacity.max(1)),
            capacity: capacity.max(1),
        })
    }

    fn push(&mut self, entry: WarehouseOrphanSnapshotEntry) -> Result<(), PersistenceError> {
        self.entries.push(entry);
        if self.entries.len() == self.capacity {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), PersistenceError> {
        if self.entries.is_empty() {
            return Ok(());
        }
        let mut kinds = Vec::with_capacity(self.entries.len());
        let mut payloads = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            match entry {
                WarehouseOrphanSnapshotEntry::Object(value) => {
                    kinds.push("object");
                    payloads.push(serde_json::to_vec(value).map_err(|error| {
                        integrity(format!("orphan object encode failed: {error}"))
                    })?);
                }
                WarehouseOrphanSnapshotEntry::Batch(value) => {
                    kinds.push("batch");
                    payloads.push(serde_json::to_vec(value).map_err(|error| {
                        integrity(format!("orphan batch encode failed: {error}"))
                    })?);
                }
            }
        }
        let batch = RecordBatch::try_new(
            orphan_snapshot_schema(),
            vec![
                Arc::new(UInt16Array::from(vec![
                    WAREHOUSE_FORMAT_VERSION;
                    self.entries.len()
                ])),
                Arc::new(StringArray::from(kinds)),
                Arc::new(BinaryArray::from_iter_values(
                    payloads.iter().map(Vec::as_slice),
                )),
            ],
        )
        .map_err(|error| integrity(format!("orphan snapshot batch failed: {error}")))?;
        self.writer
            .as_mut()
            .ok_or_else(|| integrity("orphan snapshot writer is closed"))?
            .write(&batch)
            .map_err(|error| integrity(format!("orphan snapshot write failed: {error}")))?;
        self.entries.clear();
        Ok(())
    }

    fn finish(mut self) -> Result<(), PersistenceError> {
        self.flush()?;
        let mut writer = self
            .writer
            .take()
            .ok_or_else(|| integrity("orphan snapshot writer is closed"))?;
        writer
            .finish()
            .map_err(|error| integrity(format!("orphan snapshot close failed: {error}")))?;
        writer.inner().sync_all().map_err(fs_error)
    }
}

#[derive(Default)]
struct ReachabilityCounts {
    scanned: u64,
    referenced: u64,
    orphans: u64,
}

fn merge_object_reachability(
    physical_path: &Path,
    reachable_path: &Path,
    kind: WarehouseOrphanObjectKind,
    writer: &mut OrphanSnapshotWriter,
) -> Result<ReachabilityCounts, PersistenceError> {
    let mut physical = BufReader::new(open_file(physical_path).map_err(fs_error)?);
    let mut reachable = BufReader::new(open_file(reachable_path).map_err(fs_error)?);
    let mut next_reachable = read_sort_line(&mut reachable)?;
    let mut counts = ReachabilityCounts::default();
    while let Some(line) = read_sort_line(&mut physical)? {
        let (id, eligible) = parse_object_physical_line(&line)?;
        counts.scanned += 1;
        if next_reachable.as_deref().is_some_and(|value| value < id) {
            return Err(integrity(
                "reachable object is missing from physical storage",
            ));
        }
        if next_reachable.as_deref() == Some(id) {
            counts.referenced += 1;
            next_reachable = read_sort_line(&mut reachable)?;
        } else if eligible {
            counts.orphans += 1;
            writer.push(WarehouseOrphanSnapshotEntry::Object(
                WarehouseOrphanObjectEntry {
                    artifact_id: WarehouseArtifactId::parse(id.to_string())?,
                    kind,
                },
            ))?;
        }
    }
    if next_reachable.is_some() {
        return Err(integrity(
            "reachable object is missing from physical storage",
        ));
    }
    Ok(counts)
}

fn parse_object_physical_line(line: &str) -> Result<(&str, bool), PersistenceError> {
    let (id, eligible) = line
        .split_once('\t')
        .ok_or_else(|| integrity("physical object line is malformed"))?;
    let eligible = match eligible {
        "0" => false,
        "1" => true,
        _ => return Err(integrity("physical object eligibility is invalid")),
    };
    Ok((id, eligible))
}

fn merge_batch_reachability(
    physical_path: &Path,
    reachable_path: &Path,
    writer: &mut OrphanSnapshotWriter,
) -> Result<ReachabilityCounts, PersistenceError> {
    let mut physical = BufReader::new(open_file(physical_path).map_err(fs_error)?);
    let mut reachable = BufReader::new(open_file(reachable_path).map_err(fs_error)?);
    let mut next_reachable = read_sort_line(&mut reachable)?;
    let mut next_physical = read_sort_line(&mut physical)?;
    let mut counts = ReachabilityCounts::default();
    while let Some(line) = next_physical.take() {
        let (id, half, eligible) = parse_batch_physical_line(&line)?;
        let id = id.to_string();
        let mut batch = half == 'b';
        let mut manifest = half == 'm';
        let mut all_present_eligible = eligible;
        counts.scanned += 1;
        while let Some(candidate) = read_sort_line(&mut physical)? {
            let (candidate_id, candidate_half, candidate_eligible) =
                parse_batch_physical_line(&candidate)?;
            if candidate_id != id {
                next_physical = Some(candidate);
                break;
            }
            counts.scanned += 1;
            batch |= candidate_half == 'b';
            manifest |= candidate_half == 'm';
            all_present_eligible &= candidate_eligible;
        }
        if next_reachable
            .as_deref()
            .is_some_and(|value| value < id.as_str())
        {
            return Err(integrity(
                "reachable batch is missing from physical storage",
            ));
        }
        if next_reachable.as_deref() == Some(id.as_str()) {
            if !batch || !manifest {
                return Err(integrity(
                    "reachable batch is missing its batch/manifest half",
                ));
            }
            counts.referenced += 1;
            next_reachable = read_sort_line(&mut reachable)?;
        } else if all_present_eligible {
            let state = match (batch, manifest) {
                (true, true) => WarehouseOrphanBatchState::CompletePair,
                (true, false) => WarehouseOrphanBatchState::BatchOnly,
                (false, true) => WarehouseOrphanBatchState::ManifestOnly,
                (false, false) => unreachable!(),
            };
            counts.orphans += 1;
            writer.push(WarehouseOrphanSnapshotEntry::Batch(
                WarehouseOrphanBatchEntry {
                    batch_id: WarehouseBatchId::parse(id)?,
                    state,
                },
            ))?;
        }
    }
    if next_reachable.is_some() {
        return Err(integrity(
            "reachable batch is missing from physical storage",
        ));
    }
    Ok(counts)
}

fn parse_batch_physical_line(line: &str) -> Result<(&str, char, bool), PersistenceError> {
    let mut parts = line.split('\t');
    let id = parts
        .next()
        .ok_or_else(|| integrity("physical batch line is missing its id"))?;
    let half = match parts.next() {
        Some("b") => 'b',
        Some("m") => 'm',
        _ => return Err(integrity("physical batch half is invalid")),
    };
    let eligible = match parts.next() {
        Some("0") => false,
        Some("1") => true,
        _ => return Err(integrity("physical batch eligibility is invalid")),
    };
    if parts.next().is_some() {
        return Err(integrity("physical batch line has extra fields"));
    }
    Ok((id, half, eligible))
}

fn open_orphan_snapshot(
    path: &Path,
    max_query_rows: usize,
) -> Result<ParquetRecordBatchReader, PersistenceError> {
    let file = open_file(path).map_err(fs_error)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| integrity(format!("orphan snapshot reader failed: {error}")))?;
    if builder.schema().as_ref() != orphan_snapshot_schema().as_ref() {
        return Err(integrity("orphan snapshot schema is not closed"));
    }
    builder
        .with_batch_size(max_query_rows.max(1))
        .build()
        .map_err(|error| integrity(format!("orphan snapshot reader build failed: {error}")))
}

fn decode_orphan_snapshot_batch(
    batch: &RecordBatch,
) -> Result<Vec<WarehouseOrphanSnapshotEntry>, PersistenceError> {
    if batch.schema().fields() != orphan_snapshot_schema().fields() || batch.num_columns() != 3 {
        return Err(integrity("orphan snapshot batch schema is invalid"));
    }
    let versions = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt16Array>()
        .ok_or_else(|| integrity("orphan snapshot version column is invalid"))?;
    let kinds = batch
        .column(1)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| integrity("orphan snapshot kind column is invalid"))?;
    let payloads = batch
        .column(2)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| integrity("orphan snapshot payload column is invalid"))?;
    let mut entries = Vec::with_capacity(batch.num_rows());
    for index in 0..batch.num_rows() {
        if versions.value(index) != WAREHOUSE_FORMAT_VERSION {
            return Err(integrity("orphan snapshot format version is unsupported"));
        }
        let entry = match kinds.value(index) {
            "object" => WarehouseOrphanSnapshotEntry::Object(
                serde_json::from_slice(payloads.value(index))
                    .map_err(|error| integrity(format!("orphan object decode failed: {error}")))?,
            ),
            "batch" => WarehouseOrphanSnapshotEntry::Batch(
                serde_json::from_slice(payloads.value(index))
                    .map_err(|error| integrity(format!("orphan batch decode failed: {error}")))?,
            ),
            _ => return Err(integrity("orphan snapshot entry kind is unknown")),
        };
        entries.push(entry);
    }
    Ok(entries)
}

impl WarehouseOrphanAuditSession {
    pub fn next_page(
        &mut self,
        limit: usize,
    ) -> Result<WarehouseOrphanAuditPage, PersistenceError> {
        if limit == 0 || limit > self.max_query_rows {
            return Err(PersistenceError::LimitExceeded(
                "orphan audit page limit is outside the configured bound".to_string(),
            ));
        }
        let mut orphan_objects = Vec::new();
        let mut orphan_batches = Vec::new();
        while orphan_objects.len() + orphan_batches.len() < limit && !self.done {
            if self.current_index == self.current_entries.len() {
                self.current_entries.clear();
                self.current_index = 0;
                match self
                    .reader
                    .as_mut()
                    .ok_or_else(|| integrity("orphan snapshot reader is closed"))?
                    .next()
                {
                    Some(batch) => {
                        self.current_entries =
                            decode_orphan_snapshot_batch(&batch.map_err(|error| {
                                integrity(format!("orphan snapshot read failed: {error}"))
                            })?)?;
                        if self.current_entries.is_empty() {
                            continue;
                        }
                    }
                    None => {
                        self.done = true;
                        break;
                    }
                }
            }
            match self.current_entries[self.current_index].clone() {
                WarehouseOrphanSnapshotEntry::Object(entry) => orphan_objects.push(entry),
                WarehouseOrphanSnapshotEntry::Batch(entry) => orphan_batches.push(entry),
            }
            self.current_index += 1;
        }
        if !self.done
            && self.current_index == self.current_entries.len()
            && orphan_objects.len() + orphan_batches.len() == limit
        {
            self.current_entries.clear();
            self.current_index = 0;
            match self
                .reader
                .as_mut()
                .ok_or_else(|| integrity("orphan snapshot reader is closed"))?
                .next()
            {
                Some(batch) => {
                    self.current_entries =
                        decode_orphan_snapshot_batch(&batch.map_err(|error| {
                            integrity(format!("orphan snapshot read failed: {error}"))
                        })?)?;
                }
                None => self.done = true,
            }
        }
        Ok(WarehouseOrphanAuditPage {
            snapshot_fingerprint: self.snapshot_fingerprint.clone(),
            publication_generation: self.publication_generation,
            head_set_fingerprint: self.head_set_fingerprint.clone(),
            scanned_candidate_count: self.scanned_candidate_count,
            referenced_ordinary_artifact_count: self.referenced_ordinary_artifact_count,
            referenced_query_index_node_count: self.referenced_query_index_node_count,
            total_orphan_ordinary_artifact_count: self.total_orphan_ordinary_artifact_count,
            total_orphan_query_index_node_count: self.total_orphan_query_index_node_count,
            total_orphan_batch_count: self.total_orphan_batch_count,
            orphan_objects,
            orphan_batches,
            done: self.done,
        })
    }

    pub fn close(mut self) -> Result<(), PersistenceError> {
        self.reader.take();
        let result = remove_maintenance_attempt_nofollow(&self.cleanup_root);
        self.cleanup_root.clear();
        self.maintenance_lock.take();
        result
    }
}

impl Drop for WarehouseOrphanAuditSession {
    fn drop(&mut self) {
        self.reader.take();
        if !self.cleanup_root.as_os_str().is_empty() {
            let _ = remove_maintenance_attempt_nofollow(&self.cleanup_root);
        }
        self.maintenance_lock.take();
    }
}

impl FactorWarehouseView {
    pub fn head(&self) -> &NamespaceHeadRecord {
        &self.head
    }

    pub fn query_family_index(
        &self,
        family_id: &WarehouseForeignId,
        kind: FamilyQueryIndexKind,
        after: Option<&FamilyQueryIndexCursor>,
        limit: usize,
    ) -> Result<FamilyQueryIndexPage, PersistenceError> {
        if family_id != &self.head.family_id {
            return Err(PersistenceError::Conflict(
                "query family does not own the namespace".to_string(),
            ));
        }
        let root = match kind {
            FamilyQueryIndexKind::CurrentReleases => &self.head.query_roots.current_releases,
            FamilyQueryIndexKind::DecisionHistory => &self.head.query_roots.decision_history,
            FamilyQueryIndexKind::CandidateAliases => &self.head.query_roots.candidate_aliases,
            _ => {
                return Err(integrity(
                    "generic warehouse indexes are queried through WarehouseQuery",
                ));
            }
        };
        let query_fingerprint = family_query_fingerprint(
            &self.store.inner.config.research_namespace,
            family_id,
            kind,
            &self.head.deterministic_fingerprint,
        )?;
        query_family_index_root(&self.store, root, kind, &query_fingerprint, after, limit)
    }

    pub fn query_family_index_after_key(
        &self,
        family_id: &WarehouseForeignId,
        kind: FamilyQueryIndexKind,
        exclusive_key: Option<Vec<u8>>,
        limit: usize,
    ) -> Result<FamilyQueryIndexPage, PersistenceError> {
        if family_id != &self.head.family_id {
            return Err(PersistenceError::Conflict(
                "query family does not own the namespace".to_string(),
            ));
        }
        let root = match kind {
            FamilyQueryIndexKind::CurrentReleases => &self.head.query_roots.current_releases,
            FamilyQueryIndexKind::DecisionHistory => &self.head.query_roots.decision_history,
            FamilyQueryIndexKind::CandidateAliases => &self.head.query_roots.candidate_aliases,
            _ => {
                return Err(integrity(
                    "generic warehouse indexes are queried through WarehouseQuery",
                ));
            }
        };
        if let Some(key) = exclusive_key.as_deref() {
            validate_query_index_seek_key(kind, key)?;
        }
        let query_fingerprint = family_query_fingerprint(
            &self.store.inner.config.research_namespace,
            family_id,
            kind,
            &self.head.deterministic_fingerprint,
        )?;
        query_family_index_root_after_key(
            &self.store,
            root,
            kind,
            &query_fingerprint,
            exclusive_key.as_deref(),
            limit,
        )
    }

    pub fn lookup_family_index(
        &self,
        family_id: &WarehouseForeignId,
        kind: FamilyQueryIndexKind,
        key: &[u8],
    ) -> Result<Option<FamilyQueryIndexEntry>, PersistenceError> {
        if family_id != &self.head.family_id {
            return Err(PersistenceError::Conflict(
                "query family does not own the namespace".to_string(),
            ));
        }
        let root = match kind {
            FamilyQueryIndexKind::CurrentReleases => &self.head.query_roots.current_releases,
            FamilyQueryIndexKind::DecisionHistory => &self.head.query_roots.decision_history,
            FamilyQueryIndexKind::CandidateAliases => &self.head.query_roots.candidate_aliases,
            _ => return Err(integrity("lookup requires a family query-index kind")),
        };
        let value = lookup_query_index_entry(&self.store, root, kind, key)?;
        value
            .map(|value| {
                validate_family_index_reference(&self.store, kind, key, &value, None)?;
                Ok(FamilyQueryIndexEntry {
                    key: key.to_vec(),
                    value,
                })
            })
            .transpose()
    }

    pub fn current_release_decision_row(
        &self,
        release_id: &WarehouseForeignId,
    ) -> Result<Option<WarehouseRow>, PersistenceError> {
        let Some(value) = self.lookup_family_index(
            &self.head.family_id,
            FamilyQueryIndexKind::CurrentReleases,
            release_id.as_str().as_bytes(),
        )?
        else {
            return Ok(None);
        };
        let FamilyQueryIndexValue::CurrentRelease {
            decision_event_id,
            decision_payload_sha256,
            ..
        } = FamilyQueryIndexValue::decode(&value.value)?
        else {
            return Err(integrity(
                "current release index contains the wrong value kind",
            ));
        };
        let rows = committed_entity_rows_exact_at_head(
            &self.store,
            &self.head,
            WarehouseEntityKind::DecisionEvent,
            &decision_event_id,
            2,
        )?;
        let [row] = rows.as_slice() else {
            return Err(integrity(
                "current release decision row is absent or ambiguous",
            ));
        };
        if row.subject_id != release_id.as_str() || row.payload_sha256 != decision_payload_sha256 {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(Some(row.clone()))
    }
}

impl WarehouseArtifactReader {
    pub fn first_writer_context(&self) -> &ArtifactWriteContext {
        &self.first_writer
    }
}

impl Read for WarehouseArtifactReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let read = self.current.read(buf)?;
            if read > 0 {
                return Ok(read);
            }
            if self.finished {
                return Ok(0);
            }
            let WarehouseArtifactReaderSource::Generic(reader) = &mut self.reader else {
                return self.read_execution_chunk(buf);
            };
            let batch = match reader.next() {
                Some(batch) => batch.map_err(|error| io::Error::other(error.to_string()))?,
                None => {
                    self.finished = true;
                    if self.next_chunk
                        != u32::try_from(self.manifest.ordered_chunk_hashes.len())
                            .map_err(|_| io::Error::other("chunk count overflow"))?
                        || self.delivered != self.manifest.total_uncompressed_bytes
                        || hex_digest(std::mem::take(&mut self.complete).finalize().into())
                            != self.manifest.complete_payload_sha256
                    {
                        return Err(io::Error::other("artifact reconstruction mismatch"));
                    }
                    return Ok(0);
                }
            };
            let row =
                decode_artifact_row(&batch).map_err(|error| io::Error::other(error.to_string()))?;
            if row.record_kind != "chunk"
                || row.artifact_id != self.manifest.id.as_str()
                || row.artifact_kind != self.manifest.artifact_kind
                || row.semantic_version != self.manifest.semantic_version
                || row.storage_format != self.manifest.storage_format
                || row.source_fingerprint != self.manifest.source_fingerprint
                || row.total_uncompressed_bytes != self.manifest.total_uncompressed_bytes
                || row.complete_payload_sha256 != self.manifest.complete_payload_sha256
                || row.first_writer != self.first_writer
                || row.chunk_index != self.next_chunk
                || row.chunk_count as usize != self.manifest.ordered_chunk_hashes.len()
                || row.chunk_uncompressed_bytes as usize != row.payload.len()
                || !row.ordered_chunk_hashes.is_empty()
                || self
                    .manifest
                    .ordered_chunk_hashes
                    .get(self.next_chunk as usize)
                    != Some(&row.payload_sha256)
            {
                return Err(io::Error::other("artifact chunk ordering mismatch"));
            }
            self.complete.update(&row.payload);
            self.delivered = self
                .delivered
                .checked_add(row.payload.len() as u64)
                .ok_or_else(|| io::Error::other("artifact length overflow"))?;
            self.current = io::Cursor::new(row.payload);
            self.next_chunk += 1;
        }
    }
}

struct LocalQueryIndexBuilder<'a> {
    store: &'a FactorWarehouseStore,
    staged: HashMap<String, FamilyQueryIndexNode>,
    committed: RefCell<HashMap<String, FamilyQueryIndexNode>>,
}

impl LocalQueryIndexBuilder<'_> {
    fn read(
        &self,
        id: &WarehouseArtifactId,
        kind: FamilyQueryIndexKind,
    ) -> Result<FamilyQueryIndexNode, PersistenceError> {
        if let Some(node) = self.staged.get(id.as_str()) {
            if node.kind != kind {
                return Err(integrity("staged query node belongs to another index kind"));
            }
            return Ok(node.clone());
        }
        if let Some(node) = self.committed.borrow().get(id.as_str()) {
            if node.kind != kind {
                return Err(integrity("cached query node belongs to another index kind"));
            }
            return Ok(node.clone());
        }
        let node = read_committed_query_node(self.store, id, kind)?;
        self.committed
            .borrow_mut()
            .insert(id.as_str().to_string(), node.clone());
        Ok(node)
    }

    fn first_key(
        &self,
        node: &FamilyQueryIndexNode,
        kind: FamilyQueryIndexKind,
    ) -> Result<Vec<u8>, PersistenceError> {
        if node.kind != kind || node.subtree_entry_count == 0 {
            return Err(integrity("query-index node has no first key"));
        }
        if node.level == 0 {
            return node
                .ordered_keys
                .first()
                .cloned()
                .ok_or_else(|| integrity("query-index leaf is empty"));
        }
        let child = self.read(
            node.ordered_children
                .first()
                .ok_or_else(|| integrity("query-index branch is empty"))?,
            kind,
        )?;
        if child.level.checked_add(1) != Some(node.level) || child.subtree_entry_count == 0 {
            return Err(integrity("query-index first-child level/count is invalid"));
        }
        self.first_key(&child, kind)
    }

    fn store(
        &mut self,
        node: FamilyQueryIndexNode,
    ) -> Result<StoredQueryIndexNode, PersistenceError> {
        node.validate()?;
        let first_key = self.first_key(&node, node.kind)?;
        let encoder = FamilyQueryIndexNodeEncoder::new(&node)?;
        let id =
            WarehouseArtifactManifest::plan(&encoder, self.store.inner.config.max_artifact_bytes)?
                .id;
        if let Some(existing) = self.staged.insert(id.as_str().to_string(), node.clone())
            && existing != node
        {
            return Err(PersistenceError::Collision(
                "query-index node id maps to different content".to_string(),
            ));
        }
        Ok(StoredQueryIndexNode {
            id,
            node,
            first_key,
        })
    }
}

fn insert_local_query_index_entry(
    builder: &mut LocalQueryIndexBuilder<'_>,
    node_id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    key: &[u8],
    value: &[u8],
    replace: bool,
) -> Result<QueryIndexInsertResult, PersistenceError> {
    let node = builder.read(node_id, kind)?;
    if node.level == 0 {
        let mut keys = node.ordered_keys;
        let mut values = node.ordered_values;
        match keys.binary_search_by(|candidate| candidate.as_slice().cmp(key)) {
            Ok(index) => {
                if values[index] == value {
                    let first_key = keys
                        .first()
                        .cloned()
                        .ok_or_else(|| integrity("query-index leaf is empty"))?;
                    return Ok(QueryIndexInsertResult::Single(StoredQueryIndexNode {
                        id: node_id.clone(),
                        first_key,
                        node: FamilyQueryIndexNode::leaf(kind, keys, values)?,
                    }));
                }
                if !replace {
                    return Err(PersistenceError::Collision(
                        "append-only query-index key already has another value".to_string(),
                    ));
                }
                values[index] = value.to_vec();
            }
            Err(index) => {
                keys.insert(index, key.to_vec());
                values.insert(index, value.to_vec());
            }
        }
        if keys.len() <= QUERY_INDEX_FANOUT {
            return builder
                .store(FamilyQueryIndexNode::leaf(kind, keys, values)?)
                .map(QueryIndexInsertResult::Single);
        }
        let right_keys = keys.split_off(QUERY_INDEX_SPLIT);
        let right_values = values.split_off(QUERY_INDEX_SPLIT);
        let left = builder.store(FamilyQueryIndexNode::leaf(kind, keys, values)?)?;
        let right = builder.store(FamilyQueryIndexNode::leaf(kind, right_keys, right_values)?)?;
        return Ok(QueryIndexInsertResult::Split { left, right });
    }

    let child_index = node
        .ordered_keys
        .partition_point(|separator| key >= separator.as_slice());
    let child_id = node
        .ordered_children
        .get(child_index)
        .ok_or_else(|| integrity("query-index branch child is missing"))?;
    let child_result =
        insert_local_query_index_entry(builder, child_id, kind, key, value, replace)?;
    let mut children = node.ordered_children;
    match child_result {
        QueryIndexInsertResult::Single(child) => children[child_index] = child.id,
        QueryIndexInsertResult::Split { left, right } => {
            children[child_index] = left.id;
            children.insert(child_index + 1, right.id);
        }
    }
    if children.len() <= QUERY_INDEX_FANOUT {
        return build_local_query_index_branch(builder, kind, node.level, children)
            .map(QueryIndexInsertResult::Single);
    }
    if children.len() != QUERY_INDEX_FANOUT + 1 {
        return Err(integrity("query-index branch overflow is noncanonical"));
    }
    let right_children = children.split_off(QUERY_INDEX_SPLIT);
    let left = build_local_query_index_branch(builder, kind, node.level, children)?;
    let right = build_local_query_index_branch(builder, kind, node.level, right_children)?;
    Ok(QueryIndexInsertResult::Split { left, right })
}

fn build_local_query_index_branch(
    builder: &mut LocalQueryIndexBuilder<'_>,
    kind: FamilyQueryIndexKind,
    level: u16,
    children: Vec<WarehouseArtifactId>,
) -> Result<StoredQueryIndexNode, PersistenceError> {
    if children.len() < 2 || children.len() > QUERY_INDEX_FANOUT {
        return Err(integrity(
            "query-index branch child count is outside 2..=128",
        ));
    }
    let mut separators = Vec::with_capacity(children.len() - 1);
    let mut subtree_entry_count = 0u64;
    let mut first_key = None;
    for (index, child_id) in children.iter().enumerate() {
        let child = builder.read(child_id, kind)?;
        if child.level.checked_add(1) != Some(level) || child.subtree_entry_count == 0 {
            return Err(integrity("query-index branch child level/count is invalid"));
        }
        let child_first = builder.first_key(&child, kind)?;
        if index == 0 {
            first_key = Some(child_first);
        } else {
            separators.push(child_first);
        }
        subtree_entry_count = subtree_entry_count
            .checked_add(child.subtree_entry_count)
            .ok_or_else(|| integrity("query-index subtree count overflow"))?;
    }
    let branch =
        FamilyQueryIndexNode::branch(kind, level, separators, children, subtree_entry_count)?;
    let mut stored = builder.store(branch)?;
    stored.first_key = first_key.ok_or_else(|| integrity("query-index branch is empty"))?;
    Ok(stored)
}

fn read_committed_query_node(
    store: &FactorWarehouseStore,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
) -> Result<FamilyQueryIndexNode, PersistenceError> {
    let path = store.artifact_path(id, &format!("family-query-index-node-{}", kind.tag()));
    let (node, _, _) =
        decode_query_index_storage(&path, id, store.inner.config.max_artifact_bytes)?;
    if node.kind != kind {
        return Err(integrity("query-index node kind does not match root"));
    }
    #[cfg(test)]
    QUERY_READ_STATS.with_borrow_mut(|stats| {
        stats.validated_nodes += 1;
        if node.level == 0 {
            stats.validated_leaves += 1;
            stats.validated_leaf_entries += node.ordered_keys.len();
        }
    });
    Ok(node)
}

#[derive(Debug)]
struct QueryTreeSummary {
    first_key: Option<Vec<u8>>,
    level: u16,
    entry_count: u64,
}

fn validate_committed_query_tree(
    store: &FactorWarehouseStore,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
) -> Result<QueryTreeSummary, PersistenceError> {
    let node = read_committed_query_node(store, id, kind)?;
    if node.level == 0 {
        return Ok(QueryTreeSummary {
            first_key: node.ordered_keys.first().cloned(),
            level: 0,
            entry_count: node.subtree_entry_count,
        });
    }
    let mut summaries = Vec::with_capacity(node.ordered_children.len());
    for child in &node.ordered_children {
        summaries.push(validate_committed_query_tree(store, child, kind)?);
    }
    if summaries.iter().any(|summary| {
        summary.level.checked_add(1) != Some(node.level)
            || summary.entry_count == 0
            || summary.first_key.is_none()
    }) {
        return Err(integrity("query-index child level/count is invalid"));
    }
    let separators = summaries
        .iter()
        .skip(1)
        .map(|summary| {
            summary
                .first_key
                .clone()
                .ok_or_else(|| integrity("query-index child first key is missing"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let entry_count = summaries.iter().try_fold(0u64, |total, summary| {
        total
            .checked_add(summary.entry_count)
            .ok_or_else(|| integrity("query-index subtree count overflow"))
    })?;
    if separators != node.ordered_keys || entry_count != node.subtree_entry_count {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(QueryTreeSummary {
        first_key: summaries[0].first_key.clone(),
        level: node.level,
        entry_count,
    })
}

fn collect_staged_query_nodes(
    current: &WarehouseArtifactId,
    staged: &HashMap<String, FamilyQueryIndexNode>,
    reachable: &mut std::collections::HashSet<String>,
) -> Result<(), PersistenceError> {
    let Some(node) = staged.get(current.as_str()) else {
        return Ok(());
    };
    if !reachable.insert(current.as_str().to_string()) {
        return Ok(());
    }
    for child in &node.ordered_children {
        collect_staged_query_nodes(child, staged, reachable)?;
    }
    Ok(())
}

#[derive(Debug)]
struct ArtifactParquetRow {
    record_kind: String,
    artifact_id: String,
    artifact_kind: String,
    semantic_version: String,
    storage_format: String,
    source_fingerprint: String,
    total_uncompressed_bytes: u64,
    complete_payload_sha256: String,
    first_writer: ArtifactWriteContext,
    chunk_index: u32,
    chunk_count: u32,
    chunk_uncompressed_bytes: u32,
    ordered_chunk_hashes: Vec<String>,
    payload: Vec<u8>,
    payload_sha256: String,
}

fn artifact_schema() -> Arc<Schema> {
    let metadata = HashMap::from([
        (
            "alfars.schema".to_string(),
            ARTIFACT_PARQUET_SCHEMA.to_string(),
        ),
        (
            "alfars.format_version".to_string(),
            WAREHOUSE_FORMAT_VERSION.to_string(),
        ),
    ]);
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("record_kind", DataType::Utf8, false),
            Field::new("artifact_id", DataType::Utf8, false),
            Field::new("artifact_kind", DataType::Utf8, false),
            Field::new("semantic_version", DataType::Utf8, false),
            Field::new("storage_format", DataType::Utf8, false),
            Field::new("source_fingerprint", DataType::Utf8, false),
            Field::new("total_uncompressed_bytes", DataType::UInt64, false),
            Field::new("complete_payload_sha256", DataType::Utf8, false),
            Field::new("attempted_at_micros", DataType::UInt64, false),
            Field::new("code_git_hash", DataType::Utf8, false),
            Field::new("chunk_index", DataType::UInt32, false),
            Field::new("chunk_count", DataType::UInt32, false),
            Field::new("chunk_uncompressed_bytes", DataType::UInt32, false),
            Field::new("ordered_chunk_hashes", DataType::Binary, false),
            Field::new("payload", DataType::Binary, false),
            Field::new("payload_sha256", DataType::Utf8, false),
        ],
        metadata,
    ))
}

fn artifact_record_batch(
    manifest: &WarehouseArtifactManifest,
    first_writer: &ArtifactWriteContext,
    record_kind: &str,
    chunk_index: u32,
    payload: &[u8],
) -> Result<RecordBatch, PersistenceError> {
    first_writer.validate()?;
    let payload_sha256 = hex_digest(Sha256::digest(payload).into());
    let chunk_count = u32::try_from(manifest.ordered_chunk_hashes.len())
        .map_err(|_| PersistenceError::LimitExceeded("artifact chunk count overflow".into()))?;
    let chunk_uncompressed_bytes = u32::try_from(payload.len())
        .map_err(|_| PersistenceError::LimitExceeded("artifact chunk length overflow".into()))?;
    let ordered_chunk_hashes = if record_kind == "manifest" {
        manifest.ordered_chunk_hashes.join("\n").into_bytes()
    } else {
        Vec::new()
    };
    RecordBatch::try_new(
        artifact_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![WAREHOUSE_FORMAT_VERSION])),
            Arc::new(StringArray::from(vec![record_kind])),
            Arc::new(StringArray::from(vec![manifest.id.as_str()])),
            Arc::new(StringArray::from(vec![manifest.artifact_kind.as_str()])),
            Arc::new(StringArray::from(vec![manifest.semantic_version.as_str()])),
            Arc::new(StringArray::from(vec![manifest.storage_format.as_str()])),
            Arc::new(StringArray::from(vec![
                manifest.source_fingerprint.as_str(),
            ])),
            Arc::new(UInt64Array::from(vec![manifest.total_uncompressed_bytes])),
            Arc::new(StringArray::from(vec![
                manifest.complete_payload_sha256.as_str(),
            ])),
            Arc::new(UInt64Array::from(vec![first_writer.attempted_at_micros])),
            Arc::new(StringArray::from(vec![first_writer.code_git_hash.as_str()])),
            Arc::new(UInt32Array::from(vec![chunk_index])),
            Arc::new(UInt32Array::from(vec![chunk_count])),
            Arc::new(UInt32Array::from(vec![chunk_uncompressed_bytes])),
            Arc::new(BinaryArray::from(vec![ordered_chunk_hashes.as_slice()])),
            Arc::new(BinaryArray::from(vec![payload])),
            Arc::new(StringArray::from(vec![payload_sha256.as_str()])),
        ],
    )
    .map_err(|error| integrity(format!("artifact Arrow row failed: {error}")))
}

fn query_index_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("artifact_id", DataType::Utf8, false),
            Field::new("artifact_kind", DataType::Utf8, false),
            Field::new("semantic_version", DataType::Utf8, false),
            Field::new("storage_format", DataType::Utf8, false),
            Field::new("source_fingerprint", DataType::Utf8, false),
            Field::new("total_uncompressed_bytes", DataType::UInt64, false),
            Field::new("complete_payload_sha256", DataType::Utf8, false),
            Field::new("attempted_at_micros", DataType::UInt64, false),
            Field::new("code_git_hash", DataType::Utf8, false),
            Field::new("node_kind", DataType::UInt16, false),
            Field::new("level", DataType::UInt16, false),
            Field::new("subtree_entry_count", DataType::UInt64, false),
            Field::new("deterministic_fingerprint", DataType::Utf8, false),
            Field::new("row_kind", DataType::Utf8, false),
            Field::new("ordinal", DataType::UInt32, false),
            Field::new("key", DataType::Binary, true),
            Field::new("value", DataType::Binary, true),
            Field::new("child_id", DataType::Utf8, true),
        ],
        schema_metadata(QUERY_INDEX_PARQUET_SCHEMA),
    ))
}

fn query_index_record_batch(
    manifest: &WarehouseArtifactManifest,
    node: &FamilyQueryIndexNode,
    first_writer: &ArtifactWriteContext,
) -> Result<RecordBatch, PersistenceError> {
    manifest.validate()?;
    node.validate()?;
    first_writer.validate()?;
    let item_count = if node.level == 0 {
        node.ordered_keys.len()
    } else {
        node.ordered_children.len()
    };
    let row_count = item_count + 1;
    let mut row_kinds = Vec::with_capacity(row_count);
    let mut ordinals = Vec::with_capacity(row_count);
    let mut keys = Vec::<Option<&[u8]>>::with_capacity(row_count);
    let mut values = Vec::<Option<&[u8]>>::with_capacity(row_count);
    let mut children = Vec::<Option<&str>>::with_capacity(row_count);
    row_kinds.push("header");
    ordinals.push(u32::MAX);
    keys.push(None);
    values.push(None);
    children.push(None);
    if node.level == 0 {
        for (ordinal, (key, value)) in node
            .ordered_keys
            .iter()
            .zip(&node.ordered_values)
            .enumerate()
        {
            row_kinds.push("leaf");
            ordinals.push(u32::try_from(ordinal).map_err(|_| {
                PersistenceError::LimitExceeded("query-index ordinal overflow".into())
            })?);
            keys.push(Some(key));
            values.push(Some(value));
            children.push(None);
        }
    } else {
        for (ordinal, child) in node.ordered_children.iter().enumerate() {
            row_kinds.push("child");
            ordinals.push(u32::try_from(ordinal).map_err(|_| {
                PersistenceError::LimitExceeded("query-index ordinal overflow".into())
            })?);
            keys.push(
                ordinal
                    .checked_sub(1)
                    .map(|index| node.ordered_keys[index].as_slice()),
            );
            values.push(None);
            children.push(Some(child.as_str()));
        }
    }
    RecordBatch::try_new(
        query_index_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![WAREHOUSE_FORMAT_VERSION; row_count])),
            Arc::new(StringArray::from(repeat_text(
                manifest.id.as_str(),
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.artifact_kind,
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.semantic_version,
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.storage_format,
                row_count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &manifest.source_fingerprint,
                row_count,
            ))),
            Arc::new(UInt64Array::from(vec![
                manifest.total_uncompressed_bytes;
                row_count
            ])),
            Arc::new(StringArray::from(repeat_text(
                &manifest.complete_payload_sha256,
                row_count,
            ))),
            Arc::new(UInt64Array::from(vec![
                first_writer.attempted_at_micros;
                row_count
            ])),
            Arc::new(StringArray::from(repeat_text(
                &first_writer.code_git_hash,
                row_count,
            ))),
            Arc::new(UInt16Array::from(vec![node.kind.tag(); row_count])),
            Arc::new(UInt16Array::from(vec![node.level; row_count])),
            Arc::new(UInt64Array::from(vec![node.subtree_entry_count; row_count])),
            Arc::new(StringArray::from(repeat_text(
                &node.deterministic_fingerprint,
                row_count,
            ))),
            Arc::new(StringArray::from(row_kinds)),
            Arc::new(UInt32Array::from(ordinals)),
            Arc::new(BinaryArray::from(keys)),
            Arc::new(BinaryArray::from(values)),
            Arc::new(StringArray::from(children)),
        ],
    )
    .map_err(|error| integrity(format!("query-index Arrow rows failed: {error}")))
}

fn write_query_index_parquet(
    path: &Path,
    manifest: &WarehouseArtifactManifest,
    node: &FamilyQueryIndexNode,
    first_writer: &ArtifactWriteContext,
) -> Result<(), PersistenceError> {
    let batch = query_index_record_batch(manifest, node, first_writer)?;
    write_record_batch_parquet(
        path,
        query_index_schema(),
        QUERY_INDEX_PARQUET_SCHEMA,
        &batch,
    )
}

fn decode_query_index_storage(
    path: &Path,
    expected_id: &WarehouseArtifactId,
    max_artifact_bytes: u64,
) -> Result<
    (
        FamilyQueryIndexNode,
        ArtifactWriteContext,
        WarehouseArtifactManifest,
    ),
    PersistenceError,
> {
    let physical_bound = usize::try_from(max_artifact_bytes.checked_mul(2).ok_or_else(|| {
        PersistenceError::LimitExceeded("query-index byte bound overflow".into())
    })?)
    .map_err(|_| PersistenceError::LimitExceeded("query-index byte bound exceeds usize".into()))?;
    let batch = read_one_parquet_batch(
        path,
        query_index_schema(),
        QUERY_INDEX_PARQUET_SCHEMA,
        QUERY_INDEX_FANOUT + 1,
        physical_bound,
    )?;
    let strings = |column: usize| -> Result<&StringArray, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("query-index string column type mismatch"))
    };
    let u16s = |column: usize| -> Result<&UInt16Array, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| integrity("query-index u16 column type mismatch"))
    };
    let u32s = |column: usize| -> Result<&UInt32Array, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("query-index u32 column type mismatch"))
    };
    let u64s = |column: usize| -> Result<&UInt64Array, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| integrity("query-index u64 column type mismatch"))
    };
    let binary = |column: usize| -> Result<&BinaryArray, PersistenceError> {
        batch
            .column(column)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or_else(|| integrity("query-index binary column type mismatch"))
    };
    if strings(14)?.value(0) != "header"
        || u32s(15)?.value(0) != u32::MAX
        || !binary(16)?.is_null(0)
        || !binary(17)?.is_null(0)
        || !strings(18)?.is_null(0)
    {
        return Err(integrity("query-index header row is noncanonical"));
    }
    let kind = FamilyQueryIndexKind::from_tag(u16s(10)?.value(0))?;
    let level = u16s(11)?.value(0);
    let subtree_entry_count = u64s(12)?.value(0);
    let deterministic_fingerprint = strings(13)?.value(0).to_string();
    let first_writer = ArtifactWriteContext {
        attempted_at_micros: u64s(8)?.value(0),
        code_git_hash: strings(9)?.value(0).to_string(),
    };
    first_writer.validate()?;
    for row in 0..batch.num_rows() {
        if u16s(0)?.value(row) != WAREHOUSE_FORMAT_VERSION
            || strings(1)?.value(row) != expected_id.as_str()
            || u16s(10)?.value(row) != kind.tag()
            || u16s(11)?.value(row) != level
            || u64s(12)?.value(row) != subtree_entry_count
            || strings(13)?.value(row) != deterministic_fingerprint
            || u64s(8)?.value(row) != first_writer.attempted_at_micros
            || strings(9)?.value(row) != first_writer.code_git_hash
        {
            return Err(integrity("query-index repeated owner columns diverge"));
        }
    }
    let mut keys = Vec::with_capacity(batch.num_rows().saturating_sub(1));
    let mut values = Vec::new();
    let mut children = Vec::new();
    for row in 1..batch.num_rows() {
        if u32s(15)?.value(row) != u32::try_from(row - 1).unwrap_or(u32::MAX) {
            return Err(integrity("query-index row ordinal is noncanonical"));
        }
        if level == 0 {
            if strings(14)?.value(row) != "leaf"
                || binary(16)?.is_null(row)
                || binary(17)?.is_null(row)
                || !strings(18)?.is_null(row)
            {
                return Err(integrity("query-index leaf row is noncanonical"));
            }
            keys.push(binary(16)?.value(row).to_vec());
            values.push(binary(17)?.value(row).to_vec());
        } else {
            if strings(14)?.value(row) != "child"
                || !binary(17)?.is_null(row)
                || strings(18)?.is_null(row)
                || (row == 1) != binary(16)?.is_null(row)
            {
                return Err(integrity("query-index child row is noncanonical"));
            }
            if row > 1 {
                keys.push(binary(16)?.value(row).to_vec());
            }
            children.push(WarehouseArtifactId::parse(
                strings(18)?.value(row).to_string(),
            )?);
        }
    }
    let node = if level == 0 {
        FamilyQueryIndexNode::leaf(kind, keys, values)?
    } else {
        FamilyQueryIndexNode::branch(kind, level, keys, children, subtree_entry_count)?
    };
    if node.deterministic_fingerprint != deterministic_fingerprint
        || node.subtree_entry_count != subtree_entry_count
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let encoder = FamilyQueryIndexNodeEncoder::new(&node)?;
    let manifest = WarehouseArtifactManifest::plan(&encoder, max_artifact_bytes)?;
    if manifest.id != *expected_id
        || strings(2)?.value(0) != manifest.artifact_kind
        || strings(3)?.value(0) != manifest.semantic_version
        || strings(4)?.value(0) != manifest.storage_format
        || strings(5)?.value(0) != manifest.source_fingerprint
        || u64s(6)?.value(0) != manifest.total_uncompressed_bytes
        || strings(7)?.value(0) != manifest.complete_payload_sha256
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok((node, first_writer, manifest))
}

fn read_query_index_storage(
    path: &Path,
    expected_manifest: &WarehouseArtifactManifest,
    expected_first_writer: Option<&ArtifactWriteContext>,
    max_artifact_bytes: u64,
) -> Result<(FamilyQueryIndexNode, ArtifactWriteContext), PersistenceError> {
    let (node, first_writer, manifest) =
        decode_query_index_storage(path, &expected_manifest.id, max_artifact_bytes)?;
    if manifest != *expected_manifest
        || expected_first_writer.is_some_and(|expected| expected != &first_writer)
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok((node, first_writer))
}

fn decode_artifact_row(batch: &RecordBatch) -> Result<ArtifactParquetRow, PersistenceError> {
    if batch.num_rows() != 1
        || !parquet_schema_matches(batch.schema().as_ref(), artifact_schema().as_ref())
    {
        return Err(integrity(format!(
            "artifact Parquet schema/row count mismatch: rows={} actual={:?} expected={:?}",
            batch.num_rows(),
            batch.schema(),
            artifact_schema()
        )));
    }
    let version = batch
        .column(0)
        .as_any()
        .downcast_ref::<UInt16Array>()
        .ok_or_else(|| integrity("artifact format column type mismatch"))?
        .value(0);
    if version != WAREHOUSE_FORMAT_VERSION {
        return Err(integrity("unsupported artifact Parquet format"));
    }
    let string = |column: usize| -> Result<String, PersistenceError> {
        Ok(batch
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("artifact string column type mismatch"))?
            .value(0)
            .to_string())
    };
    let u32_value = |column: usize| -> Result<u32, PersistenceError> {
        Ok(batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("artifact u32 column type mismatch"))?
            .value(0))
    };
    let u64_value = |column: usize| -> Result<u64, PersistenceError> {
        Ok(batch
            .column(column)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| integrity("artifact u64 column type mismatch"))?
            .value(0))
    };
    let payload = batch
        .column(15)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| integrity("artifact payload column type mismatch"))?
        .value(0)
        .to_vec();
    let payload_sha256 = string(16)?;
    if payload_sha256 != hex_digest(Sha256::digest(&payload).into()) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let ordered_chunk_hash_bytes = batch
        .column(14)
        .as_any()
        .downcast_ref::<BinaryArray>()
        .ok_or_else(|| integrity("artifact ordered-hash column mismatch"))?
        .value(0);
    let ordered_chunk_hashes = if ordered_chunk_hash_bytes.is_empty() {
        Vec::new()
    } else {
        std::str::from_utf8(ordered_chunk_hash_bytes)
            .map_err(|_| integrity("artifact ordered hashes are not UTF-8"))?
            .split('\n')
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    let first_writer = ArtifactWriteContext {
        attempted_at_micros: u64_value(9)?,
        code_git_hash: string(10)?,
    };
    first_writer.validate()?;
    let chunk_uncompressed_bytes = u32_value(13)?;
    if usize::try_from(chunk_uncompressed_bytes).ok() != Some(payload.len()) {
        return Err(integrity("artifact chunk length column mismatch"));
    }
    Ok(ArtifactParquetRow {
        record_kind: string(1)?,
        artifact_id: string(2)?,
        artifact_kind: string(3)?,
        semantic_version: string(4)?,
        storage_format: string(5)?,
        source_fingerprint: string(6)?,
        total_uncompressed_bytes: u64_value(7)?,
        complete_payload_sha256: string(8)?,
        first_writer,
        chunk_index: u32_value(11)?,
        chunk_count: u32_value(12)?,
        chunk_uncompressed_bytes,
        ordered_chunk_hashes,
        payload,
        payload_sha256,
    })
}

fn write_artifact_parquet(
    path: &Path,
    manifest: &WarehouseArtifactManifest,
    encoder: &dyn CanonicalArtifactEncoder,
    first_writer: &ArtifactWriteContext,
) -> Result<(), PersistenceError> {
    refuse_ungranted_execution_artifact(&manifest.artifact_kind)?;
    refuse_ungranted_execution_artifact(encoder.artifact_kind())?;
    manifest.validate()?;
    first_writer.validate()?;
    let file = create_file(path).map_err(fs_error)?;
    let properties = WriterProperties::builder()
        .set_compression(parquet::basic::Compression::ZSTD(
            parquet::basic::ZstdLevel::try_new(1).expect("fixed valid ZSTD level"),
        ))
        .set_key_value_metadata(Some(vec![
            KeyValue::new(
                "alfars.schema".to_string(),
                ARTIFACT_PARQUET_SCHEMA.to_string(),
            ),
            KeyValue::new(
                "alfars.format_version".to_string(),
                WAREHOUSE_FORMAT_VERSION.to_string(),
            ),
        ]))
        .build();
    let mut writer = ArrowWriter::try_new(file, artifact_schema(), Some(properties))
        .map_err(|error| integrity(format!("artifact Parquet writer failed: {error}")))?;
    writer
        .write(&artifact_record_batch(
            manifest,
            first_writer,
            "manifest",
            u32::MAX,
            &[],
        )?)
        .map_err(|error| integrity(format!("artifact manifest write failed: {error}")))?;
    let mut write_error = None;
    manifest.emit_second_pass(encoder, &mut |chunk| {
        if write_error.is_some() {
            return Err(integrity("artifact Parquet writer already failed"));
        }
        let batch = artifact_record_batch(
            manifest,
            first_writer,
            "chunk",
            chunk.chunk_index,
            &chunk.payload,
        )?;
        if let Err(error) = writer.write(&batch) {
            let error = integrity(format!("artifact chunk write failed: {error}"));
            write_error = Some(error.clone());
            return Err(error);
        }
        Ok(())
    })?;
    if let Some(error) = write_error {
        return Err(error);
    }
    writer
        .finish()
        .map_err(|error| integrity(format!("artifact Parquet close failed: {error}")))?;
    writer.inner().sync_all().map_err(fs_error)
}

fn open_artifact_reader(
    path: &Path,
    expected_id: &WarehouseArtifactId,
) -> Result<WarehouseArtifactReader, PersistenceError> {
    let file = open_file(path).map_err(fs_error)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| integrity(format!("artifact Parquet open failed: {error}")))?;
    validate_parquet_metadata(
        builder.metadata().file_metadata().key_value_metadata(),
        ARTIFACT_PARQUET_SCHEMA,
    )?;
    let mut reader = builder
        .with_batch_size(1)
        .build()
        .map_err(|error| integrity(format!("artifact Parquet reader failed: {error}")))?;
    let batch = reader
        .next()
        .ok_or_else(|| integrity("artifact Parquet has no manifest row"))?
        .map_err(|error| integrity(format!("artifact manifest read failed: {error}")))?;
    let row = decode_artifact_row(&batch)?;
    refuse_ungranted_execution_artifact(&row.artifact_kind)?;
    if row.record_kind != "manifest"
        || row.artifact_id != expected_id.as_str()
        || row.chunk_index != u32::MAX
        || !row.payload.is_empty()
    {
        return Err(integrity("artifact manifest row is noncanonical"));
    }
    let manifest = WarehouseArtifactManifest {
        format_version: WAREHOUSE_FORMAT_VERSION,
        id: WarehouseArtifactId::parse(row.artifact_id.clone())?,
        artifact_kind: row.artifact_kind,
        semantic_version: row.semantic_version,
        storage_format: row.storage_format,
        ordered_chunk_hashes: row.ordered_chunk_hashes,
        total_uncompressed_bytes: row.total_uncompressed_bytes,
        complete_payload_sha256: row.complete_payload_sha256,
        source_fingerprint: row.source_fingerprint,
    };
    manifest.validate()?;
    if manifest.id != *expected_id
        || row.chunk_count as usize != manifest.ordered_chunk_hashes.len()
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(WarehouseArtifactReader {
        reader: WarehouseArtifactReaderSource::Generic(reader),
        manifest,
        first_writer: row.first_writer,
        next_chunk: 0,
        current: io::Cursor::new(Vec::new()),
        delivered: 0,
        complete: Sha256::new(),
        finished: false,
    })
}

fn validate_artifact_storage(
    path: &Path,
    expected_manifest: &WarehouseArtifactManifest,
    expected_first_writer: Option<&ArtifactWriteContext>,
) -> Result<ArtifactWriteContext, PersistenceError> {
    refuse_ungranted_execution_artifact(&expected_manifest.artifact_kind)?;
    let mut reader = open_artifact_reader(path, &expected_manifest.id)?;
    if reader.manifest != *expected_manifest
        || expected_first_writer.is_some_and(|expected| expected != &reader.first_writer)
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let first_writer = reader.first_writer.clone();
    io::copy(&mut reader, &mut io::sink())
        .map_err(|error| integrity(format!("artifact storage replay failed: {error}")))?;
    Ok(first_writer)
}

fn schema_metadata(token: &str) -> HashMap<String, String> {
    HashMap::from([
        ("alfars.schema".to_string(), token.to_string()),
        (
            "alfars.format_version".to_string(),
            WAREHOUSE_FORMAT_VERSION.to_string(),
        ),
    ])
}

fn batch_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("batch_id", DataType::Utf8, false),
            Field::new("trigger", DataType::UInt16, false),
            Field::new("batch_family_id", DataType::Utf8, false),
            Field::new("expected_prior_batch_id", DataType::Utf8, true),
            Field::new("expected_prior_head_fingerprint", DataType::Utf8, false),
            Field::new("semantic_batch_digest", DataType::Utf8, false),
            Field::new("namespace", DataType::Utf8, false),
            Field::new("entity_kind", DataType::UInt16, false),
            Field::new("entity_id", DataType::Utf8, false),
            Field::new("subject_id", DataType::Utf8, false),
            Field::new("row_family_id", DataType::Utf8, true),
            Field::new("cohort_id", DataType::Utf8, true),
            Field::new("event_sequence", DataType::UInt64, false),
            Field::new("semantic_version", DataType::Utf8, false),
            Field::new("payload", DataType::Binary, false),
            Field::new("payload_sha256", DataType::Utf8, false),
            Field::new("source_fingerprint", DataType::Utf8, false),
            Field::new("publication_id", DataType::Utf8, false),
            Field::new("ordinal", DataType::UInt32, false),
            Field::new("expected_row_count", DataType::UInt32, false),
            Field::new("batch_digest", DataType::Utf8, false),
            Field::new("submitted_at_micros", DataType::UInt64, false),
            Field::new("code_git_hash", DataType::Utf8, false),
        ],
        schema_metadata(BATCH_PARQUET_SCHEMA),
    ))
}

fn batch_commit_schema() -> Arc<Schema> {
    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("format_version", DataType::UInt16, false),
            Field::new("batch_id", DataType::Utf8, false),
            Field::new("expected_semantic_row_count", DataType::UInt32, false),
            Field::new("expected_prior_batch_id", DataType::Utf8, true),
            Field::new("expected_prior_head_fingerprint", DataType::Utf8, false),
            Field::new("current_releases_root", DataType::Utf8, false),
            Field::new("decision_history_root", DataType::Utf8, false),
            Field::new("candidate_aliases_root", DataType::Utf8, false),
            Field::new("publication_order_root", DataType::Utf8, false),
            Field::new("entity_lookup_root", DataType::Utf8, false),
            Field::new("dependency_reverse_root", DataType::Utf8, false),
            Field::new("reachable_artifacts_root", DataType::Utf8, false),
            Field::new("query_roots_fingerprint", DataType::Utf8, false),
            Field::new("semantic_batch_digest", DataType::Utf8, false),
        ],
        schema_metadata(BATCH_COMMIT_PARQUET_SCHEMA),
    ))
}

fn parquet_writer_properties(token: &str) -> WriterProperties {
    WriterProperties::builder()
        .set_key_value_metadata(Some(vec![
            KeyValue::new("alfars.schema".to_string(), token.to_string()),
            KeyValue::new(
                "alfars.format_version".to_string(),
                WAREHOUSE_FORMAT_VERSION.to_string(),
            ),
        ]))
        .build()
}

fn write_record_batch_parquet(
    path: &Path,
    schema: Arc<Schema>,
    token: &str,
    batch: &RecordBatch,
) -> Result<(), PersistenceError> {
    let file = create_file(path).map_err(fs_error)?;
    let mut writer = ArrowWriter::try_new(file, schema, Some(parquet_writer_properties(token)))
        .map_err(|error| integrity(format!("warehouse Parquet writer failed: {error}")))?;
    writer
        .write(batch)
        .and_then(|_| writer.finish().map(|_| ()))
        .map_err(|error| integrity(format!("warehouse Parquet write failed: {error}")))?;
    writer.inner().sync_all().map_err(fs_error)
}

fn repeat_text(value: &str, count: usize) -> Vec<&str> {
    vec![value; count]
}

fn write_batch_parquet(path: &Path, batch: &WarehouseBatch) -> Result<(), PersistenceError> {
    batch.validate()?;
    let rows = &batch.rows;
    let count = rows.len();
    let prior = vec![
        batch
            .expected_prior_namespace_head
            .as_ref()
            .map(|id| id.as_str());
        count
    ];
    let row_family = rows
        .iter()
        .map(|row| row.family_id.as_deref())
        .collect::<Vec<_>>();
    let cohorts = rows
        .iter()
        .map(|row| row.cohort_id.as_deref())
        .collect::<Vec<_>>();
    let record = RecordBatch::try_new(
        batch_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![WAREHOUSE_FORMAT_VERSION; count])),
            Arc::new(StringArray::from(repeat_text(batch.id.as_str(), count))),
            Arc::new(UInt16Array::from(vec![batch.trigger.tag(); count])),
            Arc::new(StringArray::from(repeat_text(
                batch.family_id.as_str(),
                count,
            ))),
            Arc::new(StringArray::from(prior)),
            Arc::new(StringArray::from(repeat_text(
                &batch.expected_prior_namespace_head_fingerprint,
                count,
            ))),
            Arc::new(StringArray::from(repeat_text(
                &batch.semantic_batch_digest,
                count,
            ))),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.namespace.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt16Array::from(
                rows.iter()
                    .map(|row| row.entity_kind.tag())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.entity_id.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.subject_id.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(row_family)),
            Arc::new(StringArray::from(cohorts)),
            Arc::new(UInt64Array::from(
                rows.iter()
                    .map(|row| row.event_sequence)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.semantic_version.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(BinaryArray::from_iter_values(
                rows.iter().map(|row| row.payload.as_slice()),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.payload_sha256.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.source_fingerprint.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.publication_id.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter().map(|row| row.ordinal).collect::<Vec<_>>(),
            )),
            Arc::new(UInt32Array::from(
                rows.iter()
                    .map(|row| row.expected_row_count)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.batch_digest.as_str())
                    .collect::<Vec<_>>(),
            )),
            Arc::new(UInt64Array::from(
                rows.iter()
                    .map(|row| row.submitted_at_micros)
                    .collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                rows.iter()
                    .map(|row| row.code_git_hash.as_str())
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .map_err(|error| integrity(format!("batch Arrow rows failed: {error}")))?;
    write_record_batch_parquet(path, batch_schema(), BATCH_PARQUET_SCHEMA, &record)
}

fn write_batch_commit_parquet(
    path: &Path,
    batch_id: &WarehouseBatchId,
    commit: &WarehouseBatchCommit,
) -> Result<(), PersistenceError> {
    let prior = vec![
        commit
            .expected_prior_namespace_head
            .as_ref()
            .map(|id| id.as_str()),
    ];
    let record = RecordBatch::try_new(
        batch_commit_schema(),
        vec![
            Arc::new(UInt16Array::from(vec![commit.format_version])),
            Arc::new(StringArray::from(vec![batch_id.as_str()])),
            Arc::new(UInt32Array::from(vec![commit.expected_semantic_row_count])),
            Arc::new(StringArray::from(prior)),
            Arc::new(StringArray::from(vec![
                commit.expected_prior_namespace_head_fingerprint.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.current_releases.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.decision_history.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.candidate_aliases.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.publication_order.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.entity_lookup.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.dependency_reverse.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.reachable_artifacts.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.query_roots.deterministic_fingerprint.as_str(),
            ])),
            Arc::new(StringArray::from(vec![
                commit.semantic_batch_digest.as_str(),
            ])),
        ],
    )
    .map_err(|error| integrity(format!("batch-commit Arrow row failed: {error}")))?;
    write_record_batch_parquet(
        path,
        batch_commit_schema(),
        BATCH_COMMIT_PARQUET_SCHEMA,
        &record,
    )
}

fn read_one_parquet_batch(
    path: &Path,
    expected_schema: Arc<Schema>,
    token: &str,
    max_rows: usize,
    max_file_bytes: usize,
) -> Result<RecordBatch, PersistenceError> {
    if max_rows == 0 || max_file_bytes == 0 {
        return Err(PersistenceError::InvalidWarehouseConfig(
            "Parquet decode bounds must be positive".to_string(),
        ));
    }
    let file = open_file(path).map_err(fs_error)?;
    let file_bytes = file.metadata().map_err(fs_error)?.len();
    if file_bytes == 0
        || file_bytes
            > u64::try_from(max_file_bytes).map_err(|_| {
                PersistenceError::LimitExceeded("Parquet file-size bound overflow".into())
            })?
    {
        return Err(PersistenceError::LimitExceeded(
            "Parquet object exceeds its configured physical byte bound".into(),
        ));
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|error| integrity(format!("warehouse Parquet open failed: {error}")))?;
    validate_parquet_metadata(
        builder.metadata().file_metadata().key_value_metadata(),
        token,
    )?;
    let row_count = usize::try_from(builder.metadata().file_metadata().num_rows())
        .map_err(|_| PersistenceError::LimitExceeded("Parquet row count overflow".into()))?;
    if row_count == 0 || row_count > max_rows {
        return Err(PersistenceError::LimitExceeded(
            "Parquet footer row count exceeds its configured decode bound".into(),
        ));
    }
    let mut reader = builder
        .with_batch_size(row_count)
        .build()
        .map_err(|error| integrity(format!("warehouse Parquet reader failed: {error}")))?;
    let batch = reader
        .next()
        .ok_or_else(|| integrity("warehouse Parquet object is empty"))?
        .map_err(|error| integrity(format!("warehouse Parquet read failed: {error}")))?;
    if reader.next().is_some()
        || batch.num_rows() != row_count
        || !parquet_schema_matches(batch.schema().as_ref(), expected_schema.as_ref())
    {
        return Err(integrity("warehouse Parquet schema/cardinality mismatch"));
    }
    Ok(batch)
}

fn read_batch_parquet(
    path: &Path,
    expected_id: &WarehouseBatchId,
    max_rows: usize,
    max_file_bytes: usize,
) -> Result<WarehouseBatch, PersistenceError> {
    let record = read_one_parquet_batch(
        path,
        batch_schema(),
        BATCH_PARQUET_SCHEMA,
        max_rows,
        max_file_bytes,
    )?;
    let strings = |column: usize| -> Result<&StringArray, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("batch string column type mismatch"))
    };
    let u16s = |column: usize| -> Result<&UInt16Array, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| integrity("batch u16 column type mismatch"))
    };
    let u32s = |column: usize| -> Result<&UInt32Array, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("batch u32 column type mismatch"))
    };
    let u64s = |column: usize| -> Result<&UInt64Array, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .ok_or_else(|| integrity("batch u64 column type mismatch"))
    };
    let binaries = |column: usize| -> Result<&BinaryArray, PersistenceError> {
        record
            .column(column)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .ok_or_else(|| integrity("batch binary column type mismatch"))
    };
    let optional = |column: usize, row: usize| -> Result<Option<String>, PersistenceError> {
        let values = strings(column)?;
        Ok((!values.is_null(row)).then(|| values.value(row).to_string()))
    };
    let trigger = WarehouseBatchTrigger::from_tag(u16s(2)?.value(0))?;
    let family_id = WarehouseForeignId::parse(strings(3)?.value(0).to_string())?;
    let expected_prior_namespace_head = optional(4, 0)?.map(WarehouseBatchId::parse).transpose()?;
    let prior_fingerprint = strings(5)?.value(0).to_string();
    let semantic_batch_digest = strings(6)?.value(0).to_string();
    let mut rows = Vec::with_capacity(record.num_rows());
    for row in 0..record.num_rows() {
        if u16s(0)?.value(row) != WAREHOUSE_FORMAT_VERSION
            || strings(1)?.value(row) != expected_id.as_str()
            || u16s(2)?.value(row) != trigger.tag()
            || strings(3)?.value(row) != family_id.as_str()
            || optional(4, row)?
                != expected_prior_namespace_head
                    .as_ref()
                    .map(|id| id.as_str().to_string())
            || strings(5)?.value(row) != prior_fingerprint
            || strings(6)?.value(row) != semantic_batch_digest
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        rows.push(WarehouseRow {
            namespace: strings(7)?.value(row).to_string(),
            entity_kind: WarehouseEntityKind::from_tag(u16s(8)?.value(row))?,
            entity_id: strings(9)?.value(row).to_string(),
            subject_id: strings(10)?.value(row).to_string(),
            family_id: optional(11, row)?,
            cohort_id: optional(12, row)?,
            event_sequence: u64s(13)?.value(row),
            format_version: WAREHOUSE_FORMAT_VERSION,
            semantic_version: strings(14)?.value(row).to_string(),
            payload: binaries(15)?.value(row).to_vec(),
            payload_sha256: strings(16)?.value(row).to_string(),
            source_fingerprint: strings(17)?.value(row).to_string(),
            publication_id: strings(18)?.value(row).to_string(),
            ordinal: u32s(19)?.value(row),
            expected_row_count: u32s(20)?.value(row),
            batch_digest: strings(21)?.value(row).to_string(),
            submitted_at_micros: u64s(22)?.value(row),
            code_git_hash: strings(23)?.value(row).to_string(),
        });
    }
    let batch = WarehouseBatch {
        format_version: WAREHOUSE_FORMAT_VERSION,
        id: expected_id.clone(),
        trigger,
        family_id,
        expected_prior_namespace_head,
        expected_prior_namespace_head_fingerprint: prior_fingerprint,
        semantic_batch_digest,
        rows,
    };
    batch.validate()?;
    Ok(batch)
}

fn read_batch_commit_parquet(
    path: &Path,
    expected_id: &WarehouseBatchId,
    max_file_bytes: usize,
) -> Result<WarehouseBatchCommit, PersistenceError> {
    let record = read_one_parquet_batch(
        path,
        batch_commit_schema(),
        BATCH_COMMIT_PARQUET_SCHEMA,
        1,
        max_file_bytes,
    )?;
    if record.num_rows() != 1 {
        return Err(integrity("batch commit must contain exactly one row"));
    }
    let string = |column: usize| -> Result<&str, PersistenceError> {
        Ok(record
            .column(column)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| integrity("batch-commit string column type mismatch"))?
            .value(0))
    };
    let u16_value = |column: usize| -> Result<u16, PersistenceError> {
        Ok(record
            .column(column)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| integrity("batch-commit u16 column type mismatch"))?
            .value(0))
    };
    let u32_value = |column: usize| -> Result<u32, PersistenceError> {
        Ok(record
            .column(column)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| integrity("batch-commit u32 column type mismatch"))?
            .value(0))
    };
    let prior_column = record
        .column(3)
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| integrity("batch-commit prior column type mismatch"))?;
    let prior = if prior_column.is_null(0) {
        None
    } else {
        Some(WarehouseBatchId::parse(prior_column.value(0).to_string())?)
    };
    if u16_value(0)? != WAREHOUSE_FORMAT_VERSION || string(1)? != expected_id.as_str() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let query_roots = WarehouseQueryRoots {
        current_releases: WarehouseArtifactId::parse(string(5)?.to_string())?,
        decision_history: WarehouseArtifactId::parse(string(6)?.to_string())?,
        candidate_aliases: WarehouseArtifactId::parse(string(7)?.to_string())?,
        publication_order: WarehouseArtifactId::parse(string(8)?.to_string())?,
        entity_lookup: WarehouseArtifactId::parse(string(9)?.to_string())?,
        dependency_reverse: WarehouseArtifactId::parse(string(10)?.to_string())?,
        reachable_artifacts: WarehouseArtifactId::parse(string(11)?.to_string())?,
        deterministic_fingerprint: string(12)?.to_string(),
    };
    query_roots.validate()?;
    Ok(WarehouseBatchCommit {
        format_version: WAREHOUSE_FORMAT_VERSION,
        batch_id: expected_id.clone(),
        expected_semantic_row_count: u32_value(2)?,
        expected_prior_namespace_head: prior,
        expected_prior_namespace_head_fingerprint: string(4)?.to_string(),
        query_roots,
        semantic_batch_digest: string(13)?.to_string(),
    })
}

fn parquet_schema_matches(actual: &Schema, expected: &Schema) -> bool {
    actual.fields().len() == expected.fields().len()
        && actual
            .fields()
            .iter()
            .zip(expected.fields())
            .all(|(actual, expected)| {
                actual.name() == expected.name()
                    && actual.data_type() == expected.data_type()
                    && actual.is_nullable() == expected.is_nullable()
            })
}

fn validate_parquet_metadata(
    metadata: Option<&Vec<KeyValue>>,
    expected_schema: &str,
) -> Result<(), PersistenceError> {
    let metadata = metadata.ok_or_else(|| integrity("Parquet schema metadata is absent"))?;
    let value = |key: &str| {
        metadata
            .iter()
            .find(|entry| entry.key == key)
            .and_then(|entry| entry.value.as_deref())
    };
    if value("alfars.schema") != Some(expected_schema)
        || value("alfars.format_version") != Some("1")
    {
        return Err(integrity("Parquet schema metadata mismatch"));
    }
    Ok(())
}

fn validate_explicit_parquet(path: &Path) -> Result<(), PersistenceError> {
    let file = open_file(path).map_err(fs_error)?;
    #[cfg(windows)]
    let path_guard = file.clone_reader().map_err(fs_error)?;
    let result = (|| {
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| integrity(format!("explicit Parquet open failed: {error}")))?;
        let footer_rows = builder.metadata().file_metadata().num_rows();
        let expected_rows = usize::try_from(footer_rows)
            .map_err(|_| integrity("explicit committed Parquet row count is invalid"))?;
        if expected_rows == 0 {
            return Err(integrity("explicit committed Parquet path is empty"));
        }
        let reader = builder
            .build()
            .map_err(|error| integrity(format!("explicit Parquet reader build failed: {error}")))?;
        let mut total_rows = 0usize;
        for batch in reader {
            let batch = batch
                .map_err(|error| integrity(format!("explicit Parquet read failed: {error}")))?;
            total_rows = total_rows
                .checked_add(batch.num_rows())
                .ok_or_else(|| integrity("explicit Parquet row count overflow"))?;
        }
        if total_rows == 0 || total_rows != expected_rows {
            return Err(integrity(format!(
                "explicit Parquet materialized row count {total_rows} does not match footer count {expected_rows}"
            )));
        }
        Ok(())
    })();
    #[cfg(windows)]
    path_guard.sync_parent()?;
    result
}

fn validate_prepared_object(object: &PreparedObject) -> Result<(), PersistenceError> {
    validate_sha256_hex(&object.file_sha256, "prepared object file hash")?;
    let actual_path = if object.staged_path.exists() {
        &object.staged_path
    } else if object.final_path.exists() {
        &object.final_path
    } else {
        return Err(integrity("prepared object is missing"));
    };
    if object.byte_len == 0 {
        return Err(integrity("prepared object is missing or empty"));
    }
    #[cfg(windows)]
    windows::validate_binding(object, actual_path)?;
    let metadata = open_file(actual_path)
        .map_err(fs_error)?
        .metadata()
        .map_err(fs_error)?;
    if metadata.len() != object.byte_len || sha256_file(actual_path)? != object.file_sha256 {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

fn prepared_artifact_fingerprint(
    root: &Path,
    namespace: &str,
    attempt: &str,
    manifest: &WarehouseArtifactManifest,
    first_writer: &ArtifactWriteContext,
    object: &PreparedObject,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.prepared-artifact\0");
    canonical.string(path_text(root)?)?;
    canonical.string(namespace)?;
    canonical.string(attempt)?;
    canonical.string(manifest.id.as_str())?;
    canonical.string(&manifest.source_fingerprint)?;
    canonical.u64(first_writer.attempted_at_micros);
    canonical.string(&first_writer.code_git_hash)?;
    canonical.string(&object.file_sha256)?;
    canonical.u64(object.byte_len);
    canonical.string(path_text(&object.final_path)?)?;
    Ok(hex_digest(canonical.finish()))
}

#[allow(clippy::too_many_arguments)]
fn prepared_batch_fingerprint(
    root: &Path,
    namespace: &str,
    attempt: &str,
    batch: &WarehouseBatch,
    successor: &NamespaceHeadRecord,
    artifacts: &[PreparedObject],
    batch_object: &PreparedObject,
    manifest_object: &PreparedObject,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.prepared-warehouse-batch\0");
    canonical.string(path_text(root)?)?;
    canonical.string(namespace)?;
    canonical.string(attempt)?;
    canonical.string(batch.id.as_str())?;
    canonical.string(&successor.deterministic_fingerprint)?;
    canonical.len(artifacts.len())?;
    for object in artifacts {
        canonical.string(&object.file_sha256)?;
        canonical.u64(object.byte_len);
        canonical.string(path_text(&object.final_path)?)?;
    }
    for object in [batch_object, manifest_object] {
        canonical.string(&object.file_sha256)?;
        canonical.u64(object.byte_len);
        canonical.string(path_text(&object.final_path)?)?;
    }
    Ok(hex_digest(canonical.finish()))
}

#[cfg(not(windows))]
fn promote_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    let parent = object
        .final_path
        .parent()
        .ok_or_else(|| integrity("final object has no parent"))?;
    create_dirs(parent).map_err(fs_error)?;
    if object.final_path.exists() {
        if fs::metadata(&object.final_path).map_err(fs_error)?.len() != object.byte_len
            || sha256_file(&object.final_path)? != object.file_sha256
        {
            return Err(PersistenceError::Collision(
                "content-addressed path contains different bytes".to_string(),
            ));
        }
        return Ok(());
    }
    validate_prepared_object(object)?;
    fs::rename(&object.staged_path, &object.final_path).map_err(fs_error)?;
    let metadata = fs::metadata(&object.final_path).map_err(fs_error)?;
    if metadata.len() != object.byte_len || sha256_file(&object.final_path)? != object.file_sha256 {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

/// Promote an object whose complete bytes and SHA-256 were verified by
/// `validate_prepared_batch` immediately before acquiring the sole writer
/// lock. The critical section performs only bounded metadata checks, rename,
/// directory fsync, and head CAS; it never rereads a large artifact body.
#[cfg(not(windows))]
fn promote_prevalidated_immutable(object: &PreparedObject) -> Result<(), PersistenceError> {
    let parent = object
        .final_path
        .parent()
        .ok_or_else(|| integrity("final object has no parent"))?;
    create_dirs(parent).map_err(fs_error)?;
    if object.final_path.exists() {
        if fs::metadata(&object.final_path).map_err(fs_error)?.len() != object.byte_len {
            return Err(PersistenceError::Collision(
                "content-addressed path changed after prevalidation".to_string(),
            ));
        }
        return Ok(());
    }
    let staged = fs::metadata(&object.staged_path).map_err(fs_error)?;
    if staged.len() != object.byte_len {
        return Err(PersistenceError::FingerprintMismatch);
    }
    fs::rename(&object.staged_path, &object.final_path).map_err(fs_error)?;
    if fs::metadata(&object.final_path).map_err(fs_error)?.len() != object.byte_len {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), PersistenceError> {
    let parent = path
        .parent()
        .ok_or_else(|| integrity("atomic file has no parent"))?;
    create_dirs(parent).map_err(fs_error)?;
    let temporary = parent.join(format!(
        ".{}.{}.tmp",
        path.file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| integrity("atomic filename is not UTF-8"))?,
        uuid::Uuid::new_v4()
    ));
    let mut file = create_file(&temporary).map_err(fs_error)?;
    file.write_all(bytes).map_err(fs_error)?;
    file.sync_all().map_err(fs_error)?;
    drop(file);
    fs::rename(&temporary, path).map_err(fs_error)
}

#[cfg(target_os = "linux")]
fn reconcile_reserved_temp_at(
    heads_fd: &std::os::fd::OwnedFd,
    name: &str,
) -> Result<(), PersistenceError> {
    if !matches!(
        name,
        ".publication-generation.tmp" | ".namespace-head.tmp" | ".head.tmp"
    ) {
        return Err(integrity("unknown reserved head temp name"));
    }
    let stat = match rustix::fs::statat(heads_fd, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(error) if error == rustix::io::Errno::NOENT => return Ok(()),
        Err(error) => return Err(rustix_error(error)),
    };
    let file_type = rustix::fs::FileType::from_raw_mode(stat.st_mode);
    if file_type != rustix::fs::FileType::RegularFile && file_type != rustix::fs::FileType::Symlink
    {
        return Err(integrity("reserved head temp has a foreign file type"));
    }
    if file_type == rustix::fs::FileType::RegularFile && stat.st_nlink != 1 {
        return Err(integrity(
            "reserved head temp is hard-linked to another inode name",
        ));
    }
    // unlinkat removes the directory entry itself and never follows a symlink.
    // A concurrent type swap can therefore make this call fail, but cannot
    // redirect cleanup outside the held heads-directory descriptor.
    rustix::fs::unlinkat(heads_fd, name, rustix::fs::AtFlags::empty()).map_err(rustix_error)
}

#[cfg(target_os = "linux")]
fn remove_maintenance_attempt_nofollow(path: &Path) -> Result<(), PersistenceError> {
    let root = path
        .parent()
        .ok_or_else(|| integrity("maintenance attempt has no owner root"))?;
    let attempt = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| integrity("maintenance attempt name is not UTF-8"))?;
    cleanup_maintenance_attempts_nofollow(root, Some(attempt))
}

#[cfg(target_os = "linux")]
fn cleanup_maintenance_attempts_nofollow(
    root: &Path,
    only_attempt: Option<&str>,
) -> Result<(), PersistenceError> {
    let root_fd = open_directory_nofollow(root)?;
    let attempts = if let Some(attempt) = only_attempt {
        validate_maintenance_attempt_name(attempt)?;
        match inspect_maintenance_attempt(&root_fd, attempt) {
            Ok(files) => vec![(attempt.to_string(), files)],
            Err(PersistenceError::NotFound) => return Ok(()),
            Err(error) => return Err(error),
        }
    } else {
        let mut attempts = Vec::new();
        let mut directory = rustix::fs::Dir::read_from(&root_fd).map_err(rustix_error)?;
        for entry in &mut directory {
            let entry = entry.map_err(rustix_error)?;
            let name = entry
                .file_name()
                .to_str()
                .map_err(|_| integrity("maintenance entry name is not UTF-8"))?;
            if name == "." || name == ".." {
                continue;
            }
            validate_maintenance_attempt_name(name)?;
            attempts.push((
                name.to_string(),
                inspect_maintenance_attempt(&root_fd, name)?,
            ));
        }
        attempts.sort_by(|left, right| left.0.cmp(&right.0));
        attempts
    };

    // Validation above is deliberately complete before the first unlink.
    // Re-open each directory by descriptor and revalidate its closed contents
    // immediately before deleting names relative to that descriptor.
    for (attempt, expected_files) in attempts {
        let actual_files = inspect_maintenance_attempt(&root_fd, &attempt)?;
        if actual_files != expected_files {
            return Err(integrity(
                "maintenance attempt changed after closed-shape validation",
            ));
        }
        let attempt_fd = rustix::fs::openat(
            &root_fd,
            attempt.as_str(),
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::DIRECTORY
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .map_err(rustix_error)?;
        for file in &expected_files {
            validate_maintenance_regular_file(&attempt_fd, file)?;
            rustix::fs::unlinkat(&attempt_fd, file.as_str(), rustix::fs::AtFlags::empty())
                .map_err(rustix_error)?;
        }
        rustix::fs::fsync(&attempt_fd).map_err(rustix_error)?;
        drop(attempt_fd);
        rustix::fs::unlinkat(&root_fd, attempt.as_str(), rustix::fs::AtFlags::REMOVEDIR)
            .map_err(rustix_error)?;
    }
    rustix::fs::fsync(&root_fd).map_err(rustix_error)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn remove_maintenance_attempt_nofollow(_: &Path) -> Result<(), PersistenceError> {
    Err(unsupported_factor_warehouse_filesystem())
}

#[cfg(not(any(target_os = "linux", windows)))]
fn cleanup_maintenance_attempts_nofollow(
    _: &Path,
    _: Option<&str>,
) -> Result<(), PersistenceError> {
    Err(unsupported_factor_warehouse_filesystem())
}

#[cfg(target_os = "linux")]
fn open_directory_nofollow(path: &Path) -> Result<std::os::fd::OwnedFd, PersistenceError> {
    rustix::fs::openat(
        rustix::fs::CWD,
        path,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::DIRECTORY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(rustix_error)
}

#[cfg(target_os = "linux")]
fn inspect_maintenance_attempt(
    root_fd: &std::os::fd::OwnedFd,
    attempt: &str,
) -> Result<Vec<String>, PersistenceError> {
    let stat = match rustix::fs::statat(root_fd, attempt, rustix::fs::AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => stat,
        Err(error) if error == rustix::io::Errno::NOENT => {
            return Err(PersistenceError::NotFound);
        }
        Err(error) => return Err(rustix_error(error)),
    };
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::Directory {
        return Err(integrity("maintenance attempt is not an owner directory"));
    }
    let attempt_fd = rustix::fs::openat(
        root_fd,
        attempt,
        rustix::fs::OFlags::RDONLY
            | rustix::fs::OFlags::DIRECTORY
            | rustix::fs::OFlags::NOFOLLOW
            | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .map_err(rustix_error)?;
    let mut files = Vec::new();
    let mut directory = rustix::fs::Dir::read_from(&attempt_fd).map_err(rustix_error)?;
    for entry in &mut directory {
        let entry = entry.map_err(rustix_error)?;
        let name = entry
            .file_name()
            .to_str()
            .map_err(|_| integrity("maintenance file name is not UTF-8"))?;
        if name == "." || name == ".." {
            continue;
        }
        validate_maintenance_file_name(name)?;
        validate_maintenance_regular_file(&attempt_fd, name)?;
        files.push(name.to_string());
    }
    files.sort();
    Ok(files)
}

#[cfg(target_os = "linux")]
fn validate_maintenance_regular_file(
    attempt_fd: &std::os::fd::OwnedFd,
    name: &str,
) -> Result<(), PersistenceError> {
    let stat = rustix::fs::statat(attempt_fd, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
        .map_err(rustix_error)?;
    if rustix::fs::FileType::from_raw_mode(stat.st_mode) != rustix::fs::FileType::RegularFile
        || stat.st_nlink != 1
    {
        return Err(integrity(
            "maintenance file is not a single-link owner regular file",
        ));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn validate_maintenance_attempt_name(name: &str) -> Result<(), PersistenceError> {
    let uuid = name
        .strip_prefix("audit-")
        .ok_or_else(|| integrity("maintenance staging contains a foreign attempt name"))?;
    let parsed = uuid::Uuid::parse_str(uuid)
        .map_err(|_| integrity("maintenance attempt UUID is invalid"))?;
    if parsed.hyphenated().to_string() != uuid {
        return Err(integrity("maintenance attempt UUID is not canonical"));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn validate_maintenance_file_name(name: &str) -> Result<(), PersistenceError> {
    if name == "snapshot.parquet" {
        return Ok(());
    }
    const PREFIXES: [&str; 7] = [
        "heads",
        "reachable-ordinary",
        "reachable-query",
        "reachable-batch",
        "physical-ordinary",
        "physical-query",
        "physical-batch",
    ];
    let valid = PREFIXES.iter().any(|prefix| {
        let Some(suffix) = name.strip_prefix(&format!("{prefix}-")) else {
            return false;
        };
        suffix == "empty.run"
            || suffix
                .strip_suffix(".run")
                .is_some_and(|digits| bounded_decimal(digits, 8))
            || suffix
                .strip_prefix("merge-")
                .and_then(|body| body.strip_suffix(".run"))
                .and_then(|body| body.split_once('-'))
                .is_some_and(|(generation, group)| {
                    bounded_decimal(generation, 4) && bounded_decimal(group, 8)
                })
    });
    if !valid {
        return Err(integrity(
            "maintenance attempt contains a foreign file name",
        ));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", windows))]
fn bounded_decimal(value: &str, minimum_width: usize) -> bool {
    (minimum_width..=20).contains(&value.len())
        && value.bytes().all(|byte| byte.is_ascii_digit())
        && value.parse::<u64>().is_ok()
}

fn sync_dir(path: &Path) -> Result<(), PersistenceError> {
    alfars_core::fs_util::corpus_fs::sync_directory(path).map_err(fs_error)
}

fn sha256_file(path: &Path) -> Result<String, PersistenceError> {
    let mut file = open_file(path).map_err(fs_error)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(fs_error)?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(hex_digest(hash.finalize().into()))
}

fn content_path(root: &Path, id: &str) -> PathBuf {
    root.join(&id[..2]).join(format!("{id}.parquet"))
}

fn is_query_index_artifact(kind: &str) -> bool {
    kind.starts_with("family-query-index-node")
}

fn operational_attempt(
    kind: &str,
    id: &str,
    context: &ArtifactWriteContext,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.warehouse-operational-attempt\0");
    canonical.string(kind)?;
    canonical.string(id)?;
    canonical.u64(context.attempted_at_micros);
    canonical.string(&context.code_git_hash)?;
    canonical.string(&uuid::Uuid::new_v4().to_string())?;
    Ok(hex_digest(canonical.finish()))
}

fn path_text(path: &Path) -> Result<&str, PersistenceError> {
    path.to_str()
        .ok_or_else(|| integrity("warehouse path is not UTF-8"))
}

fn fs_error(error: io::Error) -> PersistenceError {
    PersistenceError::Internal(format!("factor warehouse filesystem: {error}"))
}

#[cfg(not(any(target_os = "linux", windows)))]
fn unsupported_factor_warehouse_filesystem() -> PersistenceError {
    PersistenceError::UnsupportedFilesystem("CR-075 supports one Linux host only".to_string())
}

#[cfg(target_os = "linux")]
fn rustix_error(error: rustix::io::Errno) -> PersistenceError {
    fs_error(io::Error::from_raw_os_error(error.raw_os_error()))
}

#[cfg(target_os = "linux")]
fn preflight_root_before_creation(root: &Path) -> Result<(), PersistenceError> {
    let mut cursor = PathBuf::from("/");
    let mut nearest_existing = cursor.clone();
    for component in root.components() {
        if component == Component::RootDir {
            continue;
        }
        cursor.push(component.as_os_str());
        match fs::symlink_metadata(&cursor) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(PersistenceError::UnsupportedFilesystem(
                        "warehouse root must not traverse symbolic links".to_string(),
                    ));
                }
                if !metadata.is_dir() {
                    return Err(PersistenceError::UnsupportedFilesystem(
                        "warehouse root ancestor is not a directory".to_string(),
                    ));
                }
                nearest_existing = cursor.clone();
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => break,
            Err(error) => return Err(fs_error(error)),
        }
    }
    validate_local_filesystem(&nearest_existing)
}

fn validate_owned_path(root: &Path, path: &Path) -> Result<(), PersistenceError> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| integrity("warehouse-owned path escapes its canonical root"))?;
    let root_metadata = fs::symlink_metadata(root).map_err(fs_error)?;
    if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
        return Err(PersistenceError::UnsupportedFilesystem(
            "warehouse root is not a real directory".to_string(),
        ));
    }
    let mut cursor = root.to_path_buf();
    let components = relative.components().collect::<Vec<_>>();
    for (index, component) in components.iter().enumerate() {
        let Component::Normal(name) = component else {
            return Err(integrity(
                "warehouse-owned path contains a non-normal component",
            ));
        };
        cursor.push(name);
        match fs::symlink_metadata(&cursor) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(PersistenceError::UnsupportedFilesystem(format!(
                        "warehouse-owned path traverses a symbolic link: {}",
                        cursor.display()
                    )));
                }
                if index + 1 != components.len() && !metadata.is_dir() {
                    return Err(PersistenceError::UnsupportedFilesystem(format!(
                        "warehouse-owned path parent is not a directory: {}",
                        cursor.display()
                    )));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(fs_error(error)),
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn validate_owned_directory(root: &Path, path: &Path) -> Result<(), PersistenceError> {
    validate_owned_path(root, path)?;
    let metadata = fs::symlink_metadata(path).map_err(fs_error)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(PersistenceError::UnsupportedFilesystem(format!(
            "warehouse-owned directory is not a real directory: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn validate_local_filesystem(root: &Path) -> Result<(), PersistenceError> {
    let output = std::process::Command::new("stat")
        .args(["-f", "-c", "%T"])
        .arg(root)
        .output()
        .map_err(fs_error)?;
    if !output.status.success() {
        return Err(PersistenceError::UnsupportedFilesystem(
            "filesystem type preflight failed".to_string(),
        ));
    }
    let filesystem = std::str::from_utf8(&output.stdout)
        .map_err(|_| integrity("filesystem type is not UTF-8"))?
        .trim()
        .to_ascii_lowercase();
    if filesystem.is_empty()
        || [
            "nfs", "cifs", "smb", "sshfs", "ceph", "lustre", "gpfs", "gluster",
        ]
        .iter()
        .any(|network| filesystem.contains(network))
    {
        return Err(PersistenceError::UnsupportedFilesystem(format!(
            "{filesystem} is outside the one-host local-filesystem contract"
        )));
    }
    Ok(())
}

fn validate_query(
    query: &WarehouseQuery,
    config: &FactorWarehouseConfig,
) -> Result<(), PersistenceError> {
    if query.limit == 0 || query.limit > config.max_query_rows {
        return Err(PersistenceError::LimitExceeded(
            "query limit is outside the configured bound".to_string(),
        ));
    }
    for (value, name) in [
        (query.entity_id.as_deref(), "entity id"),
        (query.subject_id.as_deref(), "subject id"),
        (query.family_id.as_deref(), "family id"),
        (query.cohort_id.as_deref(), "cohort id"),
    ] {
        if let Some(value) = value {
            validate_sha256_hex(value, name)?;
        }
    }
    if query.entity_id.is_some() && query.subject_id.is_some() {
        return Err(integrity(
            "entity_id and subject_id query filters are mutually exclusive",
        ));
    }
    Ok(())
}

fn selected_generic_root<'a>(
    query: &WarehouseQuery,
    head: &'a NamespaceHeadRecord,
) -> Result<(FamilyQueryIndexKind, &'a WarehouseArtifactId), PersistenceError> {
    if query.entity_id.is_some() && query.subject_id.is_some() {
        return Err(integrity(
            "entity_id and subject_id query filters are mutually exclusive",
        ));
    }
    Ok(if query.entity_id.is_some() {
        (
            FamilyQueryIndexKind::EntityLookup,
            &head.query_roots.entity_lookup,
        )
    } else if query.subject_id.is_some() {
        (
            FamilyQueryIndexKind::DependencyReverse,
            &head.query_roots.dependency_reverse,
        )
    } else {
        (
            FamilyQueryIndexKind::PublicationOrder,
            &head.query_roots.publication_order,
        )
    })
}

fn warehouse_query_fingerprint(
    query: &WarehouseQuery,
    namespace: &str,
    head: &NamespaceHeadRecord,
    kind: FamilyQueryIndexKind,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.warehouse-query-cursor\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.string(namespace)?;
    canonical.u16(kind.tag());
    match query.entity_kind {
        Some(entity_kind) => {
            canonical.u8(1);
            canonical.u16(entity_kind.tag());
        }
        None => canonical.u8(0),
    }
    canonical.option_string(query.entity_id.as_deref())?;
    canonical.option_string(query.subject_id.as_deref())?;
    canonical.option_string(query.family_id.as_deref())?;
    canonical.option_string(query.cohort_id.as_deref())?;
    canonical.string(&head.deterministic_fingerprint)?;
    Ok(hex_digest(canonical.finish()))
}

fn row_matches_query(row: &WarehouseRow, query: &WarehouseQuery) -> Result<bool, PersistenceError> {
    row.validate_published()?;
    Ok(query.entity_kind.is_none_or(|kind| row.entity_kind == kind)
        && query
            .entity_id
            .as_deref()
            .is_none_or(|id| row.entity_id == id)
        && query
            .subject_id
            .as_deref()
            .is_none_or(|id| row.subject_id == id)
        && query
            .family_id
            .as_deref()
            .is_none_or(|id| row.family_id.as_deref() == Some(id))
        && query
            .cohort_id
            .as_deref()
            .is_none_or(|id| row.cohort_id.as_deref() == Some(id)))
}

fn row_query_key(row: &WarehouseRow, query: &WarehouseQuery) -> Vec<u8> {
    let mut key = Vec::new();
    if query.entity_id.is_some() {
        key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
        key.extend_from_slice(row.entity_id.as_bytes());
        key.extend_from_slice(row.publication_id.as_bytes());
        key.extend_from_slice(&row.ordinal.to_be_bytes());
    } else if query.subject_id.is_some() {
        key.extend_from_slice(row.subject_id.as_bytes());
        key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
        key.extend_from_slice(row.entity_id.as_bytes());
        key.extend_from_slice(row.publication_id.as_bytes());
        key.extend_from_slice(&row.ordinal.to_be_bytes());
    } else {
        key.extend_from_slice(row.publication_id.as_bytes());
        key.extend_from_slice(&row.ordinal.to_be_bytes());
        key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
        key.extend_from_slice(row.entity_id.as_bytes());
        key.extend_from_slice(&row.event_sequence.to_be_bytes());
    }
    key
}

impl WarehouseCursor {
    fn key(&self) -> Vec<u8> {
        match &self.inner {
            WarehouseCursorInner::Publication {
                publication_id,
                ordinal,
                entity_kind,
                entity_id,
                event_sequence,
                ..
            } => {
                let mut key = publication_id.as_bytes().to_vec();
                key.extend_from_slice(&ordinal.to_be_bytes());
                key.extend_from_slice(&entity_kind.tag().to_be_bytes());
                key.extend_from_slice(entity_id.as_bytes());
                key.extend_from_slice(&event_sequence.to_be_bytes());
                key
            }
            WarehouseCursorInner::DependencyReverse {
                subject_id,
                entity_kind,
                entity_id,
                publication_id,
                ordinal,
                ..
            } => {
                let mut key = subject_id.as_bytes().to_vec();
                key.extend_from_slice(&entity_kind.tag().to_be_bytes());
                key.extend_from_slice(entity_id.as_bytes());
                key.extend_from_slice(publication_id.as_bytes());
                key.extend_from_slice(&ordinal.to_be_bytes());
                key
            }
            WarehouseCursorInner::EntityLookup {
                entity_kind,
                entity_id,
                publication_id,
                ordinal,
                ..
            } => {
                let mut key = entity_kind.tag().to_be_bytes().to_vec();
                key.extend_from_slice(entity_id.as_bytes());
                key.extend_from_slice(publication_id.as_bytes());
                key.extend_from_slice(&ordinal.to_be_bytes());
                key
            }
        }
    }

    fn kind(&self) -> FamilyQueryIndexKind {
        match &self.inner {
            WarehouseCursorInner::Publication { .. } => FamilyQueryIndexKind::PublicationOrder,
            WarehouseCursorInner::DependencyReverse { .. } => {
                FamilyQueryIndexKind::DependencyReverse
            }
            WarehouseCursorInner::EntityLookup { .. } => FamilyQueryIndexKind::EntityLookup,
        }
    }

    fn query_fingerprint(&self) -> &str {
        match &self.inner {
            WarehouseCursorInner::Publication {
                query_fingerprint, ..
            }
            | WarehouseCursorInner::DependencyReverse {
                query_fingerprint, ..
            }
            | WarehouseCursorInner::EntityLookup {
                query_fingerprint, ..
            } => query_fingerprint,
        }
    }
}

fn cursor_for_row(
    row: &WarehouseRow,
    query: &WarehouseQuery,
    query_fingerprint: String,
) -> WarehouseCursor {
    if query.entity_id.is_some() {
        WarehouseCursor {
            inner: WarehouseCursorInner::EntityLookup {
                query_fingerprint,
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                publication_id: row.publication_id.clone(),
                ordinal: row.ordinal,
            },
        }
    } else if query.subject_id.is_some() {
        WarehouseCursor {
            inner: WarehouseCursorInner::DependencyReverse {
                query_fingerprint,
                subject_id: row.subject_id.clone(),
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                publication_id: row.publication_id.clone(),
                ordinal: row.ordinal,
            },
        }
    } else {
        WarehouseCursor {
            inner: WarehouseCursorInner::Publication {
                query_fingerprint,
                publication_id: row.publication_id.clone(),
                ordinal: row.ordinal,
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                event_sequence: row.event_sequence,
            },
        }
    }
}

fn query_family_index_root(
    store: &FactorWarehouseStore,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    query_fingerprint: &str,
    after: Option<&FamilyQueryIndexCursor>,
    limit: usize,
) -> Result<FamilyQueryIndexPage, PersistenceError> {
    if limit == 0 || limit > store.inner.config.max_query_rows {
        return Err(PersistenceError::LimitExceeded(
            "query-index limit is outside the configured bound".to_string(),
        ));
    }
    if let Some(cursor) = after {
        if cursor.inner.kind != kind || cursor.inner.query_fingerprint != query_fingerprint {
            return Err(integrity(
                "query-index cursor does not bind the exact family, kind, and head",
            ));
        }
        validate_query_index_key(kind, &cursor.inner.exclusive_key)?;
    }
    query_family_index_root_after_key(
        store,
        root,
        kind,
        query_fingerprint,
        after.map(|cursor| cursor.inner.exclusive_key.as_slice()),
        limit,
    )
}

fn query_family_index_root_after_key(
    store: &FactorWarehouseStore,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    query_fingerprint: &str,
    exclusive_key: Option<&[u8]>,
    limit: usize,
) -> Result<FamilyQueryIndexPage, PersistenceError> {
    if limit == 0 || limit > store.inner.config.max_query_rows {
        return Err(PersistenceError::LimitExceeded(
            "query-index limit is outside the configured bound".to_string(),
        ));
    }
    let wanted = limit.saturating_add(1);
    let mut entries = Vec::with_capacity(wanted);
    collect_query_index_entries(store, root, kind, exclusive_key, wanted, &mut entries)?;
    let next = if entries.len() > limit {
        entries.truncate(limit);
        entries.last().map(|entry| FamilyQueryIndexCursor {
            inner: FamilyQueryIndexCursorInner {
                query_fingerprint: query_fingerprint.to_string(),
                kind,
                exclusive_key: entry.key.clone(),
            },
        })
    } else {
        None
    };
    for entry in &entries {
        validate_family_index_reference(store, kind, &entry.key, &entry.value, None)?;
    }
    Ok(FamilyQueryIndexPage { entries, next })
}

fn family_query_fingerprint(
    namespace: &str,
    family_id: &WarehouseForeignId,
    kind: FamilyQueryIndexKind,
    head_fingerprint: &str,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.family-query-index-cursor\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.string(namespace)?;
    canonical.string(family_id.as_str())?;
    canonical.u16(kind.tag());
    canonical.string(head_fingerprint)?;
    Ok(hex_digest(canonical.finish()))
}

fn collect_query_index_leaf_ids(
    store: &FactorWarehouseStore,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    after: Option<&[u8]>,
    wanted: usize,
    candidate_count: &mut usize,
    out: &mut Vec<WarehouseArtifactId>,
) -> Result<(), PersistenceError> {
    if *candidate_count >= wanted {
        return Ok(());
    }
    let node = read_committed_query_node(store, id, kind)?;
    if node.level == 0 {
        let start = after.map_or(0, |key| {
            node.ordered_keys
                .partition_point(|candidate| candidate.as_slice() <= key)
        });
        let available = node.ordered_keys.len().saturating_sub(start);
        if available > 0 {
            out.push(id.clone());
            *candidate_count = candidate_count.saturating_add(available);
        }
        return Ok(());
    }
    let start = after.map_or(0, |key| {
        node.ordered_keys
            .partition_point(|separator| key >= separator.as_slice())
    });
    for child in node.ordered_children.iter().skip(start) {
        collect_query_index_leaf_ids(store, child, kind, after, wanted, candidate_count, out)?;
        if *candidate_count >= wanted {
            break;
        }
    }
    Ok(())
}

fn parquet_read_query_leaf(
    path: &Path,
    after: Option<&[u8]>,
    limit: usize,
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    #[cfg(test)]
    QUERY_READ_STATS.with_borrow_mut(|stats| {
        stats.parquet_leaf_calls += 1;
        stats.parquet_leaf_requested_rows += limit;
    });
    let file = open_file(path).map_err(fs_error)?;
    #[cfg(windows)]
    let path_guard = file.clone_reader().map_err(fs_error)?;
    let result = (|| {
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|error| integrity(format!("Parquet query-index open failed: {error}")))?;
        let schema = builder.schema();
        let row_kind_idx = schema
            .index_of("row_kind")
            .map_err(|error| integrity(format!("Parquet query-index missing row_kind: {error}")))?;
        let key_idx = schema
            .index_of("key")
            .map_err(|error| integrity(format!("Parquet query-index missing key: {error}")))?;
        let value_idx = schema
            .index_of("value")
            .map_err(|error| integrity(format!("Parquet query-index missing value: {error}")))?;
        let mask =
            ProjectionMask::roots(builder.parquet_schema(), [row_kind_idx, key_idx, value_idx]);
        let reader = builder.with_projection(mask).build().map_err(|error| {
            integrity(format!("Parquet query-index reader build failed: {error}"))
        })?;

        fn string_value(array: &dyn Array, row: usize) -> Result<&str, PersistenceError> {
            if array.is_null(row) {
                return Err(integrity("Parquet query-index row_kind contains nulls"));
            }
            if let Some(array) = array.as_any().downcast_ref::<StringArray>() {
                return Ok(array.value(row));
            }
            if let Some(array) = array.as_any().downcast_ref::<StringViewArray>() {
                return Ok(array.value(row));
            }
            Err(integrity(format!(
                "Parquet query-index string type mismatch: {:?}",
                array.data_type()
            )))
        }
        fn binary_value(array: &dyn Array, row: usize) -> Result<Vec<u8>, PersistenceError> {
            if array.is_null(row) {
                return Err(integrity("Parquet query-index result contains nulls"));
            }
            if let Some(array) = array.as_any().downcast_ref::<BinaryArray>() {
                return Ok(array.value(row).to_vec());
            }
            if let Some(array) = array.as_any().downcast_ref::<BinaryViewArray>() {
                return Ok(array.value(row).to_vec());
            }
            Err(integrity(format!(
                "Parquet query-index binary type mismatch: {:?}",
                array.data_type()
            )))
        }

        let mut entries = Vec::new();
        for batch in reader {
            let batch = batch
                .map_err(|error| integrity(format!("Parquet query-index read failed: {error}")))?;
            if batch.num_columns() != 3 {
                return Err(integrity(
                    "Parquet query-index projected batch has unexpected column count",
                ));
            }
            let batch_schema = batch.schema();
            let rk_col = batch_schema.index_of("row_kind").map_err(|error| {
                integrity(format!(
                    "Parquet query-index projected row_kind missing: {error}"
                ))
            })?;
            let key_col = batch_schema.index_of("key").map_err(|error| {
                integrity(format!(
                    "Parquet query-index projected key missing: {error}"
                ))
            })?;
            let val_col = batch_schema.index_of("value").map_err(|error| {
                integrity(format!(
                    "Parquet query-index projected value missing: {error}"
                ))
            })?;
            let row_kinds = batch.column(rk_col);
            let keys = batch.column(key_col);
            let values = batch.column(val_col);
            for row in 0..batch.num_rows() {
                if string_value(row_kinds.as_ref(), row)? != "leaf" {
                    continue;
                }
                let key = binary_value(keys.as_ref(), row)?;
                let value = binary_value(values.as_ref(), row)?;
                if let Some(after_key) = after
                    && key.as_slice() <= after_key
                {
                    continue;
                }
                entries.push(FamilyQueryIndexEntry { key, value });
            }
        }
        entries.sort_by(|left, right| left.key.cmp(&right.key));
        entries.truncate(limit);
        if entries.len() > limit {
            return Err(integrity("Parquet query-index result exceeds its bound"));
        }
        Ok(entries)
    })();
    #[cfg(windows)]
    path_guard.sync_parent()?;
    #[cfg(test)]
    if let Ok(entries) = &result {
        QUERY_READ_STATS.with_borrow_mut(|stats| {
            stats.parquet_leaf_returned_rows += entries.len();
        });
    }
    result
}

fn collect_generic_query_entries_parquet(
    store: &FactorWarehouseStore,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    after: Option<&[u8]>,
    wanted: usize,
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    #[cfg(test)]
    QUERY_READ_STATS.with_borrow_mut(|stats| {
        stats.generic_query_calls += 1;
        stats.generic_query_requested_rows += wanted;
    });
    if !matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        return Err(integrity("Parquet generic query selected a non-row index"));
    }
    let mut candidate_count = 0usize;
    let mut leaves = Vec::new();
    collect_query_index_leaf_ids(
        store,
        root,
        kind,
        after,
        wanted,
        &mut candidate_count,
        &mut leaves,
    )?;
    let mut entries = Vec::with_capacity(wanted.min(candidate_count));
    for leaf in leaves {
        let path = store.artifact_path(&leaf, &format!("family-query-index-node-{}", kind.tag()));
        let remaining = wanted.saturating_sub(entries.len());
        entries.extend(parquet_read_query_leaf(&path, after, remaining)?);
        if entries.len() == wanted {
            break;
        }
    }
    if entries.len() > wanted || entries.windows(2).any(|pair| pair[0].key >= pair[1].key) {
        return Err(integrity(
            "Parquet query-index rows are unbounded, duplicate, or unordered",
        ));
    }
    for entry in &entries {
        validate_query_index_key(kind, &entry.key)?;
        validate_query_index_value(kind, &entry.value)?;
    }
    #[cfg(test)]
    QUERY_READ_STATS.with_borrow_mut(|stats| {
        stats.generic_query_returned_rows += entries.len();
    });
    Ok(entries)
}

fn collect_query_index_entries(
    store: &FactorWarehouseStore,
    id: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    after: Option<&[u8]>,
    wanted: usize,
    out: &mut Vec<FamilyQueryIndexEntry>,
) -> Result<(), PersistenceError> {
    if out.len() >= wanted {
        return Ok(());
    }
    let node = read_committed_query_node(store, id, kind)?;
    if node.level == 0 {
        let start = after.map_or(0, |key| {
            node.ordered_keys
                .partition_point(|candidate| candidate.as_slice() <= key)
        });
        for (key, value) in node
            .ordered_keys
            .iter()
            .zip(&node.ordered_values)
            .skip(start)
        {
            if out.len() == wanted {
                break;
            }
            out.push(FamilyQueryIndexEntry {
                key: key.clone(),
                value: value.clone(),
            });
        }
        return Ok(());
    }
    let start = after.map_or(0, |key| {
        node.ordered_keys
            .partition_point(|separator| key >= separator.as_slice())
    });
    for (index, child) in node.ordered_children.iter().enumerate().skip(start) {
        collect_query_index_entries(
            store,
            child,
            kind,
            if index == start { after } else { None },
            wanted,
            out,
        )?;
        if out.len() == wanted {
            break;
        }
    }
    Ok(())
}

fn lookup_query_index_entry(
    store: &FactorWarehouseStore,
    root: &WarehouseArtifactId,
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<Option<Vec<u8>>, PersistenceError> {
    validate_query_index_key(kind, key)?;
    let mut current = root.clone();
    loop {
        let node = read_committed_query_node(store, &current, kind)?;
        if node.level == 0 {
            return Ok(node
                .ordered_keys
                .binary_search_by(|candidate| candidate.as_slice().cmp(key))
                .ok()
                .map(|index| node.ordered_values[index].clone()));
        }
        let child_index = node
            .ordered_keys
            .partition_point(|separator| key >= separator.as_slice());
        current = node
            .ordered_children
            .get(child_index)
            .cloned()
            .ok_or_else(|| integrity("query-index branch child is missing"))?;
    }
}

struct ArtifactPlan {
    total_bytes: u64,
    complete_hash: String,
    chunk_hashes: Vec<String>,
}

struct ArtifactPlanningSink {
    max_bytes: u64,
    total_bytes: u64,
    complete: Sha256,
    chunk: Sha256,
    chunk_len: usize,
    chunk_hashes: Vec<String>,
}

struct ArtifactEmissionSink<'a> {
    manifest: &'a WarehouseArtifactManifest,
    consumer: &'a mut dyn FnMut(WarehouseArtifactChunk) -> Result<(), PersistenceError>,
    complete: Sha256,
    total_bytes: u64,
    chunk_payload: Vec<u8>,
    chunk_index: u32,
    chunk_count: u32,
    failure: Option<PersistenceError>,
}

impl ArtifactEmissionSink<'_> {
    fn emit_chunk(&mut self) -> io::Result<()> {
        let index = usize::try_from(self.chunk_index)
            .map_err(|_| io::Error::other("artifact chunk index overflows usize"))?;
        let payload_sha256 = hex_digest(Sha256::digest(&self.chunk_payload).into());
        if self.manifest.ordered_chunk_hashes.get(index) != Some(&payload_sha256) {
            return Err(io::Error::other("artifact second-pass chunk hash mismatch"));
        }
        let chunk = WarehouseArtifactChunk {
            artifact_id: self.manifest.id.clone(),
            artifact_kind: self.manifest.artifact_kind.clone(),
            storage_format: self.manifest.storage_format.clone(),
            chunk_index: self.chunk_index,
            chunk_count: self.chunk_count,
            payload: std::mem::take(&mut self.chunk_payload),
            payload_sha256,
        };
        self.chunk_payload = Vec::with_capacity(ARTIFACT_CHUNK_BYTES);
        if let Err(error) = (self.consumer)(chunk) {
            self.failure = Some(error);
            return Err(io::Error::other("artifact chunk consumer rejected payload"));
        }
        self.chunk_index = self
            .chunk_index
            .checked_add(1)
            .ok_or_else(|| io::Error::other("artifact chunk index overflow"))?;
        Ok(())
    }

    fn finish(mut self) -> Result<(), PersistenceError> {
        if !self.chunk_payload.is_empty() || self.total_bytes == 0 {
            self.emit_chunk().map_err(|error| {
                self.failure.take().unwrap_or_else(|| {
                    PersistenceError::Integrity(format!(
                        "artifact second-pass emission failed: {error}"
                    ))
                })
            })?;
        }
        if self.chunk_index != self.chunk_count
            || self.total_bytes != self.manifest.total_uncompressed_bytes
            || hex_digest(self.complete.finalize().into()) != self.manifest.complete_payload_sha256
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    }
}

impl Write for ArtifactEmissionSink<'_> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let original = buf.len();
        let added = u64::try_from(original)
            .map_err(|_| io::Error::other("artifact write length overflows u64"))?;
        self.total_bytes = self
            .total_bytes
            .checked_add(added)
            .ok_or_else(|| io::Error::other("artifact byte length overflow"))?;
        if self.total_bytes > self.manifest.total_uncompressed_bytes {
            return Err(io::Error::other(
                "artifact second pass exceeds declared length",
            ));
        }
        self.complete.update(buf);
        while !buf.is_empty() {
            let remaining = ARTIFACT_CHUNK_BYTES - self.chunk_payload.len();
            let take = remaining.min(buf.len());
            self.chunk_payload.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.chunk_payload.len() == ARTIFACT_CHUNK_BYTES {
                self.emit_chunk()?;
            }
        }
        Ok(original)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl ArtifactPlanningSink {
    fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            complete: Sha256::new(),
            chunk: Sha256::new(),
            chunk_len: 0,
            chunk_hashes: Vec::new(),
        }
    }

    fn close_chunk(&mut self) {
        let digest = std::mem::take(&mut self.chunk).finalize();
        self.chunk_hashes.push(hex_digest(digest.into()));
        self.chunk_len = 0;
    }

    fn finish(mut self) -> Result<ArtifactPlan, PersistenceError> {
        if self.chunk_len > 0 || self.total_bytes == 0 {
            self.close_chunk();
        }
        let complete_hash = hex_digest(self.complete.finalize().into());
        Ok(ArtifactPlan {
            total_bytes: self.total_bytes,
            complete_hash,
            chunk_hashes: self.chunk_hashes,
        })
    }
}

impl Write for ArtifactPlanningSink {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let original = buf.len();
        let added = u64::try_from(original)
            .map_err(|_| io::Error::other("artifact write length overflows u64"))?;
        let next = self
            .total_bytes
            .checked_add(added)
            .ok_or_else(|| io::Error::other("artifact byte length overflow"))?;
        if next > self.max_bytes {
            return Err(io::Error::other("artifact exceeds max_artifact_bytes"));
        }
        self.total_bytes = next;
        self.complete.update(buf);
        while !buf.is_empty() {
            let remaining = ARTIFACT_CHUNK_BYTES - self.chunk_len;
            let take = remaining.min(buf.len());
            self.chunk.update(&buf[..take]);
            self.chunk_len += take;
            buf = &buf[take..];
            if self.chunk_len == ARTIFACT_CHUNK_BYTES {
                self.close_chunk();
            }
        }
        Ok(original)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Canonical {
    hash: Sha256,
}

impl Canonical {
    fn domain(domain: &[u8]) -> Self {
        let mut hash = Sha256::new();
        hash.update(domain);
        Self { hash }
    }

    fn u8(&mut self, value: u8) {
        self.hash.update([value]);
    }

    fn u16(&mut self, value: u16) {
        self.hash.update(value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.hash.update(value.to_be_bytes());
    }

    fn len(&mut self, value: usize) -> Result<(), PersistenceError> {
        let value = u64::try_from(value)
            .map_err(|_| PersistenceError::LimitExceeded("length exceeds u64".to_string()))?;
        self.u64(value);
        Ok(())
    }

    fn bytes(&mut self, value: &[u8]) -> Result<(), PersistenceError> {
        self.len(value.len())?;
        self.hash.update(value);
        Ok(())
    }

    fn string(&mut self, value: &str) -> Result<(), PersistenceError> {
        self.bytes(value.as_bytes())
    }

    fn option_string(&mut self, value: Option<&str>) -> Result<(), PersistenceError> {
        match value {
            Some(value) => {
                self.u8(1);
                self.string(value)
            }
            None => {
                self.u8(0);
                Ok(())
            }
        }
    }

    fn finish(self) -> [u8; 32] {
        self.hash.finalize().into()
    }
}

fn validate_sha256_hex(value: &str, name: &str) -> Result<(), PersistenceError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(integrity(format!(
            "{name} must be canonical lowercase SHA-256 hex"
        )));
    }
    Ok(())
}

fn validate_nonempty_canonical(value: &str, name: &str) -> Result<(), PersistenceError> {
    if value.is_empty() || value.trim() != value || value.contains('\0') {
        return Err(integrity(format!(
            "{name} must be nonempty canonical UTF-8"
        )));
    }
    Ok(())
}

fn integrity(reason: impl Into<String>) -> PersistenceError {
    PersistenceError::Integrity(reason.into())
}

fn validate_query_index_key(
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<(), PersistenceError> {
    let validate_hex_bytes = |bytes: &[u8]| {
        if bytes.len() != 64
            || !bytes
                .iter()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
        {
            return Err(integrity(
                "query-index key contains a noncanonical stable id",
            ));
        }
        Ok(())
    };
    match kind {
        FamilyQueryIndexKind::CurrentReleases => validate_hex_bytes(key),
        FamilyQueryIndexKind::DecisionHistory => {
            if key.len() != 136 {
                return Err(integrity("decision-history key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            let sequence = u64::from_be_bytes(
                key[64..72]
                    .try_into()
                    .map_err(|_| integrity("decision-history sequence decode failed"))?,
            );
            if sequence == 0 {
                return Err(integrity("decision-history sequence must be positive"));
            }
            validate_hex_bytes(&key[72..])
        }
        FamilyQueryIndexKind::CandidateAliases => {
            if key.len() != 128 {
                return Err(integrity("candidate-alias key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            validate_hex_bytes(&key[64..])
        }
        FamilyQueryIndexKind::PublicationOrder => {
            if key.len() != 142 {
                return Err(integrity("publication-order key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[68..70]
                    .try_into()
                    .map_err(|_| integrity("publication entity-kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[70..134])
        }
        FamilyQueryIndexKind::EntityLookup => {
            if key.len() != 134 {
                return Err(integrity("entity-lookup key has the wrong width"));
            }
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[..2]
                    .try_into()
                    .map_err(|_| integrity("entity kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[2..66])?;
            validate_hex_bytes(&key[66..130])
        }
        FamilyQueryIndexKind::DependencyReverse => {
            if key.len() != 198 {
                return Err(integrity("dependency-reverse key has the wrong width"));
            }
            validate_hex_bytes(&key[..64])?;
            WarehouseEntityKind::from_tag(u16::from_be_bytes(
                key[64..66]
                    .try_into()
                    .map_err(|_| integrity("dependency kind decode failed"))?,
            ))?;
            validate_hex_bytes(&key[66..130])?;
            validate_hex_bytes(&key[130..194])
        }
        FamilyQueryIndexKind::ReachableArtifacts => validate_hex_bytes(key),
    }
}

fn validate_query_index_seek_key(
    kind: FamilyQueryIndexKind,
    key: &[u8],
) -> Result<(), PersistenceError> {
    if kind == FamilyQueryIndexKind::DecisionHistory
        && key.len() == 136
        && key[64..72] == 0_u64.to_be_bytes()
        && key[72..].iter().all(|byte| *byte == b'0')
    {
        return validate_sha256_hex_bytes(&key[..64]);
    }
    validate_query_index_key(kind, key)
}

fn validate_sha256_hex_bytes(bytes: &[u8]) -> Result<(), PersistenceError> {
    if bytes.len() != 64
        || !bytes
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(integrity(
            "query-index key contains a noncanonical stable id",
        ));
    }
    Ok(())
}

fn canonical_empty_query_root(
    kind: FamilyQueryIndexKind,
) -> Result<WarehouseArtifactId, PersistenceError> {
    let node = FamilyQueryIndexNode::empty(kind);
    let encoder = FamilyQueryIndexNodeEncoder::new(&node)?;
    Ok(WarehouseArtifactManifest::plan(&encoder, ARTIFACT_CHUNK_BYTES as u64)?.id)
}

fn validate_candidate_alias_projection(
    rows: &[WarehouseRow],
    entries: &[FamilyQueryIndexEntry],
) -> Result<(), PersistenceError> {
    let mut expected = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::CandidateAlias)
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: row.entity_kind,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    expected.sort_by(|left, right| left.key.cmp(&right.key));
    if entries != expected {
        return Err(integrity(
            "candidate-alias projection is not owner-complete for semantic rows",
        ));
    }
    Ok(())
}

fn validate_w3_audit_projection(
    rows: &[WarehouseRow],
    current_entries: &[FamilyQueryIndexEntry],
    history_entries: &[FamilyQueryIndexEntry],
) -> Result<(), PersistenceError> {
    if current_entries
        .windows(2)
        .any(|pair| pair[0].key >= pair[1].key)
        || history_entries
            .windows(2)
            .any(|pair| pair[0].key >= pair[1].key)
    {
        return Err(integrity(
            "W3 Audit projection keys must be strictly byte-sorted",
        ));
    }

    let decisions = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::DecisionEvent)
        .collect::<Vec<_>>();
    if decisions.is_empty() {
        return Err(integrity(
            "W3 Audit projection requires at least one decision row",
        ));
    }
    let mut expected_history = decisions
        .iter()
        .map(|row| {
            let mut key = row.subject_id.as_bytes().to_vec();
            key.extend_from_slice(&row.event_sequence.to_be_bytes());
            key.extend_from_slice(row.entity_id.as_bytes());
            let value = FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                entity_id: row.entity_id.clone(),
                payload_sha256: row.payload_sha256.clone(),
            }
            .encode()?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    expected_history.sort_by(|left, right| left.key.cmp(&right.key));
    if history_entries != expected_history {
        return Err(integrity(
            "decision-history projection is not owner-complete for decision rows",
        ));
    }

    let mut latest_factor_decisions = BTreeMap::<&str, &WarehouseRow>::new();
    for row in decisions.into_iter().filter(|row| {
        matches!(
            row.semantic_version.as_str(),
            "factor-decision-event-1" | "factor-decision-event-2"
        )
    }) {
        let slot = latest_factor_decisions
            .entry(row.subject_id.as_str())
            .or_insert(row);
        if row.event_sequence > slot.event_sequence {
            *slot = row;
        }
    }
    for entry in current_entries {
        validate_query_index_key(FamilyQueryIndexKind::CurrentReleases, &entry.key)?;
        validate_query_index_value(FamilyQueryIndexKind::CurrentReleases, &entry.value)?;
    }
    for (release_id, row) in latest_factor_decisions {
        let entry = current_entries
            .iter()
            .find(|entry| entry.key == release_id.as_bytes())
            .ok_or_else(|| {
                integrity("current-release projection omits the latest factor decision")
            })?;
        if !matches!(
            FamilyQueryIndexValue::decode(&entry.value)?,
            FamilyQueryIndexValue::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                ..
            } if decision_event_id == row.entity_id
                && decision_payload_sha256 == row.payload_sha256
        ) {
            return Err(PersistenceError::FingerprintMismatch);
        }
    }
    Ok(())
}

fn generic_row_index_entries(
    rows: &[WarehouseRow],
    kind: FamilyQueryIndexKind,
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    if !matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        return Err(integrity("row index requested for a non-row tree"));
    }
    let mut entries = rows
        .iter()
        .map(|row| {
            row.validate_published()?;
            let key = match kind {
                FamilyQueryIndexKind::PublicationOrder => {
                    let mut key = row.publication_id.as_bytes().to_vec();
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(&row.event_sequence.to_be_bytes());
                    key
                }
                FamilyQueryIndexKind::EntityLookup => {
                    let mut key = row.entity_kind.tag().to_be_bytes().to_vec();
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(row.publication_id.as_bytes());
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key
                }
                FamilyQueryIndexKind::DependencyReverse => {
                    let mut key = row.subject_id.as_bytes().to_vec();
                    key.extend_from_slice(&row.entity_kind.tag().to_be_bytes());
                    key.extend_from_slice(row.entity_id.as_bytes());
                    key.extend_from_slice(row.publication_id.as_bytes());
                    key.extend_from_slice(&row.ordinal.to_be_bytes());
                    key
                }
                _ => unreachable!(),
            };
            let value = serde_json::to_vec(row)
                .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?;
            validate_query_index_key(kind, &key)?;
            validate_query_index_value(kind, &value)?;
            Ok(FamilyQueryIndexEntry { key, value })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    entries.sort_by(|left, right| left.key.cmp(&right.key));
    if entries.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Err(PersistenceError::Collision(
            "generic row index contains a duplicate key".to_string(),
        ));
    }
    Ok(entries)
}

fn reachable_artifact_index_entries(
    rows: &[WarehouseRow],
) -> Result<Vec<FamilyQueryIndexEntry>, PersistenceError> {
    let mut entries = rows
        .iter()
        .filter(|row| row.entity_kind == WarehouseEntityKind::ArtifactCommit)
        .map(|row| {
            let manifest: WarehouseArtifactManifest = serde_json::from_slice(&row.payload)
                .map_err(|error| integrity(format!("artifact manifest decode failed: {error}")))?;
            manifest.validate()?;
            if manifest.id.as_str() != row.entity_id {
                return Err(integrity("artifact row id does not match its manifest"));
            }
            let value = serde_json::to_vec(&manifest)
                .map_err(|error| integrity(format!("artifact manifest encode failed: {error}")))?;
            Ok(FamilyQueryIndexEntry {
                key: manifest.id.as_str().as_bytes().to_vec(),
                value,
            })
        })
        .collect::<Result<Vec<_>, PersistenceError>>()?;
    entries.sort_by(|left, right| left.key.cmp(&right.key));
    entries.dedup_by(|left, right| left.key == right.key && left.value == right.value);
    if entries.windows(2).any(|pair| pair[0].key == pair[1].key) {
        return Err(PersistenceError::Collision(
            "artifact id maps to different manifests".to_string(),
        ));
    }
    Ok(entries)
}

fn validate_query_index_value(
    kind: FamilyQueryIndexKind,
    bytes: &[u8],
) -> Result<(), PersistenceError> {
    if matches!(
        kind,
        FamilyQueryIndexKind::PublicationOrder
            | FamilyQueryIndexKind::EntityLookup
            | FamilyQueryIndexKind::DependencyReverse
    ) {
        let row: WarehouseRow = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("indexed row decode failed: {error}")))?;
        row.validate_published()?;
        if serde_json::to_vec(&row)
            .map_err(|error| integrity(format!("indexed row encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("indexed row is not canonical"));
        }
        return Ok(());
    }
    if kind == FamilyQueryIndexKind::ReachableArtifacts {
        let manifest: WarehouseArtifactManifest = serde_json::from_slice(bytes)
            .map_err(|error| integrity(format!("indexed manifest decode failed: {error}")))?;
        manifest.validate()?;
        if serde_json::to_vec(&manifest)
            .map_err(|error| integrity(format!("indexed manifest encode failed: {error}")))?
            != bytes
        {
            return Err(integrity("indexed artifact manifest is not canonical"));
        }
        return Ok(());
    }
    let value = FamilyQueryIndexValue::decode(bytes)?;
    match (kind, value) {
        (FamilyQueryIndexKind::CurrentReleases, FamilyQueryIndexValue::CurrentRelease { .. }) => {
            Ok(())
        }
        (
            FamilyQueryIndexKind::DecisionHistory,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                ..
            },
        ) => Ok(()),
        (
            FamilyQueryIndexKind::CandidateAliases,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::CandidateAlias,
                ..
            },
        ) => Ok(()),
        _ => Err(integrity("query-index value kind does not match its tree")),
    }
}

fn validate_family_index_reference(
    store: &FactorWarehouseStore,
    kind: FamilyQueryIndexKind,
    key: &[u8],
    encoded_value: &[u8],
    pending_batch: Option<&WarehouseBatch>,
) -> Result<(), PersistenceError> {
    validate_query_index_key(kind, key)?;
    let value = FamilyQueryIndexValue::decode(encoded_value)?;
    let release_id = std::str::from_utf8(&key[..64])
        .map_err(|_| integrity("query-index release id is not UTF-8"))?;
    let (entity_kind, entity_id, payload_sha256, expected_sequence) = match (kind, value) {
        (
            FamilyQueryIndexKind::CurrentReleases,
            FamilyQueryIndexValue::CurrentRelease {
                decision_event_id,
                decision_payload_sha256,
                ..
            },
        ) => (
            WarehouseEntityKind::DecisionEvent,
            decision_event_id,
            decision_payload_sha256,
            None,
        ),
        (
            FamilyQueryIndexKind::DecisionHistory,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::DecisionEvent,
                entity_id,
                payload_sha256,
            },
        ) => {
            let sequence = u64::from_be_bytes(
                key[64..72]
                    .try_into()
                    .map_err(|_| integrity("decision-history sequence decode failed"))?,
            );
            if key[72..] != *entity_id.as_bytes() {
                return Err(integrity(
                    "decision-history key does not identify its immutable row",
                ));
            }
            (
                WarehouseEntityKind::DecisionEvent,
                entity_id,
                payload_sha256,
                Some(sequence),
            )
        }
        (
            FamilyQueryIndexKind::CandidateAliases,
            FamilyQueryIndexValue::ImmutableRow {
                entity_kind: WarehouseEntityKind::CandidateAlias,
                entity_id,
                payload_sha256,
            },
        ) => {
            if key[64..] != *entity_id.as_bytes() {
                return Err(integrity(
                    "candidate-alias key does not identify its immutable row",
                ));
            }
            (
                WarehouseEntityKind::CandidateAlias,
                entity_id,
                payload_sha256,
                None,
            )
        }
        _ => return Err(integrity("query-index value kind does not match its tree")),
    };

    let mut matches = pending_batch
        .into_iter()
        .flat_map(|batch| &batch.rows)
        .filter(|row| row.entity_kind == entity_kind && row.entity_id == entity_id)
        .cloned()
        .collect::<Vec<_>>();
    matches.extend(committed_entity_rows_exact(
        store,
        entity_kind,
        &entity_id,
        2,
    )?);
    if matches.len() != 1 {
        return Err(integrity(
            "query-index reference does not resolve to exactly one committed or pending row",
        ));
    }
    let row = &matches[0];
    if row.subject_id != release_id
        || row.payload_sha256 != payload_sha256
        || expected_sequence.is_some_and(|sequence| row.event_sequence != sequence)
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok(())
}

fn committed_entity_rows_exact(
    store: &FactorWarehouseStore,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    limit: usize,
) -> Result<Vec<WarehouseRow>, PersistenceError> {
    let head = store.read_head()?.ok_or(PersistenceError::NotFound)?;
    committed_entity_rows_exact_at_head(store, &head, entity_kind, entity_id, limit)
}

fn committed_entity_rows_exact_at_head(
    store: &FactorWarehouseStore,
    head: &NamespaceHeadRecord,
    entity_kind: WarehouseEntityKind,
    entity_id: &str,
    limit: usize,
) -> Result<Vec<WarehouseRow>, PersistenceError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    validate_sha256_hex(entity_id, "warehouse entity id")?;
    let mut prefix = entity_kind.tag().to_be_bytes().to_vec();
    prefix.extend_from_slice(entity_id.as_bytes());
    // Entity keys append a lowercase-hex publication id. A zero byte is
    // therefore a strict predecessor of every key in this exact prefix and
    // lets the B-tree seek directly instead of scanning unrelated entities.
    let mut after = prefix.clone();
    after.push(0);
    let entries = collect_generic_query_entries_parquet(
        store,
        &head.query_roots.entity_lookup,
        FamilyQueryIndexKind::EntityLookup,
        Some(&after),
        limit,
    )?;
    let query = WarehouseQuery {
        entity_kind: Some(entity_kind),
        entity_id: Some(entity_id.to_string()),
        subject_id: None,
        family_id: None,
        cohort_id: None,
        after: None,
        limit,
    };
    let mut rows = Vec::with_capacity(entries.len());
    for entry in entries {
        if !entry.key.starts_with(&prefix) {
            break;
        }
        let row: WarehouseRow = serde_json::from_slice(&entry.value)
            .map_err(|error| integrity(format!("indexed row decode failed: {error}")))?;
        row.validate_published()?;
        if row.entity_kind != entity_kind
            || row.entity_id != entity_id
            || row_query_key(&row, &query) != entry.key
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        rows.push(row);
    }
    Ok(rows)
}

fn hex_digest(digest: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(not(windows))]
fn open_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    File::open(path)
}
#[cfg(not(windows))]
fn create_file(path: impl AsRef<Path>) -> io::Result<WarehouseFile> {
    OpenOptions::new().create_new(true).write(true).open(path)
}
#[cfg(not(windows))]
fn create_dirs(path: &Path) -> io::Result<()> {
    fs::create_dir_all(path)
}
#[cfg(not(windows))]
fn remove_file(path: impl AsRef<Path>) -> io::Result<()> {
    fs::remove_file(path)
}
#[cfg(not(windows))]
fn open_lock(path: &Path, create: bool) -> io::Result<WarehouseFile> {
    OpenOptions::new()
        .create(create)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
}

// CR-183a: the execution carrier has a closed physical profile. None of these
// routines accept a caller-authored profile, decoder bound, or capacity claim.
const EXECUTION_ARTIFACT_KIND: &str = "controlled-opt-execution-prices";
const EXECUTION_ARTIFACT_VERSION: &str = "research-execution-prices.v1";
const EXECUTION_CREATED_BY: &str = "alfars-execution-carrier-v1";
const EXECUTION_COLUMN_NAMES: [&str; 17] = [
    "format_version",
    "record_kind",
    "artifact_id",
    "artifact_kind",
    "semantic_version",
    "storage_format",
    "source_fingerprint",
    "total_uncompressed_bytes",
    "complete_payload_sha256",
    "attempted_at_micros",
    "code_git_hash",
    "chunk_index",
    "chunk_count",
    "chunk_uncompressed_bytes",
    "ordered_chunk_hashes",
    "payload",
    "payload_sha256",
];

fn refuse_ungranted_execution_artifact(kind: &str) -> Result<(), PersistenceError> {
    if kind == EXECUTION_ARTIFACT_KIND {
        return Err(PersistenceError::ResearchUnsupportedFormat(
            "execution artifact requires the private allocation-admitted storage route".into(),
        ));
    }
    Ok(())
}

fn execution_limit() -> PersistenceError {
    PersistenceError::LimitExceeded(
        "execution artifact allocation or geometry exceeds admission".into(),
    )
}

fn execution_profile_error() -> PersistenceError {
    PersistenceError::ResearchUnsupportedFormat(
        "execution artifact requires the admitted UNCOMPRESSED V1/PLAIN physical profile".into(),
    )
}

fn execution_add(a: usize, b: usize) -> Result<usize, PersistenceError> {
    a.checked_add(b).ok_or_else(execution_limit)
}

fn execution_mul(a: usize, b: usize) -> Result<usize, PersistenceError> {
    a.checked_mul(b).ok_or_else(execution_limit)
}

fn execution_sum(values: &[usize]) -> Result<usize, PersistenceError> {
    values
        .iter()
        .try_fold(0, |sum, value| execution_add(sum, *value))
}

fn execution_require(condition: bool) -> Result<(), PersistenceError> {
    if condition {
        Ok(())
    } else {
        Err(execution_profile_error())
    }
}

fn execution_groups(length: usize) -> Result<usize, PersistenceError> {
    let chunks = length.div_ceil(ARTIFACT_CHUNK_BYTES).max(1);
    let groups = execution_add(chunks, 1)?;
    if groups > 32_768 {
        return Err(execution_limit());
    }
    Ok(groups)
}

fn execution_footer_bound(groups: usize) -> Result<usize, PersistenceError> {
    execution_add(1076, execution_mul(2444, groups)?)
}

fn execution_physical_bound(length: usize, code_bytes: usize) -> Result<usize, PersistenceError> {
    let groups = execution_groups(length)?;
    let chunks = groups - 1;
    execution_sum(&[
        12,
        length,
        execution_mul(65, chunks)? - 1,
        431,
        execution_mul(428, chunks)?,
        execution_mul(groups, code_bytes)?,
        execution_mul(765, groups)?,
        execution_footer_bound(groups)?,
    ])
}

fn execution_physical_type(column: usize) -> i64 {
    match column {
        0 | 11..=13 => 1,
        7 | 9 => 2,
        _ => 6,
    }
}

fn execution_integer_bits(column: usize) -> Option<u8> {
    match column {
        0 => Some(16),
        7 | 9 => Some(64),
        11..=13 => Some(32),
        _ => None,
    }
}

// A single fixed scratch owner is shared by footer and page visits. This parser
// never materializes a declared collection, byte array, Thrift object or footer.
struct ExecutionCompact<'a> {
    file: &'a mut WarehouseFile,
    position: u64,
    end: u64,
    cache_start: u64,
    cache_len: usize,
    cache: [u8; 4096],
}

impl ExecutionCompact<'_> {
    fn at(&mut self, position: u64, end: u64) -> Result<(), PersistenceError> {
        execution_require(position <= end)?;
        self.position = position;
        self.end = end;
        Ok(())
    }

    fn byte(&mut self) -> Result<u8, PersistenceError> {
        use std::io::{Seek, SeekFrom};
        execution_require(self.position < self.end)?;
        if self.position < self.cache_start
            || self.position - self.cache_start >= self.cache_len as u64
        {
            self.file
                .seek(SeekFrom::Start(self.position))
                .map_err(fs_error)?;
            let count = usize::try_from((self.end - self.position).min(4096))
                .map_err(|_| execution_limit())?;
            self.file
                .read_exact(&mut self.cache[..count])
                .map_err(fs_error)?;
            self.cache_start = self.position;
            self.cache_len = count;
        }
        let value = self.cache[(self.position - self.cache_start) as usize];
        self.position += 1;
        Ok(value)
    }

    fn exact(&mut self, expected: &[u8]) -> Result<(), PersistenceError> {
        for expected in expected {
            execution_require(self.byte()? == *expected)?;
        }
        Ok(())
    }

    fn unsigned(&mut self, bits: u32) -> Result<u64, PersistenceError> {
        let count = bits.div_ceil(7);
        let mut value = 0_u64;
        for index in 0..count {
            let byte = self.byte()?;
            let low = u64::from(byte & 127);
            let shift = index * 7;
            execution_require(shift < 64 && low <= (u64::MAX >> shift))?;
            value |= low << shift;
            if byte & 128 == 0 {
                execution_require(index == 0 || low != 0)?;
                execution_require(bits == 64 || value < (1_u64 << bits))?;
                return Ok(value);
            }
        }
        Err(execution_profile_error())
    }

    fn integer(&mut self, bits: u32) -> Result<i64, PersistenceError> {
        let value = self.unsigned(bits)?;
        Ok(((value >> 1) as i64) ^ -((value & 1) as i64))
    }

    fn number(&mut self, bits: u32, expected: i64) -> Result<(), PersistenceError> {
        execution_require(self.integer(bits)? == expected)
    }

    // The grammar fixes each field delta and type. Extended field IDs, reordered
    // fields and duplicates therefore have no successful decoding branch.
    fn field(&mut self, previous: u8, id: u8, kind: u8) -> Result<(), PersistenceError> {
        execution_require(id > previous && id - previous <= 15)?;
        execution_require(self.byte()? == ((id - previous) << 4) | kind)
    }

    fn stop(&mut self) -> Result<(), PersistenceError> {
        self.exact(&[0])
    }

    fn list(&mut self, kind: u8, length: usize) -> Result<(), PersistenceError> {
        let header = self.byte()?;
        execution_require(header & 15 == kind)?;
        let count = if header >> 4 == 15 {
            let count = usize::try_from(self.unsigned(32)?).map_err(|_| execution_limit())?;
            execution_require(count >= 15)?;
            count
        } else {
            usize::from(header >> 4)
        };
        execution_require(count == length)
    }

    fn text(&mut self, expected: &str) -> Result<(), PersistenceError> {
        execution_require(self.unsigned(32)? == expected.len() as u64)?;
        self.exact(expected.as_bytes())
    }

    fn schema(&mut self) -> Result<(), PersistenceError> {
        self.list(12, 18)?;
        self.field(0, 4, 8)?;
        self.text("schema")?;
        self.field(4, 5, 5)?;
        self.number(32, 17)?;
        self.stop()?;
        for (column, name) in EXECUTION_COLUMN_NAMES.iter().enumerate() {
            self.field(0, 1, 5)?;
            self.number(32, execution_physical_type(column))?;
            self.field(1, 3, 5)?;
            self.number(32, 0)?;
            self.field(3, 4, 8)?;
            self.text(name)?;
            if let Some(bits) = execution_integer_bits(column) {
                self.field(4, 6, 5)?;
                self.number(
                    32,
                    match bits {
                        16 => 12,
                        32 => 13,
                        _ => 14,
                    },
                )?;
                self.field(6, 10, 12)?;
                self.field(0, 10, 12)?;
                self.field(0, 1, 3)?;
                self.exact(&[bits])?;
                self.field(1, 2, 2)?; // compact boolean false is in the field header
                self.stop()?;
                self.stop()?;
            } else if !matches!(column, 14 | 15) {
                self.field(4, 6, 5)?;
                self.number(32, 0)?;
                self.field(6, 10, 12)?;
                self.field(0, 1, 12)?;
                self.stop()?;
                self.stop()?;
            }
            self.stop()?;
        }
        Ok(())
    }

    fn page(
        &mut self,
        offset: u64,
        span: u64,
        column: usize,
        group: usize,
        length: usize,
        code_bytes: &mut Option<usize>,
    ) -> Result<(), PersistenceError> {
        let footer_position = self.position;
        let footer_end = self.end;
        let end = offset.checked_add(span).ok_or_else(execution_limit)?;
        self.at(offset, end)?;
        self.field(0, 1, 5)?;
        self.number(32, 0)?; // DATA_PAGE
        self.field(1, 2, 5)?;
        let body = usize::try_from(self.integer(32)?).map_err(|_| execution_profile_error())?;
        self.field(2, 3, 5)?;
        self.number(32, body as i64)?;
        self.field(3, 5, 12)?;
        self.field(0, 1, 5)?;
        self.number(32, 1)?;
        self.field(1, 2, 5)?;
        self.number(32, 0)?; // PLAIN
        self.field(2, 3, 5)?;
        self.number(32, 3)?; // RLE levels, REQUIRED => no level bytes
        self.field(3, 4, 5)?;
        self.number(32, 3)?;
        self.stop()?;
        self.stop()?;
        execution_require(self.position - offset <= 45)?;
        execution_require(self.position.checked_add(body as u64) == Some(end))?;
        let expected = if execution_physical_type(column) == 1 {
            Some(4)
        } else if execution_physical_type(column) == 2 {
            Some(8)
        } else {
            None
        };
        if let Some(expected) = expected {
            execution_require(body == expected)?;
        } else {
            let mut prefix = [0_u8; 4];
            for byte in &mut prefix {
                *byte = self.byte()?;
            }
            let bytes = u32::from_le_bytes(prefix) as usize;
            execution_require(execution_add(bytes, 4)? == body)?;
            let chunks = execution_groups(length)? - 1;
            let expected = match column {
                1 => Some(if group == 0 { 8 } else { 5 }),
                2 | 6 | 8 | 16 => Some(64),
                3 => Some(31),
                4 => Some(28),
                5 => Some(32),
                14 => Some(if group == 0 {
                    execution_mul(65, chunks)? - 1
                } else {
                    0
                }),
                15 => Some(if group == 0 {
                    0
                } else {
                    length
                        .saturating_sub(execution_mul(group - 1, ARTIFACT_CHUNK_BYTES)?)
                        .min(ARTIFACT_CHUNK_BYTES)
                }),
                10 => None,
                _ => return Err(execution_profile_error()),
            };
            if let Some(expected) = expected {
                execution_require(bytes == expected)?;
            } else {
                execution_require(bytes > 0 && bytes <= ARTIFACT_CHUNK_BYTES)?;
                if let Some(expected) = *code_bytes {
                    execution_require(bytes == expected)?;
                } else {
                    *code_bytes = Some(bytes);
                }
            }
            // UTF-8 is checked without a decoded String or a whole text buffer.
            if !matches!(column, 14 | 15) {
                self.utf8(bytes)?;
            }
        }
        self.at(footer_position, footer_end)
    }

    fn utf8(&mut self, length: usize) -> Result<(), PersistenceError> {
        let mut remaining = 0;
        let mut low = 0x80;
        let mut high = 0xbf;
        for _ in 0..length {
            let byte = self.byte()?;
            if remaining != 0 {
                execution_require(byte >= low && byte <= high)?;
                remaining -= 1;
                low = 0x80;
                high = 0xbf;
            } else {
                match byte {
                    0..=0x7f => (),
                    0xc2..=0xdf => remaining = 1,
                    0xe0 => {
                        remaining = 2;
                        low = 0xa0;
                    }
                    0xe1..=0xec | 0xee..=0xef => remaining = 2,
                    0xed => {
                        remaining = 2;
                        high = 0x9f;
                    }
                    0xf0 => {
                        remaining = 3;
                        low = 0x90;
                    }
                    0xf1..=0xf3 => remaining = 3,
                    0xf4 => {
                        remaining = 3;
                        high = 0x8f;
                    }
                    _ => return Err(execution_profile_error()),
                }
            }
        }
        execution_require(remaining == 0)
    }

    fn column(
        &mut self,
        column: usize,
        group: usize,
        length: usize,
        physical_end: u64,
        next: &mut u64,
        code_bytes: &mut Option<usize>,
    ) -> Result<u64, PersistenceError> {
        self.field(0, 2, 6)?;
        self.number(64, 0)?;
        self.field(2, 3, 12)?;
        self.field(0, 1, 5)?;
        self.number(32, execution_physical_type(column))?;
        self.field(1, 2, 9)?;
        self.list(5, 2)?;
        self.number(32, 0)?;
        self.number(32, 3)?;
        self.field(2, 3, 9)?;
        self.list(8, 1)?;
        self.text(EXECUTION_COLUMN_NAMES[column])?;
        self.field(3, 4, 5)?;
        self.number(32, 0)?;
        self.field(4, 5, 6)?;
        self.number(64, 1)?;
        self.field(5, 6, 6)?;
        let span = u64::try_from(self.integer(64)?).map_err(|_| execution_profile_error())?;
        self.field(6, 7, 6)?;
        self.number(64, span as i64)?;
        self.field(7, 9, 6)?;
        let offset = u64::try_from(self.integer(64)?).map_err(|_| execution_profile_error())?;
        execution_require(offset == *next)?;
        let end = offset.checked_add(span).ok_or_else(execution_limit)?;
        execution_require(end <= physical_end)?;
        self.field(9, 13, 9)?;
        self.list(12, 1)?;
        self.field(0, 1, 5)?;
        self.number(32, 0)?;
        self.field(1, 2, 5)?;
        self.number(32, 0)?;
        self.field(2, 3, 5)?;
        self.number(32, 1)?;
        self.stop()?;
        self.stop()?;
        self.stop()?;
        self.page(offset, span, column, group, length, code_bytes)?;
        *next = end;
        Ok(span)
    }
}

// Called on the same immutable handle retained through decoder and consumer.
// Expected logical geometry is already admitted from the manifest; it is never
// obtained by trusting arbitrary footer counts or decoding a manifest row first.
fn preflight_execution_file(
    file: &mut WarehouseFile,
    length: usize,
    physical: u64,
) -> Result<(usize, usize), PersistenceError> {
    use std::io::{Seek, SeekFrom};
    let groups = execution_groups(length)?;
    execution_require(physical >= 12)?;
    execution_require(physical <= execution_physical_bound(length, ARTIFACT_CHUNK_BYTES)? as u64)?;
    file.seek(SeekFrom::Start(0)).map_err(fs_error)?;
    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic).map_err(fs_error)?;
    execution_require(&magic == b"PAR1")?;
    file.seek(SeekFrom::Start(physical - 8)).map_err(fs_error)?;
    let mut trailer = [0_u8; 8];
    file.read_exact(&mut trailer).map_err(fs_error)?;
    execution_require(&trailer[4..] == b"PAR1")?;
    let footer = u32::from_le_bytes(
        trailer[..4]
            .try_into()
            .map_err(|_| execution_profile_error())?,
    ) as usize;
    execution_require(footer <= execution_footer_bound(groups)?)?;
    let start = physical
        .checked_sub(8 + footer as u64)
        .ok_or_else(execution_profile_error)?;
    execution_require(start >= 4)?;
    let mut reader = ExecutionCompact {
        file,
        position: start,
        end: physical - 8,
        cache_start: 0,
        cache_len: 0,
        cache: [0; 4096],
    };
    reader.field(0, 1, 5)?;
    reader.number(32, 1)?;
    reader.field(1, 2, 9)?;
    reader.schema()?;
    reader.field(2, 3, 6)?;
    reader.number(64, groups as i64)?;
    reader.field(3, 4, 9)?;
    reader.list(12, groups)?;
    let mut next = 4_u64;
    let mut code_bytes = None;
    for group in 0..groups {
        let first = next;
        reader.field(0, 1, 9)?;
        reader.list(12, 17)?;
        let mut total = 0_u64;
        for column in 0..17 {
            total = total
                .checked_add(reader.column(
                    column,
                    group,
                    length,
                    start,
                    &mut next,
                    &mut code_bytes,
                )?)
                .ok_or_else(execution_limit)?;
        }
        reader.field(1, 2, 6)?;
        reader.number(64, total as i64)?;
        reader.field(2, 3, 6)?;
        reader.number(64, 1)?;
        reader.field(3, 5, 6)?;
        reader.number(64, first as i64)?;
        reader.field(5, 6, 6)?;
        reader.number(64, total as i64)?;
        reader.field(6, 7, 4)?;
        reader.number(16, group as i64)?;
        reader.stop()?;
    }
    execution_require(next == start)?;
    reader.field(4, 5, 9)?;
    reader.list(12, 2)?;
    for (key, value) in [
        ("alfars.schema", ARTIFACT_PARQUET_SCHEMA),
        ("alfars.format_version", "1"),
    ] {
        reader.field(0, 1, 8)?;
        reader.text(key)?;
        reader.field(1, 2, 8)?;
        reader.text(value)?;
        reader.stop()?;
    }
    reader.field(5, 6, 8)?;
    reader.text(EXECUTION_CREATED_BY)?;
    match reader.byte()? {
        0 => (),
        0x19 => {
            reader.list(12, 17)?;
            for _ in 0..17 {
                reader.field(0, 1, 12)?;
                reader.stop()?;
                reader.stop()?;
            }
            reader.stop()?;
        }
        _ => return Err(execution_profile_error()),
    }
    execution_require(reader.position == reader.end)?;
    let code_bytes = code_bytes.ok_or_else(execution_profile_error)?;
    execution_require(physical <= execution_physical_bound(length, code_bytes)? as u64)?;
    Ok((footer, code_bytes))
}

fn execution_arc_overhead<T>() -> Result<usize, PersistenceError> {
    execution_add(
        execution_mul(2, std::mem::size_of::<usize>())?,
        std::mem::align_of::<T>() - 1,
    )
}

fn execution_manifest_heap(
    manifest: &WarehouseArtifactManifest,
) -> Result<usize, PersistenceError> {
    let mut bytes = execution_sum(&[
        manifest.id.heap_capacity(),
        manifest.artifact_kind.capacity(),
        manifest.semantic_version.capacity(),
        manifest.storage_format.capacity(),
        manifest.complete_payload_sha256.capacity(),
        manifest.source_fingerprint.capacity(),
        execution_mul(
            manifest.ordered_chunk_hashes.capacity(),
            std::mem::size_of::<String>(),
        )?,
    ])?;
    for hash in &manifest.ordered_chunk_hashes {
        bytes = execution_add(bytes, hash.capacity())?;
    }
    Ok(bytes)
}

impl PreparedArtifact {
    pub fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let bytes = execution_sum(&[
            std::mem::size_of::<Self>(),
            self.canonical_root.capacity(),
            self.namespace.capacity(),
            self.attempt.capacity(),
            execution_manifest_heap(&self.manifest)?,
            self.first_writer.code_git_hash.capacity(),
            self.object.staged_path.capacity(),
            self.object.final_path.capacity(),
            self.object.file_sha256.capacity(),
            self.preparation_fingerprint.capacity(),
        ])?;
        #[cfg(windows)]
        let bytes = execution_add(bytes, self.object.binding.retained_heap_bytes()?)?;
        Ok(bytes)
    }
}

// Compare canonical lowercase digest text using a fixed output, with no String.
fn execution_digest_matches(digest: [u8; 32], expected: &str) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0_u8; 64];
    for (index, byte) in digest.iter().enumerate() {
        output[2 * index] = HEX[usize::from(byte >> 4)];
        output[2 * index + 1] = HEX[usize::from(byte & 15)];
    }
    output.as_slice() == expected.as_bytes()
}

fn execution_arc<T>() -> Result<usize, PersistenceError> {
    execution_add(std::mem::size_of::<T>(), execution_arc_overhead::<T>()?)
}

fn execution_layout(fields: &[(usize, usize)]) -> Result<usize, PersistenceError> {
    let alignment = fields.iter().map(|field| field.1).max().unwrap_or(1);
    let fields_bytes = fields
        .iter()
        .try_fold(0, |sum, field| execution_add(sum, field.0))?;
    execution_add(fields_bytes, execution_mul(fields.len(), alignment - 1)?)
}

fn execution_layout_field<T>() -> (usize, usize) {
    (std::mem::size_of::<T>(), std::mem::align_of::<T>())
}

fn execution_schema_bound() -> Result<usize, PersistenceError> {
    use parquet::schema::types::{
        ColumnDescPtr, ColumnDescriptor, SchemaDescriptor, Type, TypePtr,
    };
    execution_sum(&[
        execution_mul(18, execution_arc::<Type>()?)?,
        execution_mul(17, execution_arc::<ColumnDescriptor>()?)?,
        execution_arc::<SchemaDescriptor>()?,
        execution_mul(17, std::mem::size_of::<TypePtr>())?,
        execution_mul(17, std::mem::size_of::<ColumnDescPtr>())?,
        execution_mul(17, std::mem::size_of::<usize>())?,
        execution_mul(68, std::mem::size_of::<String>())?,
        532,
        execution_mul(16, std::mem::size_of::<&str>())?,
    ])
}

fn execution_writer_bound(groups: usize) -> Result<usize, PersistenceError> {
    use parquet::basic::{ColumnOrder, Encoding};
    use parquet::bloom_filter::Sbbf;
    use parquet::file::metadata::{
        ColumnChunkMetaData, FileMetaData, PageEncodingStats, ParquetMetaData, RowGroupMetaData,
    };
    use parquet::file::page_index::{
        column_index::ColumnIndexMetaData, offset_index::OffsetIndexMetaData,
    };
    use parquet::file::properties::{BloomFilterPosition, WriterPropertiesBuilder};
    use parquet::file::writer::{
        SerializedColumnWriter, SerializedFileWriter, SerializedPageWriter,
        SerializedRowGroupWriter,
    };
    use std::mem::{MaybeUninit, size_of};
    let bit_writer = execution_layout(&[
        execution_layout_field::<Vec<u8>>(),
        execution_layout_field::<u64>(),
        execution_layout_field::<u8>(),
    ])?;
    let plain_encoder = execution_layout(&[
        execution_layout_field::<Vec<u8>>(),
        (bit_writer, std::mem::align_of::<usize>()),
        (0, 1),
    ])?;
    let encoding_leaf = execution_layout(&[
        execution_layout_field::<Option<std::ptr::NonNull<()>>>(),
        execution_layout_field::<MaybeUninit<u16>>(),
        execution_layout_field::<u16>(),
        execution_layout_field::<[MaybeUninit<Encoding>; 11]>(),
        execution_layout_field::<[MaybeUninit<()>; 11]>(),
    ])?;
    let column_callbacks = execution_add(
        execution_layout(&[execution_layout_field::<&mut ()>(); 7])?,
        size_of::<Box<dyn FnOnce()>>(),
    )?;
    let group_callback = execution_layout(&[
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<&mut ()>(),
        execution_layout_field::<BloomFilterPosition>(),
    ])?;
    let properties = execution_sum(&[
        execution_arc::<WriterProperties>()?,
        size_of::<WriterPropertiesBuilder>(),
        25,
        2 * 27,
        4 * size_of::<KeyValue>(),
        2 * 77,
        17 * size_of::<ColumnOrder>(),
    ])?;
    // BW is the separately accepted pinned std default BufWriter allocation
    // inside Parquet TrackedWrite. Its inline header is already inside writer.
    let writer_fixed = execution_sum(&[
        size_of::<SerializedFileWriter<WarehouseFile>>(),
        size_of::<SerializedRowGroupWriter<'static, WarehouseFile>>(),
        size_of::<SerializedColumnWriter<'static>>(),
        size_of::<SerializedPageWriter<'static, WarehouseFile>>(),
        plain_encoder,
        encoding_leaf,
        4 * size_of::<PageEncodingStats>(),
        column_callbacks,
        group_callback,
        size_of::<ParquetMetaData>(),
        size_of::<FileMetaData>(),
        8192,
    ])?;
    let column = size_of::<ColumnChunkMetaData>();
    let encoding_stats = size_of::<PageEncodingStats>();
    let row_group = size_of::<RowGroupMetaData>();
    let outer = execution_mul(
        execution_mul(3, groups)?.max(4),
        execution_add(row_group, 3 * size_of::<Vec<()>>())?,
    )?;
    let metadata = execution_sum(&[
        outer,
        execution_mul(
            execution_mul(17, groups)?,
            execution_sum(&[
                column,
                encoding_stats,
                size_of::<Option<Sbbf>>(),
                size_of::<Option<ColumnIndexMetaData>>(),
                size_of::<Option<OffsetIndexMetaData>>(),
            ])?,
        )?,
        execution_mul(17, execution_add(column, encoding_stats)?)?,
        execution_arc::<RowGroupMetaData>()?,
    ])?;
    let page = execution_add(ARTIFACT_CHUNK_BYTES, 4)?;
    let shared = execution_sum(&[
        size_of::<*mut u8>(),
        size_of::<usize>(),
        size_of::<std::sync::atomic::AtomicUsize>(),
    ])?;
    let variable = execution_sum(&[
        ARTIFACT_CHUNK_BYTES.max(8),
        page.max(16),
        page.max(8),
        256,
        4,
        4,
        execution_mul(3, shared)?,
    ])?;
    execution_sum(&[
        execution_schema_bound()?,
        properties,
        writer_fixed,
        metadata,
        variable,
    ])
}

fn execution_reader_bound(groups: usize, footer: usize) -> Result<usize, PersistenceError> {
    use parquet::basic::{ColumnOrder, ConvertedType, LogicalType, Repetition, Type};
    use parquet::column::reader::ColumnReader;
    use parquet::data_type::ByteArray;
    use parquet::file::metadata::{
        ColumnChunkMetaData, PageEncodingStats, ParquetMetaData, RowGroupMetaData,
    };
    use parquet::file::properties::ReaderProperties;
    use parquet::file::serialized_reader::{
        SerializedFileReader, SerializedPageReader, SerializedRowGroupReader,
    };
    use parquet::schema::types::TypePtr;
    use std::mem::{align_of, size_of};
    let bit_reader = execution_layout(&[
        execution_layout_field::<bytes::Bytes>(),
        execution_layout_field::<u64>(),
        execution_layout_field::<usize>(),
        execution_layout_field::<usize>(),
    ])?;
    let bit_reader_option =
        execution_sum(&[bit_reader, size_of::<usize>(), align_of::<usize>() - 1])?;
    let plain_decoder = execution_layout(&[
        execution_layout_field::<usize>(),
        execution_layout_field::<usize>(),
        execution_layout_field::<i32>(),
        execution_layout_field::<Option<bytes::Bytes>>(),
        (bit_reader_option, align_of::<usize>()),
        (0, 1),
    ])?;
    let schema_element = execution_layout(&[
        execution_layout_field::<Option<Type>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<Repetition>>(),
        execution_layout_field::<&str>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<ConvertedType>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<i32>>(),
        execution_layout_field::<Option<LogicalType>>(),
    ])?;
    let shared = execution_sum(&[
        size_of::<*mut u8>(),
        size_of::<usize>(),
        size_of::<std::sync::atomic::AtomicUsize>(),
    ])?;
    let fixed = execution_sum(&[
        size_of::<SerializedFileReader<ExecutionFile>>(),
        execution_arc::<ParquetMetaData>()?,
        execution_arc::<ExecutionFile>()?,
        execution_arc::<ReaderProperties>()?,
        size_of::<SerializedRowGroupReader<'static, ExecutionFile>>(),
        size_of::<ColumnReader>(),
        size_of::<SerializedPageReader<ExecutionFile>>(),
        plain_decoder,
        size_of::<Vec<ByteArray>>(),
        size_of::<BufReader<io::Take<WarehouseFile>>>(),
        size_of::<ByteArray>().max(size_of::<i64>()),
        8192,
        32,
        shared,
    ])?;
    let metadata = execution_sum(&[
        execution_mul(groups, size_of::<RowGroupMetaData>())?,
        execution_mul(
            execution_mul(17, groups)?,
            execution_add(
                size_of::<ColumnChunkMetaData>(),
                size_of::<PageEncodingStats>(),
            )?,
        )?,
        17 * size_of::<ColumnOrder>(),
        2 * size_of::<KeyValue>(),
        27,
        77,
        execution_schema_bound()?,
    ])?;
    let footer_phase = execution_sum(&[
        footer,
        execution_mul(18, schema_element)?,
        size_of::<TypePtr>(),
    ])?;
    let page_phase = execution_sum(&[ARTIFACT_CHUNK_BYTES, 4, ARTIFACT_CHUNK_BYTES.max(8)])?;
    execution_sum(&[fixed, metadata, footer_phase.max(page_phase)])
}

fn execution_fresh_vec<T>(count: usize) -> Result<Vec<T>, PersistenceError> {
    execution_mul(count, std::mem::size_of::<T>())?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| execution_limit())?;
    if std::mem::size_of::<T>() != 0 && values.capacity() > count {
        return Err(execution_limit());
    }
    Ok(values)
}

fn execution_schema() -> Result<parquet::schema::types::TypePtr, PersistenceError> {
    use parquet::basic::{LogicalType, Repetition, Type as PhysicalType};
    use parquet::schema::types::Type;
    let mut fields = execution_fresh_vec(17)?;
    for (column, name) in EXECUTION_COLUMN_NAMES.iter().enumerate() {
        let physical = match execution_physical_type(column) {
            1 => PhysicalType::INT32,
            2 => PhysicalType::INT64,
            _ => PhysicalType::BYTE_ARRAY,
        };
        let logical = match execution_integer_bits(column) {
            Some(bits) => Some(LogicalType::Integer {
                bit_width: bits as i8,
                is_signed: false,
            }),
            None if !matches!(column, 14 | 15) => Some(LogicalType::String),
            None => None,
        };
        let field = Type::primitive_type_builder(name, physical)
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(logical)
            .build()
            .map_err(|_| execution_profile_error())?;
        fields.push(Arc::new(field));
    }
    Type::group_type_builder("schema")
        .with_fields(fields)
        .build()
        .map(Arc::new)
        .map_err(|_| execution_profile_error())
}

// This sink owns exactly the serial writer phase, with H separate from WV.
// Callers must also admit and retain the enclosing manifest/path/file graph.
fn write_execution_artifact_file(
    file: WarehouseFile,
    manifest: &WarehouseArtifactManifest,
    context: &ArtifactWriteContext,
    encoded: &[u8],
    additional_bytes: usize,
) -> Result<WarehouseFile, PersistenceError> {
    use parquet::basic::{Compression, Encoding};
    use parquet::data_type::{ByteArray, ByteArrayType, Int32Type, Int64Type};
    use parquet::file::properties::{EnabledStatistics, WriterVersion};
    use parquet::file::writer::SerializedFileWriter;
    let groups = execution_groups(encoded.len())?;
    let chunks = groups - 1;
    let hash_list_len = execution_mul(65, chunks)? - 1;
    let required = execution_add(execution_writer_bound(groups)?, hash_list_len)?;
    if required > additional_bytes {
        return Err(execution_limit());
    }
    if manifest.artifact_kind != EXECUTION_ARTIFACT_KIND
        || manifest.semantic_version != EXECUTION_ARTIFACT_VERSION
        || manifest.total_uncompressed_bytes != encoded.len() as u64
        || manifest.ordered_chunk_hashes.len() != chunks
        || !execution_digest_matches(
            Sha256::digest(encoded).into(),
            &manifest.complete_payload_sha256,
        )
    {
        return Err(PersistenceError::FingerprintMismatch);
    }
    validate_sha256_hex(manifest.id.as_str(), "execution artifact id")?;
    validate_sha256_hex(&manifest.source_fingerprint, "execution artifact source")?;
    if manifest.format_version != WAREHOUSE_FORMAT_VERSION
        || manifest.storage_format != ARTIFACT_STORAGE_FORMAT
    {
        return Err(execution_profile_error());
    }
    let mut identity = Canonical::domain(b"alfars.warehouse-artifact\0");
    identity.string(&manifest.artifact_kind)?;
    identity.string(&manifest.semantic_version)?;
    identity.string(&manifest.source_fingerprint)?;
    identity.u64(manifest.total_uncompressed_bytes);
    identity.string(&manifest.complete_payload_sha256)?;
    if !execution_digest_matches(identity.finish(), manifest.id.as_str()) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    context.validate()?;
    if context.code_git_hash.len() > ARTIFACT_CHUNK_BYTES {
        return Err(execution_profile_error());
    }
    // Validate the supplied manifest hashes against the exact caller-held E.
    // This also handles the canonical empty chunk without allocating a payload.
    for (index, expected_hash) in manifest.ordered_chunk_hashes.iter().enumerate() {
        let start = execution_mul(index, ARTIFACT_CHUNK_BYTES)?;
        let end = execution_add(start, ARTIFACT_CHUNK_BYTES)?.min(encoded.len());
        let payload = encoded.get(start..end).ok_or_else(execution_limit)?;
        if !execution_digest_matches(Sha256::digest(payload).into(), expected_hash) {
            return Err(PersistenceError::FingerprintMismatch);
        }
    }
    let mut hash_list = execution_fresh_vec(hash_list_len)?;
    for (index, hash) in manifest.ordered_chunk_hashes.iter().enumerate() {
        if index != 0 {
            hash_list.push(b'\n');
        }
        hash_list.extend_from_slice(hash.as_bytes());
    }
    let schema = execution_schema()?;
    let properties = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_created_by(EXECUTION_CREATED_BY.to_string())
        .set_compression(Compression::UNCOMPRESSED)
        .set_encoding(Encoding::PLAIN)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_offset_index_disabled(true)
        .set_bloom_filter_enabled(false)
        .set_write_batch_size(1)
        .set_key_value_metadata(Some(vec![
            KeyValue::new(
                "alfars.schema".to_string(),
                ARTIFACT_PARQUET_SCHEMA.to_string(),
            ),
            KeyValue::new("alfars.format_version".to_string(), "1".to_string()),
        ]))
        .build();
    let mut writer = SerializedFileWriter::new(file, schema, Arc::new(properties))
        .map_err(|_| integrity("execution artifact writer construction failed"))?;
    const EMPTY_HASH: &[u8] = b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    for group_index in 0..groups {
        let payload = if group_index == 0 {
            &[][..]
        } else {
            let start = execution_mul(group_index - 1, ARTIFACT_CHUNK_BYTES)?;
            let end = execution_add(start, ARTIFACT_CHUNK_BYTES)?.min(encoded.len());
            encoded.get(start..end).ok_or_else(execution_limit)?
        };
        let mut group = writer
            .next_row_group()
            .map_err(|_| integrity("execution artifact row-group construction failed"))?;
        for column_index in 0..17 {
            let mut column = group
                .next_column()
                .map_err(|_| integrity("execution artifact column construction failed"))?
                .ok_or_else(execution_profile_error)?;
            let written = match execution_physical_type(column_index) {
                1 => {
                    let value = match column_index {
                        0 => u32::from(WAREHOUSE_FORMAT_VERSION),
                        11 => {
                            if group_index == 0 {
                                u32::MAX
                            } else {
                                u32::try_from(group_index - 1).map_err(|_| execution_limit())?
                            }
                        }
                        12 => u32::try_from(chunks).map_err(|_| execution_limit())?,
                        13 => u32::try_from(payload.len()).map_err(|_| execution_limit())?,
                        _ => return Err(execution_profile_error()),
                    };
                    column
                        .typed::<Int32Type>()
                        .write_batch(&[value as i32], None, None)
                }
                2 => {
                    let value = if column_index == 7 {
                        manifest.total_uncompressed_bytes
                    } else {
                        context.attempted_at_micros
                    };
                    column
                        .typed::<Int64Type>()
                        .write_batch(&[value as i64], None, None)
                }
                _ => {
                    let source = match column_index {
                        1 => {
                            if group_index == 0 {
                                b"manifest".as_slice()
                            } else {
                                b"chunk".as_slice()
                            }
                        }
                        2 => manifest.id.as_str().as_bytes(),
                        3 => manifest.artifact_kind.as_bytes(),
                        4 => manifest.semantic_version.as_bytes(),
                        5 => manifest.storage_format.as_bytes(),
                        6 => manifest.source_fingerprint.as_bytes(),
                        8 => manifest.complete_payload_sha256.as_bytes(),
                        10 => context.code_git_hash.as_bytes(),
                        14 => {
                            if group_index == 0 {
                                hash_list.as_slice()
                            } else {
                                &[]
                            }
                        }
                        15 => payload,
                        16 => {
                            if group_index == 0 {
                                EMPTY_HASH
                            } else {
                                manifest.ordered_chunk_hashes[group_index - 1].as_bytes()
                            }
                        }
                        _ => return Err(execution_profile_error()),
                    };
                    let value = ByteArray::from(bytes::Bytes::copy_from_slice(source));
                    column
                        .typed::<ByteArrayType>()
                        .write_batch(&[value], None, None)
                }
            }
            .map_err(|_| integrity("execution artifact typed-column write failed"))?;
            if written != 1 {
                return Err(execution_profile_error());
            }
            column
                .close()
                .map_err(|_| integrity("execution artifact column close failed"))?;
        }
        // Do not retain the Arc returned by close beside the next group.
        drop(
            group
                .close()
                .map_err(|_| integrity("execution artifact row-group close failed"))?,
        );
    }
    writer
        .into_inner()
        .map_err(|_| integrity("execution artifact footer write failed"))
}

// Each callback finishes before its one column reader and page slice drop.
// A retained copy is made only for the payload or first-writer code text.
fn execution_visit_byte_column<T>(
    group: &dyn parquet::file::reader::RowGroupReader,
    column: usize,
    visit: impl FnOnce(&[u8]) -> Result<T, PersistenceError>,
) -> Result<T, PersistenceError> {
    use parquet::column::reader::ColumnReader;
    let ColumnReader::ByteArrayColumnReader(mut reader) = group
        .get_column_reader(column)
        .map_err(|_| execution_profile_error())?
    else {
        return Err(execution_profile_error());
    };
    let mut values = execution_fresh_vec(1)?;
    let counts = reader
        .read_records(1, None, None, &mut values)
        .map_err(|_| execution_profile_error())?;
    execution_require(counts == (1, 1, 1) && values.len() == 1)?;
    visit(values[0].data())
}

fn execution_read_integer_column(
    group: &dyn parquet::file::reader::RowGroupReader,
    column: usize,
) -> Result<u64, PersistenceError> {
    use parquet::column::reader::ColumnReader;
    match group
        .get_column_reader(column)
        .map_err(|_| execution_profile_error())?
    {
        ColumnReader::Int32ColumnReader(mut reader) => {
            let mut values = execution_fresh_vec(1)?;
            let counts = reader
                .read_records(1, None, None, &mut values)
                .map_err(|_| execution_profile_error())?;
            execution_require(counts == (1, 1, 1) && values.len() == 1)?;
            Ok(u64::from(values[0] as u32))
        }
        ColumnReader::Int64ColumnReader(mut reader) => {
            let mut values = execution_fresh_vec(1)?;
            let counts = reader
                .read_records(1, None, None, &mut values)
                .map_err(|_| execution_profile_error())?;
            execution_require(counts == (1, 1, 1) && values.len() == 1)?;
            Ok(values[0] as u64)
        }
        _ => Err(execution_profile_error()),
    }
}

fn execution_first_writer(
    reader: &dyn parquet::file::reader::FileReader,
) -> Result<ArtifactWriteContext, PersistenceError> {
    let group = reader
        .get_row_group(0)
        .map_err(|_| execution_profile_error())?;
    let attempted_at_micros = execution_read_integer_column(group.as_ref(), 9)?;
    let code_git_hash = execution_visit_byte_column(group.as_ref(), 10, |bytes| {
        execution_require(!bytes.is_empty() && bytes.len() <= ARTIFACT_CHUNK_BYTES)?;
        let text = std::str::from_utf8(bytes).map_err(|_| execution_profile_error())?;
        validate_nonempty_canonical(text, "execution first-writer code")?;
        let mut copy = execution_fresh_vec(bytes.len())?;
        copy.extend_from_slice(bytes);
        String::from_utf8(copy).map_err(|_| execution_profile_error())
    })?;
    let context = ArtifactWriteContext {
        attempted_at_micros,
        code_git_hash,
    };
    context.validate()?;
    Ok(context)
}

fn execution_validate_group(
    reader: &dyn parquet::file::reader::FileReader,
    group_index: usize,
    manifest: &WarehouseArtifactManifest,
    context: &ArtifactWriteContext,
) -> Result<Vec<u8>, PersistenceError> {
    const EMPTY_HASH: &[u8] = b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
    let chunks = manifest.ordered_chunk_hashes.len();
    execution_require(group_index <= chunks)?;
    let length =
        usize::try_from(manifest.total_uncompressed_bytes).map_err(|_| execution_limit())?;
    let payload_length = if group_index == 0 {
        0
    } else {
        length
            .saturating_sub(execution_mul(group_index - 1, ARTIFACT_CHUNK_BYTES)?)
            .min(ARTIFACT_CHUNK_BYTES)
    };
    let group = reader
        .get_row_group(group_index)
        .map_err(|_| execution_profile_error())?;
    let mut payload = Vec::new();
    for column in 0..17 {
        if matches!(execution_physical_type(column), 1 | 2) {
            let expected = match column {
                0 => u64::from(WAREHOUSE_FORMAT_VERSION),
                7 => manifest.total_uncompressed_bytes,
                9 => context.attempted_at_micros,
                11 => {
                    if group_index == 0 {
                        u64::from(u32::MAX)
                    } else {
                        (group_index - 1) as u64
                    }
                }
                12 => chunks as u64,
                13 => payload_length as u64,
                _ => return Err(execution_profile_error()),
            };
            if execution_read_integer_column(group.as_ref(), column)? != expected {
                return Err(PersistenceError::FingerprintMismatch);
            }
        } else {
            execution_visit_byte_column(group.as_ref(), column, |bytes| {
                let expected = match column {
                    1 => {
                        if group_index == 0 {
                            b"manifest".as_slice()
                        } else {
                            b"chunk".as_slice()
                        }
                    }
                    2 => manifest.id.as_str().as_bytes(),
                    3 => manifest.artifact_kind.as_bytes(),
                    4 => manifest.semantic_version.as_bytes(),
                    5 => manifest.storage_format.as_bytes(),
                    6 => manifest.source_fingerprint.as_bytes(),
                    8 => manifest.complete_payload_sha256.as_bytes(),
                    10 => context.code_git_hash.as_bytes(),
                    14 => {
                        if group_index == 0 {
                            let mut hashes = bytes.split(|byte| *byte == b'\n');
                            for hash in &manifest.ordered_chunk_hashes {
                                if hashes.next() != Some(hash.as_bytes()) {
                                    return Err(PersistenceError::FingerprintMismatch);
                                }
                            }
                            if hashes.next().is_some() {
                                return Err(PersistenceError::FingerprintMismatch);
                            }
                        } else if !bytes.is_empty() {
                            return Err(PersistenceError::FingerprintMismatch);
                        }
                        return Ok(());
                    }
                    15 => {
                        if bytes.len() != payload_length {
                            return Err(PersistenceError::FingerprintMismatch);
                        }
                        if group_index > 0
                            && !execution_digest_matches(
                                Sha256::digest(bytes).into(),
                                &manifest.ordered_chunk_hashes[group_index - 1],
                            )
                        {
                            return Err(PersistenceError::FingerprintMismatch);
                        }
                        payload = execution_fresh_vec(bytes.len())?;
                        payload.extend_from_slice(bytes);
                        return Ok(());
                    }
                    16 => {
                        if group_index == 0 {
                            EMPTY_HASH
                        } else {
                            manifest.ordered_chunk_hashes[group_index - 1].as_bytes()
                        }
                    }
                    _ => return Err(execution_profile_error()),
                };
                if bytes != expected {
                    return Err(PersistenceError::FingerprintMismatch);
                }
                Ok(())
            })?;
        }
    }
    Ok(payload)
}

fn execution_string(
    text: &str,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<String, PersistenceError> {
    let mut value = String::new();
    alfars_core::resource::reserve_string_exact(
        ledger,
        &mut value,
        text.len(),
        "execution owned text",
    )
    .map_err(|_| execution_limit())?;
    value.push_str(text);
    Ok(value)
}

fn execution_hex_string(
    digest: [u8; 32],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<String, PersistenceError> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0_u8; 64];
    for (index, byte) in digest.iter().enumerate() {
        output[2 * index] = HEX[usize::from(byte >> 4)];
        output[2 * index + 1] = HEX[usize::from(byte & 15)];
    }
    execution_string(
        std::str::from_utf8(&output).map_err(|_| execution_profile_error())?,
        ledger,
    )
}

// Its destination is fresh. Existing strings and hash vectors remain live
// until the caller really drops them; no charge is transferred by cloning.
fn execution_clone_manifest(
    manifest: &WarehouseArtifactManifest,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseArtifactManifest, PersistenceError> {
    let mut hashes = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut hashes,
        manifest.ordered_chunk_hashes.len(),
        "execution manifest hashes",
    )
    .map_err(|_| execution_limit())?;
    for hash in &manifest.ordered_chunk_hashes {
        hashes.push(execution_string(hash, ledger)?);
    }
    Ok(WarehouseArtifactManifest {
        format_version: manifest.format_version,
        id: WarehouseArtifactId::parse(execution_string(manifest.id.as_str(), ledger)?)?,
        artifact_kind: execution_string(&manifest.artifact_kind, ledger)?,
        semantic_version: execution_string(&manifest.semantic_version, ledger)?,
        storage_format: execution_string(&manifest.storage_format, ledger)?,
        ordered_chunk_hashes: hashes,
        total_uncompressed_bytes: manifest.total_uncompressed_bytes,
        complete_payload_sha256: execution_string(&manifest.complete_payload_sha256, ledger)?,
        source_fingerprint: execution_string(&manifest.source_fingerprint, ledger)?,
    })
}

struct ExecutionEncoderEquality<'a> {
    bytes: &'a [u8],
    offset: usize,
    digest: Sha256,
}

impl Write for ExecutionEncoderEquality<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let end = self
            .offset
            .checked_add(bytes.len())
            .ok_or_else(|| io::Error::other("execution encoder length overflow"))?;
        if self.bytes.get(self.offset..end) != Some(bytes) {
            return Err(io::Error::other(
                "execution encoder differs from held bytes",
            ));
        }
        self.digest.update(bytes);
        self.offset = end;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn execution_plan_manifest(
    encoder: &dyn CanonicalArtifactEncoder,
    encoded: &[u8],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseArtifactManifest, PersistenceError> {
    if encoder.artifact_kind() != EXECUTION_ARTIFACT_KIND
        || encoder.semantic_version() != EXECUTION_ARTIFACT_VERSION
    {
        return Err(execution_profile_error());
    }
    validate_sha256_hex(encoder.source_fingerprint(), "execution artifact source")?;
    let groups = execution_groups(encoded.len())?;
    ledger
        .charge_capacity(
            "execution planning manifest",
            std::mem::size_of::<WarehouseArtifactManifest>(),
        )
        .map_err(|_| execution_limit())?;
    let mut equality = ExecutionEncoderEquality {
        bytes: encoded,
        offset: 0,
        digest: Sha256::new(),
    };
    encoder.encode_canonical(&mut equality)?;
    if equality.offset != encoded.len() {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let complete = equality.digest.finalize().into();
    if complete != <[u8; 32]>::from(Sha256::digest(encoded)) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let complete_payload_sha256 = execution_hex_string(complete, ledger)?;
    let mut canonical = Canonical::domain(b"alfars.warehouse-artifact\0");
    canonical.string(EXECUTION_ARTIFACT_KIND)?;
    canonical.string(EXECUTION_ARTIFACT_VERSION)?;
    canonical.string(encoder.source_fingerprint())?;
    canonical.u64(u64::try_from(encoded.len()).map_err(|_| execution_limit())?);
    canonical.string(&complete_payload_sha256)?;
    let id = WarehouseArtifactId::parse(execution_hex_string(canonical.finish(), ledger)?)?;
    let mut ordered_chunk_hashes = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut ordered_chunk_hashes,
        groups - 1,
        "execution planned hashes",
    )
    .map_err(|_| execution_limit())?;
    for index in 0..groups - 1 {
        let start = execution_mul(index, ARTIFACT_CHUNK_BYTES)?;
        let end = execution_add(start, ARTIFACT_CHUNK_BYTES)?.min(encoded.len());
        let chunk = encoded.get(start..end).ok_or_else(execution_limit)?;
        ordered_chunk_hashes.push(execution_hex_string(Sha256::digest(chunk).into(), ledger)?);
    }
    Ok(WarehouseArtifactManifest {
        format_version: WAREHOUSE_FORMAT_VERSION,
        id,
        artifact_kind: execution_string(EXECUTION_ARTIFACT_KIND, ledger)?,
        semantic_version: execution_string(EXECUTION_ARTIFACT_VERSION, ledger)?,
        storage_format: execution_string(ARTIFACT_STORAGE_FORMAT, ledger)?,
        ordered_chunk_hashes,
        total_uncompressed_bytes: encoded.len() as u64,
        complete_payload_sha256,
        source_fingerprint: execution_string(encoder.source_fingerprint(), ledger)?,
    })
}

// The sealed token borrows its exact caller and carries no allocated owner.
// Its publication amount includes E; encoder scratch is a separate subphase.
pub struct WarehouseExecutionArtifactPlan<'a> {
    store: &'a FactorWarehouseStore,
    context: &'a ArtifactWriteContext,
    source_fingerprint: &'a str,
    storage_limit: u64,
    encoded_capacity: usize,
    operation_grant: usize,
    publication_metadata: usize,
    prepared_bound: usize,
}

impl WarehouseExecutionArtifactPlan<'_> {
    pub fn encoder_grant(&self) -> usize {
        // Construction checked this sum before the token was returned.
        self.encoded_capacity + 65_536
    }

    pub fn publication_grant(&self) -> usize {
        self.operation_grant
    }

    pub fn retained_allocation_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
    }
}

// Same strong handle that passed the allocation-free profile preflight.
// The wrapper itself adds no heap and rejects every decoder request before
// creating either the exact body Vec or the fixed header-reader buffer.
struct ExecutionFile {
    file: WarehouseFile,
    maximum_span: usize,
    physical_length: u64,
}

impl ExecutionFile {
    fn clone_file(&self) -> io::Result<WarehouseFile> {
        #[cfg(windows)]
        {
            self.file.clone_reader()
        }
        #[cfg(not(windows))]
        {
            self.file.try_clone()
        }
    }

    fn checked_span(&self, start: u64, length: usize) -> parquet::errors::Result<()> {
        let length_u64 = u64::try_from(length).map_err(|_| {
            parquet::errors::ParquetError::General("execution read span overflow".into())
        })?;
        if length > self.maximum_span
            || start
                .checked_add(length_u64)
                .is_none_or(|end| end > self.physical_length)
        {
            return Err(parquet::errors::ParquetError::General(
                "execution read outside admitted span".into(),
            ));
        }
        Ok(())
    }
}

impl parquet::file::reader::Length for ExecutionFile {
    fn len(&self) -> u64 {
        self.physical_length
    }
}

impl parquet::file::reader::ChunkReader for ExecutionFile {
    type T = BufReader<io::Take<WarehouseFile>>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        use std::io::{Seek, SeekFrom};
        self.checked_span(start, 0)?;
        let mut file = self.clone_file()?;
        file.seek(SeekFrom::Start(start))?;
        Ok(BufReader::with_capacity(
            8192,
            file.take((self.physical_length - start).min(45)),
        ))
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<bytes::Bytes> {
        self.checked_span(start, length)?;
        let mut output = execution_fresh_vec(length).map_err(|_| {
            parquet::errors::ParquetError::General("execution read reservation refused".into())
        })?;
        output.resize(length, 0);
        #[cfg(windows)]
        self.file.execution_read_exact_at(&mut output, start)?;
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(&self.file, &mut output, start)?;
        #[cfg(not(any(windows, unix)))]
        return Err(parquet::errors::ParquetError::General(
            "execution native reads unavailable".into(),
        ));
        Ok(bytes::Bytes::from(output))
    }
}

impl WarehouseArtifactReader {
    pub fn retained_allocation_bytes(&self) -> Result<usize, PersistenceError> {
        let WarehouseArtifactReaderSource::Execution {
            retained_decoder_heap,
            ..
        } = &self.reader
        else {
            // Ordinary Arrow readers keep their inherited decoder qualification.
            return Err(PersistenceError::ResearchUnsupportedFormat(
                "retained allocation measurement requires admitted execution reader".into(),
            ));
        };
        execution_sum(&[
            std::mem::size_of::<Self>(),
            *retained_decoder_heap,
            execution_manifest_heap(&self.manifest)?,
            self.first_writer.code_git_hash.capacity(),
            self.current.get_ref().capacity(),
        ])
    }

    fn read_execution_chunk(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let WarehouseArtifactReaderSource::Execution { reader, .. } = &self.reader else {
            return Err(io::Error::other("execution reader source mismatch"));
        };
        loop {
            // The exhausted old payload allocation must really drop before a
            // subsequent decoder page and its retained copy are allocated.
            drop(std::mem::take(self.current.get_mut()));
            self.current.set_position(0);
            if self.next_chunk as usize == self.manifest.ordered_chunk_hashes.len() {
                self.finished = true;
                if self.delivered != self.manifest.total_uncompressed_bytes
                    || !execution_digest_matches(
                        std::mem::take(&mut self.complete).finalize().into(),
                        &self.manifest.complete_payload_sha256,
                    )
                {
                    return Err(io::Error::other("execution reconstruction mismatch"));
                }
                return Ok(0);
            }
            let payload = execution_validate_group(
                reader,
                self.next_chunk as usize + 1,
                &self.manifest,
                &self.first_writer,
            )
            .map_err(|error| io::Error::other(error.to_string()))?;
            self.complete.update(&payload);
            self.delivered = self
                .delivered
                .checked_add(payload.len() as u64)
                .ok_or_else(|| io::Error::other("execution payload length overflow"))?;
            self.next_chunk = self
                .next_chunk
                .checked_add(1)
                .ok_or_else(|| io::Error::other("execution chunk count overflow"))?;
            self.current = io::Cursor::new(payload);
            let read = self.current.read(output)?;
            if read != 0 {
                return Ok(read);
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    static EXECUTION_DECODER_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(target_os = "linux", windows))]
fn open_execution_artifact_file(
    mut file: WarehouseFile,
    expected: &WarehouseArtifactManifest,
    additional_bytes: usize,
) -> Result<WarehouseArtifactReader, PersistenceError> {
    use parquet::file::metadata::ParquetMetaData;
    use parquet::file::properties::ReaderProperties;
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    checkpoint::execution_validate_manifest(expected)?;
    if expected.artifact_kind != EXECUTION_ARTIFACT_KIND
        || expected.semantic_version != EXECUTION_ARTIFACT_VERSION
    {
        return Err(execution_profile_error());
    }
    let length =
        usize::try_from(expected.total_uncompressed_bytes).map_err(|_| execution_limit())?;
    let groups = execution_groups(length)?;
    // Before even the fixed preflight scratch, admit the full finite decoder
    // and future page phase. The caller keeps this operation grant unavailable
    // through the returned reader's actual drop, including subsequent Read.
    let mut ledger = alfars_core::resource::AllocationLedger::new(additional_bytes);
    ledger
        .charge_capacity(
            "execution reader inline",
            std::mem::size_of::<WarehouseArtifactReader>(),
        )
        .map_err(|_| execution_limit())?;
    let manifest = execution_clone_manifest(expected, &mut ledger)?;
    let physical_length = execution_native_file_length(&file, &mut ledger)?;
    let phase = execution_sum(&[
        4096,
        ARTIFACT_CHUNK_BYTES,
        execution_reader_bound(groups, execution_footer_bound(groups)?)?,
    ])?;
    ledger
        .charge_capacity("execution reader phase", phase)
        .map_err(|_| execution_limit())?;
    let (footer, _) = preflight_execution_file(&mut file, length, physical_length)?;
    #[cfg(windows)]
    let parent_heap = file.retained_heap_bytes()?;
    #[cfg(not(windows))]
    let parent_heap = 0;
    let source = ExecutionFile {
        file,
        maximum_span: footer.max(execution_add(ARTIFACT_CHUNK_BYTES, 4)?),
        physical_length,
    };
    #[cfg(test)]
    EXECUTION_DECODER_ENTRIES.with(|count| count.set(count.get().checked_add(1).unwrap()));
    let reader = SerializedFileReader::new(source).map_err(|_| execution_profile_error())?;
    if reader.num_row_groups() != groups {
        return Err(execution_profile_error());
    }
    // memory_size counts this closed metadata graph once: row-group schema
    // and column descriptor shared edges are excluded by its HeapSize impls.
    // Type/descriptor/schema Arc targets have at most pointer alignment, so
    // their counted two-usize prefixes need no extra padding on this target.
    if std::mem::align_of::<parquet::schema::types::Type>() > std::mem::align_of::<usize>()
        || std::mem::align_of::<parquet::schema::types::ColumnDescriptor>()
            > std::mem::align_of::<usize>()
        || std::mem::align_of::<parquet::schema::types::SchemaDescriptor>()
            > std::mem::align_of::<usize>()
    {
        return Err(execution_profile_error());
    }
    let retained_decoder_heap = execution_sum(&[
        reader.metadata().memory_size(),
        execution_arc_overhead::<ParquetMetaData>()?,
        execution_arc::<ExecutionFile>()?,
        execution_arc::<ReaderProperties>()?,
        parent_heap,
    ])?;
    let first_writer = execution_first_writer(&reader)?;
    drop(execution_validate_group(
        &reader,
        0,
        &manifest,
        &first_writer,
    )?);
    let output = WarehouseArtifactReader {
        reader: WarehouseArtifactReaderSource::Execution {
            reader,
            retained_decoder_heap,
        },
        manifest,
        first_writer,
        next_chunk: 0,
        current: io::Cursor::new(Vec::new()),
        delivered: 0,
        complete: Sha256::new(),
        finished: false,
    };
    // The source parent was admitted by the caller before this helper. Only
    // the reader's new targets need to fit its additional subgrant here.
    if output
        .retained_allocation_bytes()?
        .checked_sub(parent_heap)
        .ok_or_else(execution_limit)?
        > additional_bytes
    {
        return Err(execution_limit());
    }
    Ok(output)
}

fn execution_validate_reader(
    mut reader: WarehouseArtifactReader,
    expected_context: Option<&ArtifactWriteContext>,
) -> Result<ArtifactWriteContext, PersistenceError> {
    if expected_context.is_some_and(|expected| expected != &reader.first_writer) {
        return Err(PersistenceError::FingerprintMismatch);
    }
    let mut scratch = [0_u8; 4096];
    while reader
        .read(&mut scratch)
        .map_err(|_| PersistenceError::FingerprintMismatch)?
        != 0
    {}
    // Move the context after the decoder, current payload and cloned manifest
    // have actually dropped. No transient context clone is created.
    let WarehouseArtifactReader { first_writer, .. } = reader;
    Ok(first_writer)
}

#[cfg(any(target_os = "linux", windows))]
impl FactorWarehouseStore {
    fn execution_artifact_path(
        &self,
        id: &WarehouseArtifactId,
        kind: &str,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<PathBuf, PersistenceError> {
        validate_sha256_hex(id.as_str(), "execution artifact path id")?;
        let directory = if is_query_index_artifact(kind) {
            "index"
        } else {
            "artifacts"
        };
        let components = ["objects", directory, &id.as_str()[..2], id.as_str()];
        let path_bytes = execution_native_path_bytes(&self.inner.canonical_root, &components)?;
        let length = execution_add(path_bytes, ".parquet".len())?;
        ledger
            .charge_capacity(
                "execution artifact path",
                execution_add(std::mem::size_of::<PathBuf>(), length)?,
            )
            .map_err(|_| execution_limit())?;
        let mut path = PathBuf::new();
        path.try_reserve_exact(length)
            .map_err(|_| execution_limit())?;
        ledger
            .charge_capacity(
                "execution artifact path capacity",
                path.capacity()
                    .checked_sub(length)
                    .ok_or_else(execution_limit)?,
            )
            .map_err(|_| execution_limit())?;
        path.push(&self.inner.canonical_root);
        for component in components {
            path.push(component);
        }
        // The complete leaf including its extension was reserved before push.
        path.set_extension("parquet");
        Ok(path)
    }

    #[cfg(windows)]
    fn execution_publication_metadata_bound(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize), PersistenceError> {
        // These constants describe only generated name lengths; they are not
        // data fixtures and are never written to the warehouse.
        const ID_SLOT: &str = "0000000000000000000000000000000000000000000000000000000000000000";
        const FILE_SLOT: &str =
            "0000000000000000000000000000000000000000000000000000000000000000.parquet";
        let root = &self.inner.canonical_root;
        let staged_parent = windows::execution_path_shape(root, &["staging", ID_SLOT])?;
        let final_parent = windows::execution_path_shape(root, &["objects", "artifacts", "00"])?;
        let staged =
            windows::execution_path_shape(root, &["staging", ID_SLOT, "artifact.parquet"])?;
        let final_path =
            windows::execution_path_shape(root, &["objects", "artifacts", "00", FILE_SLOT])?;
        let groups = execution_groups(capacity)?;
        let hashes = execution_mul(
            groups - 1,
            execution_add(std::mem::size_of::<String>(), 64)?,
        )?;
        let manifest_heap = execution_add(283, hashes)?;
        let manifest_owner = execution_add(
            std::mem::size_of::<WarehouseArtifactManifest>(),
            manifest_heap,
        )?;
        let parent_directory = staged_parent
            .directory_owned_bytes()
            .map_err(windows::execution_directory_error)?
            .max(
                final_parent
                    .directory_owned_bytes()
                    .map_err(windows::execution_directory_error)?,
            );
        let file = windows::execution_file_owned_bound(staged_parent)?
            .max(windows::execution_file_owned_bound(final_parent)?);
        let source_binding = windows::execution_binding_owned_bound(staged_parent)?
            .max(windows::execution_binding_owned_bound(final_parent)?)
            .checked_sub(std::mem::size_of::<windows::PreparedBinding>())
            .ok_or_else(execution_limit)?;
        let collision = execution_add(execution_arc_overhead::<WarehouseFile>()?, file)?;
        let prepared = execution_sum(&[
            std::mem::size_of::<PreparedArtifact>(),
            path_text(root)?.len(),
            self.inner.config.research_namespace.len(),
            64,
            manifest_heap,
            ARTIFACT_CHUNK_BYTES,
            staged.path_bytes,
            final_path.path_bytes,
            64,
            64,
            source_binding,
            collision,
        ])?;
        let path_header = std::mem::size_of::<PathBuf>();
        let current_path = staged_parent.path_bytes.max(final_parent.path_bytes);
        let paths = execution_sum(&[
            execution_mul(6, path_header)?,
            staged.path_bytes,
            final_path.path_bytes,
            staged_parent.path_bytes,
            current_path,
            staged.path_bytes,
            final_path.path_bytes,
        ])?;
        let rebound = staged_parent
            .rebound_bytes()
            .map_err(windows::execution_directory_error)?
            .max(
                final_parent
                    .rebound_bytes()
                    .map_err(windows::execution_directory_error)?,
            );
        let rename_prefix = execution_layout(&[
            execution_layout_field::<u32>(),
            execution_layout_field::<*mut core::ffi::c_void>(),
            execution_layout_field::<u32>(),
            execution_layout_field::<[u16; 1]>(),
        ])?;
        let native = execution_sum(&[
            staged
                .native_bytes()
                .map_err(windows::execution_directory_error)?,
            final_path
                .native_bytes()
                .map_err(windows::execution_directory_error)?,
            rename_prefix,
            execution_mul(2, execution_add(final_path.path_bytes, 1)?)?,
            execution_mul(2, std::mem::size_of::<winsafe::WString>())?,
            execution_mul(2, execution_add(staged.path_bytes, 1)?)?,
            execution_mul(2, execution_add(final_path.path_bytes, 1)?)?,
        ])?;
        let metadata = execution_sum(&[
            std::mem::size_of::<WarehouseExecutionArtifactPlan<'_>>(),
            manifest_owner,
            prepared,
            execution_mul(65, groups - 1)?
                .checked_sub(1)
                .ok_or_else(execution_limit)?,
            paths,
            execution_mul(4, file)?,
            execution_mul(4, parent_directory)?,
            rebound,
            native,
            windows::execution_identity_scratch_bytes()?,
            execution_mul(6, std::mem::size_of::<Sha256>())?,
            6 * 64,
            36,
        ])?;
        Ok((metadata, prepared))
    }

    fn execution_publication_peak(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize, usize), PersistenceError> {
        let groups = execution_groups(capacity)?;
        let (metadata, prepared) = self.execution_publication_metadata_bound(capacity)?;
        let encode = execution_add(
            65_536,
            std::mem::size_of::<WarehouseExecutionArtifactPlan<'_>>(),
        )?;
        let writer = execution_add(metadata, execution_writer_bound(groups)?)?;
        let reader = execution_sum(&[
            metadata,
            4096,
            execution_reader_bound(groups, execution_footer_bound(groups)?)?,
        ])?;
        let phases = execution_add(capacity, encode.max(writer).max(reader).max(metadata))?;
        let lower = execution_sum(&[execution_mul(4, capacity)?, 65_536, prepared])?;
        Ok((phases.max(lower), metadata, prepared))
    }

    pub fn plan_execution_artifact<'a>(
        &'a self,
        context: &'a ArtifactWriteContext,
        source_fingerprint: &'a str,
        additional_bytes: usize,
    ) -> Result<WarehouseExecutionArtifactPlan<'a>, PersistenceError> {
        context.validate()?;
        validate_sha256_hex(source_fingerprint, "execution plan source")?;
        if context.code_git_hash.len() > ARTIFACT_CHUNK_BYTES {
            return Err(execution_profile_error());
        }
        let mut ledger = alfars_core::resource::AllocationLedger::new(additional_bytes);
        self.execution_verify_initialized(&mut ledger)?;
        let mut low = 0_usize;
        let mut high = usize::try_from(self.inner.config.max_artifact_bytes)
            .map_err(|_| execution_limit())?
            .min(execution_mul(32_767, ARTIFACT_CHUNK_BYTES)?);
        while low < high {
            let middle = execution_add(low, execution_add(high - low, 1)? / 2)?;
            let fits = self
                .execution_publication_peak(middle)
                .is_ok_and(|(peak, _, _)| peak <= additional_bytes);
            if fits {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        if low == 0 {
            return Err(execution_limit());
        }
        let (operation_grant, publication_metadata, prepared_bound) =
            self.execution_publication_peak(low)?;
        execution_add(low, 65_536)?;
        Ok(WarehouseExecutionArtifactPlan {
            store: self,
            context,
            source_fingerprint,
            storage_limit: self.inner.config.max_artifact_bytes,
            encoded_capacity: low,
            operation_grant,
            publication_metadata,
            prepared_bound,
        })
    }
}

fn execution_physical_digest(
    file: &mut WarehouseFile,
    length: u64,
) -> Result<(u64, [u8; 32]), PersistenceError> {
    use std::io::{Seek, SeekFrom};
    file.seek(SeekFrom::Start(0)).map_err(fs_error)?;
    let mut digest = Sha256::new();
    let mut scratch = [0_u8; 4096];
    let mut read_length = 0_u64;
    loop {
        let count = file.read(&mut scratch).map_err(fs_error)?;
        if count == 0 {
            break;
        }
        read_length = read_length
            .checked_add(count as u64)
            .ok_or_else(execution_limit)?;
        if read_length > length {
            return Err(PersistenceError::FingerprintMismatch);
        }
        digest.update(&scratch[..count]);
    }
    if read_length != length {
        return Err(PersistenceError::FingerprintMismatch);
    }
    Ok((length, digest.finalize().into()))
}

fn execution_attempt(
    id: &WarehouseArtifactId,
    context: &ArtifactWriteContext,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<String, PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.warehouse-operational-attempt\0");
    canonical.string("artifact")?;
    canonical.string(id.as_str())?;
    canonical.u64(context.attempted_at_micros);
    canonical.string(&context.code_git_hash)?;
    let uuid = uuid::Uuid::new_v4();
    let mut text = [0_u8; 36];
    canonical.string(uuid.hyphenated().encode_lower(&mut text))?;
    execution_hex_string(canonical.finish(), ledger)
}

fn execution_prepared_digest(
    root: &Path,
    namespace: &str,
    attempt: &str,
    manifest: &WarehouseArtifactManifest,
    first_writer: &ArtifactWriteContext,
    object: &PreparedObject,
) -> Result<[u8; 32], PersistenceError> {
    let mut canonical = Canonical::domain(b"alfars.prepared-artifact\0");
    canonical.string(path_text(root)?)?;
    canonical.string(namespace)?;
    canonical.string(attempt)?;
    canonical.string(manifest.id.as_str())?;
    canonical.string(&manifest.source_fingerprint)?;
    canonical.u64(first_writer.attempted_at_micros);
    canonical.string(&first_writer.code_git_hash)?;
    canonical.string(&object.file_sha256)?;
    canonical.u64(object.byte_len);
    canonical.string(path_text(&object.final_path)?)?;
    Ok(canonical.finish())
}

#[cfg(any(target_os = "linux", windows))]
impl FactorWarehouseStore {
    pub fn put_execution_artifact(
        &self,
        plan: WarehouseExecutionArtifactPlan<'_>,
        encoder: &dyn CanonicalArtifactEncoder,
        encoded: &Vec<u8>,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.require_writable("put_execution_artifact")?;
        if !std::ptr::eq(self, plan.store)
            || self.inner.config.max_artifact_bytes != plan.storage_limit
            || encoder.artifact_kind() != EXECUTION_ARTIFACT_KIND
            || encoder.semantic_version() != EXECUTION_ARTIFACT_VERSION
            || encoder.source_fingerprint() != plan.source_fingerprint
            || encoded.capacity() > plan.encoded_capacity
            || encoded.len() as u64 > plan.storage_limit
        {
            return Err(execution_limit());
        }
        let (required, metadata, prepared) =
            self.execution_publication_peak(plan.encoded_capacity)?;
        if required != plan.operation_grant
            || metadata != plan.publication_metadata
            || prepared != plan.prepared_bound
        {
            return Err(execution_limit());
        }
        let mut ledger = alfars_core::resource::AllocationLedger::new(
            plan.operation_grant
                .checked_sub(encoded.capacity())
                .ok_or_else(execution_limit)?,
        );
        ledger
            .charge_capacity(
                "execution plan and result inline",
                execution_add(
                    std::mem::size_of::<WarehouseExecutionArtifactPlan<'_>>(),
                    std::mem::size_of::<PreparedArtifact>(),
                )?,
            )
            .map_err(|_| execution_limit())?;
        self.execution_verify_initialized(&mut ledger)?;
        let manifest = execution_plan_manifest(encoder, encoded, &mut ledger)?;
        let final_path =
            self.execution_artifact_path(&manifest.id, &manifest.artifact_kind, &mut ledger)?;
        let attempt = execution_attempt(&manifest.id, plan.context, &mut ledger)?;
        let attempt_dir = execution_native_path(
            &self.inner.canonical_root,
            &["staging", &attempt],
            &mut ledger,
        )?;
        execution_native_create_dirs(&attempt_dir, &mut ledger)?;
        let staged_path = execution_native_path(&attempt_dir, &["artifact.parquet"], &mut ledger)?;
        let (mut strong, staged) =
            match execution_native_open_file_optional(&final_path, &mut ledger)? {
                Some(file) => (file, false),
                None => {
                    let file = execution_native_create_file(&staged_path, &mut ledger)?;
                    let file_bytes = execution_native_file_owned(&file)?;
                    let available = ledger
                        .limit()
                        .checked_sub(ledger.current())
                        .ok_or_else(execution_limit)?;
                    let file = write_execution_artifact_file(
                        file,
                        &manifest,
                        plan.context,
                        encoded,
                        available,
                    )?;
                    execution_native_sync_file(&file, &mut ledger)?;
                    drop(file);
                    ledger.release(file_bytes);
                    (execution_native_open_file(&staged_path, &mut ledger)?, true)
                }
            };
        // Hash, capture the platform's prepared identity, preflight and decode
        // this same held object under the platform's existing writer boundary.
        #[cfg(windows)]
        let actual_path = if staged { &staged_path } else { &final_path };
        ledger
            .charge_capacity("execution physical hash scratch", 4096)
            .map_err(|_| execution_limit())?;
        let physical_length = execution_native_file_length(&strong, &mut ledger)?;
        preflight_execution_file(&mut strong, encoded.len(), physical_length)?;
        let (byte_len, digest) = execution_physical_digest(&mut strong, physical_length)?;
        ledger.release(4096);
        let file_sha256 = execution_hex_string(digest, &mut ledger)?;
        #[cfg(windows)]
        let binding = windows::PreparedBinding::open_execution(actual_path, &strong, &mut ledger)?;
        let strong_bytes = execution_native_file_owned(&strong)?;
        let available = ledger
            .limit()
            .checked_sub(ledger.current())
            .ok_or_else(execution_limit)?;
        let reader = open_execution_artifact_file(strong, &manifest, available)?;
        let first_writer =
            execution_validate_reader(reader, if staged { Some(plan.context) } else { None })?;
        ledger.release(strong_bytes);
        ledger
            .charge_capacity(
                "execution retained first writer",
                first_writer.code_git_hash.capacity(),
            )
            .map_err(|_| execution_limit())?;
        let object = PreparedObject {
            #[cfg(windows)]
            binding,
            staged_path,
            final_path,
            file_sha256,
            byte_len,
        };
        let preparation_fingerprint = execution_hex_string(
            execution_prepared_digest(
                &self.inner.canonical_root,
                &self.inner.config.research_namespace,
                &attempt,
                &manifest,
                &first_writer,
                &object,
            )?,
            &mut ledger,
        )?;
        let canonical_root = execution_native_path(&self.inner.canonical_root, &[], &mut ledger)?;
        let namespace = execution_string(&self.inner.config.research_namespace, &mut ledger)?;
        let output = PreparedArtifact {
            canonical_root,
            namespace,
            attempt,
            manifest,
            first_writer,
            object,
            preparation_fingerprint,
        };
        // Path/manifest/binding headers move into the already charged result;
        // actual retained settlement is checked after all temporary owners drop.
        drop(attempt_dir);
        if output.retained_allocation_bytes()? > prepared {
            return Err(execution_limit());
        }
        Ok(output)
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
impl FactorWarehouseStore {
    pub fn plan_execution_artifact<'a>(
        &'a self,
        _context: &'a ArtifactWriteContext,
        _source_fingerprint: &'a str,
        _additional_bytes: usize,
    ) -> Result<WarehouseExecutionArtifactPlan<'a>, PersistenceError> {
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse artifact requires Linux or Windows".into(),
        ))
    }

    #[allow(clippy::ptr_arg)]
    pub fn put_execution_artifact(
        &self,
        _plan: WarehouseExecutionArtifactPlan<'_>,
        _encoder: &dyn CanonicalArtifactEncoder,
        _encoded: &Vec<u8>,
    ) -> Result<PreparedArtifact, PersistenceError> {
        self.require_writable("put_execution_artifact")?;
        Err(PersistenceError::ResearchUnsupportedFilesystem(
            "execution warehouse artifact requires Linux or Windows".into(),
        ))
    }
}

#[cfg(any(target_os = "linux", windows))]
impl FactorWarehouseStore {
    fn validate_execution_prepared(
        &self,
        artifact: &PreparedArtifact,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        if artifact.canonical_root != self.inner.canonical_root
            || artifact.namespace != self.inner.config.research_namespace
            || !execution_digest_matches(
                execution_prepared_digest(
                    &artifact.canonical_root,
                    &artifact.namespace,
                    &artifact.attempt,
                    &artifact.manifest,
                    &artifact.first_writer,
                    &artifact.object,
                )?,
                &artifact.preparation_fingerprint,
            )
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        checkpoint::execution_validate_manifest(&artifact.manifest)?;
        artifact.first_writer.validate()?;
        let expected_path = self.execution_artifact_path(
            &artifact.manifest.id,
            &artifact.manifest.artifact_kind,
            ledger,
        )?;
        if expected_path != artifact.object.final_path {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let expected_path_bytes =
            execution_add(std::mem::size_of::<PathBuf>(), expected_path.capacity())?;
        drop(expected_path);
        ledger.release(expected_path_bytes);
        let (mut strong, path) =
            match execution_native_open_file_optional(&artifact.object.staged_path, ledger)? {
                Some(file) => (file, &artifact.object.staged_path),
                None => (
                    execution_native_open_file(&artifact.object.final_path, ledger)?,
                    &artifact.object.final_path,
                ),
            };
        #[cfg(windows)]
        windows::execution_validate_binding(&artifact.object, path, ledger)?;
        ledger
            .charge_capacity("execution prepared physical hash", 4096)
            .map_err(|_| execution_limit())?;
        let physical_length = execution_native_file_length(&strong, ledger)?;
        if artifact.manifest.artifact_kind == EXECUTION_ARTIFACT_KIND {
            let length = usize::try_from(artifact.manifest.total_uncompressed_bytes)
                .map_err(|_| execution_limit())?;
            preflight_execution_file(&mut strong, length, physical_length)?;
        }
        let (length, digest) = execution_physical_digest(&mut strong, physical_length)?;
        ledger.release(4096);
        if length != artifact.object.byte_len
            || !execution_digest_matches(digest, &artifact.object.file_sha256)
        {
            return Err(PersistenceError::FingerprintMismatch);
        }
        let strong_bytes = execution_native_file_owned(&strong)?;
        if artifact.manifest.artifact_kind == EXECUTION_ARTIFACT_KIND {
            let available = ledger
                .limit()
                .checked_sub(ledger.current())
                .ok_or_else(execution_limit)?;
            let reader = open_execution_artifact_file(strong, &artifact.manifest, available)?;
            drop(execution_validate_reader(
                reader,
                Some(&artifact.first_writer),
            )?);
        } else {
            // The shared head and native owners are admitted. This existing
            // other-kind decoder retains its explicit arbitrary-footer
            // qualification; it does not acquire a carrier bound by inclusion.
            drop(validate_artifact_storage(
                path,
                &artifact.manifest,
                Some(&artifact.first_writer),
            )?);
            drop(strong);
        }
        ledger.release(strong_bytes);
        Ok(())
    }
}

#[cfg(windows)]
use windows::{
    execution_create_dirs as execution_native_create_dirs,
    execution_create_file as execution_native_create_file,
    execution_file_length as execution_native_file_length,
    execution_file_owned as execution_native_file_owned,
    execution_open_checkpoint_head_optional as execution_native_open_head_optional,
    execution_open_file as execution_native_open_file,
    execution_open_file_optional as execution_native_open_file_optional,
    execution_open_lock as execution_native_open_lock, execution_path as execution_native_path,
    execution_promote_immutable as execution_native_promote_immutable,
    execution_sync_dir as execution_native_sync_dir,
    execution_write_checkpoint_head as execution_native_write_checkpoint_head,
};

#[cfg(target_os = "linux")]
use self::execution_linux_regular_length as execution_native_file_length;

#[cfg(windows)]
fn execution_native_path_bytes(root: &Path, suffix: &[&str]) -> Result<usize, PersistenceError> {
    Ok(windows::execution_path_shape(root, suffix)?.path_bytes)
}

#[cfg(windows)]
fn execution_native_sync_file(
    file: &WarehouseFile,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    file.sync_all_execution(ledger)
}

#[cfg(target_os = "linux")]
fn execution_native_path_bytes(root: &Path, suffix: &[&str]) -> Result<usize, PersistenceError> {
    let text = path_text(root)?;
    if !root.is_absolute()
        || root
            .components()
            .any(|part| !matches!(part, Component::RootDir | Component::Normal(_)))
    {
        return Err(integrity(
            "execution root is not an absolute canonical path",
        ));
    }
    let mut bytes = text.len();
    for name in suffix {
        if name.is_empty() || name.contains(['/', '\0']) || matches!(*name, "." | "..") {
            return Err(integrity("invalid execution path component"));
        }
        bytes = execution_add(bytes, execution_add(usize::from(bytes > 1), name.len())?)?;
    }
    Ok(bytes)
}

#[cfg(target_os = "linux")]
fn execution_native_path(
    root: &Path,
    suffix: &[&str],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<PathBuf, PersistenceError> {
    let bytes = execution_native_path_bytes(root, suffix)?;
    ledger
        .charge_capacity(
            "execution Linux path",
            execution_add(std::mem::size_of::<PathBuf>(), bytes)?,
        )
        .map_err(|_| execution_limit())?;
    let mut path = PathBuf::new();
    path.try_reserve_exact(bytes)
        .map_err(|_| execution_limit())?;
    ledger
        .charge_capacity(
            "execution Linux path capacity",
            path.capacity()
                .checked_sub(bytes)
                .ok_or_else(execution_limit)?,
        )
        .map_err(|_| execution_limit())?;
    path.push(root);
    for name in suffix {
        path.push(name);
    }
    Ok(path)
}

#[cfg(target_os = "linux")]
fn execution_linux_name(
    name: &std::ffi::OsStr,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Vec<u8>, PersistenceError> {
    use std::os::unix::ffi::OsStrExt;
    let bytes = name.as_bytes();
    if bytes.contains(&0) {
        return Err(integrity("NUL in execution path"));
    }
    ledger
        .charge_capacity(
            "execution Linux native name header",
            std::mem::size_of::<Vec<u8>>(),
        )
        .map_err(|_| execution_limit())?;
    let mut output = Vec::new();
    alfars_core::resource::reserve_vec_exact(
        ledger,
        &mut output,
        execution_add(bytes.len(), 1)?,
        "execution Linux native name",
    )
    .map_err(|_| execution_limit())?;
    output.extend_from_slice(bytes);
    output.push(0);
    Ok(output)
}

#[cfg(target_os = "linux")]
fn execution_linux_directory(
    path: &Path,
    create: bool,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Option<Vec<std::os::fd::OwnedFd>>, PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        execution_native_path_bytes(path, &[])?;
        let count = path.components().count();
        ledger
            .charge_capacity(
                "execution Linux directory header",
                std::mem::size_of::<Vec<std::os::fd::OwnedFd>>(),
            )
            .map_err(|_| execution_limit())?;
        let mut guards = Vec::new();
        alfars_core::resource::reserve_vec_exact(
            ledger,
            &mut guards,
            count,
            "execution Linux directory guards",
        )
        .map_err(|_| execution_limit())?;
        guards.push(
            rustix::fs::openat(
                rustix::fs::CWD,
                c"/",
                rustix::fs::OFlags::RDONLY
                    | rustix::fs::OFlags::DIRECTORY
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::empty(),
            )
            .map_err(rustix_error)?,
        );
        for component in path.components().skip(1) {
            let Component::Normal(name) = component else {
                return Err(integrity("noncanonical execution Linux ancestor"));
            };
            let native = execution_linux_name(name, ledger)?;
            let cname = std::ffi::CStr::from_bytes_with_nul(&native)
                .map_err(|_| integrity("invalid native execution name"))?;
            if create {
                match rustix::fs::mkdirat(
                    guards.last().ok_or_else(execution_limit)?,
                    cname,
                    rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR | rustix::fs::Mode::XUSR,
                ) {
                    Ok(()) => (),
                    Err(error) if error == rustix::io::Errno::EXIST => (),
                    Err(error) => return Err(rustix_error(error)),
                }
            }
            let next = rustix::fs::openat(
                guards.last().ok_or_else(execution_limit)?,
                cname,
                rustix::fs::OFlags::RDONLY
                    | rustix::fs::OFlags::DIRECTORY
                    | rustix::fs::OFlags::NOFOLLOW
                    | rustix::fs::OFlags::CLOEXEC,
                rustix::fs::Mode::empty(),
            );
            let native_bytes = execution_add(std::mem::size_of::<Vec<u8>>(), native.capacity())?;
            drop(native);
            ledger.release(native_bytes);
            match next {
                Ok(next) => guards.push(next),
                Err(error) if error == rustix::io::Errno::NOENT && !create => return Ok(None),
                Err(error) => return Err(rustix_error(error)),
            }
        }
        Ok(Some(guards))
    })();
    if !matches!(result, Ok(Some(_))) {
        ledger.release(ledger.current() - start);
    }
    result
}

#[cfg(target_os = "linux")]
fn execution_linux_guards_owned(
    guards: &Vec<std::os::fd::OwnedFd>,
) -> Result<usize, PersistenceError> {
    execution_add(
        std::mem::size_of::<Vec<std::os::fd::OwnedFd>>(),
        execution_mul(
            guards.capacity(),
            std::mem::size_of::<std::os::fd::OwnedFd>(),
        )?,
    )
}

#[cfg(target_os = "linux")]
fn execution_linux_open_file(
    path: &Path,
    flags: rustix::fs::OFlags,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        let parent = path
            .parent()
            .ok_or_else(|| integrity("execution file has no parent"))?;
        let Some(guards) = execution_linux_directory(parent, false, ledger)? else {
            return Ok(None);
        };
        let native = execution_linux_name(
            path.file_name()
                .ok_or_else(|| integrity("execution file has no name"))?,
            ledger,
        )?;
        let name = std::ffi::CStr::from_bytes_with_nul(&native)
            .map_err(|_| integrity("invalid execution leaf"))?;
        ledger
            .charge_capacity("execution Linux file", std::mem::size_of::<File>())
            .map_err(|_| execution_limit())?;
        let opened = rustix::fs::openat(
            guards.last().ok_or_else(execution_limit)?,
            name,
            flags | rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        );
        let file = match opened {
            Ok(file) => file,
            Err(error) if error == rustix::io::Errno::NOENT => return Ok(None),
            Err(error) => return Err(rustix_error(error)),
        };
        execution_linux_regular_length(&file, ledger)?;
        let released = execution_sum(&[
            execution_linux_guards_owned(&guards)?,
            std::mem::size_of::<Vec<u8>>(),
            native.capacity(),
        ])?;
        drop(native);
        drop(guards);
        ledger.release(released);
        Ok(Some(File::from(file)))
    })();
    if !matches!(result, Ok(Some(_))) {
        ledger.release(ledger.current() - start);
    }
    result
}

#[cfg(target_os = "linux")]
fn execution_native_open_file_optional(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<Option<WarehouseFile>, PersistenceError> {
    execution_linux_open_file(path, rustix::fs::OFlags::RDONLY, ledger)
}
#[cfg(target_os = "linux")]
fn execution_native_open_file(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    execution_native_open_file_optional(path, ledger)?.ok_or(PersistenceError::NotFound)
}
#[cfg(target_os = "linux")]
fn execution_native_create_file(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    execution_linux_open_file(
        path,
        rustix::fs::OFlags::RDWR | rustix::fs::OFlags::CREATE | rustix::fs::OFlags::EXCL,
        ledger,
    )?
    .ok_or(PersistenceError::NotFound)
}
#[cfg(target_os = "linux")]
fn execution_native_open_lock(
    path: &Path,
    create: bool,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<WarehouseFile, PersistenceError> {
    let flags = rustix::fs::OFlags::RDWR
        | if create {
            rustix::fs::OFlags::CREATE
        } else {
            rustix::fs::OFlags::empty()
        };
    execution_linux_open_file(path, flags, ledger)?.ok_or(PersistenceError::NotFound)
}
#[cfg(target_os = "linux")]
fn execution_native_file_owned(_: &WarehouseFile) -> Result<usize, PersistenceError> {
    Ok(std::mem::size_of::<File>())
}
#[cfg(target_os = "linux")]
fn execution_native_sync_file(
    file: &WarehouseFile,
    _: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    file.sync_all().map_err(fs_error)
}
#[cfg(target_os = "linux")]
fn execution_native_create_dirs(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let guards =
        execution_linux_directory(path, true, ledger)?.ok_or(PersistenceError::NotFound)?;
    let owned = execution_linux_guards_owned(&guards)?;
    drop(guards);
    ledger.release(owned);
    Ok(())
}
#[cfg(target_os = "linux")]
fn execution_native_sync_dir(
    path: &Path,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let guards =
        execution_linux_directory(path, false, ledger)?.ok_or(PersistenceError::NotFound)?;
    rustix::fs::fsync(guards.last().ok_or_else(execution_limit)?).map_err(rustix_error)?;
    let owned = execution_linux_guards_owned(&guards)?;
    drop(guards);
    ledger.release(owned);
    Ok(())
}

#[cfg(target_os = "linux")]
impl FactorWarehouseStore {
    fn execution_publication_metadata_bound(
        &self,
        capacity: usize,
    ) -> Result<(usize, usize), PersistenceError> {
        use std::os::fd::OwnedFd;
        const ID_SLOT: &str = "0000000000000000000000000000000000000000000000000000000000000000";
        const FILE_SLOT: &str =
            "0000000000000000000000000000000000000000000000000000000000000000.parquet";
        let root = &self.inner.canonical_root;
        let staged_parent = execution_native_path_bytes(root, &["staging", ID_SLOT])?;
        let final_parent = execution_native_path_bytes(root, &["objects", "artifacts", "00"])?;
        let staged = execution_native_path_bytes(root, &["staging", ID_SLOT, "artifact.parquet"])?;
        let final_path =
            execution_native_path_bytes(root, &["objects", "artifacts", "00", FILE_SLOT])?;
        let depth = execution_add(root.components().count(), 3)?;
        let guards = execution_add(
            std::mem::size_of::<Vec<OwnedFd>>(),
            execution_mul(depth, std::mem::size_of::<OwnedFd>())?,
        )?;
        let largest_name = root
            .components()
            .map(|component| component.as_os_str().len())
            .max()
            .unwrap_or(1)
            .max(FILE_SLOT.len());
        let native_name = execution_add(
            std::mem::size_of::<Vec<u8>>(),
            execution_add(largest_name, 1)?,
        )?;
        let groups = execution_groups(capacity)?;
        let manifest_heap = execution_add(
            283,
            execution_mul(
                groups - 1,
                execution_add(std::mem::size_of::<String>(), 64)?,
            )?,
        )?;
        let prepared = execution_sum(&[
            std::mem::size_of::<PreparedArtifact>(),
            path_text(root)?.len(),
            self.inner.config.research_namespace.len(),
            64,
            manifest_heap,
            ARTIFACT_CHUNK_BYTES,
            staged,
            final_path,
            64,
            64,
        ])?;
        let paths = execution_sum(&[
            execution_mul(6, std::mem::size_of::<PathBuf>())?,
            staged,
            final_path,
            staged_parent,
            staged_parent.max(final_parent),
            staged,
            final_path,
        ])?;
        let metadata = execution_sum(&[
            std::mem::size_of::<WarehouseExecutionArtifactPlan<'_>>(),
            std::mem::size_of::<WarehouseArtifactManifest>(),
            manifest_heap,
            prepared,
            execution_mul(65, groups - 1)?
                .checked_sub(1)
                .ok_or_else(execution_limit)?,
            paths,
            execution_mul(4, std::mem::size_of::<File>())?,
            execution_mul(4, guards)?,
            guards,
            execution_mul(2, native_name)?,
            execution_mul(6, std::mem::size_of::<Sha256>())?,
            6 * 64,
            36,
            execution_linux_query_bound()?,
        ])?;
        Ok((metadata, prepared))
    }
}

#[cfg(target_os = "linux")]
fn execution_linux_reconcile_temp(
    directory: &std::os::fd::OwnedFd,
    name: &std::ffi::CStr,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let scratch = execution_mul(2, std::mem::size_of::<rustix::fs::Stat>())?;
    ledger
        .charge_capacity("execution Linux temporary query", scratch)
        .map_err(|_| execution_limit())?;
    let result = (|| {
        if !matches!(
            name.to_bytes(),
            b".publication-generation.tmp" | b".namespace-head.tmp" | b".head.tmp"
        ) {
            return Err(integrity("unknown reserved head temp name"));
        }
        let stat = match rustix::fs::statat(directory, name, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
        {
            Ok(stat) => stat,
            Err(error) if error == rustix::io::Errno::NOENT => return Ok(()),
            Err(error) => return Err(rustix_error(error)),
        };
        let kind = rustix::fs::FileType::from_raw_mode(stat.st_mode);
        if (kind != rustix::fs::FileType::RegularFile && kind != rustix::fs::FileType::Symlink)
            || (kind == rustix::fs::FileType::RegularFile && stat.st_nlink != 1)
        {
            return Err(integrity("reserved head temp has a foreign shape"));
        }
        rustix::fs::unlinkat(directory, name, rustix::fs::AtFlags::empty()).map_err(rustix_error)
    })();
    ledger.release(scratch);
    result
}

#[cfg(target_os = "linux")]
fn execution_linux_write_head(
    directory: &Path,
    temporary: &std::ffi::CStr,
    target: &std::ffi::CStr,
    bytes: &[u8],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        let guards = execution_linux_directory(directory, false, ledger)?
            .ok_or(PersistenceError::NotFound)?;
        let parent = guards.last().ok_or_else(execution_limit)?;
        execution_linux_reconcile_temp(parent, temporary, ledger)?;
        ledger
            .charge_capacity(
                "execution Linux temporary head file",
                std::mem::size_of::<File>(),
            )
            .map_err(|_| execution_limit())?;
        let fd = rustix::fs::openat(
            parent,
            temporary,
            rustix::fs::OFlags::WRONLY
                | rustix::fs::OFlags::CREATE
                | rustix::fs::OFlags::EXCL
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
        )
        .map_err(rustix_error)?;
        let mut file = File::from(fd);
        file.write_all(bytes).map_err(fs_error)?;
        file.sync_all().map_err(fs_error)?;
        drop(file);
        ledger.release(std::mem::size_of::<File>());
        rustix::fs::renameat(parent, temporary, parent, target).map_err(rustix_error)?;
        rustix::fs::fsync(parent).map_err(rustix_error)
    })();
    ledger.release(ledger.current() - start);
    result
}

#[cfg(target_os = "linux")]
fn execution_native_write_checkpoint_head(
    directory: &Path,
    bytes: &[u8],
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    execution_linux_write_head(directory, c".head.tmp", c"head", bytes, ledger)
}

#[cfg(target_os = "linux")]
fn execution_linux_matches_object(
    file: &mut File,
    object: &PreparedObject,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<bool, PersistenceError> {
    let scratch = execution_sum(&[4096, std::mem::size_of::<Sha256>(), 32])?;
    ledger
        .charge_capacity("execution Linux immutable hash", scratch)
        .map_err(|_| execution_limit())?;
    let physical_length = execution_native_file_length(&*file, ledger)?;
    let result = execution_physical_digest(file, physical_length).map(|(length, digest)| {
        length == object.byte_len && execution_digest_matches(digest, &object.file_sha256)
    });
    ledger.release(scratch);
    result
}

#[cfg(target_os = "linux")]
fn execution_native_promote_immutable(
    object: &PreparedObject,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    let start = ledger.current();
    let result = (|| {
        let final_parent = object
            .final_path
            .parent()
            .ok_or_else(|| integrity("final object has no parent"))?;
        let final_guards = execution_linux_directory(final_parent, true, ledger)?
            .ok_or(PersistenceError::NotFound)?;
        if let Some(mut file) = execution_native_open_file_optional(&object.final_path, ledger)? {
            if !execution_linux_matches_object(&mut file, object, ledger)? {
                return Err(PersistenceError::Collision(
                    "content-addressed path contains different bytes".into(),
                ));
            }
            return Ok(());
        }
        {
            let mut source = execution_native_open_file(&object.staged_path, ledger)?;
            if !execution_linux_matches_object(&mut source, object, ledger)? {
                return Err(PersistenceError::FingerprintMismatch);
            }
            drop(source);
            ledger.release(std::mem::size_of::<File>());
        }
        let source_parent = object
            .staged_path
            .parent()
            .ok_or_else(|| integrity("staged object has no parent"))?;
        let source_guards = execution_linux_directory(source_parent, false, ledger)?
            .ok_or(PersistenceError::NotFound)?;
        let source_name = execution_linux_name(
            object
                .staged_path
                .file_name()
                .ok_or_else(|| integrity("staged object has no name"))?,
            ledger,
        )?;
        let target_name = execution_linux_name(
            object
                .final_path
                .file_name()
                .ok_or_else(|| integrity("final object has no name"))?,
            ledger,
        )?;
        let source = std::ffi::CStr::from_bytes_with_nul(&source_name)
            .map_err(|_| integrity("invalid staged object name"))?;
        let target = std::ffi::CStr::from_bytes_with_nul(&target_name)
            .map_err(|_| integrity("invalid final object name"))?;
        rustix::fs::renameat(
            source_guards.last().ok_or_else(execution_limit)?,
            source,
            final_guards.last().ok_or_else(execution_limit)?,
            target,
        )
        .map_err(rustix_error)?;
        let mut published = execution_native_open_file(&object.final_path, ledger)?;
        if !execution_linux_matches_object(&mut published, object, ledger)? {
            return Err(PersistenceError::FingerprintMismatch);
        }
        Ok(())
    })();
    ledger.release(ledger.current() - start);
    result
}

#[cfg(target_os = "linux")]
const EXECUTION_LINUX_GENERATION_PREFIX: &[u8] = b"{\"format_version\":1,\"generation\":";
#[cfg(target_os = "linux")]
const EXECUTION_LINUX_GENERATION_HASH: &[u8] = b",\"deterministic_fingerprint\":\"";
#[cfg(target_os = "linux")]
const EXECUTION_LINUX_GENERATION_MAX: usize =
    EXECUTION_LINUX_GENERATION_PREFIX.len() + 20 + EXECUTION_LINUX_GENERATION_HASH.len() + 66;

#[cfg(target_os = "linux")]
fn execution_linux_generation_digest(generation: u64) -> [u8; 32] {
    let mut canonical = Canonical::domain(b"alfars.warehouse-publication-generation\0");
    canonical.u16(WAREHOUSE_FORMAT_VERSION);
    canonical.u64(generation);
    canonical.finish()
}

#[cfg(target_os = "linux")]
impl FactorWarehouseStore {
    fn execution_read_publication_generation(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<u64, PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let path = execution_native_path(
                &self.inner.canonical_root,
                &["heads", "publication-generation.meta"],
                ledger,
            )?;
            let mut file = execution_native_open_file(&path, ledger)?;
            ledger
                .charge_capacity(
                    "execution Linux generation parse",
                    execution_sum(&[
                        EXECUTION_LINUX_GENERATION_MAX,
                        std::mem::size_of::<Canonical>(),
                        96,
                    ])?,
                )
                .map_err(|_| execution_limit())?;
            let length = usize::try_from(execution_native_file_length(&file, ledger)?)
                .map_err(|_| execution_limit())?;
            if length > EXECUTION_LINUX_GENERATION_MAX
                || length > self.inner.config.max_batch_metadata_bytes
            {
                return Err(integrity("publication generation exceeds canonical bound"));
            }
            let mut bytes = [0_u8; EXECUTION_LINUX_GENERATION_MAX];
            file.read_exact(&mut bytes[..length]).map_err(fs_error)?;
            let body = bytes[..length]
                .strip_prefix(EXECUTION_LINUX_GENERATION_PREFIX)
                .ok_or_else(|| integrity("noncanonical publication generation"))?;
            let count = body.iter().take_while(|byte| byte.is_ascii_digit()).count();
            if count == 0 || count > 20 || (count > 1 && body[0] == b'0') {
                return Err(integrity("invalid publication generation number"));
            }
            let generation = body[..count].iter().try_fold(0_u64, |value, digit| {
                value
                    .checked_mul(10)
                    .and_then(|value| value.checked_add(u64::from(*digit - b'0')))
                    .ok_or_else(|| integrity("publication generation overflow"))
            })?;
            let digest = body[count..]
                .strip_prefix(EXECUTION_LINUX_GENERATION_HASH)
                .and_then(|value| value.strip_suffix(b"\"}"))
                .and_then(|value| std::str::from_utf8(value).ok())
                .ok_or_else(|| integrity("noncanonical publication generation fingerprint"))?;
            if !execution_digest_matches(execution_linux_generation_digest(generation), digest) {
                return Err(PersistenceError::FingerprintMismatch);
            }
            Ok(generation)
        })();
        ledger.release(ledger.current() - start);
        result
    }

    fn advance_execution_publication_generation(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let next = self
                .execution_read_publication_generation(ledger)?
                .checked_add(1)
                .ok_or_else(execution_limit)?;
            ledger
                .charge_capacity(
                    "execution Linux generation encode",
                    execution_sum(&[
                        EXECUTION_LINUX_GENERATION_MAX,
                        20,
                        std::mem::size_of::<Canonical>(),
                        32,
                    ])?,
                )
                .map_err(|_| execution_limit())?;
            let mut output = [0_u8; EXECUTION_LINUX_GENERATION_MAX];
            let mut digits = [0_u8; 20];
            let mut value = next;
            let mut begin = digits.len();
            loop {
                begin -= 1;
                digits[begin] = b'0' + (value % 10) as u8;
                value /= 10;
                if value == 0 {
                    break;
                }
            }
            let mut position = 0;
            for slice in [
                EXECUTION_LINUX_GENERATION_PREFIX,
                &digits[begin..],
                EXECUTION_LINUX_GENERATION_HASH,
            ] {
                output[position..position + slice.len()].copy_from_slice(slice);
                position += slice.len();
            }
            const HEX: &[u8; 16] = b"0123456789abcdef";
            for byte in execution_linux_generation_digest(next) {
                output[position] = HEX[usize::from(byte >> 4)];
                output[position + 1] = HEX[usize::from(byte & 15)];
                position += 2;
            }
            output[position..position + 2].copy_from_slice(b"\"}");
            position += 2;
            if position > self.inner.config.max_batch_metadata_bytes {
                return Err(execution_limit());
            }
            let heads = execution_native_path(&self.inner.canonical_root, &["heads"], ledger)?;
            execution_linux_write_head(
                &heads,
                c".publication-generation.tmp",
                c"publication-generation.meta",
                &output[..position],
                ledger,
            )
        })();
        ledger.release(ledger.current() - start);
        result
    }
}

#[cfg(target_os = "linux")]
fn execution_linux_query_bound() -> Result<usize, PersistenceError> {
    execution_sum(&[
        execution_mul(2, std::mem::size_of::<rustix::fs::Stat>())?,
        execution_mul(2, std::mem::size_of::<rustix::fs::StatFs>())?,
        std::mem::size_of::<File>(),
        128,
    ])
}

#[cfg(target_os = "linux")]
fn execution_linux_regular_length(
    file: impl std::os::fd::AsFd,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<u64, PersistenceError> {
    let scratch = execution_mul(2, std::mem::size_of::<rustix::fs::Stat>())?;
    ledger
        .charge_capacity("execution Linux file query", scratch)
        .map_err(|_| execution_limit())?;
    let result = rustix::fs::fstat(file)
        .map_err(rustix_error)
        .and_then(|stat| {
            if stat.st_nlink != 1
                || rustix::fs::FileType::from_raw_mode(stat.st_mode)
                    != rustix::fs::FileType::RegularFile
            {
                return Err(integrity("execution object is not a unique regular file"));
            }
            u64::try_from(stat.st_size).map_err(|_| execution_limit())
        });
    ledger.release(scratch);
    result
}

#[cfg(target_os = "linux")]
fn execution_linux_validate_heads(
    directory: &std::os::fd::OwnedFd,
    ledger: &mut alfars_core::resource::AllocationLedger,
) -> Result<(), PersistenceError> {
    // The released inventory is pinned to x86_64 Linux. Other targets need
    // their own native query/record inventory before resource acceptance.
    let scratch = execution_sum(&[
        65_543,
        std::mem::size_of::<rustix::fs::RawDir<'_, &std::os::fd::OwnedFd>>(),
        std::mem::size_of::<rustix::fs::RawDirEntry<'_>>(),
        execution_mul(3, std::mem::size_of::<rustix::fs::Stat>())?,
    ])?;
    ledger
        .charge_capacity("execution Linux head scan", scratch)
        .map_err(|_| execution_limit())?;
    let result = (|| {
        let mut buffer = [std::mem::MaybeUninit::<u8>::uninit(); 65_543];
        let mut entries = rustix::fs::RawDir::new(directory, &mut buffer);
        while let Some(entry) = entries.next() {
            let entry = entry.map_err(rustix_error)?;
            let native = entry.file_name();
            let name = native
                .to_str()
                .map_err(|_| integrity("heads entry name is not UTF-8"))?;
            if matches!(name, "." | "..") {
                continue;
            }
            let stat = rustix::fs::statat(directory, native, rustix::fs::AtFlags::SYMLINK_NOFOLLOW)
                .map_err(rustix_error)?;
            let kind = rustix::fs::FileType::from_raw_mode(stat.st_mode);
            if matches!(name, ".publication-generation.tmp" | ".namespace-head.tmp") {
                if kind == rustix::fs::FileType::Symlink {
                    continue;
                }
                if kind != rustix::fs::FileType::RegularFile || stat.st_nlink != 1 {
                    return Err(integrity("reserved head temp has a foreign shape"));
                }
                continue;
            }
            let official = name == "publication-generation.meta"
                || name
                    .strip_suffix(".head")
                    .is_some_and(|key| validate_sha256_hex(key, "namespace head key").is_ok());
            if !official || kind != rustix::fs::FileType::RegularFile || stat.st_nlink != 1 {
                return Err(integrity("heads directory contains a foreign entry"));
            }
        }
        Ok(())
    })();
    ledger.release(scratch);
    result
}

#[cfg(target_os = "linux")]
impl FactorWarehouseStore {
    fn execution_verify_initialized(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
    ) -> Result<(), PersistenceError> {
        let start = ledger.current();
        let result = (|| {
            let root = execution_linux_directory(&self.inner.canonical_root, false, ledger)?
                .ok_or(PersistenceError::NotFound)?;
            let filesystem_query = execution_mul(2, std::mem::size_of::<rustix::fs::StatFs>())?;
            ledger
                .charge_capacity("execution Linux filesystem query", filesystem_query)
                .map_err(|_| execution_limit())?;
            {
                let stat = rustix::fs::fstatfs(root.last().ok_or_else(execution_limit)?)
                    .map_err(rustix_error)?;
                // Explicit GNU coreutils9.7 human_fstype compatibility. The
                // inherited unknown/FUSE allowance is not a locality proof.
                if matches!(
                    stat.f_type as u64,
                    0x00C36400
                        | 0xFF534D42
                        | 0x47504653
                        | 0x0BD00BD0
                        | 0x6969
                        | 0x6E667364
                        | 0xAAD7AAEA
                        | 0x517B
                        | 0xFE534D42
                        | 0xBEEFDEAD
                ) {
                    return Err(PersistenceError::UnsupportedFilesystem(
                        "filesystem is outside the one-host local-filesystem contract".into(),
                    ));
                }
            }
            ledger.release(filesystem_query);
            let before_format = ledger.current();
            {
                ledger
                    .charge_capacity("execution Linux format bytes", 128)
                    .map_err(|_| execution_limit())?;
                let path = execution_native_path(&self.inner.canonical_root, &["format"], ledger)?;
                let mut file = execution_native_open_file(&path, ledger)?;
                let length = usize::try_from(execution_native_file_length(&file, ledger)?)
                    .map_err(|_| execution_limit())?;
                if length != LOCAL_STORE_FORMAT.len() || length > 128 {
                    return Err(integrity("unknown local factor-warehouse format"));
                }
                let mut bytes = [0_u8; 128];
                file.read_exact(&mut bytes[..length]).map_err(fs_error)?;
                if &bytes[..length] != LOCAL_STORE_FORMAT.as_bytes() {
                    return Err(integrity("unknown local factor-warehouse format"));
                }
            }
            ledger.release(ledger.current() - before_format);
            for name in [
                "writer.lock",
                "maintenance.lock",
                "distributed-authority.lock",
            ] {
                let before = ledger.current();
                {
                    let path = execution_native_path(
                        &self.inner.canonical_root,
                        &["locks", name],
                        ledger,
                    )?;
                    let file = execution_native_open_lock(&path, false, ledger)?;
                    file.sync_all().map_err(fs_error)?;
                }
                ledger.release(ledger.current() - before);
            }
            self.execution_read_publication_generation(ledger)?;
            Ok(())
        })();
        ledger.release(ledger.current() - start);
        result
    }

    fn with_execution_writer_lock<T>(
        &self,
        ledger: &mut alfars_core::resource::AllocationLedger,
        operation: impl FnOnce(
            &mut alfars_core::resource::AllocationLedger,
        ) -> Result<T, PersistenceError>,
    ) -> Result<T, PersistenceError> {
        let start = ledger.current();
        let acquired = (|| {
            let root = execution_linux_directory(&self.inner.canonical_root, false, ledger)?
                .ok_or(PersistenceError::NotFound)?;
            let authority_state = self
                .inner
                .coordinator_authority_state
                .load(Ordering::Acquire);
            if authority_state == 1 {
                return Err(PersistenceError::AuthorityBusy);
            }
            let authority = if authority_state == 2 {
                None
            } else {
                let path = execution_native_path(
                    &self.inner.canonical_root,
                    &["locks", "distributed-authority.lock"],
                    ledger,
                )?;
                let file = execution_native_open_lock(&path, false, ledger)?;
                rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockShared)
                    .map_err(|error| {
                        if error == rustix::io::Errno::WOULDBLOCK {
                            PersistenceError::AuthorityBusy
                        } else {
                            rustix_error(error)
                        }
                    })?;
                Some((path, file))
            };
            let writer_path = execution_native_path(
                &self.inner.canonical_root,
                &["locks", "writer.lock"],
                ledger,
            )?;
            let writer = execution_native_open_lock(&writer_path, true, ledger)?;
            writer.try_lock().map_err(|error| match error {
                std::fs::TryLockError::WouldBlock => PersistenceError::WriterBusy,
                std::fs::TryLockError::Error(error) => fs_error(error),
            })?;
            let before_heads = ledger.current();
            {
                let path = execution_native_path(&self.inner.canonical_root, &["heads"], ledger)?;
                let guards = execution_linux_directory(&path, false, ledger)?
                    .ok_or(PersistenceError::NotFound)?;
                let directory = guards.last().ok_or_else(execution_limit)?;
                execution_linux_validate_heads(directory, ledger)?;
                for name in [c".publication-generation.tmp", c".namespace-head.tmp"] {
                    execution_linux_reconcile_temp(directory, name, ledger)?;
                }
                rustix::fs::fsync(directory).map_err(rustix_error)?;
            }
            ledger.release(ledger.current() - before_heads);
            Ok((root, authority, writer_path, writer))
        })();
        let held = match acquired {
            Ok(held) => held,
            Err(error) => {
                ledger.release(ledger.current() - start);
                return Err(error);
            }
        };
        let gate_owned = ledger
            .current()
            .checked_sub(start)
            .ok_or_else(execution_limit)?;
        let result = operation(ledger);
        // Every native lock has a separate open description and no aliases.
        // Drop is the only release and follows the operation's final fsync.
        drop(held);
        ledger.release(gate_owned);
        result
    }
}

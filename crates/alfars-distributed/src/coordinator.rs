//! Single-authority distributed research coordinator facade and submodule tree
//! (Depth-3 module, ADR-021).

use std::collections::BTreeMap;
use std::net::TcpListener;
use std::time::Instant;

use alfars_contracts::domain_ids::distributed::{ResearchTaskId, ResearchWorkerSessionId};
use alfars_data::legacy::research::MiningDataSnapshotId;
use alfars_persistence::ResearchLocalPersistenceStore;

use crate::authority::{
    CredentialRoster, DistributedResearchJournal, FactorWarehouseCoordinatorAuthority,
};
use crate::transfer::ResearchTransferStore;
use crate::types::ResearchWorkerCompatibilityPolicy;

mod lifecycle;
mod sessions;
mod snapshot;
mod wave;

pub struct DistributedResearchCoordinator {
    pub(crate) journal: DistributedResearchJournal,
    pub(crate) journal_store: ResearchLocalPersistenceStore,
    pub(crate) transfer_store: ResearchTransferStore,
    pub(crate) snapshots:
        BTreeMap<MiningDataSnapshotId, alfars_data::legacy::research::MiningDataSnapshotManifest>,
    pub(crate) worker_policy: ResearchWorkerCompatibilityPolicy,
    pub(crate) credential_roster: CredentialRoster,
    pub(crate) listen: String,
    pub(crate) running: bool,
    pub(crate) listener: Option<TcpListener>,
    pub(crate) monotonic_deadlines: BTreeMap<ResearchTaskId, u64>,
    pub(crate) monotonic_origin: Instant,
    pub(crate) last_monotonic_tick: u64,
    pub(crate) session_capacities: BTreeMap<ResearchWorkerSessionId, usize>,
    pub(crate) authority: FactorWarehouseCoordinatorAuthority,
}

#[cfg(test)]
#[cfg(target_os = "linux")]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::io::{self, Cursor, Read};
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;
    use std::thread;
    use std::time::Duration as StdDuration;

    use super::*;
    use crate::authority::FactorWarehouseCoordinatorAuthority;
    use crate::config::{DistributedResearchLaunchConfig, ResearchWorkerCredentialAdmission};
    use crate::coordination_audit::{ResearchCoordinationAuditKind, replay_research_coordination};
    use crate::error::{
        FORMAT_VERSION, hash_canonical, hash_canonical_bytes, sha256_hex_bytes, valid_sha256,
    };
    use crate::task_exec::{execute_cached_research_task, mine_semantic_task_fingerprint};
    use crate::transfer::{
        ResearchTransferBlobDescriptor, ResearchTransferMediaType, ResearchTransferStore,
        ResearchTransferStoreConfig,
    };
    use crate::types::{
        DistributedTaskLimits, LEASE_TTL_MICROS, MAX_JSON_DEPTH, MiningWave, MiningWaveSpec,
        MiningWaveState, RENEW_AFTER_MICROS, ResearchBlobLeaseAuthorization,
        ResearchSemanticOwnerKind, ResearchTaskCheckpoint, ResearchTaskEnvelope,
        ResearchTaskInputKind, ResearchTaskInputOwner, ResearchTaskKind, ResearchTaskLease,
        ResearchTaskResult, ResearchTaskState, ResearchTaskStatus, ResearchWorkerArchitecture,
        ResearchWorkerBinaryAdmission, ResearchWorkerBuild, ResearchWorkerCapability,
        ResearchWorkerCompute, ResearchWorkerDeclaration, ResearchWorkerOperatingSystem,
        ResearchWorkerPlatform, ResearchWorkerSession, ResearchWorkerState,
    };
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_contracts::domain_ids::distributed::{
        DistributedResearchErrorCode, MiningWaveId, MiningWaveSpecId, ResearchTaskId,
        ResearchWorkerId, ResearchWorkerSessionId,
    };
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Date, DateRange, Duration, FrozenClock, Timestamp, TradingDate};
    use alfars_data::legacy::research::{
        LegacyResearchEnvExt, MiningDataSnapshotId, MiningDateImage,
    };
    use alfars_lab::legacy::factor_warehouse::FactorResearchProfile;
    use alfars_lab::legacy::local_mine_legacy::{
        expand_directed_definitions, insert_directed_definition,
    };
    use alfars_lab::legacy::task_graph::records::{ChronologicalFold, FactorDateRange};
    use alfars_lab::{AlfarsLab, LabError};
    use alfars_mine::{MineRunRequest, MineRunSourceDecl};
    use alfars_persistence::{PersistenceError, PersistenceStore};
    use alfars_warehouse::{FactorWarehouseConfig, FalseDiscoveryRateMethod};

    struct CoordinatorFixture {
        coordinator: Option<DistributedResearchCoordinator>,
        warehouse: alfars_warehouse::FactorWarehouseStore,
        launch: DistributedResearchLaunchConfig,
        _warehouse_root: tempfile::TempDir,
        _journal_root: tempfile::TempDir,
        _transfer_root: tempfile::TempDir,
    }

    #[derive(Clone)]
    struct AuthenticExecutionEvidence {
        lease: ResearchTaskLease,
        result: ResearchTaskResult,
        result_bytes: Vec<u8>,
        manifest_bytes: Vec<u8>,
        payload_bytes: Vec<u8>,
        cache: ResearchTransferStore,
        _cache_root: std::sync::Arc<tempfile::TempDir>,
        member_count: usize,
    }

    fn authentic_execution() -> AuthenticExecutionEvidence {
        static EVIDENCE: std::sync::OnceLock<AuthenticExecutionEvidence> =
            std::sync::OnceLock::new();
        EVIDENCE
            .get_or_init(|| {
                let anchor = "distributed_mining_windows_worker_linux_authority_real_data";
                let fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
                    anchor,
                    Date::from_civil(2024, 6, 12).unwrap(),
                    Date::from_civil(2024, 6, 19).unwrap(),
                    None,
                );
                let mut instrument_ids = fixture
                    .symbols
                    .iter()
                    .map(|symbol| {
                        alfars_data::storage::sources::stable_instrument_id(symbol).as_u64()
                    })
                    .collect::<Vec<_>>();
                instrument_ids.sort_unstable();
                instrument_ids.dedup();
                let date_images = vec![
                    MiningDateImage {
                        role: alfars_data::legacy::research::MiningDateImageRole::Train,
                        fold_ordinal: Some(0),
                        range: DateRange::new(
                            Date::from_civil(2024, 6, 12).unwrap(),
                            Date::from_civil(2024, 6, 13).unwrap(),
                        )
                        .unwrap(),
                    },
                    MiningDateImage {
                        role: alfars_data::legacy::research::MiningDateImageRole::Validation,
                        fold_ordinal: Some(0),
                        range: DateRange::new(
                            Date::from_civil(2024, 6, 14).unwrap(),
                            Date::from_civil(2024, 6, 17).unwrap(),
                        )
                        .unwrap(),
                    },
                    MiningDateImage {
                        role: alfars_data::legacy::research::MiningDateImageRole::FinalHoldout,
                        fold_ordinal: None,
                        range: DateRange::new(
                            Date::from_civil(2024, 6, 18).unwrap(),
                            Date::from_civil(2024, 6, 19).unwrap(),
                        )
                        .unwrap(),
                    },
                ];
                let research = alfars_core::time::ResearchCtx::new(
                    alfars_core::time::ResearchCutoff::Instant(fixture.as_of),
                    1,
                );
                let visibility = alfars_core::time::VisibilityCtx::Research(research);
                let task_cap = 1024usize * 1024 * 1024;
                let manifest = fixture
                    .env
                    .mining_data_snapshot(
                        &visibility,
                        &alfars_data::legacy::research::MiningDataSnapshotRequest {
                            format_version: FORMAT_VERSION,
                            dataset: fixture.table.1,
                            range: fixture.window,
                            cutoff: fixture.as_of,
                            generation: 1,
                            market: "CN".into(),
                            frequency: alfars_core::time::Frequency::D1,
                            universe_selection_fingerprint: "f".repeat(64),
                            instrument_ids: instrument_ids.clone(),
                            date_images: date_images.clone(),
                            max_manifest_members: 64,
                            max_manifest_bytes: 8 * 1024 * 1024,
                            max_snapshot_bytes: 1024 * 1024 * 1024,
                            max_task_allocation_bytes: task_cap,
                        },
                    )
                    .unwrap();
                let manifest_bytes = manifest.canonical_bytes().unwrap();
                let cache_root = std::sync::Arc::new(private_root());
                let maximum_blob = manifest
                    .members
                    .iter()
                    .map(|member| member.byte_len)
                    .chain(std::iter::once(manifest_bytes.len() as u64))
                    .max()
                    .unwrap()
                    .max(8 * 1024 * 1024);
                let cache = ResearchTransferStore::open(&ResearchTransferStoreConfig {
                    root: cache_root.path().to_path_buf(),
                    max_blob_bytes: maximum_blob,
                    max_total_bytes: manifest
                        .total_bytes
                        .checked_add(manifest_bytes.len() as u64)
                        .and_then(|bytes| bytes.checked_add(8 * 1024 * 1024))
                        .unwrap(),
                    max_blob_count: manifest.members.len() + 2,
                    buffer_bytes: 64 * 1024,
                    max_task_allocation_bytes: task_cap,
                })
                .unwrap();
                let manifest_descriptor = ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: sha256_hex_bytes(&manifest_bytes).unwrap(),
                    byte_len: manifest_bytes.len() as u64,
                    media_type: ResearchTransferMediaType::DataSnapshotManifest,
                };
                cache
                    .admit(&manifest_descriptor, &mut Cursor::new(&manifest_bytes))
                    .unwrap();
                for member in &manifest.members {
                    let mut reader = fixture
                        .env
                        .open_mining_data_member(
                            &visibility,
                            &manifest,
                            &member.relative_name,
                            task_cap,
                        )
                        .unwrap();
                    cache
                        .admit(
                            &ResearchTransferBlobDescriptor {
                                format_version: FORMAT_VERSION,
                                sha256: member.sha256.clone(),
                                byte_len: member.byte_len,
                                media_type: ResearchTransferMediaType::DataSnapshotMember,
                            },
                            &mut reader,
                        )
                        .unwrap();
                }
                let request = MineRunRequest {
                    objective: "rank_ic".into(),
                    universe: instrument_ids,
                    operators: vec!["add".into(), "sub".into(), "mul".into()],
                    fields: vec!["close".into(), "prev_close".into(), "volume".into()],
                    train: date_images[0].range,
                    validation: date_images[1].range,
                    test: None,
                    budget: 8,
                    max_task_allocation_bytes: task_cap as u64,
                    source: MineRunSourceDecl::Gp,
                };
                request.validate().unwrap();
                let request_fingerprint = request.deterministic_fingerprint().unwrap();
                let task_id = ResearchTaskId::from_digest(
                    hash_canonical_bytes(
                        b"alfars.authentic-distributed-test-task\0",
                        &(manifest.id.as_str(), request_fingerprint.as_str()),
                    )
                    .unwrap(),
                );
                let semantic_task_fingerprint = mine_semantic_task_fingerprint(
                    &manifest.id,
                    0,
                    &request_fingerprint,
                    17,
                    task_cap,
                )
                .unwrap();
                let payload = alfars_mine::DistributedMineDiscoveryPayload {
                    format_version: FORMAT_VERSION,
                    request: request.clone(),
                    request_ordinal: 0,
                    task_fingerprint: semantic_task_fingerprint,
                    deterministic_seed: 17,
                    max_task_allocation_bytes: task_cap,
                };
                let payload_bytes = payload.encode_canonical().unwrap();
                let payload_descriptor = ResearchTransferBlobDescriptor {
                    format_version: FORMAT_VERSION,
                    sha256: sha256_hex_bytes(&payload_bytes).unwrap(),
                    byte_len: payload_bytes.len() as u64,
                    media_type: ResearchTransferMediaType::MineDiscoveryPayload,
                };
                cache
                    .admit(&payload_descriptor, &mut Cursor::new(&payload_bytes))
                    .unwrap();
                let request_bytes = request.encode_canonical().unwrap();
                let mut envelope = ResearchTaskEnvelope {
                    format_version: FORMAT_VERSION,
                    task_id,
                    wave_id: MiningWaveId::parse("b".repeat(64)).unwrap(),
                    kind: ResearchTaskKind::DiscoveryFold,
                    ordinal: 0,
                    data_snapshot_id: manifest.id.clone(),
                    data_manifest: manifest_descriptor,
                    permitted_date_images: date_images[..2].to_vec(),
                    input_owners: vec![
                        ResearchTaskInputOwner {
                            kind: ResearchTaskInputKind::DataSnapshot,
                            owner_id: manifest.id.as_str().to_string(),
                            owner_sha256: sha256_hex_bytes(&manifest_bytes).unwrap(),
                        },
                        ResearchTaskInputOwner {
                            kind: ResearchTaskInputKind::MineRun,
                            owner_id: request_fingerprint,
                            owner_sha256: sha256_hex_bytes(&request_bytes).unwrap(),
                        },
                    ],
                    payload: payload_descriptor,
                    required_capability: ResearchWorkerCapability::CpuMineDataCacheV1,
                    deterministic_seed: 17,
                    limits: DistributedTaskLimits::new(
                        64,
                        8 * 1024 * 1024,
                        1024 * 1024 * 1024,
                        2,
                        2,
                        4,
                        64,
                        32,
                        8 * 1024 * 1024,
                        8 * 1024 * 1024,
                        256 * 1024 * 1024,
                        512 * 1024 * 1024,
                        2,
                        1,
                        task_cap,
                    )
                    .unwrap(),
                    fingerprint: String::new(),
                };
                envelope.fingerprint =
                    hash_canonical(b"alfars.research-task-envelope\0", &envelope).unwrap();
                let lease = ResearchTaskLease {
                    format_version: FORMAT_VERSION,
                    envelope,
                    worker_session_id: ResearchWorkerSessionId::parse("c".repeat(64)).unwrap(),
                    fencing_epoch: 1,
                    coordinator_generation: 1,
                    lease_ttl: Duration::from_micros(LEASE_TTL_MICROS),
                    renew_after: Duration::from_micros(RENEW_AFTER_MICROS),
                };
                let first = execute_cached_research_task(&lease, &cache, None).unwrap();
                let second =
                    execute_cached_research_task(&lease, &cache, Some(&first.checkpoint_bytes))
                        .unwrap();
                assert_eq!(first.result, second.result);
                assert_eq!(first.result_bytes, second.result_bytes);
                AuthenticExecutionEvidence {
                    lease,
                    result: first.result,
                    result_bytes: first.result_bytes,
                    manifest_bytes,
                    payload_bytes,
                    cache,
                    _cache_root: cache_root,
                    member_count: manifest.members.len(),
                }
            })
            .clone()
    }

    fn private_root() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        root
    }

    fn test_limits() -> DistributedTaskLimits {
        DistributedTaskLimits::new(
            16,
            1024 * 1024,
            8 * 1024 * 1024,
            8,
            4,
            8,
            64,
            16,
            1024 * 1024,
            1024 * 1024,
            1024 * 1024,
            1024 * 1024,
            8,
            4,
            8 * 1024 * 1024,
        )
        .unwrap()
    }

    fn profile() -> FactorResearchProfile {
        let fold = |train_start, train_end, validation_start, validation_end| ChronologicalFold {
            train: FactorDateRange {
                start: TradingDate::from_days(train_start),
                end: TradingDate::from_days(train_end),
            },
            validation: FactorDateRange {
                start: TradingDate::from_days(validation_start),
                end: TradingDate::from_days(validation_end),
            },
        };
        let mut profile = FactorResearchProfile {
            family_alias: "distributed-test-family".into(),
            family_description: "Distributed research infrastructure lower bound".into(),
            market: "CN".into(),
            universe: "cap_top(64)".into(),
            fdr_method: FalseDiscoveryRateMethod::BenjaminiHochberg,
            fdr_alpha: 0.05,
            minimum_effect: 0.01,
            desired_power: 0.8,
            actor: "distributed-test".into(),
            window: DateRange::new(Date::from_days(1), Date::from_days(40)).unwrap(),
            folds: vec![fold(1, 10, 11, 15), fold(16, 25, 26, 30)],
            final_holdout: DateRange::new(Date::from_days(31), Date::from_days(40)).unwrap(),
            bins: 5,
            booksize: 1_000_000.0,
            capacity_booksize: 1_000_000.0,
            participation_cap: 0.05,
            max_task_allocation_bytes: 64 * 1024 * 1024,
            deterministic_fingerprint: String::new(),
        };
        profile.deterministic_fingerprint =
            hash_canonical(b"alfars.factor-research-profile\0", &profile).unwrap();
        profile.validate().unwrap();
        profile
    }

    fn discovery_requests(profile: &FactorResearchProfile) -> Vec<MineRunRequest> {
        profile
            .folds
            .iter()
            .map(|fold| MineRunRequest {
                objective: "rank_ic".into(),
                universe: vec![1, 2, 3],
                operators: vec!["add".into(), "ts_mean".into()],
                fields: vec!["close".into(), "volume".into()],
                train: DateRange::new(
                    Date::try_from(fold.train.start).unwrap(),
                    Date::try_from(fold.train.end).unwrap(),
                )
                .unwrap(),
                validation: DateRange::new(
                    Date::try_from(fold.validation.start).unwrap(),
                    Date::try_from(fold.validation.end).unwrap(),
                )
                .unwrap(),
                test: None,
                budget: 20,
                max_task_allocation_bytes: 8 * 1024 * 1024,
                source: MineRunSourceDecl::Gp,
            })
            .collect()
    }

    fn wave_spec() -> MiningWaveSpec {
        let profile = profile();
        MiningWaveSpec::new(
            "distributed-test".into(),
            profile.clone(),
            alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse("9".repeat(64))
                .unwrap(),
            MiningDataSnapshotId::parse("a".repeat(64)).unwrap(),
            discovery_requests(&profile),
            test_limits(),
        )
        .unwrap()
    }

    fn launch(journal_root: &Path, transfer_root: &Path) -> DistributedResearchLaunchConfig {
        DistributedResearchLaunchConfig {
            format_version: FORMAT_VERSION,
            listen: "127.0.0.1:0".into(),
            journal_schema: "distributed-research-v1".into(),
            journal_root: journal_root.to_path_buf(),
            journal_max_key_bytes: 256,
            journal_max_record_bytes: 8 * 1024 * 1024,
            journal_max_records: 256,
            journal_max_state_bytes: 64 * 1024 * 1024,
            journal_max_stale_tmp_entries: 16,
            journal_max_task_allocation_bytes: 128 * 1024 * 1024,
            transfer_root: transfer_root.to_path_buf(),
            transfer_max_blob_bytes: 8 * 1024 * 1024,
            transfer_max_total_bytes: 64 * 1024 * 1024,
            transfer_max_blob_count: 256,
            transfer_buffer_bytes: 4096,
            transfer_max_task_allocation_bytes: 64 * 1024 * 1024,
            credential_roster: vec![ResearchWorkerCredentialAdmission {
                node_name: "linux-one".into(),
                credential_sha256: "c".repeat(64),
            }],
            code_git_hash: "a".repeat(40),
            cargo_lock_sha256: "b".repeat(64),
            rustc_semver: "rustc 1.97.0".into(),
            feature_fingerprint: "d".repeat(64),
            allowed_binaries: vec![ResearchWorkerBinaryAdmission {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
                binary_sha256: "e".repeat(64),
            }],
        }
    }

    fn fixture() -> CoordinatorFixture {
        let warehouse_root = private_root();
        let journal_root = private_root();
        let transfer_root = private_root();
        let warehouse_config = FactorWarehouseConfig {
            format_version: alfars_warehouse::WAREHOUSE_FORMAT_VERSION,
            research_namespace: "distributed-test".into(),
            root: warehouse_root.path().to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        };
        let warehouse = alfars_warehouse::FactorWarehouseStore::open(&warehouse_config)
            .expect("open test warehouse");
        warehouse.initialize().unwrap();
        let mut launch = launch(journal_root.path(), transfer_root.path());
        launch.validate().unwrap();
        let coordinator =
            DistributedResearchCoordinator::open(&launch, Timestamp::from_micros(10), &warehouse)
                .unwrap();
        CoordinatorFixture {
            coordinator: Some(coordinator),
            warehouse,
            launch,
            _warehouse_root: warehouse_root,
            _journal_root: journal_root,
            _transfer_root: transfer_root,
        }
    }

    fn test_lab(at_micros: u64, storage_id: u64) -> AlfarsLab {
        let clock = FrozenClock::new(Timestamp::from_micros(at_micros));
        let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(storage_id));
        AlfarsLab::new(
            Box::new(clock),
            PersistenceStore::new(StorageHandle::new(storage_id), "distributed-test".into()),
            audit,
        )
    }

    fn descriptor(
        marker: u8,
        media_type: ResearchTransferMediaType,
    ) -> ResearchTransferBlobDescriptor {
        ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: format!("{marker:02x}").repeat(32),
            byte_len: 10,
            media_type,
        }
    }

    fn lease_fixture(
        coordinator: &mut DistributedResearchCoordinator,
    ) -> (ResearchTaskLease, ResearchBlobLeaseAuthorization) {
        let task_id = ResearchTaskId::parse("1".repeat(64)).unwrap();
        let worker_id = ResearchWorkerId::from_digest(
            hash_canonical_bytes(
                b"alfars.research-worker\0",
                &("linux-one", "c".repeat(64).as_str()),
            )
            .unwrap(),
        );
        let session_id = ResearchWorkerSessionId::parse("3".repeat(64)).unwrap();
        let envelope = ResearchTaskEnvelope {
            format_version: FORMAT_VERSION,
            task_id: task_id.clone(),
            wave_id: MiningWaveId::parse("4".repeat(64)).unwrap(),
            kind: ResearchTaskKind::DiscoveryFold,
            ordinal: 0,
            data_snapshot_id: MiningDataSnapshotId::parse("5".repeat(64)).unwrap(),
            data_manifest: descriptor(0x66, ResearchTransferMediaType::DataSnapshotManifest),
            permitted_date_images: Vec::new(),
            input_owners: Vec::new(),
            payload: descriptor(0x77, ResearchTransferMediaType::MineDiscoveryPayload),
            required_capability: ResearchWorkerCapability::CpuMineDataCacheV1,
            deterministic_seed: 1,
            limits: test_limits(),
            fingerprint: "8".repeat(64),
        };
        let session = ResearchWorkerSession {
            format_version: FORMAT_VERSION,
            worker_id: worker_id.clone(),
            node_name: "linux-one".into(),
            session_id: session_id.clone(),
            coordinator_generation: coordinator.journal.coordinator_generation,
            state: ResearchWorkerState::Active,
            build: ResearchWorkerBuild {
                code_git_hash: "a".repeat(40),
                cargo_lock_sha256: "b".repeat(64),
                rustc_semver: "rustc 1.97.0".into(),
                feature_fingerprint: "d".repeat(64),
                binary_sha256: "e".repeat(64),
            },
            platform: ResearchWorkerPlatform {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
            },
            capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
            registered_at: Timestamp::from_micros(10),
        };
        coordinator
            .journal
            .task_envelopes
            .insert(task_id.clone(), envelope.clone());
        coordinator.journal.tasks.insert(
            task_id.clone(),
            ResearchTaskStatus {
                format_version: FORMAT_VERSION,
                task_id: task_id.clone(),
                state: ResearchTaskState::Leased,
                worker_session_id: Some(session_id.clone()),
                fencing_epoch: 7,
                checkpoint: None,
                result: None,
                terminal_error: None,
            },
        );
        coordinator.journal.sessions.insert(worker_id, session);
        coordinator
            .monotonic_deadlines
            .insert(task_id.clone(), u64::MAX);
        let lease = ResearchTaskLease {
            format_version: FORMAT_VERSION,
            envelope,
            worker_session_id: session_id.clone(),
            fencing_epoch: 7,
            coordinator_generation: coordinator.journal.coordinator_generation,
            lease_ttl: Duration::from_micros(LEASE_TTL_MICROS),
            renew_after: Duration::from_micros(RENEW_AFTER_MICROS),
        };
        let authorization = ResearchBlobLeaseAuthorization {
            format_version: FORMAT_VERSION,
            task_id,
            task_fingerprint: lease.envelope.fingerprint.clone(),
            worker_session_id: session_id,
            coordinator_generation: coordinator.journal.coordinator_generation,
            fencing_epoch: 7,
        };
        (lease, authorization)
    }

    fn worker_declaration() -> ResearchWorkerDeclaration {
        ResearchWorkerDeclaration {
            format_version: FORMAT_VERSION,
            node_name: "linux-one".into(),
            build: ResearchWorkerBuild {
                code_git_hash: "a".repeat(40),
                cargo_lock_sha256: "b".repeat(64),
                rustc_semver: "rustc 1.97.0".into(),
                feature_fingerprint: "d".repeat(64),
                binary_sha256: "e".repeat(64),
            },
            platform: ResearchWorkerPlatform {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
            },
            capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
            max_concurrent_tasks: 1,
            max_task_allocation_bytes: 8 * 1024 * 1024,
        }
    }

    fn install_discovering_wave(
        coordinator: &mut DistributedResearchCoordinator,
        lease: &ResearchTaskLease,
    ) {
        let spec = wave_spec();
        coordinator
            .journal
            .specs
            .insert(spec.spec_id.clone(), spec.clone());
        coordinator.journal.waves.insert(
            lease.envelope.wave_id.clone(),
            MiningWave {
                format_version: FORMAT_VERSION,
                id: lease.envelope.wave_id.clone(),
                spec_id: spec.spec_id,
                sequence: 1,
                state: MiningWaveState::Discovering,
                coordinator_generation: coordinator.journal.coordinator_generation,
                profile_fingerprint: spec.profile.deterministic_fingerprint,
                research_scope_id: spec.research_scope_id,
                data_snapshot_id: lease.envelope.data_snapshot_id.clone(),
                discovery_task_count: 1,
                discovery_completed_task_count: 0,
                directed_candidate_count: 0,
                terminal_error: None,
                warehouse_batch_id: None,
                created_at: Timestamp::from_micros(10),
                updated_at: Timestamp::from_micros(10),
            },
        );
    }

    fn audit_path() -> Vec<alfars_audit::SignedAuditEvent> {
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let evidence = authentic_execution();
        let (mut seed_lease, _) = lease_fixture(&mut coordinator);
        let operational_task_id = seed_lease.envelope.task_id.clone();
        let operational_wave_id = seed_lease.envelope.wave_id.clone();
        seed_lease.envelope = evidence.lease.envelope.clone();
        seed_lease.envelope.task_id = operational_task_id;
        seed_lease.envelope.wave_id = operational_wave_id;
        seed_lease.envelope.fingerprint = String::new();
        seed_lease.envelope.fingerprint =
            hash_canonical(b"alfars.research-task-envelope\0", &seed_lease.envelope).unwrap();
        coordinator.journal.task_envelopes.insert(
            seed_lease.envelope.task_id.clone(),
            seed_lease.envelope.clone(),
        );
        coordinator
            .transfer_store
            .admit(
                &seed_lease.envelope.payload,
                &mut Cursor::new(&evidence.payload_bytes),
            )
            .unwrap();
        install_discovering_wave(&mut coordinator, &seed_lease);
        let initial_session_id = seed_lease.worker_session_id.clone();
        let initial_status = coordinator
            .journal
            .tasks
            .get_mut(&seed_lease.envelope.task_id)
            .unwrap();
        initial_status.state = ResearchTaskState::Ready;
        initial_status.worker_session_id = None;
        initial_status.fencing_epoch = 0;
        coordinator.monotonic_deadlines.clear();
        coordinator
            .session_capacities
            .insert(initial_session_id.clone(), 1);
        let payload =
            alfars_mine::DistributedMineDiscoveryPayload::decode_canonical(&evidence.payload_bytes)
                .unwrap();
        let checkpoint_bytes = alfars_mine::DistributedMineCheckpoint::started(&payload)
            .unwrap()
            .encode_canonical()
            .unwrap();
        let checkpoint_descriptor = ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: sha256_hex_bytes(&checkpoint_bytes).unwrap(),
            byte_len: checkpoint_bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryCheckpoint,
        };
        coordinator
            .transfer_store
            .admit(&checkpoint_descriptor, &mut Cursor::new(&checkpoint_bytes))
            .unwrap();
        coordinator.persist_journal(&coordinator.journal).unwrap();
        let old_worker = coordinator.journal.sessions.keys().next().unwrap().clone();
        let mut lab = test_lab(20, 13);
        coordinator
            .append_single_audit(
                &mut lab,
                crate::authority::PendingCoordinationAudit {
                    kind: ResearchCoordinationAuditKind::AuthorityOpened,
                    wave_id: None,
                    worker_id: None,
                    session_id: None,
                    task_id: None,
                    fencing_epoch: None,
                    owner_ids: Vec::new(),
                    error: None,
                },
            )
            .unwrap();
        let granted = coordinator
            .lease_research_tasks(&mut lab, &initial_session_id, 1)
            .unwrap()
            .leases
            .into_iter()
            .next()
            .unwrap();
        coordinator
            .checkpoint_research_task(
                &mut lab,
                &granted,
                &ResearchTaskCheckpoint {
                    format_version: FORMAT_VERSION,
                    task_id: granted.envelope.task_id.clone(),
                    sequence: 1,
                    task_fingerprint: granted.envelope.fingerprint.clone(),
                    payload: checkpoint_descriptor,
                },
            )
            .unwrap();
        assert_eq!(
            coordinator
                .drain_research_worker(&mut lab, &old_worker)
                .unwrap()
                .state,
            ResearchWorkerState::Draining
        );
        let session = coordinator
            .register_research_worker(&mut lab, &worker_declaration())
            .unwrap();
        let response = coordinator
            .lease_research_tasks(&mut lab, &session.session_id, 1)
            .unwrap();
        let resumed = response.leases.first().unwrap_or_else(|| {
            panic!(
                "drained checkpoint was not reassigned: response={response:?}, status={:?}, wave={:?}, session={session:?}, assignments={:?}",
                coordinator
                    .journal
                    .tasks
                    .get(&seed_lease.envelope.task_id),
                coordinator
                    .journal
                    .waves
                    .get(&seed_lease.envelope.wave_id),
                coordinator
                    .journal
                    .worker_wave_assignments
                    .get(&seed_lease.envelope.wave_id),
            )
        });
        coordinator.renew_research_task(&mut lab, resumed).unwrap();
        lab.audit_engine()
            .query(&alfars_audit::AuditQuery::default())
            .events
    }

    fn assert_code(error: LabError, expected: DistributedResearchErrorCode) {
        assert!(matches!(
            error,
            LabError::DistributedResearch { code, .. } if code == expected
        ));
    }

    #[test]
    fn distributed_mining_coordinator_restart_exact() {
        let mut fixture = fixture();
        let first = fixture.coordinator.take().unwrap();
        let first_generation = first.journal.coordinator_generation;
        let authority_id = first.authority.binding().authority_id.clone();
        drop(first);
        let second = DistributedResearchCoordinator::open(
            &fixture.launch,
            Timestamp::from_micros(20),
            &fixture.warehouse,
        )
        .unwrap();
        assert_eq!(second.journal.coordinator_generation, first_generation + 1);
        assert_eq!(second.authority.binding().authority_id, authority_id);
    }

    #[test]
    fn distributed_mining_stale_fence_rejected() {
        let mut fixture = fixture();
        let coordinator = fixture.coordinator.as_mut().unwrap();
        let (mut lease, _) = lease_fixture(coordinator);
        lease.fencing_epoch -= 1;
        let error = coordinator.validate_live_lease(&lease).unwrap_err();
        assert_code(error, DistributedResearchErrorCode::StaleFence);
    }

    #[test]
    fn distributed_mining_monotonic_lease_clock_exact() {
        let mut fixture = fixture();
        let coordinator = fixture.coordinator.as_mut().unwrap();
        let (lease, _) = lease_fixture(coordinator);
        assert_eq!(
            (lease.lease_ttl, lease.renew_after),
            ResearchTaskLease::fixed_timing()
        );
        coordinator.last_monotonic_tick = u64::MAX;
        let error = coordinator.validate_live_lease(&lease).unwrap_err();
        assert_code(error, DistributedResearchErrorCode::Integrity);
    }

    struct SlowReader {
        bytes: io::Cursor<Vec<u8>>,
        delayed: bool,
    }

    impl Read for SlowReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            if !self.delayed {
                self.delayed = true;
                thread::sleep(StdDuration::from_millis(150));
            }
            self.bytes.read(buffer)
        }
    }

    #[test]
    fn distributed_mining_blob_lease_stage_authorization_exact() {
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let (_, authorization) = lease_fixture(&mut coordinator);
        let deadline = coordinator.monotonic_now().unwrap() + 100_000;
        coordinator
            .monotonic_deadlines
            .insert(authorization.task_id.clone(), deadline);
        let bytes = b"checkpoint".to_vec();
        let upload = ResearchTransferBlobDescriptor {
            format_version: FORMAT_VERSION,
            sha256: sha256_hex_bytes(&bytes).unwrap(),
            byte_len: bytes.len() as u64,
            media_type: ResearchTransferMediaType::MineDiscoveryCheckpoint,
        };
        let mut reader = SlowReader {
            bytes: io::Cursor::new(bytes),
            delayed: false,
        };
        let error = coordinator
            .admit_research_task_blob(&authorization, &upload, &mut reader)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::LeaseExpired);
        assert_code(
            coordinator.transfer_store.open_blob(&upload).unwrap_err(),
            DistributedResearchErrorCode::NotFound,
        );
    }

    #[test]
    fn distributed_mining_storage_boundaries_exact() {
        let root = private_root();
        let mut declaration = launch(root.path(), root.path());
        assert_code(
            declaration.validate().unwrap_err(),
            DistributedResearchErrorCode::InvalidRequest,
        );
        let journal = private_root();
        let transfer = private_root();
        let mut declaration = launch(journal.path(), transfer.path());
        declaration.transfer_buffer_bytes = 4095;
        assert!(declaration.validate().is_err());
    }

    #[test]
    fn distributed_mining_worker_compatibility_and_ingress_caps_exact() {
        let journal = private_root();
        let transfer = private_root();
        let mut declaration = launch(journal.path(), transfer.path());
        declaration.validate().unwrap();
        let policy = declaration.worker_policy().unwrap();
        let mut worker = ResearchWorkerDeclaration {
            format_version: FORMAT_VERSION,
            node_name: "linux-one".into(),
            build: ResearchWorkerBuild {
                code_git_hash: declaration.code_git_hash.clone(),
                cargo_lock_sha256: declaration.cargo_lock_sha256.clone(),
                rustc_semver: declaration.rustc_semver.clone(),
                feature_fingerprint: declaration.feature_fingerprint.clone(),
                binary_sha256: "e".repeat(64),
            },
            platform: ResearchWorkerPlatform {
                operating_system: ResearchWorkerOperatingSystem::Linux,
                architecture: ResearchWorkerArchitecture::X86_64,
                pointer_width: 64,
                compute: ResearchWorkerCompute::Cpu,
            },
            capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
            max_concurrent_tasks: 1,
            max_task_allocation_bytes: 1024 * 1024,
        };
        assert!(policy.admits(&worker));
        worker.build.binary_sha256 = "f".repeat(64);
        assert!(!policy.admits(&worker));
        let mut caps = test_limits();
        caps.max_json_depth = MAX_JSON_DEPTH + 1;
        assert_code(
            caps.validate().unwrap_err(),
            DistributedResearchErrorCode::ResourceLimit,
        );
    }

    #[test]
    fn distributed_mining_launch_configs_exact() {
        let journal = private_root();
        let transfer = private_root();
        let mut declaration = launch(journal.path(), transfer.path());
        declaration
            .credential_roster
            .push(ResearchWorkerCredentialAdmission {
                node_name: "LINUX-TWO".into(),
                credential_sha256: "f".repeat(64),
            });
        declaration.validate().unwrap();
        assert_eq!(declaration.credential_roster[1].node_name, "linux-two");
        declaration.listen = "0.0.0.0:1".into();
        assert_code(
            declaration.validate().unwrap_err(),
            DistributedResearchErrorCode::InvalidRequest,
        );
    }

    #[test]
    fn distributed_mining_multifold_request_roster_exact() {
        let spec = wave_spec();
        assert_eq!(spec.discovery_requests.len(), spec.profile.folds.len());
        assert_eq!(spec.discovery_requests.len(), 2);
        for (request, fold) in spec.discovery_requests.iter().zip(&spec.profile.folds) {
            assert_eq!(
                request.train.start(),
                Date::try_from(fold.train.start).unwrap()
            );
            assert_eq!(request.train.end(), Date::try_from(fold.train.end).unwrap());
            assert_eq!(
                request.validation.start(),
                Date::try_from(fold.validation.start).unwrap()
            );
            assert_eq!(
                request.validation.end(),
                Date::try_from(fold.validation.end).unwrap()
            );
            assert!(request.test.is_none());
        }
    }

    #[test]
    fn distributed_mining_wave_mixed_scope_rejected() {
        let profile = profile();
        let mut requests = discovery_requests(&profile);
        requests[1].universe.push(4);
        let error = MiningWaveSpec::new(
            "distributed-test".into(),
            profile,
            alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse("9".repeat(64))
                .unwrap(),
            MiningDataSnapshotId::parse("a".repeat(64)).unwrap(),
            requests,
            test_limits(),
        )
        .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::InvalidRequest);
    }

    #[test]
    fn distributed_mining_family_n_exact_across_workers() {
        let mut definitions = BTreeMap::new();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"f".repeat(64), "CN")
            .unwrap();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"e".repeat(64), "CN")
            .unwrap();
        let directed = expand_directed_definitions(definitions, 8).unwrap();
        assert_eq!(directed.len(), 2);
        assert!(
            directed
                .iter()
                .all(|candidate| candidate.source_owner_id == "e".repeat(64))
        );
        assert_ne!(directed[0].direction, directed[1].direction);
    }

    #[test]
    fn distributed_mining_similarity_does_not_reduce_n() {
        let mut definitions = BTreeMap::new();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"d".repeat(64), "CN")
            .unwrap();
        insert_directed_definition(&mut definitions, "cs_rank(open)", &"e".repeat(64), "CN")
            .unwrap();
        let directed = expand_directed_definitions(definitions, 8).unwrap();
        assert_eq!(directed.len(), 4);
        assert_eq!(
            directed
                .iter()
                .map(|candidate| candidate.definition_id.as_str())
                .collect::<BTreeSet<_>>()
                .len(),
            2
        );
    }

    #[test]
    fn distributed_mining_barriered_wave_atomic_publication() {
        let mut fixture = fixture();
        let spec = wave_spec();
        let wave = MiningWave {
            format_version: FORMAT_VERSION,
            id: MiningWaveId::parse("b".repeat(64)).unwrap(),
            spec_id: spec.spec_id.clone(),
            sequence: 1,
            state: MiningWaveState::Discovering,
            coordinator_generation: fixture
                .coordinator
                .as_ref()
                .unwrap()
                .journal
                .coordinator_generation,
            profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
            research_scope_id: spec.research_scope_id.clone(),
            data_snapshot_id: spec.data_snapshot_id.clone(),
            discovery_task_count: 2,
            discovery_completed_task_count: 1,
            directed_candidate_count: 0,
            terminal_error: None,
            warehouse_batch_id: None,
            created_at: Timestamp::from_micros(10),
            updated_at: Timestamp::from_micros(10),
        };
        let mut coordinator = fixture.coordinator.take().unwrap();
        coordinator.journal.specs.insert(spec.spec_id.clone(), spec);
        coordinator
            .journal
            .waves
            .insert(wave.id.clone(), wave.clone());
        coordinator.persist_journal(&coordinator.journal).unwrap();
        let before = serde_json::to_vec(&coordinator.journal).unwrap();
        let mut lab = test_lab(20, 10);
        let error = coordinator
            .close_mining_discovery(&mut lab, &wave.id)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::Conflict);
        let after = serde_json::to_vec(&coordinator.journal).unwrap();
        assert_eq!(after, before);
    }

    #[test]
    fn distributed_mining_coordinator_offline_pauses_publication() {
        let mut fixture = fixture();
        let spec = wave_spec();
        let wave = MiningWave {
            format_version: FORMAT_VERSION,
            id: MiningWaveId::parse("c".repeat(64)).unwrap(),
            spec_id: spec.spec_id.clone(),
            sequence: 1,
            state: MiningWaveState::Draft,
            coordinator_generation: fixture
                .coordinator
                .as_ref()
                .unwrap()
                .journal
                .coordinator_generation,
            profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
            research_scope_id: spec.research_scope_id.clone(),
            data_snapshot_id: spec.data_snapshot_id.clone(),
            discovery_task_count: 2,
            discovery_completed_task_count: 0,
            directed_candidate_count: 0,
            terminal_error: None,
            warehouse_batch_id: None,
            created_at: Timestamp::from_micros(10),
            updated_at: Timestamp::from_micros(10),
        };
        let mut first = fixture.coordinator.take().unwrap();
        first.journal.specs.insert(spec.spec_id.clone(), spec);
        first.journal.waves.insert(wave.id.clone(), wave.clone());
        first.persist_journal(&first.journal).unwrap();
        drop(first);
        assert!(matches!(
            fixture.warehouse.committed_view(),
            Err(PersistenceError::NotFound)
        ));
        let reopened = DistributedResearchCoordinator::open(
            &fixture.launch,
            Timestamp::from_micros(30),
            &fixture.warehouse,
        )
        .unwrap();
        assert_eq!(
            reopened.journal.waves[&wave.id].state,
            MiningWaveState::Draft
        );
        assert!(matches!(
            fixture.warehouse.committed_view(),
            Err(PersistenceError::NotFound)
        ));
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_data_snapshot_manifest_exact() {
        let evidence = authentic_execution();
        let manifest = alfars_data::legacy::research::MiningDataSnapshotManifest::decode_canonical(
            &evidence.manifest_bytes,
            evidence.lease.envelope.limits.max_manifest_bytes,
            evidence.lease.envelope.limits.max_task_allocation_bytes,
        )
        .unwrap();
        assert_eq!(manifest.id, evidence.lease.envelope.data_snapshot_id);
        assert_eq!(manifest.generation, 1);
        assert_eq!(manifest.market, "CN");
        assert_eq!(manifest.frequency, alfars_core::time::Frequency::D1);
        assert_eq!(manifest.date_images.len(), 3);
        assert_eq!(manifest.members.len(), evidence.member_count);
        assert!(manifest.members.iter().all(|member| {
            !member.relative_name.starts_with('/')
                && !member.relative_name.contains("..")
                && member.byte_len > 0
                && valid_sha256(&member.sha256)
        }));
        let canonical = manifest.canonical_bytes().unwrap();
        assert_eq!(canonical, evidence.manifest_bytes);
        let text = std::str::from_utf8(&canonical).unwrap();
        assert!(!text.contains("ALFARS_TEST_TUSHARE_ROOT"));
        assert!(!text.contains(concat!("/", "home", "/")));
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_cache_member_admission_exact() {
        let evidence = authentic_execution();
        let root = private_root();
        let cache = ResearchTransferStore::open(&ResearchTransferStoreConfig {
            root: root.path().to_path_buf(),
            max_blob_bytes: 1024 * 1024 * 1024,
            max_total_bytes: 2 * 1024 * 1024 * 1024,
            max_blob_count: evidence.member_count + 2,
            buffer_bytes: 64 * 1024,
            max_task_allocation_bytes: 1024 * 1024 * 1024,
        })
        .unwrap();
        cache
            .admit(
                &evidence.lease.envelope.data_manifest,
                &mut Cursor::new(&evidence.manifest_bytes),
            )
            .unwrap();
        cache
            .admit(
                &evidence.lease.envelope.payload,
                &mut Cursor::new(&evidence.payload_bytes),
            )
            .unwrap();
        let error = match execute_cached_research_task(&evidence.lease, &cache, None) {
            Ok(_) => panic!("missing snapshot members were accepted"),
            Err(error) => error,
        };
        assert_code(error, DistributedResearchErrorCode::Integrity);

        let mut foreign_manifest = evidence.lease.clone();
        foreign_manifest.envelope.data_manifest.sha256 = "f".repeat(64);
        let error = match execute_cached_research_task(&foreign_manifest, &evidence.cache, None) {
            Ok(_) => panic!("foreign manifest digest was accepted"),
            Err(error) => error,
        };
        assert!(
            matches!(
                &error,
                LabError::DistributedResearch {
                    code: DistributedResearchErrorCode::NotFound
                        | DistributedResearchErrorCode::Integrity,
                    ..
                }
            ),
            "unexpected foreign-manifest error: {error:?}"
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_stage_visibility_fail_closed() {
        let evidence = authentic_execution();
        let manifest = alfars_data::legacy::research::MiningDataSnapshotManifest::decode_canonical(
            &evidence.manifest_bytes,
            evidence.lease.envelope.limits.max_manifest_bytes,
            evidence.lease.envelope.limits.max_task_allocation_bytes,
        )
        .unwrap();
        let holdout = manifest
            .date_images
            .iter()
            .find(|image| {
                image.role == alfars_data::legacy::research::MiningDateImageRole::FinalHoldout
            })
            .unwrap()
            .clone();
        let mut leaked = evidence.lease.clone();
        leaked.envelope.permitted_date_images.push(holdout);
        let error = match execute_cached_research_task(&leaked, &evidence.cache, None) {
            Ok(_) => panic!("final holdout was exposed to the discovery worker"),
            Err(error) => error,
        };
        assert_code(error, DistributedResearchErrorCode::InvalidResult);
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_two_node_serial_parity_real_data() {
        let evidence = authentic_execution();
        let mut other_node = evidence.lease.clone();
        other_node.worker_session_id = ResearchWorkerSessionId::parse("e".repeat(64)).unwrap();
        other_node.fencing_epoch = 19;
        other_node.coordinator_generation = 7;
        let execution = execute_cached_research_task(&other_node, &evidence.cache, None).unwrap();
        assert_eq!(execution.result_bytes, evidence.result_bytes);
        assert_eq!(execution.result, evidence.result);
    }

    #[test]
    fn distributed_mining_single_task_per_fold_serial_exact() {
        let spec = wave_spec();
        assert_eq!(spec.discovery_requests.len(), spec.profile.folds.len());
        assert_eq!(spec.discovery_requests.len(), 2);
        let total_budget = spec
            .discovery_requests
            .iter()
            .try_fold(0u64, |total, request| total.checked_add(request.budget))
            .unwrap();
        assert_eq!(total_budget, 40);
        assert!(spec.discovery_requests.iter().all(|request| {
            request.test.is_none()
                && request.budget == 20
                && request.source == MineRunSourceDecl::Gp
        }));
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_worker_has_no_admission_capability() {
        assert!(serde_json::from_str::<ResearchWorkerCapability>("\"factor_admission\"").is_err());
        assert!(serde_json::from_str::<ResearchSemanticOwnerKind>("\"factor_batch\"").is_err());
        let evidence = authentic_execution();
        assert_eq!(
            evidence.result.semantic_owner_kind,
            ResearchSemanticOwnerKind::MineRun
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_worker_drain_resume_bitwise() {
        let events = audit_path();
        let research = replay_research_coordination(&events).unwrap();
        assert!(
            research
                .iter()
                .any(|event| event.kind == ResearchCoordinationAuditKind::CheckpointCommitted)
        );
        assert!(
            research
                .iter()
                .any(|event| event.kind == ResearchCoordinationAuditKind::WorkerDraining)
        );
        let reassigned = research
            .iter()
            .find(|event| event.kind == ResearchCoordinationAuditKind::LeaseReassigned)
            .unwrap();
        assert_eq!(reassigned.fencing_epoch, Some(2));
        assert!(
            research
                .iter()
                .any(|event| event.kind == ResearchCoordinationAuditKind::WorkerOffline)
        );
        assert!(research.iter().any(|event| {
            event.kind == ResearchCoordinationAuditKind::LeaseRenewed
                && event.task_id == reassigned.task_id
                && event.fencing_epoch == reassigned.fencing_epoch
        }));
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_audit_transition_complete() {
        let events = audit_path();
        let replay = replay_research_coordination(&events).unwrap();
        let kinds = replay
            .iter()
            .map(|event| event.kind)
            .collect::<BTreeSet<_>>();
        for expected in [
            ResearchCoordinationAuditKind::AuthorityOpened,
            ResearchCoordinationAuditKind::CheckpointCommitted,
            ResearchCoordinationAuditKind::WorkerDraining,
            ResearchCoordinationAuditKind::WorkerOffline,
            ResearchCoordinationAuditKind::WorkerRegistered,
            ResearchCoordinationAuditKind::LeaseGranted,
            ResearchCoordinationAuditKind::LeaseReassigned,
            ResearchCoordinationAuditKind::LeaseRenewed,
        ] {
            assert!(
                kinds.contains(&expected),
                "missing audit kind: {expected:?}"
            );
        }
        assert!(replay.iter().all(|event| {
            event.format_version == FORMAT_VERSION
                && event.coordinator_generation > 0
                && event.owner_ids.windows(2).all(|pair| pair[0] < pair[1])
        }));
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_audit_replay_exact() {
        let events = audit_path();
        let replay = replay_research_coordination(&events).unwrap();
        assert_eq!(replay.len(), events.len());

        let mut missing = events.clone();
        missing.remove(1);
        assert!(replay_research_coordination(&missing).is_err());

        let mut duplicated = events.clone();
        duplicated.insert(1, events[0].clone());
        assert!(replay_research_coordination(&duplicated).is_err());

        let mut reordered = events.clone();
        reordered.swap(1, 2);
        assert!(replay_research_coordination(&reordered).is_err());

        let mut conflicting = events.clone();
        let last = conflicting.last().unwrap().clone();
        conflicting.push(last);
        assert!(replay_research_coordination(&conflicting).is_err());
    }

    #[test]
    fn distributed_mining_wave_freeze_before_holdout_exact() {
        let mut fixture = fixture();
        let spec = wave_spec();
        let mut definitions = BTreeMap::new();
        insert_directed_definition(&mut definitions, "cs_rank(close)", &"d".repeat(64), "CN")
            .unwrap();
        let directed = expand_directed_definitions(definitions, 8).unwrap();
        let wave = MiningWave {
            format_version: FORMAT_VERSION,
            id: MiningWaveId::parse("d".repeat(64)).unwrap(),
            spec_id: spec.spec_id.clone(),
            sequence: 1,
            state: MiningWaveState::DiscoveryClosed,
            coordinator_generation: fixture
                .coordinator
                .as_ref()
                .unwrap()
                .journal
                .coordinator_generation,
            profile_fingerprint: spec.profile.deterministic_fingerprint.clone(),
            research_scope_id: spec.research_scope_id.clone(),
            data_snapshot_id: spec.data_snapshot_id.clone(),
            discovery_task_count: spec.discovery_requests.len(),
            discovery_completed_task_count: spec.discovery_requests.len(),
            directed_candidate_count: directed.len(),
            terminal_error: None,
            warehouse_batch_id: None,
            created_at: Timestamp::from_micros(10),
            updated_at: Timestamp::from_micros(10),
        };
        let mut coordinator = fixture.coordinator.take().unwrap();
        coordinator.journal.specs.insert(spec.spec_id.clone(), spec);
        coordinator
            .journal
            .directed_candidates
            .insert(wave.id.clone(), directed.clone());
        coordinator
            .journal
            .waves
            .insert(wave.id.clone(), wave.clone());
        coordinator.persist_journal(&coordinator.journal).unwrap();
        let mut lab = test_lab(20, 12);
        assert_eq!(
            coordinator
                .close_mining_discovery(&mut lab, &wave.id)
                .unwrap(),
            wave
        );
        assert_eq!(
            coordinator.journal.directed_candidates.get(&wave.id),
            Some(&directed)
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_result_replay_lost_ack_nondeterminism_exact() {
        let evidence = authentic_execution();
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let lease = ResearchTaskLease {
            coordinator_generation: coordinator.journal.coordinator_generation,
            ..evidence.lease.clone()
        };
        coordinator
            .transfer_store
            .admit(
                &lease.envelope.payload,
                &mut Cursor::new(&evidence.payload_bytes),
            )
            .unwrap();
        coordinator
            .transfer_store
            .admit(
                &evidence.result.payload,
                &mut Cursor::new(&evidence.result_bytes),
            )
            .unwrap();
        let worker_id = ResearchWorkerId::parse("d".repeat(64)).unwrap();
        coordinator.journal.sessions.insert(
            worker_id.clone(),
            ResearchWorkerSession {
                format_version: FORMAT_VERSION,
                worker_id,
                node_name: "linux-one".into(),
                session_id: lease.worker_session_id.clone(),
                coordinator_generation: coordinator.journal.coordinator_generation,
                state: ResearchWorkerState::Active,
                build: ResearchWorkerBuild {
                    code_git_hash: "a".repeat(40),
                    cargo_lock_sha256: "b".repeat(64),
                    rustc_semver: "rustc 1.97.0".into(),
                    feature_fingerprint: "d".repeat(64),
                    binary_sha256: "e".repeat(64),
                },
                platform: ResearchWorkerPlatform {
                    operating_system: ResearchWorkerOperatingSystem::Linux,
                    architecture: ResearchWorkerArchitecture::X86_64,
                    pointer_width: 64,
                    compute: ResearchWorkerCompute::Cpu,
                },
                capabilities: vec![ResearchWorkerCapability::CpuMineDataCacheV1],
                registered_at: Timestamp::from_micros(10),
            },
        );
        coordinator
            .journal
            .task_envelopes
            .insert(lease.envelope.task_id.clone(), lease.envelope.clone());
        coordinator.journal.tasks.insert(
            lease.envelope.task_id.clone(),
            ResearchTaskStatus {
                format_version: FORMAT_VERSION,
                task_id: lease.envelope.task_id.clone(),
                state: ResearchTaskState::Leased,
                worker_session_id: Some(lease.worker_session_id.clone()),
                fencing_epoch: lease.fencing_epoch,
                checkpoint: None,
                result: None,
                terminal_error: None,
            },
        );
        coordinator.journal.waves.insert(
            lease.envelope.wave_id.clone(),
            MiningWave {
                format_version: FORMAT_VERSION,
                id: lease.envelope.wave_id.clone(),
                spec_id: MiningWaveSpecId::parse("e".repeat(64)).unwrap(),
                sequence: 1,
                state: MiningWaveState::Discovering,
                coordinator_generation: coordinator.journal.coordinator_generation,
                profile_fingerprint: "f".repeat(64),
                research_scope_id:
                    alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse("9".repeat(64))
                        .unwrap(),
                data_snapshot_id: lease.envelope.data_snapshot_id.clone(),
                discovery_task_count: 1,
                discovery_completed_task_count: 0,
                directed_candidate_count: 0,
                terminal_error: None,
                warehouse_batch_id: None,
                created_at: Timestamp::from_micros(10),
                updated_at: Timestamp::from_micros(10),
            },
        );
        coordinator
            .monotonic_deadlines
            .insert(lease.envelope.task_id.clone(), u64::MAX);
        let mut lab = test_lab(20, 11);
        let first = coordinator
            .commit_research_task(&mut lab, &lease, &evidence.result)
            .unwrap();
        let replay = coordinator
            .commit_research_task(&mut lab, &lease, &evidence.result)
            .unwrap();
        assert_eq!(replay, first);
        let committed_before_stale = serde_json::to_vec(&coordinator.journal).unwrap();
        let mut stale_session = lease.clone();
        stale_session.worker_session_id = ResearchWorkerSessionId::parse("a".repeat(64)).unwrap();
        let error = coordinator
            .commit_research_task(&mut lab, &stale_session, &evidence.result)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::StaleSession);
        assert_eq!(
            serde_json::to_vec(&coordinator.journal).unwrap(),
            committed_before_stale
        );
        let mut stale_fence = lease.clone();
        stale_fence.fencing_epoch = stale_fence.fencing_epoch.checked_add(1).unwrap();
        let error = coordinator
            .commit_research_task(&mut lab, &stale_fence, &evidence.result)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::StaleFence);
        assert_eq!(
            serde_json::to_vec(&coordinator.journal).unwrap(),
            committed_before_stale
        );
        let mut conflicting = evidence.result.clone();
        conflicting.semantic_owner_id = "f".repeat(64);
        let error = coordinator
            .commit_research_task(&mut lab, &lease, &conflicting)
            .unwrap_err();
        assert_code(error, DistributedResearchErrorCode::NondeterministicResult);
        assert_eq!(
            coordinator.journal.tasks[&lease.envelope.task_id].state,
            ResearchTaskState::Nondeterministic
        );
    }

    #[test]
    #[ignore = "requires local Tushare lake"]
    fn distributed_mining_semantic_owner_ignores_operational_ids_real_data() {
        let evidence = authentic_execution();
        let semantic_payload =
            alfars_mine::DistributedMineDiscoveryPayload::decode_canonical(&evidence.payload_bytes)
                .unwrap();
        let semantic_record =
            alfars_mine::MineRunRecord::decode_canonical(&evidence.result_bytes).unwrap();
        let mut nested_operational = semantic_record.clone();
        nested_operational.provenance.task_id = evidence.lease.envelope.task_id.to_string();
        nested_operational = nested_operational.seal().unwrap();
        assert!(
            alfars_mine::validate_distributed_mine_result(&semantic_payload, &nested_operational)
                .is_err()
        );
        let mut foreign_perturbation = semantic_record.clone();
        foreign_perturbation.perturbation.robustness_threshold = Some(0.5);
        foreign_perturbation = foreign_perturbation.seal().unwrap();
        assert!(
            alfars_mine::validate_distributed_mine_result(&semantic_payload, &foreign_perturbation)
                .is_err()
        );
        let mut foreign_timestamp = semantic_record.clone();
        foreign_timestamp.provenance.at =
            Timestamp::from_micros(foreign_timestamp.cutoff_micros.checked_add(1).unwrap());
        foreign_timestamp = foreign_timestamp.seal().unwrap();
        assert!(
            alfars_mine::validate_distributed_mine_result(&semantic_payload, &foreign_timestamp)
                .is_err()
        );
        if !semantic_record.candidates.is_empty() {
            let mut foreign_request = semantic_record.clone();
            foreign_request.candidates[0].provenance.request_id = format!(
                "gp-{}-{}-0",
                evidence.lease.envelope.task_id, foreign_request.candidates[0].generation
            );
            foreign_request.provenance.entries = foreign_request
                .candidates
                .iter()
                .map(|candidate| candidate.provenance.clone())
                .collect();
            foreign_request = foreign_request.seal().unwrap();
            assert!(
                alfars_mine::validate_distributed_mine_result(&semantic_payload, &foreign_request)
                    .is_err()
            );
        }
        let mut first = evidence.lease.clone();
        first.envelope.task_id = ResearchTaskId::parse("1".repeat(64)).unwrap();
        first.envelope.wave_id = MiningWaveId::parse("2".repeat(64)).unwrap();
        first.envelope.fingerprint = String::new();
        first.envelope.fingerprint =
            hash_canonical(b"alfars.research-task-envelope\0", &first.envelope).unwrap();

        let mut second = first.clone();
        second.envelope.task_id = ResearchTaskId::parse("3".repeat(64)).unwrap();
        second.envelope.wave_id = MiningWaveId::parse("4".repeat(64)).unwrap();
        second.envelope.fingerprint = String::new();
        second.envelope.fingerprint =
            hash_canonical(b"alfars.research-task-envelope\0", &second.envelope).unwrap();

        let first_execution = execute_cached_research_task(&first, &evidence.cache, None).unwrap();
        let second_execution =
            execute_cached_research_task(&second, &evidence.cache, None).unwrap();
        assert_ne!(first.envelope.task_id, second.envelope.task_id);
        assert_ne!(first.envelope.wave_id, second.envelope.wave_id);
        assert_ne!(first.envelope.fingerprint, second.envelope.fingerprint);
        assert_eq!(
            first_execution.checkpoint_bytes,
            second_execution.checkpoint_bytes
        );
        assert_eq!(
            first_execution.checkpoint.payload,
            second_execution.checkpoint.payload
        );
        assert_ne!(
            first_execution.checkpoint.task_id,
            second_execution.checkpoint.task_id
        );
        assert_ne!(
            first_execution.checkpoint.task_fingerprint,
            second_execution.checkpoint.task_fingerprint
        );
        assert_eq!(first_execution.result_bytes, second_execution.result_bytes);
        assert_eq!(
            first_execution.result.semantic_owner_id,
            second_execution.result.semantic_owner_id
        );
        assert_eq!(
            first_execution.result.semantic_owner_sha256,
            second_execution.result.semantic_owner_sha256
        );
        assert_ne!(
            first_execution.result.task_id,
            second_execution.result.task_id
        );

        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        for (descriptor, bytes) in [
            (&first.envelope.payload, evidence.payload_bytes.as_slice()),
            (
                &first_execution.result.payload,
                first_execution.result_bytes.as_slice(),
            ),
        ] {
            coordinator
                .transfer_store
                .admit(descriptor, &mut Cursor::new(bytes))
                .unwrap();
        }
        let declaration = worker_declaration();
        let worker_id = ResearchWorkerId::parse("5".repeat(64)).unwrap();
        coordinator.journal.sessions.insert(
            worker_id.clone(),
            ResearchWorkerSession {
                format_version: FORMAT_VERSION,
                worker_id,
                node_name: "linux-one".into(),
                session_id: first.worker_session_id.clone(),
                coordinator_generation: coordinator.journal.coordinator_generation,
                state: ResearchWorkerState::Active,
                build: declaration.build,
                platform: declaration.platform,
                capabilities: declaration.capabilities,
                registered_at: Timestamp::from_micros(10),
            },
        );
        for (sequence, lease) in [(1, &first), (2, &second)] {
            coordinator
                .journal
                .task_envelopes
                .insert(lease.envelope.task_id.clone(), lease.envelope.clone());
            coordinator.journal.tasks.insert(
                lease.envelope.task_id.clone(),
                ResearchTaskStatus {
                    format_version: FORMAT_VERSION,
                    task_id: lease.envelope.task_id.clone(),
                    state: ResearchTaskState::Leased,
                    worker_session_id: Some(lease.worker_session_id.clone()),
                    fencing_epoch: lease.fencing_epoch,
                    checkpoint: None,
                    result: None,
                    terminal_error: None,
                },
            );
            coordinator.journal.waves.insert(
                lease.envelope.wave_id.clone(),
                MiningWave {
                    format_version: FORMAT_VERSION,
                    id: lease.envelope.wave_id.clone(),
                    spec_id: MiningWaveSpecId::parse("6".repeat(64)).unwrap(),
                    sequence,
                    state: MiningWaveState::Discovering,
                    coordinator_generation: coordinator.journal.coordinator_generation,
                    profile_fingerprint: "7".repeat(64),
                    research_scope_id:
                        alfars_contracts::domain_ids::expr::FactorResearchScopeId::parse(
                            "8".repeat(64),
                        )
                        .unwrap(),
                    data_snapshot_id: lease.envelope.data_snapshot_id.clone(),
                    discovery_task_count: 1,
                    discovery_completed_task_count: 0,
                    directed_candidate_count: 0,
                    terminal_error: None,
                    warehouse_batch_id: None,
                    created_at: Timestamp::from_micros(10),
                    updated_at: Timestamp::from_micros(10),
                },
            );
            coordinator
                .monotonic_deadlines
                .insert(lease.envelope.task_id.clone(), u64::MAX);
        }
        let mut lab = test_lab(20, 14);
        let first_receipt = coordinator
            .commit_research_task(&mut lab, &first, &first_execution.result)
            .unwrap();
        let second_receipt = coordinator
            .commit_research_task(&mut lab, &second, &second_execution.result)
            .unwrap();
        assert_ne!(first_receipt.task_id, second_receipt.task_id);
        assert_ne!(first_receipt.receipt_id, second_receipt.receipt_id);
        assert_eq!(
            first_receipt.semantic_owner_id,
            second_receipt.semantic_owner_id
        );
        assert_eq!(
            first_receipt.semantic_owner_sha256,
            second_receipt.semantic_owner_sha256
        );
    }

    #[test]
    fn distributed_mining_linux_role_switch_to_strat() {
        let mut fixture = fixture();
        let authority = fixture.coordinator.take().unwrap();
        let binding = authority.authority.binding().clone();
        drop(authority);
        let journal = ResearchLocalPersistenceStore::open(
            &fixture.launch.journal_config(),
            fixture.launch.journal_schema.clone(),
        )
        .unwrap();
        let transfer = ResearchTransferStore::open(&fixture.launch.transfer_config()).unwrap();
        let reopened = FactorWarehouseCoordinatorAuthority::open(
            &fixture.warehouse,
            &binding,
            &journal,
            &transfer,
        )
        .unwrap();
        drop(reopened);
        let family =
            alfars_warehouse::WarehouseForeignId::parse("f".repeat(64)).expect("valid family id");
        fixture
            .warehouse
            .claim_namespace(
                &family,
                &alfars_warehouse::ArtifactWriteContext {
                    attempted_at_micros: 1,
                    code_git_hash: "role-switch".into(),
                },
            )
            .unwrap();
    }

    #[test]
    fn atomic_journal_audit_failure_rolls_back_disk_and_memory() {
        let mut fixture = fixture();
        let mut coordinator = fixture.coordinator.take().unwrap();
        let before_disk =
            alfars_persistence::CheckpointStore::from_research_local(&coordinator.journal_store)
                .load(&alfars_persistence::Checkpoint::new(
                    "distributed-research.journal.v1",
                ))
                .unwrap();
        let before_mem = serde_json::to_vec(&coordinator.journal).unwrap();

        let clock = FrozenClock::new(Timestamp::from_micros(50));
        let disabled_audit =
            AuditEngine::new(&clock, SignerHandle::disabled(), StorageHandle::new(99));
        let mut disabled_lab = AlfarsLab::new(
            Box::new(clock),
            PersistenceStore::new(StorageHandle::new(99), "rollback-test".into()),
            disabled_audit,
        );
        let err = coordinator
            .register_research_worker(&mut disabled_lab, &worker_declaration())
            .unwrap_err();
        assert_code(err, DistributedResearchErrorCode::Internal);
        assert!(coordinator.journal.sessions.is_empty());
        assert_eq!(
            serde_json::to_vec(&coordinator.journal).unwrap(),
            before_mem
        );
        let after_disk =
            alfars_persistence::CheckpointStore::from_research_local(&coordinator.journal_store)
                .load(&alfars_persistence::Checkpoint::new(
                    "distributed-research.journal.v1",
                ))
                .unwrap();
        assert_eq!(after_disk, before_disk);

        // Start coordinator with disabled audit must not mark running or keep listener.
        let start_err = coordinator
            .start_research_coordinator(&mut disabled_lab)
            .unwrap_err();
        assert_code(start_err, DistributedResearchErrorCode::Internal);
        assert!(!coordinator.is_running());
        assert!(coordinator.listener.is_none());
    }

    #[test]
    fn http_loopback_host_mismatch_bearer_auth_and_lock_free_concurrent_put() {
        use std::io::Write;
        use std::net::TcpStream;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        const TOKEN: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let token_sha256 = sha256_hex_bytes(TOKEN.as_bytes()).unwrap();
        let warehouse_root = private_root();
        let journal_root = private_root();
        let transfer_root = private_root();
        let warehouse_config = FactorWarehouseConfig {
            format_version: alfars_warehouse::WAREHOUSE_FORMAT_VERSION,
            research_namespace: "distributed-test".into(),
            root: warehouse_root.path().to_path_buf(),
            max_artifact_bytes: 32 * 1024 * 1024,
            max_inline_metadata_bytes: 256 * 1024,
            max_batch_metadata_bytes: 1024 * 1024,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        };
        let warehouse = alfars_warehouse::FactorWarehouseStore::open(&warehouse_config).unwrap();
        warehouse.initialize().unwrap();
        let mut decl = launch(journal_root.path(), transfer_root.path());
        decl.credential_roster = vec![ResearchWorkerCredentialAdmission {
            node_name: "linux-one".into(),
            credential_sha256: token_sha256,
        }];
        decl.validate().unwrap();
        let mut coordinator =
            DistributedResearchCoordinator::open(&decl, Timestamp::from_micros(10), &warehouse)
                .unwrap();
        let (lease, authorization) = lease_fixture(&mut coordinator);
        let mut lab = test_lab(20, 42);
        let endpoint = coordinator.start_research_coordinator(&mut lab).unwrap();
        let listener = coordinator.research_listener_clone().unwrap();

        let lab_arc = Arc::new(Mutex::new(lab));
        let dist_arc = Arc::new(Mutex::new(Some(coordinator)));
        let stop = Arc::new(AtomicBool::new(false));
        let server_stop = Arc::clone(&stop);
        let server_lab = Arc::clone(&lab_arc);
        let server_dist = Arc::clone(&dist_arc);
        let server = thread::spawn(move || {
            crate::http::serve_research_listener(server_lab, server_dist, listener, server_stop)
        });

        let read_response = |stream: &mut TcpStream| -> String {
            stream
                .set_read_timeout(Some(StdDuration::from_secs(3)))
                .unwrap();
            let mut out = Vec::new();
            stream.read_to_end(&mut out).unwrap();
            String::from_utf8(out).unwrap()
        };

        // 1. Host mismatch rejected with 400 Bad Request + Connection: close.
        let lease_body = serde_json::to_vec(&lease).unwrap();
        {
            let mut client = TcpStream::connect(&endpoint).unwrap();
            let req = format!(
                "POST /v1/tasks/status HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nHost: 127.0.0.1:9\r\n\r\n",
                lease_body.len()
            );
            client.write_all(req.as_bytes()).unwrap();
            client.write_all(&lease_body).unwrap();
            let resp = read_response(&mut client);
            assert!(resp.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{resp}");
            assert!(resp.contains("Connection: close\r\n"), "{resp}");
        }

        // 2. Control byte in Bearer rejected with 401 Unauthorized.
        {
            let mut client = TcpStream::connect(&endpoint).unwrap();
            let mut req = format!(
                "POST /v1/tasks/status HTTP/1.1\r\nAuthorization: Bearer {}",
                &TOKEN[..42]
            )
            .into_bytes();
            req.push(0x01);
            req.extend_from_slice(
                format!(
                    "\r\nContent-Length: {}\r\nContent-Type: application/json\r\nHost: {endpoint}\r\n\r\n",
                    lease_body.len()
                )
                .as_bytes(),
            );
            client.write_all(&req).unwrap();
            let resp = read_response(&mut client);
            assert!(resp.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{resp}");
            assert!(resp.contains("Connection: close\r\n"), "{resp}");
        }

        // 3. Lock-free concurrent PUT: start slow PUT, pause mid-stream, execute POST /v1/tasks/status concurrently!
        let payload = b"lock-free-streaming-checkpoint-bytes";
        let payload_sha = sha256_hex_bytes(payload).unwrap();
        let mut uploader = TcpStream::connect(&endpoint).unwrap();
        let put_head = format!(
            "PUT /v1/tasks/{}/blobs/{payload_sha} HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: {}\r\nContent-Type: application/octet-stream\r\nHost: {endpoint}\r\nX-Alfars-Coordinator-Generation: {}\r\nX-Alfars-Fencing-Epoch: {}\r\nX-Alfars-Format-Version: 1\r\nX-Alfars-Media-Type: mine_discovery_checkpoint\r\nX-Alfars-SHA256: {payload_sha}\r\nX-Alfars-Task-Fingerprint: {}\r\nX-Alfars-Worker-Session-Id: {}\r\n\r\n",
            authorization.task_id.as_str(),
            payload.len(),
            authorization.coordinator_generation,
            authorization.fencing_epoch,
            authorization.task_fingerprint,
            authorization.worker_session_id.as_str(),
        );
        uploader.write_all(put_head.as_bytes()).unwrap();
        uploader.write_all(&payload[..8]).unwrap();
        uploader.flush().unwrap();
        thread::sleep(StdDuration::from_millis(50));

        // While uploader is stalled mid-PUT, concurrent POST /v1/tasks/status MUST succeed immediately!
        {
            let mut status_client = TcpStream::connect(&endpoint).unwrap();
            let req = format!(
                "POST /v1/tasks/status HTTP/1.1\r\nAuthorization: Bearer {TOKEN}\r\nContent-Length: {}\r\nContent-Type: application/json\r\nHost: {endpoint}\r\n\r\n",
                lease_body.len()
            );
            status_client.write_all(req.as_bytes()).unwrap();
            status_client.write_all(&lease_body).unwrap();
            status_client.flush().unwrap();
            let resp = read_response(&mut status_client);
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"), "{resp}");
            assert!(resp.contains("Connection: close\r\n"), "{resp}");
        }

        // Now complete the PUT stream and confirm 200 OK upload receipt!
        uploader.write_all(&payload[8..]).unwrap();
        uploader.flush().unwrap();
        let put_resp = read_response(&mut uploader);
        assert!(put_resp.starts_with("HTTP/1.1 200 OK\r\n"), "{put_resp}");
        assert!(put_resp.contains(&payload_sha), "{put_resp}");

        stop.store(true, Ordering::Release);
        server.join().unwrap().unwrap();
    }
}

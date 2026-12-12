//! Distributed coordinator journal schema, constant-time credential roster,
//! atomic coordination audit staging, and exclusive single-authority lease
//! binding (Depth-2b module, ADR-021).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use alfars_contracts::domain_ids::distributed::{
    DistributedResearchErrorCode, MiningWaveId, MiningWaveSpecId, ResearchCoordinatorAuthorityId,
    ResearchTaskId, ResearchWorkerId, ResearchWorkerSessionId,
};
use alfars_core::ids::Sha256Hex;
use alfars_data::legacy::research::MiningDataSnapshotId;
use alfars_lab::LabError;
use alfars_lab::legacy::local_mine_legacy::DirectedMineCandidate;
#[cfg(target_os = "linux")]
use alfars_persistence::{
    Checkpoint, CheckpointStore, PersistenceError, ResearchLocalPersistenceStore,
};

#[cfg(any(target_os = "linux", test))]
use crate::config::ResearchWorkerCredentialAdmission;
use crate::coordination_audit::{
    MAX_RESEARCH_AUDIT_BYTES, RESEARCH_COORDINATION_AUDIT_SCHEMA, ResearchCoordinationAudit,
    ResearchCoordinationAuditKind,
};
#[cfg(target_os = "linux")]
use crate::error::distributed_persistence_error;
use crate::error::{FORMAT_VERSION, distributed_error};
use crate::transfer::{ResearchCoordinatorAuthorityBinding, ResearchTransferBlobDescriptor};
#[cfg(target_os = "linux")]
use crate::transfer::{ResearchCoordinatorAuthorityBindingInput, ResearchTransferStore};
use crate::types::{
    MiningWave, MiningWaveAdmissionRecord, MiningWaveSpec, ResearchTaskCheckpoint,
    ResearchTaskEnvelope, ResearchTaskResult, ResearchTaskStatus, ResearchWorkerDrainReceipt,
    ResearchWorkerSession,
};

#[cfg(any(target_os = "linux", test))]
fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn decode_sha256_hex(value: &str) -> Result<[u8; 32], LabError> {
    let raw = value.as_bytes();
    if raw.len() != 64 {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "credential sha256 must be 64 lowercase hexadecimal characters",
        ));
    }
    let mut out = [0u8; 32];
    let (pairs, remainder) = raw.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(distributed_error(
            DistributedResearchErrorCode::InvalidRequest,
            "credential sha256 must be 64 lowercase hexadecimal characters",
        ));
    }
    for (idx, &[hi_byte, lo_byte]) in pairs.iter().enumerate() {
        let Some(hi) = decode_hex_nibble(hi_byte) else {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "credential sha256 contains non-hexadecimal byte",
            ));
        };
        let Some(lo) = decode_hex_nibble(lo_byte) else {
            return Err(distributed_error(
                DistributedResearchErrorCode::InvalidRequest,
                "credential sha256 contains non-hexadecimal byte",
            ));
        };
        out[idx] = (hi << 4) | lo;
    }
    Ok(out)
}

#[inline(never)]
fn ct_diff_32(a: &[u8; 32], b: &[u8; 32]) -> u8 {
    let mut diff: u8 = 0;
    for (&left, &right) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(left) ^ std::hint::black_box(right);
    }
    std::hint::black_box(diff)
}

pub(crate) struct CredentialRoster {
    entries: Vec<(String, [u8; 32])>,
}

impl CredentialRoster {
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn from_admissions(
        admissions: &[ResearchWorkerCredentialAdmission],
    ) -> Result<Self, LabError> {
        let mut entries = Vec::new();
        entries.try_reserve_exact(admissions.len()).map_err(|_| {
            distributed_error(
                DistributedResearchErrorCode::ResourceLimit,
                "credential roster reservation failed",
            )
        })?;
        let mut seen_nodes = BTreeSet::new();
        let mut seen_digests = BTreeSet::new();
        for entry in admissions {
            let digest = decode_sha256_hex(&entry.credential_sha256)?;
            if !seen_nodes.insert(entry.node_name.as_str()) || !seen_digests.insert(digest) {
                return Err(distributed_error(
                    DistributedResearchErrorCode::InvalidRequest,
                    "credential roster contains duplicate node name or credential digest",
                ));
            }
            entries.push((entry.node_name.clone(), digest));
        }
        Ok(Self { entries })
    }

    pub(crate) fn authenticate(&self, candidate_sha256: &[u8; 32]) -> Result<String, LabError> {
        let mut matched_idx: usize = 0;
        let mut found_mask: u8 = 0;
        for (idx, (_, expected)) in self.entries.iter().enumerate() {
            let diff = ct_diff_32(expected, candidate_sha256);
            // Branchless zero-test: equals 1 iff diff == 0, else 0.
            let is_match: u8 = ((u16::from(diff).wrapping_sub(1)) >> 8) as u8 & 1;
            let select_mask: usize = 0usize.wrapping_sub(usize::from(is_match));
            matched_idx = (matched_idx & !select_mask) | (idx & select_mask);
            found_mask |= is_match;
        }
        if std::hint::black_box(found_mask) != 0 {
            self.entries
                .get(matched_idx)
                .map(|(node, _)| node.clone())
                .ok_or_else(|| {
                    distributed_error(
                        DistributedResearchErrorCode::Internal,
                        "credential roster match index out of bounds",
                    )
                })
        } else {
            Err(distributed_error(
                DistributedResearchErrorCode::AuthenticationFailed,
                "worker credential is not admitted",
            ))
        }
    }

    pub(crate) fn fingerprint_for_node(&self, node_name: &str) -> Option<String> {
        self.entries.iter().find_map(|(node, digest)| {
            (node == node_name).then(|| Sha256Hex::<()>::from_bytes(*digest).into_inner())
        })
    }
}

pub(crate) struct PendingCoordinationAudit {
    pub(crate) kind: ResearchCoordinationAuditKind,
    pub(crate) wave_id: Option<MiningWaveId>,
    pub(crate) worker_id: Option<ResearchWorkerId>,
    pub(crate) session_id: Option<ResearchWorkerSessionId>,
    pub(crate) task_id: Option<ResearchTaskId>,
    pub(crate) fencing_epoch: Option<u64>,
    pub(crate) owner_ids: Vec<String>,
    pub(crate) error: Option<DistributedResearchErrorCode>,
}

pub(crate) struct PreparedCoordinationAudit {
    payload_json: String,
}

impl PendingCoordinationAudit {
    pub(crate) fn prepare(
        mut self,
        authority_id: ResearchCoordinatorAuthorityId,
        coordinator_generation: u64,
    ) -> Result<PreparedCoordinationAudit, LabError> {
        self.owner_ids.sort_unstable();
        self.owner_ids.dedup();
        let payload = ResearchCoordinationAudit {
            format_version: FORMAT_VERSION,
            kind: self.kind,
            authority_id,
            coordinator_generation,
            wave_id: self.wave_id,
            worker_id: self.worker_id,
            session_id: self.session_id,
            task_id: self.task_id,
            fencing_epoch: self.fencing_epoch,
            owner_ids: self.owner_ids,
            error: self.error,
        };
        let payload_bytes = alfars_core::codec::canonical_json::canonical_json_to_vec_bounded(
            &payload,
            MAX_RESEARCH_AUDIT_BYTES,
        )
        .map_err(|codec_error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed coordination audit encode failed: {codec_error}"),
            )
        })?;
        let payload_json = String::from_utf8(payload_bytes).map_err(|utf8_error| {
            distributed_error(
                DistributedResearchErrorCode::Internal,
                format!("distributed coordination audit utf8 failed: {utf8_error}"),
            )
        })?;
        Ok(PreparedCoordinationAudit { payload_json })
    }
}

impl PreparedCoordinationAudit {
    pub(crate) fn into_audit_payload(self) -> alfars_audit::AuditPayload {
        alfars_audit::AuditPayload::Structured {
            schema: RESEARCH_COORDINATION_AUDIT_SCHEMA.to_string(),
            payload_json: self.payload_json,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistributedResearchJournal {
    pub(crate) format_version: u16,
    pub(crate) coordinator_generation: u64,
    pub(crate) next_wave_sequence: u64,
    pub(crate) next_session_ordinal: u64,
    pub(crate) specs: BTreeMap<MiningWaveSpecId, MiningWaveSpec>,
    pub(crate) waves: BTreeMap<MiningWaveId, MiningWave>,
    pub(crate) snapshot_descriptors: BTreeMap<MiningDataSnapshotId, ResearchTransferBlobDescriptor>,
    #[serde(default)]
    pub(crate) snapshot_datasets: BTreeMap<MiningDataSnapshotId, alfars_core::ids::DatasetHandle>,
    pub(crate) task_envelopes: BTreeMap<ResearchTaskId, ResearchTaskEnvelope>,
    #[serde(default)]
    pub(crate) task_checkpoints: BTreeMap<ResearchTaskId, ResearchTaskCheckpoint>,
    #[serde(default)]
    pub(crate) task_results: BTreeMap<ResearchTaskId, ResearchTaskResult>,
    #[serde(default)]
    pub(crate) directed_candidates: BTreeMap<MiningWaveId, Vec<DirectedMineCandidate>>,
    #[serde(default)]
    pub(crate) admissions: BTreeMap<MiningWaveId, MiningWaveAdmissionRecord>,
    pub(crate) tasks: BTreeMap<ResearchTaskId, ResearchTaskStatus>,
    pub(crate) sessions: BTreeMap<ResearchWorkerId, ResearchWorkerSession>,
    pub(crate) session_ordinals: BTreeMap<ResearchWorkerId, u64>,
    pub(crate) drain_receipts: BTreeMap<ResearchWorkerId, ResearchWorkerDrainReceipt>,
    pub(crate) worker_wave_assignments: BTreeMap<MiningWaveId, BTreeSet<ResearchWorkerId>>,
}

impl DistributedResearchJournal {
    #[cfg(target_os = "linux")]
    pub(crate) fn empty() -> Self {
        Self {
            format_version: FORMAT_VERSION,
            coordinator_generation: 0,
            next_wave_sequence: 1,
            next_session_ordinal: 1,
            specs: BTreeMap::new(),
            waves: BTreeMap::new(),
            snapshot_descriptors: BTreeMap::new(),
            snapshot_datasets: BTreeMap::new(),
            task_envelopes: BTreeMap::new(),
            task_checkpoints: BTreeMap::new(),
            task_results: BTreeMap::new(),
            directed_candidates: BTreeMap::new(),
            admissions: BTreeMap::new(),
            tasks: BTreeMap::new(),
            sessions: BTreeMap::new(),
            session_ordinals: BTreeMap::new(),
            drain_receipts: BTreeMap::new(),
            worker_wave_assignments: BTreeMap::new(),
        }
    }
}

/// Distributed single-coordinator exclusive authority lease binding a
/// `ResearchRw` [`alfars_warehouse::FactorWarehouseStore`] to its local journal
/// and transfer store (relocated from `alfars-warehouse` in ADR-018 Stage 1a).
pub(crate) struct FactorWarehouseCoordinatorAuthority {
    _lease: alfars_warehouse::WarehouseAuthorityLease,
    binding: ResearchCoordinatorAuthorityBinding,
}

impl FactorWarehouseCoordinatorAuthority {
    #[cfg(target_os = "linux")]
    pub(crate) fn open(
        warehouse: &alfars_warehouse::FactorWarehouseStore,
        binding: &ResearchCoordinatorAuthorityBinding,
        journal: &ResearchLocalPersistenceStore,
        transfer: &ResearchTransferStore,
    ) -> Result<Self, LabError> {
        binding.validate()?;
        let expected =
            ResearchCoordinatorAuthorityBinding::new(ResearchCoordinatorAuthorityBindingInput {
                journal_root: journal.root(),
                journal_schema: journal.schema(),
                warehouse_format_version: warehouse.config().format_version,
                warehouse_research_namespace: &warehouse.config().research_namespace,
                warehouse_root: &warehouse.config().root,
                transfer_root: transfer.root(),
                credential_set_fingerprint: binding.credential_set_fingerprint.clone(),
                worker_policy_fingerprint: binding.worker_policy_fingerprint.clone(),
            })?;
        if &expected != binding {
            return Err(distributed_error(
                alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode::AuthorityBindingMismatch,
                "binding roots or warehouse identity differ",
            ));
        }
        let bytes = serde_json::to_vec(binding).map_err(|error| {
            distributed_error(
                alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode::Internal,
                format!("authority binding encode failed: {error}"),
            )
        })?;
        let checkpoints = CheckpointStore::from_research_local(journal);
        let owner_key = Checkpoint::new("distributed-research.authority-binding.v1");
        let journal_exists = std::cell::Cell::new(false);
        let lease = warehouse
            .open_authority_lease(
                &bytes,
                |marker_exists| {
                    let journal_owner = match checkpoints.load(&owner_key) {
                        Ok(stored) => Some(stored),
                        Err(PersistenceError::NotFound) => None,
                        Err(error) => return Err(error),
                    };
                    if journal_owner
                        .as_ref()
                        .is_some_and(|stored| stored.as_slice() != bytes.as_slice())
                    {
                        return Err(PersistenceError::AuthorityBindingMismatch(
                            "journal authority owner contains a different binding".into(),
                        ));
                    }
                    journal_exists.set(journal_owner.is_some());
                    if !marker_exists && journal_exists.get() {
                        return Err(PersistenceError::AuthorityBindingMismatch(
                            "journal authority owner exists without warehouse marker".into(),
                        ));
                    }
                    Ok(())
                },
                || {
                    if !journal_exists.get() {
                        checkpoints.insert_if_absent_exact(&owner_key, &bytes)?;
                    }
                    Ok(())
                },
            )
            .map_err(distributed_persistence_error)?;
        Ok(Self {
            _lease: lease,
            binding: binding.clone(),
        })
    }

    pub(crate) fn binding(&self) -> &ResearchCoordinatorAuthorityBinding {
        &self.binding
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::sha256_bytes;

    #[test]
    fn credential_roster_constant_time_auth_matches_all_slots_and_rejects_mismatches() {
        let d0 = "0".repeat(64);
        let d1 = "1".repeat(64);
        let d2 = "a".repeat(64);
        let roster = CredentialRoster::from_admissions(&[
            ResearchWorkerCredentialAdmission {
                node_name: "node-a".into(),
                credential_sha256: d0.clone(),
            },
            ResearchWorkerCredentialAdmission {
                node_name: "node-b".into(),
                credential_sha256: d1.clone(),
            },
            ResearchWorkerCredentialAdmission {
                node_name: "node-c".into(),
                credential_sha256: d2.clone(),
            },
        ])
        .unwrap();

        assert_eq!(
            roster
                .authenticate(&decode_sha256_hex(&d0).unwrap())
                .unwrap(),
            "node-a"
        );
        assert_eq!(
            roster
                .authenticate(&decode_sha256_hex(&d1).unwrap())
                .unwrap(),
            "node-b"
        );
        assert_eq!(
            roster
                .authenticate(&decode_sha256_hex(&d2).unwrap())
                .unwrap(),
            "node-c"
        );
        assert_eq!(
            roster.fingerprint_for_node("node-b").as_deref(),
            Some(d1.as_str())
        );
        assert!(roster.fingerprint_for_node("unknown").is_none());

        let mut near_miss = decode_sha256_hex(&d2).unwrap();
        near_miss[31] ^= 0x01;
        assert!(matches!(
            roster.authenticate(&near_miss),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::AuthenticationFailed,
                ..
            })
        ));
        assert!(matches!(
            roster.authenticate(&sha256_bytes(b"wrong").unwrap()),
            Err(LabError::DistributedResearch {
                code: DistributedResearchErrorCode::AuthenticationFailed,
                ..
            })
        ));

        // Duplicate digest rejected fail-closed.
        assert!(
            CredentialRoster::from_admissions(&[
                ResearchWorkerCredentialAdmission {
                    node_name: "node-a".into(),
                    credential_sha256: d0.clone(),
                },
                ResearchWorkerCredentialAdmission {
                    node_name: "node-b".into(),
                    credential_sha256: d0,
                },
            ])
            .is_err()
        );
    }
}

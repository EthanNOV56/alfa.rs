//! Mine-owned semantic payloads for CR-092 distributed discovery.
//!
//! Lease, worker, transport, and legacy `alfars-data` carriers deliberately do
//! not appear here (ADR-019 Legacy Exit #4).

use alfars_core::time::Timestamp;
use alfars_data::{ColumnSlice, Panel};
use serde::{Deserialize, Serialize};

use crate::error::MineError;
use crate::evaluator::PanelFitnessEvaluator;
use crate::gp::gp_execution_decl;
use crate::grammar::{PerturbationDecl, ProvenanceLog, SourceKind};
use crate::hash::{is_valid_digest, sha256_domain_json};
use crate::records::{
    MineRunRecord, MineRunRequest, MineRunSourceDecl, MineSourcePlanDecl, mine_task_allocation_plan,
};
use crate::search::run_gp_search;

fn distributed_hash<T: Serialize>(domain: &[u8], value: &T) -> Result<String, MineError> {
    sha256_domain_json(domain, value).map_err(|_| MineError::Internal)
}

/// Clean, legacy-free phase input carrier for distributed worker discovery.
pub struct PortableMiningPhase {
    pub panel: Panel,
    pub returns: Vec<ColumnSlice>,
    pub input_fingerprint: String,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub calendar_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedMineDiscoveryPayload {
    pub format_version: u16,
    pub request: MineRunRequest,
    pub request_ordinal: u32,
    pub task_fingerprint: String,
    pub deterministic_seed: u64,
    pub max_task_allocation_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedMineCheckpoint {
    pub format_version: u16,
    pub task_fingerprint: String,
    pub request_fingerprint: String,
    pub deterministic_seed: u64,
    pub sequence: u64,
}

impl DistributedMineCheckpoint {
    pub fn started(payload: &DistributedMineDiscoveryPayload) -> Result<Self, MineError> {
        payload.validate()?;
        Ok(Self {
            format_version: 1,
            task_fingerprint: payload.task_fingerprint.clone(),
            request_fingerprint: payload
                .request
                .deterministic_fingerprint()
                .map_err(|_| MineError::DistributedContractViolation)?,
            deterministic_seed: payload.deterministic_seed,
            sequence: 1,
        })
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, MineError> {
        if self.format_version != 1
            || self.sequence != 1
            || !is_valid_digest(&self.task_fingerprint)
            || !is_valid_digest(&self.request_fingerprint)
        {
            return Err(MineError::CheckpointInvalid);
        }
        serde_json::to_vec(self).map_err(|_| MineError::Internal)
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, MineError> {
        let value: Self =
            serde_json::from_slice(bytes).map_err(|_| MineError::CheckpointInvalid)?;
        if value.encode_canonical()?.as_slice() != bytes {
            return Err(MineError::CheckpointInvalid);
        }
        Ok(value)
    }

    fn matches(&self, payload: &DistributedMineDiscoveryPayload) -> Result<bool, MineError> {
        Ok(self == &Self::started(payload)?)
    }
}

impl DistributedMineDiscoveryPayload {
    pub fn validate(&self) -> Result<(), MineError> {
        self.request
            .validate()
            .map_err(|_| MineError::DistributedContractViolation)?;
        if self.format_version != 1
            || self.request.test.is_some()
            || !is_valid_digest(&self.task_fingerprint)
            || self.max_task_allocation_bytes == 0
            || self.request.max_task_allocation_bytes
                > u64::try_from(self.max_task_allocation_bytes).unwrap_or(u64::MAX)
        {
            return Err(MineError::DistributedContractViolation);
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, MineError> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|_| MineError::Internal)
    }

    pub fn decode_canonical(bytes: &[u8]) -> Result<Self, MineError> {
        let value: Self =
            serde_json::from_slice(bytes).map_err(|_| MineError::DistributedContractViolation)?;
        value.validate()?;
        if value.encode_canonical()?.as_slice() != bytes {
            return Err(MineError::DistributedContractViolation);
        }
        Ok(value)
    }
}

pub fn validate_distributed_mine_result(
    payload: &DistributedMineDiscoveryPayload,
    record: &MineRunRecord,
) -> Result<(), MineError> {
    payload.validate()?;
    record
        .validate()
        .map_err(|_| MineError::DistributedContractViolation)?;
    let expected_plan = gp_execution_decl(&payload.request, payload.deterministic_seed)?;
    let MineSourcePlanDecl::Gp(plan) = &record.source_plan else {
        return Err(MineError::DistributedContractViolation);
    };
    let cutoff = Timestamp::from_micros(record.cutoff_micros);
    let provenance_matches = record.provenance.entries.len() == record.candidates.len()
        && record
            .provenance
            .entries
            .iter()
            .zip(&record.candidates)
            .all(|(entry, candidate)| entry == &candidate.provenance);
    let provenance_valid = record.candidates.iter().all(|candidate| {
        let Some(generation_base) = candidate.generation.checked_mul(plan.population_size) else {
            return false;
        };
        let Some(local_ordinal) = candidate.ordinal.checked_sub(generation_base) else {
            return false;
        };
        candidate.generation < plan.max_generations
            && local_ordinal < plan.population_size
            && candidate.provenance.source == SourceKind::Gp
            && candidate.provenance.request_id
                == format!(
                    "gp-{}-{}-{}",
                    payload.task_fingerprint, candidate.generation, local_ordinal
                )
            && candidate.provenance.model_version.is_none()
            && candidate.provenance.prompt_hash.is_none()
            && candidate.provenance.at == Timestamp::from_micros(0)
    });
    if record.task_id != payload.task_fingerprint
        || record.request != payload.request
        || plan != &expected_plan
        || record.provenance.task_id != payload.task_fingerprint
        || !provenance_matches
        || record.provenance.at != cutoff
        || !record.perturbation.perturbations.is_empty()
        || record.perturbation.robustness_threshold.is_some()
        || record.perturbation.at != cutoff
        || !provenance_valid
    {
        return Err(MineError::DistributedContractViolation);
    }
    Ok(())
}

/// Stateless unit struct hosting distributed discovery execution entrypoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MineEngine;

impl MineEngine {
    pub fn execute_distributed_task(
        payload: &DistributedMineDiscoveryPayload,
        train: PortableMiningPhase,
        validation: PortableMiningPhase,
    ) -> Result<MineRunRecord, MineError> {
        payload.validate()?;
        mine_task_allocation_plan(&payload.request, None).map_err(|_| MineError::BudgetExceeded)?;
        if !matches!(payload.request.source, MineRunSourceDecl::Gp)
            || train.input_fingerprint.is_empty()
            || validation.input_fingerprint.is_empty()
            || train.calendar_fingerprint.is_empty()
            || train.cutoff_micros != validation.cutoff_micros
            || train.generation != validation.generation
            || train.calendar_fingerprint != validation.calendar_fingerprint
        {
            return Err(MineError::DistributedContractViolation);
        }
        let train_version = train
            .returns
            .first()
            .map(|slice| slice.version.clone())
            .ok_or(MineError::DistributedContractViolation)?;
        let validation_version = validation
            .returns
            .first()
            .map(|slice| slice.version.clone())
            .ok_or(MineError::DistributedContractViolation)?;
        let train_evaluator =
            PanelFitnessEvaluator::new(train.panel, train.returns, "CN", train_version);
        let validation_evaluator = PanelFitnessEvaluator::new(
            validation.panel,
            validation.returns,
            "CN",
            validation_version,
        );
        let expected_plan = gp_execution_decl(&payload.request, payload.deterministic_seed)?;
        let search = run_gp_search(
            &payload.task_fingerprint,
            &payload.request,
            payload.deterministic_seed,
            Box::new(train_evaluator),
            &validation_evaluator,
        )?;
        if search.declaration != expected_plan {
            return Err(MineError::DistributedContractViolation);
        }
        let request_fingerprint = payload
            .request
            .deterministic_fingerprint()
            .map_err(|_| MineError::Internal)?;
        let source_plan = MineSourcePlanDecl::Gp(search.declaration);
        let execution_fingerprint = distributed_hash(
            b"alfars.mine-execution\0",
            &(
                request_fingerprint.as_str(),
                train.input_fingerprint.as_str(),
                validation.input_fingerprint.as_str(),
                train.cutoff_micros,
                train.generation,
                &source_plan,
            ),
        )?;
        let timestamp = Timestamp::from_micros(train.cutoff_micros);
        let provenance = search
            .candidates
            .iter()
            .map(|candidate| candidate.provenance.clone())
            .collect::<Vec<_>>();
        let budget_used = search
            .train_evaluations
            .checked_add(search.validation_evaluations)
            .ok_or(MineError::BudgetExceeded)?;
        let record = MineRunRecord {
            format_version: 1,
            task_id: payload.task_fingerprint.clone(),
            request: payload.request.clone(),
            request_fingerprint: request_fingerprint.clone(),
            execution_fingerprint,
            input_fingerprint: distributed_hash(
                b"alfars.mine-public-input\0",
                &(
                    train.input_fingerprint.as_str(),
                    validation.input_fingerprint.as_str(),
                    request_fingerprint.as_str(),
                    &source_plan,
                ),
            )?,
            cutoff_micros: train.cutoff_micros,
            cutoff_fingerprint: distributed_hash(
                b"alfars.mine-cutoff\0",
                &(train.cutoff_micros, train.generation),
            )?,
            generation: train.generation,
            test_declaration_fingerprint: distributed_hash(
                b"alfars.mine-test-window\0",
                &payload.request.test,
            )?,
            market: "CN".into(),
            calendar_fingerprint: train.calendar_fingerprint,
            source_plan,
            source_completion: None,
            source_artifact: None,
            train_input_fingerprint: train.input_fingerprint,
            validation_input_fingerprint: Some(validation.input_fingerprint),
            perturbation: PerturbationDecl {
                perturbations: Vec::new(),
                robustness_threshold: None,
                at: timestamp,
            },
            provenance: ProvenanceLog {
                task_id: payload.task_fingerprint.clone(),
                entries: provenance,
                at: timestamp,
            },
            candidates: search.candidates,
            recommendations: search.recommendations,
            train_evaluations: search.train_evaluations,
            validation_evaluations: search.validation_evaluations,
            budget_used,
            deterministic_fingerprint: String::new(),
        }
        .seal()
        .map_err(|_| MineError::Internal)?;
        validate_distributed_mine_result(payload, &record)?;
        Ok(record)
    }

    pub fn resume_distributed_task(
        payload: &DistributedMineDiscoveryPayload,
        checkpoint: &DistributedMineCheckpoint,
        train: PortableMiningPhase,
        validation: PortableMiningPhase,
    ) -> Result<MineRunRecord, MineError> {
        if !checkpoint.matches(payload)? {
            return Err(MineError::CheckpointInvalid);
        }
        Self::execute_distributed_task(payload, train, validation)
    }
}

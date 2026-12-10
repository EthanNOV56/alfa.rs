use crate::error::StratError;
use crate::version::SynthesisParamVersionId;
use crate::{StratOwnerSynthesisRecord, SynthesisVersionGovernance};
use alfars_contracts::domain_ids::audit::ApprovalId;
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_core::time::Timestamp;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdjustmentTrigger {
    Scheduled,
    Event,
    Manual,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightAdjustmentRecord {
    pub trigger: AdjustmentTrigger,
    pub basis: String,
    pub approval: ApprovalId,
    pub applied_at: Timestamp,
    pub supersedes: Option<SynthesisParamVersionId>,
}

impl WeightAdjustmentRecord {
    pub fn new(
        trigger: AdjustmentTrigger,
        basis: &str,
        approval: &ApprovalId,
        applied_at: Timestamp,
        supersedes: Option<SynthesisParamVersionId>,
    ) -> Self {
        Self {
            trigger,
            basis: basis.to_string(),
            approval: approval.clone(),
            applied_at,
            supersedes,
        }
    }
}

/// Extra fitted parameters for builtin methods whose combine is not a plain
/// per-factor linear combination (L3-P1 field-level finalization, spec §1.11
/// initial layer; recorded in the P1 acceptance spec-revision list).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BuiltinPayload {
    StateAware {
        /// n_states rows x 4 features (market mean / dispersion / vol / median).
        centroids: Vec<Vec<f64>>,
        /// n_factors rows x n_states cols: per-state mean IC.
        state_ic: Vec<Vec<f64>>,
    },
}

fn version_fingerprint(
    id: &SynthesisParamVersionId,
    weights: &[(FactorId, f64)],
    record: &SynthesisVersionGovernance,
    payload: &Option<BuiltinPayload>,
) -> String {
    serde_json::to_string(&(id, weights, record, payload)).expect("version fingerprint")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightVersion {
    pub id: SynthesisParamVersionId,
    pub weights: Vec<(FactorId, f64)>,
    pub fingerprint: String,
    pub record: SynthesisVersionGovernance,
    pub builtin_payload: Option<BuiltinPayload>,
}

impl WeightVersion {
    pub fn new(
        id: SynthesisParamVersionId,
        weights: Vec<(FactorId, f64)>,
        record: WeightAdjustmentRecord,
    ) -> Self {
        let record = SynthesisVersionGovernance::Adjustment(record);
        let fingerprint = version_fingerprint(&id, &weights, &record, &None);
        Self {
            id,
            weights,
            fingerprint,
            record,
            builtin_payload: None,
        }
    }

    pub fn new_owner_synthesis(
        id: SynthesisParamVersionId,
        weights: Vec<(FactorId, f64)>,
        governance: StratOwnerSynthesisRecord,
    ) -> Result<Self, StratError> {
        governance.validate()?;
        if weights.len() < 2 || weights.iter().any(|(_, value)| !value.is_finite()) {
            return Err(StratError::OwnerMismatch {
                detail: "owner synthesis weights must be finite and contain every factor".into(),
            });
        }
        let record = SynthesisVersionGovernance::OwnerSynthesis(governance);
        let fingerprint = version_fingerprint(&id, &weights, &record, &None);
        Ok(Self {
            id,
            weights,
            fingerprint,
            record,
            builtin_payload: None,
        })
    }

    pub fn with_payload(mut self, payload: BuiltinPayload) -> Self {
        self.builtin_payload = Some(payload);
        self.fingerprint =
            version_fingerprint(&self.id, &self.weights, &self.record, &self.builtin_payload);
        self
    }
}

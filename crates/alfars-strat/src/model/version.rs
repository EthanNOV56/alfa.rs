//! Model version/snapshot (L3-P2, cr-l3-006 A-03).

use crate::model::model_ref::ModelId;
use crate::version::SynthesisParamVersionId;
use crate::weight::WeightAdjustmentRecord;
use crate::{StratError, StratOwnerSynthesisRecord, SynthesisVersionGovernance};
use alfars_core::time::DateRange;
use serde::{Deserialize, Serialize};

/// Opaque hyperparameter container (canonical JSON payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelHyperparams(pub serde_json::Value);

impl Default for ModelHyperparams {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelHyperparams {
    pub fn new() -> Self {
        Self(serde_json::json!({}))
    }

    pub fn insert(&mut self, key: &str, value: serde_json::Value) {
        self.0
            .as_object_mut()
            .expect("hyperparams object")
            .insert(key.to_string(), value);
    }

    #[allow(dead_code)] // DEBT-040: strat seam/contract surface (DEBT-049 or global-seam CR)
    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key)
    }
}

/// Opaque fitted-parameter container (canonical JSON payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelParams(pub serde_json::Value);

impl Default for ModelParams {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelParams {
    pub fn new() -> Self {
        Self(serde_json::json!({}))
    }

    pub fn insert(&mut self, key: &str, value: serde_json::Value) {
        self.0
            .as_object_mut()
            .expect("params object")
            .insert(key.to_string(), value);
    }

    pub fn get(&self, key: &str) -> Option<&serde_json::Value> {
        self.0.get(key)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSnapshot {
    pub code_commit: String,
    pub data_window: DateRange,
    pub hyperparams: ModelHyperparams,
    pub seed: u64,
    pub framework_version: String,
    pub params: ModelParams,
}

impl ModelSnapshot {
    pub fn new(
        code_commit: &str,
        data_window: DateRange,
        hyperparams: ModelHyperparams,
        seed: u64,
        framework_version: &str,
        params: ModelParams,
    ) -> Self {
        Self {
            code_commit: code_commit.to_string(),
            data_window,
            hyperparams,
            seed,
            framework_version: framework_version.to_string(),
            params,
        }
    }

    /// B4 fingerprint: canonical JSON over all six fields.
    pub fn fingerprint(&self) -> String {
        serde_json::to_string(&(
            &self.code_commit,
            &self.data_window,
            &self.hyperparams,
            self.seed,
            &self.framework_version,
            &self.params,
        ))
        .expect("snapshot fingerprint")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelVersion {
    pub id: SynthesisParamVersionId,
    pub model: ModelId,
    pub snapshot: ModelSnapshot,
    pub record: SynthesisVersionGovernance,
}

impl ModelVersion {
    /// Constructor requires the adjustment record (B44 type-level enforcement).
    pub fn new(model: ModelId, snapshot: ModelSnapshot, record: WeightAdjustmentRecord) -> Self {
        let id =
            SynthesisParamVersionId::new(format!("{}#{}", model.as_str(), snapshot.fingerprint()));
        Self {
            id,
            model,
            snapshot,
            record: SynthesisVersionGovernance::Adjustment(record),
        }
    }

    pub fn from_native_artifact(
        model: ModelId,
        snapshot: ModelSnapshot,
        governance: StratOwnerSynthesisRecord,
    ) -> Result<Self, StratError> {
        governance.validate()?;
        let id =
            SynthesisParamVersionId::new(format!("{}#{}", model.as_str(), snapshot.fingerprint()));
        Ok(Self {
            id,
            model,
            snapshot,
            record: SynthesisVersionGovernance::OwnerSynthesis(governance),
        })
    }
}

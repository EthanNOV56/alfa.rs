use crate::model::ModelVersion;
use crate::weight::WeightVersion;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SynthesisParamVersionId(pub String);

impl SynthesisParamVersionId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SynthesisParamVersion {
    BuiltinWeight(WeightVersion),
    ModelVersion(ModelVersion),
}

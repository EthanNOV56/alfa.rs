//! Risk model seam (L3-P3, cr-l3-008 A-07; DEBT-050 temp binding).

use alfars_risk::RiskModelId;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SharedRiskModelId {
    pub model: RiskModelId,
    pub parameter_version: String,
}

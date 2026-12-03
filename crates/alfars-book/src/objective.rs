//! Objective declaration surface (L3-P3, cr-l3-008 A-02).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveFunction {
    pub form: ObjectiveForm,
    pub params: Vec<ObjectiveParam>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveForm {
    MeanVariance,
    MaxSharpe,
    RiskParity,
    MaxDiversification,
    BlackLitterman,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveParam {
    pub key: ObjectiveParamKey,
    pub semantics: String,
    pub value: f64,
    pub range: (f64, f64),
    pub calibration_basis: Option<String>,
    pub class: ParamClass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveParamKey {
    RiskAversion,
    CostPenalty,
    TurnoverPenalty,
    Tau,
    Delta,
    ViewConfidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamClass {
    Strategy,
    RiskControl,
}

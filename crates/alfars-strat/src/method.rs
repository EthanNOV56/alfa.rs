use crate::model::ModelId;
use serde::{Deserialize, Serialize};

/// Two-track synthesis declaration: closed builtin set | open model reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SynthesisMethod {
    Builtin(BuiltinMethod),
    Model(ModelId),
}

/// Closed builtin synthesis method set (4 active variants, ADR-011 / CR-082).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinMethod {
    EqualWeight,
    RankAverage,
    ICWeighted {
        #[serde(default)]
        lookback_days: Option<usize>,
    },
    InverseVolatility {
        lookback_days: usize,
        min_observations: usize,
        volatility_floor: f64,
    },
}

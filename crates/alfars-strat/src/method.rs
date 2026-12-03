use crate::model::ModelId;
use crate::online::MwuConfig;
use serde::{Deserialize, Serialize};

/// Two-track synthesis declaration: closed builtin set | open model reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SynthesisMethod {
    Builtin(BuiltinMethod),
    Model(ModelId),
}

/// Closed builtin synthesis method set (11 variants, spec §1.6 / CR-082).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltinMethod {
    EqualWeight,
    RankAverage,
    SignalWeighted,
    ICWeighted {
        #[serde(default)]
        lookback_days: Option<usize>,
    },
    ICIRWeighted {
        #[serde(default)]
        lookback_days: Option<usize>,
    },
    InverseVolatility {
        lookback_days: usize,
        min_observations: usize,
        volatility_floor: f64,
    },
    FactorZooCompress {
        n_components: usize,
        #[serde(default)]
        rotate: bool,
    },
    RidgeCombine {
        #[serde(default = "default_ridge_alpha")]
        alpha: f64,
    },
    StateAware {
        #[serde(default = "default_n_states")]
        n_states: usize,
        #[serde(default = "default_ic_lookback")]
        ic_lookback: usize,
    },
    FactorComfortZone {
        #[serde(default = "default_n_states")]
        n_states: usize,
        #[serde(default = "default_activity_pctile")]
        activity_pctile: f64,
    },
    Mwu(MwuConfig),
}

fn default_ridge_alpha() -> f64 {
    1.0
}
fn default_n_states() -> usize {
    3
}
fn default_ic_lookback() -> usize {
    252
}
fn default_activity_pctile() -> f64 {
    0.7
}

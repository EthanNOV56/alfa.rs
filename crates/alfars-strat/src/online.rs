use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MwuConfig {
    pub learning_rate: f64,
    pub loss_type: MwuLoss,
    pub rebalance_freq: usize,
    pub min_history: usize,
    pub init_weights: InitWeights,
}

impl MwuConfig {
    pub fn new(
        learning_rate: f64,
        loss_type: MwuLoss,
        rebalance_freq: usize,
        min_history: usize,
        init_weights: InitWeights,
    ) -> Self {
        Self {
            learning_rate,
            loss_type,
            rebalance_freq,
            min_history,
            init_weights,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MwuLoss {
    SpearmanIC,
    RollingSharpe { window: usize },
    LongOnlyExcess { top_quantile: f64 },
    Composite { losses: Vec<(MwuLoss, f64)> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum InitWeights {
    Uniform,
    Regularized { shrinkage: f64 },
}

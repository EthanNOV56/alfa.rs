//! Manual overrides (audit-surface §1.4; algo A-05).

use alfars_core::contracts::diag_ids::LifecycleLabel;
use alfars_core::temporal::Timestamp;

#[derive(Debug, Clone, PartialEq)]
pub struct MetricsSnapshot {
    pub at: Timestamp,
    pub ic_mean: f64,
    pub ic_ir: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub turnover: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OverrideType {
    LabelChange {
        from: LifecycleLabel,
        to: LifecycleLabel,
    },
    WeightOverride {
        old: f64,
        new: f64,
    },
    ThresholdChange {
        param: String,
        old: f64,
        new: f64,
    },
    ForceInclude,
    ForceExclude,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ManualOverride {
    pub override_id: String,
    pub subject: String,
    pub at: Timestamp,
    pub user: String,
    pub override_type: OverrideType,
    pub reason: String,
    pub pre_metrics: Option<MetricsSnapshot>,
    pub post_metrics: Option<MetricsSnapshot>,
}

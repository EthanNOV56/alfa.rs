//! T3 user-facing task configs (cr-042 F-1 closure; lab-surface §1.8):
//! ScreenConfig (FactorRegister screen query) + SynthesizeConfig (StratRun).

use crate::scheduler::{ErrorClass, RetryPolicy, TaskId, TaskKind, TaskSpec};
use alfars_contracts::alpha::signal::SignalMapping;
use alfars_contracts::domain_ids::expr::FactorReleaseId;
use alfars_core::time::Duration;
use alfars_strat::legacy::factor_warehouse::SynthesisMethod;

fn retry() -> RetryPolicy {
    RetryPolicy {
        error_class: ErrorClass::NonRetryable,
        max_attempts: 0,
        backoff: Duration::from_micros(0),
    }
}

/// ScreenConfig: FactorRegister query shape (Screen queries belong to FactorRegister).
#[derive(Debug, Clone)]
pub struct ScreenConfig {
    pub tags: Vec<String>,
}

impl ScreenConfig {
    pub fn new(tags: Vec<String>) -> Self {
        Self { tags }
    }

    pub fn to_spec(&self) -> TaskSpec {
        TaskSpec {
            id: TaskId::new("screen-1"),
            kind: TaskKind::FactorReserve,
            inputs: vec![
                "screen".to_string(),
                serde_json::to_string(&self.tags).expect("tags json serialization"),
            ],
            outputs: vec!["factor-set".to_string()],
            retry: retry(),
            depends_on: vec![],
        }
    }
}

/// SynthesizeConfig: factor set + synthesis method + signal mapping -> StratRun declaration assembly.
#[derive(Debug, Clone)]
pub struct SynthesizeConfig {
    pub release_ids: Vec<FactorReleaseId>,
    pub method: SynthesisMethod,
    pub mapping: SignalMapping,
}

impl SynthesizeConfig {
    pub fn new(
        release_ids: Vec<FactorReleaseId>,
        method: SynthesisMethod,
        mapping: SignalMapping,
    ) -> Self {
        Self {
            release_ids,
            method,
            mapping,
        }
    }

    pub fn to_spec(&self) -> TaskSpec {
        TaskSpec {
            id: TaskId::new("synth-1"),
            kind: TaskKind::StratRun,
            inputs: vec![
                serde_json::to_string(&self.release_ids).expect("release ids json"),
                serde_json::to_string(&self.method).expect("method json"),
                serde_json::to_string(&self.mapping).expect("mapping json"),
            ],
            outputs: vec!["strat".to_string()],
            retry: retry(),
            depends_on: vec![],
        }
    }
}

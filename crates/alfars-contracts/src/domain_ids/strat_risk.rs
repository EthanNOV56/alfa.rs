//! Shared Strat, Opt, and Portfolio lightweight identity/view DTOs.

use serde::{Deserialize, Serialize};

use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StratId(pub u64);

impl StratId {
    #[must_use]
    pub const fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SamplingSemantics {
    FixedPointLatest,
    PreviousPeriodFrozen,
    EventDrivenImmediate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RelaxEventId(pub u64);

#[derive(Debug, Clone, PartialEq)]
pub struct NetPositionView {
    net_positions: Vec<(InstrumentId, f64)>,
    structure: Vec<(String, f64)>,
    at: Timestamp,
}

impl NetPositionView {
    #[must_use]
    pub const fn new(
        net_positions: Vec<(InstrumentId, f64)>,
        structure: Vec<(String, f64)>,
        at: Timestamp,
    ) -> Self {
        Self {
            net_positions,
            structure,
            at,
        }
    }

    #[must_use]
    pub fn net_positions(&self) -> &[(InstrumentId, f64)] {
        &self.net_positions
    }

    #[must_use]
    pub fn structure(&self) -> &[(String, f64)] {
        &self.structure
    }

    #[must_use]
    pub const fn at(&self) -> Timestamp {
        self.at
    }
}

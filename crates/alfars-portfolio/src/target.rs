//! Target position (L3-P4).

use crate::semantics::PositionSemantics;
use alfars_core::ids::InstrumentId;
use alfars_core::temporal::Timestamp;

/// Target position (cr-044): `instrument`/`quantity` are private and only
/// reachable through accessors (spec portfolio-surface §1; DEBT-045).
#[derive(Debug, Clone, PartialEq)]
pub struct TargetPosition {
    instrument: InstrumentId,
    quantity: f64,
    pub semantics: PositionSemantics,
    pub at: Timestamp,
    pub value: f64,
}

impl TargetPosition {
    /// Crate-internal construction (rounding/allocation and lab assembly);
    /// the public surface stays accessor-only.
    pub fn new(
        instrument: InstrumentId,
        quantity: f64,
        semantics: PositionSemantics,
        at: Timestamp,
        value: f64,
    ) -> Self {
        Self {
            instrument,
            quantity,
            semantics,
            at,
            value,
        }
    }

    pub fn instrument(&self) -> &InstrumentId {
        &self.instrument
    }

    pub fn quantity(&self) -> f64 {
        self.quantity
    }
}

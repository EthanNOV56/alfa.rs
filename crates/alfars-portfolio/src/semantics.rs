//! Position and price-timing semantics for target positions (pure leaf, 0 internal deps).

/// Unit interpretation carried by a [`crate::target::TargetPosition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticsKind {
    Weight,
    Amount,
    Shares,
}

/// Reference price timing convention associated with a target position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceTiming {
    PrevClose,
    Latest,
    FillPrice,
}

/// Explicit semantic annotation attached to every [`crate::target::TargetPosition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PositionSemantics {
    pub kind: SemanticsKind,
    pub price_timing: PriceTiming,
}

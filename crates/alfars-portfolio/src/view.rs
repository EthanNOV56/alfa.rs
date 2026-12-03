//! Portfolio view (L3-P4, cr-l3-009 A-06).

use crate::merge::NetInstruction;
use alfars_core::ids::InstrumentId;
use alfars_core::temporal::Timestamp;

pub use alfars_core::contracts::strat_risk_ids::NetPositionView;

/// Aggregate net instructions into the portfolio view (spec §1.11; the view
/// snapshot time is declared by the caller — consumers pass their own `at`).
pub fn aggregate(net: &[NetInstruction], at: Timestamp) -> NetPositionView {
    let net_positions: Vec<(InstrumentId, f64)> =
        net.iter().map(|n| (n.instrument, n.net_quantity)).collect();
    let structure: Vec<(String, f64)> = net
        .iter()
        .flat_map(|n| n.structure.iter().cloned())
        .collect();
    NetPositionView::new(net_positions, structure, at)
}

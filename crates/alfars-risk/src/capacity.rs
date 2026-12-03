//! Capacity gate (risk-surface §1.8; algo constraints A-04).

use alfars_core::contracts::strat_risk_ids::StratId;
use alfars_core::temporal::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CapacityReportId(pub u64);

#[derive(Debug, Clone, PartialEq)]
pub struct CapacityCheck {
    pub strategy: StratId,
    pub capacity_report: CapacityReportId,
    pub aum: f64,
    pub market_adv: f64,
    pub position_vs_adv: f64,
    pub impact_alpha_ratio: Option<f64>,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CapacityVerdict {
    Pass,
    Block { reason: String },
    Warn { message: String },
}

pub fn check(c: &CapacityCheck) -> CapacityVerdict {
    if c.market_adv <= 0.0 {
        return CapacityVerdict::Block {
            reason: "missing market adv".into(),
        };
    }
    if c.position_vs_adv > 1.0 {
        CapacityVerdict::Block {
            reason: "position exceeds market ADV".into(),
        }
    } else if c.position_vs_adv > 0.5 {
        CapacityVerdict::Warn {
            message: "position > 50% ADV".into(),
        }
    } else {
        CapacityVerdict::Pass
    }
}

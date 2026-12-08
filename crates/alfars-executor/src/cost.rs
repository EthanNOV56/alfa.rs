//! Cost model (executor-surface §1.4; algo cost).

use crate::algo::OrderIntent;
use alfars_core::time::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CostModelId(pub u64);

#[derive(Debug, Clone, PartialEq)]
pub struct CostEstimate {
    pub fee: f64,
    pub slippage: f64,
    pub impact: f64,
    pub holding: f64,
    pub total: f64,
    pub model_version: String,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CostKind {
    Commission,
    StampTax,
    Slippage,
    Impact,
    Holding,
    Other,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CostLineItem {
    pub kind: CostKind,
    pub amount: f64,
    pub rule: String,
    pub at: Timestamp,
}

/// Parameter semantics live here; parameter values live in `CostConfig`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CostConfig {
    pub fee_rate: f64,
    pub slippage_bps: f64,
    pub impact_bps: f64,
    pub holding_rate: f64,
    pub min_fee: f64,
    pub round_to: f64,
}

impl Default for CostConfig {
    fn default() -> Self {
        Self {
            fee_rate: 0.0003,
            slippage_bps: 0.5,
            impact_bps: 0.0,
            holding_rate: 0.0,
            min_fee: 5.0,
            round_to: 0.01,
        }
    }
}

/// Open trait: built-ins register here; external implementations require a CR.
pub trait CostModel {
    fn estimate(&self, intent: &OrderIntent, at: Timestamp) -> CostEstimate;
}

pub struct BuiltinCostModel {
    pub config: CostConfig,
}

impl CostModel for BuiltinCostModel {
    fn estimate(&self, intent: &OrderIntent, at: Timestamp) -> CostEstimate {
        let notional = intent.qty.abs() * intent.limit_price.unwrap_or(1.0);
        let round = |v: f64| (v / self.config.round_to).round() * self.config.round_to;
        let fee = round((notional * self.config.fee_rate).max(self.config.min_fee));
        let slippage = round(notional * self.config.slippage_bps / 10000.0);
        let impact = round(notional * self.config.impact_bps / 10000.0);
        let holding = round(notional * self.config.holding_rate);
        let total = fee + slippage + impact + holding;
        CostEstimate {
            fee,
            slippage,
            impact,
            holding,
            total,
            model_version: "builtin-v1".into(),
            at,
        }
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use crate::algo::Urgency;
    use alfars_core::ids::InstrumentId;

    fn intent(qty: f64) -> OrderIntent {
        OrderIntent {
            instrument: InstrumentId(0),
            qty,
            limit_price: Some(10.0),
            at: Timestamp(1),
            urgency: Urgency::Normal,
        }
    }

    #[test]
    fn cost_model_single_source_research_live() {
        let m = BuiltinCostModel {
            config: CostConfig::default(),
        };
        let a = m.estimate(&intent(10.0), Timestamp(1));
        let b = m.estimate(&intent(10.0), Timestamp(1));
        assert_eq!(a, b, "same intent + same params must be bitwise equal");
        assert!((a.total - (a.fee + a.slippage + a.impact + a.holding)).abs() <= f64::EPSILON);
    }
}

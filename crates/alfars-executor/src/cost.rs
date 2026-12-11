//! Execution cost, slippage, and proportional rate declarations (ADR-015).

use crate::error::ExecError;

/// Opaque identifier for a registered cost model configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CostModelId(pub u64);

/// Bar-execution cost parameters for legacy `ExecSession` / `ResearchConfig`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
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

impl CostConfig {
    /// Deterministic bar-fill total cost replacing deleted `BuiltinCostModel::estimate`.
    ///
    /// Computes `fee + slippage + impact + holding` on `notional = |qty| * price`, rounding
    /// each component to `round_to` when `round_to.is_finite() && round_to > 0.0`.
    /// Returns `0.0` when `qty` or `price` is non-finite or `notional <= 0.0`.
    pub fn estimate_total_cost(&self, qty: f64, price: f64) -> f64 {
        if !qty.is_finite() || !price.is_finite() {
            return 0.0;
        }
        let notional = qty.abs() * price;
        if !notional.is_finite() || notional <= 0.0 {
            return 0.0;
        }
        let round = |v: f64| {
            if self.round_to.is_finite() && self.round_to > 0.0 {
                (v / self.round_to).round() * self.round_to
            } else {
                v
            }
        };
        let fee = round((notional * self.fee_rate).max(self.min_fee));
        let slippage = round(notional * self.slippage_bps / 10_000.0);
        let impact = round(notional * self.impact_bps / 10_000.0);
        let holding = round(notional * self.holding_rate);
        fee + slippage + impact + holding
    }
}

/// Bilateral proportional execution cost declaration on executed notional (all four rates `>= 0`).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct T1CostDecl {
    pub buy_fee: f64,
    pub sell_fee: f64,
    pub buy_slippage: f64,
    pub sell_slippage: f64,
}

impl T1CostDecl {
    /// Standard research baseline: `buy_fee = 5 bps`, `sell_fee = 15 bps`,
    /// `buy_slippage = 10 bps`, `sell_slippage = 10 bps`.
    pub const fn defaults() -> Self {
        Self {
            buy_fee: 0.0005,
            sell_fee: 0.0015,
            buy_slippage: 0.001,
            sell_slippage: 0.001,
        }
    }

    /// Reject negative or non-finite cost rates fail-closed with [`ExecError::InvalidCost`].
    pub fn validate(&self) -> Result<(), ExecError> {
        for (name, value) in [
            ("buy_fee", self.buy_fee),
            ("sell_fee", self.sell_fee),
            ("buy_slippage", self.buy_slippage),
            ("sell_slippage", self.sell_slippage),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(ExecError::InvalidCost(format!(
                    "{name} must be finite and non-negative (got {value})"
                )));
            }
        }
        Ok(())
    }
}

/// Canonical T2/T3 alias for [`T1CostDecl`] (proportional bilateral rates on executed notional).
pub type MatrixCostDecl = T1CostDecl;

/// Closed cost identity token for the standardized strict single-factor backtest route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FactorCostProfile {
    AlphaBaseline,
}

impl FactorCostProfile {
    pub const fn resolve(self) -> MatrixCostDecl {
        match self {
            Self::AlphaBaseline => MatrixCostDecl::defaults(),
        }
    }
}

/// Optional liquidity-tiered slippage model layered on top of base `buy_slippage` / `sell_slippage`.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NavSlippageModel {
    /// Constant base slippage from [`MatrixCostDecl`].
    #[default]
    Flat,
    /// Square-root market impact:
    /// `base_rate + impact_bps * 1e-4 * sqrt(clip(notional / max(adv, adv_floor), 0, 1))`.
    SqrtImpact { impact_bps: f64, adv_floor: f64 },
}

impl NavSlippageModel {
    /// Additional impact rate strictly above base slippage (`0.0` for `Flat` or non-positive inputs).
    pub fn impact_rate(self, trade_notional: f64, adv: Option<f64>) -> f64 {
        match self {
            Self::Flat => 0.0,
            Self::SqrtImpact {
                impact_bps,
                adv_floor,
            } => {
                if !trade_notional.is_finite()
                    || trade_notional <= 0.0
                    || !impact_bps.is_finite()
                    || impact_bps <= 0.0
                {
                    return 0.0;
                }
                let floor = if adv_floor.is_finite() {
                    adv_floor.max(1e-12)
                } else {
                    1e-12
                };
                let denom = adv
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(floor)
                    .max(floor);
                let part = (trade_notional / denom).clamp(0.0, 1.0);
                impact_bps * 1e-4 * part.sqrt()
            }
        }
    }

    /// Total proportional rate `base_rate + self.impact_rate(trade_notional, adv)`.
    pub fn effective_rate(self, base_rate: f64, trade_notional: f64, adv: Option<f64>) -> f64 {
        base_rate + self.impact_rate(trade_notional, adv)
    }
}

/// Compute single-order fill transaction cost with brokerage-only minimum commission floor (AF-134).
///
/// For any non-zero fill (`notional > 0.0`):
/// `cost = (notional * comm_rate).max(min_commission) + notional * extra_rate`.
///
/// The minimum commission floor applies strictly to brokerage commission (`comm_rate`),
/// never swallowing stamp duty, transfer fees, or slippage (`extra_rate`).
/// When `notional <= 0.0` or non-finite, returns `0.0`.
pub fn compute_fill_cost(
    notional: f64,
    _is_buy: bool,
    comm_rate: f64,
    extra_rate: f64,
    min_commission: f64,
) -> f64 {
    if !notional.is_finite() || notional <= 0.0 {
        return 0.0;
    }
    let floor = if min_commission.is_finite() && min_commission > 0.0 {
        min_commission
    } else {
        0.0
    };
    (notional * comm_rate).max(floor) + notional * extra_rate
}

#[cfg(test)]
mod lane4_tests {
    use super::*;

    #[test]
    fn cost_model_single_source_research_live() {
        let cfg = CostConfig::default();
        let a = cfg.estimate_total_cost(10.0, 10.0);
        let b = cfg.estimate_total_cost(10.0, 10.0);
        assert_eq!(a, b, "same intent + same params must be bitwise equal");
        assert!((a - 5.01).abs() <= 1e-12);
    }
}

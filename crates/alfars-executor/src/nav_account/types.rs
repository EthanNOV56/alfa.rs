//! Compounding NAV account configuration, schedule, and settlement summary contracts.

use alfars_portfolio::LotRoundingPolicy;

use crate::cost::{FeeSchedule, NavSlippageModel};
use crate::tradability::{LimitRule, resolve_effective_limit_rule};

/// Weight-matrix reading schedule shared by compounding NAV and date-serial kernels:
/// - `Daily` (default): every row is a rebalance day, including day 0.
/// - `Sparse { threshold }`: rebalance only when the target weight row changes or the
///   estimated one-sided turnover reaches `threshold`; positions drift naturally in between.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum RebalanceSchedule {
    #[default]
    Daily,
    Sparse {
        threshold: f64,
    },
}

/// Configuration for the compounding NAV account kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct NavAccountConfig {
    pub booksize: f64,
    pub schedule: RebalanceSchedule,
    pub warmup_days: usize,
    pub allow_cash: bool,
    pub lot_size: Option<usize>,
    pub lot_rounding: LotRoundingPolicy,
    pub slippage_model: NavSlippageModel,
    pub min_trade_delta: f64,
    /// AF-118: Optional per-day skip mask (length `n_dates`). When `true`, hold existing
    /// shares/positions with `0.0` turnover and `0.0` transaction cost.
    pub skip_rebalance: Option<Vec<bool>>,
    /// AF-114/AF-123/AF-121: Enable signed (long/short) stateful NAV account execution.
    pub allow_short: bool,
    /// When `true` (default), Phase 1 executes sells so net sell proceeds fund Phase 2 buys.
    /// When `false`, buys are funded strictly from pre-existing cash before sells settle.
    pub sell_before_buy: bool,
    /// AF-119: Optional per-asset contract multipliers (length `n_assets`, finite `> 0.0`).
    /// `None` defaults to `1.0` for all assets.
    pub contract_multipliers: Option<Vec<f64>>,
    /// AF-134: Per-fill brokerage-only minimum commission floor in account currency (default `0.0`).
    pub min_commission: f64,
    /// AF-134: Optional explicit buy-side brokerage commission rate (separated from transfer/slippage).
    pub buy_commission_rate: Option<f64>,
    /// AF-134: Optional explicit sell-side brokerage commission rate (separated from stamp duty/slippage).
    pub sell_commission_rate: Option<f64>,
}

impl Default for NavAccountConfig {
    fn default() -> Self {
        Self {
            booksize: 1.0,
            schedule: RebalanceSchedule::Daily,
            warmup_days: 1,
            allow_cash: true,
            lot_size: None,
            lot_rounding: LotRoundingPolicy::Floor,
            slippage_model: NavSlippageModel::Flat,
            min_trade_delta: 0.0,
            skip_rebalance: None,
            allow_short: false,
            sell_before_buy: true,
            contract_multipliers: None,
            min_commission: 0.0,
            buy_commission_rate: None,
            sell_commission_rate: None,
        }
    }
}

/// Output of the compounding NAV account kernel.
#[derive(Debug, Clone, PartialEq)]
pub struct NavAccountOutput {
    pub ret: Vec<f64>,
    pub nav: Vec<f64>,
    pub pnl: Vec<f64>,
    /// Two-sided daily turnover (`traded_notional / prev_nav`), consistent with `turnover_convention == "two_sided"`.
    pub turnover: Vec<f64>,
    /// Total daily fee/slippage cost divided by `prev_nav`.
    pub cost: Vec<f64>,
    /// Daily EOD active holding count.
    pub n_holdings: Vec<usize>,
    /// Daily EOD cash ratio (`cash / nav`).
    pub cash_ratio: Vec<f64>,
    /// Row-major `(n_dates, n_assets)` EOD realized weights.
    pub realized_weights: Vec<f64>,
}

/// Two-phase sell-then-buy settlement output for one rebalance event.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousSettlement {
    pub new_vals: Vec<f64>,
    pub new_cash: f64,
    pub total_traded: f64,
    pub total_fee: f64,
    pub sell_vals: Vec<f64>,
    pub buy_vals: Vec<f64>,
}

/// Resolve `LimitRule::Auto` against a [`FeeSchedule`] (`CnCbPit → CnCbPit`,
/// `CnAsharePit → CnAsharePit`, `Constant → ColumnsOnly`) while keeping
/// `tradability ⊥ cost` in the core module DAG.
pub const fn resolve_limit_rule_for_schedule(rule: LimitRule, schedule: FeeSchedule) -> LimitRule {
    let default_rule = match schedule {
        FeeSchedule::CnCbPit => LimitRule::CnCbPit,
        FeeSchedule::CnAsharePit => LimitRule::CnAsharePit,
        FeeSchedule::Constant => LimitRule::ColumnsOnly,
    };
    resolve_effective_limit_rule(rule, default_rule)
}

/// Output of a single two-phase sell-then-buy integer-lot rebalance step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LotSettlement {
    pub new_cash: f64,
    pub total_traded: f64,
    pub total_fee: f64,
}

//! Execution cost, slippage, and point-in-time statutory fee schedules (ADR-015).

use alfars_core::time::{Date, TradingDate};
use chrono::Datelike;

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

/// Point-in-time statutory fee schedule layered on top of caller brokerage commission & slippage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeeSchedule {
    /// Use caller-supplied constant [`MatrixCostDecl`] rates directly.
    #[default]
    Constant,
    /// Point-in-time CN A-share statutory fee schedule (MOF/STA stamp duty on sells,
    /// SSE/SZSE handling + CSRC regulatory, CSDC transfer fee) added on top of
    /// net brokerage commission plus caller slippage.
    CnAsharePit,
    /// Point-in-time CN convertible-bond statutory fee schedule: zero stamp duty,
    /// zero CSDC transfer fee, symmetric exchange handling + regulatory fee (`0.4 bps`
    /// each side) added on top of net brokerage commission plus caller slippage.
    CnCbPit,
}

impl FeeSchedule {
    /// Parse `None | Some("constant" | "cn_ashare_pit" | "cn_cb_pit")`.
    pub fn parse(raw: Option<&str>) -> Result<Self, ExecError> {
        match raw {
            None | Some("constant") => Ok(Self::Constant),
            Some("cn_ashare_pit") => Ok(Self::CnAsharePit),
            Some("cn_cb_pit") => Ok(Self::CnCbPit),
            Some(other) => Err(ExecError::InvalidCost(format!(
                "unknown fee_schedule {other:?} (expected None, 'constant', 'cn_ashare_pit', or 'cn_cb_pit')"
            ))),
        }
    }
}

/// Per-side decomposition into brokerage commission (subject to `min_commission` floor)
/// and non-brokerage statutory + slippage extra rates (exempt from `min_commission` floor).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CommissionAndExtraRates {
    pub buy_commission_rate: f64,
    pub sell_commission_rate: f64,
    pub buy_extra_rate: f64,
    pub sell_extra_rate: f64,
}

/// Unified per-fill fee and slippage evaluator shared across daily compounding NAV
/// settlement and pseudo-production replay.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavFeeParams {
    pub buy_base_rate: f64,
    pub sell_base_rate: f64,
    pub buy_comm_rate: f64,
    pub sell_comm_rate: f64,
    pub buy_extra_base: f64,
    pub sell_extra_base: f64,
    pub min_commission: f64,
    pub slippage_model: NavSlippageModel,
}

impl NavFeeParams {
    /// Construct fee parameters from a daily [`MatrixCostDecl`] plus optional explicit
    /// brokerage commission rate overrides and minimum commission floor.
    pub fn from_day_cost(
        day_cost: &MatrixCostDecl,
        min_commission: f64,
        buy_commission_rate: Option<f64>,
        sell_commission_rate: Option<f64>,
        slippage_model: NavSlippageModel,
    ) -> Self {
        let buy_base_rate = day_cost.buy_fee + day_cost.buy_slippage;
        let sell_base_rate = day_cost.sell_fee + day_cost.sell_slippage;
        let (buy_comm_rate, buy_extra_base) = match buy_commission_rate {
            Some(c) => (c, (buy_base_rate - c).max(0.0)),
            None => (day_cost.buy_fee, day_cost.buy_slippage),
        };
        let (sell_comm_rate, sell_extra_base) = match sell_commission_rate {
            Some(c) => (c, (sell_base_rate - c).max(0.0)),
            None => (day_cost.sell_fee, day_cost.sell_slippage),
        };
        let floor = if min_commission.is_finite() {
            min_commission.max(0.0)
        } else {
            0.0
        };
        Self {
            buy_base_rate,
            sell_base_rate,
            buy_comm_rate,
            sell_comm_rate,
            buy_extra_base,
            sell_extra_base,
            min_commission: floor,
            slippage_model,
        }
    }

    /// Construct zero-floor proportional fee parameters from flat buy/sell total rates.
    pub fn from_flat_rates(
        buy_rate: f64,
        sell_rate: f64,
        slippage_model: NavSlippageModel,
    ) -> Self {
        Self {
            buy_base_rate: buy_rate,
            sell_base_rate: sell_rate,
            buy_comm_rate: buy_rate,
            sell_comm_rate: sell_rate,
            buy_extra_base: 0.0,
            sell_extra_base: 0.0,
            min_commission: 0.0,
            slippage_model,
        }
    }

    /// Construct fee parameters directly from resolved brokerage commission and
    /// non-brokerage statutory/slippage extra rates.
    pub fn from_commission_and_extra(
        rates: CommissionAndExtraRates,
        min_commission: f64,
        slippage_model: NavSlippageModel,
    ) -> Self {
        let buy_comm_rate = rates.buy_commission_rate.max(0.0);
        let sell_comm_rate = rates.sell_commission_rate.max(0.0);
        let buy_extra_base = rates.buy_extra_rate.max(0.0);
        let sell_extra_base = rates.sell_extra_rate.max(0.0);
        let floor = if min_commission.is_finite() {
            min_commission.max(0.0)
        } else {
            0.0
        };
        Self {
            buy_base_rate: buy_comm_rate + buy_extra_base,
            sell_base_rate: sell_comm_rate + sell_extra_base,
            buy_comm_rate,
            sell_comm_rate,
            buy_extra_base,
            sell_extra_base,
            min_commission: floor,
            slippage_model,
        }
    }

    /// Additional liquidity-impact rate strictly above base slippage (`0.0` for `Flat`).
    pub fn impact_rate(&self, notional: f64, adv: Option<f64>) -> f64 {
        self.slippage_model.impact_rate(notional, adv)
    }

    /// Evaluate total single-fill transaction cost including brokerage-only minimum
    /// commission floor and optional liquidity-tiered market impact.
    pub fn fill_cost(&self, notional: f64, is_buy: bool, adv: Option<f64>) -> f64 {
        if !notional.is_finite() || notional <= 0.0 {
            return 0.0;
        }
        if self.min_commission <= 0.0 {
            let base = if is_buy {
                self.buy_base_rate
            } else {
                self.sell_base_rate
            };
            notional * self.slippage_model.effective_rate(base, notional, adv)
        } else {
            let impact_rate = self.impact_rate(notional, adv);
            let (comm_rate, extra_base) = if is_buy {
                (self.buy_comm_rate, self.buy_extra_base)
            } else {
                (self.sell_comm_rate, self.sell_extra_base)
            };
            compute_fill_cost(
                notional,
                is_buy,
                comm_rate,
                extra_base + impact_rate,
                self.min_commission,
            )
        }
    }
}

fn date_to_ymd_i64(date: Date) -> i64 {
    chrono::NaiveDate::try_from(date)
        .map(|naive| {
            i64::from(naive.year()) * 10_000
                + i64::from(naive.month()) * 100
                + i64::from(naive.day())
        })
        .unwrap_or(0)
}

/// Return `(buy_statutory_rate, sell_statutory_rate)` for CN A-shares on `date`:
/// - `buy_statutory = exchange_handling_and_reg + csdc_transfer`
/// - `sell_statutory = exchange_handling_and_reg + csdc_transfer + stamp_duty`
///
/// Brokerage commission is intentionally excluded so callers can enforce brokerage-only
/// minimum commission floors (`AF-134`) without swallowing statutory tax/transfer fees.
pub fn cn_ashare_pit_statutory_rates(date: Date) -> (f64, f64) {
    let ymd = date_to_ymd_i64(date);
    let handling_and_reg = if ymd < 20_150_801 {
        0.0000896
    } else if ymd < 20_230_828 {
        0.0000687
    } else {
        0.0000541
    };
    let transfer = if ymd < 20_220_429 { 0.00002 } else { 0.00001 };
    let stamp_sell = if ymd < 20_230_828 { 0.0010 } else { 0.0005 };
    let statutory_both = handling_and_reg + transfer;
    (statutory_both, statutory_both + stamp_sell)
}

/// Exact PIT CN A-share statutory + brokerage cost declaration with independent
/// buy-side and sell-side brokerage commissions and slippages.
pub fn cn_ashare_pit_cost_sided(
    date: Date,
    buy_commission: f64,
    sell_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl {
    let (buy_statutory, sell_statutory) = cn_ashare_pit_statutory_rates(date);
    MatrixCostDecl {
        buy_fee: buy_commission + buy_statutory,
        sell_fee: sell_commission + sell_statutory,
        buy_slippage,
        sell_slippage,
    }
}

/// Symmetric-commission convenience wrapper over [`cn_ashare_pit_cost_sided`].
pub fn cn_ashare_pit_cost(
    date: Date,
    net_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl {
    cn_ashare_pit_cost_sided(
        date,
        net_commission,
        net_commission,
        buy_slippage,
        sell_slippage,
    )
}

/// Exact PIT CN convertible-bond statutory + brokerage cost declaration:
/// zero stamp duty, zero CSDC transfer fee, symmetric `0.4 bps` (`0.00004`) exchange
/// handling + regulatory fee on both sides.
pub fn cn_cb_pit_cost_sided(
    _date: Date,
    buy_commission: f64,
    sell_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl {
    let statutory_both = 0.00004;
    MatrixCostDecl {
        buy_fee: buy_commission + statutory_both,
        sell_fee: sell_commission + statutory_both,
        buy_slippage,
        sell_slippage,
    }
}

/// Symmetric-commission convenience wrapper over [`cn_cb_pit_cost_sided`].
pub fn cn_cb_pit_cost(
    date: Date,
    net_commission: f64,
    buy_slippage: f64,
    sell_slippage: f64,
) -> MatrixCostDecl {
    cn_cb_pit_cost_sided(
        date,
        net_commission,
        net_commission,
        buy_slippage,
        sell_slippage,
    )
}

/// Resolve per-side brokerage commission vs. statutory + slippage extra rates on `date`.
///
/// Guarantees exact brokerage-only floor semantics:
/// `fill_cost = max(min_commission, notional * comm_rate) + notional * (statutory_rate + slippage_rate)`.
pub fn resolve_commission_and_extra_rates(
    date: Date,
    base: &MatrixCostDecl,
    schedule: FeeSchedule,
    buy_commission_override: Option<f64>,
    sell_commission_override: Option<f64>,
) -> CommissionAndExtraRates {
    let (buy_stat, sell_stat) = match schedule {
        FeeSchedule::Constant => (0.0, 0.0),
        FeeSchedule::CnAsharePit => cn_ashare_pit_statutory_rates(date),
        FeeSchedule::CnCbPit => (0.00004, 0.00004),
    };
    let (buy_commission_rate, buy_extra_rate) = match buy_commission_override {
        Some(c) => {
            let comm = c.max(0.0);
            let total = base.buy_fee + buy_stat + base.buy_slippage;
            (comm, (total - comm).max(0.0))
        }
        None => (base.buy_fee.max(0.0), buy_stat + base.buy_slippage.max(0.0)),
    };
    let (sell_commission_rate, sell_extra_rate) = match sell_commission_override {
        Some(c) => {
            let comm = c.max(0.0);
            let total = base.sell_fee + sell_stat + base.sell_slippage;
            (comm, (total - comm).max(0.0))
        }
        None => (
            base.sell_fee.max(0.0),
            sell_stat + base.sell_slippage.max(0.0),
        ),
    };
    CommissionAndExtraRates {
        buy_commission_rate,
        sell_commission_rate,
        buy_extra_rate,
        sell_extra_rate,
    }
}

/// Expand a [`FeeSchedule`] across `dates` (`None` for [`FeeSchedule::Constant`],
/// `Some(vec)` of length `dates.len()` for PIT schedules).
pub fn resolve_daily_costs(
    dates: &[TradingDate],
    base: &MatrixCostDecl,
    schedule: FeeSchedule,
) -> Option<Vec<MatrixCostDecl>> {
    match schedule {
        FeeSchedule::Constant => None,
        FeeSchedule::CnAsharePit => Some(
            dates
                .iter()
                .map(|d| {
                    cn_ashare_pit_cost_sided(
                        Date::try_from(*d).unwrap_or_else(|_| Date::from_days(u32::MAX)),
                        base.buy_fee,
                        base.sell_fee,
                        base.buy_slippage,
                        base.sell_slippage,
                    )
                })
                .collect(),
        ),
        FeeSchedule::CnCbPit => Some(
            dates
                .iter()
                .map(|d| {
                    cn_cb_pit_cost_sided(
                        Date::try_from(*d).unwrap_or_else(|_| Date::from_days(u32::MAX)),
                        base.buy_fee,
                        base.sell_fee,
                        base.buy_slippage,
                        base.sell_slippage,
                    )
                })
                .collect(),
        ),
    }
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

    #[test]
    fn fee_schedule_parse_and_cn_pit_regimes() {
        assert_eq!(FeeSchedule::parse(None).unwrap(), FeeSchedule::Constant);
        assert_eq!(
            FeeSchedule::parse(Some("constant")).unwrap(),
            FeeSchedule::Constant
        );
        assert_eq!(
            FeeSchedule::parse(Some("cn_ashare_pit")).unwrap(),
            FeeSchedule::CnAsharePit
        );
        assert_eq!(
            FeeSchedule::parse(Some("cn_cb_pit")).unwrap(),
            FeeSchedule::CnCbPit
        );
        assert!(matches!(
            FeeSchedule::parse(Some("bogus")),
            Err(ExecError::InvalidCost(_))
        ));

        // Exact day-before and day-of probes across all 4 CN A-share statutory regimes.
        let (b0, s0) = cn_ashare_pit_statutory_rates(Date::from_civil(2015, 7, 31).unwrap());
        assert!((b0 - 0.0001096).abs() <= 1e-15);
        assert!((s0 - 0.0011096).abs() <= 1e-15);

        let (b1, s1) = cn_ashare_pit_statutory_rates(Date::from_civil(2015, 8, 1).unwrap());
        assert!((b1 - 0.0000887).abs() <= 1e-15);
        assert!((s1 - 0.0010887).abs() <= 1e-15);

        let (b2, s2) = cn_ashare_pit_statutory_rates(Date::from_civil(2022, 4, 28).unwrap());
        assert!((b2 - 0.0000887).abs() <= 1e-15);
        assert!((s2 - 0.0010887).abs() <= 1e-15);

        let (b3, s3) = cn_ashare_pit_statutory_rates(Date::from_civil(2022, 4, 29).unwrap());
        assert!((b3 - 0.0000787).abs() <= 1e-15);
        assert!((s3 - 0.0010787).abs() <= 1e-15);

        let (b4, s4) = cn_ashare_pit_statutory_rates(Date::from_civil(2023, 8, 27).unwrap());
        assert!((b4 - 0.0000787).abs() <= 1e-15);
        assert!((s4 - 0.0010787).abs() <= 1e-15);

        let (b5, s5) = cn_ashare_pit_statutory_rates(Date::from_civil(2023, 8, 28).unwrap());
        assert!((b5 - 0.0000641).abs() <= 1e-15);
        assert!((s5 - 0.0005641).abs() <= 1e-15);

        // CB PIT symmetric 0.4 bps.
        let cb = cn_cb_pit_cost(
            Date::from_civil(2024, 1, 2).unwrap(),
            0.00005,
            0.0002,
            0.0003,
        );
        assert!((cb.buy_fee - 0.00009).abs() <= 1e-15);
        assert!((cb.sell_fee - 0.00009).abs() <= 1e-15);
        assert!((cb.buy_slippage - 0.0002).abs() <= 1e-15);
        assert!((cb.sell_slippage - 0.0003).abs() <= 1e-15);
    }

    #[test]
    fn nav_fee_params_and_commission_extra_split() {
        let base = MatrixCostDecl {
            buy_fee: 0.00025,
            sell_fee: 0.00025,
            buy_slippage: 0.0005,
            sell_slippage: 0.0005,
        };
        let d_post = Date::from_civil(2024, 3, 1).unwrap();
        let split =
            resolve_commission_and_extra_rates(d_post, &base, FeeSchedule::CnAsharePit, None, None);
        assert!((split.buy_commission_rate - 0.00025).abs() <= 1e-15);
        assert!((split.sell_commission_rate - 0.00025).abs() <= 1e-15);
        assert!((split.buy_extra_rate - (0.0000641 + 0.0005)).abs() <= 1e-15);
        assert!((split.sell_extra_rate - (0.0005641 + 0.0005)).abs() <= 1e-15);

        let params = NavFeeParams::from_commission_and_extra(split, 5.0, NavSlippageModel::Flat);
        // 10_000 sell: comm = max(2.5, 5.0) = 5.0; extra = 10_000 * 0.0010641 = 10.641
        let sell_cost = params.fill_cost(10_000.0, false, None);
        assert!((sell_cost - 15.641).abs() <= 1e-12);

        // resolve_daily_costs: Constant -> None; PIT -> Some(len == dates.len()).
        let tds = [
            TradingDate::from(Date::from_civil(2023, 8, 25).unwrap()),
            TradingDate::from(Date::from_civil(2023, 8, 28).unwrap()),
        ];
        assert!(resolve_daily_costs(&tds, &base, FeeSchedule::Constant).is_none());
        let daily = resolve_daily_costs(&tds, &base, FeeSchedule::CnAsharePit).unwrap();
        assert_eq!(daily.len(), 2);
        assert!((daily[0].sell_fee - (0.00025 + 0.0010787)).abs() <= 1e-15);
        assert!((daily[1].sell_fee - (0.00025 + 0.0005641)).abs() <= 1e-15);
    }
}

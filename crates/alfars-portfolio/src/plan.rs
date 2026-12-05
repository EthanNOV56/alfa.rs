//! Rebalance planning (L3-P4, cr-l3-009 A-11).

use crate::error::PortfolioError;
use crate::target::TargetPosition;
use alfars_core::ids::InstrumentId;
use alfars_core::time::Timestamp;

pub use alfars_contracts::trading::exec::OrderSide;

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionStep {
    pub instrument: InstrumentId,
    pub side: OrderSide,
    pub quantity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettlementTiming {
    T0,
    T1,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CashEvent {
    pub at: Timestamp,
    pub amount: f64,
    pub available_at: SettlementTiming,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RebalancePlan {
    targets: Vec<TargetPosition>,
    pub sequence: Vec<ExecutionStep>,
    pub cash_chain: Vec<CashEvent>,
}

impl RebalancePlan {
    /// Wrap target positions into a rebalance plan (cr-044, DEBT-045).
    /// `sequence`/`cash_chain` are produced by `plan_rebalance`/`chain_cash`;
    /// a plan assembled from an external weights artifact carries the targets
    /// only and is executed directly by the research replay.
    pub fn new(targets: Vec<TargetPosition>) -> Result<Self, PortfolioError> {
        if targets.is_empty() {
            return Err(PortfolioError::Internal {
                reason: "rebalance plan requires at least one target".into(),
            });
        }
        Ok(Self {
            targets,
            sequence: Vec::new(),
            cash_chain: Vec::new(),
        })
    }

    pub fn targets(&self) -> &[TargetPosition] {
        &self.targets
    }
}

pub fn plan_rebalance(
    targets: &[TargetPosition],
    current_cash: f64,
) -> Result<RebalancePlan, PortfolioError> {
    // cr-045: cash semantics use the
    // amount caliber — TargetPosition.value = qty × reference_price (refresh
    // recomputed at assembly). quantity stays the share caliber for the order face.
    let mut sequence = Vec::new();
    let mut cash_chain = Vec::new();
    let mut sell_total = 0.0;
    let mut event_at = None;
    let mut sorted = targets.to_vec();
    sorted.sort_by_key(|t| t.instrument().as_u64());
    for t in &sorted {
        if t.quantity() != 0.0 && !t.value.is_finite() {
            return Err(PortfolioError::Internal {
                reason: format!(
                    "target value must be finite (amount caliber = qty × reference price), instrument {}",
                    t.instrument().as_u64()
                ),
            });
        }
        if t.quantity() < 0.0 {
            sequence.push(ExecutionStep {
                instrument: *t.instrument(),
                side: OrderSide::Sell,
                quantity: -t.quantity(),
            });
            sell_total += -t.value; // sell value negative -> proceeds positive
            event_at.get_or_insert(t.at);
        } else if t.quantity() > 0.0 {
            sequence.push(ExecutionStep {
                instrument: *t.instrument(),
                side: OrderSide::Buy,
                quantity: t.quantity(),
            });
            event_at.get_or_insert(t.at);
        }
    }
    // Cash chain: sells settle T0 (proxy), buys consume after sells; event
    // timestamp is wired from the target positions (cr-045 wiring).
    let at = event_at.unwrap_or_else(|| Timestamp::from_micros(0));
    cash_chain.push(CashEvent {
        at,
        amount: sell_total,
        available_at: SettlementTiming::T0,
    });
    let buy_total: f64 = sorted
        .iter()
        .filter(|t| t.quantity() > 0.0)
        .map(|t| t.value)
        .sum();
    if buy_total > current_cash + sell_total + 1e-8 {
        return Err(PortfolioError::BudgetMismatch {
            detail: format!("buy total {buy_total} > cash {current_cash} + proceeds {sell_total}"),
        });
    }
    Ok(RebalancePlan {
        targets: sorted,
        sequence,
        cash_chain,
    })
}

pub fn chain_cash(
    plan: &RebalancePlan,
    settlement: &[(String, SettlementTiming)],
) -> Result<RebalancePlan, PortfolioError> {
    let mut out = plan.clone();
    out.cash_chain.clear();
    for step in &out.sequence {
        let timing = settlement
            .iter()
            .find(|(k, _)| k == &step.instrument.as_u64().to_string())
            .map(|(_, t)| *t)
            .unwrap_or(SettlementTiming::T0);
        let target = out.targets().iter().find(|t| {
            t.instrument() == &step.instrument
                && match step.side {
                    OrderSide::Sell => t.quantity() < 0.0,
                    OrderSide::Buy => t.quantity() > 0.0,
                }
        });
        let value = target
            .map(|t| t.value)
            .ok_or_else(|| PortfolioError::Internal {
                reason: format!(
                    "cash chain step missing target value for {}",
                    step.instrument.as_u64()
                ),
            })?;
        if !value.is_finite() {
            return Err(PortfolioError::Internal {
                reason: format!(
                    "cash chain target value must be finite for {}",
                    step.instrument.as_u64()
                ),
            });
        }
        // cr-045: amount = -value (sell value negative -> proceeds positive;
        // buy value positive -> outlay negative); at is wired from the corresponding target.
        out.cash_chain.push(CashEvent {
            at: target.map(|t| t.at).unwrap_or_else(|| {
                out.targets()
                    .first()
                    .map(|t| t.at)
                    .unwrap_or_else(|| Timestamp::from_micros(0))
            }),
            amount: -value,
            available_at: timing,
        });
    }
    Ok(out)
}

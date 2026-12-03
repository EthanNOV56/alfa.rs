//! Allocation and rounding (L3-P4, cr-l3-009 A-07/A-08/A-09).

use crate::error::PortfolioError;
use crate::merge::NetInstruction;
use crate::semantics::PositionSemantics;
use crate::target::TargetPosition;
use alfars_core::temporal::Timestamp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocationRounding {
    LotFloor,
    TickFloor,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RemainderRule {
    LargestRemainder,
    Priority(Vec<String>),
    DeterministicSeed(u64),
}

#[derive(Debug, Clone, PartialEq)]
pub struct AllocationRule {
    pub rounding: AllocationRounding,
    pub remainder: RemainderRule,
}

impl AllocationRule {
    pub fn new(rounding: AllocationRounding, remainder: RemainderRule) -> Self {
        Self {
            rounding,
            remainder,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum AttributionCaliber {
    ProRata,
    Fixed(Vec<(String, f64)>),
    Adaptive,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CapitalBudget {
    pub total: f64,
    pub allocations: Vec<(String, f64)>,
    pub attribution_caliber: AttributionCaliber,
}

impl CapitalBudget {
    pub fn new(
        total: f64,
        allocations: Vec<(String, f64)>,
        attribution_caliber: AttributionCaliber,
    ) -> Result<Self, PortfolioError> {
        let sum: f64 = allocations.iter().map(|(_, v)| v).sum();
        if (sum - total).abs() > 1e-8 {
            return Err(PortfolioError::BudgetMismatch {
                detail: format!("allocations sum {sum} != total {total}"),
            });
        }
        Ok(Self {
            total,
            allocations,
            attribution_caliber,
        })
    }
}

pub fn allocate_capital(
    net: &[NetInstruction],
    budget: &CapitalBudget,
    _rule: &AllocationRule,
) -> Result<Vec<TargetPosition>, PortfolioError> {
    let mut out = Vec::new();
    for n in net {
        // Contributors resolved to budget allocation shares (deterministic).
        let contributing: Vec<(String, f64)> = n
            .contributors
            .iter()
            .filter_map(|c| {
                budget
                    .allocations
                    .iter()
                    .find(|(name, _)| name == c)
                    .cloned()
            })
            .collect();
        let share_total: f64 = contributing.iter().map(|(_, v)| v).sum();
        for (name, alloc) in &contributing {
            let q = if share_total > 0.0 {
                n.net_quantity * alloc / share_total
            } else {
                0.0
            };
            // cr-047: the target-position timestamp is injected by the lab assembly layer (at refresh/backtest
            // assembly sites it overrides TargetPosition.at); the frozen alloc signature carries no timestamp; the internal placeholder 0
            // is not a production at (T7 station wiring = assembly layer; recorded in the ledger).
            out.push(TargetPosition::new(
                n.instrument,
                q,
                PositionSemantics {
                    kind: crate::semantics::SemanticsKind::Weight,
                    price_timing: crate::semantics::PriceTiming::PrevClose,
                },
                Timestamp::from_u64(0),
                q,
            ));
            let _ = name;
        }
    }
    Ok(out)
}

pub fn round_targets(
    targets: &[TargetPosition],
    _rule: &AllocationRule,
) -> Result<Vec<TargetPosition>, PortfolioError> {
    let mut out = Vec::new();
    for t in targets {
        let rounded = t.quantity().floor();
        let frac = t.quantity() - rounded;
        let nt = TargetPosition::new(*t.instrument(), rounded, t.semantics.clone(), t.at, rounded);
        out.push((nt, frac));
    }
    // Deterministic remainder distribution: largest remainder first, ties by
    // instrument id (I-04).
    let mut idx: Vec<usize> = (0..out.len()).collect();
    idx.sort_by(|&a, &b| {
        out[b].1.total_cmp(&out[a].1).then_with(|| {
            out[a]
                .0
                .instrument()
                .as_u64()
                .cmp(&out[b].0.instrument().as_u64())
        })
    });
    let mut result: Vec<TargetPosition> = out.iter().map(|(t, _)| t.clone()).collect();
    if !idx.is_empty() {
        // cr-045: value and quantity bump together exactly once (the
        // constructor carries the +1.0; no second mutation).
        let first = &result[idx[0]];
        let bumped = TargetPosition::new(
            *first.instrument(),
            first.quantity() + 1.0,
            first.semantics.clone(),
            first.at,
            first.value + 1.0,
        );
        result[idx[0]] = bumped;
    }
    Ok(result)
}

pub fn assert_conservation(
    targets: &[TargetPosition],
    budget: &CapitalBudget,
) -> Result<(), PortfolioError> {
    let sum: f64 = targets.iter().map(|t| t.quantity()).sum();
    let expected = match targets.first().map(|t| t.semantics.kind) {
        Some(crate::semantics::SemanticsKind::Weight) => 1.0,
        _ => budget.total,
    };
    if (sum - expected).abs() > 1e-8 {
        return Err(PortfolioError::ConservationViolated {
            detail: format!("sum {sum} != expected {expected}"),
        });
    }
    Ok(())
}

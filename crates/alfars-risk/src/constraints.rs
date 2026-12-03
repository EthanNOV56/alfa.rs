//! Constraints and budgets (risk-surface §1.2; algo constraints A-01).

use alfars_core::contracts::strat_risk_ids::NetPositionView;
use alfars_core::temporal::Timestamp;

use super::RiskDecision;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ConstraintDeclId(pub u64);
impl ConstraintDeclId {
    pub fn new(v: u64) -> Self {
        Self(v)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintKind {
    MaxPosition,
    MinPosition,
    MaxLeverage,
    MaxTurnover,
    CashFloor,
    MarginFloor,
    FactorExposure,
    Group,
}

/// Group constraint payload (cr-042 DEBT-041-3g).
#[derive(Debug, Clone, PartialEq)]
pub struct GroupDecl {
    pub members: Vec<alfars_core::ids::InstrumentId>,
    pub min_weight: Option<f64>,
    pub max_weight: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintDecl {
    pub id: ConstraintDeclId,
    pub name: String,
    pub kind: ConstraintKind,
    pub target: f64,
    pub tolerance: Option<f64>,
    pub version: String,
    pub source: String,
    pub group: Option<GroupDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioBudget {
    pub total: f64,
    pub allocations: Vec<(String, f64)>,
    pub leverage_limit: Option<f64>,
    pub turnover_limit: Option<f64>,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintStatus {
    Within,
    Warning,
    Violated,
    /// The declared constraint kind has no computable value with current
    /// inputs (cr-049; per-kind semantics tracked by DEBT-056). Any
    /// NotComputable result forces decision = Block (fail-closed).
    NotComputable,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintResult {
    pub constraint: ConstraintDeclId,
    pub value: f64,
    pub threshold: f64,
    pub status: ConstraintStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintEvaluation {
    pub at: Timestamp,
    pub results: Vec<ConstraintResult>,
    pub decision: RiskDecision,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintViolation {
    pub constraint: ConstraintDeclId,
    pub value: f64,
    pub limit: f64,
    pub at: Timestamp,
}

/// Evaluate declared constraints only; risk never hard-codes values (I-05).
pub fn evaluate(
    decls: &[ConstraintDecl],
    // Signature kept per frozen §3; budget is not consumed while per-kind
    // semantics are narrowed (cr-049 N-7; DEBT-056 kinds will consume it).
    _budget: &PortfolioBudget,
    view: &NetPositionView,
    at: Timestamp,
) -> ConstraintEvaluation {
    let total = view_total(view);
    let mut results = Vec::new();
    let mut violated = false;
    let mut not_computable: Vec<String> = Vec::new();
    for d in decls {
        let value = match d.kind {
            // Σ|q| as an explicit leverage proxy (no nav input channel;
            // independent of budget options, cr-049 F-8).
            ConstraintKind::MaxLeverage => total,
            // Per-instrument max absolute net quantity (cr-049 F-7: empty
            // view = 0.0, no positions = no violation).
            ConstraintKind::MaxPosition => view
                .net_positions()
                .iter()
                .map(|(_, q)| q.abs())
                .fold(0.0f64, f64::max),
            // DEBT-056: per-kind semantics not defined yet — explicit
            // NotComputable, never a guessed value.
            ConstraintKind::MinPosition
            | ConstraintKind::MaxTurnover
            | ConstraintKind::CashFloor
            | ConstraintKind::MarginFloor
            | ConstraintKind::FactorExposure
            | ConstraintKind::Group => f64::NAN,
        };
        let threshold = d.target;
        let status = if value.is_nan() {
            not_computable.push(d.name.clone());
            ConstraintStatus::NotComputable
        } else {
            if value > threshold + d.tolerance.unwrap_or(0.0) {
                violated = true;
                ConstraintStatus::Violated
            } else if value > threshold {
                ConstraintStatus::Warning
            } else {
                ConstraintStatus::Within
            }
        };
        results.push(ConstraintResult {
            constraint: d.id,
            value,
            threshold,
            status,
        });
    }
    let decision = if !not_computable.is_empty() {
        // Fail-closed: an undeclared-computable constraint must never pass
        // silently (cr-049 F-6).
        RiskDecision::Block {
            reason: format!("constraint not computable: {}", not_computable.join(", ")),
        }
    } else if violated {
        RiskDecision::Block {
            reason: "constraint violated".into(),
        }
    } else {
        RiskDecision::Pass
    };
    ConstraintEvaluation {
        at,
        results,
        decision,
    }
}

pub fn view_total(view: &NetPositionView) -> f64 {
    // Sum of absolute notional proxies from the view (initial-layer).
    view_quantities(view).iter().map(|q| q.abs()).sum()
}

pub fn view_quantities(view: &NetPositionView) -> Vec<f64> {
    view.net_positions().iter().map(|(_, q)| *q).collect()
}

//! Dead zone (L3-P4, cr-l3-009 A-10).

use crate::error::PortfolioError;
use crate::target::TargetPosition;
use alfars_contracts::market::prices::PriceView;
use alfars_core::ids::InstrumentId;

#[derive(Debug, Clone, PartialEq)]
pub struct DeadZoneRule {
    pub absolute: Option<f64>,
    pub relative: Option<f64>,
}

impl DeadZoneRule {
    pub fn new(absolute: Option<f64>, relative: Option<f64>) -> Self {
        Self { absolute, relative }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UnadjustedDecl {
    pub instrument: InstrumentId,
    pub target: f64,
    pub current: f64,
    pub deviation: f64,
}

pub fn filter_deadzone(
    targets: &[TargetPosition],
    current: &[(InstrumentId, f64)],
    rule: &DeadZoneRule,
    prices: &PriceView,
) -> Result<(Vec<TargetPosition>, Vec<UnadjustedDecl>), PortfolioError> {
    // cr-042 I-12: price supply is explicit and validated (missing/zero ->
    // explicit error, no silent filtering).
    for t in targets {
        let idx = prices.instruments.iter().position(|i| i == t.instrument());
        match idx {
            Some(i) if prices.prices.get(i).map(|p| *p > 0.0).unwrap_or(false) => {}
            _ => {
                return Err(PortfolioError::PriceUnavailable {
                    reason: format!("no valid price for instrument {}", t.instrument().as_u64()),
                });
            }
        }
    }
    let current_of = |id: &InstrumentId| -> f64 {
        current
            .iter()
            .find(|(i, _)| i == id)
            .map(|(_, v)| *v)
            .unwrap_or(0.0)
    };
    let mut kept = Vec::new();
    let mut decls = Vec::new();
    for t in targets {
        let cur = current_of(t.instrument());
        let dev = (t.quantity() - cur).abs();
        let abs_hit = rule.absolute.map(|a| dev < a).unwrap_or(false);
        let rel_hit = rule
            .relative
            .map(|r| r > 0.0 && cur.abs() > 0.0 && dev / cur.abs() < r)
            .unwrap_or(false);
        if abs_hit || rel_hit {
            decls.push(UnadjustedDecl {
                instrument: *t.instrument(),
                target: t.quantity(),
                current: cur,
                deviation: t.quantity() - cur,
            });
        } else {
            kept.push(t.clone());
        }
    }
    Ok((kept, decls))
}

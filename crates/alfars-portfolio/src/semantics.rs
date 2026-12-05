//! Position semantics (L3-P4, cr-l3-009 A-04; DEBT-051).

use crate::align::AlignedBook;
use crate::error::PortfolioError;
use alfars_contracts::market::prices::PriceView;
use alfars_core::ids::InstrumentId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticsKind {
    Weight,
    Amount,
    Shares,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriceTiming {
    PrevClose,
    Latest,
    FillPrice,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PositionSemantics {
    pub kind: SemanticsKind,
    pub price_timing: PriceTiming,
}

impl PositionSemantics {
    pub fn new(kind: SemanticsKind, price_timing: PriceTiming) -> Self {
        Self { kind, price_timing }
    }
}

pub fn normalize_positions(
    aligned: &[AlignedBook],
    semantics: &PositionSemantics,
    prices: &PriceView,
) -> Result<Vec<AlignedBook>, PortfolioError> {
    let price_of = |id: &InstrumentId| -> Result<f64, PortfolioError> {
        let idx = prices
            .instruments
            .iter()
            .position(|i| i == id)
            .ok_or_else(|| PortfolioError::PriceUnavailable {
                reason: format!("instrument {} missing from price view", id.0),
            })?;
        if prices.dates.is_empty()
            || prices.prices.len() != prices.dates.len() * prices.instruments.len()
        {
            return Err(PortfolioError::PriceUnavailable {
                reason: "price view shape invalid".into(),
            });
        }
        let v = prices.prices[idx];
        if v <= 0.0 || !v.is_finite() {
            return Err(PortfolioError::PriceUnavailable {
                reason: format!("non-positive price for instrument {}", id.0),
            });
        }
        Ok(v)
    };
    let mut out = aligned.to_vec();
    for book in out.iter_mut() {
        for (id, q) in book.positions.iter_mut() {
            match semantics.kind {
                SemanticsKind::Weight => {}
                SemanticsKind::Amount => {
                    let p = price_of(id)?;
                    *q /= p;
                }
                SemanticsKind::Shares => {
                    let _ = price_of(id)?;
                }
            }
        }
    }
    Ok(out)
}

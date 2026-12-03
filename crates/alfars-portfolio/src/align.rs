//! Book alignment (L3-P4, cr-l3-009 A-02/A-03).

use crate::error::PortfolioError;
use alfars_book::Book;
use alfars_book::BookSource;
use alfars_core::ids::InstrumentId;
use alfars_core::temporal::{CalendarSemantics, Frequency, Timestamp, TradingDate};

#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentBasis {
    pub symbols: Vec<InstrumentId>,
    pub at: Timestamp,
    pub frequency: Frequency,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AlignedBook {
    pub book: Book,
    pub basis: AlignmentBasis,
    pub positions: Vec<(InstrumentId, f64)>,
    pub source: BookSource,
}

pub fn align_basis(
    books: &[Book],
    _calendar: &CalendarSemantics,
    at: &Timestamp,
) -> Result<AlignmentBasis, PortfolioError> {
    if books.is_empty() {
        return Err(PortfolioError::AlignmentInvalid {
            book: "all".into(),
            reason: "no books".into(),
        });
    }
    let mut symbols = Vec::new();
    for b in books {
        for a in b.assets() {
            if !symbols.contains(a) {
                symbols.push(*a);
            }
        }
    }
    Ok(AlignmentBasis {
        symbols,
        at: *at,
        frequency: Frequency::D1,
    })
}

pub fn align_books(
    books: &[Book],
    weights: &[Vec<Vec<f64>>],
    basis: &AlignmentBasis,
    _calendar: &CalendarSemantics,
) -> Result<Vec<AlignedBook>, PortfolioError> {
    if books.len() != weights.len() {
        return Err(PortfolioError::AlignmentInvalid {
            book: "all".into(),
            reason: "books/weights count mismatch".into(),
        });
    }
    let mut out = Vec::with_capacity(books.len());
    for (b, w) in books.iter().zip(weights.iter()) {
        let mut positions: Vec<(InstrumentId, f64)> =
            basis.symbols.iter().map(|s| (*s, 0.0)).collect();
        // Last row = final weights for the alignment point (batch path).
        let last = w.last().ok_or_else(|| PortfolioError::AlignmentInvalid {
            book: format!("{:?}", b.fingerprint()),
            reason: "book has no weights".into(),
        })?;
        if last.len() != b.assets().len() {
            return Err(PortfolioError::AlignmentInvalid {
                book: format!("{:?}", b.fingerprint()),
                reason: "weights/assets shape mismatch".into(),
            });
        }
        for (idx, asset) in b.assets().iter().enumerate() {
            if let Some(pos) = positions.iter().position(|(s, _)| s == asset) {
                positions[pos].1 = last[idx];
            } else {
                return Err(PortfolioError::AlignmentInvalid {
                    book: format!("{:?}", b.fingerprint()),
                    reason: "book asset outside basis".into(),
                });
            }
        }
        out.push(AlignedBook {
            book: b.clone(),
            basis: basis.clone(),
            positions,
            source: b.source(),
        });
    }
    Ok(out)
}

pub fn _trading(_t: TradingDate) {}

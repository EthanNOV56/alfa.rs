//! Price matrix contract DTO (`PriceView`) shared across L1 data and L2 portfolio.

use alfars_core::ids::{DataVersion, InstrumentId};
use alfars_core::time::TradingDate;

/// Dates × instruments price matrix (row-major: dates × instruments).
#[derive(Debug, Clone, PartialEq)]
pub struct PriceView {
    pub instruments: Vec<InstrumentId>,
    pub dates: Vec<TradingDate>,
    pub prices: Vec<f64>,
    pub data_version: DataVersion,
}

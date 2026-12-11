//! Market-agnostic multi-sleeve temporal alignment, weighted blending, and
//! numerical-zero long-only simplex weight projection.

use std::collections::BTreeSet;

use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, MarketTz, Timestamp};

use crate::error::PortfolioError;

/// Fixed numerical-zero bridge tolerance (`1e-12`) for long-only simplex weight validation.
pub const LONG_ONLY_ZERO_TOL: f64 = 1e-12;

/// Sleeve capital allocation policy for multi-sleeve blending.
#[derive(Debug, Clone, PartialEq)]
pub enum SleeveAllocation {
    /// Equal weight across `S` sleeves: `1.0 / S` for the first `S - 1` sleeves,
    /// and exact fixed-order remainder `1.0 - sum(first S - 1)` for the last sleeve.
    Equal,
    /// Explicit strictly positive finite sleeve weights whose fixed-order sum is
    /// within [`LONG_ONLY_ZERO_TOL`] (`1e-12`) of `1.0`.
    Fixed(Vec<f64>),
}

/// Borrowed single-date, single-sleeve book slice for temporal multi-sleeve blending.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SleeveBookSlice<'a> {
    pub rebalance_at: Timestamp,
    /// Strictly ascending instrument IDs (`instruments[k] < instruments[k + 1]`).
    pub instruments: &'a [InstrumentId],
    /// Long-only weights aligned 1-to-1 with `instruments`.
    pub weights: &'a [f64],
}

/// Market-agnostic configuration for [`blend_sleeves`].
#[derive(Debug, Clone, PartialEq)]
pub struct SleeveBlendConfig {
    /// Sleeve weighting rule (`Equal` or `Fixed`).
    pub allocation: SleeveAllocation,
    /// Explicit market timezone used to map `rebalance_at` instants to civil dates
    /// when filtering against `window` (never hardcoded).
    pub market_tz: MarketTz,
    /// Optional inclusive civil-date filter `[start, end]` evaluated in `market_tz`.
    /// When `None`, every union rebalance instant across all sleeves is emitted.
    pub window: Option<DateRange>,
    /// Optional upper cap on emitted rebalance dates (`ResourceLimit` if exceeded).
    pub max_rebalance_dates: Option<usize>,
    /// Optional upper cap on union instrument count (`ResourceLimit` if exceeded).
    pub max_assets: Option<usize>,
    /// Optional upper cap on `dates.len() * instruments.len()` (`ResourceLimit` if exceeded).
    pub max_target_cells: Option<usize>,
}

/// Blended multi-sleeve target weight matrix on the sorted union instrument axis.
#[derive(Debug, Clone, PartialEq)]
pub struct BlendedPortfolioTarget {
    /// Strictly ascending emitted rebalance instants.
    pub dates: Vec<Timestamp>,
    /// Strictly ascending union instrument axis across all input sleeves.
    pub instruments: Vec<InstrumentId>,
    /// Row-major `(dates.len(), instruments.len())` blended long-only weight matrix.
    pub weights: Vec<f64>,
    /// Resolved per-sleeve allocation weights (length `n_sleeves`).
    pub allocation_weights: Vec<f64>,
    /// Row-major `(dates.len(), n_sleeves)` index of the active book slice in each
    /// sleeve at each emitted instant (carry-forward step hold).
    pub active_book_indices: Vec<usize>,
}

fn fixed_order_sum(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |sum, &value| sum + value)
}

fn invalid(detail: impl Into<String>) -> PortfolioError {
    PortfolioError::InvalidInput {
        detail: detail.into(),
    }
}

fn resolve_allocation(
    allocation: &SleeveAllocation,
    n_sleeves: usize,
) -> Result<Vec<f64>, PortfolioError> {
    if n_sleeves == 0 {
        return Err(invalid("sleeve blending requires at least one sleeve"));
    }
    let weights = match allocation {
        SleeveAllocation::Equal => {
            let common = 1.0 / (n_sleeves as f64);
            let mut values = Vec::new();
            values
                .try_reserve_exact(n_sleeves)
                .map_err(|_| PortfolioError::ResourceLimit {
                    detail: "unable to reserve sleeve allocation weights".into(),
                })?;
            values.resize(n_sleeves.saturating_sub(1), common);
            values.push(1.0 - fixed_order_sum(&values));
            values
        }
        SleeveAllocation::Fixed(raw) => {
            if raw.len() != n_sleeves {
                return Err(invalid(format!(
                    "fixed sleeve allocation has {} weights for {n_sleeves} sleeves",
                    raw.len()
                )));
            }
            if raw.iter().any(|&w| !w.is_finite() || w <= 0.0) {
                return Err(invalid(
                    "fixed sleeve allocation weights must be finite and strictly positive",
                ));
            }
            let mut values = Vec::new();
            values
                .try_reserve_exact(n_sleeves)
                .map_err(|_| PortfolioError::ResourceLimit {
                    detail: "unable to reserve fixed sleeve allocation weights".into(),
                })?;
            values.extend_from_slice(raw);
            values
        }
    };
    let sum = fixed_order_sum(&weights);
    if !sum.is_finite() || (sum - 1.0).abs() > LONG_ONLY_ZERO_TOL {
        return Err(invalid(format!(
            "sleeve allocation fixed-order sum must be within {LONG_ONLY_ZERO_TOL:.0e} of 1.0: sum={sum:.17e}"
        )));
    }
    Ok(weights)
}

/// Validate and project a long-only weight slice through the fixed `1e-12` numerical-zero bridge.
///
/// Rejects non-finite weights, entries below `-1e-12`, aggregate clamped negative mass above
/// `1e-12`, and fixed-order sums departing from `1.0` by more than `1e-12` (never silently
/// renormalizes).
pub fn project_long_only_weights(original: &[f64]) -> Result<Vec<f64>, PortfolioError> {
    let mut effective = Vec::new();
    effective
        .try_reserve_exact(original.len())
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "effective long-only weight allocation failed".into(),
        })?;
    let mut projected_negative_mass = 0.0_f64;
    for &weight in original {
        if !weight.is_finite() || weight < -LONG_ONLY_ZERO_TOL {
            return Err(invalid(format!(
                "long-only weight lies outside the fixed numerical-zero bridge: weight={weight:.17e}"
            )));
        }
        if weight <= 0.0 {
            if weight < 0.0 {
                projected_negative_mass += -weight;
                if !projected_negative_mass.is_finite()
                    || projected_negative_mass > LONG_ONLY_ZERO_TOL
                {
                    return Err(invalid(format!(
                        "aggregate projected negative mass exceeds the fixed numerical-zero bridge: mass={projected_negative_mass:.17e}"
                    )));
                }
            }
            effective.push(0.0_f64);
        } else {
            effective.push(weight);
        }
    }
    let effective_sum = fixed_order_sum(&effective);
    if !effective_sum.is_finite() || (effective_sum - 1.0).abs() > LONG_ONLY_ZERO_TOL {
        return Err(invalid(format!(
            "effective long-only weights are not fully invested: sum={effective_sum:.17e}"
        )));
    }
    Ok(effective)
}

/// Align multiple chronological sleeves onto the sorted union instrument axis and blend their
/// carry-forward active books using `config`.
pub fn blend_sleeves(
    sleeves: &[&[SleeveBookSlice<'_>]],
    config: &SleeveBlendConfig,
) -> Result<BlendedPortfolioTarget, PortfolioError> {
    if sleeves.is_empty() {
        return Err(invalid("sleeve blending requires at least one sleeve"));
    }
    let _offset = config
        .market_tz
        .offset_seconds()
        .map_err(|error| invalid(format!("invalid market timezone: {error}")))?;
    let allocation_weights = resolve_allocation(&config.allocation, sleeves.len())?;

    let mut projected_sleeves: Vec<Vec<Vec<f64>>> = Vec::new();
    projected_sleeves
        .try_reserve_exact(sleeves.len())
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve projected sleeve storage".into(),
        })?;

    let mut output_dates = BTreeSet::new();
    let mut union_instruments = BTreeSet::new();
    let mut common_first: Option<Timestamp> = None;

    for (sleeve_idx, books) in sleeves.iter().enumerate() {
        if books.is_empty() {
            return Err(PortfolioError::ScheduleMismatch {
                detail: format!("sleeve {sleeve_idx} has no rebalance books"),
            });
        }
        if !books
            .windows(2)
            .all(|pair| pair[0].rebalance_at < pair[1].rebalance_at)
        {
            return Err(PortfolioError::ScheduleMismatch {
                detail: format!(
                    "rebalance instants are not strictly increasing for sleeve {sleeve_idx}"
                ),
            });
        }
        let first = books[0].rebalance_at;
        if common_first
            .replace(first)
            .is_some_and(|expected| expected != first)
        {
            return Err(PortfolioError::ScheduleMismatch {
                detail: "all sleeves must share the same first rebalance instant".into(),
            });
        }

        let mut projected_books = Vec::new();
        projected_books
            .try_reserve_exact(books.len())
            .map_err(|_| PortfolioError::ResourceLimit {
                detail: "unable to reserve projected book slices".into(),
            })?;

        for book in *books {
            if book.instruments.is_empty() || book.instruments.len() != book.weights.len() {
                return Err(invalid(
                    "sleeve book instrument and weight axes must be non-empty and equal length",
                ));
            }
            for pair in book.instruments.windows(2) {
                if pair[0] == pair[1] {
                    return Err(PortfolioError::DuplicateInstrument {
                        instrument: pair[1],
                    });
                }
                if pair[0] > pair[1] {
                    return Err(invalid(
                        "sleeve book instruments must be strictly ascending",
                    ));
                }
            }
            let effective = project_long_only_weights(book.weights)?;
            projected_books.push(effective);

            if let Some(range) = config.window {
                let civil_date = book
                    .rebalance_at
                    .date_in(config.market_tz)
                    .map_err(|error| invalid(error.to_string()))?;
                if civil_date >= range.start() && civil_date <= range.end() {
                    output_dates.insert(book.rebalance_at);
                }
            } else {
                output_dates.insert(book.rebalance_at);
            }
            union_instruments.extend(book.instruments.iter().copied());
        }
        projected_sleeves.push(projected_books);
    }

    let dates: Vec<Timestamp> = output_dates.into_iter().collect();
    let instruments: Vec<InstrumentId> = union_instruments.into_iter().collect();

    if dates.is_empty() {
        return Err(invalid(
            "blended portfolio target contains no rebalance dates",
        ));
    }
    if instruments.is_empty() {
        return Err(invalid("blended portfolio target instrument axis is empty"));
    }
    if let Some(cap) = config.max_rebalance_dates
        && dates.len() > cap
    {
        return Err(PortfolioError::ResourceLimit {
            detail: format!(
                "blended portfolio target date count {} exceeds configured cap {cap}",
                dates.len()
            ),
        });
    }
    if let Some(cap) = config.max_assets
        && instruments.len() > cap
    {
        return Err(PortfolioError::ResourceLimit {
            detail: format!(
                "blended portfolio target asset count {} exceeds configured cap {cap}",
                instruments.len()
            ),
        });
    }
    let cell_count = dates.len().checked_mul(instruments.len()).ok_or_else(|| {
        PortfolioError::ResourceLimit {
            detail: "blended portfolio target cell count overflows usize".into(),
        }
    })?;
    if let Some(cap) = config.max_target_cells
        && cell_count > cap
    {
        return Err(PortfolioError::ResourceLimit {
            detail: format!(
                "blended portfolio target cell count {cell_count} exceeds configured cap {cap}"
            ),
        });
    }

    let n_sleeves = sleeves.len();
    let active_len =
        dates
            .len()
            .checked_mul(n_sleeves)
            .ok_or_else(|| PortfolioError::ResourceLimit {
                detail: "blended active book index table overflows usize".into(),
            })?;

    let mut weights = Vec::new();
    weights
        .try_reserve_exact(cell_count)
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve blended portfolio target weights".into(),
        })?;
    weights.resize(cell_count, 0.0_f64);

    let mut active_book_indices = Vec::new();
    active_book_indices
        .try_reserve_exact(active_len)
        .map_err(|_| PortfolioError::ResourceLimit {
            detail: "unable to reserve blended active book indices".into(),
        })?;

    let mut cursors = vec![0usize; n_sleeves];
    let n_inst = instruments.len();
    for (date_ordinal, &at) in dates.iter().enumerate() {
        let row = &mut weights[date_ordinal * n_inst..(date_ordinal + 1) * n_inst];
        for (sleeve_idx, (books, proj_books)) in sleeves.iter().zip(&projected_sleeves).enumerate()
        {
            while cursors[sleeve_idx] + 1 < books.len()
                && books[cursors[sleeve_idx] + 1].rebalance_at <= at
            {
                cursors[sleeve_idx] += 1;
            }
            let active_idx = cursors[sleeve_idx];
            let active = &books[active_idx];
            if active.rebalance_at > at {
                return Err(PortfolioError::ScheduleMismatch {
                    detail: "target date has no active book in every sleeve".into(),
                });
            }
            active_book_indices.push(active_idx);
            let sleeve_weight = allocation_weights[sleeve_idx];
            for (&instrument, &source_weight) in
                active.instruments.iter().zip(&proj_books[active_idx])
            {
                let target_index = instruments.binary_search(&instrument).map_err(|_| {
                    PortfolioError::Internal {
                        reason: "union axis missing source instrument".into(),
                    }
                })?;
                row[target_index] += sleeve_weight * source_weight;
            }
        }
        let row_sum = fixed_order_sum(row);
        if row.iter().any(|&w| !w.is_finite() || w < 0.0)
            || !row_sum.is_finite()
            || (row_sum - 1.0).abs() > LONG_ONLY_ZERO_TOL
        {
            return Err(invalid(
                "constructed blended portfolio target row is not long-only and fully invested",
            ));
        }
    }

    Ok(BlendedPortfolioTarget {
        dates,
        instruments,
        weights,
        allocation_weights,
        active_book_indices,
    })
}

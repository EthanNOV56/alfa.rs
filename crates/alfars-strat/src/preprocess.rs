//! Zero-copy borrowed factor panel views and cross-sectional feature preprocessing kernels.

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_expr::kernels::cs::{CsStandardizeMode, sorted_quantile, standardize_row_in_place};
use serde::{Deserialize, Serialize};

use crate::error::StratError;

fn invalid(detail: impl Into<String>) -> StratError {
    StratError::InvalidRequest {
        detail: detail.into(),
    }
}

/// Zero-copy borrowed view over an aligned `(n_dates x n_instruments)` row-major factor panel.
#[derive(Debug, Clone, Copy)]
pub struct FactorPanelView<'a> {
    pub dates: &'a [TradingDate],
    pub instruments: &'a [InstrumentId],
    pub values: &'a [Option<f64>],
    pub missing: &'a [Option<MissingReason>],
}

impl FactorPanelView<'_> {
    pub fn validate(&self) -> Result<usize, StratError> {
        let cells = self
            .dates
            .len()
            .checked_mul(self.instruments.len())
            .ok_or_else(|| invalid("factor panel dimensions overflow"))?;
        if self.values.len() != cells || self.missing.len() != cells {
            return Err(invalid(format!(
                "factor panel shape mismatch: dates={} instruments={} values={} missing={}",
                self.dates.len(),
                self.instruments.len(),
                self.values.len(),
                self.missing.len(),
            )));
        }
        Ok(cells)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureTransformKind {
    None,
    CsRank,
    CsZScore,
    CsRankGauss,
}

impl FeatureTransformKind {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "none" => Ok(Self::None),
            "cs_rank" => Ok(Self::CsRank),
            "cs_zscore" => Ok(Self::CsZScore),
            "cs_rank_gauss" => Ok(Self::CsRankGauss),
            other => Err(invalid(format!(
                "unknown feature_transform {other:?}; expected 'none', 'cs_rank', 'cs_zscore', or 'cs_rank_gauss'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CsRank => "cs_rank",
            Self::CsZScore => "cs_zscore",
            Self::CsRankGauss => "cs_rank_gauss",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImputePolicy {
    Zero,
    Median,
    Drop,
}

impl ImputePolicy {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "zero" => Ok(Self::Zero),
            "median" => Ok(Self::Median),
            "drop" => Ok(Self::Drop),
            other => Err(invalid(format!(
                "unknown impute policy {other:?}; expected 'zero', 'median', or 'drop'"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Zero => "zero",
            Self::Median => "median",
            Self::Drop => "drop",
        }
    }
}

/// Apply cross-sectional feature transform to a single `(assets,)` slice in place.
///
/// - `CsRank`: centered average percentile rank in `[-0.5, +0.5]` (median = `0.0`).
/// - `CsZScore`: `(x - mean) / std` with `ddof = 1` (constant cross-section -> `0.0`).
/// - `CsRankGauss`: Van der Waerden / Blom `ndtri((avg_rank - 0.5) / N)`.
pub fn transform_cs_row_in_place(row: &mut [f64], transform: FeatureTransformKind) {
    let mode = match transform {
        FeatureTransformKind::None => return,
        FeatureTransformKind::CsRank => CsStandardizeMode::Rank {
            lo: -0.5,
            hi: 0.5,
            singleton_zero: true,
        },
        FeatureTransformKind::CsZScore => CsStandardizeMode::ZScore {
            relative_floor: Some(1e-12),
            singleton_zero: true,
        },
        FeatureTransformKind::CsRankGauss => CsStandardizeMode::RankGauss {
            singleton_zero: true,
        },
    };
    standardize_row_in_place(row, mode, None);
}

/// Apply optional universe mask, cross-sectional feature transform, and
/// missing-value imputation to a single `(assets,)` cross-section.
///
/// Exact ordering matches `research_linear` (`prepare_feature_matrix`) bit-for-bit:
/// 1. Masking & non-finite sanitization: inactive (`mask[i] == false`) or non-finite
///    (`NaN`, `+-inf`) entries become `f64::NAN` and are excluded from the transform.
/// 2. Cross-sectional transform via [`transform_cs_row_in_place`] (`ddof = 1` for
///    `CsZScore`; `ndtri((avg_rank - 0.5) / N)` for `CsRankGauss`).
/// 3. Imputation of remaining non-finite *active* entries:
///    - [`ImputePolicy::Zero`]: active non-finite entries -> `0.0`.
///    - [`ImputePolicy::Median`]: active non-finite entries -> cross-sectional median
///      of finite transformed values (or `0.0` if none are finite).
///    - [`ImputePolicy::Drop`]: active non-finite entries remain `f64::NAN`.
///
/// Masked-out (`mask[i] == false`) entries always remain `f64::NAN`.
pub fn transform_and_impute_cs_row(
    vals: &[f64],
    mask: Option<&[bool]>,
    transform: FeatureTransformKind,
    impute: ImputePolicy,
) -> Vec<f64> {
    let mut out: Vec<f64> = vals
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let active = mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
            if active && v.is_finite() { v } else { f64::NAN }
        })
        .collect();

    transform_cs_row_in_place(&mut out, transform);

    match impute {
        ImputePolicy::Zero => {
            for (i, v) in out.iter_mut().enumerate() {
                let active = mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                if active && !v.is_finite() {
                    *v = 0.0;
                }
            }
        }
        ImputePolicy::Median => {
            let mut finite: Vec<f64> = out.iter().copied().filter(|v| v.is_finite()).collect();
            let fill = if finite.is_empty() {
                0.0
            } else {
                finite.sort_by(f64::total_cmp);
                sorted_quantile(&finite, 0.5)
            };
            for (i, v) in out.iter_mut().enumerate() {
                let active = mask.is_none_or(|m| m.get(i).copied().unwrap_or(false));
                if active && !v.is_finite() {
                    *v = fill;
                }
            }
        }
        ImputePolicy::Drop => {}
    }

    out
}

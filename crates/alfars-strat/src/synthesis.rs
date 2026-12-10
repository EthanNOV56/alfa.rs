//! Signal synthesis math kernels (stateless preview & CR-082 owner builtin synthesis).

use std::io::Write;

use crate::error::StratError;
use crate::method::BuiltinMethod;
use crate::weight::WeightVersion;
use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::TradingDate;
use alfars_expr::kernels::cs::{CsStandardizeMode, standardize_row_in_place};

fn ordered_mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0.0;
    for value in values {
        sum += value;
        count += 1.0;
    }
    if count > 0.0 { sum / count } else { f64::NAN }
}

fn zscore_rows(values: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = values.to_vec();
    if rows == 0 || cols == 0 {
        return out;
    }
    let mode = CsStandardizeMode::ZScore {
        relative_floor: None,
        singleton_zero: false,
    };
    for row in out.chunks_exact_mut(cols).take(rows) {
        standardize_row_in_place(row, mode, None);
    }
    out
}

fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return f64::NAN;
    }
    let mx = x.iter().sum::<f64>() / n as f64;
    let my = y.iter().sum::<f64>() / n as f64;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx <= 0.0 || vy <= 0.0 {
        f64::NAN
    } else {
        cov / (vx * vy).sqrt()
    }
}

fn daily_ic(factor_row: &[f64], return_row: &[f64]) -> f64 {
    let mut fx = Vec::new();
    let mut ry = Vec::new();
    for a in 0..factor_row.len().min(return_row.len()) {
        let f = factor_row[a];
        let r = return_row[a];
        if f.is_finite() && r.is_finite() {
            fx.push(f);
            ry.push(r);
        }
    }
    pearson(&fx, &ry)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreviewMethod {
    EqualWeight,
    RankAverage,
    ZScoreAverage,
    RankGaussAverage,
}

impl PreviewMethod {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "equal_weight" => Ok(Self::EqualWeight),
            "rank_average" => Ok(Self::RankAverage),
            "zscore_average" => Ok(Self::ZScoreAverage),
            "rank_gauss_average" => Ok(Self::RankGaussAverage),
            _ => Err(StratError::InvalidRequest {
                detail: "preview method must be equal_weight, rank_average, zscore_average, or rank_gauss_average".into(),
            }),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EqualWeight => "equal_weight",
            Self::RankAverage => "rank_average",
            Self::ZScoreAverage => "zscore_average",
            Self::RankGaussAverage => "rank_gauss_average",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingPolicy {
    Renormalize,
    Zero,
    Drop,
}

impl MissingPolicy {
    pub fn parse(name: &str) -> Result<Self, StratError> {
        match name {
            "renormalize" => Ok(Self::Renormalize),
            "zero" => Ok(Self::Zero),
            "drop" => Ok(Self::Drop),
            other => Err(StratError::InvalidRequest {
                detail: format!(
                    "unknown missing_policy {other:?}; expected 'renormalize', 'zero', or 'drop'"
                ),
            }),
        }
    }
}

/// Extended stateless preview supporting standardized cross-sectional methods
/// (`equal_weight`, `rank_average`, `zscore_average`, `rank_gauss_average`),
/// custom weights, PIT mask scoping, and missingness policies (AF-017).
pub fn preview_ext(
    method: PreviewMethod,
    panels: &[&alfars_data::PanelWire],
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    if weights.is_none()
        && mask.is_none()
        && missing_policy == MissingPolicy::Renormalize
        && let Some(builtin) = match method {
            PreviewMethod::EqualWeight => Some(BuiltinMethod::EqualWeight),
            PreviewMethod::RankAverage => Some(BuiltinMethod::RankAverage),
            PreviewMethod::ZScoreAverage | PreviewMethod::RankGaussAverage => None,
        }
    {
        return preview(&builtin, panels, max_bytes);
    }

    let first = panels[0];
    let n_dates = first.dates.len();
    let assets = first.instruments.len();
    let cells = first.values.len();
    let k = panels.len();
    let limit_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let required = cells
        .checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        .and_then(|n| {
            n.checked_add(
                k.checked_mul(assets)?
                    .checked_mul(std::mem::size_of::<f64>())?,
            )
        })
        .and_then(|n| n.checked_add(n_dates.checked_mul(std::mem::size_of::<TradingDate>())?))
        .and_then(|n| {
            n.checked_add(
                assets.checked_mul(std::mem::size_of::<alfars_core::ids::InstrumentId>())?,
            )
        })
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    if required > max_bytes {
        return Err(StratError::ResourceLimit {
            requested: u64::try_from(required).unwrap_or(u64::MAX),
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        });
    }
    let w_vec: Vec<f64> = match weights {
        Some(ws) => {
            if ws.len() != k {
                return Err(StratError::InvalidRequest {
                    detail: format!(
                        "preview weights length {} does not match factor count {k}",
                        ws.len()
                    ),
                });
            }
            if ws.iter().any(|w| !w.is_finite()) {
                return Err(StratError::InvalidRequest {
                    detail: "preview weights must all be finite".into(),
                });
            }
            let abs_sum: f64 = ws.iter().map(|w| w.abs()).sum();
            if abs_sum <= 0.0 {
                return Err(StratError::InvalidRequest {
                    detail: "preview weights must have positive L1 norm".into(),
                });
            }
            ws.to_vec()
        }
        None => vec![1.0 / (k as f64); k],
    };
    let total_abs_w: f64 = w_vec.iter().map(|w| w.abs()).sum();
    if let Some(m) = mask
        && m.len() != cells
    {
        return Err(StratError::InvalidRequest {
            detail: "preview mask length does not match factor panel cells".into(),
        });
    }

    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    let mut row = vec![f64::NAN; k * assets];

    let transform = match method {
        PreviewMethod::EqualWeight => crate::model::FeatureTransformKind::None,
        PreviewMethod::RankAverage => crate::model::FeatureTransformKind::CsRank,
        PreviewMethod::ZScoreAverage => crate::model::FeatureTransformKind::CsZScore,
        PreviewMethod::RankGaussAverage => crate::model::FeatureTransformKind::CsRankGauss,
    };

    for date in 0..n_dates {
        let base = date * assets;
        for (factor, panel) in panels.iter().enumerate() {
            let factor_row = &mut row[factor * assets..(factor + 1) * assets];
            for (asset, cell) in factor_row.iter_mut().enumerate().take(assets) {
                let idx = base + asset;
                let active = mask.is_none_or(|m| m[idx]);
                *cell = if active && panel.missing[idx].is_none() {
                    panel.values[idx]
                        .filter(|v| v.is_finite())
                        .unwrap_or(f64::NAN)
                } else {
                    f64::NAN
                };
            }
            crate::model::transform_cs_row_in_place(factor_row, transform);
        }
        for asset in 0..assets {
            let index = base + asset;
            let masked_out = mask.is_some_and(|m| !m[index]);
            let has = |reason: MissingReason| {
                panels
                    .iter()
                    .any(|panel| panel.missing[index] == Some(reason.clone()))
            };
            if masked_out {
                values.push(f64::NAN);
                missing.push(Some(MissingReason::NotInUniverse));
                continue;
            }
            if has(MissingReason::NotTradable) {
                values.push(f64::NAN);
                missing.push(Some(MissingReason::NotTradable));
                continue;
            }
            if has(MissingReason::NotInUniverse) {
                values.push(f64::NAN);
                missing.push(Some(MissingReason::NotInUniverse));
                continue;
            }
            let combined = match missing_policy {
                MissingPolicy::Renormalize => {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for factor in 0..k {
                        let v = row[factor * assets + asset];
                        if v.is_finite() {
                            num += w_vec[factor] * v;
                            den += w_vec[factor].abs();
                        }
                    }
                    if den > 0.0 { num / den } else { f64::NAN }
                }
                MissingPolicy::Zero => {
                    let mut any_finite = false;
                    let mut num = 0.0;
                    for factor in 0..k {
                        let v = row[factor * assets + asset];
                        if v.is_finite() {
                            any_finite = true;
                            num += w_vec[factor] * v;
                        }
                    }
                    if any_finite {
                        num / total_abs_w
                    } else {
                        f64::NAN
                    }
                }
                MissingPolicy::Drop => {
                    let mut all_finite = true;
                    let mut num = 0.0;
                    for factor in 0..k {
                        let v = row[factor * assets + asset];
                        if v.is_finite() {
                            num += w_vec[factor] * v;
                        } else {
                            all_finite = false;
                            break;
                        }
                    }
                    if all_finite {
                        num / total_abs_w
                    } else {
                        f64::NAN
                    }
                }
            };
            let reason = if combined.is_finite() {
                None
            } else if has(MissingReason::Zero) {
                Some(MissingReason::Zero)
            } else {
                Some(MissingReason::Missing)
            };
            values.push(if reason.is_none() { combined } else { f64::NAN });
            missing.push(reason);
        }
    }
    let dates = first.dates.clone();
    let instruments = first.instruments.clone();
    Ok(SignalValues::new(dates, instruments, values, missing)?)
}

/// CR-122 consumes validated, borrowed lagged planes one date at a time.
pub fn preview(
    method: &BuiltinMethod,
    panels: &[&alfars_data::PanelWire],
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    // The sole caller in Lab validates shape, value/mask pairs and lineage.
    let first = panels[0];
    let assets = first.instruments.len();
    let cells = first.values.len();
    let ranked = matches!(method, BuiltinMethod::RankAverage);
    let limit_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let required = cells
        .checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        .and_then(|n| {
            n.checked_add(
                panels
                    .len()
                    .checked_mul(assets)?
                    .checked_mul(std::mem::size_of::<f64>())?,
            )
        })
        .and_then(|n| {
            n.checked_add(if ranked {
                assets.checked_mul(std::mem::size_of::<(f64, usize)>())?
            } else {
                0
            })
        })
        .and_then(|n| {
            n.checked_add(
                first
                    .dates
                    .len()
                    .checked_mul(std::mem::size_of::<TradingDate>())?,
            )
        })
        .and_then(|n| {
            n.checked_add(
                assets.checked_mul(std::mem::size_of::<alfars_core::ids::InstrumentId>())?,
            )
        })
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    if required > max_bytes {
        return Err(StratError::ResourceLimit {
            requested: u64::try_from(required).unwrap_or(u64::MAX),
            limit: limit_u64,
            stage: crate::StratStage::SignalAssembly,
        });
    }
    let mut values = Vec::with_capacity(cells);
    let mut missing = Vec::with_capacity(cells);
    let mut row = vec![f64::NAN; panels.len() * assets];
    let rank_mode = CsStandardizeMode::Rank {
        lo: 0.0,
        hi: 1.0,
        singleton_zero: false,
    };
    for date in 0..first.dates.len() {
        for (factor, panel) in panels.iter().enumerate() {
            let factor_row = &mut row[factor * assets..(factor + 1) * assets];
            for (asset, target) in factor_row.iter_mut().enumerate() {
                *target = panel.values[date * assets + asset].unwrap_or(f64::NAN);
            }
            if ranked {
                standardize_row_in_place(factor_row, rank_mode, None);
            }
        }
        for asset in 0..assets {
            let index = date * assets + asset;
            let mut value = ordered_mean(
                (0..panels.len())
                    .map(|factor| row[factor * assets + asset])
                    .filter(|value| value.is_finite()),
            );
            if ranked {
                value -= 0.5;
            }
            let has = |reason: MissingReason| {
                panels
                    .iter()
                    .any(|panel| panel.missing[index] == Some(reason.clone()))
            };
            let reason = if has(MissingReason::NotTradable) {
                Some(MissingReason::NotTradable)
            } else if has(MissingReason::NotInUniverse) {
                Some(MissingReason::NotInUniverse)
            } else if value.is_finite() {
                None
            } else if value.is_infinite() {
                Some(MissingReason::Missing)
            } else if has(MissingReason::Zero) {
                Some(MissingReason::Zero)
            } else {
                Some(MissingReason::Missing)
            };
            values.push(if reason.is_none() { value } else { f64::NAN });
            missing.push(reason);
        }
    }
    let dates = first.dates.clone();
    let instruments = first.instruments.clone();
    Ok(SignalValues::new(dates, instruments, values, missing)?)
}

/// CR-082 owner route. This consumes the committed lagged value planes
/// directly and deliberately does not construct another FactorValue/lag.
pub fn synthesize_owner_builtin(
    method: &BuiltinMethod,
    panels: &[crate::OwnerFactorPanel],
    label: &crate::StratCommonLabel,
    fit_window: alfars_core::time::DateRange,
    inference_window: alfars_core::time::DateRange,
    governance: crate::StratOwnerSynthesisRecord,
) -> Result<(WeightVersion, SignalValues), StratError> {
    label.validate()?;
    if panels.len() < 2 {
        return Err(StratError::OwnerMismatch {
            detail: "owner synthesis requires at least two factor panels".into(),
        });
    }
    let dates = &panels[0].dates;
    let instruments = &panels[0].instruments;
    let n_rows = dates.len();
    let n_cols = instruments.len();
    let cells = n_rows
        .checked_mul(n_cols)
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: u64::MAX - 1,
            stage: crate::StratStage::BuiltinFit,
        })?;
    if label.dates != *dates || label.instruments != *instruments {
        return Err(StratError::OwnerMismatch {
            detail: "factor and common-label axes differ".into(),
        });
    }
    for panel in panels {
        if panel.dates != *dates
            || panel.instruments != *instruments
            || panel.values.len() != cells
            || panel.missing.len() != cells
            || panel
                .values
                .iter()
                .zip(&panel.missing)
                .any(|(value, reason)| matches!((value, reason), (Some(_), Some(_)) | (None, None)))
        {
            return Err(StratError::OwnerMismatch {
                detail: "factor value planes are not exactly aligned".into(),
            });
        }
    }
    let fit_rows = dates
        .iter()
        .enumerate()
        .filter_map(|(row, date)| {
            (*date >= TradingDate::from(fit_window.start())
                && *date <= TradingDate::from(fit_window.end()))
            .then_some(row)
        })
        .collect::<Vec<_>>();
    let inference_rows = dates
        .iter()
        .enumerate()
        .filter_map(|(row, date)| {
            (*date >= TradingDate::from(inference_window.start())
                && *date <= TradingDate::from(inference_window.end()))
            .then_some(row)
        })
        .collect::<Vec<_>>();
    if fit_rows.is_empty() || inference_rows.is_empty() || fit_rows.last() >= inference_rows.first()
    {
        return Err(StratError::InvalidRequest {
            detail: "fit and inference owner rows are empty or overlap".into(),
        });
    }
    let matrices: Vec<Vec<f64>> = panels
        .iter()
        .map(|panel| {
            panel
                .values
                .iter()
                .map(|value| value.unwrap_or(f64::NAN))
                .collect()
        })
        .collect();
    let z: Vec<Vec<f64>> = matrices
        .iter()
        .map(|mat| zscore_rows(mat, n_rows, n_cols))
        .collect();
    let label_matrix: Vec<f64> = label
        .values
        .iter()
        .map(|value| value.unwrap_or(f64::NAN))
        .collect();

    let raw_weights = match method {
        BuiltinMethod::EqualWeight => vec![1.0; panels.len()],
        BuiltinMethod::ICWeighted { lookback_days } => {
            let selected = if let Some(limit) = lookback_days {
                &fit_rows[fit_rows.len().saturating_sub(*limit)..]
            } else {
                fit_rows.as_slice()
            };
            panels
                .iter()
                .enumerate()
                .map(|(factor, _)| {
                    let values = selected
                        .iter()
                        .filter_map(|&row| {
                            let start = row * n_cols;
                            let end = start + n_cols;
                            let value =
                                daily_ic(&matrices[factor][start..end], &label_matrix[start..end]);
                            value.is_finite().then_some(value)
                        })
                        .collect::<Vec<_>>();
                    if values.is_empty() {
                        0.0
                    } else {
                        values.iter().sum::<f64>() / values.len() as f64
                    }
                })
                .collect()
        }
        BuiltinMethod::InverseVolatility {
            lookback_days,
            min_observations,
            volatility_floor,
        } => {
            if lookback_days < min_observations
                || *min_observations < 2
                || !volatility_floor.is_finite()
                || *volatility_floor <= 0.0
            {
                return Err(StratError::FitInput {
                    detail: "invalid inverse-volatility declaration".into(),
                });
            }
            let mut inverse = Vec::new();
            inverse
                .try_reserve_exact(panels.len())
                .map_err(|_| StratError::ResourceLimit {
                    requested: panels.len() as u64,
                    limit: panels.len().saturating_sub(1) as u64,
                    stage: crate::StratStage::BuiltinFit,
                })?;
            for factor_values in &z {
                let mut returns = Vec::new();
                returns
                    .try_reserve_exact((*lookback_days).min(fit_rows.len()))
                    .map_err(|_| StratError::ResourceLimit {
                        requested: *lookback_days as u64,
                        limit: lookback_days.saturating_sub(1) as u64,
                        stage: crate::StratStage::BuiltinFit,
                    })?;
                for &row in &fit_rows {
                    let base = row * n_cols;
                    let mut numerator = 0.0;
                    let mut denominator = 0.0;
                    let mut pairs = 0_usize;
                    for asset in 0..n_cols {
                        let x = factor_values[base + asset];
                        let y = label_matrix[base + asset];
                        if x.is_finite() && y.is_finite() {
                            numerator += x * y;
                            denominator += x.abs();
                            pairs += 1;
                        }
                    }
                    if pairs >= 2 && denominator > 0.0 {
                        returns.push(numerator / denominator);
                        if returns.len() > *lookback_days {
                            returns.remove(0);
                        }
                    }
                }
                if returns.len() < *min_observations {
                    return Err(StratError::FitInput {
                        detail: format!(
                            "inverse-volatility factor has {} measured dates, requires {}",
                            returns.len(),
                            min_observations
                        ),
                    });
                }
                let mean = returns.iter().sum::<f64>() / returns.len() as f64;
                let variance = returns
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / (returns.len() - 1) as f64;
                inverse.push(variance.sqrt().max(*volatility_floor).recip());
            }
            inverse
        }
        BuiltinMethod::RankAverage => {
            return Err(StratError::InvalidRequest {
                detail:
                    "CR-082 owner synthesis admits equal_weight, ic_weighted or inverse_volatility"
                        .into(),
            });
        }
    };
    let clipped = raw_weights
        .iter()
        .map(|weight| weight.max(0.0))
        .collect::<Vec<_>>();
    let sum = clipped.iter().sum::<f64>();
    let numeric_weights = if sum > 1e-12 {
        clipped
            .iter()
            .map(|weight| weight / sum)
            .collect::<Vec<_>>()
    } else {
        vec![1.0 / panels.len() as f64; panels.len()]
    };
    let weights = panels
        .iter()
        .zip(&numeric_weights)
        .map(|(panel, weight)| (panel.local_factor_id.clone(), *weight))
        .collect::<Vec<_>>();
    let payload_bytes = serde_json::to_vec(&(&governance, method, &weights)).map_err(|error| {
        StratError::Internal {
            detail: format!("owner weight identity failed: {error}"),
        }
    })?;
    let mut sink = Sha256Sink::new();
    sink.write_all(b"alfars.strat-owner-weight-version\0")
        .map_err(|error| StratError::Internal {
            detail: format!("owner weight identity failed: {error}"),
        })?;
    sink.write_all(&payload_bytes)
        .map_err(|error| StratError::Internal {
            detail: format!("owner weight identity failed: {error}"),
        })?;
    let (_, digest) = sink.finish();
    let version = WeightVersion::new_owner_synthesis(
        crate::SynthesisParamVersionId::new(Sha256Hex::<()>::from_bytes(digest).into_inner()),
        weights,
        governance,
    )?;
    let mut output_values = Vec::new();
    let mut output_missing = Vec::new();
    let output_cells =
        inference_rows
            .len()
            .checked_mul(n_cols)
            .ok_or(StratError::ResourceLimit {
                requested: u64::MAX,
                limit: u64::MAX - 1,
                stage: crate::StratStage::SignalAssembly,
            })?;
    output_values
        .try_reserve_exact(output_cells)
        .map_err(|_| StratError::ResourceLimit {
            requested: output_cells as u64,
            limit: output_cells.saturating_sub(1) as u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    output_missing
        .try_reserve_exact(output_cells)
        .map_err(|_| StratError::ResourceLimit {
            requested: output_cells as u64,
            limit: output_cells.saturating_sub(1) as u64,
            stage: crate::StratStage::SignalAssembly,
        })?;
    for &row in &inference_rows {
        let base = row * n_cols;
        for asset in 0..n_cols {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for factor in 0..panels.len() {
                let value = match method {
                    BuiltinMethod::EqualWeight => matrices[factor][base + asset],
                    _ => z[factor][base + asset],
                };
                if value.is_finite() {
                    numerator += value * numeric_weights[factor];
                    denominator += numeric_weights[factor];
                }
            }
            if denominator > 0.0 {
                output_values.push(numerator / denominator);
                output_missing.push(None);
            } else {
                // Owner records use an explicit missing plane. Keep the
                // numeric payload finite so the immutable JSON checkpoint is
                // exactly decodable; consumers must consult `missing`.
                output_values.push(0.0);
                output_missing.push(Some(MissingReason::Missing));
            }
        }
    }
    let output_dates = inference_rows.iter().map(|row| dates[*row]).collect();
    let signal = SignalValues::new(
        output_dates,
        instruments.clone(),
        output_values,
        output_missing,
    )?;
    Ok((version, signal))
}

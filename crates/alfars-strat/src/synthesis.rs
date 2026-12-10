//! Stateless cross-sectional signal preview blending over zero-copy `FactorPanelView` slices.

use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_expr::kernels::cs::{CsStandardizeMode, standardize_row_in_place};

use crate::error::{StratError, StratStage};
use crate::preprocess::{
    FactorPanelView, FeatureTransformKind, ImputePolicy, transform_and_impute_cs_row,
    transform_cs_row_in_place,
};

fn ordered_mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0.0;
    for value in values {
        sum += value;
        count += 1.0;
    }
    if count > 0.0 { sum / count } else { f64::NAN }
}

fn validate_panel_views<'a>(
    panels: &'a [FactorPanelView<'a>],
) -> Result<(&'a FactorPanelView<'a>, usize), StratError> {
    let first = panels.first().ok_or_else(|| StratError::InvalidRequest {
        detail: "preview requires at least one factor panel".into(),
    })?;
    let cells = first.validate()?;
    for panel in panels.iter().skip(1) {
        panel.validate()?;
        if panel.dates != first.dates || panel.instruments != first.instruments {
            return Err(StratError::InvalidRequest {
                detail: "preview factor panel axes differ".into(),
            });
        }
    }
    Ok((first, cells))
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

/// Unweighted stateless preview (`MissingPolicy::Renormalize`, no external participation mask).
///
/// Consumes validated, borrowed factor panels one date at a time.
pub fn preview(
    method: PreviewMethod,
    panels: &[FactorPanelView<'_>],
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    match method {
        PreviewMethod::EqualWeight | PreviewMethod::RankAverage => {
            preview_unweighted_fast(method, panels, max_bytes)
        }
        PreviewMethod::ZScoreAverage | PreviewMethod::RankGaussAverage => preview_ext_impl(
            method,
            panels,
            None,
            None,
            MissingPolicy::Renormalize,
            max_bytes,
        ),
    }
}

/// Extended stateless preview supporting standardized cross-sectional methods
/// (`equal_weight`, `rank_average`, `zscore_average`, `rank_gauss_average`),
/// custom weights, PIT mask scoping, and missingness policies (AF-017).
pub fn preview_ext(
    method: PreviewMethod,
    panels: &[FactorPanelView<'_>],
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    if weights.is_none()
        && mask.is_none()
        && missing_policy == MissingPolicy::Renormalize
        && matches!(
            method,
            PreviewMethod::EqualWeight | PreviewMethod::RankAverage
        )
    {
        return preview_unweighted_fast(method, panels, max_bytes);
    }
    preview_ext_impl(method, panels, weights, mask, missing_policy, max_bytes)
}

fn preview_ext_impl(
    method: PreviewMethod,
    panels: &[FactorPanelView<'_>],
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
    missing_policy: MissingPolicy,
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    let (first, cells) = validate_panel_views(panels)?;
    let n_dates = first.dates.len();
    let assets = first.instruments.len();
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
        .and_then(|n| n.checked_add(assets.checked_mul(std::mem::size_of::<InstrumentId>())?))
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: limit_u64,
            stage: StratStage::SignalAssembly,
        })?;
    if required > max_bytes {
        return Err(StratError::ResourceLimit {
            requested: u64::try_from(required).unwrap_or(u64::MAX),
            limit: limit_u64,
            stage: StratStage::SignalAssembly,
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
        PreviewMethod::EqualWeight => FeatureTransformKind::None,
        PreviewMethod::RankAverage => FeatureTransformKind::CsRank,
        PreviewMethod::ZScoreAverage => FeatureTransformKind::CsZScore,
        PreviewMethod::RankGaussAverage => FeatureTransformKind::CsRankGauss,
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
            transform_cs_row_in_place(factor_row, transform);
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
    let dates = first.dates.to_vec();
    let instruments = first.instruments.to_vec();
    Ok(SignalValues::new(dates, instruments, values, missing)?)
}

fn preview_unweighted_fast(
    method: PreviewMethod,
    panels: &[FactorPanelView<'_>],
    max_bytes: usize,
) -> Result<SignalValues, StratError> {
    let (first, cells) = validate_panel_views(panels)?;
    let assets = first.instruments.len();
    let ranked = matches!(method, PreviewMethod::RankAverage);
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
        .and_then(|n| n.checked_add(assets.checked_mul(std::mem::size_of::<InstrumentId>())?))
        .ok_or(StratError::ResourceLimit {
            requested: u64::MAX,
            limit: limit_u64,
            stage: StratStage::SignalAssembly,
        })?;
    if required > max_bytes {
        return Err(StratError::ResourceLimit {
            requested: u64::try_from(required).unwrap_or(u64::MAX),
            limit: limit_u64,
            stage: StratStage::SignalAssembly,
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
    let dates = first.dates.to_vec();
    let instruments = first.instruments.to_vec();
    Ok(SignalValues::new(dates, instruments, values, missing)?)
}

/// Blend multiple unlagged bar-`as_of` signal vectors according to a blend method (`AF-093`).
///
/// Uses the exact same cross-sectional transform kernel (`ddof = 1`, `CsRank`, `CsRankGauss`)
/// and renormalization missing-policy as [`preview_ext`] (`MissingPolicy::Renormalize`), plus
/// unnormalized `"weighted_sum"` / `"linear"`.
pub fn blend_live_rows(
    rows: &[Vec<f64>],
    method: &str,
    weights: Option<&[f64]>,
    mask: Option<&[bool]>,
) -> Result<Vec<f64>, StratError> {
    let Some(first_row) = rows.first() else {
        return Err(StratError::InvalidRequest {
            detail: "blend_live_rows requires at least one factor or model score".into(),
        });
    };
    let n = first_row.len();
    let k = rows.len();
    for (idx, row) in rows.iter().enumerate() {
        if row.len() != n {
            return Err(StratError::InvalidRequest {
                detail: format!(
                    "blend_live_rows row[{idx}] length {} != expected {n}",
                    row.len()
                ),
            });
        }
    }
    if let Some(m) = mask
        && m.len() != n
    {
        return Err(StratError::InvalidRequest {
            detail: format!("blend_live_rows mask length {} != expected {n}", m.len()),
        });
    }
    let w_eff: Vec<f64> = match weights {
        Some(w) if w.len() == k => {
            if w.iter().any(|v| !v.is_finite()) {
                return Err(StratError::InvalidRequest {
                    detail: "blend_live_rows weights must all be finite".into(),
                });
            }
            w.to_vec()
        }
        Some(w) => {
            return Err(StratError::InvalidRequest {
                detail: format!(
                    "blend_live_rows weights length {} != number of signals ({k})",
                    w.len()
                ),
            });
        }
        None => vec![1.0 / (k as f64); k],
    };

    let method_norm = method.trim().to_ascii_lowercase();
    let transform = match method_norm.as_str() {
        "rank_average" | "rank_avg" => Some(FeatureTransformKind::CsRank),
        "zscore_average" | "zscore_avg" | "zscore_weighted" => Some(FeatureTransformKind::CsZScore),
        "rank_gauss_average" | "rank_gauss_avg" => Some(FeatureTransformKind::CsRankGauss),
        "weighted_sum" | "linear" | "equal_weight" | "average" => None,
        _ => {
            return Err(StratError::InvalidRequest {
                detail: format!(
                    "unsupported blend method {method:?}; expected 'equal_weight', 'rank_average', 'zscore_average', 'rank_gauss_average', or 'weighted_sum'"
                ),
            });
        }
    };

    let norm_rows: Vec<Vec<f64>> = match transform {
        Some(t) => rows
            .iter()
            .map(|r| transform_and_impute_cs_row(r, mask, t, ImputePolicy::Drop))
            .collect(),
        None => rows
            .iter()
            .map(|r| {
                r.iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        if mask.is_none_or(|m| m.get(i).copied().unwrap_or(false)) && v.is_finite()
                        {
                            v
                        } else {
                            f64::NAN
                        }
                    })
                    .collect()
            })
            .collect(),
    };

    let unnormalized = matches!(method_norm.as_str(), "weighted_sum" | "linear");
    let mut out = vec![f64::NAN; n];
    for (i, out_slot) in out.iter_mut().enumerate().take(n) {
        if !mask.is_none_or(|m| m.get(i).copied().unwrap_or(false)) {
            continue;
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for (&w_j, r) in w_eff.iter().zip(&norm_rows) {
            let v = r.get(i).copied().unwrap_or(f64::NAN);
            if v.is_finite() {
                num += w_j * v;
                den += w_j.abs();
            }
        }
        if den > 1e-12 {
            *out_slot = if unnormalized { num } else { num / den };
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_live_rows_matches_preview_ext_and_weighted_sum() {
        let dates = vec![TradingDate::from_days(19_800)];
        let instruments: Vec<InstrumentId> = (1..=5).map(InstrumentId).collect();
        let r0 = vec![1.0, 2.0, f64::NAN, 4.0, 5.0];
        let r1 = vec![10.0_f64, 30.0, 20.0, 40.0, 50.0];
        let mask = vec![true, true, true, true, false];
        let weights = [0.7, 0.3];

        let p0_vals: Vec<Option<f64>> = r0.iter().map(|&v| v.is_finite().then_some(v)).collect();
        let p1_vals: Vec<Option<f64>> = r1.iter().map(|&v| v.is_finite().then_some(v)).collect();
        let miss = vec![None; 5];
        let panels = [
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &p0_vals,
                missing: &miss,
            },
            FactorPanelView {
                dates: &dates,
                instruments: &instruments,
                values: &p1_vals,
                missing: &miss,
            },
        ];

        for (method_str, pm) in [
            ("equal_weight", PreviewMethod::EqualWeight),
            ("rank_average", PreviewMethod::RankAverage),
            ("zscore_average", PreviewMethod::ZScoreAverage),
            ("rank_gauss_average", PreviewMethod::RankGaussAverage),
        ] {
            let batch = preview_ext(
                pm,
                &panels,
                Some(&weights),
                Some(&mask),
                MissingPolicy::Renormalize,
                1 << 20,
            )
            .unwrap();
            let live = blend_live_rows(
                &[r0.clone(), r1.clone()],
                method_str,
                Some(&weights),
                Some(&mask),
            )
            .unwrap();
            for i in 0..5 {
                assert_eq!(
                    live[i].to_bits(),
                    batch.values[i].to_bits(),
                    "method={method_str} asset={i}"
                );
            }
        }

        // Unnormalized weighted_sum does not divide by sum(|w|)
        let ws = blend_live_rows(
            &[vec![2.0, 4.0], vec![3.0, 5.0]],
            "weighted_sum",
            Some(&[2.0, 3.0]),
            None,
        )
        .unwrap();
        assert!((ws[0] - 13.0).abs() < 1e-12);
        assert!((ws[1] - 23.0).abs() < 1e-12);

        // Validation guards
        assert!(blend_live_rows(&[], "equal_weight", None, None).is_err());
        assert!(blend_live_rows(&[vec![1.0, 2.0], vec![1.0]], "equal_weight", None, None).is_err());
        assert!(blend_live_rows(&[vec![1.0, 2.0]], "bogus", None, None).is_err());
        assert!(
            blend_live_rows(&[vec![1.0, 2.0]], "equal_weight", Some(&[f64::NAN]), None).is_err()
        );
        assert!(blend_live_rows(&[vec![1.0, 2.0]], "equal_weight", None, Some(&[true])).is_err());
    }
}

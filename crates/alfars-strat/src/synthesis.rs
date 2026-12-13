//! Stateless cross-sectional signal preview blending over zero-copy `FactorPanelView` slices.

use alfars_contracts::alpha::signal::SignalValues;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;
use alfars_expr::kernels::cs::{CsStandardizeMode, standardize_row_in_place_with_scratch};
use rayon::prelude::*;

use crate::error::{StratError, StratStage};
use crate::preprocess::{
    FactorPanelView, FeatureTransformKind, ImputePolicy, transform_and_impute_cs_row,
};

const FLAG_NOT_TRADABLE: u8 = 1;
const FLAG_NOT_IN_UNIVERSE: u8 = 2;
const FLAG_ZERO: u8 = 4;

#[inline]
fn missing_reason_flag(reason: &MissingReason) -> u8 {
    match reason {
        MissingReason::NotTradable => FLAG_NOT_TRADABLE,
        MissingReason::NotInUniverse => FLAG_NOT_IN_UNIVERSE,
        MissingReason::Zero => FLAG_ZERO,
        _ => 0,
    }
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

    let mut values = vec![f64::NAN; cells];
    let mut missing: Vec<Option<MissingReason>> = vec![None; cells];
    let std_mode = match method {
        PreviewMethod::EqualWeight => None,
        PreviewMethod::RankAverage => Some(CsStandardizeMode::Rank {
            lo: -0.5,
            hi: 0.5,
            singleton_zero: true,
        }),
        PreviewMethod::ZScoreAverage => Some(CsStandardizeMode::ZScore {
            relative_floor: Some(1e-12),
            singleton_zero: true,
        }),
        PreviewMethod::RankGaussAverage => Some(CsStandardizeMode::RankGauss {
            singleton_zero: true,
        }),
    };

    struct ExtScratch {
        num: Vec<f64>,
        den: Vec<f64>,
        state: Vec<u8>,
        flags: Vec<u8>,
        factor_buf: Vec<f64>,
        rank_scratch: Vec<(f64, usize)>,
    }
    impl ExtScratch {
        fn new(assets: usize, needs_buf: bool, needs_den: bool) -> Self {
            Self {
                num: vec![0.0; assets],
                den: if needs_den {
                    vec![0.0; assets]
                } else {
                    Vec::new()
                },
                state: if needs_den {
                    Vec::new()
                } else {
                    vec![0u8; assets]
                },
                flags: vec![0u8; assets],
                factor_buf: if needs_buf {
                    vec![f64::NAN; assets]
                } else {
                    Vec::new()
                },
                rank_scratch: Vec::with_capacity(if needs_buf { assets } else { 0 }),
            }
        }
    }

    let needs_buf = std_mode.is_some();
    let needs_den = matches!(missing_policy, MissingPolicy::Renormalize);
    let process_date = |date: usize,
                        out_vals: &mut [f64],
                        out_miss: &mut [Option<MissingReason>],
                        sc: &mut ExtScratch| {
        let base = date * assets;
        let mask_row = mask.map(|m| &m[base..base + assets]);
        sc.num.fill(0.0);
        sc.flags.fill(0);
        match missing_policy {
            MissingPolicy::Renormalize => sc.den.fill(0.0),
            MissingPolicy::Zero => sc.state.fill(0),
            MissingPolicy::Drop => sc.state.fill(1),
        }

        // Factor-outer, asset-inner unit-stride traversal preserves exact left-to-right IEEE
        // accumulation order across `0..k` while keeping working accumulators L1-resident.
        for (factor, panel) in panels.iter().enumerate() {
            let vals_row = &panel.values[base..base + assets];
            let miss_row = &panel.missing[base..base + assets];
            let w = w_vec[factor];
            let w_abs = w.abs();
            if let Some(mode) = std_mode {
                for a in 0..assets {
                    if let Some(ref reason) = miss_row[a] {
                        sc.flags[a] |= missing_reason_flag(reason);
                        sc.factor_buf[a] = f64::NAN;
                    } else if mask_row.is_none_or(|m| m[a]) {
                        sc.factor_buf[a] =
                            vals_row[a].filter(|v| v.is_finite()).unwrap_or(f64::NAN);
                    } else {
                        sc.factor_buf[a] = f64::NAN;
                    }
                }
                standardize_row_in_place_with_scratch(
                    &mut sc.factor_buf,
                    mode,
                    None,
                    &mut sc.rank_scratch,
                );
                match missing_policy {
                    MissingPolicy::Renormalize => {
                        for a in 0..assets {
                            let v = sc.factor_buf[a];
                            if v.is_finite() {
                                sc.num[a] += w * v;
                                sc.den[a] += w_abs;
                            }
                        }
                    }
                    MissingPolicy::Zero => {
                        for a in 0..assets {
                            let v = sc.factor_buf[a];
                            if v.is_finite() {
                                sc.state[a] = 1;
                                sc.num[a] += w * v;
                            }
                        }
                    }
                    MissingPolicy::Drop => {
                        for a in 0..assets {
                            let v = sc.factor_buf[a];
                            if v.is_finite() {
                                if sc.state[a] != 0 {
                                    sc.num[a] += w * v;
                                }
                            } else {
                                sc.state[a] = 0;
                            }
                        }
                    }
                }
            } else {
                // EqualWeight: fuse missing-flag update and weighted accumulation without `factor_buf`.
                match missing_policy {
                    MissingPolicy::Renormalize => {
                        for a in 0..assets {
                            if let Some(ref reason) = miss_row[a] {
                                sc.flags[a] |= missing_reason_flag(reason);
                            } else if mask_row.is_none_or(|m| m[a])
                                && let Some(v) = vals_row[a]
                                && v.is_finite()
                            {
                                sc.num[a] += w * v;
                                sc.den[a] += w_abs;
                            }
                        }
                    }
                    MissingPolicy::Zero => {
                        for a in 0..assets {
                            if let Some(ref reason) = miss_row[a] {
                                sc.flags[a] |= missing_reason_flag(reason);
                            } else if mask_row.is_none_or(|m| m[a])
                                && let Some(v) = vals_row[a]
                                && v.is_finite()
                            {
                                sc.state[a] = 1;
                                sc.num[a] += w * v;
                            }
                        }
                    }
                    MissingPolicy::Drop => {
                        for a in 0..assets {
                            if let Some(ref reason) = miss_row[a] {
                                sc.flags[a] |= missing_reason_flag(reason);
                                sc.state[a] = 0;
                            } else if mask_row.is_none_or(|m| m[a])
                                && let Some(v) = vals_row[a]
                                && v.is_finite()
                            {
                                if sc.state[a] != 0 {
                                    sc.num[a] += w * v;
                                }
                            } else {
                                sc.state[a] = 0;
                            }
                        }
                    }
                }
            }
        }

        for a in 0..assets {
            if mask_row.is_some_and(|m| !m[a]) {
                out_vals[a] = f64::NAN;
                out_miss[a] = Some(MissingReason::NotInUniverse);
                continue;
            }
            let f = sc.flags[a];
            if (f & FLAG_NOT_TRADABLE) != 0 {
                out_vals[a] = f64::NAN;
                out_miss[a] = Some(MissingReason::NotTradable);
                continue;
            }
            if (f & FLAG_NOT_IN_UNIVERSE) != 0 {
                out_vals[a] = f64::NAN;
                out_miss[a] = Some(MissingReason::NotInUniverse);
                continue;
            }
            let combined = match missing_policy {
                MissingPolicy::Renormalize => {
                    if sc.den[a] > 0.0 {
                        sc.num[a] / sc.den[a]
                    } else {
                        f64::NAN
                    }
                }
                MissingPolicy::Zero | MissingPolicy::Drop => {
                    if sc.state[a] != 0 {
                        sc.num[a] / total_abs_w
                    } else {
                        f64::NAN
                    }
                }
            };
            let reason = if combined.is_finite() {
                None
            } else if (f & FLAG_ZERO) != 0 {
                Some(MissingReason::Zero)
            } else {
                Some(MissingReason::Missing)
            };
            out_vals[a] = if reason.is_none() { combined } else { f64::NAN };
            out_miss[a] = reason;
        }
    };

    if assets > 0 && n_dates >= 4 && cells.saturating_mul(k) >= 32_768 {
        values
            .par_chunks_exact_mut(assets)
            .zip(missing.par_chunks_exact_mut(assets))
            .enumerate()
            .for_each_init(
                || ExtScratch::new(assets, needs_buf, needs_den),
                |sc, (date, (out_vals, out_miss))| process_date(date, out_vals, out_miss, sc),
            );
    } else if assets > 0 {
        let mut sc = ExtScratch::new(assets, needs_buf, needs_den);
        for (date, (out_vals, out_miss)) in values
            .chunks_exact_mut(assets)
            .zip(missing.chunks_exact_mut(assets))
            .enumerate()
        {
            process_date(date, out_vals, out_miss, &mut sc);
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
    let n_dates = first.dates.len();
    let assets = first.instruments.len();
    let k = panels.len();
    let ranked = matches!(method, PreviewMethod::RankAverage);
    let limit_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let required = cells
        .checked_mul(std::mem::size_of::<f64>() + std::mem::size_of::<Option<MissingReason>>())
        .and_then(|n| {
            n.checked_add(
                k.checked_mul(assets)?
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
    let mut values = vec![f64::NAN; cells];
    let mut missing: Vec<Option<MissingReason>> = vec![None; cells];
    let rank_mode = CsStandardizeMode::Rank {
        lo: 0.0,
        hi: 1.0,
        singleton_zero: false,
    };

    struct FastScratch {
        sum: Vec<f64>,
        cnt: Vec<u32>,
        flags: Vec<u8>,
        factor_buf: Vec<f64>,
        rank_scratch: Vec<(f64, usize)>,
    }
    impl FastScratch {
        fn new(assets: usize, ranked: bool) -> Self {
            Self {
                sum: vec![0.0; assets],
                cnt: vec![0u32; assets],
                flags: vec![0u8; assets],
                factor_buf: if ranked {
                    vec![f64::NAN; assets]
                } else {
                    Vec::new()
                },
                rank_scratch: Vec::with_capacity(if ranked { assets } else { 0 }),
            }
        }
    }

    let process_date = |date: usize,
                        out_vals: &mut [f64],
                        out_miss: &mut [Option<MissingReason>],
                        sc: &mut FastScratch| {
        let base = date * assets;
        sc.sum.fill(0.0);
        sc.cnt.fill(0);
        sc.flags.fill(0);

        if ranked {
            for panel in panels {
                let vals_row = &panel.values[base..base + assets];
                let miss_row = &panel.missing[base..base + assets];
                for a in 0..assets {
                    sc.factor_buf[a] = vals_row[a].unwrap_or(f64::NAN);
                    if let Some(ref reason) = miss_row[a] {
                        sc.flags[a] |= missing_reason_flag(reason);
                    }
                }
                standardize_row_in_place_with_scratch(
                    &mut sc.factor_buf,
                    rank_mode,
                    None,
                    &mut sc.rank_scratch,
                );
                for a in 0..assets {
                    let v = sc.factor_buf[a];
                    if v.is_finite() {
                        sc.sum[a] += v;
                        sc.cnt[a] += 1;
                    }
                }
            }
        } else {
            for panel in panels {
                let vals_row = &panel.values[base..base + assets];
                let miss_row = &panel.missing[base..base + assets];
                for a in 0..assets {
                    if let Some(v) = vals_row[a]
                        && v.is_finite()
                    {
                        sc.sum[a] += v;
                        sc.cnt[a] += 1;
                    }
                    if let Some(ref reason) = miss_row[a] {
                        sc.flags[a] |= missing_reason_flag(reason);
                    }
                }
            }
        }

        for a in 0..assets {
            let mut value = if sc.cnt[a] > 0 {
                sc.sum[a] / f64::from(sc.cnt[a])
            } else {
                f64::NAN
            };
            if ranked {
                value -= 0.5;
            }
            let f = sc.flags[a];
            let reason = if (f & FLAG_NOT_TRADABLE) != 0 {
                Some(MissingReason::NotTradable)
            } else if (f & FLAG_NOT_IN_UNIVERSE) != 0 {
                Some(MissingReason::NotInUniverse)
            } else if value.is_finite() {
                None
            } else if value.is_infinite() {
                Some(MissingReason::Missing)
            } else if (f & FLAG_ZERO) != 0 {
                Some(MissingReason::Zero)
            } else {
                Some(MissingReason::Missing)
            };
            out_vals[a] = if reason.is_none() { value } else { f64::NAN };
            out_miss[a] = reason;
        }
    };

    if assets > 0 && n_dates >= 4 && cells.saturating_mul(k) >= 32_768 {
        values
            .par_chunks_exact_mut(assets)
            .zip(missing.par_chunks_exact_mut(assets))
            .enumerate()
            .for_each_init(
                || FastScratch::new(assets, ranked),
                |sc, (date, (out_vals, out_miss))| process_date(date, out_vals, out_miss, sc),
            );
    } else if assets > 0 {
        let mut sc = FastScratch::new(assets, ranked);
        for (date, (out_vals, out_miss)) in values
            .chunks_exact_mut(assets)
            .zip(missing.chunks_exact_mut(assets))
            .enumerate()
        {
            process_date(date, out_vals, out_miss, &mut sc);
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

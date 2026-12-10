//! Pure-Rust composable cross-sectional factor post-processing (winsorize ->
//! size/industry neutralization -> standardize) with strict `t-1` causality.
//!
//! All D1 `FactorValueRecord`s carry `lag_sessions == 1` (row `t` stores the
//! signal computed from day `t - 1` close for day `t` execution). Accordingly,
//! both the market-cap size regressor (`circ_mv` / `total_mv`) and the PIT
//! Shenwan industry classification (`SW2014` <= 2021-12-10, `SW2021` >= 2021-12-13)
//! for row `t` are strictly read at `t - 1` (zero same-day lookahead).
//!
//! Neutralization uses exact $O(N)$ Frisch-Waugh-Lovell (FWL) weighted block
//! projection (within-industry weighted demeaning followed by exact 1x1 / 2x2
//! Gram-Schmidt orthogonalization against size regressors), avoiding large
//! dummy-matrix inversion and guaranteeing machine-precision orthogonality
//! (`< 1e-12`) across all industries and size regressors.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{
    DateRange, Frequency, ResearchCtx, ResearchCutoff, Timestamp, TradingDate, VisibilityCtx,
};
use alfars_data::PanelPriceBasis;
use alfars_data::legacy::research::LegacyResearchEnvExt;
use alfars_data::legacy::research::universe::ShenwanLevel;
use alfars_expr::kernels::cs::{
    CsStandardizeMode, CsWinsorizeMode, FwlRowBasis, standardize_row_in_place,
    winsorize_row_in_place,
};

use super::AlfarsLab;
use super::error::LabError;
use super::factor_cache;
use super::records::FactorValueRecord;
use super::scheduler::{LabDataEnv, factor_market_role};
use super::strat_lgbm_research::parallel::{ResearchPool, Workers};
use super::t2_weights::resolve_symbols;

const POSTPROCESS_FIXED_SLACK_BYTES: u64 = 64 * 1024 * 1024;

type PostprocessChunkOutput = (Vec<Option<f64>>, Vec<Option<MissingReason>>);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WinsorizeSpec {
    /// Scaled MAD: clamp to `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]`.
    Mad(f64),
    /// Standard deviation: clamp to `[mean - k * std, mean + k * std]`.
    Sigma(f64),
    /// Cross-sectional empirical quantile clipping `[q_lo, q_hi]`.
    Quantile(f64, f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndustrySpec {
    SwL1,
    SwL2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeSpec {
    CircMv,
    TotalMv,
    CircMvNl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegressWeightSpec {
    Ols,
    SqrtMv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingIndustryPolicy {
    Drop,
    OtherBucket,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandardizeSpec {
    ZScore,
    Rank,
    RankGauss,
}

#[derive(Debug, Clone)]
pub struct PostprocessConfig {
    pub winsorize: Option<WinsorizeSpec>,
    pub industry: Option<IndustrySpec>,
    pub size: Option<SizeSpec>,
    pub weights: RegressWeightSpec,
    pub missing_industry: MissingIndustryPolicy,
    pub standardize: Option<StandardizeSpec>,
}

impl Default for PostprocessConfig {
    fn default() -> Self {
        Self {
            winsorize: Some(WinsorizeSpec::Mad(5.0)),
            industry: Some(IndustrySpec::SwL1),
            size: Some(SizeSpec::CircMv),
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: Some(StandardizeSpec::ZScore),
        }
    }
}

impl PostprocessConfig {
    pub fn validate(&self) -> Result<(), LabError> {
        if let Some(w) = self.winsorize {
            match w {
                WinsorizeSpec::Mad(k) | WinsorizeSpec::Sigma(k) => {
                    if !k.is_finite() || k <= 0.0 {
                        return Err(LabError::Internal(format!(
                            "winsorize threshold must be finite positive (got {k})"
                        )));
                    }
                }
                WinsorizeSpec::Quantile(lo, hi) => {
                    if !lo.is_finite()
                        || !hi.is_finite()
                        || !(0.0..=1.0).contains(&lo)
                        || !(0.0..=1.0).contains(&hi)
                        || lo >= hi
                    {
                        return Err(LabError::Internal(format!(
                            "winsorize quantile bounds must satisfy 0 <= lo < hi <= 1 (got {lo}, {hi})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn canonical_label(&self) -> String {
        let w = match self.winsorize {
            None => "none".to_string(),
            Some(WinsorizeSpec::Mad(k)) => format!("mad({k:.3})"),
            Some(WinsorizeSpec::Sigma(k)) => format!("sigma({k:.3})"),
            Some(WinsorizeSpec::Quantile(lo, hi)) => format!("quantile({lo:.4},{hi:.4})"),
        };
        let ind = match self.industry {
            None => "none",
            Some(IndustrySpec::SwL1) => "sw_l1",
            Some(IndustrySpec::SwL2) => "sw_l2",
        };
        let sz = match self.size {
            None => "none",
            Some(SizeSpec::CircMv) => "log_circ_mv",
            Some(SizeSpec::TotalMv) => "log_total_mv",
            Some(SizeSpec::CircMvNl) => "log_circ_mv_nl",
        };
        let wt = match self.weights {
            RegressWeightSpec::Ols => "ols",
            RegressWeightSpec::SqrtMv => "sqrt_mv",
        };
        let miss = match self.missing_industry {
            MissingIndustryPolicy::Drop => "drop",
            MissingIndustryPolicy::OtherBucket => "other",
        };
        let std_s = match self.standardize {
            None => "none",
            Some(StandardizeSpec::ZScore) => "zscore",
            Some(StandardizeSpec::Rank) => "rank",
            Some(StandardizeSpec::RankGauss) => "rank_gauss",
        };
        format!("postprocess(w={w},ind={ind},size={sz},wt={wt},miss={miss},std={std_s})")
    }

    fn mv_field(&self) -> Option<&'static str> {
        match self.size {
            Some(SizeSpec::CircMv | SizeSpec::CircMvNl) => Some("circ_mv"),
            Some(SizeSpec::TotalMv) => Some("total_mv"),
            None => match self.weights {
                RegressWeightSpec::SqrtMv => Some("circ_mv"),
                RegressWeightSpec::Ols => None,
            },
        }
    }

    fn size_term_count(&self) -> usize {
        match self.size {
            None => 0,
            Some(SizeSpec::CircMv | SizeSpec::TotalMv) => 1,
            Some(SizeSpec::CircMvNl) => 2,
        }
    }
}

pub struct CachedPostprocessContext {
    /// Strictly 1-session lagged market-cap values (`row t` holds `mv[t - 1]`; `row 0` is `NaN`).
    pub lagged_mv: Option<Vec<f64>>,
    /// Exact `StablePanelVersion` fingerprint of the materialized MV role (for cache provenance).
    pub mv_panel_version: Option<String>,
    /// Content-bound source digest of the MV inputs (used to detect mid-session disk mutations).
    pub mv_source_digest: Option<String>,
    /// Strictly 1-session lagged PIT Shenwan industry bucket id (`row t` holds `ind[t - 1]`; `-1` = missing).
    pub lagged_industry: Option<Vec<i16>>,
    pub n_industries: usize,
    /// Deterministic SHA-256 over all PIT Shenwan snapshots read at the cutoff.
    pub pit_shenwan_source_digest: Option<String>,
}

impl CachedPostprocessContext {
    pub fn bytes(&self) -> u64 {
        let mv_b = self
            .lagged_mv
            .as_ref()
            .map_or(0, |v| (v.capacity() as u64).saturating_mul(8));
        let ind_b = self
            .lagged_industry
            .as_ref()
            .map_or(0, |v| (v.capacity() as u64).saturating_mul(2));
        mv_b.saturating_add(ind_b)
    }
}

pub struct SessionCachedPostprocess {
    pub key: String,
    pub ctx: Arc<CachedPostprocessContext>,
    pub bytes: u64,
}

fn cache_key(
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    cutoff_micros: u64,
    mv_field: Option<&str>,
    industry: Option<IndustrySpec>,
) -> String {
    let mut h = Sha256::new();
    h.update(b"alfars.postprocess-ctx.v1\0");
    h.update((dates.len() as u64).to_le_bytes());
    for d in dates {
        h.update(d.days().to_le_bytes());
    }
    h.update((instruments.len() as u64).to_le_bytes());
    for id in instruments {
        h.update(id.as_u64().to_le_bytes());
    }
    h.update(cutoff_micros.to_le_bytes());
    h.update(mv_field.unwrap_or("none").as_bytes());
    h.update(b"\0");
    let ind_tag = match industry {
        None => "none",
        Some(IndustrySpec::SwL1) => "sw_l1",
        Some(IndustrySpec::SwL2) => "sw_l2",
    };
    h.update(ind_tag.as_bytes());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn checked_budget_headroom(cap: u64, live: u64, stage: &str) -> Result<u64, LabError> {
    cap.checked_sub(live)
        .filter(|remaining| *remaining > 0)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: format!(
                "{stage}: required/live bytes ({live}) exceed max_task_allocation_bytes ({cap})"
            ),
        })
}

#[allow(clippy::too_many_arguments)]
fn load_or_cache_context(
    lab: &mut AlfarsLab,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    symbols: &[String],
    cutoff: Timestamp,
    cfg: &PostprocessConfig,
    expected_mv_source_digest: Option<&str>,
    expected_pit_digest: Option<&str>,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Arc<CachedPostprocessContext>, LabError> {
    let mv_field = cfg.mv_field();
    if mv_field.is_none() && cfg.industry.is_none() {
        return Ok(Arc::new(CachedPostprocessContext {
            lagged_mv: None,
            mv_panel_version: None,
            mv_source_digest: None,
            lagged_industry: None,
            n_industries: 0,
            pit_shenwan_source_digest: None,
        }));
    }
    let key = cache_key(dates, instruments, cutoff.micros(), mv_field, cfg.industry);
    if let Some(cached) = lab.postprocess_cache.as_ref().filter(|c| {
        c.key == key
            && expected_mv_source_digest
                .is_none_or(|d| c.ctx.mv_source_digest.as_deref() == Some(d))
            && expected_pit_digest
                .is_none_or(|d| c.ctx.pit_shenwan_source_digest.as_deref() == Some(d))
    }) {
        return Ok(Arc::clone(&cached.ctx));
    }

    // Drop stale postprocess cache before building a new one so peak RAM stays within `max_bytes`.
    lab.evict_postprocess_cache();

    let n_dates = dates.len();
    let n_assets = instruments.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("postprocess D*N overflow".into()))?;
    let mv_plane_bytes = if mv_field.is_some() {
        (cells as u64).saturating_mul(std::mem::size_of::<f64>() as u64)
    } else {
        0
    };
    let ind_plane_bytes = if cfg.industry.is_some() {
        (cells as u64).saturating_mul(std::mem::size_of::<i16>() as u64)
    } else {
        0
    };
    // Context construction briefly holds source + lagged plane simultaneously (2x).
    let ctx_peak_bytes = mv_plane_bytes
        .saturating_mul(2)
        .saturating_add(ind_plane_bytes.saturating_mul(2));
    let mut live_before = lab
        .data_env
        .as_ref()
        .map_or(0, |e| e.pool.retained_data_bytes())
        .saturating_add(lab.retained_session_cache_bytes())
        .saturating_add(POSTPROCESS_FIXED_SLACK_BYTES);
    if live_before.saturating_add(ctx_peak_bytes) > max_bytes && lab.market_cache.is_some() {
        lab.evict_market_cache();
        live_before = lab
            .data_env
            .as_ref()
            .map_or(0, |e| e.pool.retained_data_bytes())
            .saturating_add(lab.retained_session_cache_bytes())
            .saturating_add(POSTPROCESS_FIXED_SLACK_BYTES);
    }
    let _ = checked_budget_headroom(
        max_bytes,
        live_before.saturating_add(ctx_peak_bytes),
        "postprocess context",
    )?;

    let first = alfars_core::time::Date::try_from(dates[0])
        .map_err(|e| LabError::Internal(format!("postprocess start date invalid: {e}")))?;
    let last = alfars_core::time::Date::try_from(dates[n_dates - 1])
        .map_err(|e| LabError::Internal(format!("postprocess end date invalid: {e}")))?;
    let window = DateRange::new(first, last)
        .ok_or_else(|| LabError::Internal("postprocess date range invalid".into()))?;

    let env: &mut LabDataEnv = lab
        .data_env
        .as_mut()
        .ok_or_else(|| LabError::Internal("postprocess requires AlfarsLab.from_config".into()))?;
    for (instrument, symbol) in instruments.iter().zip(symbols) {
        env.env
            .symbol_ids
            .entry(instrument.as_u64())
            .or_insert_with(|| symbol.clone());
    }

    let research_ctx = ResearchCtx::new(ResearchCutoff::at(cutoff), 0);
    let (lagged_mv, mv_panel_version) = if let Some(field_name) = mv_field {
        let market_dataset = env
            .env
            .market_input("CN", Frequency::D1)
            .map_err(|e| {
                LabError::Internal(format!(
                    "postprocess market binding for size={field_name:?}: {e:?} \
                     (hint: on non-equity or Parquet/DataFrame labs without A-share `circ_mv`/`total_mv`, \
                     pass `industry=None, size=None` and optionally custom `neutralize=[...]`)"
                ))
            })?
            .dataset()
            .to_string();
        let cols = vec![field_name.to_string()];
        let sync_budget = checked_budget_headroom(max_bytes, live_before, "postprocess mv sync")?;
        super::scheduler::materialize_dataset_columns_on_demand(
            env,
            &market_dataset,
            window,
            &cols,
            None,
            Some(sync_budget),
            max_threads,
        )?;
        let calendar = env
            .env
            .bound_calendar()
            .map_err(|e| LabError::Internal(format!("postprocess calendar: {e:?}")))?
            .clone();
        let pool_now = env.pool.retained_data_bytes();
        let panel_budget = checked_budget_headroom(
            max_bytes,
            pool_now
                .saturating_add(mv_plane_bytes)
                .saturating_add(POSTPROCESS_FIXED_SLACK_BYTES),
            "postprocess mv role",
        )?;
        let role = factor_market_role(
            env,
            &calendar,
            research_ctx,
            dates,
            instruments,
            field_name,
            PanelPriceBasis::Raw,
            None,
            "factor-postprocess-mv.v1",
            panel_budget,
        )?;
        let version_fp = role.version.fingerprint.clone();
        let raw_mv = role
            .core
            .channel_values(0)
            .map_err(|e| LabError::Internal(format!("postprocess {field_name} channel: {e:?}")))?;
        if raw_mv.len() != cells {
            return Err(LabError::Internal(format!(
                "postprocess {field_name} shape mismatch"
            )));
        }
        // Strictly lag by 1 session: row `t` receives `raw_mv[t - 1]`; row `0` is NaN.
        let mut lagged = vec![f64::NAN; cells];
        for t in 1..n_dates {
            let src_off = (t - 1) * n_assets;
            let dst_off = t * n_assets;
            lagged[dst_off..dst_off + n_assets]
                .copy_from_slice(&raw_mv[src_off..src_off + n_assets]);
        }
        (Some(lagged), Some(version_fp))
    } else {
        (None, None)
    };

    let (lagged_industry, n_industries, pit_shenwan_source_digest) = if let Some(ind_spec) =
        cfg.industry
    {
        let level = match ind_spec {
            IndustrySpec::SwL1 => ShenwanLevel::L1,
            IndustrySpec::SwL2 => ShenwanLevel::L2,
        };
        let lake = env.env.universe_lake_as_of(Some(cutoff)).map_err(|e| {
            LabError::Internal(format!(
                "postprocess universe lake for industry={ind_spec:?}: {e} \
                     (hint: Shenwan industry neutralization requires a configured Tushare lake; \
                     on non-equity or Parquet/DataFrame labs, pass `industry=None, size=None` \
                     and optionally custom `neutralize=[...]`)"
            ))
        })?;
        let vis = VisibilityCtx::Research(research_ctx);
        // Query PIT industry on `dates[0..n_dates - 1]` so row `t >= 1` strictly uses `dates[t - 1]`.
        let panel = lake
            .pit_shenwan_industry_panel(&vis, &dates[..n_dates - 1], symbols, level)
            .map_err(|e| LabError::Internal(format!("postprocess PIT Shenwan industry: {e}")))?;
        let mut lagged = vec![-1_i16; cells];
        for t in 1..n_dates {
            let src_off = (t - 1) * n_assets;
            let dst_off = t * n_assets;
            lagged[dst_off..dst_off + n_assets]
                .copy_from_slice(&panel.codes[src_off..src_off + n_assets]);
        }
        (Some(lagged), panel.labels.len(), Some(panel.source_digest))
    } else {
        (None, 0, None)
    };

    let ctx = Arc::new(CachedPostprocessContext {
        lagged_mv,
        mv_panel_version,
        mv_source_digest: expected_mv_source_digest.map(str::to_string),
        lagged_industry,
        n_industries,
        pit_shenwan_source_digest,
    });
    let bytes = ctx.bytes();
    lab.postprocess_cache = Some(SessionCachedPostprocess {
        key,
        ctx: Arc::clone(&ctx),
        bytes,
    });
    Ok(ctx)
}

/// Custom continuous neutralization covariate (strictly 1-session lagged so
/// row `t` holds `cov[t - 1]`, matching `Factor.lag_sessions == 1`).
#[derive(Debug, Clone)]
pub struct PostprocessCovariate {
    pub label: String,
    pub lagged_values: Vec<f64>,
}

/// Custom per-(date, instrument) dynamic PIT mask for post-processing
/// (strictly 1-session lagged so row `t` holds `mask[t - 1]`).
#[derive(Debug, Clone)]
pub struct PostprocessMask {
    pub label: String,
    pub lagged_active: Vec<bool>,
}

/// Process a single cross-sectional row `t >= 1` purely in memory.
///
/// Writes `out_val[i] = Some(v)` / `out_miss[i] = None` for surviving cells,
/// preserves `MissingReason::NotInUniverse` (and any original missing reason)
/// for inactive cells, and emits `MissingReason::Missing` for active cells
/// dropped by missing industry / size / covariate / singleton bucket (`grp_counts[g] < 2`).
#[allow(clippy::too_many_arguments)]
pub fn postprocess_cross_section_row(
    in_values: &[Option<f64>],
    in_missing: &[Option<MissingReason>],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    cfg: &PostprocessConfig,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    postprocess_cross_section_row_ext(
        in_values,
        in_missing,
        lagged_mv_row,
        lagged_ind_row,
        n_industries,
        &[],
        None,
        cfg,
        out_values,
        out_missing,
    );
}

fn build_fwl_row_basis(
    active_idx: &[usize],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    extra_cov_rows: &[&[f64]],
    cfg: &PostprocessConfig,
) -> FwlRowBasis {
    let n_assets = active_idx.iter().copied().max().map_or(0, |m| m + 1);
    let total_buckets = if cfg.industry.is_some() {
        n_industries + usize::from(cfg.missing_industry == MissingIndustryPolicy::OtherBucket)
    } else {
        1
    };

    let group_ids: Option<Vec<Option<usize>>> = cfg.industry.map(|_| {
        let mut gids = vec![None; n_assets];
        for &asset_i in active_idx {
            let raw_code = lagged_ind_row
                .and_then(|row| row.get(asset_i).copied())
                .unwrap_or(-1_i16);
            gids[asset_i] = if raw_code >= 0 && (raw_code as usize) < n_industries {
                Some(raw_code as usize)
            } else {
                match cfg.missing_industry {
                    MissingIndustryPolicy::Drop => None,
                    MissingIndustryPolicy::OtherBucket => Some(n_industries),
                }
            };
        }
        gids
    });

    let weights: Option<Vec<f64>> = (cfg.weights == RegressWeightSpec::SqrtMv).then(|| {
        let mut w_vec = vec![f64::NAN; n_assets];
        for &asset_i in active_idx {
            let mv = lagged_mv_row
                .and_then(|row| row.get(asset_i).copied())
                .unwrap_or(f64::NAN);
            if mv.is_finite() && mv > 0.0 {
                w_vec[asset_i] = mv.sqrt();
            }
        }
        w_vec
    });

    let log_mv: Option<Vec<f64>> = cfg.size.map(|_| {
        let mut lmv = vec![f64::NAN; n_assets];
        for &asset_i in active_idx {
            let mv = lagged_mv_row
                .and_then(|row| row.get(asset_i).copied())
                .unwrap_or(f64::NAN);
            if mv.is_finite() && mv > 0.0 {
                lmv[asset_i] = mv.ln();
            }
        }
        lmv
    });

    let nl_cubic: Option<Vec<f64>> = matches!(cfg.size, Some(SizeSpec::CircMvNl)).then(|| {
        let mut cubic = vec![f64::NAN; n_assets];
        if let Some(lmv) = log_mv.as_deref() {
            let mut grp_counts = vec![0usize; total_buckets.max(1)];
            let mut cand: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(active_idx.len());
            for &asset_i in active_idx {
                let x1 = lmv[asset_i];
                if !x1.is_finite() {
                    continue;
                }
                let w = if let Some(w_row) = weights.as_deref() {
                    let wv = w_row[asset_i];
                    if !wv.is_finite() || wv <= 0.0 {
                        continue;
                    }
                    wv
                } else {
                    1.0
                };
                if extra_cov_rows
                    .iter()
                    .any(|row| !row.get(asset_i).copied().unwrap_or(f64::NAN).is_finite())
                {
                    continue;
                }
                let grp = if let Some(g_row) = group_ids.as_deref() {
                    match g_row[asset_i] {
                        Some(g) if g < total_buckets => g,
                        _ => continue,
                    }
                } else {
                    0
                };
                if let Some(cnt) = grp_counts.get_mut(grp) {
                    *cnt += 1;
                }
                cand.push((asset_i, grp, x1, w));
            }
            let drop_singletons = cfg.industry.is_some();
            let surv: Vec<(usize, f64, f64)> = cand
                .into_iter()
                .filter(|&(_, g, _, _)| {
                    !drop_singletons || grp_counts.get(g).copied().unwrap_or(0) >= 2
                })
                .map(|(asset_i, _, x1, w)| (asset_i, x1, w))
                .collect();
            if !surv.is_empty() {
                let sum_w_total: f64 = surv.iter().map(|&(_, _, w)| w).sum();
                let denom = sum_w_total.max(1e-18);
                let mean_x1 = surv.iter().map(|&(_, x, w)| w * x).sum::<f64>() / denom;
                let var_x1 = surv
                    .iter()
                    .map(|&(_, x, w)| w * (x - mean_x1).powi(2))
                    .sum::<f64>()
                    / denom;
                let sd_x1 = var_x1.sqrt();
                for (asset_i, x1, _) in surv {
                    cubic[asset_i] = if sd_x1 > 1e-12 {
                        let z = (x1 - mean_x1) / sd_x1;
                        z * z * z
                    } else {
                        0.0
                    };
                }
            }
        }
        cubic
    });

    let mut covariates: Vec<&[f64]> =
        Vec::with_capacity(cfg.size_term_count().saturating_add(extra_cov_rows.len()));
    if let Some(lmv) = log_mv.as_deref() {
        covariates.push(lmv);
    }
    if let Some(cubic) = nl_cubic.as_deref() {
        covariates.push(cubic);
    }
    covariates.extend_from_slice(extra_cov_rows);

    FwlRowBasis::build(
        active_idx,
        group_ids.as_deref(),
        total_buckets,
        cfg.industry.is_some(),
        weights.as_deref(),
        &covariates,
    )
}

fn standardize_and_write_row(
    keep_idx: &[usize],
    mut keep_val: Vec<f64>,
    y_scale: f64,
    zero_dof: bool,
    cfg: &PostprocessConfig,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    if keep_idx.is_empty() {
        return;
    }
    if zero_dof {
        keep_val.fill(0.0);
    } else if let Some(std_spec) = cfg.standardize {
        let mode = match std_spec {
            StandardizeSpec::ZScore => CsStandardizeMode::ZScore {
                relative_floor: Some(1e-12),
                singleton_zero: true,
            },
            StandardizeSpec::Rank => CsStandardizeMode::Rank {
                lo: -1.0,
                hi: 1.0,
                singleton_zero: true,
            },
            StandardizeSpec::RankGauss => CsStandardizeMode::RankGauss {
                singleton_zero: true,
            },
        };
        standardize_row_in_place(&mut keep_val, mode, Some(y_scale));
    }

    for (k, &asset_i) in keep_idx.iter().enumerate() {
        let v = keep_val[k];
        if v.is_finite() {
            out_values[asset_i] = Some(v);
            out_missing[asset_i] = None;
        } else {
            out_values[asset_i] = None;
            out_missing[asset_i] = Some(MissingReason::Missing);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn postprocess_cross_section_row_cached(
    in_values: &[Option<f64>],
    in_missing: &[Option<MissingReason>],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    extra_cov_rows: &[&[f64]],
    mask_row: Option<&[bool]>,
    cfg: &PostprocessConfig,
    basis_cache: Option<&mut HashMap<Vec<usize>, FwlRowBasis>>,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    let n = in_values.len();
    debug_assert_eq!(in_missing.len(), n);
    debug_assert_eq!(out_values.len(), n);
    debug_assert_eq!(out_missing.len(), n);

    for i in 0..n {
        out_values[i] = None;
        if let Some(m) = mask_row
            && !m[i]
        {
            out_missing[i] = Some(MissingReason::NotInUniverse);
        } else {
            out_missing[i] = in_missing[i].clone();
        }
    }

    let mut active_idx: Vec<usize> = Vec::with_capacity(n);
    let mut vals: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        if let Some(m) = mask_row
            && !m[i]
        {
            continue;
        }
        if in_missing[i].is_none()
            && let Some(v) = in_values[i]
            && v.is_finite()
        {
            active_idx.push(i);
            vals.push(v);
        }
    }
    if active_idx.is_empty() {
        return;
    }

    if let Some(w_spec) = cfg.winsorize {
        let mode = match w_spec {
            WinsorizeSpec::Mad(k) => CsWinsorizeMode::Mad(k),
            WinsorizeSpec::Sigma(k) => CsWinsorizeMode::Sigma(k),
            WinsorizeSpec::Quantile(q_lo, q_hi) => CsWinsorizeMode::Quantile(q_lo, q_hi),
        };
        winsorize_row_in_place(&mut vals, mode);
    }

    let has_neutralization =
        cfg.industry.is_some() || cfg.size.is_some() || !extra_cov_rows.is_empty();
    if has_neutralization {
        let local_basis: FwlRowBasis;
        let basis: &FwlRowBasis = if let Some(cache) = basis_cache {
            cache.entry(active_idx).or_insert_with_key(|key| {
                build_fwl_row_basis(
                    key,
                    lagged_mv_row,
                    lagged_ind_row,
                    n_industries,
                    extra_cov_rows,
                    cfg,
                )
            })
        } else {
            local_basis = build_fwl_row_basis(
                &active_idx,
                lagged_mv_row,
                lagged_ind_row,
                n_industries,
                extra_cov_rows,
                cfg,
            );
            &local_basis
        };
        for &asset_i in basis.dropped_assets() {
            out_missing[asset_i] = Some(MissingReason::Missing);
        }
        if basis.reg_assets().is_empty() {
            return;
        }
        let (keep_val, y_scale) = basis.project(&vals);
        standardize_and_write_row(
            basis.reg_assets(),
            keep_val,
            y_scale,
            basis.zero_dof(),
            cfg,
            out_values,
            out_missing,
        );
    } else {
        let y_scale = vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        standardize_and_write_row(
            &active_idx,
            vals,
            y_scale,
            false,
            cfg,
            out_values,
            out_missing,
        );
    }
}

/// Extended cross-sectional post-processing supporting arbitrary custom
/// continuous covariates (`extra_cov_rows`) and an optional per-cell boolean
/// PIT universe mask (`mask_row`).
#[allow(clippy::too_many_arguments)]
pub fn postprocess_cross_section_row_ext(
    in_values: &[Option<f64>],
    in_missing: &[Option<MissingReason>],
    lagged_mv_row: Option<&[f64]>,
    lagged_ind_row: Option<&[i16]>,
    n_industries: usize,
    extra_cov_rows: &[&[f64]],
    mask_row: Option<&[bool]>,
    cfg: &PostprocessConfig,
    out_values: &mut [Option<f64>],
    out_missing: &mut [Option<MissingReason>],
) {
    postprocess_cross_section_row_cached(
        in_values,
        in_missing,
        lagged_mv_row,
        lagged_ind_row,
        n_industries,
        extra_cov_rows,
        mask_row,
        cfg,
        None,
        out_values,
        out_missing,
    );
}

/// Apply composable cross-sectional post-processing to a `FactorValueRecord` in Rust,
/// returning a new `FactorValueRecord` with identical `(dates, instruments, lag_sessions)`
/// and preserved `NotInUniverse` participation mask.
///
/// When `cache_dir` is `Some`, checks/writes a content-addressed `.afac` disk cache
/// keyed by `(raw_factor.deterministic_fingerprint, postprocess_config, mv_identity,
/// pit_shenwan_source_digest, research_cutoff)`.
#[allow(clippy::too_many_arguments)]
pub fn postprocess_factor(
    lab: &mut AlfarsLab,
    factor: &FactorValueRecord,
    cfg: &PostprocessConfig,
    cutoff: Option<Timestamp>,
    max_bytes: u64,
    max_threads: Option<usize>,
    cache_dir: Option<&Path>,
) -> Result<FactorValueRecord, LabError> {
    postprocess_factor_with_extras(
        lab,
        factor,
        cfg,
        &[],
        None,
        cutoff,
        max_bytes,
        max_threads,
        cache_dir,
    )
}

/// Evaluate a panel field or Expr DSL expression onto `(dates, instruments)`
/// and strictly lag it by 1 session (`row t` holds `val[t - 1]`; `row 0` is NaN)
/// so post-processing covariates and dynamic masks have zero same-day look-ahead.
pub fn eval_lagged_plane_for_factor(
    lab: &mut AlfarsLab,
    factor: &FactorValueRecord,
    expression: &str,
    max_bytes: u64,
    max_threads: Option<usize>,
) -> Result<Vec<f64>, LabError> {
    let trimmed = expression.trim();
    let raw = if lab.field_universe_def(trimmed).is_some() {
        super::factor_matrix::eval_universe_mask_matrix(lab, trimmed, max_bytes, max_threads)?
    } else {
        super::factor_matrix::eval_raw_factor_matrix(
            lab,
            expression,
            "long",
            None,
            None,
            factor.market(),
            max_bytes,
            max_threads,
        )?
    };
    let target_dates = factor.dates();
    let target_insts = factor.instruments();
    let n_dates = target_dates.len();
    let n_assets = target_insts.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("postprocess covariate shape overflow".into()))?;
    let raw_date_idx: std::collections::HashMap<TradingDate, usize> = raw
        .dates
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let raw_inst_idx: std::collections::HashMap<InstrumentId, usize> = raw
        .instruments
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let raw_cols = raw.instruments.len();
    let mut lagged = vec![f64::NAN; cells];
    // Strictly lag by 1 session: row `t >= 1` reads raw value at `target_dates[t - 1]`.
    for t in 1..n_dates {
        let Some(&src_r) = raw_date_idx.get(&target_dates[t - 1]) else {
            continue;
        };
        let dst_off = t * n_assets;
        let src_off = src_r * raw_cols;
        for (c, inst) in target_insts.iter().enumerate() {
            if let Some(&src_c) = raw_inst_idx.get(inst) {
                lagged[dst_off + c] = raw.values[src_off + src_c];
            }
        }
    }
    Ok(lagged)
}

/// Extract a strictly 1-session lagged plane from an existing `FactorValueRecord`
/// aligned to `target`'s `(dates, instruments)` axes.
pub fn extract_factor_plane_for_target(
    target: &FactorValueRecord,
    source: &FactorValueRecord,
    role: &str,
) -> Result<Vec<f64>, LabError> {
    if source.lag_sessions() != 1 {
        return Err(LabError::Internal(format!(
            "postprocess {role} Factor must have lag_sessions == 1, got {}",
            source.lag_sessions()
        )));
    }
    let target_dates = target.dates();
    let target_insts = target.instruments();
    let n_dates = target_dates.len();
    let n_assets = target_insts.len();
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::Internal("postprocess factor plane shape overflow".into()))?;
    let src_date_idx: std::collections::HashMap<TradingDate, usize> = source
        .dates()
        .iter()
        .copied()
        .enumerate()
        .map(|(i, d)| (d, i))
        .collect();
    let src_inst_idx: std::collections::HashMap<InstrumentId, usize> = source
        .instruments()
        .iter()
        .copied()
        .enumerate()
        .map(|(i, id)| (id, i))
        .collect();
    let src_cols = source.instruments().len();
    let src_vals = source.values();
    let mut out = vec![f64::NAN; cells];
    for (t, target_date) in target_dates.iter().enumerate().take(n_dates) {
        let Some(&sr) = src_date_idx.get(target_date) else {
            continue;
        };
        let dst_off = t * n_assets;
        let src_off = sr * src_cols;
        for (c, inst) in target_insts.iter().enumerate() {
            if let Some(&sc) = src_inst_idx.get(inst)
                && let Some(v) = src_vals[src_off + sc]
                && v.is_finite()
            {
                out[dst_off + c] = v;
            }
        }
    }
    Ok(out)
}

/// Apply composable cross-sectional post-processing to a `FactorValueRecord`,
/// supporting both A-share built-ins (`industry`/`size`) and asset-agnostic
/// custom continuous covariates (`extra_covariates`) + dynamic PIT mask (`extra_mask`).
#[allow(clippy::too_many_arguments)]
pub fn postprocess_factor_with_extras(
    lab: &mut AlfarsLab,
    factor: &FactorValueRecord,
    cfg: &PostprocessConfig,
    extra_covariates: &[PostprocessCovariate],
    extra_mask: Option<&PostprocessMask>,
    cutoff: Option<Timestamp>,
    max_bytes: u64,
    max_threads: Option<usize>,
    cache_dir: Option<&Path>,
) -> Result<FactorValueRecord, LabError> {
    cfg.validate()?;
    if factor.lag_sessions() != 1 {
        return Err(LabError::Internal(format!(
            "postprocess_factor requires D1 lag_sessions == 1, got {}",
            factor.lag_sessions()
        )));
    }
    let dates = factor.dates();
    let instruments = factor.instruments();
    let n_dates = dates.len();
    let n_assets = instruments.len();
    if n_dates < 2 || n_assets == 0 {
        return Err(LabError::Internal(
            "postprocess_factor requires >= 2 dates and >= 1 instrument".into(),
        ));
    }
    if max_bytes == 0 {
        return Err(LabError::ResourceLimit {
            detail: "postprocess max_bytes must be positive".into(),
        });
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "postprocess D*N overflow".into(),
        })?;
    for cov in extra_covariates {
        if cov.lagged_values.len() != cells {
            return Err(LabError::Internal(format!(
                "postprocess covariate {:?} length {} != D*N ({cells})",
                cov.label,
                cov.lagged_values.len()
            )));
        }
    }
    if let Some(m) = extra_mask
        && m.lagged_active.len() != cells
    {
        return Err(LabError::Internal(format!(
            "postprocess mask {:?} length {} != D*N ({cells})",
            m.label,
            m.lagged_active.len()
        )));
    }

    let research_cutoff = match cutoff {
        Some(ts) => ts,
        None => lab
            .epoch_snapshot()
            .map(|(ts, _)| ts)
            .ok_or_else(|| LabError::Lookahead {
                detail: "postprocess requires cutoff (call lab.set_cutoff(...) or pass cutoff=)"
                    .into(),
            })?,
    };
    let last_day_start = dates[n_dates - 1]
        .days()
        .checked_mul(86_400_000_000)
        .ok_or_else(|| LabError::Internal("postprocess date timestamp overflow".into()))?;
    if last_day_start >= research_cutoff.micros() {
        return Err(LabError::Lookahead {
            detail: "postprocess factor end date exceeds research cutoff".into(),
        });
    }

    let output_bytes = (cells as u64)
        .checked_mul(
            (std::mem::size_of::<Option<f64>>() + std::mem::size_of::<Option<MissingReason>>())
                as u64,
        )
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "postprocess output memory accounting overflow".into(),
        })?;
    let per_chunk_scratch = (n_assets as u64).saturating_mul(128).max(1);

    let symbols = resolve_symbols(lab, instruments)?;

    let has_extras = !extra_covariates.is_empty() || extra_mask.is_some();
    let mut preloaded_ctx: Option<Arc<CachedPostprocessContext>> = None;
    let mut disk_cache_target: Option<(std::path::PathBuf, String)> = None;
    let mut expected_mv_source_digest: Option<String> = None;
    let mut expected_pit_digest: Option<String> = None;

    if let Some(dir) = cache_dir
        && !has_extras
    {
        let pit_digest = if let Some(ind_spec) = cfg.industry {
            let prev_dates = dates.get(..n_dates - 1).ok_or_else(|| {
                LabError::Internal("postprocess_factors_many invalid dates slice".into())
            })?;
            Some(factor_cache::cached_pit_shenwan_source_digest(
                lab,
                prev_dates,
                research_cutoff,
                ind_spec,
            )?)
        } else {
            None
        };
        let mv_source = if let Some(mv_field) = cfg.mv_field() {
            factor_cache::compute_postprocess_mv_source_digest(
                lab,
                dates,
                instruments,
                mv_field,
                research_cutoff.micros(),
                max_threads,
            )?
        } else {
            None
        };
        let mv_identity = if cfg.mv_field().is_some() && mv_source.is_none() {
            // Non-file / in-memory onboarding environment: fall back to exact
            // materialized `StablePanelVersion` fingerprint.
            let ctx = load_or_cache_context(
                lab,
                dates,
                instruments,
                &symbols,
                research_cutoff,
                cfg,
                None,
                pit_digest.as_deref(),
                max_bytes,
                max_threads,
            )?;
            let id = ctx.mv_panel_version.clone();
            preloaded_ctx = Some(ctx);
            id
        } else {
            mv_source.clone()
        };
        let raw_content_id = factor_cache::factor_content_identity_digest(factor);
        let pp_key = factor_cache::compute_postprocess_cache_key(
            &raw_content_id,
            cfg,
            mv_identity.as_deref(),
            pit_digest.as_deref(),
            research_cutoff.micros(),
        )?;
        let pp_path = factor_cache::cache_file_path(dir, "pp", &pp_key);
        if pp_path.exists() {
            let mut live = lab
                .data_env
                .as_ref()
                .map_or(0, |e| e.pool.retained_data_bytes())
                .saturating_add(lab.retained_session_cache_bytes());
            if live >= max_bytes && lab.market_cache.is_some() {
                lab.evict_market_cache();
                live = lab
                    .data_env
                    .as_ref()
                    .map_or(0, |e| e.pool.retained_data_bytes())
                    .saturating_add(lab.retained_session_cache_bytes());
            }
            return factor_cache::read_cached_factor(&pp_path, &pp_key, max_bytes, live);
        }
        expected_mv_source_digest = mv_source;
        expected_pit_digest = pit_digest;
        disk_cache_target = Some((pp_path, pp_key));
    }

    let ctx = match preloaded_ctx {
        Some(ctx) => ctx,
        None => load_or_cache_context(
            lab,
            dates,
            instruments,
            &symbols,
            research_cutoff,
            cfg,
            expected_mv_source_digest.as_deref(),
            expected_pit_digest.as_deref(),
            max_bytes,
            max_threads,
        )?,
    };

    // F4: Enforce exact pre-allocation budget admission (evicting market_cache if needed)
    // before allocating `out_values` / `out_missing`, covering both single-worker and
    // multi-worker execution paths.
    let mut retained = lab
        .data_env
        .as_ref()
        .map_or(0, |e| e.pool.retained_data_bytes())
        .saturating_add(lab.retained_session_cache_bytes());
    let mut shared_bytes = retained
        .saturating_add(output_bytes)
        .saturating_add(POSTPROCESS_FIXED_SLACK_BYTES);
    if shared_bytes.saturating_add(per_chunk_scratch) > max_bytes && lab.market_cache.is_some() {
        lab.evict_market_cache();
        retained = lab
            .data_env
            .as_ref()
            .map_or(0, |e| e.pool.retained_data_bytes())
            .saturating_add(lab.retained_session_cache_bytes());
        shared_bytes = retained
            .saturating_add(output_bytes)
            .saturating_add(POSTPROCESS_FIXED_SLACK_BYTES);
    }
    if shared_bytes.saturating_add(per_chunk_scratch) > max_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "postprocess requires {} bytes (retained {}, output {}, scratch {}, slack {}) > max_bytes ({max_bytes})",
                shared_bytes.saturating_add(per_chunk_scratch),
                retained,
                output_bytes,
                per_chunk_scratch,
                POSTPROCESS_FIXED_SLACK_BYTES
            ),
        });
    }

    let panel = factor.panel();
    let mut out_values: Vec<Option<f64>> = vec![None; cells];
    let mut out_missing: Vec<Option<MissingReason>> = vec![None; cells];
    // Row 0 is the exact UpstreamLag row: copy verbatim.
    out_values[..n_assets].clone_from_slice(&panel.values[..n_assets]);
    out_missing[..n_assets].clone_from_slice(&panel.missing[..n_assets]);

    let active_rows = n_dates - 1;
    let n_chunks = Workers::resolve(max_threads, true)?
        .capped(active_rows)
        .count();
    let chunk_size = active_rows.div_ceil(n_chunks).max(1);

    let mut workers = Workers::resolve(max_threads, true)?.capped(n_chunks);
    while workers.count() > 1 {
        let min_bytes = shared_bytes
            .saturating_add(workers.overhead()?)
            .saturating_add(per_chunk_scratch);
        if min_bytes <= max_bytes {
            break;
        }
        workers = workers.capped(workers.count() - 1);
    }

    if workers.count() <= 1 || active_rows < 16 {
        let mut cov_rows: Vec<&[f64]> = Vec::with_capacity(extra_covariates.len());
        for t in 1..n_dates {
            let off = t * n_assets;
            let mv_row = ctx.lagged_mv.as_deref().map(|m| &m[off..off + n_assets]);
            let ind_row = ctx
                .lagged_industry
                .as_deref()
                .map(|m| &m[off..off + n_assets]);
            cov_rows.clear();
            for cov in extra_covariates {
                cov_rows.push(&cov.lagged_values[off..off + n_assets]);
            }
            let mask_row = extra_mask.map(|m| &m.lagged_active[off..off + n_assets]);
            postprocess_cross_section_row_ext(
                &panel.values[off..off + n_assets],
                &panel.missing[off..off + n_assets],
                mv_row,
                ind_row,
                ctx.n_industries,
                &cov_rows,
                mask_row,
                cfg,
                &mut out_values[off..off + n_assets],
                &mut out_missing[off..off + n_assets],
            );
        }
    } else {
        let pool = ResearchPool::new(workers, shared_bytes, max_bytes)?;
        let chunk_ranges: Vec<(usize, usize)> = (0..n_chunks)
            .filter_map(|c| {
                let start = 1 + c * chunk_size;
                if start >= n_dates {
                    None
                } else {
                    Some((start, (start + chunk_size).min(n_dates)))
                }
            })
            .collect();
        let job_costs: Vec<Result<u64, LabError>> =
            chunk_ranges.iter().map(|_| Ok(per_chunk_scratch)).collect();
        let mut chunk_outputs: Vec<Option<PostprocessChunkOutput>> = vec![None; chunk_ranges.len()];

        pool.stream(
            &job_costs,
            |chunk_idx, _grant| {
                let (t_start, t_end) = chunk_ranges[chunk_idx];
                let rows = t_end - t_start;
                let mut local_v = vec![None; rows * n_assets];
                let mut local_m = vec![None; rows * n_assets];
                let mut cov_rows: Vec<&[f64]> = Vec::with_capacity(extra_covariates.len());
                for (r, t) in (t_start..t_end).enumerate() {
                    let src_off = t * n_assets;
                    let dst_off = r * n_assets;
                    let mv_row = ctx
                        .lagged_mv
                        .as_deref()
                        .map(|m| &m[src_off..src_off + n_assets]);
                    let ind_row = ctx
                        .lagged_industry
                        .as_deref()
                        .map(|m| &m[src_off..src_off + n_assets]);
                    cov_rows.clear();
                    for cov in extra_covariates {
                        cov_rows.push(&cov.lagged_values[src_off..src_off + n_assets]);
                    }
                    let mask_row =
                        extra_mask.map(|m| &m.lagged_active[src_off..src_off + n_assets]);
                    postprocess_cross_section_row_ext(
                        &panel.values[src_off..src_off + n_assets],
                        &panel.missing[src_off..src_off + n_assets],
                        mv_row,
                        ind_row,
                        ctx.n_industries,
                        &cov_rows,
                        mask_row,
                        cfg,
                        &mut local_v[dst_off..dst_off + n_assets],
                        &mut local_m[dst_off..dst_off + n_assets],
                    );
                }
                Ok((local_v, local_m))
            },
            |chunk_idx, pair| {
                chunk_outputs[chunk_idx] = Some(pair);
                Ok(())
            },
        )?;

        for (chunk_idx, (t_start, t_end)) in chunk_ranges.into_iter().enumerate() {
            let (local_v, local_m) = chunk_outputs[chunk_idx].take().ok_or_else(|| {
                LabError::Internal("postprocess chunk output missing after pool completion".into())
            })?;
            let dst_off = t_start * n_assets;
            let len = (t_end - t_start) * n_assets;
            out_values[dst_off..dst_off + len].clone_from_slice(&local_v);
            out_missing[dst_off..dst_off + len].clone_from_slice(&local_m);
        }
    }

    let mut label = cfg.canonical_label();
    if !extra_covariates.is_empty() {
        let cov_names: Vec<&str> = extra_covariates.iter().map(|c| c.label.as_str()).collect();
        label.push_str(&format!("+neu[{}]", cov_names.join(",")));
    }
    if let Some(m) = extra_mask {
        label.push_str(&format!("+mask[{}]", m.label));
    }
    let record = factor
        .with_postprocessed_panel(out_values, out_missing, label)
        .map_err(|e| LabError::Internal(format!("postprocess record build: {e}")))?;
    if let Some((pp_path, pp_key)) = disk_cache_target {
        let extra = serde_json::json!({
            "kind": "postprocess",
            "raw_factor_fingerprint": factor.deterministic_fingerprint(),
            "research_cutoff_micros": research_cutoff.micros(),
            "mv_panel_version": ctx.mv_panel_version,
            "mv_source_digest": ctx.mv_source_digest,
            "pit_shenwan_source_digest": ctx.pit_shenwan_source_digest,
        });
        factor_cache::write_cached_factor(&pp_path, &pp_key, &record, Some(extra))?;
    }
    Ok(record)
}

/// Batch cross-sectional post-processing over many `FactorValueRecord`s sharing
/// a single cached MV / PIT-industry context (`AF-074`).
#[allow(clippy::too_many_arguments)]
pub fn postprocess_factors_many(
    lab: &mut AlfarsLab,
    factors: &[(String, &FactorValueRecord)],
    cfg: &PostprocessConfig,
    cutoff: Option<Timestamp>,
    max_bytes: u64,
    max_threads: Option<usize>,
    cache_dir: Option<&Path>,
) -> Result<Vec<(String, FactorValueRecord)>, LabError> {
    postprocess_factors_many_with_extras(
        lab,
        factors,
        cfg,
        &[],
        None,
        cutoff,
        max_bytes,
        max_threads,
        cache_dir,
    )
}

/// Batch cross-sectional post-processing over many `FactorValueRecord`s with
/// custom continuous covariates (`extra_covariates`) and an optional dynamic PIT
/// mask (`extra_mask`) (`AF-074`).
///
/// - **Phase 1 (sequential on `&mut AlfarsLab`)**: validates `effective_cutoff <= lab.cutoff`
///   and calls `load_or_cache_context` ONCE across the entire batch.
/// - **Phase 2 (parallel, zero `&mut AlfarsLab` contention)**: evaluates every factor's
///   cross-sectional post-processing across dates using the shared cached context, reusing
///   the exact $O(N \cdot k^2)$ FWL Gram-Schmidt basis across factors that share an identical
///   active mask on date `t` while keeping heterogeneous NaN masks strictly isolated.
#[allow(clippy::too_many_arguments)]
pub fn postprocess_factors_many_with_extras(
    lab: &mut AlfarsLab,
    factors: &[(String, &FactorValueRecord)],
    cfg: &PostprocessConfig,
    extra_covariates: &[PostprocessCovariate],
    extra_mask: Option<&PostprocessMask>,
    cutoff: Option<Timestamp>,
    max_bytes: u64,
    max_threads: Option<usize>,
    cache_dir: Option<&Path>,
) -> Result<Vec<(String, FactorValueRecord)>, LabError> {
    lab.ensure_open()?;
    cfg.validate()?;
    if max_bytes == 0 {
        return Err(LabError::ResourceLimit {
            detail: "postprocess max_bytes must be positive".into(),
        });
    }

    // Strict OOS cutoff enforcement: effective_cutoff must never exceed lab.cutoff.
    let lab_cutoff = lab.epoch_snapshot().map(|(ts, _)| ts);
    let research_cutoff = match (cutoff, lab_cutoff) {
        (Some(req_ts), Some(lab_ts)) => {
            if req_ts.micros() > lab_ts.micros() {
                return Err(LabError::Lookahead {
                    detail: format!(
                        "postprocess_factors_many cutoff ({}) exceeds lab.cutoff ({})",
                        req_ts.micros(),
                        lab_ts.micros()
                    ),
                });
            }
            req_ts
        }
        (Some(req_ts), None) => req_ts,
        (None, Some(lab_ts)) => lab_ts,
        (None, None) => {
            return Err(LabError::Lookahead {
                detail: "postprocess requires cutoff (call lab.set_cutoff(...) or pass cutoff=)"
                    .into(),
            });
        }
    };

    let Some((_, first_factor)) = factors.first() else {
        return Ok(Vec::new());
    };
    let dates = first_factor.dates();
    let instruments = first_factor.instruments();
    let n_dates = dates.len();
    let n_assets = instruments.len();
    if n_dates < 2 || n_assets == 0 {
        return Err(LabError::Internal(
            "postprocess_factors_many requires >= 2 dates and >= 1 instrument".into(),
        ));
    }
    let cells = n_dates
        .checked_mul(n_assets)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "postprocess D*N overflow".into(),
        })?;
    let last_date = dates.last().ok_or_else(|| {
        LabError::Internal("postprocess_factors_many requires non-empty dates".into())
    })?;
    let last_day_start = last_date
        .days()
        .checked_mul(86_400_000_000)
        .ok_or_else(|| LabError::Internal("postprocess date timestamp overflow".into()))?;
    if last_day_start >= research_cutoff.micros() {
        return Err(LabError::Lookahead {
            detail: "postprocess factor end date exceeds research cutoff".into(),
        });
    }

    for (name, factor) in factors {
        if factor.lag_sessions() != 1 {
            return Err(LabError::Internal(format!(
                "postprocess_factors_many factor {name:?} requires D1 lag_sessions == 1, got {}",
                factor.lag_sessions()
            )));
        }
        if factor.dates() != dates || factor.instruments() != instruments {
            return Err(LabError::Internal(format!(
                "postprocess_factors_many factor {name:?} grid mismatch with first factor"
            )));
        }
    }
    for cov in extra_covariates {
        if cov.lagged_values.len() != cells {
            return Err(LabError::Internal(format!(
                "postprocess covariate {:?} length {} != D*N ({cells})",
                cov.label,
                cov.lagged_values.len()
            )));
        }
    }
    if let Some(m) = extra_mask
        && m.lagged_active.len() != cells
    {
        return Err(LabError::Internal(format!(
            "postprocess mask {:?} length {} != D*N ({cells})",
            m.label,
            m.lagged_active.len()
        )));
    }

    // -----------------------------------------------------------------------
    // Phase 1 (sequential on &mut AlfarsLab): resolve symbols, check cache,
    // load/cache MV & PIT-industry context ONCE across the entire batch.
    // -----------------------------------------------------------------------
    let symbols = resolve_symbols(lab, instruments)?;
    let has_extras = !extra_covariates.is_empty() || extra_mask.is_some();
    let k_total = factors.len();
    let mut results: Vec<Option<FactorValueRecord>> = vec![None; k_total];
    let mut to_compute: Vec<(usize, Option<(std::path::PathBuf, String)>)> =
        Vec::with_capacity(k_total);
    let mut preloaded_ctx: Option<Arc<CachedPostprocessContext>> = None;
    let mut expected_mv_source_digest: Option<String> = None;
    let mut expected_pit_digest: Option<String> = None;

    if let Some(dir) = cache_dir
        && !has_extras
    {
        let pit_digest = if let Some(ind_spec) = cfg.industry {
            let prev_dates = dates.get(..n_dates - 1).ok_or_else(|| {
                LabError::Internal("postprocess_factors_many invalid dates slice".into())
            })?;
            Some(factor_cache::cached_pit_shenwan_source_digest(
                lab,
                prev_dates,
                research_cutoff,
                ind_spec,
            )?)
        } else {
            None
        };
        let mv_source = if let Some(mv_field) = cfg.mv_field() {
            factor_cache::compute_postprocess_mv_source_digest(
                lab,
                dates,
                instruments,
                mv_field,
                research_cutoff.micros(),
                max_threads,
            )?
        } else {
            None
        };
        let mv_identity = if cfg.mv_field().is_some() && mv_source.is_none() {
            let ctx = load_or_cache_context(
                lab,
                dates,
                instruments,
                &symbols,
                research_cutoff,
                cfg,
                None,
                pit_digest.as_deref(),
                max_bytes,
                max_threads,
            )?;
            let id = ctx.mv_panel_version.clone();
            preloaded_ctx = Some(ctx);
            id
        } else {
            mv_source.clone()
        };
        for (idx, (_, factor)) in factors.iter().enumerate() {
            let raw_content_id = factor_cache::factor_content_identity_digest(factor);
            let pp_key = factor_cache::compute_postprocess_cache_key(
                &raw_content_id,
                cfg,
                mv_identity.as_deref(),
                pit_digest.as_deref(),
                research_cutoff.micros(),
            )?;
            let pp_path = factor_cache::cache_file_path(dir, "pp", &pp_key);
            if pp_path.exists() {
                let mut live = lab
                    .data_env
                    .as_ref()
                    .map_or(0, |e| e.pool.retained_data_bytes())
                    .saturating_add(lab.retained_session_cache_bytes());
                if live >= max_bytes && lab.market_cache.is_some() {
                    lab.evict_market_cache();
                    live = lab
                        .data_env
                        .as_ref()
                        .map_or(0, |e| e.pool.retained_data_bytes())
                        .saturating_add(lab.retained_session_cache_bytes());
                }
                let rec = factor_cache::read_cached_factor(&pp_path, &pp_key, max_bytes, live)?;
                if let Some(slot) = results.get_mut(idx) {
                    *slot = Some(rec);
                }
            } else {
                to_compute.push((idx, Some((pp_path, pp_key))));
            }
        }
        expected_mv_source_digest = mv_source;
        expected_pit_digest = pit_digest;
    } else {
        for idx in 0..k_total {
            to_compute.push((idx, None));
        }
    }

    if to_compute.is_empty() {
        let mut out = Vec::with_capacity(k_total);
        for ((name, _), rec_opt) in factors.iter().zip(results) {
            let rec = rec_opt.ok_or_else(|| {
                LabError::Internal("postprocess_factors_many missing cached result".into())
            })?;
            out.push((name.clone(), rec));
        }
        return Ok(out);
    }

    let ctx = match preloaded_ctx {
        Some(ctx) => ctx,
        None => load_or_cache_context(
            lab,
            dates,
            instruments,
            &symbols,
            research_cutoff,
            cfg,
            expected_mv_source_digest.as_deref(),
            expected_pit_digest.as_deref(),
            max_bytes,
            max_threads,
        )?,
    };

    let m_compute = to_compute.len();
    let per_factor_output_bytes = (cells as u64)
        .checked_mul(
            (std::mem::size_of::<Option<f64>>() + std::mem::size_of::<Option<MissingReason>>())
                as u64,
        )
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "postprocess output memory accounting overflow".into(),
        })?;
    let total_output_bytes = per_factor_output_bytes
        .checked_mul(m_compute as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "postprocess batch output memory accounting overflow".into(),
        })?;
    let per_row_scratch = (n_assets as u64).saturating_mul(128).max(1);
    let mut retained = lab
        .data_env
        .as_ref()
        .map_or(0, |e| e.pool.retained_data_bytes())
        .saturating_add(lab.retained_session_cache_bytes());
    let mut needed_bytes = retained
        .saturating_add(total_output_bytes)
        .saturating_add(per_row_scratch)
        .saturating_add(POSTPROCESS_FIXED_SLACK_BYTES);
    if needed_bytes > max_bytes && lab.market_cache.is_some() {
        lab.evict_market_cache();
        retained = lab
            .data_env
            .as_ref()
            .map_or(0, |e| e.pool.retained_data_bytes())
            .saturating_add(lab.retained_session_cache_bytes());
        needed_bytes = retained
            .saturating_add(total_output_bytes)
            .saturating_add(per_row_scratch)
            .saturating_add(POSTPROCESS_FIXED_SLACK_BYTES);
    }
    if needed_bytes > max_bytes {
        return Err(LabError::ResourceLimit {
            detail: format!(
                "postprocess_factors_many requires {needed_bytes} bytes (retained {retained}, outputs {total_output_bytes}) > max_bytes ({max_bytes})"
            ),
        });
    }

    // -----------------------------------------------------------------------
    // Phase 2 (parallel across dates/factors, zero &mut AlfarsLab contention):
    // Evaluate all uncached factors against the shared `ctx`, sharing the
    // exact FWL basis on date `t` whenever factors share an identical active mask.
    // -----------------------------------------------------------------------
    let active_rows = n_dates - 1;
    let workers = Workers::resolve(max_threads, true)?
        .capped(active_rows.max(1))
        .count();
    let compute_panels: Vec<_> = to_compute
        .iter()
        .filter_map(|(orig_idx, _)| factors.get(*orig_idx).map(|(_, f)| f.panel()))
        .collect();

    let eval_one_date = |t: usize| -> Vec<PostprocessChunkOutput> {
        let off = t * n_assets;
        let mv_row = ctx
            .lagged_mv
            .as_deref()
            .and_then(|m| m.get(off..off + n_assets));
        let ind_row = ctx
            .lagged_industry
            .as_deref()
            .and_then(|m| m.get(off..off + n_assets));
        let mut cov_rows: Vec<&[f64]> = Vec::with_capacity(extra_covariates.len());
        for cov in extra_covariates {
            if let Some(slice) = cov.lagged_values.get(off..off + n_assets) {
                cov_rows.push(slice);
            }
        }
        let mask_row = extra_mask.and_then(|m| m.lagged_active.get(off..off + n_assets));
        let mut basis_cache: HashMap<Vec<usize>, FwlRowBasis> = HashMap::new();
        let mut row_outputs: Vec<PostprocessChunkOutput> = Vec::with_capacity(m_compute);
        for panel in &compute_panels {
            let mut row_v = vec![None; n_assets];
            let mut row_m = vec![None; n_assets];
            if let (Some(in_v), Some(in_m)) = (
                panel.values.get(off..off + n_assets),
                panel.missing.get(off..off + n_assets),
            ) {
                postprocess_cross_section_row_cached(
                    in_v,
                    in_m,
                    mv_row,
                    ind_row,
                    ctx.n_industries,
                    &cov_rows,
                    mask_row,
                    cfg,
                    Some(&mut basis_cache),
                    &mut row_v,
                    &mut row_m,
                );
            }
            row_outputs.push((row_v, row_m));
        }
        row_outputs
    };

    let per_date_outputs: Vec<Vec<PostprocessChunkOutput>> = if workers <= 1 || active_rows < 2 {
        (1..n_dates).map(eval_one_date).collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|e| LabError::Internal(format!("postprocess_factors_many pool: {e}")))?;
        pool.install(|| (1..n_dates).into_par_iter().map(eval_one_date).collect())
    };

    let mut label = cfg.canonical_label();
    if !extra_covariates.is_empty() {
        let cov_names: Vec<&str> = extra_covariates.iter().map(|c| c.label.as_str()).collect();
        label.push_str(&format!("+neu[{}]", cov_names.join(",")));
    }
    if let Some(m) = extra_mask {
        label.push_str(&format!("+mask[{}]", m.label));
    }

    let mut out_buffers: Vec<PostprocessChunkOutput> = compute_panels
        .iter()
        .map(|panel| {
            let mut out_v = vec![None; cells];
            let mut out_m = vec![None; cells];
            // Row 0 is the exact UpstreamLag row: copy verbatim.
            if let (Some(dst_v), Some(src_v)) =
                (out_v.get_mut(..n_assets), panel.values.get(..n_assets))
            {
                dst_v.clone_from_slice(src_v);
            }
            if let (Some(dst_m), Some(src_m)) =
                (out_m.get_mut(..n_assets), panel.missing.get(..n_assets))
            {
                dst_m.clone_from_slice(src_m);
            }
            (out_v, out_m)
        })
        .collect();

    for (r_idx, date_rows) in per_date_outputs.into_iter().enumerate() {
        let dst_off = (r_idx + 1) * n_assets;
        for ((out_v, out_m), (row_v, row_m)) in out_buffers.iter_mut().zip(date_rows) {
            if let Some(dst_v) = out_v.get_mut(dst_off..dst_off + n_assets) {
                dst_v.clone_from_slice(&row_v);
            }
            if let Some(dst_m) = out_m.get_mut(dst_off..dst_off + n_assets) {
                dst_m.clone_from_slice(&row_m);
            }
        }
    }

    for ((orig_idx, cache_target), (out_v, out_m)) in to_compute.into_iter().zip(out_buffers) {
        let (_, factor) = factors.get(orig_idx).ok_or_else(|| {
            LabError::Internal("postprocess_factors_many factor index out of range".into())
        })?;
        let record = factor
            .with_postprocessed_panel(out_v, out_m, label.clone())
            .map_err(|e| LabError::Internal(format!("postprocess record build: {e}")))?;
        if let Some((pp_path, pp_key)) = cache_target {
            let extra = serde_json::json!({
                "kind": "postprocess",
                "raw_factor_fingerprint": factor.deterministic_fingerprint(),
                "research_cutoff_micros": research_cutoff.micros(),
                "mv_panel_version": ctx.mv_panel_version,
                "mv_source_digest": ctx.mv_source_digest,
                "pit_shenwan_source_digest": ctx.pit_shenwan_source_digest,
            });
            factor_cache::write_cached_factor(&pp_path, &pp_key, &record, Some(extra))?;
        }
        if let Some(slot) = results.get_mut(orig_idx) {
            *slot = Some(record);
        }
    }

    let mut out = Vec::with_capacity(k_total);
    for ((name, _), rec_opt) in factors.iter().zip(results) {
        let rec = rec_opt.ok_or_else(|| {
            LabError::Internal("postprocess_factors_many missing computed result".into())
        })?;
        out.push((name.clone(), rec));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwl_ols_neutralization_and_zscore_achieve_machine_orthogonality() {
        // 30 assets across 3 industries (10 each) + 1 singleton industry + 1 missing industry + 1 NotInUniverse
        let n = 33;
        let mut mv = vec![0.0_f64; n];
        let mut ind = vec![-1_i16; n];
        let mut vals = vec![None; n];
        let mut miss = vec![None; n];

        for i in 0..30 {
            let g = (i / 10) as i16;
            ind[i] = g;
            mv[i] = (100.0 + (i as f64) * 37.0).powf(1.3);
            let log_mv = mv[i].ln();
            let ind_bias = match g {
                0 => -2.5,
                1 => 0.4,
                _ => 4.2,
            };
            let pure_alpha = ((i * 7 + 3) % 11) as f64 - 5.0;
            vals[i] = Some(ind_bias + 1.8 * log_mv + 0.3 * pure_alpha);
        }
        // Asset 30: singleton industry 3 (dropped under both Drop and OtherBucket)
        ind[30] = 3;
        mv[30] = 5000.0;
        vals[30] = Some(9.0);
        // Asset 31: missing industry (-1)
        ind[31] = -1;
        mv[31] = 3000.0;
        vals[31] = Some(5.0);
        // Asset 32: NotInUniverse (must preserve NotInUniverse)
        ind[32] = 0;
        mv[32] = 2000.0;
        vals[32] = None;
        miss[32] = Some(MissingReason::NotInUniverse);

        let cfg = PostprocessConfig {
            winsorize: Some(WinsorizeSpec::Sigma(3.0)),
            industry: Some(IndustrySpec::SwL1),
            size: Some(SizeSpec::CircMv),
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: Some(StandardizeSpec::ZScore),
        };
        let mut out_v = vec![None; n];
        let mut out_m = vec![None; n];
        postprocess_cross_section_row(
            &vals,
            &miss,
            Some(&mv),
            Some(&ind),
            4,
            &cfg,
            &mut out_v,
            &mut out_m,
        );

        // Singleton (30) and missing industry (31) dropped to Missing; NotInUniverse (32) preserved.
        assert!(out_v[30].is_none() && out_m[30] == Some(MissingReason::Missing));
        assert!(out_v[31].is_none() && out_m[31] == Some(MissingReason::Missing));
        assert!(out_v[32].is_none() && out_m[32] == Some(MissingReason::NotInUniverse));

        // F3: Under OtherBucket, singleton real industry (30) and singleton OTHER bucket (31)
        // must STILL be dropped to Missing (never emitted as artificial 0.0).
        let mut cfg_other = cfg.clone();
        cfg_other.missing_industry = MissingIndustryPolicy::OtherBucket;
        let mut other_v = vec![None; n];
        let mut other_m = vec![None; n];
        postprocess_cross_section_row(
            &vals,
            &miss,
            Some(&mv),
            Some(&ind),
            4,
            &cfg_other,
            &mut other_v,
            &mut other_m,
        );
        assert!(other_v[30].is_none() && other_m[30] == Some(MissingReason::Missing));
        assert!(other_v[31].is_none() && other_m[31] == Some(MissingReason::Missing));

        // All 30 valid assets have finite outputs with exact 0 mean, 1 std, 0 industry means, 0 size cov.
        let mut sum_all = 0.0;
        let mut sum_sq = 0.0;
        let mut cov_size = 0.0;
        for g in 0..3 {
            let mut g_sum = 0.0;
            for i in (g * 10)..((g + 1) * 10) {
                let v = out_v[i].expect("valid asset output");
                assert!(out_m[i].is_none());
                g_sum += v;
                sum_all += v;
                sum_sq += v * v;
                cov_size += v * mv[i].ln();
            }
            assert!(
                (g_sum / 10.0).abs() < 1e-12,
                "industry {g} mean residual not zero: {}",
                g_sum / 10.0
            );
        }
        assert!((sum_all / 30.0).abs() < 1e-12);
        let sd = (sum_sq / 29.0).sqrt();
        assert!((sd - 1.0).abs() < 1e-12);
        assert!(
            cov_size.abs() < 1e-11,
            "residual correlated with log_mv: {cov_size}"
        );
    }

    #[test]
    fn nonlinear_size_wls_and_winsor_standardize_variants_hold() {
        let n = 40;
        let mut mv = vec![0.0_f64; n];
        let mut ind = vec![0_i16; n];
        let mut vals = vec![None; n];
        let miss = vec![None; n];
        for i in 0..n {
            ind[i] = (i % 4) as i16;
            mv[i] = 50.0 + (i as f64 + 1.0).powf(2.2);
        }
        // Compute exact weighted-standardized z = (log_mv - mu_w) / sd_w so we verify both
        // weighted orthogonality to `z^3` on general signals and exact collapse on span(ind, lmv, z^3).
        let weights: Vec<f64> = mv.iter().map(|m| m.sqrt()).collect();
        let sum_w: f64 = weights.iter().sum();
        let lmv: Vec<f64> = mv.iter().map(|m| m.ln()).collect();
        let mu_w = lmv.iter().zip(&weights).map(|(&x, &w)| w * x).sum::<f64>() / sum_w;
        let sd_w = (lmv
            .iter()
            .zip(&weights)
            .map(|(&x, &w)| w * (x - mu_w).powi(2))
            .sum::<f64>()
            / sum_w)
            .sqrt();
        let z_cube: Vec<f64> = lmv.iter().map(|&x| ((x - mu_w) / sd_w).powi(3)).collect();

        for i in 0..n {
            let alpha = ((i * 11 + 5) % 13) as f64 - 6.0;
            vals[i] = Some(3.0 * (ind[i] as f64) + 2.0 * lmv[i] - 0.5 * z_cube[i] + 0.4 * alpha);
        }

        let cfg = PostprocessConfig {
            winsorize: None,
            industry: Some(IndustrySpec::SwL1),
            size: Some(SizeSpec::CircMvNl),
            weights: RegressWeightSpec::SqrtMv,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: None,
        };
        let mut out_v = vec![None; n];
        let mut out_m = vec![None; n];
        postprocess_cross_section_row(
            &vals,
            &miss,
            Some(&mv),
            Some(&ind),
            4,
            &cfg,
            &mut out_v,
            &mut out_m,
        );
        // Verify exact weighted orthogonality against industry dummies, log_mv, and z^3.
        for g in 0..4 {
            let w_sum: f64 = (0..n)
                .filter(|&i| ind[i] == g)
                .map(|i| weights[i] * out_v[i].unwrap())
                .sum();
            assert!(
                w_sum.abs() < 1e-10,
                "WLS industry {g} weighted residual = {w_sum}"
            );
        }
        let w_cov_x1: f64 = (0..n)
            .map(|i| weights[i] * lmv[i] * out_v[i].unwrap())
            .sum();
        assert!(
            w_cov_x1.abs() < 1e-9,
            "WLS log_mv weighted residual = {w_cov_x1}"
        );
        let w_cov_x2: f64 = (0..n)
            .map(|i| weights[i] * z_cube[i] * out_v[i].unwrap())
            .sum();
        assert!(
            w_cov_x2.abs() < 1e-9,
            "WLS z^3 weighted residual = {w_cov_x2}"
        );

        // F2: Collinear input lying strictly in span(ind, log_mv) must produce exact 0.0
        // across ZScore, Rank, AND RankGauss (never stretching ~1e-16 rounding noise).
        let collinear: Vec<Option<f64>> = (0..n)
            .map(|i| Some(1.7 * lmv[i] + 0.3 - 2.0 * (ind[i] as f64)))
            .collect();
        for std_mode in [
            StandardizeSpec::ZScore,
            StandardizeSpec::Rank,
            StandardizeSpec::RankGauss,
        ] {
            let c_cfg = PostprocessConfig {
                winsorize: None,
                industry: Some(IndustrySpec::SwL1),
                size: Some(SizeSpec::CircMv),
                weights: RegressWeightSpec::Ols,
                missing_industry: MissingIndustryPolicy::Drop,
                standardize: Some(std_mode),
            };
            let mut cv = vec![None; n];
            let mut cm = vec![None; n];
            postprocess_cross_section_row(
                &collinear,
                &miss,
                Some(&mv),
                Some(&ind),
                4,
                &c_cfg,
                &mut cv,
                &mut cm,
            );
            for (i, v) in cv.iter().enumerate() {
                assert_eq!(
                    v.unwrap(),
                    0.0,
                    "F2 {std_mode:?} amplified rounding noise at i={i}: {v:?}"
                );
            }
        }

        // Pure ±3σ winsorization clamps extreme outlier without moving interior points
        let mut spike_vals: Vec<Option<f64>> = (0..25).map(|i| Some(i as f64)).collect();
        spike_vals[24] = Some(1000.0);
        let spike_miss = vec![None; 25];
        let w_cfg = PostprocessConfig {
            winsorize: Some(WinsorizeSpec::Sigma(3.0)),
            industry: None,
            size: None,
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: None,
        };
        let mut sv = vec![None; 25];
        let mut sm = vec![None; 25];
        postprocess_cross_section_row(
            &spike_vals,
            &spike_miss,
            None,
            None,
            0,
            &w_cfg,
            &mut sv,
            &mut sm,
        );
        assert!(
            sv[24].unwrap() < 700.0,
            "3-sigma clamp must pull down 1000.0 outlier"
        );
        assert!((sv[12].unwrap() - 12.0).abs() < 1e-12);

        // RankGauss maps symmetric input symmetrically around 0
        let rg_cfg = PostprocessConfig {
            winsorize: None,
            industry: None,
            size: None,
            weights: RegressWeightSpec::Ols,
            missing_industry: MissingIndustryPolicy::Drop,
            standardize: Some(StandardizeSpec::RankGauss),
        };
        let mut rv = vec![None; 25];
        let mut rm = vec![None; 25];
        postprocess_cross_section_row(
            &spike_vals,
            &spike_miss,
            None,
            None,
            0,
            &rg_cfg,
            &mut rv,
            &mut rm,
        );
        assert!(rv[12].unwrap().abs() < 1e-12, "median of odd n maps to 0.0");
        assert!(
            (rv[0].unwrap() + rv[24].unwrap()).abs() < 1e-9,
            "RankGauss symmetric tails"
        );
    }
}

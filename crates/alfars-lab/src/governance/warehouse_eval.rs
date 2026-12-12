//! Declarative FactorWarehouse window clamping (`LabWindowGuard`), hygiene &
//! truncation checks, alpha quantile evaluation, and Markdown/HTML catalog
//! report rendering.

use std::collections::HashMap;

use chrono::{Datelike, NaiveDate};

use alfars_core::time::{Date, DateRange, Frequency, ResearchCutoff, Timestamp, TradingDate};
use alfars_executor::FeeSchedule;
use alfars_warehouse::declarative::{
    DeclarativeCandidateInput, DeclarativeFactorPage, DeclarativeFactorRecord,
    DeclarativeLifecycle, DeclarativeOosVerdict, DeclarativeWarehouseConfig, FactorRole,
};

use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::execution::t2_weights::{
    ExplicitExecution, ExplicitRebalance, QuantileBacktestRequest, run_quantile_backtest,
};
use crate::factors::matrix::{FactorMatrixCandidate, FactorMatrixRequest, run_factor_matrix};
use crate::session::AlfarsLab;

pub(super) fn validate_iso_date(raw: &str, field: &str) -> Result<NaiveDate, LabError> {
    NaiveDate::parse_from_str(raw.trim(), "%Y-%m-%d").map_err(|e| {
        LabError::Internal(format!(
            "FactorWarehouse invalid {field} date {raw:?} (expected YYYY-MM-DD): {e}"
        ))
    })
}

pub(super) fn naive_to_date(nd: NaiveDate) -> Result<Date, LabError> {
    Date::from_civil(nd.year(), nd.month() as u8, nd.day() as u8)
        .ok_or_else(|| LabError::Internal(format!("invalid civil date {nd}")))
}

pub(super) fn date_to_iso(d: Date) -> String {
    NaiveDate::try_from(d)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", d.days()))
}

pub(super) fn end_of_day_timestamp(d: Date) -> Result<Timestamp, LabError> {
    let micros = u64::from(d.days() + 1)
        .checked_mul(86_400_000_000)
        .ok_or_else(|| LabError::Internal("cutoff timestamp overflow".into()))?;
    Ok(Timestamp::from_micros(micros))
}

/// RAII scope guard that temporarily clamps `lab.cutoff` and `lab.data_range`
/// (clearing session caches on both entry and exit) and unconditionally restores
/// original bounds on drop — even across panics/unwinds.
pub(super) struct LabWindowGuard<'a> {
    pub(super) lab: &'a mut AlfarsLab,
    orig_cutoff: Option<Timestamp>,
    orig_data_range: Option<DateRange>,
}

impl<'a> LabWindowGuard<'a> {
    pub(super) fn clamp_to(
        lab: &'a mut AlfarsLab,
        end_date: Date,
        fallback_start: Date,
    ) -> Result<Self, LabError> {
        let orig_cutoff = lab.epoch_snapshot().map(|(ts, _)| ts);
        let orig_data_range = lab.data_range();
        let end_ts = end_of_day_timestamp(end_date)?;
        let clamped_cutoff = match orig_cutoff {
            Some(c) if c < end_ts => Some(c),
            _ => Some(end_ts),
        };
        let clamped_start = orig_data_range.map_or(fallback_start, |dr| dr.start().min(end_date));
        let clamped_range = DateRange::new(clamped_start, end_date)
            .or_else(|| DateRange::new(end_date, end_date))
            .ok_or_else(|| LabError::Internal("invalid clamped DateRange".into()))?;
        lab.set_cutoff_raw_internal(clamped_cutoff);
        lab.set_data_range_raw_internal(Some(clamped_range));
        Ok(Self {
            lab,
            orig_cutoff,
            orig_data_range,
        })
    }
}

impl Drop for LabWindowGuard<'_> {
    fn drop(&mut self) {
        self.lab.set_cutoff_raw_internal(self.orig_cutoff);
        self.lab.set_data_range_raw_internal(self.orig_data_range);
    }
}

pub(super) fn resolve_and_enforce_train_window(
    lab: &AlfarsLab,
    explicit_window: Option<&(String, String)>,
    train_end: Option<&str>,
    lab_cutoff: Option<NaiveDate>,
    is_val_max_date: Option<&str>,
) -> Result<(String, String), LabError> {
    let max_val_nd = match is_val_max_date {
        Some(raw) => Some(validate_iso_date(raw, "is_val_max_date")?),
        None => None,
    };
    let train_end_nd = match train_end {
        Some(raw) => Some(validate_iso_date(raw, "train_end")?),
        None => None,
    };

    // Fail-closed: if lab.cutoff itself exceeds is_val_max_date, forbid warehouse admission writes!
    if let (Some(lc), Some(mv)) = (lab_cutoff, max_val_nd)
        && lc > mv
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "OOS firewall: lab.cutoff ({lc}) exceeds FactorWarehouse is_val_max_date ({mv}); \
                 factor admission must run strictly on Train-only labs"
            ),
        });
    }

    let (start_nd, end_nd) = if let Some((s, e)) = explicit_window {
        (
            validate_iso_date(s, "window[0]")?,
            validate_iso_date(e, "window[1]")?,
        )
    } else if let Some(dr) = lab.data_range() {
        let s = NaiveDate::try_from(dr.start())
            .map_err(|e| LabError::Internal(format!("invalid data_range start: {e}")))?;
        let mut e = NaiveDate::try_from(dr.end())
            .map_err(|e| LabError::Internal(format!("invalid data_range end: {e}")))?;
        if let Some(te) = train_end_nd
            && e > te
        {
            e = te;
        }
        if let Some(lc) = lab_cutoff
            && e > lc
        {
            e = lc;
        }
        if let Some(mv) = max_val_nd
            && e > mv
        {
            e = mv;
        }
        (s, e)
    } else {
        return Err(LabError::Internal(
            "FactorWarehouse test_batch requires window=(start, end) or an active lab data_range"
                .into(),
        ));
    };

    if start_nd > end_nd {
        return Err(LabError::Internal(format!(
            "FactorWarehouse eval window start ({start_nd}) must be <= end ({end_nd})"
        )));
    }
    if let Some(te) = train_end_nd
        && end_nd > te
    {
        return Err(LabError::Lookahead {
            detail: format!("OOS firewall: eval_window end ({end_nd}) exceeds train_end ({te})"),
        });
    }
    if let Some(lc) = lab_cutoff
        && end_nd > lc
    {
        return Err(LabError::Lookahead {
            detail: format!("OOS firewall: eval_window end ({end_nd}) exceeds lab.cutoff ({lc})"),
        });
    }
    if let Some(mv) = max_val_nd
        && end_nd > mv
    {
        return Err(LabError::Lookahead {
            detail: format!(
                "OOS firewall: eval_window end ({end_nd}) exceeds FactorWarehouse is_val_max_date ({mv})"
            ),
        });
    }
    Ok((
        start_nd.format("%Y-%m-%d").to_string(),
        end_nd.format("%Y-%m-%d").to_string(),
    ))
}

/// Causally snap a validated Train-only window end date strictly downward to the
/// latest bound-calendar trading session in `[win_start, raw_win_end]` admitted by
/// `cutoff_ts` (`AF-110`, matching `AF-041` semantics).
///
/// Must only be called after `resolve_and_enforce_train_window` has verified the
/// fail-closed OOS firewall (`raw_win_end <= min(train_end, lab.cutoff, is_val_max_date)`).
/// Fails cleanly if no admitted trading sessions exist within `[win_start, raw_win_end]`.
pub(super) fn snap_window_end_to_trading_session(
    lab: &AlfarsLab,
    win_start: Date,
    raw_win_end: Date,
    cutoff_ts: Timestamp,
) -> Result<Date, LabError> {
    let Some(env) = lab.data_env() else {
        return Ok(raw_win_end);
    };
    let Ok(calendar) = env.env.bound_calendar() else {
        return Ok(raw_win_end);
    };
    let Some(range) = DateRange::new(win_start, raw_win_end) else {
        return Err(LabError::Internal(format!(
            "FactorWarehouse eval window start ({}) must be <= end ({})",
            date_to_iso(win_start),
            date_to_iso(raw_win_end),
        )));
    };
    let trading_days = calendar.semantics().trading_days_in(range);
    if trading_days.is_empty() {
        return Err(LabError::Internal(format!(
            "FactorWarehouse eval window ({}, {}) contains no trading sessions",
            date_to_iso(win_start),
            date_to_iso(raw_win_end),
        )));
    }
    let cutoff_as_of = Timestamp::from_micros(cutoff_ts.micros().saturating_sub(1));
    let as_of_day = calendar
        .semantics()
        .trading_date_of(cutoff_as_of)
        .map_err(|error| LabError::Internal(format!("FactorWarehouse cutoff lookup: {error}")))?;
    let cutoff_rc = ResearchCutoff::at(cutoff_ts);
    let snapped_td = trading_days
        .iter()
        .copied()
        .rev()
        .find(|td| *td <= as_of_day && cutoff_rc.admits_research_date(*td))
        .ok_or_else(|| {
            LabError::Internal(format!(
                "FactorWarehouse eval window ({}, {}) contains no trading sessions admitted on or before cutoff",
                date_to_iso(win_start),
                date_to_iso(raw_win_end),
            ))
        })?;
    Date::try_from(snapped_td)
        .map_err(|e| LabError::Internal(format!("snapped trading date out of range: {e}")))
}

pub(super) fn compute_window_hygiene(
    rec: &FactorValueRecord,
    win_start: Date,
    win_end: Date,
) -> (f64, f64) {
    let dates = rec.dates();
    let n_inst = rec.instruments().len();
    if dates.is_empty() || n_inst == 0 {
        return (0.0, 0.0);
    }
    let values = rec.values();
    let missing = rec.missing();

    let mut total_window_days = 0usize;
    let mut covered_days = 0usize;
    let mut active_cells = 0usize;
    let mut finite_cells = 0usize;

    let win_start_td = TradingDate::from(win_start);
    let win_end_td = TradingDate::from(win_end);
    for (t, &td) in dates.iter().enumerate() {
        if td < win_start_td || td > win_end_td {
            continue;
        }
        total_window_days += 1;
        let row_off = t * n_inst;
        let mut row_has_valid = false;
        for i in 0..n_inst {
            let idx = row_off + i;
            let is_out = missing
                .get(idx)
                .and_then(|m| m.as_deref())
                .is_some_and(|s| s == "NotInUniverse");
            if is_out {
                continue;
            }
            active_cells += 1;
            if let Some(Some(v)) = values.get(idx)
                && v.is_finite()
            {
                finite_cells += 1;
                row_has_valid = true;
            }
        }
        if row_has_valid {
            covered_days += 1;
        }
    }

    let coverage = if total_window_days > 0 {
        (covered_days as f64) / (total_window_days as f64)
    } else {
        0.0
    };
    let finite_ratio = if active_cells > 0 {
        (finite_cells as f64) / (active_cells as f64)
    } else {
        0.0
    };
    (coverage, finite_ratio)
}

#[allow(
    clippy::too_many_arguments,
    reason = "declarative warehouse truncation audit and alpha quantile evaluation bind lab session, candidate, and window specs"
)]
pub(super) fn run_internal_cutoff_truncation_check(
    lab: &mut AlfarsLab,
    cand: &DeclarativeCandidateInput,
    mask_opt: Option<&str>,
    full_rec: &FactorValueRecord,
    win_start: Date,
    win_end: Date,
    eff_bytes: u64,
    eff_threads: Option<usize>,
) -> Result<f64, LabError> {
    let win_start_td = TradingDate::from(win_start);
    let win_end_td = TradingDate::from(win_end);
    let window_dates: Vec<Date> = full_rec
        .dates()
        .iter()
        .copied()
        .filter(|&td| td >= win_start_td && td <= win_end_td)
        .filter_map(|td| Date::try_from(td).ok())
        .collect();
    // B2: fail closed on degenerate < 2-day windows rather than falsely passing tol=0.0.
    if window_dates.len() < 2 {
        return Ok(f64::INFINITY);
    }
    let mid_idx = window_dates.len() / 2;
    let Some(&t_mid) = window_dates.get(mid_idx.saturating_sub(1)) else {
        return Ok(f64::INFINITY);
    };

    let mat_cand = FactorMatrixCandidate {
        key: "trunc_probe".to_string(),
        aliases: Vec::new(),
        name: cand.name.clone(),
        expression: cand.expression.clone(),
        direction: cand.direction.clone(),
        class: None,
        factor_id: None,
    };
    let cand_slice = [mat_cand];
    let mat_req = FactorMatrixRequest {
        universe: None,
        mask: mask_opt,
        frequency: Frequency::D1,
        market: "CN",
        candidates: &cand_slice,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: None,
        caller_retained_bytes: 0,
    };
    let mut trunc_records: Vec<FactorValueRecord> = Vec::with_capacity(1);
    let eval_res = {
        // B3: RAII guard clamps cutoff & data_range to t_mid and restores + clears caches on drop.
        let clamped = LabWindowGuard::clamp_to(lab, t_mid, win_start)?;
        run_factor_matrix(clamped.lab, &mat_req, &mut |val| {
            trunc_records.push(val.record);
            Ok(())
        })
    };

    eval_res?;
    let Some(trunc_rec) = trunc_records.pop() else {
        return Ok(f64::INFINITY);
    };

    // Map instruments and dates to compare every (date <= t_mid, instrument) bit-for-bit.
    let full_inst_pos: HashMap<_, usize> = full_rec
        .instruments()
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect();
    let full_date_pos: HashMap<TradingDate, usize> = full_rec
        .dates()
        .iter()
        .enumerate()
        .map(|(t, &td)| (td, t))
        .collect();

    let full_n_inst = full_rec.instruments().len();
    let trunc_n_inst = trunc_rec.instruments().len();
    let full_vals = full_rec.values();
    let trunc_vals = trunc_rec.values();

    let t_mid_td = TradingDate::from(t_mid);
    let mut max_diff = 0.0_f64;
    for (t_tr, &td) in trunc_rec.dates().iter().enumerate() {
        if td > t_mid_td {
            continue;
        }
        let Some(&t_full) = full_date_pos.get(&td) else {
            return Ok(f64::INFINITY);
        };
        for (i_tr, inst) in trunc_rec.instruments().iter().enumerate() {
            let Some(&i_full) = full_inst_pos.get(inst) else {
                return Ok(f64::INFINITY);
            };
            let v_tr = trunc_vals
                .get(t_tr * trunc_n_inst + i_tr)
                .and_then(|opt| *opt)
                .unwrap_or(f64::NAN);
            let v_full = full_vals
                .get(t_full * full_n_inst + i_full)
                .and_then(|opt| *opt)
                .unwrap_or(f64::NAN);
            if v_tr.is_nan() && v_full.is_nan() {
                continue;
            }
            if !v_tr.is_finite() || !v_full.is_finite() {
                return Ok(f64::INFINITY);
            }
            let diff = (v_tr - v_full).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
    }
    Ok(max_diff)
}

#[allow(
    clippy::too_many_arguments,
    reason = "declarative warehouse truncation audit and alpha quantile evaluation bind lab session, candidate, and window specs"
)]
pub(super) fn run_alpha_quantile_eval(
    lab: &mut AlfarsLab,
    rec: &FactorValueRecord,
    win_start: Date,
    win_end: Date,
    win_end_ts: Timestamp,
    groups: usize,
    ic_horizon: usize,
    ic_horizons: &[usize],
    execution: ExplicitExecution,
    eff_bytes: u64,
    eff_threads: Option<usize>,
) -> Result<crate::execution::t2_weights::QuantileBacktestReport, LabError> {
    let dates = rec.dates().to_vec();
    let instruments = rec.instruments().to_vec();
    let symbols = crate::execution::t2_weights::resolve_symbols(lab, &instruments)?;

    // Restrict dates strictly to <= win_end so quantile backtest never peeks past eval_window.
    let n_inst = instruments.len();
    let win_end_td = TradingDate::from(win_end);
    let keep_indices: Vec<usize> = dates
        .iter()
        .enumerate()
        .filter(|&(_, &td)| td <= win_end_td)
        .map(|(t, _)| t)
        .collect();
    if keep_indices.len() < 2 {
        return Err(LabError::Internal(
            "insufficient trading dates inside eval_window for quantile backtest".into(),
        ));
    }

    let src_vals = rec.values();
    let src_missing = rec.missing();
    let has_outside = src_missing
        .iter()
        .any(|m| m.as_deref() == Some("NotInUniverse"));

    let mut sliced_dates = Vec::with_capacity(keep_indices.len());
    let mut sliced_vals = Vec::with_capacity(keep_indices.len() * n_inst);
    let mut sliced_valid = Vec::with_capacity(keep_indices.len() * n_inst);
    let mut sliced_outside = if has_outside {
        Some(Vec::with_capacity(keep_indices.len() * n_inst))
    } else {
        None
    };

    for &t in &keep_indices {
        if let Some(&dt) = dates.get(t) {
            sliced_dates.push(dt);
        }
        let start = t * n_inst;
        for i in 0..n_inst {
            let idx = start + i;
            let opt_v = src_vals.get(idx).and_then(|opt| *opt);
            match opt_v {
                Some(v) if v.is_finite() => {
                    sliced_vals.push(v);
                    sliced_valid.push(true);
                }
                _ => {
                    sliced_vals.push(f64::NAN);
                    sliced_valid.push(false);
                }
            }
            if let Some(dst) = sliced_outside.as_mut() {
                let is_out = src_missing
                    .get(idx)
                    .and_then(|m| m.as_deref())
                    .is_some_and(|s| s == "NotInUniverse");
                dst.push(is_out);
            }
        }
    }

    let win_start_td = TradingDate::from(win_start);
    let warmup = sliced_dates
        .iter()
        .position(|&td| td >= win_start_td)
        .unwrap_or(1)
        .max(1);

    let req = QuantileBacktestRequest {
        dates: sliced_dates,
        instruments,
        symbols,
        values: sliced_vals,
        valid_mask: sliced_valid,
        groups,
        rebalance_every: 1,
        warmup,
        auto_warmup: false,
        research_cutoff: win_end_ts,
        booksize: 1_000_000.0,
        cost: alfars_executor::MatrixCostDecl {
            buy_fee: 0.0005,
            sell_fee: 0.0005,
            buy_slippage: 0.0,
            sell_slippage: 0.0,
        },
        fee_schedule: FeeSchedule::Constant,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
        cache_dir: None,
        ignore_tradability: true,
        execution,
        rebalance: ExplicitRebalance::Daily,
        outside_participation: sliced_outside,
        include_reverse_ls: false,
        oos_start: None,
        ic_horizon,
        ic_horizons: if ic_horizons.is_empty() {
            None
        } else {
            Some(ic_horizons.to_vec())
        },
        ic_only: false,
        return_series: true,
        role_thresholds: crate::execution::t2_weights::RoleThresholds::default(),
        mr_bootstrap_reps: 0,
        mr_block_len: 5.0,
        mr_seed: 42,
        factor_name: None,
        min_obs_policy: crate::execution::t2_weights::QuantileMinObsPolicy::Raise,
    };
    run_quantile_backtest(lab, &req)
}

fn fmt_opt_f64(val: Option<f64>, digits: usize) -> String {
    match val {
        Some(v) if v.is_finite() => format!("{v:.digits$}"),
        _ => "—".to_string(),
    }
}

fn html_escape(raw: &str) -> String {
    raw.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn push_line(buf: &mut String, line: &str) {
    buf.push_str(line);
    buf.push('\n');
}

/// Render a read-only Train-only Markdown catalog (admitted alpha, admitted context, graveyard).
pub fn render_catalog_markdown(
    config: &DeclarativeWarehouseConfig,
    page: &DeclarativeFactorPage,
    include_graveyard: bool,
    title: Option<&str>,
) -> String {
    let mut md = String::new();
    let heading = match title.map(str::trim).filter(|s| !s.is_empty()) {
        Some(custom) => format!("# {custom}"),
        None => format!("# FactorWarehouse Catalog (`{}`)", config.asset_class),
    };
    push_line(&mut md, &heading);
    md.push('\n');
    push_line(
        &mut md,
        &format!(
            "- **Scope**: Train-only (OOS/Val/Test returns excluded) | **is_val_max_date**: `{}`",
            config.is_val_max_date.as_deref().unwrap_or("unset")
        ),
    );
    push_line(
        &mut md,
        &format!(
            "- **Policy**: FDR=`{}` (`alpha={:.3}`), `minimum_effect={:.4}`, `min_monotonicity={:.2}`, `M_cum={}`",
            config.fdr_method,
            config.fdr_alpha,
            config.minimum_effect,
            config.min_monotonicity,
            page.m_cum
        ),
    );
    md.push('\n');

    let alpha_admitted: Vec<&DeclarativeFactorRecord> = page
        .records
        .iter()
        .filter(|r| r.role == FactorRole::Alpha && r.lifecycle == DeclarativeLifecycle::Registered)
        .collect();
    let context_admitted: Vec<&DeclarativeFactorRecord> = page
        .records
        .iter()
        .filter(|r| {
            r.role == FactorRole::Context && r.lifecycle == DeclarativeLifecycle::Registered
        })
        .collect();
    let graveyard: Vec<&DeclarativeFactorRecord> = page
        .records
        .iter()
        .filter(|r| r.lifecycle == DeclarativeLifecycle::Rejected)
        .collect();

    push_line(
        &mut md,
        &format!("## Admitted Alpha Factors ({})", alpha_admitted.len()),
    );
    md.push('\n');
    push_line(
        &mut md,
        "| Name | Release ID | Mean IC | HAC t | q-value | Mono | Coverage | Trunc Diff | OOS |",
    );
    push_line(&mut md, "|---|---|---:|---:|---:|---:|---:|---:|---|");
    for r in &alpha_admitted {
        let short_id: String = r.release_id.chars().take(12).collect();
        push_line(
            &mut md,
            &format!(
                "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} |",
                r.display_name,
                short_id,
                fmt_opt_f64(r.mean_ic, 4),
                fmt_opt_f64(r.hac_t, 2),
                fmt_opt_f64(r.adjusted_q_value, 4),
                fmt_opt_f64(r.monotonicity, 2),
                fmt_opt_f64(r.coverage, 3),
                fmt_opt_f64(r.truncation_max_diff, 1),
                r.out_of_sample_verdict
                    .map_or("—", DeclarativeOosVerdict::as_str),
            ),
        );
    }
    md.push('\n');

    push_line(
        &mut md,
        &format!("## Admitted Context Features ({})", context_admitted.len()),
    );
    md.push('\n');
    push_line(
        &mut md,
        "| Name | Release ID | Coverage | Finite Ratio | Trunc Diff | Aliases |",
    );
    push_line(&mut md, "|---|---|---:|---:|---:|---:|");
    for r in &context_admitted {
        let short_id: String = r.release_id.chars().take(12).collect();
        push_line(
            &mut md,
            &format!(
                "| `{}` | `{}` | {} | {} | {} | {} |",
                r.display_name,
                short_id,
                fmt_opt_f64(r.coverage, 3),
                fmt_opt_f64(r.finite_ratio, 3),
                fmt_opt_f64(r.truncation_max_diff, 1),
                r.alias_count,
            ),
        );
    }

    if include_graveyard {
        md.push('\n');
        push_line(
            &mut md,
            &format!("## Falsified Graveyard ({})", graveyard.len()),
        );
        md.push('\n');
        push_line(&mut md, "| Name | Role | Mean IC | q-value | Rejections |");
        push_line(&mut md, "|---|---|---:|---:|---|");
        for r in &graveyard {
            push_line(
                &mut md,
                &format!(
                    "| `{}` | `{}` | {} | {} | `{}` |",
                    r.display_name,
                    r.role.as_str(),
                    fmt_opt_f64(r.mean_ic, 4),
                    fmt_opt_f64(r.adjusted_q_value, 4),
                    r.admission_rejections.join(", "),
                ),
            );
        }
    }
    md
}

/// Render a read-only Train-only static HTML catalog report.
pub fn render_catalog_html(
    config: &DeclarativeWarehouseConfig,
    page: &DeclarativeFactorPage,
    include_graveyard: bool,
    title: Option<&str>,
) -> String {
    let custom = title.map(str::trim).filter(|s| !s.is_empty());
    let title_text = match custom {
        Some(t) => html_escape(t),
        None => format!(
            "FactorWarehouse Catalog — {}",
            html_escape(&config.asset_class)
        ),
    };
    let h1_text = match custom {
        Some(t) => html_escape(t),
        None => format!(
            "FactorWarehouse Catalog ({})",
            html_escape(&config.asset_class)
        ),
    };
    let mut html = String::new();
    push_line(
        &mut html,
        "<!doctype html><html><head><meta charset=\"utf-8\">",
    );
    push_line(&mut html, &format!("<title>{title_text}</title>"));
    push_line(
        &mut html,
        "<style>body{font-family:system-ui,sans-serif;margin:24px}table{border-collapse:collapse;width:100%;margin-bottom:24px}th,td{border:1px solid #ddd;padding:6px 10px;text-align:left}th{background:#f4f6f8}</style>",
    );
    push_line(&mut html, "</head><body>");
    push_line(&mut html, &format!("<h1>{h1_text}</h1>"));
    push_line(
        &mut html,
        &format!(
            "<p><strong>Train-only</strong> | is_val_max_date: <code>{}</code> | FDR: <code>{}</code> (alpha={:.3}) | M_cum: <strong>{}</strong></p>",
            html_escape(config.is_val_max_date.as_deref().unwrap_or("unset")),
            html_escape(&config.fdr_method),
            config.fdr_alpha,
            page.m_cum,
        ),
    );

    let mut sections: Vec<(&str, Vec<&DeclarativeFactorRecord>)> = vec![
        (
            "Admitted Alpha Factors",
            page.records
                .iter()
                .filter(|r| {
                    r.role == FactorRole::Alpha && r.lifecycle == DeclarativeLifecycle::Registered
                })
                .collect(),
        ),
        (
            "Admitted Context Features",
            page.records
                .iter()
                .filter(|r| {
                    r.role == FactorRole::Context && r.lifecycle == DeclarativeLifecycle::Registered
                })
                .collect(),
        ),
    ];
    if include_graveyard {
        sections.push((
            "Falsified Graveyard",
            page.records
                .iter()
                .filter(|r| r.lifecycle == DeclarativeLifecycle::Rejected)
                .collect(),
        ));
    }

    for (title, rows) in sections {
        push_line(
            &mut html,
            &format!("<h2>{} ({})</h2>", html_escape(title), rows.len()),
        );
        push_line(
            &mut html,
            "<table><thead><tr><th>Name</th><th>Role</th><th>Lifecycle</th><th>Mean IC</th><th>HAC t</th><th>q-value</th><th>Mono</th><th>Coverage</th><th>Trunc Diff</th><th>Rejections</th></tr></thead><tbody>",
        );
        for r in rows {
            push_line(
                &mut html,
                &format!(
                    "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td><code>{}</code></td></tr>",
                    html_escape(&r.display_name),
                    r.role.as_str(),
                    r.lifecycle.as_str(),
                    fmt_opt_f64(r.mean_ic, 4),
                    fmt_opt_f64(r.hac_t, 2),
                    fmt_opt_f64(r.adjusted_q_value, 4),
                    fmt_opt_f64(r.monotonicity, 2),
                    fmt_opt_f64(r.coverage, 3),
                    fmt_opt_f64(r.truncation_max_diff, 1),
                    html_escape(&r.admission_rejections.join(", ")),
                ),
            );
        }
        push_line(&mut html, "</tbody></table>");
    }
    push_line(&mut html, "</body></html>");
    html
}

/// Format a `Date` as ISO string (re-exported for helper callers).
pub fn format_date_iso(d: Date) -> String {
    date_to_iso(d)
}

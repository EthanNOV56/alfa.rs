//! `PipelineRunner` live prediction (`predict_live`), pseudo-production replay
//! (`run_pseudo_prod`), and physical in-memory truncation auditing
//! (`audit_truncation_table`).

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use chrono::NaiveDate;

use alfars_core::time::{Date, DateRange};
use alfars_data::panel::dataspec::{
    DataTable, InMemoryEnvOptions, TableSource, load_calendar_dates,
};

use super::execute::PipelineRunner;
use super::helpers::{
    RawMatrix, TruncationViolation, eval_universe_mask_raw, invalid_arg, naive_date_to_temporal,
    naive_window_to_date_range,
};
use super::live::{build_hoisted_live_context_pure, evaluate_live_step_from_hoisted};
use super::parity::{
    compare_aligned_matrices_detailed, compare_universe_matrices_detailed, update_per_key_max,
};
use super::pseudo_prod::run_pseudo_prod_pure;
use super::pseudo_types::{PseudoProdOutcome, PseudoProdRequest};
use super::types::{
    PipelineLiveOptions, PipelineRunOptions, TruncationAuditOutcome, TruncationTableAuditOptions,
    filter_table_by_date_bounds,
};
use crate::data::dataspec::{DirectLabOptions, cutoff_date_to_timestamp};
use crate::error::LabError;
use crate::pipeline::live_predict::{
    LivePredictionResult, UnknownInitialPolicy, resolve_live_as_of_index,
};
use crate::pipeline::spec::{PipelineSpec, TruncationAuditReport, TruncationAuditRow};
use crate::session::AlfarsLab;

impl PipelineRunner {
    /// Evaluate an unlagged (`lag_sessions = 0`) bar-`as_of <= cutoff` live prediction for
    /// `T+1 Open` execution directly in pure Rust (`AF-058`, `AF-092`..`AF-154`).
    ///
    /// Returns `(LivePredictionResult, warnings)` where `warnings` contains any non-fatal
    /// warning strings emitted when `unknown_initial_policy == UnknownInitialPolicy::Warn`.
    pub fn predict_live(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        opts: &PipelineLiveOptions,
    ) -> Result<(LivePredictionResult, Vec<String>), LabError> {
        let as_of_core: Option<Date> = match opts.as_of {
            None => None,
            Some(nd) => Some(naive_date_to_temporal(nd)?),
        };
        let fit_window_range: Option<DateRange> = match opts.fit_window {
            None => None,
            Some(fw) => Some(naive_window_to_date_range(fw, "fit_window")?),
        };

        let ctx = build_hoisted_live_context_pure(
            lab,
            spec,
            &opts.external_factors,
            opts.optimizer.clone(),
            opts.mask_override.clone(),
            opts.default_mask.as_deref(),
            opts.max_threads,
        )?;
        let (as_of_idx, as_of_str) = resolve_live_as_of_index(&ctx.dates, as_of_core, ctx.cutoff)?;

        let n_codes = ctx.codes.len();
        let mut warnings: Vec<String> = Vec::new();
        let cur_w_vec: Option<Vec<f64>> = if let Some(ref wmap) = opts.current_weights_by_symbol {
            let mut wv = vec![0.0_f64; n_codes];
            let sym_to_idx: HashMap<&str, usize> = ctx
                .codes
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect();
            let mut unknown: Vec<String> = Vec::new();
            for (ks, &fv) in wmap {
                if !fv.is_finite() {
                    return Err(invalid_arg(format!(
                        "predict_live current_weights[{ks:?}] must be finite (got {fv})"
                    )));
                }
                if let Some(&idx) = sym_to_idx.get(ks.trim()) {
                    if let Some(slot) = wv.get_mut(idx) {
                        *slot = fv;
                    }
                } else if fv.abs() > 1e-12 {
                    unknown.push(format!("{ks}={fv:.6}"));
                }
            }
            if !unknown.is_empty() {
                unknown.sort();
                let msg = format!(
                    "predict_live current_weights contains non-zero weight(s) for unknown symbol(s) not in axis: {} (pass unknown_initial_policy='warn' or 'ignore' to drop them)",
                    unknown.join(", ")
                );
                match opts.unknown_initial_policy {
                    UnknownInitialPolicy::Error => return Err(invalid_arg(msg)),
                    UnknownInitialPolicy::Warn => warnings.push(msg),
                    UnknownInitialPolicy::Ignore => {}
                }
            }
            Some(wv)
        } else if let Some(ref wv) = opts.current_weights_canonical {
            for &fv in wv {
                if !fv.is_finite() {
                    return Err(invalid_arg(format!(
                        "predict_live current_weights values must be finite (got {fv})"
                    )));
                }
            }
            if wv.len() == n_codes {
                let mut sorted_order: Vec<usize> = (0..n_codes).collect();
                sorted_order.sort_by(|&a, &b| ctx.codes.get(a).cmp(&ctx.codes.get(b)));
                let mut mapped = vec![0.0_f64; n_codes];
                for (&w_val, &raw_i) in wv.iter().zip(sorted_order.iter()) {
                    if let Some(slot) = mapped.get_mut(raw_i) {
                        *slot = w_val;
                    }
                }
                Some(mapped)
            } else {
                Some(wv.clone())
            }
        } else {
            None
        };

        let step = evaluate_live_step_from_hoisted(
            lab,
            &ctx,
            as_of_idx,
            &as_of_str,
            fit_window_range,
            cur_w_vec.as_deref(),
            opts.refit_mode,
            false,
        )?;
        Ok((step.pred, warnings))
    }

    /// Execute chronological day-by-day pseudo-production replay directly in pure Rust (`AF-102`).
    pub fn run_pseudo_prod(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        req: &PseudoProdRequest,
    ) -> Result<PseudoProdOutcome, LabError> {
        run_pseudo_prod_pure(lab, spec, req)
    }

    /// Physically truncate an in-memory `DataTable` at each date in `cutoffs`, re-run the
    /// complete pure-Rust `PipelineRunner::run` on both the full table and every physically
    /// truncated table, and certify element-wise invariance (`max_abs_diff <= tol`) (`AF-100`).
    pub fn audit_truncation_table(
        table: &DataTable,
        env_opts: &InMemoryEnvOptions,
        spec: &PipelineSpec,
        cutoffs: &[NaiveDate],
        tol: f64,
        opts: &TruncationTableAuditOptions,
    ) -> Result<TruncationAuditOutcome, LabError> {
        let audit_t0 = Instant::now();
        if cutoffs.is_empty() {
            return Err(invalid_arg(
                "audit_truncation_table requires at least one cutoff date",
            ));
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(invalid_arg(format!(
                "tol must be finite >= 0.0 (got {tol})"
            )));
        }

        // 1. Build full Lab from in-memory DataTable.
        let mut full_built = AlfarsLab::from_data_table(
            table.clone(),
            DirectLabOptions {
                env_opts: env_opts.clone(),
                data_range: None,
            },
        )?;
        let phys_date_col = opts
            .physical_date_col
            .clone()
            .unwrap_or_else(|| full_built.meta.physical_date_col.clone());
        let data_range = full_built.lab.data_range().ok_or_else(|| {
            invalid_arg("audit_truncation_table requires non-empty data_range on table")
        })?;
        let orig_start = NaiveDate::try_from(data_range.start())
            .map_err(|_| invalid_arg("audit_truncation_table data_range start out of range"))?;
        let orig_end = NaiveDate::try_from(data_range.end())
            .map_err(|_| invalid_arg("audit_truncation_table data_range end out of range"))?;
        if full_built.lab.epoch_snapshot().is_none() {
            full_built
                .lab
                .set_cutoff(cutoff_date_to_timestamp(orig_end))?;
        }

        for &t_star in cutoffs {
            let t_iso = t_star.format("%Y-%m-%d").to_string();
            if t_star < orig_start {
                return Err(invalid_arg(format!(
                    "trunc_date {t_iso} is before data_range start ({})",
                    orig_start.format("%Y-%m-%d")
                )));
            }
            if let Some((_, fit_end)) = opts.fit_window
                && t_star < fit_end
            {
                return Err(invalid_arg(format!(
                    "trunc_date {t_iso} is before fit_window end ({})",
                    fit_end.format("%Y-%m-%d")
                )));
            }
            if let Some((inf_start, _)) = opts.inference_window
                && t_star < inf_start
            {
                return Err(invalid_arg(format!(
                    "trunc_date {t_iso} is before inference_window start ({})",
                    inf_start.format("%Y-%m-%d")
                )));
            }
        }

        let audit_mask_name = spec
            .mask
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| opts.default_mask.clone().filter(|s| !s.is_empty()));
        let extra_universes: Vec<String> = opts
            .extra_universes
            .iter()
            .filter(|u| audit_mask_name.as_deref() != Some(u.as_str()))
            .cloned()
            .collect();

        // Run full branch.
        let full_run_opts = PipelineRunOptions {
            fit_window: opts.fit_window,
            inference_window: opts.inference_window,
            optimizer: opts.optimizer.clone(),
            external_factors: opts.external_factors.clone(),
            default_mask: opts.default_mask.clone(),
            max_threads: opts.max_threads,
            run_backtest: false,
            closed_loop_backtest: false,
            precomputed_factors: None,
            strategy_name_override: None,
            record_trial_ledger: false,
            fingerprint_override: opts.fingerprint_override.clone(),
        };
        let full_run = Self::run(&mut full_built.lab, spec, &full_run_opts)?;
        let full_sig = full_run
            .signal
            .to_raw_matrix(&full_built.lab, &full_run.models)?;
        let full_opt = full_run.opt.as_ref().map(RawMatrix::from_opt_result);
        let full_univ = if let Some(ref m) = audit_mask_name {
            Some(eval_universe_mask_raw(&mut full_built.lab, m)?)
        } else {
            None
        };
        let mut full_extra_univs: BTreeMap<String, RawMatrix> = BTreeMap::new();
        for u in &extra_universes {
            full_extra_univs.insert(u.clone(), eval_universe_mask_raw(&mut full_built.lab, u)?);
        }

        let orig_start_iso = orig_start.format("%Y-%m-%d").to_string();
        let start_cmp_iso: Option<String> = opts
            .inference_window
            .map(|(s, _)| s.format("%Y-%m-%d").to_string());
        let trunc_isos: Vec<String> = cutoffs
            .iter()
            .map(|d| d.format("%Y-%m-%d").to_string())
            .collect();
        let pipe_fp = opts
            .fingerprint_override
            .clone()
            .unwrap_or_else(|| spec.fingerprint());

        let mut per_date: Vec<TruncationAuditRow> = Vec::with_capacity(cutoffs.len());
        let mut per_key_max_diff: BTreeMap<String, f64> = BTreeMap::new();
        let mut first_violation: Option<TruncationViolation> = None;

        // 2. Run physically truncated branch for each cutoff date.
        for (&t_star, t_iso) in cutoffs.iter().zip(trunc_isos.iter()) {
            let branch_t0 = Instant::now();
            let trunc_table =
                filter_table_by_date_bounds(table.clone(), &phys_date_col, None, Some(t_star));
            if trunc_table.is_empty() {
                return Err(invalid_arg(format!(
                    "physical truncation at {t_iso} produced 0 rows"
                )));
            }

            let mut trunc_env = env_opts.clone();
            trunc_env.symbols = None;
            trunc_env.precomputed_symbols = None;
            trunc_env.cutoff = Some(t_star);
            if let Some(ref cal_path) = trunc_env.calendar_source {
                let cal_src = TableSource::new(cal_path);
                let cal_dates = load_calendar_dates(&cal_src, Some(t_star)).map_err(|e| {
                    LabError::Internal(format!("calendar truncation failed: {e:?}"))
                })?;
                trunc_env.calendar_source = None;
                trunc_env.calendar_dates = Some(cal_dates);
            } else if let Some(ref cal_dates) = trunc_env.calendar_dates {
                trunc_env.calendar_dates =
                    Some(cal_dates.iter().copied().filter(|&d| d <= t_star).collect());
            }

            let mut trunc_built = AlfarsLab::from_data_table(
                trunc_table,
                DirectLabOptions {
                    env_opts: trunc_env,
                    data_range: None,
                },
            )?;
            trunc_built
                .lab
                .set_cutoff(cutoff_date_to_timestamp(t_star))?;
            let dr = naive_window_to_date_range((orig_start, t_star), "trunc_data_range")?;
            trunc_built.lab.set_data_range(dr)?;

            let clamped_inf = opts.inference_window.map(|(s, e)| (s, e.min(t_star)));
            let trunc_run_opts = PipelineRunOptions {
                fit_window: opts.fit_window,
                inference_window: clamped_inf,
                optimizer: opts.optimizer.clone(),
                external_factors: opts.external_factors.clone(),
                default_mask: opts.default_mask.clone(),
                max_threads: opts.max_threads,
                run_backtest: false,
                closed_loop_backtest: false,
                precomputed_factors: None,
                strategy_name_override: None,
                record_trial_ledger: false,
                fingerprint_override: opts.fingerprint_override.clone(),
            };
            let trunc_run = Self::run(&mut trunc_built.lab, spec, &trunc_run_opts)?;
            let trunc_sig = trunc_run
                .signal
                .to_raw_matrix(&trunc_built.lab, &trunc_run.models)?;
            let trunc_opt = trunc_run.opt.as_ref().map(RawMatrix::from_opt_result);
            let trunc_univ = if let Some(ref m) = audit_mask_name {
                Some(eval_universe_mask_raw(&mut trunc_built.lab, m)?)
            } else {
                None
            };
            let mut trunc_extra_univs: BTreeMap<String, RawMatrix> = BTreeMap::new();
            for u in &extra_universes {
                trunc_extra_univs
                    .insert(u.clone(), eval_universe_mask_raw(&mut trunc_built.lab, u)?);
            }
            let branch_elapsed_ms = branch_t0.elapsed().as_secs_f64() * 1000.0;

            let mut univ_mismatches: usize = 0;
            if let (Some(fu), Some(tu)) = (&full_univ, &trunc_univ) {
                let u_key = match &audit_mask_name {
                    Some(nm) => format!("universe:{nm}"),
                    None => "universe".to_string(),
                };
                let u_cmp =
                    compare_universe_matrices_detailed(fu, tu, &orig_start_iso, t_iso, &u_key);
                univ_mismatches += u_cmp.mismatches;
                update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
                if first_violation.is_none() {
                    first_violation = u_cmp.first_violation;
                }
            }
            for u_name in &extra_universes {
                if let (Some(fu), Some(tu)) =
                    (full_extra_univs.get(u_name), trunc_extra_univs.get(u_name))
                {
                    let u_key = format!("universe:{u_name}");
                    let u_cmp =
                        compare_universe_matrices_detailed(fu, tu, &orig_start_iso, t_iso, &u_key);
                    univ_mismatches += u_cmp.mismatches;
                    update_per_key_max(&mut per_key_max_diff, &u_key, u_cmp.max_abs_diff);
                    if first_violation.is_none() {
                        first_violation = u_cmp.first_violation;
                    }
                }
            }

            let sig_cmp = compare_aligned_matrices_detailed(
                &full_sig,
                &trunc_sig,
                start_cmp_iso.as_deref(),
                t_iso,
                false,
                tol,
                "signal",
            );
            update_per_key_max(&mut per_key_max_diff, "signal", sig_cmp.max_abs_diff);
            if first_violation.is_none() {
                first_violation = sig_cmp.first_violation;
            }

            let mut n_dates = sig_cmp.n_dates;
            let mut n_symbols = sig_cmp.n_symbols;
            let mut weight_diff: Option<f64> = None;
            if let (Some(f_opt), Some(t_opt)) = (&full_opt, &trunc_opt) {
                let w_cmp = compare_aligned_matrices_detailed(
                    f_opt,
                    t_opt,
                    start_cmp_iso.as_deref(),
                    t_iso,
                    true,
                    tol,
                    "weights",
                );
                update_per_key_max(&mut per_key_max_diff, "weights", w_cmp.max_abs_diff);
                if first_violation.is_none() {
                    first_violation = w_cmp.first_violation;
                }
                weight_diff = Some(w_cmp.max_abs_diff);
                n_dates = w_cmp.n_dates;
                n_symbols = w_cmp.n_symbols;
            }

            let row_max = match weight_diff {
                None => sig_cmp.max_abs_diff,
                Some(wd) => {
                    if sig_cmp.max_abs_diff.is_nan() || wd.is_nan() {
                        f64::NAN
                    } else {
                        sig_cmp.max_abs_diff.max(wd)
                    }
                }
            };
            let row_passed = row_max.is_finite() && row_max <= tol && univ_mismatches == 0;

            per_date.push(TruncationAuditRow {
                trunc_date: t_iso.clone(),
                n_dates,
                n_symbols,
                universe_mismatch_cells: univ_mismatches,
                signal_max_abs_diff: sig_cmp.max_abs_diff,
                weight_max_abs_diff: weight_diff,
                max_abs_diff: row_max,
                passed: row_passed,
                elapsed_ms: (branch_elapsed_ms * 100.0).round() / 100.0,
            });
        }

        let total_elapsed_ms = audit_t0.elapsed().as_secs_f64() * 1000.0;
        let report = TruncationAuditReport::from_rows(
            &pipe_fp,
            &trunc_isos,
            tol,
            per_date,
            total_elapsed_ms,
        );

        Ok(TruncationAuditOutcome {
            report,
            per_key_max_diff,
            first_violation,
        })
    }
}

//! `PipelineRunner` live prediction (`predict_live`), pseudo-production replay
//! (`run_pseudo_prod`), and physical in-memory truncation auditing
//! (`audit_truncation_table`).

use std::collections::HashMap;

use chrono::NaiveDate;

use alfars_core::time::{Date, DateRange};
use alfars_data::panel::dataspec::{DataTable, InMemoryEnvOptions};

use super::execute::PipelineRunner;
use super::helpers::{invalid_arg, naive_date_to_temporal, naive_window_to_date_range};
use super::live::{build_hoisted_live_context_pure, evaluate_live_step_from_hoisted};
use super::pseudo_prod::run_pseudo_prod_pure;
use super::pseudo_types::{PseudoProdOutcome, PseudoProdRequest};
use super::types::{PipelineLiveOptions, TruncationAuditOutcome, TruncationTableAuditOptions};
use crate::data::dataspec::{DirectLabOptions, cutoff_date_to_timestamp};
use crate::error::LabError;
use crate::pipeline::live_predict::{
    LivePredictionResult, UnknownInitialPolicy, resolve_live_as_of_index,
};
use crate::pipeline::spec::PipelineSpec;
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

        let mut full_built = AlfarsLab::from_data_table(
            table.clone(),
            DirectLabOptions {
                env_opts: env_opts.clone(),
                data_range: None,
            },
        )?;
        let data_range = full_built.lab.data_range().ok_or_else(|| {
            invalid_arg("audit_truncation_table requires non-empty data_range on table")
        })?;
        let orig_end = NaiveDate::try_from(data_range.end())
            .map_err(|_| invalid_arg("audit_truncation_table data_range end out of range"))?;
        if full_built.lab.epoch_snapshot().is_none() {
            full_built
                .lab
                .set_cutoff(cutoff_date_to_timestamp(orig_end))?;
        }
        Self::audit_truncation_for_lab(&mut full_built.lab, spec, cutoffs, tol, opts)
    }
}

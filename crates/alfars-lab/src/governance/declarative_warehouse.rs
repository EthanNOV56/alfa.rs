//! Active Train-only batch runner, OOS/PIT firewall, and catalog renderers for
//! the declarative FactorWarehouse (`AF-107`, `AF-111`, `AF-112`).
//!
//! Passive JSON catalog storage, `WarehouseMode` isolation, SHA-256 identity
//! hashing, alias deduplication, passive policy revision, and all catalog DTOs
//! live in core `alfars_warehouse::declarative` (ADR-018 Stage 2).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use chrono::{NaiveDate, Utc};

use crate::Sha256Hasher;

use alfars_core::time::{Frequency, TradingDate};
pub use alfars_warehouse::declarative::{
    AlphaAttemptRecord, DeclarativeAliasRecord, DeclarativeCandidateInput, DeclarativeDisposition,
    DeclarativeFactorBatchReport, DeclarativeFactorHistory, DeclarativeFactorPage,
    DeclarativeFactorRecord, DeclarativeFactorWarehouse, DeclarativeFamilyPolicy,
    DeclarativeFreshness, DeclarativeLifecycle, DeclarativeOosVerdict, DeclarativePowerStatus,
    DeclarativeReservation, DeclarativeWarehouseConfig, DeclarativeWarehouseError,
    DeclarativeWarehouseState, DeclarativeWarehouseSummary, DistributionSummaryPayload, FactorRole,
    IcDecayHorizonStats, NearestPeerEntry, PersistedCorrMatrixView, PersistedCorrSnapshot,
    QuantileBucketStats, QuantileProfilePayload, YearlyIcStats, compute_fdr_map,
    estimate_power_status, evaluate_alpha_rejections, evaluate_context_rejections,
    has_overlapping_tested_window, transition_lifecycle,
};

use super::trial_ledger::{FactorTrialRecord, TrialLedgerMode, TrialScopeKey, TrialSplitRole};
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::execution::t2_weights::ExplicitExecution;
use crate::factors::corr::{
    FactorCorrMatrixReport, FactorCorrMethod, FactorCorrRequest, compute_factor_corr_matrix,
};
use crate::factors::matrix::{FactorMatrixCandidate, FactorMatrixRequest, run_factor_matrix};
use crate::session::AlfarsLab;

use super::warehouse_diag as diag;
use super::warehouse_eval::{
    LabWindowGuard, compute_window_hygiene, date_to_iso, end_of_day_timestamp, naive_to_date,
    resolve_and_enforce_train_window, run_alpha_quantile_eval,
    run_internal_cutoff_truncation_check, snap_window_end_to_trading_session, validate_iso_date,
};
pub use super::warehouse_eval::{format_date_iso, render_catalog_html, render_catalog_markdown};

fn normalize_opt_text(raw: &Option<String>) -> Option<String> {
    raw.as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn sha256_hex(input: &str) -> String {
    Sha256Hasher::digest_hex(input.as_bytes())
}

fn now_micros() -> u64 {
    let dt = Utc::now();
    u64::try_from(dt.timestamp_micros()).unwrap_or(1)
}

fn now_rfc3339() -> String {
    Utc::now().to_rfc3339()
}

/// Convert the persisted Train-only Spearman correlation view from
/// [`DeclarativeFactorWarehouse::corr_matrix_with_meta`] into a row-major
/// [`FactorCorrMatrixReport`] with zero market-data access (`AF-111`).
pub fn corr_matrix_report(
    wh: &DeclarativeFactorWarehouse,
    role: Option<FactorRole>,
    status: &str,
) -> Result<Option<FactorCorrMatrixReport>, LabError> {
    let Some(view) = wh.corr_matrix_with_meta(role, status)? else {
        return Ok(None);
    };
    let k = view.display_names.len();
    let mut values = Vec::with_capacity(k * k);
    let mut valid_days = Vec::with_capacity(k * k);
    for i in 0..k {
        for j in 0..k {
            let v = view
                .matrix
                .get(i)
                .and_then(|r| r.get(j))
                .copied()
                .unwrap_or(f64::NAN);
            let n = view
                .n_obs
                .get(i)
                .and_then(|r| r.get(j))
                .copied()
                .unwrap_or(0);
            values.push(v);
            valid_days.push(n);
        }
    }
    Ok(Some(FactorCorrMatrixReport {
        names: view.display_names,
        values,
        valid_days,
        method: FactorCorrMethod::Spearman,
        max_abs_offdiag: view.max_abs_offdiag,
    }))
}

/// Export a strictly Train-only read-only catalog report in `"markdown"` or `"html"` format.
pub fn export_declarative_catalog(
    wh: &DeclarativeFactorWarehouse,
    format: &str,
    role: Option<FactorRole>,
    include_graveyard: bool,
) -> Result<String, LabError> {
    if !matches!(format, "markdown" | "md" | "html") {
        return Err(LabError::Internal(format!(
            "export_catalog format must be 'markdown' or 'html' (got {format:?})"
        )));
    }
    let page = wh.list(None, None, None, &[], role, None, usize::MAX)?;
    let mut render_cfg = wh.config().clone();
    if wh.mode().is_read_only() {
        let summary = wh.summary()?;
        if summary.is_val_max_date.is_some() {
            render_cfg.is_val_max_date = summary.is_val_max_date;
        }
        if let Some(latest_policy) = summary
            .active_policies
            .iter()
            .max_by_key(|p| p.updated_at_micros)
        {
            render_cfg.fdr_method = latest_policy.fdr_method.clone();
            render_cfg.fdr_alpha = latest_policy.fdr_alpha;
            render_cfg.minimum_effect = latest_policy.minimum_effect;
            render_cfg.desired_power = latest_policy.desired_power;
            render_cfg.min_monotonicity = latest_policy.min_monotonicity;
            render_cfg.min_coverage = latest_policy.min_coverage;
            render_cfg.min_finite_ratio = latest_policy.min_finite_ratio;
            render_cfg.require_truncation_audit = latest_policy.require_truncation_audit;
            render_cfg.actor = latest_policy.actor.clone();
            render_cfg.family = latest_policy.family_alias.clone();
        }
    }
    if format == "html" {
        Ok(render_catalog_html(
            &render_cfg,
            &page,
            include_graveyard,
            None,
        ))
    } else {
        Ok(render_catalog_markdown(
            &render_cfg,
            &page,
            include_graveyard,
            None,
        ))
    }
}

/// Export a strictly Train-only catalog report and optionally write it atomically
/// to `path` via L1 `write_bytes_atomic` (`0o600`, `create_parents`, `sync_parent`).
pub fn export_declarative_catalog_to_path(
    wh: &DeclarativeFactorWarehouse,
    format: &str,
    role: Option<FactorRole>,
    include_graveyard: bool,
    path: Option<&Path>,
) -> Result<String, LabError> {
    let rendered = export_declarative_catalog(wh, format, role, include_graveyard)?;
    if let Some(dest) = path {
        let opts = AtomicWriteOptions {
            create_parents: true,
            unix_mode: Some(0o600),
            sync_parent: true,
        };
        write_bytes_atomic(dest, rendered.as_bytes(), &opts).map_err(|e| {
            LabError::Internal(format!(
                "failed to write catalog to {}: {e}",
                dest.display()
            ))
        })?;
    }
    Ok(rendered)
}

/// Optional per-call overrides for `lab.factor.test_batch(...)` on declarative warehouse.
#[derive(Debug, Clone, Default)]
pub struct DeclarativeBatchOptions {
    pub fdr_alpha: Option<f64>,
    pub reason: Option<String>,
    pub window: Option<(String, String)>,
    pub train_end: Option<String>,
    pub groups: Option<usize>,
    pub ic_horizon: Option<usize>,
    pub execution: Option<String>,
    pub default_mask: Option<String>,
    pub actor: Option<String>,
    pub family: Option<String>,
}

/// Execute a policy revision on `AlfarsLab`, pulling live `TrialLedger` records
/// (fail-closed) so `M_cum` can never shrink or launder rejected factors across sessions.
#[allow(
    clippy::too_many_arguments,
    reason = "declarative policy revision threads warehouse config, family policy, audit reason, and filter parameters"
)]
pub fn run_declarative_revise_policy(
    lab: &AlfarsLab,
    family_id: &str,
    fdr_method: &str,
    fdr_alpha: f64,
    minimum_effect: f64,
    desired_power: f64,
    min_monotonicity: Option<f64>,
    actor: &str,
    reason: &str,
) -> Result<DeclarativeFactorBatchReport, LabError> {
    let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
        LabError::Internal(
            "FactorWarehouse is not configured; call lab.configure_factor_warehouse(store_dir, asset_class=...) first".into(),
        )
    })?;
    let mut live_external: Vec<(String, f64)> = Vec::new();
    if lab.trial_ledger_mode() != TrialLedgerMode::Off {
        let asset_class = lab.trial_ledger().map_or_else(
            || wh.config().asset_class.clone(),
            |l| l.config().asset_class.clone(),
        );
        let scope_key = TrialScopeKey {
            asset_class,
            split_role: TrialSplitRole::Train,
            window_start: String::new(),
            window_end: String::new(),
        };
        let summary = lab.query_factor_ledger(&scope_key)?;
        for entry in summary.entries {
            let p = if entry.record.p_value.is_finite() {
                entry.record.p_value.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let key = format!(
                "{}|{}|{}",
                entry.record.eval_window.0,
                entry.record.eval_window.1,
                entry.record.canonical_expr_ast_hash
            );
            live_external.push((key, p));
        }
    }
    if live_external.is_empty() {
        Ok(wh.revise_policy(
            family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            actor,
            reason,
        )?)
    } else {
        Ok(wh.revise_policy_with_external_trials(
            family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            actor,
            reason,
            &live_external,
        )?)
    }
}

/// Execute a full Train-only declarative admission batch on `AlfarsLab`.
///
/// Enforces:
/// 1. Strict OOS/PIT firewall: `eval_window.end <= train_end <= lab.cutoff <= is_val_max_date`
///    and requires an active `lab.cutoff` upfront (fail-closed).
/// 2. AST synonym deduplication (`exact_alias`) and label-op rejection (`fwd_ret` forbidden).
/// 3. Tiered roles (`role="alpha"` vs `role="context"`).
/// 4. Cutoff-clamped evaluation (`<= eval_window.end`) + internal cutoff-truncated PIT invariance
///    check (`tol = 0.0`, non-bypassable when `require_truncation_audit = true`).
/// 5. Shared honest cumulative `M_cum` with `TrialLedger` (fail-closed, persisted across revisions).
/// 6. Graveyard persistence for all rejected / evaluation-failed candidates.
pub fn run_declarative_test_batch(
    lab: &mut AlfarsLab,
    candidates: &[DeclarativeCandidateInput],
    opts: &DeclarativeBatchOptions,
) -> Result<DeclarativeFactorBatchReport, LabError> {
    if candidates.is_empty() {
        return Err(LabError::Internal(
            "test_batch requires at least one candidate".into(),
        ));
    }

    let config = {
        let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
            LabError::Internal(
                "FactorWarehouse is not configured; call lab.configure_factor_warehouse(store_dir, asset_class=...) first".into(),
            )
        })?;
        if wh.mode().is_read_only() {
            return Err(LabError::Internal(
                "FactorWarehouse opened in read-only mode; mutations are forbidden".into(),
            ));
        }
        wh.config().clone()
    };

    let eff_alpha = opts.fdr_alpha.unwrap_or(config.fdr_alpha);
    if !(eff_alpha.is_finite() && eff_alpha > 0.0 && eff_alpha < 1.0) {
        return Err(LabError::Internal(format!(
            "fdr_alpha must be in (0, 1) (got {eff_alpha})"
        )));
    }
    let eff_groups = opts.groups.unwrap_or(config.groups);
    if eff_groups < 2 {
        return Err(LabError::Internal(format!(
            "groups must be >= 2 (got {eff_groups})"
        )));
    }
    let eff_horizon = opts.ic_horizon.unwrap_or(config.ic_horizon);
    if eff_horizon == 0 {
        return Err(LabError::Internal("ic_horizon must be >= 1".into()));
    }
    let eff_exec_str = opts
        .execution
        .as_deref()
        .unwrap_or(config.execution.as_str());
    let eff_exec = match eff_exec_str {
        "open" => ExplicitExecution::Open,
        "vwap" => ExplicitExecution::Vwap,
        "close" => ExplicitExecution::Close,
        other => {
            return Err(LabError::Internal(format!(
                "execution must be 'open', 'vwap', or 'close' (got {other:?})"
            )));
        }
    };
    let eff_family_alias = opts
        .family
        .as_deref()
        .unwrap_or(config.family.as_str())
        .trim()
        .to_string();
    let eff_actor = opts
        .actor
        .as_deref()
        .unwrap_or(config.actor.as_str())
        .trim()
        .to_string();
    let eff_reason = opts
        .reason
        .as_deref()
        .unwrap_or("declarative factor batch test")
        .trim()
        .to_string();

    // 1. Require active lab.cutoff upfront (fail-closed) & strictly validate Train-only eval_window.
    // Note: AlfarsLab stores cutoff as exclusive next-day midnight ((d + 1) * 86_400_000_000),
    // so subtracting 1 microsecond recovers the exact inclusive cutoff date (matching audit_truncation).
    let Some(cutoff_ts) = lab.epoch_snapshot().map(|(ts, _)| ts) else {
        return Err(LabError::Internal(
            "FactorWarehouse test_batch requires an active research cutoff (set_cutoff / cutoff=...)"
                .into(),
        ));
    };
    let lab_cutoff_date: Option<NaiveDate> = {
        let last_micros = cutoff_ts.micros().saturating_sub(1);
        chrono::DateTime::from_timestamp_micros(last_micros as i64).map(|dt| dt.date_naive())
    };
    let raw_eval_window = resolve_and_enforce_train_window(
        lab,
        opts.window.as_ref(),
        opts.train_end.as_deref(),
        lab_cutoff_date,
        config.is_val_max_date.as_deref(),
    )?;
    let win_start_nd = validate_iso_date(&raw_eval_window.0, "window[0]")?;
    let raw_win_end_nd = validate_iso_date(&raw_eval_window.1, "window[1]")?;
    let win_start_date = naive_to_date(win_start_nd)?;
    let raw_win_end_date = naive_to_date(raw_win_end_nd)?;
    // AF-110: after the fail-closed OOS firewall passes on raw window[1], snap the
    // effective end date strictly downward to the last admitted trading session in
    // [window[0], window[1]] <= lab.as_of (matching AF-041 semantics) so no internal
    // PanelSpec, quantile backtest, truncation probe, or metadata record ever receives
    // an unsnapped weekend/holiday end date.
    let win_end_date =
        snap_window_end_to_trading_session(lab, win_start_date, raw_win_end_date, cutoff_ts)?;
    let eval_window = (raw_eval_window.0.clone(), date_to_iso(win_end_date));
    let win_end_ts = end_of_day_timestamp(win_end_date)?;

    // 2. Reserve all candidates first (holding the bound warehouse lock during load/reserve).
    let mut state = {
        let wh = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| LabError::Internal("FactorWarehouse is not configured".into()))?;
        wh.load_state_snapshot()?
    };

    let family_id = config.family_id(&eff_family_alias);
    let mut eff_config = config.clone();
    eff_config.fdr_alpha = eff_alpha;
    let policy_id = eff_config.policy_id(&family_id);
    let at = now_micros();

    let policy = DeclarativeFamilyPolicy {
        family_id: family_id.clone(),
        family_alias: eff_family_alias.clone(),
        policy_id: policy_id.clone(),
        fdr_method: eff_config.fdr_method.clone(),
        fdr_alpha: eff_alpha,
        minimum_effect: eff_config.minimum_effect,
        desired_power: eff_config.desired_power,
        min_monotonicity: eff_config.min_monotonicity,
        min_coverage: eff_config.min_coverage,
        min_finite_ratio: eff_config.min_finite_ratio,
        require_truncation_audit: eff_config.require_truncation_audit,
        actor: eff_actor.clone(),
        reason: eff_reason.clone(),
        updated_at_micros: at,
    };
    state.policies.insert(family_id.clone(), policy.clone());

    let mut prepared_items: Vec<(DeclarativeCandidateInput, DeclarativeReservation, bool)> =
        Vec::with_capacity(candidates.len());
    let mut seen_rel_in_batch: BTreeSet<String> = BTreeSet::new();

    {
        let wh = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| LabError::Internal("FactorWarehouse is not configured".into()))?;
        for cand in candidates {
            let mut normalized = cand.clone();
            // B5: treat unset or placeholder "default" universe as falling back to opts.default_mask.
            let is_unspecified_univ = normalized
                .universe
                .as_deref()
                .is_none_or(|u| u.trim().is_empty() || u.trim() == "default");
            if is_unspecified_univ && opts.default_mask.is_some() {
                normalized.universe = opts.default_mask.clone();
            }
            let reservation = wh.reserve_in_state(&mut state, &normalized)?;
            let is_intra_alias = !seen_rel_in_batch.insert(reservation.release_id.clone());
            prepared_items.push((normalized, reservation, is_intra_alias));
        }
    }

    // 3. Evaluate each unique representative candidate strictly clamped to `<= win_end_date`.
    struct EvalOutcome {
        record_opt: Option<FactorValueRecord>,
        mean_ic: Option<f64>,
        std_rank_ic: Option<f64>,
        scored_days: Option<usize>,
        hac_t: Option<f64>,
        raw_p_value: Option<f64>,
        effective_p_value: f64,
        monotonicity: Option<f64>,
        coverage: Option<f64>,
        finite_ratio: Option<f64>,
        truncation_max_diff: Option<f64>,
        paper_return_ann: Option<f64>,
        live_return_ann: Option<f64>,
        paper_vs_live_gap: Option<f64>,
        power_status: DeclarativePowerStatus,
        evaluation_failed: bool,
        failure_detail: Option<String>,
        ic_decay: Option<BTreeMap<usize, IcDecayHorizonStats>>,
        rank_autocorr: Option<f64>,
        yearly_ic: Option<BTreeMap<String, YearlyIcStats>>,
        quantile_profile: Option<QuantileProfilePayload>,
        distribution_summary: Option<DistributionSummaryPayload>,
    }

    let mut eval_by_release: HashMap<String, EvalOutcome> = HashMap::new();
    let eff_bytes = lab.budget_max_bytes().unwrap_or(8_589_934_592);
    let eff_threads = lab.budget_max_threads();

    for (cand, res, is_intra_alias) in &prepared_items {
        if *is_intra_alias {
            continue;
        }
        let mask_opt = cand
            .universe
            .as_deref()
            .filter(|u| !u.is_empty() && *u != "default");

        let mat_cand = FactorMatrixCandidate {
            key: res.release_id.clone(),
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

        // B3: clamp lab.cutoff & lab.data_range strictly to `<= win_end_date` via RAII guard
        // so post-window (e.g. Val) observations can never leak into `(t_mid, win_end]`.
        let mut evaluated_records: Vec<FactorValueRecord> = Vec::with_capacity(1);
        let eval_res = {
            let clamped = LabWindowGuard::clamp_to(lab, win_end_date, win_start_date)?;
            run_factor_matrix(clamped.lab, &mat_req, &mut |val| {
                evaluated_records.push(val.record);
                Ok(())
            })
        };

        let factor_rec = match eval_res {
            Ok(outcome) => {
                if let Some(rec) = evaluated_records.pop() {
                    rec
                } else {
                    let msg = outcome
                        .failures
                        .first()
                        .map(|f| format!("[{}] {}", f.stage, f.message))
                        .unwrap_or_else(|| "factor evaluation produced no values".into());
                    eval_by_release.insert(
                        res.release_id.clone(),
                        EvalOutcome {
                            record_opt: None,
                            mean_ic: None,
                            std_rank_ic: None,
                            scored_days: None,
                            hac_t: None,
                            raw_p_value: None,
                            effective_p_value: 1.0,
                            monotonicity: None,
                            coverage: Some(0.0),
                            finite_ratio: Some(0.0),
                            truncation_max_diff: Some(f64::INFINITY),
                            paper_return_ann: None,
                            live_return_ann: None,
                            paper_vs_live_gap: if cand.role == FactorRole::Context {
                                None
                            } else {
                                cand.paper_vs_live_gap
                            },
                            power_status: DeclarativePowerStatus::NotEvaluated,
                            evaluation_failed: true,
                            failure_detail: Some(msg),
                            ic_decay: None,
                            rank_autocorr: None,
                            yearly_ic: None,
                            quantile_profile: None,
                            distribution_summary: None,
                        },
                    );
                    continue;
                }
            }
            Err(e) => {
                eval_by_release.insert(
                    res.release_id.clone(),
                    EvalOutcome {
                        record_opt: None,
                        mean_ic: None,
                        std_rank_ic: None,
                        scored_days: None,
                        hac_t: None,
                        raw_p_value: None,
                        effective_p_value: 1.0,
                        monotonicity: None,
                        coverage: Some(0.0),
                        finite_ratio: Some(0.0),
                        truncation_max_diff: Some(f64::INFINITY),
                        paper_return_ann: None,
                        live_return_ann: None,
                        paper_vs_live_gap: if cand.role == FactorRole::Context {
                            None
                        } else {
                            cand.paper_vs_live_gap
                        },
                        power_status: DeclarativePowerStatus::NotEvaluated,
                        evaluation_failed: true,
                        failure_detail: Some(e.to_string()),
                        ic_decay: None,
                        rank_autocorr: None,
                        yearly_ic: None,
                        quantile_profile: None,
                        distribution_summary: None,
                    },
                );
                continue;
            }
        };

        // Compute coverage & finite ratio strictly inside `eval_window`.
        let (coverage, finite_ratio) =
            compute_window_hygiene(&factor_rec, win_start_date, win_end_date);

        // B2: ALWAYS run internal cutoff truncation audit when required (never trust caller-supplied 0.0).
        // Catch per-candidate probe failures into graveyard without aborting the rest of the batch.
        let (trunc_diff, trunc_probe_failed, trunc_err_detail) = if policy.require_truncation_audit
        {
            match run_internal_cutoff_truncation_check(
                lab,
                cand,
                mask_opt,
                &factor_rec,
                win_start_date,
                win_end_date,
                eff_bytes,
                eff_threads,
            ) {
                Ok(diff) => (Some(diff), false, None),
                Err(e) => (
                    Some(f64::INFINITY),
                    true,
                    Some(format!("truncation probe failed: {e}")),
                ),
            }
        } else {
            (None, false, None)
        };

        if cand.role == FactorRole::Context {
            let rank_autocorr =
                diag::compute_window_rank_autocorr(&factor_rec, win_start_date, win_end_date);
            let distribution_summary =
                diag::compute_distribution_summary(&factor_rec, win_start_date, win_end_date);
            eval_by_release.insert(
                res.release_id.clone(),
                EvalOutcome {
                    record_opt: Some(factor_rec),
                    mean_ic: None,
                    std_rank_ic: None,
                    scored_days: None,
                    hac_t: None,
                    raw_p_value: None,
                    effective_p_value: 1.0,
                    monotonicity: None,
                    coverage: Some(coverage),
                    finite_ratio: Some(finite_ratio),
                    truncation_max_diff: trunc_diff,
                    paper_return_ann: None,
                    live_return_ann: None,
                    paper_vs_live_gap: None,
                    power_status: DeclarativePowerStatus::NotEvaluated,
                    evaluation_failed: trunc_probe_failed,
                    failure_detail: trunc_err_detail,
                    ic_decay: None,
                    rank_autocorr,
                    yearly_ic: None,
                    quantile_profile: None,
                    distribution_summary,
                },
            );
            continue;
        }

        // Alpha role: run causal Train-only quantile & Rank IC backtest via `t2_weights`.
        let q_res = run_alpha_quantile_eval(
            lab,
            &factor_rec,
            win_start_date,
            win_end_date,
            win_end_ts,
            eff_groups,
            eff_horizon,
            &config.ic_horizons,
            eff_exec,
            eff_bytes,
            eff_threads,
        );

        match q_res {
            Ok(q_rep) => {
                // Primary admission metrics stay strictly tied to the single pre-registered `eff_horizon`.
                let ic_summary = match eff_exec {
                    ExplicitExecution::Open => &q_rep.rank_ic_open,
                    ExplicitExecution::Vwap => &q_rep.rank_ic_vwap,
                    ExplicitExecution::Close => &q_rep.rank_ic_close,
                };
                let mean_ic = ic_summary.mean_rank_ic;
                let hac_t = ic_summary.t_stat_hac;
                let raw_p = if hac_t.is_finite() {
                    Some(alfars_diag::two_sided_normal_p(hac_t).clamp(0.0, 1.0))
                } else {
                    None
                };
                let eff_p = if trunc_probe_failed {
                    1.0
                } else {
                    raw_p.unwrap_or(1.0)
                };
                let mono = if q_rep.decile_geometry.full.spearman_mono.is_finite() {
                    Some(q_rep.decile_geometry.full.spearman_mono)
                } else {
                    None
                };
                let paper_ann = if q_rep.top_minus_bottom_gross.ann_return.is_finite() {
                    Some(q_rep.top_minus_bottom_gross.ann_return)
                } else {
                    None
                };
                let live_ann = if q_rep.top_minus_bottom_net.ann_return.is_finite() {
                    Some(q_rep.top_minus_bottom_net.ann_return)
                } else {
                    None
                };
                let pvl_gap = cand.paper_vs_live_gap.or(match (paper_ann, live_ann) {
                    (Some(p), Some(l)) => Some(p - l),
                    _ => None,
                });
                let power_status = estimate_power_status(
                    mean_ic,
                    ic_summary.std_rank_ic,
                    ic_summary.scored_days,
                    eff_alpha,
                    policy.desired_power,
                );
                let ic_decay = diag::extract_ic_decay(&q_rep, eff_exec);
                let yearly_ic = diag::extract_yearly_ic(ic_summary);
                let quantile_profile =
                    diag::extract_quantile_profile(&q_rep, ic_summary, &eval_window.1);
                let rank_autocorr = if q_rep.rank_autocorr.lag_1_scored_days > 0
                    && q_rep.rank_autocorr.lag_1_mean.is_finite()
                {
                    Some(q_rep.rank_autocorr.lag_1_mean)
                } else {
                    diag::compute_window_rank_autocorr(&factor_rec, win_start_date, win_end_date)
                };

                eval_by_release.insert(
                    res.release_id.clone(),
                    EvalOutcome {
                        record_opt: Some(factor_rec),
                        mean_ic: if mean_ic.is_finite() {
                            Some(mean_ic)
                        } else {
                            None
                        },
                        std_rank_ic: if ic_summary.std_rank_ic.is_finite() {
                            Some(ic_summary.std_rank_ic)
                        } else {
                            None
                        },
                        scored_days: Some(ic_summary.scored_days),
                        hac_t: if hac_t.is_finite() { Some(hac_t) } else { None },
                        raw_p_value: raw_p,
                        effective_p_value: eff_p,
                        monotonicity: mono,
                        coverage: Some(coverage),
                        finite_ratio: Some(finite_ratio),
                        truncation_max_diff: trunc_diff,
                        paper_return_ann: paper_ann,
                        live_return_ann: live_ann,
                        paper_vs_live_gap: pvl_gap,
                        power_status,
                        evaluation_failed: trunc_probe_failed,
                        failure_detail: trunc_err_detail,
                        ic_decay,
                        rank_autocorr,
                        yearly_ic,
                        quantile_profile,
                        distribution_summary: None,
                    },
                );
            }
            Err(e) => {
                // Failed/sparse alpha evaluation MUST NOT abort the batch: record in graveyard at p=1.0!
                let rank_autocorr =
                    diag::compute_window_rank_autocorr(&factor_rec, win_start_date, win_end_date);
                eval_by_release.insert(
                    res.release_id.clone(),
                    EvalOutcome {
                        record_opt: Some(factor_rec),
                        mean_ic: None,
                        std_rank_ic: None,
                        scored_days: None,
                        hac_t: None,
                        raw_p_value: None,
                        effective_p_value: 1.0,
                        monotonicity: None,
                        coverage: Some(coverage),
                        finite_ratio: Some(finite_ratio),
                        truncation_max_diff: trunc_diff,
                        paper_return_ann: None,
                        live_return_ann: None,
                        paper_vs_live_gap: cand.paper_vs_live_gap,
                        power_status: DeclarativePowerStatus::NotEvaluated,
                        evaluation_failed: true,
                        failure_detail: Some(e.to_string()),
                        ic_decay: None,
                        rank_autocorr,
                        yearly_ic: None,
                        quantile_profile: None,
                        distribution_summary: None,
                    },
                );
            }
        }
    }

    // 4. Evaluate existing active (`Registered`) warehouse releases not in the current batch
    //    (strictly clamped to `eval_window`) and compute the Train-only pairwise Spearman
    //    correlation matrix across all active + batch factors (`AF-112`).
    let mut existing_peers_by_mask: BTreeMap<Option<String>, Vec<FactorMatrixCandidate>> =
        BTreeMap::new();
    for (rel_id, rec) in &state.current {
        if rec.lifecycle != DeclarativeLifecycle::Registered || eval_by_release.contains_key(rel_id)
        {
            continue;
        }
        let mask_key = {
            let trimmed = rec.universe.trim();
            if trimmed.is_empty() || trimmed == "default" {
                None
            } else {
                Some(trimmed.to_string())
            }
        };
        existing_peers_by_mask
            .entry(mask_key)
            .or_default()
            .push(FactorMatrixCandidate {
                key: rel_id.clone(),
                aliases: Vec::new(),
                name: rec.display_name.clone(),
                expression: rec.expression.clone(),
                direction: rec.direction.clone(),
                class: None,
                factor_id: None,
            });
    }

    let mut peer_panels: HashMap<String, FactorValueRecord> = HashMap::new();
    for (mask_key, peer_cands) in &existing_peers_by_mask {
        if peer_cands.is_empty() {
            continue;
        }
        let peer_req = FactorMatrixRequest {
            universe: None,
            mask: mask_key.as_deref(),
            frequency: Frequency::D1,
            market: "CN",
            candidates: peer_cands,
            max_task_allocation_bytes: eff_bytes,
            max_threads: eff_threads,
            cache_dir: None,
            caller_retained_bytes: 0,
        };
        let eval_peer_res = {
            let clamped = LabWindowGuard::clamp_to(lab, win_end_date, win_start_date)?;
            run_factor_matrix(clamped.lab, &peer_req, &mut |val| {
                for alias_key in &val.meta.aliases {
                    peer_panels.insert(alias_key.clone(), val.record.clone());
                }
                peer_panels.insert(val.meta.key, val.record);
                Ok(())
            })
        };
        if let Err(e) = eval_peer_res {
            tracing::warn!("declarative FactorWarehouse peer panel eval skipped: {e}");
        }
    }

    let mut peer_corr_by_release: HashMap<String, f64> = HashMap::new();
    let mut corr_report_opt: Option<FactorCorrMatrixReport> = None;
    let mut all_corr_refs: Vec<(String, &FactorValueRecord)> = eval_by_release
        .iter()
        .filter_map(|(rel_id, out)| out.record_opt.as_ref().map(|rec| (rel_id.clone(), rec)))
        .chain(
            peer_panels
                .iter()
                .map(|(rel_id, rec)| (rel_id.clone(), rec)),
        )
        .collect();
    all_corr_refs.sort_by(|a, b| a.0.cmp(&b.0));

    if all_corr_refs.len() >= 2 {
        let corr_req = FactorCorrRequest {
            method: FactorCorrMethod::Spearman,
            window: Some((
                TradingDate::from_days(u64::from(win_start_date.days())),
                TradingDate::from_days(u64::from(win_end_date.days())),
            )),
            min_obs: 3,
            min_days: 1,
            cutoff: Some(TradingDate::from_days(u64::from(win_end_date.days()))),
        };
        match compute_factor_corr_matrix(lab, &all_corr_refs, None, &corr_req, eff_threads) {
            Ok(corr_rep) => {
                let k = corr_rep.names.len();
                for (i, name) in corr_rep.names.iter().enumerate() {
                    let mut max_abs = 0.0_f64;
                    let mut found = false;
                    for j in 0..k {
                        if i == j {
                            continue;
                        }
                        if let Some(&v) = corr_rep.values.get(i * k + j)
                            && v.is_finite()
                        {
                            max_abs = max_abs.max(v.abs());
                            found = true;
                        }
                    }
                    if found {
                        peer_corr_by_release.insert(name.clone(), max_abs);
                    }
                }
                corr_report_opt = Some(corr_rep);
            }
            Err(e) => {
                tracing::warn!("declarative FactorWarehouse pairwise corr_matrix skipped: {e}");
            }
        }
    }

    // 5. Sync all non-alias alpha candidates into TrialLedger (when active) & collect external TrialLedger p-values.
    let label_spec = format!("fwd_ret({eff_exec_str},{eff_horizon})");
    let ledger_mode = lab.trial_ledger_mode();
    if ledger_mode == TrialLedgerMode::Record {
        for (cand, res, is_intra_alias) in &prepared_items {
            if *is_intra_alias || cand.role != FactorRole::Alpha {
                continue;
            }
            if let Some(out) = eval_by_release.get(&res.release_id) {
                let rec = FactorTrialRecord {
                    dataset_fingerprint: config.asset_class.clone(),
                    eval_window: eval_window.clone(),
                    label_spec: label_spec.clone(),
                    canonical_expr_ast_hash: res.canonical_ast_hash.clone(),
                    factor_name: cand.name.clone(),
                    mean_ic: out.mean_ic.unwrap_or(f64::NAN),
                    hac_t: out.hac_t.unwrap_or(f64::NAN),
                    p_value: out.effective_p_value,
                    recorded_at: now_rfc3339(),
                };
                // Propagate OOS firewall errors strictly (fail-closed).
                lab.record_factor_trial(rec)?;
            }
        }
    }

    // B1: Pull existing TrialLedger alpha trials fail-closed (never silently swallow read/firewall errors)
    // and persist them into `state.external_ledger_trials` so `revise_policy` and `list()` share M_cum.
    if ledger_mode != TrialLedgerMode::Off {
        let asset_class = lab.trial_ledger().map_or_else(
            || config.asset_class.clone(),
            |l| l.config().asset_class.clone(),
        );
        let mut query_windows = vec![eval_window.clone()];
        if raw_eval_window != eval_window {
            query_windows.push(raw_eval_window.clone());
        }
        for (w_start, w_end) in query_windows {
            let scope_key = TrialScopeKey {
                asset_class: asset_class.clone(),
                split_role: TrialSplitRole::Train,
                window_start: w_start,
                window_end: w_end,
            };
            let summary = lab.query_factor_ledger(&scope_key)?;
            for entry in summary.entries {
                let p = if entry.record.p_value.is_finite() {
                    entry.record.p_value.clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let key = format!(
                    "{}|{}|{}",
                    entry.record.eval_window.0,
                    entry.record.eval_window.1,
                    entry.record.canonical_expr_ast_hash
                );
                state.external_ledger_trials.insert(key, p);
            }
        }
    }

    // 6. Create cohort & append new alpha attempts BEFORE computing cumulative BH/BY-FDR.
    let cohort_id = sha256_hex(&format!(
        "cohort|{}|{}|{}|{}|{}",
        family_id, policy_id, eval_window.0, eval_window.1, at
    ));
    let batch_id = sha256_hex(&format!("batch|{}|{}", cohort_id, at));

    let mut attempt_by_release: HashMap<String, AlphaAttemptRecord> = HashMap::new();
    let mut oos_verdict_by_release: HashMap<String, DeclarativeOosVerdict> = HashMap::new();

    for (cand, res, is_intra_alias) in &prepared_items {
        if *is_intra_alias {
            continue;
        }
        // Interval-overlap anti-snooping per definition_id (s1 <= e2 && s2 <= e1).
        let oos_verdict = if has_overlapping_tested_window(
            &state.tested_windows,
            &res.definition_id,
            &eval_window.0,
            &eval_window.1,
        ) {
            DeclarativeOosVerdict::Reused
        } else {
            DeclarativeOosVerdict::Fresh
        };
        oos_verdict_by_release.insert(res.release_id.clone(), oos_verdict);

        let universe_name = cand
            .universe
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();

        if cand.role == FactorRole::Alpha
            && let Some(out) = eval_by_release.get(&res.release_id)
        {
            let attempt_id = sha256_hex(&format!("attempt|{}|{}", cohort_id, res.release_id));
            let peer_corr = cand
                .max_peer_corr
                .or_else(|| peer_corr_by_release.get(&res.release_id).copied());
            let att = AlphaAttemptRecord {
                attempt_id,
                release_id: res.release_id.clone(),
                definition_id: res.definition_id.clone(),
                canonical_ast_hash: res.canonical_ast_hash.clone(),
                universe: universe_name,
                family_id: family_id.clone(),
                eval_window: eval_window.clone(),
                effective_p_value: out.effective_p_value,
                raw_p_value: out.raw_p_value,
                mean_ic: out.mean_ic,
                std_rank_ic: out.std_rank_ic,
                scored_days: out.scored_days,
                hac_t: out.hac_t,
                monotonicity: out.monotonicity,
                coverage: out.coverage,
                finite_ratio: out.finite_ratio,
                truncation_max_diff: out.truncation_max_diff,
                paper_return_ann: out.paper_return_ann,
                live_return_ann: out.live_return_ann,
                paper_vs_live_gap: out.paper_vs_live_gap,
                max_peer_corr: peer_corr,
                power_status: out.power_status,
                out_of_sample_verdict: oos_verdict,
                evaluation_failed: out.evaluation_failed,
                recorded_at_micros: at,
            };
            state.alpha_attempts.push(att.clone());
            attempt_by_release.insert(res.release_id.clone(), att);
        }
        let win_key = format!("{}|{}|{}", res.definition_id, eval_window.0, eval_window.1);
        state.tested_windows.insert(win_key);
    }

    // Compute cumulative BH/BY-FDR across all persisted family alpha attempts + TrialLedger union.
    let family_attempts: Vec<&AlphaAttemptRecord> = state
        .alpha_attempts
        .iter()
        .filter(|a| a.family_id == family_id)
        .collect();
    let persisted_ext: Vec<(String, f64)> = state
        .external_ledger_trials
        .iter()
        .map(|(k, &p)| (k.clone(), p))
        .collect();
    let (m_cum, q_by_hyp) = compute_fdr_map(&family_attempts, &persisted_ext, &policy.fdr_method);

    // 7. Apply admission decisions & persist immutable history events atomically.
    let mut entries = Vec::with_capacity(prepared_items.len());
    let mut lifecycle_updates = Vec::new();
    let mut decision_event_ids = Vec::new();

    for (cand, res, is_intra_alias) in &prepared_items {
        if *is_intra_alias {
            if let Some(mut existing) = state.current.get(&res.release_id).cloned() {
                existing.disposition = Some(DeclarativeDisposition::ExactAlias);
                entries.push(existing);
            }
            continue;
        }

        let Some(out) = eval_by_release.get(&res.release_id) else {
            continue;
        };
        let oos_verdict = oos_verdict_by_release
            .get(&res.release_id)
            .copied()
            .unwrap_or(DeclarativeOosVerdict::Fresh);
        let peer_corr = cand
            .max_peer_corr
            .or_else(|| peer_corr_by_release.get(&res.release_id).copied());

        let (q_val_opt, rejections) = match cand.role {
            FactorRole::Alpha => {
                let hyp_key = attempt_by_release
                    .get(&res.release_id)
                    .map(AlphaAttemptRecord::hypothesis_key)
                    .unwrap_or_else(|| {
                        format!(
                            "{}|{}|default|{}",
                            eval_window.0, eval_window.1, res.canonical_ast_hash
                        )
                    });
                let q = q_by_hyp.get(&hyp_key).copied().unwrap_or(1.0);
                let rej = evaluate_alpha_rejections(
                    out.mean_ic,
                    q,
                    out.monotonicity,
                    out.coverage,
                    out.finite_ratio,
                    out.truncation_max_diff,
                    out.power_status,
                    oos_verdict,
                    out.evaluation_failed,
                    &policy,
                );
                (Some(q), rej)
            }
            FactorRole::Context => {
                let rej = evaluate_context_rejections(
                    out.coverage,
                    out.finite_ratio,
                    out.truncation_max_diff,
                    out.evaluation_failed,
                    &policy,
                );
                (None, rej)
            }
        };

        let passed = rejections.is_empty();
        let (prev_lifecycle, prev_freshness) = state.current.get(&res.release_id).map_or(
            (DeclarativeLifecycle::Candidate, DeclarativeFreshness::Due),
            |r| (r.lifecycle, r.freshness),
        );

        let (lifecycle, freshness, decision, disposition) =
            transition_lifecycle(prev_lifecycle, prev_freshness, passed);

        let seq = state.next_event_seq;
        state.next_event_seq = state.next_event_seq.saturating_add(1);
        let event_id = sha256_hex(&format!("event|{}|{}|{}", res.release_id, seq, decision));

        if let Some(hist) = state.history.get_mut(&res.release_id) {
            for old in hist.iter_mut() {
                old.is_current = false;
            }
        }

        let base = state.current.get(&res.release_id).cloned().ok_or_else(|| {
            LabError::Internal("reserved factor record missing during batch commit".into())
        })?;
        let attempt_id = attempt_by_release
            .get(&res.release_id)
            .map(|a| a.attempt_id.clone())
            .or_else(|| {
                Some(sha256_hex(&format!(
                    "ctx-attempt|{}|{}",
                    cohort_id, res.release_id
                )))
            });

        let reason_text = if let Some(ref detail) = out.failure_detail {
            format!("{eff_reason} (eval_error: {detail})")
        } else {
            eff_reason.clone()
        };

        let record = DeclarativeFactorRecord {
            release_id: res.release_id.clone(),
            definition_id: res.definition_id.clone(),
            display_name: base.display_name,
            expression: base.expression,
            canonical_ast_hash: res.canonical_ast_hash.clone(),
            universe: base.universe,
            direction: base.direction,
            role: cand.role,
            asset_class: config.asset_class.clone(),
            alias_count: base.alias_count,
            tags: base.tags,
            factor_id: base.factor_id,
            family_id: family_id.clone(),
            policy_id: policy_id.clone(),
            cohort_id: Some(cohort_id.clone()),
            attempt_id,
            warehouse_batch_id: batch_id.clone(),
            decision_event_id: event_id.clone(),
            decision: decision.to_string(),
            admission_rejections: rejections,
            lifecycle,
            freshness,
            disposition: Some(disposition),
            eval_window: Some(eval_window.clone()),
            mean_ic: out.mean_ic,
            hac_t: out.hac_t,
            raw_p_value: out.raw_p_value,
            effective_p_value: out.effective_p_value,
            adjusted_q_value: q_val_opt,
            observed_effect: out.mean_ic,
            minimum_effect: policy.minimum_effect,
            meets_minimum_effect: match cand.role {
                FactorRole::Alpha => out
                    .mean_ic
                    .is_some_and(|ic| ic.is_finite() && ic >= policy.minimum_effect),
                FactorRole::Context => true,
            },
            monotonicity: out.monotonicity,
            coverage: out.coverage,
            finite_ratio: out.finite_ratio,
            truncation_max_diff: out.truncation_max_diff,
            paper_return_ann: out.paper_return_ann,
            live_return_ann: out.live_return_ann,
            paper_vs_live_gap: if cand.role == FactorRole::Context {
                None
            } else {
                out.paper_vs_live_gap
            },
            max_peer_corr: peer_corr,
            power_status: Some(out.power_status),
            out_of_sample_verdict: Some(oos_verdict),
            m_cum,
            actor: eff_actor.clone(),
            reason: reason_text,
            event_sequence: seq,
            at_micros: at,
            is_current: true,
            pillar: normalize_opt_text(&cand.pillar).or(base.pillar),
            hypothesis: normalize_opt_text(&cand.hypothesis).or(base.hypothesis),
            ic_decay: if cand.role == FactorRole::Context {
                None
            } else {
                out.ic_decay.clone()
            },
            rank_autocorr: out.rank_autocorr,
            yearly_ic: if cand.role == FactorRole::Context {
                None
            } else {
                out.yearly_ic.clone()
            },
            quantile_profile: if cand.role == FactorRole::Context {
                None
            } else {
                out.quantile_profile.clone()
            },
            nearest_peers: Vec::new(),
            distribution_summary: if cand.role == FactorRole::Context {
                out.distribution_summary.clone()
            } else {
                None
            },
        };

        state.current.insert(res.release_id.clone(), record.clone());
        state
            .history
            .entry(res.release_id.clone())
            .or_default()
            .push(record.clone());
        decision_event_ids.push(event_id);
        lifecycle_updates.push(record.clone());
        entries.push(record);
    }

    // 8. Finalize `nearest_peers` (top-8 other admitted/active releases) & persist `corr_snapshot`
    //    using final authoritative lifecycles in `state.current` (`AF-112`).
    if let Some(ref corr_rep) = corr_report_opt {
        let nearest_peers_map = diag::build_nearest_peers_map(corr_rep, &state.current, 8);
        let explicit_peer_corr: BTreeSet<String> = prepared_items
            .iter()
            .filter(|(c, _, is_alias)| !*is_alias && c.max_peer_corr.is_some())
            .map(|(_, r, _)| r.release_id.clone())
            .collect();

        for (rel_id, peers) in &nearest_peers_map {
            let max_from_peers = peers
                .first()
                .map(|p| p.spearman_corr.abs())
                .filter(|v| v.is_finite());
            if let Some(cur) = state.current.get_mut(rel_id) {
                cur.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(rel_id)
                    && let Some(m) = max_from_peers
                {
                    cur.max_peer_corr = Some(m);
                }
            }
            if let Some(hist) = state.history.get_mut(rel_id)
                && let Some(last) = hist.last_mut()
                && last.at_micros == at
            {
                last.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(rel_id)
                    && let Some(m) = max_from_peers
                {
                    last.max_peer_corr = Some(m);
                }
            }
        }
        for rec in &mut entries {
            if let Some(peers) = nearest_peers_map.get(&rec.release_id) {
                rec.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(&rec.release_id)
                    && let Some(m) = peers
                        .first()
                        .map(|p| p.spearman_corr.abs())
                        .filter(|v| v.is_finite())
                {
                    rec.max_peer_corr = Some(m);
                }
            }
        }
        for rec in &mut lifecycle_updates {
            if let Some(peers) = nearest_peers_map.get(&rec.release_id) {
                rec.nearest_peers = peers.clone();
                if !explicit_peer_corr.contains(&rec.release_id)
                    && let Some(m) = peers
                        .first()
                        .map(|p| p.spearman_corr.abs())
                        .filter(|v| v.is_finite())
                {
                    rec.max_peer_corr = Some(m);
                }
            }
        }

        state.corr_snapshot = Some(diag::build_persisted_corr_snapshot(
            corr_rep,
            &state.current,
            &eval_window,
            at,
        ));
    }

    // Persist atomically under the bound warehouse's mutex.
    {
        let wh = lab
            .declarative_factor_warehouse()
            .ok_or_else(|| LabError::Internal("FactorWarehouse is not configured".into()))?;
        wh.commit_state_atomic(&mut state)?;
    }

    Ok(DeclarativeFactorBatchReport {
        family_id,
        policy_id,
        trigger: "cohort".to_string(),
        cohort_id: Some(cohort_id),
        warehouse_batch_id: batch_id,
        eval_window: Some(eval_window),
        m_cum,
        entries,
        lifecycle_updates,
        decision_event_ids,
    })
}

fn value_type_tag(value: alfars_expr::ValueType) -> u16 {
    match value {
        alfars_expr::ValueType::Scalar => 1,
        alfars_expr::ValueType::Vector => 2,
    }
}

fn operator_dependency_key(dependency: &alfars_expr::OperatorDep) -> (u16, String, String) {
    match &dependency.kind {
        alfars_expr::OperatorDepKind::Field(field) => {
            (1, field.0.clone(), dependency.reference.clone())
        }
        alfars_expr::OperatorDepKind::Operator(operator) => {
            (2, operator.0.clone(), dependency.reference.clone())
        }
    }
}

fn operator_contract_fingerprint(
    contract: &alfars_expr::OperatorContract,
) -> Result<String, String> {
    use alfars_expr::{
        AllMissing, EmptyInput, NegativeValue, OperatorDepKind, RankStability, TieRule,
        ValueDomain, WindowFill, ZeroDivision,
    };

    use super::research_profile::CanonicalBytes;

    let mut out = CanonicalBytes::domain(b"alfars.operator-contract\0");
    out.string(&contract.id.0);
    out.u32(contract.version.0);
    let mut aliases = contract.aliases.clone();
    aliases.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    aliases.dedup();
    out.len(aliases.len())?;
    for alias in aliases {
        out.string(&alias);
    }
    out.len(contract.input_schema.len())?;
    for input in &contract.input_schema {
        out.string(&input.name);
        out.u16(value_type_tag(input.dtype));
        out.boolean(input.is_parameter);
        out.boolean(input.optional);
    }
    out.u16(value_type_tag(contract.output_schema.dtype));
    out.u16(match contract.output_schema.value_domain {
        ValueDomain::Numeric => 1,
        ValueDomain::Boolean => 2,
    });
    let mut dependencies = contract.dependencies.clone();
    dependencies.sort_by_key(operator_dependency_key);
    out.len(dependencies.len())?;
    for dependency in dependencies {
        match dependency.kind {
            OperatorDepKind::Field(field) => {
                out.u16(1);
                out.string(&field.0);
            }
            OperatorDepKind::Operator(operator) => {
                out.u16(2);
                out.string(&operator.0);
            }
        }
        out.string(&dependency.reference);
    }
    match contract.boundary.window_fill {
        WindowFill::NaN => out.u16(1),
        WindowFill::Partial { min_periods } => {
            out.u16(2);
            out.u64(u64::try_from(min_periods).map_err(|_| "min_periods overflow".to_string())?);
        }
        WindowFill::Reject => out.u16(3),
    }
    out.u16(match contract.boundary.empty_input {
        EmptyInput::NaN => 1,
        EmptyInput::Reject => 2,
    });
    out.u16(match contract.boundary.all_missing {
        AllMissing::NaN => 1,
        AllMissing::Reject => 2,
        AllMissing::Zero => 3,
        AllMissing::One => 4,
    });
    out.u16(match contract.domain.zero_division {
        ZeroDivision::NaN => 1,
        ZeroDivision::Reject => 2,
    });
    out.u16(match contract.domain.negative_value {
        NegativeValue::Allow => 1,
        NegativeValue::SignSensitive => 2,
    });
    out.u16(match contract.rank_semantics.tie_rule {
        TieRule::Average => 1,
        TieRule::Competition => 2,
        TieRule::StableBreak => 3,
    });
    out.u16(match contract.rank_semantics.rank_stability {
        RankStability::Stable => 1,
        RankStability::Unstable => 2,
    });
    Ok(Sha256Hasher::digest_hex(out.as_bytes()))
}

struct OperatorClosureEntry {
    operator_id: alfars_expr::OperatorId,
    operator_version: alfars_expr::OperatorVersion,
    contract_fingerprint: String,
    construction_schema_version: u16,
    construction_fingerprint: String,
}

fn collect_operator_closure(
    roots: &[alfars_expr::OperatorId],
    registry: &alfars_expr::OperatorRegistry,
) -> Result<Vec<OperatorClosureEntry>, String> {
    fn visit(
        id: &alfars_expr::OperatorId,
        registry: &alfars_expr::OperatorRegistry,
        visiting: &mut BTreeSet<String>,
        finished: &mut BTreeMap<String, OperatorClosureEntry>,
    ) -> Result<(), String> {
        if finished.contains_key(&id.0) {
            return Ok(());
        }
        if !visiting.insert(id.0.clone()) {
            return Err(format!("operator dependency cycle at '{}'", id.0));
        }
        let contract = registry
            .get(id)
            .ok_or_else(|| format!("unknown operator '{}'", id.0))?;
        let mut dependencies = contract
            .dependencies
            .iter()
            .filter_map(|dependency| match &dependency.kind {
                alfars_expr::OperatorDepKind::Operator(operator) => Some(operator.clone()),
                alfars_expr::OperatorDepKind::Field(_) => None,
            })
            .collect::<Vec<_>>();
        dependencies.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        dependencies.dedup_by(|left, right| left.0 == right.0);
        for dependency in dependencies {
            visit(&dependency, registry, visiting, finished)?;
        }
        visiting.remove(&id.0);
        let descriptor = registry
            .descriptor(&id.0)
            .ok_or_else(|| format!("unknown operator descriptor '{}'", id.0))?;
        finished.insert(
            id.0.clone(),
            OperatorClosureEntry {
                operator_id: id.clone(),
                operator_version: contract.version,
                contract_fingerprint: operator_contract_fingerprint(contract)?,
                construction_schema_version: descriptor.construction_schema_version(),
                construction_fingerprint: descriptor.construction_fingerprint().to_string(),
            },
        );
        Ok(())
    }

    let mut roots = roots.to_vec();
    roots.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
    roots.dedup_by(|left, right| left.0 == right.0);
    let mut visiting = BTreeSet::new();
    let mut finished = BTreeMap::new();
    for root in roots {
        visit(&root, registry, &mut visiting, &mut finished)?;
    }
    Ok(finished.into_values().collect())
}

/// Derive the canonical format-3 `(FactorDefinitionId, canonical_expression)`
/// pair directly from clean core `alfars_expr` AST/operator contracts (zero
/// `alfars_expr::legacy` dependencies).
pub fn derive_canonical_factor_definition_id(
    expression: &str,
    market: &str,
) -> Result<(String, String), LabError> {
    use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
    use alfars_contracts::domain_ids::expr::FactorDefinitionId;

    use super::research_profile::{CanonicalBytes, canonical_text, frequency_tag};

    let err = |detail: String| LabError::DistributedResearch {
        code: DistributedResearchErrorCode::InvalidResult,
        detail,
    };
    let _ = canonical_text(market, "market").map_err(err)?;
    let operators = alfars_expr::OperatorRegistry::platform();
    let checked = alfars_expr::parse_checked_program(expression, &operators).map_err(|error| {
        err(format!(
            "recommended factor expression is invalid: {error:?}"
        ))
    })?;
    checked
        .exact_matches_registry(&operators)
        .map_err(|error| {
            err(format!(
                "recommended factor definition is invalid: {error:?}"
            ))
        })?;
    checked.require_executable(&operators).map_err(|error| {
        err(format!(
            "recommended factor definition is invalid: {error:?}"
        ))
    })?;
    let expr = checked.normalized();
    expr.admit().map_err(|error| {
        err(format!(
            "recommended factor definition is invalid: {error:?}"
        ))
    })?;
    let canonical_expression =
        expr.canonical_for_version("expr-canonical-v2")
            .map_err(|error| {
                err(format!(
                    "recommended factor definition is invalid: {error:?}"
                ))
            })?;
    let closure = collect_operator_closure(&expr.operators(), &operators).map_err(|detail| {
        err(format!(
            "recommended factor definition is invalid: {detail}"
        ))
    })?;
    let mut dependency_fields = expr.inputs();
    for entry in &closure {
        let operator = operators.get(&entry.operator_id).ok_or_else(|| {
            err(format!(
                "recommended factor definition unknown operator '{}'",
                entry.operator_id.0
            ))
        })?;
        for dependency in &operator.dependencies {
            if let alfars_expr::OperatorDepKind::Field(field) = &dependency.kind {
                dependency_fields.push(field.clone());
            }
        }
    }
    dependency_fields.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
    dependency_fields.dedup_by(|left, right| left.0 == right.0);

    let mut identity = CanonicalBytes::domain(b"alfars.factor-definition\0");
    identity.string(&canonical_expression);
    identity.string("expr-canonical-v2");
    identity.string("expr-construction-v1");
    identity.len(closure.len()).map_err(err)?;
    for entry in &closure {
        identity.string(&entry.operator_id.0);
        identity.u32(entry.operator_version.0);
        identity.string(&entry.contract_fingerprint);
        identity.u16(entry.construction_schema_version);
        identity.string(&entry.construction_fingerprint);
    }
    identity.u16(frequency_tag(checked.root_frequency()));
    identity.u8(0); // cs_pipeline = None
    identity.len(dependency_fields.len()).map_err(err)?;
    for field in &dependency_fields {
        identity.string(&field.0);
    }
    let id = FactorDefinitionId::from_digest(identity.as_bytes());
    Ok((id.as_str().to_string(), canonical_expression))
}

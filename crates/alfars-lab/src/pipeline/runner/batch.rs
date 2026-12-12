//! Multi-pipeline shared-factor deduplication batch execution, Matrix-vs-Pseudo-Prod
//! parity auditing, and physical in-memory future-truncation auditing on `AlfarsLab`
//! (`ADR-020` Stage 2, Cluster #5).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::NaiveDate;

use alfars_portfolio::LotRoundingPolicy;
use alfars_strat::LiveRefitMode;

use super::execute::PipelineRunner;
use super::helpers::{
    ExternalFactorPanel, PipelineBookConfig, RawMatrix, TruncationViolation,
    effective_pipeline_factors, eval_lagged_factors_batch, eval_universe_mask_raw,
    format_trading_ymd, invalid_arg, naive_window_to_date_range, register_pipeline_universes,
};
use super::parity::{
    compare_aligned_matrices_detailed, compare_universe_matrices_detailed, update_per_key_max,
};
use super::pseudo_types::{
    PseudoProdCacheContext, PseudoProdOutcome, PseudoProdParityReport, PseudoProdRequest,
    RoutingTableInput,
};
use super::types::{
    PipelineRunOptions, PipelineRunOutcome, TruncationAuditOutcome, TruncationTableAuditOptions,
};
use crate::data::dataspec::cutoff_date_to_timestamp;
use crate::data::factor_record::FactorValueRecord;
use crate::error::LabError;
use crate::execution::reports::ExecutionSpec;
use crate::governance::trial_ledger::{TrialLedgerMode, TrialScopeKey, TrialSplitRole};
use crate::pipeline::spec::{
    PipelineSpec, TruncationAuditReport, TruncationAuditRow, UniverseSpecDto,
};
use crate::session::{AlfarsLab, DataSpecOrigin, DynamicUniverseDef, InMemoryLabState};

/// Single named pipeline entry submitted to [`PipelineRunner::run_pipelines_batch`].
pub struct PipelineBatchEntry<'a> {
    pub name: String,
    pub spec: &'a PipelineSpec,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub fingerprint_override: Option<String>,
}

/// Shared execution options for [`PipelineRunner::run_pipelines_batch`].
#[derive(Clone, Default)]
pub struct PipelineBatchOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub inference_window: Option<(NaiveDate, NaiveDate)>,
    pub default_mask: Option<String>,
    pub max_threads: Option<usize>,
    pub run_backtest: bool,
    pub record_trial_ledger: bool,
}

/// Multi-pipeline batch outcome with optional `TrialLedger` cumulative `n_eff` / `dsr_cum`.
#[derive(Debug)]
pub struct PipelineBatchOutcome {
    pub runs: Vec<(String, PipelineRunOutcome)>,
    pub n_eff: Option<f64>,
    pub dsr_cum: BTreeMap<String, f64>,
}

/// Options for Matrix-vs-Pseudo-Prod parity auditing via [`PipelineRunner::audit_parity_for_lab`].
#[derive(Clone)]
pub struct ParityAuditOptions {
    pub fit_window: Option<(NaiveDate, NaiveDate)>,
    pub window: Option<(NaiveDate, NaiveDate)>,
    pub initial_cash: f64,
    pub lot_rounding: Option<LotRoundingPolicy>,
    pub sell_before_buy: bool,
    pub refit_mode: LiveRefitMode,
    pub execution_override: Option<ExecutionSpec>,
    pub max_threads: Option<usize>,
    pub default_mask: Option<String>,
    pub optimizer: Option<PipelineBookConfig>,
    pub external_factors: BTreeMap<String, ExternalFactorPanel>,
    pub cache_context: Option<PseudoProdCacheContext>,
    pub fingerprint_override: Option<String>,
}

impl Default for ParityAuditOptions {
    fn default() -> Self {
        Self {
            fit_window: None,
            window: None,
            initial_cash: 1_000_000.0,
            lot_rounding: None,
            sell_before_buy: true,
            refit_mode: LiveRefitMode::AnchoredCadence,
            execution_override: None,
            max_threads: None,
            default_mask: None,
            optimizer: None,
            external_factors: BTreeMap::new(),
            cache_context: None,
            fingerprint_override: None,
        }
    }
}

/// Structured result returned by [`PipelineRunner::audit_parity_for_lab`].
#[derive(Debug)]
pub struct ParityAuditOutcome {
    pub matrix_run: PipelineRunOutcome,
    pub pseudo_prod: PseudoProdOutcome,
    pub parity: PseudoProdParityReport,
}

fn lot_rounding_as_str(policy: LotRoundingPolicy) -> &'static str {
    match policy {
        LotRoundingPolicy::Floor => "floor",
        LotRoundingPolicy::Nearest => "nearest",
        LotRoundingPolicy::GreedyTopup => "greedy_topup",
    }
}

enum TruncSource {
    DataSpec(Box<DataSpecOrigin>),
    InMemory(Box<InMemoryLabState>),
}

type TruncLabOutputs = (
    RawMatrix,
    Option<RawMatrix>,
    Option<RawMatrix>,
    BTreeMap<String, RawMatrix>,
);

struct TruncBranchOutput {
    signal: RawMatrix,
    opt: Option<RawMatrix>,
    univ_raw: Option<RawMatrix>,
    extra_univs: BTreeMap<String, RawMatrix>,
    elapsed_ms: f64,
}

struct TruncWorkerContext<'a> {
    trunc_source: TruncSource,
    spec: &'a PipelineSpec,
    opts: &'a TruncationTableAuditOptions,
    orig_start: NaiveDate,
    budget_max_bytes: Option<u64>,
    budget_max_threads: Option<usize>,
    branch_max_threads: Option<usize>,
    parent_universes: Vec<DynamicUniverseDef>,
    audit_mask_name: Option<String>,
    extra_universes: Vec<String>,
}

/// Partition thread and byte budgets fairly across `branches` (`1 + n_trunc_workers`)
/// concurrent audit branches so parallel full + truncated runs never oversubscribe CPU
/// or memory by 3x.
fn partition_truncation_budgets(
    opts_max_threads: Option<usize>,
    lab_budget_threads: Option<usize>,
    lab_budget_bytes: Option<u64>,
    branches: usize,
) -> (Option<usize>, Option<usize>, Option<u64>) {
    if branches <= 1 {
        return (opts_max_threads, lab_budget_threads, lab_budget_bytes);
    }
    let total_threads = opts_max_threads.or(lab_budget_threads).unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    });
    let per_branch_threads = (total_threads / branches).max(1);
    let per_branch_bytes = lab_budget_bytes.map(|total| (total / (branches as u64)).max(1));
    (
        Some(per_branch_threads),
        Some(per_branch_threads),
        per_branch_bytes,
    )
}

fn run_one_truncated_branch(
    ctx: &TruncWorkerContext<'_>,
    t_star: NaiveDate,
) -> Result<TruncBranchOutput, LabError> {
    let branch_t0 = Instant::now();
    let (mut trunc_lab, _) = match &ctx.trunc_source {
        TruncSource::DataSpec(origin) => origin.clone_truncated_lab(t_star)?,
        TruncSource::InMemory(state) => state.clone_truncated_lab(t_star)?,
    };

    let run_res: Result<TruncLabOutputs, LabError> = (|| {
        if ctx.budget_max_bytes.is_some() || ctx.budget_max_threads.is_some() {
            trunc_lab.set_budget(ctx.budget_max_bytes, ctx.budget_max_threads)?;
        }
        trunc_lab.set_cutoff(cutoff_date_to_timestamp(t_star))?;
        let dr = naive_window_to_date_range((ctx.orig_start, t_star), "trunc_data_range")?;
        trunc_lab.set_data_range(dr)?;

        for def in &ctx.parent_universes {
            trunc_lab.define_universe_spec(&def.name, &def.expr, def.parent.as_deref())?;
        }
        if !ctx.spec.universes.is_empty() {
            register_pipeline_universes(&mut trunc_lab, &ctx.spec.universes)?;
        }

        let trunc_univ = if let Some(ref m) = ctx.audit_mask_name {
            Some(eval_universe_mask_raw(&mut trunc_lab, m)?)
        } else {
            None
        };
        let mut trunc_extra_univs: BTreeMap<String, RawMatrix> = BTreeMap::new();
        for u in &ctx.extra_universes {
            trunc_extra_univs.insert(u.clone(), eval_universe_mask_raw(&mut trunc_lab, u)?);
        }

        let clamped_inf = ctx.opts.inference_window.map(|(s, e)| (s, e.min(t_star)));
        let trunc_run_opts = PipelineRunOptions {
            fit_window: ctx.opts.fit_window,
            inference_window: clamped_inf,
            optimizer: ctx.opts.optimizer.clone(),
            external_factors: ctx.opts.external_factors.clone(),
            default_mask: ctx.opts.default_mask.clone(),
            max_threads: ctx.branch_max_threads,
            run_backtest: false,
            closed_loop_backtest: false,
            precomputed_factors: None,
            strategy_name_override: None,
            record_trial_ledger: false,
            fingerprint_override: ctx.opts.fingerprint_override.clone(),
        };
        let trunc_run = PipelineRunner::run(&mut trunc_lab, ctx.spec, &trunc_run_opts)?;
        let trunc_sig = trunc_run
            .signal
            .to_raw_matrix(&trunc_lab, &trunc_run.models)?;
        let trunc_opt = trunc_run.opt.as_ref().map(RawMatrix::from_opt_result);
        Ok((trunc_sig, trunc_opt, trunc_univ, trunc_extra_univs))
    })();

    let _ = trunc_lab.close();
    let (signal, opt, univ_raw, extra_univs) = run_res?;
    Ok(TruncBranchOutput {
        signal,
        opt,
        univ_raw,
        extra_univs,
        elapsed_ms: branch_t0.elapsed().as_secs_f64() * 1000.0,
    })
}

impl PipelineRunner {
    /// Deduplicate shared `(effective_mask, expr)` factors across all pipelines, evaluate
    /// each unique factor once via [`eval_lagged_factors_batch`], execute each pipeline
    /// reusing the shared factor cache, and query `TrialLedger` `n_eff` / `dsr_cum` when active
    /// (`AF-101`).
    pub fn run_pipelines_batch(
        lab: &mut AlfarsLab,
        entries: &[PipelineBatchEntry<'_>],
        opts: &PipelineBatchOptions,
    ) -> Result<PipelineBatchOutcome, LabError> {
        lab.ensure_open()?;
        if entries.is_empty() {
            return Err(invalid_arg(
                "run_pipelines requires a non-empty {name: Pipeline} mapping",
            ));
        }

        let default_mask_clean = opts
            .default_mask
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let mut seen_univs: BTreeSet<String> = BTreeSet::new();
        let mut all_univ_dtos: Vec<UniverseSpecDto> = Vec::new();
        let mut grouped_exprs: BTreeMap<Option<String>, BTreeSet<String>> = BTreeMap::new();

        for entry in entries {
            for dto in &entry.spec.universes {
                if seen_univs.insert(dto.name.clone()) {
                    all_univ_dtos.push(dto.clone());
                }
            }
            let eff_mask = entry
                .spec
                .mask
                .clone()
                .filter(|s| !s.is_empty())
                .or_else(|| default_mask_clean.clone());
            let set = grouped_exprs.entry(eff_mask).or_default();
            let eff_factors = effective_pipeline_factors(&entry.spec.factors);
            for (k, expr) in &eff_factors {
                if !entry.external_factors.contains_key(k) {
                    set.insert(expr.clone());
                }
            }
        }

        if !all_univ_dtos.is_empty() {
            register_pipeline_universes(lab, &all_univ_dtos)?;
        }

        // Evaluate shared factor union once per unique effective mask.
        let mut shared_cache: HashMap<(Option<String>, String), FactorValueRecord> = HashMap::new();
        for (mask_opt, expr_set) in grouped_exprs {
            if expr_set.is_empty() {
                continue;
            }
            let mut key_to_expr: Vec<(String, String)> = Vec::with_capacity(expr_set.len());
            for (idx, expr) in expr_set.into_iter().enumerate() {
                key_to_expr.push((format!("__shared_f_{idx}"), expr));
            }
            let evaluated = eval_lagged_factors_batch(
                lab,
                &key_to_expr,
                mask_opt.as_deref(),
                opts.max_threads,
            )?;
            for (key, expr) in key_to_expr {
                if let Some(rec) = evaluated.get(&key) {
                    shared_cache.insert((mask_opt.clone(), expr), rec.clone());
                }
            }
        }

        // Execute each pipeline reusing only its needed subset from the shared cache.
        let mut runs: Vec<(String, PipelineRunOutcome)> = Vec::with_capacity(entries.len());
        let mut name_to_fp: Vec<(String, String)> = Vec::with_capacity(entries.len());

        for entry in entries {
            let eff_mask = entry
                .spec
                .mask
                .clone()
                .filter(|s| !s.is_empty())
                .or_else(|| default_mask_clean.clone());
            let eff_factors = effective_pipeline_factors(&entry.spec.factors);
            let mut entry_cache: HashMap<(Option<String>, String), FactorValueRecord> =
                HashMap::with_capacity(eff_factors.len());
            for (k, expr) in &eff_factors {
                if !entry.external_factors.contains_key(k) {
                    let cache_key = (eff_mask.clone(), expr.clone());
                    if let Some(rec) = shared_cache.get(&cache_key) {
                        entry_cache.insert(cache_key, rec.clone());
                    }
                }
            }
            let run_opts = PipelineRunOptions {
                fit_window: opts.fit_window,
                inference_window: opts.inference_window,
                optimizer: entry.optimizer.clone(),
                external_factors: entry.external_factors.clone(),
                default_mask: default_mask_clean.clone(),
                max_threads: opts.max_threads,
                run_backtest: opts.run_backtest,
                closed_loop_backtest: false,
                precomputed_factors: Some(entry_cache),
                strategy_name_override: Some(entry.name.clone()),
                record_trial_ledger: opts.record_trial_ledger,
                fingerprint_override: entry.fingerprint_override.clone(),
            };
            let outcome = Self::run(lab, entry.spec, &run_opts)?;
            let fp = entry
                .fingerprint_override
                .clone()
                .unwrap_or_else(|| outcome.fingerprint.clone());
            name_to_fp.push((entry.name.clone(), fp));
            runs.push((entry.name.clone(), outcome));
        }

        // Query TrialLedger for cumulative n_eff / dsr_cum when active.
        let mut n_eff: Option<f64> = None;
        let mut dsr_cum: BTreeMap<String, f64> = BTreeMap::new();
        if lab.trial_ledger_mode() != TrialLedgerMode::Off {
            let asset_class = lab
                .trial_ledger()
                .map_or("default", |l| l.config().asset_class.as_str())
                .to_string();
            let (window_start, window_end) = opts
                .inference_window
                .map(|(s, e)| {
                    (
                        s.format("%Y-%m-%d").to_string(),
                        e.format("%Y-%m-%d").to_string(),
                    )
                })
                .unwrap_or_else(|| (String::new(), String::new()));
            let scope = TrialScopeKey {
                asset_class,
                split_role: TrialSplitRole::Val,
                window_start,
                window_end,
            };
            if let Ok(summary) = lab.query_strategy_ledger(&scope)
                && summary.n_strategies > 0
            {
                if summary.n_eff.is_finite() {
                    n_eff = Some(summary.n_eff);
                }
                for (strat_name, fp) in &name_to_fp {
                    if let Some(entry) = summary
                        .entries
                        .iter()
                        .find(|e| e.record.pipeline_fingerprint == *fp)
                        && entry.cumulative_dsr.is_finite()
                    {
                        dsr_cum.insert(strat_name.clone(), entry.cumulative_dsr);
                    }
                }
            }
        }

        Ok(PipelineBatchOutcome {
            runs,
            n_eff,
            dsr_cum,
        })
    }

    /// Align `execution_override` / `lot_rounding` onto a cloned `PipelineSpec`, run both
    /// matrix backtest ([`PipelineRunner::run`]) and chronological bar-mode pseudo-production
    /// ([`PipelineRunner::run_pseudo_prod`]), and return the structured parity report (`AF-152`).
    pub fn audit_parity_for_lab(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        opts: &ParityAuditOptions,
    ) -> Result<ParityAuditOutcome, LabError> {
        lab.ensure_open()?;

        let mut matrix_spec = spec.clone();
        if let Some(ref exec_ov) = opts.execution_override {
            matrix_spec.execution = Some(exec_ov.clone());
        }
        if let Some(lr) = opts.lot_rounding
            && let Some(ref mut ex) = matrix_spec.execution
        {
            ex.lot_rounding = lot_rounding_as_str(lr).to_string();
        }

        let matrix_opts = PipelineRunOptions {
            fit_window: opts.fit_window,
            inference_window: opts.window,
            optimizer: opts.optimizer.clone(),
            external_factors: opts.external_factors.clone(),
            default_mask: opts.default_mask.clone(),
            max_threads: opts.max_threads,
            run_backtest: true,
            closed_loop_backtest: false,
            precomputed_factors: None,
            strategy_name_override: None,
            record_trial_ledger: true,
            fingerprint_override: opts.fingerprint_override.clone(),
        };
        let matrix_run = Self::run(lab, &matrix_spec, &matrix_opts)?;

        let routing_table = lab.in_memory_state().map(|s| RoutingTableInput {
            table: Arc::clone(&s.table),
            env_opts: s.env_opts.clone(),
            physical_date_col: s.physical_date_col.clone(),
            physical_symbol_col: s.physical_symbol_col.clone(),
        });
        let pp_req = PseudoProdRequest {
            fit_window: opts.fit_window,
            window: opts.window,
            initial_cash: opts.initial_cash,
            matching: "bar".to_string(),
            intraday_sources: None,
            lot_rounding: opts
                .lot_rounding
                .map(|lr| lot_rounding_as_str(lr).to_string()),
            sell_before_buy: opts.sell_before_buy,
            refit_mode: opts.refit_mode,
            execution: opts.execution_override.clone(),
            matching_symbol_field: None,
            optimizer: opts.optimizer.clone(),
            external_factors: opts.external_factors.clone(),
            default_mask: opts.default_mask.clone(),
            max_threads: None,
            cache_context: opts.cache_context.clone(),
            routing_table,
        };
        let pseudo_prod = Self::run_pseudo_prod(lab, spec, &pp_req)?;

        let mat_sig = matrix_run.signal.to_raw_matrix(lab, &matrix_run.models)?;
        let mat_opt = matrix_run.opt.as_ref().map(RawMatrix::from_opt_result);
        let mut mat_status_by_date: HashMap<String, String> = HashMap::new();
        if let Some(ref o) = matrix_run.opt {
            for (d, st) in o
                .diagnostics
                .dates
                .iter()
                .zip(o.diagnostics.solver_status.iter())
            {
                mat_status_by_date.insert(d.clone(), st.clone());
            }
        }
        let mut mat_ret_by_date: HashMap<String, f64> = HashMap::new();
        if let Some(ref bt) = matrix_run.backtest {
            for (&d, &r) in bt.dates.iter().zip(bt.returns.iter()) {
                mat_ret_by_date.insert(format_trading_ymd(d), r);
            }
        }

        let parity = pseudo_prod.compare_matrix_raw(
            Some(&mat_sig),
            mat_opt.as_ref(),
            &mat_status_by_date,
            &mat_ret_by_date,
            1e-6,
            1e-3,
            0.05,
        )?;

        Ok(ParityAuditOutcome {
            matrix_run,
            pseudo_prod,
            parity,
        })
    }

    /// Execute pure-Rust physical future-truncation audit directly against a direct-booted
    /// `AlfarsLab`'s retained [`InMemoryLabState`] / `DataSpec` origin (zero temp Parquet
    /// files) across all `cutoffs` (`AF-100`).
    pub fn audit_truncation_for_lab(
        lab: &mut AlfarsLab,
        spec: &PipelineSpec,
        cutoffs: &[NaiveDate],
        tol: f64,
        opts: &TruncationTableAuditOptions,
    ) -> Result<TruncationAuditOutcome, LabError> {
        let audit_t0 = Instant::now();
        lab.ensure_open()?;
        if cutoffs.is_empty() {
            return Err(invalid_arg(
                "audit_truncation requires at least one trunc_date",
            ));
        }
        if !tol.is_finite() || tol < 0.0 {
            return Err(invalid_arg(format!(
                "tol must be finite >= 0.0 (got {tol})"
            )));
        }

        let trunc_source = if let Some(origin) = lab.data_spec_origin()
            && lab
                .in_memory_state()
                .is_none_or(|st| st.table_generation == 0)
        {
            TruncSource::DataSpec(Box::new(origin.clone()))
        } else if let Some(st) = lab.in_memory_state() {
            let mut cloned = st.clone();
            if let Some(ref phys_col) = opts.physical_date_col {
                cloned.physical_date_col = phys_col.clone();
            }
            TruncSource::InMemory(Box::new(cloned))
        } else {
            return Err(LabError::Internal(
                "lab.audit_truncation() requires a Lab built via AlfarsLab.from_parquet(...) or \
                 AlfarsLab.from_dataframe(...) so source rows can be physically truncated"
                    .into(),
            ));
        };

        let dr = lab.data_range().ok_or_else(|| {
            invalid_arg("audit_truncation requires lab.set_data_range(...) to be configured")
        })?;
        let orig_start = NaiveDate::try_from(dr.start())
            .map_err(|_| invalid_arg("audit_truncation data_range start out of range"))?;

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

        let orig_budget_bytes = lab.budget_max_bytes();
        let orig_budget_threads = lab.budget_max_threads();
        let eff_parallel = opts
            .max_threads
            .or(orig_budget_threads)
            .is_none_or(|t| t > 1);
        let n_trunc = cutoffs.len();
        let n_trunc_workers = if eff_parallel { n_trunc.min(2) } else { 0 };
        let branches = 1 + n_trunc_workers;
        let (branch_opts_threads, branch_budget_threads, branch_budget_bytes) =
            partition_truncation_budgets(
                opts.max_threads,
                orig_budget_threads,
                orig_budget_bytes,
                branches,
            );

        let worker_ctx = TruncWorkerContext {
            trunc_source,
            spec,
            opts,
            orig_start,
            budget_max_bytes: branch_budget_bytes,
            budget_max_threads: branch_budget_threads,
            branch_max_threads: branch_opts_threads,
            parent_universes: lab.field_universes_topo_ordered(),
            audit_mask_name: audit_mask_name.clone(),
            extra_universes: extra_universes.clone(),
        };

        let run_full = |lab_ref: &mut AlfarsLab| -> Result<TruncBranchOutput, LabError> {
            let t0 = Instant::now();
            let full_run_opts = PipelineRunOptions {
                fit_window: opts.fit_window,
                inference_window: opts.inference_window,
                optimizer: opts.optimizer.clone(),
                external_factors: opts.external_factors.clone(),
                default_mask: opts.default_mask.clone(),
                max_threads: branch_opts_threads,
                run_backtest: false,
                closed_loop_backtest: false,
                precomputed_factors: None,
                strategy_name_override: None,
                record_trial_ledger: false,
                fingerprint_override: opts.fingerprint_override.clone(),
            };
            let full_run = Self::run(lab_ref, spec, &full_run_opts)?;
            let full_sig = full_run.signal.to_raw_matrix(lab_ref, &full_run.models)?;
            let full_opt = full_run.opt.as_ref().map(RawMatrix::from_opt_result);
            let full_univ = if let Some(ref m) = audit_mask_name {
                Some(eval_universe_mask_raw(lab_ref, m)?)
            } else {
                None
            };
            let mut full_extra_univs: BTreeMap<String, RawMatrix> = BTreeMap::new();
            for u in &extra_universes {
                full_extra_univs.insert(u.clone(), eval_universe_mask_raw(lab_ref, u)?);
            }
            Ok(TruncBranchOutput {
                signal: full_sig,
                opt: full_opt,
                univ_raw: full_univ,
                extra_univs: full_extra_univs,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            })
        };

        if eff_parallel && (branch_budget_bytes.is_some() || branch_budget_threads.is_some()) {
            lab.set_budget(branch_budget_bytes, branch_budget_threads)?;
        }
        let branch_outcome: Result<(TruncBranchOutput, Vec<TruncBranchOutput>), LabError> =
            if eff_parallel {
                let queue = Mutex::new(
                    cutoffs
                        .iter()
                        .copied()
                        .enumerate()
                        .collect::<VecDeque<(usize, NaiveDate)>>(),
                );
                let results: Mutex<Vec<Option<Result<TruncBranchOutput, LabError>>>> =
                    Mutex::new((0..n_trunc).map(|_| None).collect());
                let full_res: Mutex<Option<Result<TruncBranchOutput, LabError>>> = Mutex::new(None);

                std::thread::scope(|s| {
                    let full_handle = s.spawn(|| {
                        let r = run_full(lab);
                        if let Ok(mut guard) = full_res.lock() {
                            *guard = Some(r);
                        }
                    });
                    let mut trunc_handles = Vec::with_capacity(n_trunc_workers);
                    for _ in 0..n_trunc_workers {
                        trunc_handles.push(s.spawn(|| {
                            loop {
                                let next = queue.lock().ok().and_then(|mut q| q.pop_front());
                                let Some((idx, t_star)) = next else {
                                    break;
                                };
                                let r = run_one_truncated_branch(&worker_ctx, t_star);
                                if let Ok(mut guard) = results.lock()
                                    && let Some(slot) = guard.get_mut(idx)
                                {
                                    *slot = Some(r);
                                }
                            }
                        }));
                    }
                    let _ = full_handle.join();
                    for h in trunc_handles {
                        let _ = h.join();
                    }
                });

                (|| {
                    let full = full_res
                        .into_inner()
                        .map_err(|_| LabError::Internal("full branch lock poisoned".into()))?
                        .ok_or_else(|| LabError::Internal("full branch panicked".into()))??;
                    let raw_truncs = results.into_inner().map_err(|_| {
                        LabError::Internal("truncation results lock poisoned".into())
                    })?;
                    let mut outs = Vec::with_capacity(n_trunc);
                    for slot in raw_truncs {
                        outs.push(slot.ok_or_else(|| {
                            LabError::Internal("truncation worker panicked".into())
                        })??);
                    }
                    Ok((full, outs))
                })()
            } else {
                (|| {
                    let full = run_full(lab)?;
                    let mut outs = Vec::with_capacity(cutoffs.len());
                    for &t_star in cutoffs {
                        outs.push(run_one_truncated_branch(&worker_ctx, t_star)?);
                    }
                    Ok((full, outs))
                })()
            };
        if eff_parallel && (branch_budget_bytes.is_some() || branch_budget_threads.is_some()) {
            let _ = lab.set_budget(orig_budget_bytes, orig_budget_threads);
        }
        let (full_out, trunc_outs) = branch_outcome?;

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

        for (t_iso, trunc_out) in trunc_isos.iter().zip(trunc_outs.iter()) {
            let mut univ_mismatches: usize = 0;
            if let (Some(fu), Some(tu)) = (&full_out.univ_raw, &trunc_out.univ_raw) {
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
                if let (Some(fu), Some(tu)) = (
                    full_out.extra_univs.get(u_name),
                    trunc_out.extra_univs.get(u_name),
                ) {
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
                &full_out.signal,
                &trunc_out.signal,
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
            if let (Some(f_opt), Some(t_opt)) = (&full_out.opt, &trunc_out.opt) {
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
                elapsed_ms: (trunc_out.elapsed_ms * 100.0).round() / 100.0,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_truncation_budgets_prevents_cpu_and_memory_oversubscription() {
        // 3 branches (1 full + 2 truncated) divide 12 threads -> 4/branch and 9 GiB -> 3 GiB/branch.
        let (t_opt, t_bud, b_bud) =
            partition_truncation_budgets(Some(12), Some(12), Some(9_000_000_000), 3);
        assert_eq!(t_opt, Some(4));
        assert_eq!(t_bud, Some(4));
        assert_eq!(b_bud, Some(3_000_000_000));

        // Fewer threads than branches clamps cleanly to 1/branch.
        let (t_opt2, t_bud2, b_bud2) = partition_truncation_budgets(Some(2), None, None, 3);
        assert_eq!(t_opt2, Some(1));
        assert_eq!(t_bud2, Some(1));
        assert_eq!(b_bud2, None);

        // Single-branch serial path keeps original budgets intact.
        assert_eq!(
            partition_truncation_budgets(Some(1), Some(4), Some(1_000), 1),
            (Some(1), Some(4), Some(1_000))
        );
    }
}

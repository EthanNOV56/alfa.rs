//! Lifecycle, factory, session configuration, declarative warehouse binding,
//! governance, and trial-ledger helper bodies backing `PyLab`.

use std::path::PathBuf;
use std::sync::{Arc, TryLockError};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDateTime, PyDict, PyString};

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::{Clock, DateRange, SystemClock, Timestamp};
use alfars_lab::{AlfarsLab, LabError};

use super::state::{PyLab, checked_lab, from_env_inner};
use crate::conversions::{
    expand_tilde, lab_err, naive_date_to_temporal, normalize_naive_date, positive_u64_arg,
    positive_usize_arg, ts_from_py,
};
use crate::data_env::PyDataEnv;
use crate::declarative_warehouse::{
    PyFactorWarehouseConfig, parse_opt_iso_date, resolve_store_dir_arg,
};
use crate::factor::PyFactor;
use crate::governance::{
    PyDeploymentRecord, PyGateReport, PyGateRequest, PyIncidentProtocol, PyReleasePlan,
    PyTelemetryEvent, PyWatchdogReport,
};
use crate::reports::{PyEpochView, PyExecutionSpec};
use crate::trial_ledger::{
    FactorTrialRecordArgs, PyFactorLedgerReport, PyStrategyLedgerReport, PyTrialLedgerConfig,
    StrategyTrialRecordArgs, build_factor_trial_record, build_scope_key,
    build_strategy_trial_record, build_test_unseal_record, extract_opt_scope_window,
    extract_scope_window, factor_summary_to_py, map_ledger_err, mode_to_str,
    strategy_summary_to_py, test_unseal_summary_to_py,
};

pub(super) struct ResearchStoreArgs<'a, 'py> {
    pub(super) root: &'a Bound<'py, PyAny>,
    pub(super) schema: String,
    pub(super) max_key_bytes: &'a Bound<'py, PyAny>,
    pub(super) max_record_bytes: &'a Bound<'py, PyAny>,
    pub(super) max_records: &'a Bound<'py, PyAny>,
    pub(super) max_state_bytes: &'a Bound<'py, PyAny>,
    pub(super) max_stale_tmp_entries: &'a Bound<'py, PyAny>,
    pub(super) max_task_allocation_bytes: &'a Bound<'py, PyAny>,
}

pub(super) struct ConfigureFactorWarehouseArgs<'a, 'py> {
    pub(super) config: Option<&'a Bound<'py, PyAny>>,
    pub(super) asset_class: Option<&'a str>,
    pub(super) is_val_max_date: Option<&'a Bound<'py, PyAny>>,
    pub(super) fdr_method: Option<&'a str>,
    pub(super) fdr_alpha: Option<f64>,
    pub(super) minimum_effect: Option<f64>,
    pub(super) desired_power: Option<f64>,
    pub(super) min_monotonicity: Option<f64>,
    pub(super) min_coverage: Option<f64>,
    pub(super) min_finite_ratio: Option<f64>,
    pub(super) require_truncation_audit: Option<bool>,
    pub(super) actor: Option<&'a str>,
    pub(super) family: Option<&'a str>,
    pub(super) groups: Option<usize>,
    pub(super) ic_horizon: Option<usize>,
    pub(super) ic_horizons: Option<Vec<usize>>,
    pub(super) execution: Option<&'a str>,
}

pub(super) struct RecordFactorTrialArgs<'a, 'py> {
    pub(super) scope_window: &'a Bound<'py, PyAny>,
    pub(super) label_spec: String,
    pub(super) expr_hash: String,
    pub(super) factor_name: String,
    pub(super) mean_ic: f64,
    pub(super) hac_t: f64,
    pub(super) p_value: f64,
    pub(super) dataset_fingerprint: Option<String>,
}

pub(super) struct RecordStrategyTrialArgs<'a, 'py> {
    pub(super) scope_window: &'a Bound<'py, PyAny>,
    pub(super) pipeline_fingerprint: String,
    pub(super) exec_fingerprint: String,
    pub(super) strategy_name: String,
    pub(super) sharpe_ann: f64,
    pub(super) daily_dates: &'a Bound<'py, PyAny>,
    pub(super) daily_returns: &'a Bound<'py, PyAny>,
    pub(super) skewness: f64,
    pub(super) excess_kurtosis: f64,
    pub(super) dataset_fingerprint: Option<String>,
}

pub(super) fn close_lab(lab_py: &PyLab, py: Python<'_>) -> PyResult<()> {
    enum CloseError {
        Runtime(&'static str),
        Lab(LabError),
    }

    let research_server = Arc::clone(&lab_py.research_server);
    let inner = Arc::clone(&lab_py.inner);
    let distributed = Arc::clone(&lab_py.distributed);
    py.detach(move || {
        let server = research_server.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => CloseError::Runtime("Lab is busy"),
            TryLockError::Poisoned(_) => CloseError::Runtime("Lab server lock is poisoned"),
        })?;
        if server.is_some() {
            return Err(CloseError::Runtime(
                "stop the research coordinator before closing Lab",
            ));
        }
        let mut lab = inner.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => CloseError::Runtime("Lab is busy"),
            TryLockError::Poisoned(_) => CloseError::Runtime("Lab resource lock is poisoned"),
        })?;
        let mut distributed = distributed.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => CloseError::Runtime("Lab is busy"),
            TryLockError::Poisoned(_) => {
                CloseError::Runtime("Lab distributed coordinator lock is poisoned")
            }
        })?;
        if distributed
            .as_ref()
            .is_some_and(alfars_distributed::DistributedResearchCoordinator::is_running)
        {
            return Err(CloseError::Runtime(
                "stop the research coordinator before closing Lab",
            ));
        }
        *distributed = None;
        lab.close().map_err(CloseError::Lab)
    })
    .map_err(|error| match error {
        CloseError::Runtime(msg) => PyRuntimeError::new_err(msg),
        CloseError::Lab(err) => lab_err(err),
    })?;
    if let Ok(mut sess) = lab_py.session.try_lock() {
        sess.default_mask = None;
    }
    Ok(())
}

pub(super) fn from_env_lab(data_env: Option<PyDataEnv>) -> PyResult<PyLab> {
    let mut lab = from_env_inner();
    if let Some(env) = data_env {
        let version = alfars_core::ids::DataVersion {
            dataset: alfars_core::ids::DatasetHandle::new(1),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: format!(
                "env:{}:{}",
                env.scope,
                env.default_1d.as_deref().unwrap_or("none")
            ),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        let pool = alfars_data::DataPool::new(version);
        lab.bind_data_pool(pool);
        lab.bind_profile(&env.scope, None);
    }
    Ok(PyLab::from_inner(lab))
}

pub(super) fn from_research_store_lab(args: ResearchStoreArgs<'_, '_>) -> PyResult<PyLab> {
    let config = alfars_persistence::ResearchLocalPersistenceConfig {
        root: args.root.extract::<PathBuf>()?,
        limits: alfars_persistence::PersistenceLimits {
            max_key_bytes: positive_usize_arg("max_key_bytes", args.max_key_bytes)?,
            max_record_bytes: positive_u64_arg("max_record_bytes", args.max_record_bytes)?,
            max_records: positive_usize_arg("max_records", args.max_records)?,
            max_state_bytes: positive_u64_arg("max_state_bytes", args.max_state_bytes)?,
            max_stale_tmp_entries: positive_usize_arg(
                "max_stale_tmp_entries",
                args.max_stale_tmp_entries,
            )?,
            max_task_allocation_bytes: positive_usize_arg(
                "max_task_allocation_bytes",
                args.max_task_allocation_bytes,
            )?,
        },
    };
    let clock: Box<dyn Clock> = Box::new(SystemClock::new());
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle(0));
    let lab =
        AlfarsLab::from_research_store(clock, &config, args.schema, audit).map_err(lab_err)?;
    Ok(PyLab::from_inner(lab))
}

pub(super) fn from_config_lab(path: &Bound<'_, PyAny>) -> PyResult<PyLab> {
    if path.cast::<PyDict>().is_ok() {
        return Err(PyTypeError::new_err(
            "from_config(dict) is retired (cr-057alpha §F): pass a TOML path \
             (str/os.PathLike); the empty-dict form is from_env()",
        ));
    }
    let expanded = expand_tilde(path.extract::<PathBuf>()?);
    if let Some((lab, coordinator)) =
        alfars_distributed::open_distributed_coordinator_from_toml(&expanded).map_err(lab_err)?
    {
        return Ok(PyLab::from_inner_distributed(lab, coordinator));
    }
    let env = alfars_data::from_config(&expanded)
        .map_err(|e| PyValueError::new_err(format!("config startup failed: {e:?}")))?;
    let mut lab = from_env_inner();
    let route_1d = env
        .routes
        .get("1d")
        .or(env.master_source.as_ref())
        .cloned()
        .unwrap_or_else(|| "none".to_string());
    let version = alfars_core::ids::DataVersion {
        dataset: alfars_core::ids::DatasetHandle::new(1),
        schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
        fingerprint: format!("config:{}:{}", env.scope, route_1d),
        created_at: Timestamp::from_micros(0),
        supersedes: None,
    };
    lab.bind_data_pool(alfars_data::DataPool::new(version));
    lab.bind_profile(&env.scope, None);
    lab.bind_data_env(env);
    // AF-099: Auto-configure workspace-level [trial_ledger] section from config TOML if present.
    if let Some(mut tl_cfg) =
        alfars_lab::governance::trial_ledger::load_trial_ledger_config_from_toml(&expanded)
            .map_err(map_ledger_err)?
    {
        if !tl_cfg.store_dir.as_os_str().is_empty() {
            tl_cfg.store_dir = expand_tilde(tl_cfg.store_dir);
        }
        lab.set_trial_ledger(tl_cfg).map_err(map_ledger_err)?;
    }
    Ok(PyLab::from_inner(lab))
}

pub(super) fn epoch_view(lab_py: &PyLab) -> PyResult<Option<PyEpochView>> {
    let lab = checked_lab(&lab_py.inner)?;
    Ok(lab.epoch_snapshot().map(|(ts, generation)| {
        let last_micros = ts.micros().saturating_sub(1);
        let last_day = i64::try_from(last_micros)
            .ok()
            .and_then(chrono::DateTime::from_timestamp_micros)
            .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string());
        PyEpochView::from_parts(last_day, i64::from(generation))
    }))
}

pub(super) fn set_cutoff_lab(lab_py: &PyLab, dt: &Bound<'_, PyAny>) -> PyResult<()> {
    let ts = if dt.is_instance_of::<PyDateTime>() {
        ts_from_py(dt)?
    } else {
        let d = normalize_naive_date(dt, "cutoff")?;
        let td = naive_date_to_temporal(d)?;
        let micros = u64::from(td.days() + 1)
            .checked_mul(86_400_000_000)
            .ok_or_else(|| PyValueError::new_err("cutoff timestamp overflow"))?;
        Timestamp::from_micros(micros)
    };
    let mut lab = checked_lab(&lab_py.inner)?;
    lab.set_cutoff(ts).map(|_| ()).map_err(lab_err)
}

pub(super) fn set_data_range_lab(
    lab_py: &PyLab,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let sd = normalize_naive_date(start, "start")?;
    let ed = normalize_naive_date(end, "end")?;
    let s_date = naive_date_to_temporal(sd)?;
    let e_date = naive_date_to_temporal(ed)?;
    let range = DateRange::new(s_date, e_date)
        .ok_or_else(|| PyValueError::new_err("start must be <= end"))?;
    let mut lab = checked_lab(&lab_py.inner)?;
    lab.set_data_range(range).map_err(lab_err)?;
    lab_py
        .session
        .lock()
        .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
        .data_range = Some((sd, ed));
    Ok(())
}

pub(super) fn set_budget_lab(
    lab_py: &PyLab,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
) -> PyResult<()> {
    let mut lab = checked_lab(&lab_py.inner)?;
    lab.set_budget(max_bytes, max_threads)
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyValueError::new_err(detail),
            other => lab_err(other),
        })
}

pub(super) fn budget_dict(lab_py: &PyLab, py: Python<'_>) -> PyResult<Py<PyAny>> {
    let (max_bytes, max_threads) = {
        let lab = checked_lab(&lab_py.inner)?;
        (lab.budget_max_bytes(), lab.budget_max_threads())
    };
    let dict = PyDict::new(py);
    dict.set_item("max_bytes", max_bytes)?;
    dict.set_item("max_threads", max_threads)?;
    Ok(dict.into_any().unbind())
}

pub(super) fn set_default_mask_lab(lab_py: &PyLab, mask: &Bound<'_, PyAny>) -> PyResult<()> {
    drop(checked_lab(&lab_py.inner)?);
    let mut sess = lab_py
        .session
        .lock()
        .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
    if mask.is_none() {
        sess.default_mask = None;
        return Ok(());
    }
    if let Ok(s) = mask.extract::<String>() {
        if s.trim().is_empty() {
            sess.default_mask = None;
        } else {
            sess.default_mask = Some(PyString::new(mask.py(), &s).into_any().unbind());
        }
        return Ok(());
    }
    if mask.extract::<PyRef<'_, PyFactor>>().is_ok() {
        sess.default_mask = Some(mask.clone().unbind());
        return Ok(());
    }
    let ty = mask
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    Err(PyTypeError::new_err(format!(
        "default_mask must be a field/Expr/universe str, Factor, or None (got {ty})"
    )))
}

pub(super) fn set_execution_lab(lab_py: &PyLab, spec: &Bound<'_, PyAny>) -> PyResult<()> {
    drop(checked_lab(&lab_py.inner)?);
    let mut sess = lab_py
        .session
        .lock()
        .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
    if spec.is_none() {
        sess.default_execution = None;
        return Ok(());
    }
    let ex = spec.extract::<PyRef<'_, PyExecutionSpec>>().map_err(|_| {
        let ty = spec
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "unknown".to_string());
        PyTypeError::new_err(format!(
            "execution spec must be ExecutionSpec or None (got {ty})"
        ))
    })?;
    sess.default_execution = Some(ex.inner.clone());
    Ok(())
}

pub(super) fn execution_spec(lab_py: &PyLab) -> PyResult<Option<PyExecutionSpec>> {
    drop(checked_lab(&lab_py.inner)?);
    Ok(lab_py
        .session
        .lock()
        .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
        .default_execution
        .clone()
        .map(|inner| PyExecutionSpec { inner }))
}

pub(super) fn resolve_symbols_lab(lab_py: &PyLab, instruments: Vec<u64>) -> PyResult<Vec<String>> {
    let lab = checked_lab(&lab_py.inner)?;
    let ids: Vec<alfars_core::ids::InstrumentId> = instruments
        .into_iter()
        .map(alfars_core::ids::InstrumentId::new)
        .collect();
    alfars_lab::execution::t2_weights::resolve_symbols(&lab, &ids).map_err(lab_err)
}

pub(super) fn gate_lab(lab_py: &PyLab, request: PyGateRequest) -> PyResult<PyGateReport> {
    let lab = checked_lab(&lab_py.inner)?;
    Ok(PyGateReport {
        inner: lab.gate(&request.inner),
    })
}

pub(super) fn deploy_lab(lab_py: &PyLab, plan: PyReleasePlan) -> PyResult<PyDeploymentRecord> {
    let mut lab = checked_lab(&lab_py.inner)?;
    Ok(PyDeploymentRecord {
        inner: lab.deploy(&plan.inner).map_err(lab_err)?,
    })
}

pub(super) fn rollback_lab(lab_py: &PyLab, release_id: String) -> PyResult<PyDeploymentRecord> {
    let mut lab = checked_lab(&lab_py.inner)?;
    Ok(PyDeploymentRecord {
        inner: lab.rollback(&release_id).map_err(lab_err)?,
    })
}

pub(super) fn telemetry_lab(lab_py: &PyLab) -> PyResult<Vec<PyTelemetryEvent>> {
    let lab = checked_lab(&lab_py.inner)?;
    Ok(lab
        .telemetry(Timestamp::from_micros(u64::MAX))
        .into_iter()
        .map(|inner| PyTelemetryEvent { inner })
        .collect())
}

pub(super) fn watchdog_lab(lab_py: &PyLab) -> PyResult<PyWatchdogReport> {
    let lab = checked_lab(&lab_py.inner)?;
    Ok(PyWatchdogReport {
        inner: lab.watchdog(),
    })
}

pub(super) fn incident_lab(lab_py: &PyLab, protocol: PyIncidentProtocol) -> PyResult<u64> {
    let mut lab = checked_lab(&lab_py.inner)?;
    Ok(lab.incident(&protocol.inner).map_err(lab_err)?.0)
}

pub(super) fn configure_trial_ledger_lab(
    lab_py: &PyLab,
    config: Option<PyTrialLedgerConfig>,
) -> PyResult<()> {
    let mut lab = checked_lab(&lab_py.inner)?;
    match config {
        None => {
            lab.clear_trial_ledger();
            Ok(())
        }
        Some(cfg) => lab.set_trial_ledger(cfg.inner).map_err(map_ledger_err),
    }
}

pub(super) fn configure_factor_warehouse_lab(
    lab_py: &PyLab,
    args: ConfigureFactorWarehouseArgs<'_, '_>,
) -> PyResult<()> {
    let ConfigureFactorWarehouseArgs {
        config,
        asset_class,
        is_val_max_date,
        fdr_method,
        fdr_alpha,
        minimum_effect,
        desired_power,
        min_monotonicity,
        min_coverage,
        min_finite_ratio,
        require_truncation_audit,
        actor,
        family,
        groups,
        ic_horizon,
        ic_horizons,
        execution,
    } = args;

    let has_overrides = asset_class.is_some()
        || is_val_max_date.is_some_and(|v| !v.is_none())
        || fdr_method.is_some()
        || fdr_alpha.is_some()
        || minimum_effect.is_some()
        || desired_power.is_some()
        || min_monotonicity.is_some()
        || min_coverage.is_some()
        || min_finite_ratio.is_some()
        || require_truncation_audit.is_some()
        || actor.is_some()
        || family.is_some()
        || groups.is_some()
        || ic_horizon.is_some()
        || ic_horizons.is_some()
        || execution.is_some();

    let mut inner = match config.filter(|o| !o.is_none()) {
        None => {
            if !has_overrides {
                let mut lab = checked_lab(&lab_py.inner)?;
                lab.clear_declarative_factor_warehouse();
                return Ok(());
            }
            let dir = resolve_store_dir_arg(None)?;
            alfars_lab::DeclarativeWarehouseConfig {
                store_dir: dir,
                ..Default::default()
            }
        }
        Some(cfg_obj) => {
            if let Ok(cfg) = cfg_obj.extract::<PyRef<'_, PyFactorWarehouseConfig>>() {
                cfg.inner.clone()
            } else {
                let dir = resolve_store_dir_arg(Some(cfg_obj))?;
                alfars_lab::DeclarativeWarehouseConfig {
                    store_dir: dir,
                    ..Default::default()
                }
            }
        }
    };

    if let Some(ac) = asset_class {
        inner.asset_class = ac.to_string();
    }
    if let Some(d) = parse_opt_iso_date(is_val_max_date, "is_val_max_date")? {
        inner.is_val_max_date = Some(d);
    }
    if let Some(m) = fdr_method {
        inner.fdr_method = m.to_string();
    }
    if let Some(a) = fdr_alpha {
        inner.fdr_alpha = a;
    }
    if let Some(e) = minimum_effect {
        inner.minimum_effect = e;
    }
    if let Some(p) = desired_power {
        inner.desired_power = p;
    }
    if let Some(m) = min_monotonicity {
        inner.min_monotonicity = m;
    }
    if let Some(c) = min_coverage {
        inner.min_coverage = c;
    }
    if let Some(f) = min_finite_ratio {
        inner.min_finite_ratio = f;
    }
    if let Some(r) = require_truncation_audit {
        inner.require_truncation_audit = r;
    }
    if let Some(a) = actor {
        inner.actor = a.to_string();
    }
    if let Some(f) = family {
        inner.family = f.to_string();
    }
    if let Some(g) = groups {
        inner.groups = g;
    }
    if let Some(h) = ic_horizon {
        inner.ic_horizon = h;
    }
    if let Some(hs) = ic_horizons {
        inner.ic_horizons = hs;
    }
    if let Some(ex) = execution {
        inner.execution = ex.to_string();
    }

    let mut lab = checked_lab(&lab_py.inner)?;
    lab.set_declarative_factor_warehouse(inner)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

pub(super) fn factor_warehouse_config_lab(
    lab_py: &PyLab,
) -> PyResult<Option<PyFactorWarehouseConfig>> {
    let lab = checked_lab(&lab_py.inner)?;
    Ok(lab
        .declarative_factor_warehouse()
        .map(|wh| PyFactorWarehouseConfig {
            inner: wh.config().clone(),
        }))
}

pub(super) fn trial_ledger_mode_lab(lab_py: &PyLab) -> PyResult<&'static str> {
    let lab = checked_lab(&lab_py.inner)?;
    Ok(mode_to_str(lab.trial_ledger_mode()))
}

pub(super) fn record_factor_trial_lab(
    lab_py: &PyLab,
    args: RecordFactorTrialArgs<'_, '_>,
) -> PyResult<bool> {
    let window = extract_scope_window(args.scope_window, "scope_window")?;
    let record = build_factor_trial_record(FactorTrialRecordArgs {
        scope_window: window,
        label_spec: args.label_spec,
        expr_hash: args.expr_hash,
        factor_name: args.factor_name,
        mean_ic: args.mean_ic,
        hac_t: args.hac_t,
        p_value: args.p_value,
        dataset_fingerprint: args.dataset_fingerprint,
    });
    let lab = checked_lab(&lab_py.inner)?;
    lab.record_factor_trial(record).map_err(map_ledger_err)
}

pub(super) fn query_factor_ledger_lab<'py>(
    lab_py: &PyLab,
    py: Python<'py>,
    scope_window: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyFactorLedgerReport>> {
    let window = extract_opt_scope_window(scope_window, "scope_window")?;
    let summary = {
        let lab = checked_lab(&lab_py.inner)?;
        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        let scope = build_scope_key(asset_class, alfars_lab::TrialSplitRole::Train, window);
        lab.query_factor_ledger(&scope).map_err(map_ledger_err)?
    };
    factor_summary_to_py(py, summary)
}

pub(super) fn record_strategy_trial_lab(
    lab_py: &PyLab,
    args: RecordStrategyTrialArgs<'_, '_>,
) -> PyResult<bool> {
    let window = extract_scope_window(args.scope_window, "scope_window")?;
    let record = build_strategy_trial_record(StrategyTrialRecordArgs {
        scope_window: window,
        pipeline_fingerprint: args.pipeline_fingerprint,
        exec_fingerprint: args.exec_fingerprint,
        strategy_name: args.strategy_name,
        sharpe_ann: args.sharpe_ann,
        daily_dates_obj: args.daily_dates,
        daily_returns_obj: args.daily_returns,
        skewness: args.skewness,
        excess_kurtosis: args.excess_kurtosis,
        dataset_fingerprint: args.dataset_fingerprint,
    })?;
    let lab = checked_lab(&lab_py.inner)?;
    lab.record_strategy_trial(record).map_err(map_ledger_err)
}

pub(super) fn query_strategy_ledger_lab<'py>(
    lab_py: &PyLab,
    py: Python<'py>,
    scope_window: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyStrategyLedgerReport>> {
    let window = extract_opt_scope_window(scope_window, "scope_window")?;
    let summary = {
        let lab = checked_lab(&lab_py.inner)?;
        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        let scope = build_scope_key(asset_class, alfars_lab::TrialSplitRole::Val, window);
        lab.query_strategy_ledger(&scope).map_err(map_ledger_err)?
    };
    strategy_summary_to_py(py, summary)
}

pub(super) fn record_test_unseal_lab(
    lab_py: &PyLab,
    scope_window: &Bound<'_, PyAny>,
    strategy_fingerprint: String,
    pre_registered_gate_meta: &str,
) -> PyResult<usize> {
    let window = extract_scope_window(scope_window, "scope_window")?;
    let record = build_test_unseal_record(
        window,
        strategy_fingerprint,
        pre_registered_gate_meta.to_string(),
    );
    let lab = checked_lab(&lab_py.inner)?;
    let _ = lab.record_test_unseal(record).map_err(map_ledger_err)?;
    let asset_class = lab
        .trial_ledger()
        .map_or("default", |l| l.config().asset_class.as_str());
    let summary = lab
        .query_test_unseals(asset_class)
        .map_err(map_ledger_err)?;
    Ok(summary.n_test_unseals)
}

pub(super) fn query_test_unseals_lab<'py>(
    lab_py: &PyLab,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let summary = {
        let lab = checked_lab(&lab_py.inner)?;
        let asset_class = lab
            .trial_ledger()
            .map_or("default", |l| l.config().asset_class.as_str());
        lab.query_test_unseals(asset_class)
            .map_err(map_ledger_err)?
    };
    test_unseal_summary_to_py(py, summary)
}

pub(super) fn format_lab_repr(lab_py: &PyLab) -> String {
    match lab_py.inner.lock() {
        Ok(lab) => {
            if lab.is_closed() {
                return "AlfarsLab(closed=True)".to_string();
            }
            match lab.epoch_snapshot() {
                Some((ts, generation)) => {
                    let last_micros = ts.micros().saturating_sub(1);
                    let cutoff = i64::try_from(last_micros)
                        .ok()
                        .and_then(chrono::DateTime::from_timestamp_micros)
                        .map(|dt| dt.date_naive().format("%Y-%m-%d").to_string())
                        .unwrap_or_else(|| ts.micros().to_string());
                    format!("AlfarsLab(cutoff={cutoff:?}, generation={generation})")
                }
                None => "AlfarsLab(cutoff=None)".to_string(),
            }
        }
        Err(_) => "AlfarsLab(poisoned=True)".to_string(),
    }
}

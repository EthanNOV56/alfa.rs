//! Direct in-memory `PyLab` factory implementations (`_from_parquet_direct`,
//! `_from_dataframe_direct`, `_from_data_spec_direct`, `_attach_sidecar_direct`,
//! and `_clone_truncated_in_memory`).
//!
//! Zero temporary `view.parquet`, zero temporary `panel_1d.parquet`, zero temporary
//! `trade_cal.parquet`, zero temporary `lab.toml`, and zero Polars dependencies.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use chrono::NaiveDate;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyModule, PyString};

use alfars_data::DataError;
use alfars_data::panel::dataspec::{
    DataTable, InMemoryEnvOptions, TableSource, left_join_sidecar_table, load_calendar_dates,
    load_table_raw, naive_date_to_epoch_days, normalize_path,
};
use alfars_lab::data::{DirectLabOptions, SidecarJoinInput};
use alfars_lab::pipeline::runner::filter_table_by_date_bounds;
use alfars_lab::{AlfarsLab, InMemoryLabState};

use super::arrow_bridge::py_to_record_batch;
use super::conversions::{lab_err, normalize_naive_date};
use super::dataspec::PyDataSpec;
use super::lab::{DetachedLabError, LabSessionState, PyLab, checked_lab, checked_lab_detached};

fn lab_data_range_naive(lab: &AlfarsLab) -> Option<(NaiveDate, NaiveDate)> {
    lab.data_range().and_then(|dr| {
        let s = NaiveDate::try_from(dr.start()).ok()?;
        let e = NaiveDate::try_from(dr.end()).ok()?;
        Some((s, e))
    })
}

fn naive_dates_to_epoch_arc(dates: &[NaiveDate]) -> Option<Arc<[i32]>> {
    if dates.is_empty() {
        return None;
    }
    let mut days: Vec<i32> = dates.iter().map(|&d| naive_date_to_epoch_days(d)).collect();
    days.sort_unstable();
    days.dedup();
    Some(Arc::from(days.into_boxed_slice()))
}

fn py_type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
    if obj.cast::<PyDict>().is_ok() {
        return true;
    }
    if let Ok(py_abc) = PyModule::import(obj.py(), "collections.abc")
        && let Ok(mapping_cls) = py_abc.getattr("Mapping")
        && let Ok(ok) = obj.is_instance(&mapping_cls)
    {
        return ok;
    }
    false
}

fn is_pathlike_or_str(obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_instance_of::<PyString>() {
        return true;
    }
    if let Ok(os) = PyModule::import(obj.py(), "os")
        && let Ok(pl_cls) = os.getattr("PathLike")
        && let Ok(ok) = obj.is_instance(&pl_cls)
    {
        return ok;
    }
    false
}

fn extract_opt_str_vec(obj: Option<&Bound<'_, PyAny>>, ctx: &str) -> PyResult<Option<Vec<String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyString>() || val.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{ctx} expected a sequence of strings (got {})",
            py_type_name(val)
        )));
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        out.push(item?.str()?.to_string());
    }
    Ok(Some(out))
}

fn extract_opt_str_map(
    obj: Option<&Bound<'_, PyAny>>,
    ctx: &str,
) -> PyResult<Option<BTreeMap<String, String>>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if !is_mapping(val) {
        return Err(PyTypeError::new_err(format!(
            "{ctx} expected a mapping (got {})",
            py_type_name(val)
        )));
    }
    let items = val.call_method0("items")?;
    let mut map = BTreeMap::new();
    for entry in items.try_iter()? {
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
        map.insert(k.str()?.to_string(), v.str()?.to_string());
    }
    Ok(Some(map))
}

fn extract_opt_date(obj: Option<&Bound<'_, PyAny>>, arg: &str) -> PyResult<Option<NaiveDate>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    Ok(Some(normalize_naive_date(val, arg)?))
}

fn extract_opt_date_range(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(NaiveDate, NaiveDate)>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let items: Vec<Bound<'_, PyAny>> = val.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let [first, second] = items.as_slice() else {
        return Err(PyValueError::new_err(
            "data_range must be a (start, end) pair",
        ));
    };
    let s = normalize_naive_date(first, "data_range[0]")?;
    let e = normalize_naive_date(second, "data_range[1]")?;
    Ok(Some((s, e)))
}

fn map_data_err(e: DataError) -> PyErr {
    match e {
        DataError::VisibilityBreach { reason } => crate::LookaheadError::new_err(reason),
        DataError::Contract { detail } => PyValueError::new_err(detail),
        DataError::UnknownReference { key, .. } => PyValueError::new_err(key),
        DataError::Storage { reason, .. }
            if reason.contains("does not exist") || reason.contains("FileNotFound:") =>
        {
            PyFileNotFoundError::new_err(reason)
        }
        other => PyRuntimeError::new_err(format!("{other:?}")),
    }
}

fn map_direct_lab_err(e: alfars_lab::LabError) -> PyErr {
    match &e {
        alfars_lab::LabError::Internal(msg)
            if msg.contains("does not exist") || msg.contains("FileNotFound:") =>
        {
            PyFileNotFoundError::new_err(msg.clone())
        }
        alfars_lab::LabError::Internal(msg)
            if msg.contains("pass either rename=")
                || msg.contains("not in table schema")
                || msg.contains("has no symbol column")
                || msg.contains("has no date column")
                || msg.contains("requested field")
                || msg.contains("produced 0 rows")
                || msg.contains("left 0 rows")
                || msg.contains("date literal")
                || msg.contains("DSL expression")
                || msg.contains("UnknownReference")
                || msg.contains("canonical catalog miss")
                || msg.contains("on= must specify")
                || msg.contains("join key")
                || msg.contains("requested sidecar field")
                || msg.contains("foreign_key")
                || msg.contains("symbols= is required")
                || msg.contains("duplicate instrument symbol")
                || msg.contains("midday lookahead")
                || msg.contains("IntradayRollupJoin")
                || msg.contains("FuturesRollJoin")
                || msg.contains("OptionSurfaceJoin")
                || msg.contains("SessionClock") =>
        {
            PyValueError::new_err(msg.clone())
        }
        _ => lab_err(e),
    }
}

/// Coerce a path or any Python DataFrame/Arrow object into a `DataTable`.
fn coerce_py_source_to_table(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<DataTable> {
    if is_pathlike_or_str(obj) {
        let p: PathBuf = obj.extract()?;
        let resolved = normalize_path(&p);
        if !resolved.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "sidecar parquet path does not exist: {}",
                resolved.display()
            )));
        }
        let src = TableSource::new(&resolved);
        let tbl = load_table_raw(&src, None, None, None, None, None).map_err(map_data_err)?;
        if tbl.is_empty() {
            return Err(PyValueError::new_err(format!(
                "no .parquet files found under {}",
                resolved.display()
            )));
        }
        return Ok(tbl);
    }
    let batch = py_to_record_batch(py, obj)?;
    DataTable::from_record_batch(&batch).map_err(map_data_err)
}

fn extract_sidecars(
    py: Python<'_>,
    sidecars: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<SidecarJoinInput>> {
    let Some(sc_obj) = sidecars else {
        return Ok(Vec::new());
    };
    if sc_obj.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in sc_obj.try_iter()? {
        let sc = item?;
        if is_mapping(&sc) && sc.contains("source")? {
            let src = sc.get_item("source")?;
            let on_obj = sc.call_method1("get", ("on",))?;
            let on = if on_obj.is_none() {
                vec!["ts_code".to_string(), "trade_date".to_string()]
            } else if let Ok(s) = on_obj.extract::<String>() {
                vec![s]
            } else {
                extract_opt_str_vec(Some(&on_obj), "sidecar.on")?.unwrap_or_default()
            };
            let fields_obj = sc.call_method1("get", ("fields",))?;
            let fields = extract_opt_str_vec(Some(&fields_obj), "sidecar.fields")?;
            let aliases_obj = sc.call_method1("get", ("aliases",))?;
            let aliases = extract_opt_str_map(Some(&aliases_obj), "sidecar.aliases")?;
            let table = coerce_py_source_to_table(py, &src)?;
            out.push(SidecarJoinInput {
                table,
                on,
                fields,
                aliases,
            });
        } else {
            let table = coerce_py_source_to_table(py, &sc)?;
            out.push(SidecarJoinInput {
                table,
                on: vec!["ts_code".to_string(), "trade_date".to_string()],
                fields: None,
                aliases: None,
            });
        }
    }
    Ok(out)
}

fn detect_physical_date_col(
    table: &DataTable,
    rename: Option<&BTreeMap<String, String>>,
    aliases: Option<&BTreeMap<String, String>>,
) -> Option<String> {
    if let Some(m) = rename
        && let Some((k, _)) = m.iter().find(|(_, v)| v.as_str() == "trade_date")
    {
        return Some(k.clone());
    }
    if let Some(m) = aliases
        && let Some((k, _)) = m.iter().find(|(_, v)| v.as_str() == "trade_date")
    {
        return Some(k.clone());
    }
    if table.has_column("trade_date") {
        Some("trade_date".to_string())
    } else if table.has_column("date") {
        Some("date".to_string())
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Direct Factory Implementations called by PyLab
// ---------------------------------------------------------------------------

pub(super) struct FromParquetDirectArgs<'a, 'py> {
    pub(super) path: &'a Bound<'py, PyAny>,
    pub(super) symbols: Option<&'a Bound<'py, PyAny>>,
    pub(super) fields: Option<&'a Bound<'py, PyAny>>,
    pub(super) rename: Option<&'a Bound<'py, PyAny>>,
    pub(super) aliases: Option<&'a Bound<'py, PyAny>>,
    pub(super) sidecars: Option<&'a Bound<'py, PyAny>>,
    pub(super) calendar_source: Option<&'a Bound<'py, PyAny>>,
    pub(super) partition_keys: Option<&'a Bound<'py, PyAny>>,
    pub(super) custom_fields: Option<&'a Bound<'py, PyAny>>,
    pub(super) allow_custom_fields: bool,
    pub(super) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(super) warmup_start: Option<&'a Bound<'py, PyAny>>,
    pub(super) data_range: Option<&'a Bound<'py, PyAny>>,
    pub(super) market: String,
    pub(super) scope: String,
}

pub(super) fn from_parquet_direct_impl(
    py: Python<'_>,
    args: FromParquetDirectArgs<'_, '_>,
) -> PyResult<PyLab> {
    let FromParquetDirectArgs {
        path,
        symbols,
        fields,
        rename,
        aliases,
        sidecars,
        calendar_source,
        partition_keys,
        custom_fields,
        allow_custom_fields,
        cutoff,
        warmup_start,
        data_range,
        market,
        scope,
    } = args;
    let rename_map = extract_opt_str_map(rename, "rename")?;
    let aliases_map = extract_opt_str_map(aliases, "aliases")?;
    if rename_map.is_some() && aliases_map.is_some() {
        return Err(PyValueError::new_err(
            "pass either rename= or aliases=, not both",
        ));
    }

    let raw_path: PathBuf = path.extract()?;
    let resolved_path = normalize_path(&raw_path);
    if !resolved_path.exists() {
        return Err(PyFileNotFoundError::new_err(format!(
            "parquet path does not exist: {}",
            resolved_path.display()
        )));
    }

    let norm_cutoff = extract_opt_date(cutoff, "cutoff")?;
    let norm_warmup = extract_opt_date(warmup_start, "warmup_start")?;
    let norm_range = extract_opt_date_range(data_range)?;

    let cal_path: Option<PathBuf> = match calendar_source {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(normalize_path(&v.extract::<PathBuf>()?)),
    };

    let sym_vec = extract_opt_str_vec(symbols, "symbols")?;
    let field_vec = extract_opt_str_vec(fields, "fields")?;
    let pkeys_vec = extract_opt_str_vec(partition_keys, "partition_keys")?;
    let custom_vec = extract_opt_str_vec(custom_fields, "custom_fields")?;
    let sidecar_inputs = extract_sidecars(py, sidecars)?;

    let env_opts = InMemoryEnvOptions {
        symbols: sym_vec,
        fields: field_vec,
        rename: rename_map,
        aliases: aliases_map,
        calendar_source: cal_path.clone(),
        calendar_dates: None,
        custom_fields: custom_vec,
        allow_custom_fields,
        market,
        scope,
        precomputed_symbols: None,
        cutoff: norm_cutoff,
    };
    let direct_opts = DirectLabOptions {
        env_opts: env_opts.clone(),
        data_range: norm_range,
    };

    let mut built = py
        .detach(|| {
            AlfarsLab::from_parquet_direct(
                &resolved_path,
                &sidecar_inputs,
                pkeys_vec,
                norm_warmup,
                direct_opts,
            )
        })
        .map_err(map_direct_lab_err)?;

    let full_calendar_days = if let Some(ref cp) = cal_path
        && let Ok(full_cal) = load_calendar_dates(&TableSource::new(cp), None)
    {
        let arc = naive_dates_to_epoch_arc(&full_cal);
        if arc.is_some() {
            built.lab.set_static_calendar_days(arc.clone());
        }
        arc
    } else {
        built.lab.full_trading_calendar_days()
    };

    let eff_session_range = lab_data_range_naive(&built.lab);
    built.lab.set_in_memory_state(InMemoryLabState {
        table: built.table,
        table_generation: 0,
        env_opts,
        physical_date_col: built.meta.physical_date_col,
        physical_symbol_col: built.meta.physical_symbol_col,
        full_calendar_days,
    });
    let session = LabSessionState {
        data_range: eff_session_range,
        ..LabSessionState::default()
    };
    Ok(PyLab::from_inner_with_session(built.lab, session))
}

pub(super) struct FromDataFrameDirectArgs<'a, 'py> {
    pub(super) df: &'a Bound<'py, PyAny>,
    pub(super) symbols: Option<&'a Bound<'py, PyAny>>,
    pub(super) calendar_dates: Option<&'a Bound<'py, PyAny>>,
    pub(super) rename: Option<&'a Bound<'py, PyAny>>,
    pub(super) aliases: Option<&'a Bound<'py, PyAny>>,
    pub(super) sidecars: Option<&'a Bound<'py, PyAny>>,
    pub(super) custom_fields: Option<&'a Bound<'py, PyAny>>,
    pub(super) allow_custom_fields: bool,
    pub(super) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(super) warmup_start: Option<&'a Bound<'py, PyAny>>,
    pub(super) data_range: Option<&'a Bound<'py, PyAny>>,
    pub(super) market: String,
    pub(super) scope: String,
}

pub(super) fn from_dataframe_direct_impl(
    py: Python<'_>,
    args: FromDataFrameDirectArgs<'_, '_>,
) -> PyResult<PyLab> {
    let FromDataFrameDirectArgs {
        df,
        symbols,
        calendar_dates,
        rename,
        aliases,
        sidecars,
        custom_fields,
        allow_custom_fields,
        cutoff,
        warmup_start,
        data_range,
        market,
        scope,
    } = args;
    let rename_map = extract_opt_str_map(rename, "rename")?;
    let aliases_map = extract_opt_str_map(aliases, "aliases")?;
    if rename_map.is_some() && aliases_map.is_some() {
        return Err(PyValueError::new_err(
            "pass either rename= or aliases=, not both",
        ));
    }

    let batch = py_to_record_batch(py, df)?;
    let norm_cutoff = extract_opt_date(cutoff, "cutoff")?;
    let norm_warmup = extract_opt_date(warmup_start, "warmup_start")?;
    let norm_range = extract_opt_date_range(data_range)?;

    let (cal_dates, full_calendar_days): (Option<Vec<NaiveDate>>, Option<Arc<[i32]>>) =
        match calendar_dates {
            None => (None, None),
            Some(v) if v.is_none() => (None, None),
            Some(v) => {
                let mut full = Vec::new();
                let mut out = Vec::new();
                for item in v.try_iter()? {
                    let d = normalize_naive_date(&item?, "calendar_dates")?;
                    full.push(d);
                    if norm_cutoff.is_none_or(|c| d <= c) {
                        out.push(d);
                    }
                }
                let arc = naive_dates_to_epoch_arc(&full);
                (Some(out), arc)
            }
        };

    let sym_vec = extract_opt_str_vec(symbols, "symbols")?;
    let custom_vec = extract_opt_str_vec(custom_fields, "custom_fields")?;
    let sidecar_inputs = extract_sidecars(py, sidecars)?;

    let env_opts = InMemoryEnvOptions {
        symbols: sym_vec,
        fields: None,
        rename: rename_map.clone(),
        aliases: aliases_map.clone(),
        calendar_source: None,
        calendar_dates: cal_dates,
        custom_fields: custom_vec,
        allow_custom_fields,
        market,
        scope,
        precomputed_symbols: None,
        cutoff: norm_cutoff,
    };
    let direct_opts = DirectLabOptions {
        env_opts: env_opts.clone(),
        data_range: norm_range,
    };
    let rename_for_thread = rename_map;
    let aliases_for_thread = aliases_map;

    let mut built = py
        .detach(move || {
            let mut table = DataTable::from_record_batch(&batch)
                .map_err(|e| alfars_lab::LabError::Internal(format!("{e:?}")))?;
            if let Some(dcol) = detect_physical_date_col(
                &table,
                rename_for_thread.as_ref(),
                aliases_for_thread.as_ref(),
            ) {
                table = filter_table_by_date_bounds(table, &dcol, norm_warmup, norm_cutoff);
            }
            if table.is_empty() {
                return Err(alfars_lab::LabError::Internal(format!(
                    "dataframe load produced 0 rows after cutoff={norm_cutoff:?} / warmup_start={norm_warmup:?}"
                )));
            }
            for sc in &sidecar_inputs {
                let (joined, _) = left_join_sidecar_table(
                    &table,
                    &sc.table,
                    &sc.on,
                    sc.fields.as_deref(),
                    sc.aliases.as_ref(),
                )
                .map_err(|e| match e {
                    DataError::Contract { detail } => alfars_lab::LabError::Internal(detail),
                    other => alfars_lab::LabError::Internal(format!("{other:?}")),
                })?;
                table = joined;
            }
            AlfarsLab::from_data_table(table, direct_opts)
        })
        .map_err(map_direct_lab_err)?;

    if full_calendar_days.is_some() {
        built
            .lab
            .set_static_calendar_days(full_calendar_days.clone());
    }
    let eff_full_cal = full_calendar_days.or_else(|| built.lab.full_trading_calendar_days());
    let eff_session_range = lab_data_range_naive(&built.lab);
    built.lab.set_in_memory_state(InMemoryLabState {
        table: built.table,
        table_generation: 0,
        env_opts,
        physical_date_col: built.meta.physical_date_col,
        physical_symbol_col: built.meta.physical_symbol_col,
        full_calendar_days: eff_full_cal,
    });
    let session = LabSessionState {
        data_range: eff_session_range,
        ..LabSessionState::default()
    };
    Ok(PyLab::from_inner_with_session(built.lab, session))
}

pub(super) struct FromDataSpecDirectArgs<'a, 'py> {
    pub(super) spec: &'a Bound<'py, PyAny>,
    pub(super) cutoff: Option<&'a Bound<'py, PyAny>>,
    pub(super) warmup_start: Option<&'a Bound<'py, PyAny>>,
    pub(super) data_range: Option<&'a Bound<'py, PyAny>>,
    pub(super) cache_dir: Option<&'a Bound<'py, PyAny>>,
    pub(super) market: String,
    pub(super) scope: String,
}

pub(super) fn from_data_spec_direct_impl(
    py: Python<'_>,
    args: FromDataSpecDirectArgs<'_, '_>,
) -> PyResult<PyLab> {
    let FromDataSpecDirectArgs {
        spec,
        cutoff,
        warmup_start,
        data_range,
        cache_dir,
        market,
        scope,
    } = args;
    let py_spec = spec.extract::<PyRef<'_, PyDataSpec>>().map_err(|_| {
        PyTypeError::new_err(format!(
            "from_data_spec expects a DataSpec (got {})",
            py_type_name(spec)
        ))
    })?;
    let rust_spec = py_spec.inner.clone();
    drop(py_spec);

    let norm_cutoff = extract_opt_date(cutoff, "cutoff")?;
    let norm_warmup = extract_opt_date(warmup_start, "warmup_start")?;
    let norm_range = extract_opt_date_range(data_range)?;
    let cache_path: Option<PathBuf> = match cache_dir {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(normalize_path(&v.extract::<PathBuf>()?)),
    };

    let (built, _avail_dates, _avail_syms, _cache_hit) = py
        .detach(|| {
            AlfarsLab::from_data_spec_direct(
                &rust_spec,
                norm_cutoff,
                norm_warmup,
                norm_range,
                cache_path.as_deref(),
                &market,
                &scope,
            )
        })
        .map_err(map_direct_lab_err)?;

    let eff_session_range = lab_data_range_naive(&built.lab);
    let mut field_universes = BTreeMap::new();
    let mut universe_specs = BTreeMap::new();
    for u in &rust_spec.universes {
        field_universes.insert(u.name.clone(), u.expr.clone());
        universe_specs.insert(u.name.clone(), u.clone());
    }
    let session = LabSessionState {
        data_range: eff_session_range,
        field_universes,
        universe_specs,
        ..LabSessionState::default()
    };
    Ok(PyLab::from_inner_with_session(built.lab, session))
}

pub(super) fn attach_sidecar_direct_impl(
    py: Python<'_>,
    lab_mutex: &Mutex<AlfarsLab>,
    source: &Bound<'_, PyAny>,
    on: Option<&Bound<'_, PyAny>>,
    fields: Option<&Bound<'_, PyAny>>,
    aliases: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<String>> {
    let on_vec = match on {
        None => vec!["ts_code".to_string(), "trade_date".to_string()],
        Some(v) if v.is_none() => vec!["ts_code".to_string(), "trade_date".to_string()],
        Some(v) => {
            if let Ok(s) = v.extract::<String>() {
                vec![s]
            } else {
                extract_opt_str_vec(Some(v), "on")?.unwrap_or_default()
            }
        }
    };
    let fields_vec = extract_opt_str_vec(fields, "fields")?;
    let aliases_map = extract_opt_str_map(aliases, "aliases")?;
    let side_table = coerce_py_source_to_table(py, source)?;

    let mut lab = checked_lab(lab_mutex)?;
    lab.attach_sidecar_table(
        &side_table,
        &on_vec,
        fields_vec.as_deref(),
        aliases_map.as_ref(),
    )
    .map_err(map_direct_lab_err)
}

/// Clone an in-memory direct-booted Lab physically truncated at `date <= t_star`
/// completely in memory via `AlfarsLab::clone_truncated_in_memory`, releasing the
/// Python GIL via `py.detach` so in-process HTTP servers (e.g. local ClickHouse mocks)
/// cannot deadlock while preserving the `DetachedLabError` AB-BA lock-order invariant.
pub(super) fn clone_truncated_in_memory_detached(
    py: Python<'_>,
    lab_mutex: &Arc<Mutex<AlfarsLab>>,
    t_star: NaiveDate,
) -> Result<PyLab, PyErr> {
    let inner_arc = Arc::clone(lab_mutex);
    let (trunc_lab, eff_session_range) = py
        .detach(move || {
            let guard = checked_lab_detached(&inner_arc)?;
            guard
                .clone_truncated_in_memory(t_star)
                .map_err(DetachedLabError::Lab)
        })
        .map_err(|err| err.into_py_err(map_direct_lab_err))?;
    let session = LabSessionState {
        data_range: eff_session_range,
        ..LabSessionState::default()
    };
    Ok(PyLab::from_inner_with_session(trunc_lab, session))
}

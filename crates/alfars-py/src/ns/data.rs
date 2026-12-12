//! Native Rust `DataNS` (`lab.data`).

use std::sync::{Arc, Mutex};

use numpy::IntoPyArray;
use numpy::ndarray::Array2;
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use alfars_core::time::{Date, DateRange, Timestamp};
use alfars_lab::legacy::task_graph::{
    ErrorClass, LegacyLabTaskGraphExt, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec,
};
use alfars_lab::{AlfarsLab, LabError};

use crate::conversions::{
    lab_err, naive_date_to_temporal, normalize_naive_date, parse_window_pair,
};
use crate::data_env::PyDataSyncConfig;
use crate::lab::{PyLab, checked_lab};

/// Shared cutoff-enforced, calendar-aligned market panel loader backing both
/// `lab.data.panel(...)` and the top-level alias `lab.panel(...)` (AF-063).
#[allow(
    clippy::too_many_arguments,
    reason = "shared panel loader mirrors public Python DataNS.panel / AlfarsLab.panel keyword signature"
)]
pub(crate) fn load_market_panel_py(
    py: Python<'_>,
    inner: &Mutex<AlfarsLab>,
    codes: Option<&Bound<'_, PyAny>>,
    fields: Option<&Bound<'_, PyAny>>,
    window: Option<&Bound<'_, PyAny>>,
    start: Option<&Bound<'_, PyAny>>,
    end: Option<&Bound<'_, PyAny>>,
    cutoff: Option<&Bound<'_, PyAny>>,
    adjusted: bool,
    max_bytes: Option<u64>,
    max_threads: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let code_list: Option<Vec<String>> = match codes {
        None => None,
        Some(c) if c.is_none() => None,
        Some(c) => {
            let mut out = Vec::new();
            for item in c.try_iter()? {
                out.push(item?.str()?.to_string());
            }
            Some(out)
        }
    };
    let field_list: Vec<String> = match fields {
        None => vec!["close".to_string()],
        Some(f) if f.is_none() => vec!["close".to_string()],
        Some(f) if f.is_instance_of::<PyString>() => vec![f.extract::<String>()?],
        Some(f) => {
            let mut out = Vec::new();
            for item in f.try_iter()? {
                out.push(item?.str()?.to_string());
            }
            out
        }
    };
    let has_window = window.is_some_and(|w| !w.is_none());
    let start_some = start.filter(|s| !s.is_none());
    let end_some = end.filter(|e| !e.is_none());
    if has_window && (start_some.is_some() || end_some.is_some()) {
        return Err(PyValueError::new_err(
            "pass either window=(start, end) or start=/end=, not both",
        ));
    }
    let date_range = if let Some(w) = window.filter(|w| !w.is_none()) {
        let (s, e) = parse_window_pair(w, "window")?;
        let sd = naive_date_to_temporal(s)?;
        let ed = naive_date_to_temporal(e)?;
        Some(DateRange::new(sd, ed).ok_or_else(|| PyValueError::new_err("start must be <= end"))?)
    } else {
        match (start_some, end_some) {
            (Some(s), Some(e)) => {
                let sd = naive_date_to_temporal(normalize_naive_date(s, "start")?)?;
                let ed = naive_date_to_temporal(normalize_naive_date(e, "end")?)?;
                Some(
                    DateRange::new(sd, ed)
                        .ok_or_else(|| PyValueError::new_err("start must be <= end"))?,
                )
            }
            (None, None) => None,
            _ => {
                return Err(PyValueError::new_err(
                    "start and end must be provided together (or both omitted to use set_data_range)",
                ));
            }
        }
    };
    let research_cutoff = match cutoff {
        Some(c) if !c.is_none() => {
            let d = naive_date_to_temporal(normalize_naive_date(c, "cutoff")?)?;
            let micros = u64::from(d.days() + 1)
                .checked_mul(86_400_000_000)
                .ok_or_else(|| PyValueError::new_err("cutoff overflow"))?;
            Some(Timestamp::from_micros(micros))
        }
        _ => None,
    };

    let mut lab = checked_lab(inner)?;
    let eff_bytes = max_bytes
        .or_else(|| lab.budget_max_bytes())
        .unwrap_or(1_073_741_824);
    let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
    let req = alfars_lab::execution::t2_weights::MarketPanelRequest {
        symbols: code_list,
        fields: field_list,
        window: date_range,
        research_cutoff,
        adjusted,
        max_task_allocation_bytes: eff_bytes,
        max_threads: eff_threads,
    };
    let panel =
        alfars_lab::execution::t2_weights::load_market_panel(&mut lab, &req).map_err(|error| {
            match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                other => lab_err(other),
            }
        })?;
    let dict = PyDict::new(py);
    let n_dates = panel.dates.len();
    let n_codes = panel.codes.len();
    let date_strs: Vec<String> = panel
        .dates
        .iter()
        .map(crate::conversions::fmt_trading_day)
        .collect();
    dict.set_item("dates", date_strs)?;
    dict.set_item("codes", panel.codes)?;
    for (name, values) in panel.fields {
        let matrix = Array2::from_shape_vec((n_dates, n_codes), values)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        dict.set_item(name, matrix.into_pyarray(py))?;
    }
    Ok(dict.into_any().unbind())
}

/// `lab.data` namespace: `sync`, `panel`, and `attach`.
#[pyclass(name = "DataNS")]
pub struct PyDataNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyDataNS {
    #[pyo3(signature = (dataset, *, window=None, mode="incremental"))]
    fn sync(
        &self,
        py: Python<'_>,
        dataset: String,
        window: Option<&Bound<'_, PyAny>>,
        mode: &str,
    ) -> PyResult<String> {
        let win: Option<(String, String)> = match window {
            Some(w) if !w.is_none() => {
                let (s, e) = parse_window_pair(w, "window")?;
                Some((
                    s.format("%Y-%m-%d").to_string(),
                    e.format("%Y-%m-%d").to_string(),
                ))
            }
            _ => None,
        };
        let _cfg = PyDataSyncConfig::new(dataset.clone(), win.clone(), mode.to_string())?;
        let (w0, w1) = win.unwrap_or_default();
        let task = TaskSpec {
            id: TaskId::new(format!("datasync-{dataset}")),
            kind: TaskKind::DataSync,
            inputs: vec![dataset, w0, w1, mode.to_string()],
            outputs: vec!["sync-output".to_string()],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: alfars_core::time::Duration::from_micros(0),
            },
            depends_on: Vec::new(),
        };
        let graph = TaskGraph {
            tasks: vec![task],
            edges: Vec::new(),
            version: "v1".to_string(),
            concurrency_rules: Vec::new(),
        };
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        Ok(lab.submit(&graph).map_err(lab_err)?.as_str().to_string())
    }

    /// Load cutoff-enforced, calendar-aligned market matrices.
    #[pyo3(signature = (codes=None, fields=None, *, window=None, cutoff=None, adjusted=true, max_bytes=None, max_threads=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "shared panel loader mirrors public Python DataNS.panel / AlfarsLab.panel keyword signature"
    )]
    fn panel(
        &self,
        py: Python<'_>,
        codes: Option<&Bound<'_, PyAny>>,
        fields: Option<&Bound<'_, PyAny>>,
        window: Option<&Bound<'_, PyAny>>,
        cutoff: Option<&Bound<'_, PyAny>>,
        adjusted: bool,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let lab_ref = self.lab.borrow(py);
        load_market_panel_py(
            py,
            &lab_ref.inner,
            codes,
            fields,
            window,
            None,
            None,
            cutoff,
            adjusted,
            max_bytes,
            max_threads,
        )
    }

    #[pyo3(signature = (source, *, on=None, fields=None, aliases=None))]
    fn attach(
        &self,
        py: Python<'_>,
        source: &Bound<'_, PyAny>,
        on: Option<&Bound<'_, PyAny>>,
        fields: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<String>> {
        let lab_ref = self.lab.borrow(py);
        crate::lab_direct::attach_sidecar_direct_impl(
            py,
            &lab_ref.inner,
            source,
            on,
            fields,
            aliases,
        )
    }

    /// Return the sorted list of exact string columns retained by the Lab's data environment (`AF-130`).
    fn string_columns(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let lab_ref = self.lab.borrow(py);
        let st = {
            let lab = checked_lab(&lab_ref.inner)?;
            lab.in_memory_state().cloned()
        };
        let Some(st) = st else {
            return Ok(Vec::new());
        };
        let (env, _) = alfars_data::panel::dataspec::assemble_in_memory_env(
            Arc::clone(&st.table),
            &st.env_opts,
        )
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        Ok(env.string_column_names())
    }

    /// Look up an exact unhashed string panel `(dates x codes)` strictly bounded by
    /// `lab.epoch.cutoff` (the active session cutoff) and active `data_range` / optional `[start, end]` (`AF-130`).
    ///
    /// Returns `{"field": field, "dates": list[str], "codes": list[str], "values": list[list[str | None]]}`.
    #[pyo3(signature = (field, *, start=None, end=None))]
    fn string_panel(
        &self,
        py: Python<'_>,
        field: &str,
        start: Option<&Bound<'_, PyAny>>,
        end: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyDict>> {
        let start_opt = match start {
            Some(s) if !s.is_none() => Some(normalize_naive_date(s, "start")?),
            _ => None,
        };
        let end_opt = match end {
            Some(e) if !e.is_none() => Some(normalize_naive_date(e, "end")?),
            _ => None,
        };
        if let (Some(s), Some(e)) = (start_opt, end_opt)
            && s > e
        {
            return Err(PyValueError::new_err("start must be <= end"));
        }

        let lab_ref = self.lab.borrow(py);
        let (cutoff_date, in_memory_state) = {
            let lab = checked_lab(&lab_ref.inner)?;
            let cut = lab
                .research_as_of()
                .map_err(lab_err)?
                .map(|as_of| {
                    as_of
                        .date_in(alfars_core::time::MarketTz::Utc)
                        .and_then(chrono::NaiveDate::try_from)
                        .map_err(|e| {
                            PyValueError::new_err(format!("research cutoff out of range: {e}"))
                        })
                })
                .transpose()?;
            (cut, lab.in_memory_state().cloned())
        };
        let session_range = lab_ref
            .session
            .lock()
            .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?
            .data_range;

        if let Some(cut) = cutoff_date {
            if let Some(s) = start_opt
                && s > cut
            {
                return Err(lab_err(LabError::Lookahead {
                    detail: format!("string_panel start {s} exceeds Lab research cutoff {cut}"),
                }));
            }
            if let Some(e) = end_opt
                && e > cut
            {
                return Err(lab_err(LabError::Lookahead {
                    detail: format!("string_panel end {e} exceeds Lab research cutoff {cut}"),
                }));
            }
        }

        let eff_start = start_opt.or_else(|| session_range.map(|(s, _)| s));
        let eff_end = end_opt.or_else(|| session_range.map(|(_, e)| e));
        if let (Some(s), Some(e)) = (eff_start, eff_end)
            && s > e
        {
            return Err(PyValueError::new_err("start must be <= end"));
        }

        let Some(st) = in_memory_state else {
            return Err(PyValueError::new_err(
                "string_panel requires a Lab constructed via AlfarsLab.from_dataframe, from_parquet, or from_data_spec",
            ));
        };
        let (env, _) = alfars_data::panel::dataspec::assemble_in_memory_env(
            Arc::clone(&st.table),
            &st.env_opts,
        )
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;

        if !env.has_string_column(field) {
            let detail = match env.string_column_panel(field, &[], &[]) {
                Err(e) => format!("{e:?}"),
                Ok(_) => format!("column {field:?} is not an available string column"),
            };
            return Err(PyValueError::new_err(detail));
        }

        let cal = env
            .bound_calendar()
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let full_range = DateRange::new(Date::from_days(0), Date::from_days(u32::MAX))
            .ok_or_else(|| PyRuntimeError::new_err("invalid full date range"))?;
        let dates: Vec<chrono::NaiveDate> = cal
            .semantics()
            .trading_days_in(full_range)
            .iter()
            .copied()
            .map(|d| {
                Date::try_from(d)
                    .and_then(chrono::NaiveDate::try_from)
                    .map_err(|e| PyValueError::new_err(format!("trading date out of range: {e}")))
            })
            .collect::<PyResult<Vec<_>>>()?
            .into_iter()
            .filter(|&d| {
                eff_start.is_none_or(|s| d >= s)
                    && eff_end.is_none_or(|e| d <= e)
                    && cutoff_date.is_none_or(|c| d <= c)
            })
            .collect();

        let mut codes = env.symbols_ordered();
        codes.sort();
        let n_dates = dates.len();
        let n_codes = codes.len();

        let flat = env
            .string_column_panel(field, &dates, &codes)
            .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;
        let rows: Vec<Vec<Option<String>>> = if n_codes == 0 {
            vec![Vec::new(); n_dates]
        } else {
            flat.chunks(n_codes).map(|r| r.to_vec()).collect()
        };

        let dict = PyDict::new(py);
        dict.set_item("field", field)?;
        dict.set_item(
            "dates",
            dates
                .iter()
                .map(|d| d.format("%Y-%m-%d").to_string())
                .collect::<Vec<_>>(),
        )?;
        dict.set_item("codes", codes)?;
        dict.set_item("values", rows)?;
        Ok(dict.unbind())
    }

    fn __repr__(&self) -> &'static str {
        "DataNS()"
    }
}

//! Native Rust `UniverseNS` and `_UniverseHandle` (`lab.universe`).

use std::collections::{BTreeMap, BTreeSet};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString, PyTuple};

use alfars_data::panel::dataspec::UniverseSpec;
use alfars_lab::legacy::task_graph::LegacyLabTaskGraphExt;

use crate::conversions::{
    lab_err, naive_date_to_temporal, normalize_naive_date, parse_window_pair,
};
use crate::dataspec::PyUniverseSpec;
use crate::lab::{PyLab, checked_lab};

/// Handle returned by `lab.universe.define`: carries the persisted definition
/// and delegates `members(day)` directly to the lab (single epoch authority).
#[pyclass(name = "_UniverseHandle")]
pub struct PyUniverseHandle {
    pub(crate) lab: Py<PyLab>,
    pub(crate) def: alfars_data::legacy::research::universe::UniverseDefinition,
}

#[pymethods]
impl PyUniverseHandle {
    #[getter]
    fn name(&self) -> String {
        self.def.name.clone()
    }

    #[getter]
    fn base(&self) -> String {
        self.def.base.clone()
    }

    #[getter]
    fn excludes(&self) -> Vec<String> {
        self.def.excludes.clone()
    }

    #[getter]
    fn axis_fingerprint(&self) -> String {
        self.def.axis_fingerprint.clone()
    }

    fn members(&self, py: Python<'_>, day: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        let d = naive_date_to_temporal(normalize_naive_date(day, "day")?)?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        alfars_lab::factors::matrix::universe_members_dynamic(&mut lab, &self.def.name, d)
            .map_err(lab_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Universe(name={:?}, base={:?}, excludes={:?})",
            self.def.name, self.def.base, self.def.excludes
        )
    }
}

/// `lab.universe` workstation namespace: named PIT universes, dynamic field/Expr
/// masks, cascading `UniverseSpec` registration, member counts, and query-time filter.
#[pyclass(name = "UniverseNS")]
pub struct PyUniverseNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyUniverseNS {
    #[pyo3(signature = (name, *, base, exclude=None, liquidity=None))]
    fn define(
        &self,
        py: Python<'_>,
        name: String,
        base: String,
        exclude: Option<Vec<String>>,
        liquidity: Option<String>,
    ) -> PyResult<PyUniverseHandle> {
        let def = {
            let lab_ref = self.lab.borrow(py);
            let mut lab = checked_lab(&lab_ref.inner)?;
            lab.universe_define(&name, &base, exclude.unwrap_or_default(), liquidity)
                .map_err(lab_err)?
        };
        Ok(PyUniverseHandle {
            lab: self.lab.clone_ref(py),
            def,
        })
    }

    #[pyo3(signature = (name_or_field, mask_expr=None, *, set_default=false))]
    #[allow(
        clippy::wrong_self_convention,
        reason = "PyO3 namespace method `from_field` takes `&self` (UniverseNS handle)"
    )]
    fn from_field(
        &self,
        py: Python<'_>,
        name_or_field: String,
        mask_expr: Option<String>,
        set_default: bool,
    ) -> PyResult<String> {
        let name = name_or_field;
        let expr = mask_expr.unwrap_or_else(|| name.clone());
        let lab_ref = self.lab.borrow(py);
        {
            let mut lab = checked_lab(&lab_ref.inner)?;
            lab.define_field_universe(&name, &expr).map_err(lab_err)?;
        }
        {
            let mut sess = lab_ref
                .session
                .lock()
                .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
            sess.field_universes.insert(name.clone(), expr.clone());
            sess.universe_specs.insert(
                name.clone(),
                UniverseSpec {
                    name: name.clone(),
                    expr,
                    parent: None,
                    description: None,
                },
            );
            if set_default {
                sess.default_mask = Some(PyString::new(py, &name).into_any().unbind());
            }
        }
        Ok(name)
    }

    #[pyo3(signature = (*specs, default=None))]
    fn register(
        &self,
        py: Python<'_>,
        specs: &Bound<'_, PyTuple>,
        default: Option<String>,
    ) -> PyResult<Vec<String>> {
        let mut flat: Vec<UniverseSpec> = Vec::new();
        for item in specs.iter() {
            if let Ok(u) = item.extract::<PyRef<'_, PyUniverseSpec>>() {
                flat.push(u.inner.clone());
            } else if !item.is_instance_of::<PyString>()
                && !item.is_instance_of::<PyBytes>()
                && let Ok(iter) = item.try_iter()
            {
                for sub_res in iter {
                    let sub = sub_res?;
                    let u = sub.extract::<PyRef<'_, PyUniverseSpec>>().map_err(|_| {
                        let ty = sub
                            .get_type()
                            .name()
                            .map(|s| s.to_string())
                            .unwrap_or_else(|_| "unknown".to_string());
                        PyTypeError::new_err(format!(
                            "universe.register expects UniverseSpec items (got {ty})"
                        ))
                    })?;
                    flat.push(u.inner.clone());
                }
            } else {
                let ty = item
                    .get_type()
                    .name()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|_| "unknown".to_string());
                return Err(PyTypeError::new_err(format!(
                    "universe.register expects UniverseSpec arguments (got {ty})"
                )));
            }
        }
        if flat.is_empty() {
            return Err(PyValueError::new_err(
                "universe.register requires at least one UniverseSpec",
            ));
        }

        let lab_ref = self.lab.borrow(py);
        // Preserve insertion order for deterministic topological sorting.
        let mut pending: BTreeMap<String, UniverseSpec> = BTreeMap::new();
        let mut order_keys: Vec<String> = Vec::with_capacity(flat.len());
        for s in flat {
            if !pending.contains_key(&s.name) {
                order_keys.push(s.name.clone());
            }
            pending.insert(s.name.clone(), s);
        }

        let mut registered_now: BTreeSet<String> = {
            let sess = lab_ref
                .session
                .lock()
                .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
            sess.universe_specs.keys().cloned().collect()
        };
        let mut ordered: Vec<UniverseSpec> = Vec::with_capacity(pending.len());
        while !pending.is_empty() {
            let mut progressed = false;
            let keys_snapshot: Vec<String> = order_keys
                .iter()
                .filter(|k| pending.contains_key(*k))
                .cloned()
                .collect();
            for name in keys_snapshot {
                let ready = pending
                    .get(&name)
                    .is_some_and(|s| s.parent.as_ref().is_none_or(|p| registered_now.contains(p)));
                if ready && let Some(s) = pending.remove(&name) {
                    registered_now.insert(name);
                    ordered.push(s);
                    progressed = true;
                }
            }
            if !progressed {
                for name in &order_keys {
                    if let Some(s) = pending.remove(name) {
                        ordered.push(s);
                    }
                }
                break;
            }
        }

        let mut names = Vec::with_capacity(ordered.len());
        {
            let mut lab = checked_lab(&lab_ref.inner)?;
            for spec in &ordered {
                lab.define_universe_spec(&spec.name, &spec.expr, spec.parent.as_deref())
                    .map_err(lab_err)?;
            }
        }
        {
            let mut sess = lab_ref
                .session
                .lock()
                .map_err(|_| PyRuntimeError::new_err("session lock poisoned"))?;
            for spec in ordered {
                sess.field_universes
                    .insert(spec.name.clone(), spec.expr.clone());
                sess.universe_specs.insert(spec.name.clone(), spec.clone());
                names.push(spec.name);
            }
            if let Some(def_name) = default {
                if !sess.universe_specs.contains_key(&def_name) {
                    let known: Vec<&str> = sess.universe_specs.keys().map(String::as_str).collect();
                    return Err(PyValueError::new_err(format!(
                        "default universe {def_name:?} is not registered (known: {known:?})"
                    )));
                }
                sess.default_mask = Some(PyString::new(py, &def_name).into_any().unbind());
            }
        }
        Ok(names)
    }

    #[pyo3(signature = (name, *, window=None, max_bytes=None, max_threads=None))]
    fn stats(
        &self,
        py: Python<'_>,
        name: String,
        window: Option<&Bound<'_, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let parsed_win = match window {
            Some(w) if !w.is_none() => {
                let (s, e) = parse_window_pair(w, "window")?;
                Some((naive_date_to_temporal(s)?, naive_date_to_temporal(e)?))
            }
            _ => None,
        };
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let eff_bytes = max_bytes
            .or_else(|| lab.budget_max_bytes())
            .unwrap_or(8_589_934_592);
        let eff_threads = max_threads.or_else(|| lab.budget_max_threads());
        let stats = alfars_lab::factors::matrix::compute_universe_stats(
            &mut lab,
            &name,
            parsed_win,
            eff_bytes,
            eff_threads,
        )
        .map_err(lab_err)?;
        let dict = PyDict::new(py);
        dict.set_item("name", stats.name)?;
        dict.set_item("n_dates", stats.n_dates)?;
        dict.set_item("n_symbols", stats.n_symbols)?;
        dict.set_item("min_members", stats.min_members)?;
        dict.set_item("median_members", stats.median_members)?;
        dict.set_item("mean_members", stats.mean_members)?;
        dict.set_item("max_members", stats.max_members)?;
        dict.set_item("coverage_ratio", stats.coverage_ratio)?;
        dict.set_item("zero_member_dates", stats.zero_member_dates)?;
        dict.set_item("dates", stats.dates)?;
        dict.set_item("daily_counts", stats.daily_counts)?;
        Ok(dict.into_any().unbind())
    }

    fn members(
        &self,
        py: Python<'_>,
        name: String,
        day: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<String>> {
        let d = naive_date_to_temporal(normalize_naive_date(day, "day")?)?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        alfars_lab::factors::matrix::universe_members_dynamic(&mut lab, &name, d).map_err(lab_err)
    }

    #[getter]
    fn current(&self, py: Python<'_>) -> PyResult<Option<String>> {
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        Ok(lab.universe())
    }

    fn __repr__(&self) -> &'static str {
        "UniverseNS()"
    }
}

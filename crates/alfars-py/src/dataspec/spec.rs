//! Multi-source Stage-1 `DataSpec`, `ForeignAsset`, and internal Hive partition
//! discovery helper `_resolve_source_files`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyModule, PyTuple};

use alfars_data::panel::dataspec::{
    DataSpec, ForeignAsset, JoinSpec, SanitizeAdjFactor, TableSource, resolve_source_files,
};

use super::asof_joins::{PyDateAsofJoin, PyEventStateJoin, PyFundamentalAsofJoin};
use super::event_joins::{
    PyAsofJoin, PyEventAggJoin, PyEventCountJoin, PyEventTriggerJoin, PyIntervalJoin, PyStaticJoin,
    PyTableJoin,
};
use super::extract::{
    dump_json_py, extract_opt_str_seq, extract_source_ref, is_mapping, json_value_to_py,
    map_data_err, mapping_str_pairs, mapping_to_btreemap, opt_py_clone, py_type_name,
};
use super::market_joins::{PyFuturesRollJoin, PyIntradayRollupJoin, PyOptionSurfaceJoin};
use super::sources::{PyTableSource, PyUniverseSpec, extract_table_source};
use crate::conversions::normalize_naive_date;

/// Secondary asset-class reference (`DataSpec` + field bindings) joined into a multi-asset panel.
#[pyclass(name = "ForeignAsset", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyForeignAsset {
    pub(crate) inner: ForeignAsset,
    data_py: PyDataSpec,
}

#[pymethods]
impl PyForeignAsset {
    #[new]
    #[pyo3(signature = (
        data,
        foreign_key="stk_code",
        target_key="ts_code",
        project_fields=None,
        project_universes=None,
        lookback_days=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        data: &Bound<'_, PyAny>,
        foreign_key: &str,
        target_key: &str,
        project_fields: Option<&Bound<'_, PyAny>>,
        project_universes: Option<&Bound<'_, PyAny>>,
        lookback_days: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let data_spec = data.extract::<PyDataSpec>().map_err(|_| {
            PyTypeError::new_err(format!(
                "ForeignAsset.data must be a DataSpec (got {})",
                py_type_name(data)
            ))
        })?;
        let pf = match project_fields {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => Some(mapping_str_pairs(v, "ForeignAsset.project_fields")?),
        };
        let pu = extract_opt_str_seq(project_universes, "ForeignAsset.project_universes")?;
        let lb = match lookback_days {
            None => None,
            Some(v) if v.is_none() => None,
            Some(v) => {
                if v.is_instance_of::<PyBool>() || !v.is_instance_of::<PyInt>() {
                    return Err(PyTypeError::new_err(format!(
                        "ForeignAsset.lookback_days must be a non-negative int or None (got {})",
                        py_type_name(v)
                    )));
                }
                let n: i64 = v.extract()?;
                if n < 0 {
                    return Err(PyValueError::new_err(format!(
                        "ForeignAsset.lookback_days must be >= 0 (got {n})"
                    )));
                }
                Some(n as usize)
            }
        };

        let inner = ForeignAsset {
            data: Box::new(data_spec.inner.clone()),
            foreign_key: foreign_key.to_string(),
            target_key: target_key.to_string(),
            project_fields: pf,
            project_universes: pu,
            lookback_days: lb,
        };
        inner.validate().map_err(map_data_err)?;
        Ok(Self {
            inner,
            data_py: data_spec,
        })
    }

    #[getter]
    fn data(&self) -> PyDataSpec {
        self.data_py.clone()
    }
    #[getter]
    fn foreign_key(&self) -> &str {
        &self.inner.foreign_key
    }
    #[getter]
    fn target_key(&self) -> &str {
        &self.inner.target_key
    }
    #[getter]
    fn project_fields<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.project_fields {
            None => Ok(None),
            Some(pairs) => {
                let d = PyDict::new(py);
                for (k, v) in pairs {
                    d.set_item(k, v)?;
                }
                Ok(Some(d))
            }
        }
    }
    #[getter]
    fn project_universes<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.project_universes {
            None => Ok(None),
            Some(us) => Ok(Some(PyTuple::new(py, us)?)),
        }
    }
    #[getter]
    fn lookback_days(&self) -> Option<usize> {
        self.inner.lookback_days
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    fn __repr__(&self) -> String {
        format!(
            "ForeignAsset(foreign_key={:?}, target_key={:?}, lookback_days={:?})",
            self.inner.foreign_key, self.inner.target_key, self.inner.lookback_days
        )
    }
}

/// Declarative multi-source Stage-1 PIT panel specification (`AF-032`..`AF-147`).
///
/// Stage-1 expressions (`row_filter`, `derived`, `post_derived`, and join `filter` predicates)
/// support arithmetic, comparisons, boolean logic (`&`, `|`, `~`, `and`, `or`, `not`),
/// null/finite checks, date/trading-day math, and string predicates (`starts_with` / `startswith`,
/// `ends_with` / `endswith`, `contains` / `contains_str`, with unary `~` / `not`, `AF-135`).
#[pyclass(name = "DataSpec", from_py_object, frozen)]
#[derive(Clone)]
pub(crate) struct PyDataSpec {
    pub(crate) inner: DataSpec,
    primary_py: PyTableSource,
    calendar_py: Option<Arc<Py<PyAny>>>,
    joins_py: Vec<Arc<Py<PyAny>>>,
    foreign_assets_py: Option<Vec<(String, PyForeignAsset)>>,
    has_derived: bool,
    has_post_derived: bool,
    has_aliases: bool,
    has_rename: bool,
}

fn extract_join_spec(obj: &Bound<'_, PyAny>) -> PyResult<JoinSpec> {
    if let Ok(j) = obj.extract::<PyRef<'_, PyTableJoin>>() {
        return Ok(JoinSpec::Table(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyStaticJoin>>() {
        return Ok(JoinSpec::Static(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyAsofJoin>>() {
        return Ok(JoinSpec::Asof(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventTriggerJoin>>() {
        return Ok(JoinSpec::EventTrigger(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventCountJoin>>() {
        return Ok(JoinSpec::EventCount(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventAggJoin>>() {
        return Ok(JoinSpec::EventAgg(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyIntervalJoin>>() {
        return Ok(JoinSpec::Interval(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyDateAsofJoin>>() {
        return Ok(JoinSpec::DateAsof(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyFundamentalAsofJoin>>() {
        return Ok(JoinSpec::FundamentalAsof(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyEventStateJoin>>() {
        return Ok(JoinSpec::EventState(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyIntradayRollupJoin>>() {
        return Ok(JoinSpec::IntradayRollup(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyFuturesRollJoin>>() {
        return Ok(JoinSpec::FuturesRoll(j.inner.clone()));
    }
    if let Ok(j) = obj.extract::<PyRef<'_, PyOptionSurfaceJoin>>() {
        return Ok(JoinSpec::OptionSurface(j.inner.clone()));
    }
    Err(PyTypeError::new_err(format!(
        "DataSpec.joins item must be a *Join spec (got {})",
        py_type_name(obj)
    )))
}

#[pymethods]
impl PyDataSpec {
    #[new]
    #[pyo3(signature = (
        primary,
        calendar=None,
        joins=None,
        row_filter=None,
        derived=None,
        foreign_assets=None,
        universes=None,
        aliases=None,
        rename=None,
        symbols=None,
        custom_fields=None,
        allow_custom_fields=true,
        post_derived=None,
        sanitize_adj_factor="ffill_or_one",
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 constructor mirrors public Python DataSpec join specification signature"
    )]
    fn new(
        py: Python<'_>,
        primary: &Bound<'_, PyAny>,
        calendar: Option<&Bound<'_, PyAny>>,
        joins: Option<&Bound<'_, PyAny>>,
        row_filter: Option<String>,
        derived: Option<&Bound<'_, PyAny>>,
        foreign_assets: Option<&Bound<'_, PyAny>>,
        universes: Option<&Bound<'_, PyAny>>,
        aliases: Option<&Bound<'_, PyAny>>,
        rename: Option<&Bound<'_, PyAny>>,
        symbols: Option<&Bound<'_, PyAny>>,
        custom_fields: Option<&Bound<'_, PyAny>>,
        allow_custom_fields: bool,
        post_derived: Option<&Bound<'_, PyAny>>,
        sanitize_adj_factor: &str,
    ) -> PyResult<Self> {
        let primary_py = if let Ok(ts) = primary.extract::<PyTableSource>() {
            ts
        } else {
            let (src_ref, py_path) = extract_source_ref(py, primary)?;
            PyTableSource {
                inner: TableSource::new(src_ref),
                path_py: Arc::new(py_path.unbind()),
            }
        };

        let (calendar_rust, calendar_py) = match calendar {
            None => (None, None),
            Some(c) if c.is_none() => (None, None),
            Some(c) => {
                let (ts, orig) = extract_table_source(py, c)?;
                (Some(ts), Some(orig))
            }
        };

        let mut join_specs = Vec::new();
        let mut joins_py = Vec::new();
        if let Some(js) = joins
            && !js.is_none()
        {
            for item in js.try_iter()? {
                let b = item?;
                join_specs.push(extract_join_spec(&b)?);
                joins_py.push(Arc::new(b.unbind()));
            }
        }

        let (derived_vec, has_derived) = match derived {
            None => (Vec::new(), false),
            Some(v) if v.is_none() => (Vec::new(), false),
            Some(v) => (mapping_str_pairs(v, "DataSpec.derived")?, true),
        };
        let (post_derived_vec, has_post_derived) = match post_derived {
            None => (Vec::new(), false),
            Some(v) if v.is_none() => (Vec::new(), false),
            Some(v) => (mapping_str_pairs(v, "DataSpec.post_derived")?, true),
        };

        let sanitize_policy =
            SanitizeAdjFactor::parse(sanitize_adj_factor).map_err(map_data_err)?;

        let mut fa_rust: BTreeMap<String, ForeignAsset> = BTreeMap::new();
        let mut fa_py_opt: Option<Vec<(String, PyForeignAsset)>> = None;
        if let Some(fa_obj) = foreign_assets
            && !fa_obj.is_none()
        {
            if !is_mapping(fa_obj) {
                return Err(PyTypeError::new_err(format!(
                    "DataSpec.foreign_assets must be a mapping (got {})",
                    py_type_name(fa_obj)
                )));
            }
            let items = fa_obj.call_method0("items")?;
            let mut pairs = Vec::new();
            for entry in items.try_iter()? {
                let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                let ks = k.str()?.to_string();
                let fa = v.extract::<PyForeignAsset>().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "foreign_assets[{ks:?}] must be a ForeignAsset (got {})",
                        py_type_name(&v)
                    ))
                })?;
                fa_rust.insert(ks.clone(), fa.inner.clone());
                pairs.push((ks, fa));
            }
            fa_py_opt = Some(pairs);
        }

        let mut univ_specs = Vec::new();
        if let Some(us) = universes
            && !us.is_none()
        {
            for item in us.try_iter()? {
                let b = item?;
                let u = b.extract::<PyRef<'_, PyUniverseSpec>>().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "DataSpec.universes items must be UniverseSpec (got {})",
                        py_type_name(&b)
                    ))
                })?;
                univ_specs.push(u.inner.clone());
            }
        }

        let aliases_opt = mapping_to_btreemap(aliases, "DataSpec.aliases")?;
        let has_aliases = aliases_opt.is_some();
        let rename_opt = mapping_to_btreemap(rename, "DataSpec.rename")?;
        let has_rename = rename_opt.is_some();
        let symbols_opt = extract_opt_str_seq(symbols, "DataSpec.symbols")?;
        let custom_fields_opt = extract_opt_str_seq(custom_fields, "DataSpec.custom_fields")?;

        let inner = DataSpec {
            primary: primary_py.inner.clone(),
            calendar: calendar_rust,
            joins: join_specs,
            row_filter,
            derived: derived_vec,
            foreign_assets: fa_rust,
            universes: univ_specs,
            aliases: aliases_opt.unwrap_or_default(),
            rename: rename_opt.unwrap_or_default(),
            symbols: symbols_opt,
            custom_fields: custom_fields_opt,
            allow_custom_fields,
            post_derived: post_derived_vec,
            sanitize_adj_factor: sanitize_policy,
        };
        inner.validate().map_err(map_data_err)?;

        Ok(Self {
            inner,
            primary_py,
            calendar_py,
            joins_py,
            foreign_assets_py: fa_py_opt,
            has_derived,
            has_post_derived,
            has_aliases,
            has_rename,
        })
    }

    #[getter]
    fn primary(&self) -> PyTableSource {
        self.primary_py.clone()
    }
    #[getter]
    fn calendar<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        opt_py_clone(py, &self.calendar_py)
    }
    #[getter]
    fn joins<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<Bound<'py, PyAny>> = self
            .joins_py
            .iter()
            .map(|a| a.as_ref().bind(py).clone())
            .collect();
        PyTuple::new(py, items)
    }
    #[getter]
    fn row_filter(&self) -> Option<&str> {
        self.inner.row_filter.as_deref()
    }
    #[getter]
    fn derived<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_derived {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.derived {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }
    #[getter]
    fn foreign_assets<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(ref pairs) = self.foreign_assets_py else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        for (k, fa) in pairs {
            d.set_item(k, fa.clone().into_pyobject(py)?)?;
        }
        Ok(Some(d))
    }
    #[getter]
    fn universes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<Bound<'py, PyAny>> = self
            .inner
            .universes
            .iter()
            .map(|u| {
                PyUniverseSpec { inner: u.clone() }
                    .into_pyobject(py)
                    .map(|b| b.into_any())
            })
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }
    #[getter]
    fn aliases<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_aliases {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.aliases {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }
    #[getter]
    fn rename<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_rename {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.rename {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }
    #[getter]
    fn symbols<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.symbols {
            None => Ok(None),
            Some(s) => Ok(Some(PyTuple::new(py, s)?)),
        }
    }
    #[getter]
    fn custom_fields<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        match &self.inner.custom_fields {
            None => Ok(None),
            Some(c) => Ok(Some(PyTuple::new(py, c)?)),
        }
    }
    #[getter]
    fn allow_custom_fields(&self) -> bool {
        self.inner.allow_custom_fields
    }
    #[getter]
    fn post_derived<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        if !self.has_post_derived {
            return Ok(None);
        }
        let d = PyDict::new(py);
        for (k, v) in &self.inner.post_derived {
            d.set_item(k, v)?;
        }
        Ok(Some(d))
    }
    #[getter]
    fn sanitize_adj_factor(&self) -> &'static str {
        self.inner.sanitize_adj_factor.as_str()
    }
    #[getter]
    fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        json_value_to_py(py, &self.inner.to_json_value())
    }

    #[pyo3(signature = (*, indent=Some(2)))]
    fn to_json(&self, py: Python<'_>, indent: Option<usize>) -> PyResult<String> {
        dump_json_py(py, &self.inner.to_json_value(), indent)
    }

    fn __repr__(&self) -> String {
        format!(
            "DataSpec(primary={}, joins={}, foreign_assets={}, universes={})",
            self.inner.primary.source.to_json_repr(),
            self.inner.joins.len(),
            self.inner.foreign_assets.len(),
            self.inner.universes.len(),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (path, *, cutoff=None, min_date=None, partition_keys=None))]
pub(crate) fn _resolve_source_files<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    cutoff: Option<&Bound<'py, PyAny>>,
    min_date: Option<&Bound<'py, PyAny>>,
    partition_keys: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyList>, bool)> {
    let p: PathBuf = path.extract()?;
    let norm_cutoff = match cutoff {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(normalize_naive_date(v, "cutoff")?),
    };
    let norm_min = match min_date {
        None => None,
        Some(v) if v.is_none() => None,
        Some(v) => Some(normalize_naive_date(v, "min_date")?),
    };
    let pkeys = extract_opt_str_seq(partition_keys, "partition_keys")?;

    let (files, is_hive) =
        resolve_source_files(&p, norm_cutoff, norm_min, pkeys.as_deref()).map_err(map_data_err)?;
    let pathlib_path = PyModule::import(py, "pathlib")?.getattr("Path")?;
    let list = PyList::empty(py);
    for f in files {
        list.append(pathlib_path.call1((f,))?)?;
    }
    Ok((list, is_hive))
}

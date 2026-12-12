//! Native Rust `StratNS` (`lab.strat`).

use std::collections::BTreeMap;
use std::sync::Arc;

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyMemoryError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule, PyString};

use alfars_core::time::DateRange;
use alfars_lab::legacy::strat_legacy::LegacyLabStratExt;
use alfars_lab::{FactorValueRecord, LabError};

use crate::conversions::{
    OptArg, extract_mask_arg, extract_strat_factor_records, lab_err, naive_date_to_temporal,
    parse_monotone_constraints_arg, parse_string_params_dict, parse_window_pair, serde_to_py_dict,
    unwrap_eval_many_envelope,
};
use crate::factor::PyFactor;
use crate::lab::{PyLab, checked_lab};
use crate::ns::factor::eval_factors_inner;
use crate::strat::{
    PyStrat, PyStratBenchmarkComparison, PyStratCatalogSelection, PyStratFactorBenchmark,
    PyStratFactorBenchmarks, PyStratLgbmResearch, PyStratLibrarySelection, PyStratLinearResearch,
    PyStratPreparation, PyStratPreview, PyStratResearchBacktest, PySynthesizeConfig,
};

fn is_mapping(obj: &Bound<'_, PyAny>) -> bool {
    if obj.cast::<PyDict>().is_ok() {
        return true;
    }
    if let Ok(abc) = PyModule::import(obj.py(), "collections.abc")
        && let Ok(mapping_cls) = abc.getattr("Mapping")
        && let Ok(ok) = obj.is_instance(&mapping_cls)
    {
        return ok;
    }
    false
}

fn resolve_window(window: &Bound<'_, PyAny>, arg: &str) -> PyResult<DateRange> {
    let (s, e) = parse_window_pair(window, arg)?;
    DateRange::new(naive_date_to_temporal(s)?, naive_date_to_temporal(e)?)
        .ok_or_else(|| PyValueError::new_err("window start must not follow end"))
}

fn resolve_budget_bytes(lab: &alfars_lab::AlfarsLab, explicit: Option<usize>) -> usize {
    explicit
        .or_else(|| lab.budget_max_bytes().map(|b| b as usize))
        .unwrap_or(4 << 30)
}

type ResolvedFeatures<'py> = (Vec<Bound<'py, PyAny>>, Option<Vec<String>>);

/// Accept `Sequence[Factor|Strat*|str]`, `Mapping[str, Factor|Strat*|str]`, or
/// an `eval_many(...)` result envelope (auto-unwrapping `"factors"` and raising
/// `ValueError` when `failed > 0`), batch-evaluating any Expr DSL strings in a
/// single shared Rust panel pass.
fn resolve_features<'py>(
    py: Python<'py>,
    lab_py: &Py<PyLab>,
    features: &Bound<'py, PyAny>,
    eff_mask: Option<&Py<PyAny>>,
    max_threads: Option<usize>,
) -> PyResult<ResolvedFeatures<'py>> {
    // AF-139: Unwrap eval_many() envelope before iterating, failing loudly if failed > 0.
    let source_obj: Bound<'py, PyAny> =
        if let Some(factors_dict) = unwrap_eval_many_envelope(features, "strat")? {
            factors_dict.into_any()
        } else {
            features.clone()
        };
    let (mut items, names): (Vec<Bound<'py, PyAny>>, Option<Vec<String>>) =
        if is_mapping(&source_obj) {
            let mut ns = Vec::new();
            let mut vals = Vec::new();
            for entry in source_obj.call_method0("items")?.try_iter()? {
                let (k, v): (Bound<'py, PyAny>, Bound<'py, PyAny>) = entry?.extract()?;
                ns.push(k.str()?.to_string());
                vals.push(v);
            }
            (vals, Some(ns))
        } else {
            let mut vals = Vec::new();
            for item in source_obj.try_iter()? {
                vals.push(item?);
            }
            (vals, None)
        };

    let expr_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| it.is_instance_of::<PyString>().then_some(i))
        .collect();
    if expr_indices.is_empty() {
        return Ok((items, names));
    }

    let mut expr_items: Vec<(String, String)> = Vec::with_capacity(expr_indices.len());
    let mut seen_keys = std::collections::BTreeSet::new();
    let mut idx_to_key: Vec<(usize, String)> = Vec::with_capacity(expr_indices.len());
    for (pos, &idx) in expr_indices.iter().enumerate() {
        let mut key = match &names {
            Some(ns) => ns
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("__strat_expr_{pos}__")),
            None => format!("__strat_expr_{pos}__"),
        };
        if !seen_keys.insert(key.clone()) {
            key = format!("{key}__{pos}");
            seen_keys.insert(key.clone());
        }
        let item = items
            .get(idx)
            .ok_or_else(|| PyRuntimeError::new_err("feature index out of bounds"))?;
        let expr_str: String = item.extract()?;
        expr_items.push((key.clone(), expr_str));
        idx_to_key.push((idx, key));
    }

    let mask_str: Option<String> = eff_mask.and_then(|m| m.bind(py).extract::<String>().ok());
    let inner_arc = Arc::clone(&lab_py.borrow(py).inner);
    let batch_sz = Some(expr_items.len().max(1));
    let many_py = eval_factors_inner(
        py,
        inner_arc,
        expr_items,
        "long",
        None,
        mask_str,
        "CN",
        None,
        batch_sz,
        None,
        max_threads,
        None,
        false,
    )?;
    let many_dict = many_py.bind(py).cast::<PyDict>()?;
    let failed_count: usize = many_dict
        .get_item("failed")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(0);
    if failed_count > 0 {
        let failures = many_dict
            .get_item("failures")?
            .ok_or_else(|| PyRuntimeError::new_err("feature expression failed"))?;
        let fail_dict = failures.cast::<PyDict>()?;
        if let Some((k, e)) = fail_dict.iter().next() {
            return Err(PyRuntimeError::new_err(format!(
                "feature expression {} failed: {}",
                k.repr()?,
                e.str()?
            )));
        }
        return Err(PyRuntimeError::new_err("feature expression failed"));
    }
    let evaluated = many_dict
        .get_item("factors")?
        .ok_or_else(|| PyRuntimeError::new_err("eval_many missing 'factors'"))?;
    let eval_dict = evaluated.cast::<PyDict>()?;
    for (idx, key) in idx_to_key {
        let fac = eval_dict
            .get_item(&key)?
            .ok_or_else(|| PyRuntimeError::new_err(format!("missing evaluated feature {key:?}")))?;
        if let Some(slot) = items.get_mut(idx) {
            *slot = fac;
        }
    }
    Ok((items, names))
}

fn canonical_symbol_perm(symbols: &Option<Vec<String>>) -> Option<Vec<usize>> {
    let syms = symbols.as_ref()?;
    let n = syms.len();
    if n <= 1 {
        return None;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| syms.get(a).cmp(&syms.get(b)));
    if order.iter().enumerate().all(|(i, &p)| i == p) {
        None
    } else {
        Some(order)
    }
}

fn permute_matrix_cols(
    values: Vec<f64>,
    n_rows: usize,
    n_cols: usize,
    perm: Option<&[usize]>,
) -> Vec<f64> {
    let Some(order) = perm else {
        return values;
    };
    let mut out = vec![f64::NAN; n_rows * n_cols];
    for r in 0..n_rows {
        let off = r * n_cols;
        for (new_c, &old_c) in order.iter().enumerate() {
            if let (Some(dst), Some(&val)) = (out.get_mut(off + new_c), values.get(off + old_c)) {
                *dst = val;
            }
        }
    }
    out
}

/// Strictly causal PIT Online Expert Stacking result returned by `lab.strat.research_online` (`AF-132`).
#[pyclass(name = "OnlineExpertResult", frozen)]
pub struct PyOnlineExpertResult {
    pub(crate) inner: alfars_lab::OnlineExpertResearchResult,
    pub(crate) symbols: Option<Vec<String>>,
}

#[pymethods]
impl PyOnlineExpertResult {
    #[getter]
    fn dates(&self) -> Vec<u64> {
        self.inner
            .dates()
            .iter()
            .copied()
            .map(alfars_core::time::TradingDate::days)
            .collect()
    }

    #[getter]
    fn date_strs(&self) -> Vec<String> {
        self.inner
            .dates()
            .iter()
            .map(crate::conversions::fmt_trading_day)
            .collect()
    }

    #[getter]
    fn codes(&self) -> Vec<String> {
        match &self.symbols {
            Some(syms) => match canonical_symbol_perm(&self.symbols) {
                None => syms.clone(),
                Some(order) => order
                    .into_iter()
                    .filter_map(|i| syms.get(i).cloned())
                    .collect(),
            },
            None => self
                .inner
                .instruments()
                .iter()
                .map(|id| id.as_u64().to_string())
                .collect(),
        }
    }

    #[getter]
    fn symbols(&self) -> Vec<String> {
        self.codes()
    }

    #[getter]
    fn expert_names(&self) -> Vec<String> {
        self.inner.expert_names().to_vec()
    }

    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n_rows = self.inner.dates().len();
        let n_cols = self.inner.instruments().len();
        let perm = canonical_symbol_perm(&self.symbols);
        let vals = permute_matrix_cols(
            self.inner.values().to_vec(),
            n_rows,
            n_cols,
            perm.as_deref(),
        );
        let matrix = Array2::from_shape_vec((n_rows, n_cols), vals)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n_rows = self.inner.dates().len();
        let n_experts = self.inner.expert_names().len();
        let matrix = Array2::from_shape_vec((n_rows, n_experts), self.inner.weights().to_vec())
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok(matrix.into_pyarray(py))
    }

    #[getter]
    fn n_eff<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from_vec(self.inner.n_eff().to_vec()).into_pyarray(py)
    }

    #[getter]
    fn n_updates(&self) -> usize {
        self.inner.n_updates()
    }

    #[getter]
    fn final_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, &w) in self.inner.final_weights() {
            d.set_item(name, w)?;
        }
        Ok(d)
    }

    #[getter]
    fn mean_n_eff(&self) -> f64 {
        self.inner.mean_n_eff()
    }

    #[getter]
    fn min_n_eff(&self) -> f64 {
        self.inner.min_n_eff()
    }

    #[getter]
    fn weight_turnover(&self) -> f64 {
        self.inner.weight_turnover()
    }

    #[getter]
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let base = serde_to_py_dict(py, self.inner.parameters())?;
        let d = base.bind(py).cast::<PyDict>()?;
        d.set_item("expert_names", self.inner.expert_names().to_vec())?;
        d.set_item("final_weights", self.final_weights(py)?)?;
        d.set_item("n_dates", self.inner.dates().len())?;
        d.set_item("n_assets", self.inner.instruments().len())?;
        d.set_item("n_updates", self.inner.n_updates())?;
        d.set_item("mean_n_eff", self.inner.mean_n_eff())?;
        d.set_item("min_n_eff", self.inner.min_n_eff())?;
        d.set_item("weight_turnover", self.inner.weight_turnover())?;
        Ok(base)
    }

    #[pyo3(signature = (name=None))]
    fn to_factor(&self, name: Option<&str>) -> PyResult<PyFactor> {
        let record = self.inner.to_factor_record(name).map_err(lab_err)?;
        Ok(PyFactor {
            inner: record,
            symbols: self.symbols.clone(),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "OnlineExpertResult(dates={}, assets={}, experts={}, n_updates={}, mean_n_eff={:.2})",
            self.inner.dates().len(),
            self.inner.instruments().len(),
            self.inner.expert_names().len(),
            self.inner.n_updates(),
            self.inner.mean_n_eff(),
        )
    }
}

/// Owner-backed multi-factor synthesis with Rust-owned native fitting (`lab.strat`).
#[pyclass(name = "StratNS")]
pub struct PyStratNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyStratNS {
    #[pyo3(signature = (
        factors,
        *,
        method="rank_average",
        weights=None,
        mask=OptArg::Unset,
        missing_policy="renormalize",
        max_task_allocation_bytes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn preview(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        method: &str,
        weights: Option<&Bound<'_, PyAny>>,
        mask: OptArg<Option<Py<PyAny>>>,
        missing_policy: &str,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratPreview> {
        let eff_mask = {
            let lab_ref = self.lab.borrow(py);
            lab_ref.resolve_mask_any(py, &mask)?
        };
        let (resolved_factors, names) =
            resolve_features(py, &self.lab, factors, eff_mask.as_ref(), None)?;
        let weight_list: Option<Vec<f64>> = match weights {
            None => None,
            Some(w) if w.is_none() => None,
            Some(w) => {
                if is_mapping(w) {
                    let Some(ref factor_names) = names else {
                        return Err(PyValueError::new_err(
                            "dict weights require factors to be passed as a {name: factor} mapping",
                        ));
                    };
                    let mut w_map: BTreeMap<String, f64> = BTreeMap::new();
                    let mut w_keys: Vec<String> = Vec::new();
                    for entry in w.call_method0("items")?.try_iter()? {
                        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                        let ks = k.str()?.to_string();
                        w_keys.push(ks.clone());
                        w_map.insert(ks, v.extract::<f64>()?);
                    }
                    let missing_keys: Vec<&String> = factor_names
                        .iter()
                        .filter(|n| !w_map.contains_key(n.as_str()))
                        .collect();
                    let extra_keys: Vec<&String> = w_keys
                        .iter()
                        .filter(|k| !factor_names.contains(*k))
                        .collect();
                    if !missing_keys.is_empty() || !extra_keys.is_empty() {
                        return Err(PyValueError::new_err(format!(
                            "weights keys must match factor names (missing={missing_keys:?}, extra={extra_keys:?})"
                        )));
                    }
                    Some(
                        factor_names
                            .iter()
                            .filter_map(|n| w_map.get(n).copied())
                            .collect(),
                    )
                } else {
                    let mut out = Vec::new();
                    for item in w.try_iter()? {
                        out.push(item?.extract::<f64>()?);
                    }
                    Some(out)
                }
            }
        };

        let preview_method = alfars_strat::PreviewMethod::parse(method)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let policy = alfars_strat::MissingPolicy::parse(missing_policy)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let owned_records = extract_strat_factor_records(&resolved_factors, "preview_strat")?;
        let factor_refs: Vec<&FactorValueRecord> = owned_records.iter().collect();
        let (mask_expr, mask_factor) = extract_mask_arg(eff_mask.as_ref().map(|m| m.bind(py)))?;

        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        let budget_threads = lab.budget_max_threads();
        let resolved_mask = if let Some(&first_ref) = factor_refs.first()
            && (mask_expr.is_some() || mask_factor.is_some())
        {
            alfars_lab::factors::postprocess::resolve_strat_mask(
                &mut lab,
                first_ref,
                mask_expr.as_deref(),
                mask_factor.as_ref(),
                cap as u64,
                budget_threads,
            )
            .map_err(lab_err)?
        } else {
            None
        };
        let preview = alfars_lab::modeling::preview_strat_ext(
            &lab,
            &factor_refs,
            preview_method,
            weight_list.as_deref(),
            resolved_mask.as_deref(),
            policy,
            cap,
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            other => lab_err(other),
        })?;
        let symbols =
            alfars_lab::execution::t2_weights::resolve_symbols(&lab, &preview.signal.instruments)
                .ok();
        Ok(PyStratPreview {
            inner: preview,
            symbols,
        })
    }

    /// Internal test hook for warehouse Strat preparation (replaces `lab._inner.prepare_strat`).
    fn _prepare(&self, py: Python<'_>, config: PySynthesizeConfig) -> PyResult<PyStratPreparation> {
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        Ok(PyStratPreparation {
            inner: lab.prepare_strat(config.inner).map_err(lab_err)?,
        })
    }

    fn synthesize(&self, py: Python<'_>, config: PySynthesizeConfig) -> PyResult<PyStrat> {
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let preparation = lab.prepare_strat(config.inner).map_err(lab_err)?;
        Ok(PyStrat {
            inner: lab
                .complete_strat(&preparation.preparation_id)
                .map_err(lab_err)?,
        })
    }

    #[pyo3(signature = (
        universe,
        *,
        selection_window,
        ids=None,
        max_task_allocation_bytes=None,
        share_exchange_catalog=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn plan_catalog(
        &self,
        py: Python<'_>,
        universe: &str,
        selection_window: &Bound<'_, PyAny>,
        ids: Option<Vec<String>>,
        max_task_allocation_bytes: Option<usize>,
        share_exchange_catalog: Option<String>,
    ) -> PyResult<Py<PyAny>> {
        let window = resolve_window(selection_window, "selection_window")?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        let plan = lab
            .plan_strat_catalog(universe, window, ids, cap, share_exchange_catalog)
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                other => lab_err(other),
            })?;
        serde_to_py_dict(py, &plan)
    }

    #[pyo3(signature = (plan_id, *, max_abs_spearman=0.70, max_task_allocation_bytes=None))]
    fn select_lgbm_catalog(
        &self,
        py: Python<'_>,
        plan_id: &str,
        max_abs_spearman: f64,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratCatalogSelection> {
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        Ok(PyStratCatalogSelection {
            inner: lab
                .select_lgbm_catalog(plan_id, max_abs_spearman, cap)
                .map_err(|error| match error {
                    LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                    other => lab_err(other),
                })?,
        })
    }

    #[pyo3(signature = (
        selection,
        *,
        fit_window,
        inference_window,
        cadence_days=25,
        n_estimators=64,
        max_task_allocation_bytes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn research_lgbm_catalog(
        &self,
        py: Python<'_>,
        selection: PyRef<'_, PyStratCatalogSelection>,
        fit_window: &Bound<'_, PyAny>,
        inference_window: &Bound<'_, PyAny>,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratLgbmResearch> {
        let fit = resolve_window(fit_window, "fit_window")?;
        let inf = resolve_window(inference_window, "inference_window")?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        let research = lab
            .research_lgbm_catalog(&selection.inner, fit, inf, cadence_days, n_estimators, cap)
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                LabError::Strat(alfars_strat::StratError::ResourceLimit {
                    requested,
                    limit,
                    stage,
                }) => PyMemoryError::new_err(format!("{stage:?}: {requested} exceeds {limit}")),
                other => lab_err(other),
            })?;
        let symbols = alfars_lab::execution::t2_weights::resolve_symbols(
            &lab,
            &research.baseline().signal.instruments,
        )
        .ok();
        Ok(PyStratLgbmResearch {
            inner: research,
            symbols,
        })
    }

    #[pyo3(signature = (research, *, max_task_allocation_bytes=None))]
    fn backtest_lgbm(
        &self,
        py: Python<'_>,
        research: PyRef<'_, PyStratLgbmResearch>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratResearchBacktest> {
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        Ok(PyStratResearchBacktest {
            inner: lab.backtest_lgbm_research(&research.inner, cap).map_err(
                |error| match error {
                    LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                    other => lab_err(other),
                },
            )?,
        })
    }

    #[pyo3(signature = (
        plan_id,
        definition_ids,
        *,
        fit_window,
        inference_window,
        cadence_days=25,
        max_task_allocation_bytes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn research_factor_benchmarks(
        &self,
        py: Python<'_>,
        plan_id: &str,
        definition_ids: Vec<String>,
        fit_window: &Bound<'_, PyAny>,
        inference_window: &Bound<'_, PyAny>,
        cadence_days: usize,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratFactorBenchmarks> {
        let fit = resolve_window(fit_window, "fit_window")?;
        let inf = resolve_window(inference_window, "inference_window")?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        Ok(PyStratFactorBenchmarks {
            inner: lab
                .research_factor_benchmarks(plan_id, &definition_ids, fit, inf, cadence_days, cap)
                .map_err(|error| match error {
                    LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                    LabError::Strat(alfars_strat::StratError::ResourceLimit {
                        requested,
                        limit,
                        stage,
                    }) => PyMemoryError::new_err(format!("{stage:?}: {requested} exceeds {limit}")),
                    other => lab_err(other),
                })?,
        })
    }

    #[pyo3(signature = (benchmark, *, max_task_allocation_bytes=None))]
    fn backtest_factor_benchmark(
        &self,
        py: Python<'_>,
        benchmark: PyRef<'_, PyStratFactorBenchmark>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratResearchBacktest> {
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        Ok(PyStratResearchBacktest {
            inner: lab
                .backtest_factor_benchmark(&benchmark.inner, cap)
                .map_err(|error| match error {
                    LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                    other => lab_err(other),
                })?,
        })
    }

    #[pyo3(signature = (
        selection,
        *,
        fit_window,
        inference_window,
        cadence_days=25,
        n_estimators=64,
        max_task_allocation_bytes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn research_lgbm_library(
        &self,
        py: Python<'_>,
        selection: PyRef<'_, PyStratLibrarySelection>,
        fit_window: &Bound<'_, PyAny>,
        inference_window: &Bound<'_, PyAny>,
        cadence_days: usize,
        n_estimators: usize,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratLgbmResearch> {
        let fit = resolve_window(fit_window, "fit_window")?;
        let inf = resolve_window(inference_window, "inference_window")?;
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        let research = lab
            .research_lgbm_library(&selection.inner, fit, inf, cadence_days, n_estimators, cap)
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                LabError::Strat(alfars_strat::StratError::ResourceLimit {
                    requested,
                    limit,
                    stage,
                }) => PyMemoryError::new_err(format!("{stage:?}: {requested} exceeds {limit}")),
                other => lab_err(other),
            })?;
        let symbols = alfars_lab::execution::t2_weights::resolve_symbols(
            &lab,
            &research.baseline().signal.instruments,
        )
        .ok();
        Ok(PyStratLgbmResearch {
            inner: research,
            symbols,
        })
    }

    #[pyo3(signature = (plan_id, *, target_count=300, max_abs_spearman=0.70, max_task_allocation_bytes=None))]
    fn select_lgbm_factors(
        &self,
        py: Python<'_>,
        plan_id: &str,
        target_count: usize,
        max_abs_spearman: f64,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratLibrarySelection> {
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        Ok(PyStratLibrarySelection {
            inner: lab
                .select_lgbm_factors(plan_id, target_count, max_abs_spearman, cap)
                .map_err(|e| match e {
                    LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                    other => lab_err(other),
                })?,
        })
    }

    #[pyo3(signature = (
        factors,
        *,
        fit_window,
        inference_window,
        cadence_days=20,
        n_estimators=64,
        label=None,
        mask=OptArg::Unset,
        fit_mode="expanding",
        rolling_window_days=None,
        purge_gap=None,
        lgbm_params=None,
        monotone_constraints=None,
        feature_transform="none",
        post_zscore=false,
        include_model_text=false,
        max_threads=None,
        max_task_allocation_bytes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn research_lgbm(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        fit_window: &Bound<'_, PyAny>,
        inference_window: &Bound<'_, PyAny>,
        cadence_days: usize,
        n_estimators: usize,
        label: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        fit_mode: &str,
        rolling_window_days: Option<usize>,
        purge_gap: Option<usize>,
        lgbm_params: Option<&Bound<'_, PyAny>>,
        monotone_constraints: Option<&Bound<'_, PyAny>>,
        feature_transform: &str,
        post_zscore: bool,
        include_model_text: bool,
        max_threads: Option<usize>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratLgbmResearch> {
        let fit = resolve_window(fit_window, "fit_window")?;
        let inf = resolve_window(inference_window, "inference_window")?;
        let eff_mask = {
            let lab_ref = self.lab.borrow(py);
            lab_ref.resolve_mask_any(py, &mask)?
        };
        let (resolved_factors, feature_names) =
            resolve_features(py, &self.lab, factors, eff_mask.as_ref(), max_threads)?;
        let owned_records = extract_strat_factor_records(&resolved_factors, "research_lgbm")?;
        let factor_refs: Vec<&FactorValueRecord> = owned_records.iter().collect();
        let (mask_expr, mask_factor) = extract_mask_arg(eff_mask.as_ref().map(|m| m.bind(py)))?;
        let parsed_fit_mode = alfars_strat::FitMode::parse(fit_mode)
            .map_err(LabError::Strat)
            .map_err(lab_err)?;
        let parsed_transform = alfars_strat::FeatureTransformKind::parse(feature_transform)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let params_dict_owned: Option<Bound<'_, PyDict>> = match lgbm_params {
            None => None,
            Some(p) if p.is_none() => None,
            Some(p) => {
                if let Ok(d) = p.cast::<PyDict>() {
                    Some(d.clone())
                } else {
                    let d = PyDict::new(py);
                    for entry in p.call_method0("items")?.try_iter()? {
                        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
                        d.set_item(k, v)?;
                    }
                    Some(d)
                }
            }
        };
        let mut params_map = parse_string_params_dict(params_dict_owned.as_ref())?;
        let (mc_map, mc_vec) = parse_monotone_constraints_arg(monotone_constraints)?;
        let named_monotone_constraints = if let Some(map) = mc_map {
            Some(map)
        } else if let Some(vec) = mc_vec {
            if params_map.contains_key("monotone_constraints") {
                return Err(PyValueError::new_err(
                    "pass monotone_constraints either via monotone_constraints= or lgbm_params['monotone_constraints'], not both",
                ));
            }
            if vec.len() != owned_records.len() {
                return Err(PyValueError::new_err(format!(
                    "monotone_constraints length {} != feature count {}",
                    vec.len(),
                    owned_records.len()
                )));
            }
            let csv = vec.iter().map(i8::to_string).collect::<Vec<_>>().join(",");
            params_map.insert("monotone_constraints".to_string(), csv);
            None
        } else {
            None
        };
        let options = alfars_lab::ResearchLgbmOptions {
            label,
            mask_expr,
            fit_mode: parsed_fit_mode,
            rolling_window_days,
            purge_gap,
            lgbm_params: params_map,
            feature_transform: parsed_transform,
            post_zscore,
            include_model_text,
            max_threads,
            feature_names,
            monotone_constraints: named_monotone_constraints,
        };
        let lab_ref = self.lab.borrow(py);
        let mut lab = checked_lab(&lab_ref.inner)?;
        let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
        let research = alfars_lab::modeling::research_lgbm_with_options(
            &mut lab,
            &factor_refs,
            mask_factor.as_ref(),
            fit,
            inf,
            cadence_days,
            n_estimators,
            options,
            cap,
        )
        .map_err(|error| match error {
            LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
            LabError::Strat(alfars_strat::StratError::ResourceLimit {
                requested,
                limit,
                stage,
            }) => PyMemoryError::new_err(format!("{stage:?}: {requested} exceeds {limit}")),
            other => lab_err(other),
        })?;
        let symbols = alfars_lab::execution::t2_weights::resolve_symbols(
            &lab,
            &research.baseline().signal.instruments,
        )
        .ok();
        Ok(PyStratLgbmResearch {
            inner: research,
            symbols,
        })
    }

    #[pyo3(signature = (
        features,
        *,
        model="lasso_cv",
        label=Some("cs_rank_gauss(fwd_ret(vwap, 5))".to_string()),
        mask=OptArg::Unset,
        fit_window,
        inference_window,
        cadence_days=20,
        fit_mode="expanding",
        rolling_window_days=None,
        purge_gap=None,
        alpha=None,
        alphas=None,
        l1_ratio=0.5,
        cv_folds=5,
        positive=false,
        fit_intercept=false,
        l1_normalize=false,
        feature_transform="cs_rank",
        impute="zero",
        post_zscore=false,
        weights=None,
        min_feature_weight=None,
        max_feature_weight=None,
        max_threads=None,
        max_task_allocation_bytes=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn research_linear(
        &self,
        py: Python<'_>,
        features: &Bound<'_, PyAny>,
        model: &str,
        label: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        fit_window: &Bound<'_, PyAny>,
        inference_window: &Bound<'_, PyAny>,
        cadence_days: usize,
        fit_mode: &str,
        rolling_window_days: Option<usize>,
        purge_gap: Option<usize>,
        alpha: Option<f64>,
        alphas: Option<Vec<f64>>,
        l1_ratio: f64,
        cv_folds: usize,
        positive: bool,
        fit_intercept: bool,
        l1_normalize: bool,
        feature_transform: &str,
        impute: &str,
        post_zscore: bool,
        weights: Option<&Bound<'_, PyAny>>,
        min_feature_weight: Option<f64>,
        max_feature_weight: Option<f64>,
        max_threads: Option<usize>,
        max_task_allocation_bytes: Option<usize>,
    ) -> PyResult<PyStratLinearResearch> {
        let fit_range = resolve_window(fit_window, "fit_window")?;
        let inf_range = resolve_window(inference_window, "inference_window")?;
        let eff_mask = {
            let lab_ref = self.lab.borrow(py);
            lab_ref.resolve_mask_any(py, &mask)?
        };
        let (resolved_factors, names) =
            resolve_features(py, &self.lab, features, eff_mask.as_ref(), max_threads)?;
        let owned_records = extract_strat_factor_records(&resolved_factors, "research_linear")?;
        let fixed_weights: Option<Vec<f64>> = match weights {
            None => None,
            Some(obj) if obj.is_none() => None,
            Some(obj) => {
                if let Ok(dict) = obj.cast::<PyDict>() {
                    let feat_names = names.as_ref().ok_or_else(|| {
                        PyValueError::new_err(
                            "research_linear: weights dict requires named features dict",
                        )
                    })?;
                    let mut v = Vec::with_capacity(feat_names.len());
                    for nm in feat_names {
                        let wv = dict.get_item(nm)?.ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "research_linear: weights missing entry for feature {nm:?}"
                            ))
                        })?;
                        v.push(wv.extract::<f64>()?);
                    }
                    Some(v)
                } else {
                    let mut v = Vec::new();
                    for item in obj.try_iter()? {
                        v.push(item?.extract::<f64>()?);
                    }
                    Some(v)
                }
            }
        };
        let (mask_expr, mask_factor) = extract_mask_arg(eff_mask.as_ref().map(|m| m.bind(py)))?;
        let parsed_model = alfars_strat::LinearModelKind::parse(model)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let parsed_fit_mode = alfars_strat::FitMode::parse(fit_mode)
            .map_err(LabError::Strat)
            .map_err(lab_err)?;
        let parsed_transform = alfars_strat::FeatureTransformKind::parse(feature_transform)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let parsed_impute = alfars_strat::ImputePolicy::parse(impute)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let options = alfars_lab::ResearchLinearOptions {
            model: parsed_model,
            label,
            mask_expr,
            fit_mode: parsed_fit_mode,
            rolling_window_days,
            purge_gap,
            alpha,
            alphas,
            l1_ratio,
            cv_folds,
            positive,
            fit_intercept,
            l1_normalize,
            feature_transform: parsed_transform,
            impute: parsed_impute,
            post_zscore,
            max_threads,
            feature_names: names,
            fixed_weights,
            min_feature_weight,
            max_feature_weight,
        };
        let inner = Arc::clone(&self.lab.borrow(py).inner);
        let (research, symbols) = py.detach(move || {
            let factor_refs: Vec<&FactorValueRecord> = owned_records.iter().collect();
            let mut lab = checked_lab(&inner)?;
            let cap = resolve_budget_bytes(&lab, max_task_allocation_bytes);
            let research = alfars_lab::modeling::research_linear(
                &mut lab,
                &factor_refs,
                mask_factor.as_ref(),
                fit_range,
                inf_range,
                cadence_days,
                options,
                cap,
            )
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                LabError::Strat(alfars_strat::StratError::ResourceLimit {
                    requested,
                    limit,
                    stage,
                }) => PyMemoryError::new_err(format!("{stage:?}: {requested} exceeds {limit}")),
                other => lab_err(other),
            })?;
            let symbols = alfars_lab::execution::t2_weights::resolve_symbols(
                &lab,
                &research.baseline().signal.instruments,
            )
            .ok();
            Ok::<_, PyErr>((research, symbols))
        })?;
        Ok(PyStratLinearResearch {
            inner: research,
            symbols,
        })
    }

    /// Strictly causal PIT Online Expert Stacking (`Fixed-Share` / `Discounted-MWU`)
    /// over `K >= 1` lagged factor/model score panels (`AF-132`).
    #[pyo3(signature = (
        factors,
        *,
        fit_window,
        inference_window=None,
        method="fixed_share",
        eta=1.0,
        alpha_share=0.05,
        discount=0.98,
        loss="rank_ic",
        label=None,
        mask=OptArg::Unset,
        purge_gap=None,
        min_obs=5,
        feature_transform="none",
        post_zscore=false,
        max_bytes=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python StratNS API signature"
    )]
    fn research_online(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        fit_window: &Bound<'_, PyAny>,
        inference_window: Option<&Bound<'_, PyAny>>,
        method: &str,
        eta: f64,
        alpha_share: f64,
        discount: f64,
        loss: &str,
        label: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        purge_gap: Option<usize>,
        min_obs: usize,
        feature_transform: &str,
        post_zscore: bool,
        max_bytes: Option<usize>,
        max_threads: Option<usize>,
    ) -> PyResult<PyOnlineExpertResult> {
        let fit_range = resolve_window(fit_window, "fit_window")?;
        let inf_range = match inference_window {
            Some(w) if !w.is_none() => Some(resolve_window(w, "inference_window")?),
            _ => None,
        };
        let eff_mask = {
            let lab_ref = self.lab.borrow(py);
            lab_ref.resolve_mask_any(py, &mask)?
        };
        let (resolved_factors, feature_names) =
            resolve_features(py, &self.lab, factors, eff_mask.as_ref(), max_threads)?;
        let owned_records = extract_strat_factor_records(&resolved_factors, "research_online")?;
        let (mask_expr, mask_factor) = extract_mask_arg(eff_mask.as_ref().map(|m| m.bind(py)))?;
        let parsed_method = alfars_strat::OnlineExpertMethod::parse(method)
            .map_err(LabError::Strat)
            .map_err(lab_err)?;
        let parsed_loss = alfars_strat::OnlineLossKind::parse(loss)
            .map_err(LabError::Strat)
            .map_err(lab_err)?;
        let parsed_transform = alfars_strat::FeatureTransformKind::parse(feature_transform)
            .map_err(|e| PyValueError::new_err(format!("{e}")))?;
        let options = alfars_lab::OnlineExpertResearchOptions {
            method: parsed_method,
            eta,
            alpha_share,
            discount,
            loss: parsed_loss,
            purge_gap,
            min_obs,
            label,
            mask_expr,
            feature_transform: parsed_transform,
            post_zscore,
            max_threads,
            feature_names,
        };
        let inner = Arc::clone(&self.lab.borrow(py).inner);
        let (research, symbols) = py.detach(move || {
            let factor_refs: Vec<&FactorValueRecord> = owned_records.iter().collect();
            let mut lab = checked_lab(&inner)?;
            let cap = resolve_budget_bytes(&lab, max_bytes);
            let research = alfars_lab::modeling::research_online(
                &mut lab,
                &factor_refs,
                mask_factor.as_ref(),
                fit_range,
                inf_range,
                options,
                cap,
            )
            .map_err(|error| match error {
                LabError::ResourceLimit { detail } => PyMemoryError::new_err(detail),
                LabError::Strat(alfars_strat::StratError::ResourceLimit {
                    requested,
                    limit,
                    stage,
                }) => PyMemoryError::new_err(format!("{stage:?}: {requested} exceeds {limit}")),
                other => lab_err(other),
            })?;
            let symbols =
                alfars_lab::execution::t2_weights::resolve_symbols(&lab, research.instruments())
                    .ok();
            Ok::<_, PyErr>((research, symbols))
        })?;
        Ok(PyOnlineExpertResult {
            inner: research,
            symbols,
        })
    }

    fn get(&self, py: Python<'_>, fingerprint: String) -> PyResult<PyStrat> {
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        Ok(PyStrat {
            inner: lab.get_strat(&fingerprint).map_err(lab_err)?,
        })
    }

    fn comparison(
        &self,
        py: Python<'_>,
        fingerprint: String,
    ) -> PyResult<PyStratBenchmarkComparison> {
        let lab_ref = self.lab.borrow(py);
        let lab = checked_lab(&lab_ref.inner)?;
        Ok(PyStratBenchmarkComparison {
            inner: lab.get_strat_comparison(&fingerprint).map_err(lab_err)?,
        })
    }

    fn __repr__(&self) -> &'static str {
        "StratNS()"
    }
}

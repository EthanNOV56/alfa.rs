//! Native Rust `FactorNS` (`lab.factor`): combines Expr DSL evaluation,
//! custom matrix/Polars construction, cross-sectional postprocessing, and
//! declarative FactorWarehouse management.

mod corr;
mod eval;
mod orth_ic;
mod warehouse;

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use corr::{CorrMatrixArgs, corr_matrix_impl};
use eval::{
    EvalManyRawArgs, EvalRawArgs, FromMatrixArgs, FromPolarsArgs, PostprocessOpts,
    eval_many_raw_impl, eval_raw_impl, extract_expr_items, from_matrix_impl, from_polars_impl,
    postprocess_impl, postprocess_many_impl,
};
use orth_ic::{OrthIcBatchArgs, orth_ic_batch_impl};
use warehouse::{
    ListFactorsArgs, RevisePolicyArgs, TestBatchArgs, aliases_impl, export_catalog_impl, get_impl,
    history_impl, list_impl, profile_impl, reserve_impl, revise_policy_impl, test_batch_impl,
};

use super::factor_ops::{EvalFactorArgs, EvalFactorsArgs, eval_factor_inner, eval_factors_inner};
use crate::conversions::{OptArg, expand_tilde};
use crate::declarative_warehouse::{
    PyDeclarativeFactorBatchReport, PyDeclarativeFactorHistory, PyDeclarativeFactorPage,
    PyDeclarativeFactorRecord, PyFactorCandidate, PyFactorReservation, PyFactorWarehouseConfig,
};
use crate::factor::PyFactor;
use crate::lab::PyLab;

pub(crate) use corr::PyFactorCorrMatrix;
pub(crate) use orth_ic::PyBatchOrthIcReport;

/// `lab.factor` namespace: Expr DSL evaluation, custom matrices, cross-sectional
/// post-processing, and declarative FactorWarehouse verbs.
#[pyclass(name = "FactorNS")]
pub(crate) struct PyFactorNS {
    pub(crate) lab: Py<PyLab>,
}

#[pymethods]
impl PyFactorNS {
    #[pyo3(signature = (
        expression,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval(
        &self,
        py: Python<'_>,
        expression: String,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<PyFactor> {
        let lab_ref = self.lab.borrow(py);
        // AF-104: When explicit `universe=` is supplied and `mask` is omitted, do not implicitly
        // overlay `lab.default_mask`; explicit `mask=` or omitted `universe` still applies normally.
        let eff_mask = if universe.is_some() && matches!(mask, OptArg::Unset) {
            None
        } else {
            lab_ref.resolve_mask_str(py, &mask)?
        };
        eval_factor_inner(EvalFactorArgs {
            lab_ref: &lab_ref,
            expression,
            direction,
            universe,
            mask: eff_mask,
            market,
            max_bytes,
            max_threads,
            cache_dir: cache_dir.map(expand_tilde),
        })
    }

    #[pyo3(signature = (
        expression,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        max_bytes=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval_raw(
        &self,
        py: Python<'_>,
        expression: String,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        eval_raw_impl(
            py,
            EvalRawArgs {
                lab: &self.lab,
                expression,
                direction,
                universe,
                mask,
                market,
                max_bytes,
                max_threads,
            },
        )
    }

    #[pyo3(signature = (
        expressions,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        on_result=None,
        batch_size=None,
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
        strict=false,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval_many(
        &self,
        py: Python<'_>,
        expressions: &Bound<'_, PyAny>,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        on_result: Option<Py<PyAny>>,
        batch_size: Option<usize>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
        strict: bool,
    ) -> PyResult<Py<PyAny>> {
        let items = extract_expr_items(expressions)?;
        let (eff_mask, inner_arc) = {
            let lab_ref = self.lab.borrow(py);
            let m = if universe.is_some() && matches!(mask, OptArg::Unset) {
                None
            } else {
                lab_ref.resolve_mask_str(py, &mask)?
            };
            (m, Arc::clone(&lab_ref.inner))
        };
        eval_factors_inner(
            py,
            EvalFactorsArgs {
                inner_arc,
                items,
                direction,
                universe,
                mask: eff_mask,
                market,
                on_result,
                batch_size,
                max_bytes,
                max_threads,
                cache_dir: cache_dir.map(expand_tilde),
                strict,
            },
        )
    }

    #[pyo3(signature = (
        expressions,
        *,
        direction="long",
        universe=None,
        mask=OptArg::Unset,
        market="CN",
        max_bytes=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn eval_many_raw(
        &self,
        py: Python<'_>,
        expressions: &Bound<'_, PyAny>,
        direction: &str,
        universe: Option<String>,
        mask: OptArg<Option<Py<PyAny>>>,
        market: &str,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        eval_many_raw_impl(
            py,
            EvalManyRawArgs {
                lab: &self.lab,
                expressions,
                direction,
                universe,
                mask,
                market,
                max_bytes,
                max_threads,
            },
        )
    }

    #[pyo3(signature = (dates, codes, values, *, name="custom", direction="long", already_lagged=false, market="CN"))]
    #[allow(
        clippy::too_many_arguments,
        clippy::wrong_self_convention,
        reason = "PyO3 namespace method `from_*` takes `&self` (namespace handle) and public keyword args"
    )]
    fn from_matrix(
        &self,
        py: Python<'_>,
        dates: &Bound<'_, PyAny>,
        codes: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        name: &str,
        direction: &str,
        already_lagged: bool,
        market: &str,
    ) -> PyResult<PyFactor> {
        from_matrix_impl(
            py,
            FromMatrixArgs {
                lab: &self.lab,
                dates,
                codes,
                values,
                name,
                direction,
                already_lagged,
                market,
            },
        )
    }

    #[pyo3(signature = (
        df,
        *,
        value_col,
        date_col="trade_date",
        code_col="ts_code",
        name=None,
        direction="long",
        already_lagged=false,
        market="CN",
    ))]
    #[allow(
        clippy::too_many_arguments,
        clippy::wrong_self_convention,
        reason = "PyO3 namespace method `from_*` takes `&self` (namespace handle) and public keyword args"
    )]
    fn from_polars(
        &self,
        py: Python<'_>,
        df: &Bound<'_, PyAny>,
        value_col: &str,
        date_col: &str,
        code_col: &str,
        name: Option<&str>,
        direction: &str,
        already_lagged: bool,
        market: &str,
    ) -> PyResult<PyFactor> {
        from_polars_impl(
            py,
            FromPolarsArgs {
                lab: &self.lab,
                df,
                value_col,
                date_col,
                code_col,
                name,
                direction,
                already_lagged,
                market,
            },
        )
    }

    #[pyo3(signature = (
        factor,
        *,
        winsorize=OptArg::Unset,
        industry=Some("sw_l1"),
        size=Some("log_circ_mv"),
        neutralize=None,
        mask=OptArg::Unset,
        weights="ols",
        missing_industry="drop",
        standardize=Some("zscore"),
        cutoff=None,
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn postprocess(
        &self,
        py: Python<'_>,
        factor: &PyFactor,
        winsorize: OptArg<Option<Py<PyAny>>>,
        industry: Option<&str>,
        size: Option<&str>,
        neutralize: Option<&Bound<'_, PyAny>>,
        mask: OptArg<Option<Py<PyAny>>>,
        weights: &str,
        missing_industry: &str,
        standardize: Option<&str>,
        cutoff: Option<&Bound<'_, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<PyFactor> {
        postprocess_impl(
            py,
            &self.lab,
            factor,
            PostprocessOpts {
                winsorize,
                industry,
                size,
                neutralize,
                mask,
                weights,
                missing_industry,
                standardize,
                cutoff,
                max_bytes,
                max_threads,
                cache_dir,
            },
        )
    }

    #[pyo3(signature = (
        factors,
        *,
        winsorize=OptArg::Unset,
        industry=Some("sw_l1"),
        size=Some("log_circ_mv"),
        neutralize=None,
        mask=OptArg::Unset,
        weights="ols",
        missing_industry="drop",
        standardize=Some("zscore"),
        cutoff=None,
        max_bytes=None,
        max_threads=None,
        cache_dir=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn postprocess_many<'py>(
        &self,
        py: Python<'py>,
        factors: &Bound<'py, PyAny>,
        winsorize: OptArg<Option<Py<PyAny>>>,
        industry: Option<&str>,
        size: Option<&str>,
        neutralize: Option<&Bound<'py, PyAny>>,
        mask: OptArg<Option<Py<PyAny>>>,
        weights: &str,
        missing_industry: &str,
        standardize: Option<&str>,
        cutoff: Option<&Bound<'py, PyAny>>,
        max_bytes: Option<u64>,
        max_threads: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Bound<'py, PyDict>> {
        postprocess_many_impl(
            py,
            &self.lab,
            factors,
            PostprocessOpts {
                winsorize,
                industry,
                size,
                neutralize,
                mask,
                weights,
                missing_industry,
                standardize,
                cutoff,
                max_bytes,
                max_threads,
                cache_dir,
            },
        )
    }

    #[pyo3(signature = (
        factors,
        *,
        mask=OptArg::Unset,
        method="spearman",
        window=None,
        min_obs=10,
        min_days=1,
        cutoff=None,
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn corr_matrix(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        mask: OptArg<Option<Py<PyAny>>>,
        method: &str,
        window: Option<&Bound<'_, PyAny>>,
        min_obs: usize,
        min_days: usize,
        cutoff: Option<&Bound<'_, PyAny>>,
        max_threads: Option<usize>,
    ) -> PyResult<PyFactorCorrMatrix> {
        corr_matrix_impl(
            py,
            CorrMatrixArgs {
                lab: &self.lab,
                factors,
                mask,
                method,
                window,
                min_obs,
                min_days,
                cutoff,
                max_threads,
            },
        )
    }

    /// Evaluate orthogonalized cross-sectional Rank IC across multiple factors and forward
    /// horizons sharing a single per-date FWL basis orthogonalization pass.
    #[pyo3(signature = (
        factors,
        basis,
        *,
        mask=OptArg::Unset,
        horizons=None,
        window=None,
        cutoff=None,
        min_obs=10,
        min_days=5,
        hac_lags=None,
        include_intercept=true,
        orthogonalize_returns=false,
        price_field="close",
        max_threads=None,
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors BatchOrthIcRequest parameters"
    )]
    fn orth_ic_batch(
        &self,
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        basis: &Bound<'_, PyAny>,
        mask: OptArg<Option<Py<PyAny>>>,
        horizons: Option<Vec<usize>>,
        window: Option<&Bound<'_, PyAny>>,
        cutoff: Option<&Bound<'_, PyAny>>,
        min_obs: usize,
        min_days: usize,
        hac_lags: Option<usize>,
        include_intercept: bool,
        orthogonalize_returns: bool,
        price_field: &str,
        max_threads: Option<usize>,
    ) -> PyResult<PyBatchOrthIcReport> {
        orth_ic_batch_impl(
            py,
            OrthIcBatchArgs {
                lab: &self.lab,
                factors,
                basis,
                mask,
                horizons: horizons.unwrap_or_else(|| vec![1, 5, 20]),
                window,
                cutoff,
                min_obs,
                min_days,
                hac_lags,
                include_intercept,
                orthogonalize_returns,
                price_field: price_field.to_string(),
                max_threads,
            },
        )
    }

    /// Return the active declarative :class:`FactorWarehouseConfig` bound via
    /// ``lab.configure_factor_warehouse(...)``.
    fn profile(&self, py: Python<'_>) -> PyResult<PyFactorWarehouseConfig> {
        profile_impl(py, &self.lab)
    }

    /// Reserve a factor candidate with canonical AST synonym deduplication.
    ///
    /// Accepts :class:`FactorCandidate` or a candidate mapping when a declarative warehouse is bound.
    fn reserve(
        &self,
        py: Python<'_>,
        candidate: &Bound<'_, PyAny>,
    ) -> PyResult<PyFactorReservation> {
        reserve_impl(py, &self.lab, candidate)
    }

    /// Evaluate and admit a batch of factor candidates under Train-only PIT & FDR governance.
    ///
    /// Enforces tiered ``role='alpha'`` vs ``role='context'`` admission gates, shares ``M_cum``
    /// with ``TrialLedger``, persists falsified graveyard records, and returns
    /// :class:`DeclarativeFactorBatchReport` (with ``.to_polars()`` / ``.summary_table()``).
    #[pyo3(signature = (
        candidates,
        *,
        fdr_alpha=None,
        reason=None,
        window=None,
        train_end=None,
        groups=None,
        ic_horizon=None,
        execution=None,
        mask=None,
        actor=None,
        family=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn test_batch(
        &self,
        py: Python<'_>,
        candidates: &Bound<'_, PyAny>,
        fdr_alpha: Option<f64>,
        reason: Option<String>,
        window: Option<&Bound<'_, PyAny>>,
        train_end: Option<&Bound<'_, PyAny>>,
        groups: Option<usize>,
        ic_horizon: Option<usize>,
        execution: Option<String>,
        mask: Option<String>,
        actor: Option<String>,
        family: Option<String>,
    ) -> PyResult<PyDeclarativeFactorBatchReport> {
        test_batch_impl(
            py,
            &self.lab,
            TestBatchArgs {
                candidates,
                fdr_alpha,
                reason,
                window,
                train_end,
                groups,
                ic_horizon,
                execution,
                mask,
                actor,
                family,
            },
        )
    }

    /// Revise the multiple-testing / admission policy for a hypothesis family without re-running market data.
    #[pyo3(signature = (
        family_id,
        *,
        fdr_method,
        fdr_alpha,
        minimum_effect,
        desired_power,
        actor,
        reason,
        max_task_allocation_bytes=None,
        min_monotonicity=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn revise_policy(
        &self,
        py: Python<'_>,
        family_id: String,
        fdr_method: &str,
        fdr_alpha: f64,
        minimum_effect: f64,
        desired_power: f64,
        actor: String,
        reason: String,
        max_task_allocation_bytes: Option<u64>,
        min_monotonicity: Option<f64>,
    ) -> PyResult<PyDeclarativeFactorBatchReport> {
        let _ = max_task_allocation_bytes;
        revise_policy_impl(
            py,
            &self.lab,
            RevisePolicyArgs {
                family_id,
                fdr_method,
                fdr_alpha,
                minimum_effect,
                desired_power,
                actor,
                reason,
                min_monotonicity,
            },
        )
    }

    /// Fetch the current warehouse record for ``release_id``.
    fn get(&self, py: Python<'_>, release_id: String) -> PyResult<PyDeclarativeFactorRecord> {
        get_impl(py, &self.lab, &release_id)
    }

    /// Fetch paginated decision history for ``release_id``.
    #[pyo3(signature = (release_id, after_event_id=None, limit=100))]
    fn history(
        &self,
        py: Python<'_>,
        release_id: String,
        after_event_id: Option<String>,
        limit: usize,
    ) -> PyResult<PyDeclarativeFactorHistory> {
        history_impl(py, &self.lab, &release_id, after_event_id.as_deref(), limit)
    }

    /// Fetch synonym aliases registered under ``release_id``.
    #[pyo3(signature = (release_id, after_candidate_id=None, limit=100))]
    fn aliases(
        &self,
        py: Python<'_>,
        release_id: String,
        after_candidate_id: Option<String>,
        limit: usize,
    ) -> PyResult<Vec<PyFactorCandidate>> {
        aliases_impl(
            py,
            &self.lab,
            &release_id,
            after_candidate_id.as_deref(),
            limit,
        )
    }

    /// List factors in the warehouse filtered by lifecycle, freshness, family, tags, tiered ``role``,
    /// ``pillar``, and free-text ``search``.
    ///
    /// When ``freshness`` is ``None`` (default), resolves to ``"valid"`` when ``status == "registered"``
    /// and ``"any"`` for terminal/aggregate statuses (``"rejected"``, ``"invalidated"``, ``"retired"``,
    /// ``"any"``, or ``None``).
    #[pyo3(signature = (
        status=Some("registered"),
        freshness=None,
        family_id=None,
        tags=None,
        after_release_id=None,
        limit=100,
        *,
        role=None,
        pillar=None,
        search=None
    ))]
    #[allow(
        clippy::too_many_arguments,
        reason = "PyO3 keyword method mirrors public Python FactorNS API signature"
    )]
    fn list(
        &self,
        py: Python<'_>,
        status: Option<&str>,
        freshness: Option<&str>,
        family_id: Option<String>,
        tags: Option<Vec<String>>,
        after_release_id: Option<String>,
        limit: usize,
        role: Option<&str>,
        pillar: Option<String>,
        search: Option<String>,
    ) -> PyResult<PyDeclarativeFactorPage> {
        list_impl(
            py,
            &self.lab,
            ListFactorsArgs {
                status,
                freshness,
                family_id,
                tags,
                after_release_id,
                limit,
                role,
                pillar,
                search,
            },
        )
    }

    /// Export a read-only Train-only static Markdown or HTML catalog of admitted factors
    /// and falsified graveyards (`AF-107`). Never exposes Val/Test returns.
    #[pyo3(signature = (*, format="markdown", role=None, include_graveyard=true, path=None))]
    fn export_catalog(
        &self,
        py: Python<'_>,
        format: &str,
        role: Option<&str>,
        include_graveyard: bool,
        path: Option<PathBuf>,
    ) -> PyResult<String> {
        export_catalog_impl(py, &self.lab, format, role, include_graveyard, path)
    }

    fn __repr__(_slf: &Bound<'_, Self>) -> &'static str {
        "FactorNS()"
    }
}

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use alfars_core::time::{Duration, TradingDate};
use alfars_lab::{DiagReport, RetryPolicy};

use super::factor::{
    PyBacktestReport, PyFactorBacktestConfig, PyFactorRunConfig, PyFactorScreenConfig,
    PyLayerReport, PyLegReport, PyLongShortReport,
};
use super::tasks::{PyRetryPolicy, PyTaskSpec};

use super::conversions::*;

#[pyclass(name = "DiagConfig", from_py_object)]
#[derive(Clone)]
pub struct PyDiagConfig {
    pub(super) factor_run: PyFactorRunConfig,
    pub(super) has_prefilter: bool,
    pub(super) inference_lag: usize,
}

/// cr-068 (lib-surface §4): the retired flat-array form's rejection text,
/// shared by every residual entry shape (keywords / extra positionals /
/// wrong-typed factor).
const DIAG_FLAT_FORM_RETIRED: &str = "result-first DiagConfig is retired (CR-072a): use DiagConfig(factor_run, backtest, prefilter=None, inference_lag=...)";

#[pymethods]
impl PyDiagConfig {
    #[new]
    #[pyo3(signature = (factor_run, backtest, prefilter=None, inference_lag=1))]
    fn new(
        factor_run: PyFactorRunConfig,
        backtest: PyFactorBacktestConfig,
        prefilter: Option<PyFactorScreenConfig>,
        inference_lag: usize,
    ) -> PyResult<Self> {
        let operator_registry = alfars_expr::OperatorRegistry::platform();
        let expression =
            alfars_expr::parse_checked_program(&factor_run.expression, &operator_registry)
                .map_err(|error| {
                    PyValueError::new_err(format!("factor expression invalid: {error:?}"))
                })?;
        let direction = match factor_run.direction.as_str() {
            "long" => alfars_contracts::domain_ids::expr::FactorDirection::Long,
            "reverse" => alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
            _ => return Err(PyValueError::new_err(DIAG_FLAT_FORM_RETIRED)),
        };
        if backtest.spec.expected_factor_id != factor_run.factor_id
            || backtest.spec.expected_base_factor_key != expression.key().0
            || backtest.spec.expected_market != factor_run.market
            || backtest.spec.expected_direction != direction
        {
            return Err(PyValueError::new_err(
                "DiagConfig factor_run and backtest identities do not match",
            ));
        }
        if let Some(prefilter) = &prefilter
            && prefilter.factor.id().to_string() != factor_run.factor_id
        {
            return Err(PyValueError::new_err(
                "DiagConfig prefilter belongs to a different factor",
            ));
        }
        Ok(Self {
            factor_run,
            has_prefilter: prefilter.is_some(),
            inference_lag,
        })
    }

    fn to_spec(&self) -> PyResult<PyTaskSpec> {
        // cr-068: the DiagRun envelope is [<factor_id>]; the factor (and
        // optional screen) artifacts resolve through the task-graph
        // dependency chain — depends_on names the fixed node ids that
        // FactorRunConfig/FactorScreenConfig to_spec emit, so the three
        // specs compose in one TaskGraph and run_diag collects the
        // predecessor artifacts (dep_artifacts plumbing).
        let mut depends_on = vec!["factor-run-1".to_string(), "factor-backtest-1".to_string()];
        if self.has_prefilter {
            depends_on.push("factor-screen-1".to_string());
        }
        PyTaskSpec::new(
            "diag-1".to_string(),
            "DiagRun".to_string(),
            vec![
                self.factor_run.factor_id.clone(),
                self.inference_lag.to_string(),
            ],
            vec!["factor-test-report".to_string()],
            PyRetryPolicy {
                inner: RetryPolicy {
                    error_class: alfars_lab::ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
            },
            depends_on,
        )
    }

    #[getter]
    fn inference_lag(&self) -> usize {
        self.inference_lag
    }
}

#[pyclass(name = "FactorTestReport", from_py_object)]
#[derive(Clone)]
pub struct PyFactorTestReport {
    pub(super) inner: DiagReport,
}

#[pymethods]
impl PyFactorTestReport {
    #[getter]
    fn factor_id(&self) -> String {
        self.inner
            .strict
            .as_ref()
            .map(|report| report.factor_id.as_u64().to_string())
            .unwrap_or_else(|| self.inner.factor_id.clone())
    }

    #[getter]
    fn ic(&self) -> Option<f64> {
        self.inner
            .strict
            .as_ref()
            .and_then(|report| {
                let alfars_diag::EvidenceState::Evaluated { value } = &report.rank_ic else {
                    return None;
                };
                let alfars_diag::MetricState::Evaluated { value } = value.mean else {
                    return None;
                };
                Some(value)
            })
            .or(self.inner.ic)
    }

    #[getter]
    fn icir(&self) -> Option<f64> {
        self.inner
            .strict
            .as_ref()
            .and_then(|report| {
                let alfars_diag::EvidenceState::Evaluated { value } = &report.rank_ic else {
                    return None;
                };
                let alfars_diag::MetricState::Evaluated { value } = value.icir else {
                    return None;
                };
                Some(value)
            })
            .or(self.inner.icir)
    }

    /// cr-068 (I-19): per-day cross-sectional Rank IC series as
    /// (YYYY-MM-DD, ic) pairs (that-day members only, average-tie ranks,
    /// pairwise complete).
    #[getter]
    fn ic_series(&self) -> Vec<(String, f64)> {
        if let Some(report) = &self.inner.strict
            && let alfars_diag::EvidenceState::Evaluated { value } = &report.rank_ic
        {
            return value
                .series
                .iter()
                .filter_map(|row| match row.state {
                    alfars_diag::DatedRankIcState::Measured { value } => {
                        Some((fmt_trading_day(&row.date), value))
                    }
                    alfars_diag::DatedRankIcState::Unmeasured { .. } => None,
                })
                .collect();
        }
        self.inner
            .ic_series
            .iter()
            .map(|(d, v)| (fmt_trading_day(&TradingDate::from_days(*d)), *v))
            .collect()
    }

    /// CR-072b: measured-only chronological cumulative RankIC.  This is a
    /// read-only projection of the fingerprinted Rust carrier; Python does
    /// not repeat the one-session alignment or cumulative fold.
    #[getter]
    fn cumulative_rank_ic_series(&self) -> Vec<(String, f64)> {
        self.inner
            .strict
            .as_ref()
            .and_then(|report| {
                let alfars_diag::EvidenceState::Evaluated { value } = &report.rank_ic else {
                    return None;
                };
                Some(
                    value
                        .cumulative_series
                        .iter()
                        .map(|row| (fmt_trading_day(&row.date), row.value))
                        .collect(),
                )
            })
            .unwrap_or_default()
    }

    /// cr-068: share of IC > 0 days (None when the series has < 2 days).
    #[getter]
    fn ic_positive_ratio(&self) -> Option<f64> {
        self.inner
            .strict
            .as_ref()
            .and_then(|report| {
                let alfars_diag::EvidenceState::Evaluated { value } = &report.rank_ic else {
                    return None;
                };
                let alfars_diag::MetricState::Evaluated { value } = value.positive_ratio else {
                    return None;
                };
                Some(value)
            })
            .or(self.inner.ic_positive_ratio)
    }

    #[getter]
    fn decay(&self) -> Option<String> {
        self.inner.decay.clone()
    }

    #[getter]
    fn sample_size(&self) -> usize {
        self.inner
            .strict
            .as_ref()
            .and_then(|report| {
                let alfars_diag::EvidenceState::Evaluated { value } = &report.rank_ic else {
                    return None;
                };
                Some(value.observation_count)
            })
            .unwrap_or(self.inner.sample_size)
    }

    /// cr-068: the T1 screen consumption section as a NON-ROSTER nested
    /// projection (None = the screen=None form, IC family only).
    #[getter]
    fn screen(&self) -> Option<PyScreenSectionView> {
        self.inner
            .screen
            .clone()
            .map(|inner| PyScreenSectionView { inner })
    }

    #[getter]
    fn format_version(&self) -> Option<u16> {
        self.inner.strict.as_ref().map(|value| value.format_version)
    }

    #[getter]
    fn semantics(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.semantics.clone())
    }

    #[getter]
    fn completion(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|report| match report.completion {
                alfars_diag::FactorEvidenceCompletion::Complete => "Complete".into(),
                alfars_diag::FactorEvidenceCompletion::Incomplete { .. } => "Incomplete".into(),
            })
    }

    #[getter]
    fn incomplete_reasons(&self) -> Vec<String> {
        match self.inner.strict.as_ref().map(|report| &report.completion) {
            Some(alfars_diag::FactorEvidenceCompletion::Incomplete { reasons }) => {
                reasons.iter().map(|reason| format!("{reason:?}")).collect()
            }
            _ => Vec::new(),
        }
    }

    #[getter]
    fn factor_key(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.factor_key.clone())
    }

    #[getter]
    fn factor_instance(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.factor_instance.clone())
    }

    #[getter]
    fn expression(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.expression.clone())
    }

    #[getter]
    fn direction(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| format!("{:?}", value.direction))
    }

    #[getter]
    fn market(&self) -> Option<String> {
        self.inner.strict.as_ref().map(|value| value.market.clone())
    }

    #[getter]
    fn universe(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.universe.clone())
    }

    #[getter]
    fn window(&self) -> Option<(String, String)> {
        self.inner.strict.as_ref().map(|value| {
            (
                fmt_trading_day(&value.window.0),
                fmt_trading_day(&value.window.1),
            )
        })
    }

    #[getter]
    fn cutoff_fingerprint(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.cutoff_fingerprint.clone())
    }

    #[getter]
    fn generation(&self) -> Option<u64> {
        self.inner.strict.as_ref().map(|value| value.generation)
    }

    #[getter]
    fn code_git_hash(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.code_git_hash.clone())
    }

    #[getter]
    fn backtest_fingerprint(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.backtest_fingerprint.clone())
    }

    #[getter]
    fn long_short_weight_fingerprint(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.long_short_weight_fingerprint.clone())
    }

    #[getter]
    fn label_caliber(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| format!("{:?}", value.label_caliber))
    }

    #[getter]
    fn deterministic_fingerprint(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .map(|value| value.deterministic_fingerprint.clone())
    }

    #[getter]
    fn factor_input_version(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.factor_input_version))
            .transpose()
    }

    #[getter]
    fn label_input_version(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.label_input_version))
            .transpose()
    }

    #[getter]
    fn coverage(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.coverage))
            .transpose()
    }

    #[getter]
    fn rank_ic(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.rank_ic))
            .transpose()
    }

    #[getter]
    fn inference(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.inference))
            .transpose()
    }

    #[getter]
    fn ic_time_trend(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.ic_time_trend))
            .transpose()
    }

    #[getter]
    fn layers(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.layers))
            .transpose()
    }

    #[getter]
    fn chronology(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.chronology))
            .transpose()
    }

    #[getter]
    fn sensitivity(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.sensitivity))
            .transpose()
    }

    #[getter]
    fn economic_summary(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.economics))
            .transpose()
    }

    #[getter]
    fn prefilter_fingerprint(&self) -> Option<String> {
        self.inner
            .strict
            .as_ref()
            .and_then(|value| value.prefilter_fingerprint.clone())
    }

    #[getter]
    fn cross_run_oos_reuse(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.cross_run_oos_reuse))
            .transpose()
    }

    #[getter]
    fn multiple_testing(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.multiple_testing))
            .transpose()
    }

    #[getter]
    fn admission(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.admission))
            .transpose()
    }

    #[getter]
    fn checks(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .strict
            .as_ref()
            .map(|value| serde_to_py(py, &value.checks))
            .transpose()
    }
}

// ---------------------------------------------------------------------------
// cr-068 (MINOR-3 resolution): the FactorTestReport screen-section view
// family is NON-ROSTER — nested getter projections reachable only through
// FactorTestReport.screen, never registered via m.add_class / __all__ /
// the pyi class roster (the lib-surface §1.1 class set is unchanged).
// ---------------------------------------------------------------------------

pub(super) fn py_nav_series(series: &[(TradingDate, f64)]) -> Vec<(String, f64)> {
    series
        .iter()
        .map(|(d, v)| (fmt_trading_day(d), *v))
        .collect()
}

pub(super) fn py_layer_summary(layer: &alfars_diag::LayerSummary) -> PyLayerReport {
    PyLayerReport {
        bin: layer.bin,
        nav: py_nav_series(&layer.nav),
        returns: layer.returns.clone(),
        report: PyBacktestReport {
            inner: layer.report.clone(),
        },
    }
}

pub(super) fn py_leg_series(leg: &alfars_diag::LegSeries) -> PyLegReport {
    PyLegReport {
        nav: py_nav_series(&leg.nav),
        returns: leg.returns.clone(),
        report: PyBacktestReport {
            inner: leg.report.clone(),
        },
    }
}

pub(super) fn py_long_short_section(section: &alfars_diag::LongShortSection) -> PyLongShortReport {
    PyLongShortReport {
        nav: py_nav_series(&section.nav),
        returns: section.returns.clone(),
        report: PyBacktestReport {
            inner: section.report.clone(),
        },
        spread: section.spread,
        long_leg: py_leg_series(&section.long_leg),
        short_leg: py_leg_series(&section.short_leg),
        direction: section.direction.clone(),
    }
}

pub(super) fn py_leg_projection(projection: &alfars_diag::LegProjection) -> PyLegProjectionView {
    PyLegProjectionView {
        nav: py_nav_series(&projection.nav),
        returns: projection.returns.clone(),
        report: PyBacktestReport {
            inner: projection.report.clone(),
        },
        caliber: format!("{:?}", projection.caliber),
    }
}

/// cr-068: standalone leg projection view (nav/returns/report + the caliber
/// marker — the projection is NOT a real short portfolio).
#[pyclass(name = "LegProjectionView", skip_from_py_object)]
#[derive(Clone)]
pub struct PyLegProjectionView {
    pub(super) nav: Vec<(String, f64)>,
    pub(super) returns: Vec<f64>,
    pub(super) report: PyBacktestReport,
    pub(super) caliber: String,
}

#[pymethods]
impl PyLegProjectionView {
    #[getter]
    fn nav(&self) -> Vec<(String, f64)> {
        self.nav.clone()
    }
    #[getter]
    fn returns(&self) -> Vec<f64> {
        self.returns.clone()
    }
    #[getter]
    fn report(&self) -> PyBacktestReport {
        self.report.clone()
    }
    /// cr-068: projection caliber marker (closed enum; "CompoundProjection").
    #[getter]
    fn caliber(&self) -> String {
        self.caliber.clone()
    }
}

/// cr-068 (I-22): one layer's (or the long-short's) daily excess vs the
/// equal-weight universe benchmark plus its information ratio.
#[pyclass(name = "LayerExcessView", skip_from_py_object)]
#[derive(Clone)]
pub struct PyLayerExcessView {
    pub(super) subject: String,
    pub(super) series: Vec<(String, f64)>,
    pub(super) information_ratio: Option<f64>,
}

#[pymethods]
impl PyLayerExcessView {
    #[getter]
    fn subject(&self) -> String {
        self.subject.clone()
    }
    #[getter]
    fn series(&self) -> Vec<(String, f64)> {
        self.series.clone()
    }
    #[getter]
    fn information_ratio(&self) -> Option<f64> {
        self.information_ratio
    }
}

/// cr-068: the FactorTestReport screen section — layers/long_short pass
/// through the T1 product bitwise (I-20); long_only/short_only are Compound
/// projections with a caliber marker (I-21); benchmark/excess/monotonicity
/// are diag's own measurement (I-22); freeze_events is the suspension
/// freeze trail.
#[pyclass(name = "ScreenSectionView", skip_from_py_object)]
#[derive(Clone)]
pub struct PyScreenSectionView {
    pub(super) inner: alfars_diag::ScreenSection,
}

#[pymethods]
impl PyScreenSectionView {
    #[getter]
    fn layers(&self) -> Vec<PyLayerReport> {
        self.inner.layers.iter().map(py_layer_summary).collect()
    }
    #[getter]
    fn long_short(&self) -> PyLongShortReport {
        py_long_short_section(&self.inner.long_short)
    }
    #[getter]
    fn long_only(&self) -> PyLegProjectionView {
        py_leg_projection(&self.inner.long_only)
    }
    #[getter]
    fn short_only(&self) -> PyLegProjectionView {
        py_leg_projection(&self.inner.short_only)
    }
    /// Equal-weight universe benchmark daily returns (I-22: same return
    /// panel, same mask as the IC family).
    #[getter]
    fn benchmark(&self) -> Vec<(String, f64)> {
        py_nav_series(&self.inner.benchmark)
    }
    #[getter]
    fn excess(&self) -> Vec<PyLayerExcessView> {
        self.inner
            .excess
            .iter()
            .map(|excess| PyLayerExcessView {
                subject: excess.subject.clone(),
                series: py_nav_series(&excess.series),
                information_ratio: excess.information_ratio,
            })
            .collect()
    }
    #[getter]
    fn monotonicity(&self) -> f64 {
        self.inner.monotonicity
    }
    /// Suspension-freeze trail as (matrix, instrument_id, start, end, days)
    /// tuples; end = None marks an unclosed freeze.
    #[getter]
    fn freeze_events(&self) -> Vec<(String, u64, String, Option<String>, usize)> {
        self.inner
            .freeze_events
            .iter()
            .map(|event| {
                (
                    event.matrix.clone(),
                    event.instrument.as_u64(),
                    fmt_trading_day(&event.start),
                    event.end.as_ref().map(fmt_trading_day),
                    event.days,
                )
            })
            .collect()
    }
}

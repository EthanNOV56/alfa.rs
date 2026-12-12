//! `DeclarativeFactorRecord`, Train-only diagnostic payload converters, and
//! Arrow `RecordBatch` projection for declarative warehouse records.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, BooleanArray, Float64Array, StringArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use alfars_warehouse::declarative::{
    DeclarativeDisposition, DeclarativeFactorRecord, DeclarativeFamilyPolicy,
    DeclarativeOosVerdict, DeclarativePowerStatus, DistributionSummaryPayload, IcDecayHorizonStats,
    NearestPeerEntry, QuantileProfilePayload, YearlyIcStats,
};

fn ic_decay_to_py(
    py: Python<'_>,
    decay: &BTreeMap<usize, IcDecayHorizonStats>,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (&horizon, stats) in decay {
        let row = PyDict::new(py);
        row.set_item("mean_ic", stats.mean_ic)?;
        row.set_item("ann_icir", stats.ann_icir)?;
        row.set_item("hac_t", stats.hac_t)?;
        row.set_item("p_value", stats.p_value)?;
        row.set_item("win_rate", stats.win_rate)?;
        row.set_item("days", stats.days)?;
        out.set_item(horizon, row)?;
    }
    Ok(out.into_any().unbind())
}

fn yearly_ic_to_py(
    py: Python<'_>,
    yearly: &BTreeMap<String, YearlyIcStats>,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    for (year, stats) in yearly {
        let row = PyDict::new(py);
        row.set_item("days", stats.days)?;
        row.set_item("mean_ic", stats.mean_ic)?;
        row.set_item("ann_icir", stats.ann_icir)?;
        row.set_item("win_rate", stats.win_rate)?;
        out.set_item(year, row)?;
    }
    Ok(out.into_any().unbind())
}

fn quantile_profile_to_py(py: Python<'_>, profile: &QuantileProfilePayload) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    out.set_item("groups", profile.groups)?;
    let buckets = PyList::empty(py);
    for b in &profile.buckets {
        let row = PyDict::new(py);
        row.set_item("bucket", b.bucket)?;
        row.set_item("ann_return", b.ann_return)?;
        row.set_item("sharpe", b.sharpe)?;
        row.set_item("max_drawdown", b.max_drawdown)?;
        row.set_item("avg_daily_turnover", b.avg_daily_turnover)?;
        buckets.append(row)?;
    }
    out.set_item("buckets", buckets)?;
    out.set_item("dates", &profile.dates)?;
    let nav_rows = PyList::empty(py);
    for curve in &profile.cum_bucket_nav {
        nav_rows.append(PyList::new(py, curve)?)?;
    }
    out.set_item("cum_bucket_nav", nav_rows)?;
    out.set_item("cum_rank_ic", PyList::new(py, &profile.cum_rank_ic)?)?;
    Ok(out.into_any().unbind())
}

fn nearest_peers_to_py(py: Python<'_>, peers: &[NearestPeerEntry]) -> PyResult<Py<PyAny>> {
    let out = PyList::empty(py);
    for p in peers {
        let row = PyDict::new(py);
        row.set_item("release_id", &p.release_id)?;
        row.set_item("display_name", &p.display_name)?;
        row.set_item("pillar", p.pillar.as_deref())?;
        row.set_item("role", p.role.as_str())?;
        row.set_item("spearman_corr", p.spearman_corr)?;
        out.append(row)?;
    }
    Ok(out.into_any().unbind())
}

fn distribution_summary_to_py(
    py: Python<'_>,
    summary: &DistributionSummaryPayload,
) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);
    out.set_item("p05", summary.p05)?;
    out.set_item("p25", summary.p25)?;
    out.set_item("p50", summary.p50)?;
    out.set_item("p75", summary.p75)?;
    out.set_item("p95", summary.p95)?;
    out.set_item("skew", summary.skew)?;
    out.set_item("kurtosis", summary.kurtosis)?;
    let yearly_cov = PyDict::new(py);
    for (year, cov) in &summary.yearly_coverage {
        yearly_cov.set_item(year, *cov)?;
    }
    out.set_item("yearly_coverage", yearly_cov)?;
    Ok(out.into_any().unbind())
}

pub(super) fn family_policy_to_py<'py>(
    py: Python<'py>,
    policy: &DeclarativeFamilyPolicy,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("family_id", &policy.family_id)?;
    d.set_item("family_alias", &policy.family_alias)?;
    d.set_item("policy_id", &policy.policy_id)?;
    d.set_item("fdr_method", &policy.fdr_method)?;
    d.set_item("fdr_alpha", policy.fdr_alpha)?;
    d.set_item("minimum_effect", policy.minimum_effect)?;
    d.set_item("desired_power", policy.desired_power)?;
    d.set_item("min_monotonicity", policy.min_monotonicity)?;
    d.set_item("min_coverage", policy.min_coverage)?;
    d.set_item("min_finite_ratio", policy.min_finite_ratio)?;
    d.set_item("require_truncation_audit", policy.require_truncation_audit)?;
    d.set_item("actor", &policy.actor)?;
    d.set_item("reason", &policy.reason)?;
    d.set_item("updated_at_micros", policy.updated_at_micros)?;
    Ok(d)
}

/// Declarative factor warehouse record with tiered `role` ("alpha" | "context")
/// and full Train-only diagnostic metadata (`AF-107`, `AF-112`).
#[pyclass(name = "DeclarativeFactorRecord", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyDeclarativeFactorRecord {
    pub(crate) inner: DeclarativeFactorRecord,
}

#[pymethods]
impl PyDeclarativeFactorRecord {
    #[getter]
    fn release_id(&self) -> &str {
        &self.inner.release_id
    }
    #[getter]
    fn definition_id(&self) -> &str {
        &self.inner.definition_id
    }
    #[getter]
    fn display_name(&self) -> &str {
        &self.inner.display_name
    }
    #[getter]
    fn expression(&self) -> &str {
        &self.inner.expression
    }
    #[getter]
    fn canonical_ast_hash(&self) -> &str {
        &self.inner.canonical_ast_hash
    }
    #[getter]
    fn universe(&self) -> &str {
        &self.inner.universe
    }
    #[getter]
    fn direction(&self) -> &str {
        &self.inner.direction
    }
    #[getter]
    fn role(&self) -> &'static str {
        self.inner.role.as_str()
    }
    #[getter]
    fn asset_class(&self) -> &str {
        &self.inner.asset_class
    }
    #[getter]
    fn alias_count(&self) -> usize {
        self.inner.alias_count
    }
    #[getter]
    fn tags(&self) -> Vec<String> {
        self.inner.tags.clone()
    }
    #[getter]
    fn factor_id(&self) -> u64 {
        self.inner.factor_id
    }
    #[getter]
    fn family_id(&self) -> &str {
        &self.inner.family_id
    }
    #[getter]
    fn policy_id(&self) -> &str {
        &self.inner.policy_id
    }
    #[getter]
    fn cohort_id(&self) -> Option<&str> {
        self.inner.cohort_id.as_deref()
    }
    #[getter]
    fn attempt_id(&self) -> Option<&str> {
        self.inner.attempt_id.as_deref()
    }
    #[getter]
    fn warehouse_batch_id(&self) -> &str {
        &self.inner.warehouse_batch_id
    }
    #[getter]
    fn decision_event_id(&self) -> &str {
        &self.inner.decision_event_id
    }
    #[getter]
    fn decision(&self) -> &str {
        &self.inner.decision
    }
    #[getter]
    fn admission_rejections(&self) -> Vec<String> {
        self.inner.admission_rejections.clone()
    }
    #[getter]
    fn lifecycle(&self) -> &'static str {
        self.inner.lifecycle.as_str()
    }
    #[getter]
    fn freshness(&self) -> &'static str {
        self.inner.freshness.as_str()
    }
    #[getter]
    fn disposition(&self) -> Option<&'static str> {
        self.inner.disposition.map(DeclarativeDisposition::as_str)
    }
    #[getter]
    fn eval_window(&self) -> Option<(String, String)> {
        self.inner.eval_window.clone()
    }
    #[getter]
    fn mean_ic(&self) -> Option<f64> {
        self.inner.mean_ic
    }
    #[getter]
    fn hac_t(&self) -> Option<f64> {
        self.inner.hac_t
    }
    #[getter]
    fn raw_p_value(&self) -> Option<f64> {
        self.inner.raw_p_value
    }
    #[getter]
    fn effective_p_value(&self) -> f64 {
        self.inner.effective_p_value
    }
    #[getter]
    fn adjusted_q_value(&self) -> Option<f64> {
        self.inner.adjusted_q_value
    }
    #[getter]
    fn observed_effect(&self) -> Option<f64> {
        self.inner.observed_effect
    }
    #[getter]
    fn minimum_effect(&self) -> f64 {
        self.inner.minimum_effect
    }
    #[getter]
    fn meets_minimum_effect(&self) -> bool {
        self.inner.meets_minimum_effect
    }
    #[getter]
    fn monotonicity(&self) -> Option<f64> {
        self.inner.monotonicity
    }
    #[getter]
    fn coverage(&self) -> Option<f64> {
        self.inner.coverage
    }
    #[getter]
    fn finite_ratio(&self) -> Option<f64> {
        self.inner.finite_ratio
    }
    #[getter]
    fn truncation_max_diff(&self) -> Option<f64> {
        self.inner.truncation_max_diff
    }
    #[getter]
    fn paper_return_ann(&self) -> Option<f64> {
        self.inner.paper_return_ann
    }
    #[getter]
    fn live_return_ann(&self) -> Option<f64> {
        self.inner.live_return_ann
    }
    #[getter]
    fn paper_vs_live_gap(&self) -> Option<f64> {
        self.inner.paper_vs_live_gap
    }
    #[getter]
    fn max_peer_corr(&self) -> Option<f64> {
        self.inner.max_peer_corr
    }
    #[getter]
    fn power_status(&self) -> Option<&'static str> {
        self.inner.power_status.map(DeclarativePowerStatus::as_str)
    }
    #[getter]
    fn out_of_sample_verdict(&self) -> Option<&'static str> {
        self.inner
            .out_of_sample_verdict
            .map(DeclarativeOosVerdict::as_str)
    }
    #[getter]
    fn m_cum(&self) -> usize {
        self.inner.m_cum
    }
    #[getter]
    fn actor(&self) -> &str {
        &self.inner.actor
    }
    #[getter]
    fn reason(&self) -> &str {
        &self.inner.reason
    }
    #[getter]
    fn event_sequence(&self) -> u64 {
        self.inner.event_sequence
    }
    #[getter]
    fn at_micros(&self) -> u64 {
        self.inner.at_micros
    }
    #[getter]
    fn is_current(&self) -> bool {
        self.inner.is_current
    }
    /// Optional economic research pillar / category tag (`AF-112`).
    #[getter]
    fn pillar(&self) -> Option<&str> {
        self.inner.pillar.as_deref()
    }
    /// Optional economic hypothesis description (`AF-112`).
    #[getter]
    fn hypothesis(&self) -> Option<&str> {
        self.inner.hypothesis.as_deref()
    }
    /// Multi-horizon Train-only Rank IC decay statistics (`AF-112`, `None` for `context`).
    #[getter]
    fn ic_decay(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .ic_decay
            .as_ref()
            .map(|decay| ic_decay_to_py(py, decay))
            .transpose()
    }
    /// Average 1-day cross-sectional Spearman rank autocorrelation inside `eval_window` (`AF-112`).
    #[getter]
    fn rank_autocorr(&self) -> Option<f64> {
        self.inner.rank_autocorr
    }
    /// Calendar-year Train-only primary-horizon Rank IC breakdown (`AF-112`, `None` for `context`).
    #[getter]
    fn yearly_ic(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .yearly_ic
            .as_ref()
            .map(|yearly| yearly_ic_to_py(py, yearly))
            .transpose()
    }
    /// Persisted Train-only quantile profile & cumulative curves strictly `<= eval_window[1]` (`AF-112`).
    #[getter]
    fn quantile_profile(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .quantile_profile
            .as_ref()
            .map(|profile| quantile_profile_to_py(py, profile))
            .transpose()
    }
    /// Top nearest admitted peer factors sorted by descending `|spearman_corr|` (`AF-112`).
    #[getter]
    fn nearest_peers(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        nearest_peers_to_py(py, &self.inner.nearest_peers)
    }
    /// Train-only distribution & calendar-year coverage summary (`AF-112`, populated for `context`).
    #[getter]
    fn distribution_summary(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .distribution_summary
            .as_ref()
            .map(|summary| distribution_summary_to_py(py, summary))
            .transpose()
    }

    /// Return all fields as a plain Python dict.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("release_id", &self.inner.release_id)?;
        d.set_item("definition_id", &self.inner.definition_id)?;
        d.set_item("display_name", &self.inner.display_name)?;
        d.set_item("expression", &self.inner.expression)?;
        d.set_item("canonical_ast_hash", &self.inner.canonical_ast_hash)?;
        d.set_item("universe", &self.inner.universe)?;
        d.set_item("direction", &self.inner.direction)?;
        d.set_item("role", self.inner.role.as_str())?;
        d.set_item("asset_class", &self.inner.asset_class)?;
        d.set_item("alias_count", self.inner.alias_count)?;
        d.set_item("tags", &self.inner.tags)?;
        d.set_item("factor_id", self.inner.factor_id)?;
        d.set_item("family_id", &self.inner.family_id)?;
        d.set_item("policy_id", &self.inner.policy_id)?;
        d.set_item("cohort_id", self.inner.cohort_id.as_deref())?;
        d.set_item("attempt_id", self.inner.attempt_id.as_deref())?;
        d.set_item("warehouse_batch_id", &self.inner.warehouse_batch_id)?;
        d.set_item("decision_event_id", &self.inner.decision_event_id)?;
        d.set_item("lifecycle", self.inner.lifecycle.as_str())?;
        d.set_item("freshness", self.inner.freshness.as_str())?;
        d.set_item(
            "disposition",
            self.inner.disposition.map(DeclarativeDisposition::as_str),
        )?;
        d.set_item("decision", &self.inner.decision)?;
        d.set_item("admission_rejections", &self.inner.admission_rejections)?;
        d.set_item("eval_window", self.inner.eval_window.clone())?;
        d.set_item("mean_ic", self.inner.mean_ic)?;
        d.set_item("hac_t", self.inner.hac_t)?;
        d.set_item("raw_p_value", self.inner.raw_p_value)?;
        d.set_item("effective_p_value", self.inner.effective_p_value)?;
        d.set_item("adjusted_q_value", self.inner.adjusted_q_value)?;
        d.set_item("observed_effect", self.inner.observed_effect)?;
        d.set_item("minimum_effect", self.inner.minimum_effect)?;
        d.set_item("meets_minimum_effect", self.inner.meets_minimum_effect)?;
        d.set_item("monotonicity", self.inner.monotonicity)?;
        d.set_item("coverage", self.inner.coverage)?;
        d.set_item("finite_ratio", self.inner.finite_ratio)?;
        d.set_item("truncation_max_diff", self.inner.truncation_max_diff)?;
        d.set_item("paper_return_ann", self.inner.paper_return_ann)?;
        d.set_item("live_return_ann", self.inner.live_return_ann)?;
        d.set_item("paper_vs_live_gap", self.inner.paper_vs_live_gap)?;
        d.set_item("max_peer_corr", self.inner.max_peer_corr)?;
        d.set_item(
            "power_status",
            self.inner.power_status.map(DeclarativePowerStatus::as_str),
        )?;
        d.set_item(
            "out_of_sample_verdict",
            self.inner
                .out_of_sample_verdict
                .map(DeclarativeOosVerdict::as_str),
        )?;
        d.set_item("m_cum", self.inner.m_cum)?;
        d.set_item("actor", &self.inner.actor)?;
        d.set_item("reason", &self.inner.reason)?;
        d.set_item("event_sequence", self.inner.event_sequence)?;
        d.set_item("at_micros", self.inner.at_micros)?;
        d.set_item("is_current", self.inner.is_current)?;
        d.set_item("pillar", self.inner.pillar.as_deref())?;
        d.set_item("hypothesis", self.inner.hypothesis.as_deref())?;
        d.set_item("ic_decay", self.ic_decay(py)?)?;
        d.set_item("rank_autocorr", self.inner.rank_autocorr)?;
        d.set_item("yearly_ic", self.yearly_ic(py)?)?;
        d.set_item("quantile_profile", self.quantile_profile(py)?)?;
        d.set_item("nearest_peers", self.nearest_peers(py)?)?;
        d.set_item("distribution_summary", self.distribution_summary(py)?)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "DeclarativeFactorRecord(name={:?}, role={:?}, lifecycle={:?}, freshness={:?}, \
             mean_ic={:?}, q={:?}, rejections={:?})",
            self.inner.display_name,
            self.inner.role.as_str(),
            self.inner.lifecycle.as_str(),
            self.inner.freshness.as_str(),
            self.inner.mean_ic,
            self.inner.adjusted_q_value,
            self.inner.admission_rejections,
        )
    }
}

pub(crate) fn declarative_records_to_record_batch(
    records: &[DeclarativeFactorRecord],
) -> PyResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("display_name", DataType::Utf8, false),
        Field::new("role", DataType::Utf8, false),
        Field::new("lifecycle", DataType::Utf8, false),
        Field::new("freshness", DataType::Utf8, false),
        Field::new("disposition", DataType::Utf8, true),
        Field::new("decision", DataType::Utf8, false),
        Field::new("mean_ic", DataType::Float64, true),
        Field::new("hac_t", DataType::Float64, true),
        Field::new("raw_p_value", DataType::Float64, true),
        Field::new("adjusted_q_value", DataType::Float64, true),
        Field::new("monotonicity", DataType::Float64, true),
        Field::new("coverage", DataType::Float64, true),
        Field::new("finite_ratio", DataType::Float64, true),
        Field::new("truncation_max_diff", DataType::Float64, true),
        Field::new("paper_return_ann", DataType::Float64, true),
        Field::new("live_return_ann", DataType::Float64, true),
        Field::new("paper_vs_live_gap", DataType::Float64, true),
        Field::new("max_peer_corr", DataType::Float64, true),
        Field::new("power_status", DataType::Utf8, true),
        Field::new("out_of_sample_verdict", DataType::Utf8, true),
        Field::new("admission_rejections", DataType::Utf8, false),
        Field::new("m_cum", DataType::UInt64, false),
        Field::new("alias_count", DataType::UInt64, false),
        Field::new("universe", DataType::Utf8, false),
        Field::new("direction", DataType::Utf8, false),
        Field::new("release_id", DataType::Utf8, false),
        Field::new("canonical_ast_hash", DataType::Utf8, false),
        Field::new("expression", DataType::Utf8, false),
        Field::new("meets_minimum_effect", DataType::Boolean, false),
        Field::new("is_current", DataType::Boolean, false),
        Field::new("pillar", DataType::Utf8, true),
        Field::new("hypothesis", DataType::Utf8, true),
        Field::new("rank_autocorr", DataType::Float64, true),
    ]));

    let opt_f = |v: Option<f64>| v.filter(|x| x.is_finite());
    let arrays: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.display_name.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.role.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.lifecycle.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.freshness.as_str()),
        )),
        Arc::new(StringArray::from_iter(
            records
                .iter()
                .map(|r| r.disposition.map(DeclarativeDisposition::as_str)),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.decision.as_str()),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.mean_ic)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.hac_t)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.raw_p_value)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.adjusted_q_value)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.monotonicity)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.coverage)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.finite_ratio)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.truncation_max_diff)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.paper_return_ann)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.live_return_ann)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.paper_vs_live_gap)),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.max_peer_corr)),
        )),
        Arc::new(StringArray::from_iter(
            records
                .iter()
                .map(|r| r.power_status.map(DeclarativePowerStatus::as_str)),
        )),
        Arc::new(StringArray::from_iter(records.iter().map(|r| {
            r.out_of_sample_verdict.map(DeclarativeOosVerdict::as_str)
        }))),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.admission_rejections.join(",")),
        )),
        Arc::new(UInt64Array::from_iter_values(
            records.iter().map(|r| r.m_cum as u64),
        )),
        Arc::new(UInt64Array::from_iter_values(
            records.iter().map(|r| r.alias_count as u64),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.universe.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.direction.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.release_id.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.canonical_ast_hash.as_str()),
        )),
        Arc::new(StringArray::from_iter_values(
            records.iter().map(|r| r.expression.as_str()),
        )),
        Arc::new(BooleanArray::from_iter(
            records.iter().map(|r| Some(r.meets_minimum_effect)),
        )),
        Arc::new(BooleanArray::from_iter(
            records.iter().map(|r| Some(r.is_current)),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.pillar.as_deref()),
        )),
        Arc::new(StringArray::from_iter(
            records.iter().map(|r| r.hypothesis.as_deref()),
        )),
        Arc::new(Float64Array::from_iter(
            records.iter().map(|r| opt_f(r.rank_autocorr)),
        )),
    ];

    RecordBatch::try_new(schema, arrays)
        .map_err(|e| PyRuntimeError::new_err(format!("failed to build warehouse RecordBatch: {e}")))
}

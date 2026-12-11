use chrono::{Datelike, Timelike, Utc};
use pyo3::exceptions::{
    PyKeyError, PyMemoryError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyDate, PyDateTime, PyDict, PyInt, PyList, PyModule, PyString, PyTuple,
    PyTzInfo,
};

use alfars_core::time::{Date, MarketTz, Timestamp, TradingDate};
use alfars_lab::{ErrorDisposition, GateKind, GateVerdict, LabError, Report, TaskKind};

use super::{AlfarsError, LookaheadError};

use super::ns::PyOnlineExpertResult;
use super::strat::{PyStratLgbmResearch, PyStratLinearResearch, PyStratPreview};

use super::backtest_records::{
    PyBacktestRunRecord, PyBacktestRunRecordInner, PyExecutionReconcileReport,
};
use super::diag::PyFactorTestReport;
use super::factor::{PyFactor, PyFactorBacktestReport, PyFactorScreenReport};
use super::factor_warehouse::{PyFactorBatchReport, PyFactorReservation};
use super::mine::PyMineRecommendations;
use super::opt::PyOptRun;
use super::portfolio::{PyBook, PyBookInner, PyPortfolio};
use super::strat::PyStrat;

// ---------------------------------------------------------------------------
// Conversions
// ---------------------------------------------------------------------------

pub(super) fn kind_name(kind: &TaskKind) -> &'static str {
    match kind {
        TaskKind::DataSync => "DataSync",
        TaskKind::FactorRun => "FactorRun",
        TaskKind::StratRun => "StratRun",
        TaskKind::PortfolioRun => "PortfolioRun",
        TaskKind::BookRun => "BookRun",
        TaskKind::MineRun => "MineRun",
        TaskKind::DiagRun => "DiagRun",
        TaskKind::RiskRun => "RiskRun",
        TaskKind::ReportRun => "ReportRun",
        TaskKind::Publish => "Publish",
        TaskKind::Backup => "Backup",
        TaskKind::FactorReserve => "FactorReserve",
        TaskKind::BacktestRun => "BacktestRun",
        TaskKind::ReconcileRun => "ReconcileRun",
        TaskKind::MatrixScreenRun => "MatrixScreenRun",
        TaskKind::FactorBacktestRun => "FactorBacktestRun",
        TaskKind::FactorBatchRun => "FactorBatchRun",
    }
}

pub(super) fn kind_from_str(s: &str) -> PyResult<TaskKind> {
    match s {
        "DataSync" => Ok(TaskKind::DataSync),
        "FactorRun" => Ok(TaskKind::FactorRun),
        "StratRun" => Ok(TaskKind::StratRun),
        "PortfolioRun" => Ok(TaskKind::PortfolioRun),
        "BookRun" => Ok(TaskKind::BookRun),
        "MineRun" => Ok(TaskKind::MineRun),
        "DiagRun" => Ok(TaskKind::DiagRun),
        "RiskRun" => Ok(TaskKind::RiskRun),
        "ReportRun" => Ok(TaskKind::ReportRun),
        "Publish" => Ok(TaskKind::Publish),
        "Backup" => Ok(TaskKind::Backup),
        "FactorReserve" => Ok(TaskKind::FactorReserve),
        "BacktestRun" => Ok(TaskKind::BacktestRun),
        "ReconcileRun" => Ok(TaskKind::ReconcileRun),
        "MatrixScreenRun" => Ok(TaskKind::MatrixScreenRun),
        "FactorBacktestRun" => Ok(TaskKind::FactorBacktestRun),
        "FactorBatchRun" => Ok(TaskKind::FactorBatchRun),
        other => Err(PyValueError::new_err(format!("unknown TaskKind '{other}'"))),
    }
}

pub(super) fn gate_kind_name(kind: &GateKind) -> &'static str {
    match kind {
        GateKind::SubmitGate => "SubmitGate",
        GateKind::PreFlight => "PreFlight",
        GateKind::ChannelSmoke => "ChannelSmoke",
        GateKind::ParamConsistency => "ParamConsistency",
        GateKind::CapacityMatch => "CapacityMatch",
        GateKind::PreMarketSummary => "PreMarketSummary",
    }
}

pub(super) fn gate_kind_from_str(s: &str) -> PyResult<GateKind> {
    match s {
        "SubmitGate" => Ok(GateKind::SubmitGate),
        "PreFlight" => Ok(GateKind::PreFlight),
        "ChannelSmoke" => Ok(GateKind::ChannelSmoke),
        "ParamConsistency" => Ok(GateKind::ParamConsistency),
        "CapacityMatch" => Ok(GateKind::CapacityMatch),
        "PreMarketSummary" => Ok(GateKind::PreMarketSummary),
        other => Err(PyValueError::new_err(format!("unknown GateKind '{other}'"))),
    }
}

pub(super) fn disposition_from_str(s: &str) -> PyResult<ErrorDisposition> {
    match s {
        "StopNewOrders" => Ok(ErrorDisposition::StopNewOrders),
        "CancelInFlight" => Ok(ErrorDisposition::CancelInFlight),
        "Degrade" => Ok(ErrorDisposition::Degrade),
        "Continue" => Ok(ErrorDisposition::Continue),
        other => Err(PyValueError::new_err(format!(
            "unknown ErrorDisposition '{other}'"
        ))),
    }
}

pub(super) fn distributed_error_code(
    code: alfars_lab::DistributedResearchErrorCode,
) -> &'static str {
    use alfars_lab::DistributedResearchErrorCode as Code;
    match code {
        Code::InvalidRequest => "invalid_request",
        Code::UnsupportedVersion => "unsupported_version",
        Code::UnsupportedCapability => "unsupported_capability",
        Code::AuthenticationFailed => "authentication_failed",
        Code::ScopeMismatch => "scope_mismatch",
        Code::NotFound => "not_found",
        Code::Integrity => "integrity",
        Code::ResourceLimit => "resource_limit",
        Code::AuthorityBusy => "authority_busy",
        Code::AuthorityBindingMismatch => "authority_binding_mismatch",
        Code::CoordinatorUnavailable => "coordinator_unavailable",
        Code::LeaseExpired => "lease_expired",
        Code::StaleSession => "stale_session",
        Code::StaleGeneration => "stale_generation",
        Code::StaleFence => "stale_fence",
        Code::InvalidResult => "invalid_result",
        Code::NondeterministicResult => "nondeterministic_result",
        Code::Conflict => "conflict",
        Code::Internal => "internal",
    }
}

pub(super) fn distributed_py_err(
    code: alfars_lab::DistributedResearchErrorCode,
    detail: String,
) -> PyErr {
    use alfars_lab::DistributedResearchErrorCode as Code;
    let error = match code {
        Code::InvalidRequest
        | Code::UnsupportedVersion
        | Code::UnsupportedCapability
        | Code::ScopeMismatch => PyValueError::new_err(detail),
        Code::ResourceLimit => PyMemoryError::new_err(detail),
        Code::NotFound => PyKeyError::new_err(detail),
        Code::AuthenticationFailed
        | Code::Integrity
        | Code::AuthorityBusy
        | Code::AuthorityBindingMismatch
        | Code::CoordinatorUnavailable
        | Code::LeaseExpired
        | Code::StaleSession
        | Code::StaleGeneration
        | Code::StaleFence
        | Code::InvalidResult
        | Code::NondeterministicResult
        | Code::Conflict
        | Code::Internal => PyRuntimeError::new_err(detail),
    };
    Python::attach(|py| {
        match error
            .value(py)
            .setattr("code", distributed_error_code(code))
        {
            Ok(()) => error,
            Err(attribute_error) => attribute_error,
        }
    })
}

pub(super) fn lab_err(e: impl Into<LabError>) -> PyErr {
    match e.into() {
        // cr-061: typed exceptions for the new failure classes; every
        // pre-existing mapping stays byte-identical (RuntimeError +
        // Debug format).
        LabError::Lookahead { detail } => LookaheadError::new_err(detail),
        LabError::Universe { detail } => PyValueError::new_err(detail),
        LabError::DistributedResearch { code, detail } => distributed_py_err(code, detail),
        LabError::Strat(alfars_strat::StratError::ResourceLimit {
            requested,
            limit,
            stage,
        }) => PyMemoryError::new_err(format!(
            "Strat {stage:?} requested {requested} bytes above limit {limit}"
        )),
        LabError::Strat(
            alfars_strat::StratError::InvalidRequest { detail }
            | alfars_strat::StratError::OwnerMismatch { detail }
            | alfars_strat::StratError::ArtifactMismatch { detail },
        ) => PyValueError::new_err(detail),
        LabError::Strat(alfars_strat::StratError::UnsupportedFormat { found }) => {
            PyValueError::new_err(format!("unsupported Strat format {found}"))
        }
        LabError::Strat(error) => PyRuntimeError::new_err(format!("{error:?}")),
        LabError::Portfolio(error) => match error {
            alfars_portfolio::legacy::t4::T4PortfolioError::ConservationViolated { detail }
            | alfars_portfolio::legacy::t4::T4PortfolioError::BudgetMismatch { detail }
            | alfars_portfolio::legacy::t4::T4PortfolioError::InvalidRequest { detail }
            | alfars_portfolio::legacy::t4::T4PortfolioError::SourceMismatch { detail } => {
                PyValueError::new_err(detail)
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::AlignmentInvalid { book, reason } => {
                PyValueError::new_err(format!("{book}: {reason}"))
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::MergeConflict { instrument } => {
                PyValueError::new_err(format!("merge conflict for {instrument:?}"))
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::PriceUnavailable { reason } => {
                PyValueError::new_err(reason)
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::SemanticsUndefined { instrument } => {
                PyValueError::new_err(format!("undefined semantics for {instrument:?}"))
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::UnsupportedFormat { found } => {
                PyValueError::new_err(format!("unsupported Portfolio format {found}"))
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::MissingOwner { id } => {
                PyKeyError::new_err(id)
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::UnsupportedCapability { detail } => {
                PyNotImplementedError::new_err(detail)
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::ResourceLimit { detail } => {
                PyMemoryError::new_err(detail)
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::OwnerConflict { detail } => {
                PyRuntimeError::new_err(detail)
            }
            alfars_portfolio::legacy::t4::T4PortfolioError::Internal { reason } => {
                PyRuntimeError::new_err(reason)
            }
        },
        LabError::ResearchBundle(error) => match error {
            alfars_lab::ResearchBundleError::InvalidRequest { detail }
            | alfars_lab::ResearchBundleError::Integrity { detail } => {
                PyValueError::new_err(detail)
            }
            alfars_lab::ResearchBundleError::UnsupportedFormat { found } => {
                PyValueError::new_err(format!("unsupported ResearchBundle format {found}"))
            }
            alfars_lab::ResearchBundleError::PlatformIncompatible { found } => {
                PyValueError::new_err(format!("incompatible ResearchBundle platform {found}"))
            }
            alfars_lab::ResearchBundleError::SourceNotFound => {
                PyKeyError::new_err("research bundle source not found")
            }
            alfars_lab::ResearchBundleError::MissingOwner { id } => PyKeyError::new_err(id),
            alfars_lab::ResearchBundleError::ResourceLimit {
                stage,
                requested,
                limit,
            } => PyMemoryError::new_err(format!(
                "ResearchBundle {stage} requested {requested} bytes above limit {limit}"
            )),
            alfars_lab::ResearchBundleError::Conflict { .. } => {
                AlfarsError::new_err("research bundle conflict")
            }
            alfars_lab::ResearchBundleError::Io { .. } => {
                AlfarsError::new_err("research bundle I/O failure")
            }
            alfars_lab::ResearchBundleError::RecoveryRequired { .. } => {
                AlfarsError::new_err("research bundle recovery required")
            }
        },
        other => PyRuntimeError::new_err(format!("{other:?}")),
    }
}

pub(super) fn positive_usize_arg(name: &str, value: &Bound<'_, PyAny>) -> PyResult<usize> {
    if value.is_instance_of::<PyBool>() || value.cast::<PyInt>().is_err() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a positive integer"
        )));
    }
    if !value.gt(0_i32)? {
        return Err(PyValueError::new_err(format!(
            "{name} must be a positive integer"
        )));
    }
    value.extract::<usize>().map_err(|_| {
        PyMemoryError::new_err(format!("{name} cannot fit the platform allocation width"))
    })
}

pub(super) fn positive_u64_arg(name: &str, value: &Bound<'_, PyAny>) -> PyResult<u64> {
    if value.is_instance_of::<PyBool>() || value.cast::<PyInt>().is_err() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a positive integer"
        )));
    }
    if !value.gt(0_i32)? {
        return Err(PyValueError::new_err(format!(
            "{name} must be a positive integer"
        )));
    }
    value
        .extract::<u64>()
        .map_err(|_| PyMemoryError::new_err(format!("{name} cannot fit the byte-count width")))
}

pub(super) fn nonnegative_u64_arg(name: &str, value: &Bound<'_, PyAny>) -> PyResult<u64> {
    if value.is_instance_of::<PyBool>() || value.cast::<PyInt>().is_err() || value.lt(0_i32)? {
        return Err(PyValueError::new_err(format!(
            "{name} must be a non-negative integer"
        )));
    }
    value
        .extract::<u64>()
        .map_err(|_| PyMemoryError::new_err(format!("{name} cannot fit the byte-count width")))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn research_bundle_limits_from_py(
    max_roots: &Bound<'_, PyAny>,
    max_entries: &Bound<'_, PyAny>,
    max_edges: &Bound<'_, PyAny>,
    max_code_hashes: &Bound<'_, PyAny>,
    max_depth: &Bound<'_, PyAny>,
    max_name_bytes: &Bound<'_, PyAny>,
    max_manifest_bytes: &Bound<'_, PyAny>,
    max_blob_bytes: &Bound<'_, PyAny>,
    max_archive_bytes: &Bound<'_, PyAny>,
    max_payload_bytes: &Bound<'_, PyAny>,
    max_task_allocation_bytes: &Bound<'_, PyAny>,
) -> PyResult<alfars_lab::ResearchBundleLimits> {
    Ok(alfars_lab::ResearchBundleLimits {
        max_roots: positive_usize_arg("max_roots", max_roots)?,
        max_entries: positive_usize_arg("max_entries", max_entries)?,
        max_edges: positive_usize_arg("max_edges", max_edges)?,
        max_code_hashes: positive_usize_arg("max_code_hashes", max_code_hashes)?,
        max_depth: positive_usize_arg("max_depth", max_depth)?,
        max_name_bytes: positive_usize_arg("max_name_bytes", max_name_bytes)?,
        max_manifest_bytes: positive_u64_arg("max_manifest_bytes", max_manifest_bytes)?,
        max_blob_bytes: positive_u64_arg("max_blob_bytes", max_blob_bytes)?,
        max_archive_bytes: positive_u64_arg("max_archive_bytes", max_archive_bytes)?,
        max_payload_bytes: positive_u64_arg("max_payload_bytes", max_payload_bytes)?,
        max_task_allocation_bytes: positive_usize_arg(
            "max_task_allocation_bytes",
            max_task_allocation_bytes,
        )?,
    })
}

pub(super) fn portfolio_err(error: alfars_portfolio::legacy::t4::T4PortfolioError) -> PyErr {
    lab_err(LabError::Portfolio(error))
}

pub(super) fn core_portfolio_err(error: alfars_portfolio::PortfolioError) -> PyErr {
    match error {
        alfars_portfolio::PortfolioError::InvalidInput { detail }
        | alfars_portfolio::PortfolioError::ScheduleMismatch { detail }
        | alfars_portfolio::PortfolioError::BudgetMismatch { detail } => {
            PyValueError::new_err(detail)
        }
        alfars_portfolio::PortfolioError::DuplicateInstrument { instrument } => {
            PyValueError::new_err(format!(
                "duplicate instrument in portfolio input: {}",
                instrument.as_u64()
            ))
        }
        alfars_portfolio::PortfolioError::PriceUnavailable { reason } => {
            PyValueError::new_err(reason)
        }
        alfars_portfolio::PortfolioError::ResourceLimit { detail } => {
            PyMemoryError::new_err(detail)
        }
        alfars_portfolio::PortfolioError::Internal { reason } => PyRuntimeError::new_err(reason),
    }
}

pub(super) fn exec_err_to_py(error: alfars_executor::ExecError) -> PyErr {
    match error {
        alfars_executor::ExecError::CutoffViolation => {
            LookaheadError::new_err("execution date exceeds research cutoff")
        }
        alfars_executor::ExecError::ResourceLimit(detail) => PyMemoryError::new_err(detail),
        alfars_executor::ExecError::Venue => PyRuntimeError::new_err("venue error"),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(super) fn report_to_py<'py>(py: Python<'py>, report: Report) -> PyResult<Bound<'py, PyAny>> {
    match report {
        Report::Reservation(inner) => Ok(Bound::new(py, PyFactorReservation { inner })?.into_any()),
        Report::Diag(r) => Ok(Bound::new(py, PyFactorTestReport { inner: r })?.into_any()),
        Report::Strat(s) => Ok(Bound::new(py, PyStrat { inner: s })?.into_any()),
        Report::Opt(inner) => Ok(Bound::new(py, PyOptRun { inner })?.into_any()),
        Report::Book(b) => Ok(Bound::new(
            py,
            PyBook {
                inner: PyBookInner::Legacy(b),
            },
        )?
        .into_any()),
        Report::LegacyPortfolio(_) => Err(AlfarsError::new_err(
            "LegacyPortfolio Python surface has been retired; use Portfolio",
        )),
        Report::Portfolio(inner) => Ok(Bound::new(py, PyPortfolio { inner })?.into_any()),
        Report::FactorRun(fv) => Ok(Bound::new(
            py,
            PyFactor {
                inner: fv,
                symbols: None,
            },
        )?
        .into_any()),
        Report::Backtest(bt) => Ok(Bound::new(
            py,
            PyBacktestRunRecord {
                inner: PyBacktestRunRecordInner::Legacy(Box::new(bt)),
            },
        )?
        .into_any()),
        Report::AccountBacktest(inner) => Ok(Bound::new(
            py,
            PyBacktestRunRecord {
                inner: PyBacktestRunRecordInner::Account(Box::new(inner)),
            },
        )?
        .into_any()),
        Report::MatrixScreen(ms) => {
            Ok(Bound::new(py, PyFactorScreenReport { inner: ms })?.into_any())
        }
        Report::FactorBacktest(record) => {
            Ok(Bound::new(py, PyFactorBacktestReport { inner: record })?.into_any())
        }
        Report::Reconcile(r) => {
            Ok(Bound::new(py, PyExecutionReconcileReport { inner: r })?.into_any())
        }
        Report::Sync(_) => Err(PyRuntimeError::new_err(
            "SyncReport Python projection lands with the live DataSync journey batch (cr-057beta)",
        )),
        Report::FactorBatch(inner) => Ok(Bound::new(py, PyFactorBatchReport { inner })?.into_any()),
        Report::Mine(inner) => Ok(Bound::new(py, PyMineRecommendations { inner })?.into_any()),
    }
}

/// Datetime/date single-point conversion (AF-021 / cr-061):
/// - `str` (`"YYYY-MM-DD"` or `"YYYYMMDD"`): civil date at 00:00:00 UTC
/// - `int` in `[10_000_000, 99_999_999]`: YYYYMMDD civil date at 00:00:00 UTC
/// - other non-negative `int`: epoch microseconds
/// - `datetime.datetime`: `.timestamp()` seconds converted to micros
/// - `datetime.date`: civil date at 00:00:00 UTC
pub(super) fn ts_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Timestamp> {
    if obj.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err(
            "bool is not a valid date or timestamp",
        ));
    }
    if let Ok(s) = obj.extract::<String>() {
        let d = alfars_lab::scheduler::parse_date(&s)
            .map_err(|e| PyValueError::new_err(format!("invalid date {s:?}: {e:?}")))?;
        let micros = u64::from(d.days())
            .checked_mul(86_400_000_000)
            .ok_or_else(|| PyValueError::new_err("date timestamp overflow"))?;
        return Ok(Timestamp::from_micros(micros));
    }
    if let Ok(val) = obj.extract::<u64>() {
        if (10_000_000..=99_999_999).contains(&val) {
            let year = (val / 10_000) as i32;
            let month = ((val / 100) % 100) as u8;
            let day = (val % 100) as u8;
            let d = Date::from_civil(year, month, day)
                .ok_or_else(|| PyValueError::new_err(format!("invalid YYYYMMDD date: {val}")))?;
            let micros = u64::from(d.days())
                .checked_mul(86_400_000_000)
                .ok_or_else(|| PyValueError::new_err("date timestamp overflow"))?;
            return Ok(Timestamp::from_micros(micros));
        }
        return Ok(Timestamp::from_micros(val));
    }
    if obj.hasattr("timestamp")? {
        let secs: f64 = obj.call_method0("timestamp")?.extract()?;
        if !secs.is_finite() || secs < 0.0 {
            return Err(PyValueError::new_err(
                "timestamp must be a finite non-negative epoch",
            ));
        }
        return Ok(Timestamp::from_micros((secs * 1_000_000.0) as u64));
    }
    if obj.hasattr("year")? && obj.hasattr("month")? && obj.hasattr("day")? {
        let year: i32 = obj.getattr("year")?.extract()?;
        let month: u8 = obj.getattr("month")?.extract()?;
        let day: u8 = obj.getattr("day")?.extract()?;
        let d = Date::from_civil(year, month, day)
            .ok_or_else(|| PyValueError::new_err("date must be a valid civil date"))?;
        let micros = u64::from(d.days())
            .checked_mul(86_400_000_000)
            .ok_or_else(|| PyValueError::new_err("date timestamp overflow"))?;
        return Ok(Timestamp::from_micros(micros));
    }
    Err(PyTypeError::new_err(
        "expected datetime, date, YYYYMMDD int, epoch micros int, or 'YYYY-MM-DD' string",
    ))
}

pub(super) fn date_from_py(obj: &Bound<'_, PyAny>) -> PyResult<Date> {
    if obj.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err("bool is not a valid date"));
    }
    if let Ok(s) = obj.extract::<String>() {
        return alfars_lab::scheduler::parse_date(&s)
            .map_err(|e| PyValueError::new_err(format!("invalid date {s:?}: {e:?}")));
    }
    if let Ok(val) = obj.extract::<u64>() {
        if (10_000_000..=99_999_999).contains(&val) {
            let year = (val / 10_000) as i32;
            let month = ((val / 100) % 100) as u8;
            let day = (val % 100) as u8;
            return Date::from_civil(year, month, day)
                .ok_or_else(|| PyValueError::new_err(format!("invalid YYYYMMDD date: {val}")));
        }
        return Timestamp::from_micros(val)
            .date_in(MarketTz::Utc)
            .map_err(|e| PyValueError::new_err(format!("invalid timestamp date: {e}")));
    }
    if obj.hasattr("timestamp")? {
        return ts_from_py(obj)?
            .date_in(MarketTz::Utc)
            .map_err(|e| PyValueError::new_err(format!("invalid timestamp date: {e}")));
    }
    let year: i32 = obj.getattr("year")?.extract()?;
    let month: u8 = obj.getattr("month")?.extract()?;
    let day: u8 = obj.getattr("day")?.extract()?;
    Date::from_civil(year, month, day)
        .ok_or_else(|| PyValueError::new_err("date must be a valid civil date"))
}

/// Strict date-only normalization (cr-061 semantics matching `alfars.lab.normalize_date`):
/// accepts `datetime.date` (NOT `datetime.datetime`), `int` (`YYYYMMDD`), or
/// `str` (`"YYYY-MM-DD"` or `"YYYYMMDD"`), returning a canonical `chrono::NaiveDate`.
pub(super) fn normalize_naive_date(
    obj: &Bound<'_, PyAny>,
    arg: &str,
) -> PyResult<chrono::NaiveDate> {
    if obj.is_instance_of::<PyDateTime>() {
        return Err(PyTypeError::new_err(format!(
            "{arg}: datetime is not accepted here (date-only semantics, cr-061) — \
             pass a date, an int YYYYMMDD, or a 'YYYY-MM-DD' string"
        )));
    }
    if obj.is_instance_of::<PyDate>() {
        let year: i32 = obj.getattr("year")?.extract()?;
        let month: u32 = obj.getattr("month")?.extract()?;
        let day: u32 = obj.getattr("day")?.extract()?;
        return chrono::NaiveDate::from_ymd_opt(year, month, day)
            .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date")));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!("{arg}: bool is not a date")));
    }
    if obj.cast::<PyInt>().is_ok() {
        let val: i64 = obj
            .extract()
            .map_err(|_| PyValueError::new_err(format!("{arg}: int dates are YYYYMMDD")))?;
        if !(10_000_000..=99_999_999).contains(&val) {
            return Err(PyValueError::new_err(format!(
                "{arg}: int dates are YYYYMMDD (got {val})"
            )));
        }
        let y = (val / 10_000) as i32;
        let m = ((val / 100) % 100) as u32;
        let d = (val % 100) as u32;
        return chrono::NaiveDate::from_ymd_opt(y, m, d)
            .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date {val}")));
    }
    if let Ok(s) = obj.extract::<String>() {
        if s.len() == 8 && s.bytes().all(|b| b.is_ascii_digit()) {
            let y: i32 =
                s.get(0..4).unwrap_or_default().parse().map_err(|e| {
                    PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})"))
                })?;
            let m: u32 =
                s.get(4..6).unwrap_or_default().parse().map_err(|e| {
                    PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})"))
                })?;
            let d: u32 =
                s.get(6..8).unwrap_or_default().parse().map_err(|e| {
                    PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})"))
                })?;
            return chrono::NaiveDate::from_ymd_opt(y, m, d)
                .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date {s:?}")));
        }
        let parts: Vec<&str> = s.split('-').collect();
        let [p0, p1, p2] = parts.as_slice() else {
            return Err(PyValueError::new_err(format!(
                "{arg}: string dates are 'YYYY-MM-DD' or 'YYYYMMDD' (got {s:?})"
            )));
        };
        let y: i32 = p0
            .parse()
            .map_err(|e| PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})")))?;
        let m: u32 = p1
            .parse()
            .map_err(|e| PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})")))?;
        let d: u32 = p2
            .parse()
            .map_err(|e| PyValueError::new_err(format!("{arg}: invalid date {s:?} ({e})")))?;
        return chrono::NaiveDate::from_ymd_opt(y, m, d)
            .ok_or_else(|| PyValueError::new_err(format!("{arg}: invalid date {s:?}")));
    }
    let ty_name = obj
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    Err(PyTypeError::new_err(format!(
        "{arg}: expected date | int(YYYYMMDD) | str('YYYY-MM-DD'), got {ty_name}"
    )))
}

pub(super) fn normalize_date_iso(obj: &Bound<'_, PyAny>, arg: &str) -> PyResult<String> {
    Ok(normalize_naive_date(obj, arg)?
        .format("%Y-%m-%d")
        .to_string())
}

pub(super) fn state_name(state: &alfars_lab::TaskState) -> &'static str {
    match state {
        alfars_lab::TaskState::Queued => "Queued",
        alfars_lab::TaskState::Running => "Running",
        alfars_lab::TaskState::Succeeded => "Succeeded",
        alfars_lab::TaskState::Failed => "Failed",
        alfars_lab::TaskState::Cancelled => "Cancelled",
        alfars_lab::TaskState::Retrying => "Retrying",
        alfars_lab::TaskState::Blocked => "Blocked",
    }
}

pub(super) fn verdict_str(v: &GateVerdict) -> String {
    match v {
        GateVerdict::Pass => "Pass".to_string(),
        GateVerdict::Block { reason } => format!("Block:{reason}"),
        GateVerdict::Warn { message } => format!("Warn:{message}"),
    }
}

// ---------------------------------------------------------------------------
// T2 (cr-039): DiagConfig / FactorTestReport
// ---------------------------------------------------------------------------

/// cr-068: trading-day -> YYYY-MM-DD (the established report-face format).
pub(crate) fn fmt_trading_day(d: &TradingDate) -> String {
    Date::try_from(*d)
        .and_then(chrono::NaiveDate::try_from)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", d.days()))
}

pub(super) fn fmt_date(d: Date) -> String {
    chrono::NaiveDate::try_from(d)
        .map(|nd| nd.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|_| format!("day-{}", d.days()))
}

pub(super) fn freeze_py_value(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    mapping_proxy: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if let Ok(mapping) = value.cast::<PyDict>() {
        let frozen = PyDict::new(py);
        for (key, item) in mapping.iter() {
            frozen.set_item(key, freeze_py_value(py, &item, mapping_proxy)?)?;
        }
        return Ok(mapping_proxy.call1((frozen,))?.unbind());
    }
    if let Ok(sequence) = value.cast::<PyList>() {
        let frozen = sequence
            .iter()
            .map(|item| freeze_py_value(py, &item, mapping_proxy))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(PyTuple::new(py, frozen)?.into_any().unbind());
    }
    Ok(value.clone().unbind())
}

pub(super) fn serde_to_py_dict<T: serde::Serialize>(
    py: Python<'_>,
    value: &T,
) -> PyResult<Py<PyAny>> {
    let encoded = serde_json::to_string(value)
        .map_err(|error| PyRuntimeError::new_err(format!("report projection failed: {error}")))?;
    Ok(PyModule::import(py, "json")?
        .call_method1("loads", (encoded,))?
        .unbind())
}

pub(super) fn serde_to_py<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<Py<PyAny>> {
    let encoded = serde_json::to_string(value)
        .map_err(|error| PyRuntimeError::new_err(format!("report projection failed: {error}")))?;
    let decoded = PyModule::import(py, "json")?.call_method1("loads", (encoded,))?;
    let mapping_proxy = PyModule::import(py, "types")?.getattr("MappingProxyType")?;
    freeze_py_value(py, &decoded, &mapping_proxy)
}

pub(super) fn trading_date_to_py<'py>(
    py: Python<'py>,
    date: TradingDate,
) -> PyResult<Bound<'py, PyDate>> {
    let value = Date::try_from(date)
        .and_then(chrono::NaiveDate::try_from)
        .map_err(|e| PyValueError::new_err(format!("trading date out of range: {e}")))?;
    PyDate::new(py, value.year(), value.month() as u8, value.day() as u8)
}

pub(super) fn utc_tzinfo<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyTzInfo>> {
    Ok(PyModule::import(py, "datetime")?
        .getattr("timezone")?
        .getattr("utc")?
        .cast_into::<PyTzInfo>()?)
}

pub(super) fn timestamp_to_py<'py>(
    py: Python<'py>,
    timestamp: Timestamp,
) -> PyResult<Bound<'py, PyDateTime>> {
    let micros = i64::try_from(timestamp.micros())
        .map_err(|_| PyValueError::new_err("timestamp exceeds Python datetime range"))?;
    let value = chrono::DateTime::<Utc>::from_timestamp_micros(micros)
        .ok_or_else(|| PyValueError::new_err("timestamp exceeds Python datetime range"))?;
    let timezone = utc_tzinfo(py)?;
    PyDateTime::new(
        py,
        value.year(),
        value.month() as u8,
        value.day() as u8,
        value.hour() as u8,
        value.minute() as u8,
        value.second() as u8,
        value.timestamp_subsec_micros(),
        Some(&timezone),
    )
}

pub(super) fn trading_date_time_to_py<'py>(
    py: Python<'py>,
    date: TradingDate,
) -> PyResult<Bound<'py, PyDateTime>> {
    let value = Date::try_from(date)
        .and_then(chrono::NaiveDate::try_from)
        .map_err(|e| PyValueError::new_err(format!("trading date out of range: {e}")))?;
    let timezone = utc_tzinfo(py)?;
    PyDateTime::new(
        py,
        value.year(),
        value.month() as u8,
        value.day() as u8,
        0,
        0,
        0,
        0,
        Some(&timezone),
    )
}

pub(crate) fn resolve_ic_source(
    report: &Bound<'_, PyAny>,
    ic_source: &str,
) -> PyResult<&'static str> {
    match ic_source {
        "open" => Ok("open"),
        "vwap" => Ok("vwap"),
        "close" => Ok("close"),
        "auto" => {
            let exec_str = if let Ok(d) = report.cast::<PyDict>() {
                d.get_item("execution")?
                    .and_then(|v| v.extract::<String>().ok())
            } else if let Ok(v) = report.call_method1("get", ("execution",)) {
                if v.is_none() {
                    None
                } else {
                    v.extract::<String>().ok()
                }
            } else {
                None
            };
            match exec_str.as_deref() {
                Some("open") => Ok("open"),
                Some("close") => Ok("close"),
                _ => Ok("vwap"),
            }
        }
        other => Err(PyValueError::new_err(format!(
            "unknown ic_source {other:?} (expected 'auto', 'open', 'vwap', or 'close')"
        ))),
    }
}

pub(super) fn extract_tearsheet_data(
    report: &Bound<'_, PyDict>,
    ic_source: &str,
) -> PyResult<alfars_lab::tearsheet::TearsheetData> {
    let eff_source = resolve_ic_source(report.as_any(), ic_source)?;
    let ic_key = match eff_source {
        "open" => "rank_ic_open",
        "vwap" => "rank_ic_vwap",
        "close" => "rank_ic_close",
        _ => "rank_ic_vwap",
    };
    let ic_any = report
        .get_item(ic_key)?
        .ok_or_else(|| PyValueError::new_err(format!("report missing {ic_key:?}")))?;
    let ic_dict = ic_any.cast::<PyDict>()?;
    let horizon: usize = ic_dict
        .get_item("horizon")?
        .and_then(|v| v.extract::<usize>().ok())
        .or_else(|| {
            report
                .get_item("ic_horizon")
                .ok()
                .flatten()
                .and_then(|v| v.extract::<usize>().ok())
        })
        .unwrap_or(1);
    let ic_dates: Vec<String> = ic_dict
        .get_item("dates")?
        .ok_or_else(|| {
            PyValueError::new_err(
                "report has no RankIC series; call backtest_quantiles(..., return_series=True)",
            )
        })?
        .extract()?;
    let daily_ic: Vec<f64> = ic_dict
        .get_item("daily_ic")?
        .ok_or_else(|| {
            PyValueError::new_err(
                "report has no daily_ic series; call backtest_quantiles(..., return_series=True)",
            )
        })?
        .extract()?;
    let nav_dates: Vec<String> = report
        .get_item("series_dates")?
        .ok_or_else(|| {
            PyValueError::new_err(
                "report has no series_dates; call backtest_quantiles(..., return_series=True)",
            )
        })?
        .extract()?;
    let groups: usize = report
        .get_item("groups")?
        .ok_or_else(|| PyValueError::new_err("report missing 'groups'"))?
        .extract()?;
    let deciles_any = report
        .get_item("deciles")?
        .or(report.get_item("quantiles")?)
        .ok_or_else(|| PyValueError::new_err("report missing 'deciles'"))?;
    let deciles_dict = deciles_any.cast::<PyDict>()?;
    let mut deciles = Vec::with_capacity(groups);
    for g in 1..=groups {
        let key = format!("Q{g}");
        let g_any = deciles_dict
            .get_item(&key)?
            .ok_or_else(|| PyValueError::new_err(format!("report deciles missing {key:?}")))?;
        let g_dict = g_any.cast::<PyDict>()?;
        let nav: Vec<f64> = g_dict
            .get_item("nav")?
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "decile {key:?} has no nav series; call backtest_quantiles(..., return_series=True)"
                ))
            })?
            .extract()?;
        deciles.push((key, nav));
    }
    Ok(alfars_lab::tearsheet::TearsheetData {
        horizon,
        ic_dates,
        daily_ic,
        nav_dates,
        deciles,
    })
}

pub(super) fn parse_fee_schedule(
    fee_schedule: Option<&str>,
) -> PyResult<alfars_executor::FeeSchedule> {
    alfars_executor::FeeSchedule::parse(fee_schedule).map_err(|err| match err {
        alfars_executor::ExecError::InvalidCost(msg) => PyValueError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    })
}

pub(super) fn parse_warmup_arg(warmup: Option<&Bound<'_, PyAny>>) -> PyResult<(usize, bool)> {
    let Some(obj) = warmup else {
        return Ok((1, true));
    };
    if obj.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err(
            "warmup must be a non-negative int or 'auto', not bool",
        ));
    }
    if let Ok(s) = obj.extract::<String>() {
        if s == "auto" {
            return Ok((1, true));
        }
        return Err(PyValueError::new_err(format!(
            "unknown warmup {s:?} (expected non-negative int or 'auto')"
        )));
    }
    let val: usize = obj
        .extract()
        .map_err(|_| PyTypeError::new_err("warmup must be a non-negative int or 'auto'"))?;
    Ok((val, false))
}

pub(super) fn parse_role_thresholds(
    role_thresholds: Option<&Bound<'_, PyAny>>,
) -> PyResult<alfars_lab::t2_weights::RoleThresholds> {
    let mut parsed = alfars_lab::t2_weights::RoleThresholds::default();
    if let Some(obj) = role_thresholds {
        let items = obj.call_method0("items").map_err(|_| {
            PyTypeError::new_err("role_thresholds must be a mapping of str -> float")
        })?;
        for entry in items.try_iter()? {
            let pair = entry?;
            let (key_obj, val_obj): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
            let key: String = key_obj
                .extract()
                .map_err(|_| PyTypeError::new_err("role_thresholds keys must be strings"))?;
            if val_obj.is_instance_of::<pyo3::types::PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "role_thresholds[{key:?}] must be a float, not bool"
                )));
            }
            let val: f64 = val_obj.extract().map_err(|_| {
                PyTypeError::new_err(format!("role_thresholds[{key:?}] must be a float"))
            })?;
            match key.as_str() {
                "min_daily_icir" => parsed.min_daily_icir = val,
                "min_mono" => parsed.min_mono = val,
                "min_long_share" => parsed.min_long_share = val,
                "max_short_share" => parsed.max_short_share = val,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown role_thresholds key {other:?} (expected 'min_daily_icir', 'min_mono', 'min_long_share', or 'max_short_share')"
                    )));
                }
            }
        }
    }
    parsed
        .validate()
        .map_err(|e| PyValueError::new_err(format!("{e}")))?;
    Ok(parsed)
}

pub(super) fn extract_strat_factor_records(
    items: &[Bound<'_, PyAny>],
    fn_name: &str,
) -> PyResult<Vec<alfars_lab::records::FactorValueRecord>> {
    let mut records = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        if let Ok(factor) = item.extract::<PyRef<'_, PyFactor>>() {
            records.push(factor.inner.clone());
        } else if let Ok(preview) = item.extract::<PyRef<'_, PyStratPreview>>() {
            let name = format!("preview_{idx}_{}", preview.inner.method);
            records.push(
                preview
                    .inner
                    .to_factor_record(Some(&name))
                    .map_err(lab_err)?,
            );
        } else if let Ok(lgbm) = item.extract::<PyRef<'_, PyStratLgbmResearch>>() {
            let name = format!("lgbm_{idx}");
            records.push(
                lgbm.inner
                    .to_factor_record(Some(&name), false)
                    .map_err(lab_err)?,
            );
        } else if let Ok(linear) = item.extract::<PyRef<'_, PyStratLinearResearch>>() {
            let name = format!("linear_{idx}");
            records.push(
                linear
                    .inner
                    .to_factor_record(Some(&name), false)
                    .map_err(lab_err)?,
            );
        } else if let Ok(online) = item.extract::<PyRef<'_, PyOnlineExpertResult>>() {
            let name = format!("online_{idx}");
            records.push(
                online
                    .inner
                    .to_factor_record(Some(&name))
                    .map_err(lab_err)?,
            );
        } else {
            return Err(PyTypeError::new_err(format!(
                "{fn_name} expects Factor, StratPreview, StratLgbmResearch, StratLinearResearch, or OnlineExpertResult items"
            )));
        }
    }
    Ok(records)
}

pub(super) fn extract_mask_arg(
    mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<(
    Option<String>,
    Option<alfars_lab::records::FactorValueRecord>,
)> {
    let Some(obj) = mask else {
        return Ok((None, None));
    };
    if obj.is_none() {
        return Ok((None, None));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok((Some(s), None));
    }
    if let Ok(f) = obj.extract::<PyRef<'_, PyFactor>>() {
        return Ok((None, Some(f.inner.clone())));
    }
    Err(PyTypeError::new_err(
        "mask must be a str (field/Expr DSL/universe name), Factor, or None",
    ))
}

fn extract_monotone_sign(v: &Bound<'_, PyAny>, ctx: &str) -> PyResult<i8> {
    if v.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{ctx} entries must be ints in {{-1, 0, 1}}, not bool"
        )));
    }
    let val: i64 = v
        .extract()
        .map_err(|_| PyTypeError::new_err(format!("{ctx} entries must be ints in {{-1, 0, 1}}")))?;
    if val != -1 && val != 0 && val != 1 {
        return Err(PyValueError::new_err(format!(
            "{ctx} values must be in {{-1, 0, 1}} (got {val})"
        )));
    }
    Ok(val as i8)
}

/// Unwrap an `eval_many` result envelope `{'factors': {...}, 'failed': int, 'failures': {...}}`
/// (`AF-139`).
///
/// Fails loudly with `ValueError` listing the failed factor keys whenever `failed > 0` or
/// `failures` is non-empty so broken factors are never silently dropped.
pub(crate) fn unwrap_eval_many_envelope<'py>(
    obj: &Bound<'py, PyAny>,
    ctx: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Ok(dict) = obj.cast::<PyDict>() else {
        return Ok(None);
    };
    let Some(inner_facs) = dict.get_item("factors")? else {
        return Ok(None);
    };
    let Ok(factors_dict) = inner_facs.cast::<PyDict>() else {
        return Ok(None);
    };

    let mut failed_keys: Vec<String> = Vec::new();
    if let Some(fails_obj) = dict.get_item("failures")?
        && !fails_obj.is_none()
    {
        if let Ok(fails_dict) = fails_obj.cast::<PyDict>() {
            for (k, _) in fails_dict.iter() {
                failed_keys.push(k.str()?.to_string());
            }
        } else if let Ok(keys_iter) = fails_obj.call_method0("keys") {
            for k in keys_iter.try_iter()? {
                failed_keys.push(k?.str()?.to_string());
            }
        }
    }
    failed_keys.sort();

    let failed_count: usize = dict
        .get_item("failed")?
        .filter(|v| !v.is_none())
        .and_then(|v| v.extract::<usize>().ok())
        .unwrap_or(failed_keys.len());

    if failed_count > 0 || !failed_keys.is_empty() {
        let eff_count = failed_count.max(failed_keys.len());
        let keys_desc = if failed_keys.is_empty() {
            "<unspecified>".to_string()
        } else {
            failed_keys.join(", ")
        };
        return Err(PyValueError::new_err(format!(
            "{ctx} received eval_many result with {eff_count} failed factor(s) [{keys_desc}]; \
             fix or filter failed factors before passing"
        )));
    }
    Ok(Some(factors_dict.clone()))
}

/// Parse `monotone_constraints` as either a name-keyed mapping (`dict[str, int]`) or
/// positional sequence (`list[int]` / `tuple[int, ...]`), validating all signs in `{-1, 0, 1}`
/// (`AF-133`).
#[allow(clippy::type_complexity)]
pub(crate) fn parse_monotone_constraints_arg(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<(
    Option<std::collections::BTreeMap<String, i8>>,
    Option<Vec<i8>>,
)> {
    let Some(val) = obj else {
        return Ok((None, None));
    };
    if val.is_none() {
        return Ok((None, None));
    }
    if let Ok(d) = val.cast::<PyDict>() {
        let mut map = std::collections::BTreeMap::new();
        for (k, v) in d.iter() {
            let ks: String = k
                .extract()
                .map_err(|_| PyTypeError::new_err("monotone_constraints dict keys must be str"))?;
            let sign = extract_monotone_sign(&v, &format!("monotone_constraints[{ks:?}]"))?;
            map.insert(ks, sign);
        }
        return Ok((Some(map), None));
    }
    if let Ok(items) = val.call_method0("items") {
        let mut map = std::collections::BTreeMap::new();
        for entry in items.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
            let ks: String = k.extract().map_err(|_| {
                PyTypeError::new_err("monotone_constraints mapping keys must be str")
            })?;
            let sign = extract_monotone_sign(&v, &format!("monotone_constraints[{ks:?}]"))?;
            map.insert(ks, sign);
        }
        return Ok((Some(map), None));
    }
    if val.is_instance_of::<PyString>()
        || val.is_instance_of::<PyBytes>()
        || val.is_instance_of::<PyBool>()
    {
        return Err(PyTypeError::new_err(
            "monotone_constraints must be a dict[str, int], sequence of ints in {-1, 0, 1}, or None",
        ));
    }
    if let Ok(iter) = val.try_iter() {
        let mut vec = Vec::new();
        for item in iter {
            let elem = item?;
            vec.push(extract_monotone_sign(&elem, "monotone_constraints")?);
        }
        return Ok((None, Some(vec)));
    }
    Err(PyTypeError::new_err(
        "monotone_constraints must be a dict[str, int], sequence of ints in {-1, 0, 1}, or None",
    ))
}

/// Parse `contract_multiplier` (`None | float | int | str | Mapping[str, float]`) into
/// `Option<alfars_lab::ContractMultiplierSpec>` (`AF-119`).
pub(crate) fn parse_contract_multiplier_arg(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<alfars_lab::ContractMultiplierSpec>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "contract_multiplier must be float, str, dict[str, float], or None, not bool",
        ));
    }
    if let Ok(s) = val.extract::<String>() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(PyValueError::new_err(
                "contract_multiplier field name must be non-empty",
            ));
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Field(
            trimmed.to_string(),
        )));
    }
    if let Ok(v) = val.extract::<f64>() {
        if !v.is_finite() || v <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "contract_multiplier scalar must be finite > 0.0 (got {v})"
            )));
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Scalar(v)));
    }
    if let Ok(d) = val.cast::<PyDict>() {
        if d.is_empty() {
            return Err(PyValueError::new_err(
                "contract_multiplier dict must be non-empty",
            ));
        }
        let mut map = std::collections::BTreeMap::new();
        for (k, v) in d.iter() {
            let ks: String = k
                .extract()
                .map_err(|_| PyTypeError::new_err("contract_multiplier dict keys must be str"))?;
            if ks.trim().is_empty() {
                return Err(PyValueError::new_err(
                    "contract_multiplier dict keys must be non-empty strings",
                ));
            }
            if v.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be float > 0.0, not bool"
                )));
            }
            let fv: f64 = v.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be a positive float"
                ))
            })?;
            if !fv.is_finite() || fv <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be finite > 0.0 (got {fv})"
                )));
            }
            map.insert(ks, fv);
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Map(map)));
    }
    if let Ok(items) = val.call_method0("items") {
        let mut map = std::collections::BTreeMap::new();
        for entry in items.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = entry?.extract()?;
            let ks: String = k.extract().map_err(|_| {
                PyTypeError::new_err("contract_multiplier mapping keys must be str")
            })?;
            if ks.trim().is_empty() {
                return Err(PyValueError::new_err(
                    "contract_multiplier mapping keys must be non-empty strings",
                ));
            }
            if v.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be float > 0.0, not bool"
                )));
            }
            let fv: f64 = v.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be a positive float"
                ))
            })?;
            if !fv.is_finite() || fv <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "contract_multiplier[{ks:?}] must be finite > 0.0 (got {fv})"
                )));
            }
            map.insert(ks, fv);
        }
        if map.is_empty() {
            return Err(PyValueError::new_err(
                "contract_multiplier mapping must be non-empty",
            ));
        }
        return Ok(Some(alfars_lab::ContractMultiplierSpec::Map(map)));
    }
    Err(PyTypeError::new_err(
        "contract_multiplier must be float, str, Mapping[str, float], or None",
    ))
}

/// Project `Option<ContractMultiplierSpec>` back to Python (`None | float | str | dict[str, float]`).
pub(crate) fn contract_multiplier_to_py(
    py: Python<'_>,
    spec: &Option<alfars_lab::ContractMultiplierSpec>,
) -> PyResult<Py<PyAny>> {
    match spec {
        None => Ok(py.None()),
        Some(alfars_lab::ContractMultiplierSpec::Scalar(v)) => {
            Ok(v.into_pyobject(py)?.into_any().unbind())
        }
        Some(alfars_lab::ContractMultiplierSpec::Field(s)) => {
            Ok(s.as_str().into_pyobject(py)?.into_any().unbind())
        }
        Some(alfars_lab::ContractMultiplierSpec::Map(map)) => {
            let d = PyDict::new(py);
            for (k, &v) in map {
                d.set_item(k, v)?;
            }
            Ok(d.into_any().unbind())
        }
    }
}

pub(super) fn parse_string_params_dict(
    dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<std::collections::BTreeMap<String, String>> {
    let mut out = std::collections::BTreeMap::new();
    let Some(d) = dict else {
        return Ok(out);
    };
    for (k, v) in d.iter() {
        let key = k.extract::<String>()?;
        let val = if key == "monotone_constraints"
            && !v.is_instance_of::<PyString>()
            && !v.is_instance_of::<PyBytes>()
            && !v.is_instance_of::<PyBool>()
            && v.cast::<PyDict>().is_err()
            && let Ok(iter) = v.try_iter()
        {
            let mut parts: Vec<String> = Vec::new();
            for item in iter {
                let elem = item?;
                let sign = extract_monotone_sign(&elem, "lgbm_params['monotone_constraints']")?;
                parts.push(sign.to_string());
            }
            parts.join(",")
        } else if let Ok(b) = v.extract::<bool>() {
            if b { "true" } else { "false" }.to_string()
        } else if let Ok(i) = v.extract::<i64>() {
            i.to_string()
        } else if let Ok(f) = v.extract::<f64>() {
            f.to_string()
        } else if let Ok(s) = v.extract::<String>() {
            s
        } else {
            return Err(PyTypeError::new_err(format!(
                "lgbm_params[{key:?}] must be bool, int, float, or str"
            )));
        };
        out.insert(key, val);
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
pub(super) fn extract_signal_matrix(
    signal: &Bound<'_, PyAny>,
    fn_name: &str,
) -> PyResult<(
    Vec<alfars_core::time::TradingDate>,
    Vec<alfars_core::ids::InstrumentId>,
    Vec<f64>,
    Vec<bool>,
    Option<Vec<bool>>,
    u8,
)> {
    if let Ok(preview) = signal.extract::<PyRef<'_, PyStratPreview>>() {
        let s = &preview.inner.signal;
        let mask: Vec<bool> = s.missing.iter().map(Option::is_none).collect();
        let outside: Vec<bool> = s
            .missing
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            s.rows.clone(),
            s.instruments.clone(),
            s.values.clone(),
            mask,
            Some(outside),
            preview.inner.lag_sessions,
        ))
    } else if let Ok(lgbm) = signal.extract::<PyRef<'_, PyStratLgbmResearch>>() {
        let s = &lgbm.inner.baseline().signal;
        let vals = lgbm.inner.values().to_vec();
        let miss = lgbm.inner.missing();
        let mask: Vec<bool> = vals
            .iter()
            .zip(miss)
            .map(|(v, m)| m.is_none() && v.is_finite())
            .collect();
        let outside: Vec<bool> = miss
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            s.rows.clone(),
            s.instruments.clone(),
            vals,
            mask,
            Some(outside),
            lgbm.inner.baseline().lag_sessions,
        ))
    } else if let Ok(linear) = signal.extract::<PyRef<'_, PyStratLinearResearch>>() {
        let s = &linear.inner.baseline().signal;
        let vals = linear.inner.values().to_vec();
        let miss = linear.inner.missing();
        let mask: Vec<bool> = vals
            .iter()
            .zip(miss)
            .map(|(v, m)| m.is_none() && v.is_finite())
            .collect();
        let outside: Vec<bool> = miss
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            s.rows.clone(),
            s.instruments.clone(),
            vals,
            mask,
            Some(outside),
            linear.inner.baseline().lag_sessions,
        ))
    } else if let Ok(online) = signal.extract::<PyRef<'_, PyOnlineExpertResult>>() {
        let vals = online.inner.values().to_vec();
        let miss = online.inner.missing();
        let mask: Vec<bool> = vals
            .iter()
            .zip(miss)
            .map(|(v, m)| m.is_none() && v.is_finite())
            .collect();
        let outside: Vec<bool> = miss
            .iter()
            .map(|m| {
                matches!(
                    m,
                    Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
                )
            })
            .collect();
        Ok((
            online.inner.dates().to_vec(),
            online.inner.instruments().to_vec(),
            vals,
            mask,
            Some(outside),
            online.inner.baseline().lag_sessions,
        ))
    } else if let Ok(factor) = signal.extract::<PyRef<'_, PyFactor>>() {
        let panel = factor.inner.panel();
        let mut vals = Vec::with_capacity(panel.values.len());
        let mut mask = Vec::with_capacity(panel.values.len());
        let mut outside = Vec::with_capacity(panel.values.len());
        for (v, m) in panel.values.iter().zip(&panel.missing) {
            outside.push(matches!(
                m,
                Some(alfars_contracts::market::missing::MissingReason::NotInUniverse)
            ));
            match (v, m) {
                (Some(x), None) if x.is_finite() => {
                    vals.push(*x);
                    mask.push(true);
                }
                _ => {
                    vals.push(f64::NAN);
                    mask.push(false);
                }
            }
        }
        Ok((
            factor.inner.dates().to_vec(),
            factor.inner.instruments().to_vec(),
            vals,
            mask,
            Some(outside),
            factor.inner.lag_sessions(),
        ))
    } else {
        Err(PyTypeError::new_err(format!(
            "{fn_name} expects a Factor, StratPreview, StratLgbmResearch, StratLinearResearch, or OnlineExpertResult"
        )))
    }
}

pub(super) fn quantile_report_to_py_dict(
    py: Python<'_>,
    report: &alfars_lab::t2_weights::QuantileBacktestReport,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("n_dates_total", report.n_dates_total)?;
    dict.set_item("n_instruments", report.n_instruments)?;
    dict.set_item("window_full", report.window_full.to_vec())?;
    dict.set_item("window_active", report.window_active.to_vec())?;
    dict.set_item("effective_warmup", report.effective_warmup)?;
    dict.set_item("groups", report.groups)?;
    dict.set_item("ic_horizon", report.ic_horizon)?;
    dict.set_item("ic_only", report.ic_only)?;
    dict.set_item("execution", &report.execution)?;
    dict.set_item("turnover_convention", &report.turnover_convention)?;
    dict.set_item("coverage", serde_to_py_dict(py, &report.coverage)?)?;
    dict.set_item("timings", serde_to_py_dict(py, &report.timings)?)?;
    dict.set_item("budget", serde_to_py_dict(py, &report.budget)?)?;
    let deciles_dict = PyDict::new(py);
    for (label, summary) in &report.deciles {
        deciles_dict.set_item(label, serde_to_py_dict(py, summary)?)?;
    }
    dict.set_item("deciles", &deciles_dict)?;
    dict.set_item("quantiles", &deciles_dict)?;
    let deciles_gross_dict = PyDict::new(py);
    for (label, summary) in &report.deciles_gross {
        deciles_gross_dict.set_item(label, serde_to_py_dict(py, summary)?)?;
    }
    dict.set_item("deciles_gross", deciles_gross_dict)?;
    dict.set_item("ew_gross", serde_to_py_dict(py, &report.ew_gross)?)?;
    dict.set_item(
        "decile_geometry",
        serde_to_py_dict(py, &report.decile_geometry)?,
    )?;
    dict.set_item(
        "top_minus_bottom_net",
        serde_to_py_dict(py, &report.top_minus_bottom_net)?,
    )?;
    dict.set_item(
        "top_minus_bottom_gross",
        serde_to_py_dict(py, &report.top_minus_bottom_gross)?,
    )?;
    if let Some(ref rev_net) = report.bottom_minus_top_net {
        dict.set_item("bottom_minus_top_net", serde_to_py_dict(py, rev_net)?)?;
    }
    if let Some(ref rev_gross) = report.bottom_minus_top_gross {
        dict.set_item("bottom_minus_top_gross", serde_to_py_dict(py, rev_gross)?)?;
    }
    if let Some(ref causal) = report.causal_summary {
        dict.set_item("causal_summary", serde_to_py_dict(py, causal)?)?;
    }
    dict.set_item("rank_ic_open", serde_to_py_dict(py, &report.rank_ic_open)?)?;
    dict.set_item("rank_ic_vwap", serde_to_py_dict(py, &report.rank_ic_vwap)?)?;
    dict.set_item(
        "rank_ic_close",
        serde_to_py_dict(py, &report.rank_ic_close)?,
    )?;
    dict.set_item(
        "rank_autocorr",
        serde_to_py_dict(py, &report.rank_autocorr)?,
    )?;
    if let Some(ref decay) = report.ic_decay {
        let decay_dict = PyDict::new(py);
        for (&h, entry) in decay {
            let item = PyDict::new(py);
            item.set_item("horizon", entry.horizon)?;
            item.set_item("open", serde_to_py_dict(py, &entry.open)?)?;
            item.set_item("vwap", serde_to_py_dict(py, &entry.vwap)?)?;
            item.set_item("close", serde_to_py_dict(py, &entry.close)?)?;
            decay_dict.set_item(h, item)?;
        }
        dict.set_item("ic_decay", decay_dict)?;
    }
    if let Some(ref series_dates) = report.series_dates {
        dict.set_item("series_dates", series_dates)?;
    }
    Ok(dict.into_any().unbind())
}

pub(super) fn parse_explicit_sizing(s: &str) -> PyResult<alfars_lab::t2_weights::ExplicitSizing> {
    match s {
        "booksize" => Ok(alfars_lab::t2_weights::ExplicitSizing::Booksize),
        "nav" => Ok(alfars_lab::t2_weights::ExplicitSizing::Nav),
        other => Err(PyValueError::new_err(format!(
            "unknown sizing {other:?} (expected 'booksize' or 'nav')"
        ))),
    }
}

pub(super) fn parse_limit_rule(s: &str) -> PyResult<alfars_executor::LimitRule> {
    alfars_executor::LimitRule::parse(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown limit_rule {s:?} (expected 'auto', 'columns_only', 'cn_cb_pit', 'cn_ashare_pit', or 'none')"
        ))
    })
}

pub(super) fn parse_slippage_model(
    model: &str,
    impact_bps: f64,
    adv_floor: f64,
) -> PyResult<alfars_executor::NavSlippageModel> {
    match model {
        "flat" => Ok(alfars_executor::NavSlippageModel::Flat),
        "sqrt_impact" => {
            if !impact_bps.is_finite() || impact_bps < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "impact_bps must be finite >= 0 (got {impact_bps})"
                )));
            }
            if !adv_floor.is_finite() || adv_floor <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "adv_floor must be finite > 0 (got {adv_floor})"
                )));
            }
            Ok(alfars_executor::NavSlippageModel::SqrtImpact {
                impact_bps,
                adv_floor,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown slippage_model {other:?} (expected 'flat' or 'sqrt_impact')"
        ))),
    }
}

pub(super) fn explicit_report_to_py_dict(
    py: Python<'_>,
    report: &alfars_lab::t2_weights::ExplicitWeightsReport,
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "dates",
        report.dates.iter().map(fmt_trading_day).collect::<Vec<_>>(),
    )?;
    dict.set_item("returns", report.returns.clone())?;
    dict.set_item("nav", report.nav.clone())?;
    dict.set_item("pnl", report.pnl.clone())?;
    dict.set_item("turnover", report.turnover.clone())?;
    dict.set_item("summary", serde_to_py_dict(py, &report.summary)?)?;
    dict.set_item("cache_hit", report.cache_hit)?;
    dict.set_item("turnover_convention", &report.turnover_convention)?;
    if let Some(ref cost) = report.cost {
        dict.set_item("cost", cost.clone())?;
    }
    if let Some(ref n_hold) = report.n_holdings {
        dict.set_item("n_holdings", n_hold.clone())?;
    }
    if let Some(ref cash_r) = report.cash_ratio {
        dict.set_item("cash_ratio", cash_r.clone())?;
    }
    Ok(dict.into_any().unbind())
}

pub(super) fn resolve_backtest_window(
    dates: &[TradingDate],
    window: Option<&(String, String)>,
    research_cutoff: Timestamp,
) -> PyResult<Option<(usize, usize)>> {
    let Some((start_s, end_s)) = window else {
        return Ok(None);
    };
    let start_d = alfars_lab::scheduler::parse_date(start_s)
        .map_err(|e| PyValueError::new_err(format!("window[0]: {e:?}")))?;
    let end_d = alfars_lab::scheduler::parse_date(end_s)
        .map_err(|e| PyValueError::new_err(format!("window[1]: {e:?}")))?;
    if start_d > end_d {
        return Err(PyValueError::new_err(format!(
            "window start ({start_s}) must be <= end ({end_s})"
        )));
    }
    let end_micros = u64::from(end_d.days())
        .checked_mul(86_400_000_000)
        .ok_or_else(|| PyValueError::new_err("window end date overflow"))?;
    if end_micros >= research_cutoff.micros() {
        return Err(LookaheadError::new_err(format!(
            "backtest window end {end_s} exceeds research cutoff"
        )));
    }
    let start_td = TradingDate::from(start_d);
    let end_td = TradingDate::from(end_d);
    let i0 = dates.iter().position(|&d| d >= start_td);
    let i1 = dates.iter().rposition(|&d| d <= end_td);
    match (i0, i1) {
        (Some(a), Some(b)) if b > a => Ok(Some((a, b))),
        _ => Err(PyValueError::new_err(format!(
            "backtest window ({start_s}, {end_s}) contains fewer than 2 trading dates"
        ))),
    }
}

pub(super) fn extract_initial_weights(
    obj: &Bound<'_, PyAny>,
    symbols: &[String],
    unknown_initial_policy: &str,
) -> PyResult<Vec<f64>> {
    if unknown_initial_policy != "error" && unknown_initial_policy != "ignore" {
        return Err(PyValueError::new_err(format!(
            "unknown_initial_policy must be 'error' or 'ignore' (got {unknown_initial_policy:?})"
        )));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let sym_idx: std::collections::HashMap<&str, usize> = symbols
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let mut weights = vec![0.0_f64; symbols.len()];
        let mut unknown: Vec<String> = Vec::new();
        for (k, v) in dict.iter() {
            let ks: String = k.extract()?;
            let val: f64 = v.extract()?;
            if !val.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "initial_weights[{ks:?}] must be finite (got {val})"
                )));
            }
            if let Some(&idx) = sym_idx.get(ks.trim()) {
                if let Some(slot) = weights.get_mut(idx) {
                    *slot = val;
                }
            } else if val.abs() > 1e-12 {
                unknown.push(format!("{ks}={val:.6}"));
            }
        }
        if !unknown.is_empty() && unknown_initial_policy == "error" {
            unknown.sort();
            return Err(PyValueError::new_err(format!(
                "initial_weights contains non-zero weight(s) for unknown symbol(s) not in optimizer axis: {} (pass unknown_initial_policy='ignore' to drop them)",
                unknown.join(", ")
            )));
        }
        return Ok(weights);
    }
    let raw = extract_1d_f64(obj, "initial_weights")?;
    // AF-057: all public Python surfaces (Factor.symbols, OptResult.symbols/values,
    // panel['codes']) expose symbols in canonical lexicographical order. Remap
    // positional weight vectors from canonical sorted order into `symbols`'s internal
    // order so `initial_weights=opt.values[-2]` matches `initial_weights=opt.weights_at(...)`.
    if raw.len() == symbols.len() && symbols.windows(2).any(|w| matches!(w, [a, b] if a > b)) {
        let mut order: Vec<usize> = (0..symbols.len()).collect();
        order.sort_by(|&a, &b| symbols.get(a).cmp(&symbols.get(b)));
        let mut remapped = vec![0.0_f64; symbols.len()];
        for (&internal_idx, &w) in order.iter().zip(raw.iter()) {
            if let Some(slot) = remapped.get_mut(internal_idx) {
                *slot = w;
            }
        }
        return Ok(remapped);
    }
    Ok(raw)
}

pub(super) fn parse_py_date_like(obj: &Bound<'_, PyAny>, arg: &str) -> PyResult<Date> {
    let py = obj.py();
    let dt_mod = py.import("datetime")?;
    let datetime_cls = dt_mod.getattr("datetime")?;
    let date_cls = dt_mod.getattr("date")?;
    if obj.is_instance(&datetime_cls)? {
        return Err(PyTypeError::new_err(format!(
            "{arg}: datetime is not accepted here (date-only semantics) — pass date, int YYYYMMDD, or 'YYYY-MM-DD'"
        )));
    }
    if obj.is_instance(&date_cls)? {
        let iso: String = obj.call_method0("isoformat")?.extract()?;
        return alfars_lab::scheduler::parse_date(&iso)
            .map_err(|e| PyValueError::new_err(format!("{arg}: {e:?}")));
    }
    if obj.is_instance_of::<pyo3::types::PyBool>() {
        return Err(PyTypeError::new_err(format!("{arg}: bool is not a date")));
    }
    if let Ok(iv) = obj.extract::<i64>() {
        if !(10_000_000..=99_999_999).contains(&iv) {
            return Err(PyValueError::new_err(format!(
                "{arg}: int dates are YYYYMMDD (got {iv})"
            )));
        }
        let s = format!("{:04}-{:02}-{:02}", iv / 10_000, (iv / 100) % 100, iv % 100);
        return alfars_lab::scheduler::parse_date(&s)
            .map_err(|e| PyValueError::new_err(format!("{arg}: {e:?}")));
    }
    if let Ok(s) = obj.extract::<String>() {
        let trimmed = s.trim();
        let norm = if trimmed.len() == 8 && trimmed.bytes().all(|b| b.is_ascii_digit()) {
            format!(
                "{}-{}-{}",
                trimmed.get(0..4).unwrap_or_default(),
                trimmed.get(4..6).unwrap_or_default(),
                trimmed.get(6..8).unwrap_or_default()
            )
        } else {
            trimmed.to_string()
        };
        return alfars_lab::scheduler::parse_date(&norm)
            .map_err(|e| PyValueError::new_err(format!("{arg}: {e:?}")));
    }
    Err(PyTypeError::new_err(format!(
        "{arg}: expected date | int(YYYYMMDD) | str('YYYY-MM-DD')"
    )))
}

pub(super) fn extract_1d_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D float array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<f32>>() {
        return Ok(arr.as_array().iter().map(|&v| f64::from(v)).collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        return Ok(arr.as_array().iter().map(|&v| v as f64).collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        return Ok(arr.as_array().iter().map(|&v| f64::from(v)).collect());
    }
    if let Ok(v) = obj.extract::<Vec<f64>>() {
        return Ok(v);
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D float array or sequence"
    )))
}

pub(super) fn extract_1d_u64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D non-negative integer array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<u64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<u32>>() {
        return Ok(arr.as_array().iter().map(|&v| u64::from(v)).collect());
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        let view = arr.as_array();
        let mut out = Vec::with_capacity(view.len());
        for &v in view.iter() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} entries must be non-negative integers, got {v}"
                )));
            }
            out.push(v as u64);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        let view = arr.as_array();
        let mut out = Vec::with_capacity(view.len());
        for &v in view.iter() {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} entries must be non-negative integers, got {v}"
                )));
            }
            out.push(v as u64);
        }
        return Ok(out);
    }
    if let Ok(iter) = obj.try_iter() {
        let mut out = Vec::new();
        for item in iter {
            let item = item?;
            if item.is_instance_of::<PyBool>() || item.cast::<PyInt>().is_err() {
                return Err(PyTypeError::new_err(format!(
                    "{name} entries must be non-negative integers"
                )));
            }
            let val: u64 = item.extract().map_err(|_| {
                PyValueError::new_err(format!("{name} entries must be non-negative u64 integers"))
            })?;
            out.push(val);
        }
        return Ok(out);
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D non-negative integer array or sequence"
    )))
}

pub(super) fn extract_1d_i64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<i64>> {
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i64>>() {
        Ok(arr.as_slice()?.to_vec())
    } else if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<i32>>() {
        Ok(arr.as_slice()?.iter().map(|&v| i64::from(v)).collect())
    } else if let Ok(v) = obj.extract::<Vec<i64>>() {
        Ok(v)
    } else {
        Err(PyTypeError::new_err(format!(
            "{name} must be a 1D integer array or sequence"
        )))
    }
}

fn is_bool_like(elem: &Bound<'_, PyAny>) -> bool {
    if elem.is_instance_of::<PyBool>() {
        return true;
    }
    elem.get_type()
        .name()
        .is_ok_and(|n| matches!(n.to_str(), Ok("bool_" | "bool")))
}

pub(super) fn extract_1d_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<bool>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 1D boolean array or sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<bool>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|v| v.extract::<usize>())
        && ndim != 1
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 1D boolean array or sequence (got {ndim}D)"
        )));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a 1D boolean array or sequence"))
    })?;
    let mut out = Vec::new();
    for item in iter {
        let elem = item?;
        if !is_bool_like(&elem) {
            return Err(PyTypeError::new_err(format!(
                "{name} entries must be booleans"
            )));
        }
        out.push(elem.extract::<bool>()?);
    }
    Ok(out)
}

pub(super) fn extract_2d_f64(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, Vec<f64>)> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 2D float array or nested sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<f64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().copied().collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<f32>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().map(|&v| f64::from(v)).collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<i64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().map(|&v| v as f64).collect()));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<i32>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().map(|&v| f64::from(v)).collect()));
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|v| v.extract::<usize>())
        && ndim != 2
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 2D float array or nested sequence (got {ndim}D)"
        )));
    }
    let outer = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 2D float array or nested sequence"
        ))
    })?;
    let mut rows = 0usize;
    let mut cols: Option<usize> = None;
    let mut flat = Vec::new();
    for (r_idx, row_item) in outer.enumerate() {
        let row_obj = row_item?;
        if row_obj.is_instance_of::<PyString>() || row_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "{name}[{r_idx}] must be a numeric sequence"
            )));
        }
        let inner = row_obj.try_iter().map_err(|_| {
            PyValueError::new_err(format!(
                "{name} must be a 2D float array or nested sequence"
            ))
        })?;
        let mut row_len = 0usize;
        for elem_item in inner {
            let elem = elem_item?;
            if elem.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "{name} entries must be floats, not bool"
                )));
            }
            let val: f64 = elem.extract().map_err(|_| {
                PyTypeError::new_err(format!("{name} entries must be numeric floats"))
            })?;
            flat.push(val);
            row_len += 1;
        }
        match cols {
            None => cols = Some(row_len),
            Some(expected) if expected != row_len => {
                return Err(PyValueError::new_err(format!(
                    "{name} has ragged row {r_idx}: length {row_len} != expected {expected}"
                )));
            }
            Some(_) => {}
        }
        rows += 1;
    }
    Ok((rows, cols.unwrap_or(0), flat))
}

pub(super) fn extract_2d_bool(
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(usize, usize, Vec<bool>)> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a 2D boolean array or nested sequence"
        )));
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray2<bool>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        return Ok((rows, cols, view.iter().copied().collect()));
    }
    if let Ok(ndim) = obj.getattr("ndim").and_then(|v| v.extract::<usize>())
        && ndim != 2
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be a 2D boolean array or nested sequence (got {ndim}D)"
        )));
    }
    let outer = obj.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a 2D boolean array or nested sequence"
        ))
    })?;
    let mut rows = 0usize;
    let mut cols: Option<usize> = None;
    let mut flat = Vec::new();
    for (r_idx, row_item) in outer.enumerate() {
        let row_obj = row_item?;
        if row_obj.is_instance_of::<PyString>() || row_obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(format!(
                "{name}[{r_idx}] must be a boolean sequence"
            )));
        }
        let inner = row_obj.try_iter().map_err(|_| {
            PyValueError::new_err(format!(
                "{name} must be a 2D boolean array or nested sequence"
            ))
        })?;
        let mut row_len = 0usize;
        for elem_item in inner {
            let elem = elem_item?;
            if !is_bool_like(&elem) {
                return Err(PyTypeError::new_err(format!(
                    "{name} entries must be booleans"
                )));
            }
            flat.push(elem.extract::<bool>()?);
            row_len += 1;
        }
        match cols {
            None => cols = Some(row_len),
            Some(expected) if expected != row_len => {
                return Err(PyValueError::new_err(format!(
                    "{name} has ragged row {r_idx}: length {row_len} != expected {expected}"
                )));
            }
            Some(_) => {}
        }
        rows += 1;
    }
    Ok((rows, cols.unwrap_or(0), flat))
}

pub(crate) fn extract_factor_lagged_plane(
    factor: PyRef<'_, PyFactor>,
    name: String,
) -> alfars_lab::research_opt::LaggedPlaneInput {
    let panel = factor.inner.panel();
    let values: Vec<f64> = panel
        .values
        .iter()
        .zip(&panel.missing)
        .map(|(v, m)| match (v, m) {
            (Some(x), None) if x.is_finite() => *x,
            _ => f64::NAN,
        })
        .collect();
    alfars_lab::research_opt::LaggedPlaneInput {
        name,
        dates: factor.inner.dates().to_vec(),
        instruments: factor.inner.instruments().to_vec(),
        values,
        lag_sessions: factor.inner.lag_sessions(),
    }
}

/// Sentinel wrapper allowing PyO3 methods to distinguish an omitted optional
/// parameter from an explicitly passed `None` (replaces Python's `_UNSET`).
#[derive(Debug, Clone)]
pub(crate) enum OptArg<T> {
    Unset,
    Set(T),
}

impl<'a, 'py, T> pyo3::FromPyObject<'a, 'py> for OptArg<T>
where
    T: pyo3::FromPyObject<'a, 'py>,
    PyErr: From<T::Error>,
{
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        if obj.is_instance_of::<pyo3::types::PyEllipsis>() {
            return Ok(Self::Unset);
        }
        Ok(Self::Set(T::extract(obj).map_err(PyErr::from)?))
    }
}

/// Expand leading `~` / `~/` using `$HOME`, matching Python `Path.expanduser()`
/// without canonicalizing or resolving symlinks.
pub(crate) fn expand_tilde(path: std::path::PathBuf) -> std::path::PathBuf {
    if let Some(s) = path.to_str() {
        if let Some(rest) = s.strip_prefix("~/")
            && let Ok(home) = std::env::var("HOME")
        {
            return std::path::PathBuf::from(home).join(rest);
        }
        if s == "~"
            && let Ok(home) = std::env::var("HOME")
        {
            return std::path::PathBuf::from(home);
        }
    }
    path
}

pub(crate) fn naive_date_to_temporal(d: chrono::NaiveDate) -> PyResult<Date> {
    use chrono::Datelike;
    Date::from_civil(d.year(), d.month() as u8, d.day() as u8)
        .ok_or_else(|| PyValueError::new_err(format!("date out of range: {d}")))
}

pub(crate) fn parse_window_pair(
    window: &Bound<'_, PyAny>,
    arg: &str,
) -> PyResult<(chrono::NaiveDate, chrono::NaiveDate)> {
    let items: Vec<Bound<'_, PyAny>> = window.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let [first, second] = items.as_slice() else {
        return Err(PyValueError::new_err(format!(
            "{arg} must be a (start, end) pair"
        )));
    };
    let s = normalize_naive_date(first, &format!("{arg}[0]"))?;
    let e = normalize_naive_date(second, &format!("{arg}[1]"))?;
    Ok((s, e))
}

/// Normalize a `date | int(YYYYMMDD) | str | datetime` point-in-time argument
/// into a UTC `Timestamp` (matches `OptNS._normalize_at_timestamp`).
pub(crate) fn normalize_at_timestamp(value: &Bound<'_, PyAny>, arg: &str) -> PyResult<Timestamp> {
    if value.is_instance_of::<PyDateTime>() {
        let tzinfo = value.getattr("tzinfo")?;
        if tzinfo.is_none() {
            let utc = pyo3::types::PyModule::import(value.py(), "datetime")?.getattr("UTC")?;
            let kwargs = PyDict::new(value.py());
            kwargs.set_item("tzinfo", utc)?;
            let aware = value.call_method("replace", (), Some(&kwargs))?;
            return ts_from_py(&aware);
        }
        return ts_from_py(value);
    }
    let d = normalize_naive_date(value, arg)?;
    let td = naive_date_to_temporal(d)?;
    let micros = u64::from(td.days())
        .checked_mul(86_400_000_000)
        .ok_or_else(|| PyValueError::new_err(format!("{arg}: timestamp overflow")))?;
    Ok(Timestamp::from_micros(micros))
}

/// Strict date-only normalization exposed for Python callers (`alfars._core._normalize_date`).
#[pyfunction]
#[pyo3(signature = (value, *, arg="day"))]
pub(crate) fn _normalize_date<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    arg: &str,
) -> PyResult<Bound<'py, PyDate>> {
    use chrono::Datelike;
    let d = normalize_naive_date(value, arg)?;
    PyDate::new(py, d.year(), d.month() as u8, d.day() as u8)
}

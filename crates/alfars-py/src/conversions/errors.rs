//! Error mapping, argument validation, `OptArg`, and filesystem path helpers.

use pyo3::exceptions::{
    PyKeyError, PyMemoryError, PyNotImplementedError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt};

use alfars_lab::{ErrorDisposition, GateKind, GateVerdict, LabError};

use crate::{AlfarsError, LookaheadError};

pub(crate) fn gate_kind_name(kind: &GateKind) -> &'static str {
    match kind {
        GateKind::SubmitGate => "SubmitGate",
        GateKind::PreFlight => "PreFlight",
        GateKind::ChannelSmoke => "ChannelSmoke",
        GateKind::ParamConsistency => "ParamConsistency",
        GateKind::CapacityMatch => "CapacityMatch",
        GateKind::PreMarketSummary => "PreMarketSummary",
    }
}

pub(crate) fn gate_kind_from_str(s: &str) -> PyResult<GateKind> {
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

pub(crate) fn disposition_from_str(s: &str) -> PyResult<ErrorDisposition> {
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

pub(crate) fn verdict_str(v: &GateVerdict) -> String {
    match v {
        GateVerdict::Pass => "Pass".to_string(),
        GateVerdict::Block { reason } => format!("Block:{reason}"),
        GateVerdict::Warn { message } => format!("Warn:{message}"),
    }
}

pub(crate) fn distributed_py_err(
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
    Python::attach(|py| match error.value(py).setattr("code", code.as_str()) {
        Ok(()) => error,
        Err(attribute_error) => attribute_error,
    })
}

pub(crate) fn lab_err(e: impl Into<LabError>) -> PyErr {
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
        LabError::Strat(alfars_strat::StratError::FeatureDisabled { feature, hint }) => {
            PyRuntimeError::new_err(format!("optional feature `{feature}` is disabled: {hint}"))
        }
        LabError::Strat(error) => PyRuntimeError::new_err(format!("{error:?}")),
        LabError::Portfolio { kind, detail } => match kind {
            alfars_lab::LabPortfolioErrorKind::InvalidRequest => PyValueError::new_err(detail),
            alfars_lab::LabPortfolioErrorKind::UnsupportedFormat => {
                PyValueError::new_err(format!("unsupported Portfolio format {detail}"))
            }
            alfars_lab::LabPortfolioErrorKind::MissingOwner => PyKeyError::new_err(detail),
            alfars_lab::LabPortfolioErrorKind::UnsupportedCapability => {
                PyNotImplementedError::new_err(detail)
            }
            alfars_lab::LabPortfolioErrorKind::ResourceLimit => PyMemoryError::new_err(detail),
            alfars_lab::LabPortfolioErrorKind::OwnerConflict
            | alfars_lab::LabPortfolioErrorKind::Internal => PyRuntimeError::new_err(detail),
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

pub(crate) fn positive_usize_arg(name: &str, value: &Bound<'_, PyAny>) -> PyResult<usize> {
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

pub(crate) fn positive_u64_arg(name: &str, value: &Bound<'_, PyAny>) -> PyResult<u64> {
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

pub(crate) fn nonnegative_u64_arg(name: &str, value: &Bound<'_, PyAny>) -> PyResult<u64> {
    if value.is_instance_of::<PyBool>() || value.cast::<PyInt>().is_err() || value.lt(0_i32)? {
        return Err(PyValueError::new_err(format!(
            "{name} must be a non-negative integer"
        )));
    }
    value
        .extract::<u64>()
        .map_err(|_| PyMemoryError::new_err(format!("{name} cannot fit the byte-count width")))
}

pub(crate) fn core_portfolio_err(error: alfars_portfolio::PortfolioError) -> PyErr {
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

pub(crate) fn exec_err_to_py(error: alfars_executor::ExecError) -> PyErr {
    match error {
        alfars_executor::ExecError::CutoffViolation => {
            LookaheadError::new_err("execution date exceeds research cutoff")
        }
        alfars_executor::ExecError::ResourceLimit(detail) => PyMemoryError::new_err(detail),
        alfars_executor::ExecError::Venue => PyRuntimeError::new_err("venue error"),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn learn_err_to_py(error: alfars_learn::LearnError) -> PyErr {
    match error {
        alfars_learn::LearnError::InvalidInput { detail } => PyValueError::new_err(detail),
        alfars_learn::LearnError::FeatureDisabled { feature, hint } => {
            PyRuntimeError::new_err(format!("optional feature `{feature}` is disabled: {hint}"))
        }
        alfars_learn::LearnError::ResourceLimit { requested, limit } => PyMemoryError::new_err(
            format!("learn resource limit exceeded: {requested} > {limit}"),
        ),
        alfars_learn::LearnError::Model { detail }
        | alfars_learn::LearnError::Internal { detail } => PyRuntimeError::new_err(detail),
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

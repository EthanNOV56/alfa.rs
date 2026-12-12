//! `alfars-py` — dedicated L4 Python/PyO3 extension surface (`alfars._core`).

#![deny(unsafe_code)]
#![deny(unreachable_pub)]
#![cfg_attr(
    not(test),
    deny(
        unused_crate_dependencies,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

mod arrow_bridge;
mod audit;
mod cluster_warehouse;
mod conversions;
mod data_env;
mod dataspec;
mod declarative_warehouse;
mod diag;
mod executor;
mod factor;
mod governance;
mod lab;
mod lab_backtest;
mod lab_direct;
mod lab_quantiles;
mod mine;
mod ns;
mod opt;
mod opt_spec;
mod pipeline;
mod portfolio;
mod reports;
mod strat;
mod trial_ledger;
mod warehouse;

use audit::{
    PyExecutionReconcileReport, PyFill, reconcile_plan_fills, replay_coordination_audit,
    verify_audit_wal,
};
use cluster_warehouse::{
    PyDistributedTaskLimits, PyFactorResearchProfile, PyMiningWave, PyMiningWaveSpec,
    PyResearchWorkerDrainReceipt, PyResearchWorkerSession,
};
use conversions::_normalize_date;
use data_env::{PyDataEnv, PyDataSource};
use dataspec::{
    _resolve_source_files, PyAsofJoin, PyDataSpec, PyDateAsofJoin, PyEventAggJoin,
    PyEventCountJoin, PyEventStateJoin, PyEventTriggerJoin, PyForeignAsset, PyFundamentalAsofJoin,
    PyFuturesRollJoin, PyIntervalJoin, PyIntradayRollupJoin, PyOptionSurfaceJoin, PySessionClock,
    PyStaticJoin, PyTableJoin, PyTableSource, PyUniverseSpec,
};
use declarative_warehouse::{
    PyDeclarativeFactorBatchReport, PyDeclarativeFactorHistory, PyDeclarativeFactorPage,
    PyDeclarativeFactorRecord, PyFactorBoardServer, PyFactorCandidate, PyFactorReservation,
    PyFactorWarehouse, PyFactorWarehouseConfig,
};
use diag::{evaluate_multiple_testing, evaluate_rank_ic};
use executor::{evaluate_t1_nav, simulate_nav_backtest};
use factor::PyFactor;
use governance::{
    PyDeploymentRecord, PyGateReport, PyGateRequest, PyIncidentProtocol, PyPreflightCheck,
    PyReleasePlan, PyTelemetryEvent, PyWatchdogReport,
};
use lab::PyLab;
use mine::{
    PyMineConfig, PyMineRecommendations, plan_mine_allocation, run_gp_mine, validate_mine_grammar,
};
use ns::{PyFactorCorrMatrix, PyOnlineExpertResult, PyRemoteHttpBackend};
use opt::{
    PyClarabelSolverDeclaration, PyDailyStyleDeclaration, PyDailyStyleReport,
    PyExposurePreprocessDeclaration, PyLedoitWolfDeclaration, PyPureStylePortfolioReport,
    estimate_covariance, solve_kkt,
};
use opt_spec::{PyBookSpec, PyOptResult};
use pipeline::{
    PyBlendSpec, PyLgbmSpec, PyLinearSpec, PyLivePrediction, PyOnlineExpertSpec, PyPipeline,
    PyPipelineComparison, PyPipelineRun, PyPseudoProdResult, PyTruncationAuditReport,
};
use portfolio::{blend_sleeves, plan_portfolio_rebalance};
use reports::{
    PyBacktestComparison, PyBacktestResult, PyBacktestSpec, PyEpochView, PyExecutionSpec,
    PyQuantileReport, PyQuantileReportCollection, PyTearsheet,
};
use strat::{PyStratLgbmResearch, PyStratLinearResearch, PyStratPreview};
use trial_ledger::{PyFactorLedgerReport, PyStrategyLedgerReport, PyTrialLedgerConfig};
use warehouse::{promote_warehouse_closure, sweep_warehouse_blobs, verify_artifact_closure};

pyo3::create_exception!(alfars, AlfarsError, PyRuntimeError, "alfars error root");
pyo3::create_exception!(
    alfars,
    LookaheadError,
    AlfarsError,
    "query point beyond the lane's visibility bound (fail-closed, never clamped)"
);

pub fn register(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDailyStyleDeclaration>()?;
    m.add_class::<PyDailyStyleReport>()?;
    m.add_class::<PyPureStylePortfolioReport>()?;
    m.add_class::<PyLab>()?;
    m.add_class::<PyGateRequest>()?;
    m.add_class::<PyGateReport>()?;
    m.add_class::<PyPreflightCheck>()?;
    m.add_class::<PyReleasePlan>()?;
    m.add_class::<PyDeploymentRecord>()?;
    m.add_class::<PyWatchdogReport>()?;
    m.add_class::<PyTelemetryEvent>()?;
    m.add_class::<PyIncidentProtocol>()?;
    m.add_class::<PyFactorCandidate>()?;
    m.add_class::<PyFactorReservation>()?;
    m.add_class::<PyFactorResearchProfile>()?;
    m.add_class::<PyDistributedTaskLimits>()?;
    m.add_class::<PyMiningWaveSpec>()?;
    m.add_class::<PyMiningWave>()?;
    m.add_class::<PyResearchWorkerSession>()?;
    m.add_class::<PyResearchWorkerDrainReceipt>()?;
    m.add_class::<PyStratPreview>()?;
    m.add_class::<PyStratLgbmResearch>()?;
    m.add_class::<PyStratLinearResearch>()?;
    m.add_class::<PyExposurePreprocessDeclaration>()?;
    m.add_class::<PyLedoitWolfDeclaration>()?;
    m.add_class::<PyClarabelSolverDeclaration>()?;
    m.add_class::<PyBookSpec>()?;
    m.add_class::<PyOptResult>()?;
    m.add_class::<PyDataEnv>()?;
    m.add_class::<PyDataSource>()?;
    m.add_class::<PyMineConfig>()?;
    m.add_class::<PyFactor>()?;
    m.add_class::<PyMineRecommendations>()?;
    m.add_class::<PyExecutionReconcileReport>()?;
    m.add_class::<PyFill>()?;
    m.add_class::<PyExecutionSpec>()?;
    m.add_class::<PyBacktestSpec>()?;
    m.add_class::<PyBacktestResult>()?;
    m.add_class::<PyBacktestComparison>()?;
    m.add_class::<PyTearsheet>()?;
    m.add_class::<PyQuantileReport>()?;
    m.add_class::<PyQuantileReportCollection>()?;
    m.add_class::<PyEpochView>()?;
    m.add_class::<PyLinearSpec>()?;
    m.add_class::<PyLgbmSpec>()?;
    m.add_class::<PyOnlineExpertSpec>()?;
    m.add_class::<PyOnlineExpertResult>()?;
    m.add_class::<PyRemoteHttpBackend>()?;
    m.add_class::<PyBlendSpec>()?;
    m.add_class::<PyPipeline>()?;
    m.add_class::<PyPipelineRun>()?;
    m.add_class::<PyPipelineComparison>()?;
    m.add_class::<PyPseudoProdResult>()?;
    m.add_class::<PyLivePrediction>()?;
    m.add_class::<PyTruncationAuditReport>()?;
    m.add_class::<PyUniverseSpec>()?;
    m.add_class::<PySessionClock>()?;
    m.add_class::<PyTableSource>()?;
    m.add_class::<PyTableJoin>()?;
    m.add_class::<PyStaticJoin>()?;
    m.add_class::<PyAsofJoin>()?;
    m.add_class::<PyEventTriggerJoin>()?;
    m.add_class::<PyEventCountJoin>()?;
    m.add_class::<PyEventAggJoin>()?;
    m.add_class::<PyEventStateJoin>()?;
    m.add_class::<PyFundamentalAsofJoin>()?;
    m.add_class::<PyIntradayRollupJoin>()?;
    m.add_class::<PyFuturesRollJoin>()?;
    m.add_class::<PyOptionSurfaceJoin>()?;
    m.add_class::<PyIntervalJoin>()?;
    m.add_class::<PyDateAsofJoin>()?;
    m.add_class::<PyForeignAsset>()?;
    m.add_class::<PyDataSpec>()?;
    m.add_class::<PyFactorCorrMatrix>()?;
    m.add_class::<PyTrialLedgerConfig>()?;
    m.add_class::<PyFactorLedgerReport>()?;
    m.add_class::<PyStrategyLedgerReport>()?;
    m.add_class::<PyFactorWarehouse>()?;
    m.add_class::<PyFactorBoardServer>()?;
    m.add_class::<PyFactorWarehouseConfig>()?;
    m.add_class::<PyDeclarativeFactorRecord>()?;
    m.add_class::<PyDeclarativeFactorPage>()?;
    m.add_class::<PyDeclarativeFactorHistory>()?;
    m.add_class::<PyDeclarativeFactorBatchReport>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("AlfarsError", py.get_type::<AlfarsError>())?;
    m.add("LookaheadError", py.get_type::<LookaheadError>())?;
    m.add_function(wrap_pyfunction!(_resolve_source_files, m)?)?;
    m.add_function(wrap_pyfunction!(_normalize_date, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_covariance, m)?)?;
    m.add_function(wrap_pyfunction!(solve_kkt, m)?)?;
    m.add_function(wrap_pyfunction!(blend_sleeves, m)?)?;
    m.add_function(wrap_pyfunction!(plan_portfolio_rebalance, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_t1_nav, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_nav_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_rank_ic, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_multiple_testing, m)?)?;
    m.add_function(wrap_pyfunction!(reconcile_plan_fills, m)?)?;
    m.add_function(wrap_pyfunction!(verify_audit_wal, m)?)?;
    m.add_function(wrap_pyfunction!(replay_coordination_audit, m)?)?;
    m.add_function(wrap_pyfunction!(verify_artifact_closure, m)?)?;
    m.add_function(wrap_pyfunction!(promote_warehouse_closure, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_warehouse_blobs, m)?)?;
    m.add_function(wrap_pyfunction!(validate_mine_grammar, m)?)?;
    m.add_function(wrap_pyfunction!(plan_mine_allocation, m)?)?;
    m.add_function(wrap_pyfunction!(run_gp_mine, m)?)?;
    Ok(())
}

/// Python extension module: `alfars._core`.
#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    register(py, m)
}

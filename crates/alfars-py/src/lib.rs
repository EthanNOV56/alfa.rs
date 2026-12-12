//! `alfars-py` — dedicated L4 Python/PyO3 extension surface (`alfars._core`).

#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::panic))]

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

mod arrow_bridge;
mod audit;
mod backtest_records;
mod bundle;
mod cluster_warehouse;
mod conversions;
mod data_env;
mod dataspec;
mod declarative_warehouse;
mod diag;
mod executor;
mod factor;
mod factor_warehouse;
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
mod tasks;
mod trial_ledger;
mod warehouse;

use audit::{reconcile_plan_fills, replay_coordination_audit, verify_audit_wal};
use backtest_records::{
    PyBacktestConfig, PyBacktestDailySnapshot, PyBacktestFill, PyBacktestResidual,
    PyBacktestRunRecord, PyExecConfig, PyExecutionReconcileReport, PyFill, PyPaperReport,
    PyPaperSession, PyReconcileConfig,
};
use bundle::{
    PyResearchBundleImportReceipt, PyResearchBundleManifest, PyResearchBundleRoot,
    PyResearchPackage,
};
use cluster_warehouse::{
    PyDistributedTaskLimits, PyFactorResearch, PyFactorResearchProfile, PyMiningWave,
    PyMiningWaveSpec, PyResearchWorkerDrainReceipt, PyResearchWorkerSession,
};
use conversions::_normalize_date;
use data_env::{PyDataEnv, PyDataSource, PyDataSyncConfig, PyUniverseDefinition};
use dataspec::{
    _resolve_source_files, PyAsofJoin, PyDataSpec, PyDateAsofJoin, PyEventAggJoin,
    PyEventCountJoin, PyEventStateJoin, PyEventTriggerJoin, PyForeignAsset, PyFundamentalAsofJoin,
    PyFuturesRollJoin, PyIntervalJoin, PyIntradayRollupJoin, PyOptionSurfaceJoin, PySessionClock,
    PyStaticJoin, PyTableJoin, PyTableSource, PyUniverseSpec,
};
use declarative_warehouse::{
    PyDeclarativeFactorBatchReport, PyDeclarativeFactorHistory, PyDeclarativeFactorPage,
    PyDeclarativeFactorRecord, PyFactorBoardServer, PyFactorWarehouse, PyFactorWarehouseConfig,
};
use diag::{PyDiagConfig, PyFactorTestReport, evaluate_multiple_testing, evaluate_rank_ic};
use executor::{evaluate_t1_nav, simulate_nav_backtest};
use factor::{
    PyBacktestReport, PyFactor, PyFactorBacktestConfig, PyFactorBacktestReport, PyFactorRunConfig,
    PyFactorScreenConfig, PyFactorScreenReport, PyLayerReport, PyLegReport, PyLongShortReport,
};
use factor_warehouse::{
    PyFactorBatchEntry, PyFactorBatchReport, PyFactorBatchTestConfig, PyFactorCandidate,
    PyFactorHistory, PyFactorReservation, PyFactorReserveConfig, PyFactorWarehousePage,
    PyFactorWarehouseRecord, PyGateEvidence,
};
use lab::PyLab;
use mine::{
    PyMineConfig, PyMineProviderSelection, PyMineRecommendations, PyMineWorkflowDiscoveryRequest,
    PyMineWorkflowPreflight, PyMineWorkflowRequest, PyMineWorkflowStatus, plan_mine_allocation,
    run_gp_mine, validate_mine_grammar,
};
use ns::{PyFactorCorrMatrix, PyOnlineExpertResult, PyRemoteHttpBackend};
use opt::{
    PyChinaStyleExposureDimension, PyChinaStyleExposureSet, PyClarabelSolverDeclaration,
    PyDailyStyleDeclaration, PyDailyStyleReport, PyExposurePreprocessDeclaration,
    PyLedoitWolfDeclaration, PyNeutralConstraintDeclaration, PyNeutralObjectiveDeclaration,
    PyOptComparison, PyOptRun, PyOptimizeConfig, PyPureStylePortfolioReport, estimate_covariance,
    solve_kkt,
};
use opt_spec::{PyBookSpec, PyOptResult};
use pipeline::{
    PyBlendSpec, PyLgbmSpec, PyLinearSpec, PyLivePrediction, PyOnlineExpertSpec, PyPipeline,
    PyPipelineComparison, PyPipelineRun, PyPseudoProdResult, PyTruncationAuditReport,
};
use portfolio::{
    PyBook, PyPortfolio, PyPortfolioConfig, PyPortfolioDailySnapshot, PyPortfolioFill,
    PyPortfolioMatchingConfig, PyPortfolioOrder, PyPortfolioReconstructionSegment,
    PyPortfolioSleeve, blend_sleeves, plan_portfolio_rebalance,
};
use reports::{
    PyBacktestComparison, PyBacktestResult, PyBacktestSpec, PyEpochView, PyExecutionSpec,
    PyQuantileReport, PyQuantileReportCollection, PyTearsheet,
};
use strat::{
    PyStrat, PyStratBenchmarkComparison, PyStratCatalogSelection, PyStratFactorBenchmark,
    PyStratFactorBenchmarks, PyStratLgbmResearch, PyStratLibrarySelection, PyStratLinearResearch,
    PyStratPreparation, PyStratPreview, PyStratResearchBacktest, PySynthesizeConfig,
};
use tasks::{
    PyDeploymentRecord, PyGateReport, PyGateRequest, PyIncidentProtocol, PyPreflightCheck,
    PyPreflightReport, PyReleasePlan, PyResearchBatch, PyRetryPolicy, PyRunReport, PyTaskGraph,
    PyTaskSpec, PyTelemetryEvent, PyWatchdogReport,
};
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
    m.add_class::<PyTaskGraph>()?;
    m.add_class::<PyTaskSpec>()?;
    m.add_class::<PyRetryPolicy>()?;
    m.add_class::<PyResearchBatch>()?;
    m.add_class::<PyGateRequest>()?;
    m.add_class::<PyGateReport>()?;
    m.add_class::<PyPreflightCheck>()?;
    m.add_class::<PyPreflightReport>()?;
    m.add_class::<PyRunReport>()?;
    m.add_class::<PyReleasePlan>()?;
    m.add_class::<PyDeploymentRecord>()?;
    m.add_class::<PyWatchdogReport>()?;
    m.add_class::<PyTelemetryEvent>()?;
    m.add_class::<PyIncidentProtocol>()?;
    m.add_class::<PyGateEvidence>()?;
    m.add_class::<PyFactorCandidate>()?;
    m.add_class::<PyFactorReserveConfig>()?;
    m.add_class::<PyFactorReservation>()?;
    m.add_class::<PyFactorBatchTestConfig>()?;
    m.add_class::<PyFactorBatchReport>()?;
    m.add_class::<PyFactorBatchEntry>()?;
    m.add_class::<PyFactorWarehouseRecord>()?;
    m.add_class::<PyFactorWarehousePage>()?;
    m.add_class::<PyFactorHistory>()?;
    m.add_class::<PyFactorResearch>()?;
    m.add_class::<PyFactorResearchProfile>()?;
    m.add_class::<PyDistributedTaskLimits>()?;
    m.add_class::<PyMiningWaveSpec>()?;
    m.add_class::<PyMiningWave>()?;
    m.add_class::<PyResearchWorkerSession>()?;
    m.add_class::<PyResearchWorkerDrainReceipt>()?;
    m.add_class::<PyDiagConfig>()?;
    m.add_class::<PyFactorTestReport>()?;
    m.add_class::<PySynthesizeConfig>()?;
    m.add_class::<PyStratPreparation>()?;
    m.add_class::<PyStratPreview>()?;
    m.add_class::<PyStratLgbmResearch>()?;
    m.add_class::<PyStratLinearResearch>()?;
    m.add_class::<PyStratFactorBenchmark>()?;
    m.add_class::<PyStratFactorBenchmarks>()?;
    m.add_class::<PyStratResearchBacktest>()?;
    m.add_class::<PyStratLibrarySelection>()?;
    m.add_class::<PyStratCatalogSelection>()?;
    m.add_class::<PyStratBenchmarkComparison>()?;
    m.add_class::<PyStrat>()?;
    m.add_class::<PyExposurePreprocessDeclaration>()?;
    m.add_class::<PyChinaStyleExposureDimension>()?;
    m.add_class::<PyChinaStyleExposureSet>()?;
    m.add_class::<PyLedoitWolfDeclaration>()?;
    m.add_class::<PyNeutralObjectiveDeclaration>()?;
    m.add_class::<PyClarabelSolverDeclaration>()?;
    m.add_class::<PyNeutralConstraintDeclaration>()?;
    m.add_class::<PyOptimizeConfig>()?;
    m.add_class::<PyOptComparison>()?;
    m.add_class::<PyOptRun>()?;
    m.add_class::<PyBookSpec>()?;
    m.add_class::<PyOptResult>()?;
    m.add_class::<PyBook>()?;
    m.add_class::<PyPortfolioSleeve>()?;
    m.add_class::<PyPortfolioReconstructionSegment>()?;
    m.add_class::<PyPortfolioMatchingConfig>()?;
    m.add_class::<PyPortfolioConfig>()?;
    m.add_class::<PyPortfolioOrder>()?;
    m.add_class::<PyPortfolioFill>()?;
    m.add_class::<PyPortfolioDailySnapshot>()?;
    m.add_class::<PyPortfolio>()?;
    m.add_class::<PyFactorRunConfig>()?;
    m.add_class::<PyFactorBacktestConfig>()?;
    m.add_class::<PyFactorScreenConfig>()?;
    m.add_class::<PyFactorScreenReport>()?;
    m.add_class::<PyFactorBacktestReport>()?;
    m.add_class::<PyLayerReport>()?;
    m.add_class::<PyLegReport>()?;
    m.add_class::<PyLongShortReport>()?;
    m.add_class::<PyBacktestRunRecord>()?;
    m.add_class::<PyBacktestFill>()?;
    m.add_class::<PyBacktestDailySnapshot>()?;
    m.add_class::<PyBacktestResidual>()?;
    m.add_class::<PyDataEnv>()?;
    m.add_class::<PyDataSource>()?;
    m.add_class::<PyExecConfig>()?;
    m.add_class::<PyMineConfig>()?;
    m.add_class::<PyMineProviderSelection>()?;
    m.add_class::<PyMineWorkflowDiscoveryRequest>()?;
    m.add_class::<PyMineWorkflowRequest>()?;
    m.add_class::<PyMineWorkflowStatus>()?;
    m.add_class::<PyMineWorkflowPreflight>()?;
    m.add_class::<PyBacktestConfig>()?;
    m.add_class::<PyReconcileConfig>()?;
    m.add_class::<PyDataSyncConfig>()?;
    m.add_class::<PyFactor>()?;
    m.add_class::<PyMineRecommendations>()?;
    m.add_class::<PyBacktestReport>()?;
    m.add_class::<PyResearchPackage>()?;
    m.add_class::<PyResearchBundleRoot>()?;
    m.add_class::<PyResearchBundleManifest>()?;
    m.add_class::<PyResearchBundleImportReceipt>()?;
    m.add_class::<PyExecutionReconcileReport>()?;
    m.add_class::<PyPaperSession>()?;
    m.add_class::<PyPaperReport>()?;
    m.add_class::<PyFill>()?;
    m.add_class::<PyUniverseDefinition>()?;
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

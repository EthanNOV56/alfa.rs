"""Unit tests for `tools/check_policy.py` workspace policy guards."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "check_policy.py"


def _load_policy():
    spec = importlib.util.spec_from_file_location("check_policy", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cp = _load_policy()


def test_production_prefix_skips_cfg_test_mod_only() -> None:
    src = """\
#[cfg(not(test))]
pub fn prod_fn() {}

#[cfg(test)]
mod tests {
    fn ok() { Some(1).unwrap(); }
}
"""
    assert cp.production_prefix_end_line(src) == 4


def test_diff_guard_catches_prod_panics_unwraps_and_unsafe(tmp_path: Path) -> None:
    prod_file = tmp_path / "crates" / "alfars-core" / "src" / "demo.rs"
    prod_file.parent.mkdir(parents=True)
    prod_file.write_text(
        """\
pub fn bad(x: Option<i32>) -> i32 {
    let a = x.unwrap();
    let b = x.expect("boom");
    let c = x.expect("ok"); // policy: allow-expect
    unsafe { std::hint::unreachable_unchecked() }
    panic!("no");
    #[allow(clippy::unwrap_used)]
    let d = a + b + c;
    d
}
#[cfg(test)]
mod tests {
    fn helper() { Some(1).unwrap(); }
}
""",
        encoding="utf-8",
    )

    cfg = {"unsafe_audit": {"allowed_files": {}}}
    added = [
        ("crates/alfars-core/src/demo.rs", 2, "    let a = x.unwrap();"),
        ("crates/alfars-core/src/demo.rs", 3, '    let b = x.expect("boom");'),
        ("crates/alfars-core/src/demo.rs", 4, '    let c = x.expect("ok"); // policy: allow-expect'),
        ("crates/alfars-core/src/demo.rs", 5, "    unsafe { std::hint::unreachable_unchecked() }"),
        ("crates/alfars-core/src/demo.rs", 6, '    panic!("no");'),
        ("crates/alfars-core/src/demo.rs", 7, "    #[allow(clippy::unwrap_used)]"),
        ("crates/alfars-core/src/demo.rs", 13, "    fn helper() { Some(1).unwrap(); }"),
    ]
    joined = "\n".join(cp.scan_added_prod_lines(added, cfg, tmp_path))
    assert "[unwrap]" in joined
    assert "[expect]" in joined
    assert ":4 " not in joined
    assert "[unsafe]" in joined
    assert "[panic]" in joined
    assert "[bare_allow_safety]" in joined
    assert ":13 " not in joined


def test_hygiene_catches_personal_paths_and_broken_links(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "crates").mkdir()
    unix_sample = "/" + "home" + "/alice/work/repo"
    win_sample = "C:/" + "Users" + "/bob/secret"
    mount_sample = "/mnt/" + "external_disk/data"
    mirror_sample = "https://mirrors." + "aliyun.com/pypi/simple/"
    email_sample = "alice@" + "163.com"
    (tmp_path / "docs" / "leaked.md").write_text(
        f"see [missing](does_not_exist.md), {unix_sample}, {mount_sample}, {email_sample}\n",
        encoding="utf-8",
    )
    (tmp_path / "crates" / "win.rs").write_text(
        f'const P: &str = "{win_sample}";\n// {mirror_sample}\n', encoding="utf-8"
    )
    res = cp.check_hygiene(tmp_path)
    assert not res.passed
    joined = "\n".join(res.findings)
    assert "unix-home-path" in joined
    assert "windows-user-path" in joined
    assert "local-mount-path" in joined
    assert "personal-email" in joined
    assert "regional-mirror-url" in joined
    assert "broken relative link" in joined


def test_repo_policy_covers_all_21_crates() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    assert len(cfg["architecture"]["layers"]) == 21
    assert cfg["architecture"]["layers"]["alfars-contracts"] == 0
    assert cfg["architecture"]["heavy_deps"]["libm"] == ["alfars-finmath"]
    assert ["alfars-core", "alfars-contracts"] in cfg["architecture"]["unidirectional_pipelines"]
    assert (
        ["alfars-persistence", "alfars-data"]
        not in cfg["architecture"]["unidirectional_pipelines"]
    )
    assert ["alfars-data", "alfars-persistence"] in cfg["architecture"]["independent_siblings"]
    assert cfg["architecture"]["zero_workspace_deps"] == ["alfars-core", "alfars-finmath"]
    assert cfg["architecture"]["heavy_deps"]["windows-permissions"] == ["alfars-persistence"]
    assert cfg["architecture"]["heavy_deps"]["winsafe"] == ["alfars-persistence"]
    assert cfg["architecture"]["heavy_deps"]["lz4"] == ["alfars-persistence"]
    assert cfg["architecture"]["heavy_deps"]["rustix"] == [
        "alfars-persistence",
        "alfars-data",
    ]
    assert "tower-http" not in cfg["architecture"]["heavy_deps"]
    assert cfg["architecture"]["heavy_deps"]["axum"] == ["alfars-server"]
    assert cfg["architecture"]["heavy_deps"]["tracing-appender"] == ["alfars-cli"]
    assert cfg["architecture"]["heavy_deps"]["time"] == ["alfars-cli"]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_contracts::legacy"] == [
        "alfars-data",
        "alfars-executor",
        "alfars-portfolio",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_data::legacy::execution"] == [
        "alfars-executor",
        "alfars-lab",
    ]
    assert cfg["architecture"]["heavy_deps"]["cudarc"] == ["alfars-executor"]
    assert cfg["architecture"]["heavy_deps"]["zeroize"] == ["alfars-persistence"]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_data::legacy::research"] == [
        "alfars-diag",
        "alfars-distributed",
        "alfars-executor",
        "alfars-expr",
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_expr::legacy::factor_warehouse"] == [
        "alfars-lab",
        "alfars-warehouse",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_expr::legacy::registry"] == [
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_expr::legacy::qcut"] == [
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"][
        "alfars_strat::legacy::factor_warehouse"
    ] == [
        "alfars-lab",
        "alfars-py",
    ]
    assert "alfars_strat::legacy::factor_warehouse" not in cfg["architecture"].get(
        "legacy_internal_seams", {}
    )
    assert set(
        cfg["architecture"]["legacy_forbid_inherent_impls"]["crates/alfars-strat/src/legacy"]
    ) == {
        "FactorPanelView",
        "FittedLgbmPredictor",
        "LgbmTrainingDecl",
        "LinearWfConfig",
        "MissingPolicy",
        "OnlineExpertConfig",
        "PrefixGrams",
        "PreviewMethod",
        "ResearchLgbmParams",
        "StratError",
        "StratStage",
    }
    # Historic ADR-016 milestone: alfars-risk is the first 100% legacy-free L2 crate.
    assert "alfars_risk::legacy::book_compat" not in cfg["architecture"]["legacy_quarantine"]
    assert "crates/alfars-risk/src/legacy" not in cfg["architecture"]["legacy_forbid_inherent_impls"]
    assert not any(
        k.startswith("alfars_risk::legacy") for k in cfg["architecture"]["legacy_quarantine"]
    )
    # ADR-020 Stage 1a domino deletion: alfars_book::legacy::optimizer retired workspace-wide.
    assert "alfars_book::legacy::optimizer" not in cfg["architecture"]["legacy_quarantine"]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_book::legacy::neutral_qp"] == [
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_portfolio::legacy::t4"] == [
        "alfars-executor",
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_executor::legacy::matching"] == [
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_executor::legacy::research"] == [
        "alfars-lab",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_executor::legacy::serial_matrix"] == [
        "alfars-diag",
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_executor::legacy::account_matrix"] == [
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_executor::legacy::portfolio_t4"] == [
        "alfars-lab",
    ]
    # ADR-022 Stage 2 domino deletion: alfars_executor::legacy::lob_experiment retired workspace-wide.
    assert "alfars_executor::legacy::lob_experiment" not in cfg["architecture"]["legacy_quarantine"]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_diag::legacy::factor_evidence"] == [
        "alfars-lab",
        "alfars-py",
        "alfars-warehouse",
    ]
    # ADR-019 milestone: alfars-mine is 100% legacy-free (0 consumed allowlists, 0 legacy module).
    assert not any(
        "alfars-mine" in allowlist
        for allowlist in cfg["architecture"]["legacy_quarantine"].values()
    )
    assert not any(
        k.startswith("alfars_mine::legacy") for k in cfg["architecture"]["legacy_quarantine"]
    )
    assert "crates/alfars-mine/src/legacy" not in cfg["architecture"]["legacy_forbid_inherent_impls"]
    assert "crates/alfars-mine/src/lib.rs" in cfg["unsafe_audit"]["forbid_crates"]
    assert "crates/alfars-mine/src/gpu_similarity.rs" not in cfg["unsafe_audit"]["allowed_files"]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_diag::legacy::screen"] == [
        "alfars-lab",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"][
        "alfars_warehouse::legacy::execution_storage"
    ] == [
        "alfars-lab",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_warehouse::legacy::w2_diag"] == [
        "alfars-lab",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_lab::legacy::task_graph"] == [
        "alfars-distributed",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_lab::legacy::factor_warehouse"] == [
        "alfars-distributed",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_lab::legacy::strat_legacy"] == [
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_lab::legacy::opt_portfolio_legacy"] == [
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_lab::legacy::execution_legacy"] == [
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"]["alfars_lab::legacy::local_mine_legacy"] == [
        "alfars-distributed",
        "alfars-py",
    ]
    assert cfg["architecture"]["legacy_quarantine"][
        "alfars_lab::legacy::research_bundle_legacy"
    ] == [
        "alfars-py",
    ]
    # ADR-022 Stages 1-3 milestone: alfars, alfars-server & alfars-cli are 100% legacy-free (0 consumed allowlists)
    # and all 5 alfars-cli binary roots are locked under `#![forbid(unsafe_code)]`.
    for clean_l4 in ("alfars", "alfars-server", "alfars-cli"):
        assert not any(
            clean_l4 in allowlist
            for allowlist in cfg["architecture"]["legacy_quarantine"].values()
        )
    for cli_bin in (
        "crates/alfars-cli/src/bin/alfars.rs",
        "crates/alfars-cli/src/bin/alfars_coordinator.rs",
        "crates/alfars-cli/src/bin/alfars_worker.rs",
        "crates/alfars-cli/src/bin/fetch_tushare.rs",
        "crates/alfars-cli/src/bin/migrate_lake.rs",
    ):
        assert cli_bin in cfg["unsafe_audit"]["forbid_crates"]
    for prefix in (
        "alfars_book::legacy::neutral_qp",
        "alfars_portfolio::legacy::t4",
        "alfars_executor::legacy::matching",
        "alfars_executor::legacy::research",
        "alfars_executor::legacy::serial_matrix",
        "alfars_executor::legacy::account_matrix",
        "alfars_executor::legacy::portfolio_t4",
        "alfars_executor::legacy::lob_experiment",
        "alfars_diag::legacy::factor_evidence",
        "alfars_diag::legacy::screen",
        "alfars_warehouse::legacy::execution_storage",
        "alfars_warehouse::legacy::w2_diag",
        "alfars_lab::legacy::task_graph",
        "alfars_lab::legacy::factor_warehouse",
        "alfars_lab::legacy::strat_legacy",
        "alfars_lab::legacy::opt_portfolio_legacy",
        "alfars_lab::legacy::execution_legacy",
        "alfars_lab::legacy::local_mine_legacy",
        "alfars_lab::legacy::research_bundle_legacy",
    ):
        assert prefix not in cfg["architecture"].get("legacy_internal_seams", {})
    assert set(
        cfg["architecture"]["legacy_forbid_inherent_impls"]["crates/alfars-executor/src/legacy"]
    ) == {
        "Account",
        "BookSide",
        "CommissionAndExtraRates",
        "ContinuousSettlement",
        "CostConfig",
        "CostModelId",
        "ExecError",
        "FactorCostProfile",
        "FeeSchedule",
        "FixedBooksizeAdditive",
        "GpuT1",
        "GpuT1Error",
        "GpuT1Panels",
        "IntradayDayExecutionRequest",
        "IntradayDayExecutionResult",
        "IntradayExecutionAttribution",
        "IntradayMatchIndex",
        "IntradayMatchMode",
        "IntradayReplayConfig",
        "IntradayReplayResult",
        "IntradayStepOptions",
        "LimitRule",
        "LotSettlement",
        "MboEvent",
        "MboEventType",
        "NavAccountConfig",
        "NavAccountOutput",
        "NavFeeParams",
        "NavMode",
        "NavSlippageModel",
        "NoExecutionReason",
        "PanelExecutionPriceKind",
        "PanelTradabilityInput",
        "PriceLevel",
        "RebalanceSchedule",
        "SerialMatrixGrossNetOutput",
        "SerialMatrixOutput",
        "SignedFactorKernelOutput",
        "SnapshotBookEvent",
        "T1CostDecl",
        "T1FreezeEvent",
        "T1Nav",
        "T2SizingMode",
        "WeightRowState",
    }
    assert set(
        cfg["architecture"]["legacy_forbid_inherent_impls"]["crates/alfars-portfolio/src/legacy"]
    ) == {
        "BlendedPortfolioTarget",
        "CashEvent",
        "DeadzoneSummary",
        "ExecutionStep",
        "IntegerParentIntent",
        "IntegerTargetPlan",
        "LotRoundingPolicy",
        "OrderIntentInput",
        "ParentTargetDelta",
        "PlannedOrderIntent",
        "PortfolioError",
        "PortfolioRebalanceConfig",
        "PortfolioRebalanceOutput",
        "PositionSemantics",
        "PriceTiming",
        "RebalancePlan",
        "SemanticsKind",
        "SettlementTiming",
        "SleeveAllocation",
        "SleeveBlendConfig",
        "SleeveBookSlice",
        "TargetPosition",
        "ValuationSummary",
    }
    assert set(
        cfg["architecture"]["legacy_forbid_inherent_impls"]["crates/alfars-book/src/legacy"]
    ) == {
        "AlphaTransform",
        "AssetBoxInputs",
        "Book",
        "BookId",
        "BookSource",
        "ClarabelSolverDeclaration",
        "ConstraintDeclId",
        "ConstraintSource",
        "ConstraintViolation",
        "DisqualifiedPolicy",
        "FeasibilityError",
        "GroupRiskBudgetSpec",
        "HeuristicWeights",
        "KktSolveParams",
        "LongOnlyControlOutput",
        "LongOnlyControls",
        "NumericalQualityMarkers",
        "PortfolioMode",
        "PreparedSection",
        "ProjectedLongOnlyControlInput",
        "RebalanceHysteresisInput",
        "RelaxEvent",
        "RelaxStep",
        "ResearchQpCovariance",
        "ResearchQpMode",
        "ResearchQpProblem",
        "ResearchQpSolution",
        "RiskBudgetSolution",
        "SectionPrepInput",
        "SignalAllocation",
        "SignalMatrixView",
        "SolveStatus",
    }
    assert set(
        cfg["architecture"]["legacy_forbid_inherent_impls"]["crates/alfars-diag/src/legacy"]
    ) == {
        "BacktestSeriesInput",
        "BacktestSummary",
        "DecileGeometryBlock",
        "DecileGeometrySummary",
        "DecileRole",
        "DiagError",
        "DrawdownEpisode",
        "DsrResult",
        "ExcessReturnSummary",
        "HacFailureReason",
        "HacInferenceResult",
        "LongOnlyExcessSummary",
        "MonthlyMatrixRow",
        "MrBootstrapInput",
        "OptNeutralityInput",
        "PboResult",
        "PeriodicFreq",
        "PeriodicRow",
        "PmTearsheet",
        "QuantileAssignment",
        "QuantileCoverage",
        "QuantileMinObsPolicy",
        "QuantileSliceSummary",
        "RankAutocorrSummary",
        "RankIcSummary",
        "RoleThresholds",
        "RollingMetricsRow",
        "StratBenchmarkComparison",
        "StratBenchmarkInput",
        "StratBenchmarkScore",
        "VolRegime",
        "VolRegimeActiveRet",
        "YearlyRankIc",
    }
    assert set(
        cfg["architecture"]["legacy_forbid_inherent_impls"]["crates/alfars-warehouse/src/legacy"]
    ) == {
        "AlphaAttemptRecord",
        "ArtifactWriteContext",
        "AttemptNonEvaluationReason",
        "AttemptPValue",
        "BlobRetentionPolicy",
        "BytesArtifactEncoder",
        "DeclarativeAliasRecord",
        "DeclarativeCandidateInput",
        "DeclarativeDisposition",
        "DeclarativeFactorBatchReport",
        "DeclarativeFactorHistory",
        "DeclarativeFactorPage",
        "DeclarativeFactorRecord",
        "DeclarativeFactorWarehouse",
        "DeclarativeFamilyPolicy",
        "DeclarativeFreshness",
        "DeclarativeLifecycle",
        "DeclarativeOosVerdict",
        "DeclarativePowerStatus",
        "DeclarativeReservation",
        "DeclarativeWarehouseConfig",
        "DeclarativeWarehouseError",
        "DeclarativeWarehouseState",
        "DeclarativeWarehouseSummary",
        "DistributionSummaryPayload",
        "FactorRole",
        "FactorValueManifest",
        "FactorWarehouseConfig",
        "FactorWarehouseStore",
        "FactorWarehouseView",
        "FalseDiscoveryRateMethod",
        "FamilyQueryIndexCursor",
        "FamilyQueryIndexEntry",
        "FamilyQueryIndexKind",
        "FamilyQueryIndexNode",
        "FamilyQueryIndexPage",
        "FamilyQueryIndexValue",
        "IcDecayHorizonStats",
        "MultipleTestingTrigger",
        "NamespaceHeadRecord",
        "NearestPeerEntry",
        "OutOfSampleVerdict",
        "PerformanceSnapshot",
        "PersistedCorrMatrixView",
        "PersistedCorrSnapshot",
        "PowerNotEvaluatedReason",
        "PowerStatus",
        "PreparedArtifact",
        "PreparedFamilyProjectionDelta",
        "PreparedWarehouseBatch",
        "QuantileBucketStats",
        "QuantileProfilePayload",
        "ResearchBlobPin",
        "StablePanelVersion",
        "WarehouseArtifactChunk",
        "WarehouseArtifactManifest",
        "WarehouseArtifactReader",
        "WarehouseAuthorityLease",
        "WarehouseBatch",
        "WarehouseBatchCommit",
        "WarehouseBatchDraft",
        "WarehouseBatchTrigger",
        "WarehouseBlobSweepOutcome",
        "WarehouseCheckpoint",
        "WarehouseCheckpointLease",
        "WarehouseCursor",
        "WarehouseDependencyEdge",
        "WarehouseEntityKind",
        "WarehouseOrphanAuditPage",
        "WarehouseOrphanAuditSession",
        "WarehouseOrphanBatchEntry",
        "WarehouseOrphanBatchState",
        "WarehouseOrphanObjectEntry",
        "WarehouseOrphanObjectKind",
        "WarehousePage",
        "WarehousePayloadRef",
        "WarehouseQuery",
        "WarehouseQueryRoots",
        "WarehouseRow",
        "YearlyIcStats",
    }
    lab_forbid = set(
        cfg["architecture"]["legacy_forbid_inherent_impls"]["crates/alfars-lab/src/legacy"]
    )
    assert len(lab_forbid) == 217
    assert {
        "AlfarsLab",
        "ChronologicalFold",
        "ChunkedFactorEvalOptions",
        "ChunkedFactorEvalOutcome",
        "EvaluatedResearchLabel",
        "FactorBatchTrialOutcome",
        "FactorDateRange",
        "FactorResearchProfile",
        "FactorValueRecord",
        "FactorPanelLineage",
        "InMemoryLabState",
        "LabDataEnv",
        "LabDesensitizedBundleRequest",
        "LabError",
        "LabelMissingKind",
        "LabelPanelEvidence",
        "OptTradeRow",
        "ParityAuditOptions",
        "ParityAuditOutcome",
        "PipelineBatchEntry",
        "PipelineBatchOptions",
        "PipelineBatchOutcome",
        "PipelineRunner",
        "PitUniverseSummary",
        "ResearchBundleError",
        "StratLgbmResearch",
        "StratLinearResearch",
        "StratPreview",
        "StrategyBatchTrialInput",
        "TrialLedger",
    }.issubset(lab_forbid)
    assert "crates/alfars-strat/src/lgbm/ffi.rs" in cfg["unsafe_audit"]["allowed_files"]
    assert "crates/alfars-strat/src/model/gbdt_blocks.rs" not in cfg["unsafe_audit"]["allowed_files"]
    assert "alfars_data::legacy::execution" not in cfg["architecture"].get(
        "legacy_internal_seams", {}
    )
    # Historic ADR-021 Stage 1a L1 domino deletion: alfars-persistence is 100% legacy-free!
    assert not any(
        k.startswith("alfars_persistence::legacy")
        for k in cfg["architecture"]["legacy_quarantine"]
    )
    assert not any(
        k.startswith("alfars_persistence::legacy")
        for k in cfg["architecture"].get("legacy_internal_seams", {})
    )
    assert (
        "crates/alfars-persistence/src/legacy"
        not in cfg["architecture"]["legacy_forbid_inherent_impls"]
    )
    # ADR-021 Stage 1a: alfars-distributed has zero legacy/ module and retains only 4 active bridges.
    assert not any(
        k.startswith("alfars_distributed::legacy")
        for k in cfg["architecture"]["legacy_quarantine"]
    )
    assert (
        "crates/alfars-distributed/src/legacy"
        not in cfg["architecture"]["legacy_forbid_inherent_impls"]
    )
    distributed_allowlists = {
        prefix
        for prefix, allowlist in cfg["architecture"]["legacy_quarantine"].items()
        if "alfars-distributed" in allowlist
    }
    assert distributed_allowlists == {
        "alfars_data::legacy::research",
        "alfars_lab::legacy::task_graph",
        "alfars_lab::legacy::factor_warehouse",
        "alfars_lab::legacy::local_mine_legacy",
    }


def test_independent_siblings_blocks_both_directions() -> None:
    siblings = [["alfars-data", "alfars-persistence"]]
    assert cp.check_independent_siblings({"alfars-data": {"alfars-core"}}, siblings) == []
    fwd = cp.check_independent_siblings({"alfars-data": {"alfars-persistence"}}, siblings)
    rev = cp.check_independent_siblings({"alfars-persistence": {"alfars-data"}}, siblings)
    assert len(fwd) == 1 and "`alfars-data` -> `alfars-persistence`" in fwd[0]
    assert len(rev) == 1 and "`alfars-persistence` -> `alfars-data`" in rev[0]


def test_legacy_quarantine_blocks_new_consumers(tmp_path: Path) -> None:
    rules = {"alfars_contracts::legacy": ["alfars-data", "alfars-executor", "alfars-portfolio"]}

    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    write(
        "crates/alfars-data/src/ok.rs",
        "use alfars_contracts::legacy::portfolio_t4_dto::PortfolioError;\n",
    )
    write(
        "crates/alfars-risk/src/comment_only.rs",
        "// historical note about alfars_contracts::legacy\npub fn ok() {}\n",
    )
    write(
        "crates/alfars-contracts/src/legacy/ok.rs",
        "use crate::legacy::exec_decls::ExecError;\n",
    )
    write(
        "crates/alfars-risk/src/disallowed_direct.rs",
        "use alfars_contracts::legacy::exec_decls::ExecError;\n",
    )
    write(
        "crates/alfars-book/src/disallowed_braced.rs",
        "use alfars_contracts::{alpha, legacy};\n",
    )
    write(
        "crates/alfars-contracts/src/trading/disallowed_internal.rs",
        "use crate::legacy::exec_decls::ExecError;\n",
    )

    findings = cp.scan_legacy_quarantine(rules, tmp_path)
    joined = "\n".join(findings)
    assert len(findings) == 3
    assert "alfars-risk/src/disallowed_direct.rs:1" in joined
    assert "alfars-book/src/disallowed_braced.rs:1" in joined
    assert "alfars-contracts/src/trading/disallowed_internal.rs:1" in joined
    assert "alfars-data/src/ok.rs" not in joined
    assert "comment_only.rs" not in joined
    assert "alfars-contracts/src/legacy/ok.rs" not in joined


def test_legacy_quarantine_multisegment_blocks_external_and_core_backedges(
    tmp_path: Path,
) -> None:
    rules = {
        "alfars_data::legacy::execution": ["alfars-cli", "alfars-executor", "alfars-lab"],
        "alfars_data::legacy::research": ["alfars-book", "alfars-lab"],
    }
    seams = {"alfars_data::legacy::research": ["crates/alfars-data/src/config.rs"]}

    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    # Allowed external consumers & intra-legacy cross-calls & documented seam
    write("crates/alfars-lab/src/ok.rs", "use alfars_data::legacy::execution::lob_replay;\n")
    write("crates/alfars-book/src/ok.rs", "use alfars_data::legacy::research::universe;\n")
    write(
        "crates/alfars-data/src/legacy/research/ok.rs",
        "use crate::legacy::execution::account_market;\n",
    )
    write(
        "crates/alfars-data/src/config.rs",
        "use crate::legacy::research::security_code_history;\n",
    )
    write(
        "crates/alfars-data/src/core_test_only.rs",
        "pub fn ok() {}\n#[cfg(test)]\nmod tests {\n    use crate::legacy::research::universe;\n}\n",
    )

    # Disallowed external consumers & disallowed core back-edges
    write(
        "crates/alfars-book/src/bad_exec.rs",
        "use alfars_data::legacy::execution::lob_replay;\n",
    )
    write(
        "crates/alfars-risk/src/bad_glob.rs",
        "use alfars_data::legacy::*;\n",
    )
    write(
        "crates/alfars-audit/src/bad_braced.rs",
        "use alfars_data::legacy::{research};\n",
    )
    write(
        "crates/alfars-data/src/feed.rs",
        "use crate::legacy::execution::account_market;\n",
    )
    write(
        "crates/alfars-data/src/gateway.rs",
        "use crate::legacy::research::universe;\n",
    )

    findings = cp.scan_legacy_quarantine(rules, tmp_path, seams)
    joined = "\n".join(findings)
    assert len(findings) == 6
    assert "alfars-book/src/bad_exec.rs:1" in joined
    assert "alfars-risk/src/bad_glob.rs:1" in joined
    assert "alfars-audit/src/bad_braced.rs:1" in joined
    assert "alfars-data/src/feed.rs:1" in joined
    assert "alfars-data/src/gateway.rs:1" in joined
    assert "alfars-lab/src/ok.rs" not in joined
    assert "alfars-book/src/ok.rs" not in joined
    assert "alfars-data/src/legacy/research/ok.rs" not in joined
    assert "alfars-data/src/config.rs" not in joined
    assert "alfars-data/src/core_test_only.rs" not in joined


def test_alfars_core_is_pure_platform_agnostic() -> None:
    import tomllib

    manifest_path = REPO_ROOT / "crates" / "alfars-core" / "Cargo.toml"
    manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    direct_deps = set(manifest.get("dependencies", {}).keys())
    assert direct_deps <= {"chrono", "serde", "serde_json", "sha2"}
    assert not any(dep.startswith("alfars-") for dep in direct_deps)
    assert "target" not in manifest
    assert not (manifest_path.parent / "build.rs").exists()


def test_cargo_to_pep440_prerelease_mapping() -> None:
    assert cp._cargo_to_pep440("0.5.0") == "0.5.0"
    assert cp._cargo_to_pep440("0.5.0-alpha.1") == "0.5.0a1"
    assert cp._cargo_to_pep440("0.5.0-beta.2") == "0.5.0b2"
    assert cp._cargo_to_pep440("1.0.0-rc.3") == "1.0.0rc3"


def test_legacy_forbid_inherent_impls_blocks_core_types_but_allows_ext_traits(
    tmp_path: Path,
) -> None:
    rules = {"crates/alfars-data/src/legacy": ["AssembledDataEnv", "Pool", "Master"]}
    leg = tmp_path / "crates" / "alfars-data" / "src" / "legacy"
    leg.mkdir(parents=True)
    (leg / "ok.rs").write_text(
        "impl LegacyResearchEnvExt for AssembledDataEnv {}\n"
        "impl LocalHelper {\n    fn x() {}\n}\n",
        encoding="utf-8",
    )
    (leg / "bad.rs").write_text(
        "impl AssembledDataEnv {\n    pub fn leak(&self) {}\n}\n"
        "impl crate::Master {\n    pub fn leak() {}\n}\n",
        encoding="utf-8",
    )
    findings = cp.scan_legacy_inherent_impls(rules, tmp_path)
    joined = "\n".join(findings)
    assert len(findings) == 2
    assert "bad.rs:1" in joined and "AssembledDataEnv" in joined
    assert "bad.rs:4" in joined and "Master" in joined
    assert "ok.rs" not in joined


def test_alfars_persistence_legacy_quarantine_zero_seams_and_no_root_reexport(
    tmp_path: Path,
) -> None:
    rules = {
        "alfars_persistence::legacy::research_transfer": [
            "alfars-distributed",
            "alfars-warehouse",
            "alfars-audit",
        ],
        "alfars_persistence::legacy::worker_protocol": ["alfars-distributed"],
        "alfars_persistence::legacy::lab_compat": ["alfars-lab", "alfars-audit"],
    }

    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    # Positive (allowed): allowlisted external callers, intra-legacy calls, bare `pub mod legacy;` in lib.rs
    write(
        "crates/alfars-distributed/src/ok.rs",
        "use alfars_persistence::legacy::worker_protocol::seal_worker_root;\n"
        "use alfars_persistence::legacy::research_transfer::ResearchTransferStore;\n",
    )
    write(
        "crates/alfars-lab/src/ok.rs",
        "use alfars_persistence::legacy::lab_compat::exchange::publish_staging;\n",
    )
    write(
        "crates/alfars-persistence/src/legacy/research_transfer.rs",
        "use crate::legacy::worker_protocol::secure_test_cache_root;\n",
    )
    write("crates/alfars-persistence/src/lib.rs", "pub mod legacy;\n")

    # Negative (disallowed): non-allowlisted external callers, core->legacy back-edges, bare `use crate::legacy;`
    write(
        "crates/alfars-lab/src/bad_worker.rs",
        "use alfars_persistence::legacy::worker_protocol::seal_worker_root;\n",
    )
    write(
        "crates/alfars-expr/src/bad_transfer.rs",
        "use alfars_persistence::legacy::research_transfer::ResearchTransferStore;\n",
    )
    write(
        "crates/alfars-persistence/src/checkpoint.rs",
        "use crate::legacy::lab_compat::exchange;\n",
    )
    write(
        "crates/alfars-persistence/src/windows_worker_fs.rs",
        "use crate::legacy;\n",
    )

    findings = cp.scan_legacy_quarantine(rules, tmp_path)
    joined = "\n".join(findings)
    assert "alfars-lab/src/bad_worker.rs:1" in joined
    assert "alfars-expr/src/bad_transfer.rs:1" in joined
    assert "alfars-persistence/src/checkpoint.rs:1" in joined
    assert "alfars-persistence/src/windows_worker_fs.rs:1" in joined
    assert "alfars-distributed/src/ok.rs" not in joined
    assert "alfars-lab/src/ok.rs" not in joined
    assert "alfars-persistence/src/legacy/research_transfer.rs" not in joined
    assert "alfars-persistence/src/lib.rs" not in joined

    # Negative (disallowed): root `lib.rs` re-exporting a quarantined legacy symbol
    write(
        "crates/alfars-persistence/src/lib.rs",
        "pub mod legacy;\npub use legacy::research_transfer::ResearchTransferStore;\n",
    )
    reexport_findings = cp.scan_legacy_quarantine(rules, tmp_path)
    assert any(
        "alfars-persistence/src/lib.rs:2" in f and "crate root must not re-export" in f
        for f in reexport_findings
    )


def test_alfars_persistence_forbid_inherent_impls_in_legacy(tmp_path: Path) -> None:
    rules = {
        "crates/alfars-persistence/src/legacy": [
            "PersistenceStore",
            "CheckpointStore",
            "WindowsCacheContext",
        ]
    }
    leg = tmp_path / "crates" / "alfars-persistence" / "src" / "legacy"
    leg.mkdir(parents=True)
    (leg / "ok.rs").write_text(
        "pub fn helper(_ctx: &crate::windows_worker_fs::WindowsCacheContext) {}\n",
        encoding="utf-8",
    )
    (leg / "bad.rs").write_text(
        "impl WindowsCacheContext {\n    pub fn leak(&self) {}\n}\n",
        encoding="utf-8",
    )
    findings = cp.scan_legacy_inherent_impls(rules, tmp_path)
    assert len(findings) == 1
    assert "bad.rs:1" in findings[0] and "WindowsCacheContext" in findings[0]


def test_strict_lint_ratchet_passes_and_rejects_missing_lint(tmp_path: Path) -> None:
    required = [
        "unreachable_pub",
        "unused_crate_dependencies",
        "clippy::expect_used",
        "clippy::print_stdout",
        "clippy::print_stderr",
        "clippy::unused_self",
        "clippy::allow_attributes_without_reason",
    ]
    good = tmp_path / "crates" / "alfars-good" / "src" / "lib.rs"
    good.parent.mkdir(parents=True)
    good.write_text(
        """\
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        unused_crate_dependencies,
        clippy::expect_used,
        clippy::print_stdout,
        clippy::print_stderr,
        clippy::unused_self,
        clippy::allow_attributes_without_reason,
    )
)]
""",
        encoding="utf-8",
    )

    bad = tmp_path / "crates" / "alfars-bad" / "src" / "lib.rs"
    bad.parent.mkdir(parents=True)
    bad.write_text(
        """\
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
        // clippy::expect_used (commented out — must not satisfy ratchet!)
        clippy::print_stdout,
    )
)]
""",
        encoding="utf-8",
    )

    cfg_ok = {
        "strict_lint_ratchet": {
            "required_lints": required,
            "crates": ["crates/alfars-good/src/lib.rs"],
        }
    }
    res_ok = cp.check_strict_lint_ratchet(cfg_ok, tmp_path)
    assert res_ok.passed, res_ok.findings

    cfg_bad = {
        "strict_lint_ratchet": {
            "required_lints": required,
            "crates": [
                "crates/alfars-good/src/lib.rs",
                "crates/alfars-bad/src/lib.rs",
                "crates/alfars-missing/src/lib.rs",
            ],
        }
    }
    res_bad = cp.check_strict_lint_ratchet(cfg_bad, tmp_path)
    assert not res_bad.passed
    joined = "\n".join(res_bad.findings)
    assert "alfars-bad/src/lib.rs" in joined
    assert "clippy::expect_used" in joined
    assert "unused_crate_dependencies" in joined
    assert "alfars-missing/src/lib.rs" in joined
    assert "alfars-good/src/lib.rs" not in joined


def test_repo_strict_lint_ratchet_and_diff_guard_config() -> None:
    cfg = cp.load_config(REPO_ROOT / "tools" / "policy.toml")
    slr = cfg["strict_lint_ratchet"]
    assert slr["crates"] == [
        "crates/alfars-core/src/lib.rs",
        "crates/alfars-contracts/src/lib.rs",
        "crates/alfars-finmath/src/lib.rs",
        "crates/alfars-persistence/src/lib.rs",
        "crates/alfars-expr/src/lib.rs",
        "crates/alfars-strat/src/lib.rs",
        "crates/alfars-risk/src/lib.rs",
        "crates/alfars-book/src/lib.rs",
        "crates/alfars-portfolio/src/lib.rs",
        "crates/alfars-executor/src/lib.rs",
        "crates/alfars-diag/src/lib.rs",
        "crates/alfars-audit/src/lib.rs",
        "crates/alfars-warehouse/src/lib.rs",
        "crates/alfars-mine/src/lib.rs",
        "crates/alfars-lab/src/lib.rs",
        "crates/alfars-distributed/src/lib.rs",
        "crates/alfars/src/lib.rs",
        "crates/alfars-server/src/main.rs",
        "crates/alfars-cli/src/lib.rs",
    ]
    assert set(slr["required_lints"]) == {
        "unreachable_pub",
        "unused_crate_dependencies",
        "clippy::expect_used",
        "clippy::print_stdout",
        "clippy::print_stderr",
        "clippy::unused_self",
        "clippy::allow_attributes_without_reason",
    }
    assert set(cfg["diff_guard"]["skip_zero_caller_crates"]) == {
        "alfars",
        "alfars-py",
        "alfars-cli",
        "alfars-server",
    }
    assert cp.check_strict_lint_ratchet(cfg, REPO_ROOT).passed


def test_diff_guard_zero_caller_pub_symbol_ratchet(tmp_path: Path) -> None:
    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    # Internal crate `alfars-core`: defines orphan pub fn, test-only pub fn, reexported-only pub struct,
    # pub(crate) helper, and wired pub fn called from another crate.
    write(
        "crates/alfars-core/src/lib.rs",
        "pub mod api;\npub use api::ReexportedOnly;\n",
    )
    write(
        "crates/alfars-core/src/api.rs",
        """\
pub fn orphan_zero_caller() -> i32 { 1 }
pub fn tested_only_caller() -> i32 { 2 }
pub struct ReexportedOnly;
pub(crate) fn internal_helper() -> i32 { 3 }
pub fn wired_prod_api() -> i32 { 4 }
pub fn moved_existing_api() -> i32 { 5 }
#[cfg(test)]
pub fn cfg_test_helper() -> i32 { 6 }
""",
    )
    # Cross-file test-only reference MUST NOT satisfy production caller requirement.
    write(
        "crates/alfars-core/tests/api_test.rs",
        "fn t() { let _ = alfars_core::api::tested_only_caller(); }\n",
    )
    # Real cross-file production caller for `wired_prod_api`.
    write(
        "crates/alfars-lab/src/consumer.rs",
        "pub fn use_it() -> i32 { alfars_core::api::wired_prod_api() }\n",
    )
    # L4 public surface crate (`alfars-py`) is exempt from zero-caller guard.
    write(
        "crates/alfars-py/src/surface.rs",
        "pub fn py_entrypoint() -> i32 { 99 }\n",
    )
    # Quarantined legacy tree is exempt.
    write(
        "crates/alfars-data/src/legacy/compat.rs",
        "pub fn quarantined_fn() -> i32 { 0 }\n",
    )

    cfg = {
        "unsafe_audit": {"allowed_files": {}},
        "diff_guard": {
            "skip_zero_caller_crates": ["alfars", "alfars-py", "alfars-cli", "alfars-server"]
        },
    }
    added = [
        ("crates/alfars-core/src/api.rs", 1, "pub fn orphan_zero_caller() -> i32 { 1 }"),
        ("crates/alfars-core/src/api.rs", 2, "pub fn tested_only_caller() -> i32 { 2 }"),
        ("crates/alfars-core/src/api.rs", 3, "pub struct ReexportedOnly;"),
        ("crates/alfars-core/src/api.rs", 4, "pub(crate) fn internal_helper() -> i32 { 3 }"),
        ("crates/alfars-core/src/api.rs", 5, "pub fn wired_prod_api() -> i32 { 4 }"),
        ("crates/alfars-core/src/api.rs", 6, "pub fn moved_existing_api() -> i32 { 5 }"),
        ("crates/alfars-core/src/api.rs", 8, "pub fn cfg_test_helper() -> i32 { 6 }"),
        ("crates/alfars-py/src/surface.rs", 1, "pub fn py_entrypoint() -> i32 { 99 }"),
        ("crates/alfars-data/src/legacy/compat.rs", 1, "pub fn quarantined_fn() -> i32 { 0 }"),
    ]
    findings = cp.scan_added_prod_lines(
        added, cfg, tmp_path, removed_pub_idents={"moved_existing_api"}
    )
    joined = "\n".join(findings)
    assert len(findings) == 3, findings
    assert "new pub symbol 'orphan_zero_caller' has 0 cross-file production callers" in joined
    assert "new pub symbol 'tested_only_caller' has 0 cross-file production callers" in joined
    assert "new pub symbol 'ReexportedOnly' has 0 cross-file production callers" in joined
    assert "internal_helper" not in joined
    assert "wired_prod_api" not in joined
    assert "moved_existing_api" not in joined
    assert "cfg_test_helper" not in joined
    assert "py_entrypoint" not in joined
    assert "quarantined_fn" not in joined


def test_diff_guard_rejects_bare_allow_and_accepts_reasoned_allow(tmp_path: Path) -> None:
    demo = tmp_path / "crates" / "alfars-lab" / "src" / "allows.rs"
    demo.parent.mkdir(parents=True)
    demo.write_text(
        """\
#![allow(clippy::too_many_arguments)]
#[allow(dead_code)]
fn bad_single() {}
#[allow(dead_code, reason = "pending B5 wiring")]
fn good_single() {}
#[allow(
    clippy::too_many_arguments,
    reason = "matches spec https://example.com/spec"
)]
fn good_multiline() {}
// #[allow(dead_code)]
#[cfg(test)]
mod tests {
    #[allow(dead_code)]
    fn test_only() {}
}
""",
        encoding="utf-8",
    )

    cfg = {"unsafe_audit": {"allowed_files": {}}}
    added = [
        ("crates/alfars-lab/src/allows.rs", 1, "#![allow(clippy::too_many_arguments)]"),
        ("crates/alfars-lab/src/allows.rs", 2, "#[allow(dead_code)]"),
        ("crates/alfars-lab/src/allows.rs", 4, '#[allow(dead_code, reason = "pending B5 wiring")]'),
        ("crates/alfars-lab/src/allows.rs", 6, "#[allow("),
        ("crates/alfars-lab/src/allows.rs", 11, "// #[allow(dead_code)]"),
        ("crates/alfars-lab/src/allows.rs", 14, "    #[allow(dead_code)]"),
    ]
    findings = cp.scan_added_prod_lines(added, cfg, tmp_path)
    joined = "\n".join(findings)
    assert len(findings) == 2, findings
    assert ":1 [bare_allow]" in joined
    assert ":2 [bare_allow]" in joined
    assert ":4 " not in joined
    assert ":6 " not in joined
    assert ":11 " not in joined
    assert ":14 " not in joined


def test_legacy_quarantine_blocks_alfars_facade_aliases(tmp_path: Path) -> None:
    rules = {
        "alfars_contracts::legacy": ["alfars-data"],
        "alfars_executor::legacy::research": ["alfars-lab"],
        "alfars_lab::legacy::research_bundle_legacy": ["alfars-py"],
    }

    def write(rel: str, body: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")

    # 1. Facade-aliased 3-segment legacy path inside crates/alfars/tests
    write(
        "crates/alfars/tests/x.rs",
        "use alfars::executor::legacy::research::ResearchConfig;\n",
    )
    # 2. Facade-aliased braced & glob legacy imports in another non-allowlisted crate
    write(
        "crates/alfars-server/src/braced.rs",
        "use alfars::executor::legacy::{research};\n",
    )
    write(
        "crates/alfars-server/src/glob.rs",
        "use alfars::executor::legacy::*;\n",
    )
    # 3. Bare re-export and crate:: alias inside crates/alfars/src/lib.rs
    write(
        "crates/alfars/src/lib.rs",
        "pub use alfars_lab as lab;\n"
        "pub use lab::legacy::research_bundle_legacy::Foo;\n",
    )
    write(
        "crates/alfars/src/sub.rs",
        "use crate::lab::legacy::research_bundle_legacy::Foo;\n",
    )
    # 4. Facade-aliased 2-segment legacy path in a non-allowlisted crate
    write(
        "crates/alfars-risk/src/two_seg.rs",
        "use alfars::contracts::legacy::Bar;\n",
    )
    # 5. Clean core facade imports (and comments) must produce 0 findings
    write(
        "crates/alfars/tests/clean.rs",
        "// historical note: alfars::executor::legacy::research\n"
        "use alfars::executor::T1Nav;\n"
        "use alfars::lab::AlfarsLab;\n",
    )

    findings = cp.scan_legacy_quarantine(rules, tmp_path)
    joined = "\n".join(findings)
    assert len(findings) == 6, findings
    assert "crates/alfars/tests/x.rs:1" in joined
    assert "crates/alfars-server/src/braced.rs:1" in joined
    assert "crates/alfars-server/src/glob.rs:1" in joined
    assert "crates/alfars/src/lib.rs:2" in joined
    assert "crates/alfars/src/sub.rs:1" in joined
    assert "crates/alfars-risk/src/two_seg.rs:1" in joined
    assert all("via facade alias" in f for f in findings)
    assert "clean.rs" not in joined

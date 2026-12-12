//! Shared real-lake Linux Opt fixture exposed under `#[cfg(any(test, feature = "test-support"))]`.

use alfars_audit::{AuditEngine, SignerHandle};
use alfars_core::ids::StorageHandle;
use alfars_core::time::FrozenClock;
use alfars_persistence::PersistenceStore;

use crate::error::LabError;
use crate::legacy::factor_warehouse::{
    FactorBatchTaskRequest, FactorCandidateSpec, LegacyLabWarehouseExt,
    load_factor_warehouse_config,
};
use crate::legacy::opt_portfolio_legacy::{LegacyLabOptExt, OptRunRecord};
use crate::legacy::strat_legacy::LegacyLabStratExt;
use crate::legacy::task_graph::records::PortfolioRecord;
use crate::legacy::task_graph::scheduler;
use crate::legacy::task_graph::{LegacyLabDataExt, LegacyLabTaskGraphExt};
use crate::session::AlfarsLab;

struct FixtureTempDir(std::path::PathBuf);

impl FixtureTempDir {
    fn new() -> std::io::Result<Self> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "alfars-real-opt-fixture-{}-{}-{nanos}",
            std::process::id(),
            seq,
        ));
        std::fs::create_dir(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for FixtureTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub struct RealOptFixture {
    pub lab: AlfarsLab,
    pub run: OptRunRecord,
    #[cfg(test)]
    pub(crate) recursive_run: Option<OptRunRecord>,
    #[cfg(test)]
    pub(crate) account_run: Option<(
        alfars_executor::legacy::account_matrix::AccountBacktestRecord,
        usize,
    )>,
    _directory: FixtureTempDir,
}

static REAL_OPT_FIXTURE: std::sync::OnceLock<Result<std::sync::Mutex<RealOptFixture>, LabError>> =
    std::sync::OnceLock::new();

fn fixture_err(context: &str, err: impl std::fmt::Display) -> LabError {
    LabError::Internal(format!("real Opt fixture ({context}): {err}"))
}

fn build_real_opt_fixture() -> Result<RealOptFixture, LabError> {
    let lake =
        alfars_data::testkit::require_tushare_root("lab_strat_to_neutral_book_real_data_restart");
    let directory = FixtureTempDir::new().map_err(|e| fixture_err("temp dir", e))?;
    let warehouse = directory.path().join("warehouse");
    let rule_root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rules/cn_cash_equity_v1");
    let config_path = directory.path().join("opt-real.toml");
    let config = format!(
        r#"version = 1

[env]
scope = "research"

[data]
calendar_source = "tushare_daily"

[data.routes]
"1d" = "stock_1d"

[[data.sources]]
name = "tushare_daily"
kind = "tushare"
transport = "FileScan"
params = {{ root = "{}" }}
rename = {{ ts_code = "symbol", trade_date = "trade_date", open = "open", close = "close", pre_close = "prev_close", vol = "volume", amount = "amount", adj_factor = "adj_factor" }}
derive = ["vwap"]

[[data.datasets]]
name = "stock_1d"
source = "tushare_daily"
frequency = "1d"

[[data.market_inputs]]
market = "CN"
frequency = "1d"
dataset = "stock_1d"

[[data.rule_catalogs]]
name = "cn_cash_equity_v1"
root = "{}"
format = "alfars-cn-cash-equity-rules-v1"
relative_path = "cn_cash_equity_v1.csv"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/c_20250612_10824490.shtml"
sha256 = "b727db65ec036fd36a4564a10c1edb996629418055991c131d49c39413e22526"
relative_path = "documents/sse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml"
sha256 = "497a836e6fee440b13865c648290fe55d708d2f8fb6ebcdfc4429e7c4afc4030"
relative_path = "documents/sse_rules_2026_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/repeal/rules/W020230217564423808793.pdf"
sha256 = "bb259bc453218c3a88cbe07d17dabe64dfd2cc00c39c08a11ae2cd8b05076263"
relative_path = "documents/szse_rules_2023_citation.txt"

[[data.rule_catalogs.documents]]
url = "https://docs.static.szse.cn/www/lawrules/rule/trade/current/W020260424690713155663.pdf"
sha256 = "9c55c2d77406fa0e06dbee05412c7a25626fdb981634b76bad457dc31944031c"
relative_path = "documents/szse_rules_2026_citation.txt"

[factor_warehouse]
format_version = 1
research_namespace = "rust-real-hs300-opt"
root = "{}"
max_artifact_bytes = 1073741824
max_inline_metadata_bytes = 262144
max_batch_metadata_bytes = 16777216
max_batch_metadata_rows = 10000
max_batch_candidates = 16
max_query_rows = 64
orphan_grace_micros = 86400000000

[factor_warehouse.research]
family_alias = "rust-real-hs300-opt"
family_description = "Real-lake Rust Factor-Strat-Opt journey"
market = "CN"
universe = "hs300_rust_opt"
fdr_method = "bh"
fdr_alpha = 0.99
minimum_effect = 0.070
desired_power = 0.51
actor = "rust-opt-acceptance"
window = ["2024-01-02", "2024-06-14"]
folds = [
  [["2024-01-02", "2024-02-29"], ["2024-03-01", "2024-03-29"]],
  [["2024-04-01", "2024-04-30"], ["2024-05-06", "2024-05-31"]],
]
final_holdout = ["2024-06-03", "2024-06-14"]
bins = 5
booksize = 1000000.0
capacity_booksize = 1000000.0
participation_cap = 0.05
max_task_allocation_bytes = 2147483648
"#,
        lake.display(),
        rule_root.display(),
        warehouse.display()
    );
    std::fs::write(&config_path, config).map_err(|e| fixture_err("write config", e))?;

    let env = alfars_data::from_config(&config_path)
        .map_err(|e| fixture_err("assemble real Data env", format!("{e:?}")))?;
    let dataset = env
        .datasets
        .iter()
        .find_map(|(name, handle)| (name == "stock_1d").then_some(*handle))
        .ok_or_else(|| LabError::Internal("stock_1d dataset handle missing".into()))?;
    let scope = env.scope.clone();
    let route = env
        .routes
        .get("1d")
        .cloned()
        .ok_or_else(|| LabError::Internal("1d route missing".into()))?;
    let cutoff = alfars_core::time::Timestamp::from_civil_utc(2026, 8, 27, 23, 59, 59, 999_999)
        .ok_or_else(|| LabError::Internal("invalid review cutoff".into()))?;
    let clock = FrozenClock::new(cutoff);
    let persistence = PersistenceStore::new(
        StorageHandle::new(8300),
        "opt-public-real-restart".to_string(),
    );
    let audit = AuditEngine::new(&clock, SignerHandle::new(), StorageHandle::new(8300));
    let mut lab = AlfarsLab::new(Box::new(clock), persistence, audit);
    lab.bind_data_pool(alfars_data::DataPool::new(alfars_core::ids::DataVersion {
        dataset,
        schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
        fingerprint: format!("config:{scope}:{route}"),
        created_at: alfars_core::time::Timestamp::from_micros(0),
        supersedes: None,
    }));
    lab.bind_profile(&scope, None);
    lab.bind_tushare_data_env(env);
    let (warehouse_config, profile) = load_factor_warehouse_config(&config_path)?
        .ok_or_else(|| LabError::Internal("warehouse profile missing".into()))?;
    lab.bind_factor_warehouse(warehouse_config, profile)?;
    lab.set_cutoff(cutoff)?;
    let start_date = alfars_core::time::Date::from_civil(2024, 1, 2)
        .ok_or_else(|| LabError::Internal("invalid start date".into()))?;
    let end_date = alfars_core::time::Date::from_civil(2024, 6, 14)
        .ok_or_else(|| LabError::Internal("invalid end date".into()))?;
    let data_range = alfars_core::time::DateRange::new(start_date, end_date)
        .ok_or_else(|| LabError::Internal("invalid data range".into()))?;
    lab.set_data_range(data_range)?;
    lab.universe_define("hs300_rust_opt", "hs300", Vec::new(), None)?;
    let data_env = lab
        .data_env_mut()
        .ok_or_else(|| LabError::Internal("Lab Data env missing".into()))?;
    scheduler::sync_dataset(
        data_env,
        "stock_1d",
        Some(data_range),
        alfars_data::SyncMode::FullBaseline,
    )?;

    let evidence = alfars_expr::legacy::registry::GateEvidence {
        definition_doc: "docs/user-guide/expression-engine.md".into(),
        inspection_report: "docs/developer/architecture/verification-and-oracles.md".into(),
        code_id: "src/expr/factor_warehouse.rs".into(),
        dependency_data: vec![dataset],
        version: "phase-two".into(),
        author: "rust-opt-acceptance".into(),
    };
    let declarations = [
        (
            "close-rank",
            "cs_rank(close)",
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
        ),
        (
            "close-rank-alias",
            "cs_rank(close)",
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
        ),
        (
            "close-rank-reverse",
            "cs_rank(close)",
            alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
        ),
        (
            "return-rank-reverse",
            "cs_rank(returns(close))",
            alfars_contracts::domain_ids::expr::FactorDirection::Reverse,
        ),
        (
            "return-rank-5-long",
            "cs_rank(ts_mean(returns(close), 5))",
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
        ),
        (
            "return-rank-10-long",
            "cs_rank(ts_mean(returns(close), 10))",
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
        ),
    ];
    let candidates = declarations
        .into_iter()
        .map(|(name, expression, direction)| FactorCandidateSpec {
            name: name.into(),
            tags: vec!["rust".into(), "real-lake".into(), "opt".into()],
            expression: expression.into(),
            evidence: evidence.clone(),
            market: "CN".into(),
            universe: "hs300_rust_opt".into(),
            direction,
            supersedes: None,
            revision_reason: None,
        })
        .collect();
    let request = lab.default_factor_batch_request(
        candidates,
        None,
        Some("real Rust Opt owner cohort".into()),
    )?;
    let task = FactorBatchTaskRequest::TestCohort(Box::new(request));
    let task_wire =
        serde_json::to_string(&task).map_err(|e| fixture_err("factor batch request wire", e))?;
    crate::legacy::factor_warehouse::research::run_factor_batch_task(
        &mut lab,
        &[task_wire, cutoff.micros().to_string(), "1".repeat(64)],
    )?;
    let page = lab.factor_list(
        Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Registered),
        Some(alfars_contracts::domain_ids::expr::FactorFreshness::Valid),
        None,
        &[],
        None,
        16,
    )?;
    let release_ids = page
        .records
        .iter()
        .map(|record| record.release_id.clone())
        .take(2)
        .collect::<Vec<_>>();
    if release_ids.len() != 2 {
        return Err(LabError::Internal(
            "real cohort must retain two Strat inputs".into(),
        ));
    }

    let lgbm = alfars_strat::LgbmTrainingDecl::new(
        10,
        std::collections::BTreeMap::from([
            ("objective".into(), "regression".into()),
            ("metric".into(), "l2".into()),
            ("boosting_type".into(), "gbdt".into()),
            ("num_leaves".into(), "7".into()),
            ("max_depth".into(), "3".into()),
            ("learning_rate".into(), "0.05".into()),
            ("n_estimators".into(), "2".into()),
            ("min_data_in_leaf".into(), "20".into()),
            ("feature_fraction".into(), "1.0".into()),
            ("bagging_fraction".into(), "1.0".into()),
            ("bagging_freq".into(), "0".into()),
            ("lambda_l1".into(), "0.0".into()),
            ("lambda_l2".into(), "0.0".into()),
            ("max_bin".into(), "255".into()),
            ("deterministic".into(), "true".into()),
            ("force_col_wise".into(), "true".into()),
        ]),
        17,
        1,
        32,
        4 * 1024 * 1024,
        32 * 1024 * 1024,
    )
    .map_err(|e| {
        fixture_err(
            "construct pinned native LightGBM declaration",
            format!("{e:?}"),
        )
    })?;
    let fit_start = alfars_core::time::Date::from_civil(2024, 1, 2)
        .ok_or_else(|| LabError::Internal("invalid fit start".into()))?;
    let fit_end = alfars_core::time::Date::from_civil(2024, 4, 30)
        .ok_or_else(|| LabError::Internal("invalid fit end".into()))?;
    let fit_window = alfars_core::time::DateRange::new(fit_start, fit_end)
        .ok_or_else(|| LabError::Internal("invalid fit window".into()))?;
    let infer_start = alfars_core::time::Date::from_civil(2024, 5, 6)
        .ok_or_else(|| LabError::Internal("invalid infer start".into()))?;
    let infer_end = alfars_core::time::Date::from_civil(2024, 5, 20)
        .ok_or_else(|| LabError::Internal("invalid infer end".into()))?;
    let inference_window = alfars_core::time::DateRange::new(infer_start, infer_end)
        .ok_or_else(|| LabError::Internal("invalid inference window".into()))?;
    let strat_request = alfars_strat::legacy::factor_warehouse::StratRunRequest {
        release_ids: release_ids.clone(),
        method: alfars_strat::legacy::factor_warehouse::SynthesisMethod::Model(
            alfars_strat::legacy::factor_warehouse::native_lightgbm_model_id(),
        ),
        lgbm: Some(lgbm),
        fit_window,
        inference_window,
        mapping: alfars_contracts::alpha::signal::SignalMapping::new(
            alfars_contracts::alpha::signal::MappingShape::ZScore,
            None,
            alfars_contracts::alpha::signal::SignConvention::AsIs,
        ),
        benchmark: alfars_strat::legacy::factor_warehouse::StratBenchmarkDecl {
            inverse_volatility_lookback_days: 8,
            inverse_volatility_min_observations: 5,
            inverse_volatility_floor: 1e-6,
            minimum_pairs_per_date: 20,
        },
        max_task_allocation_bytes: 2 * 1024 * 1024 * 1024,
    };
    let strat_preparation = lab.prepare_strat(strat_request)?;
    let strat = lab.complete_strat(&strat_preparation.preparation_id)?;
    if strat.model_artifact_fingerprint.is_none() {
        return Err(LabError::Internal(
            "the primary real Factor -> Strat -> Opt journey must use the native LightGBM model"
                .into(),
        ));
    }

    let rebalance_at = alfars_core::time::Timestamp::from_civil_utc(2024, 5, 20, 7, 0, 0, 0)
        .ok_or_else(|| LabError::Internal("invalid rebalance timestamp".into()))?;
    let opt_request = alfars_book::legacy::neutral_qp::OptRunRequest {
        strat_fingerprint: strat.deterministic_fingerprint.clone(),
        rebalance_at,
        previous_run: None,
        universe_name: "hs300_rust_opt".into(),
        return_dataset_name: "stock_1d".into(),
        style_set: alfars_book::legacy::neutral_qp::ChinaStyleExposureSet {
            dimensions: release_ids
                .into_iter()
                .enumerate()
                .map(|(index, release_id)| {
                    alfars_book::legacy::neutral_qp::ChinaStyleExposureDimension {
                        name: format!("expr_style_{index}"),
                        release_id,
                        preprocess: alfars_risk::ExposurePreprocessDeclaration {
                            winsorize_quantile: Some(0.01),
                            standardize: true,
                        },
                    }
                })
                .collect(),
        },
        covariance: alfars_risk::LedoitWolfDeclaration {
            lookback_sessions: 2,
            minimum_observations: 2,
        },
        objective: alfars_book::legacy::neutral_qp::NeutralObjectiveDeclaration {
            risk_aversion: 1.0,
            turnover_l2: 0.0,
            regularization_l2: 1e-6,
        },
        solver: alfars_book::ClarabelSolverDeclaration {
            tolerance: 1e-14,
            max_iterations: 500,
        },
        constraints: alfars_book::legacy::neutral_qp::NeutralConstraintDeclaration {
            max_position: Some(0.1),
            industry_neutral: true,
            style_neutral: true,
        },
        max_task_allocation_bytes: 2 * 1024 * 1024 * 1024,
    };
    let opt_preparation = lab.prepare_opt(opt_request)?;
    let completed = lab.complete_opt(&opt_preparation)?;
    let reopened = lab.get_opt(completed.id())?;
    if reopened != completed {
        return Err(LabError::Internal(
            "restart-recomputed Opt run differs from completed run".into(),
        ));
    }
    if reopened.comparison().status() != "solved" {
        return Err(LabError::Internal(format!(
            "expected solved Opt comparison status, got {:?}",
            reopened.comparison().status()
        )));
    }
    if reopened.book().weights_artifact() != reopened.weights_artifact().as_str() {
        return Err(LabError::Internal(
            "Opt book weights artifact differs from run weights artifact".into(),
        ));
    }
    let portfolio = scheduler::run_portfolio(&[
        serde_json::json!({ "fingerprint": reopened.book().fingerprint() }).to_string(),
    ])?;
    let wire = portfolio
        .strip_prefix("portfolio:")
        .ok_or_else(|| LabError::Internal("portfolio artifact prefix missing".into()))?;
    let record: PortfolioRecord =
        serde_json::from_str(wire).map_err(|e| fixture_err("portfolio owner wire", e))?;
    if record.book_fingerprint != reopened.book().fingerprint() {
        return Err(LabError::Internal(
            "portfolio record book fingerprint mismatch".into(),
        ));
    }
    Ok(RealOptFixture {
        lab,
        run: reopened,
        #[cfg(test)]
        recursive_run: None,
        #[cfg(test)]
        account_run: None,
        _directory: directory,
    })
}

pub fn real_opt_fixture() -> Result<std::sync::MutexGuard<'static, RealOptFixture>, LabError> {
    let mutex = REAL_OPT_FIXTURE
        .get_or_init(|| build_real_opt_fixture().map(std::sync::Mutex::new))
        .as_ref()
        .map_err(Clone::clone)?;
    mutex
        .lock()
        .map_err(|_| LabError::Internal("real Opt fixture lock poisoned".into()))
}

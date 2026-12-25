//! `alfars` — pure-Rust facade for the `alfa.rs` point-in-time quantitative research,
//! portfolio optimization, execution simulation, and diagnostics workspace.
//!
//! This crate re-exports all 18 `L0`–`L3` domain crates behind a single `#![forbid(unsafe_code)]`
//! entry point with zero Python/PyO3 dependencies. Python bindings (`pip install alfars`) live in
//! the sibling `crates/alfars-py` crate.
//!
//! # Installation
//!
//! ```sh
//! cargo add alfars
//! ```
//!
//! Or in `Cargo.toml` (enable the optional `gpu` feature for CUDA-accelerated Tier-1 matrix
//! screening):
//!
//! ```toml
//! [dependencies]
//! alfars = "0.6"
//! ```
//!
//! # Workspace Module Map (`L0` → `L3`)
//!
//! Dependencies flow strictly downward across layers, keeping heavy native/solver dependencies
//! isolated to their owning crates:
//!
//! | Layer | Module | Responsibility |
//! |---|---|---|
//! | **L0a** | [`core`] ([`time`], [`ids`], [`codec`], [`provenance`]) | Calendars, PIT visibility semantics, canonical codecs, typed IDs, build provenance (zero OS deps) |
//! | **L0b** | [`contracts`] | Cross-layer market, alpha, trading, and governance DTOs & read-only view traits |
//! | **L0** | [`finmath`] | Scalar financial math solvers (distributions, BSM/Black-76/Bachelier IV, bond YTM, CB tree, Merton DD) |
//! | **L1** | [`data`] | Read-only Arrow/Parquet 60.2 columnar scans, AkShare/Tushare/ClickHouse sources, PIT joins, panels & feeds |
//! | **L1** | [`persistence`] | OS atomic FS, exclusive file locks, `lz4` compression, SHA-256 CAS blobs, checkpoints & hash-chained WAL |
//! | **L2** | [`expr`] | Checked AST/DAG expression compiler, cross-factor CSE, high-precision TS/CS kernels & 450-factor Alpha Zoo ([`alpha158_catalog`], [`alpha101_catalog`], [`alpha191_catalog`]) |
//! | **L2a** | [`learn`] | Pure numerical & tensor causal ML/DL engine: walk-forward schedulers, linear models, pure-Rust ArborSum GBDT, cross-impact & optional Burn neural backend |
//! | **L2** | [`strat`] | Financial domain modeling workflows, causal online experts, parallel signal blending & direct-weight guardrails |
//! | **L2** | [`risk`] | Blocked/SPD & low-rank Ledoit-Wolf / EWMA covariance, PSD conditioning, attribution & cross-sectional styles |
//! | **L2** | [`book`] | Heuristic Top-K, exact KKT simplex, linearly constrained dense/low-rank Clarabel QP & Spinu ERC risk budgeting |
//! | **L2** | [`portfolio`] | Multi-sleeve causal blending, MTM valuation, deadzone filtering, canonical lot rounding & rebalance planning |
//! | **L2** | [`executor`] | Tier-1 matrix NAV, Tier-2 compounding NAV account settlement, intraday snapshot & FIFO MBO LOB matching |
//! | **L2** | [`diag`] | Cross-sectional Rank IC & Newey-West HAC, BH/BY-FDR, DSR, CSCV-PBO, quantile geometry & PM tearsheets |
//! | **L3** | [`audit`] | Hash-chained WAL audit engine, factor decision ledgers, promotion verification & post-trade reconciliation |
//! | **L3** | [`warehouse`] | Content-addressed artifact registry, `ResearchRw`/`ProductionRo` isolation & declarative factor catalog |
//! | **L3** | [`mine`] | Deterministic GP expression mining, checked grammar admission & audited LLM provider transport |
//! | **L3** | [`lab`] | Session lifecycle (`AlfarsLab`), PIT `cutoff`/epoch guards, `Pipeline`, `TrialLedger` & `FactorBoardServer` |
//! | **L3** | [`distributed`] | Single-authority distributed research coordinator, headless worker runtime & coordination audit replay |
//!
//! # Quickstart
//!
//! Parse and validate a factor expression, solve a box-constrained L1-turnover simplex portfolio
//! via [`book::solve_kkt_section`], evaluate Tier-1 compounding NAV via [`executor::t1_nav`], and
//! check cross-sectional Rank IC via [`diag::rank_ic`] on synthetic inputs:
//!
//! ```rust
//! use alfars::book::{KktSolveParams, solve_kkt_section};
//! use alfars::diag::rank_ic;
//! use alfars::executor::{NavMode, T1CostDecl, t1_nav};
//! use alfars::expr::{OperatorRegistry, parse_checked_expression};
//!
//! // 1. Parse and validate a factor expression + inspect built-in Alpha158 catalog
//! let registry = OperatorRegistry::platform();
//! let expr = parse_checked_expression(
//!     "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
//!     &registry,
//! )
//! .map_err(|e| format!("{e:?}"))?;
//! let warmup = expr
//!     .warmup_requirements(&registry)
//!     .map_err(|e| format!("{e:?}"))?;
//! assert!(warmup.minimum_observations >= 20);
//! assert_eq!(alfars::alpha158_catalog().len(), 158);
//!
//! // 2. Solve an exact KKT capped-simplex portfolio on a synthetic 3-asset signal
//! let alpha = [0.8, 0.2, -0.4];
//! let h_prev = [1.0 / 3.0; 3];
//! let lb = [0.0; 3];
//! let ub = [0.6; 3];
//! let params = KktSolveParams {
//!     gamma: 4.0,
//!     lam_tc: 0.05,
//!     target_sum: 1.0,
//!     ..KktSolveParams::default()
//! };
//! let weights = solve_kkt_section(&alpha, &h_prev, &lb, &ub, None, &params)
//!     .map_err(|e| format!("{e:?}"))?;
//! assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-9);
//! assert!(weights[0] > weights[2]);
//!
//! // 3. Evaluate Tier-1 compounding NAV and cross-sectional Spearman Rank IC
//! let closes = vec![vec![10.2, 20.1, 15.0], vec![10.5, 20.0, 14.7]];
//! let exec_px = vec![vec![10.0, 20.0, 15.0], vec![10.3, 20.1, 14.9]];
//! let nav = t1_nav(
//!     &[weights.clone(), weights],
//!     &closes,
//!     &exec_px,
//!     &T1CostDecl::defaults(),
//!     1.0,
//!     NavMode::Compound,
//!     None,
//!     None,
//! );
//! assert_eq!(nav.nav.len(), 3);
//! assert!(nav.nav[2].is_finite() && nav.nav[2] > 0.0);
//!
//! let realized_ret = [0.03, 0.005, -0.02];
//! let ic = rank_ic(&alpha, &realized_ret);
//! assert!(ic.is_some_and(|v| v > 0.99));
//! # Ok::<(), String>(())
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        unreachable_pub,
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

pub use alfars_audit as audit;
pub use alfars_book as book;
pub use alfars_contracts as contracts;
pub use alfars_core as core;
pub use alfars_core::{codec, ids, provenance, time};
pub use alfars_data as data;
pub use alfars_diag as diag;
pub use alfars_distributed as distributed;
pub use alfars_executor as executor;
pub use alfars_expr as expr;
pub use alfars_expr::catalog::{
    ALPHA101_INDUSTRY_EXPRESSIONS, ALPHA101_PRICE_VOLUME_EXPRESSIONS, ALPHA158_EXPRESSIONS,
    ALPHA191_BENCHMARK_EXPRESSIONS, ALPHA191_PRICE_VOLUME_EXPRESSIONS, alpha101_catalog,
    alpha101_expressions, alpha101_industry_catalog, alpha101_price_volume_catalog,
    alpha158_catalog, alpha191_benchmark_catalog, alpha191_catalog, alpha191_expressions,
    alpha191_price_volume_catalog,
};
pub use alfars_finmath as finmath;
pub use alfars_lab as lab;
pub use alfars_learn as learn;
pub use alfars_mine as mine;
pub use alfars_persistence as persistence;
pub use alfars_portfolio as portfolio;
pub use alfars_risk as risk;
pub use alfars_strat as strat;
pub use alfars_warehouse as warehouse;

pub use lab::{
    BatchOrthIcReport, BatchOrthIcRequest, BatchOrthIcRow, CrossImpactResearchReport,
    IntradayDayOfiReport, IntradayResearchLab, IntradaySymbolOfiReport, ResearchBundleError,
    compiled_features, evaluate_batch_orthogonal_ic, normalize_weighted_benchmark_matrix,
    run_weighted_benchmark,
};
pub use persistence::{
    PersistenceLimits, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};

#[cfg(test)]
mod facade_surface_tests {
    use std::any::TypeId;

    #[test]
    fn all_l0_through_l3_modules_are_reachable_through_facade() {
        // L0a (`alfars_core`)
        let inst = crate::core::ids::InstrumentId::new(7);
        assert_eq!(inst.as_u64(), 7);
        assert_eq!(crate::codec::json::JsonLimits::DEFAULT_MAX_DEPTH, 64);
        assert!(!crate::provenance::git_hash().is_empty());
        let date = crate::time::Date::from_civil(2024, 1, 2).expect("valid civil date");
        assert!(date.days() > 0);

        // L0b (`alfars_contracts`) & Standalone L0 (`alfars_finmath`)
        let _missing = crate::contracts::market::missing::MissingReason::NotInUniverse;
        let call = crate::finmath::bs_call_scalar(100.0, 100.0, 1.0, 0.2, 0.03, 0.0);
        assert!(call.is_finite() && call > 0.0);

        // L1 (`alfars_data`, `alfars_persistence`)
        let catalog = crate::data::CanonicalFieldCatalog::seed();
        assert!(catalog.lookup("1d", "close").is_some());
        let _store = crate::persistence::PersistenceStore::new(
            crate::ids::StorageHandle::new(1),
            "facade-test".into(),
        );
        let _limits_type = TypeId::of::<crate::PersistenceLimits>();
        let _cfg_type = TypeId::of::<crate::ResearchLocalPersistenceConfig>();
        let _store_type = TypeId::of::<crate::ResearchLocalPersistenceStore>();

        // L2 (`learn`, `expr`, `risk`, `strat`, `book`, `portfolio`, `executor`, `diag`)
        assert_eq!(crate::learn::nn_feature_enabled(), cfg!(feature = "nn"));
        let registry = crate::expr::OperatorRegistry::platform();
        assert!(!registry.list().is_empty());
        assert_eq!(crate::alpha158_catalog().len(), 158);
        assert_eq!(crate::alpha101_catalog().len(), 101);
        assert_eq!(crate::alpha191_catalog().len(), 191);
        let _risk_id = crate::risk::RiskModelId::new(1);
        assert!(!crate::strat::NATIVE_LGBM_PACKAGE_VERSION.is_empty());
        let _book_mode = crate::book::PortfolioMode::LongOnly;
        let _rounding = crate::portfolio::LotRoundingPolicy::Floor;
        let _nav_mode = crate::executor::NavMode::Compound;
        assert_eq!(crate::diag::TRADING_DAYS_PER_YEAR, 252.0);

        // L3 (`audit`, `warehouse`, `mine`, `lab`, `distributed`)
        let _signer = crate::audit::SignerHandle::new();
        let _role = crate::warehouse::FactorRole::Alpha;
        assert!(crate::mine::MAX_MINE_EXPR_DEPTH > 0);
        let _gate = crate::lab::GateKind::PreFlight;
        let feats = crate::lab::compiled_features();
        assert_eq!(feats.get("nn").copied(), Some(cfg!(feature = "nn")));
        let _err_type = TypeId::of::<crate::ResearchBundleError>();
        let _dist_state = crate::distributed::MiningWaveState::Draft;
    }

    #[test]
    fn core_reexports_are_type_identical_to_root_shortcuts() {
        assert_eq!(
            TypeId::of::<crate::time::Date>(),
            TypeId::of::<crate::core::time::Date>()
        );
        assert_eq!(
            TypeId::of::<crate::ids::InstrumentId>(),
            TypeId::of::<crate::core::ids::InstrumentId>()
        );
        assert_eq!(
            TypeId::of::<crate::codec::json::JsonLimits>(),
            TypeId::of::<crate::core::codec::json::JsonLimits>()
        );
    }
}

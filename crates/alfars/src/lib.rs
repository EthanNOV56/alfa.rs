//! `alfars` — 100% legacy-free pure-Rust workspace facade re-exporting all 17 L0–L3 domain crates.
//!
//! Python/PyO3 bindings live in the dedicated L4 crate `crates/alfars-py`.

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
pub use alfars_mine as mine;
pub use alfars_persistence as persistence;
pub use alfars_portfolio as portfolio;
pub use alfars_risk as risk;
pub use alfars_strat as strat;
pub use alfars_warehouse as warehouse;

pub use lab::ResearchBundleError;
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

        // L2 (`expr`, `risk`, `strat`, `book`, `portfolio`, `executor`, `diag`)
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

//! alfars — Pure-Rust workspace facade re-exporting all domain crates.
//!
//! Python/PyO3 bindings live in the dedicated L4 crate `crates/alfars-py`.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub use alfars_audit as audit;
pub use alfars_book as book;
pub use alfars_core::{codec, provenance, time};
pub use alfars_data as data;
pub use alfars_diag as diag;
pub use alfars_distributed as distributed;
pub use alfars_executor as executor;
pub use alfars_expr as expr;
pub use alfars_lab as lab;
pub use alfars_mine as mine;
pub use alfars_persistence as persistence;
pub use alfars_portfolio as portfolio;
pub use alfars_risk as risk;
pub use alfars_strat as strat;
pub use alfars_warehouse as warehouse;

pub use lab::ResearchBundleError;
pub use lab::legacy::research_bundle_legacy::{
    RESEARCH_BUNDLE_FORMAT, RESEARCH_BUNDLE_FORMAT_VERSION, RESEARCH_BUNDLE_ID_PREFIX,
    RESEARCH_BUNDLE_MEDIA_TYPE, ResearchBundleArchitecture, ResearchBundleCodeHash,
    ResearchBundleCodeHashRole, ResearchBundleComposition, ResearchBundleEdge,
    ResearchBundleEdgeRole, ResearchBundleEdgeTarget, ResearchBundleEndianness,
    ResearchBundleExecutionTarget, ResearchBundleImportReceipt, ResearchBundleLimits,
    ResearchBundleManifest, ResearchBundleOperatingSystem, ResearchBundleOwnerCodec,
    ResearchBundleOwnerDescriptor, ResearchBundleOwnerKind, ResearchBundleProducer,
    ResearchBundleRoot, ResearchBundleRootRecord,
};
pub use persistence::{
    PersistenceLimits, ResearchLocalPersistenceConfig, ResearchLocalPersistenceStore,
};

#[cfg(test)]
mod b23_public_surface_tests {
    use std::path::Path;

    use crate::lab::legacy::opt_portfolio_legacy::{LegacyLabOptExt, OptRunRecord};
    use crate::lab::legacy::research_bundle_legacy::LegacyLabBundleExt;
    use crate::lab::legacy::strat_legacy::LegacyLabStratExt;
    use crate::lab::{AlfarsLab, LabError};
    use crate::strat::legacy::factor_warehouse::StratRecord;
    use crate::{
        ResearchBundleImportReceipt, ResearchBundleLimits, ResearchBundleManifest,
        ResearchBundleRoot, ResearchBundleRootRecord,
    };
    use alfars_contracts::domain_ids::opt::OptRunId;

    #[test]
    fn research_bundle_public_rust_python_surface_exact() {
        let _: fn(&AlfarsLab, &str, usize, usize) -> Result<StratRecord, LabError> =
            AlfarsLab::committed_strat;
        let _: fn(&AlfarsLab, &OptRunId, usize, usize) -> Result<OptRunRecord, LabError> =
            AlfarsLab::committed_opt;
        let _: fn(
            &AlfarsLab,
            &[ResearchBundleRoot],
            &Path,
            &ResearchBundleLimits,
        ) -> Result<ResearchBundleManifest, LabError> = AlfarsLab::export_research_bundle;
        let _: fn(
            &AlfarsLab,
            &Path,
            &ResearchBundleLimits,
        ) -> Result<ResearchBundleImportReceipt, LabError> = AlfarsLab::import_research_bundle;
        let _: fn(&AlfarsLab, &str, usize, usize) -> Result<ResearchBundleManifest, LabError> =
            AlfarsLab::research_bundle_manifest;
        let _: fn(
            &AlfarsLab,
            &ResearchBundleManifest,
            &ResearchBundleRoot,
            usize,
            usize,
        ) -> Result<ResearchBundleRootRecord, LabError> = AlfarsLab::reopen_research_bundle_root;

        let rust = include_str!("../../../crates/alfars-lab/src/legacy/research_bundle_legacy.rs");
        let pybind = concat!(
            include_str!("../../../crates/alfars-py/src/lib.rs"),
            include_str!("../../../crates/alfars-py/src/bundle.rs"),
            include_str!("../../../crates/alfars-py/src/ns/bundle.rs"),
            include_str!("../../../crates/alfars-py/src/lab.rs"),
        );
        let bundle_ns = include_str!("../../../crates/alfars-py/src/ns/bundle.rs");
        let stub = include_str!("../../../py-alfars/alfars/__init__.pyi");
        for name in [
            "ResearchBundleRoot",
            "ResearchBundleManifest",
            "ResearchBundleImportReceipt",
        ] {
            assert!(rust.contains(name));
            assert!(pybind.contains(name));
            assert!(stub.contains(name));
        }
        for method in [
            "export_research_bundle",
            "import_research_bundle",
            "research_bundle_manifest",
            "reopen_research_bundle_root",
        ] {
            assert!(rust.contains(method));
            assert!(pybind.contains(method));
        }
        for method in ["export", "import_file", "manifest", "reopen"] {
            assert!(bundle_ns.contains(&format!("fn {method}(")));
            assert!(stub.contains(&format!("def {method}(")));
        }
        for retired_misspelling in ["get_strat_committed", "get_opt_committed"] {
            assert!(!rust.contains(retired_misspelling));
            assert!(!pybind.contains(retired_misspelling));
            assert!(!stub.contains(retired_misspelling));
        }
    }
}

#[cfg(test)]
mod b24_public_surface_tests {
    #[test]
    fn distributed_mining_public_rust_python_surface_exact() {
        let pybind = concat!(
            include_str!("../../../crates/alfars-py/src/lib.rs"),
            include_str!("../../../crates/alfars-py/src/cluster_warehouse.rs"),
            include_str!("../../../crates/alfars-py/src/ns/cluster.rs"),
            include_str!("../../../crates/alfars-py/src/ns/mine.rs"),
            include_str!("../../../crates/alfars-py/src/lab.rs"),
        );
        let cluster_ns = include_str!("../../../crates/alfars-py/src/ns/cluster.rs");
        let mine_ns = include_str!("../../../crates/alfars-py/src/ns/mine.rs");
        let init = include_str!("../../../py-alfars/alfars/__init__.py");
        let stub = include_str!("../../../py-alfars/alfars/__init__.pyi");
        let added = [
            "FactorResearchProfile",
            "DistributedTaskLimits",
            "MiningWaveSpec",
            "MiningWave",
            "ResearchWorkerSession",
            "ResearchWorkerDrainReceipt",
        ];
        for name in added {
            assert!(pybind.contains(&format!("name = \"{name}\"")));
            assert!(init.contains(&format!("    {name},")));
            assert!(init.contains(&format!("\"{name}\"")));
            assert!(stub.contains(&format!("class {name}:")));
            assert!(stub.contains(&format!("    \"{name}\",")));
        }
        assert!(mine_ns.contains("name = \"MineNS\""));
        assert!(cluster_ns.contains("name = \"ClusterNS\""));
        assert!(stub.contains("class MineNS:"));
        assert!(stub.contains("class ClusterNS:"));
        for method in [
            "snapshot",
            "start",
            "stop",
            "create",
            "wave",
            "start_discovery",
            "workers",
            "drain",
            "close_discovery",
            "admit",
        ] {
            assert!(cluster_ns.contains(&format!("fn {method}(")));
            assert!(stub.contains(&format!("    def {method}(")));
        }
    }
}

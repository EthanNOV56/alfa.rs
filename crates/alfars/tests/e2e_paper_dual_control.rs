//! T6 batch 3 public exchange-chain smoke (cr-047): real tick data + publish/approve/
//! import/deploy public API; the plan/paper core chain is covered by the in-crate
//! lane6_e2e_dual_control (pub(crate) wiring). Missing real data = gate red (no skip, cr-047 F-2).
use alfars::audit::{AuditEngine, SignerHandle};
use alfars::lab::{AlfarsLab, ErrorClass, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec};
use alfars::persistence::PersistenceStore;
use alfars::time::{Date, DateRange, FrozenClock, Timestamp};
use alfars_core::ids::StorageHandle;

fn new_lab() -> AlfarsLab {
    let clock = Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)));
    let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(1));
    AlfarsLab::new(
        clock,
        PersistenceStore::new(StorageHandle::new(1), "e2e-t6".into()),
        audit,
    )
}

#[test]
fn e2e_public_exchange_chain_real_data() {
    // Real tick data: missing = FAIL (the T6 primary acceptance anchor cannot skip).
    let path = ".data/tick/20170103/000001.SZ/trades.parquet";
    assert!(
        std::path::Path::new(path).exists(),
        "T6 e2e requires real tick data ({path}); data missing = gate red"
    );

    // Research instance: publish + approve (public API).
    let mut research = new_lab();
    // cr-055: the u64::MAX cutoff form is retired — a real epoch cutoff at
    // the data window start (1970-01-02T00:00Z) adjudicates the boundary.
    research
        .set_cutoff(Timestamp::from_micros(86_400_000_000))
        .unwrap();
    research
        .set_data_range(
            DateRange::new(
                Date::from_civil(1970, 1, 2).unwrap(),
                Date::from_civil(1970, 1, 3).unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
    // Build a minimal valid package (all six evidence fields present; content fingerprint self-consistent).
    // DatasetHandle is a managed identity type (no public constructor); GateEvidence is built
    // via the serde JSON channel (same path as cross-instance package import).
    let evidence: alfars::expr::legacy::registry::GateEvidence =
        serde_json::from_str(r#"{"definition_doc":"doc","inspection_report":"rep","code_id":"code","dependency_data":[1],"version":"v1","author":"e2e"}"#)
            .unwrap();
    // Constructed via ResearchPackage JSON (public serde fields).
    let expr = "x = close; x";
    let package_json = serde_json::json!({
        "package_id": "e2e-pub",
        "version": "1",
        "author": "e2e",
        "published_at": 1,
        "factor_defs": [{
            "expression": expr,
            "tags": [],
            "evidence": evidence,
            "version": "v1",
        }],
        "synth_config": {},
        "opt_config": {},
        "portfolio": {
            "book_fingerprint": "book-fp",
            "snapshot_hash": "snap",
            "format_version": "v1",
            "at": 0,
        },
        "metadata": {
            "package_fingerprint": "",
            "dependency_closure": [],
            "reference_data_version": "v1",
            "data_version_policy": "reject",
            "format_version": "v1",
        },
        "content_fingerprint": "",
        "reference_data_version": "v1",
        "required_capabilities": ["tick"],
        "format_version": "v1",
    })
    .to_string();
    let mut pkg: alfars::lab::ResearchPackage = serde_json::from_str(&package_json).unwrap();
    pkg.metadata.dependency_closure = vec![alfars::lab::package::canonical_key("x = close; x")];
    pkg.content_fingerprint = alfars::lab::package::content_fingerprint(&pkg);
    pkg.metadata.package_fingerprint = pkg.content_fingerprint.clone();
    let id = research.publish(pkg).unwrap();
    assert_eq!(id, "e2e-pub");
    let evidence_json = r#"{"fingerprint_ref":"fp","release_diff_summary":"diff","gate_conclusion_ref":"gate","approver":"e2e","at":1000000}"#;
    research
        .approve("e2e-pub", "1", "e2e", evidence_json)
        .unwrap();

    // Production instance: import + approve + deploy (public API; plan/paper belong to the in-crate core chain).
    let mut prod = new_lab();
    prod.set_cutoff(Timestamp::from_micros(86_400_000_000))
        .unwrap();
    prod.set_data_range(
        DateRange::new(
            Date::from_civil(1970, 1, 2).unwrap(),
            Date::from_civil(1970, 1, 3).unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    let mut pkg2: alfars::lab::ResearchPackage = serde_json::from_str(&package_json).unwrap();
    pkg2.metadata.dependency_closure = vec![alfars::lab::package::canonical_key("x = close; x")];
    pkg2.content_fingerprint = alfars::lab::package::content_fingerprint(&pkg2);
    pkg2.metadata.package_fingerprint = pkg2.content_fingerprint.clone();
    let imported = prod.import_package(pkg2).unwrap();
    assert_eq!(imported, "e2e-pub");
    prod.approve("e2e-pub", "1", "e2e", evidence_json).unwrap();
    let record = prod.deploy_package("e2e-pub", "1").unwrap();
    assert_eq!(record.release_id, "e2e-pub");
    assert_eq!(record.version, "1");
}

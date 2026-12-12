//! Research package exchange types + validation (lab-surface §1.8 / §3.5-quin,
//! persistence-surface §9-bis; algo lab-orchestration A-16/A-18, cr-046).

use crate::Sha256Hasher;

use crate::error::LabError;
use crate::legacy::task_graph::records::PortfolioRecord;
use alfars_contracts::domain_ids::audit::DecisionEventId;
use alfars_contracts::domain_ids::expr::FactorReleaseId;
use alfars_expr::OperatorRegistry;
use alfars_warehouse::{
    FactorValueId, FamilyPolicyId, HypothesisAttemptId, HypothesisFamilyId,
    MultipleTestingSnapshotId, OutOfSampleLedgerEntryId, PerformanceSnapshotId, WarehouseBatchId,
};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackagedAdmissionEvidence {
    pub family_id: HypothesisFamilyId,
    pub policy_id: FamilyPolicyId,
    pub attempt_id: HypothesisAttemptId,
    pub value_id: FactorValueId,
    pub performance_id: PerformanceSnapshotId,
    pub multiple_testing_snapshot_id: MultipleTestingSnapshotId,
    pub out_of_sample_entry_id: OutOfSampleLedgerEntryId,
    pub decision_event_id: DecisionEventId,
    pub warehouse_batch_id: WarehouseBatchId,
    pub source_batch_digest: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorPackageRelease {
    pub input: alfars_expr::legacy::factor_warehouse::CheckedFactorReleaseInput,
    pub source_admission: PackagedAdmissionEvidence,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FactorPackageReleaseWire {
    input: Vec<u8>,
    source_admission: PackagedAdmissionEvidence,
}

impl serde::Serialize for FactorPackageRelease {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        FactorPackageReleaseWire {
            input: self
                .input
                .encode_canonical(&OperatorRegistry::platform())
                .map_err(|error| serde::ser::Error::custom(format!("{error:?}")))?,
            source_admission: self.source_admission.clone(),
        }
        .serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for FactorPackageRelease {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = FactorPackageReleaseWire::deserialize(deserializer)?;
        let input =
            alfars_expr::legacy::factor_warehouse::CheckedFactorReleaseInput::decode_canonical(
                &wire.input,
                &OperatorRegistry::platform(),
            )
            .map_err(|error| serde::de::Error::custom(format!("{error:?}")))?;
        Ok(Self {
            input,
            source_admission: wire.source_admission,
        })
    }
}

/// Artifact metadata (cr-046): dependency closure (semantic keys = set of expression canonical keys),
/// reference-data version, data-version policy (reject|warn), format version.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactMeta {
    pub package_fingerprint: String,
    pub dependency_closure: Vec<FactorReleaseId>,
    pub reference_data_version: String,
    pub data_version_policy: String,
    pub format_version: String,
}

/// Cross-machine research artifact package (cr-039 appendix 4 §2.6 / cr-046): zero data-backend
/// references; declares only fields/frequency/window/semantics.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ResearchPackage {
    pub package_id: String,
    pub version: String,
    pub author: String,
    pub published_at: u64,
    pub factor_releases: Vec<FactorPackageRelease>,
    pub synth_config: serde_json::Value,
    pub opt_config: serde_json::Value,
    pub portfolio: PortfolioRecord,
    pub metadata: ArtifactMeta,
    pub content_fingerprint: String,
    pub reference_data_version: String,
    pub required_capabilities: Vec<String>,
    pub format_version: String,
}

const BACKEND_REF_MARKERS: &[&str] = &[
    "clickhouse",
    "parquet",
    "http://",
    "https://",
    "host.docker.internal",
    "endpoint",
    "secret",
    "apikey",
    "api_key",
    "token",
];

/// Package content fingerprint (sha256; canonical serialization after excluding the two
/// self-referential fields content_fingerprint and metadata.package_fingerprint).
pub fn content_fingerprint(pkg: &ResearchPackage) -> Result<String, LabError> {
    let mut clone = pkg.clone();
    clone.content_fingerprint.clear();
    clone.metadata.package_fingerprint.clear();
    let json = serde_json::to_vec(&clone)
        .map_err(|e| LabError::Internal(format!("package serialize: {e}")))?;
    Ok(Sha256Hasher::digest_hex(&json))
}

/// cr-046 N-1: zero data-backend references are explicitly forbidden.
pub fn validate_no_backend_refs(pkg: &ResearchPackage) -> Result<(), LabError> {
    let json = serde_json::to_string(pkg)
        .map_err(|e| LabError::Internal(format!("package serialize: {e}")))?;
    let lower = json.to_lowercase();
    for m in BACKEND_REF_MARKERS {
        if lower.contains(m) {
            return Err(LabError::Internal(format!(
                "package contains forbidden backend reference marker '{m}' (zero backend refs)"
            )));
        }
    }
    Ok(())
}

/// Stable release dependency closure. Every package member is complete, every
/// declared release dependency is present, and the closure is canonical.
pub fn validate_dependency_closure(pkg: &ResearchPackage) -> Result<(), LabError> {
    let mut keys: Vec<FactorReleaseId> = pkg
        .factor_releases
        .iter()
        .map(|entry| entry.input.release().id.clone())
        .collect();
    keys.sort();
    if keys.windows(2).any(|pair| pair[0] == pair[1]) || pkg.metadata.dependency_closure != keys {
        return Err(LabError::Internal(format!(
            "dependency closure mismatch (I-37): closure {} vs factor releases {}",
            pkg.metadata.dependency_closure.len(),
            keys.len()
        )));
    }
    for entry in &pkg.factor_releases {
        if entry
            .input
            .release()
            .dependencies
            .iter()
            .any(|dependency| keys.binary_search(&dependency.release_id).is_err())
        {
            return Err(LabError::Internal(
                "package release dependency is absent from the complete closure".to_string(),
            ));
        }
    }
    Ok(())
}

/// cr-046 I-41/I-35 precheck summary (content fingerprint + zero references + closure + evidence).
pub fn validate_package(pkg: &ResearchPackage) -> Result<(), LabError> {
    if pkg.format_version != "v1" {
        return Err(LabError::Internal(format!(
            "package format {} not supported (v1 only; upgrade rules later batch)",
            pkg.format_version
        )));
    }
    if pkg.package_id.trim().is_empty() || pkg.version.trim().is_empty() {
        return Err(LabError::Internal("package_id/version required".into()));
    }
    if pkg.content_fingerprint != content_fingerprint(pkg)? {
        return Err(LabError::Internal("content fingerprint mismatch".into()));
    }
    if pkg.factor_releases.is_empty() {
        return Err(LabError::Internal(
            "package requires at least one factor".into(),
        ));
    }
    let operators = OperatorRegistry::platform();
    for entry in &pkg.factor_releases {
        entry.input.validate(&operators).map_err(|error| {
            LabError::Internal(format!("package factor release is invalid: {error:?}"))
        })?;
        validate_sha256(
            &entry.source_admission.source_batch_digest,
            "source batch digest",
        )?;
    }
    validate_synth_release_ids(pkg)?;
    validate_no_backend_refs(pkg)?;
    validate_dependency_closure(pkg)?;
    Ok(())
}

fn validate_synth_release_ids(pkg: &ResearchPackage) -> Result<(), LabError> {
    let declared = pkg
        .synth_config
        .get("release_ids")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| LabError::Internal("package synth_config.release_ids is required".into()))?;
    let declared = declared
        .iter()
        .map(|value| {
            value
                .as_str()
                .ok_or_else(|| LabError::Internal("package release id must be a string".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let expected = pkg
        .factor_releases
        .iter()
        .map(|entry| entry.input.release().id.as_str())
        .collect::<Vec<_>>();
    if declared != expected {
        return Err(LabError::Internal(
            "package synthesis release ids do not match the ordered package releases".into(),
        ));
    }
    Ok(())
}

fn validate_sha256(value: &str, name: &str) -> Result<(), LabError> {
    if value.len() != 64
        || !value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        return Err(LabError::Internal(format!(
            "package {name} is not canonical SHA-256"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod lane6_tests {
    use super::*;
    use crate::legacy::execution_legacy::LegacyLabExecutionExt;
    use crate::legacy::local_mine_legacy::mine_phase;
    use crate::legacy::task_graph::lab_methods::{
        LegacyLabTaskGraphExt, Report, factor_registry_ref,
    };
    use crate::legacy::task_graph::records;
    use crate::legacy::task_graph::scheduler::{
        ErrorClass, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec,
    };
    use crate::session::AlfarsLab;
    use alfars_core::ids::{DatasetHandle, StorageHandle};
    use alfars_core::time::{Date, DateRange, FrozenClock, Timestamp};
    use alfars_expr::legacy::registry::GateEvidence;
    use alfars_persistence::PersistenceStore;

    fn evidence(ok: bool) -> GateEvidence {
        GateEvidence {
            definition_doc: if ok { "def.md".into() } else { String::new() },
            inspection_report: if ok {
                "inspect.md".into()
            } else {
                String::new()
            },
            code_id: if ok {
                "src/expr/registry.rs".into()
            } else {
                String::new()
            },
            dependency_data: if ok {
                vec![DatasetHandle::new(1)]
            } else {
                vec![]
            },
            version: if ok { "v1".into() } else { String::new() },
            author: if ok { "tester".into() } else { String::new() },
        }
    }

    fn new_lab() -> AlfarsLab {
        let clock = Box::new(FrozenClock::new(Timestamp::from_micros(1_000_000)));
        let audit = alfars_audit::AuditEngine::new(
            clock.as_ref(),
            alfars_audit::SignerHandle::new(),
            StorageHandle::new(1),
        );
        AlfarsLab::new(
            clock,
            PersistenceStore::new(StorageHandle::new(1), "pkg-test".into()),
            audit,
        )
    }

    fn sample_release_input(
        evidence_ok: bool,
    ) -> Result<
        alfars_expr::legacy::factor_warehouse::CheckedFactorReleaseInput,
        alfars_expr::FactorError,
    > {
        let operators = OperatorRegistry::platform();
        let expression = alfars_expr::parse_checked_program("x = close; x", &operators)?;
        let raw_expression = expression.normalized().clone();
        let contract = alfars_expr::legacy::registry::CheckedFactorContract::check(
            alfars_expr::legacy::registry::FactorContract {
                id: alfars_contracts::domain_ids::expr::FactorId::unassigned(),
                expression: raw_expression.clone(),
                output_freq: expression.root_frequency(),
                market_params: alfars_expr::legacy::registry::MarketParamsDecl {
                    markets: vec![alfars_expr::legacy::registry::MarketParams {
                        market: "CN".into(),
                        params: vec![],
                        version: "cn-equity-daily".into(),
                    }],
                },
                coverage: alfars_expr::legacy::registry::CoverageDecl {
                    covered_range: None,
                    min_coverage: 0.0,
                    expected_missing_ratio: 0.0,
                    changes_watch: false,
                },
                premise: alfars_expr::legacy::registry::PremiseDecl { premises: vec![] },
                dependencies: vec![],
                cs_pipeline: None,
                operator_refs: raw_expression.operators(),
            },
            &operators,
        )?;
        let resolved_universe = alfars_data::legacy::research::universe::UniverseLake::from_root(
            std::path::PathBuf::new(),
        )
        .resolve_selection(
            &alfars_data::legacy::research::universe::UniverseDefinition {
                name: "hs300".into(),
                base_alias: "000300.SH".into(),
                base: "000300.SH".into(),
                excludes: Vec::new(),
                axis_fingerprint: String::new(),
                ingredients: std::collections::BTreeMap::new(),
            },
        )
        .unwrap();
        alfars_expr::legacy::factor_warehouse::CheckedFactorReleaseInput::derive(
            contract,
            alfars_expr::legacy::factor_warehouse::UniverseSelectionDecl::from_named_pit(
                &resolved_universe,
            )
            .unwrap(),
            alfars_contracts::domain_ids::expr::FactorDirection::Long,
            vec![],
            evidence(evidence_ok),
            1,
            None,
            None,
            &operators,
        )
    }

    fn sample_admission() -> PackagedAdmissionEvidence {
        let hash = |byte: char| byte.to_string().repeat(64);
        PackagedAdmissionEvidence {
            family_id: HypothesisFamilyId::parse(hash('1')).unwrap(),
            policy_id: FamilyPolicyId::parse(hash('2')).unwrap(),
            attempt_id: HypothesisAttemptId::parse(hash('3')).unwrap(),
            value_id: FactorValueId::parse(hash('4')).unwrap(),
            performance_id: PerformanceSnapshotId::parse(hash('5')).unwrap(),
            multiple_testing_snapshot_id: MultipleTestingSnapshotId::parse(hash('6')).unwrap(),
            out_of_sample_entry_id: OutOfSampleLedgerEntryId::parse(hash('7')).unwrap(),
            decision_event_id: DecisionEventId::parse(hash('8')).unwrap(),
            warehouse_batch_id: WarehouseBatchId::parse(hash('9')).unwrap(),
            source_batch_digest: hash('a'),
        }
    }

    fn sample_package(evidence_ok: bool) -> ResearchPackage {
        let input = sample_release_input(evidence_ok).expect("checked release fixture");
        let release_id = input.release().id.clone();
        let mut pkg = ResearchPackage {
            package_id: "pkg1".into(),
            version: "1".into(),
            author: "tester".into(),
            published_at: 1,
            factor_releases: vec![FactorPackageRelease {
                input,
                source_admission: sample_admission(),
            }],
            synth_config: serde_json::json!({
                "method": "equal_weight",
                "release_ids": [release_id.as_str()],
            }),
            opt_config: serde_json::json!({"objective": "mean_variance"}),
            portfolio: records::PortfolioRecord {
                book_fingerprint: "book-fp".into(),
                snapshot_hash: "snap".into(),
                format_version: "v1".into(),
                at: 0,
            },
            metadata: ArtifactMeta {
                package_fingerprint: String::new(),
                dependency_closure: vec![release_id],
                reference_data_version: "data-v1".into(),
                data_version_policy: "reject".into(),
                format_version: "v1".into(),
            },
            content_fingerprint: String::new(),
            reference_data_version: "data-v1".into(),
            required_capabilities: vec!["tick".into()],
            format_version: "v1".into(),
        };
        pkg.content_fingerprint = content_fingerprint(&pkg).unwrap();
        pkg.metadata.package_fingerprint = pkg.content_fingerprint.clone();
        pkg
    }

    fn bind_pool(lab: &mut AlfarsLab) {
        let pool = alfars_data::DataPool::new(alfars_core::ids::DataVersion {
            dataset: DatasetHandle::new(1),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: "data-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        });
        lab.bind_data_pool(pool);
        lab.set_capital(1_000_000.0);
    }

    #[test]
    fn lane6_exchange_idempotent() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        let pkg = sample_package(true);
        let id = lab.publish_package_exchange_test(pkg.clone()).unwrap();
        assert_eq!(id, "pkg1");
        let err = lab.publish_package_exchange_test(pkg).unwrap_err();
        assert!(format!("{err:?}").contains("monotonic"), "err = {err:?}");
    }

    #[test]
    fn lane6_approval_evidence_required() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        let pkg = sample_package(true);
        lab.publish_package_exchange_test(pkg).unwrap();
        let bad = r#"{"fingerprint_ref":"fp"}"#;
        assert!(lab.approve("pkg1", "1", "e", bad).is_err());
        let good = r#"{"fingerprint_ref":"fp","release_diff_summary":"diff","gate_conclusion_ref":"gate","approver":"e","at":1000000}"#;
        lab.approve("pkg1", "1", "e", good).unwrap();
    }

    #[test]
    fn lane6_profile_role_scope_consistent() {
        let mut lab = new_lab();
        lab.bind_profile("production", None);
        assert!(
            lab.refresh(
                "p",
                DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap()
            )
            .is_err(),
            "production without role must reject (I-34)"
        );
        let mut lab2 = new_lab();
        lab2.bind_profile("production", Some("trade"));
        assert!(
            lab2.refresh(
                "p",
                DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap()
            )
            .is_err(),
            "trade role must not refresh (I-36)"
        );
    }

    #[test]
    fn lane6_role_verb_set_cropped() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        assert!(
            lab.paper_session(
                "plan-x",
                DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap()
            )
            .is_err(),
            "refresh role has no paper_session (I-36)"
        );
    }

    #[test]
    fn lane6_package_dependency_closure() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        let mut pkg = sample_package(true);
        pkg.metadata
            .dependency_closure
            .push(FactorReleaseId::parse("f".repeat(64)).unwrap());
        pkg.content_fingerprint = content_fingerprint(&pkg).unwrap();
        let err = lab.publish_package_exchange_test(pkg).unwrap_err();
        assert!(format!("{err:?}").contains("closure"), "err = {err:?}");
    }

    #[test]
    fn lane6_import_package_gate_order() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        assert!(sample_release_input(false).is_err());
        assert!(factor_registry_ref(&lab).is_none_or(|r| r.list().is_empty()));
        let good = sample_package(true);
        let id = lab.import_package(good).unwrap();
        assert_eq!(id, "pkg1");
        assert!(factor_registry_ref(&lab).is_some_and(|r| !r.list().is_empty()));
    }

    #[test]
    fn lane6_import_gate_evidence_reenforced() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        assert!(sample_release_input(false).is_err());
        assert!(factor_registry_ref(&lab).is_none_or(|r| r.list().is_empty()));
    }

    #[test]
    fn factor_warehouse_package_publish_requires_registered_valid() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        let error = lab.publish(sample_package(true)).unwrap_err();
        assert!(matches!(error, LabError::DependencyFailed { .. }));
    }

    #[test]
    fn factor_warehouse_package_import_reserves_without_admit() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        let package = sample_package(true);
        let release = package.factor_releases[0].input.release().id.clone();
        lab.import_package(package).unwrap();
        let registry = factor_registry_ref(&lab).expect("registry");
        assert_eq!(
            registry.lifecycle(&release),
            Some(alfars_contracts::domain_ids::expr::FactorLifecycle::Candidate)
        );
        let scope = registry.use_scope(&release).unwrap();
        assert!(registry.resolve_active_for(&release, &scope).is_err());
    }

    #[test]
    fn factor_warehouse_package_release_ids_restart_stable() {
        let package = sample_package(true);
        let encoded = serde_json::to_vec(&package).unwrap();
        let decoded: ResearchPackage = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(
            decoded.factor_releases[0].input.release().id,
            package.factor_releases[0].input.release().id
        );
        assert_eq!(serde_json::to_vec(&decoded).unwrap(), encoded);
    }

    #[test]
    fn research_package_v1_wire_and_api_unchanged() {
        let package = sample_package(true);
        let encoded = serde_json::to_vec(&package).expect("encode frozen ResearchPackage v1");
        let wire_sha256 = Sha256Hasher::digest_hex(&encoded);
        // Frozen wire SHA-256 of ResearchPackage v1 carrying CheckedFactorReleaseInput format-3
        // (`expr-construction-v1` + `NamedPit("000300.SH", [])`).
        assert_eq!(
            wire_sha256,
            "4376898d85983e9a8a4d7e06bbdfa52ffa89f39c8921ca7f0b13641ada548e4d",
        );

        let value: serde_json::Value =
            serde_json::from_slice(&encoded).expect("decode ResearchPackage v1 field roster");
        let keys = value
            .as_object()
            .expect("ResearchPackage v1 is an object")
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        assert_eq!(
            keys,
            [
                "author",
                "content_fingerprint",
                "factor_releases",
                "format_version",
                "metadata",
                "opt_config",
                "package_id",
                "portfolio",
                "published_at",
                "reference_data_version",
                "required_capabilities",
                "synth_config",
                "version",
            ]
        );
        assert!(
            !encoded
                .windows(b"ResearchBundle".len())
                .any(|window| { window == b"ResearchBundle" })
        );

        let decoded: ResearchPackage =
            serde_json::from_slice(&encoded).expect("decode frozen ResearchPackage v1");
        validate_package(&decoded).expect("validate frozen ResearchPackage v1");
        assert_eq!(decoded, package);
        assert_eq!(
            content_fingerprint(&decoded).unwrap(),
            package.content_fingerprint
        );

        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        assert_eq!(
            lab.import_package(decoded).expect("legacy import route"),
            package.package_id
        );
        assert_eq!(
            lab.checkpoint_store()
                .load(&alfars_persistence::Checkpoint::new(format!(
                    "lab.package.imported.{}",
                    package.package_id
                )))
                .expect("legacy package checkpoint"),
            encoded
        );
    }

    #[test]
    fn factor_warehouse_package_complete_release_input_scope_join() {
        let package = sample_package(true);
        assert!(validate_package(&package).is_ok());
        assert_eq!(
            package.factor_releases[0]
                .input
                .contract()
                .raw()
                .market_params,
            package.factor_releases[0].input.release().market_params
        );
    }

    #[test]
    fn lane6_refresh_data_version_pinned() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        bind_pool(&mut lab);
        let mut pkg = sample_package(true);
        pkg.package_id = "pkgpin".into();
        pkg.version = "1".into();
        pkg.metadata.dependency_closure = vec![pkg.factor_releases[0].input.release().id.clone()];
        pkg.metadata.reference_data_version = "data-v1".into();
        pkg.reference_data_version = "data-v1".into();
        pkg.content_fingerprint = content_fingerprint(&pkg).unwrap();
        pkg.metadata.package_fingerprint = pkg.content_fingerprint.clone();
        lab.publish_package_exchange_test(pkg).unwrap();
        let good = r#"{"fingerprint_ref":"fp","release_diff_summary":"d","gate_conclusion_ref":"g","approver":"e","at":1000000}"#;
        lab.approve("pkgpin", "1", "e", good).unwrap();
        lab.deploy_package("pkgpin", "1").unwrap();
        let pool2 = alfars_data::DataPool::new(alfars_core::ids::DataVersion {
            dataset: DatasetHandle::new(1),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: "data-v2".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        });
        lab.bind_data_pool(pool2);
        let range = DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap();
        let err = lab.refresh("pf", range).unwrap_err();
        assert!(format!("{err:?}").contains("I-38"), "err = {err:?}");
    }

    #[test]
    fn lane6_rollback_semantics() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        lab.set_capital(1_000_000.0);
        let mut pkg = sample_package(true);
        pkg.package_id = "pkgrb".into();
        pkg.metadata.dependency_closure = vec![pkg.factor_releases[0].input.release().id.clone()];
        pkg.content_fingerprint = content_fingerprint(&pkg).unwrap();
        pkg.metadata.package_fingerprint = pkg.content_fingerprint.clone();
        lab.publish_package_exchange_test(pkg).unwrap();
        let good = r#"{"fingerprint_ref":"fp","release_diff_summary":"d","gate_conclusion_ref":"g","approver":"e","at":1000000}"#;
        lab.approve("pkgrb", "1", "e", good).unwrap();
        lab.deploy_package("pkgrb", "1").unwrap();
        let rec = lab.rollback("pkgrb").unwrap();
        assert_eq!(rec.version, "rollback");
        let query = alfars_audit::AuditQuery {
            period: None,
            kinds: vec![alfars_audit::AuditEventKind::IncidentReview],
            actor: Some("lab".into()),
            subject: None,
            archive_id: None,
            limit: None,
        };
        let events = lab.audit_engine().query(&query);
        assert!(
            events.events.iter().any(|e| matches!(&e.payload, alfars_audit::AuditPayload::Other(s) if s.contains("rollback:stop-new-orders:"))),
            "rollback must stop new orders and reconcile (I-39)"
        );
    }

    #[test]
    fn lane6_exchange_unavailable_keeps_plan() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("trade"));
        lab.set_capital(1_000_000.0);
        let mut pkg = sample_package(true);
        pkg.package_id = "pkgr1".into();
        pkg.metadata.dependency_closure = vec![pkg.factor_releases[0].input.release().id.clone()];
        pkg.content_fingerprint = content_fingerprint(&pkg).unwrap();
        pkg.metadata.package_fingerprint = pkg.content_fingerprint.clone();
        assert!(lab.deploy_package("pkgr1", "1").is_err());
        let stored = records::StoredPlanJson {
            plan_id: "plan-r1".into(),
            format_version: "v1".into(),
            source: Default::default(),
            data_version: "data-v1".into(),
            targets: vec![records::StoredTarget {
                instrument: 1,
                quantity: 1000.0,
                at: 86_400_000_000,
                value: 10_000.0,
            }],
            at: 86_400_000_000,
        };
        let json = serde_json::to_vec(&stored).unwrap();
        lab.checkpoint_store()
            .save(
                &alfars_persistence::Checkpoint::new("lab.plan.plan-r1"),
                &json,
            )
            .unwrap();
        let range = DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap();
        let session = lab.paper_session("plan-r1", range);
        assert!(
            session.is_ok(),
            "trade keeps consuming the last plan (I-40/R1)"
        );
    }

    #[test]
    fn lane6_paper_refresh_stop_uses_last_plan() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("trade"));
        lab.set_capital(1_000_000.0);
        assert!(
            lab.refresh(
                "p",
                DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap()
            )
            .is_err()
        );
        let stored = records::StoredPlanJson {
            plan_id: "plan-last".into(),
            format_version: "v1".into(),
            source: Default::default(),
            data_version: "data-v1".into(),
            targets: vec![records::StoredTarget {
                instrument: 1,
                quantity: 1000.0,
                at: 86_400_000_000,
                value: 10_000.0,
            }],
            at: 86_400_000_000,
        };
        let json = serde_json::to_vec(&stored).unwrap();
        lab.checkpoint_store()
            .save(
                &alfars_persistence::Checkpoint::new("lab.plan.plan-last"),
                &json,
            )
            .unwrap();
        let range = DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap();
        assert!(
            lab.paper_session("plan-last", range).is_ok(),
            "refresh down: trade keeps the last approved plan"
        );
    }

    #[test]
    fn lane6_paper_trade_stop_refresh_continues() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        lab.set_capital(1_000_000.0);
        assert!(
            lab.paper_session(
                "plan-x",
                DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap()
            )
            .is_err(),
            "trade down: refresh role cannot paper"
        );
        let err = lab.refresh(
            "p",
            DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap(),
        );
        assert!(err.is_err());
        assert!(
            !format!("{err:?}").contains("I-36"),
            "refresh must not be role-blocked: {err:?}"
        );
    }

    #[test]
    fn lane6_exchange_fingerprint_corrupt_rejected() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        let mut pkg = sample_package(true);
        pkg.content_fingerprint.push('x');
        let err = lab.publish_package_exchange_test(pkg).unwrap_err();
        assert!(format!("{err:?}").contains("fingerprint"), "err = {err:?}");
    }

    #[test]
    fn lane6_exchange_deploy_idempotent() {
        let mut lab = new_lab();
        lab.bind_profile("production", Some("refresh"));
        lab.set_capital(1_000_000.0);
        let mut pkg = sample_package(true);
        pkg.package_id = "pkgidem".into();
        pkg.version = "1".into();
        pkg.metadata.dependency_closure = vec![pkg.factor_releases[0].input.release().id.clone()];
        pkg.reference_data_version = "data-v1".into();
        pkg.metadata.reference_data_version = "data-v1".into();
        pkg.content_fingerprint = content_fingerprint(&pkg).unwrap();
        pkg.metadata.package_fingerprint = pkg.content_fingerprint.clone();
        lab.publish_package_exchange_test(pkg).unwrap();
        let good = r#"{"fingerprint_ref":"fp","release_diff_summary":"d","gate_conclusion_ref":"g","approver":"e","at":1000000}"#;
        lab.approve("pkgidem", "1", "e", good).unwrap();
        let first = lab.deploy_package("pkgidem", "1").unwrap();
        let second = lab.deploy_package("pkgidem", "1").unwrap();
        assert_eq!(
            first.version, second.version,
            "I-32: repeated deploy returns existing record"
        );
    }

    #[test]
    fn lane6_profile_scope_mismatch_rejected() {
        let mut lab = new_lab();
        lab.bind_profile("production", None);
        lab.set_capital(1_000_000.0);
        let range = DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap();
        assert!(
            lab.refresh("p", range).is_err(),
            "refresh must reject (scope mismatch)"
        );
        assert!(
            lab.paper_session("plan-x", range).is_err(),
            "paper must reject (scope mismatch)"
        );
    }

    #[test]
    #[ignore = "requires local tick data"]
    fn lane6_e2e_dual_control_real_tick() {
        // cr-047 core chain (in-crate via pub wiring): real tick prices ->
        // research refresh plan -> publish/approve -> production import/deploy/refresh ->
        // cross-machine bit-exact plan -> paper fills -> non-stub ReconcileRun.
        use parquet::file::reader::FileReader;
        let path = ".data/tick/20170103/000001.SZ/trades.parquet";
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(_) => panic!("T6 e2e requires real tick data ({path}); data missing = gate red"),
        };
        let reader = parquet::file::reader::SerializedFileReader::new(file).expect("parquet open");
        let mut prices = Vec::new();
        for row in reader.get_row_iter(None).expect("row iter") {
            let row = row.expect("row");
            let cols: Vec<f64> = row
                .get_column_iter()
                .filter_map(|(_, v)| match v {
                    parquet::record::Field::Double(d) => Some(*d),
                    parquet::record::Field::Float(f) => Some(*f as f64),
                    parquet::record::Field::Int(i) => Some(*i as f64),
                    parquet::record::Field::Long(i) => Some(*i as f64),
                    _ => None,
                })
                .collect();
            if let Some(pp) = cols.get(1).copied()
                && pp.is_finite()
                && pp > 0.0
            {
                prices.push(pp);
            }
        }
        assert!(prices.len() >= 2, "need real prices");
        let close = prices[0];

        let mut research = new_lab();
        // cr-055: the u64::MAX cutoff form is retired — a real epoch cutoff
        // at the data window start (1970-01-02T00:00Z) adjudicates the
        // research boundary; the gate only requires a valid ResearchCtx.
        research
            .set_cutoff(Timestamp::from_civil_utc(1970, 1, 2, 0, 0, 0, 0).unwrap())
            .unwrap();
        research
            .set_data_range(DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap())
            .unwrap();
        research.set_capital(1_000_000.0);
        let pool = alfars_data::DataPool::new(alfars_core::ids::DataVersion {
            dataset: DatasetHandle::new(1),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: "e2e-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        });
        pool.insert(
            alfars_core::ids::InstrumentId::new(1),
            alfars_core::time::TradingDate::from_days(1),
            close,
        )
        .unwrap();
        pool.insert(
            alfars_core::ids::InstrumentId::new(1),
            alfars_core::time::TradingDate::from_days(2),
            prices[1],
        )
        .unwrap();
        research.bind_data_pool(pool);
        let objective = r#"{"form":"mean_variance","params":[{"key":"risk_aversion","semantics":"risk aversion","value":1.0,"range":[0.0,10.0],"calibration_basis":null,"class":"strategy"}]}"#;
        let ladder = r#"{"steps":[{"category":"position_cap","upper_limit":1.0,"requires_approval":false}],"max_levels":1}"#;
        let solver = r#"{"tolerance":1e-8,"max_iterations":100,"covariance_treatment":"shared","regularization":{"l1":0.0,"l2":0.0}}"#;
        let constraints = r#"{"sources":[],"long_only":true,"market_neutral":false,"full_investment":true,"leverage_limit":null,"max_assets":null,"min_position":null,"max_position":null,"group_constraints":[],"factor_exposure_constraints":[],"turnover_limit":null,"cash_buffer":null,"maintenance_margin":null}"#;
        let signals = r#"{"rows":[1],"instruments":[1],"values":[1.0]}"#;
        let cov = r#"{"model":1,"at":0,"matrix":[1.0],"version":"v1"}"#;
        let mapping =
            r#"{"shape":{"Linear":{"slope":1.0,"intercept":0.0}},"clip":null,"sign":"AsIs"}"#;
        let book_spec = TaskSpec {
            id: TaskId::new("book"),
            kind: TaskKind::BookRun,
            inputs: vec![
                "[1]".into(),
                signals.into(),
                objective.into(),
                ladder.into(),
                solver.into(),
                constraints.into(),
                cov.into(),
                "v1".into(),
                mapping.into(),
            ],
            outputs: vec![],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: alfars_core::time::Duration::from_micros(0),
            },
            depends_on: vec![],
        };
        let bid = research
            .submit(&TaskGraph {
                tasks: vec![book_spec],
                edges: vec![],
                version: "v1".into(),
                concurrency_rules: vec![],
            })
            .unwrap();
        let book_fp = match research.result(&bid).unwrap() {
            Report::Book(b) => b.fingerprint,
            other => panic!("expected Book, got {other:?}"),
        };
        let weights_json = serde_json::to_string(&vec![vec![0.5f64]]).unwrap();
        let book_artifact = serde_json::json!({
            "format_version": "v1",
            "fingerprint": book_fp,
            "rebalance_dates": [1],
            "assets": [1],
            "source": "e2e",
            "weights_artifact": mine_phase::simple_hash(&weights_json).to_string(),
            "weights": [[0.5]],
        })
        .to_string();
        research
            .checkpoint_store()
            .save(
                &alfars_persistence::Checkpoint::new(format!("lab.book.{book_fp}")),
                book_artifact.as_bytes(),
            )
            .unwrap();
        // Single-book identity portfolio persisted (research-side refresh consumption channel).
        let pf_rec = records::PortfolioRecord {
            book_fingerprint: book_fp.clone(),
            snapshot_hash: mine_phase::simple_hash(&book_fp).to_string(),
            format_version: "v1".into(),
            at: 0,
        };
        research
            .checkpoint_store()
            .save(
                &alfars_persistence::Checkpoint::new(format!("lab.portfolio.{book_fp}")),
                &serde_json::to_vec(&pf_rec).unwrap(),
            )
            .unwrap();
        let range = DateRange::new(Date::from_days(1), Date::from_days(2)).unwrap();
        let research_plan = research.refresh(&book_fp, range).unwrap();
        let research_plan_json = research
            .checkpoint_store()
            .load(&alfars_persistence::Checkpoint::new(format!(
                "lab.plan.{}",
                research_plan.as_str()
            )))
            .unwrap();

        let input = sample_release_input(true).expect("checked e2e release fixture");
        let release_id = input.release().id.clone();
        let mut pkg = ResearchPackage {
            package_id: "e2e-pkg".into(),
            version: "1".into(),
            author: "e2e".into(),
            published_at: 1,
            factor_releases: vec![FactorPackageRelease {
                input,
                source_admission: sample_admission(),
            }],
            synth_config: serde_json::json!({"release_ids": [release_id.as_str()]}),
            opt_config: serde_json::json!({}),
            portfolio: records::PortfolioRecord {
                book_fingerprint: book_fp.clone(),
                snapshot_hash: mine_phase::simple_hash(&book_fp).to_string(),
                format_version: "v1".into(),
                at: 0,
            },
            metadata: ArtifactMeta {
                package_fingerprint: String::new(),
                dependency_closure: vec![release_id],
                reference_data_version: "e2e-v1".into(),
                data_version_policy: "reject".into(),
                format_version: "v1".into(),
            },
            content_fingerprint: String::new(),
            reference_data_version: "e2e-v1".into(),
            required_capabilities: vec!["tick".into()],
            format_version: "v1".into(),
        };
        pkg.content_fingerprint = content_fingerprint(&pkg).unwrap();
        pkg.metadata.package_fingerprint = pkg.content_fingerprint.clone();

        research.publish_package_exchange_test(pkg.clone()).unwrap();
        let good = r#"{"fingerprint_ref":"fp","release_diff_summary":"diff","gate_conclusion_ref":"gate","approver":"e2e","at":1000000}"#;
        research.approve("e2e-pkg", "1", "e2e", good).unwrap();

        let mut prod = new_lab();
        prod.bind_profile("production", Some("refresh"));
        prod.set_cutoff(Timestamp::from_civil_utc(1970, 1, 2, 0, 0, 0, 0).unwrap())
            .unwrap();
        prod.set_data_range(range).unwrap();
        prod.set_capital(1_000_000.0);
        let prod_pool = alfars_data::DataPool::new(alfars_core::ids::DataVersion {
            dataset: DatasetHandle::new(1),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: "e2e-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        });
        prod_pool
            .insert(
                alfars_core::ids::InstrumentId::new(1),
                alfars_core::time::TradingDate::from_days(1),
                close,
            )
            .unwrap();
        prod_pool
            .insert(
                alfars_core::ids::InstrumentId::new(1),
                alfars_core::time::TradingDate::from_days(2),
                prices[1],
            )
            .unwrap();
        prod.bind_data_pool(prod_pool);
        prod.import_package(pkg.clone()).unwrap();
        // Book weight payload travels with the exchange channel (cr-047 refinement: out-of-package
        // book artifact transfers with the package batch; production refresh consumes the lab.book key).
        prod.checkpoint_store()
            .save(
                &alfars_persistence::Checkpoint::new(format!("lab.book.{book_fp}")),
                book_artifact.as_bytes(),
            )
            .unwrap();
        // Production-side approval confirmation (shared cross-instance audit; approval evidence mandatory, I-33).
        prod.approve("e2e-pkg", "1", "e2e", good).unwrap();
        prod.deploy_package("e2e-pkg", "1").unwrap();
        let prod_plan = prod.refresh(&book_fp, range).unwrap();
        let prod_plan_json = prod
            .checkpoint_store()
            .load(&alfars_persistence::Checkpoint::new(format!(
                "lab.plan.{}",
                prod_plan.as_str()
            )))
            .unwrap();
        assert_eq!(
            research_plan_json, prod_plan_json,
            "cross-machine plan must be bitwise identical"
        );

        // Production dual control plane: refresh instance (decision) and trade instance (execution) separated (I-36).
        let mut prod_trade = new_lab();
        prod_trade.bind_profile("production", Some("trade"));
        prod_trade
            .set_cutoff(Timestamp::from_civil_utc(1970, 1, 2, 0, 0, 0, 0).unwrap())
            .unwrap();
        prod_trade.set_data_range(range).unwrap();
        prod_trade.set_capital(1_000_000.0);
        let prod_plan_bytes = prod
            .checkpoint_store()
            .load(&alfars_persistence::Checkpoint::new(format!(
                "lab.plan.{}",
                prod_plan.as_str()
            )))
            .unwrap();
        prod_trade
            .checkpoint_store()
            .save(
                &alfars_persistence::Checkpoint::new(format!("lab.plan.{}", prod_plan.as_str())),
                &prod_plan_bytes,
            )
            .unwrap();
        let mut session = prod_trade.paper_session(prod_plan.as_str(), range).unwrap();
        let dv = alfars_core::ids::DataVersion {
            dataset: DatasetHandle::new(1),
            schema: alfars_core::ids::SchemaVersion { major: 1, minor: 0 },
            fingerprint: "e2e-v1".into(),
            created_at: Timestamp::from_micros(0),
            supersedes: None,
        };
        session.inject_bars(
            dv,
            std::collections::HashMap::from([(
                alfars_core::ids::InstrumentId::new(1),
                alfars_executor::legacy::matching::MarketBar {
                    price: close,
                    volume: 1e9,
                },
            )]),
        );
        session.run().unwrap();
        let report = session.close();
        assert!(!report.fills.is_empty(), "paper must fill on real tick");
        assert!(
            report.nav.is_finite(),
            "ExecutionSnapshot nav source (PaperReport.nav)"
        );
        let plan_bytes = prod
            .checkpoint_store()
            .load(&alfars_persistence::Checkpoint::new(format!(
                "lab.plan.{}",
                prod_plan.as_str()
            )))
            .unwrap();
        let fills_json = serde_json::to_string(&report.fills).unwrap();
        let rec_spec = TaskSpec {
            id: TaskId::new("rec"),
            kind: TaskKind::ReconcileRun,
            inputs: vec![String::from_utf8(plan_bytes).unwrap(), fills_json],
            outputs: vec![],
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: alfars_core::time::Duration::from_micros(0),
            },
            depends_on: vec![],
        };
        let rid = prod
            .submit(&TaskGraph {
                tasks: vec![rec_spec],
                edges: vec![],
                version: "v1".into(),
                concurrency_rules: vec![],
            })
            .unwrap();
        let rec = match prod.result(&rid).unwrap() {
            Report::Reconcile(r) => r,
            other => panic!("expected Reconcile, got {other:?}"),
        };
        assert!(rec.fill_rate.is_finite() && (0.0..=1.0).contains(&rec.fill_rate));
        assert!(rec.slippage_bps.is_finite());
        assert!(rec.deviation.is_finite());
    }
}

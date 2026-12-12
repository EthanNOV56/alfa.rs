//! Typed Phase Two factor research runtime and query projections.

use crate::Sha256Hasher;
use alfars_audit::FactorDecisionKind;
use alfars_contracts::domain_ids::audit::DecisionEventId;
use alfars_contracts::domain_ids::expr::FactorId;
use alfars_contracts::domain_ids::expr::{
    FactorAdmissionRejection, FactorCandidateId, FactorDefinitionId, FactorDirection,
    FactorDueReason, FactorFreshness, FactorFreshnessVerdict, FactorLifecycle, FactorReleaseId,
};
use alfars_core::time::DateRange;
use alfars_expr::legacy::registry::GateEvidence;
use alfars_warehouse::legacy::w2_diag::{
    ExactDuplicateBasis, FactorCohort, FactorEffectCaliber, FactorFamily, FactorFamilyAlias,
    FactorFamilyPolicy, SimilarityValuePanel, W2CohortResourcePlanInput, W2PolicyResourcePlanInput,
    W2PotentialCandidateResourceInput,
};
use alfars_warehouse::{
    AttemptPValue, CohortId, FactorValueId, FalseDiscoveryRateMethod, FamilyPolicyId,
    HypothesisAttemptId, HypothesisFamilyId, MultipleTestingTrigger, OutOfSampleVerdict,
    PerformanceSnapshotId, PowerStatus, WarehouseBatchId,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::onboarding;
use super::{self as factor_warehouse, warehouse_state};
use crate::error::LabError;
use crate::legacy::task_graph::lab_methods::{
    LegacyLabTaskGraphExt, empty_factor_registry, factor_registry_mut, factor_registry_ref,
    load_graph, persist_graph, task_state_mut,
};
use crate::legacy::task_graph::records::{self, ChronologicalFold, FactorBacktestSpec};
use crate::legacy::task_graph::scheduler::{
    self, ErrorClass, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskOutcome, TaskSpec,
};
use crate::session::AlfarsLab;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBatchTestRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub share_exchange: Option<alfars_data::legacy::research::ShareExchangeSnapshot>,
    pub candidates: Vec<FactorCandidateSpec>,
    pub family: String,
    pub fdr_method: FalseDiscoveryRateMethod,
    pub fdr_alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub actor: String,
    pub reason: String,
    pub window: DateRange,
    pub folds: Vec<ChronologicalFold>,
    pub final_holdout: DateRange,
    pub bins: usize,
    pub booksize: f64,
    pub capacity_booksize: f64,
    pub participation_cap: f64,
    pub max_task_allocation_bytes: u64,
}

#[cfg(test)]
mod w3_anchor_tests {
    #[derive(Debug, PartialEq, Eq)]
    struct FrozenMember {
        name: &'static str,
        rust_type: &'static str,
        stub_type: &'static str,
    }

    #[derive(Debug)]
    struct FrozenClass {
        python_name: &'static str,
        rust_name: &'static str,
        properties: &'static [FrozenMember],
        methods: &'static [FrozenMember],
    }

    fn normalize_type(value: &str) -> String {
        let mut normalized = value
            .chars()
            .filter(|value| !value.is_whitespace())
            .collect::<String>();
        while normalized.contains(",]") {
            normalized = normalized.replace(",]", "]");
        }
        normalized
    }

    fn rust_impl_block<'a>(source: &'a str, rust_name: &str) -> &'a str {
        let declaration = format!("#[pymethods]\nimpl {rust_name} {{");
        assert_eq!(
            source.matches(&declaration).count(),
            1,
            "expected one scoped PyO3 impl {rust_name}"
        );
        let start = source
            .find(&declaration)
            .unwrap_or_else(|| panic!("missing scoped PyO3 impl {rust_name}"));
        let body = &source[start + declaration.len()..];
        let mut offset = 0;
        for line in body.split_inclusive('\n') {
            if line.trim_end_matches('\n') == "}" {
                return &body[..offset];
            }
            offset += line.len();
        }
        panic!("unterminated scoped PyO3 impl {rust_name}");
    }

    fn stub_class_block<'a>(source: &'a str, python_name: &str) -> &'a str {
        let declaration = format!("class {python_name}:");
        assert_eq!(
            source.matches(&declaration).count(),
            1,
            "expected one scoped stub class {python_name}"
        );
        let start = source
            .find(&declaration)
            .unwrap_or_else(|| panic!("missing scoped stub class {python_name}"));
        let body = &source[start + declaration.len()..];
        let mut offset = 0;
        for line in body.split_inclusive('\n') {
            if line.starts_with("class ") {
                return &body[..offset];
            }
            offset += line.len();
        }
        body
    }

    fn function_name(declaration: &str) -> &str {
        declaration
            .trim_start()
            .strip_prefix("fn ")
            .or_else(|| declaration.trim_start().strip_prefix("pub fn "))
            .or_else(|| declaration.trim_start().strip_prefix("def "))
            .and_then(|tail| tail.split_once('(').map(|(name, _)| name.trim()))
            .unwrap_or_else(|| panic!("invalid function declaration: {declaration}"))
    }

    fn return_type<'a>(declaration: &'a str, terminator: &str) -> &'a str {
        let (_, tail) = declaration
            .split_once("->")
            .unwrap_or_else(|| panic!("missing return type: {declaration}"));
        tail.rsplit_once(terminator)
            .map(|(value, _)| value.trim())
            .unwrap_or_else(|| panic!("missing return terminator: {declaration}"))
    }

    fn rust_surface(block: &str) -> (Vec<(String, String)>, Vec<(String, String)>) {
        assert!(
            !block.contains("#[setter"),
            "setter added to frozen PyO3 class"
        );
        let mut properties = Vec::new();
        let mut methods = Vec::new();
        let mut getter = None;
        let mut constructor = false;
        for line in block.lines() {
            let trimmed = line.trim();
            if let Some(attribute) = trimmed.strip_prefix("#[getter") {
                let exposed = attribute
                    .strip_prefix('(')
                    .and_then(|tail| tail.strip_suffix(")]"))
                    .unwrap_or("")
                    .to_string();
                getter = Some(exposed);
            } else if trimmed == "#[new]" {
                constructor = true;
            } else if trimmed.starts_with("fn ") || trimmed.starts_with("pub fn ") {
                let rust_name = function_name(trimmed);
                if let Some(exposed) = getter.take() {
                    let exposed = if exposed.is_empty() {
                        rust_name.to_string()
                    } else {
                        exposed
                    };
                    properties.push((exposed, normalize_type(return_type(trimmed, "{"))));
                } else if constructor || rust_name == "new" {
                    constructor = false;
                } else if !rust_name.starts_with("__") {
                    methods.push((
                        rust_name.to_string(),
                        normalize_type(return_type(trimmed, "{")),
                    ));
                }
            }
        }
        (properties, methods)
    }

    fn stub_surface(block: &str) -> (Vec<(String, String)>, Vec<(String, String)>) {
        assert!(
            !block.contains(".setter"),
            "setter added to frozen stub class"
        );
        let lines = block.lines().collect::<Vec<_>>();
        let mut properties = Vec::new();
        let mut methods = Vec::new();
        let mut property = false;
        let mut index = 0;
        while index < lines.len() {
            let trimmed = lines[index].trim();
            if trimmed == "@property" {
                property = true;
                index += 1;
                continue;
            }
            if trimmed.starts_with("def ") {
                let mut declaration = trimmed.to_string();
                while !declaration.ends_with(": ...") {
                    index += 1;
                    assert!(index < lines.len(), "unterminated stub declaration");
                    declaration.push(' ');
                    declaration.push_str(lines[index].trim());
                }
                let name = function_name(&declaration).to_string();
                let member = (
                    name.clone(),
                    normalize_type(return_type(&declaration, ": ...")),
                );
                if property {
                    properties.push(member);
                } else if !name.starts_with("__") {
                    methods.push(member);
                }
                property = false;
            }
            index += 1;
        }
        (properties, methods)
    }

    fn expected_surface(members: &[FrozenMember], rust: bool) -> Vec<(String, String)> {
        members
            .iter()
            .map(|member| {
                (
                    member.name.to_string(),
                    normalize_type(if rust {
                        member.rust_type
                    } else {
                        member.stub_type
                    }),
                )
            })
            .collect()
    }

    fn python_real_anchor(name: &str) {
        let source = include_str!("../../../../../py-alfars/tests/test_factor_warehouse.py");
        assert!(
            source.contains(&format!("def test_{name}("))
                || source.contains(&format!("def test_{name}\n")),
            "missing real Python W3 anchor: {name}"
        );
    }

    #[test]
    fn factor_warehouse_batch_task_report_catalog() {
        python_real_anchor("factor_warehouse_batch_task_report_catalog");
        assert_eq!(
            serde_json::to_string(&super::FactorBatchOperation::RevisePolicy).unwrap(),
            "\"RevisePolicy\""
        );
    }

    #[test]
    fn factor_warehouse_config_domain_owner_and_no_fallback() {
        python_real_anchor("factor_warehouse_config_domain_owner_and_no_fallback");
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/configs/config.example.toml");
        assert!(
            super::load_factor_warehouse_config(&path)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn factor_warehouse_batch_atomic_visibility() {
        python_real_anchor("factor_warehouse_batch_atomic_visibility");
    }

    #[test]
    fn factor_warehouse_batch_resource_plan_exact() {
        python_real_anchor("factor_warehouse_batch_resource_plan_exact");
    }

    #[test]
    fn factor_warehouse_artifact_and_decision_joins_exact() {
        python_real_anchor("factor_warehouse_artifact_and_decision_joins_exact");
    }

    #[test]
    fn factor_warehouse_test_batch_policy_mismatch_requires_revision() {
        python_real_anchor("factor_warehouse_test_batch_policy_mismatch_requires_revision");
    }

    #[test]
    fn factor_warehouse_policy_revision_skips_cohort_economics() {
        python_real_anchor("factor_warehouse_policy_revision_skips_cohort_economics");
    }

    #[test]
    fn factor_warehouse_mixed_family_scope_rejected_pre_evaluation() {
        python_real_anchor("factor_warehouse_mixed_family_scope_rejected_pre_evaluation");
    }

    #[test]
    fn factor_warehouse_candidate_count_bounded_pre_reservation() {
        python_real_anchor("factor_warehouse_candidate_count_bounded_pre_reservation");
    }

    #[test]
    fn factor_warehouse_family_growth_pinned_link_lookup_bounded() {
        python_real_anchor("factor_warehouse_family_growth_marks_prior_release_due");
        let source = include_str!("../factor_warehouse.rs");
        let start = source.find("fn event_statistics(").unwrap();
        let end = source[start..].find("fn join_event_attempt_link(").unwrap() + start;
        let lookup = &source[start..end];
        assert!(lookup.contains("for evidence_id in &event.evidence_fingerprints"));
        assert!(lookup.contains("committed_rows_for_identity("));
        assert!(!lookup.contains("cohort_id: None"));
        let audit = include_str!("../../../../alfars-audit/src/factor_decision.rs");
        assert!(audit.contains("fingerprints.len() > maximum"));
    }

    #[test]
    fn factor_warehouse_periodic_retest_updates_freshness_without_reregister() {
        let source = include_str!("../../../../alfars-audit/src/factor_decision.rs");
        assert!(
            source
                .contains("factor_warehouse_periodic_retest_updates_freshness_without_reregister")
        );
        assert!(source.contains("FactorDecisionKind::ConfirmValid"));
    }

    #[test]
    fn factor_warehouse_optimize_unused_factor_ids_retired() {
        python_real_anchor("factor_warehouse_optimize_unused_factor_ids_retired");
        let source = include_str!("../../../../alfars-py/src/opt.rs");
        let start = source.find("pub struct PyOptimizeConfig").unwrap();
        let end = source[start..]
            .find("#[pyclass")
            .unwrap_or(source.len() - start)
            + start;
        assert!(!source[start..end].contains("factor_ids"));
    }

    #[test]
    fn factor_warehouse_book_no_unbound_factor_provenance() {
        python_real_anchor("factor_warehouse_book_no_unbound_factor_provenance");
        let source = include_str!("../task_graph/records.rs");
        let start = source.find("pub struct BookRecord").unwrap();
        let end = source[start..].find("pub struct PortfolioRecord").unwrap() + start;
        assert!(!source[start..end].contains("factor_ids"));
    }

    #[test]
    fn factor_research_frozen_property_roster_rust_pyo3_stub_runtime_exact() {
        let manifest = [
            FrozenClass {
                python_name: "FactorBatchTestConfig",
                rust_name: "PyFactorBatchTestConfig",
                properties: &[
                    FrozenMember {
                        name: "candidates",
                        rust_type: "Vec<PyFactorCandidate>",
                        stub_type: "list[FactorCandidate]",
                    },
                    FrozenMember {
                        name: "family",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "fdr_method",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"bh\", \"by\"]",
                    },
                    FrozenMember {
                        name: "fdr_alpha",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "minimum_effect",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "desired_power",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "actor",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "reason",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "window",
                        rust_type: "(String, String)",
                        stub_type: "tuple[str, str]",
                    },
                    FrozenMember {
                        name: "folds",
                        rust_type: "Vec<((String, String), (String, String))>",
                        stub_type: "list[tuple[tuple[str, str], tuple[str, str]]]",
                    },
                    FrozenMember {
                        name: "final_holdout",
                        rust_type: "(String, String)",
                        stub_type: "tuple[str, str]",
                    },
                    FrozenMember {
                        name: "bins",
                        rust_type: "usize",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "booksize",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "capacity_booksize",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "participation_cap",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "max_task_allocation_bytes",
                        rust_type: "u64",
                        stub_type: "int",
                    },
                ],
                methods: &[FrozenMember {
                    name: "to_spec",
                    rust_type: "PyResult<PyTaskSpec>",
                    stub_type: "TaskSpec",
                }],
            },
            FrozenClass {
                python_name: "FactorBatchEntry",
                rust_name: "PyFactorBatchEntry",
                properties: &[
                    FrozenMember {
                        name: "candidate_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "definition_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "release_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "factor_id",
                        rust_type: "u64",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "value_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "performance_id",
                        rust_type: "Option<String>",
                        stub_type: "str | None",
                    },
                    FrozenMember {
                        name: "attempt_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "representative_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "disposition",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"registered\", \"rejected\", \"kept_valid\", \"marked_due\", \"revalidated\", \"remains_due\", \"exact_alias\"]",
                    },
                    FrozenMember {
                        name: "lifecycle",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"sandbox\", \"candidate\", \"registered\", \"rejected\", \"invalidated\", \"retired\"]",
                    },
                    FrozenMember {
                        name: "freshness",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"valid\", \"due\", \"invalid\"]",
                    },
                    FrozenMember {
                        name: "raw_p_value",
                        rust_type: "Option<f64>",
                        stub_type: "float | None",
                    },
                    FrozenMember {
                        name: "effective_p_value",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "adjusted_q_value",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "observed_effect",
                        rust_type: "Option<f64>",
                        stub_type: "float | None",
                    },
                    FrozenMember {
                        name: "minimum_effect",
                        rust_type: "f64",
                        stub_type: "float",
                    },
                    FrozenMember {
                        name: "meets_minimum_effect",
                        rust_type: "bool",
                        stub_type: "bool",
                    },
                    FrozenMember {
                        name: "power_status",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"adequate\", \"inadequate\", \"not_evaluated\"]",
                    },
                    FrozenMember {
                        name: "out_of_sample_verdict",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"fresh\", \"reused\"]",
                    },
                ],
                methods: &[],
            },
            FrozenClass {
                python_name: "FactorBatchReport",
                rust_name: "PyFactorBatchReport",
                properties: &[
                    FrozenMember {
                        name: "family_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "policy_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "trigger",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"cohort\", \"policy_revision\"]",
                    },
                    FrozenMember {
                        name: "cohort_id",
                        rust_type: "Option<String>",
                        stub_type: "str | None",
                    },
                    FrozenMember {
                        name: "warehouse_batch_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "entries",
                        rust_type: "Vec<PyFactorBatchEntry>",
                        stub_type: "list[FactorBatchEntry]",
                    },
                    FrozenMember {
                        name: "accepted",
                        rust_type: "Vec<PyFactorBatchEntry>",
                        stub_type: "list[FactorBatchEntry]",
                    },
                    FrozenMember {
                        name: "rejected",
                        rust_type: "Vec<PyFactorBatchEntry>",
                        stub_type: "list[FactorBatchEntry]",
                    },
                    FrozenMember {
                        name: "due",
                        rust_type: "Vec<PyFactorBatchEntry>",
                        stub_type: "list[FactorBatchEntry]",
                    },
                    FrozenMember {
                        name: "aliases",
                        rust_type: "Vec<PyFactorBatchEntry>",
                        stub_type: "list[FactorBatchEntry]",
                    },
                    FrozenMember {
                        name: "lifecycle_updates",
                        rust_type: "Vec<PyFactorWarehouseRecord>",
                        stub_type: "list[FactorWarehouseRecord]",
                    },
                    FrozenMember {
                        name: "max_task_allocation_bytes",
                        rust_type: "u64",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "planned_peak_bytes",
                        rust_type: "u64",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "planned_parallel_representatives",
                        rust_type: "u32",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "cpu_permits",
                        rust_type: "u32",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "multiple_testing_fingerprint",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "similarity_fingerprint",
                        rust_type: "Option<String>",
                        stub_type: "str | None",
                    },
                    FrozenMember {
                        name: "decision_event_ids",
                        rust_type: "Vec<String>",
                        stub_type: "list[str]",
                    },
                    FrozenMember {
                        name: "source_batch_digest",
                        rust_type: "String",
                        stub_type: "str",
                    },
                ],
                methods: &[],
            },
            FrozenClass {
                python_name: "FactorWarehouseRecord",
                rust_name: "PyFactorWarehouseRecord",
                properties: &[
                    FrozenMember {
                        name: "release_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "definition_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "display_name",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "alias_count",
                        rust_type: "usize",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "tags",
                        rust_type: "Vec<String>",
                        stub_type: "list[str]",
                    },
                    FrozenMember {
                        name: "factor_id",
                        rust_type: "u64",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "family_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "policy_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "cohort_id",
                        rust_type: "Option<String>",
                        stub_type: "str | None",
                    },
                    FrozenMember {
                        name: "attempt_id",
                        rust_type: "Option<String>",
                        stub_type: "str | None",
                    },
                    FrozenMember {
                        name: "value_id",
                        rust_type: "Option<String>",
                        stub_type: "str | None",
                    },
                    FrozenMember {
                        name: "performance_id",
                        rust_type: "Option<String>",
                        stub_type: "str | None",
                    },
                    FrozenMember {
                        name: "warehouse_batch_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "decision_event_id",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "decision",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"reserve\", \"register\", \"reject\", \"mark_due\", \"revalidate\", \"confirm_valid\", \"confirm_due\", \"invalidate\", \"retire\"]",
                    },
                    FrozenMember {
                        name: "admission_rejections",
                        rust_type: "Vec<&'static str>",
                        stub_type: "list[Literal[\"multiple_testing_not_selected\", \"holdout_not_fresh\", \"minimum_effect_not_met\", \"power_not_adequate\"]]",
                    },
                    FrozenMember {
                        name: "lifecycle",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"sandbox\", \"candidate\", \"registered\", \"rejected\", \"invalidated\", \"retired\"]",
                    },
                    FrozenMember {
                        name: "freshness",
                        rust_type: "&'static str",
                        stub_type: "Literal[\"valid\", \"due\", \"invalid\"]",
                    },
                    FrozenMember {
                        name: "adjusted_q_value",
                        rust_type: "Option<f64>",
                        stub_type: "float | None",
                    },
                    FrozenMember {
                        name: "observed_effect",
                        rust_type: "Option<f64>",
                        stub_type: "float | None",
                    },
                    FrozenMember {
                        name: "power_status",
                        rust_type: "Option<&'static str>",
                        stub_type: "Literal[\"adequate\", \"inadequate\", \"not_evaluated\"] | None",
                    },
                    FrozenMember {
                        name: "out_of_sample_verdict",
                        rust_type: "Option<&'static str>",
                        stub_type: "Literal[\"fresh\", \"reused\"] | None",
                    },
                    FrozenMember {
                        name: "actor",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "reason",
                        rust_type: "String",
                        stub_type: "str",
                    },
                    FrozenMember {
                        name: "event_sequence",
                        rust_type: "u64",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "at_micros",
                        rust_type: "u64",
                        stub_type: "int",
                    },
                    FrozenMember {
                        name: "is_current",
                        rust_type: "bool",
                        stub_type: "bool",
                    },
                ],
                methods: &[],
            },
        ];

        let pybind = concat!(
            include_str!("../../../../alfars-py/src/factor_warehouse.rs"),
            include_str!("../../../../alfars-py/src/cluster_warehouse.rs"),
        );
        let stub = include_str!("../../../../../py-alfars/alfars/__init__.pyi");
        for class in manifest {
            assert!(
                pybind.contains(&format!("#[pyclass(name = \"{}\"", class.python_name)),
                "missing exact PyO3 class mapping for {}",
                class.python_name
            );
            let (rust_properties, rust_methods) =
                rust_surface(rust_impl_block(pybind, class.rust_name));
            let (stub_properties, stub_methods) =
                stub_surface(stub_class_block(stub, class.python_name));
            assert_eq!(
                rust_properties,
                expected_surface(class.properties, true),
                "PyO3 property roster/type mismatch for {}",
                class.python_name
            );
            assert_eq!(
                stub_properties,
                expected_surface(class.properties, false),
                "stub property roster/type mismatch for {}",
                class.python_name
            );
            assert_eq!(
                rust_methods,
                expected_surface(class.methods, true),
                "PyO3 ordinary-method roster/type mismatch for {}",
                class.python_name
            );
            assert_eq!(
                stub_methods,
                expected_surface(class.methods, false),
                "stub ordinary-method roster/type mismatch for {}",
                class.python_name
            );
        }

        let python_anchor =
            include_str!("../../../../../py-alfars/tests/test_research_public_surface.py");
        assert!(
            python_anchor.contains(concat!("def test_factor_frozen_property_roster_exact", "("))
        );
    }
}

impl FactorBatchTestRequest {
    pub fn validate(&self) -> Result<(), LabError> {
        if let Some(source) = &self.share_exchange {
            source
                .validate_integrity()
                .map_err(|e| profile_error(format!("share-exchange source: {e:?}")))?;
        }
        if self.candidates.is_empty()
            || self.family.trim().is_empty()
            || self.actor.trim().is_empty()
            || self.reason.trim().is_empty()
            || self.folds.is_empty()
            || self.bins < 2
            || !(self.fdr_alpha.is_finite() && 0.0 < self.fdr_alpha && self.fdr_alpha < 1.0)
            || !(self.minimum_effect.is_finite() && self.minimum_effect > 0.0)
            || !(self.desired_power.is_finite()
                && 0.5 < self.desired_power
                && self.desired_power < 1.0)
            || !self.booksize.is_finite()
            || self.booksize <= 0.0
            || !self.capacity_booksize.is_finite()
            || self.capacity_booksize <= 0.0
            || !self.participation_cap.is_finite()
            || self.participation_cap <= 0.0
            || self.max_task_allocation_bytes == 0
        {
            return Err(profile_error("invalid factor batch test declaration"));
        }
        let first = &self.candidates[0];
        if self.candidates.iter().any(|candidate| {
            candidate.market != first.market || candidate.universe != first.universe
        }) {
            return Err(profile_error(
                "one factor batch must use one exact market and universe",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorPolicyRevisionRequest {
    pub family_id: HypothesisFamilyId,
    pub fdr_method: FalseDiscoveryRateMethod,
    pub fdr_alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub actor: String,
    pub reason: String,
    pub max_task_allocation_bytes: u64,
}

impl FactorPolicyRevisionRequest {
    pub fn validate(&self) -> Result<(), LabError> {
        if self.actor.trim().is_empty()
            || self.reason.trim().is_empty()
            || !(self.fdr_alpha.is_finite() && 0.0 < self.fdr_alpha && self.fdr_alpha < 1.0)
            || !(self.minimum_effect.is_finite() && self.minimum_effect > 0.0)
            || !(self.desired_power.is_finite()
                && 0.5 < self.desired_power
                && self.desired_power < 1.0)
            || self.max_task_allocation_bytes == 0
        {
            return Err(profile_error("invalid factor policy revision declaration"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "operation", content = "request", rename_all = "snake_case")]
pub enum FactorBatchTaskRequest {
    TestCohort(Box<FactorBatchTestRequest>),
    RevisePolicy(FactorPolicyRevisionRequest),
}

impl FactorBatchTaskRequest {
    fn validate(&self) -> Result<(), LabError> {
        match self {
            Self::TestCohort(request) => request.validate(),
            Self::RevisePolicy(request) => request.validate(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorResearchProfile {
    pub family_alias: String,
    pub family_description: String,
    pub market: String,
    pub universe: String,
    pub fdr_method: FalseDiscoveryRateMethod,
    pub fdr_alpha: f64,
    pub minimum_effect: f64,
    pub desired_power: f64,
    pub actor: String,
    pub window: DateRange,
    pub folds: Vec<ChronologicalFold>,
    pub final_holdout: DateRange,
    pub bins: usize,
    pub booksize: f64,
    pub capacity_booksize: f64,
    pub participation_cap: f64,
    pub max_task_allocation_bytes: u64,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorCandidateSpec {
    pub name: String,
    pub tags: Vec<String>,
    pub expression: String,
    pub evidence: GateEvidence,
    pub market: String,
    pub universe: String,
    pub direction: FactorDirection,
    pub supersedes: Option<FactorReleaseId>,
    pub revision_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
// The frozen W3 task carrier keeps the complete cohort declaration inline;
// boxing only this variant would change the public Rust construction shape.
#[allow(
    clippy::large_enum_variant,
    reason = "Legacy FactorBatchOperation is dispatched once per W2 cohort or policy batch task"
)]
pub enum FactorBatchOperation {
    TestCohort {
        candidates: Vec<FactorCandidateSpec>,
        backtest: FactorBacktestSpec,
    },
    RevisePolicy,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBatchSpec {
    pub family: FactorFamily,
    pub family_alias: FactorFamilyAlias,
    pub policy: FactorFamilyPolicy,
    pub operation: FactorBatchOperation,
    pub actor: String,
    pub reason: String,
    pub submitted_at_micros: u64,
    pub submission_id: String,
    pub max_task_allocation_bytes: u64,
    pub format_version: u16,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CandidateDisposition {
    Registered,
    Rejected {
        reasons: Vec<FactorAdmissionRejection>,
    },
    KeptValid,
    MarkedDue {
        reason: FactorDueReason,
    },
    Revalidated,
    RemainsDue,
    ExactAlias {
        basis: ExactDuplicateBasis,
        representative_attempt_id: HypothesisAttemptId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub enum FactorBatchAllocationStage {
    CandidateIdentity,
    PhaseOneRepresentative,
    ValueIndex,
    AttemptLedger,
    MultipleTesting,
    SimilarityStreaming,
    ArtifactReadPass,
    ArtifactHashPass,
    ArtifactWritePass,
    DecisionReplay,
    BatchPublication,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBatchAllocationBudget {
    pub stage: FactorBatchAllocationStage,
    pub requested_bytes: u64,
    pub allocation_budget_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBatchResourcePlan {
    pub max_task_allocation_bytes: u64,
    pub stage_budgets: Vec<FactorBatchAllocationBudget>,
    pub shared_peak_bytes: u64,
    pub per_representative_peak_bytes: u64,
    pub planned_parallel_representatives: u32,
    pub cpu_permits: u32,
    pub planned_peak_bytes: u64,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBatchEntry {
    pub candidate_id: FactorCandidateId,
    pub definition_id: FactorDefinitionId,
    pub release_id: FactorReleaseId,
    pub local_factor_id: FactorId,
    pub value_id: FactorValueId,
    pub performance_id: Option<PerformanceSnapshotId>,
    pub attempt_id: HypothesisAttemptId,
    pub representative_id: HypothesisAttemptId,
    pub disposition: CandidateDisposition,
    pub lifecycle: FactorLifecycle,
    pub freshness: FactorFreshness,
    pub p_value: AttemptPValue,
    pub effective_p_value: f64,
    pub adjusted_q_value: f64,
    pub observed_effect: Option<f64>,
    pub minimum_effect: f64,
    pub meets_minimum_effect: bool,
    pub power_status: PowerStatus,
    pub out_of_sample_verdict: OutOfSampleVerdict,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorLifecycleUpdate {
    pub release_id: FactorReleaseId,
    pub prior_lifecycle: FactorLifecycle,
    pub prior_freshness: FactorFreshness,
    pub next_lifecycle: FactorLifecycle,
    pub next_freshness: FactorFreshness,
    pub freshness_verdict: FactorFreshnessVerdict,
    pub decision_event_id: DecisionEventId,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorWarehouseRecord {
    pub release_id: FactorReleaseId,
    pub definition_id: FactorDefinitionId,
    pub display_name: String,
    pub alias_count: usize,
    pub tags: Vec<String>,
    pub local_factor_id: FactorId,
    pub family_id: HypothesisFamilyId,
    pub policy_id: FamilyPolicyId,
    pub cohort_id: Option<CohortId>,
    pub attempt_id: Option<HypothesisAttemptId>,
    pub value_id: Option<FactorValueId>,
    pub performance_id: Option<PerformanceSnapshotId>,
    pub warehouse_batch_id: WarehouseBatchId,
    pub decision_event_id: DecisionEventId,
    pub decision: FactorDecisionKind,
    pub admission_rejections: Vec<FactorAdmissionRejection>,
    pub lifecycle: FactorLifecycle,
    pub freshness: FactorFreshness,
    pub adjusted_q_value: Option<f64>,
    pub observed_effect: Option<f64>,
    pub power_status: Option<PowerStatus>,
    pub out_of_sample_verdict: Option<OutOfSampleVerdict>,
    pub actor: String,
    pub reason: String,
    pub event_sequence: u64,
    pub at_micros: u64,
    pub is_current: bool,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorWarehousePage {
    pub records: Vec<FactorWarehouseRecord>,
    pub next_after_release_id: Option<FactorReleaseId>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorHistory {
    pub release_id: FactorReleaseId,
    pub records: Vec<FactorWarehouseRecord>,
    pub current: FactorWarehouseRecord,
    pub next_event_id: Option<DecisionEventId>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorBatchReport {
    pub family_id: HypothesisFamilyId,
    pub policy_id: FamilyPolicyId,
    pub trigger: MultipleTestingTrigger,
    pub cohort_id: Option<CohortId>,
    pub warehouse_batch_id: WarehouseBatchId,
    pub entries: Vec<FactorBatchEntry>,
    pub lifecycle_updates: Vec<FactorWarehouseRecord>,
    pub resource_plan: FactorBatchResourcePlan,
    pub multiple_testing_fingerprint: String,
    pub similarity_fingerprint: Option<String>,
    pub decision_event_ids: Vec<DecisionEventId>,
    pub source_batch_digest: String,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SharedConfigFile {
    version: u32,
    env: toml::Value,
    instrument: Option<toml::Value>,
    data: toml::Value,
    tushare: Option<toml::Value>,
    paths: Option<toml::Value>,
    mine: Option<toml::Value>,
    factor_warehouse: Option<RawFactorWarehouseConfig>,
    distributed_research: Option<toml::Value>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFactorWarehouseConfig {
    format_version: u16,
    research_namespace: String,
    root: PathBuf,
    max_artifact_bytes: u64,
    max_inline_metadata_bytes: usize,
    max_batch_metadata_bytes: usize,
    max_batch_metadata_rows: usize,
    max_batch_candidates: usize,
    max_query_rows: usize,
    orphan_grace_micros: u64,
    research: RawFactorResearchProfile,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFactorResearchProfile {
    family_alias: String,
    family_description: String,
    market: String,
    universe: String,
    fdr_method: String,
    fdr_alpha: f64,
    minimum_effect: f64,
    desired_power: f64,
    actor: String,
    window: [String; 2],
    folds: Vec<[[String; 2]; 2]>,
    final_holdout: [String; 2],
    bins: usize,
    booksize: f64,
    capacity_booksize: f64,
    participation_cap: f64,
    max_task_allocation_bytes: u64,
}

fn profile_error(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("factor warehouse config: {}", detail.into()))
}

fn parse_profile_date(value: &str) -> Result<alfars_core::time::Date, LabError> {
    let parsed = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d")
        .map_err(|error| profile_error(format!("invalid date {value:?}: {error}")))?;
    alfars_core::time::Date::from_civil(
        chrono::Datelike::year(&parsed),
        chrono::Datelike::month(&parsed) as u8,
        chrono::Datelike::day(&parsed) as u8,
    )
    .ok_or_else(|| profile_error(format!("invalid date {value:?}")))
}

fn parse_profile_range(values: &[String; 2]) -> Result<DateRange, LabError> {
    DateRange::new(
        parse_profile_date(&values[0])?,
        parse_profile_date(&values[1])?,
    )
    .ok_or_else(|| profile_error("date range start must not follow end"))
}

impl FactorResearchProfile {
    fn computed_fingerprint(&self) -> Result<String, LabError> {
        let mut unsigned = self.clone();
        unsigned.deterministic_fingerprint.clear();
        let bytes = serde_json::to_vec(&unsigned)
            .map_err(|error| profile_error(format!("profile encode failed: {error}")))?;
        let mut digest = Sha256Hasher::new();
        digest.update(b"alfars.factor-research-profile\0");
        digest.update((bytes.len() as u64).to_be_bytes());
        digest.update(bytes);
        Ok(digest.finalize_hex())
    }

    pub fn validate(&self) -> Result<(), LabError> {
        if self.family_alias.trim().is_empty()
            || self.family_description.trim().is_empty()
            || self.market != "CN"
            || self.universe.trim().is_empty()
            || self.actor.trim().is_empty()
            || !(self.fdr_alpha.is_finite() && 0.0 < self.fdr_alpha && self.fdr_alpha < 1.0)
            || !(self.minimum_effect.is_finite() && self.minimum_effect > 0.0)
            || !(self.desired_power.is_finite()
                && 0.5 < self.desired_power
                && self.desired_power < 1.0)
            || self.folds.is_empty()
            || self.bins < 2
            || !self.booksize.is_finite()
            || self.booksize <= 0.0
            || !self.capacity_booksize.is_finite()
            || self.capacity_booksize <= 0.0
            || !self.participation_cap.is_finite()
            || self.participation_cap <= 0.0
            || self.max_task_allocation_bytes == 0
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(profile_error("invalid research profile declaration"));
        }
        Ok(())
    }
}

pub fn load_factor_warehouse_config(
    path: &Path,
) -> Result<
    Option<(
        alfars_warehouse::FactorWarehouseConfig,
        FactorResearchProfile,
    )>,
    LabError,
> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| profile_error(format!("read failed: {error}")))?;
    let shared: SharedConfigFile = toml::from_str(&text)
        .map_err(|error| profile_error(format!("TOML parse failed: {error}")))?;
    let _ = (
        shared.env,
        shared.instrument,
        shared.data,
        shared.tushare,
        shared.paths,
        shared.mine,
        shared.distributed_research,
    );
    if shared.version != 1 {
        return Err(profile_error("shared config version must be 1"));
    }
    let Some(raw) = shared.factor_warehouse else {
        return Ok(None);
    };
    let config = alfars_warehouse::FactorWarehouseConfig {
        format_version: raw.format_version,
        research_namespace: raw.research_namespace,
        root: raw.root,
        max_artifact_bytes: raw.max_artifact_bytes,
        max_inline_metadata_bytes: raw.max_inline_metadata_bytes,
        max_batch_metadata_bytes: raw.max_batch_metadata_bytes,
        max_batch_metadata_rows: raw.max_batch_metadata_rows,
        max_batch_candidates: raw.max_batch_candidates,
        max_query_rows: raw.max_query_rows,
        orphan_grace_micros: raw.orphan_grace_micros,
    };
    config
        .validate()
        .map_err(|error| profile_error(format!("store declaration invalid: {error}")))?;
    let fdr_method = match raw.research.fdr_method.as_str() {
        "bh" => FalseDiscoveryRateMethod::BenjaminiHochberg,
        "by" => FalseDiscoveryRateMethod::BenjaminiYekutieli,
        _ => return Err(profile_error("fdr_method must be bh|by")),
    };
    let folds = raw
        .research
        .folds
        .iter()
        .map(|fold| {
            let train = parse_profile_range(&fold[0])?;
            let validation = parse_profile_range(&fold[1])?;
            Ok(ChronologicalFold {
                train: records::FactorDateRange {
                    start: alfars_core::time::TradingDate::from(train.start()),
                    end: alfars_core::time::TradingDate::from(train.end()),
                },
                validation: records::FactorDateRange {
                    start: alfars_core::time::TradingDate::from(validation.start()),
                    end: alfars_core::time::TradingDate::from(validation.end()),
                },
            })
        })
        .collect::<Result<Vec<_>, LabError>>()?;
    let mut profile = FactorResearchProfile {
        family_alias: raw.research.family_alias,
        family_description: raw.research.family_description,
        market: raw.research.market,
        universe: raw.research.universe,
        fdr_method,
        fdr_alpha: raw.research.fdr_alpha,
        minimum_effect: raw.research.minimum_effect,
        desired_power: raw.research.desired_power,
        actor: raw.research.actor,
        window: parse_profile_range(&raw.research.window)?,
        folds,
        final_holdout: parse_profile_range(&raw.research.final_holdout)?,
        bins: raw.research.bins,
        booksize: raw.research.booksize,
        capacity_booksize: raw.research.capacity_booksize,
        participation_cap: raw.research.participation_cap,
        max_task_allocation_bytes: raw.research.max_task_allocation_bytes,
        deterministic_fingerprint: String::new(),
    };
    profile.deterministic_fingerprint = profile.computed_fingerprint()?;
    profile.validate()?;
    Ok(Some((config, profile)))
}

pub fn checkpoint_factor_batch_tasks(
    tasks: &mut [TaskSpec],
    submitted_at_micros: u64,
) -> Result<(), LabError> {
    for task in tasks
        .iter_mut()
        .filter(|task| task.kind == TaskKind::FactorBatchRun)
    {
        if task.inputs.len() == 3 {
            continue;
        }
        if task.inputs.len() != 1 || submitted_at_micros == 0 {
            return Err(profile_error(
                "FactorBatchRun requires one unchecked declaration before checkpointing",
            ));
        }
        let request: FactorBatchTaskRequest = serde_json::from_str(&task.inputs[0])
            .map_err(|error| profile_error(format!("batch request decode failed: {error}")))?;
        request.validate()?;
        let declaration = serde_json::to_vec(&request)
            .map_err(|error| profile_error(format!("batch request encode failed: {error}")))?;
        let mut digest = Sha256Hasher::new();
        digest.update(b"alfars.factor-batch-submission\0");
        digest.update((declaration.len() as u64).to_be_bytes());
        digest.update(&declaration);
        digest.update(submitted_at_micros.to_be_bytes());
        let submission_id = digest.finalize_hex();
        task.inputs.push(submitted_at_micros.to_string());
        task.inputs.push(submission_id);
    }
    Ok(())
}

pub(crate) struct PhaseOneProduct {
    pub release: alfars_expr::legacy::factor_warehouse::FactorReleaseInput,
    pub candidate: alfars_expr::legacy::factor_warehouse::FactorCandidate,
    pub report: Arc<alfars_diag::legacy::factor_evidence::StrictFactorTestReport>,
    pub binding: Arc<alfars_diag::legacy::factor_evidence::StrictFactorTestBinding>,
    pub phase_one: factor_warehouse::PreparedPhaseOneArtifacts,
    pub value: Arc<SimilarityValuePanel>,
}

pub(crate) enum PhaseOneOutcome {
    Complete(Box<PhaseOneProduct>),
    FormationIncomplete {
        candidate: alfars_expr::legacy::factor_warehouse::FactorCandidate,
        owner: Box<factor_warehouse::PreparedIncompletePhaseOne>,
    },
}

impl PhaseOneProduct {
    pub(crate) fn from_owner(
        release: alfars_expr::legacy::factor_warehouse::FactorReleaseInput,
        candidate: alfars_expr::legacy::factor_warehouse::FactorCandidate,
        phase_one: factor_warehouse::PreparedPhaseOneArtifacts,
    ) -> Self {
        Self {
            release,
            candidate,
            report: phase_one.shared_strict_report(),
            binding: phase_one.shared_strict_binding(),
            value: phase_one.shared_similarity_value(),
            phase_one,
        }
    }
}

pub(super) fn factor_get_impl(
    lab: &AlfarsLab,
    release_id: &FactorReleaseId,
) -> Result<FactorWarehouseRecord, LabError> {
    lab.factor_get_inner(release_id)
}

pub(super) fn factor_history_impl(
    lab: &AlfarsLab,
    release_id: &FactorReleaseId,
    after_event_id: Option<&DecisionEventId>,
    limit: usize,
) -> Result<FactorHistory, LabError> {
    lab.factor_history_inner(release_id, after_event_id, limit)
}

pub(super) fn factor_aliases_impl(
    lab: &AlfarsLab,
    release_id: &FactorReleaseId,
    after_candidate_id: Option<&FactorCandidateId>,
    limit: usize,
) -> Result<Vec<FactorCandidateSpec>, LabError> {
    lab.factor_aliases_inner(release_id, after_candidate_id, limit)
}

#[allow(
    clippy::too_many_arguments,
    reason = "legacy warehouse list query preserves exact filter pagination arguments"
)]
pub(super) fn factor_list_impl(
    lab: &AlfarsLab,
    lifecycle: Option<FactorLifecycle>,
    freshness: Option<FactorFreshness>,
    family_id: Option<&HypothesisFamilyId>,
    required_tags: &[String],
    after_release_id: Option<&FactorReleaseId>,
    limit: usize,
) -> Result<FactorWarehousePage, LabError> {
    lab.factor_list_inner(
        lifecycle,
        freshness,
        family_id,
        required_tags,
        after_release_id,
        limit,
    )
}

pub(super) fn factor_research_profile_impl(
    lab: &AlfarsLab,
) -> Result<FactorResearchProfile, LabError> {
    lab.factor_research_profile_inner()
}

pub(super) fn default_factor_batch_request_impl(
    lab: &AlfarsLab,
    candidates: Vec<FactorCandidateSpec>,
    fdr_alpha: Option<f64>,
    reason: Option<String>,
) -> Result<FactorBatchTestRequest, LabError> {
    lab.default_factor_batch_request_inner(candidates, fdr_alpha, reason)
}

pub(crate) fn strict_backtest_for_candidate(
    request: &FactorBatchTestRequest,
    reservation: &alfars_expr::legacy::registry::FactorReservation,
    candidate: &FactorCandidateSpec,
) -> Result<FactorBacktestSpec, LabError> {
    strict_backtest_for_local_factor(
        request,
        reservation.local_factor_id.as_u64().to_string(),
        candidate,
    )
}

pub(crate) fn strict_test_declaration(
    request: &FactorBatchTestRequest,
) -> Result<String, LabError> {
    request.validate()?;
    let candidate = request
        .candidates
        .first()
        .ok_or_else(|| profile_error("empty test declaration roster"))?;
    strict_backtest_for_local_factor(request, "1".into(), candidate)?
        .test_declaration_fingerprint()
        .map_err(|e| profile_error(format!("test declaration: {e:?}")))
}

pub(crate) fn run_phase_one_candidate(
    lab: &mut AlfarsLab,
    request: &FactorBatchTestRequest,
    candidate: &FactorCandidateSpec,
    reservation: &alfars_expr::legacy::registry::FactorReservation,
    context: &alfars_warehouse::ArtifactWriteContext,
    retain_graph_payloads: bool,
    operators: &alfars_expr::OperatorRegistry,
) -> Result<PhaseOneOutcome, LabError> {
    lab.run_phase_one_candidate_inner(
        request,
        candidate,
        reservation,
        context,
        retain_graph_payloads,
        operators,
    )
}

pub(crate) fn freeze_local_mine_cohort(
    lab: &mut AlfarsLab,
    request: &FactorBatchTestRequest,
    submitted_at: u64,
    submission_id: &str,
) -> Result<FactorCohort, LabError> {
    lab.freeze_local_mine_cohort_inner(request, submitted_at, submission_id)
}

pub(crate) fn run_factor_batch_task(
    lab: &mut AlfarsLab,
    inputs: &[String],
) -> Result<TaskOutcome, LabError> {
    lab.run_factor_batch_with_frozen_cohort_inner(inputs, None)
}

pub(crate) fn run_factor_batch_with_frozen_cohort(
    lab: &mut AlfarsLab,
    inputs: &[String],
    frozen: Option<&FactorCohort>,
) -> Result<TaskOutcome, LabError> {
    lab.run_factor_batch_with_frozen_cohort_inner(inputs, frozen)
}

fn strict_backtest_for_local_factor(
    request: &FactorBatchTestRequest,
    expected_factor_id: String,
    candidate: &FactorCandidateSpec,
) -> Result<FactorBacktestSpec, LabError> {
    let operators = alfars_expr::OperatorRegistry::platform();
    let expression = alfars_expr::parse_checked_program(&candidate.expression, &operators)
        .map_err(|error| profile_error(format!("factor expression invalid: {error:?}")))?;
    Ok(FactorBacktestSpec {
        schema_version: if request
            .share_exchange
            .as_ref()
            .is_some_and(|s| s.schema_version() == 2)
        {
            "factor-backtest-spec.v3"
        } else if request.share_exchange.is_some() {
            "factor-backtest-spec.v2"
        } else {
            "factor-backtest-spec.v1"
        }
        .into(),
        share_exchange: request.share_exchange.clone(),
        expected_factor_id,
        expected_base_factor_key: expression.key().0.clone(),
        expected_market: candidate.market.clone(),
        expected_direction: candidate.direction,
        bins: request.bins,
        engine: records::FactorBacktestEngine::CpuSerialT2,
        exposure: alfars_executor::legacy::serial_matrix::SerialExposureDecl::SignedFactor {
            caliber: alfars_executor::legacy::serial_matrix::FixedBooksizeAdditive {
                booksize: request.booksize,
            },
            participation_caliber:
                alfars_executor::legacy::serial_matrix::ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
        },
        lag: alfars_executor::legacy::serial_matrix::FactorLag::OneSession,
        order_execution_model: alfars_executor::legacy::serial_matrix::OrderExecutionModel {
            benchmark: alfars_executor::legacy::serial_matrix::ExecutionBenchmark::CanonicalDailyVwap,
            sizing: alfars_executor::legacy::serial_matrix::SizingPolicy::ContinuousSizing,
        },
        trading_constraints: alfars_executor::legacy::serial_matrix::TradingConstraints::strict_factor(),
        schedule: alfars_executor::RebalanceSchedule::Daily,
        formation_policy:
            alfars_expr::legacy::qcut::FactorFormationPolicy::LeadingUnavailablePrefixThenFail,
        price_coordinate:
            records::FactorResearchPriceCoordinate::BackwardAdjustedFirstValid,
        cost_profile: alfars_executor::FactorCostProfile::AlphaBaseline,
        capacity_booksize: request.capacity_booksize,
        participation_cap: request.participation_cap,
        max_task_allocation_bytes: request.max_task_allocation_bytes,
        evaluation_plan: records::ChronologicalEvaluationPlan {
            folds: request.folds.clone(),
            final_holdout: records::FactorDateRange {
                start: alfars_core::time::TradingDate::from(request.final_holdout.start()),
                end: alfars_core::time::TradingDate::from(request.final_holdout.end()),
            },
        },
    })
}

trait FactorResearchInternalExt {
    fn required_factor_warehouse(
        &self,
    ) -> Result<&alfars_warehouse::FactorWarehouseStore, LabError>;
    fn factor_get_inner(
        &self,
        release_id: &FactorReleaseId,
    ) -> Result<FactorWarehouseRecord, LabError>;
    fn factor_history_inner(
        &self,
        release_id: &FactorReleaseId,
        after_event_id: Option<&DecisionEventId>,
        limit: usize,
    ) -> Result<FactorHistory, LabError>;
    fn factor_aliases_inner(
        &self,
        release_id: &FactorReleaseId,
        after_candidate_id: Option<&FactorCandidateId>,
        limit: usize,
    ) -> Result<Vec<FactorCandidateSpec>, LabError>;
    #[allow(
        clippy::too_many_arguments,
        reason = "legacy warehouse list query preserves exact filter pagination arguments"
    )]
    fn factor_list_inner(
        &self,
        lifecycle: Option<FactorLifecycle>,
        freshness: Option<FactorFreshness>,
        family_id: Option<&HypothesisFamilyId>,
        required_tags: &[String],
        after_release_id: Option<&FactorReleaseId>,
        limit: usize,
    ) -> Result<FactorWarehousePage, LabError>;
    fn factor_research_profile_inner(&self) -> Result<FactorResearchProfile, LabError>;
    fn default_factor_batch_request_inner(
        &self,
        candidates: Vec<FactorCandidateSpec>,
        fdr_alpha: Option<f64>,
        reason: Option<String>,
    ) -> Result<FactorBatchTestRequest, LabError>;
    fn run_phase_one_for_batch_candidate(
        &mut self,
        request: &FactorBatchTestRequest,
        candidate: &FactorCandidateSpec,
        reservation: &alfars_expr::legacy::registry::FactorReservation,
        context: &alfars_warehouse::ArtifactWriteContext,
    ) -> Result<PhaseOneProduct, LabError>;
    fn run_phase_one_candidate_inner(
        &mut self,
        request: &FactorBatchTestRequest,
        candidate: &FactorCandidateSpec,
        reservation: &alfars_expr::legacy::registry::FactorReservation,
        context: &alfars_warehouse::ArtifactWriteContext,
        retain_graph_payloads: bool,
        operators: &alfars_expr::OperatorRegistry,
    ) -> Result<PhaseOneOutcome, LabError>;
    fn freeze_local_mine_cohort_inner(
        &mut self,
        request: &FactorBatchTestRequest,
        submitted_at: u64,
        submission_id: &str,
    ) -> Result<FactorCohort, LabError>;
    fn run_factor_batch_with_frozen_cohort_inner(
        &mut self,
        inputs: &[String],
        frozen: Option<&FactorCohort>,
    ) -> Result<TaskOutcome, LabError>;
    fn run_factor_policy_revision_task(
        &mut self,
        request: FactorPolicyRevisionRequest,
        submitted_at_micros: u64,
    ) -> Result<TaskOutcome, LabError>;
}

impl FactorResearchInternalExt for AlfarsLab {
    fn required_factor_warehouse(
        &self,
    ) -> Result<&alfars_warehouse::FactorWarehouseStore, LabError> {
        warehouse_state(self)
            .and_then(|s| s.factor_warehouse.as_ref())
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".to_string(),
                reason: "not configured".to_string(),
            })
    }

    fn factor_get_inner(
        &self,
        release_id: &FactorReleaseId,
    ) -> Result<FactorWarehouseRecord, LabError> {
        let empty = empty_factor_registry();
        factor_warehouse::factor_warehouse_get(
            self.required_factor_warehouse()?,
            factor_registry_ref(self).unwrap_or(&empty),
            release_id,
        )
    }

    fn factor_history_inner(
        &self,
        release_id: &FactorReleaseId,
        after_event_id: Option<&DecisionEventId>,
        limit: usize,
    ) -> Result<FactorHistory, LabError> {
        let empty = empty_factor_registry();
        factor_warehouse::factor_warehouse_history(
            self.required_factor_warehouse()?,
            factor_registry_ref(self).unwrap_or(&empty),
            release_id,
            after_event_id,
            limit,
        )
    }

    fn factor_aliases_inner(
        &self,
        release_id: &FactorReleaseId,
        after_candidate_id: Option<&FactorCandidateId>,
        limit: usize,
    ) -> Result<Vec<FactorCandidateSpec>, LabError> {
        let store = self.required_factor_warehouse()?;
        alfars_warehouse::legacy::w2_diag::factor_warehouse_aliases(
            store,
            release_id,
            after_candidate_id,
            limit,
        )
        .map_err(factor_warehouse::map_w3_replay_error)?
        .into_iter()
        .map(|candidate| {
            let input =
                factor_warehouse::replay_committed_release_input(store, &candidate.release_id)?;
            let universe = input
                .release()
                .universe
                .named_pit()
                .map(|(base, _)| base.to_string())
                .ok_or_else(|| profile_error("public aliases require a named universe"))?;
            let market = input
                .release()
                .market_params
                .markets
                .first()
                .map(|value| value.market.clone())
                .ok_or_else(|| profile_error("public alias market is absent"))?;
            let revision_reason = input.release().revision_reason.map(|reason| {
                match reason {
                    alfars_expr::RevisionReason::Initial => "initial",
                    alfars_expr::RevisionReason::ImplementationChange => "implementation_change",
                    alfars_expr::RevisionReason::UpstreamDataChange => "upstream_data_change",
                    alfars_expr::RevisionReason::ParameterChange => "parameter_change",
                    alfars_expr::RevisionReason::MarketReparameterized => "market_reparameterized",
                }
                .to_string()
            });
            Ok(FactorCandidateSpec {
                name: candidate.canonical_name,
                tags: candidate.sorted_tags,
                expression: input.definition().canonical_expression.clone(),
                evidence: input.release().evidence.clone(),
                market,
                universe,
                direction: input.release().direction,
                supersedes: input.release().supersedes.clone(),
                revision_reason,
            })
        })
        .collect()
    }

    fn factor_list_inner(
        &self,
        lifecycle: Option<FactorLifecycle>,
        freshness: Option<FactorFreshness>,
        family_id: Option<&HypothesisFamilyId>,
        required_tags: &[String],
        after_release_id: Option<&FactorReleaseId>,
        limit: usize,
    ) -> Result<FactorWarehousePage, LabError> {
        let empty = empty_factor_registry();
        factor_warehouse::factor_warehouse_list(
            self.required_factor_warehouse()?,
            factor_registry_ref(self).unwrap_or(&empty),
            lifecycle,
            freshness,
            family_id,
            required_tags,
            after_release_id,
            limit,
        )
    }

    fn factor_research_profile_inner(&self) -> Result<FactorResearchProfile, LabError> {
        warehouse_state(self)
            .and_then(|s| s.factor_research_profile.clone())
            .ok_or_else(|| LabError::DistributedResearch {
                code:
                    alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode::NotFound,
                detail: "factor research profile is not bound".into(),
            })
    }

    fn default_factor_batch_request_inner(
        &self,
        candidates: Vec<FactorCandidateSpec>,
        fdr_alpha: Option<f64>,
        reason: Option<String>,
    ) -> Result<FactorBatchTestRequest, LabError> {
        let profile = warehouse_state(self)
            .and_then(|s| s.factor_research_profile.as_ref())
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".to_string(),
                reason: "not configured".to_string(),
            })?;
        let alpha = fdr_alpha.unwrap_or(profile.fdr_alpha);
        if alpha != profile.fdr_alpha {
            return Err(profile_error(
                "test_batch fdr_alpha differs from the configured current policy; use revise_policy",
            ));
        }
        let reason = reason.unwrap_or_else(|| "FactorTestBatch".to_string());
        if reason.trim().is_empty() {
            return Err(profile_error("test_batch reason must be non-empty"));
        }
        let request = FactorBatchTestRequest {
            share_exchange: None,
            candidates,
            family: profile.family_alias.clone(),
            fdr_method: profile.fdr_method,
            fdr_alpha: alpha,
            minimum_effect: profile.minimum_effect,
            desired_power: profile.desired_power,
            actor: profile.actor.clone(),
            reason,
            window: profile.window,
            folds: profile.folds.clone(),
            final_holdout: profile.final_holdout,
            bins: profile.bins,
            booksize: profile.booksize,
            capacity_booksize: profile.capacity_booksize,
            participation_cap: profile.participation_cap,
            max_task_allocation_bytes: profile.max_task_allocation_bytes,
        };
        request.validate()?;
        Ok(request)
    }

    fn run_phase_one_for_batch_candidate(
        &mut self,
        request: &FactorBatchTestRequest,
        candidate: &FactorCandidateSpec,
        reservation: &alfars_expr::legacy::registry::FactorReservation,
        context: &alfars_warehouse::ArtifactWriteContext,
    ) -> Result<PhaseOneProduct, LabError> {
        match self.run_phase_one_candidate_inner(
            request,
            candidate,
            reservation,
            context,
            true,
            &alfars_expr::OperatorRegistry::platform(),
        )? {
            PhaseOneOutcome::Complete(product) => Ok(*product),
            PhaseOneOutcome::FormationIncomplete { .. } => Err(profile_error(
                "formation-incomplete owner requires resumable cohort execution",
            )),
        }
    }

    fn run_phase_one_candidate_inner(
        &mut self,
        request: &FactorBatchTestRequest,
        candidate: &FactorCandidateSpec,
        reservation: &alfars_expr::legacy::registry::FactorReservation,
        context: &alfars_warehouse::ArtifactWriteContext,
        retain_graph_payloads: bool,
        operators: &alfars_expr::OperatorRegistry,
    ) -> Result<PhaseOneOutcome, LabError> {
        let release = factor_registry_ref(self)
            .and_then(|r| r.stable_input_for_local(&reservation.local_factor_id))
            .cloned()
            .ok_or_else(|| profile_error("reserved release input is missing"))?;
        let presentation = alfars_expr::legacy::factor_warehouse::FactorCandidate::derive(
            release.release.id.clone(),
            candidate.name.clone(),
            candidate.tags.clone(),
        )
        .map_err(|error| profile_error(format!("factor candidate invalid: {error:?}")))?;
        if presentation.id != reservation.candidate_id {
            return Err(profile_error("reservation candidate identity mismatch"));
        }
        let backtest = strict_backtest_for_candidate(request, reservation, candidate)?;
        backtest
            .validate()
            .map_err(|error| profile_error(format!("factor backtest invalid: {error:?}")))?;
        let token = &reservation.release_id.as_str()[..16];
        let factor_id = reservation.local_factor_id.as_u64().to_string();
        let factor_task = TaskId::new(format!("factor-run-{token}"));
        let backtest_task = TaskId::new(format!("factor-backtest-{token}"));
        let diag_task = TaskId::new(format!("factor-test-{token}"));
        let retry = RetryPolicy {
            error_class: ErrorClass::NonRetryable,
            max_attempts: 0,
            backoff: alfars_core::time::Duration::from_micros(0),
        };
        let graph = TaskGraph {
            tasks: vec![
                TaskSpec {
                    id: factor_task.clone(),
                    kind: TaskKind::FactorRun,
                    inputs: vec![
                        factor_id.clone(),
                        candidate.expression.clone(),
                        candidate.market.clone(),
                        serde_json::json!({
                            "direction": match candidate.direction {
                                alfars_contracts::domain_ids::expr::FactorDirection::Long => "long",
                                alfars_contracts::domain_ids::expr::FactorDirection::Reverse => "reverse",
                            },
                            "universe": candidate.universe,
                        })
                        .to_string(),
                    ],
                    outputs: vec!["factor-value".to_string()],
                    retry: retry.clone(),
                    depends_on: Vec::new(),
                },
                TaskSpec {
                    id: backtest_task.clone(),
                    kind: TaskKind::FactorBacktestRun,
                    inputs: vec![serde_json::to_string(&backtest).map_err(|error| {
                        profile_error(format!("factor backtest encode failed: {error}"))
                    })?],
                    outputs: vec!["factor-backtest".to_string()],
                    retry: retry.clone(),
                    depends_on: vec![factor_task.clone()],
                },
                TaskSpec {
                    id: diag_task.clone(),
                    kind: TaskKind::DiagRun,
                    inputs: vec![factor_id],
                    outputs: vec!["factor-test".to_string()],
                    retry,
                    depends_on: vec![factor_task.clone(), backtest_task.clone()],
                },
            ],
            // `depends_on` is the single dependency declaration for this private graph.
            // Mirroring the same relationships in `edges` would deliver each upstream
            // artifact twice to the downstream task.
            edges: Vec::new(),
            version: "factor-batch-phase-one-1".to_string(),
            concurrency_rules: Vec::new(),
        };
        drop(backtest);
        let graph_id = self.submit(&graph)?;
        drop(graph);
        drop((factor_task, backtest_task, diag_task));
        let stored = if retain_graph_payloads {
            load_graph(self, &graph_id)?
        } else {
            // This graph belongs to the resumable onboarding call. Its owner
            // artifacts are checkpointed in the warehouse; retaining another
            // JSON copy per completed candidate defeats bounded execution.
            let mut stored = task_state_mut(self)
                .graphs
                .remove(&graph_id)
                .ok_or_else(|| profile_error("private Phase One graph disappeared"))?;
            let payloads = stored
                .nodes
                .iter_mut()
                .map(|node| std::mem::take(&mut node.artifacts))
                .collect::<Vec<_>>();
            persist_graph(self, &graph_id, &stored)?;
            for (node, artifacts) in stored.nodes.iter_mut().zip(payloads) {
                node.artifacts = artifacts;
            }
            stored
        };
        drop(graph_id);
        let mut factor_json = None;
        let mut backtest_json = None;
        let mut strict = None;
        for artifact in stored.nodes.iter().flat_map(|node| &node.artifacts) {
            if let Some(json) = artifact.strip_prefix("factorvalue:") {
                factor_json = Some(json);
            } else if let Some(json) = artifact.strip_prefix("factorbacktest:") {
                backtest_json = Some(json);
            } else if let Some(json) = artifact.strip_prefix("diag:") {
                strict = Some(json);
            }
        }
        let graph_diagnostics = || {
            stored
                .nodes
                .iter()
                .map(|node| {
                    format!(
                        "{}:{:?}:{}:[{}]",
                        node.spec.id.as_str(),
                        node.state,
                        node.error.as_deref().unwrap_or("ok"),
                        node.artifacts
                            .iter()
                            .map(|artifact| artifact
                                .split_once(':')
                                .map_or(artifact.as_str(), |v| v.0))
                            .collect::<Vec<_>>()
                            .join(",")
                    )
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        let factor_json = factor_json.ok_or_else(|| {
            profile_error(format!(
                "FactorRun artifact absent; graph diagnostics: {}",
                graph_diagnostics()
            ))
        })?;
        if backtest_json.is_none() && !retain_graph_payloads {
            let spec = strict_backtest_for_candidate(request, reservation, candidate)?;
            let retained = stored.retained_allocation_bytes()?;
            let research = self
                .research_ctx()
                .ok_or_else(|| profile_error("formation label requires research cutoff"))?;
            let formation_store = warehouse_state(self)
                .and_then(|s| s.factor_warehouse.clone())
                .ok_or_else(|| profile_error("formation checkpoint requires warehouse"))?;
            let env = self
                .data_env_mut()
                .ok_or_else(|| profile_error("formation replay requires Data"))?;
            let data_bytes = env
                .onboarding_inputs_downcast::<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>()
                .map_or(0, |inputs| inputs.retained_allocation_bytes);
            let remaining = request
                .max_task_allocation_bytes
                .checked_sub(data_bytes)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "retained Data exceeds formation grant".into(),
                })?;
            let factor_bytes = factor_warehouse::phase_one_packaging_allocation(
                [factor_json],
                retained,
                remaining,
            )?;
            let factor = records::FactorValueRecord::decode(factor_json, Some(&env.env.registry))
                .map_err(|e| profile_error(format!("formation factor: {e:?}")))?;
            if let Some(failure) =
                factor_warehouse::replay_formation_failure(&factor, &spec, remaining)?
            {
                let source = scheduler::assemble_factor_label_source(
                    env,
                    &factor,
                    remaining
                        .checked_sub(factor_bytes)
                        .ok_or_else(|| LabError::ResourceLimit {
                            detail: "formation label grant exhausted".into(),
                        })?,
                    research,
                )?;
                let record = factor_warehouse::FormationIncompleteRecord::from_failure(
                    spec,
                    failure,
                    &factor,
                    &source,
                    context.code_git_hash.clone(),
                );
                let source_json =
                    serde_json::to_string(&source).map_err(|e| profile_error(e.to_string()))?;
                let record_json =
                    serde_json::to_string(&record).map_err(|e| profile_error(e.to_string()))?;
                drop((factor, source, record));
                let owner = factor_warehouse::prepare_incomplete_phase_one(
                    &release,
                    operators,
                    factor_json,
                    &source_json,
                    &record_json,
                    Some(&env.env.registry),
                    retained,
                    remaining,
                    &mut |encoder| formation_store.put_artifact(encoder, context),
                )?;
                return Ok(PhaseOneOutcome::FormationIncomplete {
                    candidate: presentation,
                    owner: Box::new(owner),
                });
            }
        }
        let backtest_json = backtest_json.ok_or_else(|| {
            profile_error(format!(
                "FactorBacktest artifact absent; graph diagnostics: {}",
                graph_diagnostics()
            ))
        })?;
        let strict = strict.ok_or_else(|| {
            profile_error(format!(
                "strict factor output absent; graph diagnostics: {}",
                graph_diagnostics()
            ))
        })?;
        let allocation = if retain_graph_payloads {
            None
        } else {
            let retained_inputs = self
                .data_env_ref()
                .and_then(|env| env.onboarding_inputs_downcast::<alfars_data::legacy::research::factor_inputs::DailyFactorInputs>())
                .map_or(0, |inputs| inputs.retained_allocation_bytes);
            let remaining = request
                .max_task_allocation_bytes
                .checked_sub(retained_inputs)
                .ok_or_else(|| LabError::ResourceLimit {
                    detail: "retained Data exceeds Phase One task grant".into(),
                })?;
            Some((stored.retained_allocation_bytes()?, remaining))
        };
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".to_string(),
                reason: "not configured".to_string(),
            })?;
        let data_registry = &self
            .data_env_ref()
            .ok_or_else(|| profile_error("config-assembled data environment is absent"))?
            .env
            .registry;
        let phase_one = factor_warehouse::prepare_phase_one_task_artifacts(
            &release,
            operators,
            factor_json,
            data_registry,
            backtest_json,
            strict,
            allocation,
            &mut |encoder| store.put_artifact(encoder, context),
        )?;
        Ok(PhaseOneOutcome::Complete(Box::new(
            PhaseOneProduct::from_owner(release, presentation, phase_one),
        )))
    }

    fn freeze_local_mine_cohort_inner(
        &mut self,
        request: &FactorBatchTestRequest,
        submitted_at: u64,
        submission_id: &str,
    ) -> Result<FactorCohort, LabError> {
        request.validate()?;
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| profile_error("warehouse is not configured"))?;
        let mut candidate_ids = std::collections::BTreeSet::new();
        let mut scope = None;
        let operators = alfars_expr::OperatorRegistry::platform();
        for candidate in &request.candidates {
            let reservation = self.reserve_factor_candidate(candidate)?;
            if !candidate_ids.insert(reservation.candidate_id) {
                return Err(profile_error(
                    "frozen admission contains duplicate directed candidates",
                ));
            }
            let release = factor_registry_ref(self)
                .and_then(|r| r.stable_input_for_local(&reservation.local_factor_id))
                .ok_or_else(|| profile_error("reserved release missing"))?;
            let current = release
                .research_scope_id(&operators)
                .map_err(|e| profile_error(format!("scope: {e:?}")))?;
            if scope.as_ref().is_some_and(|previous| previous != &current) {
                return Err(profile_error("mixed frozen research scopes"));
            }
            scope = Some(current);
        }
        let family = FactorFamily::derive(
            store.config().research_namespace.clone(),
            scope.ok_or_else(|| profile_error("empty frozen roster"))?,
            alfars_diag::legacy::factor_evidence::LabelCaliber::SameDateCloseOverExRightPrevClose,
            FactorEffectCaliber::PositiveMeanHoldoutRankIc,
        )
        .map_err(|e| profile_error(format!("family: {e:?}")))?;
        let _lease = onboarding::guard_onboarding_family(self, &family.id)?;
        let history =
            alfars_warehouse::legacy::w2_diag::replay_w3_decision_history(&store, &family.id)
                .map_err(factor_warehouse::map_w3_replay_error)?;
        let previous = alfars_warehouse::legacy::w2_diag::replay_w3_family_context(
            &store, &history, &family.id,
        )
        .map_err(factor_warehouse::map_w3_replay_error)?;
        let (policy, sequence) = if let Some(previous) = previous {
            if previous.family != family
                || previous.policy.method != request.fdr_method
                || previous.policy.alpha != request.fdr_alpha
                || previous.policy.minimum_effect != request.minimum_effect
                || previous.policy.desired_power != request.desired_power
            {
                return Err(profile_error(
                    "current family policy differs from frozen declaration",
                ));
            }
            (
                previous.policy,
                history
                    .candidate_aliases
                    .iter()
                    .map(|(n, _)| *n)
                    .max()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| profile_error("cohort sequence overflow"))?,
            )
        } else {
            (
                FactorFamilyPolicy::initial(
                    family.id.clone(),
                    request.fdr_method,
                    request.fdr_alpha,
                    request.minimum_effect,
                    request.desired_power,
                )
                .map_err(|e| profile_error(format!("policy: {e:?}")))?,
                1,
            )
        };
        let research = self
            .research_ctx()
            .ok_or_else(|| profile_error("research cutoff absent"))?;
        let cutoff = crate::legacy::local_mine_legacy::mine_phase::simple_hash(&format!(
            "{:?}|{}",
            research.cutoff(),
            research.generation()
        ))
        .to_string();
        FactorCohort::freeze(
            &family,
            &policy,
            candidate_ids.into_iter().collect(),
            strict_test_declaration(request)?,
            cutoff,
            research.generation() as u64,
            sequence,
            submitted_at,
            submission_id,
            submission_id,
        )
        .map_err(|e| profile_error(format!("frozen cohort: {e:?}")))
    }

    /// The local workflow persists this exact cohort before any evaluation.
    /// The ordinary low-level API retains its original cohort construction.
    fn run_factor_batch_with_frozen_cohort_inner(
        &mut self,
        inputs: &[String],
        frozen: Option<&FactorCohort>,
    ) -> Result<scheduler::TaskOutcome, LabError> {
        if inputs.len() != 3 {
            return Err(profile_error(
                "FactorBatchRun requires checkpointed request/time/submission inputs",
            ));
        }
        let request: FactorBatchTaskRequest = serde_json::from_str(&inputs[0])
            .map_err(|error| profile_error(format!("batch request decode failed: {error}")))?;
        request.validate()?;
        let submitted_at_micros = inputs[1]
            .parse::<u64>()
            .map_err(|_| profile_error("checkpointed batch time is invalid"))?;
        if submitted_at_micros == 0 || inputs[2].len() != 64 {
            return Err(profile_error("checkpointed batch identity is invalid"));
        }
        let request = match request {
            FactorBatchTaskRequest::TestCohort(request) => *request,
            FactorBatchTaskRequest::RevisePolicy(request) => {
                return self.run_factor_policy_revision_task(request, submitted_at_micros);
            }
        };
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".to_string(),
                reason: "not configured".to_string(),
            })?;
        let profile = warehouse_state(self)
            .and_then(|s| s.factor_research_profile.clone())
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".to_string(),
                reason: "not configured".to_string(),
            })?;
        if request.candidates.len() > store.config().max_batch_candidates {
            return Err(LabError::ResourceLimit {
                detail: format!(
                    "factor batch candidate count {} exceeds configured maximum {}",
                    request.candidates.len(),
                    store.config().max_batch_candidates
                ),
            });
        }
        if request.candidates[0].market != profile.market
            || request.candidates[0].universe != profile.universe
            || request.window != profile.window
        {
            return Err(profile_error(
                "batch market/universe/window differs from the configured research profile",
            ));
        }
        let context = alfars_warehouse::ArtifactWriteContext {
            attempted_at_micros: submitted_at_micros,
            code_git_hash: alfars_core::provenance::git_hash().to_string(),
        };
        let mut products = Vec::new();
        let mut family_lease = None;
        products
            .try_reserve_exact(request.candidates.len())
            .map_err(|_| LabError::ResourceLimit {
                detail: "factor batch Phase One roster allocation failed".to_string(),
            })?;
        for candidate in &request.candidates {
            let reservation = self.reserve_factor_candidate(candidate)?;
            if family_lease.is_none() {
                let release = factor_registry_ref(self)
                    .and_then(|r| r.stable_input_for_local(&reservation.local_factor_id))
                    .ok_or_else(|| profile_error("reserved release is missing"))?;
                let scope = release
                    .research_scope_id(&alfars_expr::OperatorRegistry::platform())
                    .map_err(|error| profile_error(format!("research scope invalid: {error:?}")))?;
                let family = FactorFamily::derive(
                    store.config().research_namespace.clone(),
                    scope,
                    alfars_diag::legacy::factor_evidence::LabelCaliber::SameDateCloseOverExRightPrevClose,
                    FactorEffectCaliber::PositiveMeanHoldoutRankIc,
                )
                .map_err(|error| profile_error(format!("factor family invalid: {error:?}")))?;
                family_lease = Some(onboarding::guard_onboarding_family(self, &family.id)?);
            }
            products.push(self.run_phase_one_for_batch_candidate(
                &request,
                candidate,
                &reservation,
                &context,
            )?);
        }
        products.sort_unstable_by(|left, right| left.candidate.id.cmp(&right.candidate.id));
        let operators = alfars_expr::OperatorRegistry::platform();
        let research_scope = products[0]
            .release
            .research_scope_id(&operators)
            .map_err(|error| profile_error(format!("research scope invalid: {error:?}")))?;
        for product in &products {
            if product
                .release
                .research_scope_id(&operators)
                .map_err(|error| profile_error(format!("research scope invalid: {error:?}")))?
                != research_scope
                || product.report.label_caliber != products[0].report.label_caliber
            {
                return Err(profile_error("factor batch contains mixed research scopes"));
            }
        }
        let first_test_declaration = &products[0].binding.test_declaration_fingerprint;
        let mismatched_test_declarations = products
            .iter()
            .enumerate()
            .filter(|(_, product)| {
                product.binding.test_declaration_fingerprint != *first_test_declaration
            })
            .map(|(index, product)| {
                format!(
                    "{index}:{}:{}",
                    product.candidate.id.as_str(),
                    product.binding.test_declaration_fingerprint
                )
            })
            .collect::<Vec<_>>();
        if !mismatched_test_declarations.is_empty() {
            return Err(profile_error(format!(
                "factor batch test-declaration mismatch: first={first_test_declaration}, mismatches={mismatched_test_declarations:?}"
            )));
        }
        let family = FactorFamily::derive(
            store.config().research_namespace.clone(),
            research_scope,
            products[0].report.label_caliber,
            FactorEffectCaliber::PositiveMeanHoldoutRankIc,
        )
        .map_err(|error| profile_error(format!("factor family invalid: {error:?}")))?;
        let history =
            alfars_warehouse::legacy::w2_diag::replay_w3_decision_history(&store, &family.id)
                .map_err(factor_warehouse::map_w3_replay_error)?;
        let replayed_context = alfars_warehouse::legacy::w2_diag::replay_w3_family_context(
            &store, &history, &family.id,
        )
        .map_err(factor_warehouse::map_w3_replay_error)?;
        let (
            family_alias,
            policy,
            prior_attempts,
            prior_links,
            prior_out_of_sample_entries,
            cohort_sequence,
        ) = match replayed_context {
            Some(existing) => {
                if existing.family != family
                    || existing.policy.method != request.fdr_method
                    || existing.policy.alpha != request.fdr_alpha
                    || existing.policy.minimum_effect != request.minimum_effect
                    || existing.policy.desired_power != request.desired_power
                {
                    return Err(profile_error(
                        "test_batch policy differs from the committed current policy; use revise_policy",
                    ));
                }
                let sequence = history
                    .candidate_aliases
                    .iter()
                    .map(|(sequence, _)| *sequence)
                    .max()
                    .unwrap_or(0)
                    .checked_add(1)
                    .ok_or_else(|| profile_error("factor cohort sequence overflow"))?;
                (
                    existing.family_alias,
                    existing.policy,
                    existing.attempts,
                    existing.links,
                    existing.out_of_sample_entries,
                    sequence,
                )
            }
            None => (
                FactorFamilyAlias::derive(
                    family.id.clone(),
                    request.family.clone(),
                    profile.family_description.clone(),
                    request.actor.clone(),
                    submitted_at_micros,
                )
                .map_err(|error| {
                    profile_error(format!("factor family alias invalid: {error:?}"))
                })?,
                FactorFamilyPolicy::initial(
                    family.id.clone(),
                    request.fdr_method,
                    request.fdr_alpha,
                    request.minimum_effect,
                    request.desired_power,
                )
                .map_err(|error| profile_error(format!("factor policy invalid: {error:?}")))?,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                1,
            ),
        };
        let cohort = FactorCohort::freeze(
            &family,
            &policy,
            products
                .iter()
                .map(|product| product.candidate.id.clone())
                .collect(),
            products[0].binding.test_declaration_fingerprint.clone(),
            products[0].report.cutoff_fingerprint.clone(),
            products[0].report.generation,
            cohort_sequence,
            submitted_at_micros,
            inputs[2].clone(),
            frozen.map_or_else(
                || products[0].binding.deterministic_fingerprint.clone(),
                |owner| owner.submission_fingerprint.clone(),
            ),
        )
        .map_err(|error| profile_error(format!("factor cohort invalid: {error:?}")))?;
        if frozen.is_some_and(|expected| expected != &cohort) {
            return Err(profile_error(
                "frozen cohort differs from current family predecessor, policy, roster or evaluation identity",
            ));
        }

        let mut releases = Vec::with_capacity(products.len());
        let mut candidates = Vec::with_capacity(products.len());
        let mut reports = Vec::with_capacity(products.len());
        let mut bindings = Vec::with_capacity(products.len());
        let mut values = Vec::with_capacity(products.len());
        let mut phase_one = Vec::with_capacity(products.len());
        for product in products {
            releases.push(product.release);
            candidates.push(product.candidate);
            reports.push(product.report);
            bindings.push(product.binding);
            values.push(product.value);
            phase_one.push(product.phase_one);
        }
        let potential = (0..candidates.len())
            .map(|index| W2PotentialCandidateResourceInput {
                candidate: &candidates[index],
                release: &releases[index],
                value_content_id: &values[index].value_content_id,
                report: &reports[index],
                binding: &bindings[index],
                value: &values[index],
            })
            .collect::<Vec<_>>();
        let w2_input = W2CohortResourcePlanInput {
            family: &family,
            family_alias: &family_alias,
            policy: &policy,
            cohort: &cohort,
            ordered_potential_candidates: &potential,
            prior_attempts: &prior_attempts,
            prior_links: &prior_links,
            prior_out_of_sample_entries: &prior_out_of_sample_entries,
            potential_peers: &[],
            reference_window: request.window,
            inference_declaration: &reports[0].inference.declaration,
            max_task_allocation_bytes: request.max_task_allocation_bytes,
            code_git_hash: &context.code_git_hash,
        };
        let prepared =
            factor_warehouse::prepare_w2_cohort_run(&w2_input, &phase_one, &store, &context)?;
        let published = factor_warehouse::publish_and_apply_w3_cohort_run(
            prepared,
            phase_one,
            &w2_input,
            &store,
            &context,
            factor_registry_mut(self),
            history,
            &request.actor,
            &request.reason,
        )?;
        Ok(scheduler::TaskOutcome {
            artifacts: vec![format!(
                "factorbatch:{}",
                published.warehouse_batch_id.as_str()
            )],
            audit_ids: Vec::new(),
        })
    }

    fn run_factor_policy_revision_task(
        &mut self,
        request: FactorPolicyRevisionRequest,
        submitted_at_micros: u64,
    ) -> Result<scheduler::TaskOutcome, LabError> {
        request.validate()?;
        let store = warehouse_state(self)
            .and_then(|s| s.factor_warehouse.clone())
            .ok_or_else(|| LabError::DependencyFailed {
                task: "FactorWarehouse".to_string(),
                reason: "not configured".to_string(),
            })?;
        let _family_lease = onboarding::guard_onboarding_family(self, &request.family_id)?;
        let history = alfars_warehouse::legacy::w2_diag::replay_w3_decision_history(
            &store,
            &request.family_id,
        )
        .map_err(factor_warehouse::map_w3_replay_error)?;
        let current = alfars_warehouse::legacy::w2_diag::replay_w3_family_context(
            &store,
            &history,
            &request.family_id,
        )
        .map_err(factor_warehouse::map_w3_replay_error)?
        .ok_or_else(|| profile_error("factor policy revision requires an existing family"))?;
        if current.family.id != request.family_id {
            return Err(profile_error(
                "factor policy revision family does not match the committed namespace family",
            ));
        }
        let revised_policy = FactorFamilyPolicy::revise(
            &current.policy,
            request.fdr_method,
            request.fdr_alpha,
            request.minimum_effect,
            request.desired_power,
            !current.attempts.is_empty(),
        )
        .map_err(|error| profile_error(format!("factor policy revision invalid: {error:?}")))?;
        let context = alfars_warehouse::ArtifactWriteContext {
            attempted_at_micros: submitted_at_micros,
            code_git_hash: alfars_core::provenance::git_hash().to_string(),
        };
        let input = W2PolicyResourcePlanInput {
            family: &current.family,
            family_alias: &current.family_alias,
            prior_policy: &current.policy,
            revised_policy: &revised_policy,
            prior_attempts: &current.attempts,
            prior_out_of_sample_entries: &current.out_of_sample_entries,
            max_task_allocation_bytes: request.max_task_allocation_bytes,
            code_git_hash: &context.code_git_hash,
        };
        let prepared = factor_warehouse::prepare_w2_policy_run(&input, &store, &context)?;
        let published = factor_warehouse::publish_and_apply_w3_policy_run(
            prepared,
            &input,
            &store,
            &context,
            factor_registry_mut(self),
            &history,
            &request.actor,
            &request.reason,
        )?;
        Ok(scheduler::TaskOutcome {
            artifacts: vec![format!(
                "factorbatch:{}",
                published.warehouse_batch_id.as_str()
            )],
            audit_ids: Vec::new(),
        })
    }
}

/// Derive the canonical CN 1d `FactorResearchScopeId` for a resolved PIT universe
/// selection and market name (relocated from `alfars-distributed` under ADR-021 Stage 1a).
pub fn derive_cn_daily_research_scope_id(
    selection: &alfars_data::legacy::research::universe::ResolvedUniverseSelection,
    market: &str,
) -> Result<alfars_contracts::domain_ids::expr::FactorResearchScopeId, LabError> {
    let stable_universe =
        alfars_expr::legacy::factor_warehouse::UniverseSelectionDecl::from_named_pit(selection)
            .map_err(|error| LabError::DistributedResearch {
                code: alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode::ScopeMismatch,
                detail: format!("stable universe projection failed: {error:?}"),
            })?;
    let market_params = alfars_expr::legacy::registry::MarketParamsDecl {
        markets: vec![alfars_expr::legacy::registry::MarketParams {
            market: market.to_string(),
            params: Vec::new(),
            version: "cn-equity-daily".into(),
        }],
    };
    alfars_expr::legacy::factor_warehouse::derive_research_scope_id(
        &market_params,
        &stable_universe,
        alfars_core::time::Frequency::D1,
    )
    .map_err(|error| LabError::DistributedResearch {
        code:
            alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode::ScopeMismatch,
        detail: format!("research scope derivation failed: {error:?}"),
    })
}

/// Build a governed `FactorCandidateSpec` with canonical distributed-mining
/// `GateEvidence` (relocated from `alfars-distributed` under ADR-021 Stage 1a).
#[must_use]
pub fn distributed_mine_candidate_spec(
    definition_id: &str,
    expression: String,
    direction: FactorDirection,
    source_owner_id: &str,
    dataset: alfars_core::ids::DatasetHandle,
    profile: &FactorResearchProfile,
) -> FactorCandidateSpec {
    let direction_str = match direction {
        FactorDirection::Long => "long",
        FactorDirection::Reverse => "reverse",
    };
    FactorCandidateSpec {
        name: format!("mined-{definition_id}-{direction_str}"),
        tags: vec!["distributed-mine".to_string(), "gp".to_string()],
        expression,
        evidence: GateEvidence {
            definition_doc: "CR-092 distributed Mine discovery".to_string(),
            inspection_report: format!("mine-run:{source_owner_id}"),
            code_id: alfars_core::provenance::git_hash().to_string(),
            dependency_data: vec![dataset],
            version: "distributed-mine-v1".to_string(),
            author: profile.actor.clone(),
        },
        market: profile.market.clone(),
        universe: profile.universe.clone(),
        direction,
        supersedes: None,
        revision_reason: None,
    }
}

//! Genuine formation-incomplete owners. No execution or performance is invented.
use super::*;
use crate::legacy::strat_legacy::lgbm_research as strat_lgbm_research;
use crate::legacy::task_graph::records::{FactorBacktestSpec, to_legacy_stable_panel_version};
use alfars_core::time::TradingDate;
use alfars_diag::legacy::factor_evidence::{
    FactorLabelEvidence, FactorLabelSource, LabelCaliber, build_factor_label_evidence,
};
use alfars_expr::FactorError;

#[derive(Debug, Default, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FormationFailureKind {
    #[default]
    PostFormationLoss,
    NeverFormed,
}

impl FormationFailureKind {
    fn is_post_formation_loss(&self) -> bool {
        *self == Self::PostFormationLoss
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FormationFailure {
    date: TradingDate,
    required_bins: usize,
    occupied_bins: usize,
    #[serde(
        default,
        skip_serializing_if = "FormationFailureKind::is_post_formation_loss"
    )]
    kind: FormationFailureKind,
}

/// Only replay of a genuine lagged FactorValue may create this failure.
pub fn replay_formation_failure(
    factor: &FactorValueRecord,
    spec: &FactorBacktestSpec,
    allocation_budget: u64,
) -> Result<Option<FormationFailure>, LabError> {
    spec.validate()
        .map_err(|e| owner_error("formation declaration", format!("{e:?}")))?;
    let panel = factor
        .panel_wire()
        .clone()
        .try_into_core()
        .map_err(|e| owner_error("formation factor panel", format!("{e:?}")))?;
    let factor_legacy_version = to_legacy_stable_panel_version(factor.stable_input_version())
        .map_err(|e| owner_error("formation factor lineage", format!("{e:?}")))?;
    match alfars_expr::legacy::qcut::factor_qcut_labels_from_panel(
        &panel,
        factor_legacy_version.clone(),
        factor.deterministic_fingerprint().into(),
        factor.version_seq(),
        factor_legacy_version.fingerprint.clone(),
        spec.expected_direction,
        spec.bins,
        allocation_budget,
    ) {
        Err(FactorError::InsufficientFormation {
            date,
            required_bins,
            occupied_bins,
        }) => Ok(Some(FormationFailure {
            date,
            required_bins,
            occupied_bins,
            kind: FormationFailureKind::PostFormationLoss,
        })),
        Err(FactorError::NeverFormed {
            date,
            required_bins,
            occupied_bins,
        }) => Ok(Some(FormationFailure {
            date,
            required_bins,
            occupied_bins,
            kind: FormationFailureKind::NeverFormed,
        })),
        Ok(_) => Ok(None),
        Err(FactorError::ResourceLimit { detail }) => Err(LabError::ResourceLimit { detail }),
        Err(error) => Err(owner_error("formation replay", format!("{error:?}"))),
    }
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FormationIncompleteRecord {
    format_version: u16,
    pub(super) declaration: FactorBacktestSpec,
    failure: FormationFailure,
    factor_fingerprint: String,
    label_source_fingerprint: String,
    pub(super) code_git_hash: String,
}

impl serde::Serialize for FormationIncompleteRecord {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        #[derive(serde::Serialize)]
        struct FailureWire<'a> {
            date: TradingDate,
            required_bins: usize,
            occupied_bins: usize,
            #[serde(skip_serializing_if = "Option::is_none")]
            kind: Option<&'a FormationFailureKind>,
        }
        let failure = FailureWire {
            date: self.failure.date,
            required_bins: self.failure.required_bins,
            occupied_bins: self.failure.occupied_bins,
            kind: (self.format_version != 1).then_some(&self.failure.kind),
        };
        let mut out = serializer.serialize_struct("FormationIncompleteRecord", 6)?;
        out.serialize_field("format_version", &self.format_version)?;
        out.serialize_field("declaration", &self.declaration)?;
        out.serialize_field("failure", &failure)?;
        out.serialize_field("factor_fingerprint", &self.factor_fingerprint)?;
        out.serialize_field("label_source_fingerprint", &self.label_source_fingerprint)?;
        out.serialize_field("code_git_hash", &self.code_git_hash)?;
        out.end()
    }
}

impl FormationIncompleteRecord {
    pub fn from_failure(
        declaration: FactorBacktestSpec,
        failure: FormationFailure,
        factor: &FactorValueRecord,
        source: &FactorLabelSource,
        code_git_hash: String,
    ) -> Self {
        Self {
            format_version: 2,
            declaration,
            failure,
            factor_fingerprint: factor.deterministic_fingerprint().into(),
            label_source_fingerprint: source.payload_fingerprint.clone(),
            code_git_hash,
        }
    }

    pub fn test_declaration(&self) -> Result<String, LabError> {
        self.declaration
            .test_declaration_fingerprint()
            .map_err(|e| owner_error("formation test declaration", format!("{e:?}")))
    }

    pub(super) fn semantic_version(&self) -> Result<&'static str, LabError> {
        match self.format_version {
            1 if self.failure.kind == FormationFailureKind::PostFormationLoss => {
                Ok("factor-formation-incomplete-1")
            }
            2 => Ok("factor-formation-incomplete-2"),
            _ => Err(owner_error(
                "incomplete declaration",
                "unsupported version/kind",
            )),
        }
    }
}

pub struct PreparedIncompletePhaseOne {
    pub(super) value_manifest: FactorValueManifest,
    pub(super) artifacts: Vec<PreparedArtifact>,
    pub(super) record: FormationIncompleteRecord,
    pub(super) factor: FactorValueRecord,
    pub(super) label: FactorLabelEvidence,
    pub(super) owner_fingerprint: String,
}

impl PreparedIncompletePhaseOne {
    pub(super) fn compact(
        &self,
        family: &FactorFamily,
        ordinal: u32,
        candidate: &FactorCandidate,
        release: &FactorReleaseInput,
    ) -> Result<alfars_warehouse::legacy::w2_diag::W2CompactCandidate, LabError> {
        alfars_warehouse::legacy::w2_diag::compact_w2_formation_incomplete(
            family,
            ordinal,
            candidate,
            alfars_warehouse::legacy::w2_diag::W2FormationIncompleteInput {
                candidate_id: &candidate.id,
                release,
                value: &self.value_manifest,
                factor: &self.factor,
                label: &self.label,
                declaration: &self.record.declaration,
                declaration_version: self.record.format_version,
                proof: alfars_warehouse::legacy::w2_diag::W2FormationIncompleteBound {
                    declaration_artifact_id: self.artifacts[3].id().clone(),
                    label_source_artifact_id: self.artifacts[2].id().clone(),
                    owner_fingerprint: self.owner_fingerprint.clone(),
                },
            },
        )
        .map_err(|e| diag_error("incomplete compact owner", e))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_incomplete_phase_one(
    release: &FactorReleaseInput,
    operators: &OperatorRegistry,
    factor_json: &str,
    source_json: &str,
    record_json: &str,
    registry: Option<&DatasetRegistry>,
    retained_bytes: u64,
    max_allocation_bytes: u64,
    prepare: &mut impl FnMut(
        &dyn CanonicalArtifactEncoder,
    ) -> Result<PreparedArtifact, PersistenceError>,
) -> Result<PreparedIncompletePhaseOne, LabError> {
    phase_one_packaging_allocation(
        [factor_json, source_json, record_json],
        retained_bytes,
        max_allocation_bytes,
    )?;
    let (factor, source, record, label) = validate_incomplete_inputs(
        release,
        operators,
        factor_json,
        source_json,
        record_json,
        registry,
        max_allocation_bytes,
    )?;
    let release_bytes = release
        .encode_canonical()
        .map_err(|e| owner_error("incomplete release encode", format!("{e:?}")))?;
    let factor_bytes = serde_json::to_vec(&factor)
        .map_err(|e| owner_error("incomplete factor encode", e.to_string()))?;
    let source_bytes = serde_json::to_vec(&source)
        .map_err(|e| owner_error("incomplete label encode", e.to_string()))?;
    let record_bytes = serde_json::to_vec(&record)
        .map_err(|e| owner_error("incomplete declaration encode", e.to_string()))?;
    let owner_fingerprint = hash_bytes(&record_bytes);
    let mut artifacts = Vec::new();
    for (kind, semantic_version, source_fingerprint, bytes) in [
        (
            "factor-release-input",
            "factor-release-input-1",
            release.release.id.as_str(),
            release_bytes.as_slice(),
        ),
        (
            "factor-value-record",
            "factor-value-record-2",
            factor.deterministic_fingerprint(),
            factor_bytes.as_slice(),
        ),
        (
            "factor-label-source",
            "factor-label-source.v3",
            source.payload_fingerprint.as_str(),
            source_bytes.as_slice(),
        ),
        (
            "factor-formation-incomplete",
            record.semantic_version()?,
            owner_fingerprint.as_str(),
            record_bytes.as_slice(),
        ),
    ] {
        artifacts.push(
            prepare(&BytesArtifactEncoder {
                kind,
                semantic_version,
                source_fingerprint,
                bytes,
            })
            .map_err(|e| owner_error("incomplete artifact", e.to_string()))?,
        );
    }
    let value_manifest =
        factor_value_manifest(release, &factor, artifacts[1].id(), &record.code_git_hash)?;
    let bytes = serde_json::to_vec(&value_manifest)
        .map_err(|e| owner_error("incomplete value manifest", e.to_string()))?;
    artifacts.push(
        prepare(&BytesArtifactEncoder {
            kind: "factor-value-manifest",
            semantic_version: "factor-value-manifest-1",
            source_fingerprint: value_manifest.id.as_str(),
            bytes: &bytes,
        })
        .map_err(|e| owner_error("incomplete value artifact", e.to_string()))?,
    );
    Ok(PreparedIncompletePhaseOne {
        value_manifest,
        artifacts,
        record,
        factor,
        label,
        owner_fingerprint,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_incomplete_inputs(
    release: &FactorReleaseInput,
    operators: &OperatorRegistry,
    factor_json: &str,
    source_json: &str,
    record_json: &str,
    registry: Option<&DatasetRegistry>,
    max_allocation_bytes: u64,
) -> Result<
    (
        FactorValueRecord,
        FactorLabelSource,
        FormationIncompleteRecord,
        FactorLabelEvidence,
    ),
    LabError,
> {
    release
        .validate(operators)
        .map_err(|e| owner_error("incomplete release", format!("{e:?}")))?;
    let factor = match registry {
        Some(registry) => FactorValueRecord::decode(factor_json, Some(registry)),
        None => FactorValueRecord::decode_committed(factor_json),
    }
    .map_err(|e| owner_error("incomplete factor", format!("{e:?}")))?;
    let source: FactorLabelSource = serde_json::from_str(source_json)
        .map_err(|e| owner_error("incomplete label source", e.to_string()))?;
    let record: FormationIncompleteRecord = serde_json::from_str(record_json)
        .map_err(|e| owner_error("incomplete declaration", e.to_string()))?;
    record.semantic_version()?;
    if record.format_version == 2
        && serde_json::to_string(&record)
            .map_err(|e| owner_error("incomplete declaration", e.to_string()))?
            != record_json
    {
        return Err(owner_error(
            "incomplete declaration",
            "noncanonical format-2 declaration",
        ));
    }
    let expected = replay_formation_failure(&factor, &record.declaration, max_allocation_bytes)?
        .ok_or_else(|| owner_error("incomplete formation", "factor forms all required bins"))?;
    let parsed = parse_checked_program(factor.expression(), operators)
        .map_err(|e| owner_error("incomplete expression", format!("{e:?}")))?;
    let direction = match release.release.direction {
        FactorDirection::Long => "long",
        FactorDirection::Reverse => "reverse",
    };
    let participation: Vec<bool> = factor
        .panel_wire()
        .missing
        .iter()
        .map(|reason| !matches!(reason, Some(MissingReason::NotInUniverse)))
        .collect();
    let factor_legacy_version = to_legacy_stable_panel_version(factor.stable_input_version())
        .map_err(|e| owner_error("incomplete factor lineage", format!("{e:?}")))?;
    if record.failure != expected
        || record.factor_fingerprint != factor.deterministic_fingerprint()
        || record.label_source_fingerprint != source.payload_fingerprint
        || record.code_git_hash.trim().is_empty()
        || factor.stable_release_id() != Some(release.release.id.as_str())
        || factor.stable_evaluation_id() != Some(release.release.evaluation_id.as_str())
        || release
            .definition
            .verify_committed_expression(parsed.normalized())
            .is_err()
        || factor.direction() != direction
        || factor.lag_sessions() != 1
        || record.declaration.expected_factor_id != factor.id().to_string()
        || record.declaration.expected_base_factor_key != parsed.key().0
        || record.declaration.expected_market != factor.market()
        || record.declaration.expected_direction != release.release.direction
        || source.market != factor.market()
        || source.factor_dates != factor.dates()
        || source.instruments != factor.instruments()
        || source.factor_participation != participation
        || source.factor_mask_fingerprint != factor.mask_fingerprint()
        || source.input_version.calendar != factor_legacy_version.calendar
        || source.input_version.as_of_micros != factor_legacy_version.as_of_micros
    {
        return Err(owner_error(
            "incomplete owner",
            "release/factor/declaration/label joins differ",
        ));
    }
    strat_lgbm_research::check_label_version(&source.input_version, &factor_legacy_version)?;
    let label =
        build_factor_label_evidence(&source, LabelCaliber::SameDateCloseOverExRightPrevClose)
            .map_err(|e| diag_error("incomplete genuine label", e))?;
    Ok((factor, source, record, label))
}

pub(super) fn replay_committed_incomplete(
    store: &FactorWarehouseStore,
    family: &FactorFamily,
    bound: &W2CandidateResourceBound,
    cap: u64,
) -> Result<(alfars_warehouse::legacy::w2_diag::W2ReplayedIncomplete, u64), LabError> {
    let proof = bound
        .formation_incomplete
        .as_ref()
        .ok_or_else(|| owner_error("incomplete replay", "formation proof absent"))?;
    let release_row = read_unique_inline_owner(
        store,
        WarehouseEntityKind::Release,
        bound.release_id.as_str(),
        "factor-release-input-1",
    )?;
    let operators = OperatorRegistry::platform();
    let release = FactorReleaseInput::decode_committed_canonical(&release_row.payload, &operators)
        .map_err(|e| owner_error("incomplete release replay", format!("{e:?}")))?;
    if release.release.id != bound.release_id
        || hash_bytes(&release_row.payload) != bound.release_input_fingerprint
        || release_row.source_fingerprint != bound.release_id.as_str()
    {
        return Err(owner_error("incomplete replay", "release identity differs"));
    }
    let value_bytes = read_semantic_owner(
        store,
        WarehouseEntityKind::ValueManifest,
        bound.value_id.as_str(),
        "factor-value-manifest",
        "factor-value-manifest-1",
    )?;
    let value: FactorValueManifest = serde_json::from_slice(&value_bytes)
        .map_err(|e| owner_error("incomplete value replay", e.to_string()))?;
    value
        .validate()
        .map_err(|e| owner_error("incomplete value replay", e.to_string()))?;
    let mut total = (release_row.payload.len() as u64)
        .checked_add(value_bytes.len() as u64)
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "incomplete manifest size overflow".into(),
        })?;
    let mut declaration_semantic = None;
    for id in [
        &value.factor_value_artifact_id,
        &proof.label_source_artifact_id,
        &proof.declaration_artifact_id,
    ] {
        let rows = committed_rows_for_identity(
            store,
            WarehouseEntityKind::ArtifactCommit,
            id.as_str(),
            "incomplete preflight",
        )?;
        if rows.len() != 1 {
            return Err(owner_error(
                "incomplete preflight",
                "artifact absent or ambiguous",
            ));
        }
        let manifest: WarehouseArtifactManifest = serde_json::from_slice(&rows[0].payload)
            .map_err(|e| owner_error("incomplete preflight", e.to_string()))?;
        manifest
            .validate()
            .map_err(|e| owner_error("incomplete preflight", e.to_string()))?;
        if manifest.id != *id {
            return Err(owner_error(
                "incomplete preflight",
                "artifact identity differs",
            ));
        }
        if *id == proof.declaration_artifact_id {
            if manifest.artifact_kind != "factor-formation-incomplete"
                || !matches!(
                    manifest.semantic_version.as_str(),
                    "factor-formation-incomplete-1" | "factor-formation-incomplete-2"
                )
            {
                return Err(owner_error(
                    "incomplete declaration",
                    "unknown artifact kind/version",
                ));
            }
            declaration_semantic = Some(manifest.semantic_version.clone());
        }
        total = total
            .checked_add(manifest.total_uncompressed_bytes)
            .ok_or_else(|| LabError::ResourceLimit {
                detail: "incomplete artifact size overflow".into(),
            })?;
    }
    let retained = total
        .checked_mul(12)
        .and_then(|n| n.checked_add(2 * ARTIFACT_CHUNK_BYTES as u64))
        .ok_or_else(|| LabError::ResourceLimit {
            detail: "incomplete replay size overflow".into(),
        })?;
    if retained > cap {
        return Err(LabError::ResourceLimit {
            detail: "incomplete replay exceeds ceiling".into(),
        });
    }
    let factor_bytes = read_committed_artifact(
        store,
        &value.factor_value_artifact_id,
        "factor-value-record",
        "factor-value-record-2",
        Some(&value.factor_value_fingerprint),
    )?;
    let source_bytes = read_committed_artifact(
        store,
        &proof.label_source_artifact_id,
        "factor-label-source",
        "factor-label-source.v3",
        None,
    )?;
    let record_bytes = read_committed_artifact(
        store,
        &proof.declaration_artifact_id,
        "factor-formation-incomplete",
        declaration_semantic
            .as_deref()
            .ok_or_else(|| owner_error("incomplete declaration", "manifest absent"))?,
        Some(&proof.owner_fingerprint),
    )?;
    let text = |bytes| {
        std::str::from_utf8(bytes)
            .map_err(|e: std::str::Utf8Error| owner_error("incomplete replay UTF-8", e.to_string()))
    };
    let inputs = [
        text(&factor_bytes)?,
        text(&source_bytes)?,
        text(&record_bytes)?,
    ];
    let peak = phase_one_packaging_allocation(inputs, retained, cap)?;
    let (factor, source, record, label) = validate_incomplete_inputs(
        &release, &operators, inputs[0], inputs[1], inputs[2], None, cap,
    )?;
    if Some(record.semantic_version()?) != declaration_semantic.as_deref()
        || value
            != factor_value_manifest(
                &release,
                &factor,
                &value.factor_value_artifact_id,
                &record.code_git_hash,
            )?
        || hash_bytes(&record_bytes) != proof.owner_fingerprint
        || serde_json::to_vec(&factor)
            .map_err(|e| owner_error("incomplete encode", e.to_string()))?
            != factor_bytes
        || serde_json::to_vec(&source)
            .map_err(|e| owner_error("incomplete encode", e.to_string()))?
            != source_bytes
        || serde_json::to_vec(&record)
            .map_err(|e| owner_error("incomplete encode", e.to_string()))?
            != record_bytes
    {
        return Err(owner_error("incomplete replay", "canonical owner changed"));
    }
    let statistics = alfars_warehouse::legacy::w2_diag::replay_w2_incomplete_owner(
        family,
        bound,
        alfars_warehouse::legacy::w2_diag::W2FormationIncompleteInput {
            candidate_id: &bound.candidate_id,
            release: &release,
            value: &value,
            factor: &factor,
            label: &label,
            declaration: &record.declaration,
            declaration_version: record.format_version,
            proof: proof.clone(),
        },
    )
    .map_err(|e| diag_error("incomplete measured replay", e))?;
    Ok((statistics, peak))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::factor_warehouse::research as factor_research;
    use crate::legacy::task_graph::lab_methods::{LegacyLabTaskGraphExt, Report};
    use crate::legacy::task_graph::records::{
        ChronologicalEvaluationPlan, ChronologicalFold, FactorBacktestEngine, FactorDateRange,
        FactorResearchPriceCoordinate,
    };
    use crate::legacy::task_graph::scheduler::{
        ErrorClass, RetryPolicy, TaskGraph, TaskId, TaskKind, TaskSpec,
    };
    use crate::legacy::task_graph::tushare_hooks::LegacyLabDataExt;
    use crate::session::AlfarsLab;
    use alfars_audit::{AuditEngine, SignerHandle};
    use alfars_core::ids::StorageHandle;
    use alfars_core::time::{Date, DateRange, Duration, FrozenClock, Timestamp};
    use alfars_persistence::PersistenceStore;
    use alfars_warehouse::FactorWarehouseConfig;

    #[test]
    fn factor_library_legacy_complete_replay() {
        let Some(path) = std::env::var_os("ALFARS_TEST_LEGACY_COMPLETE_CONFIG") else {
            return;
        };
        let config: toml::Value = std::fs::read_to_string(path).unwrap().parse().unwrap();
        let mut warehouse = config["factor_warehouse"].clone();
        warehouse.as_table_mut().unwrap().remove("research");
        let config: FactorWarehouseConfig = warehouse.try_into().unwrap();
        let store = FactorWarehouseStore::open(&config).unwrap();
        let mut cursor = None;
        let mut plans = 0;
        let mut runs = 0;
        loop {
            let page = store
                .rows(&WarehouseQuery {
                    entity_kind: Some(WarehouseEntityKind::ArtifactCommit),
                    entity_id: None,
                    subject_id: None,
                    family_id: None,
                    cohort_id: None,
                    after: cursor.clone(),
                    limit: config.max_query_rows,
                })
                .unwrap();
            for row in page.rows {
                let manifest: WarehouseArtifactManifest =
                    serde_json::from_slice(&row.payload).unwrap();
                if manifest.artifact_kind == "w2-statistical-resource-plan" {
                    let bytes = read_committed_artifact(
                        &store,
                        &manifest.id,
                        &manifest.artifact_kind,
                        &manifest.semantic_version,
                        None,
                    )
                    .unwrap();
                    let _plan = W2StatisticalResourcePlan::decode_canonical(&bytes)
                        .expect("legacy memory formula and exact plan bytes");
                    plans += 1;
                } else if manifest.artifact_kind == "w2-statistical-run" {
                    let bytes = read_committed_artifact(
                        &store,
                        &manifest.id,
                        &manifest.artifact_kind,
                        &manifest.semantic_version,
                        None,
                    )
                    .unwrap();
                    let run = W2StatisticalRunRecord::decode_canonical(&bytes).unwrap();
                    match run.trigger {
                        W2StatisticalRunTrigger::Cohort { .. } => {
                            replay_committed_w2_cohort_run(&store, &manifest.id).unwrap();
                        }
                        W2StatisticalRunTrigger::PolicyRevision { .. } => {
                            replay_committed_w2_policy_run(&store, &manifest.id).unwrap();
                        }
                    }
                    runs += 1;
                }
            }
            cursor = page.next;
            if cursor.is_none() {
                break;
            }
        }
        assert!(plans >= 1 && runs >= 1);
        println!("LEGACY_COMPLETE_REPLAY plans={plans} runs={runs}");
    }

    #[test]
    fn factor_library_nonevaluable_formation_real() {
        genuine_formation_journey(false, "rsv");
    }

    #[test]
    fn factor_library_nonevaluable_mixed_real() {
        genuine_formation_journey(true, "rsv");
    }

    #[test]
    fn factor_library_never_formed_real() {
        genuine_formation_journey(false, "binary");
    }

    #[test]
    fn factor_library_unmeasured_real() {
        genuine_formation_journey(false, "constant");
    }

    #[test]
    fn factor_library_never_formed_mixed_real() {
        genuine_formation_journey(true, "unavailable");
    }

    fn genuine_formation_journey(mixed: bool, case: &str) {
        let _guard = alfars_data::legacy::research::factor_coverage::tests::REAL_LAKE
            .lock()
            .unwrap();
        let root = alfars_data::testkit::require_tushare_root("formation-incomplete RSV");
        let directory = tempfile::tempdir().unwrap();
        let mut config: toml::Value =
            include_str!("../../../examples/configs/factor-library.example.toml")
                .parse()
                .unwrap();
        let source = &mut config["data"]["sources"][0];
        source["params"]["root"] = toml::Value::String(root.to_string_lossy().into_owned());
        source["rename"].as_table_mut().unwrap().retain(|key, _| {
            matches!(
                key,
                "ts_code"
                    | "trade_date"
                    | "open"
                    | "high"
                    | "low"
                    | "close"
                    | "pre_close"
                    | "vol"
                    | "amount"
                    | "adj_factor"
            )
        });
        let config_path = directory.path().join("data.toml");
        std::fs::write(&config_path, toml::to_string(&config).unwrap()).unwrap();
        let env = alfars_data::from_config(&config_path).unwrap();
        let at = Timestamp::from_micros(
            chrono::DateTime::parse_from_rfc3339("2026-09-27T00:00:00Z")
                .unwrap()
                .timestamp_micros() as u64,
        );
        let clock = Box::new(FrozenClock::new(at));
        let audit = AuditEngine::new(clock.as_ref(), SignerHandle::new(), StorageHandle::new(0));
        let mut lab = AlfarsLab::new(
            clock,
            PersistenceStore::new(StorageHandle::new(0), "formation-real".into()),
            audit,
        );
        lab.bind_data_env(env);
        lab.set_cutoff(at).unwrap();
        // The complete comparison starts after the May merger removals and
        // uses the existing suspension filter. Its short window must have
        // genuine price anchors; no price is filled or reconstructed.
        lab.universe_define(
            "hs300_formation",
            "hs300",
            if mixed {
                vec!["suspended".into()]
            } else {
                vec![]
            },
            None,
        )
        .unwrap();
        let day = |year, month, day| Date::from_civil(year, month, day).unwrap();
        let start = if case == "binary" {
            day(2014, 7, 1)
        } else if mixed {
            day(2015, 6, 8)
        } else {
            day(2015, 5, 20)
        };
        let end = if case == "binary" {
            day(2015, 1, 30)
        } else {
            day(2015, 6, 29)
        };
        lab.set_data_range(DateRange::new(start, end).unwrap())
            .unwrap();
        let mut candidate = lab
            .factor_library_candidate(
                if case == "binary" {
                    "daily-v1-06826a9a73076936276ea1ca7a331560bb975a3d1030ce47f71f72231aebe04d"
                } else {
                    "daily-v1-b5b0e61296847f673cb8487a123de5ca9430b81b5eefc3265c00adf2bbd45d0e"
                },
                "hs300_formation",
                FactorDirection::Long,
            )
            .unwrap();
        // Boundary expressions use authentic close observations and the public
        // Expr path. No market observation, owner or admission is fabricated.
        if matches!(case, "constant" | "unavailable") {
            candidate.expression = if case == "constant" {
                "close-close"
            } else {
                "close/0"
            }
            .into();
            candidate.name = format!("genuine {case} boundary");
            candidate.evidence.definition_doc = "docs/user-guide/expression-engine.md".into();
            candidate.evidence.inspection_report =
                "docs/developer/architecture/verification-and-oracles.md".into();
        }
        let reservation = lab.reserve_factor_candidate(&candidate).unwrap();
        let release = lab
            .registry
            .stable_input_for_local(&reservation.local_factor_id)
            .unwrap()
            .clone();
        let graph = TaskGraph {
            tasks: vec![TaskSpec {
                id: TaskId::new("formation-real-rsv"),
                kind: TaskKind::FactorRun,
                inputs: vec![
                    reservation.local_factor_id.as_u64().to_string(),
                    candidate.expression.clone(),
                    "CN".into(),
                    serde_json::json!({"direction":"long", "universe":"hs300_formation"})
                        .to_string(),
                ],
                outputs: vec!["factor-value".into()],
                depends_on: vec![],
                retry: RetryPolicy {
                    error_class: ErrorClass::NonRetryable,
                    max_attempts: 0,
                    backoff: Duration::from_micros(0),
                },
            }],
            edges: vec![],
            version: "formation-real-1".into(),
            concurrency_rules: vec![],
        };
        let graph_id = lab.submit(&graph).unwrap();
        let Report::FactorRun(factor) = lab.result(&graph_id).unwrap() else {
            panic!("FactorRun owner expected")
        };
        let operators = OperatorRegistry::platform();
        let range = |start: Date, end: Date| FactorDateRange {
            start: TradingDate::from_days(start.days() as u64),
            end: TradingDate::from_days(end.days() as u64),
        };
        let cap = 2 << 30;
        let spec = FactorBacktestSpec {
            schema_version: "factor-backtest-spec.v1".into(),
            share_exchange: None,
            expected_factor_id: factor.id().to_string(),
            expected_base_factor_key: parse_checked_program(factor.expression(), &operators)
                .unwrap()
                .key()
                .0
                .clone(),
            expected_market: "CN".into(),
            expected_direction: FactorDirection::Long,
            bins: 5,
            engine: FactorBacktestEngine::CpuSerialT2,
            exposure: alfars_executor::legacy::serial_matrix::SerialExposureDecl::SignedFactor {
                caliber: alfars_executor::legacy::serial_matrix::FixedBooksizeAdditive {
                    booksize: 1_000_000.0,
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
            price_coordinate: FactorResearchPriceCoordinate::BackwardAdjustedFirstValid,
            cost_profile: alfars_executor::FactorCostProfile::AlphaBaseline,
            capacity_booksize: 1_000_000.0,
            participation_cap: 0.05,
            max_task_allocation_bytes: cap,
            evaluation_plan: ChronologicalEvaluationPlan {
                folds: vec![ChronologicalFold {
                    train: range(
                        start,
                        if case == "binary" {
                            day(2014, 11, 28)
                        } else {
                            day(2015, 6, if mixed { 15 } else { 10 })
                        },
                    ),
                    validation: if case == "binary" {
                        range(day(2014, 12, 1), day(2014, 12, 31))
                    } else {
                        range(day(2015, 6, if mixed { 16 } else { 11 }), day(2015, 6, 19))
                    },
                }],
                final_holdout: range(
                    if case == "binary" {
                        day(2015, 1, 5)
                    } else {
                        day(2015, 6, 23)
                    },
                    end,
                ),
            },
        };
        let failure = replay_formation_failure(&factor, &spec, cap)
            .unwrap()
            .expect("genuine formation loss");
        if case == "rsv" {
            assert_eq!(
                failure,
                FormationFailure {
                    date: TradingDate::from_days(16615),
                    required_bins: 5,
                    occupied_bins: 4,
                    kind: FormationFailureKind::PostFormationLoss,
                }
            );
        } else {
            assert_eq!(failure.kind, FormationFailureKind::NeverFormed);
            assert_eq!(failure.required_bins, 5);
            assert_eq!(
                failure.occupied_bins,
                match case {
                    "binary" => 2,
                    "constant" => 1,
                    _ => 0,
                }
            );
            let n = factor.instruments().len();
            let first_max = factor
                .values()
                .chunks(n)
                .position(|row| {
                    let labels = alfars_expr::kernels::cs::cs_qcut(row, 5).unwrap();
                    labels
                        .iter()
                        .flatten()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        == failure.occupied_bins
                })
                .unwrap();
            assert_eq!(failure.date, factor.dates()[first_max]);
            if case == "binary" {
                let last = &factor.values()[(factor.dates().len() - 1) * n..];
                assert_eq!(last.iter().filter(|x| **x == Some(-1.0)).count(), 154);
                assert_eq!(last.iter().filter(|x| **x == Some(0.0)).count(), 145);
            }
        }
        assert!(matches!(
            replay_formation_failure(&factor, &spec, 1),
            Err(LabError::ResourceLimit { .. })
        ));
        let row = factor
            .dates()
            .iter()
            .position(|date| *date == failure.date)
            .unwrap();
        let n = factor.instruments().len();
        let actual = &factor.values()[row * n..(row + 1) * n];
        let observed = actual.iter().flatten().count();
        let zero_ties = actual.iter().filter(|value| **value == Some(0.0)).count();
        let mut counts = [0_usize; 5];
        for bin in alfars_expr::kernels::cs::cs_qcut(actual, 5)
            .unwrap()
            .iter()
            .flatten()
        {
            counts[*bin as usize] += 1;
        }
        // External SciPy average-rank diagnostic over these genuine observations.
        if !mixed && case == "rsv" {
            assert_eq!(observed, 283);
            assert_eq!(zero_ties, 161);
            assert_eq!(counts, [0, 161, 9, 57, 56]);
        }
        let research = lab.research_ctx().unwrap();
        let source = crate::legacy::task_graph::scheduler::assemble_factor_label_source(
            lab.data_env_mut().unwrap(),
            &factor,
            cap,
            research,
        )
        .unwrap();
        let record = FormationIncompleteRecord::from_failure(
            spec,
            failure,
            &factor,
            &source,
            "real-formation-test".into(),
        );
        let factor_legacy_version =
            to_legacy_stable_panel_version(factor.stable_input_version()).unwrap();
        let mut changed_version = source.input_version.clone();
        let shared = changed_version
            .inputs
            .iter_mut()
            .find(|label_input| {
                factor_legacy_version.inputs.iter().any(|feature_input| {
                    feature_input.instrument == label_input.instrument
                        && feature_input.source.current.dataset_key
                            == label_input.source.current.dataset_key
                })
            })
            .expect("RSV and raw label share genuine daily-bar inputs");
        shared
            .source
            .predecessors
            .push(shared.source.current.clone());
        assert!(
            strat_lgbm_research::check_label_version(&changed_version, &factor_legacy_version)
                .is_err()
        );
        let factor_json = serde_json::to_string(&factor).unwrap();
        let source_json = serde_json::to_string(&source).unwrap();
        let record_json = serde_json::to_string(&record).unwrap();
        let store_config = FactorWarehouseConfig {
            format_version: alfars_persistence::WAREHOUSE_FORMAT_VERSION,
            research_namespace: "formation-real".into(),
            root: directory.path().join("warehouse"),
            max_artifact_bytes: 256 << 20,
            max_inline_metadata_bytes: 256 << 10,
            max_batch_metadata_bytes: 1 << 20,
            max_batch_metadata_rows: 256,
            max_batch_candidates: 32,
            max_query_rows: 64,
            orphan_grace_micros: 1,
        };
        let store = FactorWarehouseStore::open(&store_config).unwrap();
        store.initialize().unwrap();
        let context = ArtifactWriteContext {
            attempted_at_micros: at.micros(),
            code_git_hash: record.code_git_hash.clone(),
        };
        let owner = prepare_incomplete_phase_one(
            &release,
            &operators,
            &factor_json,
            &source_json,
            &record_json,
            Some(&lab.data_env.as_ref().unwrap().env.registry),
            0,
            cap,
            &mut |encoder| store.put_artifact(encoder, &context),
        )
        .unwrap();
        // Legacy post-formation encoding remains byte-for-byte canonical and
        // reopens through the same real owners. NeverFormed is not legal in v1.
        let mut legacy = record.clone();
        legacy.format_version = 1;
        if case == "rsv" {
            let legacy_bytes = serde_json::to_string(&legacy).unwrap();
            assert!(!legacy_bytes.contains("\"kind\""));
            let legacy_owner = prepare_incomplete_phase_one(
                &release,
                &operators,
                &factor_json,
                &source_json,
                &legacy_bytes,
                None,
                0,
                cap,
                &mut |encoder| store.put_artifact(encoder, &context),
            )
            .unwrap();
            let legacy_key =
                WarehouseForeignId::parse(hash_bytes(b"legacy-post-formation")).unwrap();
            let legacy_candidate =
                FactorCandidate::derive(release.release.id.clone(), "legacy genuine RSV", vec![])
                    .unwrap();
            checkpoint_incomplete_phase_one(
                &store,
                &legacy_key,
                "legacy-rsv",
                &legacy_candidate,
                &legacy_owner,
                &context,
            )
            .unwrap();
            let legacy_reopened =
                reopen_incomplete_phase_one(&store, &legacy_key, &operators, cap).unwrap();
            assert_eq!(
                serde_json::to_string(&legacy_reopened.owner.record).unwrap(),
                legacy_bytes
            );
        } else {
            assert!(legacy.semantic_version().is_err());
        }
        assert_eq!(owner.artifacts.len(), 5);
        assert!(owner.artifacts.iter().all(|artifact| !matches!(
            artifact.manifest().artifact_kind.as_str(),
            "performance-snapshot" | "factor-backtest-record" | "strict-factor-test-report"
        )));
        let presentation =
            FactorCandidate::derive(release.release.id.clone(), candidate.name, candidate.tags)
                .unwrap();
        if matches!(case, "constant" | "unavailable") {
            let family = FactorFamily::derive(
                store.config().research_namespace.clone(),
                release.research_scope_id(&operators).unwrap(),
                LabelCaliber::SameDateCloseOverExRightPrevClose,
                alfars_diag::FactorEffectCaliber::PositiveMeanHoldoutRankIc,
            )
            .unwrap();
            owner.compact(&family, 0, &presentation, &release).unwrap();
            alfars_diag::verify_genuine_unmeasured_holdout(
                factor.panel_wire(),
                &owner.label.panel,
                &factor.stable_input_version().calendar.content_fingerprint,
                owner.record.declaration.evaluation_plan.final_holdout.start,
                owner.record.declaration.evaluation_plan.final_holdout.end,
            );
        }
        let key = WarehouseForeignId::parse(hash_bytes(b"formation-real-checkpoint")).unwrap();
        let first = checkpoint_incomplete_phase_one(
            &store,
            &key,
            "rsv5-real",
            &presentation,
            &owner,
            &context,
        )
        .unwrap();
        let retry = checkpoint_incomplete_phase_one(
            &store,
            &key,
            "rsv5-real",
            &presentation,
            &owner,
            &context,
        )
        .unwrap();
        assert_eq!(first, retry);
        assert!(reopen_checkpoint_phase_one(&store, &key, &operators, cap).is_err());
        let expected_manifest = owner.value_manifest.clone();
        let expected_fingerprint = owner.owner_fingerprint.clone();
        drop((owner, store));
        let store = FactorWarehouseStore::open(&store_config).unwrap();
        let reopened = reopen_incomplete_phase_one(&store, &key, &operators, cap).unwrap();
        assert_eq!(reopened.owner.value_manifest, expected_manifest);
        assert_eq!(reopened.owner.owner_fingerprint, expected_fingerprint);
        assert_eq!(reopened.owner.factor, factor);
        assert_eq!(
            reopened.owner.label.source_payload_fingerprint,
            source.payload_fingerprint
        );
        assert_eq!(
            checkpoint_phase_one_completion(&store, &key, &operators, cap)
                .unwrap()
                .unwrap()
                .2,
            record.test_declaration().unwrap()
        );
        assert!(matches!(
            reopen_incomplete_phase_one(&store, &key, &operators, 1),
            Err(LabError::ResourceLimit { .. })
        ));
        let mut changed = record.clone();
        changed.failure.occupied_bins += 1;
        assert!(
            prepare_incomplete_phase_one(
                &release,
                &operators,
                &factor_json,
                &source_json,
                &serde_json::to_string(&changed).unwrap(),
                None,
                0,
                cap,
                &mut |encoder| store.put_artifact(encoder, &context)
            )
            .is_err()
        );
        for change in ["missing-kind", "unknown-kind", "unknown-version"] {
            let kind = format!(
                ",\"kind\":{}",
                serde_json::to_string(&record.failure.kind).unwrap()
            );
            let invalid = match change {
                "missing-kind" => record_json.replace(&kind, ""),
                "unknown-kind" => record_json.replace(&kind, ",\"kind\":\"Unknown\""),
                _ => record_json.replace("\"format_version\":2", "\"format_version\":99"),
            };
            assert_ne!(invalid, record_json);
            assert!(
                prepare_incomplete_phase_one(
                    &release,
                    &operators,
                    &factor_json,
                    &source_json,
                    &invalid,
                    None,
                    0,
                    cap,
                    &mut |encoder| store.put_artifact(encoder, &context),
                )
                .is_err(),
                "{change}"
            );
        }
        if mixed {
            factor_library_nonevaluable_cohort_real(
                &mut lab,
                &store,
                &reopened.owner,
                &release,
                &presentation,
                &context,
                cap,
            );
        }
        println!(
            "authentic {case}: suspended_filter={mixed} observed={observed} zero-ties={zero_ties} bins={counts:?}; five owner artifacts; restart/idempotence/cap/tamper passed"
        );
    }

    fn factor_library_nonevaluable_cohort_real(
        lab: &mut AlfarsLab,
        store: &FactorWarehouseStore,
        owner: &PreparedIncompletePhaseOne,
        release: &FactorReleaseInput,
        presentation: &FactorCandidate,
        context: &ArtifactWriteContext,
        cap: u64,
    ) {
        use super::super::streamed::{
            CheckpointCohortLoader, prepare_streamed_w2_cohort_run, publish_checkpoint_cohort,
        };
        use alfars_warehouse::legacy::w2_diag::FactorEffectCaliber;
        use alfars_warehouse::{
            AttemptNonEvaluationReason, AttemptPValue, FalseDiscoveryRateMethod,
        };
        let operators = OperatorRegistry::platform();
        let family = FactorFamily::derive(
            store.config().research_namespace.clone(),
            release.research_scope_id(&operators).unwrap(),
            LabelCaliber::SameDateCloseOverExRightPrevClose,
            FactorEffectCaliber::PositiveMeanHoldoutRankIc,
        )
        .unwrap();
        let alias = FactorFamilyAlias::derive(
            family.id.clone(),
            "RSV formation",
            "Authentic 2015 formation failure",
            "alfars-test",
            context.attempted_at_micros,
        )
        .unwrap();
        let policy = FactorFamilyPolicy::initial(
            family.id.clone(),
            FalseDiscoveryRateMethod::BenjaminiHochberg,
            0.05,
            0.02,
            0.8,
        )
        .unwrap();
        // A genuine complete owner exercises the mixed publication path. Its
        // values and backtest are calculated by the same public task pipeline.
        let complete_spec = factor_research::FactorCandidateSpec {
            name: "close-rank complete comparison".into(),
            expression: if owner.factor.values().iter().all(Option::is_none) {
                // Genuine leading constant ranks; availability begins inside
                // the holdout, giving siblings different inspected images.
                "if(gt(ts_count(close,12),11),cs_rank(close),0)"
            } else {
                "cs_rank(close)"
            }
            .into(),
            evidence: alfars_expr::legacy::registry::GateEvidence {
                definition_doc: "docs/user-guide/expression-engine.md".into(),
                inspection_report: "docs/developer/architecture/verification-and-oracles.md".into(),
                code_id: "src/expr/rank.rs".into(),
                dependency_data: vec![alfars_core::ids::DatasetHandle::new(1)],
                version: "genuine-mixed-cohort".into(),
                author: "alfars-test".into(),
            },
            market: "CN".into(),
            universe: "hs300_formation".into(),
            direction: FactorDirection::Long,
            tags: vec![],
            supersedes: None,
            revision_reason: None,
        };
        let backtest = &owner.record.declaration;
        let request = factor_research::FactorBatchTestRequest {
            share_exchange: None,
            candidates: vec![complete_spec.clone()],
            family: "RSV formation".into(),
            fdr_method: FalseDiscoveryRateMethod::BenjaminiHochberg,
            fdr_alpha: 0.05,
            minimum_effect: 0.02,
            desired_power: 0.8,
            actor: "alfars-test".into(),
            reason: "genuine mixed cohort".into(),
            window: DateRange::new(
                backtest.evaluation_plan.folds[0].train.start.date(),
                Date::from_civil(2015, 6, 29).unwrap(),
            )
            .unwrap(),
            folds: backtest.evaluation_plan.folds.clone(),
            final_holdout: DateRange::new(
                Date::from_civil(2015, 6, 23).unwrap(),
                Date::from_civil(2015, 6, 29).unwrap(),
            )
            .unwrap(),
            bins: 5,
            booksize: 1_000_000.0,
            capacity_booksize: 1_000_000.0,
            participation_cap: 0.05,
            max_task_allocation_bytes: cap,
        };
        let reservation = lab.reserve_factor_candidate(&complete_spec).unwrap();
        warehouse_state_mut(&mut lab).factor_warehouse = Some(store.clone());
        let factor_research::PhaseOneOutcome::Complete(complete) =
            factor_research::run_phase_one_candidate(
                &mut lab,
                &request,
                &complete_spec,
                &reservation,
                context,
                true,
                &operators,
            )
            .unwrap()
        else {
            panic!("genuine close-rank comparison must complete");
        };
        let alias_candidate =
            FactorCandidate::derive(release.release.id.clone(), "RSV5 source alias", vec![])
                .unwrap();
        let mut candidates = vec![
            presentation.clone(),
            alias_candidate,
            complete.candidate.clone(),
        ];
        candidates.sort_by(|a, b| a.id.cmp(&b.id));
        let mut keys = Vec::new();
        for candidate in &candidates {
            let key =
                WarehouseForeignId::parse(hash_bytes(candidate.id.as_str().as_bytes())).unwrap();
            if candidate.id == complete.candidate.id {
                checkpoint_phase_one(
                    store,
                    &key,
                    "close-rank-real",
                    candidate,
                    &complete.phase_one,
                    context,
                )
                .unwrap();
            } else {
                checkpoint_incomplete_phase_one(
                    store,
                    &key,
                    "rsv5-real",
                    candidate,
                    owner,
                    context,
                )
                .unwrap();
            }
            keys.push(key);
        }
        let cohort = FactorCohort::freeze(
            &family,
            &policy,
            candidates.iter().map(|c| c.id.clone()).collect(),
            owner.record.test_declaration().unwrap(),
            hash_json(&format!("{:?}", lab.research_ctx().unwrap().cutoff())).unwrap(),
            lab.research_ctx().unwrap().generation() as u64,
            1,
            context.attempted_at_micros,
            "RSV genuine cohort",
            hash_json(&candidates).unwrap(),
        )
        .unwrap();
        let owners =
            reopen_checkpoint_cohort(store, &family, &cohort, &keys, &operators, cap).unwrap();
        let input = alfars_warehouse::legacy::w2_diag::W2StreamedCohortResourcePlanInput {
            family: &family,
            family_alias: &alias,
            policy: &policy,
            cohort: &cohort,
            ordered_candidates: &owners.candidates,
            prior_attempts: &[],
            prior_links: &[],
            prior_out_of_sample_entries: &[],
            potential_peers: &[],
            reference_window: DateRange::new(
                backtest.evaluation_plan.folds[0].train.start.date(),
                Date::from_civil(2015, 6, 19).unwrap(),
            )
            .unwrap(),
            inference_declaration: owners.candidates[0].inference_declaration(),
            max_task_allocation_bytes: cap,
            code_git_hash: &context.code_git_hash,
        };
        let loader = CheckpointCohortLoader {
            store,
            owners: &owners,
            operators: &operators,
            peers: &[],
        };
        let prepared =
            prepare_streamed_w2_cohort_run(&input, &owners, &loader, store, context).unwrap();
        if owner.factor.values().iter().all(Option::is_none) {
            alfars_diag::verify_genuine_mixed_oos_images(
                &family.id,
                &cohort.id,
                &prepared.cohort_output.new_attempts,
            );
        }
        let measured = &prepared.cohort_output.new_attempts[0]
            .factor_date_image
            .ordered_dates;
        assert!(!measured.is_empty());
        assert!(measured.iter().all(|d| *d
            >= owner.record.declaration.evaluation_plan.final_holdout.start
            && *d <= owner.record.declaration.evaluation_plan.final_holdout.end));
        assert_eq!(prepared.cohort_output.finalized_links.len(), 3);
        let snapshot = &prepared.cohort_output.multiple_testing;
        assert_eq!(
            snapshot.hypotheses.len(),
            2,
            "exact aliases do not inflate hypothesis count"
        );
        let hypothesis = snapshot
            .hypotheses
            .iter()
            .find(|h| {
                matches!(
                    h.p_value,
                    AttemptPValue::NotEvaluated {
                        reason: AttemptNonEvaluationReason::PhaseOneIncomplete
                    }
                )
            })
            .unwrap();
        assert_eq!(
            hypothesis.p_value,
            AttemptPValue::NotEvaluated {
                reason: AttemptNonEvaluationReason::PhaseOneIncomplete
            }
        );
        assert_eq!(hypothesis.effective_p_value, 1.0);
        assert_eq!(hypothesis.adjusted_q_value, 1.0);
        assert!(!hypothesis.selected && hypothesis.observed_effect.is_none());
        // R stats::p.adjust BH: for the real two-hypothesis family [p, 1],
        // the adjusted complete-owner value is min(2p, 1).
        let other = snapshot
            .hypotheses
            .iter()
            .find(|h| h.attempt_id != hypothesis.attempt_id)
            .unwrap();
        assert_eq!(
            other.adjusted_q_value,
            (2.0 * other.effective_p_value).min(1.0)
        );
        let expected = snapshot.clone();
        let history = replay_w3_decision_history(store, &family.id).unwrap();
        let published = publish_checkpoint_cohort(
            prepared,
            owners,
            &family,
            &alias,
            &policy,
            &cohort,
            &[],
            &[],
            &[],
            store,
            context,
            &mut lab.registry,
            history,
            "alfars-test",
            "genuine incomplete rejection",
        )
        .unwrap();
        let fresh = FactorWarehouseStore::open(store.config()).unwrap();
        let replayed = replay_committed_w2_cohort_run(&fresh, &published.run_artifact_id).unwrap();
        assert_eq!(replayed.multiple_testing, expected);
        assert_eq!(
            replayed
                .links
                .iter()
                .filter(
                    |l| l.performance_id.is_none() && l.phase_one_incomplete_fingerprint.is_some()
                )
                .count(),
            2
        );
        assert_eq!(
            replayed
                .links
                .iter()
                .filter(
                    |l| l.performance_id.is_some() && l.phase_one_incomplete_fingerprint.is_none()
                )
                .count(),
            1
        );
        let history = replay_w3_decision_history(&fresh, &family.id).unwrap();
        let reject = history
            .factor_events
            .iter()
            .find(|e| {
                e.decision == FactorDecisionKind::Reject && e.release_id == release.release.id
            })
            .unwrap();
        assert_eq!(reject.format_version, 2);
        assert!(reject.performance_id.is_none());
        assert_eq!(
            reject.phase_one_incomplete_fingerprint.as_deref(),
            Some(owner.owner_fingerprint.as_str())
        );
        let mut invalid = reject.clone();
        invalid.phase_one_incomplete_fingerprint = None;
        assert!(invalid.validate().is_err());
        invalid = reject.clone();
        invalid.decision = FactorDecisionKind::Register;
        assert!(invalid.validate().is_err());
        assert_eq!(
            lab.registry.lifecycle(&release.release.id),
            Some(FactorLifecycle::Rejected)
        );
        println!(
            "genuine mixed cohort: complete rank factor plus two incomplete aliases; two hypotheses, incomplete p=q=1, format-2 Reject, committed financial replay passed"
        );
    }
}

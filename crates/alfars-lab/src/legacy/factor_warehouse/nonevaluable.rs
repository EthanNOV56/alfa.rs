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

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy non-evaluable W2 phase-one artifact builder preserves established signature"
)]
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

#[allow(
    clippy::too_many_arguments,
    reason = "Legacy non-evaluable W2 input validator verifies release, policy, and cutoff arguments explicitly"
)]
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
}

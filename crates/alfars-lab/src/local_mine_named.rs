//! CR-193 explicit research harness. No warehouse admission is performed here.
use super::*;
use serde::de::DeserializeOwned;
use std::collections::BTreeSet;

#[path = "local_mine_named_records.rs"]
mod records;
pub use records::*;
#[path = "local_mine_named_codec.rs"]
mod codec;
#[path = "local_mine_named_economics.rs"]
mod economics;
#[path = "local_mine_named_inputs.rs"]
mod inputs;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NamedCodecKind {
    Plan,
    Phase,
    Result,
    Roster,
    Checkpoint,
    EconomicInput,
    Binding,
    Economics,
    ReplayWitness,
}

/// Runtime declaration only. Provider profiles are already resolved, secret-free
/// values; credential paths and live-send authorization are never serialized.
pub struct NamedMineDeclaration {
    pub profile: FactorResearchProfile,
    pub economic_windows: NamedMineEconomicWindowsV1,
    pub sources: Vec<NamedMineSourceDeclaration>,
    pub required_fields: BTreeMap<String, String>,
    pub limits: NamedMineLimitsV1,
}
pub struct NamedMineSourceDeclaration {
    pub fold_ordinal: usize,
    pub request: MineRunRequest,
    pub provider: Option<MineProviderProfileV2>,
    pub seed: u64,
}

/// Readonly replay retains metadata between phase reads, never both numerical
/// phase payloads. This is process-local and is not an additional wire record.
#[derive(Serialize)]
struct NamedPhaseReplayWitness {
    coverage: DailyFactorCoverage,
    axis: Vec<u64>,
    generation: u64,
    cutoff_micros: u64,
    incomplete: bool,
}

struct NamedSourceReplay {
    generation: u64,
    incomplete: bool,
}

pub(super) fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(super) fn named_hash<T: Serialize + ?Sized>(
    domain: &[u8],
    value: &T,
) -> Result<String, LabError> {
    struct Sink(Sha256);
    impl std::io::Write for Sink {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut sink = Sink(Sha256::new());
    sink.0.update(domain);
    serde_json::to_writer(&mut sink, value)
        .map_err(|_| invalid("named owner serialization failed"))?;
    Ok(format!("{:x}", sink.0.finalize()))
}

fn owner_key(owner: &str) -> Result<WarehouseForeignId, LabError> {
    if !is_digest(owner) {
        return Err(invalid("named owner is not a lowercase digest"));
    }
    WarehouseForeignId::parse(owner.to_owned()).map_err(|e| invalid(e.to_string()))
}
pub(super) fn named_slot(
    domain: &[u8],
    plan: &str,
    role: &str,
    ordinal: usize,
) -> Result<WarehouseForeignId, LabError> {
    owner_key(&named_hash(domain, &("slot", plan, role, ordinal))?)
}
fn checkpoint_key(plan: &str) -> Result<WarehouseForeignId, LabError> {
    owner_key(&named_hash(b"alfars.named-mine-checkpoint.v1\0", plan)?)
}
fn result_key(plan: &str, ordinal: usize) -> Result<WarehouseForeignId, LabError> {
    named_slot(
        b"alfars.named-mine-result.v1\0",
        plan,
        "source-result",
        ordinal,
    )
}
fn roster_key(plan: &str) -> Result<WarehouseForeignId, LabError> {
    named_slot(b"alfars.named-mine-roster.v1\0", plan, "complete-roster", 0)
}
fn workflow_lease_key(plan: &str) -> Result<WarehouseForeignId, LabError> {
    named_slot(
        b"alfars.named-mine-checkpoint.v1\0",
        plan,
        "action-lease",
        0,
    )
}

/// The existing Journal remains the only physical reader/writer. Codec and
/// retained-artifact admission run before the original lease/CAS publication.
pub(super) struct NamedJournal {
    journal: Journal,
    limits: NamedMineLimitsV1,
}
impl NamedJournal {
    pub(super) fn read<T: DeserializeOwned + Serialize>(
        &self,
        kind: NamedCodecKind,
        key: &WarehouseForeignId,
        retained: u64,
    ) -> Result<Option<T>, LabError> {
        codec::admit_read(kind, &self.journal, key, &self.limits, retained)?;
        self.journal
            .read_bytes(key)?
            .map(|bytes| codec::decode(kind, &bytes, &self.limits, retained))
            .transpose()
    }
    pub(super) fn put<T: Serialize + ?Sized>(
        &self,
        kind: NamedCodecKind,
        key: &WarehouseForeignId,
        value: &T,
        retained: u64,
    ) -> Result<(), LabError> {
        let bytes = codec::encode(kind, value, &self.limits, retained)?;
        codec::admit_artifact_write(kind, &self.journal, key, None, &bytes, &self.limits)?;
        if self.journal.write_bytes(key, None, &bytes)?
            || self.journal.read_bytes(key)?.as_deref() == Some(bytes.as_slice())
        {
            Ok(())
        } else {
            Err(invalid(
                "named immutable slot already contains another owner",
            ))
        }
    }
    pub(super) fn checkpoint(
        &self,
        plan: &NamedMinePlanV1,
        next: &NamedMineCheckpointV1,
        retained: u64,
    ) -> Result<(), LabError> {
        next.validate(plan)?;
        let key = checkpoint_key(&plan.deterministic_fingerprint)?;
        codec::admit_read(
            NamedCodecKind::Checkpoint,
            &self.journal,
            &key,
            &self.limits,
            retained,
        )?;
        let previous = self.journal.read_bytes(&key)?;
        if let Some(bytes) = &previous {
            let prior: NamedMineCheckpointV1 =
                codec::decode(NamedCodecKind::Checkpoint, bytes, &self.limits, retained)?;
            prior.validate(plan)?;
            if prior == *next {
                return Ok(());
            }
        }
        let encoded = codec::encode(
            NamedCodecKind::Checkpoint,
            next,
            &self.limits,
            retained
                .checked_add(previous.as_ref().map_or(0, |b| b.capacity() as u64))
                .ok_or_else(|| resource("checkpoint overlap overflow"))?,
        )?;
        codec::admit_artifact_write(
            NamedCodecKind::Checkpoint,
            &self.journal,
            &key,
            previous.as_deref(),
            &encoded,
            &self.limits,
        )?;
        if !self
            .journal
            .write_bytes(&key, previous.as_deref(), &encoded)?
        {
            return Err(invalid("named checkpoint CAS conflict"));
        }
        Ok(())
    }
}

impl ProviderCheckpointStore for NamedJournal {
    fn load(&self, name: &str) -> Result<Option<Vec<u8>>, String> {
        let k = key("provider", name).map_err(|e| e.to_string())?;
        codec::admit_provider_read(&self.journal, &k, &self.limits).map_err(|e| e.to_string())?;
        ProviderCheckpointStore::load(&self.journal, name)
    }
    fn insert_if_absent(&self, name: &str, bytes: &[u8]) -> Result<bool, String> {
        let k = key("provider", name).map_err(|e| e.to_string())?;
        codec::admit_provider_write(&self.journal, &k, None, bytes, &self.limits)
            .map_err(|e| e.to_string())?;
        ProviderCheckpointStore::insert_if_absent(&self.journal, name, bytes)
    }
    fn compare_exchange(&self, name: &str, expected: &[u8], next: &[u8]) -> Result<bool, String> {
        let k = key("provider", name).map_err(|e| e.to_string())?;
        codec::admit_provider_write(&self.journal, &k, Some(expected), next, &self.limits)
            .map_err(|e| e.to_string())?;
        ProviderCheckpointStore::compare_exchange(&self.journal, name, expected, next)
    }
}

fn result_provider_complete(
    store: &NamedJournal,
    plan: &NamedMinePlanV1,
    source: &NamedMineSourceV1,
    result: &NamedMineResultV1,
) -> Result<(), LabError> {
    result.validate(plan, source)?;
    let Some(profile) = &source.provider else {
        return Ok(());
    };
    let prepared = alfars_mine::provider::prepare_provider_request(&source.request, profile)
        .map_err(provider_error)?;
    let owner = source.fingerprint(plan)?;
    let k = prepared.checkpoint_key(&owner).map_err(provider_error)?;
    let bytes = ProviderCheckpointStore::load(store, &k)
        .map_err(invalid)?
        .ok_or_else(|| invalid("completed named source has no durable provider attempt"))?;
    let checkpoint = alfars_mine::provider::ProviderRequestCheckpointV2::decode_canonical(&bytes)
        .map_err(provider_error)?;
    if checkpoint.owner != owner || checkpoint.plan != prepared.plan {
        return Err(invalid("named provider checkpoint crossed owners"));
    }
    match checkpoint.state {
        alfars_mine::provider::ProviderRequestStateV2::Completed { source_batch }
            if result.provider_source.as_ref() == Some(source_batch.as_ref()) =>
        {
            Ok(())
        }
        _ => Err(invalid(
            "named result differs from its durable completed provider response",
        )),
    }
}

fn phase_incomplete(phase: &NamedMinePhaseV1) -> bool {
    phase
        .coverage
        .days
        .iter()
        .any(|day| !day.raw_available || !day.observations_available || !day.execution_available)
}

impl AlfarsLab {
    pub fn named_mine_plan(
        &mut self,
        declaration: NamedMineDeclaration,
    ) -> Result<NamedMineCheckpointV1, LabError> {
        self.ensure_open()?;
        codec::require_ready()?;
        declaration.limits.validate()?;
        declaration.profile.validate()?;
        if self.factor_research_profile.as_ref() != Some(&declaration.profile)
            || declaration.sources.is_empty()
        {
            return Err(invalid(
                "named declaration requires its configured research profile and sources",
            ));
        }
        let cutoff = self
            .cutoff
            .ok_or_else(|| invalid("named planning requires an explicit cutoff"))?;
        let journal = NamedJournal {
            journal: self.mine_journal(declaration.limits.max_checkpoint_bytes)?,
            limits: declaration.limits.clone(),
        };
        let mut sources = Vec::new();
        let mut phase_owners = BTreeSet::new();
        let mut incomplete = false;
        for (ordinal, declaration_source) in declaration.sources.into_iter().enumerate() {
            let fold = declaration
                .profile
                .folds
                .get(declaration_source.fold_ordinal)
                .ok_or_else(|| invalid("named source fold is absent"))?;
            if declaration_source.request.train.start != fold.train.start.date()
                || declaration_source.request.train.end != fold.train.end.date()
                || declaration_source.request.validation.start != fold.validation.start.date()
                || declaration_source.request.validation.end != fold.validation.end.date()
                || declaration_source.request.test.is_some()
                || !matches!(declaration_source.request.source, MineRunSourceDecl::Gp)
            {
                return Err(invalid(
                    "named source must declare exact discovery-only profile windows",
                ));
            }
            if let Some(provider) = &declaration_source.provider {
                provider.validate().map_err(provider_error)?;
            }
            let (request, train_coverage, validation_coverage) = inputs::inspect_named_phases(
                self,
                &declaration.profile,
                &declaration_source.request,
                &declaration.required_fields,
                &declaration.limits,
            )?;
            let mut captured = Vec::new();
            for (phase, coverage) in [
                (MinePhase::Train, &train_coverage),
                (MinePhase::Validation, &validation_coverage),
            ] {
                let owner = inputs::capture_named_phase(
                    self,
                    &request,
                    phase,
                    coverage,
                    &declaration.limits,
                )?;
                codec::admit_phase_validation(&owner, &declaration.limits)?;
                owner.validate(&request, phase)?;
                if owner.input.cutoff_micros != cutoff.micros()
                    || owner.input.generation != self.generation as u64
                {
                    return Err(invalid("captured named phase cutoff/generation mismatch"));
                }
                incomplete |= phase_incomplete(&owner);
                let fingerprint = owner.deterministic_fingerprint.clone();
                journal.put(
                    NamedCodecKind::Phase,
                    &owner_key(&fingerprint)?,
                    &owner,
                    codec::retained(NamedCodecKind::Phase, &owner)?,
                )?;
                captured.push(fingerprint.clone());
                phase_owners.insert(fingerprint);
                // The phase and its Data owner are dropped before the next capture.
            }
            sources.push(NamedMineSourceV1 {
                ordinal,
                fold_ordinal: declaration_source.fold_ordinal,
                request,
                provider: declaration_source.provider,
                seed: declaration_source.seed,
                train_owner: captured.remove(0),
                validation_owner: captured.remove(0),
            });
        }
        let plan = NamedMinePlanV1 {
            format_version: 1,
            profile: declaration.profile,
            economic_windows: declaration.economic_windows,
            sources,
            phase_owners: phase_owners.into_iter().collect(),
            required_fields: declaration.required_fields,
            cutoff_micros: cutoff.micros(),
            source_build: alfars_core::provenance::source_build_id().into(),
            namespace: journal.journal.store.config().research_namespace.clone(),
            warehouse_root: journal
                .journal
                .store
                .config()
                .root
                .to_string_lossy()
                .into_owned(),
            limits: declaration.limits,
            deterministic_fingerprint: String::new(),
        }
        .seal()?;
        plan.validate()?;
        let retained = codec::retained(NamedCodecKind::Plan, &plan)?;
        let _lease = journal
            .journal
            .store
            .checkpoint_lease(&workflow_lease_key(&plan.deterministic_fingerprint)?)
            .map_err(Self::research_persistence_error)?;
        journal.put(
            NamedCodecKind::Plan,
            &owner_key(&plan.deterministic_fingerprint)?,
            &plan,
            retained,
        )?;
        if let Some(existing) = journal.read::<NamedMineCheckpointV1>(
            NamedCodecKind::Checkpoint,
            &checkpoint_key(&plan.deterministic_fingerprint)?,
            retained,
        )? {
            existing.validate(&plan)?;
            return Ok(existing);
        }
        let mut checkpoint = NamedMineCheckpointV1::planned(&plan);
        checkpoint.incomplete = incomplete;
        journal.checkpoint(&plan, &checkpoint, retained)?;
        Ok(checkpoint)
    }

    pub(super) fn named_mine_load(
        &self,
        id: &str,
    ) -> Result<(NamedJournal, NamedMinePlanV1, NamedMineCheckpointV1), LabError> {
        self.ensure_open()?;
        codec::require_ready()?;
        let store = self
            .factor_warehouse
            .as_ref()
            .ok_or_else(|| invalid("named workflow requires configured warehouse"))?;
        let profile = self
            .factor_research_profile
            .as_ref()
            .ok_or_else(|| invalid("named workflow requires configured research profile"))?;
        let metadata =
            (store.config().max_batch_metadata_bytes as u64).min(profile.max_task_allocation_bytes);
        let bootstrap = NamedMineLimitsV1 {
            max_task_allocation_bytes: profile.max_task_allocation_bytes,
            max_cache_bytes: 0,
            max_directed_candidates: usize::MAX,
            max_checkpoint_bytes: metadata,
            max_total_artifact_bytes: store.config().max_artifact_bytes.max(metadata),
            max_stage_seconds: 1,
        };
        let mut journal = NamedJournal {
            journal: self.mine_journal(metadata)?,
            limits: bootstrap,
        };
        let plan: NamedMinePlanV1 = journal
            .read(NamedCodecKind::Plan, &owner_key(id)?, 0)?
            .ok_or_else(|| invalid("unknown named plan"))?;
        plan.validate()?;
        if plan.deterministic_fingerprint != id
            || plan.profile != *profile
            || plan.namespace != store.config().research_namespace
            || plan.warehouse_root != store.config().root.to_string_lossy()
            || plan.source_build != alfars_core::provenance::source_build_id()
            || self
                .cutoff
                .is_some_and(|cutoff| cutoff.micros() != plan.cutoff_micros)
        {
            return Err(invalid(
                "named plan source/configuration/warehouse/cutoff changed",
            ));
        }
        journal.journal.cap = plan.limits.max_checkpoint_bytes;
        journal.limits = plan.limits.clone();
        let checkpoint = journal
            .read::<NamedMineCheckpointV1>(
                NamedCodecKind::Checkpoint,
                &checkpoint_key(id)?,
                codec::retained(NamedCodecKind::Plan, &plan)?,
            )?
            .unwrap_or_else(|| NamedMineCheckpointV1::planned(&plan));
        checkpoint.validate(&plan)?;
        Ok((journal, plan, checkpoint))
    }

    fn named_mine_replay_phase(
        &self,
        journal: &NamedJournal,
        plan: &NamedMinePlanV1,
        source: &NamedMineSourceV1,
        phase: MinePhase,
        retained: u64,
    ) -> Result<NamedPhaseReplayWitness, LabError> {
        let expected = match phase {
            MinePhase::Train => &source.train_owner,
            MinePhase::Validation => &source.validation_owner,
        };
        let owner: NamedMinePhaseV1 = journal
            .read(NamedCodecKind::Phase, &owner_key(expected)?, retained)?
            .ok_or_else(|| invalid("completed named source phase artifact is missing"))?;
        codec::admit_phase_replay(plan, &owner, retained)?;
        owner.validate(&source.request, phase)?;
        if owner.deterministic_fingerprint != *expected
            || owner.input.cutoff_micros != plan.cutoff_micros
            || owner
                .coverage
                .fields
                .iter()
                .map(|(name, field)| (name, &field.unit))
                .ne(plan.required_fields.iter())
            || (self.cutoff.is_some() && owner.input.generation != self.generation as u64)
        {
            return Err(invalid("completed named source phase binding differs"));
        }
        // The phase replay gate includes this metadata copy while the dense
        // owner is still live. The dense owner drops before the next read.
        Ok(NamedPhaseReplayWitness {
            coverage: owner.coverage.clone(),
            axis: owner
                .input
                .candidate_panel
                .instruments
                .iter()
                .copied()
                .map(alfars_core::ids::InstrumentId::as_u64)
                .collect(),
            generation: owner.input.generation,
            cutoff_micros: owner.input.cutoff_micros,
            incomplete: phase_incomplete(&owner),
        })
    }

    fn named_mine_validate_completed_source(
        &self,
        journal: &NamedJournal,
        plan: &NamedMinePlanV1,
        source: &NamedMineSourceV1,
        result: &NamedMineResultV1,
        retained: u64,
    ) -> Result<NamedSourceReplay, LabError> {
        result.validate(plan, source)?;
        let train =
            self.named_mine_replay_phase(journal, plan, source, MinePhase::Train, retained)?;
        let live = retained
            .checked_add(codec::retained(NamedCodecKind::ReplayWitness, &train)?)
            .ok_or_else(|| resource("readonly phase witness overlap overflow"))?;
        let validation =
            self.named_mine_replay_phase(journal, plan, source, MinePhase::Validation, live)?;
        if train.generation != validation.generation
            || train.cutoff_micros != validation.cutoff_micros
            || train.coverage.source != validation.coverage.source
            || train.coverage.dataset != validation.coverage.dataset
            || train.coverage.universe != validation.coverage.universe
            || train.coverage.calendar_fingerprint != validation.coverage.calendar_fingerprint
            || train.coverage.listing_source != validation.coverage.listing_source
            || train.coverage.observation_versions != validation.coverage.observation_versions
        {
            return Err(invalid(
                "completed named source phases differ in source identity",
            ));
        }
        let union = train
            .axis
            .iter()
            .chain(&validation.axis)
            .copied()
            .collect::<BTreeSet<_>>();
        if union
            .iter()
            .copied()
            .ne(source.request.universe.iter().copied())
        {
            return Err(invalid(
                "completed named source request omits or adds phase instruments",
            ));
        }
        let universes = self.load_universes()?;
        if universes.get(&plan.profile.universe) != Some(&train.coverage.universe) {
            return Err(invalid(
                "completed named source universe definition changed",
            ));
        }
        let summary = NamedSourceReplay {
            generation: train.generation,
            incomplete: train.incomplete || validation.incomplete,
        };
        drop(train);
        drop(validation);
        // Only an existing Completed checkpoint is accepted. This helper never
        // calls provider completion, an evaluator, or a market-data inspector.
        result_provider_complete(journal, plan, source, result)?;
        Ok(summary)
    }

    fn named_mine_reconcile_completed(
        &self,
        journal: &NamedJournal,
        plan: &NamedMinePlanV1,
        state: &mut NamedMineCheckpointV1,
    ) -> Result<Option<u64>, LabError> {
        let retained = codec::retained(NamedCodecKind::Plan, plan)?;
        let mut actual = Vec::new();
        let mut gap = false;
        let mut generation = None;
        for source in &plan.sources {
            let Some(result) = journal.read::<NamedMineResultV1>(
                NamedCodecKind::Result,
                &result_key(&plan.deterministic_fingerprint, source.ordinal)?,
                retained,
            )?
            else {
                gap = true;
                continue;
            };
            if gap {
                return Err(invalid(
                    "named source result exists after a missing predecessor",
                ));
            }
            let live = retained
                .checked_add(codec::retained(NamedCodecKind::Result, &result)?)
                .ok_or_else(|| resource("completed source replay overlap overflow"))?;
            let replay =
                self.named_mine_validate_completed_source(journal, plan, source, &result, live)?;
            if generation.is_some_and(|value| value != replay.generation) {
                return Err(invalid(
                    "completed named sources have different generations",
                ));
            }
            generation = Some(replay.generation);
            state.incomplete |= replay.incomplete;
            actual.push(result.deterministic_fingerprint);
        }
        if !actual.starts_with(&state.result_owners) {
            return Err(invalid(
                "acknowledged named source result is missing or substituted",
            ));
        }
        state.result_owners = actual;
        Ok(generation)
    }

    fn named_mine_phase_pair(
        &mut self,
        journal: &NamedJournal,
        plan: &NamedMinePlanV1,
        source: &NamedMineSourceV1,
    ) -> Result<(NamedMinePhaseV1, NamedMinePhaseV1), LabError> {
        let retained = codec::retained(NamedCodecKind::Plan, plan)?;
        let train: NamedMinePhaseV1 = journal
            .read(
                NamedCodecKind::Phase,
                &owner_key(&source.train_owner)?,
                retained,
            )?
            .ok_or_else(|| invalid("named train owner missing"))?;
        let validation: NamedMinePhaseV1 = journal
            .read(
                NamedCodecKind::Phase,
                &owner_key(&source.validation_owner)?,
                retained
                    .checked_add(codec::retained(NamedCodecKind::Phase, &train)?)
                    .ok_or_else(|| resource("named live phase overflow"))?,
            )?
            .ok_or_else(|| invalid("named validation owner missing"))?;
        codec::admit_discovery(plan, &train, &validation)?;
        train.validate(&source.request, MinePhase::Train)?;
        validation.validate(&source.request, MinePhase::Validation)?;
        if train.deterministic_fingerprint != source.train_owner
            || validation.deterministic_fingerprint != source.validation_owner
            || train.input.cutoff_micros != plan.cutoff_micros
            || validation.input.cutoff_micros != plan.cutoff_micros
            || train.input.generation != validation.input.generation
        {
            return Err(invalid("named phase pair crossed owners"));
        }
        let union = train
            .input
            .candidate_panel
            .instruments
            .iter()
            .chain(&validation.input.candidate_panel.instruments)
            .copied()
            .map(alfars_core::ids::InstrumentId::as_u64)
            .collect::<BTreeSet<_>>();
        if union
            .iter()
            .copied()
            .ne(source.request.universe.iter().copied())
        {
            return Err(invalid(
                "named request axis is not the full training/validation union",
            ));
        }
        let generation = u32::try_from(train.input.generation)
            .map_err(|_| invalid("named generation exceeds supported range"))?;
        if self.cutoff.is_none() {
            self.cutoff = Some(Timestamp::from_micros(plan.cutoff_micros));
            self.generation = generation;
            self.persist_epoch()?;
        } else if self.generation != generation {
            return Err(invalid("named phase generation differs from Lab"));
        }
        let universes = self.load_universes()?;
        if universes.get(&plan.profile.universe) != Some(&train.coverage.universe)
            || validation.coverage.universe != train.coverage.universe
        {
            return Err(invalid(
                "named universe definition differs from frozen phases",
            ));
        }
        Ok((train, validation))
    }

    pub fn named_mine_discover(
        &mut self,
        id: &str,
        env_file: Option<&Path>,
        allow_live_provider: bool,
    ) -> Result<NamedMineCheckpointV1, LabError> {
        let (journal, plan, mut state) = self.named_mine_load(id)?;
        let _lease = journal
            .journal
            .store
            .checkpoint_lease(&workflow_lease_key(id)?)
            .map_err(Self::research_persistence_error)?;
        // Reconcile before any progress write. A lost acknowledgment may add
        // already-durable results; an acknowledged missing result must refuse.
        if let Some(generation) =
            self.named_mine_reconcile_completed(&journal, &plan, &mut state)?
            && self.cutoff.is_none()
        {
            self.cutoff = Some(Timestamp::from_micros(plan.cutoff_micros));
            self.generation = u32::try_from(generation)
                .map_err(|_| invalid("named generation exceeds supported range"))?;
            self.persist_epoch()?;
        }
        if journal
            .read::<NamedMineRosterV1>(
                NamedCodecKind::Roster,
                &roster_key(id)?,
                codec::retained(NamedCodecKind::Plan, &plan)?,
            )?
            .is_some()
        {
            return self.named_mine_status(id);
        }
        if state.result_owners.len() == plan.sources.len() {
            state.stage = NamedMineStage::Discovered;
            journal.checkpoint(&plan, &state, codec::retained(NamedCodecKind::Plan, &plan)?)?;
            return Ok(state);
        }
        let result = self.named_mine_discover_inner(
            &journal,
            &plan,
            &mut state,
            env_file,
            allow_live_provider,
        );
        if let Err(error) = result {
            state.stage = if matches!(error, LabError::AmbiguousExternalRequest { .. }) {
                NamedMineStage::ReconciliationRequired
            } else {
                NamedMineStage::Failed
            };
            state.incomplete = true;
            // Persist an enumerated nonsecret category, never arbitrary transport
            // messages or response bodies. The original typed error is returned.
            state.failure = Some(
                match &error {
                    LabError::AmbiguousExternalRequest { .. } => "provider reconciliation required",
                    LabError::ResourceLimit { .. } => "resource admission failed",
                    _ => "named discovery validation failed",
                }
                .into(),
            );
            journal.checkpoint(&plan, &state, codec::retained(NamedCodecKind::Plan, &plan)?)?;
            return Err(error);
        }
        journal.checkpoint(&plan, &state, codec::retained(NamedCodecKind::Plan, &plan)?)?;
        Ok(state)
    }

    fn named_mine_discover_inner(
        &mut self,
        journal: &NamedJournal,
        plan: &NamedMinePlanV1,
        state: &mut NamedMineCheckpointV1,
        env_file: Option<&Path>,
        allow_live_provider: bool,
    ) -> Result<(), LabError> {
        state.stage = NamedMineStage::Discovering;
        state.failure = None;
        let retained = codec::retained(NamedCodecKind::Plan, plan)?;
        journal.checkpoint(plan, state, retained)?;
        let completed = state.result_owners.len();
        for source in plan.sources.iter().skip(completed) {
            let k = result_key(&plan.deterministic_fingerprint, source.ordinal)?;
            let result = if let Some(result) =
                journal.read::<NamedMineResultV1>(NamedCodecKind::Result, &k, retained)?
            {
                // Completed means no scoring and no provider completion call.
                let replay = self.named_mine_validate_completed_source(
                    journal,
                    plan,
                    source,
                    &result,
                    retained
                        .checked_add(codec::retained(NamedCodecKind::Result, &result)?)
                        .ok_or_else(|| resource("result replay overlap overflow"))?,
                )?;
                state.incomplete |= replay.incomplete;
                result
            } else {
                let (train_phase, validation_phase) =
                    self.named_mine_phase_pair(journal, plan, source)?;
                state.incomplete |=
                    phase_incomplete(&train_phase) || phase_incomplete(&validation_phase);
                let env = &self
                    .data_env
                    .as_ref()
                    .ok_or_else(|| invalid("named discovery requires Data"))?
                    .env;
                env.verify_daily_factor_coverage(
                    &train_phase.coverage,
                    &plan.required_fields,
                    source.request.train,
                    plan.limits.max_task_allocation_bytes,
                )
                .map_err(|e| crate::scheduler::data_resource_error("named training coverage", e))?;
                env.verify_daily_factor_coverage(
                    &validation_phase.coverage,
                    &plan.required_fields,
                    source.request.validation,
                    plan.limits.max_task_allocation_bytes,
                )
                .map_err(|e| {
                    crate::scheduler::data_resource_error("named validation coverage", e)
                })?;
                let train = inputs::named_mine_phase_evaluator(
                    &train_phase,
                    &env.registry,
                    plan.limits.max_cache_bytes,
                )?;
                let validation = inputs::named_mine_phase_evaluator(
                    &validation_phase,
                    &env.registry,
                    plan.limits.max_cache_bytes,
                )?;
                let owner = source.fingerprint(plan)?;
                let (
                    candidates,
                    recommendations,
                    train_evaluations,
                    validation_evaluations,
                    provider_source,
                ) = if let Some(profile) = &source.provider {
                    let prepared =
                        alfars_mine::provider::prepare_provider_request(&source.request, profile)
                            .map_err(provider_error)?;
                    if prepared.checkpoint_byte_cap() > plan.limits.max_checkpoint_bytes {
                        return Err(resource("named provider checkpoint exceeds frozen cap"));
                    }
                    let key = prepared.checkpoint_key(&owner).map_err(provider_error)?;
                    if ProviderCheckpointStore::load(journal, &key)
                        .map_err(invalid)?
                        .is_none()
                        && !allow_live_provider
                    {
                        return Err(invalid(
                            "a new paid attempt requires explicit live-provider opt-in",
                        ));
                    }
                    let batch = alfars_mine::provider::complete_provider_request(
                        journal,
                        &owner,
                        &source.request,
                        &prepared,
                        env_file,
                    )
                    .map_err(provider_error)?;
                    let result = alfars_mine::run_external_search(
                        &source.request,
                        alfars_mine::provider::accepted_provider_candidates(&batch),
                        &train,
                        &validation,
                    )
                    .map_err(|e| invalid(format!("named external scoring: {e:?}")))?;
                    (
                        result.candidates,
                        result.recommendations,
                        result.train_evaluations,
                        result.validation_evaluations,
                        Some(batch),
                    )
                } else {
                    let result = alfars_mine::run_gp_search(
                        &owner,
                        &source.request,
                        source.seed,
                        Box::new(train),
                        &validation,
                    )
                    .map_err(|e| invalid(format!("named GP scoring: {e:?}")))?;
                    (
                        result.candidates,
                        result.recommendations,
                        result.train_evaluations,
                        result.validation_evaluations,
                        None,
                    )
                };
                let result = NamedMineResultV1 {
                    format_version: 1,
                    plan_owner: plan.deterministic_fingerprint.clone(),
                    source_ordinal: source.ordinal,
                    source_fingerprint: owner,
                    train_owner: source.train_owner.clone(),
                    validation_owner: source.validation_owner.clone(),
                    candidates,
                    recommendations,
                    train_evaluations,
                    validation_evaluations,
                    provider_source,
                    deterministic_fingerprint: String::new(),
                }
                .seal()?;
                result_provider_complete(journal, plan, source, &result)?;
                journal.put(
                    NamedCodecKind::Result,
                    &k,
                    &result,
                    retained
                        .checked_add(codec::retained(NamedCodecKind::Result, &result)?)
                        .ok_or_else(|| resource("result live overlap overflow"))?,
                )?;
                result
            };
            state.result_owners.push(result.deterministic_fingerprint);
            journal.checkpoint(plan, state, retained)?;
        }
        state.stage = NamedMineStage::Discovered;
        Ok(())
    }

    pub fn named_mine_status(&self, id: &str) -> Result<NamedMineCheckpointV1, LabError> {
        let (journal, plan, mut state) = self.named_mine_load(id)?;
        let retained = codec::retained(NamedCodecKind::Plan, &plan)?;
        self.named_mine_reconcile_completed(&journal, &plan, &mut state)?;
        if let Some(roster) =
            journal.read::<NamedMineRosterV1>(NamedCodecKind::Roster, &roster_key(id)?, retained)?
        {
            self.named_mine_validate_roster(&journal, &plan, &roster)?;
            if state
                .roster_owner
                .as_ref()
                .is_some_and(|owner| owner != &roster.deterministic_fingerprint)
            {
                return Err(invalid("checkpoint roster owner differs"));
            }
            state.roster_owner = Some(roster.deterministic_fingerprint);
            if state.evaluation_binding_owner.is_none() {
                state.stage = NamedMineStage::Frozen;
            }
        } else if state.roster_owner.is_some() {
            return Err(invalid("checkpoint roster artifact is absent"));
        } else if state.result_owners.len() == plan.sources.len() {
            state.stage = NamedMineStage::Discovered;
        }
        state.validate(&plan)?;
        Ok(state)
    }

    pub fn named_mine_resume(
        &mut self,
        id: &str,
        env_file: Option<&Path>,
        allow_live_provider: bool,
    ) -> Result<NamedMineCheckpointV1, LabError> {
        let state = self.named_mine_status(id)?;
        if state.roster_owner.is_some() || state.stage == NamedMineStage::Discovered {
            return Ok(state);
        }
        self.named_mine_discover(id, env_file, allow_live_provider)
    }

    fn named_mine_build_roster(
        &self,
        journal: &NamedJournal,
        plan: &NamedMinePlanV1,
    ) -> Result<NamedMineRosterV1, LabError> {
        let mut definitions = BTreeMap::new();
        let mut contributions = Vec::new();
        let mut result_owners = Vec::new();
        let retained = codec::retained(NamedCodecKind::Plan, plan)?;
        for source in &plan.sources {
            let result: NamedMineResultV1 = journal
                .read(
                    NamedCodecKind::Result,
                    &result_key(&plan.deterministic_fingerprint, source.ordinal)?,
                    retained,
                )?
                .ok_or_else(|| invalid("explicit named freeze requires every source result"))?;
            self.named_mine_validate_completed_source(
                journal,
                plan,
                source,
                &result,
                retained
                    .checked_add(codec::retained(NamedCodecKind::Result, &result)?)
                    .ok_or_else(|| resource("roster source replay overlap overflow"))?,
            )?;
            for (canonical, score) in &result.recommendations {
                let expression = result
                    .candidates
                    .iter()
                    .filter(|c| {
                        &c.canonical_expression == canonical
                            && c.validation
                                .signed_score()
                                .is_some_and(|v| v.to_bits() == score.to_bits())
                    })
                    .map(|c| c.expression.as_str())
                    .min()
                    .ok_or_else(|| invalid("recommendation original expression missing"))?;
                crate::local_mine::insert_directed_definition(
                    &mut definitions,
                    expression,
                    &result.deterministic_fingerprint,
                    &plan.profile.market,
                )?;
                contributions.push(NamedMineContributionV1 {
                    result_owner: result.deterministic_fingerprint.clone(),
                    canonical_key: canonical.clone(),
                    original_expression: expression.into(),
                    signed_validation_score: *score,
                });
            }
            result_owners.push(result.deterministic_fingerprint);
        }
        let directed = crate::local_mine::expand_directed_definitions(
            definitions,
            plan.limits.max_directed_candidates,
        )?;
        let mut candidates = Vec::new();
        for row in directed {
            candidates.push(crate::FactorCandidateSpec {
                name: format!("named-mine-{}-{:?}", row.definition_id, row.direction),
                tags: vec!["named-mine-research".into()],
                expression: row.expression,
                evidence: alfars_expr::legacy::registry::GateEvidence {
                    definition_doc: "CR-193 named-universe exploratory research".into(),
                    inspection_report: format!("named-mine-source:{}", row.source_owner_id),
                    code_id: plan.source_build.clone(),
                    dependency_data: vec![self.named_mine_dataset()?],
                    version: "named-mine-v1".into(),
                    author: plan.profile.actor.clone(),
                },
                market: plan.profile.market.clone(),
                universe: plan.profile.universe.clone(),
                direction: row.direction,
                supersedes: None,
                revision_reason: None,
            });
        }
        NamedMineRosterV1 {
            format_version: 1,
            plan_owner: plan.deterministic_fingerprint.clone(),
            result_owners,
            contributions,
            candidates,
            deterministic_fingerprint: String::new(),
        }
        .seal()
    }
    fn named_mine_dataset(&self) -> Result<alfars_core::ids::DatasetHandle, LabError> {
        let env = &self
            .data_env
            .as_ref()
            .ok_or_else(|| invalid("named Data binding missing"))?
            .env;
        let handle = env
            .market_input("CN", Frequency::D1)
            .map_err(|e| invalid(format!("named market binding: {e:?}")))?
            .dataset();
        env.registry
            .resolve(handle)
            .map_err(|e| invalid(format!("named dataset binding: {e:?}")))
    }
    pub(super) fn named_mine_validate_roster(
        &self,
        journal: &NamedJournal,
        plan: &NamedMinePlanV1,
        roster: &NamedMineRosterV1,
    ) -> Result<(), LabError> {
        roster.verify_fingerprint()?;
        if *roster != self.named_mine_build_roster(journal, plan)? {
            return Err(invalid(
                "named roster is not the complete deterministic recommendation union",
            ));
        }
        Ok(())
    }
    pub fn named_mine_freeze(&mut self, id: &str) -> Result<NamedMineCheckpointV1, LabError> {
        let (journal, plan, _) = self.named_mine_load(id)?;
        let _lease = journal
            .journal
            .store
            .checkpoint_lease(&workflow_lease_key(id)?)
            .map_err(Self::research_persistence_error)?;
        let mut state = self.named_mine_status(id)?;
        if state.roster_owner.is_some() {
            return Ok(state);
        }
        if state.stage != NamedMineStage::Discovered {
            return Err(invalid("named freeze requires complete discovery"));
        }
        let roster = self.named_mine_build_roster(&journal, &plan)?;
        let retained = codec::retained(NamedCodecKind::Plan, &plan)?
            .checked_add(codec::retained(NamedCodecKind::Roster, &roster)?)
            .ok_or_else(|| resource("roster live overlap overflow"))?;
        journal.put(NamedCodecKind::Roster, &roster_key(id)?, &roster, retained)?;
        state.roster_owner = Some(roster.deterministic_fingerprint);
        state.stage = NamedMineStage::Frozen;
        if roster.candidates.is_empty() {
            state.incomplete = true;
            state.failure = Some("complete discovery produced no evaluable recommendations".into());
        }
        journal.checkpoint(&plan, &state, retained)?;
        Ok(state)
    }
}

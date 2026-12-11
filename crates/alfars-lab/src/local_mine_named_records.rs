//! CR-193 private owners. Existing embedded records keep their original bytes.
use super::*;
use crate::records::{
    ChronologicalEvaluationPlan, ChronologicalEvaluationRecord, FactorBacktestSpec,
};
use alfars_contracts::domain_ids::expr::FactorDirection;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{DateRange, TradingDate};
use alfars_data::legacy::research::{CalendarAnnualization, StablePanelVersion};
use alfars_diag::legacy::factor_evidence::StrictFactorTestReport;
use alfars_executor::legacy::serial_matrix::{
    AdditiveBacktestReport, FixedBooksizeAdditive, MeasurementMask,
};
use alfars_mine::MineCandidateScore;
use alfars_mine::provider::ProviderSourceBatchV2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMinePlanV1 {
    pub format_version: u16,
    pub profile: FactorResearchProfile,
    pub economic_windows: NamedMineEconomicWindowsV1,
    pub sources: Vec<NamedMineSourceV1>,
    pub phase_owners: Vec<String>,
    pub required_fields: BTreeMap<String, String>,
    pub cutoff_micros: u64,
    pub source_build: String,
    pub namespace: String,
    pub warehouse_root: String,
    pub limits: NamedMineLimitsV1,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineSourceV1 {
    pub ordinal: usize,
    pub fold_ordinal: usize,
    pub request: MineRunRequest,
    pub provider: Option<MineProviderProfileV2>,
    pub seed: u64,
    pub train_owner: String,
    pub validation_owner: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineLimitsV1 {
    pub max_task_allocation_bytes: u64,
    pub max_cache_bytes: u64,
    pub max_directed_candidates: usize,
    pub max_checkpoint_bytes: u64,
    pub max_total_artifact_bytes: u64,
    pub max_stage_seconds: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMinePhaseV1 {
    pub format_version: u16,
    pub calculation_window: DateRange,
    pub projection_window: DateRange,
    pub score_window: DateRange,
    pub first_row_policy: NamedMineFirstRowPolicy,
    pub coverage: DailyFactorCoverage,
    pub input: MinePhaseInputRecord,
    pub participation: Vec<BTreeSet<InstrumentId>>,
    pub mask_fingerprint: String,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineResultV1 {
    pub format_version: u16,
    pub plan_owner: String,
    pub source_ordinal: usize,
    pub source_fingerprint: String,
    pub train_owner: String,
    pub validation_owner: String,
    pub candidates: Vec<MineCandidateScore>,
    pub recommendations: Vec<(String, f64)>,
    pub train_evaluations: u64,
    pub validation_evaluations: u64,
    pub provider_source: Option<ProviderSourceBatchV2>,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineContributionV1 {
    pub result_owner: String,
    pub canonical_key: String,
    pub original_expression: String,
    pub signed_validation_score: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineRosterV1 {
    pub format_version: u16,
    pub plan_owner: String,
    pub result_owners: Vec<String>,
    pub contributions: Vec<NamedMineContributionV1>,
    pub candidates: Vec<crate::FactorCandidateSpec>,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineEconomicRecordV1 {
    pub format_version: u16,
    pub plan_owner: String,
    pub roster_owner: String,
    pub evaluation_binding_owner: String,
    pub candidate_ordinal: usize,
    pub produced_owner_fingerprints: BTreeMap<String, String>,
    pub projection: Option<NamedMineEconomicProjectionV1>,
    pub failure: Option<String>,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineEconomicProjectionV1 {
    pub format_version: u16,
    pub source_build: String,
    pub cutoff_micros: u64,
    pub factor_id: String,
    pub factor_key: String,
    pub direction: FactorDirection,
    pub factorvalue_fingerprint: String,
    pub label_fingerprint: String,
    pub backtest_fingerprint: String,
    pub serial_result_fingerprint: String,
    pub dates: Vec<TradingDate>,
    pub measurement: MeasurementMask,
    pub caliber: FixedBooksizeAdditive,
    pub annualization: CalendarAnnualization,
    pub daily: NamedMineDailyEconomicsV1,
    pub performance: AdditiveBacktestReport,
    pub chronology: ChronologicalEvaluationRecord,
    pub strict_report: StrictFactorTestReport,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineDailyEconomicsV1 {
    pub normalized_wealth: Vec<f64>,
    pub returns: Vec<f64>,
    pub holding_pnl: Vec<f64>,
    pub trade_pnl: Vec<f64>,
    pub terminal_pnl: Vec<f64>,
    pub gross_pnl: Vec<f64>,
    pub commission: Vec<f64>,
    pub slippage: Vec<f64>,
    pub net_pnl: Vec<f64>,
    pub executed_turnover: Vec<f64>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineCheckpointV1 {
    pub format_version: u16,
    pub plan_owner: String,
    pub stage: NamedMineStage,
    pub result_owners: Vec<String>,
    pub roster_owner: Option<String>,
    pub evaluation_binding_owner: Option<String>,
    pub economic_owners: Vec<String>,
    pub incomplete: bool,
    pub failure: Option<String>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NamedMineFirstRowPolicy {
    ProjectionThenOneSessionLag,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineAxisV1 {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub participation: Vec<BTreeSet<InstrumentId>>,
    pub mask_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineEconomicWindowsV1 {
    pub calculation: DateRange,
    pub projection: DateRange,
    pub execution: DateRange,
    pub scoring: ChronologicalEvaluationPlan,
    pub first_row_policy: NamedMineFirstRowPolicy,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineEconomicInputV1 {
    pub format_version: u16,
    pub plan_owner: String,
    pub roster_owner: String,
    pub calculation_coverage: DailyFactorCoverage,
    pub execution_coverage: DailyFactorCoverage,
    pub required_fields: BTreeMap<String, String>,
    pub cutoff_micros: u64,
    pub generation: u64,
    pub windows: NamedMineEconomicWindowsV1,
    pub calculation_axis: NamedMineAxisV1,
    pub projection_axis: NamedMineAxisV1,
    pub execution_axis: NamedMineAxisV1,
    pub input_version: StablePanelVersion,
    pub observation_fingerprint: String,
    pub caliber_spec: FactorBacktestSpec,
    pub test_declaration_fingerprint: String,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedMineEvaluationBindingV1 {
    pub format_version: u16,
    pub plan_owner: String,
    pub roster_owner: String,
    pub economic_input_owner: String,
    pub deterministic_fingerprint: String,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NamedMineStage {
    Planned,
    Discovering,
    Discovered,
    Frozen,
    Evaluating,
    Complete,
    ReconciliationRequired,
    Failed,
}

// Serialize borrowed fields in the declaration order, replacing only this
// owner's terminal fingerprint. Nested legacy serialization is untouched.
macro_rules! named_owner {
    ($ty:ident, $domain:literal, $($field:ident),+ $(,)?) => {
        impl $ty {
            pub fn computed_fingerprint(&self) -> Result<String, LabError> {
                struct Unsigned<'a>(&'a $ty);
                impl Serialize for Unsigned<'_> {
                    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                        use serde::ser::SerializeStruct;
                        let mut state = serializer.serialize_struct(stringify!($ty), 1 + [$(stringify!($field)),+].len())?;
                        $(state.serialize_field(stringify!($field), &self.0.$field)?;)+
                        state.serialize_field("deterministic_fingerprint", "")?;
                        state.end()
                    }
                }
                named_hash($domain, &Unsigned(self))
            }
            pub fn seal(mut self) -> Result<Self, LabError> {
                if self.format_version != 1 { return Err(invalid("unknown named owner version")); }
                self.deterministic_fingerprint = self.computed_fingerprint()?;
                Ok(self)
            }
            pub fn verify_fingerprint(&self) -> Result<(), LabError> {
                if self.format_version != 1 || !is_digest(&self.deterministic_fingerprint)
                    || self.deterministic_fingerprint != self.computed_fingerprint()? {
                    return Err(invalid(concat!(stringify!($ty), " fingerprint/version mismatch")));
                }
                Ok(())
            }
        }
    };
}
named_owner!(
    NamedMinePlanV1,
    b"alfars.named-mine-plan.v1\0",
    format_version,
    profile,
    economic_windows,
    sources,
    phase_owners,
    required_fields,
    cutoff_micros,
    source_build,
    namespace,
    warehouse_root,
    limits
);
named_owner!(
    NamedMinePhaseV1,
    b"alfars.named-mine-phase.v1\0",
    format_version,
    calculation_window,
    projection_window,
    score_window,
    first_row_policy,
    coverage,
    input,
    participation,
    mask_fingerprint
);
named_owner!(
    NamedMineResultV1,
    b"alfars.named-mine-result.v1\0",
    format_version,
    plan_owner,
    source_ordinal,
    source_fingerprint,
    train_owner,
    validation_owner,
    candidates,
    recommendations,
    train_evaluations,
    validation_evaluations,
    provider_source
);
named_owner!(
    NamedMineRosterV1,
    b"alfars.named-mine-roster.v1\0",
    format_version,
    plan_owner,
    result_owners,
    contributions,
    candidates
);
named_owner!(
    NamedMineEconomicInputV1,
    b"alfars.named-mine-economic-input.v1\0",
    format_version,
    plan_owner,
    roster_owner,
    calculation_coverage,
    execution_coverage,
    required_fields,
    cutoff_micros,
    generation,
    windows,
    calculation_axis,
    projection_axis,
    execution_axis,
    input_version,
    observation_fingerprint,
    caliber_spec,
    test_declaration_fingerprint
);
named_owner!(
    NamedMineEvaluationBindingV1,
    b"alfars.named-mine-evaluation-binding.v1\0",
    format_version,
    plan_owner,
    roster_owner,
    economic_input_owner
);
named_owner!(
    NamedMineEconomicRecordV1,
    b"alfars.named-mine-economics.v1\0",
    format_version,
    plan_owner,
    roster_owner,
    evaluation_binding_owner,
    candidate_ordinal,
    produced_owner_fingerprints,
    projection,
    failure
);
named_owner!(
    NamedMineEconomicProjectionV1,
    b"alfars.named-mine-economic-projection.v1\0",
    format_version,
    source_build,
    cutoff_micros,
    factor_id,
    factor_key,
    direction,
    factorvalue_fingerprint,
    label_fingerprint,
    backtest_fingerprint,
    serial_result_fingerprint,
    dates,
    measurement,
    caliber,
    annualization,
    daily,
    performance,
    chronology,
    strict_report
);

impl NamedMineLimitsV1 {
    pub fn validate(&self) -> Result<(), LabError> {
        if self.max_task_allocation_bytes == 0
            || self.max_checkpoint_bytes == 0
            || self.max_checkpoint_bytes > self.max_task_allocation_bytes
            || self.max_total_artifact_bytes < self.max_checkpoint_bytes
            || self.max_cache_bytes > self.max_task_allocation_bytes
            || self.max_directed_candidates < 2
            || self.max_stage_seconds == 0
        {
            return Err(resource("invalid named workflow resource limits"));
        }
        Ok(())
    }
}

impl NamedMinePlanV1 {
    pub fn validate(&self) -> Result<(), LabError> {
        self.verify_fingerprint()?;
        self.limits.validate()?;
        self.profile.validate()?;
        if self.sources.is_empty()
            || self.required_fields.is_empty()
            || self.namespace.is_empty()
            || self.warehouse_root.is_empty()
            || !is_digest(&self.source_build)
            || self.cutoff_micros == 0
            || self.limits.max_task_allocation_bytes > self.profile.max_task_allocation_bytes
            || self.economic_windows.calculation != self.profile.window
            || self.economic_windows.projection != self.profile.window
            || self.economic_windows.execution != self.profile.window
            || self.economic_windows.scoring.folds != self.profile.folds
            || self.economic_windows.scoring.final_holdout.start.date()
                != self.profile.final_holdout.start
            || self.economic_windows.scoring.final_holdout.end.date()
                != self.profile.final_holdout.end
            || !self.economic_windows.scoring.is_ordered()
        {
            return Err(invalid("named plan declaration differs from its profile"));
        }
        let mut phases = BTreeSet::new();
        let mut folds = BTreeSet::new();
        for (ordinal, source) in self.sources.iter().enumerate() {
            source.request.validate().map_err(invalid)?;
            let fold = self
                .profile
                .folds
                .get(source.fold_ordinal)
                .ok_or_else(|| invalid("named source fold is absent"))?;
            if source.ordinal != ordinal
                || !matches!(source.request.source, MineRunSourceDecl::Gp)
                || source.request.test.is_some()
                || source.request.train.start != fold.train.start.date()
                || source.request.train.end != fold.train.end.date()
                || source.request.validation.start != fold.validation.start.date()
                || source.request.validation.end != fold.validation.end.date()
                || source.request.validation.end >= self.profile.final_holdout.start
                || source.request.max_task_allocation_bytes > self.limits.max_task_allocation_bytes
                || !is_digest(&source.train_owner)
                || !is_digest(&source.validation_owner)
                || source.train_owner == source.validation_owner
                || source.request.universe.windows(2).any(|p| p[0] >= p[1])
                || source
                    .request
                    .fields
                    .iter()
                    .any(|f| !self.required_fields.contains_key(f))
            {
                return Err(invalid("invalid frozen named source declaration"));
            }
            if let Some(provider) = &source.provider {
                provider.validate().map_err(provider_error)?;
                alfars_mine::provider::prepare_provider_request(&source.request, provider)
                    .map_err(provider_error)?;
            }
            phases.insert(source.train_owner.clone());
            phases.insert(source.validation_owner.clone());
            folds.insert(source.fold_ordinal);
        }
        if self.phase_owners != phases.into_iter().collect::<Vec<_>>()
            || folds.len() != self.profile.folds.len()
        {
            return Err(invalid("named plan phase/fold roster differs"));
        }
        Ok(())
    }
}

impl NamedMineSourceV1 {
    pub fn fingerprint(&self, plan: &NamedMinePlanV1) -> Result<String, LabError> {
        named_hash(
            b"alfars.named-mine-source.v1\0",
            &(self, &plan.deterministic_fingerprint),
        )
    }
}

impl NamedMinePhaseV1 {
    pub fn validate(&self, request: &MineRunRequest, phase: MinePhase) -> Result<(), LabError> {
        self.verify_fingerprint()?;
        self.input.validate().map_err(invalid)?;
        let window = match phase {
            MinePhase::Train => request.train,
            MinePhase::Validation => request.validation,
        };
        let panel = &self.input.candidate_panel;
        // Named jobs freeze an exclusive Instant cutoff; Data versions carry
        // the inclusive query instant immediately before that cutoff.
        let as_of_micros = self
            .input
            .cutoff_micros
            .checked_sub(1)
            .ok_or_else(|| invalid("phase cutoff has no admitted query instant"))?;
        if self.calculation_window != window
            || self.projection_window != window
            || self.score_window != window
            || self.input.window != window
            || self.input.phase != phase
            || self.input.request_fingerprint
                != request.deterministic_fingerprint().map_err(invalid)?
            || panel.dates.is_empty()
            || panel.instruments.is_empty()
            || panel.dates.windows(2).any(|p| p[0] >= p[1])
            || panel.instruments.windows(2).any(|p| p[0] >= p[1])
            || panel.dates.len() != self.coverage.days.len()
            || panel.dates.len() != self.participation.len()
            || self.coverage.listing_source.is_none()
            || self
                .coverage
                .listing_source
                .as_ref()
                .is_some_and(|source| source.as_of.micros() != as_of_micros)
            || self.input.candidate_input_version.as_of_micros != as_of_micros
            || self.input.label_input_version.as_of_micros != as_of_micros
            || self
                .input
                .candidate_input_version
                .participation_fingerprint
                .as_deref()
                != Some(self.mask_fingerprint.as_str())
            || self
                .input
                .label_input_version
                .participation_fingerprint
                .as_deref()
                != Some(self.mask_fingerprint.as_str())
            || self.mask_fingerprint.is_empty()
            || self.coverage.content_fingerprint.is_empty()
            || self.coverage.calendar_fingerprint.is_empty()
        {
            return Err(invalid("named phase shape/window/source mismatch"));
        }
        let mut members = BTreeSet::new();
        for ((date, day), row) in panel
            .dates
            .iter()
            .zip(&self.coverage.days)
            .zip(&self.participation)
        {
            if date.date() != day.date
                || day.date < window.start
                || day.date > window.end
                || day.members != row.len()
                || row
                    .iter()
                    .any(|id| panel.instruments.binary_search(id).is_err())
            {
                return Err(invalid("named phase daily membership mismatch"));
            }
            members.extend(row.iter().copied());
        }
        let coverage_axis = self
            .coverage
            .symbols
            .iter()
            .map(|s| alfars_data::storage::sources::stable_instrument_id(s))
            .collect::<BTreeSet<_>>();
        if members
            .iter()
            .copied()
            .ne(panel.instruments.iter().copied())
            || members != coverage_axis
            || coverage_axis.len() != self.coverage.symbols.len()
        {
            return Err(invalid("named phase is not its complete Data-issued axis"));
        }
        inputs::validate_named_phase_mask(self)
    }
}

impl NamedMineResultV1 {
    pub fn validate(
        &self,
        plan: &NamedMinePlanV1,
        source: &NamedMineSourceV1,
    ) -> Result<(), LabError> {
        self.verify_fingerprint()?;
        if self.plan_owner != plan.deterministic_fingerprint
            || self.source_ordinal != source.ordinal
            || self.source_fingerprint != source.fingerprint(plan)?
            || self.train_owner != source.train_owner
            || self.validation_owner != source.validation_owner
            || self
                .train_evaluations
                .checked_add(self.validation_evaluations)
                .is_none_or(|n| n > source.request.budget)
            || self.candidates.len() as u64 > source.request.budget
        {
            return Err(invalid("named result source/count owner mismatch"));
        }
        for candidate in &self.candidates {
            candidate.validate().map_err(invalid)?;
        }
        let mut recommended = BTreeSet::new();
        for (canonical, score) in &self.recommendations {
            if !score.is_finite()
                || !recommended.insert(canonical)
                || !self.candidates.iter().any(|c| {
                    c.canonical_expression == *canonical
                        && c.validation
                            .signed_score()
                            .is_some_and(|v| v.to_bits() == score.to_bits())
                })
            {
                return Err(invalid(
                    "named recommendation lacks its exact scored source",
                ));
            }
        }
        match (&source.provider, &self.provider_source) {
            (None, None) => {}
            (Some(profile), Some(provider)) => {
                provider.validate().map_err(provider_error)?;
                let prepared =
                    alfars_mine::provider::prepare_provider_request(&source.request, profile)
                        .map_err(provider_error)?;
                if provider.request_fingerprint != prepared.plan.request_fingerprint
                    || provider.profile_fingerprint != prepared.plan.profile_fingerprint
                    || provider.requested_model != profile.model
                    || provider.expected_returned_model != profile.expected_returned_model
                    || provider.returned_model != profile.expected_returned_model
                    || provider.request_body_fingerprint != prepared.plan.request_body_fingerprint
                {
                    return Err(invalid("named result provider provenance mismatch"));
                }
            }
            _ => return Err(invalid("named result source kind differs")),
        }
        Ok(())
    }
}

impl NamedMineCheckpointV1 {
    pub fn planned(plan: &NamedMinePlanV1) -> Self {
        Self {
            format_version: 1,
            plan_owner: plan.deterministic_fingerprint.clone(),
            stage: NamedMineStage::Planned,
            result_owners: Vec::new(),
            roster_owner: None,
            evaluation_binding_owner: None,
            economic_owners: Vec::new(),
            incomplete: false,
            failure: None,
        }
    }
    pub fn validate(&self, plan: &NamedMinePlanV1) -> Result<(), LabError> {
        if self.format_version != 1
            || self.plan_owner != plan.deterministic_fingerprint
            || self.result_owners.len() > plan.sources.len()
            || self.result_owners.iter().any(|s| !is_digest(s))
            || self.economic_owners.len() > plan.limits.max_directed_candidates
            || self.economic_owners.iter().any(|s| !is_digest(s))
            || self.roster_owner.as_ref().is_some_and(|s| !is_digest(s))
            || self
                .evaluation_binding_owner
                .as_ref()
                .is_some_and(|s| !is_digest(s))
            || (self.roster_owner.is_some() && self.result_owners.len() != plan.sources.len())
            || (self.evaluation_binding_owner.is_some() && self.roster_owner.is_none())
            || (!self.economic_owners.is_empty() && self.evaluation_binding_owner.is_none())
            || (matches!(self.stage, NamedMineStage::Discovered)
                && self.result_owners.len() != plan.sources.len())
            || (matches!(
                self.stage,
                NamedMineStage::Frozen | NamedMineStage::Evaluating | NamedMineStage::Complete
            ) && self.roster_owner.is_none())
            || (matches!(
                self.stage,
                NamedMineStage::Evaluating | NamedMineStage::Complete
            ) && self.evaluation_binding_owner.is_none())
            || self
                .failure
                .as_ref()
                .is_some_and(|s| s.len() > 4096 || s.contains('\0'))
        {
            return Err(invalid("named checkpoint crossed or incomplete owners"));
        }
        Ok(())
    }
}

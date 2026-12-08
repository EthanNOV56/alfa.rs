//! Factor registry (L2-P3; cr-l2-009 A-17).

use std::collections::{HashMap, HashSet};

use alfars_core::ids::DatasetHandle;
use alfars_core::time::{DateRange, Frequency, Timestamp};

use super::ast::Expr;
use super::checked::{CheckedExpr, OperatorConstructionClosureEntry};
use super::deps::{ChangeKind, Dependency, DependencyGraph, UpstreamChange};
use super::error::FactorError;
use super::operator::OperatorId;
use super::operator::OperatorRegistry;
use super::{
    CheckedFactorReleaseInput, CheckedFactorReservationInput, FactorCandidateId, FactorRelease,
    FactorReleaseId, FactorReleaseInput, FactorReservationInput, FactorUseScope,
};

pub use alfars_contracts::domain_ids::expr::FactorId;

#[derive(Debug, Clone, PartialEq)]
pub struct FactorContract {
    pub id: FactorId,
    pub expression: Expr,
    pub output_freq: Frequency,
    pub market_params: MarketParamsDecl,
    pub coverage: CoverageDecl,
    pub premise: PremiseDecl,
    pub dependencies: Vec<Dependency>,
    pub cs_pipeline: Option<super::cs::CsPipelineDecl>,
    pub operator_refs: Vec<OperatorId>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckedFactorContract {
    raw: FactorContract,
    expression: CheckedExpr,
    explicit_dependencies: Vec<Dependency>,
    operator_construction_closure: Vec<OperatorConstructionClosureEntry>,
}

impl CheckedFactorContract {
    pub fn check(raw: FactorContract, registry: &OperatorRegistry) -> Result<Self, FactorError> {
        let expression = registry.check_expr(raw.expression.clone())?;
        if raw.output_freq != expression.root_frequency() {
            return Err(contract_error(
                "factor contract output frequency does not match checked expression",
            ));
        }
        let mut expected_operators = expression
            .operator_construction_closure()
            .iter()
            .map(|entry| entry.operator().clone())
            .collect::<Vec<_>>();
        expected_operators.sort_by(|left, right| left.0.cmp(&right.0));
        let mut declared_operators = raw.operator_refs.clone();
        declared_operators.sort_by(|left, right| left.0.cmp(&right.0));
        if declared_operators.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(contract_error(
                "factor contract operator references must be unique",
            ));
        }
        if declared_operators != expected_operators {
            return Err(contract_error(
                "factor contract operator references do not match checked expression",
            ));
        }
        validate_explicit_dependencies(&raw.dependencies)?;
        Ok(Self {
            explicit_dependencies: raw.dependencies.clone(),
            operator_construction_closure: expression.operator_construction_closure().to_vec(),
            raw,
            expression,
        })
    }

    pub fn expression(&self) -> &CheckedExpr {
        &self.expression
    }

    pub fn explicit_dependencies(&self) -> &[Dependency] {
        &self.explicit_dependencies
    }

    pub fn operator_construction_closure(&self) -> &[OperatorConstructionClosureEntry] {
        &self.operator_construction_closure
    }

    pub fn raw(&self) -> &FactorContract {
        &self.raw
    }

    pub fn into_raw(self) -> FactorContract {
        self.raw
    }
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GateEvidence {
    pub definition_doc: String,
    pub inspection_report: String,
    pub code_id: String,
    pub dependency_data: Vec<DatasetHandle>,
    pub version: String,
    pub author: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoverageDecl {
    pub covered_range: Option<DateRange>,
    pub min_coverage: f64,
    pub expected_missing_ratio: f64,
    pub changes_watch: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollinearPeer {
    pub peer: FactorId,
    pub correlation: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollinearVerdict {
    Independent,
    Redundant,
    Rejected,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollinearityReport {
    pub peers: Vec<CollinearPeer>,
    pub verdict: CollinearVerdict,
    pub basis: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PremiseDecl {
    pub premises: Vec<Premise>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Premise {
    pub kind: String,
    pub description: String,
    pub watch: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketParamsDecl {
    pub markets: Vec<MarketParams>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MarketParams {
    pub market: String,
    pub params: Vec<(String, f64)>,
    pub version: String,
}

/// Opaque registry handle for mine assembly (expr-surface appendix A).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExprRegistryHandle(pub u64);

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FactorReservation {
    pub candidate_id: FactorCandidateId,
    pub definition_id: super::FactorDefinitionId,
    pub release_id: FactorReleaseId,
    pub local_factor_id: FactorId,
    pub existing_definition_alias: bool,
}

pub use alfars_contracts::domain_ids::expr::{
    FactorAdmissionDisposition, FactorAdmissionRejection, FactorAdmissionVerdict, FactorDueReason,
    FactorFreshness, FactorFreshnessVerdict, FactorLifecycle,
};

pub trait FactorAdmissionEvidence {
    fn release_id(&self) -> &FactorReleaseId;
    fn value_id(&self) -> &str;
    fn performance_id(&self) -> Option<&str>;
    fn phase_one_incomplete_fingerprint(&self) -> Option<&str> {
        None
    }
    fn family_id(&self) -> &str;
    fn policy_id(&self) -> &str;
    fn cohort_id(&self) -> &str;
    fn attempt_id(&self) -> &str;
    fn multiple_testing_fingerprint(&self) -> &str;
    fn oos_ledger_fingerprint(&self) -> &str;
    fn is_selected(&self) -> bool;
    fn has_fresh_oos(&self) -> bool;
    fn observed_effect(&self) -> Option<f64>;
    fn minimum_effect(&self) -> f64;
    fn meets_minimum_effect(&self) -> bool;
    fn has_adequate_power(&self) -> bool;
}

mod committed_evidence_seal {
    pub trait Sealed {}
}

/// Admission evidence that can only be issued by an alfars owner after W3
/// durable decision replay. External crates can read the contract but cannot
/// implement the sealed capability.
pub trait CommittedFactorAdmissionEvidence:
    FactorAdmissionEvidence + committed_evidence_seal::Sealed
{
    fn warehouse_batch_id(&self) -> &str;
    fn decision_event_id(&self) -> &str;
    fn recorded_decision(&self) -> FactorAdmissionDisposition;
    fn lifecycle(&self) -> FactorLifecycle;
    fn freshness(&self) -> FactorFreshness;
    fn is_committed(&self) -> bool;
}

pub struct CommittedAdmissionInput {
    pub release_id: FactorReleaseId,
    pub value_id: String,
    pub performance_id: Option<String>,
    pub phase_one_incomplete_fingerprint: Option<String>,
    pub family_id: String,
    pub policy_id: String,
    pub cohort_id: String,
    pub attempt_id: String,
    pub multiple_testing_fingerprint: String,
    pub oos_ledger_fingerprint: String,
    pub selected: bool,
    pub fresh_oos: bool,
    pub observed_effect: Option<f64>,
    pub minimum_effect: f64,
    pub meets_minimum_effect: bool,
    pub adequate_power: bool,
    pub warehouse_batch_id: String,
    pub decision_event_id: String,
    pub recorded_decision: FactorAdmissionDisposition,
    pub lifecycle: FactorLifecycle,
    pub freshness: FactorFreshness,
}

pub struct CommittedAdmissionEvidence {
    input: CommittedAdmissionInput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommittedMaintenanceTransition {
    ConfirmValid,
    MarkDue,
    ConfirmDue,
}

pub struct CommittedMaintenanceInput {
    pub admission: CommittedAdmissionInput,
    pub transition: CommittedMaintenanceTransition,
}

pub struct CommittedMaintenanceEvidence {
    admission: CommittedAdmissionEvidence,
    transition: CommittedMaintenanceTransition,
}

impl CommittedMaintenanceEvidence {
    pub fn issue(input: CommittedMaintenanceInput) -> Result<Self, FactorError> {
        if input.admission.performance_id.is_none()
            || input.admission.phase_one_incomplete_fingerprint.is_some()
        {
            return Err(contract_error("maintenance requires complete performance"));
        }
        Ok(Self {
            admission: CommittedAdmissionEvidence::issue(input.admission)?,
            transition: input.transition,
        })
    }
}

impl FactorAdmissionEvidence for CommittedMaintenanceEvidence {
    fn release_id(&self) -> &FactorReleaseId {
        self.admission.release_id()
    }

    fn value_id(&self) -> &str {
        self.admission.value_id()
    }

    fn performance_id(&self) -> Option<&str> {
        self.admission.performance_id()
    }

    fn family_id(&self) -> &str {
        self.admission.family_id()
    }

    fn policy_id(&self) -> &str {
        self.admission.policy_id()
    }

    fn cohort_id(&self) -> &str {
        self.admission.cohort_id()
    }

    fn attempt_id(&self) -> &str {
        self.admission.attempt_id()
    }

    fn multiple_testing_fingerprint(&self) -> &str {
        self.admission.multiple_testing_fingerprint()
    }

    fn oos_ledger_fingerprint(&self) -> &str {
        self.admission.oos_ledger_fingerprint()
    }

    fn is_selected(&self) -> bool {
        self.admission.is_selected()
    }

    fn has_fresh_oos(&self) -> bool {
        self.admission.has_fresh_oos()
    }

    fn observed_effect(&self) -> Option<f64> {
        self.admission.observed_effect()
    }

    fn minimum_effect(&self) -> f64 {
        self.admission.minimum_effect()
    }

    fn meets_minimum_effect(&self) -> bool {
        self.admission.meets_minimum_effect()
    }

    fn has_adequate_power(&self) -> bool {
        self.admission.has_adequate_power()
    }
}

impl CommittedAdmissionEvidence {
    pub fn issue(input: CommittedAdmissionInput) -> Result<Self, FactorError> {
        let evidence = Self { input };
        for value in [
            evidence.input.warehouse_batch_id.as_str(),
            evidence.input.decision_event_id.as_str(),
        ] {
            if value.len() != 64
                || !value
                    .as_bytes()
                    .iter()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
            {
                return Err(contract_error(
                    "committed admission identity must be canonical SHA-256",
                ));
            }
        }
        Ok(evidence)
    }
}

impl FactorAdmissionEvidence for CommittedAdmissionEvidence {
    fn release_id(&self) -> &FactorReleaseId {
        &self.input.release_id
    }

    fn value_id(&self) -> &str {
        &self.input.value_id
    }

    fn performance_id(&self) -> Option<&str> {
        self.input.performance_id.as_deref()
    }

    fn phase_one_incomplete_fingerprint(&self) -> Option<&str> {
        self.input.phase_one_incomplete_fingerprint.as_deref()
    }

    fn family_id(&self) -> &str {
        &self.input.family_id
    }

    fn policy_id(&self) -> &str {
        &self.input.policy_id
    }

    fn cohort_id(&self) -> &str {
        &self.input.cohort_id
    }

    fn attempt_id(&self) -> &str {
        &self.input.attempt_id
    }

    fn multiple_testing_fingerprint(&self) -> &str {
        &self.input.multiple_testing_fingerprint
    }

    fn oos_ledger_fingerprint(&self) -> &str {
        &self.input.oos_ledger_fingerprint
    }

    fn is_selected(&self) -> bool {
        self.input.selected
    }

    fn has_fresh_oos(&self) -> bool {
        self.input.fresh_oos
    }

    fn observed_effect(&self) -> Option<f64> {
        self.input.observed_effect
    }

    fn minimum_effect(&self) -> f64 {
        self.input.minimum_effect
    }

    fn meets_minimum_effect(&self) -> bool {
        self.input.meets_minimum_effect
    }

    fn has_adequate_power(&self) -> bool {
        self.input.adequate_power
    }
}

impl committed_evidence_seal::Sealed for CommittedAdmissionEvidence {}

impl CommittedFactorAdmissionEvidence for CommittedAdmissionEvidence {
    fn warehouse_batch_id(&self) -> &str {
        &self.input.warehouse_batch_id
    }

    fn decision_event_id(&self) -> &str {
        &self.input.decision_event_id
    }

    fn recorded_decision(&self) -> FactorAdmissionDisposition {
        self.input.recorded_decision
    }

    fn lifecycle(&self) -> FactorLifecycle {
        self.input.lifecycle
    }

    fn freshness(&self) -> FactorFreshness {
        self.input.freshness
    }

    fn is_committed(&self) -> bool {
        true
    }
}

pub struct ScopedFactorHandle<'registry> {
    local_factor_id: &'registry FactorId,
    release_id: &'registry FactorReleaseId,
}

impl ScopedFactorHandle<'_> {
    /// Narrow crate-private borrow used by Lab while this exact-scope
    /// capability is alive. The public surface exposes no numeric-id accessor.
    pub fn local_factor_id(&self) -> &FactorId {
        self.local_factor_id
    }

    pub fn release_id(&self) -> &FactorReleaseId {
        debug_assert!(self.local_factor_id().as_u64() > 0);
        self.release_id
    }
}

#[derive(Clone)]
pub struct FactorRegistry {
    graph: DependencyGraph,
    operators: OperatorRegistry,
    by_id: HashMap<FactorId, FactorContract>,
    by_semantic: HashMap<String, FactorId>,
    live_ids: HashSet<FactorId>,
    stable_inputs: HashMap<FactorReleaseId, FactorReleaseInput>,
    stable_local: HashMap<FactorReleaseId, FactorId>,
    successor_by_predecessor: HashMap<FactorReleaseId, FactorReleaseId>,
    candidates: HashMap<FactorCandidateId, FactorReleaseId>,
    active: HashSet<FactorReleaseId>,
    state: HashMap<FactorReleaseId, (FactorLifecycle, FactorFreshness)>,
    next_id: u64,
}

impl FactorRegistry {
    fn require_operator_snapshot(&self, operators: &OperatorRegistry) -> Result<(), FactorError> {
        if !self.operators.exact_snapshot_matches(operators) {
            return Err(contract_error(
                "operator registry compatibility argument does not exactly match the FactorRegistry construction snapshot",
            ));
        }
        Ok(())
    }

    fn semantic_key(checked: &CheckedFactorContract) -> String {
        let raw = checked.raw();
        let mut dependencies = raw
            .dependencies
            .iter()
            .map(|dependency| {
                let owner = match &dependency.kind {
                    super::deps::DependencyKind::Factor(id) => {
                        format!("factor:{}", id.as_u64())
                    }
                    super::deps::DependencyKind::Data(handle) => {
                        format!("data:{}", handle.0)
                    }
                };
                format!("{owner}:{}", dependency.role)
            })
            .collect::<Vec<_>>();
        dependencies.sort();
        format!(
            "{}|market:{:?}|cs:{:?}|dependencies:{dependencies:?}",
            checked.expression.key().0,
            raw.market_params,
            raw.cs_pipeline,
        )
    }

    pub fn new(graph: &DependencyGraph, operators: &OperatorRegistry) -> Self {
        Self {
            graph: graph.clone(),
            operators: operators.clone(),
            by_id: HashMap::new(),
            by_semantic: HashMap::new(),
            live_ids: HashSet::new(),
            stable_inputs: HashMap::new(),
            stable_local: HashMap::new(),
            successor_by_predecessor: HashMap::new(),
            candidates: HashMap::new(),
            active: HashSet::new(),
            state: HashMap::new(),
            next_id: 1,
        }
    }

    pub fn reserve_checked(
        &mut self,
        input: CheckedFactorReservationInput,
    ) -> Result<FactorReservation, FactorError> {
        input.release().validate(&self.operators)?;
        let raw = input.into_raw();
        let operators = self.operators.clone();
        self.reserve(raw, &operators)
    }

    pub fn reserve_stable_checked(
        &mut self,
        input: CheckedFactorReleaseInput,
    ) -> Result<FactorId, FactorError> {
        input.validate(&self.operators)?;
        let raw = input.into_raw();
        let operators = self.operators.clone();
        self.reserve_stable(raw, &operators)
    }

    pub fn restore_admitted_checked<E: CommittedFactorAdmissionEvidence + Clone>(
        &mut self,
        releases: &[(CheckedFactorReleaseInput, E)],
    ) -> Result<Vec<(FactorReleaseId, FactorId)>, FactorError> {
        let mut raw = Vec::new();
        raw.try_reserve(releases.len())
            .map_err(|_| contract_error("checked restore input allocation failed"))?;
        for (input, evidence) in releases {
            input.validate(&self.operators)?;
            raw.push((input.clone().into_raw(), evidence.clone()));
        }
        let operators = self.operators.clone();
        self.restore_admitted(&raw, &operators)
    }

    pub fn reserve(
        &mut self,
        input: FactorReservationInput,
        operators: &OperatorRegistry,
    ) -> Result<FactorReservation, FactorError> {
        self.require_operator_snapshot(operators)?;
        input.release.validate(operators)?;
        input.candidate.validate()?;
        if input.candidate.release_id != input.release.release.id {
            return Err(contract_error(
                "factor candidate must identify the supplied factor release",
            ));
        }
        let release_id = input.release.release.id.clone();
        if self
            .candidates
            .get(&input.candidate.id)
            .is_some_and(|existing_release| existing_release != &release_id)
        {
            return Err(contract_error("candidate id collision"));
        }
        let definition_id = input.release.definition.id.clone();
        let existing_definition_alias = self.stable_inputs.values().any(|existing| {
            existing.definition.id == definition_id && existing.release.id != release_id
        });
        let local_factor_id = self.reserve_stable(input.release, operators)?;
        if !self.candidates.contains_key(&input.candidate.id) {
            self.candidates
                .insert(input.candidate.id.clone(), release_id.clone());
        }
        Ok(FactorReservation {
            candidate_id: input.candidate.id,
            definition_id,
            release_id,
            local_factor_id,
            existing_definition_alias,
        })
    }

    pub fn reserve_stable(
        &mut self,
        input: FactorReleaseInput,
        operators: &OperatorRegistry,
    ) -> Result<FactorId, FactorError> {
        self.require_operator_snapshot(operators)?;
        input.validate(operators)?;
        let release_id = input.release.id.clone();
        if let Some(existing) = self.stable_inputs.get(&release_id) {
            if existing.encode_canonical()? != input.encode_canonical()? {
                return Err(contract_error("stable factor release id collision"));
            }
            return self
                .stable_local
                .get(&release_id)
                .cloned()
                .ok_or_else(|| contract_error("stable factor local mapping is missing"));
        }
        validate_release_chain_insert(
            &self.stable_inputs,
            &self.successor_by_predecessor,
            &input.release,
        )?;
        let id = self.allocate_id()?;
        let mut contract = input.contract.clone();
        contract.id = id.clone();
        self.graph.register(&contract);
        self.by_id.insert(id.clone(), contract);
        self.live_ids.insert(id.clone());
        self.stable_local.insert(release_id.clone(), id.clone());
        self.state.insert(
            release_id.clone(),
            (FactorLifecycle::Candidate, FactorFreshness::Valid),
        );
        if let Some(predecessor) = input.release.supersedes.clone() {
            self.successor_by_predecessor
                .insert(predecessor, release_id.clone());
        }
        self.stable_inputs.insert(release_id, input);
        Ok(id)
    }

    pub fn restore_admitted<E: CommittedFactorAdmissionEvidence>(
        &mut self,
        releases: &[(FactorReleaseInput, E)],
        operators: &OperatorRegistry,
    ) -> Result<Vec<(FactorReleaseId, FactorId)>, FactorError> {
        self.require_operator_snapshot(operators)?;
        let mut order = (0..releases.len()).collect::<Vec<_>>();
        order.sort_by(|left, right| {
            releases[*left]
                .0
                .release
                .revision
                .cmp(&releases[*right].0.release.revision)
                .then_with(|| {
                    releases[*left]
                        .0
                        .release
                        .id
                        .cmp(&releases[*right].0.release.id)
                })
        });
        let mut planned_inputs = self.stable_inputs.clone();
        let mut planned_successors = self.successor_by_predecessor.clone();
        let mut batch_release_ids = HashSet::new();
        for index in &order {
            let (input, evidence) = &releases[*index];
            if !batch_release_ids.insert(input.release.id.clone()) {
                return Err(contract_error(
                    "cold-start restore batch contains a duplicate factor release",
                ));
            }
            input.validate(operators)?;
            if !planned_inputs.contains_key(&input.release.id) {
                validate_release_chain_insert(
                    &planned_inputs,
                    &planned_successors,
                    &input.release,
                )?;
                if let Some(predecessor) = input.release.supersedes.clone() {
                    planned_successors.insert(predecessor, input.release.id.clone());
                }
                planned_inputs.insert(input.release.id.clone(), input.clone());
            }
            validate_committed_evidence(&input.release, evidence)?;
            if evidence.lifecycle() != FactorLifecycle::Registered
                || evidence.freshness() != FactorFreshness::Valid
                || evidence.recorded_decision() != FactorAdmissionDisposition::Register
            {
                return Err(contract_error(
                    "cold-start admission evidence must replay Registered + Valid",
                ));
            }
            if self.admission_verdict(&input.release, evidence)? != FactorAdmissionVerdict::Register
            {
                return Err(contract_error("cold-start admission gates do not pass"));
            }
            if let Some(existing) = self.stable_inputs.get(&input.release.id)
                && existing.encode_canonical()? != input.encode_canonical()?
            {
                return Err(contract_error("cold-start release id collision"));
            }
        }
        self.next_id
            .checked_add(
                u64::try_from(order.len()).map_err(|_| contract_error("factor count overflow"))?,
            )
            .ok_or_else(|| contract_error("factor id allocation overflow"))?;

        let mut restored = Vec::new();
        restored
            .try_reserve_exact(order.len())
            .map_err(|_| FactorError::ResourceLimit {
                detail: format!(
                    "cold-start restore output allocation failed for {} releases",
                    order.len()
                ),
            })?;
        // Cold-start replay is an all-or-nothing registry transition.  The
        // validation pass above catches owner-visible failures, while staging
        // also protects against a late consistency error in an already
        // populated registry (for example a missing stable-local join).
        let mut staged = self.clone();
        for index in order {
            let (input, evidence) = &releases[index];
            let id = staged.reserve_stable(input.clone(), operators)?;
            staged.state.insert(
                input.release.id.clone(),
                (evidence.lifecycle(), evidence.freshness()),
            );
            staged.active.insert(input.release.id.clone());
            restored.push((input.release.id.clone(), id));
        }
        *self = staged;
        Ok(restored)
    }

    pub fn admission_verdict<E: FactorAdmissionEvidence>(
        &self,
        release: &FactorRelease,
        evidence: &E,
    ) -> Result<FactorAdmissionVerdict, FactorError> {
        validate_admission_evidence(release, evidence)?;
        let mut reasons = Vec::new();
        if !evidence.is_selected() {
            reasons.push(FactorAdmissionRejection::MultipleTestingNotSelected);
        }
        if !evidence.has_fresh_oos() {
            reasons.push(FactorAdmissionRejection::HoldoutNotFresh);
        }
        if !evidence.meets_minimum_effect() {
            reasons.push(FactorAdmissionRejection::MinimumEffectNotMet);
        }
        if !evidence.has_adequate_power() {
            reasons.push(FactorAdmissionRejection::PowerNotAdequate);
        }
        if reasons.is_empty() {
            Ok(FactorAdmissionVerdict::Register)
        } else {
            Ok(FactorAdmissionVerdict::Reject { reasons })
        }
    }

    pub fn freshness_verdict<E: FactorAdmissionEvidence>(
        &self,
        release: &FactorRelease,
        evidence: &E,
    ) -> Result<FactorFreshnessVerdict, FactorError> {
        match self.admission_verdict(release, evidence)? {
            FactorAdmissionVerdict::Register => {
                if self.lifecycle(&release.id) == Some(FactorLifecycle::Registered)
                    && self
                        .state
                        .get(&release.id)
                        .is_some_and(|state| state.1 == FactorFreshness::Due)
                {
                    Ok(FactorFreshnessVerdict::Revalidate)
                } else {
                    Ok(FactorFreshnessVerdict::Keep)
                }
            }
            FactorAdmissionVerdict::Reject { .. } => Ok(FactorFreshnessVerdict::MarkDue {
                reason: FactorDueReason::FamilyPolicyNoLongerPasses,
            }),
        }
    }

    pub fn admit<E: CommittedFactorAdmissionEvidence>(
        &mut self,
        release: &FactorRelease,
        evidence: &E,
    ) -> Result<FactorId, FactorError> {
        if evidence.performance_id().is_none()
            || evidence.phase_one_incomplete_fingerprint().is_some()
        {
            return Err(contract_error("registration requires complete performance"));
        }
        validate_committed_evidence(release, evidence)?;
        let verdict = self.admission_verdict(release, evidence)?;
        let current = self
            .state
            .get(&release.id)
            .copied()
            .ok_or_else(|| contract_error("factor release is not reserved"))?;
        let allowed = match current {
            (FactorLifecycle::Candidate, FactorFreshness::Valid) => {
                evidence.recorded_decision() == FactorAdmissionDisposition::Register
                    && verdict == FactorAdmissionVerdict::Register
            }
            (FactorLifecycle::Registered, FactorFreshness::Due) => {
                evidence.recorded_decision() == FactorAdmissionDisposition::Revalidate
                    && self.freshness_verdict(release, evidence)?
                        == FactorFreshnessVerdict::Revalidate
            }
            _ => false,
        };
        if !allowed
            || evidence.lifecycle() != FactorLifecycle::Registered
            || evidence.freshness() != FactorFreshness::Valid
        {
            return Err(contract_error(
                "committed admission transition does not reconcile",
            ));
        }
        let id = self
            .stable_local
            .get(&release.id)
            .cloned()
            .ok_or_else(|| contract_error("factor release local mapping is missing"))?;
        self.state.insert(
            release.id.clone(),
            (FactorLifecycle::Registered, FactorFreshness::Valid),
        );
        self.active.insert(release.id.clone());
        Ok(id)
    }

    pub fn reject_committed<E: CommittedFactorAdmissionEvidence>(
        &mut self,
        release: &FactorRelease,
        evidence: &E,
    ) -> Result<FactorId, FactorError> {
        validate_committed_evidence(release, evidence)?;
        if self.state.get(&release.id)
            != Some(&(FactorLifecycle::Candidate, FactorFreshness::Valid))
            || evidence.recorded_decision() != FactorAdmissionDisposition::Reject
            || evidence.lifecycle() != FactorLifecycle::Rejected
            || evidence.freshness() != FactorFreshness::Valid
            || !matches!(
                self.admission_verdict(release, evidence)?,
                FactorAdmissionVerdict::Reject { .. }
            )
        {
            return Err(contract_error(
                "committed rejection transition does not reconcile",
            ));
        }
        let id = self
            .stable_local
            .get(&release.id)
            .cloned()
            .ok_or_else(|| contract_error("factor release local mapping is missing"))?;
        self.active.remove(&release.id);
        self.state.insert(
            release.id.clone(),
            (FactorLifecycle::Rejected, FactorFreshness::Valid),
        );
        Ok(id)
    }

    pub fn apply_committed_maintenance(
        &mut self,
        release: &FactorRelease,
        evidence: &CommittedMaintenanceEvidence,
    ) -> Result<FactorId, FactorError> {
        validate_committed_evidence(release, &evidence.admission)?;
        let current = self
            .state
            .get(&release.id)
            .copied()
            .ok_or_else(|| contract_error("factor release is not reserved"))?;
        let freshness = self.freshness_verdict(release, evidence)?;
        let next = match (current, evidence.transition, freshness) {
            (
                (FactorLifecycle::Registered, FactorFreshness::Valid),
                CommittedMaintenanceTransition::ConfirmValid,
                FactorFreshnessVerdict::Keep,
            ) => (FactorLifecycle::Registered, FactorFreshness::Valid),
            (
                (FactorLifecycle::Registered, FactorFreshness::Valid),
                CommittedMaintenanceTransition::MarkDue,
                FactorFreshnessVerdict::MarkDue { .. },
            ) => (FactorLifecycle::Registered, FactorFreshness::Due),
            (
                (FactorLifecycle::Registered, FactorFreshness::Due),
                CommittedMaintenanceTransition::ConfirmDue,
                FactorFreshnessVerdict::MarkDue { .. },
            ) => (FactorLifecycle::Registered, FactorFreshness::Due),
            _ => {
                return Err(contract_error(
                    "committed maintenance transition does not reconcile",
                ));
            }
        };
        let id = self
            .stable_local
            .get(&release.id)
            .cloned()
            .ok_or_else(|| contract_error("factor release local mapping is missing"))?;
        self.state.insert(release.id.clone(), next);
        if next == (FactorLifecycle::Registered, FactorFreshness::Valid) {
            self.active.insert(release.id.clone());
        } else {
            self.active.remove(&release.id);
        }
        Ok(id)
    }

    pub fn resolve_active_for<'registry>(
        &'registry self,
        release_id: &FactorReleaseId,
        target: &FactorUseScope,
    ) -> Result<ScopedFactorHandle<'registry>, FactorError> {
        if !self.active.contains(release_id)
            || self.state.get(release_id)
                != Some(&(FactorLifecycle::Registered, FactorFreshness::Valid))
        {
            return Err(contract_error("factor release is not Registered + Valid"));
        }
        let input = self
            .stable_inputs
            .get(release_id)
            .ok_or_else(|| contract_error("active factor release input is missing"))?;
        if input.release.market_params != target.market_params
            || input.release.universe != target.universe
            || input.definition.output_frequency != target.output_frequency
            || input.release.direction != target.direction
        {
            return Err(contract_error("factor release use scope mismatch"));
        }
        let local_factor_id = self
            .stable_local
            .get(release_id)
            .ok_or_else(|| contract_error("active factor local id is missing"))?;
        if !self.by_id.contains_key(local_factor_id) {
            return Err(contract_error("active factor contract is missing"));
        }
        Ok(ScopedFactorHandle {
            local_factor_id,
            release_id: &input.release.id,
        })
    }

    pub fn release(&self, id: &FactorReleaseId) -> Option<&FactorRelease> {
        self.stable_inputs.get(id).map(|input| &input.release)
    }

    pub fn stable_input_for_local(&self, local_id: &FactorId) -> Option<&FactorReleaseInput> {
        let release_id = self
            .stable_local
            .iter()
            .find_map(|(release_id, mapped)| (mapped == local_id).then_some(release_id))?;
        self.stable_inputs.get(release_id)
    }

    pub fn lifecycle(&self, id: &FactorReleaseId) -> Option<FactorLifecycle> {
        self.state.get(id).map(|state| state.0)
    }

    pub fn local_id(&self, id: &FactorReleaseId) -> Option<&FactorId> {
        self.stable_local.get(id)
    }

    pub fn use_scope(&self, id: &FactorReleaseId) -> Option<FactorUseScope> {
        self.stable_inputs.get(id).map(|input| FactorUseScope {
            market_params: input.release.market_params.clone(),
            universe: input.release.universe.clone(),
            output_frequency: input.definition.output_frequency,
            direction: input.release.direction,
        })
    }

    pub fn resolve_for_evaluation(&self, value: u64) -> Option<FactorId> {
        let id = FactorId(value);
        (self.by_id.contains_key(&id) && self.live_ids.contains(&id)).then_some(id)
    }

    fn allocate_id(&mut self) -> Result<FactorId, FactorError> {
        let id = FactorId(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| contract_error("factor id allocation overflow"))?;
        Ok(id)
    }

    pub fn register_checked(
        &mut self,
        checked: CheckedFactorContract,
        evidence: &GateEvidence,
    ) -> Result<FactorId, FactorError> {
        checked.expression.exact_matches_registry(&self.operators)?;
        let raw = checked.raw();
        if raw.output_freq != checked.expression.root_frequency()
            || checked.operator_construction_closure
                != checked.expression.operator_construction_closure()
            || raw.dependencies != checked.explicit_dependencies
        {
            return Err(contract_error(
                "checked factor contract metadata is internally inconsistent",
            ));
        }
        for dependency in &raw.dependencies {
            if let super::deps::DependencyKind::Factor(id) = &dependency.kind
                && !self.live_ids.contains(id)
            {
                return Err(contract_error(format!(
                    "factor dependency {} is not a live registration",
                    id.as_u64()
                )));
            }
        }
        let mut declared_data = raw
            .dependencies
            .iter()
            .filter_map(|dependency| match &dependency.kind {
                super::deps::DependencyKind::Data(handle) => Some(*handle),
                super::deps::DependencyKind::Factor(_) => None,
            })
            .collect::<Vec<_>>();
        let mut evidence_data = evidence.dependency_data.clone();
        declared_data.sort_by_key(|handle| handle.0);
        evidence_data.sort_by_key(|handle| handle.0);
        if declared_data != evidence_data {
            return Err(contract_error(
                "gate evidence dependency_data must exactly match declared Data dependencies",
            ));
        }
        // I-16: six-artifact gate runs only after construction closure checks.
        if evidence.definition_doc.trim().is_empty()
            || evidence.inspection_report.trim().is_empty()
            || evidence.code_id.trim().is_empty()
            || evidence.version.trim().is_empty()
            || evidence.author.trim().is_empty()
        {
            return Err(FactorError::GateRejected {
                reason: "six-artifact gate: all evidence fields required".to_string(),
            });
        }
        let semantic = Self::semantic_key(&checked);
        if let Some(existing) = self.by_semantic.get(&semantic) {
            if !self.by_id.contains_key(existing) {
                return Err(contract_error(
                    "factor semantic index references missing historical contract",
                ));
            }
            self.live_ids.insert(existing.clone());
            return Ok(existing.clone());
        }
        let id = self.allocate_id()?;
        let mut contract = checked.into_raw();
        contract.id = id.clone();
        self.graph.register(&contract);
        self.by_id.insert(id.clone(), contract);
        self.by_semantic.insert(semantic, id.clone());
        self.live_ids.insert(id.clone());
        Ok(id)
    }

    #[deprecated(note = "use CheckedFactorContract::check plus register_checked")]
    pub fn register(
        &mut self,
        contract: FactorContract,
        evidence: &GateEvidence,
    ) -> Result<FactorId, FactorError> {
        let checked = CheckedFactorContract::check(contract, &self.operators)?;
        self.register_checked(checked, evidence)
    }

    pub fn get(&self, id: &FactorId) -> Option<&FactorContract> {
        self.by_id.get(id)
    }

    /// DiagRun/integration resolves FactorId through a u64 reference (cr-044): only registered ids are returned.
    pub fn resolve_u64(&self, v: u64) -> Option<FactorId> {
        self.resolve_for_evaluation(v)
    }

    pub fn list(&self) -> Vec<FactorId> {
        let mut ids = self.live_ids.iter().cloned().collect::<Vec<_>>();
        ids.sort_by_key(FactorId::as_u64);
        ids
    }

    pub fn coverage(&self, id: &FactorId) -> &CoverageDecl {
        &self.by_id.get(id).expect("registered factor").coverage
    }

    pub fn collinearity(&self, id: &FactorId) -> CollinearityReport {
        // v1: declared dependency overlap (cr-l2-009 A-17.6 / F-5/F-6).
        let Some(target) = self.by_id.get(id) else {
            return CollinearityReport {
                peers: Vec::new(),
                verdict: CollinearVerdict::Independent,
                basis: "dependency-overlap (declared)".to_string(),
            };
        };
        let mut peers = Vec::new();
        let mut any_overlap = false;
        let mut all_overlap = true;
        let declared_features = |contract: &FactorContract| {
            contract
                .operator_refs
                .iter()
                .map(|operator| format!("operator:{}", operator.0))
                .chain(
                    contract
                        .expression
                        .inputs()
                        .into_iter()
                        .map(|field| format!("input:{}", field.0)),
                )
                .collect::<HashSet<_>>()
        };
        let target_features = declared_features(target);
        for (peer_id, other) in &self.by_id {
            if peer_id == id || !self.live_ids.contains(peer_id) {
                continue;
            }
            let other_features = declared_features(other);
            let shared = target_features.intersection(&other_features).count();
            let denom = target_features.len().max(other_features.len());
            let ratio = if denom == 0 {
                0.0
            } else {
                shared as f64 / denom as f64
            };
            if ratio > 0.0 {
                any_overlap = true;
            }
            if ratio < 1.0 {
                all_overlap = false;
            }
            peers.push(CollinearPeer {
                peer: peer_id.clone(),
                correlation: ratio,
            });
        }
        peers.sort_by(|a, b| {
            b.correlation
                .total_cmp(&a.correlation)
                .then_with(|| a.peer.as_u64().cmp(&b.peer.as_u64()))
        });
        let verdict = if !any_overlap {
            CollinearVerdict::Independent
        } else if all_overlap && !peers.is_empty() {
            CollinearVerdict::Rejected
        } else {
            CollinearVerdict::Redundant
        };
        CollinearityReport {
            peers,
            verdict,
            basis: "dependency-overlap (declared)".to_string(),
        }
    }

    pub fn premise(&self, id: &FactorId) -> Option<&PremiseDecl> {
        self.by_id.get(id).map(|c| &c.premise)
    }

    pub fn markets(&self, id: &FactorId) -> &MarketParamsDecl {
        &self.by_id.get(id).expect("registered factor").market_params
    }

    pub fn deregister(&mut self, id: &FactorId) -> Result<(), FactorError> {
        if !self.by_id.contains_key(id) || !self.live_ids.remove(id) {
            return Err(FactorError::Lookup {
                kind: super::error::ReferenceKind::Factor,
                key: format!("{id:?}"),
            });
        }
        // The historical contract and semantic identity remain queryable.
        // Only the live publication is retired; a later byte-identical
        // registration reactivates this same monotonic identity.
        // F-4: deregistration marks downstream factors stale.
        let invalidated = self.graph.invalidate(&UpstreamChange {
            kind: ChangeKind::Factor(id.clone()),
            at: Timestamp(0),
        });
        for affected in invalidated {
            self.live_ids.remove(&affected);
        }
        Ok(())
    }
}

fn validate_release_chain_insert(
    known: &HashMap<FactorReleaseId, FactorReleaseInput>,
    successors: &HashMap<FactorReleaseId, FactorReleaseId>,
    release: &FactorRelease,
) -> Result<(), FactorError> {
    let Some(predecessor_id) = &release.supersedes else {
        if release.revision != 1 {
            return Err(contract_error(
                "release without predecessor must have revision 1",
            ));
        }
        return Ok(());
    };
    if predecessor_id == &release.id {
        return Err(contract_error("factor release cannot supersede itself"));
    }
    let predecessor = known
        .get(predecessor_id)
        .ok_or_else(|| contract_error("factor release predecessor is not reserved"))?;
    if release.revision
        != predecessor
            .release
            .revision
            .checked_add(1)
            .ok_or_else(|| contract_error("factor release revision overflow"))?
    {
        return Err(contract_error(
            "factor release revision must be predecessor revision plus one",
        ));
    }
    if successors
        .get(predecessor_id)
        .is_some_and(|successor| successor != &release.id)
    {
        return Err(contract_error(
            "factor release predecessor already has a successor",
        ));
    }
    let mut visited = HashSet::new();
    let mut cursor = Some(predecessor_id);
    while let Some(id) = cursor {
        if id == &release.id || !visited.insert(id.clone()) {
            return Err(contract_error(
                "factor release predecessor chain contains a cycle",
            ));
        }
        cursor = known
            .get(id)
            .and_then(|input| input.release.supersedes.as_ref());
    }
    Ok(())
}

fn validate_admission_evidence<E: FactorAdmissionEvidence>(
    release: &FactorRelease,
    evidence: &E,
) -> Result<(), FactorError> {
    if evidence.release_id() != &release.id {
        return Err(contract_error("factor admission release join mismatch"));
    }
    for (name, value) in [
        ("value id", evidence.value_id()),
        ("family id", evidence.family_id()),
        ("policy id", evidence.policy_id()),
        ("cohort id", evidence.cohort_id()),
        ("attempt id", evidence.attempt_id()),
        (
            "multiple-testing fingerprint",
            evidence.multiple_testing_fingerprint(),
        ),
        ("OOS ledger fingerprint", evidence.oos_ledger_fingerprint()),
    ] {
        if value.trim() != value || value.is_empty() {
            return Err(contract_error(format!(
                "factor admission {name} is invalid"
            )));
        }
    }
    match (
        evidence.performance_id(),
        evidence.phase_one_incomplete_fingerprint(),
    ) {
        (Some(performance), None)
            if !performance.is_empty() && performance.trim() == performance => {}
        (None, Some(fingerprint))
            if fingerprint.len() == 64
                && fingerprint
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                && !evidence.is_selected()
                && evidence.observed_effect().is_none()
                && !evidence.meets_minimum_effect()
                && !evidence.has_adequate_power() => {}
        _ => {
            return Err(contract_error(
                "admission requires complete or sealed incomplete provenance",
            ));
        }
    }
    let minimum = evidence.minimum_effect();
    if !minimum.is_finite() || minimum <= 0.0 {
        return Err(contract_error(
            "factor admission minimum effect must be finite and positive",
        ));
    }
    let computed_meets = evidence
        .observed_effect()
        .is_some_and(|effect| effect.is_finite() && effect > 0.0 && effect >= minimum);
    if evidence
        .observed_effect()
        .is_some_and(|effect| !effect.is_finite())
        || computed_meets != evidence.meets_minimum_effect()
    {
        return Err(contract_error(
            "factor admission effect evidence is inconsistent",
        ));
    }
    Ok(())
}

fn validate_committed_evidence<E: CommittedFactorAdmissionEvidence>(
    release: &FactorRelease,
    evidence: &E,
) -> Result<(), FactorError> {
    validate_admission_evidence(release, evidence)?;
    if (evidence.phase_one_incomplete_fingerprint().is_some()
        && evidence.recorded_decision() != FactorAdmissionDisposition::Reject)
        || !evidence.is_committed()
        || evidence.warehouse_batch_id().trim().is_empty()
        || evidence.decision_event_id().trim().is_empty()
    {
        return Err(contract_error("factor admission evidence is not committed"));
    }
    Ok(())
}

fn contract_error(detail: impl Into<String>) -> FactorError {
    FactorError::ContractViolation {
        detail: detail.into(),
    }
}

fn validate_explicit_dependencies(dependencies: &[Dependency]) -> Result<(), FactorError> {
    let mut seen = HashSet::new();
    for dependency in dependencies {
        if dependency.role.trim().is_empty() {
            return Err(contract_error("factor dependency role must be nonempty"));
        }
        let key = match &dependency.kind {
            super::deps::DependencyKind::Factor(id) => {
                if id.as_u64() == 0 {
                    return Err(contract_error(
                        "factor dependency must reference a registered FactorId",
                    ));
                }
                format!("factor:{}", id.as_u64())
            }
            super::deps::DependencyKind::Data(handle) => {
                if handle.0 == 0 {
                    return Err(contract_error(
                        "Data dependency must reference a valid DatasetHandle",
                    ));
                }
                format!("data:{}", handle.0)
            }
        };
        if !seen.insert(key) {
            return Err(contract_error(
                "factor dependency declarations must be unique and nonconflicting",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod warehouse_tests {
    use super::*;
    use crate::{
        FactorCandidate, FactorDefinition, FactorReleaseDependency, UniverseSelectionDecl,
        parse_expression,
    };
    use alfars_core::ids::DatasetHandle;

    fn gate() -> GateEvidence {
        GateEvidence {
            definition_doc: "definition".into(),
            inspection_report: "inspection".into(),
            code_id: "code".into(),
            dependency_data: vec![DatasetHandle::new(1)],
            version: "premise-1".into(),
            author: "research".into(),
        }
    }

    fn release_input(universe: &str) -> (FactorReleaseInput, OperatorRegistry) {
        let operators = OperatorRegistry::platform();
        let expression = parse_expression("1d:close", &operators).unwrap();
        let operator_refs = expression.operators();
        let contract = FactorContract {
            id: FactorId::unassigned(),
            output_freq: expression.output_freq(),
            expression,
            market_params: MarketParamsDecl {
                markets: vec![MarketParams {
                    market: "CN".into(),
                    params: vec![("lot_size".into(), 100.0)],
                    version: "cn-equity-1".into(),
                }],
            },
            coverage: CoverageDecl {
                covered_range: None,
                min_coverage: 0.8,
                expected_missing_ratio: 0.1,
                changes_watch: true,
            },
            premise: PremiseDecl { premises: vec![] },
            dependencies: vec![],
            cs_pipeline: None,
            operator_refs,
        };
        let definition = FactorDefinition::derive(&contract, &operators).unwrap();
        let release = FactorRelease::derive(
            &definition,
            &contract,
            UniverseSelectionDecl::from_test_named_pit(universe, Vec::<String>::new()).unwrap(),
            crate::FactorDirection::Long,
            Vec::<FactorReleaseDependency>::new(),
            gate(),
            1,
            None,
            None,
        )
        .unwrap();
        (
            FactorReleaseInput {
                contract,
                definition,
                release,
            },
            operators,
        )
    }

    fn candidate(input: &FactorReleaseInput, name: &str) -> FactorCandidate {
        FactorCandidate::derive(input.release.id.clone(), name, Vec::<String>::new()).unwrap()
    }

    fn successor(
        input: &FactorReleaseInput,
        reason: crate::RevisionReason,
        revision: u64,
    ) -> FactorReleaseInput {
        let release = FactorRelease::derive(
            &input.definition,
            &input.contract,
            input.release.universe.clone(),
            input.release.direction,
            input.release.dependencies.clone(),
            gate(),
            revision,
            Some(input.release.id.clone()),
            Some(reason),
        )
        .unwrap();
        FactorReleaseInput {
            contract: input.contract.clone(),
            definition: input.definition.clone(),
            release,
        }
    }

    fn scope(input: &FactorReleaseInput) -> FactorUseScope {
        FactorUseScope {
            market_params: input.release.market_params.clone(),
            universe: input.release.universe.clone(),
            output_frequency: input.definition.output_frequency,
            direction: input.release.direction,
        }
    }

    struct Admission {
        release_id: FactorReleaseId,
    }

    impl committed_evidence_seal::Sealed for Admission {}

    impl FactorAdmissionEvidence for Admission {
        fn release_id(&self) -> &FactorReleaseId {
            &self.release_id
        }
        fn value_id(&self) -> &str {
            "value"
        }
        fn performance_id(&self) -> Option<&str> {
            Some("performance")
        }
        fn family_id(&self) -> &str {
            "family"
        }
        fn policy_id(&self) -> &str {
            "policy"
        }
        fn cohort_id(&self) -> &str {
            "cohort"
        }
        fn attempt_id(&self) -> &str {
            "attempt"
        }
        fn multiple_testing_fingerprint(&self) -> &str {
            "multiple-testing"
        }
        fn oos_ledger_fingerprint(&self) -> &str {
            "oos-ledger"
        }
        fn is_selected(&self) -> bool {
            true
        }
        fn has_fresh_oos(&self) -> bool {
            true
        }
        fn observed_effect(&self) -> Option<f64> {
            Some(0.02)
        }
        fn minimum_effect(&self) -> f64 {
            0.01
        }
        fn meets_minimum_effect(&self) -> bool {
            true
        }
        fn has_adequate_power(&self) -> bool {
            true
        }
    }

    impl CommittedFactorAdmissionEvidence for Admission {
        fn warehouse_batch_id(&self) -> &str {
            "batch"
        }
        fn decision_event_id(&self) -> &str {
            "decision"
        }
        fn recorded_decision(&self) -> FactorAdmissionDisposition {
            FactorAdmissionDisposition::Register
        }
        fn lifecycle(&self) -> FactorLifecycle {
            FactorLifecycle::Registered
        }
        fn freshness(&self) -> FactorFreshness {
            FactorFreshness::Valid
        }
        fn is_committed(&self) -> bool {
            true
        }
    }

    #[test]
    fn factor_registry_reserve_complete_input_inactive() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        let reservation = registry
            .reserve(
                FactorReservationInput {
                    candidate: candidate(&input, "alpha"),
                    release: input.clone(),
                },
                &operators,
            )
            .unwrap();
        assert_eq!(
            registry.lifecycle(&reservation.release_id),
            Some(FactorLifecycle::Candidate)
        );
        assert!(
            registry
                .resolve_active_for(&reservation.release_id, &scope(&input))
                .is_err()
        );
        assert!(
            registry
                .resolve_for_evaluation(reservation.local_factor_id.as_u64())
                .is_some()
        );
    }

    #[test]
    fn factor_registry_restart_stable_release_new_local_handle() {
        let graph = DependencyGraph::new();
        let (input, operators) = release_input("top4000");
        let mut first = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let first_id = first.reserve_stable(input.clone(), &operators).unwrap();

        let mut restarted = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (legacy, _) = release_input("legacy-space");
        let mut legacy_evidence = gate();
        legacy_evidence.dependency_data.clear();
        restarted
            .register(legacy.contract, &legacy_evidence)
            .unwrap();
        let second_id = restarted.reserve_stable(input.clone(), &operators).unwrap();
        assert_ne!(first_id, second_id);
        assert_eq!(
            restarted.release(&input.release.id).unwrap().id,
            input.release.id
        );
    }

    #[test]
    fn factor_registry_release_predecessor_contiguous_no_fork() {
        let graph = DependencyGraph::new();
        let (initial, operators) = release_input("top4000");
        let second = successor(&initial, crate::RevisionReason::ImplementationChange, 2);
        let skipped = successor(&initial, crate::RevisionReason::ImplementationChange, 99);
        let fork = successor(&initial, crate::RevisionReason::UpstreamDataChange, 2);

        let mut missing = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        assert!(missing.reserve_stable(second.clone(), &operators).is_err());

        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        registry
            .reserve_stable(initial.clone(), &operators)
            .unwrap();
        assert!(registry.reserve_stable(skipped, &operators).is_err());
        registry.reserve_stable(second, &operators).unwrap();
        assert!(registry.reserve_stable(fork, &operators).is_err());
    }

    #[test]
    fn factor_registry_restore_admitted_scoped_universe() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        let admission = Admission {
            release_id: input.release.id.clone(),
        };
        let restored = registry
            .restore_admitted(&[(input.clone(), admission)], &operators)
            .unwrap();
        assert_eq!(restored.len(), 1);
        let handle = registry
            .resolve_active_for(&input.release.id, &scope(&input))
            .unwrap();
        assert_eq!(handle.local_factor_id(), &restored[0].1);
    }

    #[test]
    fn factor_registry_restore_rejects_duplicate_release_before_mutation() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        let release_id = input.release.id.clone();
        let result = registry.restore_admitted(
            &[
                (
                    input.clone(),
                    Admission {
                        release_id: release_id.clone(),
                    },
                ),
                (
                    input,
                    Admission {
                        release_id: release_id.clone(),
                    },
                ),
            ],
            &operators,
        );
        assert!(matches!(
            result,
            Err(FactorError::ContractViolation { detail })
                if detail.contains("duplicate factor release")
        ));
        assert!(registry.release(&release_id).is_none());
        assert!(registry.lifecycle(&release_id).is_none());
        assert!(registry.active.is_empty());
    }

    #[test]
    fn factor_registry_restore_late_failure_is_atomic() {
        let graph = DependencyGraph::new();
        let (initial, operators) = release_input("top4000");
        let existing = successor(&initial, crate::RevisionReason::ImplementationChange, 2);
        let (new_release, _) = release_input("hs300");
        let mut registry = FactorRegistry::new(&graph, &operators);
        registry
            .reserve_stable(initial, &operators)
            .expect("initial predecessor must reserve");
        registry
            .reserve_stable(existing.clone(), &operators)
            .expect("existing successor must reserve");

        // Model a persisted-registry consistency fault that is discovered only
        // when the second ordered restore item resolves its local mapping.
        registry.stable_local.remove(&existing.release.id);
        let before_by_id = registry.by_id.clone();
        let before_live_ids = registry.live_ids.clone();
        let before_stable_inputs = registry.stable_inputs.clone();
        let before_stable_local = registry.stable_local.clone();
        let before_successors = registry.successor_by_predecessor.clone();
        let before_active = registry.active.clone();
        let before_state = registry.state.clone();
        let before_next_id = registry.next_id;

        let result = registry.restore_admitted(
            &[
                (
                    new_release.clone(),
                    Admission {
                        release_id: new_release.release.id.clone(),
                    },
                ),
                (
                    existing.clone(),
                    Admission {
                        release_id: existing.release.id.clone(),
                    },
                ),
            ],
            &operators,
        );
        assert!(matches!(
            result,
            Err(FactorError::ContractViolation { detail })
                if detail.contains("stable factor local mapping is missing")
        ));
        assert_eq!(registry.by_id, before_by_id);
        assert_eq!(registry.live_ids, before_live_ids);
        assert_eq!(registry.stable_inputs, before_stable_inputs);
        assert_eq!(registry.stable_local, before_stable_local);
        assert_eq!(registry.successor_by_predecessor, before_successors);
        assert_eq!(registry.active, before_active);
        assert_eq!(registry.state, before_state);
        assert_eq!(registry.next_id, before_next_id);
        assert!(!registry.stable_inputs.contains_key(&new_release.release.id));
    }

    #[test]
    fn factor_registry_raw_compatibility_registry_must_match_snapshot() {
        let graph = DependencyGraph::new();
        let (input, operators) = release_input("top4000");
        let mut alternate = operators.clone();
        let mut unused = alternate
            .resolve("abs")
            .expect("platform abs contract")
            .clone();
        unused.id = OperatorId::from_name("unused_custom_operator");
        unused.aliases.clear();
        alternate
            .register(unused)
            .expect("valid declared-only custom operator");
        assert!(!operators.exact_snapshot_matches(&alternate));

        let mut stable_registry = FactorRegistry::new(&graph, &operators);
        let stable_error = stable_registry
            .reserve_stable(input.clone(), &alternate)
            .expect_err("foreign compatibility registry must reject before reserve");
        assert!(matches!(
            stable_error,
            FactorError::ContractViolation { detail }
                if detail.contains("does not exactly match")
        ));
        assert!(stable_registry.stable_inputs.is_empty());
        assert!(stable_registry.by_id.is_empty());
        assert_eq!(stable_registry.next_id, 1);

        let mut reservation_registry = FactorRegistry::new(&graph, &operators);
        let reservation_error = reservation_registry
            .reserve(
                FactorReservationInput {
                    candidate: candidate(&input, "alpha"),
                    release: input.clone(),
                },
                &alternate,
            )
            .expect_err("foreign compatibility registry must reject before candidate reserve");
        assert!(matches!(
            reservation_error,
            FactorError::ContractViolation { detail }
                if detail.contains("does not exactly match")
        ));
        assert!(reservation_registry.candidates.is_empty());
        assert!(reservation_registry.stable_inputs.is_empty());
        assert_eq!(reservation_registry.next_id, 1);

        let mut restore_registry = FactorRegistry::new(&graph, &operators);
        let release_id = input.release.id.clone();
        let restore_error = restore_registry
            .restore_admitted(&[(input, Admission { release_id })], &alternate)
            .expect_err("foreign compatibility registry must reject before restore");
        assert!(matches!(
            restore_error,
            FactorError::ContractViolation { detail }
                if detail.contains("does not exactly match")
        ));
        assert!(restore_registry.stable_inputs.is_empty());
        assert!(restore_registry.active.is_empty());
        assert_eq!(restore_registry.next_id, 1);
    }

    #[test]
    fn factor_warehouse_synthesize_scoped_handles_no_bare_id() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        registry
            .restore_admitted(
                &[(
                    input.clone(),
                    Admission {
                        release_id: input.release.id.clone(),
                    },
                )],
                &operators,
            )
            .unwrap();
        let handle = registry
            .resolve_active_for(&input.release.id, &scope(&input))
            .unwrap();
        assert_eq!(handle.release_id(), &input.release.id);
        assert!(
            registry
                .resolve_active_for(&input.release.id, &scope(&input))
                .is_ok()
        );
    }

    fn strat_inputs(release_ids: &[FactorReleaseId]) -> Vec<String> {
        let method =
            crate::strat::SynthesisMethod::Builtin(crate::strat::BuiltinMethod::EqualWeight);
        let mapping = crate::strat::SignalMapping::new(
            crate::strat::MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            crate::strat::SignConvention::AsIs,
        );
        vec![
            serde_json::to_string(release_ids).unwrap(),
            serde_json::to_string(&method).unwrap(),
            serde_json::to_string(&mapping).unwrap(),
        ]
    }

    #[test]
    fn factor_warehouse_synthesize_release_ids_restart_stable() {
        let graph = DependencyGraph::new();
        let (input, operators) = release_input("top4000");
        let admission = || Admission {
            release_id: input.release.id.clone(),
        };
        let mut first = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        first
            .restore_admitted(&[(input.clone(), admission())], &operators)
            .unwrap();
        let expected = crate::lab::run_strat(
            &strat_inputs(std::slice::from_ref(&input.release.id)),
            &first,
        )
        .unwrap();

        let mut restarted = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (legacy, _) = release_input("legacy-space");
        let mut legacy_evidence = gate();
        legacy_evidence.dependency_data.clear();
        restarted
            .register(legacy.contract, &legacy_evidence)
            .unwrap();
        restarted
            .restore_admitted(&[(input.clone(), admission())], &operators)
            .unwrap();
        let observed = crate::lab::run_strat(
            &strat_inputs(std::slice::from_ref(&input.release.id)),
            &restarted,
        )
        .unwrap();
        assert_eq!(observed, expected);
        assert!(observed.contains(input.release.id.as_str()));
    }

    #[test]
    fn factor_warehouse_synthesize_mixed_universe_rejected() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (first, operators) = release_input("top4000");
        let (second, _) = release_input("hs300");
        registry
            .restore_admitted(
                &[
                    (
                        first.clone(),
                        Admission {
                            release_id: first.release.id.clone(),
                        },
                    ),
                    (
                        second.clone(),
                        Admission {
                            release_id: second.release.id.clone(),
                        },
                    ),
                ],
                &operators,
            )
            .unwrap();
        let error = crate::lab::run_strat(
            &strat_inputs(&[first.release.id, second.release.id]),
            &registry,
        )
        .expect_err("mixed-universe synthesis must reject before producing a record");
        assert!(format!("{error:?}").contains("share one market, universe, and frequency"));
    }

    #[test]
    fn factor_registry_candidate_alias_does_not_duplicate_reserve() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        let first = registry
            .reserve(
                FactorReservationInput {
                    release: input.clone(),
                    candidate: candidate(&input, "alpha"),
                },
                &operators,
            )
            .unwrap();
        let second = registry
            .reserve(
                FactorReservationInput {
                    release: input.clone(),
                    candidate: candidate(&input, "alpha alias"),
                },
                &operators,
            )
            .unwrap();
        assert_eq!(first.local_factor_id, second.local_factor_id);
        assert_eq!(registry.stable_inputs.len(), 1);
        assert_eq!(registry.candidates.len(), 2);
    }

    #[test]
    fn factor_registry_candidate_collision_rejects_before_release_mutation() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        let (foreign, _) = release_input("hs300");
        let candidate = candidate(&input, "alpha");
        registry
            .candidates
            .insert(candidate.id.clone(), foreign.release.id);

        let result = registry.reserve(
            FactorReservationInput {
                release: input.clone(),
                candidate,
            },
            &operators,
        );
        assert!(matches!(
            result,
            Err(FactorError::ContractViolation { detail })
                if detail == "candidate id collision"
        ));
        assert!(registry.release(&input.release.id).is_none());
        assert!(registry.lifecycle(&input.release.id).is_none());
        assert!(registry.stable_inputs.is_empty());
        assert!(registry.by_id.is_empty());
        assert_eq!(registry.next_id, 1);
    }

    #[test]
    fn factor_registry_cross_universe_active_use_rejected() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("universe-one");
        registry
            .restore_admitted(
                &[(
                    input.clone(),
                    Admission {
                        release_id: input.release.id.clone(),
                    },
                )],
                &operators,
            )
            .unwrap();
        let (other, _) = release_input("universe-two");
        assert!(
            registry
                .resolve_active_for(&input.release.id, &scope(&other))
                .is_err()
        );
    }

    #[test]
    fn factor_registry_same_definition_new_universe_is_candidate() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (left, operators) = release_input("universe-one");
        let (right, _) = release_input("universe-two");
        assert_eq!(left.definition.id, right.definition.id);
        assert_ne!(left.release.id, right.release.id);
        registry.reserve_stable(left, &operators).unwrap();
        registry.reserve_stable(right.clone(), &operators).unwrap();
        assert_eq!(
            registry.lifecycle(&right.release.id),
            Some(FactorLifecycle::Candidate)
        );
    }

    #[test]
    fn factor_registry_same_resolved_universe_alias_use_allowed() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        registry
            .reserve(
                FactorReservationInput {
                    release: input.clone(),
                    candidate: candidate(&input, "alpha"),
                },
                &operators,
            )
            .unwrap();
        registry
            .reserve(
                FactorReservationInput {
                    release: input.clone(),
                    candidate: candidate(&input, "alias"),
                },
                &operators,
            )
            .unwrap();
        registry
            .admit(
                &input.release,
                &Admission {
                    release_id: input.release.id.clone(),
                },
            )
            .unwrap();
        assert!(
            registry
                .resolve_active_for(&input.release.id, &scope(&input))
                .is_ok()
        );
    }

    #[test]
    fn factor_registry_unscoped_active_resolvers_absent() {
        let graph = DependencyGraph::new();
        let mut registry = FactorRegistry::new(&graph, &OperatorRegistry::platform());
        let (input, operators) = release_input("top4000");
        let id = registry.reserve_stable(input.clone(), &operators).unwrap();
        assert!(registry.resolve_for_evaluation(id.as_u64()).is_some());
        assert!(
            registry
                .resolve_active_for(&input.release.id, &scope(&input))
                .is_err()
        );
    }
}

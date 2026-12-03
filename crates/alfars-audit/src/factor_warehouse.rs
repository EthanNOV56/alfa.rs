//! Append-only Phase Two factor decision events and exact replay.
//!
//! Audit owns event identity and transition validation. It consumes stable
//! Expr/Diag/Persistence carriers but does not recompute statistics, mutate
//! Expr's registry, or publish storage rows.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use alfars_core::contracts::diag_ids::{
    CohortId, FamilyAliasId, FamilyPolicyId, HypothesisAttemptId, HypothesisFamilyId,
};
use alfars_core::contracts::expr_ids::{
    FactorAdmissionRejection, FactorFreshness, FactorLifecycle, FactorReleaseId,
};
use alfars_persistence::{FactorValueId, PerformanceSnapshotId};

use super::AuditError;

const FORMAT_VERSION: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DecisionEventId(String);

impl DecisionEventId {
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn parse(value: impl Into<String>) -> Result<Self, AuditError> {
        let value = value.into();
        validate_sha256(&value)?;
        Ok(Self(value))
    }
}

impl fmt::Display for DecisionEventId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactorDecisionKind {
    Reserve,
    Register,
    Reject,
    MarkDue,
    Revalidate,
    ConfirmValid,
    ConfirmDue,
    Invalidate,
    Retire,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorDecisionEvent {
    pub format_version: u16,
    pub id: DecisionEventId,
    pub release_id: FactorReleaseId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub value_id: Option<FactorValueId>,
    pub performance_id: Option<PerformanceSnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase_one_incomplete_fingerprint: Option<String>,
    pub family_id: Option<HypothesisFamilyId>,
    pub policy_id: Option<FamilyPolicyId>,
    pub cohort_id: Option<CohortId>,
    pub attempt_id: Option<HypothesisAttemptId>,
    pub from_lifecycle: Option<FactorLifecycle>,
    pub to_lifecycle: FactorLifecycle,
    pub from_freshness: Option<FactorFreshness>,
    pub to_freshness: FactorFreshness,
    pub decision: FactorDecisionKind,
    pub admission_rejections: Vec<FactorAdmissionRejection>,
    pub evidence_fingerprints: Vec<String>,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct FactorDecisionInput {
    pub release_id: FactorReleaseId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub value_id: Option<FactorValueId>,
    pub performance_id: Option<PerformanceSnapshotId>,
    pub phase_one_incomplete_fingerprint: Option<String>,
    pub family_id: Option<HypothesisFamilyId>,
    pub policy_id: Option<FamilyPolicyId>,
    pub cohort_id: Option<CohortId>,
    pub attempt_id: Option<HypothesisAttemptId>,
    pub from_lifecycle: Option<FactorLifecycle>,
    pub to_lifecycle: FactorLifecycle,
    pub from_freshness: Option<FactorFreshness>,
    pub to_freshness: FactorFreshness,
    pub decision: FactorDecisionKind,
    pub admission_rejections: Vec<FactorAdmissionRejection>,
    pub evidence_fingerprints: Vec<String>,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
}

impl FactorDecisionEvent {
    pub fn issue(input: FactorDecisionInput) -> Result<Self, AuditError> {
        let mut event = Self {
            format_version: if input.phase_one_incomplete_fingerprint.is_some() {
                2
            } else {
                FORMAT_VERSION
            },
            id: DecisionEventId::parse(sha256_hex(b"uninitialized-factor-decision"))?,
            release_id: input.release_id,
            sequence: input.sequence,
            predecessor_event_id: input.predecessor_event_id,
            value_id: input.value_id,
            performance_id: input.performance_id,
            phase_one_incomplete_fingerprint: input.phase_one_incomplete_fingerprint,
            family_id: input.family_id,
            policy_id: input.policy_id,
            cohort_id: input.cohort_id,
            attempt_id: input.attempt_id,
            from_lifecycle: input.from_lifecycle,
            to_lifecycle: input.to_lifecycle,
            from_freshness: input.from_freshness,
            to_freshness: input.to_freshness,
            decision: input.decision,
            admission_rejections: input.admission_rejections,
            evidence_fingerprints: input.evidence_fingerprints,
            actor: input.actor,
            reason: input.reason,
            at_micros: input.at_micros,
            deterministic_fingerprint: String::new(),
        };
        event.id = event.computed_id()?;
        event.deterministic_fingerprint = event.computed_fingerprint();
        event.validate()?;
        Ok(event)
    }

    pub fn validate(&self) -> Result<(), AuditError> {
        if !matches!(self.format_version, 1 | 2)
            || self.sequence == 0
            || self.at_micros == 0
            || self.from_lifecycle.is_some() != self.from_freshness.is_some()
        {
            return Err(AuditError::ValidationFailed);
        }
        validate_text(&self.actor)?;
        validate_text(&self.reason)?;
        validate_rejections(&self.admission_rejections, self.decision)?;
        validate_evidence_fingerprints(
            &self.evidence_fingerprints,
            self.decision,
            if self.format_version == 2 { 9 } else { 8 },
        )?;
        validate_event_shape(self)?;
        if self.id != self.computed_id()?
            || self.deterministic_fingerprint != self.computed_fingerprint()
        {
            return Err(AuditError::ValidationFailed);
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, AuditError> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| AuditError::Internal(error.to_string()))
    }

    pub fn decode_canonical(payload: &[u8]) -> Result<Self, AuditError> {
        let event: Self = serde_json::from_slice(payload)
            .map_err(|error| AuditError::Internal(error.to_string()))?;
        event.validate()?;
        if event.encode_canonical()?.as_slice() != payload {
            return Err(AuditError::ValidationFailed);
        }
        Ok(event)
    }

    fn computed_id(&self) -> Result<DecisionEventId, AuditError> {
        let mut out = Canonical::domain(b"alfars.factor-decision-event\0");
        encode_factor_event(self, &mut out);
        DecisionEventId::parse(out.finish())
    }

    fn computed_fingerprint(&self) -> String {
        let mut out = Canonical::domain(b"alfars.factor-decision-event-payload\0");
        out.string(self.id.as_str());
        encode_factor_event(self, &mut out);
        out.finish()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FamilyDecisionKind {
    Create,
    AddAlias,
    RevisePolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyDecisionEvent {
    pub format_version: u16,
    pub id: DecisionEventId,
    pub family_id: HypothesisFamilyId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub alias_id: Option<FamilyAliasId>,
    pub prior_policy_id: Option<FamilyPolicyId>,
    pub policy_id: FamilyPolicyId,
    pub decision: FamilyDecisionKind,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
    pub deterministic_fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct FamilyDecisionInput {
    pub family_id: HypothesisFamilyId,
    pub sequence: u64,
    pub predecessor_event_id: Option<DecisionEventId>,
    pub alias_id: Option<FamilyAliasId>,
    pub prior_policy_id: Option<FamilyPolicyId>,
    pub policy_id: FamilyPolicyId,
    pub decision: FamilyDecisionKind,
    pub actor: String,
    pub reason: String,
    pub at_micros: u64,
}

impl FamilyDecisionEvent {
    pub fn issue(input: FamilyDecisionInput) -> Result<Self, AuditError> {
        let mut event = Self {
            format_version: FORMAT_VERSION,
            id: DecisionEventId::parse(sha256_hex(b"uninitialized-family-decision"))?,
            family_id: input.family_id,
            sequence: input.sequence,
            predecessor_event_id: input.predecessor_event_id,
            alias_id: input.alias_id,
            prior_policy_id: input.prior_policy_id,
            policy_id: input.policy_id,
            decision: input.decision,
            actor: input.actor,
            reason: input.reason,
            at_micros: input.at_micros,
            deterministic_fingerprint: String::new(),
        };
        event.id = event.computed_id()?;
        event.deterministic_fingerprint = event.computed_fingerprint();
        event.validate()?;
        Ok(event)
    }

    pub fn validate(&self) -> Result<(), AuditError> {
        if self.format_version != FORMAT_VERSION || self.sequence == 0 || self.at_micros == 0 {
            return Err(AuditError::ValidationFailed);
        }
        validate_text(&self.actor)?;
        validate_text(&self.reason)?;
        match self.decision {
            FamilyDecisionKind::Create => {
                if self.sequence != 1
                    || self.predecessor_event_id.is_some()
                    || self.alias_id.is_some()
                    || self.prior_policy_id.is_some()
                {
                    return Err(AuditError::ValidationFailed);
                }
            }
            FamilyDecisionKind::AddAlias => {
                if self.sequence <= 1
                    || self.predecessor_event_id.is_none()
                    || self.alias_id.is_none()
                    || self.prior_policy_id.as_ref() != Some(&self.policy_id)
                {
                    return Err(AuditError::ValidationFailed);
                }
            }
            FamilyDecisionKind::RevisePolicy => {
                if self.sequence <= 1
                    || self.predecessor_event_id.is_none()
                    || self.alias_id.is_some()
                    || self.prior_policy_id.is_none()
                    || self.prior_policy_id.as_ref() == Some(&self.policy_id)
                {
                    return Err(AuditError::ValidationFailed);
                }
            }
        }
        if self.id != self.computed_id()?
            || self.deterministic_fingerprint != self.computed_fingerprint()
        {
            return Err(AuditError::ValidationFailed);
        }
        Ok(())
    }

    pub fn encode_canonical(&self) -> Result<Vec<u8>, AuditError> {
        self.validate()?;
        serde_json::to_vec(self).map_err(|error| AuditError::Internal(error.to_string()))
    }

    pub fn decode_canonical(payload: &[u8]) -> Result<Self, AuditError> {
        let event: Self = serde_json::from_slice(payload)
            .map_err(|error| AuditError::Internal(error.to_string()))?;
        event.validate()?;
        if event.encode_canonical()?.as_slice() != payload {
            return Err(AuditError::ValidationFailed);
        }
        Ok(event)
    }

    fn computed_id(&self) -> Result<DecisionEventId, AuditError> {
        let mut out = Canonical::domain(b"alfars.family-decision-event\0");
        encode_family_event(self, &mut out);
        DecisionEventId::parse(out.finish())
    }

    fn computed_fingerprint(&self) -> String {
        let mut out = Canonical::domain(b"alfars.family-decision-event-payload\0");
        out.string(self.id.as_str());
        encode_family_event(self, &mut out);
        out.finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FactorCurrentState {
    pub release_id: FactorReleaseId,
    pub lifecycle: Option<FactorLifecycle>,
    pub freshness: Option<FactorFreshness>,
    pub current_admission_attempt_id: Option<HypothesisAttemptId>,
    pub last_event_id: DecisionEventId,
}

pub fn replay_factor_decisions(
    events: &[FactorDecisionEvent],
) -> Result<Vec<FactorCurrentState>, AuditError> {
    let mut unique = BTreeMap::<DecisionEventId, FactorDecisionEvent>::new();
    for event in events {
        event.validate()?;
        match unique.get(&event.id) {
            Some(existing) if existing != event => return Err(AuditError::ValidationFailed),
            Some(_) => {}
            None => {
                unique.insert(event.id.clone(), event.clone());
            }
        }
    }
    let mut grouped = BTreeMap::<FactorReleaseId, Vec<FactorDecisionEvent>>::new();
    for event in unique.into_values() {
        grouped
            .entry(event.release_id.clone())
            .or_default()
            .push(event);
    }
    let mut states = Vec::new();
    states
        .try_reserve(grouped.len())
        .map_err(|_| AuditError::Internal("factor decision replay allocation failed".into()))?;
    for (release_id, mut chain) in grouped {
        chain.sort_unstable_by(|left, right| {
            left.sequence
                .cmp(&right.sequence)
                .then_with(|| left.id.cmp(&right.id))
        });
        let mut state: Option<FactorCurrentState> = None;
        let mut prior_at = None;
        for (index, event) in chain.iter().enumerate() {
            let expected_sequence = u64::try_from(index)
                .map_err(|_| AuditError::ValidationFailed)?
                .checked_add(1)
                .ok_or(AuditError::ValidationFailed)?;
            if event.sequence != expected_sequence
                || event.release_id != release_id
                || prior_at.is_some_and(|at| event.at_micros < at)
                || event.predecessor_event_id.as_ref()
                    != state.as_ref().map(|current| &current.last_event_id)
                || event.from_lifecycle != state.as_ref().and_then(|current| current.lifecycle)
                || event.from_freshness != state.as_ref().and_then(|current| current.freshness)
            {
                return Err(AuditError::ValidationFailed);
            }
            state = Some(apply_factor_transition(state.as_ref(), event));
            prior_at = Some(event.at_micros);
        }
        states.push(state.ok_or(AuditError::ValidationFailed)?);
    }
    Ok(states)
}

pub fn replay_family_decisions(
    events: &[FamilyDecisionEvent],
) -> Result<Vec<(HypothesisFamilyId, FamilyPolicyId)>, AuditError> {
    let mut unique = BTreeMap::<DecisionEventId, FamilyDecisionEvent>::new();
    for event in events {
        event.validate()?;
        match unique.get(&event.id) {
            Some(existing) if existing != event => return Err(AuditError::ValidationFailed),
            Some(_) => {}
            None => {
                unique.insert(event.id.clone(), event.clone());
            }
        }
    }
    let mut grouped = BTreeMap::<HypothesisFamilyId, Vec<FamilyDecisionEvent>>::new();
    for event in unique.into_values() {
        grouped
            .entry(event.family_id.clone())
            .or_default()
            .push(event);
    }
    let mut result = Vec::new();
    result
        .try_reserve(grouped.len())
        .map_err(|_| AuditError::Internal("family decision replay allocation failed".into()))?;
    for (family_id, mut chain) in grouped {
        chain.sort_unstable_by(|left, right| {
            left.sequence
                .cmp(&right.sequence)
                .then_with(|| left.id.cmp(&right.id))
        });
        let mut current_policy = None;
        let mut prior_event = None;
        let mut prior_at = None;
        for (index, event) in chain.iter().enumerate() {
            let expected_sequence = u64::try_from(index)
                .map_err(|_| AuditError::ValidationFailed)?
                .checked_add(1)
                .ok_or(AuditError::ValidationFailed)?;
            if event.sequence != expected_sequence
                || event.family_id != family_id
                || event.predecessor_event_id.as_ref() != prior_event.as_ref()
                || prior_at.is_some_and(|at| event.at_micros < at)
            {
                return Err(AuditError::ValidationFailed);
            }
            match event.decision {
                FamilyDecisionKind::Create => {
                    if current_policy.is_some() {
                        return Err(AuditError::ValidationFailed);
                    }
                    current_policy = Some(event.policy_id.clone());
                }
                FamilyDecisionKind::AddAlias => {
                    if current_policy.as_ref() != Some(&event.policy_id)
                        || event.prior_policy_id.as_ref() != current_policy.as_ref()
                    {
                        return Err(AuditError::ValidationFailed);
                    }
                }
                FamilyDecisionKind::RevisePolicy => {
                    if event.prior_policy_id.as_ref() != current_policy.as_ref() {
                        return Err(AuditError::ValidationFailed);
                    }
                    current_policy = Some(event.policy_id.clone());
                }
            }
            prior_event = Some(event.id.clone());
            prior_at = Some(event.at_micros);
        }
        result.push((
            family_id,
            current_policy.ok_or(AuditError::ValidationFailed)?,
        ));
    }
    Ok(result)
}

fn apply_factor_transition(
    prior: Option<&FactorCurrentState>,
    event: &FactorDecisionEvent,
) -> FactorCurrentState {
    let prior_attempt = prior.and_then(|state| state.current_admission_attempt_id.clone());
    let current_attempt = match event.decision {
        FactorDecisionKind::Register
        | FactorDecisionKind::Revalidate
        | FactorDecisionKind::ConfirmValid
        | FactorDecisionKind::ConfirmDue => event.attempt_id.clone(),
        FactorDecisionKind::Reserve | FactorDecisionKind::Reject => None,
        FactorDecisionKind::MarkDue
        | FactorDecisionKind::Invalidate
        | FactorDecisionKind::Retire => prior_attempt,
    };
    FactorCurrentState {
        release_id: event.release_id.clone(),
        lifecycle: Some(event.to_lifecycle),
        freshness: Some(event.to_freshness),
        current_admission_attempt_id: current_attempt,
        last_event_id: event.id.clone(),
    }
}

fn validate_event_shape(event: &FactorDecisionEvent) -> Result<(), AuditError> {
    let incomplete = match (
        event.format_version,
        &event.phase_one_incomplete_fingerprint,
    ) {
        (1, None) => false,
        (2, Some(fingerprint))
            if event.decision == FactorDecisionKind::Reject
                && event.performance_id.is_none()
                && event.cohort_id.is_some()
                && event.evidence_fingerprints.contains(fingerprint) =>
        {
            validate_sha256(fingerprint)?;
            true
        }
        _ => return Err(AuditError::ValidationFailed),
    };
    let prior = (event.from_lifecycle, event.from_freshness);
    let next = (event.to_lifecycle, event.to_freshness);
    let valid = match event.decision {
        FactorDecisionKind::Reserve => {
            prior == (None, None)
                && next == (FactorLifecycle::Candidate, FactorFreshness::Valid)
                && event.sequence == 1
                && event.predecessor_event_id.is_none()
        }
        FactorDecisionKind::Register => {
            prior
                == (
                    Some(FactorLifecycle::Candidate),
                    Some(FactorFreshness::Valid),
                )
                && next == (FactorLifecycle::Registered, FactorFreshness::Valid)
        }
        FactorDecisionKind::Reject => {
            prior
                == (
                    Some(FactorLifecycle::Candidate),
                    Some(FactorFreshness::Valid),
                )
                && next == (FactorLifecycle::Rejected, FactorFreshness::Valid)
        }
        FactorDecisionKind::MarkDue => {
            prior
                == (
                    Some(FactorLifecycle::Registered),
                    Some(FactorFreshness::Valid),
                )
                && next == (FactorLifecycle::Registered, FactorFreshness::Due)
        }
        FactorDecisionKind::Revalidate => {
            prior
                == (
                    Some(FactorLifecycle::Registered),
                    Some(FactorFreshness::Due),
                )
                && next == (FactorLifecycle::Registered, FactorFreshness::Valid)
        }
        FactorDecisionKind::ConfirmValid => {
            prior
                == (
                    Some(FactorLifecycle::Registered),
                    Some(FactorFreshness::Valid),
                )
                && next == (FactorLifecycle::Registered, FactorFreshness::Valid)
        }
        FactorDecisionKind::ConfirmDue => {
            prior
                == (
                    Some(FactorLifecycle::Registered),
                    Some(FactorFreshness::Due),
                )
                && next == (FactorLifecycle::Registered, FactorFreshness::Due)
        }
        FactorDecisionKind::Invalidate => {
            matches!(
                prior,
                (
                    Some(FactorLifecycle::Candidate | FactorLifecycle::Registered),
                    Some(FactorFreshness::Valid | FactorFreshness::Due)
                )
            ) && next == (FactorLifecycle::Invalidated, FactorFreshness::Invalid)
        }
        FactorDecisionKind::Retire => {
            matches!(
                prior,
                (
                    Some(FactorLifecycle::Registered),
                    Some(FactorFreshness::Valid | FactorFreshness::Due)
                )
            ) && event.to_lifecycle == FactorLifecycle::Retired
                && event.from_freshness == Some(event.to_freshness)
        }
    };
    if !valid {
        return Err(AuditError::ValidationFailed);
    }
    let admission_evidence = event.value_id.is_some()
        && (event.performance_id.is_some() || incomplete)
        && event.family_id.is_some()
        && event.policy_id.is_some()
        && event.attempt_id.is_some();
    match event.decision {
        FactorDecisionKind::Register
        | FactorDecisionKind::Reject
        | FactorDecisionKind::MarkDue
        | FactorDecisionKind::Revalidate
        | FactorDecisionKind::ConfirmValid
        | FactorDecisionKind::ConfirmDue
            if !admission_evidence =>
        {
            Err(AuditError::ValidationFailed)
        }
        _ => Ok(()),
    }
}

fn validate_rejections(
    rejections: &[FactorAdmissionRejection],
    decision: FactorDecisionKind,
) -> Result<(), AuditError> {
    if (decision == FactorDecisionKind::Reject) != !rejections.is_empty() {
        return Err(AuditError::ValidationFailed);
    }
    let mut prior = None;
    for rejection in rejections {
        let rank = rejection_rank(*rejection);
        if prior.is_some_and(|value| rank <= value) {
            return Err(AuditError::ValidationFailed);
        }
        prior = Some(rank);
    }
    Ok(())
}

fn validate_evidence_fingerprints(
    fingerprints: &[String],
    decision: FactorDecisionKind,
    maximum: usize,
) -> Result<(), AuditError> {
    if (decision != FactorDecisionKind::Reserve) != !fingerprints.is_empty()
        || fingerprints.len() > maximum
    {
        return Err(AuditError::ValidationFailed);
    }
    let mut seen = BTreeSet::new();
    for fingerprint in fingerprints {
        validate_sha256(fingerprint)?;
        if !seen.insert(fingerprint) {
            return Err(AuditError::ValidationFailed);
        }
    }
    Ok(())
}

fn encode_factor_event(event: &FactorDecisionEvent, out: &mut Canonical) {
    out.u16(event.format_version);
    out.string(event.release_id.as_str());
    out.u64(event.sequence);
    out.option_string(
        event
            .predecessor_event_id
            .as_ref()
            .map(DecisionEventId::as_str),
    );
    out.option_string(event.value_id.as_ref().map(FactorValueId::as_str));
    out.option_string(
        event
            .performance_id
            .as_ref()
            .map(PerformanceSnapshotId::as_str),
    );
    out.option_string(event.family_id.as_ref().map(HypothesisFamilyId::as_str));
    out.option_string(event.policy_id.as_ref().map(FamilyPolicyId::as_str));
    out.option_string(event.cohort_id.as_ref().map(CohortId::as_str));
    out.option_string(event.attempt_id.as_ref().map(HypothesisAttemptId::as_str));
    out.option_u16(event.from_lifecycle.map(lifecycle_tag));
    out.u16(lifecycle_tag(event.to_lifecycle));
    out.option_u16(event.from_freshness.map(freshness_tag));
    out.u16(freshness_tag(event.to_freshness));
    out.u16(decision_tag(event.decision));
    out.u64(u64::try_from(event.admission_rejections.len()).unwrap_or(u64::MAX));
    for rejection in &event.admission_rejections {
        out.u16(rejection_rank(*rejection));
    }
    out.strings(&event.evidence_fingerprints);
    out.string(&event.actor);
    out.string(&event.reason);
    out.u64(event.at_micros);
    if event.format_version == 2 {
        out.option_string(event.phase_one_incomplete_fingerprint.as_deref());
    }
}

fn encode_family_event(event: &FamilyDecisionEvent, out: &mut Canonical) {
    out.u16(event.format_version);
    out.string(event.family_id.as_str());
    out.u64(event.sequence);
    out.option_string(
        event
            .predecessor_event_id
            .as_ref()
            .map(DecisionEventId::as_str),
    );
    out.option_string(event.alias_id.as_ref().map(FamilyAliasId::as_str));
    out.option_string(event.prior_policy_id.as_ref().map(FamilyPolicyId::as_str));
    out.string(event.policy_id.as_str());
    out.u16(family_decision_tag(event.decision));
    out.string(&event.actor);
    out.string(&event.reason);
    out.u64(event.at_micros);
}

fn lifecycle_tag(value: FactorLifecycle) -> u16 {
    match value {
        FactorLifecycle::Sandbox => 0,
        FactorLifecycle::Candidate => 1,
        FactorLifecycle::Registered => 2,
        FactorLifecycle::Rejected => 3,
        FactorLifecycle::Retired => 4,
        FactorLifecycle::Invalidated => 5,
    }
}

fn freshness_tag(value: FactorFreshness) -> u16 {
    match value {
        FactorFreshness::Valid => 1,
        FactorFreshness::Due => 2,
        FactorFreshness::Invalid => 3,
    }
}

fn decision_tag(value: FactorDecisionKind) -> u16 {
    match value {
        FactorDecisionKind::Reserve => 1,
        FactorDecisionKind::Register => 2,
        FactorDecisionKind::Reject => 3,
        FactorDecisionKind::MarkDue => 4,
        FactorDecisionKind::Revalidate => 5,
        FactorDecisionKind::ConfirmValid => 6,
        FactorDecisionKind::ConfirmDue => 7,
        FactorDecisionKind::Invalidate => 8,
        FactorDecisionKind::Retire => 9,
    }
}

fn family_decision_tag(value: FamilyDecisionKind) -> u16 {
    match value {
        FamilyDecisionKind::Create => 1,
        FamilyDecisionKind::AddAlias => 2,
        FamilyDecisionKind::RevisePolicy => 3,
    }
}

fn rejection_rank(value: FactorAdmissionRejection) -> u16 {
    match value {
        FactorAdmissionRejection::MultipleTestingNotSelected => 1,
        FactorAdmissionRejection::HoldoutNotFresh => 2,
        FactorAdmissionRejection::MinimumEffectNotMet => 3,
        FactorAdmissionRejection::PowerNotAdequate => 4,
    }
}

fn validate_text(value: &str) -> Result<(), AuditError> {
    if value.is_empty() || value.trim() != value || value.chars().any(char::is_control) {
        Err(AuditError::ValidationFailed)
    } else {
        Ok(())
    }
}

fn validate_sha256(value: &str) -> Result<(), AuditError> {
    if value.len() == 64
        && value
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
    {
        Ok(())
    } else {
        Err(AuditError::ValidationFailed)
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Canonical(Vec<u8>);

impl Canonical {
    fn domain(domain: &[u8]) -> Self {
        Self(domain.to_vec())
    }

    fn u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_be_bytes());
    }

    fn string(&mut self, value: &str) {
        self.u64(u64::try_from(value.len()).unwrap_or(u64::MAX));
        self.0.extend_from_slice(value.as_bytes());
    }

    fn strings(&mut self, values: &[String]) {
        self.u64(u64::try_from(values.len()).unwrap_or(u64::MAX));
        for value in values {
            self.string(value);
        }
    }

    fn option_string(&mut self, value: Option<&str>) {
        match value {
            Some(value) => {
                self.0.push(1);
                self.string(value);
            }
            None => self.0.push(0),
        }
    }

    fn option_u16(&mut self, value: Option<u16>) {
        match value {
            Some(value) => {
                self.0.push(1);
                self.u16(value);
            }
            None => self.0.push(0),
        }
    }

    fn finish(self) -> String {
        sha256_hex(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(label: &str) -> String {
        sha256_hex(label.as_bytes())
    }

    fn release(label: &str) -> FactorReleaseId {
        FactorReleaseId::parse(hex(label)).expect("release")
    }

    fn value(label: &str) -> FactorValueId {
        FactorValueId::parse(hex(label)).expect("value")
    }

    fn performance(label: &str) -> PerformanceSnapshotId {
        PerformanceSnapshotId::parse(hex(label)).expect("performance")
    }

    fn family(label: &str) -> HypothesisFamilyId {
        HypothesisFamilyId::parse(hex(label)).expect("family")
    }

    fn policy(label: &str) -> FamilyPolicyId {
        FamilyPolicyId::parse(hex(label)).expect("policy")
    }

    fn cohort(label: &str) -> CohortId {
        CohortId::parse(hex(label)).expect("cohort")
    }

    fn attempt(label: &str) -> HypothesisAttemptId {
        HypothesisAttemptId::parse(hex(label)).expect("attempt")
    }

    fn alias(label: &str) -> FamilyAliasId {
        FamilyAliasId::parse(hex(label)).expect("alias")
    }

    #[allow(clippy::too_many_arguments)]
    fn factor_event(
        release_id: FactorReleaseId,
        sequence: u64,
        predecessor_event_id: Option<DecisionEventId>,
        from_lifecycle: Option<FactorLifecycle>,
        from_freshness: Option<FactorFreshness>,
        to_lifecycle: FactorLifecycle,
        to_freshness: FactorFreshness,
        decision: FactorDecisionKind,
        attempt_id: Option<HypothesisAttemptId>,
        at_micros: u64,
    ) -> FactorDecisionEvent {
        let has_statistical_evidence = decision != FactorDecisionKind::Reserve;
        FactorDecisionEvent::issue(FactorDecisionInput {
            phase_one_incomplete_fingerprint: None,
            release_id,
            sequence,
            predecessor_event_id,
            value_id: has_statistical_evidence.then(|| value("value")),
            performance_id: has_statistical_evidence.then(|| performance("performance")),
            family_id: has_statistical_evidence.then(|| family("family")),
            policy_id: has_statistical_evidence.then(|| policy("policy")),
            cohort_id: has_statistical_evidence.then(|| cohort("cohort")),
            attempt_id,
            from_lifecycle,
            to_lifecycle,
            from_freshness,
            to_freshness,
            decision,
            admission_rejections: (decision == FactorDecisionKind::Reject)
                .then_some(vec![FactorAdmissionRejection::MultipleTestingNotSelected])
                .unwrap_or_default(),
            evidence_fingerprints: has_statistical_evidence
                .then_some(vec![hex("evidence")])
                .unwrap_or_default(),
            actor: "researcher".into(),
            reason: "factor batch decision".into(),
            at_micros,
        })
        .expect("factor event")
    }

    #[test]
    fn factor_warehouse_decision_replay_exact() {
        let release_id = release("release");
        let reserve = factor_event(
            release_id.clone(),
            1,
            None,
            None,
            None,
            FactorLifecycle::Candidate,
            FactorFreshness::Valid,
            FactorDecisionKind::Reserve,
            None,
            10,
        );
        let register = factor_event(
            release_id.clone(),
            2,
            Some(reserve.id.clone()),
            Some(FactorLifecycle::Candidate),
            Some(FactorFreshness::Valid),
            FactorLifecycle::Registered,
            FactorFreshness::Valid,
            FactorDecisionKind::Register,
            Some(attempt("attempt-one")),
            11,
        );
        let latest_attempt = attempt("attempt-two");
        let confirm = factor_event(
            release_id.clone(),
            3,
            Some(register.id.clone()),
            Some(FactorLifecycle::Registered),
            Some(FactorFreshness::Valid),
            FactorLifecycle::Registered,
            FactorFreshness::Valid,
            FactorDecisionKind::ConfirmValid,
            Some(latest_attempt.clone()),
            12,
        );
        let state = replay_factor_decisions(&[
            confirm.clone(),
            reserve.clone(),
            register.clone(),
            register,
        ])
        .expect("replay");
        assert_eq!(state.len(), 1);
        assert_eq!(state[0].release_id, release_id);
        assert_eq!(state[0].lifecycle, Some(FactorLifecycle::Registered));
        assert_eq!(state[0].freshness, Some(FactorFreshness::Valid));
        assert_eq!(state[0].current_admission_attempt_id, Some(latest_attempt));
        assert_eq!(state[0].last_event_id, confirm.id);

        let mut fork = confirm;
        fork.predecessor_event_id = Some(reserve.id);
        fork.id = fork.computed_id().expect("fork id");
        fork.deterministic_fingerprint = fork.computed_fingerprint();
        assert!(replay_factor_decisions(&[fork]).is_err());
    }

    #[test]
    fn factor_warehouse_periodic_retest_updates_freshness_without_reregister() {
        let release_id = release("periodic-release");
        let reserve = factor_event(
            release_id.clone(),
            1,
            None,
            None,
            None,
            FactorLifecycle::Candidate,
            FactorFreshness::Valid,
            FactorDecisionKind::Reserve,
            None,
            10,
        );
        let register = factor_event(
            release_id,
            2,
            Some(reserve.id.clone()),
            Some(FactorLifecycle::Candidate),
            Some(FactorFreshness::Valid),
            FactorLifecycle::Registered,
            FactorFreshness::Valid,
            FactorDecisionKind::Register,
            Some(attempt("initial-attempt")),
            11,
        );
        let periodic_attempt = attempt("periodic-attempt");
        let confirm = factor_event(
            register.release_id.clone(),
            3,
            Some(register.id.clone()),
            Some(FactorLifecycle::Registered),
            Some(FactorFreshness::Valid),
            FactorLifecycle::Registered,
            FactorFreshness::Valid,
            FactorDecisionKind::ConfirmValid,
            Some(periodic_attempt.clone()),
            12,
        );
        let state = replay_factor_decisions(&[reserve, register, confirm]).unwrap();
        assert_eq!(state[0].lifecycle, Some(FactorLifecycle::Registered));
        assert_eq!(state[0].freshness, Some(FactorFreshness::Valid));
        assert_eq!(
            state[0].current_admission_attempt_id,
            Some(periodic_attempt)
        );
    }

    #[test]
    fn factor_warehouse_family_policy_replay_exact() {
        let family_id = family("family");
        let initial = policy("policy-one");
        let create = FamilyDecisionEvent::issue(FamilyDecisionInput {
            family_id: family_id.clone(),
            sequence: 1,
            predecessor_event_id: None,
            alias_id: None,
            prior_policy_id: None,
            policy_id: initial.clone(),
            decision: FamilyDecisionKind::Create,
            actor: "researcher".into(),
            reason: "create research family".into(),
            at_micros: 20,
        })
        .expect("create");
        let add_alias = FamilyDecisionEvent::issue(FamilyDecisionInput {
            family_id: family_id.clone(),
            sequence: 2,
            predecessor_event_id: Some(create.id.clone()),
            alias_id: Some(alias("alias")),
            prior_policy_id: Some(initial.clone()),
            policy_id: initial.clone(),
            decision: FamilyDecisionKind::AddAlias,
            actor: "researcher".into(),
            reason: "add display alias".into(),
            at_micros: 21,
        })
        .expect("alias");
        let revised = policy("policy-two");
        let revision = FamilyDecisionEvent::issue(FamilyDecisionInput {
            family_id: family_id.clone(),
            sequence: 3,
            predecessor_event_id: Some(add_alias.id.clone()),
            alias_id: None,
            prior_policy_id: Some(initial),
            policy_id: revised.clone(),
            decision: FamilyDecisionKind::RevisePolicy,
            actor: "researcher".into(),
            reason: "conservative policy revision".into(),
            at_micros: 22,
        })
        .expect("revision");
        assert_eq!(
            replay_family_decisions(&[revision, create, add_alias]).expect("family replay"),
            vec![(family_id, revised)]
        );
    }

    #[test]
    fn factor_warehouse_family_growth_marks_prior_release_due() {
        let release_id = release("due-release");
        let reserve = factor_event(
            release_id.clone(),
            1,
            None,
            None,
            None,
            FactorLifecycle::Candidate,
            FactorFreshness::Valid,
            FactorDecisionKind::Reserve,
            None,
            30,
        );
        let admitted_attempt = attempt("admitted-attempt");
        let register = factor_event(
            release_id,
            2,
            Some(reserve.id.clone()),
            Some(FactorLifecycle::Candidate),
            Some(FactorFreshness::Valid),
            FactorLifecycle::Registered,
            FactorFreshness::Valid,
            FactorDecisionKind::Register,
            Some(admitted_attempt.clone()),
            31,
        );
        let due = factor_event(
            register.release_id.clone(),
            3,
            Some(register.id.clone()),
            Some(FactorLifecycle::Registered),
            Some(FactorFreshness::Valid),
            FactorLifecycle::Registered,
            FactorFreshness::Due,
            FactorDecisionKind::MarkDue,
            Some(attempt("failing-growth-attempt")),
            32,
        );
        let state = replay_factor_decisions(&[reserve, register, due]).expect("due replay");
        assert_eq!(state[0].freshness, Some(FactorFreshness::Due));
        assert_eq!(
            state[0].current_admission_attempt_id,
            Some(admitted_attempt)
        );
    }

    #[test]
    fn factor_warehouse_negative_history_queryable() {
        let release_id = release("rejected-release");
        let reserve = factor_event(
            release_id.clone(),
            1,
            None,
            None,
            None,
            FactorLifecycle::Candidate,
            FactorFreshness::Valid,
            FactorDecisionKind::Reserve,
            None,
            40,
        );
        let reject = factor_event(
            release_id,
            2,
            Some(reserve.id.clone()),
            Some(FactorLifecycle::Candidate),
            Some(FactorFreshness::Valid),
            FactorLifecycle::Rejected,
            FactorFreshness::Valid,
            FactorDecisionKind::Reject,
            Some(attempt("rejected-attempt")),
            41,
        );
        let history = vec![reserve, reject.clone()];
        let state = replay_factor_decisions(&history).expect("negative replay");
        assert_eq!(history.len(), 2);
        assert_eq!(state[0].lifecycle, Some(FactorLifecycle::Rejected));
        assert_eq!(
            reject.admission_rejections,
            vec![FactorAdmissionRejection::MultipleTestingNotSelected]
        );
    }
}

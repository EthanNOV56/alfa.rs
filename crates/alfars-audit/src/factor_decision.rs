//! Append-only Phase Two factor and hypothesis-family decision ledger and exact replay (ADR-017).
//!
//! `alfars-audit` owns canonical event identity, cryptographic content-addressing,
//! transition validation, canonical JSON serialization, and deterministic replay.
//! It consumes stable L0a/L0b primitives (`Sha256Sink`, bounded JSON codecs, domain IDs)
//! with zero `sha2`, `serde_json`, warehouse storage, L1, or L2 dependencies.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use alfars_contracts::domain_ids::audit::DecisionEventId;
use alfars_contracts::domain_ids::diag::{
    CohortId, FamilyAliasId, FamilyPolicyId, HypothesisAttemptId, HypothesisFamilyId,
};
use alfars_contracts::domain_ids::expr::{
    FactorAdmissionRejection, FactorFreshness, FactorLifecycle, FactorReleaseId,
};
use alfars_contracts::domain_ids::warehouse::{FactorValueId, PerformanceSnapshotId};
use alfars_core::codec::canonical_json::{Sha256Sink, canonical_json_to_vec_bounded};
use alfars_core::codec::json::{JsonLimits, deserialize_json_bounded};
use alfars_core::ids::{Sha256Hex, is_valid_sha256_hex};
use serde::{Deserialize, Serialize};

use crate::error::AuditError;

const FORMAT_VERSION: u16 = 1;
const MAX_DECISION_JSON_BYTES: usize = 1024 * 1024;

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
    /// Derives `format_version` (`2` if `phase_one_incomplete_fingerprint.is_some()`, else `1`),
    /// computes content-addressed `id` and `deterministic_fingerprint` via L0a [`Sha256Sink`],
    /// validates all structural/transition invariants, and returns the sealed event.
    pub fn issue(input: FactorDecisionInput) -> Result<Self, AuditError> {
        let mut event = Self {
            format_version: if input.phase_one_incomplete_fingerprint.is_some() {
                2
            } else {
                FORMAT_VERSION
            },
            id: placeholder_event_id()?,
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
        event.deterministic_fingerprint = event.computed_fingerprint()?;
        event.validate()?;
        Ok(event)
    }

    /// Re-verifies `format_version` (v1 vs v2), text fields, rejection ordering, evidence
    /// fingerprint cardinality/hex/uniqueness, transition state-machine shape, `id`, and
    /// `deterministic_fingerprint`.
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
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(AuditError::ValidationFailed);
        }
        Ok(())
    }

    /// Validates `self` and serializes to compact canonical JSON via L0a
    /// `canonical_json_to_vec_bounded`.
    pub fn encode_canonical(&self) -> Result<Vec<u8>, AuditError> {
        self.validate()?;
        canonical_json_to_vec_bounded(self, MAX_DECISION_JSON_BYTES)
            .map_err(|error| AuditError::Internal(error.to_string()))
    }

    /// Bounded-decodes `payload` via L0a `deserialize_json_bounded` (enforcing `1 MiB` byte cap,
    /// `64` nesting depth, strict duplicate-key rejection, and `#[serde(deny_unknown_fields)]`),
    /// runs `validate()`, and requires exact byte parity `event.encode_canonical()? == payload`.
    pub fn decode_canonical(payload: &[u8]) -> Result<Self, AuditError> {
        let limits = JsonLimits::new(MAX_DECISION_JSON_BYTES, JsonLimits::DEFAULT_MAX_DEPTH);
        let event: Self = deserialize_json_bounded(payload, limits)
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
        Ok(DecisionEventId::parse(out.finish()?)?)
    }

    fn computed_fingerprint(&self) -> Result<String, AuditError> {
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
    /// Issues a `format_version = 1` sealed family decision event with L0a [`Sha256Sink`]
    /// `id` and `deterministic_fingerprint` after validating all transition invariants.
    pub fn issue(input: FamilyDecisionInput) -> Result<Self, AuditError> {
        let mut event = Self {
            format_version: FORMAT_VERSION,
            id: placeholder_event_id()?,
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
        event.deterministic_fingerprint = event.computed_fingerprint()?;
        event.validate()?;
        Ok(event)
    }

    /// Re-verifies `format_version == 1`, text fields, transition shape, `id`, and
    /// `deterministic_fingerprint`.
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
            || self.deterministic_fingerprint != self.computed_fingerprint()?
        {
            return Err(AuditError::ValidationFailed);
        }
        Ok(())
    }

    /// Validates `self` and serializes to compact canonical JSON via L0a
    /// `canonical_json_to_vec_bounded`.
    pub fn encode_canonical(&self) -> Result<Vec<u8>, AuditError> {
        self.validate()?;
        canonical_json_to_vec_bounded(self, MAX_DECISION_JSON_BYTES)
            .map_err(|error| AuditError::Internal(error.to_string()))
    }

    /// Bounded-decodes `payload` via L0a `deserialize_json_bounded`, runs `validate()`,
    /// and requires exact byte parity `event.encode_canonical()? == payload`.
    pub fn decode_canonical(payload: &[u8]) -> Result<Self, AuditError> {
        let limits = JsonLimits::new(MAX_DECISION_JSON_BYTES, JsonLimits::DEFAULT_MAX_DEPTH);
        let event: Self = deserialize_json_bounded(payload, limits)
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
        Ok(DecisionEventId::parse(out.finish()?)?)
    }

    fn computed_fingerprint(&self) -> Result<String, AuditError> {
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

/// Deterministically replays factor decision events per [`FactorReleaseId`] (deduplicating
/// exact-identical event IDs, rejecting conflicting IDs, sequence gaps, forks, non-monotonic
/// timestamps, or state discontinuities) and returns current states sorted by `release_id`.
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

/// Deterministically replays family decision events per [`HypothesisFamilyId`] and returns
/// `(family_id, active_policy_id)` pairs sorted by `family_id`.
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

fn placeholder_event_id() -> Result<DecisionEventId, AuditError> {
    Ok(DecisionEventId::parse(
        Sha256Hex::<()>::from_bytes([0u8; 32]).into_inner(),
    )?)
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
    out.len(event.admission_rejections.len());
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

const fn lifecycle_tag(value: FactorLifecycle) -> u16 {
    match value {
        FactorLifecycle::Sandbox => 0,
        FactorLifecycle::Candidate => 1,
        FactorLifecycle::Registered => 2,
        FactorLifecycle::Rejected => 3,
        FactorLifecycle::Retired => 4,
        FactorLifecycle::Invalidated => 5,
    }
}

const fn freshness_tag(value: FactorFreshness) -> u16 {
    match value {
        FactorFreshness::Valid => 1,
        FactorFreshness::Due => 2,
        FactorFreshness::Invalid => 3,
    }
}

const fn decision_tag(value: FactorDecisionKind) -> u16 {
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

const fn family_decision_tag(value: FamilyDecisionKind) -> u16 {
    match value {
        FamilyDecisionKind::Create => 1,
        FamilyDecisionKind::AddAlias => 2,
        FamilyDecisionKind::RevisePolicy => 3,
    }
}

const fn rejection_rank(value: FactorAdmissionRejection) -> u16 {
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
    if is_valid_sha256_hex(value) {
        Ok(())
    } else {
        Err(AuditError::ValidationFailed)
    }
}

struct Canonical {
    sink: Sha256Sink,
    overflowed: bool,
}

impl Canonical {
    fn domain(domain: &[u8]) -> Self {
        let mut out = Self {
            sink: Sha256Sink::new(),
            overflowed: false,
        };
        out.bytes(domain);
        out
    }

    fn bytes(&mut self, bytes: &[u8]) {
        if !self.overflowed && self.sink.write_all(bytes).is_err() {
            self.overflowed = true;
        }
    }

    fn u8(&mut self, value: u8) {
        self.bytes(&[value]);
    }

    fn u16(&mut self, value: u16) {
        self.bytes(&value.to_be_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.bytes(&value.to_be_bytes());
    }

    fn len(&mut self, value: usize) {
        match u64::try_from(value) {
            Ok(len) => self.u64(len),
            Err(_) => self.overflowed = true,
        }
    }

    fn string(&mut self, value: &str) {
        self.len(value.len());
        self.bytes(value.as_bytes());
    }

    fn strings(&mut self, values: &[String]) {
        self.len(values.len());
        for value in values {
            self.string(value);
        }
    }

    fn option_string(&mut self, value: Option<&str>) {
        match value {
            Some(value) => {
                self.u8(1);
                self.string(value);
            }
            None => self.u8(0),
        }
    }

    fn option_u16(&mut self, value: Option<u16>) {
        match value {
            Some(value) => {
                self.u8(1);
                self.u16(value);
            }
            None => self.u8(0),
        }
    }

    fn finish(self) -> Result<String, AuditError> {
        if self.overflowed {
            return Err(AuditError::Internal(
                "canonical decision hash stream length overflow".into(),
            ));
        }
        let (_, digest) = self.sink.finish();
        Ok(Sha256Hex::<()>::from_bytes(digest).into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_hex_bytes(bytes: &[u8]) -> String {
        let mut sink = Sha256Sink::new();
        sink.write_all(bytes).expect("sha256 write");
        let (_, digest) = sink.finish();
        Sha256Hex::<()>::from_bytes(digest).into_inner()
    }

    fn hex(label: &str) -> String {
        sha256_hex_bytes(label.as_bytes())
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

    #[allow(
        clippy::too_many_arguments,
        reason = "compact test fixture builder mirroring FactorDecisionInput fields"
    )]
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
    fn golden_sha256_vectors_match_independent_fips_digests_v1_v2_and_family() {
        // Independent FIPS 180-4 SHA-256 golden vectors proving L0a Sha256Sink bit-exact identity
        // against direct sha2::Sha256 / Python hashlib.sha256 across v1, v2, and family events.
        let reserve = FactorDecisionEvent::issue(FactorDecisionInput {
            release_id: release("golden-release"),
            sequence: 1,
            predecessor_event_id: None,
            value_id: None,
            performance_id: None,
            phase_one_incomplete_fingerprint: None,
            family_id: None,
            policy_id: None,
            cohort_id: None,
            attempt_id: None,
            from_lifecycle: None,
            to_lifecycle: FactorLifecycle::Candidate,
            from_freshness: None,
            to_freshness: FactorFreshness::Valid,
            decision: FactorDecisionKind::Reserve,
            admission_rejections: vec![],
            evidence_fingerprints: vec![],
            actor: "researcher".into(),
            reason: "golden reserve".into(),
            at_micros: 100,
        })
        .expect("golden v1 reserve");
        assert_eq!(reserve.format_version, 1);
        assert_eq!(
            reserve.id.as_str(),
            "a585dae2eabc0540056f7fda5834420c5c7ab827cd7219ad086f54f87f47073f"
        );
        assert_eq!(
            reserve.deterministic_fingerprint,
            "bc37cbba5bbbcea21d8b3fed7f0d220406342db9332160e24e9b2de6b5366405"
        );

        let inc_fp = hex("golden-incomplete");
        let v2_reject = FactorDecisionEvent::issue(FactorDecisionInput {
            release_id: release("golden-release"),
            sequence: 2,
            predecessor_event_id: Some(reserve.id.clone()),
            value_id: Some(value("golden-value")),
            performance_id: None,
            phase_one_incomplete_fingerprint: Some(inc_fp.clone()),
            family_id: Some(family("golden-family")),
            policy_id: Some(policy("golden-policy")),
            cohort_id: Some(cohort("golden-cohort")),
            attempt_id: Some(attempt("golden-attempt")),
            from_lifecycle: Some(FactorLifecycle::Candidate),
            to_lifecycle: FactorLifecycle::Rejected,
            from_freshness: Some(FactorFreshness::Valid),
            to_freshness: FactorFreshness::Valid,
            decision: FactorDecisionKind::Reject,
            admission_rejections: vec![
                FactorAdmissionRejection::MultipleTestingNotSelected,
                FactorAdmissionRejection::PowerNotAdequate,
            ],
            evidence_fingerprints: vec![hex("golden-ev-1"), inc_fp],
            actor: "researcher".into(),
            reason: "golden incomplete reject".into(),
            at_micros: 200,
        })
        .expect("golden v2 reject");
        assert_eq!(v2_reject.format_version, 2);
        assert_eq!(
            v2_reject.id.as_str(),
            "38a7bcf8ed61ca5ff5fee4c1bacc09b54d7095f3cce34657d1cfc11c12685230"
        );
        assert_eq!(
            v2_reject.deterministic_fingerprint,
            "1b83b82c26279e2acf76e9b292d48fa99b91657a9e5260debb323e3007c63e3d"
        );

        let fam_create = FamilyDecisionEvent::issue(FamilyDecisionInput {
            family_id: family("golden-family"),
            sequence: 1,
            predecessor_event_id: None,
            alias_id: None,
            prior_policy_id: None,
            policy_id: policy("golden-policy"),
            decision: FamilyDecisionKind::Create,
            actor: "researcher".into(),
            reason: "golden family create".into(),
            at_micros: 300,
        })
        .expect("golden family create");
        assert_eq!(fam_create.format_version, 1);
        assert_eq!(
            fam_create.id.as_str(),
            "40f8c3ff17c19c0dac33d563d52717175a1eaf58bf37bcb6650da9e42d245e8c"
        );
        assert_eq!(
            fam_create.deterministic_fingerprint,
            "8194a1d34a78197b28d4092f979c1b5dd4e51a74667196b596eb1a3f34602735"
        );

        // Canonical JSON wire parity: v1 omits `phase_one_incomplete_fingerprint`, v2 includes it.
        let v1_bytes = reserve.encode_canonical().expect("encode v1");
        assert!(
            !std::str::from_utf8(&v1_bytes)
                .expect("utf8")
                .contains("phase_one_incomplete_fingerprint")
        );
        assert_eq!(
            FactorDecisionEvent::decode_canonical(&v1_bytes).expect("decode v1"),
            reserve
        );

        let v2_bytes = v2_reject.encode_canonical().expect("encode v2");
        assert!(
            std::str::from_utf8(&v2_bytes)
                .expect("utf8")
                .contains("phase_one_incomplete_fingerprint")
        );
        assert_eq!(
            FactorDecisionEvent::decode_canonical(&v2_bytes).expect("decode v2"),
            v2_reject
        );

        // Non-canonical whitespace fails closed on decode_canonical.
        let mut padded = vec![b' '];
        padded.extend_from_slice(&v1_bytes);
        assert_eq!(
            FactorDecisionEvent::decode_canonical(&padded),
            Err(AuditError::ValidationFailed)
        );

        let fam_bytes = fam_create.encode_canonical().expect("encode family");
        assert_eq!(
            FamilyDecisionEvent::decode_canonical(&fam_bytes).expect("decode family"),
            fam_create
        );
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
        fork.deterministic_fingerprint = fork.computed_fingerprint().expect("fork fp");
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

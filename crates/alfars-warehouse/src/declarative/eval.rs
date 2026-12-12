//! Passive canonical expression normalization, FDR/power policy evaluation, and lifecycle rules.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use alfars_diag::{bh_fdr_nan_safe, by_fdr_nan_safe, statistical_power};
use alfars_expr::{FactorError, OperatorRegistry, parse_checked_program};

use super::types::{
    AlphaAttemptRecord, DeclarativeCandidateInput, DeclarativeDisposition, DeclarativeFamilyPolicy,
    DeclarativeFreshness, DeclarativeLifecycle, DeclarativeOosVerdict, DeclarativePowerStatus,
    DeclarativeWarehouseError,
};

pub(super) fn canonicalize_candidate(
    input: &DeclarativeCandidateInput,
) -> Result<(String, String, String, String, Vec<String>), DeclarativeWarehouseError> {
    let name = input.name.trim();
    let expr = input.expression.trim();
    if name.is_empty() || expr.is_empty() {
        return Err(DeclarativeWarehouseError::InvalidInput(
            "FactorCandidate name and expression must be non-empty".into(),
        ));
    }
    if !matches!(input.direction.as_str(), "long" | "reverse") {
        return Err(DeclarativeWarehouseError::InvalidInput(format!(
            "FactorCandidate direction must be 'long' or 'reverse' (got {:?})",
            input.direction
        )));
    }
    if let Err(err) = alfars_expr::parser::reject_label_only_ops(expr) {
        return Err(match err {
            FactorError::ContractViolation { detail } => {
                DeclarativeWarehouseError::Lookahead(detail)
            }
            other => DeclarativeWarehouseError::InvalidInput(format!(
                "factor expression {name:?} causal check failed: {other:?}"
            )),
        });
    }
    let operators = OperatorRegistry::platform();
    let checked = parse_checked_program(expr, &operators).map_err(|e| {
        DeclarativeWarehouseError::InvalidInput(format!(
            "factor expression {name:?} parse failed: {e:?}"
        ))
    })?;
    let canonical_expr = checked.normalized().canonical();
    let ast_hash = checked.normalized().key().0.clone();
    let universe = input
        .universe
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();
    let mut tags: Vec<String> = input
        .tags
        .iter()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect();
    tags.sort();
    tags.dedup();
    Ok((
        canonical_expr,
        ast_hash,
        universe,
        input.direction.clone(),
        tags,
    ))
}

/// Estimate two-sided normal-approximation statistical power status using clean core L2 `alfars-diag`.
#[must_use]
pub fn estimate_power_status(
    mean_ic: f64,
    std_ic: f64,
    scored_days: usize,
    fdr_alpha: f64,
    desired_power: f64,
) -> DeclarativePowerStatus {
    if !mean_ic.is_finite() || !std_ic.is_finite() || std_ic <= 0.0 || scored_days < 2 {
        return DeclarativePowerStatus::NotEvaluated;
    }
    let se = std_ic / (scored_days as f64).sqrt();
    let power = statistical_power(mean_ic, se, fdr_alpha);
    if !power.is_finite() {
        return DeclarativePowerStatus::NotEvaluated;
    }
    if power >= desired_power {
        DeclarativePowerStatus::Adequate
    } else {
        DeclarativePowerStatus::Inadequate
    }
}

/// Deterministic 6-transition lifecycle/freshness state machine for admission & policy revision.
#[must_use]
pub fn transition_lifecycle(
    prev_lifecycle: DeclarativeLifecycle,
    prev_freshness: DeclarativeFreshness,
    passed: bool,
) -> (
    DeclarativeLifecycle,
    DeclarativeFreshness,
    &'static str,
    DeclarativeDisposition,
) {
    match (prev_lifecycle, prev_freshness, passed) {
        (DeclarativeLifecycle::Registered, DeclarativeFreshness::Due, true) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Valid,
            "revalidate",
            DeclarativeDisposition::Revalidated,
        ),
        (DeclarativeLifecycle::Registered, DeclarativeFreshness::Due, false) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Due,
            "confirm_due",
            DeclarativeDisposition::RemainsDue,
        ),
        (DeclarativeLifecycle::Registered, _, true) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Valid,
            "confirm_valid",
            DeclarativeDisposition::KeptValid,
        ),
        (DeclarativeLifecycle::Registered, _, false) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Due,
            "mark_due",
            DeclarativeDisposition::MarkedDue,
        ),
        (_, _, true) => (
            DeclarativeLifecycle::Registered,
            DeclarativeFreshness::Valid,
            "register",
            DeclarativeDisposition::Registered,
        ),
        (_, _, false) => (
            DeclarativeLifecycle::Rejected,
            DeclarativeFreshness::Invalid,
            "reject",
            DeclarativeDisposition::Rejected,
        ),
    }
}

/// Check interval-overlap anti-snooping across persisted `"{definition_id}|{start}|{end}"` keys.
#[must_use]
pub fn has_overlapping_tested_window(
    tested_windows: &BTreeSet<String>,
    definition_id: &str,
    start_iso: &str,
    end_iso: &str,
) -> bool {
    for entry in tested_windows {
        let mut parts = entry.splitn(3, '|');
        let (Some(def), Some(prev_s), Some(prev_e)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if def == definition_id && start_iso <= prev_e && prev_s <= end_iso {
            return true;
        }
    }
    false
}

pub(super) fn count_unique_alpha_attempts(
    attempts: &[AlphaAttemptRecord],
    external_ledger_trials: &BTreeMap<String, f64>,
    family_id: &str,
) -> usize {
    let mut hyp_keys: BTreeSet<String> = BTreeSet::new();
    let mut ledger_keys_covered: BTreeSet<String> = BTreeSet::new();
    for att in attempts.iter().filter(|a| a.family_id == family_id) {
        hyp_keys.insert(att.hypothesis_key());
        ledger_keys_covered.insert(att.ledger_match_key());
    }
    let extra_ext = external_ledger_trials
        .keys()
        .filter(|k| !ledger_keys_covered.contains(*k))
        .count();
    hyp_keys.len().saturating_add(extra_ext)
}

pub(super) fn count_unique_alpha_attempts_all(
    attempts: &[AlphaAttemptRecord],
    external_ledger_trials: &BTreeMap<String, f64>,
) -> usize {
    let mut hyp_keys: BTreeSet<String> = BTreeSet::new();
    let mut ledger_keys_covered: BTreeSet<String> = BTreeSet::new();
    for att in attempts {
        hyp_keys.insert(att.hypothesis_key());
        ledger_keys_covered.insert(att.ledger_match_key());
    }
    let extra_ext = external_ledger_trials
        .keys()
        .filter(|k| !ledger_keys_covered.contains(*k))
        .count();
    hyp_keys.len().saturating_add(extra_ext)
}

/// Compute cumulative BH or BY FDR q-values over the deduplicated union of
/// warehouse alpha hypotheses (`"{start}|{end}|{universe}|{ast_hash}"`) and
/// external `TrialLedger` alpha trials (`"{start}|{end}|{ast_hash}"`).
///
/// Distinct `(eval_window, universe, canonical_ast_hash)` hypotheses are NEVER
/// collapsed; external `TrialLedger` entries already represented by a warehouse
/// attempt with matching `(eval_window, canonical_ast_hash)` are counted once.
#[must_use]
pub fn compute_fdr_map(
    family_attempts: &[&AlphaAttemptRecord],
    external_trials: &[(String, f64)],
    fdr_method: &str,
) -> (usize, HashMap<String, f64>) {
    let mut p_by_key: BTreeMap<String, f64> = BTreeMap::new();
    let mut covered_ledger_keys: BTreeSet<String> = BTreeSet::new();

    for att in family_attempts {
        let clamped = if att.effective_p_value.is_finite() {
            att.effective_p_value.clamp(0.0, 1.0)
        } else {
            1.0
        };
        p_by_key.insert(att.hypothesis_key(), clamped);
        covered_ledger_keys.insert(att.ledger_match_key());
    }

    for (ext_key, p) in external_trials {
        if covered_ledger_keys.contains(ext_key) {
            continue;
        }
        let clamped = if p.is_finite() {
            p.clamp(0.0, 1.0)
        } else {
            1.0
        };
        p_by_key.insert(format!("ext|{ext_key}"), clamped);
    }

    let m = p_by_key.len();
    if m == 0 {
        return (0, HashMap::new());
    }

    let (keys, pvals): (Vec<String>, Vec<f64>) = p_by_key.into_iter().unzip();
    let adj = if fdr_method == "by" {
        by_fdr_nan_safe(&pvals)
    } else {
        bh_fdr_nan_safe(&pvals)
    };
    let out = keys.into_iter().zip(adj).collect();
    (m, out)
}

/// Evaluate all nine fail-closed Train-only admission predicates for `FactorRole::Alpha`.
#[allow(
    clippy::too_many_arguments,
    reason = "Evaluates all nine fail-closed Train-only alpha admission predicates"
)]
#[must_use]
pub fn evaluate_alpha_rejections(
    mean_ic: Option<f64>,
    adjusted_q: f64,
    monotonicity: Option<f64>,
    coverage: Option<f64>,
    finite_ratio: Option<f64>,
    truncation_max_diff: Option<f64>,
    power_status: DeclarativePowerStatus,
    oos_verdict: DeclarativeOosVerdict,
    evaluation_failed: bool,
    policy: &DeclarativeFamilyPolicy,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if evaluation_failed {
        reasons.push("evaluation_failed".to_string());
    }
    if !adjusted_q.is_finite() || adjusted_q > policy.fdr_alpha {
        reasons.push("multiple_testing_not_selected".to_string());
    }
    if oos_verdict != DeclarativeOosVerdict::Fresh {
        reasons.push("holdout_not_fresh".to_string());
    }
    if !mean_ic.is_some_and(|ic| ic.is_finite() && ic >= policy.minimum_effect) {
        reasons.push("minimum_effect_not_met".to_string());
    }
    if power_status == DeclarativePowerStatus::Inadequate {
        reasons.push("power_not_adequate".to_string());
    }
    if !monotonicity.is_some_and(|m| m.is_finite() && m >= policy.min_monotonicity) {
        reasons.push("monotonicity_not_met".to_string());
    }
    if !coverage.is_some_and(|cov| cov.is_finite() && cov >= policy.min_coverage) {
        reasons.push("coverage_too_low".to_string());
    }
    if !finite_ratio.is_some_and(|fin| fin.is_finite() && fin >= policy.min_finite_ratio) {
        reasons.push("finite_ratio_too_low".to_string());
    }
    if policy.require_truncation_audit
        && !truncation_max_diff.is_some_and(|d| d.is_finite() && d == 0.0)
    {
        reasons.push("truncation_audit_failed".to_string());
    }
    reasons
}

/// Evaluate fail-closed causality, coverage, finite-ratio, and truncation predicates for `FactorRole::Context`.
#[must_use]
pub fn evaluate_context_rejections(
    coverage: Option<f64>,
    finite_ratio: Option<f64>,
    truncation_max_diff: Option<f64>,
    evaluation_failed: bool,
    policy: &DeclarativeFamilyPolicy,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if evaluation_failed {
        reasons.push("evaluation_failed".to_string());
    }
    if !coverage.is_some_and(|cov| cov.is_finite() && cov >= policy.min_coverage) {
        reasons.push("coverage_too_low".to_string());
    }
    if !finite_ratio.is_some_and(|fin| fin.is_finite() && fin >= policy.min_finite_ratio) {
        reasons.push("finite_ratio_too_low".to_string());
    }
    if policy.require_truncation_audit
        && !truncation_max_diff.is_some_and(|d| d.is_finite() && d == 0.0)
    {
        reasons.push("truncation_audit_failed".to_string());
    }
    reasons
}

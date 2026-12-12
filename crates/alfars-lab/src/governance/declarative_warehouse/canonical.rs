//! Declarative FactorWarehouse catalog exports, policy revision, correlation report,
//! and canonical expression definition-ID derivation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use alfars_persistence::atomic::{AtomicWriteOptions, write_bytes_atomic};
use chrono::Utc;

use crate::Sha256Hasher;
use crate::error::LabError;
use crate::factors::corr::{FactorCorrMatrixReport, FactorCorrMethod};
use crate::governance::trial_ledger::{TrialLedgerMode, TrialScopeKey, TrialSplitRole};
use crate::governance::warehouse_eval::{render_catalog_html, render_catalog_markdown};
use crate::session::AlfarsLab;
use alfars_warehouse::declarative::{
    DeclarativeFactorBatchReport, DeclarativeFactorWarehouse, FactorRole,
};

pub(super) fn normalize_opt_text(raw: &Option<String>) -> Option<String> {
    raw.as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

pub(super) fn sha256_hex(input: &str) -> String {
    Sha256Hasher::digest_hex(input.as_bytes())
}

pub(super) fn now_micros() -> u64 {
    let dt = Utc::now();
    u64::try_from(dt.timestamp_micros()).unwrap_or(1)
}

pub(super) fn now_rfc3339() -> String {
    Utc::now().to_rfc3339()
}

/// Convert the persisted Train-only Spearman correlation view from
/// [`DeclarativeFactorWarehouse::corr_matrix_with_meta`] into a row-major
/// [`FactorCorrMatrixReport`] with zero market-data access (`AF-111`).
pub fn corr_matrix_report(
    wh: &DeclarativeFactorWarehouse,
    role: Option<FactorRole>,
    status: &str,
) -> Result<Option<FactorCorrMatrixReport>, LabError> {
    let Some(view) = wh.corr_matrix_with_meta(role, status)? else {
        return Ok(None);
    };
    let k = view.display_names.len();
    let mut values = Vec::with_capacity(k * k);
    let mut valid_days = Vec::with_capacity(k * k);
    for i in 0..k {
        for j in 0..k {
            let v = view
                .matrix
                .get(i)
                .and_then(|r| r.get(j))
                .copied()
                .unwrap_or(f64::NAN);
            let n = view
                .n_obs
                .get(i)
                .and_then(|r| r.get(j))
                .copied()
                .unwrap_or(0);
            values.push(v);
            valid_days.push(n);
        }
    }
    Ok(Some(FactorCorrMatrixReport {
        names: view.display_names,
        values,
        valid_days,
        method: FactorCorrMethod::Spearman,
        max_abs_offdiag: view.max_abs_offdiag,
    }))
}

/// Export a strictly Train-only read-only catalog report in `"markdown"` or `"html"` format.
pub fn export_declarative_catalog(
    wh: &DeclarativeFactorWarehouse,
    format: &str,
    role: Option<FactorRole>,
    include_graveyard: bool,
) -> Result<String, LabError> {
    if !matches!(format, "markdown" | "md" | "html") {
        return Err(LabError::Internal(format!(
            "export_catalog format must be 'markdown' or 'html' (got {format:?})"
        )));
    }
    let page = wh.list(None, None, None, &[], role, None, usize::MAX)?;
    let mut render_cfg = wh.config().clone();
    if wh.mode().is_read_only() {
        let summary = wh.summary()?;
        if summary.is_val_max_date.is_some() {
            render_cfg.is_val_max_date = summary.is_val_max_date;
        }
        if let Some(latest_policy) = summary
            .active_policies
            .iter()
            .max_by_key(|p| p.updated_at_micros)
        {
            render_cfg.fdr_method = latest_policy.fdr_method.clone();
            render_cfg.fdr_alpha = latest_policy.fdr_alpha;
            render_cfg.minimum_effect = latest_policy.minimum_effect;
            render_cfg.desired_power = latest_policy.desired_power;
            render_cfg.min_monotonicity = latest_policy.min_monotonicity;
            render_cfg.min_coverage = latest_policy.min_coverage;
            render_cfg.min_finite_ratio = latest_policy.min_finite_ratio;
            render_cfg.require_truncation_audit = latest_policy.require_truncation_audit;
            render_cfg.actor = latest_policy.actor.clone();
            render_cfg.family = latest_policy.family_alias.clone();
        }
    }
    if format == "html" {
        Ok(render_catalog_html(
            &render_cfg,
            &page,
            include_graveyard,
            None,
        ))
    } else {
        Ok(render_catalog_markdown(
            &render_cfg,
            &page,
            include_graveyard,
            None,
        ))
    }
}

/// Export a strictly Train-only catalog report and optionally write it atomically
/// to `path` via L1 `write_bytes_atomic` (`0o600`, `create_parents`, `sync_parent`).
pub fn export_declarative_catalog_to_path(
    wh: &DeclarativeFactorWarehouse,
    format: &str,
    role: Option<FactorRole>,
    include_graveyard: bool,
    path: Option<&Path>,
) -> Result<String, LabError> {
    let rendered = export_declarative_catalog(wh, format, role, include_graveyard)?;
    if let Some(dest) = path {
        let opts = AtomicWriteOptions {
            create_parents: true,
            unix_mode: Some(0o600),
            sync_parent: true,
        };
        write_bytes_atomic(dest, rendered.as_bytes(), &opts).map_err(|e| {
            LabError::Internal(format!(
                "failed to write catalog to {}: {e}",
                dest.display()
            ))
        })?;
    }
    Ok(rendered)
}

/// Optional per-call overrides for `lab.factor.test_batch(...)` on declarative warehouse.
#[derive(Debug, Clone, Default)]
pub struct DeclarativeBatchOptions {
    pub fdr_alpha: Option<f64>,
    pub reason: Option<String>,
    pub window: Option<(String, String)>,
    pub train_end: Option<String>,
    pub groups: Option<usize>,
    pub ic_horizon: Option<usize>,
    pub execution: Option<String>,
    pub default_mask: Option<String>,
    pub actor: Option<String>,
    pub family: Option<String>,
}

/// Execute a policy revision on `AlfarsLab`, pulling live `TrialLedger` records
/// (fail-closed) so `M_cum` can never shrink or launder rejected factors across sessions.
#[allow(
    clippy::too_many_arguments,
    reason = "declarative policy revision threads warehouse config, family policy, audit reason, and filter parameters"
)]
pub fn run_declarative_revise_policy(
    lab: &AlfarsLab,
    family_id: &str,
    fdr_method: &str,
    fdr_alpha: f64,
    minimum_effect: f64,
    desired_power: f64,
    min_monotonicity: Option<f64>,
    actor: &str,
    reason: &str,
) -> Result<DeclarativeFactorBatchReport, LabError> {
    let wh = lab.declarative_factor_warehouse().ok_or_else(|| {
        LabError::Internal(
            "FactorWarehouse is not configured; call lab.configure_factor_warehouse(store_dir, asset_class=...) first".into(),
        )
    })?;
    let mut live_external: Vec<(String, f64)> = Vec::new();
    if lab.trial_ledger_mode() != TrialLedgerMode::Off {
        let asset_class = lab.trial_ledger().map_or_else(
            || wh.config().asset_class.clone(),
            |l| l.config().asset_class.clone(),
        );
        let scope_key = TrialScopeKey {
            asset_class,
            split_role: TrialSplitRole::Train,
            window_start: String::new(),
            window_end: String::new(),
        };
        let summary = lab.query_factor_ledger(&scope_key)?;
        for entry in summary.entries {
            let p = if entry.record.p_value.is_finite() {
                entry.record.p_value.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let key = format!(
                "{}|{}|{}",
                entry.record.eval_window.0,
                entry.record.eval_window.1,
                entry.record.canonical_expr_ast_hash
            );
            live_external.push((key, p));
        }
    }
    if live_external.is_empty() {
        Ok(wh.revise_policy(
            family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            actor,
            reason,
        )?)
    } else {
        Ok(wh.revise_policy_with_external_trials(
            family_id,
            fdr_method,
            fdr_alpha,
            minimum_effect,
            desired_power,
            min_monotonicity,
            actor,
            reason,
            &live_external,
        )?)
    }
}

fn value_type_tag(value: alfars_expr::ValueType) -> u16 {
    match value {
        alfars_expr::ValueType::Scalar => 1,
        alfars_expr::ValueType::Vector => 2,
    }
}

fn operator_dependency_key(dependency: &alfars_expr::OperatorDep) -> (u16, String, String) {
    match &dependency.kind {
        alfars_expr::OperatorDepKind::Field(field) => {
            (1, field.0.clone(), dependency.reference.clone())
        }
        alfars_expr::OperatorDepKind::Operator(operator) => {
            (2, operator.0.clone(), dependency.reference.clone())
        }
    }
}

fn operator_contract_fingerprint(
    contract: &alfars_expr::OperatorContract,
) -> Result<String, String> {
    use alfars_expr::{
        AllMissing, EmptyInput, NegativeValue, OperatorDepKind, RankStability, TieRule,
        ValueDomain, WindowFill, ZeroDivision,
    };

    use crate::governance::research_profile::CanonicalBytes;

    let mut out = CanonicalBytes::domain(b"alfars.operator-contract\0");
    out.string(&contract.id.0);
    out.u32(contract.version.0);
    let mut aliases = contract.aliases.clone();
    aliases.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    aliases.dedup();
    out.len(aliases.len())?;
    for alias in aliases {
        out.string(&alias);
    }
    out.len(contract.input_schema.len())?;
    for input in &contract.input_schema {
        out.string(&input.name);
        out.u16(value_type_tag(input.dtype));
        out.boolean(input.is_parameter);
        out.boolean(input.optional);
    }
    out.u16(value_type_tag(contract.output_schema.dtype));
    out.u16(match contract.output_schema.value_domain {
        ValueDomain::Numeric => 1,
        ValueDomain::Boolean => 2,
    });
    let mut dependencies = contract.dependencies.clone();
    dependencies.sort_by_key(operator_dependency_key);
    out.len(dependencies.len())?;
    for dependency in dependencies {
        match dependency.kind {
            OperatorDepKind::Field(field) => {
                out.u16(1);
                out.string(&field.0);
            }
            OperatorDepKind::Operator(operator) => {
                out.u16(2);
                out.string(&operator.0);
            }
        }
        out.string(&dependency.reference);
    }
    match contract.boundary.window_fill {
        WindowFill::NaN => out.u16(1),
        WindowFill::Partial { min_periods } => {
            out.u16(2);
            out.u64(u64::try_from(min_periods).map_err(|_| "min_periods overflow".to_string())?);
        }
        WindowFill::Reject => out.u16(3),
    }
    out.u16(match contract.boundary.empty_input {
        EmptyInput::NaN => 1,
        EmptyInput::Reject => 2,
    });
    out.u16(match contract.boundary.all_missing {
        AllMissing::NaN => 1,
        AllMissing::Reject => 2,
        AllMissing::Zero => 3,
        AllMissing::One => 4,
    });
    out.u16(match contract.domain.zero_division {
        ZeroDivision::NaN => 1,
        ZeroDivision::Reject => 2,
    });
    out.u16(match contract.domain.negative_value {
        NegativeValue::Allow => 1,
        NegativeValue::SignSensitive => 2,
    });
    out.u16(match contract.rank_semantics.tie_rule {
        TieRule::Average => 1,
        TieRule::Competition => 2,
        TieRule::StableBreak => 3,
    });
    out.u16(match contract.rank_semantics.rank_stability {
        RankStability::Stable => 1,
        RankStability::Unstable => 2,
    });
    Ok(Sha256Hasher::digest_hex(out.as_bytes()))
}

struct OperatorClosureEntry {
    operator_id: alfars_expr::OperatorId,
    operator_version: alfars_expr::OperatorVersion,
    contract_fingerprint: String,
    construction_schema_version: u16,
    construction_fingerprint: String,
}

fn collect_operator_closure(
    roots: &[alfars_expr::OperatorId],
    registry: &alfars_expr::OperatorRegistry,
) -> Result<Vec<OperatorClosureEntry>, String> {
    fn visit(
        id: &alfars_expr::OperatorId,
        registry: &alfars_expr::OperatorRegistry,
        visiting: &mut BTreeSet<String>,
        finished: &mut BTreeMap<String, OperatorClosureEntry>,
    ) -> Result<(), String> {
        if finished.contains_key(&id.0) {
            return Ok(());
        }
        if !visiting.insert(id.0.clone()) {
            return Err(format!("operator dependency cycle at '{}'", id.0));
        }
        let contract = registry
            .get(id)
            .ok_or_else(|| format!("unknown operator '{}'", id.0))?;
        let mut dependencies = contract
            .dependencies
            .iter()
            .filter_map(|dependency| match &dependency.kind {
                alfars_expr::OperatorDepKind::Operator(operator) => Some(operator.clone()),
                alfars_expr::OperatorDepKind::Field(_) => None,
            })
            .collect::<Vec<_>>();
        dependencies.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        dependencies.dedup_by(|left, right| left.0 == right.0);
        for dependency in dependencies {
            visit(&dependency, registry, visiting, finished)?;
        }
        visiting.remove(&id.0);
        let descriptor = registry
            .descriptor(&id.0)
            .ok_or_else(|| format!("unknown operator descriptor '{}'", id.0))?;
        finished.insert(
            id.0.clone(),
            OperatorClosureEntry {
                operator_id: id.clone(),
                operator_version: contract.version,
                contract_fingerprint: operator_contract_fingerprint(contract)?,
                construction_schema_version: descriptor.construction_schema_version(),
                construction_fingerprint: descriptor.construction_fingerprint().to_string(),
            },
        );
        Ok(())
    }

    let mut roots = roots.to_vec();
    roots.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
    roots.dedup_by(|left, right| left.0 == right.0);
    let mut visiting = BTreeSet::new();
    let mut finished = BTreeMap::new();
    for root in roots {
        visit(&root, registry, &mut visiting, &mut finished)?;
    }
    Ok(finished.into_values().collect())
}

/// Derive the canonical format-3 `(FactorDefinitionId, canonical_expression)`
/// pair directly from clean core `alfars_expr` AST/operator contracts.
pub fn derive_canonical_factor_definition_id(
    expression: &str,
    market: &str,
) -> Result<(String, String), LabError> {
    use alfars_contracts::domain_ids::distributed::DistributedResearchErrorCode;
    use alfars_contracts::domain_ids::expr::FactorDefinitionId;

    use crate::governance::research_profile::{CanonicalBytes, canonical_text, frequency_tag};

    let err = |detail: String| LabError::DistributedResearch {
        code: DistributedResearchErrorCode::InvalidResult,
        detail,
    };
    let _ = canonical_text(market, "market").map_err(err)?;
    let operators = alfars_expr::OperatorRegistry::platform();
    let checked = alfars_expr::parse_checked_program(expression, &operators).map_err(|error| {
        err(format!(
            "recommended factor expression is invalid: {error:?}"
        ))
    })?;
    checked
        .exact_matches_registry(&operators)
        .map_err(|error| {
            err(format!(
                "recommended factor definition is invalid: {error:?}"
            ))
        })?;
    checked.require_executable(&operators).map_err(|error| {
        err(format!(
            "recommended factor definition is invalid: {error:?}"
        ))
    })?;
    let expr = checked.normalized();
    expr.admit().map_err(|error| {
        err(format!(
            "recommended factor definition is invalid: {error:?}"
        ))
    })?;
    let canonical_expression =
        expr.canonical_for_version("expr-canonical-v2")
            .map_err(|error| {
                err(format!(
                    "recommended factor definition is invalid: {error:?}"
                ))
            })?;
    let closure = collect_operator_closure(&expr.operators(), &operators).map_err(|detail| {
        err(format!(
            "recommended factor definition is invalid: {detail}"
        ))
    })?;
    let mut dependency_fields = expr.inputs();
    for entry in &closure {
        let operator = operators.get(&entry.operator_id).ok_or_else(|| {
            err(format!(
                "recommended factor definition unknown operator '{}'",
                entry.operator_id.0
            ))
        })?;
        for dependency in &operator.dependencies {
            if let alfars_expr::OperatorDepKind::Field(field) = &dependency.kind {
                dependency_fields.push(field.clone());
            }
        }
    }
    dependency_fields.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
    dependency_fields.dedup_by(|left, right| left.0 == right.0);

    let mut identity = CanonicalBytes::domain(b"alfars.factor-definition\0");
    identity.string(&canonical_expression);
    identity.string("expr-canonical-v2");
    identity.string("expr-construction-v1");
    identity.len(closure.len()).map_err(err)?;
    for entry in &closure {
        identity.string(&entry.operator_id.0);
        identity.u32(entry.operator_version.0);
        identity.string(&entry.contract_fingerprint);
        identity.u16(entry.construction_schema_version);
        identity.string(&entry.construction_fingerprint);
    }
    identity.u16(frequency_tag(checked.root_frequency()));
    identity.u8(0); // cs_pipeline = None
    identity.len(dependency_fields.len()).map_err(err)?;
    for field in &dependency_fields {
        identity.string(&field.0);
    }
    let id = FactorDefinitionId::from_digest(identity.as_bytes());
    Ok((id.as_str().to_string(), canonical_expression))
}

//! Private CR-193 typed economics. Compact receipts do not implement BacktestEvidence.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::records::*;
use crate::records::{FactorAllocationStage, FactorBacktestRecord};
use crate::{
    AlfarsLab, ErrorClass, GateKind, GateRequest, GateVerdict, LabError, RetryPolicy, TaskGraph,
    TaskId, TaskKind, TaskSpec, scheduler,
};
use alfars_core::time::{DateRange, Duration};
use alfars_data::legacy::research::factor_inputs::DailyFactorInputs;
use alfars_diag::legacy::factor_evidence::{
    EvidenceState, FactorEvidenceInput, FactorPanelEvidence, LabelCaliber, SensitivityDeclaration,
    StrictFactorTestReport, build_factor_label_evidence, strict_factor_test,
};

fn invalid(detail: impl Into<String>) -> LabError {
    LabError::Internal(format!("named Mine economics: {}", detail.into()))
}

fn resource(detail: impl Into<String>) -> LabError {
    LabError::ResourceLimit {
        detail: format!("named Mine economics: {}", detail.into()),
    }
}

/// Construction is restricted to the complete checked ownership ledger.
/// A measured process RSS or a caller-provided estimated peak cannot issue it.
pub(super) struct NamedEconomicsAdmission {
    economic_owner: String,
    task_cap: u64,
    retained_common_bytes: u64,
}

pub(super) fn named_economics_admission(
    plan: &NamedMinePlanV1,
    economic: &NamedMineEconomicInputV1,
    retained_input_bytes: u64,
) -> Result<NamedEconomicsAdmission, LabError> {
    plan.validate()?;
    economic.verify_fingerprint()?;
    scheduler::factor_allocation_plan_with_source(
        economic.execution_axis.dates.len(),
        economic.execution_axis.instruments.len(),
        retained_input_bytes,
        plan.limits.max_task_allocation_bytes,
        economic.caliber_spec.share_exchange.as_ref(),
    )?;
    // The mandatory station plan omits nested validation JSON capacities and
    // retained valuation strings. Do not manufacture a grant from that floor.
    Err(resource(
        "capacity ledger is incomplete for dense validation and codec owners",
    ))
}

struct EconomicScope<'a> {
    lab: &'a mut AlfarsLab,
    inputs: Option<Arc<DailyFactorInputs>>,
}

impl Drop for EconomicScope<'_> {
    fn drop(&mut self) {
        self.lab.onboarding_inputs = None;
        if let Some(env) = self.lab.data_env.as_mut() {
            env.onboarding_inputs = None;
            env.onboarding_execution_window = None;
        }
        // Drop both Lab owners before releasing this final operation owner.
        self.inputs.take();
    }
}

fn contained(inner: DateRange, outer: DateRange) -> bool {
    inner.start >= outer.start && inner.end <= outer.end
}

impl NamedMineEconomicInputV1 {
    pub(super) fn validate_for(
        &self,
        plan: &NamedMinePlanV1,
        roster: &NamedMineRosterV1,
        binding: &NamedMineEvaluationBindingV1,
    ) -> Result<(), LabError> {
        self.verify_fingerprint()?;
        plan.validate()?;
        roster.verify_fingerprint()?;
        binding.verify_fingerprint()?;
        let as_of_micros = self
            .cutoff_micros
            .checked_sub(1)
            .ok_or_else(|| invalid("economic cutoff has no admitted query instant"))?;
        if self.plan_owner != plan.deterministic_fingerprint
            || roster.plan_owner != plan.deterministic_fingerprint
            || self.roster_owner != roster.deterministic_fingerprint
            || binding.plan_owner != self.plan_owner
            || binding.roster_owner != self.roster_owner
            || binding.economic_input_owner != self.deterministic_fingerprint
            || self.windows != plan.economic_windows
            || self.required_fields != plan.required_fields
            || self.cutoff_micros != plan.cutoff_micros
            || self.windows.calculation != plan.profile.window
            || self.windows.projection != plan.profile.window
            || self.windows.execution != plan.profile.window
            || self.caliber_spec.evaluation_plan != self.windows.scoring
            || self.caliber_spec.max_task_allocation_bytes != plan.limits.max_task_allocation_bytes
            || self.test_declaration_fingerprint
                != self
                    .caliber_spec
                    .test_declaration_fingerprint()
                    .map_err(|e| invalid(format!("frozen strict declaration invalid: {e:?}")))?
            || self.calculation_axis.dates != self.projection_axis.dates
            || self.projection_axis.dates != self.execution_axis.dates
            || self.input_version.dates != self.calculation_axis.dates
            || self.input_version.instruments != self.calculation_axis.instruments
            || self.input_version.as_of_micros != as_of_micros
            || self.observation_fingerprint.is_empty()
        {
            return Err(invalid("economic input ownership or methodology mismatch"));
        }
        self.caliber_spec
            .validate()
            .map_err(|e| invalid(format!("frozen strict specification: {e:?}")))?;
        for (axis, coverage) in [
            (&self.calculation_axis, &self.calculation_coverage),
            (&self.execution_axis, &self.execution_coverage),
        ] {
            if axis.dates.is_empty()
                || axis.instruments.is_empty()
                || axis.participation.len() != axis.dates.len()
                || axis.mask_fingerprint.is_empty()
                || axis.dates.windows(2).any(|pair| pair[0] >= pair[1])
                || axis.instruments.windows(2).any(|pair| pair[0] >= pair[1])
                || axis.dates.len() != coverage.days.len()
                || coverage
                    .listing_source
                    .as_ref()
                    .is_none_or(|source| source.as_of.micros() != as_of_micros)
                || axis
                    .dates
                    .iter()
                    .zip(&coverage.days)
                    .any(|(date, day)| date.date() != day.date)
                || axis.participation.iter().any(|members| {
                    members
                        .iter()
                        .any(|id| axis.instruments.binary_search(id).is_err())
                })
            {
                return Err(invalid(
                    "economic axis is absent, unordered or crosses coverage",
                ));
            }
        }
        if self.projection_axis != self.calculation_axis
            || self
                .calculation_axis
                .instruments
                .iter()
                .any(|id| self.execution_axis.instruments.binary_search(id).is_err())
        {
            return Err(invalid("economic projection or successor axis mismatch"));
        }
        Ok(())
    }
}

impl AlfarsLab {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::local_mine::named) fn named_mine_evaluate_candidate(
        &mut self,
        plan: &NamedMinePlanV1,
        roster: &NamedMineRosterV1,
        binding: &NamedMineEvaluationBindingV1,
        economic: &NamedMineEconomicInputV1,
        ordinal: usize,
        inputs: Arc<DailyFactorInputs>,
        admission: NamedEconomicsAdmission,
    ) -> Result<NamedMineEconomicRecordV1, LabError> {
        self.ensure_open()?;
        economic.validate_for(plan, roster, binding)?;
        let candidate = roster
            .candidates
            .get(ordinal)
            .ok_or_else(|| invalid("candidate ordinal is outside the frozen roster"))?;
        if candidate.universe != plan.profile.universe || candidate.market != plan.profile.market {
            return Err(invalid("candidate scope differs from the frozen profile"));
        }
        if self.factor_research_profile.as_ref() != Some(&plan.profile) {
            return Err(invalid(
                "configured research profile changed after planning",
            ));
        }
        let context = self
            .research_ctx()
            .ok_or_else(|| invalid("research cutoff absent"))?;
        let (as_of, _) = scheduler::research_panel_query(context)?;
        let data_range = self
            .data_range
            .ok_or_else(|| invalid("Lab data range absent"))?;
        let last_session_start = u64::from(economic.windows.execution.end.days())
            .checked_mul(86_400_000_000)
            .ok_or_else(|| invalid("execution cutoff coordinate overflow"))?;
        if self.cutoff.map(|cutoff| cutoff.micros()) != Some(economic.cutoff_micros)
            || as_of.micros() != economic.input_version.as_of_micros
            || last_session_start >= economic.cutoff_micros
            || u64::from(context.generation()) != economic.generation
            || !contained(economic.windows.calculation, data_range)
            || !contained(economic.windows.execution, data_range)
            || admission.economic_owner != economic.deterministic_fingerprint
            || admission.task_cap != plan.limits.max_task_allocation_bytes
            || inputs.dates() != economic.execution_axis.dates
            || inputs.instruments() != economic.execution_axis.instruments
            || inputs.participation != economic.execution_axis.participation
            || inputs.mask_fingerprint != economic.execution_axis.mask_fingerprint
            || inputs.observation_fingerprint != economic.observation_fingerprint
        {
            return Err(invalid(
                "live Data, cutoff, task range or allocation binding changed",
            ));
        }
        if self.onboarding_inputs.is_some()
            || self.data_env.as_ref().is_some_and(|env| {
                env.onboarding_inputs.is_some() || env.onboarding_execution_window.is_some()
            })
        {
            return Err(invalid("another bounded preparation is active"));
        }
        let reservation = self.reserve_factor_candidate(candidate)?;
        let release = self
            .registry
            .stable_input_for_local(&reservation.local_factor_id)
            .cloned()
            .ok_or_else(|| invalid("checked release input absent"))?;
        let mut request = self.default_factor_batch_request(vec![candidate.clone()], None, None)?;
        request.max_task_allocation_bytes = plan.limits.max_task_allocation_bytes;
        request.share_exchange = economic.caliber_spec.share_exchange.clone();
        let spec = Self::strict_backtest_for_candidate(&request, &reservation, candidate)?;
        let mut expected = economic.caliber_spec.clone();
        expected.expected_factor_id = reservation.local_factor_id.as_u64().to_string();
        expected.expected_base_factor_key = spec.expected_base_factor_key.clone();
        expected.expected_direction = candidate.direction;
        if spec != expected
            || spec
                .test_declaration_fingerprint()
                .map_err(|e| invalid(format!("strict declaration: {e:?}")))?
                != economic.test_declaration_fingerprint
        {
            return Err(invalid(
                "reserved strict specification changed frozen methodology",
            ));
        }
        let spec_json = serde_json::to_string(&spec).map_err(|e| invalid(e.to_string()))?;
        let factor_id = reservation.local_factor_id.as_u64().to_string();
        let task = |name: &str, kind, task_inputs, depends_on| TaskSpec {
            id: TaskId::new(name),
            kind,
            inputs: task_inputs,
            outputs: Vec::new(),
            retry: RetryPolicy {
                error_class: ErrorClass::NonRetryable,
                max_attempts: 0,
                backoff: Duration::from_micros(0),
            },
            depends_on,
        };
        let graph = TaskGraph {
            tasks: vec![
                task(
                    "named-factor",
                    TaskKind::FactorRun,
                    vec![
                        factor_id.clone(),
                        candidate.expression.clone(),
                        candidate.market.clone(),
                    ],
                    vec![],
                ),
                task(
                    "named-t2",
                    TaskKind::FactorBacktestRun,
                    vec![spec_json.clone()],
                    vec![TaskId::new("named-factor")],
                ),
                task(
                    "named-diag",
                    TaskKind::DiagRun,
                    vec![factor_id],
                    vec![TaskId::new("named-factor"), TaskId::new("named-t2")],
                ),
            ],
            edges: Vec::new(),
            version: "named-mine-typed-economics.v1".into(),
            concurrency_rules: Vec::new(),
        };
        scheduler::validate_graph(&graph)?;
        scheduler::validate_task_windows(&graph.tasks, self.data_range)?;
        let gate = self.gate_with(
            &GateRequest {
                kind: GateKind::SubmitGate,
                inputs: Vec::new(),
            },
            false,
        );
        if let GateVerdict::Block { reason } = &gate.verdict {
            self.append_ritual(
                &format!("gate:{:?}:blocked:{reason}", gate.request.kind),
                &alfars_audit::AuditEventKind::ParamChange,
            )?;
            return Err(LabError::GateBlocked {
                reason: reason.clone(),
            });
        }
        self.append_ritual(
            &format!("gate:{:?}:pass", gate.request.kind),
            &alfars_audit::AuditEventKind::ParamChange,
        )?;
        drop(graph);
        let env = self
            .data_env
            .as_mut()
            .ok_or_else(|| invalid("configured Data absent"))?;
        let remaining = admission
            .task_cap
            .checked_sub(inputs.retained_allocation_bytes)
            .and_then(|n| n.checked_sub(admission.retained_common_bytes))
            .ok_or_else(|| resource("retained input owners exhaust the task grant"))?;
        inputs
            .verify_admitted_history(&env.env, &economic.calculation_coverage, remaining)
            .map_err(|e| scheduler::data_resource_error("named economic calculation owner", e))?;
        inputs
            .verify_admitted_history(&env.env, &economic.execution_coverage, remaining)
            .map_err(|e| scheduler::data_resource_error("named economic execution owner", e))?;
        inputs
            .validate_execution_prices(&env.env, economic.windows.execution)
            .map_err(|e| scheduler::data_resource_error("named execution prices", e))?;
        scheduler::factor_allocation_plan_with_source(
            inputs.dates().len(),
            inputs.instruments().len(),
            inputs.retained_allocation_bytes,
            admission.task_cap,
            spec.share_exchange.as_ref(),
        )?;
        env.onboarding_inputs = Some(Arc::clone(&inputs));
        env.onboarding_execution_window = Some(economic.windows.execution);
        self.onboarding_inputs = Some((
            economic.deterministic_fingerprint.clone(),
            Arc::clone(&inputs),
        ));
        let scope = EconomicScope {
            lab: self,
            inputs: Some(inputs),
        };
        let mut produced = BTreeMap::new();
        let result = (|| {
            let inputs = scope
                .inputs
                .as_ref()
                .expect("scope retains Data until Drop");
            let env = scope
                .lab
                .data_env
                .as_mut()
                .ok_or_else(|| invalid("configured Data absent"))?;
            let factor = crate::strat_lgbm_research::library::calculate_library_feature_bound(
                None,
                candidate,
                &reservation,
                &release.release,
                &env.env.registry,
                &env.env.symbol_ids,
                inputs,
                &alfars_expr::OperatorRegistry::platform(),
                economic.windows.projection,
                admission.retained_common_bytes,
                admission.task_cap,
            )?;
            produced.insert(
                "factorvalue".into(),
                factor.deterministic_fingerprint().into(),
            );
            let artifact = format!(
                "factorvalue:{}",
                serde_json::to_string(&factor)
                    .map_err(|e| invalid(format!("factor encoding: {e}")))?
            );
            let backtest = scheduler::assemble_factor_backtest_record(
                &[spec_json],
                &[artifact],
                &scope.lab.registry,
                Some(env),
                context,
            )?;
            backtest
                .verify_owner_integrity()
                .map_err(|e| invalid(format!("typed T2 owner: {e:?}")))?;
            if backtest.factor_instance != factor.deterministic_fingerprint()
                || backtest.factor_id != reservation.local_factor_id.as_u64().to_string()
                || backtest.config != spec
                || backtest.dates != economic.execution_axis.dates
                || backtest.instruments != economic.execution_axis.instruments
            {
                return Err(invalid(
                    "typed T2 dependency does not match the frozen candidate",
                ));
            }
            produced.insert(
                "backtest".into(),
                backtest.deterministic_fingerprint.clone(),
            );
            produced.insert(
                "serial_result".into(),
                backtest.result.payload_fingerprint.clone(),
            );
            let label_budget = backtest
                .resource_plan
                .allocations
                .iter()
                .find(|entry| entry.stage == FactorAllocationStage::PositionReturnPanel)
                .ok_or_else(|| invalid("strict label grant absent"))?
                .allocation_budget_bytes;
            let source =
                scheduler::assemble_factor_label_source(env, &factor, label_budget, context)?;
            let label = build_factor_label_evidence(
                &source,
                LabelCaliber::SameDateCloseOverExRightPrevClose,
            )
            .map_err(|e| invalid(format!("strict label evidence: {e:?}")))?;
            drop(source);
            label
                .validate()
                .map_err(|e| invalid(format!("strict label owner: {e:?}")))?;
            let label_fingerprint = label.deterministic_fingerprint.clone();
            produced.insert("label".into(), label_fingerprint.clone());
            let evidence = FactorEvidenceInput {
                factor: FactorPanelEvidence {
                    schema_version: "factor-panel-evidence.v1".into(),
                    factor_id: reservation.local_factor_id.clone(),
                    factor_key: backtest.factor_key.clone(),
                    factor_instance: backtest.factor_instance.clone(),
                    expression: factor.expression().into(),
                    direction: backtest.direction,
                    market: factor.market().into(),
                    universe: backtest.universe.clone(),
                    cutoff_fingerprint: backtest.cutoff_fingerprint.clone(),
                    generation: backtest.generation,
                    code_git_hash: backtest.code_git_hash.clone(),
                    panel: factor.panel_wire().clone(),
                    input_version: factor.stable_input_version().clone(),
                    mask_fingerprint: factor.mask_fingerprint(),
                    deterministic_fingerprint: factor.deterministic_fingerprint().into(),
                },
                label,
                backtest: &backtest,
                prefilter: None,
                inference_lag: 1,
                sensitivity: SensitivityDeclaration::NoDeclaredHyperparameters,
            };
            let report = strict_factor_test(&reservation.local_factor_id, &evidence)
                .map_err(|e| invalid(format!("strict diagnostic: {e:?}")))?;
            drop(evidence);
            produced.insert(
                "strict_report".into(),
                report.deterministic_fingerprint.clone(),
            );
            let projection = projection_from_validated(
                plan,
                economic,
                &backtest,
                factor.deterministic_fingerprint(),
                label_fingerprint,
                report,
            )?;
            drop((backtest, factor));
            Ok(projection)
        })();
        drop(scope);
        let (projection, failure) = match result {
            Ok(value) => (Some(value), None),
            Err(error) => {
                // Raw backend/provider errors can contain paths or secret-bearing
                // configuration. Preserve the bounded error class only.
                let code = if matches!(error, LabError::ResourceLimit { .. }) {
                    "ResourceLimit"
                } else {
                    "EconomicEvidenceUnavailable"
                };
                (None, Some(code.into()))
            }
        };
        let record = NamedMineEconomicRecordV1 {
            format_version: 1,
            plan_owner: plan.deterministic_fingerprint.clone(),
            roster_owner: roster.deterministic_fingerprint.clone(),
            evaluation_binding_owner: binding.deterministic_fingerprint.clone(),
            candidate_ordinal: ordinal,
            produced_owner_fingerprints: produced,
            projection,
            failure,
            deterministic_fingerprint: String::new(),
        }
        .seal()?;
        record.validate_for(plan, roster, binding, economic)?;
        Ok(record)
    }
}

fn projection_from_validated(
    plan: &NamedMinePlanV1,
    economic: &NamedMineEconomicInputV1,
    backtest: &FactorBacktestRecord,
    factor_fingerprint: &str,
    label_fingerprint: String,
    report: StrictFactorTestReport,
) -> Result<NamedMineEconomicProjectionV1, LabError> {
    let result = &backtest.result;
    let projection = NamedMineEconomicProjectionV1 {
        format_version: 1,
        source_build: plan.source_build.clone(),
        cutoff_micros: economic.cutoff_micros,
        factor_id: backtest.factor_id.clone(),
        factor_key: backtest.factor_key.clone(),
        direction: backtest.direction,
        factorvalue_fingerprint: factor_fingerprint.into(),
        label_fingerprint,
        backtest_fingerprint: backtest.deterministic_fingerprint.clone(),
        serial_result_fingerprint: result.payload_fingerprint.clone(),
        dates: result.dates.clone(),
        measurement: result.measurement.clone(),
        caliber: result.caliber,
        annualization: result.annualization.clone(),
        daily: NamedMineDailyEconomicsV1 {
            normalized_wealth: result.normalized_wealth.clone(),
            returns: result.returns.clone(),
            holding_pnl: result.holding_pnl.clone(),
            trade_pnl: result.trade_pnl.clone(),
            terminal_pnl: result.terminal_pnl.clone(),
            gross_pnl: result.gross_pnl.clone(),
            commission: result.commission.clone(),
            slippage: result.slippage.clone(),
            net_pnl: result.net_pnl.clone(),
            executed_turnover: result.executed_turnover.clone(),
        },
        performance: result.performance.clone(),
        chronology: backtest.evaluation.clone(),
        strict_report: report,
        deterministic_fingerprint: String::new(),
    }
    .seal()?;
    // Exact source-output equality precedes publication. The receipt's hash
    // cannot establish this equality after the omitted dense owners are gone.
    if projection.dates != result.dates
        || projection.measurement != result.measurement
        || projection.caliber != result.caliber
        || projection.annualization != result.annualization
        || projection.performance != result.performance
        || projection.chronology != backtest.evaluation
        || projection.daily.normalized_wealth != result.normalized_wealth
        || projection.daily.returns != result.returns
        || projection.daily.holding_pnl != result.holding_pnl
        || projection.daily.trade_pnl != result.trade_pnl
        || projection.daily.terminal_pnl != result.terminal_pnl
        || projection.daily.gross_pnl != result.gross_pnl
        || projection.daily.commission != result.commission
        || projection.daily.slippage != result.slippage
        || projection.daily.net_pnl != result.net_pnl
        || projection.daily.executed_turnover != result.executed_turnover
    {
        return Err(invalid("compact projection differs from validated T2"));
    }
    Ok(projection)
}

impl NamedMineEconomicRecordV1 {
    pub(super) fn validate_for(
        &self,
        plan: &NamedMinePlanV1,
        roster: &NamedMineRosterV1,
        binding: &NamedMineEvaluationBindingV1,
        economic: &NamedMineEconomicInputV1,
    ) -> Result<(), LabError> {
        self.verify_fingerprint()?;
        economic.validate_for(plan, roster, binding)?;
        let candidate = roster
            .candidates
            .get(self.candidate_ordinal)
            .ok_or_else(|| invalid("compact result candidate ordinal invalid"))?;
        if self.plan_owner != plan.deterministic_fingerprint
            || self.roster_owner != roster.deterministic_fingerprint
            || self.evaluation_binding_owner != binding.deterministic_fingerprint
            || self
                .produced_owner_fingerprints
                .iter()
                .any(|(role, value)| {
                    ![
                        "factorvalue",
                        "label",
                        "backtest",
                        "serial_result",
                        "strict_report",
                    ]
                    .contains(&role.as_str())
                        || value.is_empty()
                })
        {
            return Err(invalid("compact result owner join invalid"));
        }
        let Some(projection) = &self.projection else {
            if !matches!(
                self.failure.as_deref(),
                Some("ResourceLimit" | "EconomicEvidenceUnavailable")
            ) {
                return Err(invalid("failed compact result lacks a sanitized failure"));
            }
            return Ok(());
        };
        if self.failure.is_some() || self.produced_owner_fingerprints.len() != 5 {
            return Err(invalid("successful compact result has incomplete owners"));
        }
        projection.verify_fingerprint()?;
        projection
            .strict_report
            .validate()
            .map_err(|e| invalid(format!("compact strict report: {e:?}")))?;
        projection
            .annualization
            .validate_integrity()
            .map_err(|e| invalid(format!("compact annualization: {e:?}")))?;
        for (role, value) in [
            ("factorvalue", &projection.factorvalue_fingerprint),
            ("label", &projection.label_fingerprint),
            ("backtest", &projection.backtest_fingerprint),
            ("serial_result", &projection.serial_result_fingerprint),
            (
                "strict_report",
                &projection.strict_report.deterministic_fingerprint,
            ),
        ] {
            if self.produced_owner_fingerprints.get(role) != Some(value) {
                return Err(invalid("compact produced-owner fingerprint mismatch"));
            }
        }
        let report = &projection.strict_report;
        let cutoff_fingerprint = alfars_mine::source::simple_hash(&format!(
            "{:?}|{}",
            alfars_core::time::ResearchCutoff::at(alfars_core::time::Timestamp::from_micros(
                economic.cutoff_micros,
            )),
            economic.generation,
        ))
        .to_string();
        let key_matches = projection.factor_key
            == alfars_expr::parse_checked_program(
                &candidate.expression,
                &alfars_expr::OperatorRegistry::platform(),
            )
            .map_err(|e| invalid(format!("compact checked definition: {e:?}")))?
            .key()
            .0;
        if projection.source_build != plan.source_build
            || projection.cutoff_micros != economic.cutoff_micros
            || projection.dates != economic.execution_axis.dates
            || projection.direction != candidate.direction
            || !key_matches
            || projection.factor_id != report.factor_id.as_u64().to_string()
            || projection.factor_key != report.factor_key
            || projection.factorvalue_fingerprint != report.factor_instance
            || projection.backtest_fingerprint != report.backtest_fingerprint
            || report.direction != candidate.direction
            || report.expression != candidate.expression
            || report.universe != candidate.universe
            || report.market != candidate.market
            || report.generation != economic.generation
            || report.cutoff_fingerprint != cutoff_fingerprint
            || report.window.0
                != *projection
                    .dates
                    .first()
                    .ok_or_else(|| invalid("empty compact dates"))?
            || report.window.1
                != *projection
                    .dates
                    .last()
                    .ok_or_else(|| invalid("empty compact dates"))?
            || report.factor_input_version.dates != projection.dates
            || report.factor_input_version.instruments != economic.execution_axis.instruments
            || projection.caliber
                != economic
                    .caliber_spec
                    .validate()
                    .map_err(|e| invalid(format!("compact caliber: {e:?}")))?
        {
            return Err(invalid("compact projection lineage or candidate mismatch"));
        }
        let mask = &projection.measurement;
        if mask.dates != projection.dates
            || mask.measured.len() != projection.dates.len()
            || mask.exclusion.len() != projection.dates.len()
            || mask
                .measured
                .iter()
                .zip(&mask.exclusion)
                .any(|(measured, reason)| *measured != reason.is_none())
            || mask.payload_fingerprint
                != mask
                    .computed_payload_fingerprint()
                    .map_err(|e| invalid(format!("compact mask: {e:?}")))?
        {
            return Err(invalid("compact measurement mask invalid"));
        }
        for series in [
            &projection.daily.normalized_wealth,
            &projection.daily.returns,
            &projection.daily.holding_pnl,
            &projection.daily.trade_pnl,
            &projection.daily.terminal_pnl,
            &projection.daily.gross_pnl,
            &projection.daily.commission,
            &projection.daily.slippage,
            &projection.daily.net_pnl,
            &projection.daily.executed_turnover,
        ] {
            if series.len() != projection.dates.len()
                || series.iter().any(|value| !value.is_finite())
            {
                return Err(invalid("compact daily series shape or value invalid"));
            }
        }
        let mut ranges = projection
            .chronology
            .folds
            .iter()
            .flat_map(|fold| [&fold.train, &fold.validation])
            .collect::<Vec<_>>();
        ranges.push(&projection.chronology.final_holdout);
        let mut expected = economic
            .windows
            .scoring
            .folds
            .iter()
            .flat_map(|fold| [&fold.train, &fold.validation])
            .collect::<Vec<_>>();
        expected.push(&economic.windows.scoring.final_holdout);
        if ranges.len() != expected.len() || !projection.chronology.within_run_non_overlap {
            return Err(invalid("compact chronological ranges invalid"));
        }
        for (range, expected) in ranges.iter().zip(expected) {
            if &range.factor_range != expected
                || range.economic_range.start != expected.start
                || range.economic_range.end != expected.end
                || projection.dates.get(range.first_series_index) != Some(&expected.start)
                || projection.dates.get(range.last_series_index) != Some(&expected.end)
                || range.first_series_index > range.last_series_index
            {
                return Err(invalid("compact chronology endpoints changed"));
            }
        }
        let EvidenceState::Evaluated { value: chronology } = &report.chronology else {
            return Err(invalid("compact strict chronology is unavailable"));
        };
        let mut reported = chronology
            .folds
            .iter()
            .flat_map(|fold| [&fold.train, &fold.validation])
            .collect::<Vec<_>>();
        reported.push(&chronology.final_holdout);
        if reported.len() != ranges.len()
            || !chronology.within_run_non_overlap
            || !chronology.leakage_free
        {
            return Err(invalid("compact strict chronology differs from T2"));
        }
        for (range, reported) in ranges.iter().zip(reported) {
            if reported.factor_range != (range.factor_range.start, range.factor_range.end)
                || reported.economic_range != (range.economic_range.start, range.economic_range.end)
                || reported.first_series_index != range.first_series_index
                || reported.last_series_index != range.last_series_index
                || reported.performance != range.economic
            {
                return Err(invalid("compact strict chronological result join differs"));
            }
            validate_metrics(&range.economic)?;
        }
        validate_metrics(&projection.performance)?;
        if projection.performance.measurement_fingerprint != mask.payload_fingerprint
            || projection.performance.periods_per_year.to_bits()
                != projection.annualization.periods_per_year.to_bits()
            || projection.performance.first_measured_date
                != mask
                    .dates
                    .iter()
                    .zip(&mask.measured)
                    .find_map(|(day, measured)| measured.then_some(*day))
            || projection.performance.last_measured_date
                != mask
                    .dates
                    .iter()
                    .zip(&mask.measured)
                    .rev()
                    .find_map(|(day, measured)| measured.then_some(*day))
        {
            return Err(invalid("compact performance measurement join differs"));
        }
        let EvidenceState::Evaluated { value: summary } = &report.economics else {
            return Err(invalid("compact strict economics is unavailable"));
        };
        let measured =
            |metric: &alfars_executor::legacy::serial_matrix::AdditiveMetric| match metric {
                alfars_executor::legacy::serial_matrix::AdditiveMetric::Measured {
                    value, ..
                } => Some(*value),
                alfars_executor::legacy::serial_matrix::AdditiveMetric::NotApplicable {
                    ..
                } => None,
            };
        if summary.booksize.to_bits() != projection.caliber.booksize.to_bits()
            || summary.cumulative_return != measured(&projection.performance.cumulative_return)
            || summary.annualized_arithmetic_return
                != measured(&projection.performance.annualized_arithmetic_return)
            || summary.annualized_volatility
                != measured(&projection.performance.annualized_volatility)
            || summary.zero_rate_sharpe != measured(&projection.performance.zero_rate_sharpe)
            || summary.maximum_additive_drawdown
                != measured(&projection.performance.maximum_additive_drawdown)
            || summary.mean_executed_turnover
                != measured(&projection.performance.mean_executed_turnover)
            || summary.positive_return_ratio
                != measured(&projection.performance.positive_return_ratio)
        {
            return Err(invalid("compact strict economics differs from T2 summary"));
        }
        Ok(())
    }
}

fn validate_metrics(
    report: &alfars_executor::legacy::serial_matrix::AdditiveBacktestReport,
) -> Result<(), LabError> {
    if report.schema_version != "additive-backtest-report.v1"
        || !report.periods_per_year.is_finite()
        || report.periods_per_year <= 0.0
    {
        return Err(invalid("compact additive report declaration invalid"));
    }
    for metric in [
        &report.cumulative_return,
        &report.annualized_arithmetic_return,
        &report.annualized_volatility,
        &report.zero_rate_sharpe,
        &report.annualized_downside_deviation,
        &report.maximum_additive_drawdown,
        &report.mean_executed_turnover,
        &report.positive_return_ratio,
        &report.compound_cagr,
        &report.calmar_ratio,
    ] {
        if let alfars_executor::legacy::serial_matrix::AdditiveMetric::Measured {
            value,
            observation_count,
        } = metric
            && (!value.is_finite() || *observation_count == 0)
        {
            return Err(invalid("compact additive metric invalid"));
        }
    }
    Ok(())
}

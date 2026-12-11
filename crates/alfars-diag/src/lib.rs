//! Diag engine: measurement-only reports (diag-surface; algo factor-test /
//! monitor / hypothesis / attribution-exec-riskcmp). All methods are read-only
//! except HypothesisLedger bookkeeping; no control surface.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod factor_evidence;
pub mod multiple_testing;
mod strat;
pub mod tearsheet_metrics;
pub use factor_evidence::*;
pub use strat::*;

use alfars_contracts::domain_ids::audit::ArchiveId;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Clock, DateRange, ResearchCutoff, Timestamp, TradingDate};
use alfars_data::ColumnSlice;
use alfars_executor::legacy::matching::ExecSessionId;
use alfars_executor::legacy::research::FreezeEvent;
use alfars_executor::{BacktestReport, Fill, FillStatus};
use std::collections::HashMap;

pub use alfars_contracts::domain_ids::diag::{
    DiagReportId, HypothesisId, LifecycleLabel, LifecycleTransition,
};

/// Registered real fill stream (cr-045 I-16): expected per (instrument, qty) side;
/// fills are real execution reports (injected by lab orchestration).
struct ExecSessionFills {
    expected: Vec<(InstrumentId, f64)>,
    fills: Vec<Fill>,
}

pub struct DiagEngine {
    cutoff: ResearchCutoff,
    seed: u64,
    next_report: u64,
    archived_at: Timestamp,
    exec_sessions: HashMap<ExecSessionId, ExecSessionFills>,
    risk_series: HashMap<alfars_risk::RiskModelId, Vec<f64>>,
}

impl DiagEngine {
    pub fn new(clock: &dyn Clock, cutoff: ResearchCutoff) -> Self {
        let now = clock.now();
        Self {
            cutoff,
            seed: now.0,
            next_report: 0,
            archived_at: now,
            exec_sessions: HashMap::new(),
            risk_series: HashMap::new(),
        }
    }

    /// cr-045 F-6a: lab orchestration registers the real fill stream before
    /// paper close / reconciliation. Consumers = cr-045 lock tests + cr-046
    /// reconciliation/PTA orchestration.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn register_exec_session(
        &mut self,
        session: ExecSessionId,
        expected: Vec<(InstrumentId, f64)>,
        fills: Vec<Fill>,
    ) {
        self.exec_sessions
            .insert(session, ExecSessionFills { expected, fills });
    }

    /// cr-045 F-6b: lab orchestration injects the real return series (the
    /// production producer belongs to cr-047). Consumers = cr-045 lock tests
    /// + cr-047 full-chain producer.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn register_risk_series(&mut self, model: alfars_risk::RiskModelId, returns: Vec<f64>) {
        self.risk_series.insert(model, returns);
    }

    fn violates_cutoff(&self, end: TradingDate) -> bool {
        // cr-053: day-granularity cutoff judgment has a single semantic home.
        !self.cutoff.admits_research_date(end)
    }

    // F-1: external real-data anchors are verified in separate oracle suites.
    /// cr-068 (I-19~I-22): the deepened research factor test. Panel inputs
    /// (`FactorPanel` / `ScreenResult`) drive the per-day cross-sectional IC
    /// family and the T1 screen consumption section; every other input form
    /// produces an unmeasured report (None measurements, never fake values).
    pub fn factor_test(
        &self,
        factor: &alfars_contracts::domain_ids::expr::FactorId,
        inputs: &MeasurementInput,
    ) -> FactorTestReport {
        match inputs {
            MeasurementInput::FactorPanel(panel) => self.factor_test_panel(factor, panel, None),
            MeasurementInput::ScreenResult(input) => {
                self.factor_test_panel(factor, &input.panel, Some(&input.screen))
            }
            _ => self.factor_test_unmeasured(factor, matches!(inputs, MeasurementInput::Data(_))),
        }
    }

    /// Report skeleton: every measurement field None/empty (never fake
    /// values) with the static declarations carried by all paths.
    fn report_skeleton(
        &self,
        factor: &alfars_contracts::domain_ids::expr::FactorId,
        window: DateRange,
        annotated_at: TradingDate,
        label_source: &str,
        checks: Vec<CheckResult>,
        passed: Option<bool>,
    ) -> FactorTestReport {
        FactorTestReport {
            factor: factor.clone(),
            window,
            standard_window: window,
            checks,
            ic: None,
            icir: None,
            ic_series: Vec::new(),
            ic_positive_ratio: None,
            decay: None,
            fdr: Some(FdrResult {
                alpha: 0.05,
                threshold: 0.0,
                significant: vec![],
            }),
            bonferroni: Some(FdrResult {
                alpha: 0.05,
                threshold: 0.0,
                significant: vec![],
            }),
            statistical_power: None,
            coverage: None,
            missing_rate: None,
            tradability: TradabilityAnnotation {
                at: annotated_at,
                tradable: true,
                reason: None,
            },
            return_caliber: ReturnCaliber {
                arithmetic: true,
                log: false,
                gross_net: GrossNet::Gross,
            },
            label_alignment: LabelAlignmentDecl {
                tradable_at: annotated_at,
                label_source: label_source.into(),
            },
            sampling: SamplingDecl {
                full_sample: true,
                sampled_n: None,
                sampling_note: "full".into(),
            },
            overlap_cleansed: true,
            cv: CvSummary {
                scheme: alfars_executor::legacy::research::CvScheme::SingleSplit,
                folds: 1,
                // F-7: compliance flags are structural placeholders until P10
                // wires real executor-research CV (bool has no None form);
                // param_sensitivity is None (explicit, not a fake value).
                oos_present: true,
                leakage_gate: true,
                param_sensitivity: None,
            },
            layer_metrics: LayerMetrics {
                quantiles: 0,
                layer_ic: Vec::new(),
                layer_turnover: Vec::new(),
                monotonicity: 0.0,
            },
            screen: None,
            sample_size: 0,
            passed,
        }
    }

    /// Unmeasured report for non-panel inputs (F-1 placeholder window).
    /// `retired_flat_form` adds the cr-068 retirement warning for the
    /// flat-array ColumnSlice form (spec diag-surface §4: it produced a
    /// prefix-expansion pseudo IC, forbidden by I-19).
    fn factor_test_unmeasured(
        &self,
        factor: &alfars_contracts::domain_ids::expr::FactorId,
        retired_flat_form: bool,
    ) -> FactorTestReport {
        let window = DateRange::new(
            alfars_core::time::Date::from_days(1),
            alfars_core::time::Date::from_days(100),
        )
        .expect("constant DateRange(1..=100) is valid"); // policy: allow-expect
        let leak = self.violates_cutoff(TradingDate(100));
        let mut checks = Vec::new();
        if retired_flat_form {
            checks.push(CheckResult::Warn {
                metric: "input".into(),
                value: 0.0,
                message: "flat-array factor/return columns retired (cr-068, spec diag-surface §4): use MeasurementInput::FactorPanel/ScreenResult".into(),
            });
        }
        // G-3: value/threshold below are placeholder decorations (the leak
        // boolean is the real judgement); real window percentages land with
        // data wiring (DEBT-047). DEBT-048: not a measurement, declared.
        if leak {
            checks.push(CheckResult::Fail {
                metric: "cutoff".into(),
                value: 100.0,
                threshold: 50.0,
                reason: "window beyond cutoff".into(),
            });
        } else {
            checks.push(CheckResult::Pass {
                metric: "cutoff".into(),
                value: 100.0,
                threshold: 100.0,
            });
        }
        checks.push(CheckResult::Warn {
            metric: "sample".into(),
            value: 0.0,
            message: "insufficient paired samples for IC".into(),
        });
        self.report_skeleton(factor, window, TradingDate(100), "fwd", checks, Some(!leak))
    }

    /// cr-068 measured path (I-19~I-22): per-day cross-sectional Rank IC
    /// family from the factor panel + the optional T1 screen consumption
    /// section. Cutoff discipline (I-02): only cutoff-admitted days enter
    /// the IC family and the benchmark.
    fn factor_test_panel(
        &self,
        factor: &alfars_contracts::domain_ids::expr::FactorId,
        panel: &FactorPanelInput,
        screen: Option<&ScreenProduct>,
    ) -> FactorTestReport {
        let mut checks = Vec::new();
        if let Err(reason) = validate_factor_panel(panel) {
            checks.push(CheckResult::Fail {
                metric: "input".into(),
                value: 0.0,
                threshold: 0.0,
                reason,
            });
            let window = panel_window(panel).unwrap_or_else(|| {
                DateRange::new(
                    alfars_core::time::Date::from_days(1),
                    alfars_core::time::Date::from_days(1),
                )
                .expect("constant DateRange(1..=1) is valid") // policy: allow-expect
            });
            return self.report_skeleton(
                factor,
                window,
                TradingDate(1),
                "t1_vwap_to_vwap",
                checks,
                Some(false),
            );
        }
        let window = panel_window(panel).expect("validated panel has a window");
        let last_day = *panel.dates.last().expect("validated non-empty dates");
        let leak = self.violates_cutoff(last_day);
        if leak {
            checks.push(CheckResult::Fail {
                metric: "cutoff".into(),
                value: last_day.days() as f64,
                threshold: last_day.days() as f64,
                reason: "window beyond cutoff".into(),
            });
        } else {
            checks.push(CheckResult::Pass {
                metric: "cutoff".into(),
                value: last_day.days() as f64,
                threshold: last_day.days() as f64,
            });
        }
        // I-02: only cutoff-admitted days are measured.
        let admitted: Vec<usize> = (0..panel.dates.len())
            .filter(|&t| self.cutoff.admits_research_date(panel.dates[t]))
            .collect();
        let measured = measure_panel(panel, &admitted);
        let ics: Vec<f64> = measured.ic_series.iter().map(|(_, ic)| *ic).collect();
        let ic = if ics.is_empty() {
            None
        } else {
            Some(ics.iter().sum::<f64>() / ics.len() as f64)
        };
        let icir = icir_of(&ics);
        let ic_positive_ratio = if ics.len() < 2 {
            None
        } else {
            Some(ics.iter().filter(|v| **v > 0.0).count() as f64 / ics.len() as f64)
        };
        // Decay: existing A-01 63-day OLS + classification (< 20 days ->
        // None, explicit not-measured).
        let decay = ic.and_then(|_| decay_rate(&ics)).map(decay_classify);
        if ic.is_none() {
            checks.push(CheckResult::Warn {
                metric: "sample".into(),
                value: measured.pairs as f64,
                message: "insufficient paired samples for IC".into(),
            });
        }
        let screen_section = screen.and_then(|product| {
            let section = screen_section_of(product, &measured.benchmark);
            if section.is_none() {
                checks.push(CheckResult::Warn {
                    metric: "screen".into(),
                    value: 0.0,
                    message: "screen product series malformed; screen section not measured".into(),
                });
            }
            section
        });
        let mut report = self.report_skeleton(
            factor,
            window,
            panel
                .dates
                .get(admitted.last().copied().unwrap_or(0))
                .copied()
                .unwrap_or(last_day),
            "t1_vwap_to_vwap",
            checks,
            Some(!leak),
        );
        // CoverageDecl at day granularity (A-01 cr-068: days omitted for
        // insufficient pairs are declared, never silent).
        let expected = measured.measurable_days;
        let actual = measured.ic_series.len();
        report.coverage = Some(CoverageDecl {
            expected,
            actual,
            coverage_ratio: if expected == 0 {
                0.0
            } else {
                actual as f64 / expected as f64
            },
            // G-2: missing_rate derived from the computed coverage ratio.
            missing_rate: 1.0 - actual as f64 / expected.max(1) as f64,
        });
        if let Some(section) = &screen_section {
            // LayerMetrics wired from the real T1 layering (cr-068): the
            // layer means carry the per-layer mean daily return (window
            // arithmetic mean), turnover the per-layer report turnover.
            report.layer_metrics = LayerMetrics {
                quantiles: section.layers.len(),
                layer_ic: section
                    .layers
                    .iter()
                    .map(|layer| {
                        layer.returns.iter().sum::<f64>() / layer.returns.len().max(1) as f64
                    })
                    .collect(),
                layer_turnover: section
                    .layers
                    .iter()
                    .map(|layer| layer.report.turnover)
                    .collect(),
                monotonicity: section.monotonicity,
            };
        }
        report.ic = ic;
        report.icir = icir;
        report.ic_series = measured.ic_series;
        report.ic_positive_ratio = ic_positive_ratio;
        report.decay = decay;
        report.screen = screen_section;
        report.sample_size = measured.pairs;
        report
    }

    pub fn monitor(
        &self,
        factor: &alfars_contracts::domain_ids::expr::FactorId,
        at: Timestamp,
    ) -> MonitorReport {
        // No measurement input on the pub face: structural report with
        // None measurement fields (never fake values). Real measurement
        // enters via `monitor_with` (internal face).
        MonitorReport {
            factor: factor.clone(),
            at,
            drift: None,
            crowding: None,
            rolling_oos: None,
            manifold: None,
            alerts: Vec::new(),
        }
    }

    /// Internal face: real monitoring from a ColumnSlice (columns:
    /// factor values, forward returns). KS drift, rolling OOS and alert
    /// rules follow algo monitor v3 (cr-l4-018).
    #[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
    pub fn monitor_with(
        &self,
        factor: &alfars_contracts::domain_ids::expr::FactorId,
        at: Timestamp,
        slice: &ColumnSlice,
    ) -> MonitorReport {
        let mut factor_col: Vec<f64> = Vec::new();
        let mut ret_col: Vec<f64> = Vec::new();
        for (name, values) in &slice.columns {
            if name.0 == "factor" {
                factor_col = values.clone();
            }
            if name.0 == "return" {
                ret_col = values.clone();
            }
        }
        let ics: Vec<f64> = (0..factor_col.len())
            .filter_map(|i| {
                if i + 1 > factor_col.len() || i + 1 > ret_col.len() {
                    return None;
                }
                rank_ic(&factor_col[..=i], &ret_col[..=i])
            })
            .collect();
        let drift = if factor_col.len() >= 126 {
            // Algo monitor v3 A-01: baseline window = first 63 of the last
            // 126 samples, current window = last 63.
            let start = factor_col.len() - 126;
            let (d, pv) = two_sample_ks(&factor_col[start..start + 63], &factor_col[start + 63..]);
            let drift_detected = pv < 0.05;
            Some(DriftResult {
                ks_statistic: d,
                ks_pvalue: pv,
                drift_detected,
                drift_magnitude: d,
            })
        } else {
            None
        };
        let rolling = rolling_stats(&ics);
        let mut alerts = monitor_alerts(&ics);
        if let Some(drift) = &drift
            && drift.drift_detected
        {
            if drift.drift_magnitude >= 0.7 {
                alerts.push(MonitorAlert::DriftCritical {
                    magnitude: drift.drift_magnitude,
                });
            } else {
                alerts.push(MonitorAlert::DriftWarning {
                    magnitude: drift.drift_magnitude,
                });
            }
        }
        MonitorReport {
            factor: factor.clone(),
            at,
            drift,
            crowding: None,
            rolling_oos: rolling.map(|(current, trend, volatility)| RollingOOSResult {
                window_size_days: 60,
                rolling_ics: ics.clone(),
                current,
                trend,
                volatility,
            }),
            manifold: None,
            alerts,
        }
    }
    pub fn strat_cmp(
        &self,
        strategy: &alfars_contracts::domain_ids::strat_risk::StratId,
        at: Timestamp,
    ) -> StratCmpReport {
        // cr-045: time authority (at passed in; numeric dimension = DEBT-048 leftover item 2).
        StratCmpReport {
            strategy: strategy.clone(),
            at,
        }
    }

    pub fn opt_cmp(
        &self,
        weights: &[f64],
        evidence: &alfars_book::legacy::neutral_qp::OptSolveEvidence,
        neutrality: &alfars_book::legacy::neutral_qp::NeutralityInputs<'_>,
        tolerance: f64,
        max_position: Option<f64>,
    ) -> Result<OptCmpReport, String> {
        let n = weights.len();
        let k = neutrality.styles.names().len();
        if n == 0
            || weights.iter().any(|weight| !weight.is_finite())
            || neutrality.benchmark.unit_weights().len() != n
            || neutrality.industries.industries().len() != n
            || neutrality.styles.asset_keys().len() != n
            || neutrality.styles.values().len() != n.saturating_mul(k)
            || !tolerance.is_finite()
            || tolerance <= 0.0
        {
            return Err("Opt comparison owner shapes/tolerance are invalid".into());
        }
        let weight_sum_residual = (weights.iter().sum::<f64>() - 1.0).abs();
        let upper = max_position.unwrap_or(1.0);
        if !upper.is_finite() || upper <= 0.0 || upper > 1.0 {
            return Err("Opt comparison maximum position is invalid".into());
        }
        let max_bound_residual = weights
            .iter()
            .map(|weight| (-*weight).max(*weight - upper).max(0.0))
            .fold(0.0, f64::max);
        let mut groups: std::collections::BTreeMap<&str, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (asset, industry) in neutrality.industries.industries().iter().enumerate() {
            groups.entry(industry).or_default().push(asset);
        }
        let max_industry_residual = groups
            .values()
            .map(|assets| {
                assets
                    .iter()
                    .map(|asset| weights[*asset] - neutrality.benchmark.unit_weights()[*asset])
                    .sum::<f64>()
                    .abs()
            })
            .fold(0.0, f64::max);
        let max_style_residual = (0..k)
            .map(|style| {
                (0..n)
                    .map(|asset| {
                        (weights[asset] - neutrality.benchmark.unit_weights()[asset])
                            * neutrality.styles.values()[asset * k + style]
                    })
                    .sum::<f64>()
                    .abs()
            })
            .fold(0.0, f64::max);
        let status = evidence.status().to_string();
        if status != "solved"
            || [
                weight_sum_residual,
                max_industry_residual,
                max_style_residual,
                max_bound_residual,
            ]
            .into_iter()
            .any(|residual| !residual.is_finite() || residual > tolerance)
        {
            return Err(
                "Opt comparison independently rejects status or constraint residuals".into(),
            );
        }
        let mut report = OptCmpReport {
            solve_evidence_fingerprint: evidence.deterministic_fingerprint(),
            weight_artifact_fingerprint: evidence.weight_content_id().to_string(),
            status,
            weight_sum_residual,
            max_industry_residual,
            max_style_residual,
            max_bound_residual,
            tolerance,
            deterministic_fingerprint: String::new(),
        };
        report.deterministic_fingerprint = report.computed_fingerprint();
        Ok(report)
    }

    #[expect(
        clippy::todo,
        reason = "DEBT-046 (2026-08-08 ruling): intentional panic until covariance/liquidity/risk-model input channels land; no fake measurements"
    )]
    pub fn portfolio_cmp(
        &self,
        _view: &alfars_contracts::domain_ids::strat_risk::NetPositionView,
        _at: Timestamp,
    ) -> PortfolioCmpReport {
        todo!("DEBT-046: NetPositionView accessors pending")
    }

    /// cr-045 I-16: real computation (gross aggregation + per-instrument
    /// absolute side difference); unregistered session -> explicit NaN (not
    /// computable), never a fake nonzero measurement. cancel_rate is always 0
    /// for internal bar-batch matching = a real zero (R2-N2; the real venue
    /// return channel arrives with DEBT-047).
    pub fn exec_cmp(&self, session: &ExecSessionId, _at: Timestamp) -> ExecCmpReport {
        let Some(reg) = self.exec_sessions.get(session) else {
            return ExecCmpReport {
                session: *session,
                fills: vec![],
                expected_qty: f64::NAN,
                actual_qty: f64::NAN,
                deviation: f64::NAN,
                cancel_rate: f64::NAN,
                order_cancel_ratio: f64::NAN,
                close_auction_participation_impact: None,
                calibration: None,
            };
        };
        let expected_qty: f64 = reg.expected.iter().map(|(_, q)| q.abs()).sum();
        let actual_fills: Vec<&Fill> = reg
            .fills
            .iter()
            .filter(|f| matches!(f.status, FillStatus::Filled | FillStatus::Partial { .. }))
            .collect();
        let actual_qty: f64 = actual_fills.iter().map(|f| f.filled_qty.abs()).sum();
        let mut exp_map: HashMap<u64, f64> = HashMap::new();
        for (ins, q) in &reg.expected {
            *exp_map.entry(ins.as_u64()).or_insert(0.0) += q;
        }
        let mut act_map: HashMap<u64, f64> = HashMap::new();
        for f in &actual_fills {
            *act_map.entry(f.instrument.as_u64()).or_insert(0.0) += f.filled_qty;
        }
        let mut keys: Vec<u64> = exp_map.keys().chain(act_map.keys()).copied().collect();
        keys.sort_unstable();
        keys.dedup();
        let deviation: f64 = keys
            .iter()
            .map(|k| {
                (act_map.get(k).copied().unwrap_or(0.0) - exp_map.get(k).copied().unwrap_or(0.0))
                    .abs()
            })
            .sum();
        ExecCmpReport {
            session: *session,
            fills: reg.fills.clone(),
            expected_qty,
            actual_qty,
            deviation,
            cancel_rate: 0.0,
            order_cancel_ratio: 0.0,
            close_auction_participation_impact: None,
            calibration: None,
        }
    }

    pub fn pta(&mut self, session: &ExecSessionId, at: Timestamp) -> PTAReport {
        self.next_report += 1;
        PTAReport {
            id: PtaId(self.next_report),
            at,
            exec: self.exec_cmp(session, at),
            archive_id: ArchiveId(self.seed + self.next_report),
        }
    }

    /// cr-045 I-17: real computation — σ = sample stddev of the registered
    /// return series; var_threshold = 1.645×σ (95% one-tailed);
    /// var_hit_rate = count(r < −threshold)/n. Unregistered -> NaN.
    /// model_drift/validation follow real risk-model inputs (later batches).
    pub fn risk_model_cmp(
        &self,
        model: &alfars_risk::RiskModelId,
        at: Timestamp,
    ) -> RiskModelCmpReport {
        let Some(returns) = self.risk_series.get(model) else {
            return RiskModelCmpReport {
                model: *model,
                at,
                var_hit_rate: f64::NAN,
                model_drift: None,
                validation: vec![],
            };
        };
        let n = returns.len() as f64;
        let mean = returns.iter().sum::<f64>() / n;
        let var = returns.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / n;
        let sigma = var.sqrt();
        let threshold = 1.645 * sigma;
        let hits = returns.iter().filter(|r| **r < -threshold).count();
        let hit_rate = if n > 0.0 { hits as f64 / n } else { f64::NAN };
        RiskModelCmpReport {
            model: *model,
            at,
            var_hit_rate: hit_rate,
            model_drift: None,
            validation: vec![],
        }
    }

    /// cr-045 I-18 (owned by DiagEngine in the authoritative signature table):
    /// autopsy is a real computation; archived_at derives from the DiagEngine
    /// construction clock (R2-F8, frozen signature unchanged).
    pub fn autopsy(&self, id: &HypothesisId, terminal: &TerminalMetrics) -> AutopsyReport {
        AutopsyReport {
            subject: *id,
            archived_at: self.archived_at,
            final_label: LifecycleLabel::Archived,
            failure_mode: classify_failure(terminal),
            confidence: autopsy_confidence(terminal),
            terminal: terminal.clone(),
            lessons: vec![],
        }
    }

    pub fn produce_report(&mut self, parts: &DiagReportParts) -> DiagReport {
        self.next_report += 1;
        let mut r = DiagReport {
            at: parts.at,
            cutoff: self.cutoff,
            factor_test: None,
            monitor: None,
            strat_cmp: None,
            opt_cmp: None,
            portfolio_cmp: None,
            exec_cmp: None,
            risk_model_cmp: None,
            hypothesis: None,
            archive_id: Some(ArchiveId(self.seed + self.next_report)),
        };
        for part in &parts.parts {
            match part {
                DiagPart::FactorTest(x) => r.factor_test = Some(x.clone()),
                DiagPart::Monitor(x) => r.monitor = Some(x.clone()),
                DiagPart::StratCmp(x) => r.strat_cmp = Some(x.clone()),
                DiagPart::OptCmp(x) => r.opt_cmp = Some(x.clone()),
                // DEBT-046: PortfolioCmpReport cannot be cloned (NetPositionView opaque);
                // portfolio_cmp stays None until lane3 wiring.
                DiagPart::PortfolioCmp(_x) => r.portfolio_cmp = None,
                DiagPart::ExecCmp(x) => r.exec_cmp = Some(x.clone()),
                DiagPart::RiskModelCmp(x) => r.risk_model_cmp = Some(x.clone()),
                DiagPart::Hypothesis(x) => r.hypothesis = Some(x.clone()),
            }
        }
        r
    }
}

#[allow(clippy::large_enum_variant)]
pub enum MeasurementInput {
    Factor(alfars_expr::FactorValue),
    Signal(alfars_contracts::alpha::signal::SignalHealth),
    Book(alfars_book::BookId),
    Portfolio(alfars_contracts::domain_ids::strat_risk::NetPositionView),
    Exec(alfars_executor::legacy::matching::ExecReport),
    Risk(alfars_risk::legacy::book_compat::RiskAssessment),
    Data(alfars_data::ColumnSlice),
    /// cr-068 (spec diag-surface §1.1): research factor-test input — the
    /// factor panel product (date × instrument value plane + per-cell
    /// missing/mask plane + mask fingerprint) plus the market panel
    /// reference the T+1 forward returns derive from (algo factor-test
    /// A-01 cr-068 caliber).
    FactorPanel(FactorPanelInput),
    /// cr-068 (spec diag-surface §1.1): the T1 matrix-screen product plus
    /// the factor panel. One `factor_test` call produces both the IC family
    /// (panel-driven) and the screen consumption section, so the panel
    /// travels inside this variant.
    ScreenResult(ScreenResultInput),
}

/// cr-068 (I-19): research factor panel — row-major date × instrument value
/// plane, the per-cell missing plane (`NotInUniverse` marks the day
/// membership mask), the participation-mask fingerprint, and the market
/// panel reference for the T+1 forward-return derivation.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorPanelInput {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub values: Vec<Option<f64>>,
    pub missing: Vec<Option<MissingReason>>,
    pub mask_fingerprint: Option<String>,
    pub market: MarketPanelRef,
}

/// cr-068: market panel reference for the T+1 vwap-to-vwap forward-return
/// derivation (measurement prep, algo factor-test A-01 cr-068). `dates`
/// must cover the factor date axis as an exact prefix and may extend one
/// tail day (the last factor day's T+1 leg); `vwap` is row-major date ×
/// instrument, None = missing or masked cell (that-day exclusion, pairwise
/// complete).
#[derive(Debug, Clone, PartialEq)]
pub struct MarketPanelRef {
    pub dates: Vec<TradingDate>,
    pub instruments: Vec<InstrumentId>,
    pub vwap: Vec<Option<f64>>,
}

/// cr-068: `ScreenResult` payload — the factor panel (IC family source) +
/// the T1 screen product (consumed, never recomputed, I-20).
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenResultInput {
    pub panel: FactorPanelInput,
    pub screen: ScreenProduct,
}

/// cr-068: the T1 screen product fields diag consumes (spec diag-surface
/// §1.1: layers/long_short/legs/diagnostics as finalized by cr-058).
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenProduct {
    pub layers: Vec<LayerSummary>,
    pub long_short: LongShortSection,
    pub freeze_events: Vec<FreezeEvent>,
}

pub struct DiagReport {
    pub at: Timestamp,
    pub cutoff: ResearchCutoff,
    pub factor_test: Option<FactorTestReport>,
    pub monitor: Option<MonitorReport>,
    pub strat_cmp: Option<StratCmpReport>,
    pub opt_cmp: Option<OptCmpReport>,
    pub portfolio_cmp: Option<PortfolioCmpReport>,
    pub exec_cmp: Option<ExecCmpReport>,
    pub risk_model_cmp: Option<RiskModelCmpReport>,
    pub hypothesis: Option<HypothesisVerdict>,
    pub archive_id: Option<ArchiveId>,
}

pub struct DiagReportParts {
    pub at: Timestamp,
    pub cutoff: ResearchCutoff,
    pub parts: Vec<DiagPart>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagError {
    CutoffViolation,
    UnknownSubject,
    OosReuse,
    InvalidInput,
    ResourceLimit,
    Internal,
}

impl From<alfars_core::codec::wire::WireError> for DiagError {
    fn from(error: alfars_core::codec::wire::WireError) -> Self {
        match error {
            alfars_core::codec::wire::WireError::InvalidInput
            | alfars_core::codec::wire::WireError::NonCanonical => Self::InvalidInput,
            alfars_core::codec::wire::WireError::SizeLimit => Self::ResourceLimit,
            alfars_core::codec::wire::WireError::Internal => Self::Internal,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FactorTestReport {
    pub factor: alfars_contracts::domain_ids::expr::FactorId,
    pub window: DateRange,
    pub standard_window: DateRange,
    pub checks: Vec<CheckResult>,
    pub ic: Option<f64>,
    pub icir: Option<f64>,
    /// cr-068 (I-19): per-day cross-sectional Rank IC series — that-day
    /// members only, average ranks, pairwise complete; days with < 2 pairs
    /// are omitted (declared via `coverage`).
    pub ic_series: Vec<(TradingDate, f64)>,
    /// cr-068: share of IC > 0 days; series < 2 days -> None.
    pub ic_positive_ratio: Option<f64>,
    pub decay: Option<DecayClassification>,
    pub fdr: Option<FdrResult>,
    pub bonferroni: Option<FdrResult>,
    pub statistical_power: Option<f64>,
    pub coverage: Option<CoverageDecl>,
    pub missing_rate: Option<f64>,
    pub tradability: TradabilityAnnotation,
    pub return_caliber: ReturnCaliber,
    pub label_alignment: LabelAlignmentDecl,
    pub sampling: SamplingDecl,
    pub overlap_cleansed: bool,
    pub cv: CvSummary,
    pub layer_metrics: LayerMetrics,
    /// cr-068: T1 product consumption section; None = IC family only.
    pub screen: Option<ScreenSection>,
    pub sample_size: usize,
    pub passed: Option<bool>,
}

/// cr-068 (spec diag-surface §1.2): T1 layered-screen consumption section.
/// `layers`/`long_short`/`freeze_events` pass through from the screen
/// product bitwise (I-20 — diag never re-runs the backtest/matching);
/// projections, benchmark/excess and monotonicity are diag's own
/// measurement job (algo factor-test A-01 cr-068).
#[derive(Debug, Clone, PartialEq)]
pub struct ScreenSection {
    pub layers: Vec<LayerSummary>,
    pub long_short: LongShortSection,
    /// Top-layer standalone long projection: returns == top layer returns
    /// (bitwise, I-21), NAV = Compound projection.
    pub long_only: LegProjection,
    /// Short-leg standalone projection: returns == `short_leg` returns
    /// (Additive contribution caliber, I-21), NAV = Compound projection.
    /// Caliber declaration: the projection is NOT a real short portfolio
    /// (no borrow fee / margin / forced-cover modeling).
    pub short_only: LegProjection,
    /// Equal-weight universe benchmark daily returns (I-22: same return
    /// panel, same mask as the IC family).
    pub benchmark: Vec<(TradingDate, f64)>,
    /// Per-layer + long-short daily excess vs the benchmark + information
    /// ratio.
    pub excess: Vec<LayerExcess>,
    /// Spearman of layer-mean daily return vs layer index (A-01: layer mean
    /// = arithmetic mean over the window).
    pub monotonicity: f64,
    /// Suspension-freeze trail, passed through from the screen diagnostics.
    pub freeze_events: Vec<FreezeEvent>,
}

/// cr-068: one screen layer, consumed as produced (bin/nav/returns/report —
/// the executor `BacktestReport` 8 metrics pass through unchanged, I-20).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerSummary {
    pub bin: usize,
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
}

/// cr-068: one long-short leg series (nav/returns/report), consumed as
/// produced.
#[derive(Debug, Clone, PartialEq)]
pub struct LegSeries {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
}

/// cr-068: the long-short family (composite + two legs + direction),
/// consumed as produced (I-20); the executor I-43/I-44 leg decomposition
/// and Additive caliber are carried, never re-derived.
#[derive(Debug, Clone, PartialEq)]
pub struct LongShortSection {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
    pub spread: f64,
    pub long_leg: LegSeries,
    pub short_leg: LegSeries,
    pub direction: String,
}

/// cr-068 (I-21): standalone leg projection — returns from the source
/// series, NAV compounded from capital (nav(t+1) = nav(t) × (1 + r(t))),
/// the 8 metrics recomputed on the projection series via the existing
/// `BacktestReport` formulas (measurement, not a backtest).
#[derive(Debug, Clone, PartialEq)]
pub struct LegProjection {
    pub nav: Vec<(TradingDate, f64)>,
    pub returns: Vec<f64>,
    pub report: BacktestReport,
    pub caliber: ProjectionCaliber,
}

/// cr-068: projection caliber marker (closed enum; caliber extensions need
/// a CR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionCaliber {
    CompoundProjection,
}

/// cr-068 (I-22): one layer's (or the long-short's) daily excess vs the
/// equal-weight universe benchmark plus its information ratio.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerExcess {
    /// Same naming convention as `FreezeEvent.matrix` ("layer:{bin}" /
    /// "long_short").
    pub subject: String,
    pub series: Vec<(TradingDate, f64)>,
    pub information_ratio: Option<f64>,
}

// ---------------------------------------------------------------------------
// cr-068: DiagRun artifact wire — the screen section rides the "diag:"
// artifact as JSON so the lab result projection (and the Python read
// surface) re-materializes it without re-running the measurement. The
// codec is field-faithful (I-20 bitwise passthrough survives the round
// trip): dates as trading-day integers, report metrics verbatim.
// ---------------------------------------------------------------------------

fn series_to_wire(series: &[(TradingDate, f64)]) -> serde_json::Value {
    serde_json::Value::Array(
        series
            .iter()
            .map(|(d, v)| serde_json::json!([d.days(), v]))
            .collect(),
    )
}

fn series_from_wire(value: &serde_json::Value) -> Result<Vec<(TradingDate, f64)>, String> {
    value
        .as_array()
        .ok_or_else(|| "series must be a [[day, value]] array".to_string())?
        .iter()
        .map(|row| {
            let pair = row
                .as_array()
                .ok_or_else(|| "series row must be [day, value]".to_string())?;
            let day = pair
                .first()
                .and_then(|d| d.as_u64())
                .ok_or_else(|| "series day must be an integer".to_string())?;
            let v = pair
                .get(1)
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "series value must be a float".to_string())?;
            Ok((TradingDate::from_days(day), v))
        })
        .collect()
}

fn report_to_wire(report: &BacktestReport) -> serde_json::Value {
    serde_json::json!({
        "dates": report.dates.iter().map(|d| d.days()).collect::<Vec<_>>(),
        "annualized_return": report.annualized_return,
        "sharpe_ratio": report.sharpe_ratio,
        "max_drawdown": report.max_drawdown,
        "turnover": report.turnover,
        "weight_turnover": report.weight_turnover,
        "win_rate": report.win_rate,
        "calmar_ratio": report.calmar_ratio,
        "periods_per_year": report.periods_per_year,
    })
}

fn report_from_wire(value: &serde_json::Value) -> Result<BacktestReport, String> {
    let f64_of = |key: &str| {
        value
            .get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("report.{key} must be a float"))
    };
    let dates = value
        .get("dates")
        .and_then(|d| d.as_array())
        .ok_or_else(|| "report.dates must be an array".to_string())?
        .iter()
        .map(|d| {
            d.as_u64()
                .map(TradingDate::from_days)
                .ok_or_else(|| "report.dates entries must be integers".to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(BacktestReport {
        dates,
        annualized_return: f64_of("annualized_return")?,
        sharpe_ratio: f64_of("sharpe_ratio")?,
        max_drawdown: f64_of("max_drawdown")?,
        turnover: f64_of("turnover")?,
        weight_turnover: f64_of("weight_turnover")?,
        win_rate: f64_of("win_rate")?,
        calmar_ratio: f64_of("calmar_ratio")?,
        periods_per_year: f64_of("periods_per_year")?,
    })
}

fn leg_series_to_wire(leg: &LegSeries) -> serde_json::Value {
    serde_json::json!({
        "nav": series_to_wire(&leg.nav),
        "returns": leg.returns,
        "report": report_to_wire(&leg.report),
    })
}

fn leg_series_from_wire(value: &serde_json::Value) -> Result<LegSeries, String> {
    Ok(LegSeries {
        nav: series_from_wire(
            value
                .get("nav")
                .ok_or_else(|| "leg.nav missing".to_string())?,
        )?,
        returns: value
            .get("returns")
            .and_then(|r| r.as_array())
            .ok_or_else(|| "leg.returns must be an array".to_string())?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| "leg.returns entries must be floats".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?,
        report: report_from_wire(
            value
                .get("report")
                .ok_or_else(|| "leg.report missing".to_string())?,
        )?,
    })
}

/// cr-068: ScreenSection -> artifact JSON (full payload; the pre-stage-3
/// summary form — layer/freeze COUNTS — is superseded so the Python read
/// surface can project every field).
pub fn screen_section_to_wire(section: &ScreenSection) -> serde_json::Value {
    let projection_to_wire = |p: &LegProjection| {
        serde_json::json!({
            "nav": series_to_wire(&p.nav),
            "returns": p.returns,
            "report": report_to_wire(&p.report),
            "caliber": format!("{:?}", p.caliber),
        })
    };
    serde_json::json!({
        "layers": section
            .layers
            .iter()
            .map(|layer| serde_json::json!({
                "bin": layer.bin,
                "nav": series_to_wire(&layer.nav),
                "returns": layer.returns,
                "report": report_to_wire(&layer.report),
            }))
            .collect::<Vec<_>>(),
        "long_short": {
            "nav": series_to_wire(&section.long_short.nav),
            "returns": section.long_short.returns,
            "report": report_to_wire(&section.long_short.report),
            "spread": section.long_short.spread,
            "long_leg": leg_series_to_wire(&section.long_short.long_leg),
            "short_leg": leg_series_to_wire(&section.long_short.short_leg),
            "direction": section.long_short.direction,
        },
        "long_only": projection_to_wire(&section.long_only),
        "short_only": projection_to_wire(&section.short_only),
        "benchmark": series_to_wire(&section.benchmark),
        "excess": section
            .excess
            .iter()
            .map(|excess| serde_json::json!({
                "subject": excess.subject,
                "series": series_to_wire(&excess.series),
                "information_ratio": excess.information_ratio,
            }))
            .collect::<Vec<_>>(),
        "monotonicity": section.monotonicity,
        "freeze_events": section.freeze_events,
    })
}

/// cr-068: artifact JSON -> ScreenSection (the `screen_section_to_wire`
/// inverse; malformed payloads fail closed with a named field).
pub fn screen_section_from_wire(value: &serde_json::Value) -> Result<ScreenSection, String> {
    let f64_of = |key: &str| {
        value
            .get(key)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("screen.{key} must be a float"))
    };
    let projection_of = |key: &str| -> Result<LegProjection, String> {
        let p = value
            .get(key)
            .ok_or_else(|| format!("screen.{key} missing"))?;
        let caliber = p
            .get("caliber")
            .and_then(|c| c.as_str())
            .ok_or_else(|| format!("screen.{key}.caliber must be a string"))?;
        if caliber != "CompoundProjection" {
            return Err(format!(
                "screen.{key}.caliber must be CompoundProjection, got {caliber:?}"
            ));
        }
        Ok(LegProjection {
            nav: series_from_wire(p.get("nav").ok_or_else(|| format!("{key}.nav missing"))?)?,
            returns: p
                .get("returns")
                .and_then(|r| r.as_array())
                .ok_or_else(|| format!("screen.{key}.returns must be an array"))?
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| format!("screen.{key}.returns entries must be floats"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            report: report_from_wire(
                p.get("report")
                    .ok_or_else(|| format!("screen.{key}.report missing"))?,
            )?,
            caliber: ProjectionCaliber::CompoundProjection,
        })
    };
    let layers = value
        .get("layers")
        .and_then(|l| l.as_array())
        .ok_or_else(|| "screen.layers must be an array".to_string())?
        .iter()
        .map(|layer| {
            Ok(LayerSummary {
                bin: layer
                    .get("bin")
                    .and_then(|b| b.as_u64())
                    .ok_or_else(|| "layer.bin must be an integer".to_string())?
                    as usize,
                nav: series_from_wire(
                    layer
                        .get("nav")
                        .ok_or_else(|| "layer.nav missing".to_string())?,
                )?,
                returns: layer
                    .get("returns")
                    .and_then(|r| r.as_array())
                    .ok_or_else(|| "layer.returns must be an array".to_string())?
                    .iter()
                    .map(|v| {
                        v.as_f64()
                            .ok_or_else(|| "layer.returns entries must be floats".to_string())
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                report: report_from_wire(
                    layer
                        .get("report")
                        .ok_or_else(|| "layer.report missing".to_string())?,
                )?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let ls = value
        .get("long_short")
        .ok_or_else(|| "screen.long_short missing".to_string())?;
    let excess = value
        .get("excess")
        .and_then(|e| e.as_array())
        .ok_or_else(|| "screen.excess must be an array".to_string())?
        .iter()
        .map(|entry| {
            Ok(LayerExcess {
                subject: entry
                    .get("subject")
                    .and_then(|s| s.as_str())
                    .ok_or_else(|| "excess.subject must be a string".to_string())?
                    .to_string(),
                series: series_from_wire(
                    entry
                        .get("series")
                        .ok_or_else(|| "excess.series missing".to_string())?,
                )?,
                information_ratio: entry
                    .get("information_ratio")
                    .map(|v| v.as_f64())
                    .ok_or_else(|| "excess.information_ratio missing".to_string())?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let freeze_events: Vec<FreezeEvent> = serde_json::from_value(
        value
            .get("freeze_events")
            .cloned()
            .ok_or_else(|| "screen.freeze_events missing".to_string())?,
    )
    .map_err(|error| format!("screen.freeze_events invalid: {error}"))?;
    Ok(ScreenSection {
        layers,
        long_short: LongShortSection {
            nav: series_from_wire(ls.get("nav").ok_or("long_short.nav missing")?)?,
            returns: ls
                .get("returns")
                .and_then(|r| r.as_array())
                .ok_or_else(|| "long_short.returns must be an array".to_string())?
                .iter()
                .map(|v| {
                    v.as_f64()
                        .ok_or_else(|| "long_short.returns entries must be floats".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            report: report_from_wire(ls.get("report").ok_or("long_short.report missing")?)?,
            spread: ls
                .get("spread")
                .and_then(|s| s.as_f64())
                .ok_or("long_short.spread must be a float")?,
            long_leg: leg_series_from_wire(
                ls.get("long_leg").ok_or("long_short.long_leg missing")?,
            )?,
            short_leg: leg_series_from_wire(
                ls.get("short_leg").ok_or("long_short.short_leg missing")?,
            )?,
            direction: ls
                .get("direction")
                .and_then(|d| d.as_str())
                .ok_or("long_short.direction must be a string")?
                .to_string(),
        },
        long_only: projection_of("long_only")?,
        short_only: projection_of("short_only")?,
        benchmark: series_from_wire(value.get("benchmark").ok_or("screen.benchmark missing")?)?,
        excess,
        monotonicity: f64_of("monotonicity")?,
        freeze_events,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct MonitorReport {
    pub factor: alfars_contracts::domain_ids::expr::FactorId,
    pub at: Timestamp,
    pub drift: Option<DriftResult>,
    pub crowding: Option<CrowdingResult>,
    pub rolling_oos: Option<RollingOOSResult>,
    pub manifold: Option<ManifoldDrift>,
    pub alerts: Vec<MonitorAlert>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StratCmpReport {
    pub strategy: alfars_contracts::domain_ids::strat_risk::StratId,
    pub at: Timestamp,
}

pub use alfars_contracts::domain_ids::diag::OptCmpReport;

pub struct PortfolioCmpReport {
    pub view: alfars_contracts::domain_ids::strat_risk::NetPositionView,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecCmpReport {
    pub session: ExecSessionId,
    pub fills: Vec<alfars_executor::Fill>,
    pub expected_qty: f64,
    pub actual_qty: f64,
    pub deviation: f64,
    pub cancel_rate: f64,
    pub order_cancel_ratio: f64,
    pub close_auction_participation_impact: Option<f64>,
    pub calibration: Option<crate::CalibrationDecl>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationDecl {
    pub at: Timestamp,
    pub model_version: String,
    pub observed_impact: f64,
    pub expected_impact: f64,
    pub delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PTAReport {
    pub id: PtaId,
    pub at: Timestamp,
    pub exec: ExecCmpReport,
    pub archive_id: ArchiveId,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PtaId(pub u64);

#[derive(Debug, Clone, PartialEq)]
pub struct RiskModelCmpReport {
    pub model: alfars_risk::RiskModelId,
    pub at: Timestamp,
    pub var_hit_rate: f64,
    pub model_drift: Option<f64>,
    pub validation: Vec<CheckResult>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HypothesisLedger {
    entries: HashMap<HypothesisId, Vec<OosUsageRecord>>,
    status: HashMap<HypothesisId, LifecycleLabel>,
    next_id: u64,
    archived_at: Timestamp,
}

impl HypothesisLedger {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            status: HashMap::new(),
            next_id: 0,
            archived_at: Timestamp(0),
        }
    }

    /// cr-045 R2-F8: archived_at derivation source (DiagEngine construction
    /// clock set by the caller). Consumers = cr-045 lock tests + cr-046
    /// reconciliation orchestration.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_archived_at(&mut self, at: Timestamp) {
        self.archived_at = at;
    }

    pub fn register(&mut self, _entry: &HypothesisEntry) -> Result<HypothesisId, DiagError> {
        self.next_id += 1;
        self.status
            .insert(HypothesisId(self.next_id), LifecycleLabel::Alive);
        Ok(HypothesisId(self.next_id))
    }

    pub fn record_oos_use(&mut self, record: &OosUsageRecord) -> Result<(), DiagError> {
        let list = self.entries.entry(record.subject).or_default();
        if list.iter().any(|r| r.interval == record.interval) {
            return Err(DiagError::OosReuse);
        }
        list.push(record.clone());
        Ok(())
    }

    pub fn verdict(
        &mut self,
        id: &HypothesisId,
        _verdict: &HypothesisVerdict,
    ) -> Result<LifecycleTransition, DiagError> {
        let from = *self.status.get(id).ok_or(DiagError::UnknownSubject)?;
        if from == LifecycleLabel::Archived {
            return Err(DiagError::InvalidInput);
        }
        let to = if from == LifecycleLabel::Alive {
            LifecycleLabel::Paper
        } else {
            LifecycleLabel::Archived
        };
        self.status.insert(*id, to);
        Ok(LifecycleTransition {
            subject: *id,
            from,
            to,
            at: self.archived_at,
        })
    }

    /// cr-045 I-18: real computation (algo hypothesis A-03 criteria/formulas
    /// finalized); archived_at comes from the construction clock (via
    /// set_archived_at; the authoritative DiagEngine implementation uses
    /// self.archived_at).
    pub fn autopsy(&self, id: &HypothesisId, terminal: &TerminalMetrics) -> AutopsyReport {
        AutopsyReport {
            subject: *id,
            archived_at: self.archived_at,
            final_label: LifecycleLabel::Archived,
            failure_mode: classify_failure(terminal),
            confidence: autopsy_confidence(terminal),
            terminal: terminal.clone(),
            lessons: vec![],
        }
    }
}

impl Default for HypothesisLedger {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HypothesisEntry {
    pub id: HypothesisId,
    pub subject: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HypothesisVerdict {
    pub at: Timestamp,
    pub criteria_hit: Vec<FailureCriterion>,
    pub decision: VerdictDecision,
}

#[derive(Debug, Clone, PartialEq)]
pub enum CheckResult {
    Pass {
        metric: String,
        value: f64,
        threshold: f64,
    },
    Fail {
        metric: String,
        value: f64,
        threshold: f64,
        reason: String,
    },
    Warn {
        metric: String,
        value: f64,
        message: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecayClassification {
    Stable,
    MildDecay,
    SignificantDecay,
    SevereDecay,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FdrResult {
    pub alpha: f64,
    pub threshold: f64,
    pub significant: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParamSensitivity {
    pub parameters: Vec<String>,
    pub stability: f64,
    pub worst_case: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LabelAlignmentDecl {
    pub tradable_at: TradingDate,
    pub label_source: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MultipleTestingDecl {
    pub fdr: bool,
    pub bonferroni: bool,
    pub power: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoverageDecl {
    pub expected: usize,
    pub actual: usize,
    pub coverage_ratio: f64,
    pub missing_rate: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TradabilityAnnotation {
    pub at: TradingDate,
    pub tradable: bool,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerMetrics {
    pub quantiles: usize,
    pub layer_ic: Vec<f64>,
    pub layer_turnover: Vec<f64>,
    pub monotonicity: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ManifoldDrift {
    pub kl_divergence: f64,
    pub singularity_risk: f64,
    pub geodesic_velocity: f64,
    pub local_curvature: f64,
    pub fisher_condition_number: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingDecl {
    pub full_sample: bool,
    pub sampled_n: Option<usize>,
    pub sampling_note: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CvSummary {
    pub scheme: alfars_executor::legacy::research::CvScheme,
    pub folds: usize,
    pub oos_present: bool,
    pub leakage_gate: bool,
    pub param_sensitivity: Option<ParamSensitivity>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DriftResult {
    pub ks_statistic: f64,
    pub ks_pvalue: f64,
    pub drift_detected: bool,
    pub drift_magnitude: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CrowdingResult {
    pub valuation_spread: f64,
    pub pairwise_corr: f64,
    pub long_term_return: f64,
    pub factor_vol: f64,
    pub asset_concentration: f64,
    pub composite: f64,
    pub level: CrowdingLevel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrowdingLevel {
    Normal,
    Elevated,
    Extreme,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RollingOOSResult {
    pub window_size_days: usize,
    pub rolling_ics: Vec<f64>,
    pub current: f64,
    pub trend: f64,
    pub volatility: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MonitorAlert {
    DriftWarning { magnitude: f64 },
    DriftCritical { magnitude: f64 },
    DirectionFlip { from: f64, to: f64, window: usize },
    StructuralWarning { detail: String },
    CrowdingHigh { score: f64 },
    CrowdingCritical { score: f64 },
    ICDecayTrend { slope: f64 },
    ICBelowThreshold { current: f64, threshold: f64 },
}

#[allow(clippy::large_enum_variant)]
pub enum DiagPart {
    FactorTest(FactorTestReport),
    Monitor(MonitorReport),
    StratCmp(StratCmpReport),
    OptCmp(OptCmpReport),
    PortfolioCmp(PortfolioCmpReport),
    ExecCmp(ExecCmpReport),
    RiskModelCmp(RiskModelCmpReport),
    Hypothesis(HypothesisVerdict),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HypothesisStatus {
    Active,
    UnderReview,
    Verdicted,
    Retired,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictDecision {
    Satisfied,
    Failed,
    Inconclusive,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TransitionReason {
    RealizabilityFailure,
    PaperQualified,
    PaperPromoted,
    ManualOverride { override_id: String },
    ScheduledArchival,
    InitialRegistration,
}

#[derive(Debug, Clone, PartialEq)]
pub enum OverfittingFlag {
    HighICDecay,
    LowCVStability,
    FDRNotSignificant,
    PermutationNotSignificant,
    LowSignalToNoise,
    HighComplexityICDivergence,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FailureCriterion {
    pub metric: String,
    pub threshold: f64,
    pub direction: CriterionDirection,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CriterionDirection {
    Above,
    Below,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExposureCaliber {
    MarketValue,
    Notional,
    DeltaAdjusted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectKind {
    Allocation,
    Selection,
    Interaction,
    Factor,
    Specific,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AttributionCaliber {
    ProRata,
    Fixed(Vec<(String, f64)>),
    Adaptive,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttributionReport {
    pub basis: AttributionCaliber,
    pub total_active_return: f64,
    pub effects: Vec<AttributionEffect>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttributionEffect {
    pub kind: EffectKind,
    pub label: String,
    pub value: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrossNet {
    Gross,
    Net,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReturnCaliber {
    pub arithmetic: bool,
    pub log: bool,
    pub gross_net: GrossNet,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OosUsageRecord {
    pub subject: HypothesisId,
    pub interval: DateRange,
    pub used_for: String,
    pub at: Timestamp,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TerminalMetrics {
    pub in_sample_ic: f64,
    pub out_of_sample_ic: f64,
    pub oos_decay_rate: f64,
    pub overfitting_score: f64,
    pub rolling_oos_trend: f64,
    pub crowding_score: f64,
    pub drift_magnitude: f64,
    pub total_days_active: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AutopsyReport {
    pub subject: HypothesisId,
    pub archived_at: Timestamp,
    pub final_label: LifecycleLabel,
    pub failure_mode: FailureMode,
    pub confidence: f64,
    pub terminal: TerminalMetrics,
    pub lessons: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureMode {
    Overfitting,
    ConceptDrift,
    Crowding,
    StructuralBreak,
    NeverWorked,
    Unknown,
}

/// cr-045 I-18 (algo hypothesis A-03): failure_mode criteria (priority order).
fn classify_failure(t: &TerminalMetrics) -> FailureMode {
    if t.crowding_score >= 0.7 {
        FailureMode::Crowding
    } else if t.drift_magnitude >= 0.7 {
        FailureMode::StructuralBreak
    } else if t.in_sample_ic > 0.0 && t.out_of_sample_ic <= 0.0 {
        FailureMode::Overfitting
    } else if t.in_sample_ic <= 0.0 && t.out_of_sample_ic <= 0.0 {
        FailureMode::NeverWorked
    } else if t.oos_decay_rate > 0.05 && t.out_of_sample_ic > 0.0 {
        FailureMode::ConceptDrift
    } else {
        FailureMode::Unknown
    }
}

/// cr-045 I-18: confidence = clamp(1 − exp(−days × |oos_ic| / 63), 0, 1).
fn autopsy_confidence(t: &TerminalMetrics) -> f64 {
    (1.0 - (-(t.total_days_active as f64) * t.out_of_sample_ic.abs() / 63.0).exp()).clamp(0.0, 1.0)
}

/// Attribution invariant: effect sum equals total active return (I-08).
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn attribution_consistent(r: &AttributionReport) -> bool {
    let sum: f64 = r.effects.iter().map(|e| e.value).sum();
    (sum - r.total_active_return).abs() <= 1e-8
}

// ---------------------------------------------------------------------------
// Statistical kernels (algo factor-test/monitor v3, cr-l4-018; external
// standards: Spearman rank correlation, BH-FDR 1995, two-sample KS).
// F-1: external correctness anchors (real-data
// slice / alpha.py cross-check) are deferred to P10 (research kernel) and
// land there with the cross-language comparison; P9 goldens are regression
// lower-bound anchors only.
// ---------------------------------------------------------------------------

/// Average ranks with exact ties (standard Spearman average-rank rule;
/// matches `factor_warehouse::similarity_average_ranks`, immune to small-scale
/// factor quantization such as Amihud `|ret| / amount`).
pub fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut indexed: Vec<(usize, f64)> = values
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, v)| (idx, if v == 0.0 { 0.0 } else { v }))
        .collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let n = indexed.len();
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && indexed[j + 1].1.total_cmp(&indexed[i].1) == std::cmp::Ordering::Equal {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            ranks[indexed[k].0] = avg;
        }
        i = j + 1;
    }
    ranks
}

/// Pearson correlation (used on ranks for Spearman).
pub fn pearson_corr(x: &[f64], y: &[f64]) -> Option<f64> {
    let n = x.len().min(y.len());
    if n < 2 {
        return None;
    }
    let mx = x[..n].iter().sum::<f64>() / n as f64;
    let my = y[..n].iter().sum::<f64>() / n as f64;
    let mut cov = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in 0..n {
        let dx = x[i] - mx;
        let dy = y[i] - my;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let denom = (vx * vy).sqrt();
    if denom < 1e-12 {
        None
    } else {
        Some(cov / denom)
    }
}

/// Rank IC (Spearman): cross-sectional rank correlation between factor
/// values and forward returns; missing pairs are dropped pairwise.
/// cr-068 (I-19): wired — this is the per-day cross-section kernel of the
/// FactorPanel measurement path.
pub fn rank_ic(factor: &[f64], fwd: &[f64]) -> Option<f64> {
    let pairs: Vec<(f64, f64)> = factor
        .iter()
        .zip(fwd.iter())
        .filter(|(f, r)| f.is_finite() && r.is_finite())
        .map(|(f, r)| (*f, *r))
        .collect();
    if pairs.len() < 2 {
        return None;
    }
    let fx: Vec<f64> = pairs.iter().map(|(f, _)| *f).collect();
    let ry: Vec<f64> = pairs.iter().map(|(_, r)| *r).collect();
    let rf = average_ranks(&fx);
    let rr = average_ranks(&ry);
    pearson_corr(&rf, &rr)
}

/// Per-day cross-sectional rank IC: one cross-section per day
/// (days x assets); used by I-11 slice=whole.
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn rank_ic_by_day(factor_days: &[Vec<f64>], fwd_days: &[Vec<f64>]) -> Vec<Option<f64>> {
    factor_days
        .iter()
        .zip(fwd_days.iter())
        .map(|(f, r)| rank_ic(f, r))
        .collect()
}

// ---------------------------------------------------------------------------
// cr-068 (I-19~I-22): panel-driven factor-test measurement family. The IC
// family derives T+1 vwap-to-vwap forward returns from the market reference
// (declared measurement prep, algo factor-test A-01 cr-068); the screen
// section consumes the T1 product bitwise and measures projections /
// benchmark excess / monotonicity on top of it (diag never re-runs the
// backtest or matching).
// ---------------------------------------------------------------------------

/// Shape/axis validation of the panel input (I-19): the market axis must
/// cover the factor date axis as an exact prefix (a T+1 tail day may extend
/// it) with identical instruments.
fn validate_factor_panel(panel: &FactorPanelInput) -> Result<(), String> {
    let n_days = panel.dates.len();
    let n_inst = panel.instruments.len();
    if n_days == 0 || n_inst == 0 {
        return Err("factor panel axes must be non-empty".into());
    }
    let cells = n_days * n_inst;
    if panel.values.len() != cells || panel.missing.len() != cells {
        return Err(format!(
            "factor panel plane length mismatch: expected {cells} cells ({n_days} dates x {n_inst} instruments), got {} values / {} missing",
            panel.values.len(),
            panel.missing.len()
        ));
    }
    if panel.market.instruments != panel.instruments {
        return Err("market panel instruments must equal factor instruments".into());
    }
    if panel.market.dates.len() < n_days || panel.market.dates[..n_days] != panel.dates[..] {
        return Err("market panel dates must cover the factor date axis as an exact prefix".into());
    }
    if panel.market.vwap.len() != panel.market.dates.len() * n_inst {
        return Err("market vwap plane length mismatch".into());
    }
    Ok(())
}

/// The panel date range as the report window.
fn panel_window(panel: &FactorPanelInput) -> Option<DateRange> {
    let first = panel.dates.first()?;
    let last = panel.dates.last()?;
    DateRange::new(
        alfars_core::time::Date::from_days(first.days() as u32),
        alfars_core::time::Date::from_days(last.days() as u32),
    )
}

/// Panel measurement outcome: the per-day IC series, the equal-weight
/// universe benchmark, the measurable-day count (admitted days with a T+1
/// tail) and the total pair count.
struct PanelMeasurement {
    ic_series: Vec<(TradingDate, f64)>,
    benchmark: Vec<(TradingDate, f64)>,
    measurable_days: usize,
    pairs: usize,
}

/// cr-068 (I-19/I-22, algo factor-test A-01 cr-068): per-day cross-sectional
/// Rank IC series + equal-weight universe benchmark over `admitted` day
/// indices. Per day: that-day members (the `NotInUniverse` mask excludes)
/// with a derivable T+1 return (r_i(t) = vwap_i(t+1)/vwap_i(t) − 1, vwap
/// missing = that-day exclusion, pairwise complete); the IC day enters the
/// series only with ≥ 2 factor-return pairs (factor value finite); the
/// benchmark is the member equal-weight mean of the SAME return panel under
/// the SAME membership mask (factor finiteness is an IC pair condition, not
/// part of the universe mask). Panel-flattened pseudo IC is forbidden.
fn measure_panel(panel: &FactorPanelInput, admitted: &[usize]) -> PanelMeasurement {
    let n_inst = panel.instruments.len();
    let n_market_days = panel.market.dates.len();
    let mut out = PanelMeasurement {
        ic_series: Vec::new(),
        benchmark: Vec::new(),
        measurable_days: 0,
        pairs: 0,
    };
    for &t in admitted {
        // The T+1 leg needs the market successor day; without it the day
        // has no forward return and is not measurable.
        if t + 1 >= n_market_days {
            continue;
        }
        out.measurable_days += 1;
        let mut factor_pairs: Vec<f64> = Vec::new();
        let mut return_pairs: Vec<f64> = Vec::new();
        let mut bench_sum = 0.0;
        let mut bench_n = 0usize;
        for i in 0..n_inst {
            let off = t * n_inst + i;
            if matches!(panel.missing[off], Some(MissingReason::NotInUniverse)) {
                continue;
            }
            let r = match (panel.market.vwap[off], panel.market.vwap[off + n_inst]) {
                (Some(v0), Some(v1)) if v0 != 0.0 => v1 / v0 - 1.0,
                _ => continue,
            };
            bench_sum += r;
            bench_n += 1;
            if let Some(f) = panel.values[off]
                && f.is_finite()
            {
                factor_pairs.push(f);
                return_pairs.push(r);
            }
        }
        if bench_n > 0 {
            out.benchmark
                .push((panel.dates[t], bench_sum / bench_n as f64));
        }
        if factor_pairs.len() >= 2
            && let Some(ic) = rank_ic(&factor_pairs, &return_pairs)
        {
            out.pairs += factor_pairs.len();
            out.ic_series.push((panel.dates[t], ic));
        }
    }
    out
}

/// cr-068 (I-21, algo factor-test A-01): standalone leg projection — NAV
/// compounded from `capital` (nav(t+1) = nav(t) × (1 + r(t)), Compound from
/// capital, capital convention recovered from the source series), the 8
/// metrics recomputed on the projection series via the existing
/// `BacktestReport` formulas (Compound/geometric annualization). Turnover is
/// a weight-schedule property — the projection trades the same schedule as
/// its source, so the source report's turnover is inherited, never
/// fabricated.
fn leg_projection(
    returns: &[f64],
    dates: &[TradingDate],
    capital: f64,
    periods_per_year: f64,
    source_report: &BacktestReport,
) -> LegProjection {
    let mut nav_full = Vec::with_capacity(returns.len() + 1);
    nav_full.push(capital);
    let mut nav = Vec::with_capacity(returns.len());
    let mut value = capital;
    for (i, r) in returns.iter().enumerate() {
        value *= 1.0 + r;
        nav_full.push(value);
        nav.push((dates[i], value));
    }
    let mut report = alfars_executor::legacy::research::compute_report(
        &nav_full,
        returns,
        &[],
        periods_per_year,
        false,
        dates,
    );
    report.turnover = source_report.turnover;
    report.weight_turnover = source_report.weight_turnover;
    LegProjection {
        nav,
        returns: returns.to_vec(),
        report,
        caliber: ProjectionCaliber::CompoundProjection,
    }
}

/// cr-068 (I-22): information ratio of an excess series — mean/std ×
/// √periods_per_year with the population std (the `BacktestReport` Sharpe
/// caliber; algo factor-test A-01: the annualization factor follows the
/// existing BacktestReport declaration); < 2 points or zero variance ->
/// None.
fn information_ratio(series: &[(TradingDate, f64)], periods_per_year: f64) -> Option<f64> {
    if series.len() < 2 {
        return None;
    }
    let mean = series.iter().map(|(_, x)| x).sum::<f64>() / series.len() as f64;
    let var = series
        .iter()
        .map(|(_, x)| (x - mean) * (x - mean))
        .sum::<f64>()
        / series.len() as f64;
    let sd = var.sqrt();
    if sd < 1e-12 {
        None
    } else {
        Some(mean / sd * periods_per_year.sqrt())
    }
}

/// cr-068 (I-20~I-22): build the screen consumption section. Layers /
/// long-short / freeze events pass through bitwise (diag consumes, never
/// recomputes); the leg projections, benchmark excess and monotonicity are
/// measured here. `benchmark` is the IC family's own equal-weight universe
/// benchmark (same return panel, same mask). None when the product series
/// are malformed (nav/returns axis mismatch or degenerate capital).
fn screen_section_of(
    product: &ScreenProduct,
    benchmark: &[(TradingDate, f64)],
) -> Option<ScreenSection> {
    let series_dates = |nav: &[(TradingDate, f64)], returns: &[f64]| -> Option<Vec<TradingDate>> {
        if nav.len() == returns.len() && !nav.is_empty() {
            Some(nav.iter().map(|(d, _)| *d).collect())
        } else {
            None
        }
    };
    // Bin ascending: the last layer is the top (highest factor value) layer.
    let top = product.layers.last()?;
    let top_dates = series_dates(&top.nav, &top.returns)?;
    let short_leg = &product.long_short.short_leg;
    let short_dates = series_dates(&short_leg.nav, &short_leg.returns)?;
    // Capital recovery (A-01 cr-068: "capital convention matches screen"): the
    // record stores no capital, but nav(day0) = capital × (1 + r(day0)) in
    // both nav modes, so capital = nav(0) / (1 + r(0)).
    let denom = 1.0 + top.returns[0];
    if !denom.is_finite() || denom == 0.0 {
        return None;
    }
    let capital = top.nav[0].1 / denom;
    let ppy = product.long_short.report.periods_per_year;
    let long_only = leg_projection(&top.returns, &top_dates, capital, ppy, &top.report);
    let short_only = leg_projection(
        &short_leg.returns,
        &short_dates,
        capital,
        ppy,
        &short_leg.report,
    );
    let benchmark_map: HashMap<TradingDate, f64> = benchmark.iter().copied().collect();
    let mut excess = Vec::with_capacity(product.layers.len() + 1);
    let mut layer_means = Vec::with_capacity(product.layers.len());
    for layer in &product.layers {
        let dates = series_dates(&layer.nav, &layer.returns)?;
        let series: Vec<(TradingDate, f64)> = dates
            .iter()
            .enumerate()
            .filter_map(|(i, d)| benchmark_map.get(d).map(|b| (*d, layer.returns[i] - b)))
            .collect();
        layer_means.push(layer.returns.iter().sum::<f64>() / layer.returns.len() as f64);
        excess.push(LayerExcess {
            subject: format!("layer:{}", layer.bin),
            information_ratio: information_ratio(&series, ppy),
            series,
        });
    }
    let ls = &product.long_short;
    let ls_dates = series_dates(&ls.nav, &ls.returns)?;
    let ls_series: Vec<(TradingDate, f64)> = ls_dates
        .iter()
        .enumerate()
        .filter_map(|(i, d)| benchmark_map.get(d).map(|b| (*d, ls.returns[i] - b)))
        .collect();
    excess.push(LayerExcess {
        subject: "long_short".into(),
        information_ratio: information_ratio(&ls_series, ppy),
        series: ls_series,
    });
    Some(ScreenSection {
        layers: product.layers.clone(),
        long_short: product.long_short.clone(),
        long_only,
        short_only,
        benchmark: benchmark.to_vec(),
        excess,
        monotonicity: monotonicity_of(&layer_means),
        freeze_events: product.freeze_events.clone(),
    })
}

/// Prefix-expanded rank-IC series (research simplification on single-series
/// inputs; F-2: each prefix is treated as one cross-section point — this is
/// NOT the per-day cross-sectional series of algo v3 A-01. cr-068 (I-19)
/// forbids this pseudo form on the measured path; the panel form
/// (`measure_panel`) is the wired path. Unconsumed — fate is DEBT-047 item 4.
#[allow(dead_code)]
pub fn rank_ic_series(factor: &[f64], fwd: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 1..=factor.len().min(fwd.len()) {
        if let Some(ic) = rank_ic(&factor[..i], &fwd[..i]) {
            out.push(ic);
        }
    }
    out
}

/// ICIR = mean(IC) / std(IC); fewer than 2 points -> None. Sample std (n−1
/// denominator — algo factor-test A-01 cr-068 addendum caliber).
pub fn icir_of(ics: &[f64]) -> Option<f64> {
    if ics.len() < 2 {
        return None;
    }
    let mean = ics.iter().sum::<f64>() / ics.len() as f64;
    let var = ics.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (ics.len() - 1) as f64;
    let sd = var.sqrt();
    if sd < 1e-12 { None } else { Some(mean / sd) }
}

/// OLS slope over index positions.
pub fn ols_slope(values: &[f64]) -> Option<f64> {
    let n = values.len();
    if n < 2 {
        return None;
    }
    let mx = (n - 1) as f64 / 2.0;
    let my = values.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, v) in values.iter().enumerate() {
        num += (i as f64 - mx) * (v - my);
        den += (i as f64 - mx) * (i as f64 - mx);
    }
    if den < 1e-12 { None } else { Some(num / den) }
}

/// Decay rate: OLS slope over the rolling 63-day window; fewer than 20
/// points -> None (explicit not-measured, not Stable).
pub fn decay_rate(ics: &[f64]) -> Option<f64> {
    if ics.len() < 20 {
        return None;
    }
    let n = ics.len().min(63);
    ols_slope(&ics[ics.len() - n..])
}

/// Decay buckets (defaults declared in algo factor-test v3 A-01).
pub fn decay_classify(slope: f64) -> DecayClassification {
    if slope >= -0.2 {
        DecayClassification::Stable
    } else if slope >= -0.5 {
        DecayClassification::MildDecay
    } else if slope >= -1.0 {
        DecayClassification::SignificantDecay
    } else {
        DecayClassification::SevereDecay
    }
}

/// Benjamini-Hochberg FDR (1995): largest k with p_(k) <= alpha*k/m;
/// k_max = 0 -> threshold 0, no significant.
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn bh_fdr(pvalues: &[f64], alpha: f64) -> FdrResult {
    let m = pvalues.len();
    let mut indexed: Vec<(usize, f64)> = pvalues.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut k_max = 0usize;
    for (rank, (_, p)) in indexed.iter().enumerate() {
        let k = rank + 1;
        if *p <= alpha * k as f64 / m as f64 {
            k_max = k;
        }
    }
    let mut significant = vec![false; m];
    for (rank, (idx, _)) in indexed.iter().take(k_max).enumerate() {
        let _ = rank;
        significant[*idx] = true;
    }
    FdrResult {
        alpha,
        threshold: if k_max > 0 {
            alpha * k_max as f64 / m as f64
        } else {
            0.0
        },
        significant: significant
            .iter()
            .enumerate()
            .filter(|(_, b)| **b)
            .map(|(i, _)| i)
            .collect(),
    }
}

/// Bonferroni: threshold = alpha / m.
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn bonferroni(pvalues: &[f64], alpha: f64) -> FdrResult {
    let m = pvalues.len();
    let threshold = if m > 0 { alpha / m as f64 } else { 0.0 };
    FdrResult {
        alpha,
        threshold,
        significant: pvalues
            .iter()
            .enumerate()
            .filter(|(_, p)| **p <= threshold)
            .map(|(i, _)| i)
            .collect(),
    }
}

/// Two-sample KS: D = max |CDF1 - CDF2|; Smirnov asymptotic p-value.
/// Either side with fewer than 20 samples -> not measured (0, 1).
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn two_sample_ks(a: &[f64], b: &[f64]) -> (f64, f64) {
    if a.len() < 20 || b.len() < 20 {
        return (0.0, 1.0);
    }
    let mut merged: Vec<(f64, u8)> = a
        .iter()
        .map(|v| (*v, 0u8))
        .chain(b.iter().map(|v| (*v, 1u8)))
        .collect();
    merged.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let n1 = a.len() as f64;
    let n2 = b.len() as f64;
    let mut cdf1 = 0.0;
    let mut cdf2 = 0.0;
    let mut d: f64 = 0.0;
    // Same values update both CDFs within the group before taking the diff
    // (standard KS tie handling; avoids spurious D on identical samples).
    let mut i = 0;
    while i < merged.len() {
        let mut j = i;
        while j + 1 < merged.len() && (merged[j + 1].0 - merged[i].0).abs() < 1e-12 {
            j += 1;
        }
        let mut inc1 = 0.0;
        let mut inc2 = 0.0;
        for (_, side) in merged[i..=j].iter() {
            if *side == 0 {
                inc1 += 1.0 / n1;
            } else {
                inc2 += 1.0 / n2;
            }
        }
        cdf1 += inc1;
        cdf2 += inc2;
        d = d.max((cdf1 - cdf2).abs());
        i = j + 1;
    }
    if d <= 1e-12 {
        return (0.0, 1.0);
    }
    let lambda = d * ((n1 * n2 / (n1 + n2)).sqrt());
    let mut p = 0.0;
    for k in 1..=50 {
        let term = 2.0 * (-2.0 * (k as f64).powi(2) * lambda * lambda).exp();
        let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
        p += sign * term;
        if term < 1e-12 {
            break;
        }
    }
    (d, p.clamp(0.0, 1.0))
}

/// Empirical percentile of `v` within `window` (0..1, <= count).
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn percentile_rank(v: f64, window: &[f64]) -> f64 {
    if window.is_empty() {
        return 0.0;
    }
    let le = window.iter().filter(|x| **x <= v).count() as f64;
    (le / window.len() as f64).clamp(0.0, 1.0)
}

/// Crowding composite: inputs are pre-normalized [0,1] values; direction
/// convention "high = more crowded" (valuation_spread inverted); missing
/// inputs re-normalize the remaining weights; all missing -> None.
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn crowding_composite(
    valuation_spread: Option<f64>,
    pairwise_corr: Option<f64>,
    long_term_return: Option<f64>,
    factor_vol: Option<f64>,
    asset_concentration: Option<f64>,
) -> Option<f64> {
    let vs = valuation_spread.map(|v| (1.0 - v).clamp(0.0, 1.0));
    let items: Vec<(f64, f64)> = [
        (vs, 0.25),
        (pairwise_corr, 0.25),
        (long_term_return, 0.20),
        (factor_vol, 0.15),
        (asset_concentration, 0.15),
    ]
    .into_iter()
    .filter_map(|(v, w)| v.map(|x| (x.clamp(0.0, 1.0), w)))
    .collect();
    if items.is_empty() {
        return None;
    }
    let w_sum: f64 = items.iter().map(|(_, w)| w).sum();
    let composite: f64 = items.iter().map(|(v, w)| v * w / w_sum).sum();
    Some(composite.clamp(0.0, 1.0))
}

/// Rolling OOS stats: window 60 (or available), current/trend/volatility.
/// Population variance (divide by n), declared.
#[allow(dead_code)] // DEBT-040: diag contract surface pending wiring (B5)
pub fn rolling_stats(ics: &[f64]) -> Option<(f64, f64, f64)> {
    if ics.is_empty() {
        return None;
    }
    let n = ics.len().min(60);
    let window = &ics[ics.len() - n..];
    let mean = window.iter().sum::<f64>() / window.len() as f64;
    let var = window.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / window.len() as f64;
    let trend = ols_slope(window).unwrap_or(0.0);
    Some((*window.last()?, trend, var.sqrt()))
}

/// IC-based alert rules (algo monitor v3 A-04): DirectionFlip uses the
/// recent 5-point mean vs the 60-point window mean; ICDecay/ICBelow use the
/// declared thresholds.
pub fn monitor_alerts(ics: &[f64]) -> Vec<MonitorAlert> {
    let mut alerts = Vec::new();
    let Some((current, trend, _)) = rolling_stats(ics) else {
        return alerts;
    };
    if trend < -0.001 {
        alerts.push(MonitorAlert::ICDecayTrend { slope: trend });
    }
    if current < 0.01 {
        alerts.push(MonitorAlert::ICBelowThreshold {
            current,
            threshold: 0.01,
        });
    }
    let window_len = ics.len().min(60);
    if window_len >= 5 {
        let recent = &ics[ics.len() - 5..];
        let recent_mean = recent.iter().sum::<f64>() / recent.len() as f64;
        let window_mean = ics[ics.len() - window_len..].iter().sum::<f64>() / window_len as f64;
        if recent_mean.abs() >= 0.01 && (recent_mean > 0.0) != (window_mean > 0.0) {
            alerts.push(MonitorAlert::DirectionFlip {
                from: window_mean,
                to: recent_mean,
                window: 5,
            });
        }
    }
    alerts
}

/// Layer monotonicity: Spearman between layer means and layer order.
pub fn monotonicity_of(layer_means: &[f64]) -> f64 {
    if layer_means.len() < 2 {
        return 0.0;
    }
    let order: Vec<f64> = (0..layer_means.len()).map(|i| i as f64).collect();
    pearson_corr(&average_ranks(&order), &average_ranks(layer_means)).unwrap_or(0.0)
}

/// Quantile layers (default 5): layer_ic holds the mean forward return per
/// layer (research substitution, declared); per-layer IC series input is not
/// wired on this face. Turnover has no input (zeros declared).
/// cr-068: unconsumed — the flattened-panel quantile form is not the real T1
/// layering; `FactorTestReport.layer_metrics` is wired from the screen
/// product instead. Fate is DEBT-047 item 4.
#[allow(dead_code)]
pub fn layer_metrics_of(factor: &[f64], fwd: &[f64], quantiles: usize) -> LayerMetrics {
    let mut pairs: Vec<(f64, f64)> = factor
        .iter()
        .zip(fwd.iter())
        .filter(|(f, r)| f.is_finite() && r.is_finite())
        .map(|(f, r)| (*f, *r))
        .collect();
    if pairs.len() < quantiles {
        return LayerMetrics {
            quantiles,
            layer_ic: Vec::new(),
            layer_turnover: Vec::new(),
            monotonicity: 0.0,
        };
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let n = pairs.len();
    let mut means = Vec::with_capacity(quantiles);
    for q in 0..quantiles {
        let start = q * n / quantiles;
        let end = ((q + 1) * n / quantiles).max(start + 1);
        let sum: f64 = pairs[start..end].iter().map(|(_, r)| *r).sum();
        means.push(sum / (end - start) as f64);
    }
    LayerMetrics {
        quantiles,
        layer_ic: means.clone(),
        layer_turnover: vec![0.0; quantiles],
        monotonicity: monotonicity_of(&means),
    }
}

#[cfg(test)]
mod lane4_tests {
    use super::*;
    use alfars_core::time::{Date, FrozenClock, Timestamp};
    use alfars_executor::legacy::matching::ExecSessionId;
    use alfars_risk::RiskModelId;

    fn engine() -> DiagEngine {
        DiagEngine::new(
            &FrozenClock::new(Timestamp(1)),
            ResearchCutoff::Date(TradingDate(200)),
        )
    }

    fn factor(id: u64) -> alfars_contracts::domain_ids::expr::FactorId {
        alfars_contracts::domain_ids::expr::FactorId::new(id)
    }

    #[test]
    fn diag_report_is_only_product_no_control() {
        let mut e = engine();
        let parts = DiagReportParts {
            at: Timestamp(1),
            cutoff: ResearchCutoff::Date(TradingDate(200)),
            parts: vec![],
        };
        let r = e.produce_report(&parts);
        assert!(r.archive_id.is_some());
        assert_eq!(r.cutoff, ResearchCutoff::Date(TradingDate(200)));
    }

    #[test]
    fn diag_no_lookahead_past_cutoff() {
        // factor_test window end beyond cutoff -> passed=false with leak check.
        let e = DiagEngine::new(
            &FrozenClock::new(Timestamp(1)),
            ResearchCutoff::Date(TradingDate(50)),
        );
        let r = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        assert_eq!(r.passed, Some(false));
        assert!(
            r.checks
                .iter()
                .any(|c| matches!(c, CheckResult::Fail { metric, .. } if metric == "cutoff"))
        );
    }

    #[test]
    fn diag_no_lookahead_past_cutoff_instant() {
        // cr-053: an Instant cutoff must flag leakage too (unit-mix fix).
        // Cutoff at day-50 00:00; factor_test's fixed window end = day 100.
        let e = DiagEngine::new(
            &FrozenClock::new(Timestamp(1)),
            ResearchCutoff::at(Timestamp(50 * 86_400_000_000)),
        );
        let r = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        assert_eq!(r.passed, Some(false));
        assert!(
            r.checks
                .iter()
                .any(|c| matches!(c, CheckResult::Fail { metric, .. } if metric == "cutoff"))
        );
    }

    #[test]
    fn diag_oos_ledger_no_reuse() {
        let mut l = HypothesisLedger::new();
        let id = HypothesisId(1);
        let rec = OosUsageRecord {
            subject: id,
            interval: DateRange {
                start: Date(1),
                end: Date(2),
            },
            used_for: "cv".into(),
            at: Timestamp(1),
        };
        l.record_oos_use(&rec).unwrap();
        assert_eq!(l.record_oos_use(&rec), Err(DiagError::OosReuse));
    }

    #[test]
    fn pta_report_links_audit_archive() {
        let mut e = engine();
        let p = e.pta(&ExecSessionId(1), Timestamp(1));
        assert!(p.archive_id.0 > 0, "PTA must link an audit archive");
    }

    #[test]
    fn attribution_effects_sum_to_active_return() {
        let r = AttributionReport {
            basis: AttributionCaliber::ProRata,
            total_active_return: 0.05,
            effects: vec![
                AttributionEffect {
                    kind: EffectKind::Allocation,
                    label: "a".into(),
                    value: 0.02,
                },
                AttributionEffect {
                    kind: EffectKind::Selection,
                    label: "s".into(),
                    value: 0.03,
                },
            ],
        };
        assert!(attribution_consistent(&r));
    }

    #[test]
    fn risk_model_cmp_not_self_produced() {
        let e = engine();
        let r = e.risk_model_cmp(&RiskModelId(1), Timestamp(1));
        assert_eq!(r.model, RiskModelId(1));
    }

    #[test]
    fn diag_reports_traceable_per_subject() {
        let e = engine();
        let a = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        let b = e.factor_test(&factor(2), &MeasurementInput::Book(alfars_book::BookId(2)));
        assert_ne!(a.factor, b.factor);
    }

    #[test]
    fn diag_slice_equals_whole_bitwise() {
        // Real I-11 semantics: per-day cross-sectional rank IC computed on
        // date slices and concatenated must equal the whole-run series
        // bitwise (each day is an independent cross-section).
        let factor_days: Vec<Vec<f64>> = vec![
            vec![3.0, 1.0, 2.0, 5.0, 4.0],
            vec![5.0, 2.0, 3.0, 1.0, 4.0],
            vec![1.0, 5.0, 4.0, 3.0, 2.0],
            vec![2.0, 4.0, 1.0, 5.0, 3.0],
            vec![4.0, 3.0, 5.0, 2.0, 1.0],
            vec![3.0, 5.0, 2.0, 1.0, 4.0],
        ];
        let fwd_days: Vec<Vec<f64>> = vec![
            vec![0.1, 0.2, 0.0, 0.3, 0.15],
            vec![0.2, 0.1, 0.3, 0.0, 0.15],
            vec![0.0, 0.3, 0.15, 0.1, 0.2],
            vec![0.15, 0.2, 0.0, 0.3, 0.1],
            vec![0.3, 0.15, 0.2, 0.1, 0.0],
            vec![0.1, 0.3, 0.15, 0.0, 0.2],
        ];
        let whole = rank_ic_by_day(&factor_days, &fwd_days);
        let first = rank_ic_by_day(&factor_days[..3], &fwd_days[..3]);
        let second = rank_ic_by_day(&factor_days[3..], &fwd_days[3..]);
        let mut joined = first.clone();
        joined.extend(second);
        assert_eq!(
            joined, whole,
            "sliced series equals the whole series bitwise (I-11)"
        );
    }

    #[test]
    fn diag_report_refs_archive_not_embeds() {
        let mut e = engine();
        let parts = DiagReportParts {
            at: Timestamp(1),
            cutoff: ResearchCutoff::Date(TradingDate(200)),
            parts: vec![],
        };
        let r = e.produce_report(&parts);
        // Reports carry an archive reference, never raw fact payloads.
        assert!(r.archive_id.is_some());
        assert!(r.exec_cmp.is_none() && r.factor_test.is_none());
    }

    #[test]
    fn factor_test_required_stages_present() {
        let e = engine();
        let r = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        assert!(r.cv.oos_present && r.cv.leakage_gate);
        // P10 wires param sensitivity from executor research; until then
        // None is explicit (no fake values).
        assert!(r.cv.param_sensitivity.is_none());
    }

    #[test]
    fn monitor_direction_flip_alert_exists() {
        let e = engine();
        // Pub face without measurement input: no fabricated alerts.
        let plain = e.monitor(&factor(1), Timestamp(1));
        assert!(plain.alerts.is_empty());
        // Alert kernel: recent 5-point mean flips sign vs the window mean.
        let mut ics = vec![0.05; 40];
        ics.extend(vec![-0.05; 20]);
        let alerts = monitor_alerts(&ics);
        assert!(
            alerts
                .iter()
                .any(|a| matches!(a, MonitorAlert::DirectionFlip { .. })),
            "direction flip must be raised on a flipping IC series"
        );
        // No flip when the series is stable.
        let stable = vec![0.05; 60];
        assert!(
            !monitor_alerts(&stable)
                .iter()
                .any(|a| matches!(a, MonitorAlert::DirectionFlip { .. }))
        );
    }

    #[test]
    fn diag_readonly_interruption_idempotent() {
        let e = engine();
        let a = e.monitor(&factor(1), Timestamp(1));
        let b = e.monitor(&factor(1), Timestamp(1));
        assert_eq!(a, b);
    }

    #[test]
    fn lifecycle_transition_graph_valid() {
        let mut l = HypothesisLedger::new();
        let id = HypothesisId(1);
        l.register(&HypothesisEntry {
            id,
            subject: "x".into(),
        })
        .unwrap();
        let v = HypothesisVerdict {
            at: Timestamp(1),
            criteria_hit: vec![],
            decision: VerdictDecision::Failed,
        };
        l.verdict(&id, &v).unwrap();
        l.verdict(&id, &v).unwrap(); // -> Archived
        assert_eq!(
            l.verdict(&id, &v),
            Err(DiagError::InvalidInput),
            "Archived is terminal"
        );
    }

    #[test]
    fn diag_judgments_reproducible() {
        let e = engine();
        let a = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        let b = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        assert_eq!(a, b);
    }

    #[test]
    fn diag_report_does_not_mutate_subject() {
        let e = engine();
        let a = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        let b = e.factor_test(&factor(1), &MeasurementInput::Book(alfars_book::BookId(1)));
        assert_eq!(a, b, "report generation must not mutate the subject");
    }

    #[test]
    fn factor_test_rank_ic_average_rank_ties() {
        // Ties use average ranks; a hand-checked case:
        // factor [1,2,2,3] ranks [1,2.5,2.5,4] vs fwd [-1,-0.5,0.5,1].
        let factor = vec![1.0, 2.0, 2.0, 3.0];
        let fwd = vec![-1.0, -0.5, 0.5, 1.0];
        // Average-rank tie check: [1,2,2,3] average ranks [1,2.5,2.5,4].
        let ranks = average_ranks(&factor);
        assert_eq!(ranks, vec![1.0, 2.5, 2.5, 4.0]);
        // Tied ranks are not perfectly monotone in rank space: hand value
        // r = 4.5 / sqrt(4.5 * 5.0) = 0.948683...
        let ic = rank_ic(&factor, &fwd).expect("ic");
        assert!(
            (ic - 0.948683).abs() < 1e-5,
            "tied-rank case matches hand value, got {ic}"
        );
        // Without ties a monotone case gives exactly +1.
        let mono_f = vec![1.0, 2.0, 3.0, 4.0];
        let mono_r = vec![-1.0, -0.5, 0.5, 1.0];
        let ic1 = rank_ic(&mono_f, &mono_r).expect("monotone ic");
        assert!(
            (ic1 - 1.0).abs() < 1e-12,
            "monotone case gives +1, got {ic1}"
        );
        // Missing pairs are dropped pairwise.
        let with_nan = vec![1.0, f64::NAN, 2.0, 3.0];
        let ic2 = rank_ic(&with_nan, &mono_r).expect("ic with nan");
        assert!((ic2 - 1.0).abs() < 1e-12, "nan pair dropped, got {ic2}");
    }

    #[test]
    fn factor_test_decay_window_thresholds() {
        assert_eq!(decay_classify(0.0), DecayClassification::Stable);
        assert_eq!(decay_classify(-0.2), DecayClassification::Stable);
        assert_eq!(decay_classify(-0.21), DecayClassification::MildDecay);
        assert_eq!(decay_classify(-0.5), DecayClassification::MildDecay);
        assert_eq!(decay_classify(-0.51), DecayClassification::SignificantDecay);
        assert_eq!(decay_classify(-1.0), DecayClassification::SignificantDecay);
        assert_eq!(decay_classify(-1.01), DecayClassification::SevereDecay);
        // Fewer than 20 points -> None (not Stable).
        let short: Vec<f64> = (0..10).map(|i| i as f64 * -0.3).collect();
        assert_eq!(decay_rate(&short), None);
        // 20+ declining points -> negative slope.
        let long: Vec<f64> = (0..63).map(|i| 1.0 - i as f64 * 0.01).collect();
        let slope = decay_rate(&long).expect("slope");
        assert!(
            slope < -0.005,
            "declining series gives negative slope, got {slope}"
        );
    }

    #[test]
    fn monitor_ks_two_sample_pvalue() {
        // Identical distributions -> D ~ 0.
        let a: Vec<f64> = (0..60).map(|i| (i % 10) as f64).collect();
        let (d, p) = two_sample_ks(&a, &a);
        assert!(d.abs() < 1e-12, "identical distributions D={d}");
        assert!((p - 1.0).abs() < 1e-9, "identical -> p=1, got {p}");
        // Shifted distributions -> large D, small p.
        let b: Vec<f64> = (0..60).map(|i| (i % 10) as f64 + 100.0).collect();
        let (d2, p2) = two_sample_ks(&a, &b);
        assert!(d2 > 0.5, "shifted -> large D, got {d2}");
        assert!(p2 < 0.05, "shifted -> small p, got {p2}");
        // Small samples -> not measured (0, 1).
        let small: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let (d3, p3) = two_sample_ks(&small, &a);
        assert_eq!(d3, 0.0);
        assert_eq!(p3, 1.0);
    }

    #[test]
    fn factor_test_bh_fdr_and_bonferroni() {
        // BH hand fixture: p = [0.01, 0.02, 0.04, 0.9], alpha=0.05, m=4.
        // Sorted: 0.01(k=1, thr 0.0125 ok), 0.02(k=2, thr 0.025 ok),
        // 0.04(k=3, thr 0.0375 NO) -> k_max=2, threshold=0.025.
        let pvals = vec![0.01, 0.02, 0.04, 0.9];
        let fdr = bh_fdr(&pvals, 0.05);
        assert_eq!(fdr.alpha, 0.05);
        assert!((fdr.threshold - 0.025).abs() < 1e-12);
        assert_eq!(fdr.significant, vec![0, 1], "k_max=2 -> first two sorted");
        assert!(
            !fdr.significant.contains(&2),
            "p=0.04 above threshold 0.025"
        );
        // k_max = 0 -> empty significant, threshold 0.
        let none = bh_fdr(&vec![0.5, 0.6], 0.05);
        assert_eq!(none.threshold, 0.0);
        assert!(none.significant.is_empty());
        // Bonferroni: threshold = alpha / m.
        let bonf = bonferroni(&vec![0.01, 0.03], 0.05);
        assert!((bonf.threshold - 0.025).abs() < 1e-12);
        assert_eq!(bonf.significant, vec![0]);
    }

    #[test]
    fn factor_test_icir_sequence() {
        // Fewer than 2 points -> None.
        assert_eq!(icir_of(&[0.1]), None);
        assert_eq!(icir_of(&[]), None);
        // Sample std (n−1, cr-068 A-01 addendum): [0.05, 0.15] -> mean 0.1,
        // sample var = (0.05² + 0.05²) / 1 = 0.005, sd = √0.005,
        // icir = 0.1 / √0.005 = √2.
        let icir = icir_of(&[0.05, 0.15]).expect("icir");
        assert!(icir.is_finite());
        assert!(
            (icir - 2.0_f64.sqrt()).abs() < 1e-12,
            "mean 0.1 / sample std √0.005 = √2, got {icir}"
        );
    }

    // ------------------------------------------------------------------
    // cr-068 (I-19~I-22): panel-driven factor-test lock tests.
    // ------------------------------------------------------------------

    fn td(day: u64) -> TradingDate {
        TradingDate::from_days(day)
    }

    fn dummy_report(ppy: f64, turnover: f64) -> BacktestReport {
        BacktestReport {
            dates: vec![],
            annualized_return: 0.0,
            sharpe_ratio: 0.0,
            max_drawdown: 0.0,
            turnover,
            weight_turnover: turnover,
            win_rate: 0.0,
            calmar_ratio: 0.0,
            periods_per_year: ppy,
        }
    }

    /// Compound NAV from capital with the same recurrence the projection
    /// uses (nav(t+1) = nav(t) × (1 + r(t))).
    fn compound_nav(
        capital: f64,
        dates: &[TradingDate],
        returns: &[f64],
    ) -> Vec<(TradingDate, f64)> {
        let mut value = capital;
        dates
            .iter()
            .zip(returns)
            .map(|(d, r)| {
                value *= 1.0 + r;
                (*d, value)
            })
            .collect()
    }

    /// I-19 hand fixture: 4 instruments x 4 factor days, market axis with a
    /// one-day T+1 tail. vwap chains realize the designed returns
    /// i0 r=[.01,.03,.01,.02] / i1 r=[.02,.02,.05,.01] /
    /// i2 r=[.03,.01,.02,.03] / i3 r=[.04,.04,.03,.01].
    fn hand_calc_panel() -> FactorPanelInput {
        let vwap_rows = [
            [100.0, 100.0, 100.0, 100.0],
            [101.0, 102.0, 103.0, 104.0],
            [104.03, 104.04, 104.03, 108.16],
            [105.0703, 109.242, 106.1106, 111.4048],
            [107.171706, 110.33442, 109.293918, 112.518848],
        ];
        let vwap: Vec<Option<f64>> = vwap_rows
            .iter()
            .flat_map(|row| row.iter().map(|v| Some(*v)))
            .collect();
        // d0 tie [1,2,2,3]; d1 NaN pair (i1); d2 i1 NotInUniverse; d3 one
        // pair only -> day omitted.
        let values: Vec<Option<f64>> = vec![
            Some(1.0),
            Some(2.0),
            Some(2.0),
            Some(3.0),
            Some(3.0),
            None,
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(9.0),
            Some(2.0),
            Some(3.0),
            None,
            None,
            Some(1.0),
            None,
        ];
        let mut missing = vec![None; 16];
        missing[2 * 4 + 1] = Some(MissingReason::NotInUniverse);
        FactorPanelInput {
            dates: (1..=4).map(td).collect(),
            instruments: (1..=4).map(InstrumentId::new).collect(),
            values,
            missing,
            mask_fingerprint: Some("mask-fp-test".into()),
            market: MarketPanelRef {
                dates: (1..=5).map(td).collect(),
                instruments: (1..=4).map(InstrumentId::new).collect(),
                vwap,
            },
        }
    }

    #[test]
    fn factor_test_panel_rank_ic_per_day_hand_calc() {
        // I-19 heart: per-day members-only cross-sectional Rank IC with
        // average ties and pairwise-complete handling; the < 2-pair day is
        // omitted; the benchmark is the member equal-weight mean of the SAME
        // return panel under the SAME mask.
        let e = engine();
        let report = e.factor_test(
            &factor(1),
            &MeasurementInput::FactorPanel(hand_calc_panel()),
        );
        // d0: factor [1,2,2,3] ranks [1,2.5,2.5,4] vs return ranks [1,2,3,4]
        //     -> 4.5 / √(4.5 × 5) = 0.9486832980505138.
        // d1: NaN pair dropped -> (3,.03),(1,.01),(2,.04): f-ranks [3,1,2]
        //     vs r-ranks [2,1,3] -> 0.5.
        // d2: i1 NotInUniverse excluded -> monotone triple -> 1.0.
        // d3: < 2 pairs -> omitted.
        let series = &report.ic_series;
        assert_eq!(series.len(), 3, "one IC day per measurable cross-section");
        let expected = [(td(1), 0.9486832980505138), (td(2), 0.5), (td(3), 1.0)];
        for ((d, ic), (ed, eic)) in series.iter().zip(expected.iter()) {
            assert_eq!(d, ed, "IC series date order");
            assert!(
                (ic - eic).abs() < 1e-12,
                "day {ed:?}: ic {ic} != hand {eic}"
            );
        }
        let ic = report.ic.expect("ic");
        assert!((ic - 0.816227766016838).abs() < 1e-12, "mean ic, got {ic}");
        let icir = report.icir.expect("icir");
        assert!(
            (icir - 2.967446710597102).abs() < 1e-9,
            "sample-std icir, got {icir}"
        );
        assert_eq!(report.ic_positive_ratio, Some(1.0));
        // Benchmark: d0/d1 all four members, d2 i1 masked out (0.06/3),
        // d3 all four (0.07/4). vwap-division fp noise -> 1e-9 band.
        let bench_expected = [0.025, 0.025, 0.02, 0.0175];
        let bench = &report.screen.is_none();
        assert!(*bench, "IC-only report has no screen section");
        let coverage = report.coverage.expect("coverage");
        assert_eq!(coverage.expected, 4, "four admitted days with a T+1 tail");
        assert_eq!(coverage.actual, 3, "d3 omitted (< 2 pairs)");
        assert_eq!(report.sample_size, 10, "4 + 3 + 3 pairs");
        // The benchmark lives in the screen section; validate it through a
        // minimal screen product so the same series is exercised.
        let product = ScreenProduct {
            layers: vec![LayerSummary {
                bin: 0,
                nav: compound_nav(
                    1.0,
                    &(1..=4).map(td).collect::<Vec<_>>(),
                    &[0.0, 0.0, 0.0, 0.0],
                ),
                returns: vec![0.0, 0.0, 0.0, 0.0],
                report: dummy_report(4.0, 0.1),
            }],
            long_short: LongShortSection {
                nav: compound_nav(
                    1.0,
                    &(1..=4).map(td).collect::<Vec<_>>(),
                    &[0.0, 0.0, 0.0, 0.0],
                ),
                returns: vec![0.0, 0.0, 0.0, 0.0],
                report: dummy_report(4.0, 0.1),
                spread: 0.0,
                long_leg: LegSeries {
                    nav: compound_nav(
                        1.0,
                        &(1..=4).map(td).collect::<Vec<_>>(),
                        &[0.0, 0.0, 0.0, 0.0],
                    ),
                    returns: vec![0.0, 0.0, 0.0, 0.0],
                    report: dummy_report(4.0, 0.1),
                },
                short_leg: LegSeries {
                    nav: compound_nav(
                        1.0,
                        &(1..=4).map(td).collect::<Vec<_>>(),
                        &[0.0, 0.0, 0.0, 0.0],
                    ),
                    returns: vec![0.0, 0.0, 0.0, 0.0],
                    report: dummy_report(4.0, 0.1),
                },
                direction: "long".into(),
            },
            freeze_events: vec![],
        };
        let with_screen = e.factor_test(
            &factor(1),
            &MeasurementInput::ScreenResult(ScreenResultInput {
                panel: hand_calc_panel(),
                screen: product,
            }),
        );
        let section = with_screen.screen.expect("screen section");
        assert_eq!(section.benchmark.len(), 4);
        for ((d, b), eb) in section.benchmark.iter().zip(bench_expected.iter()) {
            assert!((b - eb).abs() < 1e-9, "benchmark {d:?}: {b} != hand {eb}");
        }
        // Mask check: d2 benchmark uses only the three members.
        assert!(
            (section.benchmark[2].1 - 0.02).abs() < 1e-9,
            "NotInUniverse member excluded from the benchmark"
        );
    }

    /// 3-layer x 4-day screen product fixture (capital 1e6, ppy 4.0). The
    /// top layer equals the long leg (disjoint legs convention); the
    /// long-short returns are the elementwise leg sum (executor I-43).
    fn three_layer_product() -> (ScreenProduct, Vec<TradingDate>) {
        let dates: Vec<TradingDate> = (1..=4).map(td).collect();
        let capital = 1_000_000.0;
        let ppy = 4.0;
        let l0_ret = vec![0.0, 0.0, 0.0, 0.0];
        let l1_ret = vec![0.10, 0.00, -0.10, 0.15];
        let top_ret = vec![0.20, 0.10, 0.00, 0.30];
        let short_ret = vec![-0.05, -0.02, 0.01, -0.08];
        let ls_ret: Vec<f64> = top_ret
            .iter()
            .zip(short_ret.iter())
            .map(|(a, b)| a + b)
            .collect();
        let layer = |bin: usize, ret: &Vec<f64>, turnover: f64| LayerSummary {
            bin,
            nav: compound_nav(capital, &dates, ret),
            returns: ret.clone(),
            report: dummy_report(ppy, turnover),
        };
        let product = ScreenProduct {
            layers: vec![
                layer(0, &l0_ret, 0.11),
                layer(1, &l1_ret, 0.22),
                layer(2, &top_ret, 0.33),
            ],
            long_short: LongShortSection {
                nav: compound_nav(capital, &dates, &ls_ret),
                returns: ls_ret,
                report: dummy_report(ppy, 0.44),
                spread: 0.5,
                long_leg: LegSeries {
                    nav: compound_nav(capital, &dates, &top_ret),
                    returns: top_ret,
                    report: dummy_report(ppy, 0.33),
                },
                short_leg: LegSeries {
                    nav: compound_nav(capital, &dates, &short_ret),
                    returns: short_ret,
                    report: dummy_report(ppy, 0.55),
                },
                direction: "long".into(),
            },
            freeze_events: vec![FreezeEvent {
                matrix: "layer:2".into(),
                instrument: InstrumentId::new(1),
                start: td(2),
                end: Some(td(3)),
                days: 2,
            }],
        };
        (product, dates)
    }

    #[test]
    fn factor_test_screen_section_passthrough_bitwise() {
        // I-20: layers / long_short / freeze_events pass through from the
        // screen product bitwise — diag measures on top, it never recomputes
        // the T1 kernel outputs. Deliberately odd report metrics (turnover
        // 0.33 etc., spread 0.5) would differ under any recomputation.
        let e = engine();
        let (product, _) = three_layer_product();
        let expected_layers = product.layers.clone();
        let expected_ls = product.long_short.clone();
        let expected_freezes = product.freeze_events.clone();
        let report = e.factor_test(
            &factor(1),
            &MeasurementInput::ScreenResult(ScreenResultInput {
                panel: hand_calc_panel(),
                screen: product,
            }),
        );
        let section = report.screen.expect("screen section");
        assert_eq!(
            section.layers, expected_layers,
            "layers pass through bitwise (I-20)"
        );
        assert_eq!(
            section.long_short, expected_ls,
            "long_short passes through bitwise (I-20)"
        );
        assert_eq!(
            section.freeze_events, expected_freezes,
            "freeze events pass through from the screen diagnostics"
        );
    }

    #[test]
    fn factor_test_screen_section_wire_roundtrip_bitwise() {
        // cr-068: the DiagRun artifact carries the full screen section wire —
        // encode/decode is field-faithful so the lab result projection (and
        // the Python read surface) sees the I-20 bitwise passthrough intact.
        let e = engine();
        let (product, _) = three_layer_product();
        let report = e.factor_test(
            &factor(1),
            &MeasurementInput::ScreenResult(ScreenResultInput {
                panel: hand_calc_panel(),
                screen: product,
            }),
        );
        let section = report.screen.expect("screen section");
        let wire = screen_section_to_wire(&section);
        let decoded = screen_section_from_wire(&wire).expect("wire decodes");
        assert_eq!(
            decoded, section,
            "screen section wire round-trip is bitwise (I-20 survives the artifact)"
        );
    }

    #[test]
    fn factor_test_leg_projection_invariants() {
        // I-21: long_only.returns == top layer returns bitwise;
        // short_only.returns == short_leg returns; the leg decomposition
        // ret_ls == ret_ll + ret_sl still holds; both projections carry the
        // CompoundProjection caliber marker.
        let e = engine();
        let (product, dates) = three_layer_product();
        let report = e.factor_test(
            &factor(1),
            &MeasurementInput::ScreenResult(ScreenResultInput {
                panel: hand_calc_panel(),
                screen: product,
            }),
        );
        let section = report.screen.expect("screen section");
        let top = &section.layers[2];
        assert_eq!(
            section.long_only.returns, top.returns,
            "long_only returns == top layer returns bitwise (I-21)"
        );
        assert_eq!(
            section.short_only.returns, section.long_short.short_leg.returns,
            "short_only returns == short_leg returns (I-21)"
        );
        for (i, r_ls) in section.long_short.returns.iter().enumerate() {
            assert_eq!(
                *r_ls,
                section.long_short.long_leg.returns[i] + section.long_short.short_leg.returns[i],
                "ret_ls == ret_ll + ret_sl (executor I-43 carries through)"
            );
        }
        assert_eq!(
            section.long_only.caliber,
            ProjectionCaliber::CompoundProjection
        );
        assert_eq!(
            section.short_only.caliber,
            ProjectionCaliber::CompoundProjection
        );
        // Projection NAV: capital recovered as nav0 / (1 + r0), then the
        // Compound recurrence — recompute with the identical op order.
        let capital = top.nav[0].1 / (1.0 + top.returns[0]);
        let expected_nav = compound_nav(capital, &dates, &top.returns);
        assert_eq!(
            section.long_only.nav, expected_nav,
            "long_only NAV is the Compound projection from capital"
        );
        let expected_short_nav =
            compound_nav(capital, &dates, &section.long_short.short_leg.returns);
        assert_eq!(
            section.short_only.nav, expected_short_nav,
            "short_only NAV is the Compound projection from capital"
        );
        // The projection report is recomputed on the projection series;
        // turnover is the source weight-schedule property (inherited).
        assert_eq!(section.long_only.report.turnover, top.report.turnover);
        assert_eq!(section.long_only.report.periods_per_year, 4.0);
        assert_eq!(
            section.short_only.report.turnover,
            section.long_short.short_leg.report.turnover
        );
    }

    #[test]
    fn factor_test_excess_hand_calc() {
        // I-22 hand calc: 3 layers x 4 days. 2 instruments with
        // i0 r=[.10,-.10,.00,.20] / i1 r=[.00,.10,-.10,.10], i1
        // NotInUniverse on d2 -> benchmark = [.05, .00, .00 (i0 only), .15].
        let vwap_rows = [
            [100.0, 100.0],
            [110.0, 100.0],
            [99.0, 110.0],
            [99.0, 99.0],
            [118.8, 108.9],
        ];
        let vwap: Vec<Option<f64>> = vwap_rows
            .iter()
            .flat_map(|row| row.iter().map(|v| Some(*v)))
            .collect();
        let values: Vec<Option<f64>> = vec![
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(2.0),
            Some(1.0),
            Some(2.0),
        ];
        let mut missing = vec![None; 8];
        missing[2 * 2 + 1] = Some(MissingReason::NotInUniverse);
        let instruments: Vec<InstrumentId> = (1..=2).map(InstrumentId::new).collect();
        let panel = FactorPanelInput {
            dates: (1..=4).map(td).collect(),
            instruments: instruments.clone(),
            values,
            missing,
            mask_fingerprint: None,
            market: MarketPanelRef {
                dates: (1..=5).map(td).collect(),
                instruments,
                vwap,
            },
        };
        let (product, _) = three_layer_product();
        let e = engine();
        let report = e.factor_test(
            &factor(1),
            &MeasurementInput::ScreenResult(ScreenResultInput {
                panel,
                screen: product,
            }),
        );
        let section = report.screen.expect("screen section");
        // Benchmark: member equal-weight T+1 mean (same return panel, same
        // mask as the IC family). 1e-9 band for vwap-division fp noise.
        let bench_expected = [(td(1), 0.05), (td(2), 0.00), (td(3), 0.00), (td(4), 0.15)];
        assert_eq!(section.benchmark.len(), 4);
        for ((d, b), (ed, eb)) in section.benchmark.iter().zip(bench_expected.iter()) {
            assert_eq!(d, ed);
            assert!((b - eb).abs() < 1e-9, "benchmark {ed:?}: {b} != hand {eb}");
        }
        // Excess = layer return − benchmark, day-aligned. Layer returns
        // L0=[0,0,0,0], L1=[.10,0,-.10,.15], L2=[.20,.10,0,.30]; the
        // long-short composite is [0.15, 0.08, 0.01, 0.22].
        let excess_expected: [(&str, [f64; 4], f64); 4] = [
            ("layer:0", [-0.05, 0.00, 0.00, -0.15], -1.6329931618554523),
            ("layer:1", [0.05, 0.00, -0.10, 0.00], -0.45883146774112354),
            ("layer:2", [0.15, 0.10, 0.00, 0.15], 3.265986323710904),
            ("long_short", [0.10, 0.08, 0.01, 0.07], 3.8758511609996353),
        ];
        assert_eq!(section.excess.len(), 4, "three layers + long-short");
        for (actual, (subject, expected_series, expected_ir)) in
            section.excess.iter().zip(excess_expected.iter())
        {
            assert_eq!(actual.subject, *subject);
            assert_eq!(actual.series.len(), 4);
            for ((_, x), ex) in actual.series.iter().zip(expected_series.iter()) {
                assert!((x - ex).abs() < 1e-9, "{subject}: excess {x} != hand {ex}");
            }
            let ir = actual.information_ratio.expect("IR with 4 points");
            assert!(
                (ir - expected_ir).abs() < 1e-9,
                "{subject}: IR {ir} != hand {expected_ir} (population std x √ppy=2)"
            );
        }
        // Monotonicity: layer means [0, 0.0375, 0.15] strictly increasing
        // vs layer index -> Spearman = +1.
        assert!(
            (section.monotonicity - 1.0).abs() < 1e-12,
            "monotonicity = +1 for increasing layer means, got {}",
            section.monotonicity
        );
    }

    #[test]
    fn monitor_crowding_composite_buckets() {
        // All inputs at the low end -> Normal.
        let low = crowding_composite(Some(0.1), Some(0.1), Some(0.1), Some(0.1), Some(0.1));
        assert!(low.unwrap() < 0.5, "low inputs -> Normal");
        // All inputs at the high end -> Extreme (>= 0.7).
        let high = crowding_composite(Some(0.9), Some(0.9), Some(0.9), Some(0.9), Some(0.9));
        assert!(high.unwrap() >= 0.7, "high inputs -> Extreme");
        // Valuation spread direction: high spread (cheap) reduces crowding.
        let vs_high = crowding_composite(Some(1.0), Some(0.5), Some(0.5), Some(0.5), Some(0.5));
        let vs_low = crowding_composite(Some(0.0), Some(0.5), Some(0.5), Some(0.5), Some(0.5));
        assert!(
            vs_high.unwrap() < vs_low.unwrap(),
            "high valuation spread (cheap) must lower crowding"
        );
        // Missing inputs re-normalize; all missing -> None.
        let partial = crowding_composite(Some(1.0), None, None, None, None);
        assert!((partial.unwrap() - 0.0).abs() < 1e-12, "1 - 1.0 = 0");
        assert_eq!(crowding_composite(None, None, None, None, None), None);
        // Percentile normalization helper.
        let window = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(percentile_rank(2.0, &window), 0.5);
        assert_eq!(percentile_rank(5.0, &window), 1.0);
    }

    fn as_f64(v: &parquet::record::Field) -> Option<f64> {
        match v {
            parquet::record::Field::Double(d) => Some(*d),
            parquet::record::Field::Float(f) => Some(*f as f64),
            parquet::record::Field::Int(i) => Some(*i as f64),
            parquet::record::Field::Long(i) => Some(*i as f64),
            _ => None,
        }
    }

    #[test]
    fn lane5_exec_cmp_real_measurement() {
        // diag I-16: registered real fill stream -> real computation; unregistered -> explicit NaN.
        let clock = alfars_core::time::FrozenClock::new(Timestamp::from_micros(1_000_000));
        let mut engine = DiagEngine::new(&clock, ResearchCutoff::Instant(Timestamp(0)));
        let session = ExecSessionId(7);
        let fills = vec![
            alfars_executor::Fill {
                order_id: alfars_executor::OrderId(0),
                instrument: alfars_core::ids::InstrumentId::new(1),
                filled_qty: 60.0,
                price: 10.0,
                fees: 0.0,
                status: alfars_executor::FillStatus::Filled,
                at: Timestamp(1),
                event_id: None,
            },
            alfars_executor::Fill {
                order_id: alfars_executor::OrderId(0),
                instrument: alfars_core::ids::InstrumentId::new(1),
                filled_qty: 40.0,
                price: 10.0,
                fees: 0.0,
                status: alfars_executor::FillStatus::Filled,
                at: Timestamp(1),
                event_id: None,
            },
        ];
        engine.register_exec_session(
            session,
            vec![(alfars_core::ids::InstrumentId::new(1), 100.0)],
            fills,
        );
        let r = engine.exec_cmp(&session, Timestamp(1));
        assert!((r.expected_qty - 100.0).abs() < 1e-9);
        assert!((r.actual_qty - 100.0).abs() < 1e-9);
        assert!(r.deviation.abs() < 1e-9);
        assert_eq!(r.fills.len(), 2);
        assert_eq!(
            r.cancel_rate, 0.0,
            "bar-batch internal matching is always 0 = real zero"
        );
        // Unregistered -> NaN (not computable, never a fake nonzero measurement).
        let missing = engine.exec_cmp(&ExecSessionId(99), Timestamp(1));
        assert!(missing.expected_qty.is_nan());
        assert!(missing.actual_qty.is_nan());
        assert!(missing.deviation.is_nan());
    }

    #[test]
    fn lane5_risk_model_cmp_real_violation_rate() {
        // diag I-17: real return series (real tick parquet price differences)
        // -> real computation, matches formula recomputation and is not the
        // 0.05 constant. cr-057beta batch 6: hard-fail gate (cr-057alpha T-6
        // discipline) — a missing real slice panics naming the anchor + the
        // data source (no skip form).
        let path = alfars_data::testkit::tick_root().join("20251231/600731.SH/trades.parquet");
        let file = std::fs::File::open(&path).unwrap_or_else(|e| {
            panic!(
                "lane5_risk_model_cmp_real_violation_rate: real tick data missing at {path:?}: {e} (data source: .data/tick real tick parquet tree)"
            )
        });
        let reader = parquet::file::reader::SerializedFileReader::new(file).expect("parquet open");
        use parquet::file::reader::FileReader;
        let mut prices = Vec::new();
        for row in reader.get_row_iter(None).expect("row iter") {
            let row = row.expect("row");
            let cols: Vec<f64> = row
                .get_column_iter()
                .filter_map(|(_, v)| as_f64(v))
                .collect();
            if let Some(pp) = cols.get(1).copied()
                && pp.is_finite()
                && pp > 0.0
            {
                prices.push(pp);
            }
        }
        assert!(prices.len() >= 2, "need real prices");
        let returns: Vec<f64> = prices.windows(2).map(|w| w[1] / w[0] - 1.0).collect();
        let model = alfars_risk::RiskModelId(3);
        let mut engine = DiagEngine::new(
            &alfars_core::time::FrozenClock::new(Timestamp::from_micros(1_000_000)),
            ResearchCutoff::Instant(Timestamp(0)),
        );
        engine.register_risk_series(model, returns.clone());
        let r = engine.risk_model_cmp(&model, Timestamp(1));
        let n = returns.len() as f64;
        let mean = returns.iter().sum::<f64>() / n;
        let var = returns.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        let threshold = 1.645 * var.sqrt();
        let expected_rate = returns.iter().filter(|x| **x < -threshold).count() as f64 / n;
        assert!((r.var_hit_rate - expected_rate).abs() < 1e-9);
        assert!(
            (r.var_hit_rate - 0.05).abs() > 1e-9,
            "must not be the 0.05 stub constant"
        );
        assert_eq!(r.at, Timestamp(1), "time authority: passed at");
        // Unregistered -> NaN.
        let missing = engine.risk_model_cmp(&alfars_risk::RiskModelId(4), Timestamp(1));
        assert!(missing.var_hit_rate.is_nan());
    }

    #[test]
    fn lane5_autopsy_real_metrics() {
        // diag I-18: failure_mode/confidence computed by formula (hand-computed golden).
        let clock = alfars_core::time::FrozenClock::new(Timestamp::from_micros(2_000_000));
        let engine = DiagEngine::new(&clock, ResearchCutoff::Instant(Timestamp(0)));
        let id = crate::HypothesisId(1);
        let terminal = TerminalMetrics {
            in_sample_ic: 0.1,
            out_of_sample_ic: -0.1,
            oos_decay_rate: 0.0,
            overfitting_score: 0.0,
            rolling_oos_trend: 0.0,
            crowding_score: 0.0,
            drift_magnitude: 0.0,
            total_days_active: 126,
        };
        let r = engine.autopsy(&id, &terminal);
        assert_eq!(r.failure_mode, FailureMode::Overfitting);
        let expected_conf = 1.0_f64 - (-(126.0_f64 * 0.1_f64) / 63.0_f64).exp();
        assert!(
            (r.confidence - expected_conf).abs() < 1e-9,
            "{} vs {}",
            r.confidence,
            expected_conf
        );
        assert_eq!(r.archived_at, Timestamp::from_micros(2_000_000));
        // Unknown branch + HypothesisLedger version consistency (set_archived_at).
        let mut ledger = HypothesisLedger::new();
        ledger.set_archived_at(Timestamp::from_micros(3_000_000));
        let neutral = TerminalMetrics {
            in_sample_ic: 0.05,
            out_of_sample_ic: 0.03,
            oos_decay_rate: 0.01,
            overfitting_score: 0.0,
            rolling_oos_trend: 0.0,
            crowding_score: 0.2,
            drift_magnitude: 0.1,
            total_days_active: 63,
        };
        assert_eq!(classify_failure(&neutral), FailureMode::Unknown);
        let lr = ledger.autopsy(&id, &neutral);
        assert_eq!(lr.archived_at, Timestamp::from_micros(3_000_000));
        assert!(
            (lr.confidence - (1.0_f64 - (-(63.0_f64 * 0.03_f64) / 63.0_f64).exp())).abs() < 1e-9
        );
    }

    // ------------------------------------------------------------------
    // Math Dossier D1 pilot A: BH-FDR / Bonferroni third-party golden.
    // Data class = mathematical-vector (NOT synthetic market data).
    // ------------------------------------------------------------------

    fn math_dossier_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/math_dossier")
    }

    fn golden_f64(value: &serde_json::Value, case: &str, field: &str) -> f64 {
        value
            .as_f64()
            .unwrap_or_else(|| panic!("{case}: {field} is not a number"))
    }

    fn golden_usize_vec(value: &serde_json::Value, case: &str, field: &str) -> Vec<usize> {
        value
            .as_array()
            .unwrap_or_else(|| panic!("{case}: {field} is not an array"))
            .iter()
            .map(|v| v.as_u64().expect("selected index is not an integer") as usize)
            .collect()
    }

    fn assert_close(actual: f64, expected: f64, case: &str, field: &str) {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "{case}: {field} {actual} != golden {expected}"
        );
    }

    #[test]
    fn math_dossier_fdr_golden_matches_r() {
        let raw = std::fs::read_to_string(math_dossier_dir().join("fdr_golden.json"))
            .expect("fdr_golden.json should be committed");
        let golden: serde_json::Value =
            serde_json::from_str(&raw).expect("fdr_golden.json is valid JSON");
        assert_eq!(
            golden["schema"].as_str(),
            Some("math-dossier-fdr-golden.v1"),
            "golden schema pinned"
        );
        assert_eq!(
            golden["data_class"].as_str(),
            Some("mathematical-vector"),
            "D1 FDR cases are mathematical vectors, not market data"
        );
        let cases = golden["cases"].as_array().expect("golden cases array");
        assert!(!cases.is_empty(), "golden must contain cases");
        for case in cases {
            let label = case["label"].as_str().expect("case label");
            let p: Vec<f64> = case["p"]
                .as_array()
                .expect("case p array")
                .iter()
                .map(|v| golden_f64(v, label, "p"))
                .collect();
            let alpha = golden_f64(&case["alpha"], label, "alpha");
            let bh = bh_fdr(&p, alpha);
            let bonf = bonferroni(&p, alpha);
            assert_close(
                bh.threshold,
                golden_f64(&case["bh_threshold"], label, "bh_threshold"),
                label,
                "bh_threshold",
            );
            assert_eq!(
                bh.significant,
                golden_usize_vec(&case["bh_selected"], label, "bh_selected"),
                "{label}: bh selected"
            );
            assert_close(
                bonf.threshold,
                golden_f64(&case["bonf_threshold"], label, "bonf_threshold"),
                label,
                "bonf_threshold",
            );
            assert_eq!(
                bonf.significant,
                golden_usize_vec(&case["bonf_selected"], label, "bonf_selected"),
                "{label}: bonf selected"
            );
        }
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn math_dossier_fdr_properties_on_sampled_finite_vectors() {
        // Regression/lower-bound anchor only: the correctness anchor for the
        // same properties is the R golden above. Inputs are mathematical
        // vectors in [0, 1].
        let mut state = 0x0123_4567_89ab_cdef_u64;
        for _case in 0..2000 {
            let m = (lcg_next(&mut state) % 8) as usize;
            let alpha = if lcg_next(&mut state) % 2 == 0 {
                0.05
            } else {
                0.25
            };
            let p: Vec<f64> = (0..m)
                .map(|_| (lcg_next(&mut state) >> 11) as f64 / (1u64 << 53) as f64)
                .collect();
            let bh = bh_fdr(&p, alpha);
            let bonf = bonferroni(&p, alpha);
            assert!(bh.threshold >= 0.0 && bh.threshold <= alpha + 1e-12);
            if bh.significant.is_empty() {
                assert_eq!(bh.threshold, 0.0, "k_max=0 -> threshold=0");
            }
            for &i in &bh.significant {
                assert!(
                    p[i] <= bh.threshold + 1e-12,
                    "selected p must be at or below threshold"
                );
            }
            for (i, &pi) in p.iter().enumerate() {
                assert_eq!(
                    bh.significant.contains(&i),
                    pi <= bh.threshold,
                    "selected iff p_i <= threshold (reverse direction)"
                );
            }
            for &i in &bonf.significant {
                assert!(bh.significant.contains(&i), "bonf selected ⊆ bh selected");
                assert!(p[i] <= bonf.threshold + 1e-12);
            }
        }
    }

    #[test]
    fn cr205_average_ranks_is_scale_invariant_for_small_magnitude_factors() {
        // Mathematical fixture (CR-205 #8 + F5): Amihud-like small-scale values
        // (~1e-14) must not be collapsed into a single tie bucket, and IEEE
        // signed zeros (-0.0 vs +0.0) must receive identical average ranks.
        let base = vec![1.0, 2.0, 3.0, 3.0, 5.0, 8.0, 13.0];
        let tiny: Vec<f64> = base.iter().map(|v| v * 1e-14).collect();
        let ret = vec![-0.02, -0.01, 0.0, 0.005, 0.01, 0.02, 0.03];
        assert_eq!(average_ranks(&tiny), average_ranks(&base));
        let ic_base = rank_ic(&base, &ret).expect("base rank ic");
        let ic_tiny = rank_ic(&tiny, &ret).expect("tiny rank ic");
        assert_eq!(ic_base.to_bits(), ic_tiny.to_bits());

        let signed_zeros = vec![-1.0, -0.0, 0.0, 1.0];
        assert_eq!(average_ranks(&signed_zeros), vec![1.0, 2.5, 2.5, 4.0]);
    }
}

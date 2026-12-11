//! Real-data binding and whole-run result anchors for CR-127.
use super::*;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::time::Date;
use alfars_data::legacy::research::share_scale_testkit::{BUDGET, Fixture, fixture};

struct OwnedTestWeights {
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    weights: Vec<f64>,
    factor_fingerprint: String,
    qcut_label_fingerprint: String,
    payload_fingerprint: String,
}

impl OwnedTestWeights {
    fn view(&self) -> ExecutorWeightMatrixView<'_> {
        ExecutorWeightMatrixView {
            dates: &self.dates,
            instruments: &self.instruments,
            weights: &self.weights,
            subject: ExecutorWeightSubject::LongShort,
            factor_fingerprint: &self.factor_fingerprint,
            qcut_label_fingerprint: &self.qcut_label_fingerprint,
            payload_fingerprint: &self.payload_fingerprint,
        }
    }
}

struct OwnedTestProvenance {
    qcut_label_ref: ExecutorQcutLabelId,
    direction: FactorDirection,
    factor_instance: String,
    factor_value_version_seq: usize,
    factor_value_panel_fingerprint: String,
    factor_input_panel_version: StablePanelVersion,
}

impl OwnedTestProvenance {
    fn view(&self) -> ExecutorQcutProvenanceView<'_> {
        ExecutorQcutProvenanceView {
            qcut_label_ref: &self.qcut_label_ref,
            direction: self.direction,
            factor_instance: &self.factor_instance,
            factor_value_version_seq: self.factor_value_version_seq,
            factor_value_panel_fingerprint: &self.factor_value_panel_fingerprint,
            factor_input_panel_version: &self.factor_input_panel_version,
        }
    }
}

fn weights(
    f: &Fixture,
    reverse: bool,
) -> (OwnedTestWeights, FactorWeightExecution, OwnedTestProvenance) {
    let n = f.scale.instruments().len();
    let dates = f.scale.dates();
    let raw = f.raw_close.core.channel_values(0).unwrap();
    let gaps = f.raw_close.core.channel_missing(0).unwrap();
    let mut values = vec![f64::NAN; raw.len()];
    let mut missing = vec![Some(MissingReason::Missing); raw.len()];
    values[n..].copy_from_slice(&raw[..raw.len() - n]);
    if reverse {
        for value in &mut values {
            *value = -*value;
        }
    }
    missing[n..].clone_from_slice(&gaps[..gaps.len() - n]);
    let direction = if reverse {
        FactorDirection::Reverse
    } else {
        FactorDirection::Long
    };
    let factor_instance = exec_hash(&(
        if reverse {
            "-lag(close,1)"
        } else {
            "lag(close,1)"
        },
        &f.raw_close.version,
    ))
    .unwrap();
    let mut signed_weights = vec![0.0; dates.len() * n];
    for t in 1..dates.len() {
        let row_start = t * n;
        let mut valid: Vec<(usize, f64)> = (0..n)
            .filter_map(|i| {
                (missing[row_start + i].is_none() && values[row_start + i].is_finite())
                    .then_some((i, values[row_start + i]))
            })
            .collect();
        valid.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        if valid.len() >= 2 {
            let mid = valid.len() / 2;
            let low_w = -0.5 / mid as f64;
            let high_w = 0.5 / (valid.len() - mid) as f64;
            for &(i, _) in &valid[..mid] {
                signed_weights[row_start + i] = low_w;
            }
            for &(i, _) in &valid[mid..] {
                signed_weights[row_start + i] = high_w;
            }
        }
    }
    let qcut_payload_fp = exec_hash(&("test-qcut-v1", &factor_instance, direction)).unwrap();
    let qcut_label_ref = ExecutorQcutLabelId {
        carrier_schema_version: "qcut-labels.v1".into(),
        rule: ExecutorQcutRule {
            bins: 2,
            rank_method: ExecutorQcutRankMethod::AverageRankAlpha,
            rule_version: "average-rank-alpha.v1".into(),
        },
        payload_fingerprint: qcut_payload_fp.clone(),
    };
    let signed_payload_fp = exec_hash(&signed_weights).unwrap();
    let row_states = (0..dates.len())
        .map(|t| {
            if t == 0 {
                WeightRowState::NoExecution(NoExecutionReason::UpstreamLag)
            } else {
                WeightRowState::Active
            }
        })
        .collect::<Vec<_>>();
    let mut provenance = SignedFactorWeightProvenance {
        factor_instance: factor_instance.clone(),
        factor_value_version_seq: 1,
        factor_value_panel_fingerprint: f.raw_close.version.fingerprint.clone(),
        factor_input_panel_version: f.raw_close.version.clone(),
        direction,
        qcut_label_ref: qcut_label_ref.clone(),
        signed_panel_fingerprint: signed_payload_fp.clone(),
        lag: FactorLag::OneSession,
        formation_policy: ExecutorFormationPolicy::LeadingUnavailablePrefixThenFail,
        row_state_fingerprint: exec_hash(&row_states).unwrap(),
        execution_weight_axes_fingerprint: exec_hash(&(dates, f.scale.instruments())).unwrap(),
        execution_weight_payload_fingerprint: signed_payload_fp.clone(),
        weight_rule_version: "signed-top-bottom-from-lagged-factor.v1".into(),
        payload_fingerprint: String::new(),
    };
    provenance.payload_fingerprint = exec_hash(&(
        provenance.factor_instance.as_str(),
        provenance.factor_value_version_seq,
        provenance.factor_value_panel_fingerprint.as_str(),
        &provenance.factor_input_panel_version,
        provenance.direction,
        &provenance.qcut_label_ref,
        provenance.signed_panel_fingerprint.as_str(),
        provenance.lag,
        provenance.formation_policy,
        provenance.row_state_fingerprint.as_str(),
        provenance.execution_weight_axes_fingerprint.as_str(),
        provenance.execution_weight_payload_fingerprint.as_str(),
        provenance.weight_rule_version.as_str(),
    ))
    .unwrap();
    let mut execution = FactorWeightExecution {
        schema_version: "factor-weight-execution.v1".into(),
        provenance,
        row_states,
        payload_fingerprint: String::new(),
    };
    execution.payload_fingerprint = execution.computed_payload_fingerprint().unwrap();
    let owned_weights = OwnedTestWeights {
        dates: dates.to_vec(),
        instruments: f.scale.instruments().to_vec(),
        weights: signed_weights,
        factor_fingerprint: factor_instance.clone(),
        qcut_label_fingerprint: qcut_payload_fp,
        payload_fingerprint: signed_payload_fp,
    };
    let owned_prov = OwnedTestProvenance {
        qcut_label_ref,
        direction,
        factor_instance,
        factor_value_version_seq: 1,
        factor_value_panel_fingerprint: f.raw_close.version.fingerprint.clone(),
        factor_input_panel_version: f.raw_close.version.clone(),
    };
    (owned_weights, execution, owned_prov)
}

fn run(
    f: &Fixture,
    reverse: bool,
    exchange: bool,
    budget: u64,
) -> Result<SerialFactorResult, ExecError> {
    let (weights, carrier, labels) = weights(f, reverse);
    let weights_view = weights.view();
    let labels_view = labels.view();
    let market = SerialMarketInputs {
        close: f.close.clone(),
        execution_price: f.execution.clone(),
        sizing_price: f.execution.clone(),
        raw_amount: f.amount.clone(),
    };
    if exchange {
        run_serial_matrix_share_exchange(
            &market,
            &weights_view,
            &carrier,
            &labels_view,
            &f.state,
            &f.annualization,
            &OrderExecutionModel {
                benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                sizing: SizingPolicy::ContinuousSizing,
            },
            &TradingConstraints::strict_factor(),
            &RebalanceSchedule::Daily,
            FactorCostProfile::AlphaBaseline,
            &SerialExposureDecl::SignedFactor {
                caliber: FixedBooksizeAdditive { booksize: 1000.0 },
                participation_caliber:
                    ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            },
            1_000_000.0,
            0.1,
            budget,
            &f.source,
            &f.scale,
        )
    } else {
        run_serial_matrix(
            &market,
            &weights_view,
            &carrier,
            &labels_view,
            &f.state,
            &f.annualization,
            &OrderExecutionModel {
                benchmark: ExecutionBenchmark::CanonicalDailyVwap,
                sizing: SizingPolicy::ContinuousSizing,
            },
            &TradingConstraints::strict_factor(),
            &RebalanceSchedule::Daily,
            FactorCostProfile::AlphaBaseline,
            &SerialExposureDecl::SignedFactor {
                caliber: FixedBooksizeAdditive { booksize: 1000.0 },
                participation_caliber:
                    ParticipationCaliber::ResearchAdjustedNotionalOverRawCnyAmount,
            },
            1_000_000.0,
            0.1,
            budget,
        )
    }
}

#[test]
fn t2_staged_share_exchange_real() {
    for (event, ratio) in [
        ("bailian-2011", 0.861),
        ("oriental-2015", 20.0 / 61.0),
        ("cnr-2015", 1.1),
    ] {
        let f = alfars_data::legacy::research::share_scale_testkit::staged_fixture(event);
        for reverse in [false, true] {
            let result = run(&f, reverse, true, BUDGET as u64).unwrap();
            result.validate_integrity().unwrap();
            assert_eq!(result.schema_version, "serial-factor-result.v3");
            let e = result.share_exchange.as_ref().unwrap();
            assert_eq!(e.resolutions.len(), 1, "{event} reverse={reverse}");
            let r = &e.resolutions[0];
            assert_eq!(r.raw_entitlement.signum(), if reverse { -1.0 } else { 1.0 });
            let n = result.instruments.len();
            let t = r.conversion_row;
            let release = r.release_row.unwrap();
            assert!(r.terms.available_from.is_none());
            let available = r.release_terms.as_ref().unwrap();
            assert_eq!(available.revision, 1);
            assert!(available.available_from.unwrap() <= result.dates[release].date());
            assert!(
                available.visible_from
                    <= share_exchange::close_cutoff(result.dates[release]).unwrap()
            );
            assert_eq!(
                f.state.cells[t * n + r.predecessor].market,
                Some(MarketTradableState::Delisted)
            );
            assert_eq!(result.executed_delta.quantities[t * n + r.predecessor], 0.0);
            assert_eq!(
                result.ending_position.quantities[t * n + r.predecessor],
                0.0
            );
            assert_eq!(
                r.predecessor_quantity,
                result.ending_position.quantities[(t - 1) * n + r.predecessor]
            );
            let mark = &e.conversion_marks[0];
            assert!(mark.row < t);
            let raw_old = f.raw_close.core.channel_values(0).unwrap()[mark.row * n + r.predecessor];
            let raw_quantity = r.predecessor_quantity * r.predecessor_scale;
            assert!((r.raw_entitlement - raw_quantity * ratio).abs() <= 2e-10);
            let carrying = raw_quantity * raw_old;
            let pending = e.pending_marks.first().unwrap();
            let expected_pending = match pending.kind {
                ShareExchangeMarkKind::PredecessorCarryingValue => carrying,
                ShareExchangeMarkKind::SuccessorClose => {
                    raw_quantity
                        * ratio
                        * f.raw_close.core.channel_values(0).unwrap()
                            [pending.source_row * n + r.successor]
                }
            };
            assert!(
                (pending.value - expected_pending).abs() <= 8.0 * 2.332853910047561e-10,
                "{event}: first pending={pending:?}, raw expected={expected_pending}, initial carry={carrying}"
            );
            let side = usize::from(carrying < 0.0);
            assert!(
                (e.pending_exposure_before_trading[t][side]
                    - carrying.abs() / result.caliber.booksize)
                    .abs()
                    <= 2e-12
            );
            let raw_new = f.raw_close.core.channel_values(0).unwrap()[release * n + r.successor];
            let adjusted = f.close.core.channel_values(0).unwrap()[release * n + r.successor];
            assert!(
                (r.successor_quantity.unwrap() * adjusted - raw_quantity * ratio * raw_new).abs()
                    <= 8.0 * 2.332853910047561e-10
            );
            if event == "cnr-2015" {
                assert_eq!(
                    result.dates[release].date(),
                    Date::from_civil(2015, 6, 8).unwrap()
                );
                assert_eq!(available.available_from, Date::from_civil(2015, 6, 4));
            }
            if event == "oriental-2015" {
                assert!(available.availability_is_scheduled);
            }
            let bytes = serde_json::to_vec(&result).unwrap();
            let reopened: SerialFactorResult = serde_json::from_slice(&bytes).unwrap();
            reopened.validate_integrity().unwrap();
            assert_eq!(reopened, result);
            eprintln!(
                "{event} reverse={reverse} recognition={:?} release={:?} raw_entitlement={:.12}",
                result.dates[t].date(),
                result.dates[release].date(),
                r.raw_entitlement
            );
        }
    }
}

#[test]
fn t2_staged_share_exchange_reopen_reject() {
    let f = alfars_data::legacy::research::share_scale_testkit::staged_fixture("bailian-2011");
    let result = run(&f, false, true, BUDGET as u64).unwrap();
    for mutation in 0..5 {
        let mut bad = result.clone();
        let e = bad.share_exchange.as_mut().unwrap();
        match mutation {
            0 => e.resolutions[0].release_terms = None,
            1 => e.resolutions[0].raw_entitlement += 1.0,
            2 => e.resolutions.clear(),
            3 => {
                let t = e.resolutions[0].conversion_row;
                e.pending_exposure_before_trading[t] = [0.0; 2];
            }
            _ => e.resolutions[0].terms.rights_from = None,
        }
        bad.payload_fingerprint = bad.computed_payload_fingerprint().unwrap();
        assert!(bad.validate_integrity().is_err(), "mutation {mutation}");
    }
    assert!(run(&f, false, true, 1).is_err());
    assert!(run(&f, false, false, BUDGET as u64).is_err());
}

#[test]
fn t2_share_exchange_owner_real() {
    for merchants in [false, true] {
        let f = fixture(merchants, false);
        for reverse in [false, true] {
            let result = run(&f, reverse, true, BUDGET as u64).unwrap();
            result.validate_integrity().unwrap();
            let evidence = result.share_exchange.as_ref().unwrap();
            assert_eq!(evidence.resolutions.len(), 1);
            let r = &evidence.resolutions[0];
            assert!(r.release_row.is_some());
            let release = r.release_row.unwrap();
            let q = r.successor_quantity.unwrap();
            let raw_price = f.raw_close.core.channel_values(0).unwrap()
                [release * result.instruments.len() + r.successor];
            let adjusted = f.close.core.channel_values(0).unwrap()
                [release * result.instruments.len() + r.successor];
            assert!(
                (q * adjusted - r.raw_entitlement * raw_price).abs() <= 8.0 * 2.332853910047561e-10
            );
            let reference = evidence.release_references[0].as_ref().unwrap();
            let prior = evidence.pending_marks.last().unwrap().value;
            assert!(
                (result.terminal_pnl[release] - (q * reference.price - prior)).abs()
                    <= 8.0 * 2.332853910047561e-10
            );
            let whole = summarize_additive_range(
                &result,
                DateRange {
                    start: result.dates[0].date(),
                    end: result.dates.last().unwrap().date(),
                },
            )
            .unwrap();
            assert_eq!(whole, result.performance);
            // A fold beginning on release consumes the existing global series;
            // it must include the claim bridge inherited from the earlier fold.
            let range = summarize_additive_range(
                &result,
                DateRange {
                    start: result.dates[release].date(),
                    end: result.dates.last().unwrap().date(),
                },
            )
            .unwrap();
            assert_eq!(
                range.cumulative_return,
                AdditiveMetric::Measured {
                    value: result.returns[release..].iter().sum(),
                    observation_count: result.dates.len() - release,
                }
            );
            let (signed, carrier, _) = weights(&f, reverse);
            let states = f
                .state
                .cells
                .iter()
                .map(|cell| match cell.market {
                    Some(MarketTradableState::Normal) => TradableState::Normal,
                    Some(MarketTradableState::Suspended) => TradableState::Suspended,
                    Some(MarketTradableState::LimitUp) => TradableState::LimitUp,
                    Some(MarketTradableState::LimitDown) => TradableState::LimitDown,
                    Some(MarketTradableState::Delisted) => TradableState::Delisted,
                    None => TradableState::OutsideParticipation,
                })
                .collect::<Vec<_>>();
            let scales = (0..signed.weights.len())
                .map(|cell| {
                    f.scale
                        .scale(
                            cell / result.instruments.len(),
                            cell % result.instruments.len(),
                        )
                        .unwrap_or(f64::NAN)
                })
                .collect::<Vec<_>>();
            let numeric = serial_matrix_signed_factor_share_exchange(
                &signed.weights,
                &carrier.row_states,
                f.close.core.channel_values(0).unwrap(),
                f.execution.core.channel_values(0).unwrap(),
                &states,
                result.dates.len(),
                result.instruments.len(),
                &FactorCostProfile::AlphaBaseline.resolve(),
                result.caliber,
                &ShareExchangeKernelInputs {
                    dates: &result.dates,
                    symbols: f.scale.symbols(),
                    source: &f.source,
                    share_scales: &scales,
                    allocation_budget_bytes: BUDGET as u64,
                },
            )
            .unwrap();
            assert_eq!(numeric.ordinary.returns, result.returns);
            assert_eq!(
                numeric.ordinary.executed_delta,
                result.executed_delta.quantities
            );
            assert_eq!(
                numeric.ordinary.ending_position,
                result.ending_position.quantities
            );
            assert_eq!(numeric.terminal_pnl, result.terminal_pnl);
            assert_eq!(
                numeric.position_adjustment,
                result.terminal_position_adjustment.quantities
            );
            assert_eq!(
                serde_json::to_vec(&result).unwrap(),
                serde_json::to_vec(&run(&f, reverse, true, BUDGET as u64).unwrap()).unwrap()
            );
            assert!(run(&f, reverse, false, BUDGET as u64).is_err());
        }
    }
}

#[test]
fn t2_share_exchange_owner_reopen() {
    let f = fixture(false, false);
    let result = run(&f, false, true, BUDGET as u64).unwrap();
    let bytes = serde_json::to_vec(&result).unwrap();
    let reopened: SerialFactorResult = serde_json::from_slice(&bytes).unwrap();
    reopened.validate_integrity().unwrap();
    assert_eq!(reopened, result);
    // This genuine no-event cohort pins the unchanged v1 serialization and recurrence.
    let f = fixture(false, true);
    let v1 = run(&f, false, false, BUDGET as u64).unwrap();
    let v2 = run(&f, false, true, BUDGET as u64).unwrap();
    v1.validate_integrity().unwrap();
    v2.validate_integrity().unwrap();
    assert_eq!(v1.returns, v2.returns);
    assert_eq!(v1.ending_position, v2.ending_position);
    let wire = serde_json::to_string(&v1).unwrap();
    assert!(!wire.contains("share_exchange"));
    let mut unhashed = v1.clone();
    unhashed.payload_fingerprint.clear();
    assert_eq!(
        v1.computed_payload_fingerprint().unwrap(),
        exec_hash(&unhashed).unwrap()
    );
    assert_eq!(v2.computed_payload_fingerprint().unwrap(), {
        let mut unhashed = v2.clone();
        unhashed.payload_fingerprint.clear();
        exec_hash(&unhashed).unwrap()
    });
}

#[test]
fn t2_share_exchange_owner_reject() {
    let f = fixture(false, false);
    assert!(matches!(
        run(&f, false, true, 1),
        Err(ExecError::ResourceLimit(_))
    ));
    let result = run(&f, false, true, BUDGET as u64).unwrap();
    for mutation in 0..7 {
        let mut bad = result.clone();
        let evidence = bad.share_exchange.as_mut().unwrap();
        match mutation {
            0 => evidence.resolutions[0].raw_entitlement += 1.0,
            1 => evidence.pending_marks[0].value += 1.0,
            2 => evidence.pending_observations[0].instrument = evidence.resolutions[0].successor,
            3 => evidence.pending_exposure_before_trading[0][0] = 0.5,
            4 => evidence.release_references[0].as_mut().unwrap().price += 1.0,
            5 => evidence.resolutions[0].terms.ratio_mantissa += 1,
            6 => bad.schema_version = "serial-factor-result.v1".into(),
            _ => unreachable!(),
        }
        bad.payload_fingerprint = bad.computed_payload_fingerprint().unwrap();
        assert!(bad.validate_integrity().is_err(), "corruption {mutation}");
    }
}

//! Hermetic offline synthetic whole-run share-exchange result & evidence contract tests.

use super::share_exchange::tests::{build_synthetic_snapshot, publication_boundary};
use super::*;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::{Date, DateRange, Timestamp};
use alfars_data::PanelCore;
use alfars_data::legacy::research::{
    CnListedSecurityScope, DailyCutoff, DailyShareScale, DailyTradableCell, DailyTradableState,
    ListingSnapshot, PublishedLimitCell, PublishedLimitObservation, PublishedLimitSide,
    PublishedLimitSnapshot, PublishedLimitSourceCaliber, ShareExchangeTerms, SourceRevision,
    SourceVersion, StableCalendarVersion, StablePanelInputVersion, StablePanelVersion,
    StablePriceBasis, StateBenchmark, TerminalEvidenceSource, TerminalEvidenceUnavailableReason,
    VersionedPanelInput,
};

const BUDGET: usize = 64 * 1024 * 1024;

struct SyntheticResultFixture {
    source: ShareExchangeSnapshot,
    scale: DailyShareScale,
    raw_close: VersionedPanelInput,
    close: VersionedPanelInput,
    execution: VersionedPanelInput,
    amount: VersionedPanelInput,
    state: DailyTradableState,
    annualization: CalendarAnnualization,
}

fn json_sha256<T: serde::Serialize>(value: &T) -> String {
    struct Tag;
    let mut sink = Sha256Sink::new();
    serde_json::to_writer(&mut sink, value).unwrap();
    Sha256Hex::<Tag>::from_bytes(sink.finish().1).into_inner()
}

fn core_sha256(core: &PanelCore) -> String {
    struct Tag;
    let mut sink = Sha256Sink::new();
    core.write_canonical_wire(&mut sink).unwrap();
    Sha256Hex::<Tag>::from_bytes(sink.finish().1).into_inner()
}

fn make_panel_version(
    field: &str,
    basis: StablePriceBasis,
    dates: &[TradingDate],
    instruments: &[InstrumentId],
    cutoff: u64,
    calendar: &StableCalendarVersion,
) -> StablePanelVersion {
    let inputs = instruments
        .iter()
        .map(|&inst| StablePanelInputVersion {
            instrument: inst,
            fields: vec![field.into()],
            source: SourceVersion {
                role: "stock_1d".into(),
                current: SourceRevision {
                    dataset_key: "stock_1d".into(),
                    sequence: 0,
                    predecessor_fingerprint: None,
                    source_schema_major: 1,
                    source_schema_minor: 0,
                    created_at_micros: 1,
                    content_fingerprint: "4".repeat(64),
                },
                predecessors: Vec::new(),
                lineage_fingerprint: "5".repeat(64),
            },
        })
        .collect();
    let mut v = StablePanelVersion {
        schema_version: "panel-version.v1".into(),
        market: "CN".into(),
        frequency_code: "1d".into(),
        fields: vec![field.into()],
        dates: dates.to_vec(),
        instruments: instruments.to_vec(),
        inputs,
        as_of_micros: cutoff,
        calendar: calendar.clone(),
        universe: None,
        participation_fingerprint: None,
        price_basis: basis,
        security_code_history: None,
        methodology_version: None,
        fingerprint: String::new(),
    };
    v.fingerprint = json_sha256(&v);
    v
}

#[allow(
    clippy::too_many_arguments,
    reason = "synthetic test fixture builder constructs full owner-validated DailyShareScale/DailyTradableState/VersionedPanelInput bundle"
)]
fn build_result_fixture(
    source: ShareExchangeSnapshot,
    civil: &[Date],
    symbols_in: &[&str],
    old_idx_in: Option<usize>,
    new_idx_in: Option<usize>,
    conversion: Option<usize>,
    availability: Option<usize>,
    old_factor: f64,
    new_factor: f64,
    predecessor_delisted_at_conversion: bool,
    successor_already_listed: bool,
) -> SyntheticResultFixture {
    // Canonical instrument ordering (strictly ascending InstrumentId).
    let mut pairs: Vec<(InstrumentId, String, usize)> = symbols_in
        .iter()
        .enumerate()
        .map(|(orig, sym)| {
            (
                alfars_data::storage::sources::stable_instrument_id(sym),
                (*sym).to_string(),
                orig,
            )
        })
        .collect();
    pairs.sort_by_key(|p| p.0);
    let instruments: Vec<InstrumentId> = pairs.iter().map(|p| p.0).collect();
    let symbols: Vec<String> = pairs.iter().map(|p| p.1.clone()).collect();
    let remap = |orig: usize| pairs.iter().position(|p| p.2 == orig).unwrap();
    let old = old_idx_in.map(remap);
    let new = new_idx_in.map(remap);

    let dates: Vec<TradingDate> = civil.iter().copied().map(TradingDate::from).collect();
    let d = dates.len();
    let n = instruments.len();
    let cells = d * n;
    let cutoff = Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0)
        .unwrap()
        .micros();
    let calendar = StableCalendarVersion {
        source_name: "synthetic-cn".into(),
        market: "CN".into(),
        calendar_kind: "trading".into(),
        version_code: "official".into(),
        published_at_micros: 1,
        rule_schema: "calendar.v1".into(),
        content_fingerprint: "6".repeat(64),
    };

    let mut raw_close_vals = vec![f64::NAN; cells];
    let mut raw_vwap_vals = vec![f64::NAN; cells];
    let mut adj_close_vals = vec![f64::NAN; cells];
    let mut adj_vwap_vals = vec![f64::NAN; cells];
    let mut amount_vals = vec![f64::NAN; cells];
    let mut raw_missing = vec![Some(MissingReason::Missing); cells];
    let mut factors: Vec<Option<f64>> = vec![None; cells];
    let mut state_cells = Vec::with_capacity(cells);
    let mut published_limits = Vec::with_capacity(cells);

    let anchors: Vec<f64> = (0..n).map(|_| 1.0).collect();
    let mut close_anchor_rows = vec![0usize; n];
    let mut exec_anchor_rows = vec![0usize; n];
    if let (Some(ni), Some(avail)) = (new, availability)
        && !successor_already_listed
    {
        close_anchor_rows[ni] = avail;
        exec_anchor_rows[ni] = avail;
    }

    for (t, &date) in dates.iter().enumerate() {
        for (i, &instrument) in instruments.iter().enumerate() {
            let cell = t * n + i;
            let is_old = old == Some(i);
            let is_new = new == Some(i);
            let conv = conversion.unwrap_or(usize::MAX);
            let avail = availability.unwrap_or(0);

            if is_old && t >= conv {
                let delisted = predecessor_delisted_at_conversion || t > conv;
                if delisted {
                    state_cells.push(DailyTradableCell {
                        market: Some(MarketTradableState::Delisted),
                        participation: ParticipationState::InUniverse,
                    });
                    published_limits.push(PublishedLimitCell {
                        date,
                        instrument,
                        observation: PublishedLimitObservation::NotRequiredDelisted {
                            delist_date: civil[conv],
                        },
                    });
                    if t == conv {
                        factors[cell] = Some(old_factor);
                    }
                } else {
                    // Suspended on conversion_after_close row
                    state_cells.push(DailyTradableCell {
                        market: Some(MarketTradableState::Suspended),
                        participation: ParticipationState::InUniverse,
                    });
                    published_limits.push(PublishedLimitCell {
                        date,
                        instrument,
                        observation: PublishedLimitObservation::NotRequiredSuspended,
                    });
                    factors[cell] = Some(old_factor);
                }
                continue;
            }
            if is_new && !successor_already_listed && t < avail {
                state_cells.push(DailyTradableCell {
                    market: None,
                    participation: ParticipationState::OutsideParticipation,
                });
                published_limits.push(PublishedLimitCell {
                    date,
                    instrument,
                    observation: PublishedLimitObservation::NotRequiredOutsideParticipation,
                });
                continue;
            }

            // Active normal trading bar. Pick distinct prices per instrument so average-rank
            // qcut forms non-empty long and short bins cleanly.
            let base_raw = if is_old {
                30.0 + 0.5 * t as f64
            } else if is_new {
                18.0 + 0.25 * t as f64
            } else {
                10.0 + 0.1 * t as f64 + 1.5 * i as f64
            };
            let f = if is_old {
                old_factor
            } else if is_new {
                new_factor
            } else {
                1.0
            };
            let scale = f / anchors[i];
            let vwap_raw = base_raw - 0.05;
            raw_close_vals[cell] = base_raw;
            raw_vwap_vals[cell] = vwap_raw;
            adj_close_vals[cell] = base_raw * scale;
            adj_vwap_vals[cell] = vwap_raw * scale;
            amount_vals[cell] = 50_000_000.0;
            raw_missing[cell] = None;
            factors[cell] = Some(f);
            state_cells.push(DailyTradableCell {
                market: Some(MarketTradableState::Normal),
                participation: ParticipationState::InUniverse,
            });
            published_limits.push(PublishedLimitCell {
                date,
                instrument,
                observation: PublishedLimitObservation::Published {
                    up: PublishedLimitSide::Bound {
                        raw_price: base_raw * 1.1,
                    },
                    down: PublishedLimitSide::Bound {
                        raw_price: base_raw * 0.9,
                    },
                },
            });
        }
    }
    // Ensure anchors match factors at close_anchor_rows / execution_anchor_rows.
    let anchors: Vec<f64> = (0..n)
        .map(|i| factors[close_anchor_rows[i] * n + i].unwrap())
        .collect();
    // Recompute adjusted close/vwap against the exact per-instrument anchor so scale = factor / anchor!
    for t in 0..d {
        for (i, &anchor) in anchors.iter().enumerate() {
            let cell = t * n + i;
            if let Some(f) = factors[cell] {
                let scale = f / anchor;
                if raw_close_vals[cell].is_finite() {
                    adj_close_vals[cell] = raw_close_vals[cell] * scale;
                    adj_vwap_vals[cell] = raw_vwap_vals[cell] * scale;
                }
            }
        }
    }

    let make_core = |vals: Vec<f64>| {
        PanelCore::try_new(
            1,
            dates.clone(),
            instruments.clone(),
            vals,
            raw_missing.clone(),
        )
        .unwrap()
    };
    let raw_close_core = make_core(raw_close_vals);
    let raw_vwap_core = make_core(raw_vwap_vals);
    let adj_close_core = make_core(adj_close_vals);
    let adj_vwap_core = make_core(adj_vwap_vals);
    let amount_core = make_core(amount_vals);

    let v_raw_close = make_panel_version(
        "close",
        StablePriceBasis::Raw,
        &dates,
        &instruments,
        cutoff,
        &calendar,
    );
    let v_raw_vwap = make_panel_version(
        "vwap",
        StablePriceBasis::Raw,
        &dates,
        &instruments,
        cutoff,
        &calendar,
    );
    let v_adj_close = make_panel_version(
        "close",
        StablePriceBasis::BackwardAdjusted {
            anchor: "first_valid".into(),
        },
        &dates,
        &instruments,
        cutoff,
        &calendar,
    );
    let v_adj_vwap = make_panel_version(
        "vwap",
        StablePriceBasis::BackwardAdjusted {
            anchor: "first_valid".into(),
        },
        &dates,
        &instruments,
        cutoff,
        &calendar,
    );
    let v_amount = make_panel_version(
        "amount",
        StablePriceBasis::Raw,
        &dates,
        &instruments,
        cutoff,
        &calendar,
    );

    let versions = [
        v_raw_close.clone(),
        v_raw_vwap,
        v_adj_close.clone(),
        v_adj_vwap.clone(),
    ];
    let payloads = [
        core_sha256(&raw_close_core),
        core_sha256(&raw_vwap_core),
        core_sha256(&adj_close_core),
        core_sha256(&adj_vwap_core),
    ];
    let partitions: Vec<(String, String)> = civil
        .iter()
        .map(|date| {
            let ymd = chrono::NaiveDate::try_from(*date)
                .unwrap()
                .format("%Y%m%d")
                .to_string();
            (
                format!("adj_factor/trade_date={ymd}/{ymd}.parquet"),
                "b".repeat(64),
            )
        })
        .collect();
    let observation = vec![("adj_factor".to_string(), "synthetic".to_string())];
    let schema = "daily-share-scale.v1".to_string();
    let source_name = "synthetic-cn".to_string();
    let dataset = "stock_1d".to_string();
    let scale_fp = json_sha256(&(
        &schema,
        &source_name,
        &dataset,
        &observation,
        &dates,
        &instruments,
        &symbols,
        &versions,
        &payloads,
        &partitions,
        &factors,
        &close_anchor_rows,
        &exec_anchor_rows,
        &anchors,
    ));
    let scale: DailyShareScale = serde_json::from_value(serde_json::json!({
        "schema": schema,
        "source_name": source_name,
        "dataset": dataset,
        "observation": observation,
        "dates": dates,
        "instruments": instruments,
        "symbols": symbols,
        "versions": versions,
        "payloads": payloads,
        "partitions": partitions,
        "factors": factors,
        "close_anchor_rows": close_anchor_rows,
        "execution_anchor_rows": exec_anchor_rows,
        "anchors": anchors,
        "fingerprint": scale_fp,
    }))
    .unwrap();
    scale.validate_integrity().unwrap();

    let source_cfg_fp = json_sha256(&(
        "tushare-source-config.v1",
        "synthetic-cn",
        "tushare",
        "stk_limit",
        1u32,
        0u32,
    ));
    let decision_cutoffs = dates
        .iter()
        .map(|&date| DailyCutoff {
            date,
            cutoff_micros: share_exchange::close_cutoff(date).unwrap().micros(),
            calendar_fingerprint: calendar.content_fingerprint.clone(),
        })
        .collect();
    let mut state = DailyTradableState {
        schema_version: "daily-tradable-state.v1".into(),
        state_rule_version: "cn-listed-stock-state.v4".into(),
        market: "CN".into(),
        security_scope: CnListedSecurityScope::SseSzseBseListedStock,
        frequency_code: "1d".into(),
        dates: dates.clone(),
        instruments: instruments.clone(),
        decision_cutoffs,
        cells: state_cells,
        limit_source: PublishedLimitSnapshot {
            source_name: "synthetic-cn".into(),
            product: "stk_limit".into(),
            source_schema_major: 1,
            source_schema_minor: 0,
            source_configuration_fingerprint: source_cfg_fp,
            run_cutoff_micros: cutoff,
            content_fingerprint: "9".repeat(64),
        },
        listing_source: Some(ListingSnapshot {
            source_name: "synthetic-cn".into(),
            observed_at: "20261001T000000000000000Z".into(),
            run_cutoff_micros: cutoff,
            content_fingerprint: "7".repeat(64),
        }),
        historical_listing_source: None,
        security_code_history: None,
        limit_source_caliber: PublishedLimitSourceCaliber::ReconstructedHistoryAtRunCutoff,
        published_limits,
        mandatory_exit_source: TerminalEvidenceSource::Unavailable {
            reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun,
        },
        terminal_recovery_source: TerminalEvidenceSource::Unavailable {
            reason: TerminalEvidenceUnavailableReason::NotRegisteredForRun,
        },
        delisting_evidence: Vec::new(),
        state_benchmark: StateBenchmark::Open,
        input_version: v_raw_close.clone(),
        participation_fingerprint: "8".repeat(64),
        payload_fingerprint: String::new(),
    };
    state.payload_fingerprint = state.computed_payload_fingerprint().unwrap();
    state.validate_axes().unwrap();

    let mut annualization = CalendarAnnualization {
        schema_version: "calendar-annualization.v1".into(),
        frequency_code: "1d".into(),
        periods_per_year: 252.0,
        calendar,
        payload_fingerprint: String::new(),
    };
    annualization.payload_fingerprint = annualization.computed_payload_fingerprint().unwrap();

    SyntheticResultFixture {
        source,
        scale,
        raw_close: VersionedPanelInput {
            core: raw_close_core,
            version: v_raw_close,
        },
        close: VersionedPanelInput {
            core: adj_close_core,
            version: v_adj_close,
        },
        execution: VersionedPanelInput {
            core: adj_vwap_core,
            version: v_adj_vwap,
        },
        amount: VersionedPanelInput {
            core: amount_core,
            version: v_amount,
        },
        state,
        annualization,
    }
}

fn synthetic_v1_result_fixture(merchants: bool, no_event: bool) -> SyntheticResultFixture {
    let civil: Vec<Date> = (1..=8)
        .map(|day| Date::from_civil(2015, 1, day).unwrap())
        .collect();
    let announced = Date::from_civil(2014, 12, 20).unwrap();
    let cutoff = Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap();

    if no_event {
        let source = build_synthetic_snapshot(false, "synthetic_cn_v1", cutoff, Vec::new());
        return build_result_fixture(
            source,
            &civil,
            &["000001.SZ", "000002.SZ", "600000.SH"],
            None,
            None,
            None,
            None,
            1.0,
            1.0,
            false,
            true,
        );
    }

    let (event_id, pred, succ, mantissa, scale_pow, old_fac, new_fac) = if merchants {
        (
            "merchants-a-2015",
            "000024.SZ",
            "001979.SZ",
            16008,
            4,
            2.5,
            1.25,
        )
    } else {
        ("hongyuan-2015", "000562.SZ", "000166.SZ", 2049, 3, 1.0, 1.0)
    };
    let term = ShareExchangeTerms {
        event_id: event_id.into(),
        revision: 0,
        supersedes_revision: None,
        predecessor: pred.into(),
        successor: succ.into(),
        ratio_mantissa: mantissa,
        ratio_scale: scale_pow,
        announced_on: announced,
        visible_from: publication_boundary(announced),
        conversion_after_close: Some(civil[3]),
        available_from: Some(civil[5]),
        source_url: format!("https://example.invalid/{event_id}.pdf"),
        source_sha256: "a".repeat(64),
        source_pages: "1".into(),
        rights_from: None,
        ratio_denominator: None,
        availability_is_scheduled: false,
        supporting_source_urls: Vec::new(),
    };
    let source = build_synthetic_snapshot(false, "synthetic_cn_v1", cutoff, vec![term]);
    build_result_fixture(
        source,
        &civil,
        &["000001.SZ", pred, succ, "000002.SZ"],
        Some(1),
        Some(2),
        Some(3),
        Some(5),
        old_fac,
        new_fac,
        false,
        false,
    )
}

fn synthetic_staged_fixture(event: &str) -> SyntheticResultFixture {
    let civil: Vec<Date> = (1..=8)
        .map(|day| Date::from_civil(2015, 6, day).unwrap())
        .collect();
    let rev0_announced = Date::from_civil(2015, 5, 20).unwrap();
    let rev1_announced = civil[3];
    let cutoff = Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap();

    let (pred, succ, mantissa, scale_pow, denom, avail_date, scheduled) = match event {
        "bailian-2011" => ("600631.SH", "600827.SH", 861, 3, None, civil[5], false),
        "oriental-2015" => ("600637.SH", "600637.SH", 20, 0, Some(61), civil[5], true),
        _ => ("601299.SH", "601766.SH", 11, 1, None, civil[4], false),
    };
    // Ensure predecessor != successor for oriental-2015 synthetic event.
    let succ = if pred == succ { "600832.SH" } else { succ };
    let rev0 = ShareExchangeTerms {
        event_id: event.into(),
        revision: 0,
        supersedes_revision: None,
        predecessor: pred.into(),
        successor: succ.into(),
        ratio_mantissa: mantissa,
        ratio_scale: scale_pow,
        announced_on: rev0_announced,
        visible_from: publication_boundary(rev0_announced),
        conversion_after_close: None,
        available_from: None,
        source_url: format!("https://example.invalid/{event}-rev0"),
        source_sha256: String::new(),
        source_pages: String::new(),
        rights_from: Some(civil[3]),
        ratio_denominator: denom,
        availability_is_scheduled: false,
        supporting_source_urls: Vec::new(),
    };
    let rev1 = ShareExchangeTerms {
        revision: 1,
        supersedes_revision: Some(0),
        announced_on: rev1_announced,
        visible_from: publication_boundary(rev1_announced),
        available_from: Some(avail_date),
        source_url: format!("https://example.invalid/{event}-rev1"),
        availability_is_scheduled: scheduled,
        ..rev0.clone()
    };
    let source = build_synthetic_snapshot(true, "synthetic_cn_v2", cutoff, vec![rev0, rev1]);
    let avail_row = if event == "cnr-2015" { 4 } else { 5 };
    build_result_fixture(
        source,
        &civil,
        &["000001.SZ", pred, succ],
        Some(1),
        Some(2),
        Some(3),
        Some(avail_row),
        1.0,
        1.0,
        true,
        true,
    )
}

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
    f: &SyntheticResultFixture,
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
            let low_w = -1.0 / mid as f64;
            let high_w = 1.0 / (valid.len() - mid) as f64;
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
    f: &SyntheticResultFixture,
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
fn t2_staged_share_exchange_synthetic() {
    for (event, ratio) in [
        ("bailian-2011", 0.861),
        ("oriental-2015", 20.0 / 61.0),
        ("cnr-2015", 1.1),
    ] {
        let f = synthetic_staged_fixture(event);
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
            assert!(
                available.available_from.unwrap() <= Date::try_from(result.dates[release]).unwrap()
            );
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
            if event == "oriental-2015" {
                assert!(available.availability_is_scheduled);
            }
            let bytes = serde_json::to_vec(&result).unwrap();
            let reopened: SerialFactorResult = serde_json::from_slice(&bytes).unwrap();
            reopened.validate_integrity().unwrap();
            assert_eq!(reopened, result);
        }
    }
}

#[test]
fn t2_staged_share_exchange_reopen_reject() {
    let f = synthetic_staged_fixture("bailian-2011");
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
fn t2_share_exchange_owner_synthetic() {
    for merchants in [false, true] {
        let f = synthetic_v1_result_fixture(merchants, false);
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
                DateRange::new(
                    Date::try_from(result.dates[0]).unwrap(),
                    Date::try_from(*result.dates.last().unwrap()).unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
            assert_eq!(whole, result.performance);
            let range = summarize_additive_range(
                &result,
                DateRange::new(
                    Date::try_from(result.dates[release]).unwrap(),
                    Date::try_from(*result.dates.last().unwrap()).unwrap(),
                )
                .unwrap(),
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
    let f = synthetic_v1_result_fixture(false, false);
    let result = run(&f, false, true, BUDGET as u64).unwrap();
    let bytes = serde_json::to_vec(&result).unwrap();
    let reopened: SerialFactorResult = serde_json::from_slice(&bytes).unwrap();
    reopened.validate_integrity().unwrap();
    assert_eq!(reopened, result);
    let f = synthetic_v1_result_fixture(false, true);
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
    let f = synthetic_v1_result_fixture(false, false);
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

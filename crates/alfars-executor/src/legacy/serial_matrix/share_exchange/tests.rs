//! Hermetic offline synthetic share-exchange fixtures & accounting contract tests.
mod controlled;
use std::io::Write;
use std::sync::OnceLock;

use super::*;
use alfars_core::codec::canonical_json::Sha256Sink;
use alfars_core::ids::Sha256Hex;
use alfars_core::time::{Date, Timestamp};
use alfars_data::legacy::research::ShareExchangeTerms;

const BUDGET: u64 = 64 * 1024 * 1024;
const BOOK: f64 = 1000.0;
const PNL_ATOL: f64 = 8.0 * 2.332853910047561e-10;

pub(super) struct Fixture {
    pub(super) source: ShareExchangeSnapshot,
    pub(super) dates: Vec<TradingDate>,
    pub(super) symbols: Vec<String>,
    pub(super) close: Vec<f64>,
    pub(super) vwap: Vec<f64>,
    pub(super) raw_close: Vec<f64>,
    pub(super) scales: Vec<f64>,
    pub(super) states: Vec<TradableState>,
    pub(super) weights: Vec<f64>,
    pub(super) rows: Vec<WeightRowState>,
    pub(super) old: usize,
    pub(super) new: usize,
    pub(super) conversion: usize,
    pub(super) availability: usize,
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.17}, expected={expected:.17}, delta={:.17}",
        actual - expected
    );
}

pub(crate) fn publication_boundary(date: Date) -> Timestamp {
    Timestamp::from_micros(u64::from(date.days()) * 86_400_000_000 + 16 * 3_600_000_000)
}

pub(crate) fn build_synthetic_snapshot(
    v2: bool,
    catalog: &str,
    run_cutoff: Timestamp,
    terms: Vec<ShareExchangeTerms>,
) -> ShareExchangeSnapshot {
    let schema = if v2 {
        "share-exchange-snapshot.v2"
    } else {
        "share-exchange-snapshot.v1"
    };
    let csv_digest = "c".repeat(64);
    let mut documents: Vec<(String, String)> = if v2 {
        Vec::new()
    } else {
        let mut docs: Vec<(String, String)> = terms
            .iter()
            .map(|t| (t.source_url.clone(), t.source_sha256.clone()))
            .collect();
        docs.sort_by(|a, b| a.0.cmp(&b.0));
        docs.dedup();
        docs
    };
    if !v2 && documents.is_empty() {
        documents.push((
            "https://example.invalid/share-exchange-v1.pdf".into(),
            "d".repeat(64),
        ));
    }
    let payload_bytes = serde_json::to_vec(&(
        schema,
        catalog,
        csv_digest.as_str(),
        run_cutoff,
        &documents,
        &terms,
    ))
    .unwrap();
    struct Tag;
    let mut sink = Sha256Sink::new();
    sink.write_all(schema.as_bytes()).unwrap();
    sink.write_all(&[0]).unwrap();
    sink.write_all(&(payload_bytes.len() as u64).to_be_bytes())
        .unwrap();
    sink.write_all(&payload_bytes).unwrap();
    let fingerprint = Sha256Hex::<Tag>::from_bytes(sink.finish().1).into_inner();
    let wire = serde_json::json!({
        "schema": schema,
        "catalog": catalog,
        "csv_digest": csv_digest,
        "run_cutoff": run_cutoff,
        "documents": documents,
        "terms": terms,
        "fingerprint": fingerprint,
    });
    let snapshot: ShareExchangeSnapshot = serde_json::from_value(wire).unwrap();
    snapshot.validate_integrity().unwrap();
    snapshot
}

fn synthetic_v1_fixture(
    event_id: &str,
    predecessor: &str,
    successor: &str,
    ratio_mantissa: u64,
    ratio_scale: u32,
    old_scale: f64,
    new_scale: f64,
) -> Fixture {
    // 8 synthetic consecutive trading dates; conversion at row 3, availability at row 5.
    let civil: Vec<Date> = (1..=8)
        .map(|day| Date::from_civil(2015, 1, day).unwrap())
        .collect();
    let dates: Vec<TradingDate> = civil.iter().copied().map(TradingDate::from).collect();
    let announced = Date::from_civil(2014, 12, 20).unwrap();
    let doc_url = format!("https://example.invalid/{event_id}.pdf");
    let doc_sha = "a".repeat(64);
    let term = ShareExchangeTerms {
        event_id: event_id.into(),
        revision: 0,
        supersedes_revision: None,
        predecessor: predecessor.into(),
        successor: successor.into(),
        ratio_mantissa,
        ratio_scale,
        announced_on: announced,
        visible_from: publication_boundary(announced),
        conversion_after_close: Some(civil[3]),
        available_from: Some(civil[5]),
        source_url: doc_url,
        source_sha256: doc_sha,
        source_pages: "1".into(),
        rights_from: None,
        ratio_denominator: None,
        availability_is_scheduled: false,
        supporting_source_urls: Vec::new(),
    };
    let source = build_synthetic_snapshot(
        false,
        "synthetic_cn_share_exchange_v1",
        Timestamp::from_civil_utc(2016, 1, 1, 0, 0, 0, 0).unwrap(),
        vec![term],
    );

    let symbols = vec![
        "000001.SZ".to_string(),
        predecessor.to_string(),
        successor.to_string(),
    ];
    let assets = symbols.len();
    let bank = 0usize;
    let old = 1usize;
    let new = 2usize;
    let conversion = 3usize;
    let availability = 5usize;
    let n = dates.len();

    let mut raw_close = vec![f64::NAN; n * assets];
    let mut close = vec![f64::NAN; n * assets];
    let mut vwap = vec![f64::NAN; n * assets];
    let mut scales = vec![f64::NAN; n * assets];
    let mut states = vec![TradableState::Normal; n * assets];

    for t in 0..n {
        // Bank (always normal)
        let bk = t * assets + bank;
        let bk_raw = 10.0 + 0.1 * t as f64;
        raw_close[bk] = bk_raw;
        scales[bk] = 1.0;
        close[bk] = bk_raw;
        vwap[bk] = bk_raw + 0.02;
        states[bk] = TradableState::Normal;

        // Predecessor: trades on rows 0..=2, suspended on row 3 (conversion_after_close), delisted on 4..
        let ok = t * assets + old;
        if t < conversion {
            let p_raw = 20.0 + 0.25 * t as f64;
            raw_close[ok] = p_raw;
            scales[ok] = old_scale;
            close[ok] = p_raw * old_scale;
            vwap[ok] = (p_raw - 0.05) * old_scale;
            states[ok] = TradableState::Normal;
        } else if t == conversion {
            scales[ok] = old_scale;
            states[ok] = TradableState::Suspended;
        } else {
            states[ok] = TradableState::Delisted;
        }

        // Successor: OutsideParticipation until availability row, then normal trading
        let nk = t * assets + new;
        if t < availability {
            states[nk] = TradableState::OutsideParticipation;
        } else {
            let s_raw = 12.0 + 0.3 * (t - availability) as f64;
            raw_close[nk] = s_raw;
            scales[nk] = new_scale;
            close[nk] = s_raw * new_scale;
            vwap[nk] = (s_raw - 0.04) * new_scale;
            states[nk] = TradableState::Normal;
        }
    }

    let mut weights = vec![0.0; n * assets];
    for t in 1..n {
        weights[t * assets + old] = 1.0;
        weights[t * assets + bank] = -1.0;
    }
    let mut rows = vec![WeightRowState::Active; n];
    rows[0] = WeightRowState::NoExecution(super::super::NoExecutionReason::UpstreamLag);

    Fixture {
        source,
        dates,
        symbols,
        close,
        vwap,
        raw_close,
        scales,
        states,
        weights,
        rows,
        old,
        new,
        conversion,
        availability,
    }
}

pub(super) fn cnr_v2_fixture() -> Fixture {
    // Synthetic v2 staged rights_from event: predecessor delisted on row 3 (rights_from),
    // successor already listed and trading from row 0, availability revision announced on row 4
    // and effective on row 5.
    let civil: Vec<Date> = (1..=8)
        .map(|day| Date::from_civil(2015, 5, day).unwrap())
        .collect();
    let dates: Vec<TradingDate> = civil.iter().copied().map(TradingDate::from).collect();
    let rev0_announced = Date::from_civil(2015, 4, 20).unwrap();
    let rev1_announced = civil[3];
    let rev0 = ShareExchangeTerms {
        event_id: "cnr-2015".into(),
        revision: 0,
        supersedes_revision: None,
        predecessor: "601299.SH".into(),
        successor: "601766.SH".into(),
        ratio_mantissa: 11,
        ratio_scale: 1,
        announced_on: rev0_announced,
        visible_from: publication_boundary(rev0_announced),
        conversion_after_close: None,
        available_from: None,
        source_url: "https://example.invalid/cnr-rev0".into(),
        source_sha256: String::new(),
        source_pages: String::new(),
        rights_from: Some(civil[3]),
        ratio_denominator: None,
        availability_is_scheduled: false,
        supporting_source_urls: Vec::new(),
    };
    let rev1 = ShareExchangeTerms {
        revision: 1,
        supersedes_revision: Some(0),
        announced_on: rev1_announced,
        visible_from: publication_boundary(rev1_announced),
        available_from: Some(civil[5]),
        source_url: "https://example.invalid/cnr-rev1".into(),
        ..rev0.clone()
    };
    let source = build_synthetic_snapshot(
        true,
        "synthetic_cn_share_exchange_v2",
        Timestamp::from_civil_utc(2016, 1, 1, 0, 0, 0, 0).unwrap(),
        vec![rev0, rev1],
    );

    let symbols = vec![
        "000001.SZ".to_string(),
        "601299.SH".to_string(),
        "601766.SH".to_string(),
    ];
    let assets = symbols.len();
    let bank = 0usize;
    let old = 1usize;
    let new = 2usize;
    let conversion = 3usize;
    let availability = 5usize;
    let n = dates.len();

    let mut raw_close = vec![f64::NAN; n * assets];
    let mut close = vec![f64::NAN; n * assets];
    let mut vwap = vec![f64::NAN; n * assets];
    let mut scales = vec![f64::NAN; n * assets];
    let mut states = vec![TradableState::Normal; n * assets];

    for t in 0..n {
        let bk = t * assets + bank;
        let bk_raw = 14.0 + 0.1 * t as f64;
        raw_close[bk] = bk_raw;
        scales[bk] = 1.0;
        close[bk] = bk_raw;
        vwap[bk] = bk_raw + 0.02;

        let ok = t * assets + old;
        if t < conversion {
            let p_raw = 25.0 + 0.2 * t as f64;
            raw_close[ok] = p_raw;
            scales[ok] = 1.0;
            close[ok] = p_raw;
            vwap[ok] = p_raw - 0.05;
        } else {
            states[ok] = TradableState::Delisted;
        }

        let nk = t * assets + new;
        let s_raw = 22.0 + 0.25 * t as f64;
        raw_close[nk] = s_raw;
        scales[nk] = 1.0;
        close[nk] = s_raw;
        vwap[nk] = s_raw - 0.03;
    }

    let mut weights = vec![0.0; n * assets];
    for t in 1..n {
        weights[t * assets + old] = 1.0;
        weights[t * assets + bank] = -1.0;
    }
    let mut rows = vec![WeightRowState::Active; n];
    rows[0] = WeightRowState::NoExecution(super::super::NoExecutionReason::UpstreamLag);

    Fixture {
        source,
        dates,
        symbols,
        close,
        vwap,
        raw_close,
        scales,
        states,
        weights,
        rows,
        old,
        new,
        conversion,
        availability,
    }
}

fn hongyuan() -> &'static Fixture {
    static DATA: OnceLock<Fixture> = OnceLock::new();
    DATA.get_or_init(|| {
        synthetic_v1_fixture("hongyuan-2015", "000562.SZ", "000166.SZ", 2049, 3, 1.0, 1.0)
    })
}

pub fn hongyuan_carry_fixture() -> (Vec<TradingDate>, Vec<String>, ShareExchangeKernelOutput) {
    let f = hongyuan();
    let cost = super::super::FactorCostProfile::AlphaBaseline.resolve();
    (
        f.dates.clone(),
        f.symbols.clone(),
        f.run(1.0, &cost, f.dates.len()).unwrap(),
    )
}

fn merchants() -> &'static Fixture {
    static DATA: OnceLock<Fixture> = OnceLock::new();
    DATA.get_or_init(|| {
        synthetic_v1_fixture(
            "merchants-a-2015",
            "000024.SZ",
            "001979.SZ",
            16008,
            4,
            2.5,
            1.25,
        )
    })
}

impl Fixture {
    fn input(&self, n: usize) -> ShareExchangeKernelInputs<'_> {
        ShareExchangeKernelInputs {
            dates: &self.dates[..n],
            symbols: &self.symbols,
            source: &self.source,
            share_scales: &self.scales[..n * self.symbols.len()],
            allocation_budget_bytes: BUDGET,
        }
    }
    fn run(
        &self,
        sign: f64,
        cost: &MatrixCostDecl,
        n: usize,
    ) -> Result<ShareExchangeKernelOutput, ExecError> {
        let cells = n * self.symbols.len();
        serial_matrix_signed_factor_share_exchange(
            &self.weights[..cells]
                .iter()
                .map(|w| w * sign)
                .collect::<Vec<_>>(),
            &self.rows[..n],
            &self.close[..cells],
            &self.vwap[..cells],
            &self.states[..cells],
            n,
            self.symbols.len(),
            cost,
            FixedBooksizeAdditive { booksize: BOOK },
            &self.input(n),
        )
    }
}

fn verify_exchange_accounting(f: &Fixture, sign: f64) {
    let costs = super::super::FactorCostProfile::AlphaBaseline.resolve();
    let output = f.run(sign, &costs, f.dates.len()).unwrap();
    let base = &output.ordinary;
    let assets = f.symbols.len();
    assert_eq!(output.resolutions.len(), 1);
    let r = &output.resolutions[0];
    assert_eq!(
        (r.predecessor, r.successor, r.conversion_row),
        (f.old, f.new, f.conversion)
    );
    assert_eq!(r.release_row, Some(f.availability));
    let old_q = base.ending_position[(f.conversion - 1) * assets + f.old];
    assert_eq!(old_q.signum(), sign);
    let raw_q = old_q
        * f.scales[f.conversion * assets + f.old]
        * (r.terms.ratio_mantissa as f64 / 10f64.powi(r.terms.ratio_scale as i32));
    near(r.raw_entitlement, raw_q, 2e-10);
    let incoming = raw_q / f.scales[f.availability * assets + f.new];
    near(r.successor_quantity.unwrap(), incoming, 2e-10);
    assert_eq!(
        output.position_adjustment[f.conversion * assets + f.old],
        -old_q
    );
    near(
        output.position_adjustment[f.availability * assets + f.new],
        incoming,
        2e-10,
    );
    assert_eq!(base.executed_delta[f.conversion * assets + f.old], 0.0);
    assert_eq!(base.ending_position[f.conversion * assets + f.old], 0.0);
    assert_eq!(output.terminal_pnl[f.conversion], 0.0);
    let mark_row = (0..=f.conversion)
        .rfind(|&t| current_real(f.states[t * assets + f.old]))
        .unwrap();
    let carrying = old_q * f.close[mark_row * assets + f.old];
    assert_eq!(output.pending_marks.len(), f.availability - f.conversion);
    let pending = &output.pending_marks[0];
    assert_eq!(
        (pending.event, pending.row, pending.source_row),
        (0, f.conversion, mark_row)
    );
    assert_eq!(
        pending.kind,
        ShareExchangeMarkKind::PredecessorCarryingValue
    );
    near(pending.value, carrying, PNL_ATOL);
    near(
        output.terminal_pnl[f.availability],
        raw_q * f.raw_close[f.availability * assets + f.new] - carrying,
        PNL_ATOL,
    );
    let mut prior_value = 0.0;
    let mut marks = vec![None; assets];
    for t in 0..f.dates.len() {
        let (mut fees, mut slip, mut trade_value, mut turnover, mut value) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        for (i, mark) in marks.iter_mut().enumerate() {
            let k = t * assets + i;
            if current_real(f.states[k]) {
                *mark = Some(f.close[k]);
            }
            let delta = base.executed_delta[k];
            if delta != 0.0 {
                let amount = delta * f.vwap[k];
                trade_value += amount;
                turnover += amount.abs() / BOOK;
                fees += amount.abs()
                    * if delta > 0.0 {
                        costs.buy_fee
                    } else {
                        costs.sell_fee
                    };
                slip += amount.abs()
                    * if delta > 0.0 {
                        costs.buy_slippage
                    } else {
                        costs.sell_slippage
                    };
            }
            let previous = if t == 0 {
                0.0
            } else {
                base.ending_position[k - assets]
            };
            near(
                base.ending_position[k],
                previous + delta + output.position_adjustment[k],
                2e-10,
            );
            if base.ending_position[k] != 0.0 {
                value += base.ending_position[k] * mark.unwrap();
            }
        }
        if (f.conversion..f.availability).contains(&t) {
            value += carrying;
        }
        near(
            base.gross_pnl[t],
            value - prior_value - trade_value,
            PNL_ATOL,
        );
        near(base.commission[t], fees, PNL_ATOL);
        near(base.slippage[t], slip, PNL_ATOL);
        near(
            base.net_pnl[t],
            value - prior_value - trade_value - fees - slip,
            PNL_ATOL,
        );
        near(base.executed_turnover[t], turnover, 2e-12);
        prior_value = value;
    }
}

#[test]
fn t2_share_exchange_synthetic_hongyuan() {
    verify_exchange_accounting(hongyuan(), 1.0);
    verify_exchange_accounting(hongyuan(), -1.0);
}

#[test]
fn t2_share_exchange_synthetic_merchants() {
    let f = merchants();
    assert!(f.scales[f.conversion * f.symbols.len() + f.old] > 1.0);
    verify_exchange_accounting(f, 1.0);
    verify_exchange_accounting(f, -1.0);
}

#[test]
fn t2_share_exchange_replay_and_v1() {
    let f = hongyuan();
    let costs = super::super::FactorCostProfile::AlphaBaseline.resolve();
    let whole = f.run(1.0, &costs, f.dates.len()).unwrap();
    assert_eq!(whole, f.run(1.0, &costs, f.dates.len()).unwrap());
    let partial = f.run(1.0, &costs, f.conversion + 1).unwrap();
    assert_eq!(partial.resolutions[0].release_row, None);
    assert_eq!(
        partial.ordinary.net_pnl,
        whole.ordinary.net_pnl[..=f.conversion]
    );
    assert_eq!(partial.pending_marks, whole.pending_marks[..1]);
    let n = f.conversion;
    let cells = n * f.symbols.len();
    let legacy = super::super::serial_matrix_signed_factor(
        &f.weights[..cells],
        &f.rows[..n],
        &f.close[..cells],
        &f.vwap[..cells],
        &f.states[..cells],
        n,
        f.symbols.len(),
        &costs,
        FixedBooksizeAdditive { booksize: BOOK },
    )
    .unwrap();
    assert_eq!(legacy, f.run(1.0, &costs, n).unwrap().ordinary);
    assert!(
        super::super::serial_matrix_signed_factor(
            &f.weights,
            &f.rows,
            &f.close,
            &f.vwap,
            &f.states,
            f.dates.len(),
            f.symbols.len(),
            &costs,
            FixedBooksizeAdditive { booksize: BOOK }
        )
        .is_err()
    );
    // Starting a separate call after conversion is an empty-start experiment,
    // not a continuation of the preceding fold's pending claim.
    let start = f.availability;
    let assets = f.symbols.len();
    let n = f.dates.len() - start;
    let offset = start * assets;
    let mut weights = f.weights[offset..].to_vec();
    weights[..assets].fill(0.0);
    let mut rows = f.rows[start..].to_vec();
    rows[0] = f.rows[0];
    let input = ShareExchangeKernelInputs {
        dates: &f.dates[start..],
        symbols: &f.symbols,
        source: &f.source,
        share_scales: &f.scales[offset..],
        allocation_budget_bytes: BUDGET,
    };
    let separate = serial_matrix_signed_factor_share_exchange(
        &weights,
        &rows,
        &f.close[offset..],
        &f.vwap[offset..],
        &f.states[offset..],
        n,
        assets,
        &costs,
        FixedBooksizeAdditive { booksize: BOOK },
        &input,
    )
    .unwrap();
    assert!(separate.resolutions.is_empty() && separate.pending_marks.is_empty());
    assert_eq!(separate.ordinary.net_pnl[0], 0.0);
    assert_eq!(separate.ordinary.ending_position[f.new], 0.0);
}

#[test]
fn t2_share_exchange_rejections() {
    let f = hongyuan();
    let costs = super::super::FactorCostProfile::AlphaBaseline.resolve();
    let call = |input: &ShareExchangeKernelInputs<'_>| {
        serial_matrix_signed_factor_share_exchange(
            &f.weights,
            &f.rows,
            &f.close,
            &f.vwap,
            &f.states,
            f.dates.len(),
            f.symbols.len(),
            &costs,
            FixedBooksizeAdditive { booksize: BOOK },
            input,
        )
    };
    let mut input = f.input(f.dates.len());
    let required = allocation_required(&input, f.dates.len(), f.symbols.len()).unwrap();
    input.allocation_budget_bytes = required as u64 - 1;
    assert!(matches!(call(&input), Err(ExecError::ResourceLimit(_))));
    input.allocation_budget_bytes = required as u64;
    assert!(call(&input).is_ok());
    for invalid_scale in [
        f64::NAN,
        0.0,
        -1.0,
        f.scales[f.conversion * f.symbols.len() + f.old] * 1.01,
    ] {
        let mut scales = f.scales.clone();
        scales[f.conversion * f.symbols.len() + f.old] = invalid_scale;
        let mut changed = f.input(f.dates.len());
        changed.share_scales = &scales;
        let error = format!("{:?}", call(&changed).unwrap_err());
        assert!(
            error.contains("scale") || error.contains("predecessor adjustment changed"),
            "{error}"
        );
    }
    let mut symbols = f.symbols.clone();
    symbols[f.new] = "000002.SZ".into();
    let mut changed = f.input(f.dates.len());
    changed.symbols = &symbols;
    assert!(format!("{:?}", call(&changed).unwrap_err()).contains("outside supplied axis"));
    let mut duplicates = f.symbols.clone();
    duplicates[f.new] = duplicates[f.old].clone();
    let mut changed = f.input(f.dates.len());
    changed.symbols = &duplicates;
    assert!(format!("{:?}", call(&changed).unwrap_err()).contains("duplicate symbol"));
    // Omit the conversion session from every projection: the event must reject,
    // never slide to the next available market row.
    let dates = f
        .dates
        .iter()
        .enumerate()
        .filter_map(|(t, date)| (t != f.conversion).then_some(*date))
        .collect::<Vec<_>>();
    let assets = f.symbols.len();
    let without_conversion = |values: &[f64]| {
        values
            .chunks_exact(assets)
            .enumerate()
            .filter(|(t, _)| *t != f.conversion)
            .flat_map(|(_, row)| row.iter().copied())
            .collect::<Vec<_>>()
    };
    let scales = without_conversion(&f.scales);
    let rows = f
        .rows
        .iter()
        .enumerate()
        .filter_map(|(t, state)| (t != f.conversion).then_some(*state))
        .collect::<Vec<_>>();
    let states = f
        .states
        .chunks_exact(assets)
        .enumerate()
        .filter(|(t, _)| *t != f.conversion)
        .flat_map(|(_, row)| row.iter().copied())
        .collect::<Vec<_>>();
    let input = ShareExchangeKernelInputs {
        dates: &dates,
        symbols: &f.symbols,
        source: &f.source,
        share_scales: &scales,
        allocation_budget_bytes: BUDGET,
    };
    let error = serial_matrix_signed_factor_share_exchange(
        &without_conversion(&f.weights),
        &rows,
        &without_conversion(&f.close),
        &without_conversion(&f.vwap),
        &states,
        dates.len(),
        assets,
        &costs,
        FixedBooksizeAdditive { booksize: BOOK },
        &input,
    )
    .unwrap_err();
    assert!(format!("{error:?}").contains("conversion session absent"));
}

//! Genuine Data projections; strategy weights are declared experiment inputs.
#[path = "controlled_exchange_tests.rs"]
mod controlled;
use std::{path::Path, sync::OnceLock};

use arrow::array::{Array, Float64Array, StringArray};

use super::*;
use alfars_core::time::{Frequency, ProdCtx, ResearchCtx, ResearchCutoff, VisibilityCtx};
use alfars_data::legacy::research::{
    MarketTradableState, ParticipationState, StablePanelVersion, StateBenchmark,
    VersionedPanelInput,
};
use alfars_data::{
    AdjustmentAnchor, FieldName, Master, PanelInput, PanelPriceBasis, PanelSpec, SyncMode, Usage,
};

const BUDGET: u64 = 64 * 1024 * 1024;
// State construction reserves the primary decoder and listing map together.
const STATE_BUDGET: u64 = 128 * 1024 * 1024;
const BOOK: f64 = 1000.0;
const PNL_ATOL: f64 = 8.0 * 2.332853910047561e-10;

struct Fixture {
    source: ShareExchangeSnapshot,
    dates: Vec<TradingDate>,
    symbols: Vec<String>,
    close: Vec<f64>,
    vwap: Vec<f64>,
    raw_close: Vec<f64>,
    scales: Vec<f64>,
    states: Vec<TradableState>,
    weights: Vec<f64>,
    rows: Vec<WeightRowState>,
    old: usize,
    new: usize,
    conversion: usize,
    availability: usize,
}

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.17}, expected={expected:.17}, delta={:.17}",
        actual - expected
    );
}

fn source() -> ShareExchangeSnapshot {
    let config = alfars_data::load_config(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rules/share-exchange/catalog.toml"),
    )
    .unwrap();
    let env = alfars_data::assemble(&config).unwrap();
    env.share_exchange_snapshot(
        "cn_public_share_exchange_v1",
        &VisibilityCtx::Research(ResearchCtx::new(
            ResearchCutoff::Instant(Timestamp::from_civil_utc(2016, 1, 1, 0, 0, 0, 0).unwrap()),
            1,
        )),
        BUDGET as usize,
    )
    .unwrap()
}

fn fixture(event: &str, start: Date, end: Date) -> Fixture {
    fixture_with_source(source(), event, start, end)
}
fn fixture_with_source(
    source: ShareExchangeSnapshot,
    event: &str,
    start: Date,
    end: Date,
) -> Fixture {
    let term = source
        .terms()
        .iter()
        .rev()
        .find(|term| term.event_id == event)
        .unwrap();
    let mut data = alfars_data::testkit::tushare_daily_symbols_window(
        event,
        start,
        end,
        None,
        &[&term.predecessor, &term.successor, "000001.SZ"],
    );
    let master = Master::new(&data.env.archive, &data.env.registry);
    let pool = data.env.pool(&master);
    data.env
        .feed
        .sync(
            &pool,
            &data.source,
            &data.table.1,
            SyncMode::FullBaseline,
            Some(data.window),
        )
        .unwrap();
    let panel = |names: &[&str], basis: PanelPriceBasis| {
        let output = names
            .iter()
            .map(|name| FieldName::new(*name))
            .collect::<Vec<_>>();
        let mut input = output.clone();
        if basis != PanelPriceBasis::Raw {
            input.push(FieldName::new("adj_factor"));
        }
        let inputs = data
            .symbols
            .iter()
            .map(|symbol| {
                PanelInput::new(
                    data.table.1,
                    alfars_data::storage::sources::stable_instrument_id(symbol),
                    input.clone(),
                )
            })
            .collect();
        let spec = PanelSpec::try_new(
            &data.env.registry,
            &data.env.symbol_ids,
            "CN".into(),
            inputs,
            output,
            data.window,
            data.as_of,
            Frequency::D1,
            None,
            Usage::Research,
            basis,
        )
        .unwrap();
        pool.panel(&VisibilityCtx::Prod(ProdCtx), data.calendar.as_ref(), &spec)
            .unwrap()
    };
    let raw = panel(&["close", "vwap", "adj_factor"], PanelPriceBasis::Raw);
    let adjusted = panel(
        &["close", "vwap"],
        PanelPriceBasis::BackwardAdjusted {
            anchor: AdjustmentAnchor::FirstValid,
        },
    );
    let raw_open = panel(&["open"], PanelPriceBasis::Raw);
    let dates = raw.dates().to_vec();
    let symbols = raw
        .instruments()
        .iter()
        .map(|id| data.env.symbol_ids[&id.as_u64()].clone())
        .collect::<Vec<_>>();
    assert_eq!(raw.dates(), adjusted.dates());
    assert_eq!(raw.instruments(), adjusted.instruments());
    let version = StablePanelVersion::from_runtime(
        raw_open.version(),
        raw_open.dates(),
        raw_open.instruments(),
        &data.env.registry,
        "1d",
        Some("exchange-fixture-explicit-symbols".into()),
        Some("raw-state-benchmark.v1".into()),
    )
    .unwrap();
    let participation = raw_open
        .field_values(&FieldName::new("open"))
        .unwrap()
        .iter()
        .map(|price| {
            if price.is_finite() {
                ParticipationState::InUniverse
            } else {
                ParticipationState::OutsideParticipation
            }
        })
        .collect::<Vec<_>>();
    let state_input = VersionedPanelInput {
        core: raw_open.core().clone(),
        version,
    };
    assert!(matches!(
        data.env
            .daily_tradable_state(&state_input, &participation, StateBenchmark::Open, BUDGET),
        Err(alfars_data::DataError::ResourceLimit { .. })
    ));
    let state = data
        .env
        .daily_tradable_state(
            &state_input,
            &participation,
            StateBenchmark::Open,
            STATE_BUDGET,
        )
        .unwrap();
    let states = state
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
    let close = adjusted
        .field_values(&FieldName::new("close"))
        .unwrap()
        .to_vec();
    let vwap = adjusted
        .field_values(&FieldName::new("vwap"))
        .unwrap()
        .to_vec();
    let raw_close = raw.field_values(&FieldName::new("close")).unwrap().to_vec();
    let factors = raw.field_values(&FieldName::new("adj_factor")).unwrap();
    let assets = symbols.len();
    let anchors = (0..assets)
        .map(|i| {
            (0..dates.len())
                .find_map(|t| {
                    let cell = t * assets + i;
                    (raw_close[cell].is_finite()
                        && factors[cell].is_finite()
                        && factors[cell] > 0.0)
                        .then_some(factors[cell])
                })
                .unwrap()
        })
        .collect::<Vec<_>>();
    // The daily source joins only bar rows. Read genuine adj_factor rows through
    // Data for suspended dates; never carry an earlier observation forward.
    let root = alfars_data::testkit::require_tushare_root(event);
    let mut scales = vec![f64::NAN; close.len()];
    for (t, date) in dates.iter().enumerate() {
        let ymd = date.date().as_naive().format("%Y%m%d").to_string();
        let batch = alfars_data::storage::sources::tushare::hive::read_parquet(
            &alfars_data::storage::sources::tushare::hive::partition_file(
                &root.join("hive"),
                "adj_factor",
                "trade_date",
                &ymd,
            ),
        )
        .unwrap();
        let codes = batch
            .column_by_name("ts_code")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let values = batch
            .column_by_name("adj_factor")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for (i, symbol) in symbols.iter().enumerate() {
            let rows = (0..batch.num_rows())
                .filter(|&r| !codes.is_null(r) && codes.value(r) == symbol)
                .collect::<Vec<_>>();
            assert!(rows.len() <= 1);
            if let Some(&r) = rows.first() {
                if !values.is_null(r) {
                    scales[t * assets + i] = values.value(r) / anchors[i];
                }
            }
            let cell = t * assets + i;
            if raw_close[cell].is_finite() {
                near(close[cell], raw_close[cell] * scales[cell], 2e-12);
            }
        }
    }
    let old = symbols.iter().position(|s| *s == term.predecessor).unwrap();
    let new = symbols.iter().position(|s| *s == term.successor).unwrap();
    let bank = symbols.iter().position(|s| s == "000001.SZ").unwrap();
    let conversion = dates
        .iter()
        .position(|d| d.date() == term.recognition_date())
        .unwrap();
    let availability = dates
        .iter()
        .position(|d| Some(d.date()) == term.available_from)
        .unwrap();
    let mut weights = vec![0.0; close.len()];
    for t in 1..dates.len() {
        weights[t * assets + old] = 1.0;
        weights[t * assets + bank] = -1.0;
    }
    let mut rows = vec![WeightRowState::Active; dates.len()];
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
        fixture(
            "hongyuan-2015",
            Date::from_civil(2014, 12, 8).unwrap(),
            Date::from_civil(2015, 1, 27).unwrap(),
        )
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
        fixture(
            "merchants-a-2015",
            Date::from_civil(2015, 4, 1).unwrap(),
            Date::from_civil(2015, 12, 31).unwrap(),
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

fn verify_real(f: &Fixture, sign: f64) {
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
    assert_eq!(output.pending_marks.len(), 1);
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
    // Published ratio and genuine raw successor close anchor the conversion
    // jump independently of the research-coordinate release computation.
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
        if t == f.conversion {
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
    eprintln!(
        "{} direction={sign} sessions={} pending={} released={} terminal_pnl={:.12}",
        r.terms.event_id,
        f.dates.len(),
        output.pending_marks.len(),
        r.release_row.unwrap(),
        output.terminal_pnl[f.availability]
    );
}

#[test]
fn t2_share_exchange_real_hongyuan() {
    verify_real(hongyuan(), 1.0);
    verify_real(hongyuan(), -1.0);
}

#[test]
fn t2_share_exchange_real_merchants() {
    let f = merchants();
    assert!(f.scales[f.conversion * f.symbols.len() + f.old] > 1.0);
    verify_real(f, 1.0);
    verify_real(f, -1.0);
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
    assert_eq!(partial.pending_marks, whole.pending_marks);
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
    // Omit a genuine conversion session from every projection: the event must
    // reject, never slide to the next available market row.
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

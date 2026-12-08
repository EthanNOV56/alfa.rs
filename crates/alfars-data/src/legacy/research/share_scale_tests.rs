//! Genuine Data fixture shared by the binding and strict Executor tests.
use super::*;
use crate::legacy::research::*;
use crate::storage::sources;
use crate::*;
use alfars_core::time::{Date, Frequency, ProdCtx, ResearchCtx, ResearchCutoff, VisibilityCtx};

pub const BUDGET: usize = 64 * 1024 * 1024;
// State construction reserves the primary decoder and listing map together.
const STATE_BUDGET: u64 = 128 * 1024 * 1024;
pub struct Fixture {
    pub source: ShareExchangeSnapshot,
    pub scale: DailyShareScale,
    pub raw_close: VersionedPanelInput,
    pub raw_execution: VersionedPanelInput,
    pub close: VersionedPanelInput,
    pub execution: VersionedPanelInput,
    pub amount: VersionedPanelInput,
    pub state: DailyTradableState,
    pub annualization: CalendarAnnualization,
}

pub fn fixture(merchants: bool, before_conversion: bool) -> Fixture {
    let (old, new, start, end) = if merchants {
        ("000024.SZ", "001979.SZ", (2015, 4, 1), (2015, 12, 31))
    } else {
        ("000562.SZ", "000166.SZ", (2014, 12, 8), (2015, 1, 27))
    };
    let end = if before_conversion {
        (2014, 12, 15)
    } else {
        end
    };
    // A real cross-section broad enough for strict two-bin formation even
    // when the merger predecessor and an individual bank are suspended.
    let symbols = if before_conversion {
        vec!["000001.SZ", "600000.SH"]
    } else {
        vec![old, new, "000001.SZ", "600000.SH", "600036.SH", "601398.SH"]
    };
    window_fixture(&symbols, start, end, false)
}

pub fn staged_fixture(event: &str) -> Fixture {
    let (old, new, start, end) = match event {
        "bailian-2011" => ("600631.SH", "600827.SH", (2011, 1, 4), (2011, 9, 2)),
        "oriental-2015" => ("600832.SH", "600637.SH", (2015, 1, 5), (2015, 6, 10)),
        "cnr-2015" => ("601299.SH", "601766.SH", (2015, 1, 5), (2015, 6, 10)),
        _ => panic!("unregistered real fixture"),
    };
    window_fixture(
        &[old, new, "000001.SZ", "600000.SH", "600036.SH", "601398.SH"],
        start,
        end,
        true,
    )
}

fn window_fixture(
    symbols: &[&str],
    start: (i32, u8, u8),
    end: (i32, u8, u8),
    staged: bool,
) -> Fixture {
    let mut data = testkit::tushare_daily_symbols_window(
        "daily share-scale",
        Date::from_civil(start.0, start.1, start.2).unwrap(),
        Date::from_civil(end.0, end.1, end.2).unwrap(),
        None,
        symbols,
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
    let panel = |field: &str, basis: PanelPriceBasis| {
        let mut fields = vec![FieldName::new(field)];
        if basis != PanelPriceBasis::Raw {
            fields.push(FieldName::new("adj_factor"));
        }
        let inputs = data
            .symbols
            .iter()
            .map(|s| {
                PanelInput::new(
                    data.table.1,
                    sources::stable_instrument_id(s),
                    fields.clone(),
                )
            })
            .collect();
        let spec = PanelSpec::try_new(
            &data.env.registry,
            &data.env.symbol_ids,
            "CN".into(),
            inputs,
            vec![FieldName::new(field)],
            data.window,
            data.as_of,
            Frequency::D1,
            None,
            Usage::Research,
            basis,
        )
        .unwrap();
        let panel = pool
            .panel(&VisibilityCtx::Prod(ProdCtx), data.calendar.as_ref(), &spec)
            .unwrap();
        VersionedPanelInput {
            core: panel.core().clone(),
            version: StablePanelVersion::from_runtime(
                panel.version(),
                panel.dates(),
                panel.instruments(),
                &data.env.registry,
                "1d",
                Some("share-exchange-real-symbols".into()),
                None,
            )
            .unwrap(),
        }
    };
    let adjusted = PanelPriceBasis::BackwardAdjusted {
        anchor: AdjustmentAnchor::FirstValid,
    };
    let raw_close = panel("close", PanelPriceBasis::Raw);
    let raw_execution = panel("vwap", PanelPriceBasis::Raw);
    let close = panel("close", adjusted);
    let execution = panel("vwap", adjusted);
    let amount = panel("amount", PanelPriceBasis::Raw);
    let open = panel("open", PanelPriceBasis::Raw);
    let scale = data
        .env
        .daily_share_scale(&raw_close, &raw_execution, &close, &execution, BUDGET)
        .unwrap();
    assert!(matches!(
        data.env
            .daily_share_scale(&raw_close, &raw_execution, &close, &execution, 1),
        Err(DataError::ResourceLimit { .. })
    ));
    let mut wrong = close.clone();
    wrong.version.price_basis = StablePriceBasis::Raw;
    assert!(
        data.env
            .daily_share_scale(&raw_close, &raw_execution, &wrong, &execution, BUDGET)
            .is_err()
    );
    let participation = open
        .core
        .channel_values(0)
        .unwrap()
        .iter()
        .map(|v| {
            if v.is_finite() {
                ParticipationState::InUniverse
            } else {
                ParticipationState::OutsideParticipation
            }
        })
        .collect::<Vec<_>>();
    assert!(matches!(
        data.env
            .daily_tradable_state(&open, &participation, StateBenchmark::Open, BUDGET as u64),
        Err(DataError::ResourceLimit { .. })
    ));
    let state = data
        .env
        .daily_tradable_state(&open, &participation, StateBenchmark::Open, STATE_BUDGET)
        .unwrap();
    let config = load_config(Path::new(env!("CARGO_MANIFEST_DIR")).join(if staged {
        "assets/rules/share-exchange/catalog-v2.toml"
    } else {
        "assets/rules/share-exchange/catalog.toml"
    }))
    .unwrap();
    let env = assemble(&config).unwrap();
    let source = env
        .share_exchange_snapshot(
            if staged {
                "cn_public_share_exchange_v2"
            } else {
                "cn_public_share_exchange_v1"
            },
            &VisibilityCtx::Research(ResearchCtx::new(ResearchCutoff::Instant(data.as_of), 1)),
            BUDGET,
        )
        .unwrap();
    Fixture {
        source,
        scale,
        raw_close,
        raw_execution,
        close,
        execution,
        amount,
        state,
        annualization: data.calendar.annualization_wire(&Frequency::D1).unwrap(),
    }
}

#[test]
fn daily_share_scale_real_binding() {
    for merchants in [false, true] {
        let f = fixture(merchants, false);
        f.scale.validate_prices(&f.close, &f.execution).unwrap();
        let n = f.scale.instruments().len();
        let mut suspended = 0;
        for (raw, adjusted) in [(&f.raw_close, &f.close), (&f.raw_execution, &f.execution)] {
            assert_eq!(
                raw.core.channel_missing(0).unwrap(),
                adjusted.core.channel_missing(0).unwrap()
            );
            for (cell, value) in raw.core.channel_values(0).unwrap().iter().enumerate() {
                if value.is_finite() {
                    let scale = f.scale.scale(cell / n, cell % n).unwrap();
                    let actual = adjusted.core.channel_values(0).unwrap()[cell];
                    assert!((actual - value * scale).abs() <= 2e-12);
                }
            }
        }
        for (cell, state) in f.state.cells.iter().enumerate() {
            if state.market == Some(MarketTradableState::Suspended) {
                assert!(f.scale.scale(cell / n, cell % n).is_some());
                suspended += 1;
            }
        }
        assert!(suspended > 0);
    }
}

#[test]
fn daily_share_scale_reopen_reject() {
    let f = fixture(false, false);
    let bytes = serde_json::to_vec(&f.scale).unwrap();
    let reopened: DailyShareScale = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(reopened, f.scale);
    reopened.validate_prices(&f.close, &f.execution).unwrap();
    let mut wrong = reopened.clone();
    wrong.factors[0] = Some(0.0);
    wrong.fingerprint = wrong.computed_fingerprint().unwrap();
    assert!(wrong.validate_integrity().is_err());
    let mut wrong = reopened.clone();
    wrong.symbols.swap(0, 1);
    assert!(wrong.validate_integrity().is_err());
    let mut wrong = reopened.clone();
    wrong.close_anchor_rows[0] = wrong.dates.len();
    wrong.fingerprint = wrong.computed_fingerprint().unwrap();
    assert!(wrong.validate_integrity().is_err());
    let mut wire = PanelWire::from_core(&f.close.core);
    let present = wire.values.iter_mut().find(|v| v.is_some()).unwrap();
    *present = present.map(|v| v + 1.0);
    let changed = VersionedPanelInput {
        core: wire.try_into_core().unwrap(),
        version: f.close.version.clone(),
    };
    assert!(reopened.validate_prices(&changed, &f.execution).is_err());
}

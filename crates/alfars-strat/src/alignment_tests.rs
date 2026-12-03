//! Date alignment regression over genuine Data-owned TuShare observations.

use super::{contract, record};
use crate::{BuiltinMethod, ModelRegistry, StratError};
use alfars_core::temporal::{
    Date, DateRange, Frequency, ResearchCtx, ResearchCutoff, Timestamp, VisibilityCtx,
};
use alfars_data::{
    FieldName, Master, Panel, PanelInput, PanelPriceBasis, PanelSpec, SyncMode, Usage,
};
use alfars_expr::{
    EvalEngine, ExprInput, FactorId, FactorValue, OperatorRegistry, PreparedEvalRequest,
};

fn factors(panel: Panel) -> Vec<FactorValue> {
    let registry = OperatorRegistry::platform();
    let engine = EvalEngine::new(&registry);
    ["1d:close", "1d:open"]
        .into_iter()
        .enumerate()
        .map(|(index, expression)| {
            let checked = alfars_expr::parse_checked_expression(expression, &registry).unwrap();
            let request = PreparedEvalRequest::new(
                FactorId::new(index as u64 + 1),
                checked,
                vec![ExprInput::panel(panel.clone())],
                "CN".into(),
                None,
                None,
                &registry,
            )
            .unwrap();
            engine.evaluate_batch(&request).unwrap()
        })
        .collect()
}

#[test]
fn strat_input_alignment_real_data() {
    let window = |first, last| {
        DateRange::new(
            Date::from_civil(2024, 6, first).unwrap(),
            Date::from_civil(2024, 6, last).unwrap(),
        )
        .unwrap()
    };
    let mut fixture = alfars_data::testkit::tushare_daily_two_symbols_window(
        "strat_input_alignment_real_data",
        window(11, 14).start,
        window(11, 14).end,
        Some(4),
    );
    let master = Master::new(&fixture.env.archive, &fixture.env.registry);
    let pool = fixture.env.pool(&master);
    fixture
        .env
        .feed
        .sync(
            &pool,
            &fixture.source,
            &fixture.factor_table.1,
            SyncMode::FullBaseline,
            Some(fixture.window),
        )
        .unwrap();
    let ctx = VisibilityCtx::Research(ResearchCtx::new(
        ResearchCutoff::Instant(Timestamp::from_micros(fixture.as_of.micros() + 1)),
        0,
    ));
    let fields = ["close", "open", "adj_factor"].map(FieldName::new).to_vec();
    let panel = |range| {
        let spec = PanelSpec::try_new(
            &fixture.env.registry,
            &fixture.env.symbol_ids,
            "CN".into(),
            fixture
                .symbols
                .iter()
                .map(|symbol| {
                    PanelInput::new(
                        fixture.factor_table.1,
                        alfars_data::sources::stable_instrument_id(symbol),
                        fields.clone(),
                    )
                })
                .collect(),
            fields.clone(),
            range,
            fixture.as_of,
            Frequency::D1,
            None,
            Usage::Research,
            PanelPriceBasis::Raw,
        )
        .unwrap();
        pool.panel(&ctx, &fixture.calendar, &spec).unwrap()
    };
    let aligned = factors(panel(window(11, 13)));
    let shifted = factors(panel(window(12, 14)));
    assert_eq!(aligned[0].dates().len(), shifted[1].dates().len());
    assert_eq!(aligned[0].instruments(), shifted[1].instruments());
    assert_ne!(aligned[0].dates(), shifted[1].dates());

    // Reference labels are next-session adjusted-close ratios over genuine
    // Data fields. This test projection is not a warehouse label binding.
    let full = panel(window(11, 14));
    let close = full.field_values(&fields[0]).unwrap();
    let adjustment = full.field_values(&fields[2]).unwrap();
    for field in [&fields[0], &fields[2]] {
        assert!(
            full.field_missing(field)
                .unwrap()
                .iter()
                .all(Option::is_none)
        );
    }
    let assets = full.instruments().len();
    let mut labels = pool
        .slice(
            &ctx,
            &fixture.factor_table.1,
            full.instruments()[0],
            window(11, 13),
            &[fields[0].clone(), fields[2].clone()],
        )
        .unwrap();
    let returns = (0..aligned[0].values().len())
        .map(|cell| {
            let current = close[cell] * adjustment[cell];
            let next = close[cell + assets] * adjustment[cell + assets];
            next / current - 1.0
        })
        .collect::<Vec<_>>();
    assert_eq!(labels.rows, aligned[0].dates());
    let label_field = FieldName::new("forward_return");
    labels.missing = vec![(label_field.clone(), vec![None; returns.len()])];
    labels.columns = vec![(label_field, returns)];

    // CR-122: shared stateless math agrees with the existing governed route
    // on complete genuine observations; the preview needs no weight record.
    let planes: Vec<_> = aligned
        .iter()
        .map(|factor| factor.panel().to_wire())
        .collect();
    let borrowed: Vec<_> = planes.iter().collect();
    for method in [BuiltinMethod::EqualWeight, BuiltinMethod::RankAverage] {
        let mut registry = ModelRegistry::new();
        let existing = contract(method.clone());
        let parameters = existing
            .fit(&mut registry, &aligned, &labels, &record())
            .unwrap();
        let expected = existing.combine(&registry, &aligned, &parameters).unwrap();
        let mut ledger = alfars_core::resource::AllocationLedger::new(1024 * 1024);
        let actual = crate::StratContract::preview(&method, &borrowed, &mut ledger).unwrap();
        assert_eq!(actual, expected);
    }

    let contract = contract(BuiltinMethod::EqualWeight);
    let mut registry = ModelRegistry::new();
    let parameters = contract
        .fit(&mut registry, &aligned, &labels, &record())
        .unwrap();
    let batch = contract.combine(&registry, &aligned, &parameters).unwrap();
    assert_eq!(batch.rows, aligned[0].dates());
    assert_eq!(batch.instruments, aligned[0].instruments());
    assert!(batch.missing.iter().all(Option::is_none));
    for (cell, value) in batch.values.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            ((aligned[0].values()[cell] + aligned[1].values()[cell]) / 2.0).to_bits()
        );
    }

    let mismatched = [aligned[0].clone(), shifted[1].clone()];
    let is_date_error = |result: Result<(), StratError>| matches!(result, Err(StratError::FitInput { detail }) if detail.contains("date axis"));
    let fit_rejected = is_date_error(
        contract
            .fit(&mut registry, &mismatched, &labels, &record())
            .map(|_| ()),
    );
    let combine_rejected = is_date_error(
        contract
            .combine(&registry, &mismatched, &parameters)
            .map(|_| ()),
    );
    let model_panel_rejected =
        is_date_error(crate::contract::panel_from_factors(&mismatched).map(|_| ()));
    let mut stream = contract.stream(&registry, &parameters);
    let stream_rejected = is_date_error(stream.accumulate(&mismatched));
    println!(
        "strat date mismatch rejected: fit={fit_rejected}, combine={combine_rejected}, model_panel={model_panel_rejected}, stream={stream_rejected}"
    );
    assert!(fit_rejected && combine_rejected && model_panel_rejected && stream_rejected);

    // A rejected input must not become an accumulated chunk. Subsequent
    // genuine, contiguous chunks produce the same output as the full panel.
    stream.accumulate(&factors(panel(window(11, 11)))).unwrap();
    stream.accumulate(&factors(panel(window(12, 13)))).unwrap();
    assert_eq!(stream.finalize().unwrap(), batch);
    assert_eq!(
        crate::contract::panel_from_factors(&aligned)
            .unwrap()
            .dates(),
        batch.rows
    );
    println!(
        "strat aligned arithmetic and stream parity: {} dates, {} instruments, {} exact cells",
        batch.rows.len(),
        batch.instruments.len(),
        batch.values.len()
    );
}

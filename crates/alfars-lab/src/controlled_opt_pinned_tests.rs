//! Actual 2025 IPO missingness and unchanged 2024 execution lower bound.
use super::*;

pub(super) fn prepare_days(
    env: &mut crate::scheduler::LabDataEnv,
    context: ResearchCtx,
    universe: &alfars_data::legacy::research::universe::UniverseDefinition,
    dates: &[TradingDate],
    axis: &[u64],
) -> Vec<RiskDay> {
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        ..Default::default()
    };
    let times: Vec<_> = dates
        .iter()
        .map(|d| Timestamp::from_micros(d.days() * 86_400_000_000 + 3_600_000_000))
        .collect();
    let history = env
        .env
        .daily_style_history(
            &env.pool,
            &VisibilityCtx::Research(context),
            universe,
            &times,
            declaration.history_sessions().unwrap(),
            true,
            // Keep 512 MiB for the already retained genuine pilot. Data's
            // coverage admission subdivides this grant before loading history.
            CAP - 512 * 1024 * 1024,
        )
        .unwrap();
    // Match the production lease partition: reserve existing owners, then
    // subtract the history's measured retained budget from the date allowance.
    let grant = (CAP - 512 * 1024 * 1024)
        .checked_sub(history.retained_budget())
        .unwrap();
    eprintln!(
        "CR159 fixture history retained={} date grant={grant}",
        history.retained_budget()
    );
    dates
        .iter()
        .enumerate()
        .map(|(row, _)| {
            let input = history
                .input(
                    row,
                    grant - stream::covariance_workspace(axis.len()).unwrap(),
                )
                .unwrap();
            let day = stream::prepare_with_pins(&input, axis, &declaration, grant).unwrap();
            day.covariance.validate_owner().unwrap();
            day.returns.validate_owner().unwrap();
            assert_eq!(day.covariance.input_fingerprint, day.returns.fingerprint());
            assert_eq!(day.returns.parent_fingerprint(), Some(input.fingerprint()));
            assert_eq!(
                day.pure.styles().input_fingerprint(),
                input.observations().fingerprint()
            );
            assert_eq!(
                day.returns.asset_keys(),
                day.pure.supported_exposures().unwrap().asset_keys()
            );
            assert!(stream::prepare_with_pins(&input, axis, &declaration, 1).is_err());
            day
        })
        .collect()
}

fn pure_packet(pure: &PureStylePortfolioReport) -> serde_json::Value {
    serde_json::json!({
        "kind":"pure", "at":pure.styles().at(), "source":pure.styles().input_fingerprint(),
        "asset_keys":pure.styles().asset_keys(), "symbols":pure.styles().symbols(),
        "supported":pure.supported_rows(), "z":pure.styles().values(), "raw":pure.styles().raw_values(),
        "missing_reasons":pure.styles().missing_reasons(), "industry":pure.industries(),
        "industry_names":pure.industry_names(), "q":pure.regression_weights(), "weights":pure.weights(),
        "style_exposures":pure.style_exposures(), "industry_exposures":pure.industry_exposures(),
        "net":pure.net_weights(), "gross":pure.gross_weights(),
    })
}

pub(super) fn replay(
    p: &Pilot,
    days: Vec<RiskDay>,
    style: usize,
) -> (stream::StreamOutput, serde_json::Value) {
    let m = p.axis.len();
    let n = days.len() + 1;
    let alphas: Vec<_> = days
        .iter()
        .flat_map(|day| {
            score_positions(
                &(0..m)
                    .map(|i| day.pure.styles().values()[i * 7 + style].unwrap())
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        })
        .collect();
    let control = controls();
    let mut qp: Vec<_> = days.iter().enumerate().map(|(row, day)| serde_json::json!({
        "kind":"opt", "t":row+1, "asset_keys":p.axis, "z":day.pure.styles().values(),
        "missing_reasons":day.pure.styles().missing_reasons(), "supported":day.pure.supported_rows(),
        "industry":day.universe.industries().industries(), "benchmark":day.universe.benchmark().unit_weights(),
        "target_positions":&alphas[row*m..(row+1)*m], "raw_scores":(0..m).map(|i| day.pure.styles().values()[i*7+style].unwrap()).collect::<Vec<_>>(),
        "covariance":day.covariance.covariance.as_slice(), "return_asset_keys":day.returns.asset_keys(),
        "return_dates":day.returns.dates().iter().map(|d| d.days()).collect::<Vec<_>>(),
        "returns":day.returns.values(), "return_flags":day.returns.suspension_derived(),
        "upper":control.max_position,"turnover":control.one_way_turnover_limit,
        "industry_bound":control.industry_active_bound,"style_bound":control.style_active_bound,
        "risk":control.risk_aversion,"rho":control.position_tracking_penalty,"penalty":control.turnover_penalty,
    })).collect();
    let pure: Vec<_> = days.iter().map(|day| pure_packet(&day.pure)).collect();
    let owner = serde_json::to_string(&(
        &p.price_parent["close_source"],
        &p.price_parent["execution_source"],
    ))
    .unwrap();
    let market = ControlledChunkInput {
        dates: &p.dates[..n],
        asset_keys: &p.axis,
        price_owner: &owner,
        close: &p.close[..n * m],
        execution_price: &p.execution[..n * m],
        tradable_state: &p.state[..n * m],
        share_exchange: None,
    };
    let cost = FactorCostProfile::AlphaBaseline.resolve();
    let cap = CAP - 512 * 1024 * 1024 - stream::report_reserve(n - 1, m).unwrap();
    let mut called = 0;
    assert!(
        stream::run(market, &alphas, &cost, 1, &mut |_, _| {
            called += 1;
            Err(resource("cap rejects before preparation"))
        })
        .is_err()
    );
    assert_eq!(called, 0);
    let mut days = days.into_iter();
    let output = stream::run(market, &alphas, &cost, cap, &mut |_, _| {
        Ok(days.next().unwrap())
    })
    .unwrap();
    assert!(days.next().is_none());
    for (row, day) in qp.iter_mut().enumerate() {
        let t = row + 1;
        day["previous"] = serde_json::json!(
            (t > 1).then_some(&output.trace.previous_weights[t * m..(t + 1) * m])
        );
        day["weights"] = serde_json::json!(&output.trace.targets[t * m..(t + 1) * m]);
        day["objective"] = output.diagnostics[row]["objective"].clone();
        day["one_way_turnover"] = output.diagnostics[row]["target_one_way_turnover"].clone();
    }
    let witness = serde_json::json!({
        "qualification":"CR159 genuine size/momentum numerical probes; not fitted strategy performance",
        "dates":p.dates[..n].iter().map(|d| d.days()).collect::<Vec<_>>(), "assets":p.axis,
        "close":&p.close[..n*m], "execution":&p.execution[..n*m], "states":&p.state[..n*m],
        "scales":&p.scales[..n*m], "price_parent":p.price_parent, "cost":cost,
        "trace":output.trace,"returns":output.kernel.ret,"net_pnl":output.kernel.pnl,"turnover":output.kernel.turnover,
        "pure_weights":pure.iter().map(|v| &v["weights"]).collect::<Vec<_>>(),
        "pure_pnl":output.pure_pnl,"pure_cumulative":output.pure_cumulative,
        "diagnostics":output.diagnostics,"qp":qp,"pure":pure,
    });
    (output, witness)
}

#[test]
fn controlled_opt_pinned_replay_real() {
    rejection_boundaries();
    let mut p = make_pilot(
        DateRange::new(
            Date::from_civil(2025, 1, 2).unwrap(),
            Date::from_civil(2026, 1, 6).unwrap(),
        )
        .unwrap(),
        DateRange::new(
            Date::from_civil(2025, 12, 31).unwrap(),
            Date::from_civil(2026, 1, 6).unwrap(),
        )
        .unwrap(),
        true,
    );
    let days = std::mem::take(&mut p.risk);
    let m = p.axis.len();
    for day in &days {
        for symbol in ["600930.SH", "001391.SZ"] {
            let i = day
                .pure
                .styles()
                .symbols()
                .iter()
                .position(|s| s == symbol)
                .unwrap();
            assert!(!day.pure.supported_rows().contains(&i));
            assert!(day.universe.benchmark().unit_weights()[i] > 0.0);
        }
    }
    let (output, witness) = replay(&p, days, 0);
    let mut unknown = 0;
    let mut blocked_pins = 0;
    for (row, diagnostic) in output.diagnostics.iter().enumerate() {
        let keys = diagnostic["pinned_asset_keys"].as_array().unwrap();
        assert_eq!(keys.len(), 2);
        for key in keys {
            let i = p.axis.binary_search(&key.as_u64().unwrap()).unwrap();
            let b = witness["qp"][row]["benchmark"][i].as_f64().unwrap();
            assert_eq!(
                output.trace.targets[(row + 1) * m + i].to_bits(),
                b.to_bits()
            );
            if p.state[(row + 1) * m + i] == TradableState::Suspended {
                blocked_pins += 1;
            }
        }
        for j in 0..7 {
            let unavailable = diagnostic["realized_style_unavailable_asset_keys"][j]
                .as_array()
                .unwrap();
            assert_eq!(
                diagnostic["realized_style_active"][j].is_null(),
                !unavailable.is_empty()
            );
            unknown += unavailable.len();
        }
    }
    assert!(
        unknown > 0,
        "authentic closing drift must expose unknown contributions"
    );
    assert!(
        output.trace.previous_weights[2 * m..3 * m]
            .iter()
            .any(|v| *v > 0.0)
    );
    let folder = std::path::Path::new(".artifacts/verification/full-period-opt-consumer/pinned");
    std::fs::create_dir_all(folder).unwrap();
    let path = folder.join("pinned-replay-real.json");
    std::fs::write(&path, serde_json::to_vec(&witness).unwrap()).unwrap();
    let result = std::process::Command::new(std::env::var("PYO3_PYTHON").unwrap())
        .arg("tests/oracles/controlled_opt_pinned_reference.py")
        .arg(&path)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    std::fs::write(folder.join("pinned-replay-reference.json"), &result.stdout).unwrap();
    println!("{}", String::from_utf8_lossy(&result.stdout));
    println!(
        "CR159 actual blocked unsupported suspension cells={blocked_pins}; unavailable contribution cells={unknown}"
    );
}

fn rejection_boundaries() {
    let strict = alfars_data::legacy::research::daily_styles::tests::real_input();
    let error = stream::prepare_with_pins(
        strict,
        strict.benchmark_universe().benchmark().asset_keys(),
        &DailyStyleDeclaration::default(),
        CAP,
    )
    .err()
    .unwrap();
    assert!(format!("{error:?}").contains("insufficient consecutive complete effective returns"));
    let _guard = REAL_LAKE.lock().unwrap();
    let (env, universe, _) = configured_fixture();
    let mut env = crate::scheduler::LabDataEnv::new(env);
    let visibility = VisibilityCtx::Research(ResearchCtx::new(
        // Legacy industry units were first observed on October 4. Preserve the
        // real historical decision date while using their recorded acquisition cutoff.
        ResearchCutoff::at(
            alfars_data::legacy::research::daily_styles::projection_tests::projection_cutoff(),
        ),
        0,
    ));
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        suspension_warmup_sessions: 5,
        ..Default::default()
    };
    let input = env
        .env
        .daily_style_input(
            &env.pool,
            &visibility,
            &universe,
            Timestamp::from_civil_utc(2020, 4, 23, 1, 0, 0, 0).unwrap(),
            declaration.history_sessions().unwrap(),
            true,
            CAP,
        )
        .unwrap();
    let error = stream::prepare_with_pins(
        &input,
        input.benchmark_universe().benchmark().asset_keys(),
        &declaration,
        CAP,
    )
    .err()
    .unwrap();
    let text = format!("{error:?}");
    assert!(
        text.contains("600816.SH") && text.contains("UndefinedArithmetic"),
        "{text}"
    );
    println!(
        "CR159 supported missing returns and genuine undefined arithmetic reject before execution"
    );
}

#[test]
fn controlled_opt_pinned_complete_parity_real() {
    let reference = controlled_opt_serial_witness();
    let p = pilot();
    let _guard = REAL_LAKE.lock().unwrap();
    let (env, universe, _) = configured_fixture();
    let mut env = crate::scheduler::LabDataEnv::new(env);
    let context = ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap()),
        0,
    );
    let days = prepare_days(&mut env, context, &universe, &p.dates[1..3], &p.axis);
    drop(_guard);
    let mut lineage = Vec::new();
    for (row, day) in days.iter().enumerate() {
        assert_eq!(day.pure.weights(), p.risk[row].pure.weights());
        let old = &p.risk[row];
        assert_eq!(day.covariance.at, old.covariance.at);
        assert_eq!(day.covariance.asset_keys, old.covariance.asset_keys);
        assert_eq!(day.covariance.declaration, old.covariance.declaration);
        assert_eq!(
            day.covariance.shrinkage.to_bits(),
            old.covariance.shrinkage.to_bits()
        );
        assert_eq!(
            day.covariance.producer_code_hash,
            old.covariance.producer_code_hash
        );
        assert_eq!(day.returns.dates(), old.returns.dates());
        assert_eq!(day.returns.asset_keys(), old.returns.asset_keys());
        assert_eq!(
            day.returns.suspension_derived(),
            old.returns.suspension_derived()
        );
        for (name, a, b) in [
            (
                "covariance",
                day.covariance.covariance.as_slice(),
                old.covariance.covariance.as_slice(),
            ),
            ("returns", day.returns.values(), old.returns.values()),
        ] {
            assert_eq!(a.len(), b.len());
            for (cell, (a, b)) in a.iter().zip(b).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{name} cell {cell}");
            }
        }
        lineage.push(serde_json::json!({"date":day.covariance.at,
            "two_date_returns":day.returns.fingerprint(),"full_pilot_returns":old.returns.fingerprint(),
            "two_date_covariance":day.covariance.version,"full_pilot_covariance":old.covariance.version,
            "pinned_pure":day.pure.fingerprint(),"strict_pure":old.pure.fingerprint()}));
        assert_ne!(day.pure.fingerprint(), p.risk[row].pure.fingerprint());
    }
    let (output, _) = replay(p, days, 3);
    let actual = serde_json::to_value(&output.trace).unwrap();
    for (name, values) in actual.as_object().unwrap() {
        let a = values.as_array().unwrap();
        let b = &reference["trace"][name].as_array().unwrap()[..a.len()];
        for (a, b) in a.iter().zip(b) {
            assert_eq!(
                a.as_f64().unwrap().to_bits(),
                b.as_f64().unwrap().to_bits(),
                "{name}"
            );
        }
    }
    for (values, name) in [
        (&output.kernel.ret, "returns"),
        (&output.kernel.pnl, "net_pnl"),
        (&output.kernel.turnover, "turnover"),
        (&output.pure_pnl, "pure_pnl"),
        (&output.pure_cumulative, "pure_cumulative"),
    ] {
        for (a, b) in values.iter().zip(reference[name].as_array().unwrap()) {
            assert_eq!(a.to_bits(), b.as_f64().unwrap().to_bits(), "{name}");
        }
    }
    for day in &output.diagnostics {
        assert!(day["pinned_asset_keys"].as_array().unwrap().is_empty());
        assert!(
            day["realized_style_active"]
                .as_array()
                .unwrap()
                .iter()
                .all(|v| v.is_number())
        );
    }
    println!(
        "CR159 complete-input target/fill/return/pure bit parity: two decisions; pure policy identities remain distinct"
    );
    let folder = std::path::Path::new(".artifacts/verification/full-period-opt-consumer/pinned");
    std::fs::create_dir_all(folder).unwrap();
    std::fs::write(
        folder.join("complete-parity-lineage.json"),
        serde_json::to_vec_pretty(&lineage).unwrap(),
    )
    .unwrap();
}

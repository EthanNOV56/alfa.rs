//! Same-owner native comparison and fresh production-stream oracle witnesses.
use super::*;

fn values(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn exact(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "cell {i}: {a} != {b}");
    }
}

#[test]
fn controlled_opt_streamed_risk_real() {
    let reference = controlled_opt_serial_witness();
    let p = pilot();
    let n = p.dates.len();
    let m = p.axis.len();
    let _guard = REAL_LAKE.lock().unwrap();
    let (env, universe, _) = configured_fixture();
    let mut env = crate::scheduler::LabDataEnv::new(env);
    let context = ResearchCtx::new(
        ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap()),
        0,
    );
    let declaration = DailyStyleDeclaration {
        verified_suspensions: true,
        ..Default::default()
    };
    let times: Vec<_> = p.dates[1..]
        .iter()
        .map(|d| Timestamp::from_micros(d.days() * 86_400_000_000 + 3_600_000_000))
        .collect();
    let retained = stream::report_reserve(n - 1, m).unwrap();
    let industries = p.risk[0].universe.industries().industries();
    stream::check_stage_metadata(industries, &[p.risk[0].returns.fingerprint()]).unwrap();
    // Structural corruption of genuine metadata, never a substitute market row.
    let mut oversized = industries.to_vec();
    oversized[0] = oversized[0].repeat(300_000);
    assert!(stream::check_stage_metadata(&oversized, &[]).is_err());
    let oversized_source = p.risk[0].returns.fingerprint().repeat(50_000);
    assert!(stream::check_stage_metadata(industries, &[&oversized_source]).is_err());
    let history = env
        .env
        .daily_style_history(
            &env.pool,
            &VisibilityCtx::Research(context),
            &universe,
            &times,
            declaration.history_sessions().unwrap(),
            true,
            CAP - retained,
        )
        .unwrap();
    let cap = CAP - retained - history.retained_budget();
    let alphas: Vec<_> = p
        .risk
        .iter()
        .flat_map(|day| {
            score_positions(
                &(0..m)
                    .map(|i| day.pure.styles().values()[i * 7 + 3].unwrap())
                    .collect::<Vec<_>>(),
            )
            .unwrap()
        })
        .collect();
    let owner = serde_json::to_string(&(
        &p.price_parent["close_source"],
        &p.price_parent["execution_source"],
    ))
    .unwrap();
    let market = ControlledChunkInput {
        dates: &p.dates,
        asset_keys: &p.axis,
        price_owner: &owner,
        close: &p.close,
        execution_price: &p.execution,
        tradable_state: &p.state,
        share_exchange: None,
    };
    let cost = FactorCostProfile::AlphaBaseline.resolve();
    let mut called = 0;
    assert!(
        stream::run(market, &alphas, &cost, 1, &mut |_, _| {
            called += 1;
            Err(resource("must reject before invoking preparation"))
        })
        .is_err()
    );
    assert_eq!(called, 0);
    assert!(stream::report_reserve(usize::MAX, m).is_err());
    assert!(stream::covariance_workspace(usize::MAX).is_err());
    let mut new_qp = Vec::new();
    let mut new_pure = Vec::new();
    let output = stream::run(market, &alphas, &cost, cap, &mut |t, grant| {
        called += 1;
        let input = history.input(t-1, grant-stream::covariance_workspace(m)?).unwrap();
        let day = stream::prepare(input, &p.axis, &declaration, grant)?;
        let old = &p.risk[t-1];
        exact(day.covariance.covariance.as_slice(), old.covariance.covariance.as_slice());
        assert_eq!(day.covariance, old.covariance);
        assert_eq!(day.universe, old.universe);
        exact(day.returns.values(), old.returns.values());
        assert_eq!(day.returns.fingerprint(), old.returns.fingerprint());
        assert_eq!(day.returns.suspension_derived(), old.returns.suspension_derived());
        exact(day.pure.weights(), old.pure.weights());
        assert_eq!(day.pure.fingerprint(), old.pure.fingerprint());
        assert_eq!(day.pure.styles().fingerprint(), old.pure.styles().fingerprint());
        new_pure.push(day.pure.weights().to_vec());
        if [1, 2, n-1].contains(&t) {
            new_qp.push(serde_json::json!({"t":t,
                "raw_scores":(0..m).map(|i| day.pure.styles().values()[i*7+3].unwrap()).collect::<Vec<_>>(),
                "target_positions":&alphas[(t-1)*m..t*m], "benchmark":day.universe.benchmark().unit_weights(),
                "industries":day.universe.industries().industries(), "styles":day.pure.styles().values(),
                "covariance":day.covariance.covariance.as_slice(),"returns":day.returns.values(),
                "return_dates":day.returns.dates().iter().map(|d| d.days()).collect::<Vec<_>>(),
            }));
        }
        Ok(day)
    }).unwrap();
    assert_eq!(called, n - 1);
    exact(&output.kernel.ret, &values(&reference["returns"]));
    exact(&output.kernel.pnl, &values(&reference["net_pnl"]));
    exact(&output.kernel.turnover, &values(&reference["turnover"]));
    let trace = serde_json::to_value(&output.trace).unwrap();
    for (name, value) in trace.as_object().unwrap() {
        exact(&values(value), &values(&reference["trace"][name]));
    }
    exact(&output.pure_pnl, &values(&reference["pure_pnl"]));
    exact(
        &output.pure_cumulative,
        &values(&reference["pure_cumulative"]),
    );
    assert_eq!(output.style_names, p.risk[0].pure.styles().style_names());
    // Recompute the original report's realized-weight/exposure reductions from
    // the all-date reference owners, including the continuation boundary.
    for (row, diagnostic) in output.diagnostics.iter().enumerate() {
        let t = row + 1;
        let day = &p.risk[row];
        let total: f64 = (0..m)
            .map(|i| output.trace.positions[t * m + i] * p.close[t * m + i])
            .sum();
        let weights: Vec<_> = (0..m)
            .map(|i| {
                if total == 0.0 {
                    0.0
                } else {
                    output.trace.positions[t * m + i] * p.close[t * m + i] / total
                }
            })
            .collect();
        exact(&weights, &values(&diagnostic["realized_weights"]));
        let active: Vec<_> = weights
            .iter()
            .zip(day.universe.benchmark().unit_weights())
            .map(|(w, b)| w - b)
            .collect();
        let styles: Vec<_> = (0..7)
            .map(|j| {
                (0..m)
                    .map(|i| active[i] * day.pure.styles().values()[i * 7 + j].unwrap())
                    .sum()
            })
            .collect();
        exact(&styles, &values(&diagnostic["realized_style_active"]));
        let mut industries = BTreeMap::<String, f64>::new();
        for (code, value) in day.universe.industries().industries().iter().zip(&active) {
            *industries.entry(code.clone()).or_default() += value;
        }
        assert_eq!(
            serde_json::to_value(industries).unwrap(),
            diagnostic["realized_industry_active"]
        );
        assert_eq!(
            diagnostic["risk_sources"]["covariance"],
            day.covariance.version
        );
        assert_eq!(
            diagnostic["risk_sources"]["returns"],
            day.returns.fingerprint()
        );
        assert_eq!(diagnostic["risk_sources"]["pure"], day.pure.fingerprint());
        exact(&values(&diagnostic["pure_gross"]), day.pure.gross_weights());
    }
    for day in &mut new_qp {
        let t = day["t"].as_u64().unwrap() as usize;
        day["previous"] = serde_json::json!(
            (t > 1).then_some(&output.trace.previous_weights[t * m..(t + 1) * m])
        );
        day["weights"] = serde_json::json!(&output.trace.targets[t * m..(t + 1) * m]);
        day["objective"] = output.diagnostics[t - 1]["objective"].clone();
    }
    let mut witness = reference.clone();
    witness["trace"] = trace;
    witness["returns"] = serde_json::json!(output.kernel.ret);
    witness["net_pnl"] = serde_json::json!(output.kernel.pnl);
    witness["turnover"] = serde_json::json!(output.kernel.turnover);
    witness["qp"] = serde_json::json!(new_qp);
    witness["pure_weights"] = serde_json::json!(new_pure);
    witness["pure_pnl"] = serde_json::json!(output.pure_pnl);
    witness["pure_cumulative"] = serde_json::json!(output.pure_cumulative);
    witness["diagnostics"] = serde_json::json!(output.diagnostics);
    witness["dense_covariance_bytes_per_date"] = (m * m * size_of::<f64>()).into();
    witness["old_retained_dense_covariance_bytes"] = ((n - 1) * m * m * size_of::<f64>()).into();
    write_witness("streamed-risk-real.json", &witness);
    // A genuine first decision followed by an invalid history ordinal cannot
    // return a prefix as a successful stream or publish partial diagnostics.
    let mut failure_calls = 0;
    assert!(
        stream::run(market, &alphas, &cost, cap, &mut |t, grant| {
            failure_calls += 1;
            let row = if t == 2 { usize::MAX } else { t - 1 };
            let input = history
                .input(row, grant - stream::covariance_workspace(m)?)
                .map_err(|e| invalid(e.to_string()))?;
            stream::prepare(input, &p.axis, &declaration, grant)
        })
        .is_err()
    );
    assert_eq!(failure_calls, 2);
    eprintln!(
        "CR155 exact streamed Risk: {n} dates/{m} assets; dense owner {} vs {} bytes; projection failure discards prefix",
        m * m * size_of::<f64>(),
        (n - 1) * m * m * size_of::<f64>()
    );
}

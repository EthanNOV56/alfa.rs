//! Production compact preparation and replay, with each path owning its book.
use super::*;

#[test]
fn controlled_opt_compact_risk_real() {
    for missing in [false, true] {
        let (origin, window) = if missing {
            ((2025, 1, 2, 2026, 1, 6), (2025, 12, 31, 2026, 1, 6))
        } else {
            ((2024, 1, 2, 2024, 12, 2), (2024, 8, 30, 2024, 9, 4))
        };
        let range = |(y, m, d, yy, mm, dd)| {
            DateRange::new(
                Date::from_civil(y, m, d).unwrap(),
                Date::from_civil(yy, mm, dd).unwrap(),
            )
            .unwrap()
        };
        // Both use the approved pinned policy; the complete case has no pins.
        let mut p = make_pilot(range(origin), range(window), true);
        let days = std::mem::take(&mut p.risk);
        let (baseline, mut witness) = pinned::replay(&p, days, 0);
        let n = p.dates.len();
        let m = p.axis.len();
        let alphas: Vec<f64> = witness["qp"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|day| {
                day["target_positions"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
            })
            .collect();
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
        let cap = 8 * 1024 * 1024 * 1024usize;
        let history = env
            .env
            .daily_style_history(
                &env.pool,
                &VisibilityCtx::Research(context),
                &universe,
                &times,
                declaration.history_sessions().unwrap(),
                true,
                cap - 512 * 1024 * 1024,
            )
            .unwrap();
        let grant = cap
            - history.retained_budget()
            - 512 * 1024 * 1024
            - stream::report_reserve(n - 1, m).unwrap();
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
            stream::run_compact(market, &alphas, &cost, 1, &mut |_, _| {
                called += 1;
                Err(resource("unreachable at low cap"))
            })
            .is_err()
        );
        assert_eq!(called, 0);
        let mut versions = Vec::new();
        let output = stream::run_compact(market, &alphas, &cost, grant, &mut |t, row_grant| {
            let input = history
                .input(t - 1, row_grant - stream::compact_covariance_workspace(m)?)
                .map_err(|e| invalid(e.to_string()))?;
            assert!(stream::prepare_compact_with_pins(&input, &p.axis, &declaration, 1).is_err());
            let day = stream::prepare_compact_with_pins(&input, &p.axis, &declaration, row_grant)?;
            assert_eq!(
                serde_json::to_value(day.pure.weights()).unwrap(),
                witness["pure"][t - 1]["weights"]
            );
            assert_eq!(
                serde_json::to_value(day.pure.styles().values()).unwrap(),
                witness["qp"][t - 1]["z"]
            );
            assert_eq!(
                serde_json::to_value(day.returns.values()).unwrap(),
                witness["qp"][t - 1]["returns"]
            );
            assert_eq!(
                day.covariance.input_fingerprint(),
                day.returns.fingerprint()
            );
            let covariance = &day.covariance;
            let supported = covariance.asset_keys().len();
            let expanded: Vec<_> = (0..supported)
                .flat_map(|i| {
                    (0..supported).map(move |j| {
                        covariance.scale()
                            * covariance
                                .centered()
                                .chunks_exact(supported)
                                .map(|row| row[i] * row[j])
                                .sum::<f64>()
                            + if i == j { covariance.diagonal() } else { 0.0 }
                    })
                })
                .collect();
            witness["qp"][t - 1]["covariance"] = serde_json::json!(expanded);
            versions.push(day.covariance.version().to_string());
            Ok(day)
        })
        .unwrap();
        assert_eq!(versions.len(), n - 1);
        let mut max_error = 0.0_f64;
        for (a, b) in output.trace.targets.iter().zip(&baseline.trace.targets) {
            max_error = max_error.max((a - b).abs());
        }
        assert!(
            max_error <= 1e-6,
            "independent carried books target error {max_error}"
        );
        assert_eq!(output.pure_pnl, baseline.pure_pnl);
        assert_eq!(output.pure_cumulative, baseline.pure_cumulative);
        for row in 0..n - 1 {
            let sources = &output.diagnostics[row]["risk_sources"];
            let old_sources = &baseline.diagnostics[row]["risk_sources"];
            assert_eq!(sources["covariance"].as_str().unwrap(), versions[row]);
            assert_ne!(sources["covariance"], old_sources["covariance"]);
            for (name, value) in sources.as_object().unwrap() {
                if name != "covariance" {
                    assert_eq!(value, &old_sources[name], "{name}");
                }
            }
            assert!(
                (output.diagnostics[row]["objective"].as_f64().unwrap()
                    - baseline.diagnostics[row]["objective"].as_f64().unwrap())
                .abs()
                    <= 1e-8
            );
            let t = row + 1;
            witness["qp"][row]["previous"] = serde_json::json!(
                (t > 1).then_some(&output.trace.previous_weights[t * m..(t + 1) * m])
            );
            witness["qp"][row]["weights"] =
                serde_json::json!(&output.trace.targets[t * m..(t + 1) * m]);
            witness["qp"][row]["objective"] = output.diagnostics[row]["objective"].clone();
            witness["qp"][row]["one_way_turnover"] =
                output.diagnostics[row]["target_one_way_turnover"].clone();
        }
        witness["trace"] = serde_json::to_value(&output.trace).unwrap();
        witness["returns"] = serde_json::json!(output.kernel.ret);
        witness["net_pnl"] = serde_json::json!(output.kernel.pnl);
        witness["turnover"] = serde_json::json!(output.kernel.turnover);
        witness["diagnostics"] = serde_json::json!(output.diagnostics);
        witness["has_missing_styles"] = serde_json::json!(missing);
        witness["compact_versions"] = serde_json::json!(versions);
        let folder =
            std::path::Path::new(".artifacts/verification/full-period-opt-consumer/compact");
        std::fs::create_dir_all(folder).unwrap();
        let path = folder.join(format!("replay-{missing}.json"));
        std::fs::write(&path, serde_json::to_vec(&witness).unwrap()).unwrap();
        let reference = std::process::Command::new(std::env::var("PYO3_PYTHON").unwrap())
            .arg("tests/oracles/controlled_opt_compact_reference.py")
            .arg(&path)
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .output()
            .unwrap();
        assert!(
            reference.status.success(),
            "{}",
            String::from_utf8_lossy(&reference.stderr)
        );
        std::fs::write(
            folder.join(format!("replay-{missing}-reference.json")),
            reference.stdout,
        )
        .unwrap();
        // A later Data/owner failure returns no StreamOutput after the first
        // real decision; the previously completed run is not a prefix fallback.
        let mut callbacks = 0;
        let failed = stream::run_compact(market, &alphas, &cost, grant, &mut |t, row_grant| {
            callbacks += 1;
            if t == 2 {
                return Err(invalid("injected owner failure after completed callback"));
            }
            let input = history
                .input(t - 1, row_grant - stream::compact_covariance_workspace(m)?)
                .map_err(|e| invalid(e.to_string()))?;
            stream::prepare_compact_with_pins(&input, &p.axis, &declaration, row_grant)
        });
        assert!(failed.is_err());
        assert_eq!(callbacks, 2);
        println!(
            "CR161 actual production replay: missing={missing} dates={n} assets={m} target_max_error={max_error}; external accounting passed; no partial output on later failure"
        );
    }
}

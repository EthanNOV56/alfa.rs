//! Genuine pilot targets and market observations; no invented market paths.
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
    for (index, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "cell {index}: {a} != {b}");
    }
}

fn input<'a>(p: &'a Pilot, owner: &'a str, start: usize, end: usize) -> ControlledChunkInput<'a> {
    let m = p.axis.len();
    ControlledChunkInput {
        dates: &p.dates[start..end],
        asset_keys: &p.axis,
        price_owner: owner,
        close: &p.close[start * m..end * m],
        execution_price: &p.execution[start * m..end * m],
        tradable_state: &p.state[start * m..end * m],
        share_exchange: None,
    }
}

fn session(p: &Pilot, owner: &str) -> ControlledMatrixSession {
    ControlledMatrixSession::new(
        &p.axis,
        &p.dates,
        owner,
        FactorCostProfile::AlphaBaseline.resolve(),
        1024 * 1024,
    )
    .unwrap()
}

#[test]
fn controlled_opt_chunk_continuity_real() {
    let witness = controlled_opt_serial_witness();
    let p = pilot();
    let m = p.axis.len();
    let n = p.dates.len();
    let owner = serde_json::to_string(&(
        &p.price_parent["close_source"],
        &p.price_parent["execution_source"],
    ))
    .unwrap();
    let targets = values(&witness["trace"]["targets"]);
    let prior = values(&witness["trace"]["previous_weights"]);
    let budget = ControlledChunkBudget {
        available_bytes: 32 * 1024 * 1024,
        callback_workspace_bytes: 1024 * 1024,
    };
    // Single-decision chunks put every observed action, limit and suspension on
    // a continuation boundary; larger chunks exercise uneven tails and the Lab size.
    for decisions in [1, 7, 32, n - 1] {
        let mut session = session(p, &owner);
        let mut trace = ControlledMatrixTrace::with_capacity(n, m);
        let mut ret = Vec::new();
        let mut pnl = Vec::new();
        let mut turnover = Vec::new();
        let mut start = 0;
        let mut calls = Vec::new();
        while start < n - 1 {
            let end = (start + decisions + 1).min(n);
            let chunk = session
                .run_chunk(
                    input(p, &owner, start, end),
                    budget,
                    &mut |t, weights, grant| {
                        assert_eq!(grant, budget.callback_workspace_bytes);
                        exact(weights, &prior[t * m..(t + 1) * m]);
                        calls.push(t);
                        Ok(targets[t * m..(t + 1) * m].to_vec())
                    },
                )
                .unwrap();
            assert_eq!(chunk.first_original_row, start);
            assert_eq!(chunk.includes_initial_anchor, start == 0);
            assert_eq!(session.last_completed_row(), Some(end - 1));
            let skip = usize::from(!chunk.includes_initial_anchor);
            ret.extend_from_slice(&chunk.output.ret[skip..]);
            pnl.extend_from_slice(&chunk.output.pnl[skip..]);
            turnover.extend_from_slice(&chunk.output.turnover[skip..]);
            trace.append_chunk(&chunk.trace, skip, m);
            start = end - 1;
        }
        assert_eq!(calls, (1..n).collect::<Vec<_>>());
        exact(&ret, &values(&witness["returns"]));
        exact(&pnl, &values(&witness["net_pnl"]));
        exact(&turnover, &values(&witness["turnover"]));
        let trace_json = serde_json::to_value(&trace).unwrap();
        for (key, value) in trace_json.as_object().unwrap() {
            exact(&values(value), &values(&witness["trace"][key]));
        }
        if decisions == 7 {
            let mut chunk_witness = witness.clone();
            chunk_witness["trace"] = trace_json;
            chunk_witness["returns"] = serde_json::json!(ret);
            chunk_witness["net_pnl"] = serde_json::json!(pnl);
            chunk_witness["turnover"] = serde_json::json!(turnover);
            chunk_witness["qualification"] = serde_json::json!(
                "CR154 chunked genuine-data execution witness; not strategy performance"
            );
            write_witness("chunked-real.json", &chunk_witness);
        }
    }
    eprintln!(
        "CR154 exact continuation: {n} dates/{m} assets; decisions per chunk 1,7,32,{}",
        n - 1
    );
}

#[test]
fn controlled_exchange_ordinary_parity_real() {
    let witness = controlled_opt_serial_witness();
    let p = pilot();
    let m = p.axis.len();
    let owner = serde_json::to_string(&p.price_parent["close_source"]).unwrap();
    let config = alfars_data::load_config(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/rules/share-exchange/catalog-v2.toml"),
    )
    .unwrap();
    let env = alfars_data::assemble(&config).unwrap();
    let source = env
        .share_exchange_snapshot(
            "cn_public_share_exchange_v2",
            &VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::at(Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap()),
                0,
            )),
            CAP,
        )
        .unwrap();
    let targets = values(&witness["trace"]["targets"]);
    let prior = values(&witness["trace"]["previous_weights"]);
    let mut session = ControlledMatrixSession::with_share_exchange(
        &p.axis,
        &p.dates,
        &owner,
        &p.symbols,
        &source,
        FactorCostProfile::AlphaBaseline.resolve(),
        64 * 1024 * 1024,
    )
    .unwrap();
    let mut trace = ControlledMatrixTrace::default();
    let mut returns = Vec::new();
    let mut net_pnl = Vec::new();
    let mut turnover = Vec::new();
    let mut start = 0;
    while start < p.dates.len() - 1 {
        let end = (start + 33).min(p.dates.len());
        let event = alfars_executor::ShareExchangeKernelInputs {
            dates: &p.dates[start..end],
            symbols: &p.symbols,
            source: &source,
            share_scales: &p.scales[start * m..end * m],
            allocation_budget_bytes: 64 * 1024 * 1024,
        };
        let out = session
            .run_chunk(
                ControlledChunkInput {
                    share_exchange: Some(&event),
                    ..input(p, &owner, start, end)
                },
                ControlledChunkBudget {
                    available_bytes: 64 * 1024 * 1024,
                    callback_workspace_bytes: 1024 * 1024,
                },
                &mut |r, w, _| {
                    exact(w, &prior[r * m..(r + 1) * m]);
                    Ok(targets[r * m..(r + 1) * m].to_vec())
                },
            )
            .unwrap();
        let skip = usize::from(!out.includes_initial_anchor);
        trace.append_chunk(&out.trace, skip, m);
        returns.extend_from_slice(&out.output.ret[skip..]);
        net_pnl.extend_from_slice(&out.output.pnl[skip..]);
        turnover.extend_from_slice(&out.output.turnover[skip..]);
        let event = out.share_exchange.unwrap();
        assert!(event.resolutions.is_empty());
        assert!(
            event
                .position_adjustment
                .iter()
                .chain(&event.pending_values)
                .all(|v| *v == 0.0)
        );
        start = end - 1;
    }
    exact(&returns, &values(&witness["returns"]));
    exact(&net_pnl, &values(&witness["net_pnl"]));
    exact(&turnover, &values(&witness["turnover"]));
    for (key, value) in serde_json::to_value(trace).unwrap().as_object().unwrap() {
        exact(&values(value), &values(&witness["trace"][key]));
    }
    eprintln!(
        "CR169 ordinary event-aware parity: {} dates, {m} assets",
        p.dates.len()
    );
}

#[test]
fn controlled_opt_chunk_rejections_real() {
    let witness = controlled_opt_serial_witness();
    let p = pilot();
    let owner = serde_json::to_string(&(
        &p.price_parent["close_source"],
        &p.price_parent["execution_source"],
    ))
    .unwrap();
    let m = p.axis.len();
    let targets = values(&witness["trace"]["targets"]);
    let prior = values(&witness["trace"]["previous_weights"]);
    let budget = ControlledChunkBudget {
        available_bytes: 32 * 1024 * 1024,
        callback_workspace_bytes: 1024 * 1024,
    };
    let mut s = session(p, &owner);
    assert!(
        ControlledMatrixSession::new(
            &p.axis,
            &p.dates,
            &owner,
            FactorCostProfile::AlphaBaseline.resolve(),
            1
        )
        .is_err()
    );
    let mut count = 0;
    let mut callback = |t, _: &[f64], _| {
        count += 1;
        Ok(targets[t * m..(t + 1) * m].to_vec())
    };
    let wrong_axis = p.axis.iter().rev().copied().collect::<Vec<_>>();
    let base = input(p, &owner, 0, 4);
    for bad in [
        ControlledChunkInput {
            asset_keys: &wrong_axis,
            ..base
        },
        ControlledChunkInput {
            price_owner: "changed-owner",
            ..base
        },
        ControlledChunkInput {
            dates: &p.dates[1..4],
            ..base
        },
        ControlledChunkInput {
            tradable_state: &p.state[..m],
            ..base
        },
        input(p, &owner, 0, 1),
    ] {
        assert!(s.run_chunk(bad, budget, &mut callback).is_err());
        assert_eq!(s.last_completed_row(), None);
    }
    assert!(
        s.run_chunk(
            base,
            ControlledChunkBudget {
                available_bytes: 1,
                ..budget
            },
            &mut callback
        )
        .is_err()
    );
    assert_eq!(count, 0);
    // Find the true admission boundary without mirroring the estimator. An
    // external owner stays reserved while a nonzero callback allowance is used.
    let external = p.close.len() * 8 + targets.len() * 8;
    let mut lo = 0;
    let mut hi = budget.available_bytes;
    while lo + 1 < hi {
        let middle = (lo + hi) / 2;
        let mut trial = session(p, &owner);
        let result = trial.run_chunk(
            base,
            ControlledChunkBudget {
                available_bytes: middle,
                ..budget
            },
            &mut |t, _, _| Ok(targets[t * m..(t + 1) * m].to_vec()),
        );
        if result.is_ok() {
            hi = middle;
        } else {
            lo = middle;
        }
    }
    let task_cap = external + hi;
    let mut calls = 0;
    assert!(
        s.run_chunk(
            base,
            ControlledChunkBudget {
                available_bytes: task_cap - external - 1,
                ..budget
            },
            &mut |t, _, _| {
                calls += 1;
                Ok(targets[t * m..(t + 1) * m].to_vec())
            }
        )
        .is_err()
    );
    assert_eq!(calls, 0);
    s.run_chunk(
        base,
        ControlledChunkBudget {
            available_bytes: task_cap - external,
            ..budget
        },
        &mut |t, _, _| Ok(targets[t * m..(t + 1) * m].to_vec()),
    )
    .unwrap();
    assert_eq!(s.last_completed_row(), Some(3));
    let next = input(p, &owner, 3, 7);
    let mut bad_close = next.close.to_vec();
    bad_close[0] = f64::from_bits(bad_close[0].to_bits() + 1);
    assert!(
        s.run_chunk(
            ControlledChunkInput {
                close: &bad_close,
                ..next
            },
            budget,
            &mut |_, _, _| panic!("coordinate failure must precede callback")
        )
        .is_err()
    );
    assert!(
        s.run_chunk(base, budget, &mut |_, _, _| panic!("duplicate dates"))
            .is_err()
    );
    assert!(
        s.run_chunk(input(p, &owner, 4, 8), budget, &mut |_, _, _| panic!(
            "date gap"
        ))
        .is_err()
    );
    // A chunk-local counter affects which genuine target is selected. A late
    // error must leave both financial owners at the committed prefix; retry
    // discards this closure/counter and reconstructs it from that prefix.
    let mut staged_row = 3;
    let mut staged_diagnostics = Vec::new();
    assert!(
        s.run_chunk(next, budget, &mut |t, _, _| {
            staged_row += 1;
            staged_diagnostics.push(t);
            if t == 6 {
                return Err(alfars_executor::ExecError::Internal(
                    "injected callback failure".into(),
                ));
            }
            Ok(targets[staged_row * m..(staged_row + 1) * m].to_vec())
        })
        .is_err()
    );
    assert_eq!(s.last_completed_row(), Some(3));
    drop(staged_diagnostics);
    let mut retry_row = 3;
    let retry = s
        .run_chunk(next, budget, &mut |t, weights, _| {
            retry_row += 1;
            assert_eq!(t, retry_row);
            exact(weights, &prior[t * m..(t + 1) * m]);
            Ok(targets[retry_row * m..(retry_row + 1) * m].to_vec())
        })
        .unwrap();
    exact(&retry.output.ret[1..], &values(&witness["returns"])[4..7]);
    exact(&retry.trace.targets[m..], &targets[4 * m..7 * m]);
    assert_eq!(s.last_completed_row(), Some(6));
    let mut independent = session(p, &owner);
    let first = independent
        .run_chunk(base, budget, &mut |t, _, _| {
            Ok(targets[t * m..(t + 1) * m].to_vec())
        })
        .unwrap();
    exact(&first.output.ret, &values(&witness["returns"])[..4]);
    let before = s.last_completed_row();
    assert!(
        s.run_chunk(input(p, &owner, 6, 8), budget, &mut |t, _, _| {
            let mut oversized = Vec::with_capacity(m + 1);
            oversized.extend_from_slice(&targets[t * m..(t + 1) * m]);
            Ok(oversized)
        })
        .is_err()
    );
    assert_eq!(s.last_completed_row(), before);
    eprintln!(
        "CR154 rejection/retry boundary: {hi} bytes including nonzero callback reserve; unchanged saved prefix"
    );
}

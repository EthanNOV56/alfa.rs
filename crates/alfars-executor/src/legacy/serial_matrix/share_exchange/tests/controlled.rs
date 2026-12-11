//! Reuse the genuine official-event/Data fixtures from the enclosing module.
use super::*;
use crate::legacy::serial_matrix::{
    ControlledChunkBudget, ControlledChunkInput, ControlledMatrixSession,
};

const OWNER: &str = "controlled-exchange-real-fixture.v1";

fn keys(f: &Fixture) -> Vec<u64> {
    f.symbols
        .iter()
        .map(|s| alfars_data::storage::sources::stable_instrument_id(s).as_u64())
        .collect()
}
fn target(f: &Fixture, row: usize) -> Vec<f64> {
    let mut w = vec![0.0; f.symbols.len()];
    let before_trade = f
        .source
        .terms()
        .iter()
        .any(|t| t.predecessor == f.symbols[f.old] && t.rights_from.is_some());
    let selected = if row < f.conversion || (row == f.conversion && !before_trade) {
        f.old
    } else {
        f.symbols.iter().position(|s| s == "000001.SZ").unwrap()
    };
    w[selected] = 1.0;
    if before_trade && selected == f.old {
        w[f.old] = 0.5;
        w[f.new] = 0.5;
    }
    w
}
fn budget() -> ControlledChunkBudget {
    ControlledChunkBudget {
        available_bytes: BUDGET as usize,
        callback_workspace_bytes: 1024 * 1024,
    }
}
fn run(f: &Fixture, decisions: usize, retry: bool) -> serde_json::Value {
    let axis = keys(f);
    let m = axis.len();
    let n = f.dates.len();
    let costs = crate::FactorCostProfile::AlphaBaseline.resolve();
    let mut session = ControlledMatrixSession::with_share_exchange(
        &axis,
        &f.dates,
        OWNER,
        &f.symbols,
        &f.source,
        costs,
        BUDGET as usize,
    )
    .unwrap();
    let mut trace = crate::serial_matrix::ControlledMatrixTrace::default();
    let mut pnl = Vec::new();
    let mut ret = Vec::new();
    let mut turnover = Vec::new();
    let mut adjustments = Vec::new();
    let mut pending = Vec::new();
    let mut marks = Vec::new();
    let mut locks = Vec::new();
    let mut resolutions = Vec::new();
    let mut start = 0;
    while start < n - 1 {
        let end = (start + decisions + 1).min(n);
        let events = ShareExchangeKernelInputs {
            dates: &f.dates[start..end],
            symbols: &f.symbols,
            source: &f.source,
            share_scales: &f.scales[start * m..end * m],
            allocation_budget_bytes: BUDGET,
        };
        let input = ControlledChunkInput {
            dates: events.dates,
            asset_keys: &axis,
            price_owner: OWNER,
            close: &f.close[start * m..end * m],
            execution_price: &f.vwap[start * m..end * m],
            tradable_state: &f.states[start * m..end * m],
            share_exchange: Some(&events),
        };
        if retry && start <= f.conversion && end > f.conversion + 1 {
            let before = session.last_completed_row();
            let failure = session.run_chunk(input, budget(), &mut |row, _, _| {
                if row == end - 1 {
                    return Err(ExecError::Internal("intentional callback failure".into()));
                }
                Ok(target(f, row))
            });
            assert!(failure.is_err());
            assert_eq!(session.last_completed_row(), before);
        }
        let out = session
            .run_chunk(input, budget(), &mut |row, _, _| Ok(target(f, row)))
            .unwrap();
        let skip = usize::from(!out.includes_initial_anchor);
        trace.append_chunk(&out.trace, skip, m);
        pnl.extend_from_slice(&out.output.pnl[skip..]);
        ret.extend_from_slice(&out.output.ret[skip..]);
        turnover.extend_from_slice(&out.output.turnover[skip..]);
        let event = out.share_exchange.unwrap();
        adjustments.extend_from_slice(&event.position_adjustment[skip * m..]);
        pending.extend_from_slice(&event.pending_values[skip * m..]);
        marks.extend(event.pending_marks);
        for lock in event.released_locks {
            if skip != 0 && lock.row == start {
                continue;
            }
            locks.push(serde_json::json!({"event":lock.event,"row":lock.row,"successor":lock.successor,
                "quantity":lock.adjusted_quantity,"share_scale":lock.share_scale,"value":lock.carrying_value,
                "kind":lock.mark_kind,"source_row":lock.source_row,"before":lock.before_trading}));
        }
        resolutions = event.resolutions;
        start = end - 1;
    }
    let result = serde_json::json!({"trace":trace,"pnl":pnl,"ret":ret,"turnover":turnover,
        "adjustments":adjustments,"pending":pending,"marks":marks,"locks":locks,"resolutions":resolutions});
    assert_eq!(result["resolutions"].as_array().unwrap().len(), 1);
    let positions = result["trace"]["positions"].as_array().unwrap();
    let deltas = result["trace"]["deltas"].as_array().unwrap();
    if f.source.schema_version() == 1 {
        assert_eq!(deltas[f.availability * m + f.new].as_f64(), Some(0.0));
        assert!(positions[f.availability * m + f.new].as_f64().unwrap() > 0.0);
        assert!(deltas[(f.availability + 1) * m + f.new].as_f64().unwrap() < 0.0);
    }
    result
}
fn reference(f: &Fixture, result: &serde_json::Value, name: &str) {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join(".artifacts/verification/controlled-exchange-continuation");
    std::fs::create_dir_all(&dir).unwrap();
    let owner = serde_json::json!({"symbols":f.symbols,"dates":f.dates.iter().map(|d|d.days()).collect::<Vec<_>>(),
        "close":f.close,"execution":f.vwap,"scales":f.scales,"states":f.states,
        "cost":crate::FactorCostProfile::AlphaBaseline.resolve(),"result":result});
    let path = dir.join(format!("{name}.json"));
    std::fs::write(&path, serde_json::to_vec(&owner).unwrap()).unwrap();
    let python = std::env::var_os("ALFARS_REFERENCE_PYTHON")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            root.join(if cfg!(windows) {
                ".venv/Scripts/python.exe"
            } else {
                ".venv/bin/python"
            })
        });
    let output = std::process::Command::new(python)
        .arg(root.join("tests/oracles/controlled_exchange_reference.py"))
        .arg(path)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    eprintln!(
        "CONTROLLED_EXCHANGE_REFERENCE {}",
        String::from_utf8_lossy(&output.stdout)
    );
}
#[test]
fn controlled_exchange_hongyuan_real() {
    let f = hongyuan();
    let whole = run(f, f.dates.len() - 1, false);
    for count in [1, 7, 32] {
        assert_eq!(run(f, count, false), whole);
    }
    assert_eq!(run(f, f.dates.len() - 1, true), whole);
    reference(f, &whole, "hongyuan");
}
#[test]
fn controlled_exchange_merchants_real() {
    let f = merchants();
    let whole = run(f, f.dates.len() - 1, false);
    assert_eq!(run(f, 32, false), whole);
    reference(f, &whole, "merchants");
}
#[test]
fn controlled_exchange_rights_real() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let config =
        alfars_data::load_config(root.join("assets/rules/share-exchange/catalog-v2.toml")).unwrap();
    let env = alfars_data::assemble(&config).unwrap();
    let source = env
        .share_exchange_snapshot(
            "cn_public_share_exchange_v2",
            &VisibilityCtx::Research(ResearchCtx::new(
                ResearchCutoff::Instant(
                    Timestamp::from_civil_utc(2026, 10, 2, 0, 0, 0, 0).unwrap(),
                ),
                1,
            )),
            BUDGET as usize,
        )
        .unwrap();
    let f = fixture_with_source(
        source,
        "cnr-2015",
        Date::from_civil(2015, 5, 4).unwrap(),
        Date::from_civil(2015, 6, 10).unwrap(),
    );
    let whole = run(&f, f.dates.len() - 1, false);
    for count in [1, 7] {
        assert_eq!(run(&f, count, false), whole);
    }
    assert_eq!(run(&f, f.dates.len() - 1, true), whole);
    reference(&f, &whole, "cnr");
}
#[test]
fn controlled_exchange_chunk_rejections_real() {
    let f = hongyuan();
    let axis = keys(f);
    let m = axis.len();
    let mut session = ControlledMatrixSession::with_share_exchange(
        &axis,
        &f.dates,
        OWNER,
        &f.symbols,
        &f.source,
        crate::FactorCostProfile::AlphaBaseline.resolve(),
        BUDGET as usize,
    )
    .unwrap();
    let events = f.input(3);
    let input = ControlledChunkInput {
        dates: events.dates,
        asset_keys: &axis,
        price_owner: OWNER,
        close: &f.close[..3 * m],
        execution_price: &f.vwap[..3 * m],
        tradable_state: &f.states[..3 * m],
        share_exchange: Some(&events),
    };
    for bad in [
        ControlledChunkInput {
            price_owner: "changed",
            ..input
        },
        ControlledChunkInput {
            share_exchange: None,
            ..input
        },
    ] {
        assert!(
            session
                .run_chunk(bad, budget(), &mut |_, _, _| panic!("before callback"))
                .is_err()
        );
        assert_eq!(session.last_completed_row(), None);
    }
    assert!(
        session
            .run_chunk(
                input,
                ControlledChunkBudget {
                    available_bytes: 1,
                    callback_workspace_bytes: 0
                },
                &mut |_, _, _| panic!("before callback")
            )
            .is_err()
    );
    let short_grant = ShareExchangeKernelInputs {
        allocation_budget_bytes: 1,
        ..events
    };
    assert!(
        session
            .run_chunk(
                ControlledChunkInput {
                    share_exchange: Some(&short_grant),
                    ..input
                },
                budget(),
                &mut |_, _, _| panic!("event grant before callback")
            )
            .is_err()
    );
    let short_scale = ShareExchangeKernelInputs {
        share_scales: &[],
        ..events
    };
    assert!(
        session
            .run_chunk(
                ControlledChunkInput {
                    share_exchange: Some(&short_scale),
                    ..input
                },
                budget(),
                &mut |_, _, _| panic!("shape before callback")
            )
            .is_err()
    );
    // Corrupted copies are rejection probes, not invented market witnesses.
    let mut broken_close = input.close.to_vec();
    broken_close[f.old] = f64::NAN;
    assert!(
        session
            .run_chunk(
                ControlledChunkInput {
                    close: &broken_close,
                    ..input
                },
                budget(),
                &mut |r, _, _| Ok(target(f, r))
            )
            .is_err()
    );
    let mut broken_execution = input.execution_price.to_vec();
    broken_execution[m + f.old] = f64::NAN;
    assert!(
        session
            .run_chunk(
                ControlledChunkInput {
                    execution_price: &broken_execution,
                    ..input
                },
                budget(),
                &mut |r, _, _| Ok(target(f, r))
            )
            .is_err()
    );
    let mut broken_state = input.tradable_state.to_vec();
    broken_state[m + f.new] = TradableState::Suspended;
    assert!(!input.close[f.new].is_finite());
    let error = session
        .run_chunk(
            ControlledChunkInput {
                tradable_state: &broken_state,
                ..input
            },
            budget(),
            &mut |_, _, _| {
                let mut w = vec![0.0; m];
                w[f.new] = 1.0;
                Ok(w)
            },
        )
        .err()
        .unwrap();
    assert!(error.to_string().contains("prior sizing observation"));
    assert_eq!(session.last_completed_row(), None);
    session
        .run_chunk(input, budget(), &mut |r, _, _| Ok(target(f, r)))
        .unwrap();
    let mut scales = f.scales[2 * m..4 * m].to_vec();
    scales[f.old] *= 2.0;
    let changed = ShareExchangeKernelInputs {
        dates: &f.dates[2..4],
        symbols: &f.symbols,
        source: &f.source,
        share_scales: &scales,
        allocation_budget_bytes: BUDGET,
    };
    let input = ControlledChunkInput {
        dates: changed.dates,
        close: &f.close[2 * m..4 * m],
        execution_price: &f.vwap[2 * m..4 * m],
        tradable_state: &f.states[2 * m..4 * m],
        share_exchange: Some(&changed),
        ..input
    };
    assert!(
        session
            .run_chunk(input, budget(), &mut |_, _, _| panic!(
                "changed overlap before callback"
            ))
            .is_err()
    );
    assert_eq!(session.last_completed_row(), Some(2));
}

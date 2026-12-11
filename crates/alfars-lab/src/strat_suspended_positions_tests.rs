//! Retained genuine native score/state packets; no fabricated market observations.
use super::*;

#[test]
#[ignore = "requires retained genuine CR167 three-method replay packets"]
fn strat_suspended_positions_real() {
    use alfars_executor::MatrixCostDecl;
    use alfars_executor::legacy::serial_matrix::serial_matrix_signed_factor;
    use std::process::Command;
    let root = std::path::PathBuf::from(std::env::var_os("ALFARS_TEST_FULL_REPLAY_DIR").unwrap());
    let output = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(".artifacts/verification/full-period-opt-consumer/suspension-selection");
    std::fs::create_dir_all(&output).unwrap();
    for method in ["lightgbm", "equal_zscore", "positive_pearson_ic"] {
        let source = root.join(format!("{method}-full-inputs.json"));
        let packet: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&source).unwrap()).unwrap();
        assert!(packet["resolutions"].as_array().unwrap().is_empty());
        assert!(packet["pending_marks"].as_array().unwrap().is_empty());
        let n = packet["dates"].as_array().unwrap().len();
        let m = packet["symbols"].as_array().unwrap().len();
        let floats = |name: &str| {
            packet[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap_or(f64::NAN))
                .collect::<Vec<_>>()
        };
        let close = floats("close");
        let vwap = floats("vwap");
        let scores: Vec<_> = packet["scores"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64())
            .collect();
        let states: Vec<TradableState> = serde_json::from_value(packet["states"].clone()).unwrap();
        assert_eq!(scores.len(), n * m);
        let mut weights = vec![0.0; n * m];
        let mut rows = vec![WeightRowState::NoExecution(NoExecutionReason::FormationWarmup); n];
        rows[0] = WeightRowState::NoExecution(NoExecutionReason::UpstreamLag);
        let mut active = false;
        let mut excluded = Vec::new();
        for t in 1..n {
            let s = &states[t * m..(t + 1) * m];
            let values = &scores[t * m..(t + 1) * m];
            let Some(converted) = tradable_qcut2weight(values, s, 5, t).unwrap() else {
                assert!(!active, "genuine formation lost a bin on row {t}");
                continue;
            };
            active = true;
            rows[t] = WeightRowState::Active;
            weights[t * m..(t + 1) * m].copy_from_slice(&converted);
            if !s.contains(&TradableState::Suspended) {
                assert_eq!(Some(converted), qcut2weight(values, 5, t).unwrap());
            }
            for i in 0..m {
                if s[i] == TradableState::Suspended {
                    assert_eq!(weights[t * m + i], 0.0);
                    excluded.push(serde_json::json!({"date":packet["dates"][t],"symbol":packet["symbols"][i]}));
                }
            }
        }
        assert!(!excluded.is_empty());
        let cost: MatrixCostDecl = serde_json::from_value(packet["cost"].clone()).unwrap();
        let booksize = packet["booksize"].as_f64().unwrap();
        let result = serial_matrix_signed_factor(
            &weights,
            &rows,
            &close,
            &vwap,
            &states,
            n,
            m,
            &cost,
            FixedBooksizeAdditive { booksize },
        )
        .unwrap();
        let mut held = 0;
        for t in 1..n {
            for i in 0..m {
                let k = t * m + i;
                if states[k] == TradableState::Suspended {
                    assert_eq!(result.executed_delta[k], 0.0);
                    assert_eq!(result.ending_position[k], result.ending_position[k - m]);
                    held += usize::from(result.ending_position[k] != 0.0);
                }
            }
        }
        assert!(
            held > 0,
            "genuine replay must witness blocked held positions"
        );
        let destination = output.join(format!("{method}.json"));
        serde_json::to_writer(std::fs::File::create(&destination).unwrap(), &serde_json::json!({
            "weights":weights,"positions":result.ending_position,"delta":result.executed_delta,
            "nav":result.normalized_wealth,"gross_pnl":result.gross_pnl,"net_pnl":result.net_pnl,
            "excluded":excluded,"blocked_held_cells":held,
        })).unwrap();
        let python = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(if cfg!(windows) {
            ".venv/Scripts/python.exe"
        } else {
            ".venv/bin/python"
        });
        let checked = Command::new(python)
            .arg("tests/oracles/suspended_positions_reference.py")
            .arg(&source)
            .arg(&destination)
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .output()
            .unwrap();
        assert!(
            checked.status.success(),
            "{}",
            String::from_utf8_lossy(&checked.stderr)
        );
        print!("{}", String::from_utf8_lossy(&checked.stdout));
    }
}

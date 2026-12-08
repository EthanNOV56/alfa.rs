//! Authentic returns, sklearn estimator and independently expanded quadratics.
use super::*;
use std::io::Write;
use std::process::{Command, Stdio};

const CAP: usize = 8 * 1024 * 1024 * 1024;

#[test]
fn risk_compact_ledoit_wolf_real_reference() {
    let data = alfars_data::legacy::research::daily_styles::tests::real_input();
    let full = data.daily_returns(2, 2, CAP).unwrap();
    let one = data
        .daily_returns_for_assets(&full.asset_keys()[..1], 2, 2, CAP)
        .unwrap();
    let suspended = alfars_data::legacy::research::daily_styles::tests::suspension_input();
    let support = RiskService::new()
        .pure_style_portfolios_with_pins(
            suspended,
            &crate::DailyStyleDeclaration {
                verified_suspensions: true,
                ..Default::default()
            },
            CAP,
        )
        .unwrap();
    let keys = support.supported_exposures().unwrap();
    let long = suspended
        .daily_returns_for_assets(keys.asset_keys(), 60, 60, CAP)
        .unwrap();
    let mut records = Vec::new();
    for input in [&one, &full, &long] {
        let declaration = LedoitWolfDeclaration {
            lookback_sessions: input.lookback_sessions(),
            minimum_observations: input.minimum_observations(),
        };
        let risk = RiskService::new();
        let mut owner = risk
            .compact_ledoit_wolf_covariance(&declaration, input, input.rebalance_at(), CAP)
            .unwrap();
        let dense = risk
            .ledoit_wolf_covariance(&declaration, input, input.rebalance_at())
            .unwrap();
        assert_eq!(owner.asset_keys(), input.asset_keys());
        assert_eq!(owner.at(), input.rebalance_at());
        assert_eq!(owner.input_fingerprint(), input.fingerprint());
        assert_ne!(owner.version(), dense.version);
        assert!((owner.shrinkage - dense.shrinkage).abs() <= 1e-10);
        let n = owner.asset_keys().len();
        // Expansion is confined to this small, explicitly budgeted oracle.
        assert!(n * n * 8 + owner.logical_owner_bytes().unwrap() < CAP);
        let expanded: Vec<_> = (0..n)
            .flat_map(|i| {
                let owner = &owner;
                (0..n).map(move |j| {
                    owner.scale()
                        * owner
                            .centered
                            .chunks_exact(n)
                            .map(|r| r[i] * r[j])
                            .sum::<f64>()
                        + if i == j { owner.diagonal() } else { 0.0 }
                })
            })
            .collect();
        for (a, b) in expanded.iter().zip(&dense.covariance.data) {
            assert!((a - b).abs() <= 1e-10);
        }
        // A genuine return row supplies the quadratic vector, not fake observations.
        let vector = &input.values()[..n];
        let request = serde_json::json!({"values":input.values(),"cols":n,
            "rows":owner.rows(),"covariance":expanded,"shrinkage":owner.shrinkage,
            "vector":vector,"quadratic":owner.quadratic(vector).unwrap()});
        let script = r#"
import json, sys
import numpy as np
from sklearn.covariance import LedoitWolf
p=json.load(sys.stdin)
x=np.asarray(p['values']).reshape(p['rows'],p['cols'])
fit=LedoitWolf().fit(x)
c=np.asarray(p['covariance']).reshape(p['cols'],p['cols'])
np.testing.assert_allclose(c,fit.covariance_,rtol=0,atol=1e-10)
assert abs(p['shrinkage']-float(fit.shrinkage_)) <= 1e-10
v=np.asarray(p['vector'])
assert abs(p['quadratic']-float(v@fit.covariance_@v)) <= 1e-10
json.dump({'rows':p['rows'],'assets':p['cols'],'covariance_max_error':float(np.max(np.abs(c-fit.covariance_))),'shrinkage':float(fit.shrinkage_)},sys.stdout)
"#;
        let mut process = Command::new(std::env::var("PYO3_PYTHON").unwrap())
            .args(["-c", script])
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        process
            .stdin
            .take()
            .unwrap()
            .write_all(&serde_json::to_vec(&request).unwrap())
            .unwrap();
        let result = process.wait_with_output().unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        records.push(serde_json::json!({"reference":serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap(),
            "returns":input.fingerprint(),"compact":owner.version(),"dense":dense.version,
            "owner_bytes":owner.logical_owner_bytes().unwrap()}));
        assert!(
            risk.compact_ledoit_wolf_covariance(&declaration, input, input.rebalance_at(), 1)
                .is_err()
        );
        let bad_time = Timestamp::from_micros(input.rebalance_at().micros() + 1);
        assert!(
            risk.compact_ledoit_wolf_covariance(&declaration, input, bad_time, CAP)
                .is_err()
        );
        let old = owner.centered[0];
        owner.centered[0] = f64::NAN;
        assert!(owner.validate_owner().is_err());
        owner.centered[0] = old;
        owner.rows += 1;
        assert!(owner.validate_owner().is_err());
        owner.rows -= 1;
        owner.version.push('x');
        assert!(owner.validate_owner().is_err());
    }
    let folder = std::path::Path::new(".artifacts/verification/compact-controlled-risk");
    std::fs::create_dir_all(folder).unwrap();
    std::fs::write(
        folder.join("risk-real-reference.json"),
        serde_json::to_vec_pretty(&records).unwrap(),
    )
    .unwrap();
    println!("{}", serde_json::to_string(&records).unwrap());
}

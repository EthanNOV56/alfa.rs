//! Active offline unit tests for `alfars-strat` contracts, preview synthesis,
//! SHA-256 parity, and bounded JSON decoding (ADR-011 Stage 1b — zero L1 deps).

use std::path::Path;

use crate::legacy::factor_warehouse::{
    AdjustmentTrigger, BuiltinMethod, BuiltinPayload, LegacyStratContract, MissingAction,
    MissingHandling, ModelHyperparams, OwnerFactorPanel, StratCommonLabel, StratLabelEvidenceView,
    StratOwnerSynthesisRecord, SynthesisMethod, SynthesisParamVersionId, WeightAdjustmentRecord,
    WeightVersion, synthesize_owner_builtin,
};
use crate::{
    FactorPanelView, MissingPolicy, PreviewMethod, StratError, StratStage, preview, preview_ext,
};
use alfars_contracts::alpha::signal::{MappingShape, SignConvention, SignalMapping};
use alfars_contracts::domain_ids::audit::{ApprovalId, DecisionEventId};
use alfars_contracts::domain_ids::expr::{FactorId, FactorReleaseId};
use alfars_contracts::domain_ids::strat_risk::SamplingSemantics;
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::{Date, DateRange, Timestamp, TradingDate};

fn dates(n: usize) -> Vec<TradingDate> {
    (0..n).map(|i| TradingDate::from_days(i as u64)).collect()
}

fn instruments(n: usize) -> Vec<InstrumentId> {
    (0..n).map(|i| InstrumentId::new(i as u64)).collect()
}

struct OwnedPanel {
    dates: Vec<TradingDate>,
    instruments: Vec<InstrumentId>,
    values: Vec<Option<f64>>,
    missing: Vec<Option<MissingReason>>,
}

impl OwnedPanel {
    fn new(
        rows: usize,
        assets: usize,
        values: Vec<Option<f64>>,
        missing: Vec<Option<MissingReason>>,
    ) -> Self {
        Self {
            dates: dates(rows),
            instruments: instruments(assets),
            values,
            missing,
        }
    }

    fn view(&self) -> FactorPanelView<'_> {
        FactorPanelView {
            dates: &self.dates,
            instruments: &self.instruments,
            values: &self.values,
            missing: &self.missing,
        }
    }
}

fn contract(method: BuiltinMethod) -> LegacyStratContract {
    LegacyStratContract::new(
        SynthesisMethod::Builtin(method),
        SignalMapping::new(
            MappingShape::Linear {
                slope: 1.0,
                intercept: 0.0,
            },
            None,
            SignConvention::AsIs,
        ),
        SamplingSemantics::FixedPointLatest,
        MissingHandling::new(
            MissingAction::Flat,
            MissingAction::Flat,
            MissingAction::Flat,
        ),
        "t",
    )
}

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn lane3_syn_strategy_config_serialization() {
    let methods = vec![
        BuiltinMethod::EqualWeight,
        BuiltinMethod::RankAverage,
        BuiltinMethod::ICWeighted {
            lookback_days: Some(60),
        },
        BuiltinMethod::InverseVolatility {
            lookback_days: 20,
            min_observations: 10,
            volatility_floor: 1e-6,
        },
    ];
    for m in methods {
        let json = serde_json::to_string(&m).unwrap();
        let back: BuiltinMethod = serde_json::from_str(&json).unwrap();
        assert_eq!(m, back, "roundtrip failed for {json}");
    }
    let mapping = SignalMapping::new(
        MappingShape::QuantileBuckets {
            breaks: vec![0.0, 0.5],
            positions: vec![-1.0, 1.0],
        },
        Some((-2.0, 2.0)),
        SignConvention::FlipFitted,
    );
    let j = serde_json::to_string(&mapping).unwrap();
    assert_eq!(mapping, serde_json::from_str(&j).unwrap());
    let sampling = SamplingSemantics::PreviousPeriodFrozen;
    assert_eq!(
        sampling,
        serde_json::from_str(&serde_json::to_string(&sampling).unwrap()).unwrap()
    );
    let missing = MissingHandling::new(
        MissingAction::Carry,
        MissingAction::Flat,
        MissingAction::Error,
    );
    assert_eq!(
        missing,
        serde_json::from_str(&serde_json::to_string(&missing).unwrap()).unwrap()
    );
    // Unknown & deleted dead variants rejected.
    assert!(serde_json::from_str::<BuiltinMethod>(r#"{"bogus":{}}"#).is_err());
    assert!(serde_json::from_str::<BuiltinMethod>(r#""signal_weighted""#).is_err());

    // WeightVersion & BuiltinPayload roundtrip.
    let mut weight_version = WeightVersion::new(
        SynthesisParamVersionId::new("w0"),
        vec![(FactorId::new(1), 0.5), (FactorId::new(2), 0.5)],
        WeightAdjustmentRecord::new(
            AdjustmentTrigger::Scheduled,
            "test",
            &ApprovalId::new(1),
            Timestamp::from_micros(0),
            None,
        ),
    );
    weight_version.builtin_payload = Some(BuiltinPayload::StateAware {
        centroids: vec![vec![0.0, 1.0, 0.5, 0.0]],
        state_ic: vec![vec![0.02], vec![0.03]],
    });
    let j = serde_json::to_string(&weight_version).unwrap();
    assert_eq!(weight_version, serde_json::from_str(&j).unwrap());
}

#[test]
fn strat_contract_fingerprint_deterministic() {
    let c1 = contract(BuiltinMethod::ICWeighted {
        lookback_days: None,
    });
    let c2 = contract(BuiltinMethod::ICWeighted {
        lookback_days: None,
    });
    assert_eq!(c1.fingerprint(), c2.fingerprint());
    let c3 = contract(BuiltinMethod::EqualWeight);
    assert_ne!(c1.fingerprint(), c3.fingerprint());
}

#[test]
fn strat_preview_equal_weight_and_rank_average_offline() {
    // 2 dates x 3 assets:
    // Date 0: f1 = [1, 2, 3], f2 = [10, None, 30]
    // Date 1: f1 = [5, None, None] (singleton -> RankAverage must emit NaN, singleton_zero=false)
    //         f2 = [2, 2, 4] (ties -> avg rank [0.25, 0.25, 1.0], centered [-0.25, -0.25, 0.5])
    let f1 = OwnedPanel::new(
        2,
        3,
        vec![Some(1.0), Some(2.0), Some(3.0), Some(5.0), None, None],
        vec![
            None,
            None,
            None,
            None,
            Some(MissingReason::NotTradable),
            Some(MissingReason::Missing),
        ],
    );
    let f2 = OwnedPanel::new(
        2,
        3,
        vec![
            Some(10.0),
            None,
            Some(30.0),
            Some(2.0),
            Some(2.0),
            Some(4.0),
        ],
        vec![None, Some(MissingReason::Missing), None, None, None, None],
    );
    let panels = [f1.view(), f2.view()];

    let eq = preview(PreviewMethod::EqualWeight, &panels, 1024 * 1024).unwrap();
    assert!(approx(eq.values[0], 5.5, 1e-12));
    assert!(approx(eq.values[1], 2.0, 1e-12));
    assert!(approx(eq.values[2], 16.5, 1e-12));
    assert!(approx(eq.values[3], 3.5, 1e-12));
    assert!(eq.values[4].is_nan());
    assert_eq!(eq.missing[4], Some(MissingReason::NotTradable));
    assert!(approx(eq.values[5], 4.0, 1e-12));

    let rk = preview(PreviewMethod::RankAverage, &panels, 1024 * 1024).unwrap();
    assert!(approx(rk.values[0], -0.5, 1e-12));
    assert!(approx(rk.values[1], 0.0, 1e-12));
    assert!(approx(rk.values[2], 0.5, 1e-12));
    assert!(approx(rk.values[3], -0.25, 1e-12));
    assert!(rk.values[4].is_nan());
    assert_eq!(rk.missing[4], Some(MissingReason::NotTradable));
    assert!(approx(rk.values[5], 0.5, 1e-12));

    // Singleton-only single panel under RankAverage must produce all-NaN (singleton_zero=false).
    let single = OwnedPanel::new(
        1,
        2,
        vec![Some(42.0), None],
        vec![None, Some(MissingReason::Missing)],
    );
    let single_rk = preview(PreviewMethod::RankAverage, &[single.view()], 1024 * 1024).unwrap();
    assert!(single_rk.values.iter().all(|v| v.is_nan()));
    assert_eq!(
        single_rk.missing,
        vec![Some(MissingReason::Missing), Some(MissingReason::Missing)]
    );
}

#[test]
fn strat_preview_ext_weights_mask_and_missing_policies_offline() {
    let f1 = OwnedPanel::new(
        1,
        3,
        vec![Some(1.0), Some(2.0), Some(3.0)],
        vec![None, None, None],
    );
    let f2 = OwnedPanel::new(
        1,
        3,
        vec![Some(10.0), None, Some(30.0)],
        vec![None, Some(MissingReason::Missing), None],
    );
    let panels = [f1.view(), f2.view()];
    let weights = [0.25, 0.75];

    let dropped = preview_ext(
        PreviewMethod::EqualWeight,
        &panels,
        Some(&weights),
        None,
        MissingPolicy::Drop,
        1024 * 1024,
    )
    .unwrap();
    assert!(approx(dropped.values[0], 0.25 * 1.0 + 0.75 * 10.0, 1e-12));
    assert!(dropped.values[1].is_nan());
    assert_eq!(dropped.missing[1], Some(MissingReason::Missing));
    assert!(approx(dropped.values[2], 0.25 * 3.0 + 0.75 * 30.0, 1e-12));

    let mask = [true, true, false];
    let zeroed = preview_ext(
        PreviewMethod::EqualWeight,
        &panels,
        Some(&weights),
        Some(&mask),
        MissingPolicy::Zero,
        1024 * 1024,
    )
    .unwrap();
    assert!(approx(zeroed.values[0], 7.75, 1e-12));
    assert!(approx(zeroed.values[1], 0.25 * 2.0, 1e-12));
    assert!(zeroed.values[2].is_nan());
    assert_eq!(zeroed.missing[2], Some(MissingReason::NotInUniverse));

    assert!(matches!(
        preview_ext(
            PreviewMethod::ZScoreAverage,
            &panels,
            None,
            None,
            MissingPolicy::Renormalize,
            1,
        ),
        Err(StratError::ResourceLimit {
            stage: StratStage::SignalAssembly,
            ..
        })
    ));
}

#[test]
fn strat_sha256_sink_parity_exact() {
    let governance = StratOwnerSynthesisRecord {
        input_snapshot_fingerprint: "a".repeat(64),
        ordered_release_decision_event_ids: vec![
            DecisionEventId::parse("1".repeat(64)).unwrap(),
            DecisionEventId::parse("2".repeat(64)).unwrap(),
        ],
        effective_date: TradingDate::from_days(4),
        supersedes: None,
        deterministic_fingerprint: String::new(),
    }
    .seal()
    .unwrap();
    assert_eq!(
        governance.deterministic_fingerprint,
        "47dd509b7354a0daa6a379ceda62f17f52cdef61968d3f1b3bfb123bf8a81b7b"
    );

    let d = (0..5).map(TradingDate::from_days).collect::<Vec<_>>();
    let inst = (1..=3).map(InstrumentId::new).collect::<Vec<_>>();
    let panels = [1u64, 2u64]
        .into_iter()
        .map(|id| OwnerFactorPanel {
            release_id: FactorReleaseId::parse(format!("{id}").repeat(64)).unwrap(),
            local_factor_id: FactorId::new(id),
            dates: d.clone(),
            instruments: inst.clone(),
            values: vec![Some(1.0); 15],
            missing: vec![None; 15],
        })
        .collect::<Vec<_>>();
    let vals = vec![Some(0.0); 15];
    let tags = vec![None; 15];
    let fp = "d".repeat(64);
    let label = StratCommonLabel::derive(
        vec!["a".repeat(64), "b".repeat(64)],
        &[
            StratLabelEvidenceView {
                panel_version_fingerprint: &fp,
                dates: &d,
                instruments: &inst,
                values: &vals,
                missing_reason_tags: &tags,
            },
            StratLabelEvidenceView {
                panel_version_fingerprint: &fp,
                dates: &d,
                instruments: &inst,
                values: &vals,
                missing_reason_tags: &tags,
            },
        ],
    )
    .unwrap();
    let (version, _signal) = synthesize_owner_builtin(
        &BuiltinMethod::EqualWeight,
        &panels,
        &label,
        DateRange::new(Date::from_days(0), Date::from_days(3)).unwrap(),
        DateRange::new(Date::from_days(4), Date::from_days(4)).unwrap(),
        governance,
    )
    .unwrap();
    assert_eq!(
        version.id.as_str(),
        "301f2a84c1506451efa8a5cd98d0495d3d03edffe2743c5f961ac08fb5e7a300"
    );
}

fn collect_rs_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn lane3_syn_model_python_reference_not_in_prod() {
    // I-17: production model path is Rust-only (no pyo3 / Py< tokens across all src/**/*.rs).
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&dir, &mut files);
    assert!(!files.is_empty());
    let mut hits = Vec::new();
    for path in files {
        if path.file_name().is_some_and(|n| n == "tests.rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        for (i, line) in text.lines().enumerate() {
            if line.contains("pyo3") || line.contains("Py<") {
                hits.push(format!("{}:{}", path.display(), i + 1));
            }
        }
    }
    assert!(hits.is_empty(), "python refs in strat src: {hits:?}");
}

#[cfg(test)]
mod relocated_resource_model_json_tests {
    use super::ModelHyperparams;
    use alfars_core::codec::json::{JsonError, JsonLimits, deserialize_json_bounded};

    #[test]
    fn bounded_model_json_enforces_size_depth_and_duplicate_keys() {
        let input = br#"{"root":[{}, {"nested":{}}]}"#;
        let decoded: ModelHyperparams = deserialize_json_bounded(input, JsonLimits::new(1024, 16))
            .expect("bounded model JSON value");
        assert_eq!(
            decoded
                .get("root")
                .and_then(serde_json::Value::as_array)
                .map(Vec::len),
            Some(2)
        );
        assert!(matches!(
            deserialize_json_bounded::<ModelHyperparams>(
                input,
                JsonLimits::new(input.len() - 1, 16)
            ),
            Err(JsonError::InputTooLarge { .. })
        ));
        assert!(matches!(
            deserialize_json_bounded::<ModelHyperparams>(input, JsonLimits::new(1024, 2)),
            Err(JsonError::DepthLimitExceeded { limit: 2 })
        ));
        assert!(matches!(
            deserialize_json_bounded::<ModelHyperparams>(
                br#"{"a":1,"a":2}"#,
                JsonLimits::new(1024, 16)
            ),
            Err(JsonError::DuplicateKey { key }) if key == "a"
        ));
    }
}

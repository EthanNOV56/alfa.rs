//! Active offline unit tests for `alfars-strat` preview synthesis and
//! Rust-only source hygiene (ADR-011 — zero L1 deps).

use std::path::Path;

use crate::{
    FactorPanelView, MissingPolicy, PreviewMethod, StratError, StratStage, preview, preview_ext,
};
use alfars_contracts::market::missing::MissingReason;
use alfars_core::ids::InstrumentId;
use alfars_core::time::TradingDate;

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

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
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

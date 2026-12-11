//! Optimizer declaration & signal assembly micro-benchmark using a
//! deterministic synthetic fixture (or external Parquet via `ALFARS_BENCH_DATA`).

use std::fs::File;
use std::path::PathBuf;

use alfars::book::legacy::optimizer::{
    CovTreatment, ObjectiveForm, ObjectiveFunction, ObjectiveParam, ObjectiveParamKey, Optimizer,
    ParamClass, Regularization, RelaxLadder, SolverDecl,
};
use alfars::book::{RelaxCategory, RelaxStep};
use alfars::time::{Clock, SystemClock, TradingDate};
use alfars_contracts::alpha::signal::{
    InfoSet, Signal, SignalCtx, SignalError, SignalHealth, SignalValues,
};
use alfars_core::ids::InstrumentId;
use criterion::{Criterion, criterion_group, criterion_main};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;

fn as_f64(v: &Field) -> Option<f64> {
    match v {
        Field::Double(d) => Some(*d),
        Field::Float(f) => Some(*f as f64),
        Field::Int(i) => Some(*i as f64),
        Field::Long(i) => Some(*i as f64),
        Field::Date(d) => Some(*d as f64),
        Field::TimestampMicros(t) => Some(*t as f64),
        Field::TimestampMillis(t) => Some(*t as f64),
        _ => None,
    }
}

struct BenchSignal {
    values: SignalValues,
}

impl Signal for BenchSignal {
    fn version(&self) -> String {
        "opt-bench-fixture.v1".into()
    }

    fn evaluate(&self, _ctx: &SignalCtx) -> Result<SignalValues, SignalError> {
        Ok(self.values.clone())
    }
    fn info_set(&self) -> InfoSet {
        InfoSet::All
    }
    fn health(&self) -> SignalHealth {
        SignalHealth::new(Some(SystemClock::new().now()), 0.0)
    }
}

fn load_signal() -> BenchSignal {
    let mut prices = Vec::new();
    let mut dates = Vec::new();
    if let Ok(path) = std::env::var("ALFARS_BENCH_DATA")
        && let Ok(file) = File::open(PathBuf::from(path))
        && let Ok(reader) = SerializedFileReader::new(file)
        && let Ok(iter) = reader.get_row_iter(None)
    {
        for row in iter.filter_map(|r| r.ok()).take(250) {
            let cols: Vec<f64> = row
                .get_column_iter()
                .filter_map(|(_, v)| as_f64(v))
                .collect();
            if let Some(p) = cols.get(1).copied() {
                prices.push(p);
                dates.push(TradingDate::from_days((cols[0] as u64) / 86_400_000_000));
            }
        }
    }
    if prices.len() < 3 {
        prices.clear();
        dates.clear();
        for i in 0..250u64 {
            dates.push(TradingDate::from_days(19_723 + i));
            prices.push(10.0 + ((i as f64) * 0.07).sin());
        }
    }
    let instruments = vec![InstrumentId::new(0)];
    let missing = vec![None; prices.len()];
    let values = SignalValues::new(dates, instruments, prices, missing).expect("signal values");
    BenchSignal { values }
}

fn objective() -> ObjectiveFunction {
    ObjectiveFunction {
        form: ObjectiveForm::MeanVariance,
        params: vec![ObjectiveParam {
            key: ObjectiveParamKey::RiskAversion,
            semantics: "risk aversion".into(),
            value: 1.0,
            range: (0.0, 10.0),
            calibration_basis: None,
            class: ParamClass::Strategy,
        }],
    }
}

fn solver() -> SolverDecl {
    SolverDecl {
        tolerance: 1e-9,
        max_iterations: 100,
        covariance_treatment: CovTreatment::Shared,
        regularization: Regularization { l1: 0.0, l2: 0.0 },
    }
}

fn ladder() -> RelaxLadder {
    RelaxLadder {
        steps: vec![RelaxStep {
            category: RelaxCategory::Turnover,
            upper_limit: 1.0,
            requires_approval: false,
        }],
        max_levels: 1,
    }
}

fn bench(c: &mut Criterion) {
    let signal = load_signal();
    signal
        .evaluate(&SignalCtx::new(SystemClock::new().now()))
        .expect("fixture signal evaluation");
    let mut group = c.benchmark_group("opt_solve");
    group.bench_function("signal_eval_and_declare", |b| {
        b.iter(|| {
            let values = signal
                .evaluate(&SignalCtx::new(SystemClock::new().now()))
                .expect("signal");
            let mut opt = Optimizer::new();
            opt.declare_objective(&objective()).expect("objective");
            opt.declare_solver(&solver()).expect("solver");
            opt.declare_relax_ladder(&ladder()).expect("ladder");
            std::hint::black_box(values.rows.len());
        })
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

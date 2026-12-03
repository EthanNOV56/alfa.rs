//! Expression compiler micro-benchmark: parse, canonicalize, and type-check
//! public benchmark factor formulas (or newline-delimited formulas via
//! `ALFARS_BENCH_DATA`).

use std::path::PathBuf;

use alfars::expr::{OperatorRegistry, parse_checked_expression};
use criterion::{Criterion, criterion_group, criterion_main};

const DEFAULT_PUBLIC_FORMULAS: &[&str] = &[
    "cs_zscore(ts_delta(close, 20) / ts_delay(close, 20))",
    "cs_zscore(-(ts_delta(close, 5) / ts_delay(close, 5)))",
    "cs_zscore(-ts_std(ts_delta(close, 1) / ts_delay(close, 1), 20))",
    "cs_zscore(-ts_corr(close, volume, 10))",
    "cs_rank(ts_decay_linear(ts_corr(open, volume, 10), 6))",
    "cs_zscore((close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20)))",
    "cs_demean(ts_mean(close, 5) / ts_mean(close, 20) - 1)",
    "cs_rank(ts_std(volume, 10) / ts_mean(volume, 20))",
];

fn corpus_formulas() -> Vec<String> {
    if let Ok(path) = std::env::var("ALFARS_BENCH_DATA")
        && let Ok(text) = std::fs::read_to_string(PathBuf::from(path))
    {
        let out: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(str::to_string)
            .collect();
        if !out.is_empty() {
            return out;
        }
    }
    DEFAULT_PUBLIC_FORMULAS
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn bench(c: &mut Criterion) {
    let registry = OperatorRegistry::platform();
    let formulas = corpus_formulas();
    let mut group = c.benchmark_group("expr_eval");
    group.bench_function("parse_canonical_check", |b| {
        b.iter(|| {
            let mut parsed = 0usize;
            for f in &formulas {
                if let Ok(expr) = parse_checked_expression(f, &registry) {
                    let _ = expr.key();
                    parsed += 1;
                }
            }
            std::hint::black_box(parsed);
        })
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

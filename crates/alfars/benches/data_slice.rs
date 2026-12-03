//! Data slice micro-benchmark: window filtering over a deterministic synthetic
//! tick stream (or an external Parquet file via `ALFARS_BENCH_DATA`).

use std::fs::File;
use std::path::PathBuf;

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

fn load_rows() -> Vec<Vec<f64>> {
    if let Ok(path) = std::env::var("ALFARS_BENCH_DATA")
        && let Ok(file) = File::open(PathBuf::from(path))
        && let Ok(reader) = SerializedFileReader::new(file)
        && let Ok(iter) = reader.get_row_iter(None)
    {
        let rows: Vec<Vec<f64>> = iter
            .filter_map(|row| row.ok())
            .map(|row| {
                row.get_column_iter()
                    .filter_map(|(_, v)| as_f64(v))
                    .collect::<Vec<_>>()
            })
            .collect();
        if !rows.is_empty() {
            return rows;
        }
    }
    // Deterministic synthetic fixture (10,000 synthetic tick rows)
    (0..10_000usize)
        .map(|i| {
            vec![
                1_700_000_000_000.0 + (i as f64) * 500.0,
                10.0 + (i % 97) as f64 * 0.01,
            ]
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let rows = load_rows();
    let mut group = c.benchmark_group("data_slice");
    group.bench_function("tick_window_slice", |b| {
        b.iter(|| {
            let pivot = rows.len() / 2;
            let cutoff = rows[pivot].first().copied().unwrap_or(0.0);
            let n = rows
                .iter()
                .filter(|r| r.first().map(|v| *v >= cutoff).unwrap_or(false))
                .count();
            std::hint::black_box(n);
        })
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

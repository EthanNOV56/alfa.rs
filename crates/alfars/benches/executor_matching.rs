//! Executor matching surface micro-benchmark (`MatchingDecl` / `BarPathDecl`).

use alfars::executor::legacy::matching::{BarPathDecl, BarSegment, MatchingDecl};
use criterion::{Criterion, criterion_group, criterion_main};

fn bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("executor_matching");
    group.bench_function("matching_decl_bar_surface", |b| {
        b.iter(|| {
            let decl = MatchingDecl::default_bar();
            let path = BarPathDecl::DeclaredPath {
                segments: vec![BarSegment {
                    start: 10.0,
                    end: 10.2,
                }],
            };
            let _ = (std::hint::black_box(&decl), std::hint::black_box(&path));
        })
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

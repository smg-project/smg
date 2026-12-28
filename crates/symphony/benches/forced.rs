//! A bench target of its own, as the gated `throughput` rows depend on that binary's set of callers
//! for how the hot path is inlined. Run: `cargo bench -p smg-symphony --bench forced`.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use symphony::{formats::Table, ForcedCall};

const SUBJECTS: &[Table] = &[Table::Qwen3, Table::Llama4];

fn variant(c: &mut Criterion) {
    let mut group = c.benchmark_group("setup");
    for table in SUBJECTS {
        let format = table.format();
        group.bench_function(BenchmarkId::new("forced_variant", table.name()), |b| {
            b.iter(|| black_box(format.clone().with_forced_call(ForcedCall::Arguments)));
        });
    }
    group.finish();
}

criterion_group!(benches, variant);
criterion_main!(benches);

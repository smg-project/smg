//! What reading DeepSeek V4.1's tags by their tokens adds to a reply. A bench target of its own, as
//! `grammar` is. Run: `cargo bench -p smg-symphony --bench quoting`.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use quoting::{at_tokens, quoting};
use symphony::formats::deepseek_v4_1::TAG_TOKENS;

#[path = "../tests/common/quoting.rs"]
mod quoting;

const REPLY: &str = concat!(
    "The user wants the weather and a drink.</think>\n\nLet me check both.",
    "<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"get_weather\">\n",
    "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls>"
);

fn mark(c: &mut Criterion) {
    let pieces = at_tokens(TAG_TOKENS, REPLY);
    let mut group = c.benchmark_group("quoting");
    group.throughput(Throughput::Bytes(REPLY.len() as u64));
    for (name, written) in [("tokens", true), ("spelled", false)] {
        group.bench_function(name, |b| {
            b.iter(|| quoting(TAG_TOKENS, black_box(&pieces), |_| written));
        });
    }
    group.finish();
}

criterion_group!(benches, mark);
criterion_main!(benches);

//! A chat stream with stop strings on a model that thinks, per token, over a scripted engine
//! stream: what holding the request's stop strings out of the thought costs beside the same
//! stream with no stop string.
#![expect(
    clippy::expect_used,
    reason = "a benchmark: its own plumbing fails loudly"
)]

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use smg::routers::grpc::{StoppedChat, StreamBench};

#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
mod allocator {
    use smg::observability::metrics::SERVER_MALLOC_CONF;
    use tikv_jemallocator::Jemalloc;

    #[expect(
        unsafe_code,
        reason = "jemalloc reads its options from this exported symbol, as src/main.rs exports it"
    )]
    #[export_name = "_rjem_malloc_conf"]
    pub static MALLOC_CONF: &[u8; 100] = SERVER_MALLOC_CONF;

    #[global_allocator]
    static GLOBAL_ALLOCATOR: Jemalloc = Jemalloc;
}

const CHARACTERS: usize = 300;

const AGENT_STOPS: &[&str] = &["\n\n", "Observation:"];

/// No stop string; two an agent sends, rested in the thought and then (thinking switched off)
/// not; and one that begins as "the " does, so the reply's own text is held and released.
const STOPS: [(&str, &[&str], bool); 4] = [
    ("no_stops", &[], true),
    ("stops", AGENT_STOPS, true),
    ("stops_unrested", AGENT_STOPS, false),
    ("held_stop", &["the END"], true),
];

fn reply(thought: bool) -> String {
    const THOUGHT: &str = "<think>The question asks for a greeting; a short one will do.</think>";
    const SENTENCE: &str = "Hello! The gateway streams each token as the engine produces it. ";
    let thought = if thought { THOUGHT } else { "" };
    thought
        .chars()
        .chain(SENTENCE.chars().cycle())
        .take(CHARACTERS)
        .collect()
}

fn bench_streams(c: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let bench = runtime.block_on(StreamBench::start());
    let mut group = c.benchmark_group("stop_string_stream");
    for (shape, thought) in [("prose", false), ("thinking", true)] {
        for (name, stops, thinking) in STOPS {
            let chat = if thinking {
                StoppedChat::new(stops)
            } else {
                StoppedChat::without_thinking(stops)
            };
            assert_eq!(
                chat.rests(),
                thinking && !stops.is_empty(),
                "a thinking request with stop strings rests them in the thought"
            );
            let script = chat.script(&reply(thought));
            group.throughput(Throughput::Elements(
                u64::try_from(script.tokens() + 1).unwrap_or(u64::MAX),
            ));
            // The first stream pays for what is built lazily.
            runtime.block_on(bench.chat_stopped(&chat, &script));
            group.bench_function(format!("{shape}/{name}"), |b| {
                b.iter(|| black_box(runtime.block_on(bench.chat_stopped(&chat, &script))));
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_streams);
criterion_main!(benches);

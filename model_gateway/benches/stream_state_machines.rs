#![expect(
    clippy::expect_used,
    clippy::print_stdout,
    reason = "a benchmark: its own plumbing fails loudly and its figures go to stdout"
)]

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use smg::routers::grpc::{EngineScript, StreamBench};

const TOKENS: usize = 300;

type Row<'a> = (
    &'a str,
    &'a EngineScript,
    &'a dyn Fn(&EngineScript) -> usize,
);

#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
mod counting {
    use std::{
        alloc::{GlobalAlloc, Layout},
        sync::atomic::{AtomicU64, Ordering},
    };

    use smg::observability::metrics::SERVER_MALLOC_CONF;
    use tikv_jemallocator::Jemalloc;

    #[expect(
        unsafe_code,
        reason = "jemalloc reads its options from this exported symbol, as src/main.rs exports it"
    )]
    #[export_name = "_rjem_malloc_conf"]
    pub static MALLOC_CONF: &[u8; 100] = SERVER_MALLOC_CONF;

    /// Counts allocations and reallocations; frees are not counted.
    pub(super) static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

    struct CountingJemalloc;

    #[expect(
        unsafe_code,
        reason = "a global allocator implements the unsafe `GlobalAlloc`; every call goes to jemalloc unchanged, the count beside it"
    )]
    unsafe impl GlobalAlloc for CountingJemalloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            unsafe { Jemalloc.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { Jemalloc.dealloc(ptr, layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            unsafe { Jemalloc.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            unsafe { Jemalloc.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static GLOBAL_ALLOCATOR: CountingJemalloc = CountingJemalloc;
}

/// Allocations since the process started; zero where the counting allocator is not linked.
fn allocations() -> u64 {
    #[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
    {
        use std::sync::atomic::Ordering;
        counting::ALLOCATIONS.load(Ordering::Relaxed)
    }
    #[cfg(any(target_env = "msvc", target_env = "musl"))]
    {
        0
    }
}

fn thinking_text(tokens: usize) -> String {
    let mut text =
        String::from("<think>The question asks for a greeting; a short one will do.</think>");
    fill(&mut text, tokens)
}

fn prose_text(tokens: usize) -> String {
    fill(&mut String::new(), tokens)
}

fn fill(text: &mut String, tokens: usize) -> String {
    const SENTENCE: &str = "Hello! The gateway streams each token as the engine produces it. ";
    while text.chars().count() < tokens {
        text.push_str(SENTENCE);
    }
    text.chars().take(tokens).collect()
}

fn bench_streams(c: &mut Criterion) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let bench = runtime.block_on(StreamBench::start());
    let thinking = EngineScript::single_tokens(&thinking_text(TOKENS));
    let prose = EngineScript::single_tokens(&prose_text(TOKENS));
    let rows: [Row<'_>; 4] = [
        ("chat_symphony", &thinking, &|script| {
            runtime.block_on(bench.chat_symphony(script))
        }),
        ("completion", &prose, &|script| {
            runtime.block_on(bench.completion(script))
        }),
        ("generate", &prose, &|script| {
            runtime.block_on(bench.generate(script))
        }),
        ("messages", &thinking, &|script| {
            runtime.block_on(bench.messages(script))
        }),
    ];
    let mut group = c.benchmark_group("stream_state_machines");
    group.throughput(Throughput::Elements(
        u64::try_from(TOKENS + 1).unwrap_or(u64::MAX),
    ));
    for (name, script, run) in rows {
        // The first stream pays for what is built lazily; the second is the
        // steady state the count describes.
        run(script);
        let before = allocations();
        let bytes = run(script);
        let allocations = allocations() - before;
        println!("{name}: {bytes} bytes written, {allocations} allocations per stream");
        group.bench_function(name, |b| b.iter(|| black_box(run(script))));
    }
    group.finish();
}

criterion_group!(benches, bench_streams);
criterion_main!(benches);

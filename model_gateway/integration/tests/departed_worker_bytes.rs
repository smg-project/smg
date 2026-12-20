//! What a removed worker leaves in the test thread's allocated minus freed bytes, under the
//! gateway's recorder and allocator: the growth per departed worker over the later half of a
//! churn's counted rounds. A run fails where a round leaves a departed worker's series in the
//! series store's text. Run one ignored case alone, by name: `cargo test -p smg-gateway-tests
//! --test departed_worker_bytes -- --ignored --nocapture --exact <name>`.

#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#![expect(
    clippy::print_stderr,
    clippy::expect_used,
    reason = "a measure: it prints the bytes it counted, and a failed step of the churn ends it"
)]

use std::sync::Arc;

use smg::observability::metrics::{start_prometheus, PrometheusConfig};
use smg_worker::{
    identity::basic::Worker,
    load::inflight::WorkerLoadGuard,
    metrics::{
        series,
        writers::{is_interned, Metrics},
    },
    test_support::{ready_worker, WorkerRegistry},
};
use tikv_jemalloc_ctl::thread::{self, ThreadLocal};

smg::stock_allocator!();

const MODEL: &str = "served-model";
const WORKERS_A_ROUND: usize = 64;
const ROUNDS: usize = 40;
const WARM_UP_ROUNDS: usize = 2;

#[derive(Clone, Copy)]
enum Scenario {
    NothingAfterRemoval,
    GuardReleasedAfterRemoval,
}

impl Scenario {
    fn name(self) -> &'static str {
        match self {
            Self::NothingAfterRemoval => "clean",
            Self::GuardReleasedAfterRemoval => "guard",
        }
    }
}

/// The calling thread's counters of bytes allocated and freed.
struct ThreadBytes {
    allocated: ThreadLocal<u64>,
    freed: ThreadLocal<u64>,
}

impl ThreadBytes {
    fn of_this_thread() -> Self {
        Self {
            allocated: thread::allocatedp::read().expect("thread.allocatedp"),
            freed: thread::deallocatedp::read().expect("thread.deallocatedp"),
        }
    }

    fn live(&self) -> i64 {
        self.allocated.get() as i64 - self.freed.get() as i64
    }
}

/// The lines of the series store's text with this address as their `worker` label.
fn store_lines(url: &str) -> usize {
    let mut out = String::new();
    series::render_into(&mut out);
    let label = format!("worker=\"{url}\"");
    out.lines()
        .filter(|line| !line.starts_with('#') && line.contains(&label))
        .count()
}

/// Records a serving worker's load, health, HTTP/2 and KV-event series.
fn write_series(worker: &Arc<dyn Worker>) {
    let url = worker.url();
    drop(WorkerLoadGuard::with_key(Arc::clone(worker), None));
    Metrics::set_worker_health(url, true);
    Metrics::set_worker_http2(url, true);
    Metrics::init_kv_event_series(url);
    Metrics::record_kv_event_lag(url, 0.003);
    Metrics::record_kv_event_apply(url, 0.000_01);
    Metrics::set_kv_index_blocks(url, 128);
}

struct Round {
    live_after: i64,
    live_write_bytes: i64,
    lines_of_a_live_worker: usize,
    departed_still_interned: usize,
    departed_lines: usize,
}

fn round(
    registry: &WorkerRegistry,
    scenario: Scenario,
    index: usize,
    bytes: &ThreadBytes,
) -> Round {
    let urls: Vec<String> = (0..WORKERS_A_ROUND)
        .map(|i| {
            format!(
                "http://{}-r{index:03}-w{i:03}.pods.local:8000",
                scenario.name()
            )
        })
        .collect();
    let workers: Vec<Arc<dyn Worker>> = urls.iter().map(|url| ready_worker(url, MODEL)).collect();
    let ids: Vec<_> = workers
        .iter()
        .map(|worker| {
            registry
                .register(Arc::clone(worker))
                .expect("a fresh address registers")
        })
        .collect();
    let lines_before = store_lines(&urls[0]);
    let before_writes = bytes.live();
    for worker in &workers {
        write_series(worker);
    }
    let live_write_bytes = bytes.live() - before_writes;
    let lines_of_a_live_worker = store_lines(&urls[0]) - lines_before;
    let guards: Vec<WorkerLoadGuard> = match scenario {
        Scenario::GuardReleasedAfterRemoval => workers
            .iter()
            .map(|worker| WorkerLoadGuard::with_key(Arc::clone(worker), None))
            .collect(),
        Scenario::NothingAfterRemoval => Vec::new(),
    };
    for id in &ids {
        drop(registry.remove(id).expect("a registered worker is removed"));
    }
    drop(guards);
    drop(workers);
    series::run_upkeep();
    let departed_lines = urls.iter().map(|url| store_lines(url)).sum();
    let departed_still_interned = urls.iter().filter(|url| is_interned(url)).count();
    drop(urls);
    drop(ids);
    Round {
        live_after: bytes.live(),
        live_write_bytes,
        lines_of_a_live_worker,
        departed_still_interned,
        departed_lines,
    }
}

fn measure(scenario: Scenario) {
    let _handle = start_prometheus(PrometheusConfig {
        port: 0,
        host: "127.0.0.1".to_owned(),
        duration_buckets: None,
    });
    let registry = WorkerRegistry::new();
    let bytes = ThreadBytes::of_this_thread();
    let rounds: Vec<Round> = (0..ROUNDS)
        .map(|index| round(&registry, scenario, index, &bytes))
        .collect();
    assert_eq!(
        rounds.iter().map(|r| r.departed_lines).sum::<usize>(),
        0,
        "a departed worker's series stayed in the store's text, so these bytes are not those of a worker whose series retired"
    );
    let counted = &rounds[WARM_UP_ROUNDS..];
    let half = counted.len() / 2;
    let tail_growth = counted[counted.len() - 1].live_after - counted[half - 1].live_after;
    let tail_departed = WORKERS_A_ROUND * (counted.len() - half);
    let live_write_bytes: i64 = counted.iter().map(|r| r.live_write_bytes).sum();
    let live_lines: usize = counted.iter().map(|r| r.lines_of_a_live_worker).sum();
    eprintln!(
        "RESULT metric=bytes_per_departed_worker scenario={} value={:.1} unit=bytes live_bytes_per_worker={:.1} live_lines_per_worker={:.1} departed_interned={} rounds={ROUNDS} workers_a_round={WORKERS_A_ROUND}",
        scenario.name(),
        tail_growth as f64 / tail_departed as f64,
        live_write_bytes as f64 / (WORKERS_A_ROUND * counted.len()) as f64,
        live_lines as f64 / counted.len() as f64,
        counted.iter().map(|r| r.departed_still_interned).sum::<usize>(),
    );
}

#[test]
#[ignore = "a measure, run alone by name: it prints the bytes a departed worker leaves"]
fn bytes_left_by_a_worker_whose_load_guard_is_released_after_its_removal() {
    measure(Scenario::GuardReleasedAfterRemoval);
}

#[test]
#[ignore = "a measure, run alone by name: the control, where nothing writes after the removal"]
fn bytes_left_by_a_worker_nothing_writes_for_after_its_removal() {
    measure(Scenario::NothingAfterRemoval);
}

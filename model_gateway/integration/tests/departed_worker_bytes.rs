//! What a removed worker leaves in the test thread's allocated minus freed bytes, under the
//! gateway's recorder and allocator: the growth per departed worker over the later half of a
//! churn's counted rounds. A run fails where a round leaves a departed worker's series in the
//! series store's text. Each scenario needs a fresh recorder and interner, so the one test runs
//! each in its own process: `cargo test -p smg-gateway-tests --test departed_worker_bytes --
//! --ignored --nocapture`.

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

use std::{env, process::Command, sync::Arc};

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
    for worker in &workers {
        write_series(worker);
    }
    assert!(store_lines(&urls[0]) > 0, "no series before removal");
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
    eprintln!(
        "RESULT metric=bytes_per_departed_worker scenario={} value={:.1} unit=bytes departed_interned={} rounds={ROUNDS} workers_a_round={WORKERS_A_ROUND}",
        scenario.name(),
        tail_growth as f64 / tail_departed as f64,
        counted.iter().map(|r| r.departed_still_interned).sum::<usize>(),
    );
}

#[test]
#[ignore = "runs both churn measurements"]
fn both_scenarios_report_only_departed_workers() {
    const CHILD: &str = "SMG_DEPARTED_WORKER_SCENARIO";
    let scenarios = [
        Scenario::NothingAfterRemoval,
        Scenario::GuardReleasedAfterRemoval,
    ];
    if let Some(name) = env::var_os(CHILD) {
        let scenario = scenarios
            .into_iter()
            .find(|scenario| name == scenario.name())
            .expect("known churn scenario");
        measure(scenario);
        return;
    }

    for scenario in scenarios {
        let name = scenario.name();
        let output = Command::new(env::current_exe().expect("the test binary"))
            .args([
                "--ignored",
                "--nocapture",
                "--exact",
                "both_scenarios_report_only_departed_workers",
            ])
            .env(CHILD, name)
            .output()
            .expect("run the measurement");
        let results = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{name} failed with {}\n{}\n{results}",
            output.status,
            String::from_utf8_lossy(&output.stdout)
        );
        let prefix = format!("RESULT metric=bytes_per_departed_worker scenario={name} ");
        let line = results
            .lines()
            .find(|line| line.starts_with(&prefix))
            .expect("scenario result");
        eprintln!("{line}");
    }
}

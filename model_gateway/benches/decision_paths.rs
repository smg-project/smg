//! Time a fixed number of decisions per caller for one route, policy and fleet size.
//! `--path classic` (default) and `--path engine` (Grand Central) use the same routing calls.
//! A decision includes placement, load guards and completion where the route uses them.
//! Each model has its own fleet, ready by default. See `Cell` for workload options.
//! The gateway's metrics recorder runs throughout and drains between timed stretches.
//!
//! - `decisions_per_s` covers all callers. `ns_per_decision` averages caller time.
//!   `alloc_bytes_per_decision` uses the allocator's per-thread counts for timed decisions
//!   when available.
//! - With `--grow`, `return_rate` is the fraction of continuation turns (`turns`) placed on
//!   the previous worker (`returned`). Independent uniform picks among N workers return
//!   with probability 1/N. Also run with `--reports false` to check the effect of load reports.
//! - For Callgrind, subtract counts for two fixed decision totals on the same binary.
//! - Use timing alone for `--path controller` (Linux and macOS). Instruction counting can
//!   delay answers past the gateway's wait. `controller_placed` includes untimed decisions.
//!   Use `--route http --policy round_robin --reports false` with all workers ready.
//!   For this path, vary `--models` and keep the other workload options at their defaults.
//!
//! ```text
//! cargo bench -p smg --features test-util --bench decision_paths -- \
//!     --path classic --route grpc --policy round_robin --workers 64 --callers 1 --decisions 2000000
//! ```
#![expect(
    clippy::unwrap_used,
    clippy::print_stdout,
    clippy::panic,
    reason = "benchmark code: a setup failure has no caller to answer, and the cell's line is its result"
)]

use std::{
    cell::RefCell,
    collections::HashMap,
    hint::black_box,
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        Arc, Barrier,
    },
    thread,
    time::{Duration, Instant},
};

use axum::http::{HeaderMap, HeaderValue};
use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerLoadResponse, WorkerStatus},
};
use smg::{
    app_context::AppContextBuilder,
    config::{
        types::{CacheIndexKind, PolicyConfig, RoutingMode},
        RouterConfig,
    },
    observability::metrics::{render_selection_series, start_prometheus, PrometheusConfig},
    policies::{PolicyRegistry, Side},
    routers::{
        common::{
            bench_support::{
                attach_loads, route_classic, route_classic_ended, route_pair, route_pair_asked,
                route_pair_ended, route_retried, route_retried_refused, route_ruled,
                set_pair_sides, thread_allocated_bytes, Ended, RetainedWire, Route,
            },
            snapshot::WorkerRegistry,
        },
        grpc::{backend_client::BasicWorkerBuilder, SelectionBench},
    },
};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    load::state::{one_rank_load, TestFeed},
    runtime::StallReason,
};

// Match the serving binary's allocator and runtime options in `src/main.rs`.
smg::stock_allocator!();

const MODEL: &str = "bench-model";

/// Decisions a caller makes between two drains of the recorder.
const STRETCH: u64 = 1 << 16;

/// Untimed decisions per caller per model before the first stretch.
const CALLER_WARM: u64 = 256;

/// Deterministic pseudo-random fleet state (SplitMix64).
fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

struct Cell {
    path: String,
    route: Route,
    policy: String,
    workers: usize,
    callers: usize,
    decisions: u64,
    reports: bool,
    /// Mark every Nth worker unready per side. Zero leaves readiness unchanged.
    /// Turns that land on an unready worker still count toward routing time.
    not_ready: usize,
    /// A nonzero count overrides `not_ready` with evenly spaced ready workers on each side.
    /// With one ready worker, most requests scan the pool.
    ready: usize,
    overloaded: bool,
    /// Callers cycle through models within each stretch.
    models: usize,
    /// `workers` per side (prefill and decode). Even the HTTP pair router uses a gRPC fleet here.
    pair: bool,
    /// Measure an engine pair with an unused encode side. Its default policy uses the model's
    /// ring, but pair requests have no items to place.
    encode_side: bool,
    /// Classic uses side policies for the pair and the encode policy for each of four images.
    /// The engine can place the whole request in one call. See `doubted` for the retry case.
    encode: bool,
    /// Defaults to consistent hashing.
    encode_policy: Option<String>,
    /// Stall all prefill and decode workers in the encode fleet except [`other_runtime_decode`].
    doubted: bool,
    /// Measure the decider check before encode admission and the prefill load it takes.
    /// This cell has neither a controller to ask nor an admission queue to wait in.
    admitted: bool,
    /// The route refuses only the first worker. Classic filters before selection, while the
    /// engine receives the rule with the request.
    ruled: bool,
    /// Retry on the retained plan's wire after trying the first worker. Every worker matches
    /// the wire and the retry rule accepts all unless `refused` is set.
    retried: bool,
    /// Refuse only the second worker, the first untried choice under `passthrough`.
    refused: bool,
    /// Cycle through routing keys. Zero (default) sends none.
    keys: usize,
    /// `--override` (off by default) gives sticky routing to keyed requests under policies
    /// that do not read the key themselves.
    sticky: bool,
    /// Cycle through prompts. The default repeats one prompt.
    prompts: usize,
    /// Both routes default to token IDs. Text simulates untokenized HTTP and exercises the
    /// string tree under `cache_aware`. No text route here reports the request's end.
    text: bool,
    /// With reports enabled, republish every N ms. Zero (default) publishes only before routing.
    /// The worker monitor batches pushed reports in 20 ms windows.
    publish_ms: u64,
    /// Tokens added per conversation turn. Zero (default) cycles through `prompts`.
    grow: usize,
    /// Default to dropping the guard immediately with no outcome report. [`Ended`] describes
    /// the reporting paths and their controls.
    end: Option<Ended>,
    /// Zero (default) disables temperature sampling in cache-aware selection.
    selection_temperature: f32,
    /// Zero (default) disables overlap decay.
    overlap_decay: f32,
    /// Accounting time in ms. Zero disables dispatch booking. With no cache events, a positive
    /// TTL measures the case with no indexed blocks and no time-based reads of booked dispatches.
    selection_accounting_ttl_ms: u64,
    /// Charge a prompt holder for the remaining prefill. By default charge the entire prompt.
    balance_uncached_credit: bool,
    /// `--cache-index hash` replaces the default tree. A 1,024-token prompt reaches both
    /// boundaries (256 and 512 tokens) in the map of sent prompts.
    hashed: bool,
    /// Skip dropping built routing state on exit so teardown does not bias two-length diffs.
    no_drop: bool,
}

fn cell() -> Cell {
    let mut cell = Cell {
        path: "classic".to_owned(),
        route: Route::Grpc,
        policy: "round_robin".to_owned(),
        workers: 64,
        callers: 1,
        decisions: 1_000_000,
        reports: true,
        not_ready: 0,
        ready: 0,
        overloaded: false,
        models: 1,
        pair: false,
        encode_side: false,
        encode: false,
        encode_policy: None,
        doubted: false,
        admitted: false,
        ruled: false,
        retried: false,
        refused: false,
        keys: 0,
        sticky: false,
        prompts: 1,
        text: false,
        publish_ms: 0,
        grow: 0,
        end: None,
        selection_temperature: 0.0,
        overlap_decay: 0.0,
        selection_accounting_ttl_ms: 0,
        balance_uncached_credit: false,
        hashed: false,
        no_drop: false,
    };
    let mut args = std::env::args().skip(1).peekable();
    while let Some(flag) = args.next() {
        // Cargo's own word to a bench binary.
        if flag == "--bench" {
            continue;
        }
        if flag == "--no-drop" {
            cell.no_drop = match args.peek().map(String::as_str) {
                Some("true" | "false") => args.next().unwrap().parse().unwrap(),
                _ => true,
            };
            continue;
        }
        let value = args
            .next()
            .unwrap_or_else(|| panic!("{flag} takes a value"));
        match flag.as_str() {
            "--path" => cell.path = value,
            "--route" => {
                cell.route = match value.as_str() {
                    "http" => Route::Http,
                    "grpc" => Route::Grpc,
                    other => panic!("no route {other}"),
                }
            }
            "--policy" => cell.policy = value,
            "--workers" => cell.workers = value.parse().unwrap(),
            "--callers" => cell.callers = value.parse().unwrap(),
            "--decisions" => cell.decisions = value.parse().unwrap(),
            "--reports" => cell.reports = value.parse().unwrap(),
            "--not-ready" => cell.not_ready = value.parse().unwrap(),
            "--ready" => cell.ready = value.parse().unwrap(),
            "--overloaded" => cell.overloaded = value.parse().unwrap(),
            "--models" => cell.models = value.parse().unwrap(),
            "--pair" => cell.pair = value.parse().unwrap(),
            "--encode-side" => cell.encode_side = value.parse().unwrap(),
            "--encode" => cell.encode = value.parse().unwrap(),
            "--encode-policy" => cell.encode_policy = Some(value),
            "--doubted" => cell.doubted = value.parse().unwrap(),
            "--admitted" => cell.admitted = value.parse().unwrap(),
            "--ruled" => cell.ruled = value.parse().unwrap(),
            "--retried" => cell.retried = value.parse().unwrap(),
            "--refused" => cell.refused = value.parse().unwrap(),
            "--keys" => cell.keys = value.parse().unwrap(),
            "--override" => cell.sticky = value.parse().unwrap(),
            "--prompts" => cell.prompts = value.parse().unwrap(),
            "--text" => cell.text = value.parse().unwrap(),
            "--publish-ms" => cell.publish_ms = value.parse().unwrap(),
            "--grow" => cell.grow = value.parse().unwrap(),
            "--selection-temperature" => cell.selection_temperature = value.parse().unwrap(),
            "--overlap-decay" => cell.overlap_decay = value.parse().unwrap(),
            "--selection-accounting-ttl-ms" => {
                cell.selection_accounting_ttl_ms = value.parse().unwrap();
            }
            "--balance-uncached-credit" => cell.balance_uncached_credit = value.parse().unwrap(),
            "--cache-index" => {
                cell.hashed = match value.as_str() {
                    "hash" => true,
                    "tree" => false,
                    other => panic!("no cache index {other}"),
                }
            }
            "--end" => {
                // For singles and pairs, `answer` tests the stream flag and `streamed` checks
                // whether to request a usage frame. Requesting one forces a scan regardless
                // of the reader's handle. `passed` skips the check. `kept` tests the flag.
                cell.end = Some(match value.as_str() {
                    "passed" => Ended::Passed,
                    "streamed" => Ended::Streamed,
                    "kept" => Ended::Kept,
                    "answer" => Ended::Answer,
                    "dispatched" => Ended::Dispatched,
                    "told" => Ended::Told,
                    "walked" => Ended::Walked,
                    "read" => Ended::Read,
                    "watched" => Ended::Watched,
                    "stopped" => Ended::Stopped,
                    "layered" => Ended::Layered,
                    "layered-read" => Ended::LayeredRead,
                    other => panic!("no end {other}"),
                });
            }
            other => panic!("no flag {other}"),
        }
    }
    // Encode requests carry no prompt. Keep all-overloaded encoder selection out of this
    // workload, which requires an assignment for every image.
    assert!(
        !cell.encode || (cell.prompts == 1 && !cell.overloaded),
        "an encode cell keeps --prompts at 1 and --overloaded at false"
    );
    assert!(
        !cell.doubted || cell.encode,
        "a doubted pair is an encode cell's"
    );
    assert!(
        !cell.admitted || cell.encode,
        "an admitted request is an encode cell's"
    );
    assert!(
        !cell.ruled || (cell.route == Route::Grpc && !cell.pair && !cell.encode),
        "a ruled cell is a single request's on the gRPC route"
    );
    assert!(
        !cell.ruled || (!cell.text && cell.end.is_none()),
        "a ruled cell sends token ids and takes no --end"
    );
    // Only the gRPC stage reselects for a retry. Its rule is separate from the first attempt's.
    assert!(
        !cell.retried || (cell.route == Route::Grpc && !cell.pair && !cell.encode),
        "a retried cell is a single request's on the gRPC route"
    );
    assert!(
        !cell.retried || !cell.ruled,
        "a retried cell states its own rule, and takes no --ruled"
    );
    assert!(
        !cell.retried || (!cell.text && cell.end.is_none() && cell.keys == 0),
        "a retried cell sends token ids and no routing key, and takes no --end"
    );
    assert!(
        !cell.refused || cell.retried,
        "only a retried cell takes --refused"
    );
    cell
}

fn policy_config(name: &str, cell: &Cell) -> PolicyConfig {
    // The names alone omit required fields. Match the gateway CLI's cache_aware and bucket
    // thresholds and bucket adjustment interval. Both paths use the cell's cache options.
    if name == "cache_aware" {
        let mut config = PolicyConfig::cache_aware(0.3, 64, 1.5, 120, 67_108_864);
        if let PolicyConfig::CacheAware {
            selection_temperature,
            overlap_decay,
            selection_accounting_ttl_ms,
            balance_uncached_credit,
            cache_index,
            cache_boundaries,
            ..
        } = &mut config
        {
            *selection_temperature = cell.selection_temperature;
            *overlap_decay = cell.overlap_decay;
            *selection_accounting_ttl_ms = cell.selection_accounting_ttl_ms;
            *balance_uncached_credit = cell.balance_uncached_credit;
            if cell.hashed {
                *cache_index = CacheIndexKind::Hash;
                *cache_boundaries = vec![256, 512];
            }
        }
        return config;
    }
    if name == "bucket" {
        return PolicyConfig::Bucket {
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            bucket_adjust_interval_secs: 5,
        };
    }
    serde_json::from_value(serde_json::json!({ "type": name }))
        .unwrap_or_else(|error| panic!("no policy {name}: {error}"))
}

fn model_ids(models: usize) -> Vec<String> {
    match models {
        0 | 1 => vec![MODEL.to_owned()],
        _ => (0..models).map(|at| format!("{MODEL}-{at}")).collect(),
    }
}

fn fleet(route: Route, model: &str, count: usize) -> Vec<Arc<dyn Worker>> {
    let name = if model == MODEL { "worker" } else { model };
    (0..count)
        .map(|i| {
            let (url, mode) = match route {
                Route::Http => (format!("http://{name}-{i:04}:8000"), ConnectionMode::Http),
                Route::Grpc => (format!("grpc://{name}-{i:04}:9000"), ConnectionMode::Grpc),
            };
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(model))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(mode)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect()
}

fn side(model: &str, role: WorkerType, count: usize) -> Vec<Arc<dyn Worker>> {
    let name = if role == WorkerType::Prefill {
        "prefill"
    } else {
        "decode"
    };
    (0..count)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("grpc://{model}-{name}-{i:04}:9000"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect()
}

/// For this push handoff the encoder and prefill worker must use the same connector.
fn encode_role(model: &str, role: WorkerType, count: usize) -> Vec<Arc<dyn Worker>> {
    let (name, end) = match role {
        WorkerType::Encode => ("encode", "ec_producer"),
        WorkerType::Prefill => ("prefill", "ec_consumer"),
        _ => ("decode", "ec_consumer"),
    };
    (0..count)
        .map(|i| {
            Arc::new(
                BasicWorkerBuilder::new(format!("grpc://{model}-{name}-{i:04}:9000"))
                    .model(ModelCard::new(model))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .label("supports_ec_transfer", "true")
                    .label("ec_connector", "ECCPUConnector")
                    .label("ec_role", end)
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect()
}

/// No encoder shares this idle worker's runtime, and its handoff takes no prepared input.
/// The route allows it, so the engine's first selection misses in the doubted cell.
/// Classic filters it out and can place the stalled pair. With no gap found by classic,
/// the engine retries with that filter and places the pair.
fn other_runtime_decode(model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{model}-decode-other:9000"))
            .model(ModelCard::new(model))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

/// Push encoders get per-image placement only when the route forwards references.
/// Model that placement with gateway-sized 32-byte hashes but no references to read.
fn encode_requests() -> Vec<Vec<Vec<u8>>> {
    let image = |request: u64, item: u64| -> Vec<u8> {
        (0..4u64)
            .flat_map(|word| mix(request * 64 + item * 8 + word).to_le_bytes())
            .collect()
    };
    (0..256u64)
        .map(|request| (0..4u64).map(|item| image(request, item)).collect())
        .collect()
}

fn leave_not_ready(fleet: &[Arc<dyn Worker>], one_in: usize) {
    if one_in == 0 {
        return;
    }
    for worker in fleet.iter().skip(one_in - 1).step_by(one_in) {
        worker.set_status(WorkerStatus::NotReady);
    }
}

fn leave_ready(fleet: &[Arc<dyn Worker>], ready: usize) {
    if ready == 0 {
        return;
    }
    for worker in fleet {
        worker.set_status(WorkerStatus::NotReady);
    }
    for at in 0..ready.min(fleet.len()) {
        fleet[at * fleet.len() / ready].set_status(WorkerStatus::Ready);
    }
}

/// Leave the middle worker idle to give the least-load fallback a unique minimum when
/// the entire fleet is overloaded.
fn overload(fleet: &[Arc<dyn Worker>]) {
    for (at, worker) in fleet.iter().enumerate() {
        worker.set_overloaded(true);
        if at != fleet.len() / 2 {
            for _ in 0..=at {
                worker.increment_load();
            }
        }
    }
}

/// Queued tokens, KV pressure and running requests per worker, with a live rate for about 75%.
fn reports(fleet: &[Arc<dyn Worker>]) -> Vec<(Arc<dyn Worker>, WorkerLoadResponse)> {
    fleet
        .iter()
        .enumerate()
        .map(|(i, worker)| {
            let draw = |salt: u64| mix(i as u64 * 16 + salt);
            let mut report = one_rank_load(
                (draw(1) % 8_192) as i32,
                (draw(2) % 95) as f64 / 100.0,
                if draw(3) % 4 == 0 {
                    0.0
                } else {
                    500.0 + (draw(3) % 3_500) as f64
                },
            );
            report.loads[0].num_running_reqs = (draw(4) % 12) as i32;
            (Arc::clone(worker), report)
        })
        .collect()
}

/// The caller's turn selects the model and routing key where applicable. Return the worker's
/// identity for comparison with the previous turn, or `None` if the route returns no worker.
/// Separate closures keep optional work out of the baseline instruction counts.
type Routing = Box<dyn Fn(&[u32], u64) -> Option<usize> + Send + Sync>;

const ROUTING_KEY: &str = "x-smg-routing-key";

fn keyed_headers(keys: usize) -> Vec<HeaderMap> {
    (0..keys)
        .map(|key| {
            let mut headers = HeaderMap::new();
            let value = HeaderValue::from_str(&format!("session-{key:06}")).unwrap();
            headers.insert(ROUTING_KEY, value);
            headers
        })
        .collect()
}

/// The shared head of every prompt, in tokens.
const PROMPT_HEAD: usize = 32;

/// Model a shared chat template followed by prompt-specific tokens.
fn prompts(prompts: usize) -> Vec<Vec<u32>> {
    (0..prompts.max(1))
        .map(|prompt| {
            (0..1_024usize)
                .map(|at| {
                    if prompt == 0 || at < PROMPT_HEAD {
                        at as u32
                    } else {
                        (mix((prompt * 1_024 + at) as u64) % 100_000) as u32
                    }
                })
                .collect()
        })
        .collect()
}

/// A caller's `--grow` conversation starts at 1,024 tokens and restarts with the shared
/// head when the next turn would exceed 2,048 tokens.
struct Conversation {
    tokens: Vec<u32>,
    len: usize,
    /// Offset each caller's sequence to keep generated blocks distinct across callers.
    last: u32,
    grow: usize,
}

impl Conversation {
    const BEGINS: usize = 1_024;
    const FULL: usize = 2_048;

    fn new(caller: u32, grow: usize) -> Self {
        Self {
            tokens: vec![0; Self::FULL],
            len: 0,
            last: (caller + 1) << 22,
            grow,
        }
    }

    /// The flag excludes the first request of each conversation from the return rate.
    fn turn(&mut self) -> (&[u32], bool) {
        let begins = self.len == 0 || self.len + self.grow > Self::FULL;
        let (from, to) = if begins {
            for (at, token) in self.tokens.iter_mut().enumerate().take(PROMPT_HEAD) {
                *token = at as u32;
            }
            (PROMPT_HEAD, Self::BEGINS)
        } else {
            (self.len, self.len + self.grow)
        };
        for token in &mut self.tokens[from..to] {
            self.last = self.last.wrapping_add(1);
            *token = self.last;
        }
        self.len = to;
        (&self.tokens[..to], !begins)
    }
}

/// Match the engine's text length estimate of one token per four bytes.
const TOKEN_BYTES: usize = 4;

/// Reuse the caller's previous text only when its tokens prefix this request.
struct AsText {
    tokens: Vec<u32>,
    text: String,
}

impl AsText {
    /// Distinct tokens map to the same four letters in roughly one pair out of 450,000,
    /// so text prefixes can occasionally match beyond the shared tokens.
    fn of(&mut self, tokens: &[u32]) -> &str {
        if !tokens.starts_with(&self.tokens) {
            self.tokens.clear();
            self.text.clear();
        }
        let kept = self.tokens.len();
        for &token in &tokens[kept..] {
            let mut bits = mix(u64::from(token));
            for _ in 0..TOKEN_BYTES {
                self.text.push(char::from(b'a' + (bits % 26) as u8));
                bits /= 26;
            }
        }
        self.tokens.extend_from_slice(&tokens[kept..]);
        &self.text
    }
}

thread_local! {
    /// The calling thread's requests as text: each caller is a thread.
    static AS_TEXT: RefCell<AsText> = const {
        RefCell::new(AsText {
            tokens: Vec::new(),
            text: String::new(),
        })
    };
}

fn text_routing(
    registry: Arc<WorkerRegistry>,
    policies: Arc<PolicyRegistry>,
    models: Vec<String>,
    keys: Vec<HeaderMap>,
    route: Route,
) -> Routing {
    use smg::routers::common::bench_support::route_text;
    Box::new(move |tokens, turn| {
        let model = &models[(turn % models.len() as u64) as usize];
        let headers = match keys.len() {
            0 => None,
            count => keys.get((turn % count as u64) as usize),
        };
        AS_TEXT.with_borrow_mut(|as_text| {
            let text = as_text.of(tokens);
            route_text(&registry, &policies, model, route, text, headers)
        })
    })
}

struct Feed {
    feed: TestFeed,
    loads: HashMap<String, WorkerLoadResponse>,
}

struct Built {
    routing: Routing,
    feed: Option<Feed>,
    /// Keep the runtime alive for the whole cell. The classic path starts no engine.
    runtime: Option<tokio::runtime::Runtime>,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
const CONTROLLER_SPEC: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n";

/// Return the stock controller's loopback gateway address after registering the ready fleet.
/// It runs on a separate thread and runtime, with probes off and a one-hour load poll interval.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn serve_controller(models: Vec<String>, workers: usize) -> std::net::SocketAddr {
    use std::{
        net::{Ipv4Addr, SocketAddr},
        sync::mpsc,
    };

    use smg_grand_central::{
        engine::Role,
        service::controller::{Config, Controller, Listener, Scope, State},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };

    let (told, bound) = mpsc::channel();
    let serving = move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let loopback = || SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
            let listener =
                |name: &str, scope| Listener::of(name.to_owned(), loopback(), vec![scope], None);
            let listeners = vec![
                listener("gateway", Scope::Gateway),
                listener("control", Scope::Control),
                listener("replication", Scope::Replication),
            ];
            let mut config = Config::of("bench-controller".to_owned(), listeners, loopback());
            config.load_poll_interval = Duration::from_secs(3_600);
            let spec = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(spec.path(), CONTROLLER_SPEC).unwrap();
            let mut controller = Controller::bind(config).await.unwrap();
            controller.identity_as_told("gateway").unwrap();
            controller.spec_file(spec.path()).await.unwrap();
            let address = controller.addresses().of(Scope::Gateway).unwrap();
            let mut readiness = controller.readiness();
            let (store, holder) = (controller.store(), controller.workers());
            let leads = async {
                assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                for model in &models {
                    for at in 0..workers {
                        let url = format!("http://{model}-{at:04}:9000");
                        let stated = WorkerFacts {
                            key: url.clone(),
                            engine: url,
                            incarnation: 1,
                            role: Role::Single,
                            models: vec![model.clone()],
                            dp_size: 1,
                            health: HealthPolicy {
                                probes: false,
                                ..HealthPolicy::default()
                            },
                            ..WorkerFacts::default()
                        };
                        let written = holder.upsert(&store, stated, Registrant::Control);
                        let id = written.unwrap().id();
                        let revision = holder.read_row(id).unwrap().revision;
                        holder.connect_row(&store, id, revision);
                    }
                }
                told.send(address).unwrap();
            };
            let serving = controller.serve(std::future::pending());
            let (served, ()) = tokio::join!(serving, leads);
            served.unwrap();
        });
    };
    thread::spawn(serving);
    bound.recv().unwrap()
}

/// Wait for the gateway to follow the whole fleet and see every worker healthy. As in the
/// regular HTTP router, the caller thread waits up to the default 5 ms for a controller
/// answer on a single request. On timeout the gateway's engine decides.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn under_controller(cell: &Cell) -> Built {
    use smg::{app_context::AppContext, routers::common::bench_support::route_asked};

    assert!(
        cell.route == Route::Http && cell.policy == "round_robin" && !cell.reports,
        "a cell under a controller takes --route http, --policy round_robin and --reports false"
    );
    let plain = !(cell.pair || cell.encode || cell.text || cell.ruled || cell.retried);
    let single = plain && cell.end.is_none();
    let all_ready = cell.not_ready == 0 && cell.ready == 0 && !cell.overloaded;
    assert!(
        single && all_ready && cell.keys == 0 && cell.grow == 0 && cell.publish_ms == 0,
        "a cell under a controller is a single request's, of token ids and no key, over a fleet all ready"
    );
    let models = model_ids(cell.models);
    let address = serve_controller(models.clone(), cell.workers);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let settings = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        ..RouterConfig::default()
    };
    let app = runtime
        .block_on(AppContext::from_config(settings, 60, None, None))
        .unwrap();
    let fleet = models.len() * cell.workers;
    let followed = || {
        let workers = app.worker_registry.get_all();
        workers.len() == fleet && workers.iter().all(|worker| worker.is_healthy())
    };
    let waited = Instant::now();
    while !followed() {
        assert!(
            waited.elapsed() < Duration::from_secs(20),
            "the gateway followed no whole fleet"
        );
        thread::sleep(Duration::from_millis(5));
    }
    let handle = runtime.handle().clone();
    let routing: Routing = Box::new(move |tokens, turn| {
        // Capture all of `app`. Dropping its link keeper clears the controller request slot.
        let app = &app;
        let model = &models[(turn % models.len() as u64) as usize];
        let (registry, policies) = (&app.worker_registry, &app.policy_registry);
        handle.block_on(route_asked(registry, policies, model, Some(tokens), None))
    });
    Built {
        routing,
        feed: None,
        runtime: Some(runtime),
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn under_controller(_: &Cell) -> Built {
    panic!("the path controller is built on Linux and macOS alone")
}

/// Count placements by controller answers, excluding local fallback.
fn controller_placed(rendered: &str) -> u64 {
    let counted = |line: &&str| {
        line.starts_with("smg_worker_selection_total{") && line.contains("policy=\"controller\"")
    };
    let count = |line: &str| line.rsplit(' ').next()?.parse::<u64>().ok();
    rendered.lines().filter(counted).filter_map(count).sum()
}

/// Classic registration sets model policies and completion sinks. The engine path sets
/// neither classic policies nor sinks. Both paths omit the gateway's ring maintenance task
/// and cache-event monitor. The first ring lookup fills the ring. Engine specs that read
/// sent prefixes borrow the gateway's token and string trees without a cache-event index.
fn build(cell: &Cell) -> Built {
    if cell.path == "controller" {
        return under_controller(cell);
    }
    let registry = Arc::new(WorkerRegistry::new());
    let mut config = RouterConfig {
        policy: policy_config(&cell.policy, cell),
        ..RouterConfig::default()
    };
    config.routing_key_override.enabled = cell.sticky;
    assert!(
        !cell.encode_side || (cell.pair && cell.path == "engine"),
        "an encode side is planned for a pair cell on the engine's path"
    );
    if cell.pair {
        config.mode = if cell.encode_side {
            RoutingMode::EncodePrefillDecode {
                encode_urls: vec![],
                prefill_urls: vec![],
                decode_urls: vec![],
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            }
        } else {
            RoutingMode::PrefillDecode {
                prefill_urls: vec![],
                decode_urls: vec![],
                prefill_policy: None,
                decode_policy: None,
            }
        };
        // Only the engine spec needs the fleet's wire here. With HTTP a single-router pair
        // gateway would also plan single requests.
        config.connection_mode = ConnectionMode::Grpc;
    }
    if cell.encode {
        config.mode = RoutingMode::EncodePrefillDecode {
            encode_urls: vec![],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: cell
                .encode_policy
                .as_deref()
                .map(|name| policy_config(name, cell)),
            prefill_policy: None,
            decode_policy: None,
        };
        config.connection_mode = ConnectionMode::Grpc;
    }
    let policies = match cell.path.as_str() {
        "classic" => {
            let policies = if cell.sticky {
                let sticky = config.routing_key_override.clone();
                PolicyRegistry::with_override(policy_config(&cell.policy, cell), sticky)
            } else {
                PolicyRegistry::new(policy_config(&cell.policy, cell))
            };
            if cell.pair || cell.encode {
                set_pair_sides(&policies, &config);
            }
            Arc::new(policies)
        }
        "engine" => {
            config.grand_central = true;
            Arc::new(PolicyRegistry::of_config(&config))
        }
        gone @ ("object" | "records") => {
            panic!("the path {gone} was removed from this bench: it runs the classic and the engine path")
        }
        other => panic!("no path {other}"),
    };
    if cell.encode {
        // On the engine path the registry keeps only the encode policy name for metrics.
        let ring = PolicyConfig::ConsistentHashing;
        policies.set_side_policy(Side::Encode, config.mode.get_encode_policy(&ring));
    }
    let models = model_ids(cell.models);
    let mut every = Vec::with_capacity(models.len() * cell.workers);
    for model in &models {
        let mut fleets = if cell.encode {
            vec![
                encode_role(model, WorkerType::Encode, (cell.workers / 8).max(1)),
                encode_role(model, WorkerType::Prefill, cell.workers),
                encode_role(model, WorkerType::Decode, cell.workers),
            ]
        } else if cell.pair {
            vec![
                side(model, WorkerType::Prefill, cell.workers),
                side(model, WorkerType::Decode, cell.workers),
            ]
        } else {
            vec![fleet(cell.route, model, cell.workers)]
        };
        if cell.doubted {
            for worker in fleets[1].iter().chain(&fleets[2]) {
                worker.set_stall(Some(StallReason::Wedged));
            }
            fleets.push(vec![other_runtime_decode(model)]);
        }
        for fleet in fleets {
            for worker in &fleet {
                registry.register(Arc::clone(worker)).unwrap();
                policies.on_worker_added(model, None);
                worker.set_completion_sink(policies.worker_completion_sink());
                // Classic cache_aware gives each listed worker a root in its string tree.
                policies.init_cache_aware_policy(model, &registry.get_by_model(model));
            }
            leave_not_ready(&fleet, cell.not_ready);
            leave_ready(&fleet, cell.ready);
            if cell.overloaded {
                overload(&fleet);
            }
            every.extend(fleet);
        }
    }
    // A gateway reads a side at registration only if its policy needs the list. Here we pass
    // final lists once, including unready workers. Classic cache_aware sides get roots. Only
    // prefill gets size buckets, so classic bucket picks at random for decode and single requests.
    let (prefill, decode) = (
        registry.get_prefill_workers(),
        registry.get_decode_workers(),
    );
    policies.init_pd_cache_aware_policies(&prefill, &decode);
    policies.init_pd_bucket_policies(&prefill);
    let mut receiver = None;
    let feed = cell.reports.then(|| {
        let feed = TestFeed::attached_to(|rx| receiver = rx);
        let loads: HashMap<String, WorkerLoadResponse> = reports(&every)
            .into_iter()
            .map(|(worker, report)| (worker.url().to_owned(), report))
            .collect();
        feed.publish(&loads);
        Feed { feed, loads }
    });
    let engine_loads = receiver.clone();
    if cell.reports {
        attach_loads(&policies, receiver);
    }
    // Start the engine after registration and, with reports enabled, the first publication.
    let runtime = (cell.path == "engine").then(|| {
        config.grand_central = true;
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        {
            let _entered = runtime.enter();
            AppContextBuilder::start_engine_for_bench(&config, &policies, &registry, engine_loads)
                .unwrap();
        }
        // Queue behind the engine's first step on its single runtime thread so it takes the
        // registry and optional feed before routing. Otherwise a Callgrind run may finish
        // without using the published reports.
        runtime.block_on(runtime.spawn(async {})).unwrap();
        runtime
    });
    let (route, pair, end) = (cell.route, cell.pair, cell.end);
    assert!(
        !(pair && cell.keys != 0),
        "a pair cell sends no routing key"
    );
    assert!(
        !pair
            || matches!(
                end,
                None | Some(Ended::Passed | Ended::Streamed | Ended::Answer)
            ),
        "a pair cell keeps no answer and runs no single request's stage"
    );
    assert!(
        !(cell.grow > 0 && cell.models > 1),
        "a growing conversation is one model's"
    );
    if cell.encode {
        assert!(
            !pair && cell.keys == 0 && end.is_none() && cell.grow == 0 && !cell.text,
            "an encode cell is no pair's, and takes no key, no end, no conversation and no text"
        );
        // Its fleet is on the gRPC wire, and its line's route says so.
        assert!(
            matches!(route, Route::Grpc),
            "an encode cell stands on the gRPC route"
        );
        let stage_of = |model: &String| {
            SelectionBench::encode(Arc::clone(&registry), Arc::clone(&policies), model)
        };
        let stages: Vec<SelectionBench> = models.iter().map(stage_of).collect();
        let requests = encode_requests();
        // Drop selections without sending a request. The engine sees a release.
        if cell.admitted {
            let routing: Routing = Box::new(move |_tokens, turn| {
                let stage = &stages[(turn % stages.len() as u64) as usize];
                let images = &requests[(turn % requests.len() as u64) as usize];
                let (prefill, encoders) = stage.admit_encode(images)?;
                assert_eq!(encoders, images.len(), "each image has its encoder");
                Some(Arc::as_ptr(&prefill).addr())
            });
            return Built {
                routing,
                feed,
                runtime,
            };
        }
        let routing: Routing = Box::new(move |_tokens, turn| {
            let stage = &stages[(turn % stages.len() as u64) as usize];
            let images = &requests[(turn % requests.len() as u64) as usize];
            let (prefill, encoders) = stage.place_encode(images)?;
            assert_eq!(encoders, images.len(), "each image has its encoder");
            Some(Arc::as_ptr(&prefill).addr())
        });
        return Built {
            routing,
            feed,
            runtime,
        };
    }
    if cell.text {
        assert!(!pair, "a pair cell sends token ids");
        assert!(end.is_none(), "a cell of text takes no --end");
        let keys = keyed_headers(cell.keys);
        return Built {
            routing: text_routing(registry, policies, models, keys, route),
            feed,
            runtime,
        };
    }
    if cell.ruled {
        return Built {
            routing: Box::new(move |tokens, turn| {
                let model = &models[(turn % models.len() as u64) as usize];
                route_ruled(&registry, &policies, model, route, Some(tokens), None)
            }),
            feed,
            runtime,
        };
    }
    if cell.retried {
        // Classic filters by wire and rule before choosing an untried worker. The engine
        // receives the tried engine, wire constraint and rule together.
        let kept: Vec<([String; 1], RetainedWire)> = models
            .iter()
            .map(|model| {
                let fleet = registry.get_by_model(model);
                let first = fleet.iter().find(|worker| worker.url().contains("-0000:"));
                let first = first.unwrap();
                let wire = RetainedWire::of(first.as_ref());
                ([first.base_url().to_owned()], wire)
            })
            .collect();
        if cell.refused {
            return Built {
                routing: Box::new(move |tokens, turn| {
                    let at = (turn % models.len() as u64) as usize;
                    let (model, (tried, wire)) = (&models[at], &kept[at]);
                    route_retried_refused(
                        &registry,
                        &policies,
                        model,
                        route,
                        Some(tokens),
                        tried,
                        *wire,
                    )
                }),
                feed,
                runtime,
            };
        }
        return Built {
            routing: Box::new(move |tokens, turn| {
                let at = (turn % models.len() as u64) as usize;
                let (model, (tried, wire)) = (&models[at], &kept[at]);
                route_retried(
                    &registry,
                    &policies,
                    model,
                    route,
                    Some(tokens),
                    tried,
                    *wire,
                )
            }),
            feed,
            runtime,
        };
    }
    if pair && route == Route::Http {
        assert!(
            end.is_none(),
            "a pair cell on the HTTP route takes no --end"
        );
        // HTTP checks who decides the pair. With no controller, selection gets an empty slot.
        let routing: Routing = Box::new(move |tokens, turn| {
            let model = &models[(turn % models.len() as u64) as usize];
            route_pair_asked(&registry, &policies, model, Some(tokens))
        });
        return Built {
            routing,
            feed,
            runtime,
        };
    }
    let keys = keyed_headers(cell.keys);
    let routing: Routing = match end {
        None => Box::new(move |tokens, turn| {
            let model = &models[(turn % models.len() as u64) as usize];
            let headers = match keys.len() {
                0 => None,
                count => keys.get((turn % count as u64) as usize),
            };
            if pair {
                route_pair(&registry, &policies, model, Some(tokens))
            } else {
                route_classic(&registry, &policies, model, route, Some(tokens), headers)
            }
        }),
        Some(end) => Box::new(move |tokens, turn| {
            let model = &models[(turn % models.len() as u64) as usize];
            let headers = match keys.len() {
                0 => None,
                count => keys.get((turn % count as u64) as usize),
            };
            if pair {
                route_pair_ended(&registry, &policies, model, Some(tokens), end)
            } else {
                route_classic_ended(
                    &registry,
                    &policies,
                    model,
                    route,
                    Some(tokens),
                    headers,
                    end,
                )
            }
        }),
    };
    Built {
        routing,
        feed,
        runtime,
    }
}

fn main() {
    let cell = cell();
    let recorder = start_prometheus(PrometheusConfig::default());
    let prompts = prompts(cell.prompts);
    let tokens_at = |turn: u64| &prompts[(turn % prompts.len() as u64) as usize][..];
    let Built {
        routing,
        feed,
        runtime: _engine_runtime,
    } = build(&cell);
    let render_page = || {
        let mut rendered = recorder.render();
        render_selection_series(&mut rendered);
        rendered
    };
    // Until the controller session is established, the gateway's engine can place requests.
    let mut ahead = 0u64;
    if cell.path == "controller" {
        let waited = Instant::now();
        while controller_placed(&render_page()) == 0 {
            assert!(
                waited.elapsed() < Duration::from_secs(20),
                "the controller placed no request"
            );
            black_box(routing(tokens_at(ahead), ahead));
            ahead += 1;
        }
    }
    // Exclude one-time setup on the first requests after registration.
    let warm = (cell.workers as u64 * 8).max(4_096) * cell.models.max(1) as u64;
    for turn in 0..warm {
        assert!(
            routing(tokens_at(turn), turn).is_some(),
            "a fleet with a ready worker takes every request"
        );
    }
    recorder.run_upkeep();

    // Reuse caller threads across stretches so buffers and metric handles stay warm.
    // Each start releases one stretch. Zero stops the callers without a done barrier.
    let stretch = AtomicU64::new(0);
    let start = Barrier::new(cell.callers + 1);
    let done = Barrier::new(cell.callers + 1);
    let busy_nanos = AtomicU64::new(0);
    let placed = AtomicU64::new(0);
    let allocated = AtomicU64::new(0);
    let allocated_tracked = AtomicBool::new(true);
    let publications = AtomicU64::new(0);
    let published = AtomicBool::new(false);
    let callers = AtomicU32::new(0);
    let (turns, returned) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut wall = Duration::ZERO;
    thread::scope(|scope| {
        // Republish the same loads with fresh sample times. Count only repeat publications.
        if let (Some(feed), true) = (&feed, cell.publish_ms > 0) {
            let (publications, published) = (&publications, &published);
            let every = Duration::from_millis(cell.publish_ms);
            scope.spawn(move || {
                while !published.load(Ordering::Relaxed) {
                    thread::sleep(every);
                    feed.feed.publish(&feed.loads);
                    publications.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        for _ in 0..cell.callers {
            scope.spawn(|| {
                let caller = callers.fetch_add(1, Ordering::Relaxed);
                let mut conversation =
                    (cell.grow > 0).then(|| Conversation::new(caller, cell.grow));
                let mut last = None;
                for turn in 0..CALLER_WARM * cell.models.max(1) as u64 {
                    black_box(routing(black_box(tokens_at(turn)), turn));
                }
                loop {
                    start.wait();
                    let decisions = stretch.load(Ordering::Relaxed);
                    if decisions == 0 {
                        break;
                    }
                    let allocated_before = thread_allocated_bytes();
                    let started = Instant::now();
                    let mut took_placed = 0u64;
                    if let Some(conversation) = &mut conversation {
                        let (mut carried, mut back) = (0u64, 0u64);
                        for turn in 0..decisions {
                            let (tokens, carries) = conversation.turn();
                            let went = black_box(routing(black_box(tokens), black_box(turn)));
                            took_placed += u64::from(went.is_some());
                            carried += u64::from(carries);
                            back += u64::from(carries && went == last);
                            last = went;
                        }
                        turns.fetch_add(carried, Ordering::Relaxed);
                        returned.fetch_add(back, Ordering::Relaxed);
                    } else {
                        for turn in 0..decisions {
                            let went = routing(black_box(tokens_at(turn)), black_box(turn));
                            took_placed += u64::from(black_box(went).is_some());
                        }
                    }
                    let took = started.elapsed();
                    if let (Some(before), Some(after)) =
                        (allocated_before, thread_allocated_bytes())
                    {
                        allocated.fetch_add(after - before, Ordering::Relaxed);
                    } else {
                        allocated_tracked.store(false, Ordering::Relaxed);
                    }
                    busy_nanos.fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
                    placed.fetch_add(took_placed, Ordering::Relaxed);
                    done.wait();
                }
            });
        }
        let mut left = cell.decisions;
        while left > 0 {
            let decisions = left.min(STRETCH);
            stretch.store(decisions, Ordering::Relaxed);
            start.wait();
            let started = Instant::now();
            done.wait();
            wall += started.elapsed();
            recorder.run_upkeep();
            left -= decisions;
        }
        stretch.store(0, Ordering::Relaxed);
        start.wait();
        published.store(true, Ordering::Relaxed);
    });
    let busy = Duration::from_nanos(busy_nanos.into_inner());
    let placed = placed.into_inner();
    let total = cell.decisions * cell.callers as u64;
    assert_eq!(
        placed, total,
        "a fleet with a ready worker takes every request"
    );
    let per_second = total as f64 / wall.as_secs_f64();
    let nanos = busy.as_nanos() as f64 / total as f64;
    let allocated_total = allocated.into_inner();
    let allocated_tracked = allocated_tracked.into_inner();
    let allocated_each = allocated_total as f64 / total as f64;
    let (allocated_bytes_field, allocated_field) =
        if allocated_tracked && allocated_each.is_finite() {
            (allocated_total.to_string(), format!("{allocated_each:.2}"))
        } else {
            ("unavailable".to_owned(), "unavailable".to_owned())
        };
    let (turns, returned) = (turns.into_inner(), returned.into_inner());
    let return_rate = if turns == 0 {
        0.0
    } else {
        returned as f64 / turns as f64
    };
    if cell.text {
        println!("prompt=text");
    }
    if let Some(policy) = &cell.encode_policy {
        println!("encode_policy={policy}");
    }
    if cell.doubted {
        println!("fleet=doubted");
    }
    if cell.ruled {
        println!("rule=first-refused");
    }
    if cell.retried {
        println!("attempt=retry");
    }
    if cell.refused {
        println!("rule=second-refused");
    }
    if cell.path == "controller" {
        let untimed = ahead + warm + CALLER_WARM * cell.models.max(1) as u64 * cell.callers as u64;
        let by_controller = controller_placed(&render_page());
        println!("controller_placed={by_controller} of={}", untimed + total);
    }
    if cell.sticky {
        println!("override=true");
    }
    println!(
        "path={} route={:?} policy={} workers={} callers={} reports={} not_ready={} ready={} overloaded={} models={} pair={} encode_side={} encode={} end={} keys={} prompts={} grow={} turns={} returned={} return_rate={:.4} publish_ms={} publications={} alloc_bytes={} alloc_bytes_per_decision={} decisions={} wall_s={:.3} decisions_per_s={:.0} ns_per_decision={:.1}",
        cell.path,
        cell.route,
        cell.policy,
        cell.workers,
        cell.callers,
        cell.reports,
        cell.not_ready,
        cell.ready,
        cell.overloaded,
        cell.models,
        cell.pair,
        cell.encode_side,
        cell.encode,
        cell.end
            .map_or_else(|| "dropped".to_owned(), |end| format!("{end:?}").to_lowercase()),
        cell.keys,
        cell.prompts,
        cell.grow,
        turns,
        returned,
        return_rate,
        cell.publish_ms,
        publications.into_inner(),
        allocated_bytes_field,
        allocated_field,
        total,
        wall.as_secs_f64(),
        per_second,
        nanos
    );
    if cell.no_drop {
        std::mem::forget((cell, routing, feed, _engine_runtime, prompts, recorder));
    }
}

//! One request's routing under the classic policies or under Grand
//! Central, over one fleet of workers a model, every one ready unless the
//! cell says otherwise.
//!
//! `--path classic`, the default, routes by the classic policies over the
//! worker registry. `--path engine` routes the same cell by Grand
//! Central, over what a gateway builds with Grand Central on: a
//! registry that makes no classic policy object, workers with no
//! completion sink, and the engine of the document the cell's routing
//! settings mean, started by the gateway's own start over the cell's
//! registry and, where the cell publishes reports, its load feed. The
//! same routing calls then place by it. The engine's task is spawned as
//! at a gateway's start, and the cell waits for its first step, where it
//! takes the registry and the feed: every decision of a run then has the
//! reports at hand, and a run with `--reports false` has none. The bench
//! keeps no cache-event monitor, so the engine is handed no index of cache
//! events.
//! Where the document reads the prefixes sent to each worker, as
//! `cache_aware`'s does, the start lends the engine the gateway's token
//! trees and string trees.
//! The paths `object` and `records` are refused by name: they are no
//! longer part of this bench.
//!
//! `--path controller` runs the cell under a controller's address. The
//! bench serves the stock controller on loopback, on a thread and a runtime
//! of its own, under a spec of one round-robin profile, and tells it the
//! cell's fleet. A gateway is then started under that address by the
//! gateway's own start: it follows the controller's worker list and holds
//! a session with it. Each request is placed as the regular HTTP router
//! places a single request there. The controller is asked, its answer is
//! waited for on the caller's thread, 5 ms at most, and the request is
//! placed by it. A request whose answer comes later is decided by the
//! gateway's own engine. The cell starts behind the controller's first
//! placement. A line `controller_placed=N of=M` ahead of the cell's own
//! says how many of all its decisions, the untimed ones too, the
//! controller's answer placed. The cell is read by its time alone: an
//! instruction counter slows the answers past the wait. It takes `--route
//! http`, `--policy round_robin` and `--reports false`, a fleet all ready,
//! and of the flags below `--models` alone. Linux and macOS build it.
//!
//! On either path the bench makes, for each worker, the calls by which a
//! gateway's registration tells its policies of the worker. Under the
//! classic policies they give the model its policy and the worker its
//! completion sink, and list the workers to the policies that keep a list
//! of them: a cache-aware policy gives each listed worker a root in its
//! string tree, and a pair gateway's `bucket` prefill policy splits the
//! request sizes over its prefill workers. A `bucket` policy that was
//! listed no worker draws one at random where it is asked: so do a pair's
//! decode side and a single request under `bucket`, whose policies no
//! registration lists. Under Grand Central the same calls find no classic
//! policy. Beside its registrations a gateway keeps the hash rings filled
//! by a task and may run a cache-event monitor. The bench runs neither:
//! the first request that reads a ring fills it, and a cache-aware policy
//! is told no cache event.
//!
//! A cell is one route, one policy, one fleet size and one count of
//! callers. Each caller routes requests back to back: the placement, the
//! worker's load guard, and what the request's end tells the model's
//! policy or the engine.
//! The cell prints its decisions a second over every caller and one caller's
//! time a decision. The callers are threads that stand for the whole cell,
//! and each makes its first decisions untimed. The gateway's metrics
//! recorder runs, as in a serving process, and is drained between the timed
//! stretches. The binary runs on the gateway's stock allocator, as the
//! serving binary does.
//!
//! `--not-ready N` leaves one worker in `N` not ready: a request is then
//! placed among the others, and a turn that lands on a worker that is not
//! ready is part of the cell.
//! `--ready N` leaves `N` workers of the fleet ready and every other not
//! ready: with `1`, nearly every request is placed by a pass over the pool.
//! `--overloaded true` puts every worker over its overload thresholds, each
//! with requests in flight and one with the fewest: every request is then
//! steered to that worker by the rule for a pool with no worker under its
//! thresholds.
//!
//! `--pair true` makes the cell a pair gateway's: the fleet is the cell's
//! size of prefill workers and as many decode workers, on the gRPC wire,
//! and a request is placed as a pair: by the classic pair placement over
//! its two side policies, or by the engine, whose document plans the pair
//! alone. `--not-ready` and `--ready` then hold for each side.
//! `--route http` places a pair cell's request as the HTTP pair router
//! does: it reads who decides the pair, and its one selection is handed
//! the slot of a controller's answer. A pair cell's gateway is under no
//! controller, so nobody is asked and the slot is empty: the cell counts
//! what that costs such a request. Its fleet stays on the gRPC wire, and
//! it takes no `--end`.
//!
//! `--encode-side true` makes a pair cell's gateway a three-sided one: its
//! settings name the encode mode, so the engine's document plans an encode
//! side beside the pair's two, under that side's default policy, which
//! places by the model's ring. The cell's requests carry no item: each is
//! placed as a pair, and the encode side places nothing. The cell counts
//! what a pair pays for a side it does not use. Only a pair cell on the
//! engine's path takes it.
//!
//! `--encode true` makes the cell an encode gateway's: the fleet is the
//! cell's size of prefill workers and as many decode workers, and an eighth
//! as many encoders, one at least, on the gRPC wire, each stating its end of
//! the encode handoff. A request carries four images and is placed whole by the encode
//! stage's own selection: the pair, and each image's encoder. On the classic
//! path the pair is placed by its two side policies and each image by the
//! encode side's policy: `--encode-policy`, and consistent hashing where the
//! cell names none. On the engine's path one call places all of it. The
//! cell sends no request: the answers are let go, which the engine hears as
//! a release. Its requests hold no prompt and state no reference. A route
//! whose encoders push places each image by itself only where it forwards
//! references, so the cell counts that placement without a reference's own
//! reads. It keeps `--prompts` at 1 and `--overloaded` at false: encoders
//! all over their thresholds take no item.
//!
//! `--doubted true` puts an encode cell's pair under a liveness doubt: every
//! prefill worker and every decode worker stands doubted, and the fleet
//! gains one idle decode worker of another runtime, which no encoder
//! serves. The classic lines leave that decode out and place the pair
//! across the doubt. The engine's first ask judges that decode beside the
//! rest and places nobody. Behind it the classic lines name no gap, and the
//! engine's second ask, under their own filter, places the pair. The cell
//! counts that request on both paths. Only an encode cell takes it.
//!
//! `--admitted true` sends an encode cell's request through the stage's
//! admission, as a request takes it: the stage reads who decides the request
//! ahead of the admission, and the admission's own selection takes the
//! prefill's load. The bench's gateway is under no controller and holds no
//! admission queue, so nobody is asked and nothing waits. The cell counts
//! what a request pays for the ask's arm with no address stated. Only an
//! encode cell takes it.
//!
//! `--ruled true` gives every request a rule of its route's own: one that
//! refuses the fleet's first worker and takes every other. The classic
//! path narrows its list by the rule, and the engine is handed it as the
//! request's rule. Only a single request's cell on the gRPC route takes
//! it, with token ids and no `--end`.
//!
//! `--refused FORM` makes every request of a minute but its first one a
//! refusal of the policy spec, answered. The engine's document gains an
//! admission of one request a minute, in `enforce`, and the cell's stage
//! answers a request that the limit refuses as the gRPC stage's regular
//! turn answers it. `own` leaves the limit's answer its own, a 429.
//! `written` writes a `refusal` block on the limit, a status and one
//! header, and the answer bears both. The cell counts a refusal with its
//! answer: the engine's refusal, the miss that carries the block's handle,
//! and the answer's making. Only a single request's cell on the engine's
//! path and the gRPC route takes it, with token ids, no rule, no key and
//! no `--end`.
//!
//! `--keys N` gives each request one of `N` routing keys in turn, in the
//! header `x-smg-routing-key`: a policy that places by a key places by it.
//! `0`, the default, sends no key.
//!
//! `--override true` turns the sticky routing-key override on, so a request
//! with a key is placed by the override's rule under every policy that does
//! not read the key itself. `false`, the default, builds each path as
//! before.
//!
//! `--prompts N` gives each request one of `N` prompts in turn, each of
//! 1,024 tokens: the first 32 are the same in every prompt, as a chat
//! template's head is, and the rest are the prompt's own. `1`, the default,
//! sends one prompt over and over.
//!
//! `--grow N` makes each caller hold a conversation: every request carries
//! the conversation so far and `N` tokens more, from 1,024 tokens up to
//! 2,048, and then the caller begins another behind the head every prompt
//! shares. `0`, the default, sends the prompts in turn. The result line
//! then counts the turns that carried a conversation on (`turns`) and those
//! placed on the worker the turn before went to (`returned`), with their
//! share (`return_rate`): what a policy that places by the prompt's prefix
//! holds a conversation to. A policy with no memory of the prompt returns
//! by chance, one turn in the fleet's size, and by its load reports where
//! the cell publishes them: a cell read for this column also runs with
//! `--reports false`.
//!
//! `--text true` makes each request hold its prompt as text and no token
//! ids, as a request the HTTP router did not tokenize does: the same
//! prompts and conversations, each token written as four letters. A policy
//! that keeps its prompts by text then places by it, as `cache_aware` does
//! by its string tree. The cell's line is as it was, and a line
//! `prompt=text` stands ahead of it. `false`, the default, sends token ids
//! on either route. A pair cell sends token ids alone, and a cell of text
//! takes no `--end`: the bench has no route that tells the end of a
//! request of text.
//!
//! `--publish-ms N` publishes the fleet's reports again, as a new load
//! snapshot, every `N` milliseconds while the callers run: the load monitor
//! publishes pushed reports at most once in 20 milliseconds. `0`, the
//! default, publishes once before the first request. The result line counts
//! the snapshots published while the callers ran (`publications`).
//!
//! The result line's `alloc_bytes_per_decision` is what the callers'
//! threads allocated in their timed decisions, by the allocator's own count
//! of each thread, over the decisions made.
//!
//! `--models N` serves `N` models, each with a fleet of its own of the
//! cell's size: a caller's requests name the models in turn, as the
//! requests of a gateway that serves many models do, so no two requests in
//! a row are for one model.
//!
//! `--end FORM` runs the cell on a route that tells Grand Central the
//! request's end, and names what that route does behind the making of its
//! load guard. Without it the route drops its guard at once and reports no
//! outcome. `streamed` is a streamed answer: the route asks the guard a
//! handle on the request's end, and the stream's reader reports the outcome
//! through it while the guard stands. The route first asks the handle
//! whether the stream is scanned for its usage: an empty handle asks for no
//! scan, and under a full one a spec that limits no tokens asks for none.
//! It is counted against `passed`, which shows the guard to an opaque
//! reader and reports nothing. Where it wrote the stream's body the route
//! also asked whether the spec limits tokens, for then the worker is asked
//! for its usage frame and the stream is scanned whoever reads it: `passed`
//! asks nothing there. `answer` is an answer read whole: the route
//! reports through the answer it keeps past its guard. Behind that guard it
//! asks the guard's handle, in the same two steps, whether the answer's
//! usage is read for the request's end. It is counted against `kept`, which
//! keeps that answer and reports nothing. A pair route tells each side
//! through that side's own guard. `answer` is a pair read whole. Under
//! `streamed` the prefill is told through its guard, and the decode's
//! reader reports through the handle asked of the decode's guard. The pair
//! route asks that handle the same question of its answer's usage. Both are
//! counted against `passed`. A pair route keeps no answer, so a pair cell
//! takes no `kept`, and none of the forms below, which are a single
//! request's. `answer` and `kept` make the test of the stream word that a
//! request pays where its body is written, and a pair's two forms make each
//! of these tests as a single request's do.
//!
//! `told` is a single request of the gRPC execution stage, behind a
//! dispatch that answered: the stage asks its selection whether the request
//! tells its end, the answer's word, and behind a yes asks its guards the
//! handle and hands it to the request's stream. It is counted against
//! `dispatched`, which makes the same selection, guards and stream and asks
//! nothing. `walked` asks the guards whatever the answer's word says: what
//! a request Grand Central placed pays there, counted on a classic
//! guard against `dispatched`. `read` reads the stream once, to its end,
//! counted against `dispatched` too. `watched` watches the stream for a
//! client as a streaming reader does, and `stopped` lets that stream go as
//! a reader lets it go at its own stop, counted against `watched`. A
//! classic request's stream holds no layer of Grand Central's, so a
//! read walks the layers it walked before and a stop finds nothing to tell.
//!
//! `layered` puts on the stream the layer that tells its end under a policy
//! document one of whose stages takes an end, with an empty handle in it.
//! `layered-read` reads that stream once through the layer. They count what
//! the layer costs a request and a read, the report itself apart.
//!
//! `--selection-temperature T` and `--overlap-decay D` set the two numbers
//! of the cache-aware policy, as the gateway's flags of those names do.
//! Both paths read them: the classic policy takes its configuration, and
//! the engine's document is the one that configuration means. `0`, the
//! default of each, leaves the policy as the command line does.
//! `--selection-accounting-ttl-ms N` sets the policy's accounting time the
//! same way. The bench tells no cache event, so no booked dispatch is read
//! under a time: such a cell counts what the time costs a decision where
//! the model's index holds no block.
//! `--balance-uncached-credit true` sets the policy's uncached credit the
//! same way: a pick on a holder of the prompt is booked what is left to
//! prefill.
//! `--cache-index hash` puts the policy under its hash index, with heads
//! that end at 256 and at 512 tokens, as the gateway's `--cache-index hash
//! --cache-boundaries 256,512` does. Each path then decides inside the
//! placement map of the prompts it sent, and a prompt of 1,024 tokens
//! reaches both heads. `tree`, the default, leaves the tree index.
//!
//! No Criterion harness: a cell runs a fixed count of decisions, so the same
//! binary counts instructions under callgrind (two counts, one difference).
//!
//! ```text
//! cargo bench -p smg --bench decision_paths -- \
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
    observability::metrics::{start_prometheus, PrometheusConfig},
    policies::{PolicyRegistry, Side},
    routers::{
        common::{
            bench_support::{
                attach_loads, route_classic, route_classic_ended, route_pair, route_pair_asked,
                route_pair_ended, route_ruled, set_pair_sides, thread_allocated_bytes, Ended,
                Route,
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

// The gateway's binary runs on its stock allocator under its own run-time
// options (`src/main.rs`). The bench declares the same one, so a path that
// allocates is timed on the allocator that ships.
smg::stock_allocator!();

const MODEL: &str = "bench-model";

/// Decisions a caller makes between two drains of the recorder.
const STRETCH: u64 = 1 << 16;

/// Decisions a caller makes before its first timed stretch.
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
    /// One worker in this many is not ready; `0` for a fleet all ready.
    not_ready: usize,
    /// This many workers of the fleet are ready and every other is not;
    /// `0` for a fleet all ready.
    ready: usize,
    /// Every worker is over its overload thresholds.
    overloaded: bool,
    /// The models served, each with a fleet of `workers` workers.
    models: usize,
    /// A pair gateway: `workers` prefill workers and as many decode
    /// workers a model, and a request placed as a pair.
    pair: bool,
    /// A pair cell's settings name the encode mode: the engine's document
    /// plans an encode side beside the pair's two.
    encode_side: bool,
    /// An encode gateway: `workers` prefill workers, as many decode workers
    /// and an eighth as many encoders a model, one at least, and a request
    /// of four images placed whole.
    encode: bool,
    /// The encode side's policy; `None` for the side's own default.
    encode_policy: Option<String>,
    /// An encode cell's pair stands under a liveness doubt, beside one idle
    /// decode worker of another runtime that no encoder serves.
    doubted: bool,
    /// An encode cell's request goes through the stage's admission, where
    /// the stage reads who decides it.
    admitted: bool,
    /// Every request states a rule of its route that refuses the fleet's
    /// first worker and takes every other.
    ruled: bool,
    /// A rate limit of the engine's document refuses every request of a
    /// minute but its first, and the stage answers it; `None` for a cell
    /// whose document states no admission.
    refused: Option<Refused>,
    /// The routing keys the requests carry in turn; `0` for none.
    keys: usize,
    /// The sticky routing-key override is on.
    sticky: bool,
    /// The prompts the requests carry in turn.
    prompts: usize,
    /// The requests hold their prompt as text and no token ids.
    text: bool,
    /// Milliseconds between two publications of the fleet's reports while
    /// the callers run; `0` for the one publication before the first
    /// request.
    publish_ms: u64,
    /// The tokens a request adds to its caller's conversation; `0` for the
    /// prompts in turn.
    grow: usize,
    /// What a route that tells the request's end does with it; `None` for
    /// the route that drops its guard at once.
    end: Option<Ended>,
    /// The cache-aware policy's selection temperature; `0` draws nothing.
    selection_temperature: f32,
    /// The cache-aware policy's overlap decay; `0` decays nothing.
    overlap_decay: f32,
    /// The cache-aware policy's accounting time, in milliseconds; `0` books
    /// no dispatch.
    selection_accounting_ttl_ms: u64,
    /// The cache-aware policy's uncached credit; `false` books every pick
    /// its whole prompt.
    balance_uncached_credit: bool,
    /// The cache-aware policy under its hash index, with heads that end at
    /// 256 and at 512 tokens; `false` leaves it under its tree index.
    hashed: bool,
}

/// How a refused cell's limit answers its refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    /// By the limit's own status, a 429: the limit writes no block.
    Own,
    /// By a written `refusal` block: the status 529, and one header.
    Written,
}

impl Refused {
    /// The status of the answer.
    fn status(self) -> u16 {
        match self {
            Self::Own => 429,
            Self::Written => 529,
        }
    }

    /// Puts every binding of the document that `config`'s routing settings
    /// mean under an admission of one request a minute, in `enforce`, and
    /// hands `config` that document as its policy spec.
    fn limit(self, config: &mut RouterConfig) {
        // A block that states nothing is no block: the limit's own answer.
        let block = match self {
            Self::Own => serde_json::json!({}),
            Self::Written => serde_json::json!({ "status": 529, "headers": { "x-busy": "limit" } }),
        };
        let limit = serde_json::json!({
            "by": "admission", "requests_per_minute": 1, "mode": "enforce", "refusal": block,
        });
        let admission = serde_json::json!({ "rate_limits": [limit] });
        config.grand_central = true;
        let mut document = config.policy_document().unwrap();
        let admission = serde_json::from_value(admission).unwrap();
        document.admissions.insert("bench".to_owned(), admission);
        for binding in &mut document.bindings {
            binding.admission = Some("bench".to_owned());
        }
        config.policy_spec = Some(document);
    }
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
        refused: None,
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
    };
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        // Cargo's own word to a bench binary.
        if flag == "--bench" {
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
            "--refused" => {
                cell.refused = Some(match value.as_str() {
                    "own" => Refused::Own,
                    "written" => Refused::Written,
                    other => panic!("no refusal {other}"),
                });
            }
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
    // An encode cell's requests hold no prompt, and encoders all over their
    // thresholds take none of its items: the two flags keep their defaults
    // there. Said here, ahead of the prompts and the fleet a cell builds.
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
    // A ruled cell's rule names the gRPC fleet's first worker, and the route
    // that states it takes token ids and tells no end.
    assert!(
        !cell.ruled || (cell.route == Route::Grpc && !cell.pair && !cell.encode),
        "a ruled cell is a single request's on the gRPC route"
    );
    assert!(
        !cell.ruled || (!cell.text && cell.end.is_none()),
        "a ruled cell sends token ids and takes no --end"
    );
    // A refused cell's answer is the gRPC stage's, of a single request that
    // the engine's own limit refuses.
    let single = cell.route == Route::Grpc && !cell.pair && !cell.encode;
    assert!(
        cell.refused.is_none() || (cell.path == "engine" && single),
        "a refused cell is a single request's on the engine's path and the gRPC route"
    );
    let plain = !cell.text && !cell.ruled && cell.keys == 0 && cell.grow == 0;
    assert!(
        cell.refused.is_none() || (plain && cell.end.is_none()),
        "a refused cell sends token ids, and takes no rule, no key, no conversation and no --end"
    );
    cell
}

fn policy_config(name: &str, cell: &Cell) -> PolicyConfig {
    // The cache-aware policy has no form of one word: its thresholds are
    // the ones the command line gives it with every switch left out, and
    // its temperature, its decay, its accounting time, its uncached credit
    // and its index are the cell's.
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
    // Nor has the bucket policy: the command line's two spill thresholds
    // and its seconds between two adjustments of the boundaries.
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

/// The ids of the models a cell serves: the one model's, or one for each of
/// several.
fn model_ids(models: usize) -> Vec<String> {
    match models {
        0 | 1 => vec![MODEL.to_owned()],
        _ => (0..models).map(|at| format!("{MODEL}-{at}")).collect(),
    }
}

/// `count` ready workers of `model` on `route`'s wire, with no health
/// checker behind them. The one model's workers are named `worker-<n>`, and
/// one of several models' by their model.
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

/// One side of a pair fleet of `model`: `count` ready workers of `role` on
/// the gRPC wire, with no health checker behind them.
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

/// One role of an encode fleet of `model`: `count` ready workers of `role`
/// on the gRPC wire, with no health checker behind them. Each states its end
/// of the encode handoff on one connector: an encoder the producer's, a
/// prefill worker the consumer's.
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

/// One idle decode worker of `model` of another runtime than an encode
/// fleet's, on the gRPC wire, with no health checker behind it. No encoder
/// of that fleet is of its runtime, and its encode handoff is no prepared
/// input: the route's rules take it, and the classic lines' filter of a
/// pair leaves it out.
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

/// The images of an encode cell's requests in turn, four a request: each
/// image by a hash of its own, of the 32 bytes the gateway hashes an image
/// to.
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

/// Leaves the last worker of each `one_in` of the fleet not ready; `0`
/// leaves the fleet as it is.
fn leave_not_ready(fleet: &[Arc<dyn Worker>], one_in: usize) {
    if one_in == 0 {
        return;
    }
    for worker in fleet.iter().skip(one_in - 1).step_by(one_in) {
        worker.set_status(WorkerStatus::NotReady);
    }
}

/// Leaves `ready` workers of the fleet ready, spread evenly over it, and
/// every other not ready; `0` leaves the fleet as it is.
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

/// Puts every worker of the fleet over its overload thresholds, each with
/// requests in flight: its place in the fleet plus one, but the worker in
/// the middle, which holds none.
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

/// One report a worker: queued token-work, running requests, KV pressure
/// and a live rate on three workers of four.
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

/// A path's one routing call, shared by the callers: the request's tokens
/// and its turn among its caller's requests, which names its model and its
/// routing key. It hands back the worker the request went to, as a number
/// a caller compares with its last request's, and `None` where the request
/// had no worker.
type Routing = Box<dyn Fn(&[u32], u64) -> Option<usize> + Send + Sync>;

/// The header a routing key travels in.
const ROUTING_KEY: &str = "x-smg-routing-key";

/// The headers of `keys` requests, each with a routing key of its own.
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

/// `prompts` prompts of 1,024 tokens: a head every prompt shares, then
/// tokens of the prompt's own. One prompt is the tokens `0..1024`.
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

/// A caller's conversation under `--grow`: every request carries the
/// conversation so far and the tokens its turn adds. Past its full length
/// the caller begins a new conversation behind the head every prompt shares.
struct Conversation {
    tokens: Vec<u32>,
    len: usize,
    /// The last token made: each is one more, from a start of the caller's
    /// own, so no two callers' conversations hold the same block.
    last: u32,
    grow: usize,
}

impl Conversation {
    /// A conversation's tokens at its first request, and at its last.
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

    /// The next request's tokens, and whether the request carries the
    /// caller's last one on: `false` for a conversation's first request.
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

/// The letters a token is written as under `--text`: the engine reads a
/// text's size in tokens as its bytes over four.
const TOKEN_BYTES: usize = 4;

/// A caller's requests as text, under `--text`: the tokens of its last
/// request and their text. A request that carries the last one on has the
/// tokens it adds written behind that text, as a conversation's next turn
/// is its last one and more. Any other request is written whole.
struct AsText {
    tokens: Vec<u32>,
    text: String,
}

impl AsText {
    /// The text of `tokens`: each token as four letters of its mix (`mix`),
    /// so two prompts' texts part where their tokens do, but for one pair
    /// of tokens in some 450,000.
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

/// A text cell's routing call: the same call for a request that holds its
/// prompt as text. A closure of its own over a route of its own: a cell
/// without `--text` runs the code it ran before this flag.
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

/// The load feed of a cell and the reports it publishes: one a worker.
struct Feed {
    feed: TestFeed,
    loads: HashMap<String, WorkerLoadResponse>,
}

/// A cell's path as `build` leaves it: the routing call, the load feed
/// where the cell publishes reports, and the engine's runtime on its path.
struct Built {
    routing: Routing,
    feed: Option<Feed>,
    /// The runtime Grand Central's task runs on, kept for the cell's
    /// life: `None` on the classic path, which starts no engine.
    runtime: Option<tokio::runtime::Runtime>,
}

/// The policy spec the controller of a cell under one holds: every model's
/// requests take their turns over the healthy workers.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const CONTROLLER_SPEC: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n";

/// Serves the stock controller on loopback ports for the cell's life, on a
/// thread and a runtime of its own, and answers its gateway listener's
/// address. The controller holds [`CONTROLLER_SPEC`] and a ready row for
/// each of `workers` workers of each model. Nobody probes a row, and
/// nobody polls its load.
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

/// A cell under a controller's address (`--path controller`): a gateway
/// started by the gateway's own start under the address of a controller the
/// bench serves ([`serve_controller`]), once it follows the cell's whole
/// fleet. Its routing call places a request as the regular HTTP router
/// places a single request there, and waits for the controller's answer on
/// the caller's thread.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn under_controller(cell: &Cell) -> Built {
    use smg::{app_context::AppContext, routers::common::bench_support::route_asked};

    assert!(
        cell.route == Route::Http && cell.policy == "round_robin" && !cell.reports,
        "a cell under a controller takes --route http, --policy round_robin and --reports false"
    );
    let single = !(cell.pair || cell.encode || cell.text || cell.ruled) && cell.end.is_none();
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
    // The follower's task writes the controller's list into the registry:
    // the cell waits for the whole fleet, ready.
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
        // The whole context is this call's, not two fields of it: the
        // link's keeper lives in the context, and a keeper that is dropped
        // empties the cell a request asks its controller through.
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

/// No such cell on a target that builds no controller.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn under_controller(_: &Cell) -> Built {
    panic!("the path controller is built on Linux and macOS alone")
}

/// The requests the gateway's selection series counts under the policy
/// value `controller` in `rendered`, the recorder's text: those a
/// controller's answer placed.
fn controller_placed(rendered: &str) -> u64 {
    let counted = |line: &&str| {
        line.starts_with("smg_worker_selection_total{") && line.contains("policy=\"controller\"")
    };
    let count = |line: &str| line.rsplit(' ').next()?.parse::<u64>().ok();
    rendered.lines().filter(counted).filter_map(count).sum()
}

/// A cell's path, built: a registry with the fleet, what a registration
/// leaves (under the classic policies the model's policy, each worker's
/// completion sink and the workers listed to the policies that keep a list
/// of them, under the engine none of the three), and the load feed the
/// monitor would publish. A classic pair cell's registry holds the two
/// side policies a pair gateway's start sets, and each model's fleet is
/// its two sides. On the engine's path the engine is started last.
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
        // The cell's workers are on the gRPC wire, and its settings say so:
        // a pair gateway of one router over gRPC plans the pair alone, where
        // one over HTTP plans single requests beside it. Only the engine's
        // document reads this.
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
    // A refused cell's document: the settings' own, under a limit.
    if let Some(refused) = cell.refused {
        refused.limit(&mut config);
    }
    let policies = match cell.path.as_str() {
        "classic" => {
            let policies = if cell.sticky {
                // The registry a gateway builds with the override on.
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
            // The registry a gateway builds with Grand Central on:
            // it makes no classic policy object, and a pair's two side
            // policies are not set on it.
            config.grand_central = true;
            Arc::new(PolicyRegistry::of_config(&config))
        }
        gone @ ("object" | "records") => {
            panic!("the path {gone} was removed from this bench: it runs the classic and the engine path")
        }
        other => panic!("no path {other}"),
    };
    if cell.encode {
        // The encode side as an encode gateway's start sets it on either
        // path: its own policy, or consistent hashing. Where the engine
        // places, the registry keeps the side's name alone, and an
        // encoder's selection is counted under it.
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
            // The pair's two sides stand doubted and the encoders do not.
            // One decode of another runtime stands idle beside them.
            for worker in fleets[1].iter().chain(&fleets[2]) {
                worker.set_stall(Some(StallReason::Wedged));
            }
            fleets.push(vec![other_runtime_decode(model)]);
        }
        for fleet in fleets {
            for worker in &fleet {
                registry.register(Arc::clone(worker)).unwrap();
                policies.on_worker_added(model, None);
                // The sink a registration gives a worker: the registry's own
                // under the classic policies, none where the engine places.
                worker.set_completion_sink(policies.worker_completion_sink());
                // A registration then lists the model's workers, as they
                // stand, to the model's policy: a cache-aware one gives
                // each a root in its string tree, any other keeps no list.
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
    // A registration lists a pair gateway's two sides as well, to the side
    // policies that keep a list: a cache-aware side gives its workers their
    // roots, and a `bucket` prefill side splits the request sizes over the
    // prefill workers. A gateway does so at each registration, and reads a
    // side's workers only where its policy keeps a list. The bench makes
    // the last registration's lists, once, and leaves that test to the two
    // calls, which make it themselves. A list holds a worker whether it is
    // ready or not.
    let (prefill, decode) = (
        registry.get_prefill_workers(),
        registry.get_decode_workers(),
    );
    policies.init_pd_cache_aware_policies(&prefill, &decode);
    policies.init_pd_bucket_policies(&prefill);
    // The feed's receiver goes to the registry's policies, and to the engine
    // on its path.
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
    // The engine path: the gateway's own start, with Grand Central
    // on in the cell's settings, behind the fleet's registration and, where
    // the cell publishes reports, the feed's first publication. The engine's
    // task runs on a runtime of its own thread, kept for the cell's life,
    // and its first step is waited for.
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
        // The engine's task takes the registry and the feed at its first
        // step. The cell waits for that step, behind a task of its own on
        // the runtime's one thread: every decision of a run then has the
        // reports at hand. A run under Callgrind may otherwise end ahead of
        // the step and decide with none.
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
        // The same request through the stage's admission, as a closure of
        // its own: an encode cell without `--admitted` runs the code it ran
        // before this flag, instruction for instruction.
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
    if let Some(refused) = cell.refused {
        // A closure of its own: every other cell runs the code it ran
        // before this flag. The stage's requests are the cell's prompts of
        // 1,024 tokens, with a small completion budget.
        let stage_of = |model: &String| {
            let (registry, policies) = (Arc::clone(&registry), Arc::clone(&policies));
            SelectionBench::regular(registry, policies, model, 1_024, 16)
        };
        let stages: Vec<SelectionBench> = models.iter().map(stage_of).collect();
        let status = refused.status();
        let routing: Routing = Box::new(move |tokens, turn| {
            let stage = &stages[(turn % stages.len() as u64) as usize];
            match stage.place_or_answer(Some(tokens)) {
                // A minute's first request: the limit has room for it.
                Ok(worker) => Some(Arc::as_ptr(&worker).addr()),
                // Every other is answered, and the answer is let go as a
                // route lets it go that sent it.
                Err(answer) => {
                    assert_eq!(answer.status().as_u16(), status, "the limit's answer");
                    Some(usize::from(status))
                }
            }
        });
        return Built {
            routing,
            feed,
            runtime,
        };
    }
    if pair && route == Route::Http {
        assert!(
            end.is_none(),
            "a pair cell on the HTTP route takes no --end"
        );
        // A closure of its own: a pair cell on the gRPC route runs the code
        // it ran before this route's.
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
        // The same routing on a route that tells the request's end, as a
        // closure of its own: a cell without `--end` runs the code it ran
        // before this flag, instruction for instruction.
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
    // A cell under a controller starts behind the controller's first
    // placement: until the session stands, the gateway's own engine decides.
    let mut ahead = 0u64;
    if cell.path == "controller" {
        let waited = Instant::now();
        while controller_placed(&recorder.render()) == 0 {
            assert!(
                waited.elapsed() < Duration::from_secs(20),
                "the controller placed no request"
            );
            black_box(routing(tokens_at(ahead), ahead));
            ahead += 1;
        }
    }
    // The path's first sight of the pool, untimed: what a registration and
    // the first request after it build once.
    let warm = (cell.workers as u64 * 8).max(4_096) * cell.models.max(1) as u64;
    for turn in 0..warm {
        assert!(
            routing(tokens_at(turn), turn).is_some(),
            "a fleet with a ready worker takes every request"
        );
    }
    recorder.run_upkeep();

    // The callers stand for the whole cell, as a serving process's threads
    // do: each makes its first decisions untimed (the buffers a path keeps
    // a thread, its metric handles), then one stretch at each start. A
    // stretch of zero decisions ends them.
    let stretch = AtomicU64::new(0);
    let start = Barrier::new(cell.callers + 1);
    let done = Barrier::new(cell.callers + 1);
    let busy_nanos = AtomicU64::new(0);
    let placed = AtomicU64::new(0);
    let allocated = AtomicU64::new(0);
    let publications = AtomicU64::new(0);
    let published = AtomicBool::new(false);
    let callers = AtomicU32::new(0);
    let (turns, returned) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut wall = Duration::ZERO;
    thread::scope(|scope| {
        // The monitor's side: the fleet's reports published again as a new
        // snapshot, each sampled at its publication.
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
                // A caller's own conversation, where the cell's requests
                // grow, and the worker its last request went to.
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
    let allocated_each = allocated.into_inner() as f64 / total as f64;
    let (turns, returned) = (turns.into_inner(), returned.into_inner());
    let return_rate = if turns == 0 {
        0.0
    } else {
        returned as f64 / turns as f64
    };
    if cell.text {
        // A line of its own, ahead of the cell's: the cell's line stands as
        // it was before this flag.
        println!("prompt=text");
    }
    if let Some(policy) = &cell.encode_policy {
        // The encode side's policy where the cell names one, on a line of
        // its own too: two encode cells' lines differ by nothing else.
        println!("encode_policy={policy}");
    }
    if cell.doubted {
        // The doubted fleet on a line of its own, as the two above.
        println!("fleet=doubted");
    }
    if cell.ruled {
        // The route's rule on a line of its own too.
        println!("rule=first-refused");
    }
    if let Some(refused) = cell.refused {
        // The limit's answer on a line of its own too.
        println!("refused={}", format!("{refused:?}").to_lowercase());
    }
    if cell.path == "controller" {
        // What the controller's answer placed, of every decision the cell
        // made, the untimed ones too, on a line of its own.
        let untimed = ahead + warm + CALLER_WARM * cell.models.max(1) as u64 * cell.callers as u64;
        let by_controller = controller_placed(&recorder.render());
        println!("controller_placed={by_controller} of={}", untimed + total);
    }
    if cell.sticky {
        // The override where the cell turns it on, on a line of its own too.
        println!("override=true");
    }
    println!(
        "path={} route={:?} policy={} workers={} callers={} reports={} not_ready={} ready={} overloaded={} models={} pair={} encode_side={} encode={} end={} keys={} prompts={} grow={} turns={} returned={} return_rate={:.4} publish_ms={} publications={} alloc_bytes_per_decision={:.2} decisions={} wall_s={:.3} decisions_per_s={:.0} ns_per_decision={:.1}",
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
        cell
            .end
            .map_or_else(|| "dropped".to_owned(), |end| format!("{end:?}").to_lowercase()),
        cell.keys,
        cell.prompts,
        cell.grow,
        turns,
        returned,
        return_rate,
        cell.publish_ms,
        publications.into_inner(),
        allocated_each,
        total,
        wall.as_secs_f64(),
        per_second,
        nanos
    );
}

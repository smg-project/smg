//! Benchmark `InProcess` on a gateway's worker lists. Each `CELLS` entry pairs a spec
//! with a request workload. For single requests, the default `InProcess::decide_at` asks for the
//! request and clock as needed. Report dispatch and completion through `DecisionGuard`
//! only for leased decisions. For specs that read load reports, the engine keeps the
//! latest snapshot from the channel supplied once by the host.
//! Timing excludes host routing, metrics and in-flight accounting.
//!
//! ```text
//! cargo bench -p smg-grand-central --features in-process --bench in_process -- \
//!     --cell power_of_two --workers 64 --callers 1 --decisions 1000000
//! ```
//!
//! By default each caller makes `--decisions` timed turns after warm-up.
//! Use a quiet machine for timings. For instructions per decision, run Callgrind twice
//! with one caller and `--upkeep-thread 0` to avoid allocator lock variation. Divide
//! the instruction difference by the `--decisions` difference to cancel fixed setup
//! and warm-up. Conversations' setup grows with the run: state one `--prepared` in both.
//! For fresh keys, both counts must exceed the list warm-up (see `measure`).
//!
//! For `--cold-kb N`, use one caller and Callgrind caches smaller than N KiB.
//! Each timed turn reads one byte per 64-byte line, then rewarms the stack.
//! A function's data misses then count lines it touches first per decision outside the warm
//! 16 KiB of stack, including data on the main thread's stack. Other callers can
//! warm shared lines. Reported times include the walk and cannot time a decision alone.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a bench binary: it stops on a broken setup and prints its result"
)]

#[path = "in_process/admission/admitted.rs"]
mod admitted;
#[path = "in_process/entry/by_answer.rs"]
mod by_answer;
#[path = "in_process/profile/composed.rs"]
mod composed;
#[path = "in_process/cache/conversations.rs"]
mod conversations;
#[path = "../tests/common/counting_alloc.rs"]
mod counting_alloc;
#[path = "in_process/lists/encode.rs"]
mod encode;
#[path = "in_process/entry/handed.rs"]
mod handed;
#[path = "in_process/profile/host.rs"]
mod host;
#[path = "in_process/cache/indexed.rs"]
mod indexed;
#[path = "in_process/profile/labelled.rs"]
mod labelled;
#[path = "in_process/lists/pair.rs"]
mod pair;
#[path = "in_process/entry/place.rs"]
mod place;
#[path = "in_process/runs/rebuilt.rs"]
mod rebuilt;
use place::priority;
#[path = "in_process/entry/ruled.rs"]
mod ruled;
// The program's `memcmp` and `bcmp`: a short compare's count follows no placement.
#[cfg(all(
    target_os = "linux",
    target_env = "gnu",
    not(target_feature = "crt-static")
))]
#[path = "common/short_compare.rs"]
mod short_compare;
#[path = "in_process/profile/signals.rs"]
mod signals;
#[path = "../tests/common/spans.rs"]
mod spans;
#[path = "in_process/cache/texts.rs"]
mod texts;
#[path = "in_process/runs/threads.rs"]
mod threads;
#[path = "in_process/admission/waited.rs"]
mod waited;
#[path = "in_process/entry/worded.rs"]
mod worded;

#[cfg(any(target_env = "msvc", target_env = "musl"))]
use std::alloc::System as Allocator;
use std::{
    cell::OnceCell,
    collections::HashMap,
    env,
    hint::black_box,
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Arc, Barrier, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};

use counting_alloc::{calls, Counting};
use parking_lot::{Condvar, Mutex};
use smg_grand_central::{
    document::{
        AppliedSpec, Bounds, IndexKind, KeySourceSpec, PickSpec, PickStage, PolicySpec,
        ProfileNames, ProfileSpec, RoutingKeySpec, RulePlaced, ScoreSpec, ShadowSpec, TenantSpec,
        MANUAL_SESSION_HEADER,
    },
    engine::{
        Decided, FixedFacts, Header, Identity, InProcess, InTheWay, LendsLists, Phase, Place,
        PlaceRequest, Plain, PromptEntry, PublishedList, Request, RequestFacts, RequestMaker,
        SessionExpiry, TokenKey, WorkerId, WorkerLists, DRAW_FROM,
    },
    policies::{
        consistent_hashing::{Head, LentRing},
        power_of_two::PowerOfTwoMetric,
    },
    stages::StageRegistry,
    store::GatewayId,
    tracking::{DecisionGuard, Outcome, Side, TransportClass},
};
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::{one_rank_load, TestFeed},
    model_card::ModelCard,
    runtime::PoolRoutingSummary,
    test_support::{no_health_check, ready_worker},
    worker::{LoadReportSource, WorkerLoadResponse, WorkerStatus, WorkerType},
};
// Match the gateway's allocator on the same targets because it affects decision cost.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
use tikv_jemallocator::Jemalloc as Allocator;

#[global_allocator]
static GLOBAL: Counting<Allocator> = Counting(Allocator);

/// Keep the gateway settings in sync with the controller binary (`tests/binary.rs`).
#[cfg(all(
    not(target_env = "msvc"),
    not(target_env = "musl"),
    not(target_vendor = "apple")
))]
#[expect(unsafe_code, reason = "the allocator reads this symbol")]
#[export_name = "_rjem_malloc_conf"]
pub static MALLOC_CONF: &[u8; 100] =
    b"background_thread:true,dirty_decay_ms:10000,muzzy_decay_ms:0,narenas:16,oversize_threshold:33554432\0";

const MODEL: &str = "bench-model";

fn address(at: usize) -> String {
    format!("http://worker-{at:04}:8000")
}

const CALLER_WARM: u64 = 256;

type Turns = fn(&Host, &Barrier, u64, u64) -> (u64, u64, u64);

#[derive(Clone, Copy)]
struct Cell {
    behind: fn(&InProcess),
    caller: Option<Turns>,
    catalog: fn() -> StageRegistry,
    document: fn() -> PolicySpec,
    fits: fn(&Run),
    name: &'static str,
    /// Plainness must be independent of the seed. The host caches the result for seed zero.
    request: fn(u64) -> Request<'static>,
    /// Seeding spec whose pins are placed before `document` is applied.
    seeds: Option<fn() -> PolicySpec>,
    stores: fn(&Run, &InProcess),
    unread: bool,
    words: fn() -> String,
}

impl Cell {
    const PLAIN: Self = Self {
        behind: |_| (),
        caller: None,
        catalog: labelled::catalog,
        document: || preset("round_robin"),
        fits: |_| (),
        name: "",
        request: plain,
        seeds: None,
        stores: |_, _| (),
        unread: false,
        words: String::new,
    };

    fn single_request(&self) -> bool {
        !self.name.starts_with("pair_") && !self.name.starts_with("encode_")
    }

    fn uses_standard_loop(&self) -> bool {
        self.single_request() && self.caller.is_none()
    }

    fn first_binding_takes_every_turn(&self) -> bool {
        let asked = &(self.document)().bindings[0].matcher;
        let longest = conversations::FULL;
        let holds_every_prompt = |bounds: Option<&Bounds<u32>>| {
            bounds.is_none_or(|bounds| {
                bounds.min.is_none_or(|min| min == 0)
                    && bounds.max.is_none_or(|max| max as usize >= longest)
            })
        };
        matches!(asked.model.as_str(), "*" | MODEL)
            && asked.tenant.is_none()
            && asked.priority.is_none()
            && asked.header.is_none()
            && holds_every_prompt(asked.prompt_tokens.as_ref())
            && holds_every_prompt(asked.uncached_tokens.as_ref())
    }

    fn named(name: &str) -> Self {
        let named = CELLS.iter().find(|cell| cell.name == name);
        *named.unwrap_or_else(|| panic!("no cell {name}"))
    }
}

const CELLS: &[Cell] = &[
    Cell {
        name: "bucket",
        document: || preset("bucket"),
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware",
        document: || preset("cache_aware"),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_body",
        document: || preset("cache_aware"),
        behind: conversations::lends,
        caller: Some(conversations::caller_sized),
        fits: fits_the_one_call,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_by_rows",
        document: by_rows,
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        catalog: by_profile,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_by_size",
        document: by_size,
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_decayed",
        document: || affinity_with("decay", 0.5),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_tempered",
        document: || affinity_with("temperature", 0.3),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_text",
        document: || preset("cache_aware"),
        behind: texts::lends,
        caller: Some(texts::caller),
        fits: texts::fits,
        words: texts::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_text_shared",
        document: || preset("cache_aware"),
        behind: texts::lends_shared,
        caller: Some(texts::caller),
        fits: texts::fits_shared,
        words: texts::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_whole",
        document: handed_whole,
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_held",
        document: || preset("cache_aware"),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        stores: conversations::held,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_held_by_estimate",
        document: || by_the_estimate(by_size()),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: fits_the_one_call,
        stores: conversations::held,
        catalog: by_profile,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_held_decayed",
        document: || affinity_with("decay", 0.5),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        stores: conversations::held,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_held_tempered",
        document: || affinity_with("temperature", 0.3),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        stores: conversations::held,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_held_credited",
        document: credited,
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        stores: conversations::held,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_one_prompt",
        document: || preset("cache_aware"),
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_one_prompt_beside",
        document: || preset("cache_aware"),
        behind: indexed::lends_both,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_one_prompt_served",
        document: || preset("cache_aware"),
        behind: indexed::lends_tokens,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_indexed",
        document: || preset("cache_aware"),
        behind: indexed::keeps,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_indexed_accounted",
        document: accounted,
        behind: indexed::keeps,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_recorded",
        document: || keyed_by_block("cache_aware"),
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_sessions",
        document: || sessions_over("cache_aware", RulePlaced::Untold),
        behind: sessions,
        request: session,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_sessions_lent",
        document: || sessions_over("cache_aware", RulePlaced::Untold),
        behind: |engine| {
            sessions(engine);
            conversations::lends(engine);
        },
        request: session,
        ..Cell::PLAIN
    },
    Cell {
        name: "cache_aware_sessions_told",
        document: || sessions_over("cache_aware", RulePlaced::Told),
        behind: sessions,
        request: session,
        ..Cell::PLAIN
    },
    Cell {
        name: "composed",
        document: composed::document,
        catalog: composed::catalog,
        words: composed::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "consistent_hashing",
        document: || preset("consistent_hashing"),
        request: keyed,
        ..Cell::PLAIN
    },
    Cell {
        name: "consistent_hashing_by_header",
        document: consistent_hashing_by_header,
        request: keyed_with_header,
        ..Cell::PLAIN
    },
    Cell {
        name: "consistent_hashing_no_key",
        document: || preset("consistent_hashing"),
        ..Cell::PLAIN
    },
    Cell {
        name: "consistent_hashing_by_header_no_key",
        document: consistent_hashing_by_header,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_cache_aware",
        document: encode::holding,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_held_least_load",
        document: || encode::of("least_load"),
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_least_load",
        document: || encode::of("least_load"),
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_bucket",
        document: || encode::of("bucket"),
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_power_of_two",
        document: || encode::of("power_of_two"),
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_prefix_hash",
        document: || encode::of("prefix_hash"),
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_ring",
        document: encode::ringed,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_ring_own",
        document: encode::ringed,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_ring_prepared",
        document: encode::ringed,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_round_robin",
        document: || encode::of("round_robin"),
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_round_robin_by_size",
        document: || behind_a_size(encode::of("round_robin")),
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_signal_cost",
        document: signals::encode_document,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "encode_vision_round_robin",
        document: || encode::of("round_robin"),
        request: encode::seeing,
        words: encode::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_filter",
        document: || host::filter(preset("consistent_hashing"), host::SILENT_FILTER),
        request: keyed,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_filter_hinted",
        document: || host::filter(preset("consistent_hashing"), host::FILTER),
        request: keyed,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_owner",
        document: || host::owner(preset("consistent_hashing")),
        request: keyed,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_picker",
        document: || host::picker(preset("consistent_hashing"), host::SILENT_PICKER),
        request: keyed,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_picker_hinted",
        document: || host::picker(preset("consistent_hashing"), host::PICKER),
        request: keyed,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer",
        document: || host::scorer(preset("power_of_two"), host::SILENT_SCORER),
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer_hinted",
        document: || host::scorer(preset("power_of_two"), host::SCORER),
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer_keyed",
        document: || host::scorer(preset("consistent_hashing"), host::SCORER),
        request: keyed,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer_whole",
        document: || host::scorer(preset("least_load"), host::SCORER),
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load",
        document: || preset("least_load"),
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_unread",
        document: || preset("least_load"),
        fits: fits_least_load_unread,
        unread: true,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_excluded",
        document: || preset("least_load"),
        request: excluded_quarter,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_stalled",
        document: || preset("least_load"),
        request: stalled_half,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_beside_a_keyed_ring",
        document: || beside_a_keyed_ring("least_load"),
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_ring_canary",
        document: ring_canary,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_rows_canary",
        document: || rows_canary(None),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_rows_canary_left",
        document: || rows_canary(Some("x-canary")),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "manual",
        document: || preset("manual"),
        behind: sessions,
        request: session,
        ..Cell::PLAIN
    },
    Cell {
        name: "manual_no_key",
        document: || preset("manual"),
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_consistent_hashing_bounded",
        document: || pair::of("consistent_hashing"),
        request: pair::bounded,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_consistent_hashing_no_key",
        document: || pair::of("consistent_hashing"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_ring_decode_no_key",
        document: ring_decode,
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load_on_runtime",
        document: || preset("least_load"),
        behind: states_runtimes,
        request: on_runtime,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_cache_aware",
        document: || pair::of("cache_aware"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_cache_aware_conversations",
        document: || pair::of("cache_aware"),
        request: pair::request,
        caller: Some(pair::conversing),
        fits: pair::fits,
        words: pair::returned,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_cache_aware_trees",
        document: || pair::of("cache_aware"),
        request: pair::request,
        behind: pair::lends,
        caller: Some(pair::conversing),
        fits: pair::fits,
        words: pair::returned,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_cache_aware_unnamed_lent",
        document: || pair::of("cache_aware"),
        request: pair::request,
        behind: pair::lends,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_cache_aware_text_lent",
        document: || pair::of("cache_aware"),
        request: pair::of_text,
        behind: pair::lends,
        ..Cell::PLAIN
    },
    Cell {
        name: pair::DEFAULT,
        document: || pair::of("round_robin"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_decode_later",
        document: || pair::of("round_robin"),
        request: pair::later,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_host_scorer",
        document: || host::scorer(pair::of("power_of_two"), host::SILENT_SCORER),
        request: pair::request,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_host_scorer_hinted",
        document: || host::scorer(pair::of("power_of_two"), host::SCORER),
        request: pair::request,
        catalog: host::catalog,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_least_load",
        document: || pair::of("least_load"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_bucket",
        document: || pair::of("bucket"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_passthrough",
        document: || pair::of("passthrough"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_prefix_hash",
        document: || pair::of("prefix_hash"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_power_of_two",
        document: || pair::of("power_of_two"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_power_of_two_by_size",
        document: || pair_by_size("power_of_two"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_power_of_two_fewest_sessions",
        document: || pair_two_by("fewest-sessions"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_power_of_two_requests",
        document: || pair_two_by("least-requests"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_power_of_two_prefix_affinity",
        document: || pair_two_by("prefix-affinity"),
        fits: |run| assert!(run.entry == "place", "the one call hashes the prompt"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_power_of_two_sessions",
        document: || pair::kept_over("power_of_two"),
        request: pair::returning,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_random",
        document: || pair::of("random"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_random_sessions",
        document: || pair::kept_over("random"),
        request: pair::returning,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin",
        document: || pair::of("round_robin"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_beside_a_decode_ring",
        document: pair_beside_a_decode_ring,
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_beside_least_load",
        document: pair_beside_least_load,
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_bounded",
        document: || pair::of("round_robin"),
        request: pair::bounded,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_by_estimate",
        document: || by_the_estimate(pair_by_size("round_robin")),
        fits: |run| assert!(run.entry == "place", "the one call takes the estimate"),
        request: pair::request,
        catalog: by_profile,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_by_size",
        document: || pair_by_size("round_robin"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_later",
        document: || pair::of("round_robin"),
        request: pair::later,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_later_by_size",
        document: || pair_by_size("round_robin"),
        request: pair::later,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_on_runtime",
        document: || pair::of("round_robin"),
        behind: states_runtimes,
        request: pair::on_runtime,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_past_least_load",
        document: pair_past_least_load,
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_round_robin_three_sided",
        document: encode::ringed,
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_sessions",
        document: pair::kept,
        request: pair::returning,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_sessions_later",
        document: pair::sessions,
        request: pair::session_later,
        words: pair::call_claims,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_sessions_three_sided",
        document: pair::kept_three_sided,
        request: pair::returning,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_signal_cost",
        document: signals::pair_document,
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "passthrough",
        document: || preset("passthrough"),
        ..Cell::PLAIN
    },
    Cell {
        name: "passthrough_by_size",
        document: || sized("passthrough"),
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two",
        document: || preset("power_of_two"),
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_by_size",
        document: || sized("power_of_two"),
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_by_size_beside_a_ring",
        document: drawn_beside_a_ring,
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_by_size_beside_two_rings",
        document: drawn_beside_two_rings,
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_by_tenant",
        document: || by_tenant("power_of_two"),
        catalog: stating_tenants,
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_fewest_sessions",
        document: || two_by("fewest-sessions"),
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_held_by_size",
        document: || sized("power_of_two"),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: fits_the_one_call,
        stores: conversations::held,
        catalog: by_profile,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_held_by_estimate",
        document: || by_the_estimate(sized("power_of_two")),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: fits_the_one_call,
        stores: conversations::held,
        catalog: by_profile,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_requests",
        document: || two_by("least-requests"),
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_retry",
        document: || preset("power_of_two"),
        request: retried,
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_retry_beside_rotation",
        document: two_beside_rotation,
        request: retried,
        ..Cell::PLAIN
    },
    Cell {
        name: "prefix_affinity_fewest_sessions",
        document: || affinity_by("fewest-sessions"),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "prefix_affinity_requests",
        document: || affinity_by("least-requests"),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "prefix_hash",
        document: || preset("prefix_hash"),
        request: keyed,
        ..Cell::PLAIN
    },
    Cell {
        name: "prefix_hash_prompt",
        document: || preset("prefix_hash"),
        ..Cell::PLAIN
    },
    Cell {
        name: "prefix_hash_prompt_64_heads",
        document: many_heads,
        ..Cell::PLAIN
    },
    Cell {
        name: "random",
        document: || preset("random"),
        ..Cell::PLAIN
    },
    Cell {
        name: "random_beside_turns_on_runtime",
        document: random_beside_turns,
        behind: states_runtimes,
        request: on_runtime,
        ..Cell::PLAIN
    },
    Cell {
        name: "random_by_size",
        document: || sized("random"),
        ..Cell::PLAIN
    },
    Cell {
        name: "random_on_runtime",
        document: || preset("random"),
        behind: states_runtimes,
        request: on_runtime,
        ..Cell::PLAIN
    },
    Cell {
        name: "random_sessions_no_key",
        document: || sessions_over("random", RulePlaced::Untold),
        ..Cell::PLAIN
    },
    Cell {
        name: "resident_work",
        document: resident_work,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin",
        document: || preset("round_robin"),
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_beside_a_keyed_ring",
        document: || beside_a_keyed_ring("round_robin"),
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_bounded",
        document: || preset("round_robin"),
        request: bounded,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_by_size",
        document: || sized("round_robin"),
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_by_tenant",
        document: || by_tenant("round_robin"),
        catalog: stating_tenants,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_cost",
        document: round_robin_cost,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_on_runtime",
        document: || preset("round_robin"),
        behind: states_runtimes,
        request: on_runtime,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_on_realtime",
        document: || preset("round_robin"),
        behind: states_realtime,
        request: on_realtime,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_retry",
        document: || preset("round_robin"),
        request: retried,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_sessions",
        document: || sessions_over("round_robin", RulePlaced::Untold),
        behind: sessions,
        request: session,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_sessions_no_key",
        document: || sessions_over("round_robin", RulePlaced::Untold),
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin_sessions_first",
        document: || sessions_over("round_robin", RulePlaced::Told),
        request: first_of_its_key,
        ..Cell::PLAIN
    },
    Cell {
        name: "session_affinity_sessions",
        document: session_affinity_sessions,
        behind: sessions,
        request: session,
        ..Cell::PLAIN
    },
    Cell {
        name: "session_affinity_pinned",
        document: session_affinity_pinned,
        behind: sessions,
        fits: fits_session_affinity_pinned,
        request: session,
        seeds: Some(session_affinity_seed),
        ..Cell::PLAIN
    },
    Cell {
        name: "sent_cost",
        document: sent_cost,
        ..Cell::PLAIN
    },
    Cell {
        name: "signal_cost",
        document: signals::document,
        ..Cell::PLAIN
    },
];

fn preset(name: &str) -> PolicySpec {
    PolicySpec::preset(name).expect("a preset's name")
}

fn random_beside_turns() -> PolicySpec {
    let mut document = preset("random");
    let turns = preset("round_robin").profiles.into_values().next();
    let turns = turns.expect("the preset's profile");
    document.profiles.insert("turns".to_owned(), turns);
    document
}

fn keyed_by_block(name: &str) -> PolicySpec {
    let mut document = preset(name);
    let applied = AppliedSpec::validate(&document).expect("a preset validates");
    let (block, deepest) = (applied.block_size(), document.view.max_block_hashes);
    document.view.boundaries = (1..=deepest).map(|blocks| blocks * block).collect();
    document.index.entry("*".into()).or_default().kind = IndexKind::Hash;
    document
}

fn many_heads() -> PolicySpec {
    let mut document = preset("prefix_hash");
    document.view.boundaries = (1..=64).map(|at| at * 16).collect();
    document
}

fn by_size() -> PolicySpec {
    let mut document = preset("cache_aware");
    let plain = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let plain = serde_json::from_str(plain).expect("a profile");
    document.profiles.insert("plain".to_owned(), plain);
    let mut long = document.bindings[0].clone();
    long.profile = Some("plain".into());
    long.matcher.prompt_tokens = serde_json::from_str(r#"{"min":1000000}"#).ok();
    document.bindings.insert(0, long);
    document
}

fn by_rows() -> PolicySpec {
    let mut document = by_size();
    let mut narrow = document.profiles["cache_aware"].clone();
    narrow.pick = serde_json::from_str(r#"{"best":{"sample":1}}"#).expect("a picker");
    document.profiles.insert("plain".to_owned(), narrow);
    document
}

fn by_profile() -> StageRegistry {
    StageRegistry::builtin().asking_by_placing_calls()
}

fn sized(name: &str) -> PolicySpec {
    let mut document = preset(name);
    let rest = document.bindings[0].clone();
    let asks = &mut document.bindings[0];
    asks.matcher.prompt_tokens = serde_json::from_str(r#"{"max":1000000}"#).ok();
    document.bindings.push(rest);
    document
}

fn consistent_hashing_by_header() -> PolicySpec {
    let mut document = preset("consistent_hashing");
    document.view.headers.push(MANUAL_SESSION_HEADER.to_owned());
    let ring = document.profiles["consistent_hashing"].clone();
    document.profiles.insert("session".to_owned(), ring);
    let mut keyed = document.bindings[0].clone();
    keyed.profile = Some("session".into());
    keyed.matcher.header =
        serde_json::from_str(&format!(r#"{{"name":"{MANUAL_SESSION_HEADER}"}}"#))
            .expect("a header match");
    document.bindings.insert(0, keyed);
    document
}

fn by_tenant(name: &str) -> PolicySpec {
    let mut document = preset(name);
    document
        .tenants
        .insert("another".to_owned(), TenantSpec::default());
    let mut asks = document.bindings[0].clone();
    asks.matcher.tenant = Some("another".to_owned());
    document.bindings.insert(0, asks);
    document
}

fn stating_tenants() -> StageRegistry {
    labelled::catalog().stating_tenants()
}

fn by_the_estimate(mut document: PolicySpec) -> PolicySpec {
    let asks = &mut document.bindings[0].matcher;
    asks.uncached_tokens = asks.prompt_tokens.take();
    document
}

fn fits_the_one_call(run: &Run) {
    conversations::fits(run);
    assert!(
        run.entry == "place",
        "the cell's callers ask the one call, which takes the estimate: --entry place"
    );
}

fn drawn_beside_a_ring() -> PolicySpec {
    let mut document = sized("power_of_two");
    let ring = preset("prefix_hash").profiles.into_values().next();
    let ring = ring.expect("the preset's profile");
    document.profiles.insert("ring".to_owned(), ring);
    let mut long = document.bindings[0].clone();
    long.profile = Some("ring".into());
    long.matcher.prompt_tokens = serde_json::from_str(r#"{"min":1000000}"#).ok();
    document.bindings.insert(0, long);
    document
}

fn drawn_beside_two_rings() -> PolicySpec {
    let mut document = drawn_beside_a_ring();
    let mut deep = document.profiles["ring"].clone();
    let by_depth = r#"[{"consistent-hash":{"prefix_tokens":512}}]"#;
    deep.score = serde_json::from_str(by_depth).expect("a scorer");
    document.profiles.insert("deep".to_owned(), deep);
    let mut longest = document.bindings[0].clone();
    longest.profile = Some("deep".into());
    longest.matcher.prompt_tokens = serde_json::from_str(r#"{"min":2000000}"#).ok();
    document.bindings.insert(0, longest);
    document
}

fn beside_a_keyed_ring(name: &str) -> PolicySpec {
    let mut document = preset("consistent_hashing");
    let mut own = preset(name);
    document.profiles.append(&mut own.profiles);
    let mut binding = own.bindings.remove(0);
    MODEL.clone_into(&mut binding.matcher.model);
    document.bindings.insert(0, binding);
    document
}

fn ring_canary() -> PolicySpec {
    let mut document = preset("least_load");
    let ring = preset("prefix_hash").profiles.into_values().next();
    let ring = ring.expect("the preset's profile");
    document.profiles.insert("ring".to_owned(), ring);
    let canary = r#"{"profile":"ring","percent":100}"#;
    document.bindings[0].canary = serde_json::from_str(canary).ok();
    document
}

fn rows_canary(header: Option<&str>) -> PolicySpec {
    let mut document = preset("least_load");
    let aware = preset("cache_aware");
    document.view = aware.view;
    document.index = aware.index;
    let rows = aware.profiles.into_values().next();
    let rows = rows.expect("the preset's profile");
    document.profiles.insert("rows".to_owned(), rows);
    let by = match header {
        Some(name) => {
            document.view.headers.push(name.to_owned());
            format!(r#""header":{{"name":"{name}"}}"#)
        }
        None => r#""percent":100"#.to_owned(),
    };
    let canary = format!(r#"{{"profile":"rows",{by}}}"#);
    document.bindings[0].canary = serde_json::from_str(&canary).ok();
    document
}

fn pair_by_size(name: &str) -> PolicySpec {
    behind_a_size(pair::of(name))
}

fn behind_a_size(mut document: PolicySpec) -> PolicySpec {
    let prefill = document.profiles.get("prefill").cloned();
    let prefill = prefill.expect("the pair's prefill profile");
    document.profiles.insert("long".to_owned(), prefill);
    let mut long = document.bindings[0].clone();
    let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
        panic!("the binding names its profiles by side");
    };
    sides.insert("prefill".to_owned(), "long".to_owned());
    long.matcher.prompt_tokens = serde_json::from_str(r#"{"min":1000000}"#).ok();
    document.bindings.insert(0, long);
    document
}

fn pair_past_least_load() -> PolicySpec {
    let mut document = pair_by_size("round_robin");
    let scored = pair::of("least_load").profiles.remove("prefill");
    let scored = scored.expect("the pair's prefill profile");
    document.profiles.insert("long".to_owned(), scored);
    document
}

fn pair_beside_least_load() -> PolicySpec {
    let mut document = pair_past_least_load();
    let other = &mut document.bindings[0].matcher;
    other.prompt_tokens = None;
    "another-model".clone_into(&mut other.model);
    document
}

fn pair_beside_a_decode_ring() -> PolicySpec {
    let mut document = pair_by_size("round_robin");
    let ring = preset("consistent_hashing").profiles.into_values().next();
    let ring = ring.expect("the preset's profile");
    document.profiles.insert("ring".to_owned(), ring);
    let mut other = document.bindings[1].clone();
    "another-model".clone_into(&mut other.matcher.model);
    let Some(ProfileNames::Sides(sides)) = &mut other.profile else {
        panic!("the binding names its profiles by side");
    };
    sides.insert("decode".to_owned(), "ring".to_owned());
    document.bindings.insert(0, other);
    document
}

fn two_beside_rotation() -> PolicySpec {
    let mut document = preset("power_of_two");
    let turns = r#"{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}"#;
    let turns = serde_json::from_str(turns).expect("a profile");
    document.profiles.insert("turns".to_owned(), turns);
    let mut other = document.bindings[0].clone();
    other.profile = Some("turns".into());
    "another-model".clone_into(&mut other.matcher.model);
    document.bindings.insert(0, other);
    document
}

fn ring_decode() -> PolicySpec {
    PolicySpec::pair_presets("round_robin", "consistent_hashing").expect("a preset's name")
}

fn resident_work() -> PolicySpec {
    let metric = PowerOfTwoMetric::ResidentTokens {
        request_tokens: 2_048,
    };
    PolicySpec::power_of_two(metric).expect("a form of the preset")
}

fn two_by(scorer: &str) -> PolicySpec {
    let mut document = preset("power_of_two");
    let profile = document.profiles.get_mut("power_of_two");
    let profile = profile.expect("the preset's profile");
    profile.score = vec![scorer.into()];
    document
}

fn pair_two_by(scorer: &str) -> PolicySpec {
    let mut document = pair::of("power_of_two");
    for profile in document.profiles.values_mut() {
        profile.score = vec![scorer.into()];
    }
    document
}

fn prefix_affinity_slot(profile: &mut ProfileSpec) -> &mut ScoreSpec {
    profile
        .score
        .iter_mut()
        .find(|stage| stage.name() == "prefix-affinity")
        .expect("the preset's prefix-affinity scorer")
}

fn affinity_with(parameter: &str, value: f32) -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let stage = |text: &str| -> ScoreSpec { serde_json::from_str(text).expect("a scorer") };
    let slot = prefix_affinity_slot(profile);
    let plain = stage(r#"{"prefix-affinity":{"weight":4}}"#);
    assert_eq!(*slot, plain, "the preset's prefix-affinity scorer");
    *slot = stage(&format!(
        r#"{{"prefix-affinity":{{"weight":4,"{parameter}":{value}}}}}"#
    ));
    document
}

fn handed_whole() -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let first = r#"{"warmup-slice":{"weight":8}}"#;
    let second = r#"{"warmup-slice":{"weight":1,"secs":7}}"#;
    profile
        .score
        .insert(0, serde_json::from_str(first).expect("a scorer"));
    profile
        .score
        .push(serde_json::from_str(second).expect("a scorer"));
    let engine = document.validate().expect("cache_aware_whole validates");
    assert_eq!(
        engine.affinity_rows_cap(MODEL, Phase::Single),
        0,
        "cache_aware_whole must hand the whole affinity column"
    );
    document
}

fn affinity_by(scorer: &str) -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let affinity = r#"{"prefix-affinity":{"weight":4}}"#;
    profile.score = vec![
        serde_json::from_str(affinity).expect("a scorer"),
        scorer.into(),
    ];
    document
}

fn accounted() -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let stage = |text: &str| -> ScoreSpec { serde_json::from_str(text).expect("a scorer") };
    let slot = prefix_affinity_slot(profile);
    let plain = stage(r#"{"prefix-affinity":{"weight":4}}"#);
    assert_eq!(*slot, plain, "the preset's prefix-affinity scorer");
    *slot = stage(r#"{"prefix-affinity":{"weight":4,"accounting_ttl_ms":60000}}"#);
    document
}

fn credited() -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let stage = |text: &str| -> ScoreSpec { serde_json::from_str(text).expect("a scorer") };
    let slot = prefix_affinity_slot(profile);
    let plain = stage(r#"{"prefix-affinity":{"weight":4}}"#);
    assert_eq!(*slot, plain, "the preset's prefix-affinity scorer");
    *slot = stage(r#"{"prefix-affinity":{"weight":4,"spill":{"uncached_credit":true}}}"#);
    document
}

fn round_robin_cost() -> PolicySpec {
    let mut document = preset("round_robin");
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
        "unreported":"missing-as-zero"}}"#;
    let profile = document.profiles.get_mut("round_robin");
    let profile = profile.expect("the preset's profile");
    profile.score = vec![serde_json::from_str(cost).expect("a scorer")];
    document
}

fn sent_cost() -> PolicySpec {
    let mut document = preset("least_load");
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1,
        "sent.requests":1000,"sent.tokens":1},"unreported":"missing-as-zero"}}"#;
    let profile = document.profiles.get_mut("least_load");
    let profile = profile.expect("the preset's profile");
    profile.score = vec![serde_json::from_str(cost).expect("a scorer")];
    document
}

fn sessions_over(name: &str, kept: RulePlaced) -> PolicySpec {
    let mut document = preset("manual");
    document.profiles = preset(name).profiles;
    let binding = &mut document.bindings[0];
    binding.profile = Some(name.into());
    let rule = document.sessions.get_mut("manual").expect("the stock rule");
    rule.assignment = smg_grand_central::document::Assignment::Delegate;
    rule.rule_placed = kept;
    document
}

fn session_affinity_sessions() -> PolicySpec {
    let mut document = sessions_over("least_load", RulePlaced::Untold);
    let profile = document
        .profiles
        .get_mut("least_load")
        .expect("the preset's profile");
    profile.score.insert(0, "session-affinity".into());
    document
}

/// `session-affinity` alone under `best` with no sessions rule: timed requests score armed pins.
fn session_affinity_pinned() -> PolicySpec {
    let mut document = preset("random");
    let mut header = KeySourceSpec::default();
    header.header = Some(MANUAL_SESSION_HEADER.into());
    document.view.routing_key = Some(RoutingKeySpec::of(vec![header]));
    let profile = document
        .profiles
        .values_mut()
        .next()
        .expect("the preset's profile");
    *profile =
        serde_json::from_str::<ProfileSpec>(r#"{"score":["session-affinity"],"pick":"best"}"#)
            .expect("the session-affinity profile");
    document
}

fn fits_session_affinity_pinned(run: &Run) {
    assert!(
        !run.new_keys,
        "--new-keys: session_affinity_pinned measures returning pinned sessions"
    );
    assert!(
        rebuilt::word().is_empty(),
        "--rebuild: session_affinity_pinned does not rebuild specs"
    );
    assert!(
        run.engines == 1,
        "--engines: session_affinity_pinned seeds one engine"
    );
    assert!(
        run.unready == 0,
        "--unready: session_affinity_pinned expects every worker ready"
    );
    assert!(
        run.labels == 0,
        "--labels: session_affinity_pinned pins across the full pool"
    );
    assert!(
        !run.overloaded,
        "--overloaded: session_affinity_pinned expects healthy workers"
    );
    assert!(
        run.admission.is_none(),
        "--admission: session_affinity_pinned runs without admissions"
    );
    assert!(
        run.limit.is_none(),
        "--limit: session_affinity_pinned runs without rate limits"
    );
}

fn session_affinity_seed() -> PolicySpec {
    let mut document = sessions_over("round_robin", RulePlaced::Untold);
    let rule = document.sessions.get_mut("manual").expect("the stock rule");
    rule.ttl_s = u32::MAX;
    document
}

fn seed_pinned_sessions(
    mut host: Host,
    document: &mut PolicySpec,
    validate: &dyn Fn(&PolicySpec) -> AppliedSpec,
    workers: &Arc<[Arc<dyn Worker>]>,
) -> Host {
    for seed in session_seeds() {
        assert!(place::keyed(&host, session_key(seed)).is_some(), "seed pin");
    }
    let count = SESSIONS.get().map_or(0, Vec::len);
    assert_eq!(host.engine.spec().engine().sessions().len(), count);
    document.generation += 1;
    host.engine
        .apply(validate(document))
        .expect("apply session-affinity spec");
    assert_eq!(host.engine.spec().engine().sessions().len(), count);
    // Publish again after apply, reusing the summary so the old list drops.
    host.list = published_with(workers, host.list.summary().cloned());
    for seed in 0..(workers.len() as u64).min(16) {
        let (pins, expiry) = host
            .engine
            .spec()
            .engine()
            .sessions()
            .held(session(seed).facts.session())
            .expect("seeded pin");
        assert_eq!(expiry, SessionExpiry::Never);
        assert_ne!(pins[0], WorkerId(0));
        let headers = [(MANUAL_SESSION_HEADER, session_key(seed))];
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
        request.prompt.tokens = Some(&place::PROMPT);
        request.prompt.entry = Some(&place::Whole);
        request.headers = &headers;
        let placement = host.engine.place(&request).expect("scored pin places");
        assert_eq!(placement.id(), pins[0]);
    }
    host
}

static SESSIONS: OnceLock<Vec<(String, smg_grand_central::engine::PromptHashes)>> = OnceLock::new();

fn sessions(engine: &InProcess) {
    use smg_grand_central::engine::{DecisionEngine, HashSeeds};
    let one = |at: u32| {
        let tokens: Vec<u32> = (at * 100_000..at * 100_000 + 1_024).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        (format!("session-{at:04}"), hashes)
    };
    SESSIONS.get_or_init(|| (0..4_096).map(one).collect());
}

fn session(seed: u64) -> Request<'static> {
    let sessions = SESSIONS.get().expect("the cell's sessions");
    let (key, prompt) = &sessions[(seed % sessions.len() as u64) as usize];
    let mut request = plain(seed);
    request.facts.session_key = Identity::plain(key);
    request.facts.session_counted = true;
    prompt.write_to(&mut request.facts);
    request
}

fn keeps_sessions() -> bool {
    SESSIONS.get().is_some()
}

/// Must select the same key as `session`. With `place_keyed` the engine derives it
/// from the header as in the gateway.
fn session_key(seed: u64) -> &'static str {
    let sessions = SESSIONS.get().expect("the cell's sessions");
    &sessions[(seed % sessions.len() as u64) as usize].0
}

fn session_seeds() -> impl Iterator<Item = u64> {
    0..SESSIONS.get().map_or(0, Vec::len) as u64
}

fn seed_digits(seed: u64, digits: &mut [u8; 16]) -> &str {
    for (at, digit) in digits.iter_mut().enumerate() {
        let nibble = (seed >> (60 - 4 * at)) & 0xf;
        *digit = b"0123456789abcdef"[nibble as usize];
    }
    std::str::from_utf8(digits).unwrap_or_default()
}

fn first_of_its_key(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.facts.session_key = Identity::hashed(mix(seed) | 1);
    request
}

fn plain(seed: u64) -> Request<'static> {
    let mut facts = RequestFacts::default();
    facts.model = MODEL;
    facts.phase = Phase::Single;
    facts.prompt_tokens = 1_024;
    facts.seed = seed;
    Request::of(b"bench", facts)
}

fn on_runtime(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.constraints.demands.runtime = 1;
    request
}

fn on_realtime(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.constraints.demands.realtime = true;
    request
}

fn bounded(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.constraints.demands.output_window = 256;
    request
}

fn retried(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.facts.attempt = 1;
    if let Some(ListOrder(_, ids)) = RING.get() {
        let tried = &ids[seed as usize % ids.len()];
        request.facts.tried = std::slice::from_ref(tried);
    }
    request
}

fn excluded_quarter(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    if let Some(ListOrder(_, ids)) = RING.get() {
        if !ids.is_empty() {
            let count = (ids.len() / 4).max(1);
            let start = seed as usize % (ids.len() - count + 1);
            request.constraints.excluded = &ids[start..start + count];
        }
    }
    request
}

fn stalled_half(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    if let Some(stalled) = STALLED.get() {
        request.constraints.stalled = stalled;
    }
    request
}

const KEYS: u64 = 1_024;

#[derive(Debug)]
struct ListOrder(Vec<String>, Vec<WorkerId>);

fn round<T>(list: &[T], position: u64) -> impl Iterator<Item = &T> {
    let (before, behind) = list.split_at(position as usize % list.len());
    behind.iter().chain(before)
}

impl LentRing for ListOrder {
    fn position(&self, _: &str) -> u64 {
        0
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        Some(match head {
            Head::Tokens(ids) => ids.len() as u64,
            Head::Text(text) => text.len() as u64,
        })
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let _ = round(&self.0, position).any(|address| take(address));
    }

    fn walk_ids(&self, position: u64, take: &mut dyn FnMut(WorkerId) -> bool) {
        let _ = round(&self.1, position).any(|&id| take(id));
    }
}

impl ListOrder {
    fn of(workers: &[Arc<dyn Worker>]) -> Self {
        let addresses = workers.iter().map(|worker| worker.url().to_owned());
        let addresses: Vec<String> = addresses.collect();
        let ids = addresses
            .iter()
            .map(|address| WorkerId::from_address(address));
        let ids = ids.collect();
        Self(addresses, ids)
    }
}

static RING: OnceLock<ListOrder> = OnceLock::new();
static STALLED: OnceLock<Vec<u32>> = OnceLock::new();

fn lend(workers: &[Arc<dyn Worker>]) {
    let lent = RING.set(ListOrder::of(workers));
    lent.expect("one list a run");
    let half: Vec<u32> = (0..workers.len() as u32).step_by(2).collect();
    STALLED.set(half).expect("one list a run");
}

static PLACES: [u64; KEYS as usize] = {
    let mut places = [0; KEYS as usize];
    let mut key = 0;
    while key < places.len() {
        places[key] = key as u64;
        key += 1;
    }
    places
};

fn keyed(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    let key = seed % KEYS;
    request.facts.session_key = Identity::hashed(mix(key) | 1);
    if let Some(ring) = RING.get() {
        request.facts.ring = Some(ring);
    }
    request.facts.ring_positions = std::slice::from_ref(&PLACES[key as usize]);
    request
}

fn keyed_with_header(seed: u64) -> Request<'static> {
    static HEADERS: OnceLock<[Header<'static>; 1]> = OnceLock::new();
    let headers = HEADERS.get_or_init(|| {
        let mut header = Header::default();
        header.name = 0;
        header.value = "session";
        [header]
    });
    let mut request = keyed(seed);
    request.facts.headers = headers;
    request
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shadowed {
    No,
    Twin,
    Other,
}

struct Run {
    admission: Option<bool>,
    enforced: bool,
    ticketed: admitted::Ticketed,
    shared: bool,
    hosts: u32,
    elsewhere: bool,
    elsewhere_encoders: bool,
    elsewhere_pair: bool,
    beside: bool,
    bands: bool,
    ages: bool,
    first_fit: bool,
    order: Option<String>,
    own_ceiling: u8,
    queues: usize,
    pooled: bool,
    put_out: u8,
    callers: usize,
    canary: u64,
    cell: Cell,
    classes: usize,
    cold_kb: usize,
    decisions: u64,
    engines: u64,
    entry: String,
    holders: usize,
    key_body: bool,
    labels: usize,
    labels_at: Option<usize>,
    limit: Option<admitted::Limit>,
    limit_mode: admitted::Mode,
    limit_tokens: bool,
    /// Four extra budgets give six values per counter. Correct each kind at settlement.
    limit_kinds: bool,
    /// Name each tenant of `--listed-tenants` under the tenant limit, with an amount of its own.
    limit_named: bool,
    /// List N tenants in the spec by id: a request states one by its fingerprint.
    listed_tenants: u64,
    /// Move rate limits to another model. Local load limits can still apply.
    limit_elsewhere: bool,
    /// Reserve storage only for `enforced-issue`, `enforced-full` or local rate refusals
    /// (excluding `no-tenant`). Read the block, with status and two headers for `written`.
    block: admitted::Block,
    line: admitted::Term,
    lists: u64,
    live_gates: bool,
    new_keys: bool,
    no_capacity: pair::Share,
    no_room: pair::Share,
    other_models: usize,
    other_profile: Option<String>,
    overloaded: bool,
    priority_header: Option<priority::Header>,
    priority_tenants: Option<usize>,
    publish_ms: u64,
    refused: pair::Refused,
    refused_set: bool,
    flips: bool,
    room: usize,
    seconds: u64,
    shadow: Shadowed,
    sizes: u64,
    tenants: u64,
    unready: usize,
    upkeep_thread: bool,
    window: bool,
    workers: usize,
}

const COLD_KB_MOST: u64 = 1 << 20;

fn run() -> Run {
    let mut run = Run {
        admission: None,
        enforced: false,
        ticketed: admitted::Ticketed::No,
        shared: false,
        hosts: 0,
        elsewhere: false,
        elsewhere_encoders: false,
        elsewhere_pair: false,
        beside: false,
        bands: false,
        ages: false,
        first_fit: false,
        order: None,
        own_ceiling: 0,
        queues: 0,
        pooled: false,
        put_out: 0,
        callers: 1,
        canary: 0,
        cell: Cell::named("round_robin"),
        classes: 1,
        cold_kb: 0,
        decisions: 1_000_000,
        engines: 1,
        entry: "decide_at".to_owned(),
        holders: 0,
        key_body: false,
        labels: 0,
        labels_at: None,
        limit: None,
        limit_mode: admitted::Mode::Counted,
        limit_tokens: true,
        limit_kinds: false,
        limit_named: false,
        listed_tenants: 0,
        limit_elsewhere: false,
        block: admitted::Block::No,
        line: admitted::Term::Requests,
        lists: 1,
        live_gates: false,
        new_keys: false,
        no_capacity: pair::Share::Last(0),
        no_room: pair::Share::Last(0),
        other_models: 0,
        other_profile: None,
        overloaded: false,
        priority_header: None,
        priority_tenants: None,
        publish_ms: 0,
        refused: pair::Refused::No,
        refused_set: false,
        flips: false,
        room: 0,
        seconds: 0,
        shadow: Shadowed::No,
        sizes: 0,
        tenants: 0,
        unready: 0,
        upkeep_thread: true,
        window: false,
        workers: 64,
    };
    let mut switches = env::args().skip(1);
    while let Some(switch) = switches.next() {
        if switch == "--bench" {
            continue;
        }
        let value = switches.next().expect("a value behind each switch");
        let number = || value.parse::<u64>().expect("a number");
        match switch.as_str() {
            "--admission" => {
                run.enforced = value.starts_with("enforced");
                run.ticketed = admitted::ticketed(&value);
                run.shared = value.starts_with("shared");
                run.beside = value == "beside";
                run.elsewhere = value.starts_with("elsewhere") || run.beside;
                run.elsewhere_encoders = value == "elsewhere-encoders";
                run.elsewhere_pair = value == "elsewhere-pair";
                run.pooled = value == "elsewhere-asked";
                run.admission = match value.as_str() {
                    "held" | "enforced" | "shared" => Some(true),
                    _ if run.ticketed != admitted::Ticketed::No => Some(true),
                    "unheld" | "enforced-unheld" | "shared-unheld" => Some(false),
                    "elsewhere" | "elsewhere-encoders" | "elsewhere-asked" => Some(false),
                    "elsewhere-pair" | "beside" => Some(false),
                    other => panic!("no admission {other}"),
                };
            }
            "--bands" => {
                let entry = number();
                (run.bands, run.ages, run.first_fit) = (entry != 0, entry >= 2, entry == 3);
            }
            "--callers" => run.callers = number() as usize,
            "--canary" => run.canary = number(),
            "--cell" => run.cell = Cell::named(&value),
            "--classes" => run.classes = number() as usize,
            "--cold-kb" => {
                // Check before casting. Overflow could reduce the walk to zero bytes.
                let kb = number();
                assert!(kb <= COLD_KB_MOST, "--cold-kb: at most {COLD_KB_MOST}");
                run.cold_kb = kb as usize;
            }
            "--decisions" => run.decisions = number(),
            "--end-tokens" => END_TOKENS.store(number() as u32, Ordering::Relaxed),
            "--engines" => run.engines = number(),
            "--entry" => run.entry = place::named(&value),
            "--holders" => run.holders = number() as usize,
            "--hosts" => run.hosts = number() as u32,
            "--key-body" => run.key_body = number() != 0,
            "--labels" => run.labels = number() as usize,
            "--labels-at" => run.labels_at = Some(number() as usize),
            "--limit" => run.limit = Some(admitted::Limit::named(&value)),
            "--limit-mode" => run.limit_mode = admitted::Mode::named(&value),
            "--limit-tokens" => run.limit_tokens = number() != 0,
            "--limit-kinds" => run.limit_kinds = number() != 0,
            "--limit-named" => run.limit_named = number() != 0,
            "--listed-tenants" => {
                run.listed_tenants = number();
                assert!(
                    (1..=65_536).contains(&run.listed_tenants),
                    "--listed-tenants: from 1 to 65,536"
                );
            }
            "--limit-elsewhere" => run.limit_elsewhere = number() != 0,
            "--line" => run.line = admitted::Term::named(&value),
            "--lists" => run.lists = number(),
            "--live-gates" => run.live_gates = number() != 0,
            "--new-keys" => run.new_keys = number() != 0,
            "--no-capacity" => run.no_capacity = pair::Share::named(&value),
            "--no-room" => run.no_room = pair::Share::named(&value),
            "--order" => run.order = Some(value.clone()),
            "--other-models" => run.other_models = number() as usize,
            "--other-profile" => run.other_profile = Some(value.clone()),
            "--runtimes" => RUNTIMES.store(number() as u32, Ordering::Relaxed),
            "--overloaded" => run.overloaded = number() != 0,
            "--planted" => PLANTED.store(number(), Ordering::Relaxed),
            "--priority-header" => run.priority_header = Some(priority::Header::named(&value)),
            "--prepared" => conversations::prepare(number()),
            "--priority-tenants" => {
                let tenants = number();
                assert!(tenants <= 65_536, "--priority-tenants: at most 65,536");
                run.priority_tenants = Some(tenants as usize);
            }
            "--publish-ms" => run.publish_ms = number(),
            "--rebuild" => rebuilt::named(&value),
            "--put-out" => {
                let stated = number();
                assert!(stated <= 4, "--put-out: 1 to 4, as the `waited` file says");
                run.put_out = stated as u8;
            }
            "--queues" => {
                let queues = number();
                assert!((1..=8).contains(&queues), "--queues: 1 to 8");
                run.queues = queues as usize;
            }
            "--refusal-block" => run.block = admitted::Block::named(&value),
            "--refused" => run.refused = pair::Refused::named(&value),
            "--refused-set" => run.refused_set = number() != 0,
            "--flips" => run.flips = number() != 0,
            "--own-ceiling" => {
                let stated = number();
                assert!(
                    stated <= 2,
                    "--own-ceiling: 1 from the requests' band down, 2 under it"
                );
                run.own_ceiling = stated as u8;
            }
            "--room" => {
                run.room = number() as usize;
                assert!(run.room != 0, "--room: one request at the least");
            }
            "--seconds" => run.seconds = number(),
            "--shadow" => {
                run.shadow = match value.as_str() {
                    "twin" => Shadowed::Twin,
                    "other" => Shadowed::Other,
                    other => panic!("no shadow {other}"),
                };
            }
            "--sizes" => {
                run.sizes = number();
                assert!(run.sizes >= 2, "--sizes: two sizes at the least");
            }
            "--tenants" => {
                run.tenants = number();
                assert!(run.tenants != 0, "--tenants: one tenant at the least");
            }
            "--unready" => run.unready = number() as usize,
            "--upkeep-thread" => run.upkeep_thread = number() != 0,
            "--window" => run.window = number() != 0,
            "--workers" => run.workers = number() as usize,
            "--profile" => composed::switch("--profile", &value),
            "--keep-all" => composed::switch("--keep-all", &value),
            "--constant" => composed::switch("--constant", &value),
            "--plain-stages" => composed::switch("--plain-stages", &value),
            other => panic!("no switch {other}"),
        }
    }
    assert!(
        !run.new_keys || run.entry == place::KEYED,
        "--new-keys at the entry `place_keyed`: the key is that call's"
    );
    assert!(
        !run.key_body || (run.entry == place::KEYED && !run.new_keys),
        "--key-body at the entry `place_keyed`, with its sessions' keys"
    );
    assert!(
        run.priority_header.is_none() || run.priority_tenants.is_some(),
        "--priority-header beside --priority-tenants"
    );
    if run.listed_tenants != 0 {
        assert!(
            run.entry == "place" && admitted::states_tenants(&run) && !admitted::refuses(&run),
            "--listed-tenants at the entry `place`, under a tenant limit that counts or enforces"
        );
        assert!(run.tenants == 0, "--listed-tenants beside no --tenants");
    }
    assert!(
        !run.limit_named || run.listed_tenants != 0,
        "--limit-named beside --listed-tenants"
    );
    if run.priority_tenants.is_some() {
        assert!(
            run.entry == "place",
            "--priority-tenants at the entry `place`"
        );
        assert!(
            run.limit.is_none() && run.admission.is_none(),
            "--priority-tenants beside no --limit or --admission"
        );
        assert!(
            run.cell.caller.is_none(),
            "--priority-tenants on a cell whose callers ask the run's own turn"
        );
    }
    run
}

fn reports(
    document: &PolicySpec,
    workers: &[Arc<dyn Worker>],
) -> HashMap<String, WorkerLoadResponse> {
    let report = |(at, worker): (usize, &Arc<dyn Worker>)| {
        let draw = |salt: u64| mix(at as u64 * 16 + salt);
        let rate = if draw(3) % 4 == 0 {
            0.0
        } else {
            500.0 + (draw(3) % 3_500) as f64
        };
        let queued = (draw(1) % 8_192) as i32;
        let mut report = one_rank_load(queued, (draw(2) % 95) as f64 / 100.0, rate);
        report.loads[0].num_running_reqs = (draw(4) % 12) as i32;
        (worker.url().to_owned(), report)
    };
    let mut loads = workers.iter().enumerate().map(report).collect();
    let mut scores = document
        .profiles
        .values()
        .flat_map(|profile| &profile.score);
    if scores.any(|score| score.name() == "resident-work") {
        resident(&mut loads);
    }
    loads
}

fn fits_least_load_unread(run: &Run) {
    assert!(
        rebuilt::word().is_empty(),
        "--rebuild: least_load_unread does not rebuild specs"
    );
    assert!(
        run.engines == 1,
        "--engines: least_load_unread seeds one engine"
    );
    assert!(
        run.unready == 0,
        "--unready: least_load_unread expects every worker ready"
    );
    assert!(
        run.labels == 0,
        "--labels: least_load_unread states unread across the full pool"
    );
    assert!(
        !run.window,
        "--window: least_load_unread uses plain gRPC workers"
    );
    assert!(
        !run.overloaded,
        "--overloaded: least_load_unread expects healthy workers"
    );
    assert!(
        run.admission.is_none(),
        "--admission: least_load_unread runs without admissions"
    );
    assert!(
        run.limit.is_none(),
        "--limit: least_load_unread runs without rate limits"
    );
}

fn grpc_worker(at: usize) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(format!("grpc://worker-{at:04}:8000"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new(MODEL))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn seed_unread_sends(engine: &'static InProcess, workers: &[Arc<dyn Worker>], at: Instant) {
    for worker in workers {
        let one: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(worker)]);
        let host = Host {
            engine,
            list: published(&one),
            request: plain,
            plain: plain(0).plain(),
        };
        let stated = Stated {
            host: &host,
            seed: 0,
            prompt: None,
        };
        let Decided::Whole(decided, later) = engine
            .decide_at(&stated, || at)
            .expect("seed unread send decides")
        else {
            panic!("unread cell must issue leased decisions");
        };
        let target = *decided
            .decision
            .pick()
            .expect("seed unread pick")
            .targets
            .first()
            .expect("seed unread target");
        assert!(decided.lease.is_some(), "unread cell must issue a lease");
        let mut held = DecisionGuard::holding(engine, GatewayId::LOCAL, decided, later, at);
        Host::told(&mut held, target.id, at);
    }
}

fn unread_reports(
    workers: &[Arc<dyn Worker>],
    loads: &mut HashMap<String, WorkerLoadResponse>,
    sampled_at: Instant,
) {
    for (at, worker) in workers.iter().enumerate() {
        let report = loads.get_mut(worker.url()).expect("a report a worker");
        report.source = LoadReportSource::Events;
        report.sampled_at = Some(sampled_at);
        // Twice the queued range, so most rows are priced by this count, yet within 16 sends of
        // 1,024 tokens: the 8-worker long run (64,360 sends) stays under RANK_CREDIT_KEPT a row.
        report.loads[0].prefill_pending_tokens = Some((mix(at as u64 * 16 + 6) % 16_384) as u32);
    }
}

fn resident(loads: &mut HashMap<String, WorkerLoadResponse>) {
    for report in loads.values_mut() {
        let rank = &mut report.loads[0];
        let context = 3_000 + i64::from(rank.num_waiting_uncached_tokens) % 2_000;
        rank.num_resident_tokens = Some(i64::from(rank.num_running_reqs) * context);
    }
}

struct Stated<'a> {
    host: &'a Host,
    seed: u64,
    prompt: Option<&'a conversations::Turn<'a>>,
}

impl RequestMaker for Stated<'_> {
    fn model(&self) -> &str {
        MODEL
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        let Some(prompt) = self.prompt else {
            return (self.host.request)(self.seed);
        };
        let mut request: Request<'w> = (self.host.request)(self.seed);
        let facts = &mut request.facts;
        prompt.hashes.write_to(facts);
        let blocks = prompt.tokens.len() / facts.block_size as usize;
        facts.block_hashes = &facts.block_hashes[..blocks];
        facts.prompt_tokens = prompt.tokens.len() as u32;
        request
    }

    fn plain(&self) -> Option<Plain> {
        self.host.plain
    }

    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.prompt?.token_key(page)
    }
}

impl LendsLists for Stated<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.host.list.lent())
    }
}

/// `--planted N` keeps N strings of 1 to N bytes, made where the run starts and where each
/// caller starts: a layout change outside every decision's path, which no count may follow.
static PLANTED: AtomicU64 = AtomicU64::new(0);

fn plant() {
    let count = PLANTED.load(Ordering::Relaxed) as usize;
    if count == 0 {
        return;
    }
    let strings = (1..=count).map(|len| "x".repeat(len));
    std::mem::forget(strings.collect::<Vec<_>>());
}

/// `--end-tokens` sets the prompt token count before any requests. Zero omits
/// the count, leaving token charges uncorrected at completion.
static END_TOKENS: AtomicU32 = AtomicU32::new(1_024);

#[inline(always)]
fn end_tokens() -> u32 {
    END_TOKENS.load(Ordering::Relaxed)
}

static RUNTIMES: AtomicU32 = AtomicU32::new(0);

fn states_runtimes(_: &InProcess) {
    let _ = RUNTIMES.compare_exchange(0, 2, Ordering::Relaxed, Ordering::Relaxed);
}

static REALTIME: AtomicU32 = AtomicU32::new(0);

fn states_realtime(_: &InProcess) {
    REALTIME.store(2, Ordering::Relaxed);
}

fn published(workers: &Arc<[Arc<dyn Worker>]>) -> PublishedList {
    published_with(workers, PoolRoutingSummary::from_workers(workers))
}

fn published_with(
    workers: &Arc<[Arc<dyn Worker>]>,
    summary: Option<Arc<PoolRoutingSummary>>,
) -> PublishedList {
    let runtimes = RUNTIMES.load(Ordering::Relaxed);
    let sessions = REALTIME.load(Ordering::Relaxed);
    if runtimes == 0 && sessions == 0 {
        return PublishedList::with_summary(Arc::clone(workers), summary);
    }
    let stated = |place: u32| {
        let mut facts = FixedFacts::default();
        if runtimes != 0 {
            facts.demands.runtime = 1 + place % runtimes;
        }
        facts.demands.realtime = sessions != 0 && place.is_multiple_of(sessions);
        facts
    };
    let facts = (0..workers.len() as u32).map(stated).collect();
    PublishedList::stating_with_summary(Arc::clone(workers), facts, summary)
}

struct Host {
    engine: &'static InProcess,
    list: PublishedList,
    request: fn(u64) -> Request<'static>,
    plain: Option<Plain>,
}

impl Host {
    fn conversions(&self) -> u64 {
        self.conversions_with(&[])
    }

    fn conversions_with(&self, others: &[&PublishedList]) -> u64 {
        let count = |list: &PublishedList| self.engine.conversions(list.lent());
        count(&self.list) + others.iter().copied().map(count).sum::<u64>()
    }

    fn place(&self, seed: u64, prompt: Option<&conversations::Turn<'_>>) -> Option<u32> {
        let stated = Stated {
            host: self,
            seed,
            prompt,
        };
        let dated = OnceCell::new();
        let clock = || *dated.get_or_init(Instant::now);
        match self.engine.decide_at(&stated, clock).ok()? {
            Decided::Alone(pick) => Some(pick.place),
            Decided::Whole(decided, later) => {
                let target = *decided.decision.pick()?.targets.first()?;
                if decided.lease.is_some() {
                    let now = *dated.get()?;
                    let mut held =
                        DecisionGuard::holding(self.engine, GatewayId::LOCAL, decided, later, now);
                    Self::told(&mut held, target.id, now);
                }
                Some(target.position)
            }
        }
    }

    /// Keep event reporting separate so profiles can subtract it from `Host::place`.
    #[inline(never)]
    fn told(held: &mut DecisionGuard<&InProcess>, served: WorkerId, now: Instant) {
        held.dispatched(now);
        let mut end = Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, served);
        end.tokens_in = end_tokens();
        held.completed(&end, now);
    }
}

#[inline(always)]
fn ask(beside: Option<&InProcess>) {
    use smg_grand_central::engine::DecisionEngine;
    if let Some(engine) = beside {
        black_box(engine.with_spec(AppliedSpec::generation));
    }
}

fn stretch<T>(
    start: &Barrier,
    decisions: u64,
    mut before: impl FnMut(),
    mut turn: impl FnMut(u64) -> Option<T>,
) -> (u64, u64, u64) {
    for at in 0..CALLER_WARM {
        black_box(turn(at));
    }
    start.wait();
    let (allocated, started) = (calls(), Instant::now());
    let mut took = 0;
    for at in CALLER_WARM..CALLER_WARM + decisions {
        before();
        took += u64::from(black_box(turn(at)).is_some());
    }
    let nanos = started.elapsed().as_nanos() as u64;
    (took, nanos, (calls() - allocated) as u64)
}

#[inline(never)]
fn cold_walk(buffer: &[u8]) -> u64 {
    buffer.iter().step_by(64).map(|byte| u64::from(*byte)).sum()
}

#[inline(never)]
fn warm_stack() {
    black_box(&mut [0_u8; 16 * 1024]);
}

fn main() {
    // Main draws stream 0 and caller `c` stream `c + 1`, so two runs draw alike: the perf gate
    // compares their allocator calls and instructions.
    smg_grand_central::same_seeds_each_run(0);
    let run = run();
    admitted::fits(&run);
    waited::fits(&run);
    threads::fits(&run);
    rebuilt::fits(&run);
    composed::fits(&run);
    admitted::met(&run);
    assert!(
        run.lists == 1 || run.cell.single_request(),
        "--lists 2 on a single request's cell alone"
    );
    assert!(
        run.unready == 0 || run.cell.single_request(),
        "--unready on a single request's cell alone"
    );
    assert!(
        run.priority_tenants.is_none() || run.cell.single_request(),
        "--priority-tenants on a single request's cell alone"
    );
    assert!(
        run.cell.caller.is_some() || !conversations::prepares(),
        "--prepared on a conversation's cell alone"
    );
    plant();
    if pair::runs(&run) || encode::runs(&run) {
        return;
    }
    let Cell {
        behind,
        catalog,
        document,
        fits,
        request,
        stores,
        ..
    } = run.cell;
    fits(&run);
    // Validate before spawning callers. A lone failure could strand peers at the barrier.
    assert!(
        run.cold_kb == 0 || run.cell.caller.is_none(),
        "--cold-kb: the callers of cell {} time their own turns",
        run.cell.name
    );
    let workers: Arc<[Arc<dyn Worker>]> = (0..run.workers)
        .map(|at| match run.labels {
            every if every != 0 && at % every == 0 => labelled::worker(at, labelled::LABEL),
            _ if run.window => labelled::worker(at, admitted::WINDOW),
            _ if run.cell.unread => grpc_worker(at),
            _ => ready_worker(&address(at), MODEL),
        })
        .collect();
    lend(&workers);
    // An unready worker vetoes rest, so a decision must read each worker it asks about.
    for worker in workers.iter().rev().take(run.unready) {
        worker.set_status(WorkerStatus::NotReady);
    }
    if run.overloaded {
        for (at, worker) in workers.iter().enumerate() {
            worker.set_overloaded(true);
            if at != workers.len() / 2 {
                for _ in 0..=at {
                    worker.increment_load();
                }
            }
        }
    }
    let mut document = document();
    if run.shadow != Shadowed::No {
        let live = document.bindings[0]
            .profile
            .as_ref()
            .and_then(ProfileNames::one);
        let twin = document.profiles[live.expect("a binding of one profile")].clone();
        document.profiles.insert("twin".to_owned(), twin);
        let named = Some(ShadowSpec::Profile("twin".to_owned()));
        if run.shadow == Shadowed::Other {
            let mut other = document.bindings[0].clone();
            "another-model".clone_into(&mut other.matcher.model);
            other.compare = named;
            document.bindings.insert(0, other);
        } else {
            document.bindings[0].compare = named;
        }
    }
    if run.canary != 0 {
        let live = document.bindings[0]
            .profile
            .as_ref()
            .and_then(ProfileNames::one);
        let twin = document.profiles[live.expect("a binding of one profile")].clone();
        document.profiles.insert("twin".to_owned(), twin);
        let canary = format!(r#"{{"profile":"twin","percent":{}}}"#, run.canary);
        document.bindings[0].canary = serde_json::from_str(&canary).expect("a canary");
    }
    if run.other_models != 0 {
        let own = document.bindings[usize::from(run.shadow == Shadowed::Other)].clone();
        let live = own
            .profile
            .as_ref()
            .and_then(ProfileNames::one)
            .expect("a binding of one profile");
        let stock = run.other_profile.as_deref().map(preset);
        let stock = stock.and_then(|stock| stock.profiles.into_values().next());
        let profile = stock.unwrap_or_else(|| document.profiles[live].clone());
        let others = (0..run.other_models).map(|at| {
            let name = format!("other-{at:05}");
            document.profiles.insert(name.clone(), profile.clone());
            let mut other = own.clone();
            name.clone_into(&mut other.matcher.model);
            other.profile = Some(ProfileNames::One(name));
            other
        });
        let others: Vec<_> = others.collect();
        document.bindings.splice(0..0, others);
    }
    if run.labels != 0 {
        let own = run.other_models + usize::from(run.shadow == Shadowed::Other);
        labelled::held(&mut document, run.labels_at.unwrap_or(own));
    }
    admitted::named(&run, &mut document);
    priority::named(&run, &mut document);
    let validate = admitted::validator(&run, catalog());
    let spec = match run.cell.seeds {
        Some(seed) => validate(&seed()),
        None => validate(&document),
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    admitted::counted(&run, engine);
    behind(engine);
    stores(&run, engine);
    assert!(matches!(run.engines, 1 | 2), "one engine or two");
    assert!(
        run.engines == 1 || run.cell.caller.is_none(),
        "--engines 2 on a cell whose callers make turns of their own"
    );
    let beside = (run.engines == 2).then(|| -> &'static InProcess {
        let spec = validate(&document);
        let beside: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        admitted::counted(&run, beside);
        beside
    });
    let mut receiver = None;
    let feed = TestFeed::attached_to(|loads| receiver = loads);
    let mut loads = signals::stated(&document, &workers, reports(&document, &workers));
    let receiver = receiver.expect("the feed's channel");
    if run.cell.unread {
        // `origin < sampled_at < seed_at <= hi < now` on a host up under an hour too, whatever
        // lead the rows state: a lead is a whole millisecond or more; the wait ends past it.
        thread::sleep(Duration::from_millis(1));
        let sampled_at = Instant::now();
        let seed_at = sampled_at + Duration::from_millis(1);
        seed_unread_sends(engine, &workers, seed_at);
        unread_reports(&workers, &mut loads, sampled_at);
        feed.publish_with_workers(&workers, &loads);
        let snap = receiver.borrow();
        assert!(
            snap.has_unread() && snap.has_unread_for_model(MODEL),
            "unread cell snapshot must state unread tokens for {MODEL}"
        );
        let table = snap.unread_table();
        let mut max_lead = 0u8;
        for worker in &*workers {
            let state = worker.runtime_state().expect("worker runtime state");
            let (_, lead) = table
                .get(state.load_key(), worker.as_ref())
                .expect("worker must carry eligible unread row");
            let row_hi = sampled_at + Duration::from_millis(u64::from(lead));
            assert!(
                seed_at > sampled_at && seed_at <= row_hi,
                "seeded unread send must sit inside {} arrival window",
                worker.url()
            );
            max_lead = max_lead.max(lead);
        }
        drop(snap);
        let hi = sampled_at + Duration::from_millis(u64::from(max_lead));
        thread::sleep((hi + Duration::from_millis(1)).saturating_duration_since(Instant::now()));
        assert!(
            Instant::now() > hi,
            "warm-up must start after the unread arrival window closes"
        );
    } else {
        feed.publish(&loads);
    }
    engine.set_loads(receiver);
    let publish_list = || Host {
        engine,
        list: published(&workers),
        request,
        plain: request(0).plain(),
    };
    let host = publish_list();
    let host = if run.cell.seeds.is_some() {
        seed_pinned_sessions(host, &mut document, &validate, &workers)
    } else {
        host
    };
    let _pooled = admitted::pooled(&run, engine, || published(&workers));
    let publish = || {
        if run.cell.unread {
            feed.publish_with_workers(&workers, &loads);
        } else {
            feed.publish(&loads);
        }
    };
    let converted = Some(|| host.conversions());
    if rebuilt::measured(&run, &host, publish, &document, validate, &workers) {
        return;
    }
    if place::asked(&run, &host) {
        assert!(
            run.entry != ruled::ALONE,
            "a pair's cell alone takes place_alone"
        );
        assert!(run.lists == 1, "--lists 2 at the engine's own entry alone");
        if let Some(table) = priority::TABLE.get() {
            let demands = place::held(&host).unwrap_or_default();
            let ring = place::lent(&host);
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                table.one(&host, seed, demands, ring)
            });
            return;
        }
        if let Some(demands) = place::held(&host) {
            let ring = place::lent(&host);
            measure(&run, &host, publish, converted, |_| {
                ask(beside);
                place::one_held(&host, demands, ring)
            });
            return;
        }
        // In `enforced-mix` and `enforced-queue`, callers keep requests between turns.
        // The list warm-up here must pass and end each request.
        if run.ticketed.by_many() {
            measure(&run, &host, publish, converted, |_| {
                ask(beside);
                threads::passed(&host)
            });
            return;
        }
        admitted::stand(&run, &host, &workers);
        // `--put-out 4` must take precedence over the admission's own turn.
        if let Some(turn) = waited::turn_of(&run) {
            measure(&run, &host, publish, converted, |_| {
                ask(beside);
                turn(&host);
                Some(0)
            });
            return;
        }
        if let Some(turn) = admitted::turn_of(&run) {
            measure(&run, &host, publish, converted, |_| {
                ask(beside);
                turn(&host);
                Some(0)
            });
            return;
        }
        let (rule, ring) = (ruled::stated(&run), place::lent(&host));
        if let Some(listed) = waited::stated(&run) {
            if listed {
                measure(&run, &host, publish, converted, |_| {
                    ask(beside);
                    waited::one::<true>(&host, rule, ring)
                });
            } else {
                measure(&run, &host, publish, converted, |_| {
                    ask(beside);
                    waited::one::<false>(&host, rule, ring)
                });
            }
            return;
        }
        if worded::stated(&run) {
            measure(&run, &host, publish, converted, |_| {
                ask(beside);
                worded::one(&host, ring)
            });
            return;
        }
        if handed::stated(&run) {
            measure(&run, &host, publish, converted, |_| {
                ask(beside);
                place::one::<true, false>(&host, rule, ring)
            });
            return;
        }
        if by_answer::stated(&run) {
            measure(&run, &host, publish, converted, |_| {
                ask(beside);
                place::one::<false, true>(&host, rule, ring)
            });
            return;
        }
        if run.entry == place::KEYED && run.new_keys {
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                let mut digits = [0_u8; 16];
                place::keyed(&host, seed_digits(seed, &mut digits))
            });
            return;
        }
        if run.entry == place::KEYED && run.key_body {
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                place::keyed_sized(&host, session_key(seed))
            });
            return;
        }
        if run.entry == place::KEYED_RULED {
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                place::keyed_ruled(&host, session_key(seed))
            });
            return;
        }
        if run.entry == place::KEYED {
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                place::keyed(&host, session_key(seed))
            });
            return;
        }
        if admitted::refuses(&run) {
            let tenants = admitted::states_tenants(&run);
            if run.block != admitted::Block::No {
                measure(&run, &host, publish, converted, |seed| {
                    ask(beside);
                    place::limited_lending(&host, seed, tenants)
                });
                return;
            }
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                place::limited(&host, seed, tenants)
            });
            return;
        }
        if admitted::states_tenants(&run) && run.listed_tenants != 0 {
            let listed = place::listed(run.listed_tenants);
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                place::of_listed(&host, seed, &listed)
            });
            return;
        }
        if admitted::states_tenants(&run) && run.tenants != 0 {
            // Keep division by a runtime tenant count out of the default loop.
            let tenants = run.tenants;
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                place::of_tenants(&host, seed, tenants)
            });
            return;
        }
        if admitted::states_tenants(&run) {
            measure(&run, &host, publish, converted, |seed| {
                ask(beside);
                place::of_tenants(&host, seed, place::TENANTS)
            });
            return;
        }
        measure(&run, &host, publish, converted, |_| {
            ask(beside);
            place::one::<false, false>(&host, rule, ring)
        });
        return;
    }
    assert!(matches!(run.lists, 1 | 2), "one list or two");
    assert!(
        run.lists == 1 || run.cell.caller.is_none(),
        "--lists 2 on a cell whose callers make turns of their own"
    );
    if run.lists == 2 {
        let other = publish_list();
        let both = Some(|| host.conversions_with(&[&other.list]));
        measure(&run, &host, publish, both, |seed| {
            ask(beside);
            black_box(other.place(seed, None));
            host.place(seed, None)
        });
        return;
    }
    measure(&run, &host, publish, converted, |seed| {
        ask(beside);
        host.place(seed, None)
    });
}

fn measure(
    run: &Run,
    host: &Host,
    publish: impl Fn() + Sync,
    converted: Option<impl Fn() -> u64>,
    decide: impl Fn(u64) -> Option<u32> + Sync,
) {
    let _upkeep = threads::start(run, host.engine);
    let warm = (run.workers as u64 * 8).max(4_096);
    let mut flow_limited = false;
    for turn in 0..warm {
        let got = decide(mix(turn)).expect("a worker takes it");
        flow_limited |= got == place::FLOW_LIMIT;
    }
    assert_eq!(
        flow_limited,
        admitted::refuses(run) && admitted::own_rate_limit(run).is_some(),
        "a refused rate limit on this binding sheds during warm-up"
    );
    // A single pick needs no reports, even through labels or a rate limit.
    let spec = host.engine.spec();
    let charged = run.admission.is_none() && run.limit.is_some();
    let one_pick = match spec.place_for(MODEL, Phase::Single) {
        Place::Alone(_) => true,
        Place::NotAlone { in_the_way, .. } => {
            in_the_way == InTheWay::Labels || (charged && in_the_way == InTheWay::Admission)
        }
        _ => false,
    };
    let draws = (run.cell.document)().profiles.values().any(|profile| {
        matches!(
            profile.pick.name(),
            "power-of-two" | "power-of-two-count-first" | "random" | "passthrough" | "round-robin"
        ) || matches!(
            &profile.pick,
            PickSpec::Params(PickStage::Best(best))
                if best.sample > 0 && run.workers >= DRAW_FROM.max(2 * best.sample as usize + 1)
        ) || (run.workers >= DRAW_FROM
            && profile.filter.is_empty()
            && profile.score.is_empty()
            && matches!(&profile.pick, PickSpec::Name(n) if n == "best"))
    }) || spec.needs().affinity;
    let check_list =
        spec.needs().loads && !one_pick && !draws && !admitted::refuses_before_pick(run);
    if let Some(read) = converted.as_ref().filter(|_| check_list) {
        assert!(read() > 0, "the list converted its reports during warm-up");
    }
    let returning = keeps_sessions() && !run.new_keys;
    if returning {
        for seed in session_seeds() {
            assert!(decide(seed).is_some(), "a worker takes it");
        }
    }
    let pinned = || host.engine.spec().engine().sessions().len();
    let pinned_before = pinned();

    if run.seconds != 0 {
        threads::measured(run, host, &decide);
        return;
    }

    place::warm_tenants(run, warm, &decide);
    let start = Barrier::new(run.callers + 1);
    let (busy_nanos, placed, allocations) =
        (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let (publications, left, end) = (AtomicU64::new(0), Mutex::new(run.callers), Condvar::new());
    let conversions = converted.map(|read| (read(), read));
    let cold = vec![1_u8; run.cold_kb * 1024];
    let wall = thread::scope(|scope| {
        let one_caller = |caller: u64| {
            smg_grand_central::same_seeds_each_run(caller + 1);
            plant();
            let seed = |turn: u64| mix(caller << 40 | turn);
            let (took, nanos, allocated) = match run.cell.caller {
                Some(turns) => turns(host, &start, run.decisions, caller),
                None => {
                    let turn = |turn: u64| decide(black_box(seed(turn)));
                    if cold.is_empty() {
                        stretch(&start, run.decisions, || {}, turn)
                    } else {
                        let cold = cold.as_slice();
                        let walk = move || {
                            black_box(cold_walk(black_box(cold)));
                            warm_stack();
                        };
                        stretch(&start, run.decisions, walk, turn)
                    }
                }
            };
            busy_nanos.fetch_add(nanos, Ordering::Relaxed);
            allocations.fetch_add(allocated, Ordering::Relaxed);
            placed.fetch_add(took, Ordering::Relaxed);
            *left.lock() -= 1;
            end.notify_one();
        };
        let callers: Vec<_> = (0..run.callers as u64)
            .map(|caller| scope.spawn(move || one_caller(caller)))
            .collect();
        start.wait();
        let started = Instant::now();
        if run.publish_ms > 0 {
            scope.spawn(|| {
                let (gap, mut left) = (Duration::from_millis(run.publish_ms), left.lock());
                while end.wait_while_for(&mut left, |n| *n > 0, gap).timed_out() && *left > 0 {
                    publish();
                    publications.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        for caller in callers {
            caller.join().expect("a caller that ends");
        }
        started.elapsed()
    });
    let total = run.decisions * run.callers as u64;
    assert_eq!(placed.into_inner(), total, "a worker takes it");
    assert!(
        !returning || pinned() <= pinned_before,
        "a counted request pinned a session of its own"
    );
    print!(
        "cell={} workers={} callers={} overloaded={} publish_ms={} publications={}",
        run.cell.name,
        run.workers,
        run.callers,
        run.overloaded,
        run.publish_ms,
        publications.into_inner(),
    );
    if let Some((prior, read)) = conversions {
        print!(" conversions={} warmup_conversions={prior}", read() - prior);
    }
    print!(
        " allocations_per_decision={:.4} decisions={} wall_s={:.3} decisions_per_s={:.0} ns_per_decision={:.1}",
        allocations.into_inner() as f64 / total as f64,
        total,
        wall.as_secs_f64(),
        total as f64 / wall.as_secs_f64(),
        busy_nanos.into_inner() as f64 / total as f64,
    );
    if run.cold_kb > 0 {
        print!(" cold_kb={}", run.cold_kb);
    }
    match PLANTED.load(Ordering::Relaxed) {
        0 => {}
        planted => print!(" planted={planted}"),
    }
    if run.new_keys {
        print!(" new_keys=1");
    }
    if run.key_body {
        print!(" key_body=1");
    }
    if run.other_models > 0 {
        print!(" other_models={}", run.other_models);
        if let Some(name) = &run.other_profile {
            print!(" other_profile={name}");
        }
    }
    if run.labels > 0 {
        print!(" labels={}", run.labels);
        if let Some(at) = run.labels_at {
            print!(" labels_at={at}");
        }
    }
    if run.lists > 1 {
        print!(" lists={}", run.lists);
    }
    if run.unready > 0 {
        print!(" unready={}", run.unready);
    }
    print!("{}{}", waited::word(run), rebuilt::word());
    print!(
        "{}{}{}",
        priority::word(),
        admitted::word(run),
        place::word()
    );
    println!("{}", (run.cell.words)());
}

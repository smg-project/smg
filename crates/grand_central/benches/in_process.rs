//! The in-process engine over a host's worker objects, cell by cell.
//!
//! The engine of a gateway's own process ([`InProcess`]) decides over
//! the gateway's lists of worker objects and its load monitor's snapshot.
//! A cell is one such list under one document, with the request its callers
//! make: one entry of [`CELLS`]. A caller asks the one entry a host asks
//! for a request ([`InProcess::decide_at`]) and says what the host then
//! owes the engine of it. A place answered alone owes nothing, and neither
//! does a decision that is not leased. A leased one is held by a guard,
//! which is told the dispatch and the end ([`DecisionGuard`]).
//!
//! The request is made and the clock read where the engine asks for them.
//! The load snapshot is the engine's own: the host hands its load monitor's
//! channel once and spawns the engine's task ([`InProcess::run`]), which
//! keeps the newest snapshot at hand under a document that reads load
//! reports. No other work of a host is done: no route, no metric, no
//! in-flight count.
//!
//! ```text
//! cargo bench -p smg-grand-central --features in-process --bench in_process -- \
//!     --cell power_of_two --workers 64 --callers 1 --decisions 1000000
//! ```
//!
//! `--workers` is the list's size: every worker is ready and has a load
//! report. `--publish-ms N` publishes the reports again, as a new snapshot,
//! every `N` milliseconds while the timed decisions run; `0`, the default,
//! publishes once. `--overloaded 1` puts every worker over its overload
//! threshold, so the list admits no worker, and gives each worker requests
//! in flight: its place plus one, the middle worker none, so the rule for
//! such a list has loads to steer by. `--new-keys 1` has each request of
//! the keyed placing call (`--entry place_keyed`) state a key of its own,
//! its seed's digits: past the list's untimed first requests each is its
//! session's first. `--key-body 1` has each request of that call state the
//! size of its body, as a gateway does under a limit of tokens: a limit
//! that states a part of the input then charges it by an estimate, which reads
//! the naming that a key's pin spares a request of no stated size.
//! `--unready N` takes the list's last `N` workers out of
//! service: the list then holds a worker that publishes a veto, so it does
//! not rest, and a decision reads every worker it asks about. A single
//! request's cell alone takes the switch, and a run under an `N` over 0
//! says `N` on its row. `--refused limit` puts every prefill of a pair's
//! cell at its host's admission limit, and `--refused partners` takes its
//! every decode out of service: each decision is then refused, and a turn
//! refused that way counts. `--refused overload` puts its every decode over
//! its thresholds under a binding that sheds such a list: each request is
//! then shed as saturated. `--refused outage` takes its every decode out of
//! service under such a binding: each request is then shed with no
//! endpoint. `--no-room N` leaves the last `N` decodes of a pair's cell
//! with no room at their host's gate: each pair then goes to a decode that
//! has one. `--live-gates 1` has a pair's host read each place's worker at
//! every answer of its gate. `--classes 2` pairs each prefill of a pair's
//! cell with the decodes of its own parity: two partner classes a side.
//! `--shadow twin` names a copy of the cell's profile as its binding's
//! shadow, so each decision is followed by its shadow profile's. On a
//! pair's cell and on an encode request's it names a copy of each side's
//! profile as that side's shadow. `--shadow other` names that shadow at a
//! binding of another model: the cell's decisions then have no shadow,
//! under a document that names one. `--canary N` names a copy of the cell's
//! profile as its binding's canary, for `N` in a hundred of the cell's
//! requests: no request of the cell is then answered by one pick. Under a
//! pair's cell the canary names a copy of each side's profile. `--admission
//! held` has the cell's binding name an admission that is on under
//! `count-only` and holds the band of the cell's requests, with its gate
//! open: each request is judged and counted, and placed at once.
//! `--admission unheld` names one that holds no band of theirs.
//! `--admission enforced` names one under `enforce` that holds their band,
//! under a host that holds requests: with its gate open each request books
//! its part and is placed at once (the bench's `admitted` file).
//! `--admission enforced-unheld` names one under `enforce` that holds no
//! band of theirs. `--admission enforced-issue` and `--admission
//! enforced-turn` time a ticket under such an admission, whose one load
//! limit a single request fills: a request that takes a ticket and gives it
//! up, and a ticket's turn taken up. `--admission enforced-stopped` times
//! an order that is woken while that load limit is full, and stops at its
//! first ticket. `--admission enforced-reach` times an order that is woken
//! while that load limit is full over 32 tickets that stand to the run's
//! end, a full reach, under the order the run names (`--order`).
//! `--admission enforced-full` times a request that a full queue refuses:
//! eight tickets that stand to the run's end fill the queue. One
//! caller asks the one call (`--entry
//! place`) of a single request's cell. `--bands 1` has the admission of
//! such a run list a queue of its own for the requests' band, with a cap
//! and a longest wait of its own: each ticket then reads its entry's words
//! and is counted under its entry. `--bands 2` has that entry state the age
//! at which its first ticket is starved too: no ticket of the run waits so
//! long, and each turn asks. `--bands 3` has it say `first-fit` too: each
//! filing takes a look at its part, and an order that stops reads on
//! through its first ticket's band. `--order W` names the order by its
//! `order` word, in an entry that ages: for one caller's ticket,
//! and for the callers of `enforced-queue`, which take no `--bands` and
//! keep the other bands' cap and wait. `--queues N` has the scheduler of a
//! run that times a ticket list `N` queues: the ones more stand over the
//! requests' own, an entry each. `--put-out N` has the queue of the
//! requests' band let that band put a placed request out (`can_preempt`),
//! or asks the call that takes a host's wait for it: the bench's `waited`
//! file says what each `N` is. `--reserve 1` has an admission that
//! holds the requests' band list a queue of its own over that band, which
//! reserves a quarter of every load limit: each request is then judged
//! under its band's own ceiling. `--reserve 2` has that entry list the
//! band under the requests' instead: each request then reads its level
//! and the load limit's own ceiling. `--admission shared` names one under
//! `count-only` at a `share` under 1 that holds their band: each request
//! books its part as under `enforced`. `--admission shared-unheld` names
//! that one where it holds no band of theirs. `--admission elsewhere` names
//! `unheld`'s at a binding of another model, ahead of the cell's own, which
//! names none: a single request's cell or an encode request's. `--admission
//! elsewhere-encoders` is that run with a load limit of the other model's
//! encoders. `--admission elsewhere-asked` is that document with the other
//! model's own list of the run's workers asked once ahead of the run: the
//! workers stand in the admission's pool, as where two models share them.
//! `--admission elsewhere-pair` is `elsewhere`'s run in an encode request's
//! cell where the other model's binding is a pair's: no binding of the plan
//! `epd` names the admission. `--admission beside` is `elsewhere`'s run in
//! an encode request's cell where the binding that names the admission is a
//! second one of the cell's own model, which no request of the run takes.
//! `--line tokens` has each load limit of that admission read the tokens of
//! its side's sends in the place of their number, and `--line uncached` the
//! tokens left to prefill: a held request is then sized by its estimate,
//! inside its decision (a single request's cell, a pair's or an encode
//! request's). `--window 1` has each load limit of that admission take
//! `limit: load.max_running`.
//! `--limit admission` has the cell's binding name an admission that is on
//! and states one limit by admission, of amounts no counted run reaches:
//! each request is charged in its one counter and placed, and trued up at
//! its end by the tokens that end states. `--limit-tokens 0` has each limit
//! state its requests alone: no request is trued up. `--limit-kinds 1` has
//! each limit state a budget for each kind of token too, of an amount no
//! counted run reaches: a request is charged in a counter of six numbers,
//! and its end corrects each kind's. `--end-tokens N` has each end state
//! `N` tokens of its prompt, where it states 1,024. Under `--end-tokens 0`
//! an end states no count: a request under a limit of tokens is charged,
//! and its end moves no counter. `--limit-elsewhere 1` names the limit's
//! admission at a binding of another model, ahead of the cell's own, which
//! names none: no limit charges a request of the run. Beside `--admission`
//! the cell's own binding names the admission of the load limits, which
//! states no rate limit. `--limit tenant` states the limit by tenant, and
//! each request of the placing call states one of 1,024 tenants by its
//! turn's seed (`--entry place` alone). `--limit no-tenant` states the same
//! limit over requests that state no tenant: each passes it uncounted. With
//! no `--admission` the admission states the rate limit and no load limit.
//! `--limit both` states two limits, one by admission and one by tenant,
//! over requests that each state a tenant. `--limit-mode enforce` writes
//! each limit in `enforce`: a request is looked at in each, under their
//! locks held together, and charged. `--limit-mode refused` writes each in
//! `enforce` with one request a minute: every request behind a budget's
//! first is shed under the limits' name, and a turn answered so counts
//! (`--entry place` alone). `--refusal-block lent` has each request of a
//! run that a limit refuses, or of a run of `enforced-issue` or
//! `enforced-full`, lend the cell that the engine writes a refusal's block
//! in, and its turn read the block. A run under `--limit no-tenant` takes
//! no such word: its limit refuses no request. `--refusal-block written` has each
//! place of the admission that refuses write a block too, of a status and
//! two headers (the bench's `admitted` file). `--labels N` has the cell's binding list one
//! label, which the first worker of each `N` of the list carries: each
//! request is then held to those workers. Under the cells `round_robin`,
//! `random` and `passthrough` one pick among them answers a plain request
//! of the placing call (`--entry place`). Under any other cell, and by the
//! host's own entry, the request is made. `0`, the default, lists none, and
//! a run under an `N` over 0 says `N` on its row. A single request's cell,
//! a pair's and an encode request's take the switch: on a pair's cell the
//! first worker of each `N` of each of its two lists carries the label, and
//! each side is held to those, and an encode request's cell does the same
//! over its three lists. `--labels-at K` has the document's binding at `K`,
//! counted from 0, list that label in the place of the cell's own: the
//! cell's requests are then held to no label, under a document that holds
//! one. A single request's cell alone takes that switch. Under
//! `--other-models 1` the binding at 0 is the other model's. In the cell
//! `power_of_two_by_size` the binding at 1 is the one behind the binding
//! that asks a prompt's size: a turn could take it, and none does.
//! `--other-models N` states `N` other models ahead of the cell's own, each
//! bound to a copy of the cell's profile under a name of its own: the
//! document then holds `N` more profiles, as one that gives each model a
//! profile does. No request names one of them: the cell's own binding, of
//! every model, stands behind them. Each one's id is as long as the cell's
//! own, up to 100,000 of them: a lookup that compares two ids reads their
//! letters. `--other-profile NAME` binds each of them to the profile of the
//! stock spec `NAME` in the place of that copy: the cell then stands beside
//! a place of another kind. A cell the engine picks alone for finds its
//! binding once a list: a timed decision that keeps that pick looks no
//! binding up. A call that decides again looks one up, as under `--entry
//! place_held` where the rule refuses the first pick. So does a call that
//! states a rule under a document one of whose pickers takes turns, or
//! one of whose scorers orders by its rows: it
//! reads its own profile's word by its binding. A single request's cell
//! alone takes the switch, and a run under an `N` over 0 says `N` on its
//! row. `--runtimes N` has the host state a fact of each worker beside its
//! object: the number of one of `N` runtimes by the worker's place, as a
//! gateway that dials several runtimes states it; `0`, the default, states
//! nothing. The cells named `on_runtime` hold each request to the first
//! runtime, and state two runtimes where the run names no count: half the
//! list then takes the request, and under `--runtimes 1` the whole list
//! does. The cells named `..._retry` state each request's second attempt
//! and the worker its first went to, one of the list's by the turn. No such
//! request is plain: each is made and decided among the workers it has not
//! tried. `power_of_two_retry_beside_rotation` decides that retry under a
//! document that also binds another model to a profile of the rotation.
//! `--engines 2` builds a second engine under the cell's document, and each
//! turn asks it one word of that document ahead of its decision: a caller's
//! thread then asks two engines by turns, and reads each one's document
//! anew at each turn. A pair's cell and an encode request's take one
//! engine, and a cell whose callers make turns of their own refuses the
//! switch. `--lists 2` publishes the cell's workers a second time, as a
//! list of its own, and each turn asks the engine a decision over that list
//! ahead of its own: a caller's thread then turns between two lists, and
//! the rows it wrote whole for one are not the other's. At the engine's own
//! entry alone, and on no cell whose callers make turns of their own.
//! `--holders N` has the index of a cell named `held` hold the head alone,
//! for the list's first `N` workers, and no conversation: each turn is then
//! named those `N` workers. `0`, the default, holds every conversation and
//! the head for every worker. `--callers` threads each make `--decisions`
//! timed decisions behind untimed first ones. The result is one line.
//!
//! `--seconds S` has the callers ask their turns by the clock: each of the
//! run's two stretches ends `S` seconds behind the callers' common start,
//! and the line says the middle and the 99th percentile of one decision's
//! time beside the decisions a second. `--tenants N` has the requests of
//! such a run under a limit by tenant take turns among `N` tenants, and
//! `--admission enforced-mix` has the callers take the tickets of one load
//! limit (the bench's `threads` file). `--admission enforced-queue` has
//! every request of the callers take one: its load limit holds `--room N`
//! requests: one by default, fewer than the callers or a lone caller's one.
//! `--sizes K` has the requests of such a queue state prompts of `K` sizes
//! under a load limit that counts tokens, and `--tenants K` has them state
//! `K` tenants: its tickets then differ, as an order by size, by fit or by
//! tenant needs them to (the bench's `admitted` file).
//!
//! `--priority-tenants N` caps `"*"` and `N` named tenants at priority 100,
//! for `N` from 0 to 65,536. Each request of a single request's cell at
//! `--entry place` states one of the tenants by its seed, or none under
//! `0`. Beside it `--priority-header listed` gives `x-smg-priority` the
//! value `interactive`, and `unlisted` gives it `gold`. The default,
//! `none`, leaves the header out.
//!
//! The cells named `host_...` and `pair_host_...` decide under a preset
//! with one stage a host registers itself, validated over that host's
//! catalog: what such a stage costs beside the preset's own cell, with the
//! word that spares its profile a pass over every worker and without it
//! (the bench's `host` file).
//!
//! A time needs a quiet machine. A count of instructions does not: run a
//! cell twice under callgrind with one caller and two values of
//! `--decisions`, and divide the difference of the counts by the difference
//! of the decisions. The setup and the untimed decisions are in both runs.
//! Count with `--upkeep-thread 0`: the engine's task then takes its first
//! step and no thread of its own turns it. With that thread, the counts of
//! one binary differ from run to run by the allocator's locks. The list's
//! first untimed requests take the seeds of the first caller's first
//! turns, 4,096 of them, or eight a worker where that is more: a cell that
//! must meet a new key at every counted decision takes two values of
//! `--decisions` above that. Those seeds reach about two in three of the
//! 4,096 sessions of a cell whose sessions come back. Such a cell states
//! each session once more behind them, untimed, so no counted request is
//! its session's first, and the run fails where one is.
//!
//! `--cold-kb N` counts a decision that finds its data cold. Before each
//! timed decision the caller reads one byte of every 64-byte line of a
//! buffer of N KiB, which pushes what the decision reads out of a cache
//! smaller than the buffer, and then writes 16 KiB of stack under its own
//! frame again, as the stack of a thread that serves stays warm. Count
//! such a run with one caller under callgrind's cache model, its caches
//! smaller than the buffer: a function's data misses are then the lines
//! of memory it is first to touch in a decision outside those 16 KiB.
//! What the run keeps on the main thread's stack is among them. With more
//! callers than one, a line another caller's decision has just read is
//! met warm, so such a run counts fewer. The walk is inside the stretch:
//! the row of such a run says `cold_kb=N`, and its times hold the walk and
//! say nothing of a decision. A size above 1,048,576 (1 GiB) is refused,
//! and so is the flag by a cell whose callers time their own turns.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a bench binary: it stops on a broken setup and prints its result"
)]

#[path = "in_process/admitted.rs"]
mod admitted;
#[path = "in_process/by_answer.rs"]
mod by_answer;
#[path = "in_process/conversations.rs"]
mod conversations;
#[path = "../tests/common/counting_alloc.rs"]
mod counting_alloc;
#[path = "in_process/encode.rs"]
mod encode;
#[path = "in_process/handed.rs"]
mod handed;
#[path = "in_process/host.rs"]
mod host;
#[path = "in_process/indexed.rs"]
mod indexed;
#[path = "in_process/labelled.rs"]
mod labelled;
#[path = "in_process/pair.rs"]
mod pair;
#[path = "in_process/place.rs"]
mod place;
use place::priority;
#[path = "in_process/ruled.rs"]
mod ruled;
#[path = "in_process/signals.rs"]
mod signals;
#[path = "../tests/common/spans.rs"]
mod spans;
#[path = "in_process/threads.rs"]
mod threads;
#[path = "in_process/waited.rs"]
mod waited;
#[path = "in_process/worded.rs"]
mod worded;

#[cfg(any(target_env = "msvc", target_env = "musl"))]
use std::alloc::System as Allocator;
use std::{
    cell::OnceCell,
    collections::HashMap,
    env,
    future::pending,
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
        AppliedSpec, IndexKind, PolicySpec, ProfileNames, RulePlaced, ScoreSpec, ShadowSpec,
        TenantSpec,
    },
    engine::{
        Decided, FixedFacts, Identity, InProcess, InTheWay, LendsLists, Phase, Place, Plain,
        PromptEntry, PublishedList, Request, RequestFacts, RequestMaker, TokenKey, WorkerId,
        WorkerLists,
    },
    policies::{
        consistent_hashing::{Head, LentRing},
        power_of_two::PowerOfTwoMetric,
    },
    store::GatewayId,
    tracking::{DecisionGuard, Outcome, Side, TransportClass},
};
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load, TestFeed},
    test_support::ready_worker,
    worker::{WorkerLoadResponse, WorkerStatus},
};
// The allocator a gateway's binary registers, on the targets it registers
// it, with its calls counted: what a decision costs depends on it.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
use tikv_jemallocator::Jemalloc as Allocator;
use tokio::{
    runtime::{Builder, Runtime},
    time::sleep,
};

#[global_allocator]
static GLOBAL: Counting<Allocator> = Counting(Allocator);

/// A gateway's settings of that allocator, in the symbol it reads as it
/// starts: a copy of the controller binary's line, held to it by a case
/// (`tests/binary.rs`). An Apple target keeps the allocator's own settings.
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

/// The address of the list's worker at `at`.
fn address(at: usize) -> String {
    format!("http://worker-{at:04}:8000")
}

/// Decisions a caller makes untimed first: the buffers a thread keeps.
const CALLER_WARM: u64 = 256;

/// One caller's turns as a cell makes them whose callers make their own:
/// the host, the start every caller waits at, the caller's timed decisions
/// and its number in, and what [`stretch`] says of the turns out.
type Turns = fn(&Host, &Barrier, u64, u64) -> (u64, u64, u64);

/// A cell, by its parts in the order of their names. An entry of [`CELLS`]
/// names its own parts over [`Cell::PLAIN`], whose parts do nothing: a new
/// part is one field here and one line there, and no other cell's entry
/// changes.
#[derive(Clone, Copy)]
struct Cell {
    /// What the cell makes once behind its engine.
    behind: fn(&InProcess),
    /// One caller's turns, where the cell's callers make their own in the
    /// place of the run's `decide`.
    caller: Option<Turns>,
    /// The cell's document.
    document: fn() -> PolicySpec,
    /// What the cell asks of a run ahead of its callers: it stops there a
    /// run its callers could not make.
    fits: fn(&Run),
    /// The cell's name, as `--cell` states it.
    name: &'static str,
    /// What the cell writes into its reports ahead of their publication.
    reports: fn(&mut HashMap<String, WorkerLoadResponse>),
    /// The request of one turn of the cell's callers by the turn's seed. It
    /// is plain for every seed or for none: the bench asks it once a cell.
    request: fn(u64) -> Request<'static>,
    /// What the cell stores behind its engine for a run's callers, ahead of
    /// the list's first request.
    stores: fn(&Run, &InProcess),
    /// The cell's document validated, over the catalog of the cell's host.
    validated: fn(&PolicySpec) -> AppliedSpec,
    /// The words the cell adds at the end of its result line.
    words: fn() -> String,
}

impl Cell {
    /// A cell of plain requests that makes nothing behind its engine, whose
    /// callers ask the run's `decide`, which takes every run, which writes
    /// nothing into its reports, which stores nothing for a run's callers,
    /// whose host adds no stage to the stock catalog and whose line gains
    /// no word. An entry names itself and its document.
    const PLAIN: Self = Self {
        behind: |_| (),
        caller: None,
        document: || preset("round_robin"),
        fits: |_| (),
        name: "",
        reports: |_| (),
        request: plain,
        stores: |_, _| (),
        validated: labelled::applied,
        words: String::new,
    };

    /// The cell `name` names.
    fn named(name: &str) -> Self {
        let named = CELLS.iter().find(|cell| cell.name == name);
        *named.unwrap_or_else(|| panic!("no cell {name}"))
    }
}

/// The cells, in the order of their names. A change that moves a policy's
/// cost adds its entry here.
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
    // The `cache_aware` cell whose turns each state the size of their body,
    // as a gateway states it under a limit of tokens. The one call alone
    // takes that word (`--entry place`). Under a limit that states an input
    // kind (`--limit admission --limit-kinds 1`) each turn is charged inside
    // its decision, by the estimate of its cached part: the count beside the
    // same run with no `--limit-kinds` is what the estimate costs a turn.
    Cell {
        name: "cache_aware_body",
        document: || preset("cache_aware"),
        behind: conversations::lends,
        caller: Some(conversations::caller_sized),
        fits: fits_the_one_call,
        words: conversations::words,
        ..Cell::PLAIN
    },
    // The `cache_aware_by_size` cell where the binding that asks names a
    // profile that reads holders by rows of its own. The preset's own
    // binding stands later, so each turn is named its holders from the
    // table its list keeps for that profile, beside the list's own.
    Cell {
        name: "cache_aware_by_rows",
        document: by_rows,
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        validated: by_profile,
        words: conversations::words,
        ..Cell::PLAIN
    },
    // The `cache_aware` cell behind a binding that asks a prompt's size:
    // each turn's binding is found by its request, at each lookup its
    // decision makes, and the turn is named its holders by its own word.
    Cell {
        name: "cache_aware_by_size",
        document: by_size,
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    // The `cache_aware` cell with a decay on the preset's prefix stage,
    // and the same cell with a temperature. That stage then weighs every
    // holder of a turn, and a turn is named the workers that hold its
    // conversation: fewer than the preset's sample.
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
    // The `cache_aware` cell under a profile that is named no row: its
    // second warm-up stage rules by another window, so each turn is
    // handed its column whole. A turn names its entry in the tree its
    // host lends, the one the `cache_aware` cell is decided inside.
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
    // The `cache_aware_held` cell behind a binding that asks a request's
    // estimated uncached tokens. The one call hashes each turn's prompt
    // whole at its making and looks its deepest holder up in the host's
    // index, once a call. No turn is estimated as high as that binding
    // asks: the preset's own binding takes each, past it.
    Cell {
        name: "cache_aware_held_by_estimate",
        document: || by_the_estimate(by_size()),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: fits_the_one_call,
        stores: conversations::held,
        validated: by_profile,
        words: conversations::words,
        ..Cell::PLAIN
    },
    // The `cache_aware_held` cell under the same two parameters. Every
    // worker of the cell's list holds the head the prompts share: a turn
    // is named every worker, more than the sample from seventeen workers.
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
    // The `cache_aware_held` cell under the uncached credit. A turn's pick
    // states what its worker holds of the prompt, and the profile's count
    // of sends takes the turn's dispatch at what is left to prefill.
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
    // The cache-aware preset over one prompt at every turn, under a tree
    // index and a host that lends no tree and keeps no index. A turn is
    // named no holder, asked by the one call (`--entry place`) or with its
    // prompt stated as text (`--entry place_text`): the preset's other
    // stages decide it.
    Cell {
        name: "cache_aware_one_prompt",
        document: || preset("cache_aware"),
        ..Cell::PLAIN
    },
    // The `cache_aware_one_prompt` cell on a host that keeps an index of
    // cache events that holds a block and lends both of its trees beside
    // it, as a gateway does. A turn of token ids is the index's
    // (`--entry place`). One stated as text is decided inside the string
    // tree (`--entry place_text`).
    Cell {
        name: "cache_aware_one_prompt_beside",
        document: || preset("cache_aware"),
        behind: indexed::lends_both,
        ..Cell::PLAIN
    },
    // The same on a host that holds no text: it lends a token tree alone
    // beside its index, and names a turn stated as text in that tree by
    // windows, as the crate's controller names a served request. A turn of
    // token ids is the index's (`--entry place`). One stated as text is
    // decided inside the token tree (`--entry place_text`).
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
    // The `cache_aware_indexed` cell under an accounting time: the index
    // holds a block and none of a turn's prompt, so the engine's record of
    // sent prefixes names a turn its conversation's worker inside the
    // time, beside the rows its profile draws.
    Cell {
        name: "cache_aware_indexed_accounted",
        document: accounted,
        behind: indexed::keeps,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    // The cache-aware preset under a hash index and a host that lends no
    // tree and no placement map: a turn is named its worker by the
    // engine's record of sent prefixes, and its pick is written there.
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
    // The `cache_aware_sessions` cell on a host that lends a token tree. A
    // pinned key's request is kept from the profile there too, and named
    // no holder. By the keyed call with `--key-body 1`, under a limit that
    // states a part of the input (`--limit admission --limit-kinds 1`), it is
    // charged by the estimate of its cached part: that reads the tree's
    // match of its prompt, the naming its pin spares it otherwise.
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
        name: "consistent_hashing",
        document: || preset("consistent_hashing"),
        request: keyed,
        ..Cell::PLAIN
    },
    // The hash ring's document with a request that carries no key: the
    // one cell of that document the one call for a request can be asked
    // for (`--entry place`), where it reads the request's headers for the
    // worker a request may name.
    Cell {
        name: "consistent_hashing_no_key",
        document: || preset("consistent_hashing"),
        ..Cell::PLAIN
    },
    // The cache-aware preset on both sides of an encode request's pair,
    // with its encoders taken in turn: each side of the pair is handed its
    // own list's column, as a pair's is (`pair_cache_aware`).
    Cell {
        name: "encode_cache_aware",
        document: encode::holding,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    // An encode request held to places of each of its three lists: every
    // worker of the list, as a gateway states the workers on its wire.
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
    // Three presets more on the three sides of an encode request. Asked
    // with a route's rule (`--entry place_ruled`, `--entry place_held`),
    // each counts what its pair's hold costs, or that none stands.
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
    // An encode request whose items carry their text, each placed on the
    // ring its host lends for the items: the encode side places by the
    // plain ring.
    Cell {
        name: "encode_ring",
        document: encode::ringed,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    // The same request with no ring lent: the encode stage's own ring.
    Cell {
        name: "encode_ring_own",
        document: encode::ringed,
        request: encode::request,
        words: encode::words,
        ..Cell::PLAIN
    },
    // The request of `encode_ring` over encoders that take a prepared
    // input: its items are spread over them, a chunk an encoder, each
    // chunk placed under the form's load bound.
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
    // The same request behind a binding that asks a prompt's size: its
    // pass runs under the binding its request takes, past the one that
    // asks.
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
    // An encode request with items that demands vision: its encoders alone
    // are held to the demand, and neither side of its pair is.
    Cell {
        name: "encode_vision_round_robin",
        document: || encode::of("round_robin"),
        request: encode::seeing,
        words: encode::words,
        ..Cell::PLAIN
    },
    // A preset with one stage of its host's own (the bench's `host` file):
    // a filter beside the hash ring's stages, a picker in the place of
    // theirs, a scorer beside a pick of two, beside the hash ring's scorer
    // and beside a profile that reads every row. A cell named `..._hinted`
    // holds the stage as the extending page writes it, and its twin the
    // stage with no word of its own. The `..._keyed` and `..._whole` cells
    // hold the stage as the page writes it.
    Cell {
        name: "host_filter",
        document: || host::filter(preset("consistent_hashing"), host::SILENT_FILTER),
        request: keyed,
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_filter_hinted",
        document: || host::filter(preset("consistent_hashing"), host::FILTER),
        request: keyed,
        validated: host::validated,
        ..Cell::PLAIN
    },
    // A host's scorer that places a keyed request by itself in the place
    // of the hash ring's, written with the walk that has no bound: the
    // engine reaches it through the walk held to its most, as provided.
    Cell {
        name: "host_owner",
        document: || host::owner(preset("consistent_hashing")),
        request: keyed,
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_picker",
        document: || host::picker(preset("consistent_hashing"), host::SILENT_PICKER),
        request: keyed,
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_picker_hinted",
        document: || host::picker(preset("consistent_hashing"), host::PICKER),
        request: keyed,
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer",
        document: || host::scorer(preset("power_of_two"), host::SILENT_SCORER),
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer_hinted",
        document: || host::scorer(preset("power_of_two"), host::SCORER),
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer_keyed",
        document: || host::scorer(preset("consistent_hashing"), host::SCORER),
        request: keyed,
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "host_scorer_whole",
        document: || host::scorer(preset("least_load"), host::SCORER),
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "least_load",
        document: || preset("least_load"),
        ..Cell::PLAIN
    },
    // The `least_load` cell's binding ahead of the hash ring's preset,
    // whose binding takes every other model: no turn asks one. The spec
    // names the ring's key sources and its target source, and the cell's
    // profile reads no key. Counted against `least_load`, the same turn
    // under a spec that names no key.
    Cell {
        name: "least_load_beside_a_keyed_ring",
        document: || beside_a_keyed_ring("least_load"),
        ..Cell::PLAIN
    },
    // The `least_load` cell under a canary that takes every request. The
    // canary's profile places by a prompt's heads on a hash ring, and the
    // binding's own reads none. By the one call each turn lends its ring
    // and is stated the canary profile's places where the canary takes
    // it. Counted against `least_load`, whose turn states no place.
    Cell {
        name: "least_load_ring_canary",
        document: ring_canary,
        ..Cell::PLAIN
    },
    // The `cache_aware` cell's turns under the `least_load` preset whose
    // binding names the `cache_aware` preset's profile as its canary, for
    // every turn. The canary's profile alone reads who holds a prompt, so
    // each turn is named its holders by that profile's words. Counted
    // against `cache_aware`, where the same profile is the binding's own.
    Cell {
        name: "least_load_rows_canary",
        document: || rows_canary(None),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    // That cell under a canary by a header that no turn carries. Each turn
    // is the binding's own profile's, which reads no holder: it is named
    // none, and nothing is kept of where its prompt went.
    Cell {
        name: "least_load_rows_canary_left",
        document: || rows_canary(Some("x-canary")),
        behind: conversations::lends,
        caller: Some(conversations::caller),
        fits: conversations::fits,
        words: conversations::words,
        ..Cell::PLAIN
    },
    // The manual preset with a request of a session that comes back, one
    // of 4,096: its rule follows the key's pin. Through the one call with
    // the key under its header (`--entry place_keyed`) the engine derives
    // the key itself, as a gateway's request states it.
    Cell {
        name: "manual",
        document: || preset("manual"),
        behind: sessions,
        request: session,
        ..Cell::PLAIN
    },
    // The manual preset with a request that states no key: its rule places
    // no such request.
    Cell {
        name: "manual_no_key",
        document: || preset("manual"),
        ..Cell::PLAIN
    },
    // The hash ring's pair document with a request that carries no key
    // and bounds its completion: a pair's decodes alone are held to that
    // demand. `--entry place_named` counts the pair's numbers under it.
    Cell {
        name: "pair_consistent_hashing_bounded",
        document: || pair::of("consistent_hashing"),
        request: pair::bounded,
        ..Cell::PLAIN
    },
    // The hash ring's pair document with a request that carries no key:
    // through the one call (`--entry place`) a pair's headers are read for
    // the worker it may name, and `--entry place_named` names one.
    Cell {
        name: "pair_consistent_hashing_no_key",
        document: || pair::of("consistent_hashing"),
        request: pair::request,
        ..Cell::PLAIN
    },
    // A round-robin prefill beside the hash ring's decode, with a request
    // that carries no key: `--entry place_named` names its decode alone,
    // which each decision counts behind the prefill it picks.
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
    // The cache-aware preset on both sides of a pair: each side is handed
    // its own list's column. Asked by the one call (`--entry place`), a
    // turn's prompt is hashed, each side's column is filled from the
    // engine's record of sent prefixes, and its pick is written there.
    Cell {
        name: "pair_cache_aware",
        document: || pair::of("cache_aware"),
        request: pair::request,
        ..Cell::PLAIN
    },
    // The cache-aware preset on both sides of a pair whose callers hold
    // conversations (`conversations.rs`), by the engine's entry: the host
    // lends no tree, so each side reads who was sent the conversation in
    // the engine's record of sent prefixes and writes its pick there.
    Cell {
        name: "pair_cache_aware_conversations",
        document: || pair::of("cache_aware"),
        request: pair::request,
        caller: Some(pair::conversing),
        fits: pair::fits,
        words: pair::returned,
        ..Cell::PLAIN
    },
    // The same pairs under a host that keeps a token tree for each side
    // and lends it for the side's phase: each side is decided inside its
    // own tree's walk, which stores the turn for the side's worker.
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
    // The request of `pair_cache_aware` under that host: its maker names
    // no entry, so its decision asks for the sides' trees and walks none.
    // Asked by the one call (`--entry place`) the request states its
    // entry: each side walks its tree, and the call hashes no block.
    Cell {
        name: "pair_cache_aware_unnamed_lent",
        document: || pair::of("cache_aware"),
        request: pair::request,
        behind: pair::lends,
        ..Cell::PLAIN
    },
    // The same as a host states a prompt it holds as text: a request of
    // text walks no token tree, so its decision keeps to the other road.
    Cell {
        name: "pair_cache_aware_text_lent",
        document: || pair::of("cache_aware"),
        request: pair::of_text,
        behind: pair::lends,
        ..Cell::PLAIN
    },
    // Every prefill over its thresholds beside open decodes: the prefill
    // side's run sheds, and the pair's default makes each pair.
    Cell {
        name: pair::DEFAULT,
        document: || pair::of("round_robin"),
        request: pair::request,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_host_scorer",
        document: || host::scorer(pair::of("power_of_two"), host::SILENT_SCORER),
        request: pair::request,
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_host_scorer_hinted",
        document: || host::scorer(pair::of("power_of_two"), host::SCORER),
        request: pair::request,
        validated: host::validated,
        ..Cell::PLAIN
    },
    Cell {
        name: "pair_least_load",
        document: || pair::of("least_load"),
        request: pair::request,
        ..Cell::PLAIN
    },
    // Three presets more on both sides of a pair, each with a pair's plain
    // request: the bucket rule, `passthrough` and the prefix's hash ring.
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
    // The pick of two's pair behind a binding that asks a prompt's size:
    // each turn's pair is asked by its draws under the binding its request
    // takes, past the one that asks.
    Cell {
        name: "pair_power_of_two_by_size",
        document: || pair_by_size("power_of_two"),
        request: pair::request,
        ..Cell::PLAIN
    },
    // The pick of two's pair by the session keys a worker holds a request
    // in flight for: each side's draw counts the keys of the two workers
    // it compares, and of no other worker.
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
    // The pick of two's pair with `prefix-affinity` as the one scorer of
    // each side. A side that reads who holds the prompt is not asked by its
    // draw: each side's column is filled from the engine's record of sent
    // prefixes. The cell's turns carry one prompt and its picks spread, so
    // the record soon lists most workers of both lists: the cell counts a
    // column's fill over that many holders. It takes the one call alone
    // (`--entry place`), which hashes the prompt: by the engine's entry its
    // request would state no block, the record would list nobody and the
    // fill would read no holder.
    Cell {
        name: "pair_power_of_two_prefix_affinity",
        document: || pair_two_by("prefix-affinity"),
        fits: |run| assert!(run.entry == "place", "the one call hashes the prompt"),
        request: pair::request,
        ..Cell::PLAIN
    },
    // A pick of two's pair under the rule a gateway's routing settings
    // write for the sticky override, with a session that comes back: a
    // request with a session key is its rule's, and no draw is asked of
    // it. What such a request pays for the draw's question is this cell's
    // count on a change less its count on main.
    Cell {
        name: "pair_power_of_two_sessions",
        document: || pair::kept_over("power_of_two"),
        request: pair::returning,
        ..Cell::PLAIN
    },
    // A pair whose two sides draw under `random`. Each side's draw is its
    // pass's, so a request that states nothing beside its two lists is
    // decided by its draws where its records rest. With `--no-room 1`, a
    // place its host's gate refuses, the draws decide the pair where they
    // name no record of that place, and the whole pass decides it behind
    // a draw that does. With `--classes 2`, two partner classes a side, no
    // draw decides the pair: what such a pair pays for the draw's question
    // is its count on a change less its count on main.
    Cell {
        name: "pair_random",
        document: || pair::of("random"),
        request: pair::request,
        ..Cell::PLAIN
    },
    // The same pair under the sticky override's rule, with a session that
    // comes back (`pair_power_of_two_sessions`): no draw is asked of a
    // request with a session key.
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
    // The round-robin pair behind a binding that asks a prompt's size,
    // beside a pair's binding of another model whose decode side reads the
    // hash ring. By the one call each turn lends its ring, and what answers
    // for the model's place on it asks the model's two bindings, which read
    // no ring. What such a pair pays for another model's ring is this
    // cell's count less `pair_round_robin_by_size`'s.
    Cell {
        name: "pair_round_robin_beside_a_decode_ring",
        document: pair_beside_a_decode_ring,
        request: pair::request,
        ..Cell::PLAIN
    },
    // The round-robin pair behind a pair's binding of another model, whose
    // prefill profile reads each worker's load. No binding asks a fact of
    // the request: each pair rests by the word of its model's binding. It
    // pays what a document one profile of which reads the load asks of
    // every pair, and `pair_round_robin_past_least_load` is counted
    // against it.
    Cell {
        name: "pair_round_robin_beside_least_load",
        document: pair_beside_least_load,
        request: pair::request,
        ..Cell::PLAIN
    },
    // The round-robin pair with a request that bounds its completion: a
    // demand its decodes alone are held to, which each of them meets.
    // Under `--entry place_ruled` its rule is asked ahead of the first
    // decision among the workers that meet the demand, and under
    // `--entry place_ruled_kept` its cell's word is read among them. Its
    // count less `pair_round_robin`'s under the same entry is what the
    // demand costs such a pair.
    Cell {
        name: "pair_round_robin_bounded",
        document: || pair::of("round_robin"),
        request: pair::bounded,
        ..Cell::PLAIN
    },
    // The pair of `pair_round_robin_by_size` with a request's estimated
    // uncached tokens asked in the size's place. Asked by the one call
    // (`--entry place`), each turn's prompt is hashed whole at its making,
    // and its prefill list's table is asked for the prompt's deepest
    // holder, once a call. The cell's host hands no index of cache events,
    // so the table names nobody: the count less `pair_round_robin_by_size`
    // is what the estimate costs a pair ahead of an index's own lookup.
    Cell {
        name: "pair_round_robin_by_estimate",
        document: || by_the_estimate(pair_by_size("round_robin")),
        fits: |run| assert!(run.entry == "place", "the one call takes the estimate"),
        request: pair::request,
        validated: by_profile,
        ..Cell::PLAIN
    },
    // The round-robin pair behind a binding that asks a prompt's size: each
    // turn's pair is decided whole under the binding its request takes.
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
    // The same pair with its decode decided again behind the prefill's
    // dispatch: that call finds the binding its request takes too, and runs
    // the one decode profile the model's pair bindings name.
    Cell {
        name: "pair_round_robin_later_by_size",
        document: || pair_by_size("round_robin"),
        request: pair::later,
        ..Cell::PLAIN
    },
    // The round-robin pair with a request held to a runtime that half the
    // workers of each list state: the demand narrows both lists. Under
    // `--entry place_ruled` its rule is asked ahead of the first decision
    // among the workers that meet the demand, and under
    // `--entry place_ruled_kept` its cell's word is cut by them. Its
    // count is what a pair pays where a hard demand leaves a worker out,
    // and `pair_round_robin_bounded` is the pair no demand of which does.
    Cell {
        name: "pair_round_robin_on_runtime",
        document: || pair::of("round_robin"),
        behind: states_runtimes,
        request: pair::on_runtime,
        ..Cell::PLAIN
    },
    // The round-robin pair behind a binding that asks a prompt's size for a
    // prefill profile that reads each worker's load. The two bindings
    // differ in whether their pair's rows stand with no read of a worker
    // object, and each pair rests by the word of the binding its request
    // takes: no turn's pair reads a worker object. Counted against
    // `pair_round_robin_beside_least_load`, the same two profiles under no
    // match, and `pair_round_robin_by_size`, whose two bindings both stand.
    Cell {
        name: "pair_round_robin_past_least_load",
        document: pair_past_least_load,
        request: pair::request,
        ..Cell::PLAIN
    },
    // A pair under the document of three sides, its encode side under the
    // plain ring: what a pair pays for a side it does not use, counted
    // against `pair_round_robin`, the same two sides under the pair plan.
    Cell {
        name: "pair_round_robin_three_sided",
        document: encode::ringed,
        request: pair::request,
        ..Cell::PLAIN
    },
    // A pair of a session that comes back, under the rule a gateway's
    // routing settings write for the sticky override: the rule places both
    // sides and keeps the pair from their profiles.
    Cell {
        name: "pair_sessions",
        document: pair::kept,
        request: pair::returning,
        ..Cell::PLAIN
    },
    // A pair under a sessions rule whose decode is asked for once its
    // session's key has ended. Each turn's session is new, so the call
    // claims its decode and dates that claim by the pair's lease.
    Cell {
        name: "pair_sessions_later",
        document: pair::sessions,
        request: pair::session_later,
        words: pair::call_claims,
        ..Cell::PLAIN
    },
    // The pair of `pair_sessions` under the document of three sides: what
    // the rule's pair pays for a side it does not use, counted against that
    // cell, the same two sides and the same rule under the pair plan.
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
    // The `passthrough` cell behind a binding that asks a prompt's size
    // and takes every turn: each turn's binding is found by its request.
    // `random_by_size` and `round_robin_by_size` are the same of their
    // presets. One pick decides each of the three but for that match.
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
    // The `power_of_two` cell behind a binding that asks a prompt's size
    // and takes every turn: each turn's binding is found by its request.
    // Under `--canary` that binding names the canary, which is asked of a
    // request where the decision finds the request's binding.
    Cell {
        name: "power_of_two_by_size",
        document: || sized("power_of_two"),
        ..Cell::PLAIN
    },
    // The `power_of_two_by_size` cell beside the document's one profile
    // that reads a hash ring, bound to prompts no turn is as long as. By
    // the one call each turn lends its ring and is stated its heads'
    // places by its model's word, and the profile that decides it reads
    // none of them. Counted against `power_of_two_by_size`, the same turn
    // under a document that reads no ring.
    Cell {
        name: "power_of_two_by_size_beside_a_ring",
        document: drawn_beside_a_ring,
        ..Cell::PLAIN
    },
    // That cell beside a second profile that reads the ring, by another
    // rule, bound to prompts no turn is as long as either. The model's
    // bindings then read the ring by two rules: each turn's binding is
    // found ahead of its making, and the turn, whose own profile reads no
    // ring, is stated no place. Counted against
    // `power_of_two_by_size_beside_a_ring`, the same turn under one rule.
    Cell {
        name: "power_of_two_by_size_beside_two_rings",
        document: drawn_beside_two_rings,
        ..Cell::PLAIN
    },
    // The `power_of_two` cell behind a binding that asks a tenant no turn
    // states: each turn's binding is found by its request, as under
    // `power_of_two_by_size`, and by the lookup of every binding, where
    // that cell's is found among the bindings its model's list keeps.
    Cell {
        name: "power_of_two_by_tenant",
        document: || by_tenant("power_of_two"),
        validated: stating_tenants,
        ..Cell::PLAIN
    },
    // The `power_of_two` cell by the session keys a worker holds a request
    // in flight for: the draw counts the keys of the two workers it
    // compares, and of no other worker.
    Cell {
        name: "power_of_two_fewest_sessions",
        document: || two_by("fewest-sessions"),
        ..Cell::PLAIN
    },
    // The `power_of_two_by_size` document under the callers and the host
    // of `cache_aware_held`, then the same with the estimate asked in the
    // size's place. A turn's binding is found by its request in both. By
    // its size the one call draws the turn with no request made. By its
    // estimate it makes the request, hashes the prompt whole, looks its
    // deepest holder up in the host's index and decides it whole. The
    // second count less the first is what the estimate costs a profile
    // that reads no holder.
    Cell {
        name: "power_of_two_held_by_size",
        document: || sized("power_of_two"),
        behind: indexed::holds,
        caller: Some(conversations::caller),
        fits: fits_the_one_call,
        stores: conversations::held,
        validated: by_profile,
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
        validated: by_profile,
        words: conversations::words,
        ..Cell::PLAIN
    },
    Cell {
        name: "power_of_two_requests",
        document: || two_by("least-requests"),
        ..Cell::PLAIN
    },
    // The `power_of_two` cell's request at its second attempt: what a
    // retry costs under a picker other than the rotation.
    Cell {
        name: "power_of_two_retry",
        document: || preset("power_of_two"),
        request: retried,
        ..Cell::PLAIN
    },
    // The same retry under a document that also holds a profile of the
    // rotation, bound to another model: a retry leaves a first attempt's
    // road under a document of rotations alone, and under no such one.
    Cell {
        name: "power_of_two_retry_beside_rotation",
        document: two_beside_rotation,
        request: retried,
        ..Cell::PLAIN
    },
    // The `prefix_affinity_requests` cell with `fewest-sessions` in that
    // scorer's place: a turn that names its holders is decided over the
    // rows its sample draws and the holders, each by its own count of keys.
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
    // The `prefix_hash_prompt` cell under a view of 64 boundaries, each of
    // which the turn's prompt reaches. By the one call the turn is stated
    // 64 heads' places on the ring its host lends: more than its list of
    // places holds in itself, so the list stands on the heap.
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
    // `random_on_runtime` beside a rotation's profile that no binding
    // names. The document turns a set, so the one call for a request reads
    // the list's word of the place ahead of the request's decision, and
    // holds no request there.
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
    // The `random` cell with the request of `round_robin_on_runtime`: a
    // demand half the list fails, under a picker that takes no turns. The
    // one call for a request asks such a request its decision.
    Cell {
        name: "random_on_runtime",
        document: || preset("random"),
        behind: states_runtimes,
        request: on_runtime,
        ..Cell::PLAIN
    },
    // `random` under the rule a gateway's routing settings write for the
    // sticky override, with a request that states no key: the rule places
    // no such request. Counted against `random`, the same request under
    // no rule.
    Cell {
        name: "random_sessions_no_key",
        document: || sessions_over("random", RulePlaced::Untold),
        ..Cell::PLAIN
    },
    Cell {
        name: "resident_work",
        document: resident_work,
        reports: resident,
        ..Cell::PLAIN
    },
    Cell {
        name: "round_robin",
        document: || preset("round_robin"),
        ..Cell::PLAIN
    },
    // The `round_robin` cell's binding ahead of the hash ring's preset, as
    // `least_load_beside_a_keyed_ring` has it: one pick decides each turn.
    // Counted against `round_robin`.
    Cell {
        name: "round_robin_beside_a_keyed_ring",
        document: || beside_a_keyed_ring("round_robin"),
        ..Cell::PLAIN
    },
    // The `round_robin` cell with a request that bounds its completion: a
    // hard demand every worker of the list meets, since no worker of a run
    // states a window. Such a request is made and decided whole: its count
    // is what a demand that narrows nothing costs a single request, and
    // `round_robin_on_runtime` is the demand whose walk stands.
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
    // `power_of_two_by_tenant` under a preset one pick decides.
    Cell {
        name: "round_robin_by_tenant",
        document: || by_tenant("round_robin"),
        validated: stating_tenants,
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
    // The `round_robin` cell with a request that sets up a realtime
    // session, of a host that states of every other worker that it takes
    // one: the demand a decision judges last, and half the list fails it.
    Cell {
        name: "round_robin_on_realtime",
        document: || preset("round_robin"),
        behind: states_realtime,
        request: on_realtime,
        ..Cell::PLAIN
    },
    // The `round_robin` cell's request at its second attempt: no turn of
    // the cell is answered by one pick.
    Cell {
        name: "round_robin_retry",
        document: || preset("round_robin"),
        request: retried,
        ..Cell::PLAIN
    },
    // Round robin under the sticky override's rule, with a request of a
    // session that comes back: the rule follows its key's pin. Through
    // the one call with the key under its header (`--entry place_keyed`)
    // the engine derives the key itself. What a keyed request pays for a
    // word asked of its maker ahead of its making is that count on a
    // change that asks it less the count on one that does not.
    Cell {
        name: "round_robin_sessions",
        document: || sessions_over("round_robin", RulePlaced::Untold),
        behind: sessions,
        request: session,
        ..Cell::PLAIN
    },
    // The same document with a request that states no key: the rule
    // places no such request. Counted against `round_robin`, the same
    // request under no rule.
    Cell {
        name: "round_robin_sessions_no_key",
        document: || sessions_over("round_robin", RulePlaced::Untold),
        ..Cell::PLAIN
    },
    // Round robin under the stock sessions rule, a routing key to each
    // seed. A turn whose seed no earlier request took is the first of its
    // key: the key holds no pin, the profile places the request and the
    // rule claims its worker. From the draw's floor of rows on, the
    // engine draws and claims behind the draw. A smaller list is decided
    // whole.
    //
    // The list's first requests take the first caller's first seeds, and
    // its turns under their count meet their keys pinned. Count the cell
    // with two values of `--decisions` above that count.
    Cell {
        name: "round_robin_sessions_first",
        document: || sessions_over("round_robin", RulePlaced::Told),
        request: first_of_its_key,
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

/// A built-in preset as a cell's document.
fn preset(name: &str) -> PolicySpec {
    PolicySpec::preset(name).expect("a preset's name")
}

/// The `random_beside_turns_on_runtime` cell's document: the `random`
/// preset with the profile of the `round_robin` preset beside its own,
/// which no binding names. Such a document turns a set by the crate's own
/// rotation, and places no request by it.
fn random_beside_turns() -> PolicySpec {
    let mut document = preset("random");
    let turns = preset("round_robin").profiles.into_values().next();
    let turns = turns.expect("the preset's profile");
    document.profiles.insert("turns".to_owned(), turns);
    document
}

/// The preset `name` under a hash index whose view holds a boundary at
/// every block, as deep as a request carries hashes. The engine's record
/// of sent prefixes then holds a request by one key a block, the keys a
/// tree index's record holds, and a decision that is named its rows can
/// read and write it. Under a tree index such a decision reads no record.
fn keyed_by_block(name: &str) -> PolicySpec {
    let mut document = preset(name);
    let applied = AppliedSpec::validate(&document).expect("a preset validates");
    let (block, deepest) = (applied.block_size(), document.view.max_block_hashes);
    document.view.boundaries = (1..=deepest).map(|blocks| blocks * block).collect();
    document.index.entry("*".into()).or_default().kind = IndexKind::Hash;
    document
}

/// The `prefix_hash_prompt_64_heads` cell's document: the `prefix_hash`
/// preset under a view of 64 boundaries, sixteen tokens apart. A turn's
/// prompt of 1,024 tokens reaches each, and has a head at each.
fn many_heads() -> PolicySpec {
    let mut document = preset("prefix_hash");
    document.view.boundaries = (1..=64).map(|at| at * 16).collect();
    document
}

/// The `cache_aware_by_size` cell's document: the `cache_aware` preset
/// behind a binding that takes the model's prompts of a million tokens and
/// more for a profile that reads no holder. No turn of the cell is that
/// long: the preset's own binding takes each, past the one that asks.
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

/// The `cache_aware_by_rows` cell's document: [`by_size`]'s, whose binding
/// of prompts of a million tokens and more names the preset's profile
/// under a sample of one. That profile is named other rows than the
/// preset's, so the preset's own binding, the later of the two, reads a
/// table of its own.
fn by_rows() -> PolicySpec {
    let mut document = by_size();
    let mut narrow = document.profiles["cache_aware"].clone();
    narrow.pick = serde_json::from_str(r#"{"best":{"sample":1}}"#).expect("a picker");
    document.profiles.insert("plain".to_owned(), narrow);
    document
}

/// [`by_rows`] as a host of the placing calls applies it: the sum of its
/// catalog says that it reads holders by the profile.
fn by_profile(document: &PolicySpec) -> AppliedSpec {
    let catalog = smg_grand_central::stages::StageRegistry::builtin().asking_by_placing_calls();
    priority::applied(document, catalog)
}

/// The document of a cell named by a preset and `_by_size`, of the four
/// presets with one profile and no ring (`power_of_two_by_size` and the
/// three one pick decides): the preset `name` whose binding takes the
/// model's prompts under a million tokens, ahead of a copy of it that
/// asks nothing. Every turn of such a cell is shorter: the binding that
/// asks takes each.
fn sized(name: &str) -> PolicySpec {
    let mut document = preset(name);
    let rest = document.bindings[0].clone();
    let asks = &mut document.bindings[0];
    asks.matcher.prompt_tokens = serde_json::from_str(r#"{"max":1000000}"#).ok();
    document.bindings.push(rest);
    document
}

/// The document of a cell named by a preset and `_by_tenant`
/// (`power_of_two_by_tenant`, `round_robin_by_tenant`): the preset `name`
/// behind a copy of its binding that asks a tenant. No turn of such a cell
/// states a tenant: the preset's own binding takes each, past the one that
/// asks. A tenant is neither a prompt's size nor a band, so a list keeps
/// no binding of the model, and the lookup of every binding finds each
/// turn's.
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

/// [`by_tenant`]'s document as a host that states each request's tenant
/// applies it: a binding matches by a tenant over such a catalog alone.
/// The catalog says the words of every other cell's too
/// ([`labelled::applied`]).
fn stating_tenants(document: &PolicySpec) -> AppliedSpec {
    let catalog = smg_grand_central::stages::StageRegistry::builtin().holding_labels();
    let catalog = catalog.following_first_decisions().stating_tenants();
    AppliedSpec::validate_in(document, &catalog, &[]).expect("a valid document")
}

/// `document`, of a cell that matches by a prompt's size ([`by_size`],
/// [`sized`], [`pair_by_size`]), with a request's estimated uncached
/// tokens asked in the size's place, under the same bounds. No turn of a
/// cell is estimated at a million tokens, so the binding that asks takes
/// the turns it took by their sizes, and leaves the ones it left.
fn by_the_estimate(mut document: PolicySpec) -> PolicySpec {
    let asks = &mut document.bindings[0].matcher;
    asks.uncached_tokens = asks.prompt_tokens.take();
    document
}

/// What a cell that matches by the estimate asks of a run ahead of its
/// callers: they hold conversations ([`conversations::fits`]), and ask by
/// the one call (`--entry place`), which takes the estimate. A host's own
/// maker states none, and a turn asked by it would count none of the cost.
fn fits_the_one_call(run: &Run) {
    conversations::fits(run);
    assert!(
        run.entry == "place",
        "the cell's callers ask the one call, which takes the estimate: --entry place"
    );
}

/// The `power_of_two_by_size_beside_a_ring` cell's document: that of
/// `power_of_two_by_size` behind a binding that takes the model's prompts
/// of a million tokens and more for the profile of the `prefix_hash`
/// preset, which places by a prompt's heads on a hash ring. No turn of the
/// cell is that long: the binding of `power_of_two_by_size` takes each.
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

/// The `power_of_two_by_size_beside_two_rings` cell's document: that of
/// `power_of_two_by_size_beside_a_ring` behind a binding that takes the
/// model's prompts of two million tokens and more for a second profile of
/// the prefix form, which cuts a prompt at 512 tokens where the preset's
/// cuts at 256. No turn of the cell is as long as either binding asks: the
/// binding of `power_of_two_by_size` takes each.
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

/// The document of the two cells named `..._beside_a_keyed_ring`: the
/// `consistent_hashing` preset behind a binding that takes the cells'
/// model for the profile of the preset `name`. The ring's binding takes
/// every other model. The spec names the ring's key sources and its
/// target source, and the profile of `name` reads no key.
fn beside_a_keyed_ring(name: &str) -> PolicySpec {
    let mut document = preset("consistent_hashing");
    let mut own = preset(name);
    document.profiles.append(&mut own.profiles);
    let mut binding = own.bindings.remove(0);
    MODEL.clone_into(&mut binding.matcher.model);
    document.bindings.insert(0, binding);
    document
}

/// The `least_load_ring_canary` cell's document: the `least_load` preset
/// whose binding names the profile of the `prefix_hash` preset as its
/// canary, for every request. That profile places by a prompt's heads on a
/// hash ring, and the binding's own profile reads none: the canary reads
/// the ring by a place of its own.
fn ring_canary() -> PolicySpec {
    let mut document = preset("least_load");
    let ring = preset("prefix_hash").profiles.into_values().next();
    let ring = ring.expect("the preset's profile");
    document.profiles.insert("ring".to_owned(), ring);
    let canary = r#"{"profile":"ring","percent":100}"#;
    document.bindings[0].canary = serde_json::from_str(canary).ok();
    document
}

/// The document of the two cells named `least_load_rows_canary`: the
/// `least_load` preset whose binding names the profile of the `cache_aware`
/// preset as its canary. That profile is named cached-block rows and the
/// binding's own profile reads none: the canary reads rows of its own, and
/// the place's holders are its profile's. The canary takes every request,
/// or under `header` the requests that carry that header, which the view
/// then lists.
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

/// The document of the three cells named `pair_..._by_size`: the pair
/// document of the preset `name` behind a binding that takes the model's
/// prompts of a million tokens and more for a second prefill profile, a
/// copy of the preset's. No turn of a cell is that long: the preset's own
/// binding takes each pair, past the one that asks. Both bindings name the
/// preset's decode profile.
fn pair_by_size(name: &str) -> PolicySpec {
    behind_a_size(pair::of(name))
}

/// `document`, a pair's or an encode request's, behind a binding that
/// takes the model's prompts of a million tokens and more for a second
/// prefill profile, a copy of the document's own. Both bindings name the
/// document's other profiles.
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

/// The `pair_round_robin_past_least_load` cell's document: the round-robin
/// pair document behind a binding that takes the model's prompts of a
/// million tokens and more for the prefill profile of the `least_load`
/// pair, whose scorer reads each worker's load. No turn of the cell is that
/// long: the round-robin binding takes each pair, past the one that asks.
fn pair_past_least_load() -> PolicySpec {
    let mut document = pair_by_size("round_robin");
    let scored = pair::of("least_load").profiles.remove("prefill");
    let scored = scored.expect("the pair's prefill profile");
    document.profiles.insert("long".to_owned(), scored);
    document
}

/// The `pair_round_robin_beside_least_load` cell's document: that of
/// `pair_round_robin_past_least_load` with its first binding asking nothing
/// and naming another model. No turn of the cell is that model's: the
/// round-robin binding takes each pair by its model alone.
fn pair_beside_least_load() -> PolicySpec {
    let mut document = pair_past_least_load();
    let other = &mut document.bindings[0].matcher;
    other.prompt_tokens = None;
    "another-model".clone_into(&mut other.model);
    document
}

/// The `pair_round_robin_beside_a_decode_ring` cell's document: that of
/// `pair_round_robin_by_size` behind a pair's binding of another model
/// whose decode profile is the hash ring's. No turn of the cell names that
/// model: the round-robin binding takes each pair, past the one that asks,
/// and neither of the two reads a ring.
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

/// The `power_of_two_retry_beside_rotation` cell's document: the
/// `power_of_two` preset behind a binding of another model under a profile
/// of the rotation. No turn of the cell names that model: the preset's own
/// binding takes each. A retry is decided out of line under a document of
/// rotations alone: under this one it runs the code a first attempt runs,
/// and the cell holds it to that.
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

/// The pair document of a round-robin prefill beside the hash ring's
/// decode: the decode's side alone reads a request's target source.
fn ring_decode() -> PolicySpec {
    PolicySpec::pair_presets("round_robin", "consistent_hashing").expect("a preset's name")
}

/// The `resident_work` cell's document: the `power_of_two` preset over
/// resident tokens, which costs every worker by the `resident-work`
/// scorer. The cell's reports count their resident tokens ([`resident`]).
fn resident_work() -> PolicySpec {
    let metric = PowerOfTwoMetric::ResidentTokens {
        request_tokens: 2_048,
    };
    PolicySpec::power_of_two(metric).expect("a form of the preset")
}

/// The document of the `power_of_two_requests` and
/// `power_of_two_fewest_sessions` cells, one an operator writes: the
/// `power_of_two` preset's profile with `scorer` as its one scorer. The
/// picker's two draws are compared by their requests in flight under
/// `least-requests`, and under `fewest-sessions` by the session keys each
/// holds a request in flight for.
fn two_by(scorer: &str) -> PolicySpec {
    let mut document = preset("power_of_two");
    let profile = document.profiles.get_mut("power_of_two");
    let profile = profile.expect("the preset's profile");
    profile.score = vec![scorer.into()];
    document
}

/// The document of the `pair_power_of_two_requests`,
/// `pair_power_of_two_fewest_sessions` and
/// `pair_power_of_two_prefix_affinity` cells: the pair of that profile,
/// `scorer` as the one scorer of each side.
fn pair_two_by(scorer: &str) -> PolicySpec {
    let mut document = pair::of("power_of_two");
    for profile in document.profiles.values_mut() {
        profile.score = vec![scorer.into()];
    }
    document
}

/// The `cache_aware` preset with one parameter more on its
/// `prefix-affinity` stage, the preset's second scorer: the `decay` of a
/// holder's match, or the `temperature` of the draw among the holders.
fn affinity_with(parameter: &str, value: f32) -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let stage = |text: &str| -> ScoreSpec { serde_json::from_str(text).expect("a scorer") };
    // The slot holds the preset's own stage to the letter before the one
    // parameter joins it: a preset that moves or turns it stops the cell.
    let slot = &mut profile.score[1];
    let plain = stage(r#"{"prefix-affinity":{"weight":4}}"#);
    assert_eq!(*slot, plain, "the preset's second scorer");
    *slot = stage(&format!(
        r#"{{"prefix-affinity":{{"weight":4,"{parameter}":{value}}}}}"#
    ));
    document
}

/// The `cache_aware_whole` cell's document: the `cache_aware` preset with a
/// second `warmup-slice` stage that rules by another window than the
/// preset's own. No one ruling then names the profile's warming rows, so
/// the profile is named no row and each decision is handed its column
/// whole.
fn handed_whole() -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let second = r#"{"warmup-slice":{"weight":1,"secs":7}}"#;
    profile
        .score
        .push(serde_json::from_str(second).expect("a scorer"));
    document
}

/// The document of the `prefix_affinity_requests` and
/// `prefix_affinity_fewest_sessions` cells, one an operator writes: the
/// `cache_aware` preset's profile with two scorers, its `prefix-affinity`
/// and `scorer`, under the preset's picker, `best` over a sample of 16.
/// The cells' callers are the `cache_aware` cell's.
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

/// The `cache_aware_indexed_accounted` cell's document: the `cache_aware`
/// preset whose `prefix-affinity` stage reads an accounting time of a
/// minute. Every turn of a run then stands inside the time, whatever the
/// run's pace.
fn accounted() -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let stage = |text: &str| -> ScoreSpec { serde_json::from_str(text).expect("a scorer") };
    // The slot holds the preset's own stage to the letter before the time
    // joins it: a preset that moves or turns it stops the cell.
    let slot = &mut profile.score[1];
    let plain = stage(r#"{"prefix-affinity":{"weight":4}}"#);
    assert_eq!(*slot, plain, "the preset's second scorer");
    *slot = stage(r#"{"prefix-affinity":{"weight":4,"accounting_ttl_ms":60000}}"#);
    document
}

/// The `cache_aware_held_credited` cell's document: the `cache_aware`
/// preset whose `prefix-affinity` stage writes the uncached credit.
fn credited() -> PolicySpec {
    let mut document = preset("cache_aware");
    let profile = document.profiles.get_mut("cache_aware");
    let profile = profile.expect("the preset's profile");
    let stage = |text: &str| -> ScoreSpec { serde_json::from_str(text).expect("a scorer") };
    // The slot holds the preset's own stage to the letter before the word
    // joins it: a preset that moves or turns it stops the cell.
    let slot = &mut profile.score[1];
    let plain = stage(r#"{"prefix-affinity":{"weight":4}}"#);
    assert_eq!(*slot, plain, "the preset's second scorer");
    *slot = stage(r#"{"prefix-affinity":{"weight":4,"spill":{"uncached_credit":true}}}"#);
    document
}

/// The `round_robin_cost` cell's document: the `round_robin` preset with a
/// `least-cost` scorer over the tokens a worker's report says wait in its
/// queue. The rotation reads no score, and the scorer only scores: a plain
/// request of the cell is decided by one pick, with the scorer left
/// unasked.
fn round_robin_cost() -> PolicySpec {
    let mut document = preset("round_robin");
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
        "unreported":"missing-as-zero"}}"#;
    let profile = document.profiles.get_mut("round_robin");
    let profile = profile.expect("the preset's profile");
    profile.score = vec![serde_json::from_str(cost).expect("a scorer")];
    document
}

/// The `sent_cost` cell's document: the `least_load` preset costed by its
/// profile's count of sends. Each decision reads every row's count, the
/// requests the row was sent and their prompt tokens, and each leased
/// decision adds its send to its row's.
fn sent_cost() -> PolicySpec {
    let mut document = preset("least_load");
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1,
        "sent.requests":1000,"sent.tokens":1},"unreported":"missing-as-zero"}}"#;
    let profile = document.profiles.get_mut("least_load");
    let profile = profile.expect("the preset's profile");
    profile.score = vec![serde_json::from_str(cost).expect("a scorer")];
    document
}

/// The profile of the preset `name` under the stock sessions rule, a new
/// session placed by the profile's own stages, and `kept`, the rule's word
/// of a request it places alone. A gateway's routing settings write
/// `untold` for the sticky override's rule: a pinned request is kept from
/// the profile, and its prompt is handed to no record. Under `told`, the
/// rule's default, a pinned request is the profile's own: it is named its
/// prompt's holders, and its prompt is written for its worker where the
/// profile's own decisions write theirs.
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

/// The sessions of a cell under a sessions rule: each one's routing key and
/// the hashes of its prompt.
static SESSIONS: OnceLock<Vec<(String, smg_grand_central::engine::PromptHashes)>> = OnceLock::new();

/// Makes the cell's 4,096 sessions, each with a prompt of 1,024 tokens of
/// its own, hashed as `engine`'s document reads a prompt.
fn sessions(engine: &InProcess) {
    use smg_grand_central::engine::{DecisionEngine, HashSeeds};
    let one = |at: u32| {
        let tokens: Vec<u32> = (at * 100_000..at * 100_000 + 1_024).collect();
        let hashes = engine.prompt_hashes(MODEL, Some(&tokens), None, HashSeeds::PLAIN);
        (format!("session-{at:04}"), hashes)
    };
    SESSIONS.get_or_init(|| (0..4_096).map(one).collect());
}

/// A request of one of the cell's sessions: its routing key in the clear,
/// which a host counts on each worker, and its prompt's hashes.
fn session(seed: u64) -> Request<'static> {
    let sessions = SESSIONS.get().expect("the cell's sessions");
    let (key, prompt) = &sessions[(seed % sessions.len() as u64) as usize];
    let mut request = plain(seed);
    request.facts.session_key = Identity::plain(key);
    request.facts.session_counted = true;
    prompt.write_to(&mut request.facts);
    request
}

/// Whether the run's cell made its sessions ([`sessions`]): a cell under
/// a sessions rule does, behind its engine.
fn keeps_sessions() -> bool {
    SESSIONS.get().is_some()
}

/// The routing key of the session [`session`] makes a request of for
/// `seed`: what a caller of the one call states under the key's header
/// (`--entry place_keyed`).
fn session_key(seed: u64) -> &'static str {
    let sessions = SESSIONS.get().expect("the cell's sessions");
    &sessions[(seed % sessions.len() as u64) as usize].0
}

/// A seed for each of the cell's sessions, in their order: over them
/// [`session`] and [`session_key`] name every session once. None where the
/// run's cell made no sessions.
fn session_seeds() -> impl Iterator<Item = u64> {
    0..SESSIONS.get().map_or(0, Vec::len) as u64
}

/// A routing key of a request's own (`--new-keys 1`): the sixteen
/// hexadecimal digits of `seed`, written into `digits`. A turn whose seed
/// no earlier turn took states its session's first request. The list's
/// untimed first requests take the seeds of a caller's first turns, and
/// every later turn has a seed of its own.
fn seed_digits(seed: u64, digits: &mut [u8; 16]) -> &str {
    for (at, digit) in digits.iter_mut().enumerate() {
        let nibble = (seed >> (60 - 4 * at)) & 0xf;
        *digit = b"0123456789abcdef"[nibble as usize];
    }
    // Sixteen ASCII digits: the conversion cannot fail.
    std::str::from_utf8(digits).unwrap_or_default()
}

/// [`plain`]'s request with a routing key of its own, by its seed: the
/// first request of its key where no earlier request took the seed.
fn first_of_its_key(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.facts.session_key = Identity::hashed(mix(seed) | 1);
    request
}

/// A plain single request of 1,024 prompt tokens: it asks only a worker.
fn plain(seed: u64) -> Request<'static> {
    let mut facts = RequestFacts::default();
    facts.model = MODEL;
    facts.phase = Phase::Single;
    facts.prompt_tokens = 1_024;
    facts.seed = seed;
    Request::of(b"bench", facts)
}

/// A request held to a runtime, as a request pinned to a wire states it:
/// only a worker that states the first runtime's number takes it
/// ([`published`]). Such a request is not plain: the engine's own entry
/// makes it and decides it whole. The one call for a request picks it
/// among the workers on the runtime under the crate's own rotation, and
/// asks it its decision under any other picker.
fn on_runtime(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.constraints.demands.runtime = 1;
    request
}

/// A request that sets up a realtime session: only a worker that takes
/// such a session takes it ([`published`]). It is the demand a decision
/// judges last. Such a request is not plain, and is asked as the request
/// of [`on_runtime`] is.
fn on_realtime(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.constraints.demands.realtime = true;
    request
}

/// A request that bounds its completion, as a host states a request's
/// budget: only a worker whose window holds the bound takes it. No worker
/// of a run states a window, so each of them meets it. Such a request is
/// not plain: the engine makes it and decides it whole.
fn bounded(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.constraints.demands.output_window = 256;
    request
}

/// [`plain`]'s request at its second attempt: it states the attempt's
/// number and names the worker its first attempt went to, one of the
/// list's by the turn's seed ([`RING`] keeps the list's ids). Such a
/// request is not plain: the engine makes it and decides it among the
/// workers it has not tried.
fn retried(seed: u64) -> Request<'static> {
    let mut request = plain(seed);
    request.facts.attempt = 1;
    if let Some(ListOrder(_, ids)) = RING.get() {
        let tried = &ids[seed as usize % ids.len()];
        request.facts.tried = std::slice::from_ref(tried);
    }
    request
}

/// The routing keys a keyed cell's callers send, one a turn by its seed.
const KEYS: u64 = 1_024;

/// The ring a host lends with a keyed request: the list's addresses in the
/// list's order, walked round once from the place a key states. A stand-in
/// for the ring a host keeps: a walk hashes nothing and it holds no points,
/// so a keyed cell counts what the engine does with a lent ring and no
/// lookup of a host's ring. As a host's ring does, it keeps each worker's id
/// beside its address, hashed once where the ring is made, and names a
/// worker by it.
#[derive(Debug)]
struct ListOrder(Vec<String>, Vec<WorkerId>);

/// A list's entries, round once from the entry a position states.
fn round<T>(list: &[T], position: u64) -> impl Iterator<Item = &T> {
    let (before, behind) = list.split_at(position as usize % list.len());
    behind.iter().chain(before)
}

impl LentRing for ListOrder {
    fn position(&self, _: &str) -> u64 {
        0
    }

    // A head stands at its own size: nothing is hashed for it either.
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
    /// The ring of `workers`, in the list's order.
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

/// The run's ring, made of its list before the first request ([`lend`]).
static RING: OnceLock<ListOrder> = OnceLock::new();

/// Makes the run's ring of `workers`, in the list's order.
fn lend(workers: &[Arc<dyn Worker>]) {
    let lent = RING.set(ListOrder::of(workers));
    lent.expect("one list a run");
}

/// Where each routing key stands on the ring: its own number, kept as a
/// host keeps what its ring answered for a key.
static PLACES: [u64; KEYS as usize] = {
    let mut places = [0; KEYS as usize];
    let mut key = 0;
    while key < places.len() {
        places[key] = key as u64;
        key += 1;
    }
    places
};

/// [`plain`]'s request with a routing key, one of [`KEYS`]: a ring places
/// it by the key. Its host lends its ring with it ([`RING`]) and states
/// where the key stands there ([`PLACES`]).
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

/// A mix of `value`'s bits: a seed a request, a report's numbers a worker.
fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Which binding of a run's document names a copy of the cell's profile as
/// its shadow.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shadowed {
    /// None: the document is the cell's preset as it stands.
    No,
    /// The cell's own binding: each decision has a shadow.
    Twin,
    /// A binding of another model: the cell's decisions have none.
    Other,
}

/// One run, as the switches state it.
struct Run {
    /// Whether the cell's binding names an admission that is on, and
    /// whether that admission holds the band of the cell's requests: the
    /// bench's `admitted` file reads it.
    admission: Option<bool>,
    /// Whether that admission holds requests (`mode: enforce`), under a
    /// host that holds them.
    enforced: bool,
    /// What the run times of a ticket under such an admission: nothing,
    /// its issue or its turn.
    ticketed: admitted::Ticketed,
    /// Whether the cell's admission states a `share` under 1, under
    /// `count-only`.
    shared: bool,
    /// The count of hosts that the run's host states to its engines ahead
    /// of the run (`--hosts`): each admission of the run then follows it,
    /// by a `share` left out. Zero where the run states none.
    hosts: u32,
    /// Whether a binding of another model names the cell's admission, and
    /// the cell's own names none.
    elsewhere: bool,
    /// Whether that other model's admission keeps a load limit of its encoders.
    elsewhere_encoders: bool,
    /// Whether that other model's binding is a pair's, in an encode
    /// request's cell (`--admission elsewhere-pair`): no binding of the
    /// plan `epd` then names the admission.
    elsewhere_pair: bool,
    /// Whether the binding that names the admission is a second one of the
    /// cell's own model, behind a tenant that no request of the run states
    /// (`--admission beside`): the cell's own binding names none.
    beside: bool,
    /// Whether the admission of a run that times a ticket lists a queue
    /// of its own for the band of the cell's requests: the bench's
    /// `admitted` file reads it.
    bands: bool,
    /// Whether that entry states the age at which its first ticket is
    /// starved, too (`--bands 2`).
    ages: bool,
    /// Whether that entry says `first-fit`, too (`--bands 3`): it ages as
    /// under `--bands 2`.
    first_fit: bool,
    /// The order that a queue of its own says for the band of the cell's
    /// requests (`--order`), beside the age at which its first ticket is
    /// starved: the bench's `admitted` file reads it.
    order: Option<String>,
    /// Where the cell's admission lists a queue of its own that reserves a
    /// share of every load limit: 1 over the band of the cell's requests,
    /// 2 under it, 0 nowhere. The bench's `admitted` file reads it.
    reserve: u8,
    /// How many queues a ticket run's scheduler lists (`--queues`), or 0.
    queues: usize,
    /// Whether that other model's own list of the run's workers is asked
    /// once ahead of the run, so the workers stand in the admission's pool
    /// (`--admission elsewhere-asked`).
    pooled: bool,
    /// What the run asks of an admission whose entry lets a band put a
    /// placed request out (`--put-out`): 0 nothing. The bench's `waited`
    /// file reads it, and says what each number is.
    put_out: u8,
    callers: usize,
    /// How many in a hundred of the cell's requests a copy of the cell's
    /// profile decides, as its binding's canary; `0` names none.
    canary: u64,
    cell: Cell,
    /// How many partner classes a side of a pair's cell holds: one, every
    /// prefill beside every decode, or two, each prefill beside the
    /// decodes of its own parity. The bench's `pair` file reads it.
    classes: usize,
    /// The KiB a caller walks before each timed decision; `0` walks none.
    cold_kb: usize,
    decisions: u64,
    /// How many engines a caller asks by turns: one, or two.
    engines: u64,
    /// The entry asked for a request: the bench's `place` file reads it.
    entry: String,
    /// How many workers of the list hold the head in a cell named `held`,
    /// with no conversation stored; `0` stores every conversation, and the
    /// head for every worker: the bench's `conversations` file reads it.
    holders: usize,
    /// Whether each request of the keyed placing call states the size of
    /// its body.
    key_body: bool,
    /// How many workers of the list share one that carries the label the
    /// cell's binding lists, the first of each so many; `0` lists none.
    labels: usize,
    /// The place of the binding that lists that label, where it is not the
    /// cell's own.
    labels_at: Option<usize>,
    /// The key of the one limit the cell's admission states, and whether
    /// the cell's requests state a tenant: the bench's `admitted` file
    /// reads it.
    limit: Option<admitted::Limit>,
    /// The mode the cell's admission writes each limit in, and whether a
    /// limit refuses the run's requests: the bench's `admitted` file reads
    /// it.
    limit_mode: admitted::Mode,
    /// Whether each limit the cell's admission states names an amount of
    /// tokens beside its requests: the bench's `admitted` file reads it.
    limit_tokens: bool,
    /// Whether each limit the cell's admission states names a budget for
    /// each kind of token too: the bench's `admitted` file reads it.
    limit_kinds: bool,
    /// Whether a binding of another model names the admission that states
    /// the cell's limit, and the cell's own names none: no limit charges a
    /// request of the run.
    limit_elsewhere: bool,
    /// What the run's requests do with a refusal's block: whether each
    /// lends the cell that the engine writes it in, and whether the places
    /// of the cell's admission write one. The bench's `admitted` file
    /// reads it.
    block: admitted::Block,
    /// The metric that each load limit of the cell's admission reads of its
    /// side's sends: the bench's `admitted` file reads it.
    line: admitted::Term,
    /// How many lists of the cell's workers a caller asks by turns: one, or
    /// two.
    lists: u64,
    /// Whether the host of a pair's cell reads each place's worker at every
    /// answer of its gate: the bench's `pair` file reads it.
    live_gates: bool,
    /// Whether each request of the keyed placing call states a key of its
    /// own, its seed's digits: each is then its session's first request.
    new_keys: bool,
    /// How many decodes at the end of a pair's cell have no room at their
    /// host's gate: the bench's `pair` file reads it.
    no_room: usize,
    /// How many other models the document states, each bound to a copy of
    /// the cell's profile under a name of its own.
    other_models: usize,
    /// The stock spec whose profile each other model is bound to, in the
    /// place of a copy of the cell's.
    other_profile: Option<String>,
    overloaded: bool,
    /// The priority header each request carries, where the run names one.
    priority_header: Option<priority::Header>,
    /// How many tenants the document names beside `"*"` under a priority
    /// table. A run that states no count adds no table.
    priority_tenants: Option<usize>,
    publish_ms: u64,
    /// What refuses every pair of a pair's cell: the bench's `pair` file
    /// reads it.
    refused: pair::Refused,
    /// The requests that the load limit of a run of `enforced-queue`
    /// holds; `0`, the default, leaves it one: the bench's `admitted` file
    /// reads it.
    room: usize,
    /// The seconds each stretch of a run by the clock lasts; `0`, the
    /// default, has each caller make `decisions` of them: the bench's
    /// `threads` file reads it.
    seconds: u64,
    shadow: Shadowed,
    /// How many sizes the prompts of a run of `enforced-queue` take turns
    /// among; `0`, the default, leaves each request the plain prompt: the
    /// bench's `admitted` file reads it.
    sizes: u64,
    /// How many tenants the requests of a run under a limit by tenant take
    /// turns among; `0`, the default, leaves them the bench's 1,024. A run
    /// of `enforced-queue` states as many, and none under `0`.
    tenants: u64,
    /// How many workers at the end of the list are out of service; `0`
    /// leaves every worker ready, and the list at rest.
    unready: usize,
    /// Whether a thread of its own turns the engine's task behind its first
    /// step.
    upkeep_thread: bool,
    /// `--window`: the bench's `admitted` file reads it.
    window: bool,
    workers: usize,
}

/// The most KiB a caller walks before a timed decision, 1 GiB: above every
/// cache a decision reads from, and its bytes fit a `usize` on any target.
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
        reserve: 0,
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
        limit_elsewhere: false,
        block: admitted::Block::No,
        line: admitted::Term::Requests,
        lists: 1,
        live_gates: false,
        new_keys: false,
        no_room: 0,
        other_models: 0,
        other_profile: None,
        overloaded: false,
        priority_header: None,
        priority_tenants: None,
        publish_ms: 0,
        refused: pair::Refused::No,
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
        // Cargo's own switch for a bench binary.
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
                // Here, where the size is read: the bytes of a greater one
                // can wrap, down to a run that walks nothing.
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
            "--limit-elsewhere" => run.limit_elsewhere = number() != 0,
            "--line" => run.line = admitted::Term::named(&value),
            "--lists" => run.lists = number(),
            "--live-gates" => run.live_gates = number() != 0,
            "--new-keys" => run.new_keys = number() != 0,
            "--no-room" => run.no_room = number() as usize,
            "--order" => run.order = Some(value.clone()),
            "--other-models" => run.other_models = number() as usize,
            "--other-profile" => run.other_profile = Some(value.clone()),
            "--runtimes" => RUNTIMES.store(number() as u32, Ordering::Relaxed),
            "--overloaded" => run.overloaded = number() != 0,
            "--priority-header" => run.priority_header = Some(priority::Header::named(&value)),
            "--priority-tenants" => {
                let tenants = number();
                assert!(tenants <= 65_536, "--priority-tenants: at most 65,536");
                run.priority_tenants = Some(tenants as usize);
            }
            "--publish-ms" => run.publish_ms = number(),
            "--put-out" => {
                let stated = number();
                assert!(stated <= 4, "--put-out: 1 to 4, as the `waited` file says");
                run.put_out = stated as u8;
            }
            "--queues" => {
                // Eight at the most, checked ahead of the validator.
                let queues = number();
                assert!((1..=8).contains(&queues), "--queues: 1 to 8");
                run.queues = queues as usize;
            }
            "--refusal-block" => run.block = admitted::Block::named(&value),
            "--refused" => run.refused = pair::Refused::named(&value),
            "--reserve" => {
                let reserve = number();
                assert!(
                    reserve <= 2,
                    "--reserve: 1 over the requests' band, 2 under"
                );
                run.reserve = reserve as u8;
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
    if run.priority_tenants.is_some() {
        assert!(
            run.entry == "place",
            "--priority-tenants at the entry `place`"
        );
        assert!(
            run.limit.is_none() && run.admission.is_none(),
            "--priority-tenants beside no --limit or --admission"
        );
        // Such a cell's callers make turns of their own and time them: no
        // turn of theirs would read the table that the run reports.
        assert!(
            run.cell.caller.is_none(),
            "--priority-tenants on a cell whose callers ask the run's own turn"
        );
    }
    run
}

/// One report a worker: queued token-work, running requests, KV pressure
/// and a live rate, as the gateway's decision bench gives its fleet.
fn reports(workers: &[Arc<dyn Worker>]) -> HashMap<String, WorkerLoadResponse> {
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
    workers.iter().enumerate().map(report).collect()
}

/// The `resident_work` cell's reports count resident tokens: each states
/// those of its running requests, a few thousand a request and different
/// from worker to worker, so the cell's scorer costs a row by its report.
/// The reports of every other cell count none.
fn resident(loads: &mut HashMap<String, WorkerLoadResponse>) {
    for report in loads.values_mut() {
        let rank = &mut report.loads[0];
        let context = 3_000 + i64::from(rank.num_waiting_uncached_tokens) % 2_000;
        rank.num_resident_tokens = Some(i64::from(rank.num_running_reqs) * context);
    }
}

/// One turn's request as its host states it: made where the engine makes
/// one. It gives no load snapshot: the engine reads its own.
struct Stated<'a> {
    host: &'a Host,
    seed: u64,
    /// The turn's prompt, where the cell's callers hold conversations.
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
        // The conversation so far, as its host hashed it: the first blocks
        // of its full prompt.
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

/// The tokens of its prompt that each end of the run states. `--end-tokens`
/// sets it where the switches are read, ahead of every request: under zero
/// an end states no count.
static END_TOKENS: AtomicU32 = AtomicU32::new(1_024);

/// The tokens of its prompt that an end of the run states ([`END_TOKENS`]).
#[inline(always)]
fn end_tokens() -> u32 {
    END_TOKENS.load(Ordering::Relaxed)
}

/// How many runtimes the run's host states of its workers, one of them of
/// each worker by its place: zero states nothing. `--runtimes` sets it
/// where the switches are read, and a cell whose request is held to a
/// runtime sets it behind its engine ([`states_runtimes`]). Both are ahead
/// of every list.
static RUNTIMES: AtomicU32 = AtomicU32::new(0);

/// What a cell whose request is held to a runtime makes behind its engine:
/// its host states two runtimes, where the run names no count.
fn states_runtimes(_: &InProcess) {
    let _ = RUNTIMES.compare_exchange(0, 2, Ordering::Relaxed, Ordering::Relaxed);
}

/// Of which workers the run's host states that they take a realtime
/// session: of each whose place this number divides, and of none where it
/// is zero. A cell whose request sets such a session up sets it behind its
/// engine ([`states_realtime`]), ahead of every list.
static REALTIME: AtomicU32 = AtomicU32::new(0);

/// What a cell whose request sets up a realtime session makes behind its
/// engine: its host states of every other worker that it takes one.
fn states_realtime(_: &InProcess) {
    REALTIME.store(2, Ordering::Relaxed);
}

/// A list of worker objects as the run's host publishes it: the list, the
/// cell beside it, and what the host states of each worker. Where the
/// run's host states runtimes ([`RUNTIMES`]), it states the number of one
/// of them of each worker, by the worker's place, from one up. Where it
/// states realtime sessions ([`REALTIME`]), it states of each worker
/// whether it takes one. Where it states neither, nothing.
fn published(workers: &Arc<[Arc<dyn Worker>]>) -> PublishedList {
    let runtimes = RUNTIMES.load(Ordering::Relaxed);
    let sessions = REALTIME.load(Ordering::Relaxed);
    if runtimes == 0 && sessions == 0 {
        return PublishedList::new(Arc::clone(workers));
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
    PublishedList::stating(Arc::clone(workers), facts)
}

/// What a host keeps for one list: the engine, which stands as long as the
/// process, the list as published ([`published`]), with the cell beside
/// it and what the run's host states of its workers, and the bench
/// cell's request.
struct Host {
    engine: &'static InProcess,
    list: PublishedList,
    request: fn(u64) -> Request<'static>,
    plain: Option<Plain>,
}

impl Host {
    /// How many times the list's reports were converted so far.
    fn conversions(&self) -> u64 {
        self.engine.conversions(self.list.lent())
    }

    /// One request by the engine's one entry: the place in the list it was
    /// sent to, with the dispatch and the end told where a decision is leased.
    fn place(&self, seed: u64, prompt: Option<&conversations::Turn<'_>>) -> Option<u32> {
        let stated = Stated {
            host: self,
            seed,
            prompt,
        };
        // The instant the engine dated the decision at, where it dated one.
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

    /// The dispatch and the end a host tells of a leased decision, in a
    /// function of its own: a profile then names the decision at the
    /// engine's entry apart from them, as [`Host::place`] less this.
    #[inline(never)]
    fn told(held: &mut DecisionGuard<&InProcess>, served: WorkerId, now: Instant) {
        held.dispatched(now);
        let mut end = Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, served);
        end.tokens_in = end_tokens();
        held.completed(&end, now);
    }
}

/// The word a turn asks of the second engine ahead of its decision, where
/// the run asks two engines by turns (`--engines 2`).
#[inline(always)]
fn ask(beside: Option<&InProcess>) {
    use smg_grand_central::engine::DecisionEngine;
    if let Some(engine) = beside {
        black_box(engine.with_spec(AppliedSpec::generation));
    }
}

/// One caller's turns by `turn`: its first untimed, then, behind the start
/// every caller waits at, its timed ones as one stretch, each behind
/// `before`. Says how many of those were placed, the stretch in
/// nanoseconds and its allocations. A caller with nothing ahead of a turn
/// hands `|| {}`: its stretch then runs the instructions of a loop
/// without `before`.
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

/// One byte of every 64-byte line of `buffer` read.
#[inline(never)]
fn cold_walk(buffer: &[u8]) -> u64 {
    buffer.iter().step_by(64).map(|byte| u64::from(*byte)).sum()
}

/// 16 KiB of stack under the caller's frame written again: the walk
/// leaves them cold, and the stack of a thread that serves stays warm.
#[inline(never)]
fn warm_stack() {
    black_box(&mut [0_u8; 16 * 1024]);
}

fn main() {
    let run = run();
    admitted::fits(&run);
    waited::fits(&run);
    threads::fits(&run);
    // `--lists 2` is a single request's cell's. A pair's cell and an encode
    // request's are run by their own files below, which turn between no
    // lists, and such a run would print the switch all the same.
    let by_its_file = ["pair_", "encode_"]
        .iter()
        .any(|kind| run.cell.name.starts_with(kind));
    assert!(
        run.lists == 1 || !by_its_file,
        "--lists 2 on a single request's cell alone"
    );
    // `--unready` is a single request's cell's too: those files make
    // their own lists.
    assert!(
        run.unready == 0 || !by_its_file,
        "--unready on a single request's cell alone"
    );
    assert!(
        run.priority_tenants.is_none() || !by_its_file,
        "--priority-tenants on a single request's cell alone"
    );
    // A pair's cell hands two lists and an encode request's three: such a
    // run is its file's. A pair's cell alone runs refused, short of a
    // room or in two partner classes.
    if pair::runs(&run) {
        return;
    }
    let open = run.refused == pair::Refused::No && run.no_room == 0 && !run.live_gates;
    assert!(
        open && run.classes == 1,
        "a pair's cell alone runs refused, short of a room, with live gates or in two classes"
    );
    if encode::runs(&run) {
        return;
    }
    let Cell {
        behind,
        document,
        fits,
        request,
        stores,
        validated,
        ..
    } = run.cell;
    fits(&run);
    // Ahead of the callers: one that stopped alone would leave the
    // others at their start.
    assert!(
        run.cold_kb == 0 || run.cell.caller.is_none(),
        "--cold-kb: the callers of cell {} time their own turns",
        run.cell.name
    );
    let workers: Arc<[Arc<dyn Worker>]> = (0..run.workers)
        .map(|at| match run.labels {
            every if every != 0 && at % every == 0 => labelled::worker(at, labelled::LABEL),
            _ if run.window => labelled::worker(at, admitted::WINDOW),
            _ => ready_worker(&address(at), MODEL),
        })
        .collect();
    lend(&workers);
    // The list's last workers out of service: each publishes a veto, and
    // the list does not rest.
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
        // A copy of the profile the cell's binding names.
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
            other.shadow = named;
            document.bindings.insert(0, other);
        } else {
            document.bindings[0].shadow = named;
        }
    }
    if run.canary != 0 {
        // A copy of the profile the cell's binding names, as its canary.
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
        // The cell's own binding stands behind the one a shadow of another
        // model put ahead of it. Each other model takes a copy of it and of
        // the profile it names, ahead of the cell's.
        let own = document.bindings[usize::from(run.shadow == Shadowed::Other)].clone();
        let live = own
            .profile
            .as_ref()
            .and_then(ProfileNames::one)
            .expect("a binding of one profile");
        // The profile of the stock spec the run names, its first by name
        // where the spec states more: the other models' in the copy's place.
        let stock = run.other_profile.as_deref().map(preset);
        let stock = stock.and_then(|stock| stock.profiles.into_values().next());
        let profile = stock.unwrap_or_else(|| document.profiles[live].clone());
        let others = (0..run.other_models).map(|at| {
            // An id as long as the cell's own, up to 100,000 of them: a
            // lookup that compares the two ids reads their letters.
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
        // The cell's own binding stands behind the other models' and the
        // one a shadow of another model put ahead of it. Another binding
        // lists the label where the run names its place.
        let own = run.other_models + usize::from(run.shadow == Shadowed::Other);
        labelled::held(&mut document, run.labels_at.unwrap_or(own));
    }
    admitted::named(&run, &mut document);
    priority::named(&run, &mut document);
    let spec = admitted::applied(&run, validated, &document);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    admitted::counted(&run, engine);
    behind(engine);
    stores(&run, engine);
    assert!(matches!(run.engines, 1 | 2), "one engine or two");
    // A cell whose callers make turns of their own times those turns
    // itself, and they ask one engine.
    assert!(
        run.engines == 1 || run.cell.caller.is_none(),
        "--engines 2 on a cell whose callers make turns of their own"
    );
    let beside = (run.engines == 2).then(|| -> &'static InProcess {
        let spec = admitted::applied(&run, validated, &document);
        let beside: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        admitted::counted(&run, beside);
        beside
    });
    let mut receiver = None;
    let feed = TestFeed::attached_to(|loads| receiver = loads);
    let mut loads = reports(&workers);
    (run.cell.reports)(&mut loads);
    let loads = signals::stated(&document, &workers, loads);
    feed.publish(&loads);
    // What a host does once: it hands its load monitor's channel and spawns
    // the engine's task, here on a runtime of its own.
    engine.set_loads(receiver.expect("the feed's channel"));
    let upkeep = Builder::new_current_thread().enable_time().build();
    let upkeep = upkeep.expect("a runtime");
    upkeep.spawn(engine.run());
    let host = Host {
        engine,
        list: published(&workers),
        request,
        plain: request(0).plain(),
    };
    // Under `--admission elsewhere-asked` the other model's own list of the
    // run's workers stands to the run's end: its one ask entered the
    // workers in the admission's pool.
    let _pooled = admitted::pooled(&run, engine, || published(&workers));
    let (publish, converted) = (|| feed.publish(&loads), || host.conversions());
    // The one call a host makes for a request, where the run asks it.
    if place::asked(&run, &host) {
        assert!(
            run.entry != ruled::ALONE,
            "a pair's cell alone takes place_alone"
        );
        assert!(run.lists == 1, "--lists 2 at the engine's own entry alone");
        if let Some(table) = priority::TABLE.get() {
            let demands = place::held(&host).unwrap_or_default();
            let ring = place::lent(&host);
            measure(&run, &host, upkeep, publish, converted, |seed| {
                ask(beside);
                table.one(&host, seed, demands, ring)
            });
            return;
        }
        // A cell whose single request states a hard demand and is plain
        // but for it: the call states the demand, in a turn of its own
        // (the bench's `place` file).
        if let Some(demands) = place::held(&host) {
            let ring = place::lent(&host);
            measure(&run, &host, upkeep, publish, converted, |_| {
                ask(beside);
                place::one_held(&host, demands, ring)
            });
            return;
        }
        // The callers of `enforced-mix` and `enforced-queue` keep requests
        // between their turns, so their turns are their own (the bench's
        // `threads` file): the list's first requests here each pass and end.
        if run.ticketed.by_many() {
            measure(&run, &host, upkeep, publish, converted, |_| {
                ask(beside);
                threads::passed(&host)
            });
            return;
        }
        // A run that times one caller's ticket stands every worker but the
        // last full, so that each turn's request finds the one worker left.
        admitted::stand(&run, &host, &workers);
        // A turn that puts one request out, under `--put-out 4`: ahead of
        // the admission's own turn of that run.
        if let Some(turn) = waited::turn_of(&run) {
            measure(&run, &host, upkeep, publish, converted, |_| {
                ask(beside);
                turn(&host);
                Some(0)
            });
            return;
        }
        if let Some(turn) = admitted::turn_of(&run) {
            measure(&run, &host, upkeep, publish, converted, |_| {
                ask(beside);
                turn(&host);
                Some(0)
            });
            return;
        }
        let (rule, ring) = (ruled::stated(&run), place::lent(&host));
        // The one call through the entry that takes a host's wait, under
        // `--put-out 2` and `3`.
        if let Some(listed) = waited::stated(&run) {
            if listed {
                measure(&run, &host, upkeep, publish, converted, |_| {
                    ask(beside);
                    waited::one::<true>(&host, rule, ring)
                });
            } else {
                measure(&run, &host, upkeep, publish, converted, |_| {
                    ask(beside);
                    waited::one::<false>(&host, rule, ring)
                });
            }
            return;
        }
        if worded::stated(&run) {
            measure(&run, &host, upkeep, publish, converted, |_| {
                ask(beside);
                worded::one(&host, ring)
            });
            return;
        }
        if handed::stated(&run) {
            measure(&run, &host, upkeep, publish, converted, |_| {
                ask(beside);
                place::one::<true, false>(&host, rule, ring)
            });
            return;
        }
        if by_answer::stated(&run) {
            measure(&run, &host, upkeep, publish, converted, |_| {
                ask(beside);
                place::one::<false, true>(&host, rule, ring)
            });
            return;
        }
        if run.entry == place::KEYED && run.new_keys {
            // Each request states a key of its own: its session's first.
            measure(&run, &host, upkeep, publish, converted, |seed| {
                ask(beside);
                let mut digits = [0_u8; 16];
                place::keyed(&host, seed_digits(seed, &mut digits))
            });
            return;
        }
        if run.entry == place::KEYED && run.key_body {
            // Each request states its body's size too.
            measure(&run, &host, upkeep, publish, converted, |seed| {
                ask(beside);
                place::keyed_sized(&host, session_key(seed))
            });
            return;
        }
        if run.entry == place::KEYED {
            measure(&run, &host, upkeep, publish, converted, |seed| {
                ask(beside);
                place::keyed(&host, session_key(seed))
            });
            return;
        }
        if admitted::refuses(&run) {
            assert!(
                run.entry == "place",
                "--limit-mode refused at the entry `place`"
            );
            let tenants = admitted::states_tenants(&run);
            if run.block != admitted::Block::No {
                // Chosen ahead of the run: no other turn lends a cell.
                measure(&run, &host, upkeep, publish, converted, |seed| {
                    ask(beside);
                    place::limited_lending(&host, seed, tenants)
                });
                return;
            }
            measure(&run, &host, upkeep, publish, converted, |seed| {
                ask(beside);
                place::limited(&host, seed, tenants)
            });
            return;
        }
        if admitted::states_tenants(&run) && run.tenants != 0 {
            // Chosen ahead of the run: a turn among the bench's own
            // tenants divides by no stated number.
            assert!(run.entry == "place", "--tenants at the entry `place`");
            let tenants = run.tenants;
            measure(&run, &host, upkeep, publish, converted, |seed| {
                ask(beside);
                place::of_tenants(&host, seed, tenants)
            });
            return;
        }
        if admitted::states_tenants(&run) {
            assert!(run.entry == "place", "--limit tenant at the entry `place`");
            measure(&run, &host, upkeep, publish, converted, |seed| {
                ask(beside);
                place::of_tenant(&host, seed)
            });
            return;
        }
        measure(&run, &host, upkeep, publish, converted, |_| {
            ask(beside);
            place::one::<false, false>(&host, rule, ring)
        });
        return;
    }
    assert!(
        !admitted::states_tenants(&run),
        "--limit tenant takes the entry `place`: the engine's own entry states no tenant here"
    );
    assert!(
        !admitted::refuses(&run),
        "--limit-mode refused takes the entry `place`: a turn that a limit sheds counts there"
    );
    // The cell's workers published a second time: a list of its own, asked
    // ahead of each turn's own decision (`--lists 2`).
    assert!(matches!(run.lists, 1 | 2), "one list or two");
    assert!(
        run.lists == 1 || run.cell.caller.is_none(),
        "--lists 2 on a cell whose callers make turns of their own"
    );
    if run.lists == 2 {
        // Chosen ahead of the run: a turn of one list holds no test of it.
        let other = Host {
            engine,
            list: published(&workers),
            request,
            plain: request(0).plain(),
        };
        measure(&run, &host, upkeep, publish, converted, |seed| {
            ask(beside);
            black_box(other.place(seed, None));
            host.place(seed, None)
        });
        return;
    }
    measure(&run, &host, upkeep, publish, converted, |seed| {
        ask(beside);
        host.place(seed, None)
    });
}

/// What turns the engine's task behind its first step: a thread of its own,
/// as a host's runtime does, or nothing (`--upkeep-thread 0`). A runtime
/// that no thread takes is given back, and its caller keeps it to the run's
/// end. Nothing reads a publication then, so such a run publishes once.
fn turned(run: &Run, upkeep: Runtime) -> Option<Runtime> {
    if run.upkeep_thread {
        thread::spawn(move || upkeep.block_on(pending::<()>()));
        return None;
    }
    assert_eq!(run.publish_ms, 0, "the task's thread reads a publication");
    Some(upkeep)
}

/// The run's decisions, each made by `decide`, and the run's one line.
/// `host` is the cell's host: `upkeep` is the runtime its engine's task was
/// spawned on, and a cell whose callers make turns of their own asks it.
/// `publish` publishes the reports again, as a new snapshot, and
/// `converted` says how many times the cell's lists had their reports
/// converted so far.
fn measure(
    run: &Run,
    host: &Host,
    upkeep: Runtime,
    publish: impl Fn() + Sync,
    converted: impl Fn() -> u64,
    decide: impl Fn(u64) -> Option<u32> + Sync,
) {
    // The task's first step is taken ahead of the list's first requests:
    // the runtime is turned for it, then requests are made until one reads
    // the engine's snapshot, each try a request of its own. A list converts
    // its reports once its requests have looked up as many as it holds, so
    // the tries follow the list's length. A thread of its own turns the
    // runtime from then on, where the run has one (`turned`).
    let read = || !host.engine.spec().needs().loads || converted() > 0;
    for probe in 0..1_000 + run.workers as u64 {
        if read() {
            break;
        }
        if probe < 16 {
            upkeep.block_on(async { sleep(Duration::from_millis(1)).await });
        }
        black_box(decide(mix(probe)));
    }
    // One pick reads no report. Where it decides the cell's request, or
    // nothing but the binding's labels stands between the two, a spec may
    // state loads for a whole decision that no request of the cell asks.
    // No request then converts the list's reports, and none is waited for.
    // So it is where an admission of limits alone stands between the two:
    // the request is charged and picked, with none made.
    let spec = host.engine.spec();
    let charged = run.admission.is_none() && run.limit.is_some();
    let one_pick = match spec.place_for(MODEL, Phase::Single) {
        Place::Alone(_) => true,
        Place::NotAlone { in_the_way, .. } => {
            in_the_way == InTheWay::Labels || (charged && in_the_way == InTheWay::Admission)
        }
        _ => false,
    };
    assert!(
        read() || one_pick,
        "the engine's task keeps the reports at hand"
    );
    let _upkeep = turned(run, upkeep);
    // The list's first requests, untimed: what they build once.
    for turn in 0..(run.workers as u64 * 8).max(4_096) {
        assert!(decide(mix(turn)).is_some(), "a worker takes it");
    }
    // A cell of sessions that come back states each of its sessions once
    // more, untimed. The seeds above reach about two of its keys in three,
    // and a timed request of a key that none reached would be its
    // session's first: pinned, where the cell counts a pin that is found.
    let returning = keeps_sessions() && !run.new_keys;
    if returning {
        for seed in session_seeds() {
            assert!(decide(seed).is_some(), "a worker takes it");
        }
    }
    let pinned = || host.engine.spec().engine().sessions().len();
    let pinned_before = pinned();

    // A run by the clock: its callers and its line are the `threads`
    // file's.
    if run.seconds != 0 {
        threads::measured(run, host, &decide);
        return;
    }

    // Each caller makes its first decisions untimed; all start together.
    let start = Barrier::new(run.callers + 1);
    let (busy_nanos, placed, allocations) =
        (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let (publications, left, end) = (AtomicU64::new(0), Mutex::new(run.callers), Condvar::new());
    let converted_before = converted();
    let cold = vec![1_u8; run.cold_kb * 1024];
    let wall = thread::scope(|scope| {
        let one_caller = |caller: u64| {
            let seed = |turn: u64| mix(caller << 40 | turn);
            // A cell whose callers make turns of their own times them
            // itself; any other caller asks the run's `decide`.
            let (took, nanos, allocated) = match run.cell.caller {
                Some(turns) => turns(host, &start, run.decisions, caller),
                None => {
                    let turn = |turn: u64| decide(black_box(seed(turn)));
                    // Chosen ahead of the start: no timed turn pays for it.
                    if cold.is_empty() {
                        stretch(&start, run.decisions, || {}, turn)
                    } else {
                        // The walk holds the buffer as a slice of its own:
                        // no turn reads the vector's place on the main
                        // thread's stack.
                        let cold = cold.as_slice();
                        let walk = move || {
                            // The buffer is hidden at every turn: a walk
                            // of a buffer the build knows unchanged is
                            // done once, ahead of the loop.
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
        // The monitor's side, under the lock: none after the last caller's end.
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
    // No request of a session that comes back was its session's first: the
    // table holds no key more than the untimed requests left it.
    assert!(
        !returning || pinned() <= pinned_before,
        "a counted request pinned a session of its own"
    );
    print!(
        "cell={} workers={} callers={} overloaded={} publish_ms={} publications={} conversions={} allocations_per_decision={:.4} decisions={} wall_s={:.3} decisions_per_s={:.0} ns_per_decision={:.1}",
        run.cell.name,
        run.workers,
        run.callers,
        run.overloaded,
        run.publish_ms,
        publications.into_inner(),
        converted() - converted_before,
        allocations.into_inner() as f64 / total as f64,
        total,
        wall.as_secs_f64(),
        total as f64 / wall.as_secs_f64(),
        busy_nanos.into_inner() as f64 / total as f64,
    );
    // A run that walked says so on its row: its times hold the walk.
    if run.cold_kb > 0 {
        print!(" cold_kb={}", run.cold_kb);
    }
    // A run whose requests state keys of their own says so too: each
    // timed request is its session's first.
    if run.new_keys {
        print!(" new_keys=1");
    }
    if run.key_body {
        print!(" key_body=1");
    }
    // A run beside other models says so too: its times are of the
    // document that holds them.
    if run.other_models > 0 {
        print!(" other_models={}", run.other_models);
        // The profile is theirs: with no other model none is bound to it.
        if let Some(name) = &run.other_profile {
            print!(" other_profile={name}");
        }
    }
    // And a run whose binding holds its workers to a label: its decisions
    // are whole, among the workers that carry it. Where another model's
    // binding lists the label, they are of a document that holds one.
    if run.labels > 0 {
        print!(" labels={}", run.labels);
        if let Some(at) = run.labels_at {
            print!(" labels_at={at}");
        }
    }
    // A run that turned between two lists says so: each of its turns is
    // two decisions.
    if run.lists > 1 {
        print!(" lists={}", run.lists);
    }
    // A run over a list some of whose workers are out of service says how
    // many: its decisions are of a list that does not rest.
    if run.unready > 0 {
        print!(" unready={}", run.unready);
    }
    // A run under `--put-out` says which.
    print!("{}", waited::word(run));
    // The words a file of its own adds, then the cell's, and the line's end.
    print!(
        "{}{}{}",
        priority::word(),
        admitted::word(run),
        place::word()
    );
    println!("{}", (run.cell.words)());
}

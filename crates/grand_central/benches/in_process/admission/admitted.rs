//! `--admission held|unheld|enforced|enforced-unheld|shared|shared-unheld`:
//! the cell's binding names an admission that is on, under `count-only` but
//! for the two words of `enforced`. It keeps one load limit a side of the
//! binding's plan: the side's sends, against a limit no run reaches, so
//! its gate stands open. Under `held` the admission holds the band every
//! request of the bench states, band 0: each request is judged against the
//! load limits and counted, and placed at once. Under `unheld` it holds the
//! bands under zero. Its queue states `priority: -1`, so a request
//! pays its lists' words and one compare of its band. Under either, each
//! request takes its whole decision and its send is counted in the load
//! limits. Under `enforced` the admission holds band 0 under `enforce`, and
//! the run's host says that it holds requests: each request books its part
//! on the load limits ahead of its decision, and its send ends the booking.
//! Under `enforced-unheld` the admission holds the bands under zero under
//! `enforce`: a request pays what it pays under `unheld`, and the count
//! beside that word's is what the hold costs a band it does not hold. Under
//! `shared` the admission holds band 0 under `count-only` at a `share` of
//! 0.5: each request books its part as under `enforced`, and its send ends
//! the booking. Under `shared-unheld` that admission holds the bands under
//! zero: the count beside `unheld`'s is what the share costs a band it does
//! not hold. The count beside the same run without the switch is what a
//! count-only admission costs the requests of its binding. A cell whose host
//! adds no stage takes the switch. An encode request's cell takes the four
//! words and the two of `shared`, with a load limit for its prefills and
//! one for its decodes: under the two words of `enforced`, and under
//! `shared`, its request books its part as its pair does. Its admission
//! keeps a third load limit, for its encoders: that load limit reads the
//! requests that wait at each encoder, as the reports state them, against a
//! limit no run reaches.
//!
//! `--admission elsewhere`: the admission is `unheld`'s, and a copy of the
//! cell's binding under another model's name states it, ahead of the
//! cell's own binding, which names none. No request of the run is that
//! model's. The count beside the same run without the switch is what a
//! document that turns an admission on costs a request whose binding names
//! none. A single request's cell takes the word, and an encode request's.
//! An encode request's admission writes no third load limit: the document then
//! writes no load limit of the encoders, and the cell counts what such a
//! document pays.
//!
//! `--admission elsewhere-encoders`: `elsewhere`'s run, and the other
//! model's admission keeps the third load limit too. The cell counts a request
//! that reads no load limit of the encoders under a document that writes one.
//! A single request's cell has no encoders: under this word its run is
//! `elsewhere`'s own.
//!
//! `--admission elsewhere-pair`: `elsewhere`'s run in an encode request's
//! cell, where the other model's binding is a pair's: the copy states the
//! plan `pd-pair`, and no encode profile. No binding of the plan `epd` then
//! names the admission. Beside `--line uncached` the cell counts an encode
//! request of a document that sizes its pairs alone: it pays one test for
//! the metric.
//!
//! `--admission beside`: `elsewhere`'s run in an encode request's cell,
//! where the copy keeps the cell's own model and matches a tenant that no
//! request of the run states. The model then has two bindings, and the
//! admission holds the requests of one alone: the run's requests take the
//! other. Beside `--line uncached` the cell counts an encode request whose
//! own binding names no admission, beside a binding of its own model whose
//! admission reads the metric. A cell whose sides read who holds a prompt
//! takes no such word: a document that tells two bindings of a model apart
//! by a fact of the request takes no such side, so none of its requests
//! has an estimate, and each pays one test for the metric.
//!
//! `--admission elsewhere-asked`: `elsewhere`'s document, with the other
//! model's own list of the run's workers asked once ahead of the run, by
//! one request of that model ([`pooled`]). The workers then stand in the
//! admission's pool, as the workers that two models share do, and a load
//! limit reads each send to them: every request of the run owes its send.
//! Under `elsewhere` no pool takes a worker of the run's list: where the
//! document's counts of sends serve its load limits alone, no load limit
//! reads a send over that list, and a request of the run owes none. The
//! count beside `elsewhere`'s is what a list whose workers a pool shares
//! pays for its send. A single request's cell takes the word.
//!
//! `--admission enforced-issue` and `enforced-turn` time a ticket. The
//! admission holds band 0 under `enforce` by one load limit that judges
//! each worker by itself, and that a single request fills on its worker:
//! its ceiling is a request and a half over the list's workers, so the load
//! limit is never at its ceiling and each request reads its room. A request
//! takes a ticket only where every worker is full, and the profile picks
//! with no look at room. So ahead of the run every worker of the list but
//! one holds one request that is never sent, which is over its share of the
//! load limit: its verdict is overloaded, the profile's `not-overloaded`
//! filter passes over it, and every pick takes the worker left, the one
//! that a turn fills and frees ([`stand`]).
//! The run of `--put-out 4` and every run below that times one caller's
//! ticket stand the same way. One caller asks the one call. Under `enforced-issue` a request that the run places once
//! and never sends keeps the load limit full, and each turn is one request
//! that takes a ticket and gives it up ([`issue`]). Under `enforced-turn`
//! each turn fills the load limit, has two requests take tickets behind it,
//! frees the load limit and gives the second ticket up, which wakes the
//! order: the first ticket's turn comes, and its request is placed again
//! with it ([`turn`]). Such a turn is a pass, two issues, a give-up and a
//! turn taken up.
//!
//! `--admission enforced-stopped` times a ticket too, under the same
//! admission. Each turn fills the load limit and has two requests take
//! tickets behind it. It gives the second ticket up while the load limit
//! is full, which wakes the order: the first ticket does not fit, and the
//! order stops at it ([`stopped`]). Then it gives the first ticket up and
//! frees the load limit. Such a turn is a pass, two issues, two give-ups
//! and an order that stops.
//!
//! `--admission enforced-reach` times an order that is woken over a full
//! reach, under the same admission. The run's first 32 tickets are never
//! given up: they wait to the run's end, as many as one pass of an order
//! reads. Each turn behind them is a request that takes a ticket and gives
//! it up, as under `enforced-issue`, and the give-up wakes the order while
//! the load limit is full ([`reach`]). No ticket fits, so an order that
//! reads on reads the 32 that stand. The run names its order (`--order`):
//! the order's entry holds the tickets that stand, under the longest wait
//! a queue states, and ages a millisecond under that wait, so none of them
//! is shed or starved. The count beside `enforced-issue` under the same
//! order is what a full reach costs a filing and a wake.
//!
//! `--admission enforced-full` times a request that a full queue refuses,
//! under the same admission. Its queue of band 0 holds eight tickets,
//! under the longest wait a queue states, and so does the scheduler's
//! cap. The run's first eight tickets are never given up: they fill the
//! queue to the run's end. Each turn behind them is a request that finds
//! the load limit full and the queue full, and is shed under the
//! admission's name ([`full`]).
//!
//! `--admission enforced-mix` has many callers take the tickets of one load
//! limit, by the clock (`--seconds`, the bench's `threads` file). The
//! admission holds band 0 under `enforce` by one load limit that holds a
//! request a caller, and each caller keeps one request between its turns.
//! Every second turn of a caller ends that request first: its next is
//! placed where no ticket waits. Every other turn asks the next while the
//! last stands, finds the load limit full and takes a ticket. The caller
//! then ends its last request. An end turns no ticket, so the caller wakes
//! the order by the engine's own event: a second request takes a ticket
//! behind its own, and the caller gives that one up. It then waits for its
//! own ticket's turn and is placed again with it. So the run mixes requests
//! that pass with tickets, give-ups and turns, all in one band.
//!
//! `--admission enforced-queue` has every request of such callers take a
//! ticket. Its load limit holds fewer requests than the callers, or a lone
//! caller's one (`--room`, one where the run states none), and every turn
//! of a caller asks the next request while the last stands. Where a caller
//! asks, the load limit is full or a ticket waits ahead of its request, so
//! the request takes a ticket. The caller then ends its last request, wakes
//! the order and waits for its turn, as under `enforced-mix`. So the turns
//! pass from caller to caller: under `--room 1` one behind another, each
//! behind the wake of the one caller whose turn came.
//!
//! `--bands 1`: the admission of a run that times a ticket lists one queue
//! of its own, for band 0 alone, with a cap of 4 tickets and a longest
//! wait of half a second: each ticket of the run reads its entry's two
//! words and is counted under its entry. No run reaches the cap. The count
//! beside the same run without the switch is what a band's own words cost
//! a ticket.
//!
//! `--bands 2`: that entry ages too, at 400 milliseconds, under its wait.
//! No ticket of the run waits so long, so none is starved: where an order
//! that holds a ticket is woken, and ahead of an arrival's own booking,
//! the entry's first ticket is asked its age and the order goes on. The
//! count beside `--bands 1` is what an entry that ages costs such a turn.
//!
//! `--bands 3`: that entry says `first-fit` too (`order`). A ticket's
//! filing then takes a look at its part, and an order that stops at its
//! first ticket reads on through that ticket's band. The count beside
//! `--bands 2` is what the word costs: a look a filing, and under
//! `enforced-stopped` a pass over the one ticket that waits.
//!
//! `--order W`: the admission lists one queue for band 0 that says the
//! order `W` by its word (`order`) and ages at 400 milliseconds, as
//! every order but `fifo` asks. Under a run that times one caller's ticket
//! the entry keeps the cap and the wait of `--bands`, so `--order
//! first-fit` is the document of `--bands 3`. The entry of `enforced-reach`
//! holds the tickets that stand instead, and ages a millisecond under its
//! wait. Under `enforced-queue` the entry takes the other bands' cap and
//! wait, which hold a ticket of every caller: the turns a second beside the
//! same run under another order are what an order costs a queue with every
//! caller in it. An order that the validator refuses stops the run in the
//! validator's words.
//!
//! `--queues N`: the scheduler lists `N` queues, 8 at the most, the extra
//! ones over the requests' own. Under `enforced-queue` and `enforced-mix`
//! each turn's request states one of the `N` priorities, by its seed.
//!
//! `--sizes K`: the plain prompt is cut into `K` equal parts, and each
//! request of a run of `enforced-queue` states its first part, its first
//! two, and so on to all `K`: one of those prompts, by its turn's seed.
//! The load limit then counts tokens (`sent.tokens`) and holds `--room` of
//! the largest prompt, so a ticket fits by its size: a small one where a
//! large one does not. `--tenants K`: each request of such a run states
//! one of `K` tenants by its turn's seed. Without the two, every ticket of
//! a queue is one prompt of no tenant, and an order that reads a ticket's
//! size, its fit or its tenant finds them all equal: the line then says
//! what the order costs to keep, and nothing of what it chooses.
//!
//! `--reserve 1`: the admission holds band 1 too, and lists a queue of
//! its own for it that reserves a quarter of every load limit. Each request
//! of the run, of band 0, reads its band's level and is judged under three
//! quarters of each load limit's ceiling, which no run reaches. A run that
//! times a ticket keeps the load limit that one request fills: its band's
//! part of that ceiling is a request and an eighth. The count beside the
//! same run without the switch is what an entry's reserve costs a request
//! of a band under it. An admission that holds the requests' band takes
//! the switch.
//!
//! `--reserve 2`: the admission lists that queue for band -1, under the
//! requests' own. Each request of the run reads its band's level, with no
//! reserve over it, and is judged under each load limit's whole ceiling.
//! The count beside the same run without the switch is what the entry
//! costs a request of a band above every reserve.
//!
//! `--line tokens|uncached`: each load limit of the run's admission reads
//! another metric of its side's sends than their number. Under `tokens` it
//! reads the sends' prompt tokens, each send whole. Under `uncached` it
//! reads the tokens left to prefill (`sent.uncached_tokens`): a send counts
//! at its prompt less what its worker holds, and a held request is sized by
//! its estimate of that, where its decision is handed its named rows. The
//! count beside the same run under `tokens` is what that metric costs a
//! request of its load limits. Every cell takes `uncached`: a pair is sized
//! by its prefills' column, and so is an encode request, and their decodes
//! read whole tokens. A pair or an encode request whose prefill profile
//! reads no holder is sized whole, ahead of its decision. A run that times a
//! ticket keeps its load limit of requests.
//!
//! `--window 1`: each load limit of the run's admission takes
//! `limit: load.max_running`, and each worker's label states a window no
//! run reaches ([`WINDOW`]). The count beside the same run without it is
//! what the limit's form costs. A single request's cell that times no ticket
//! takes it, with the load limit of requests and no `--labels`.
//!
//! `--limit admission|tenant|no-tenant`: the cell's admission states one
//! limit, of requests and of tokens. Each request takes its whole decision
//! and is charged at it: in the admission's one counter, in its tenant's
//! among the 1,024 the requests of the placing call take turns among, or in
//! none where the limit counts by tenant and the requests state none. No
//! request states a size of its body, so each is charged one request and no
//! token. The limit states tokens, so each request takes a lease, and a
//! limit that charged it trues it up at its end by the 1,024 tokens that
//! end states: the word of the charge is kept from the decision to the end.
//! Each amount is 4,000,000,000 a minute. No run reaches the requests', and
//! a run reaches the tokens' behind 3,906,250 requests in one minute, far
//! past a counted run. With no `--admission` the admission states the rate
//! limit and no load limit, and holds no request. The count beside the same
//! run without the switch is what a count-only limit costs the requests of
//! its binding. The admission stands at the cell's own binding, behind the
//! other models' where the run states some: under `--other-models 1
//! --labels N --labels-at 0` the other model's binding lists a label, so
//! the document mixes the cell's charged place with a place of another
//! kind.
//!
//! `--limit-tokens 0`: each limit states its requests alone. No request
//! takes a lease for a limit and none is trued up. With no `--admission`
//! the placing call then charges a request of a cell that one pick
//! decides and picks its place, and one of a cell that a draw of two rows
//! decides and draws it: every other request takes its whole decision and
//! is charged ahead of it. So the count beside the same run without the
//! switch is what a limit of tokens adds: the whole decision where a pick
//! or a draw decided, the lease, the word of the charge, and the end that
//! takes it.
//!
//! `--limit-kinds 1`: each limit states a budget for the output's tokens,
//! the uncached input's, the cached input's and the whole input's too. Its
//! counters keep six numbers, and each end corrects the four kinds. The count beside the
//! same run without the switch is what a limit by kind costs a request.
//! A request that states no size of its body takes no estimate of a
//! cached part under such a limit. The turns of the `cache_aware_body`
//! cell state theirs: each is charged inside its decision, by the part of
//! its prompt that its deepest holder holds.
//!
//! `--limit-elsewhere 1`: a copy of the cell's binding under another
//! model's name states the limit's admission, ahead of the cell's own
//! binding, which names none. No request of the run is that model's, so no
//! limit charges one. The count beside the same run with no `--limit` is
//! what a document that states a limit costs a request whose binding names
//! no admission. With `--admission` the cell's own binding names the
//! admission of the load limits, which states no rate limit, and the rate
//! limit stands in an admission of its own at the copy. The count beside
//! the same run under `--limit-tokens 0` is what a limit of tokens costs a
//! request under an admission that states none.
//!
//! `--limit both`: the admission states two such limits, one by admission
//! and one by tenant, and each request states a tenant.
//!
//! `--limit-mode enforce|refused`: each limit is written in `enforce`.
//! Under `enforce` the amounts are the same, so every request passes
//! while the budget of tokens lasts: it
//! is looked at in each limit, under their locks held together, and
//! charged. The count beside the same run without the switch is what the
//! mode costs a request that passes. Under `refused` a limit holds one
//! request a minute: every request behind a budget's first is shed under
//! the limits' name. The count beside the run under `enforce` sets a
//! refused request against a passed one.
//!
//! `--hosts N`: the run's host says that it states the count of hosts,
//! states `N` to each engine ahead of the run, and runs one upkeep behind
//! the word ([`counted`]). Each admission of the run leaves `share` out,
//! which reads `auto`: the run's requests read a part of 1 over `N`. A
//! run without the switch states no count: its host is one host alone, and
//! each admission that leaves `share` out is built at the whole. Beside
//! `--admission held` the
//! hold stays in `count-only`, and its requests book their part as under
//! `shared`: at `--hosts 1` the count beside the same run without the
//! switch is what a host that states its count pays beside one that stands
//! alone. Beside `--limit` each limit reads its budget in force,
//! and the count beside the same run without the switch is that read. A
//! run that names an admission or a limit takes the switch, and no run of
//! the two words of `shared`: their admission writes a number.
//!
//! `--refusal-block lent|written`: each request of the run lends the cell
//! that the engine writes a refusal's block in
//! (`PlaceRequest::refusal_block_kept`), and its turn reads the block, as
//! a host that answers by one does. Under `lent` the run's document
//! writes no block: a refusal hands the place's own answer, made where
//! the document was applied. Under `written` each place of the run's
//! admission that refuses writes a block of a status and two headers: the
//! rate limits, and the scheduler. Under `--limit-mode refused`, the limit
//! must apply to the request's binding and budget. A `no-tenant` limit
//! passes every request. The switch also applies to `enforced-issue`,
//! whose held request reads the scheduler's block with its ticket, and a
//! run of `enforced-full`. The count beside the same run without the
//! switch is what the hand-over costs a refusal, and the line's
//! allocations a decision say that it allocates nothing.

use std::{
    borrow::Cow,
    cell::Cell,
    hint::black_box,
    num::NonZeroU32,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use smg_grand_central::{
    document::{AppliedSpec, PlanName, PolicySpec, ProfileNames, TenantSpec},
    engine::{
        DecisionEngine, InProcess, PlaceRequest, PromptEntry, PublishedList, RefusalBlock, Ticket,
        TokenKey, Unplaced, WorkerLists,
    },
    stages::StageRegistry,
    tracking::{Placement, ReleaseReason},
};
use smg_worker::identity::basic::Worker;

use super::{place, Host, Run, Shadowed, MODEL};

/// What a run under `--admission` times of a ticket: nothing, its issue
/// (`enforced-issue`), its turn (`enforced-turn`), an order that stops
/// at it (`enforced-stopped`), an order that is woken over a full reach
/// (`enforced-reach`), a full queue's refusal (`enforced-full`), or the
/// tickets that many callers take of one load limit: some of their
/// requests (`enforced-mix`) or every one (`enforced-queue`), by the
/// bench's `threads` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ticketed {
    No,
    Issue,
    Turn,
    Stopped,
    Reach,
    Full,
    Mix,
    Queue,
}

/// What a run's requests do with a refusal's block (`--refusal-block`):
/// nothing, lend the cell that the engine writes it in, or lend it under
/// a document whose places that refuse each write a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Block {
    No,
    Lent,
    Written,
}

impl Block {
    /// What the word `value` of `--refusal-block` asks.
    pub(super) fn named(value: &str) -> Self {
        match value {
            "lent" => Self::Lent,
            "written" => Self::Written,
            other => panic!("no refusal block {other}"),
        }
    }

    /// The block that a place of a run under `written` writes, as a
    /// document's JSON with its comma: a status and two headers. Nothing
    /// under any other word.
    const fn words(self) -> &'static str {
        match self {
            Self::Written => {
                r#""refusal":{"status":529,"headers":{"x-busy":"1","x-site":"east"}},"#
            }
            Self::No | Self::Lent => "",
        }
    }
}

impl Ticketed {
    /// Whether many callers take the tickets, by the clock.
    pub(super) fn by_many(self) -> bool {
        matches!(self, Self::Mix | Self::Queue)
    }
}

/// What the word `value` of `--admission` times of a ticket.
pub(super) fn ticketed(value: &str) -> Ticketed {
    match value {
        "enforced-issue" => Ticketed::Issue,
        "enforced-turn" => Ticketed::Turn,
        "enforced-stopped" => Ticketed::Stopped,
        "enforced-reach" => Ticketed::Reach,
        "enforced-full" => Ticketed::Full,
        "enforced-mix" => Ticketed::Mix,
        "enforced-queue" => Ticketed::Queue,
        _ => Ticketed::No,
    }
}

/// The requests that the load limit of a run of `enforced-queue` holds:
/// what the run states (`--room`), or one.
pub(super) fn room(run: &Run) -> usize {
    run.room.max(1)
}

/// The tickets that stand to the end of a run of `enforced-reach`: as many
/// as one pass of an order reads.
const STANDING: usize = 32;

/// The tickets that the queue of a run of `enforced-full` holds, and the
/// scheduler's cap there: they stand to the run's end.
const FULL: usize = 8;

/// The longest wait a queue states, in milliseconds: an hour less one.
const LONGEST_MS: u32 = 3_599_999;

/// The tickets that stand to the run's end: [`STANDING`] under
/// `enforced-reach`, and none under any other word. Those of
/// `enforced-full` are the queue's whole size, not tickets beside it.
fn standing(run: &Run) -> usize {
    if run.ticketed == Ticketed::Reach {
        STANDING
    } else {
        0
    }
}

/// When timing one ticket, a second caller would find the one-request
/// limit full. The order needs the requests' band to have a single entry.
/// In `enforced-reach` that entry holds the tickets that stay queued.
///
/// The clock runs differ. `enforced-mix` holds one request per caller.
/// `enforced-queue` holds fewer, or one for a lone caller. With room
/// for every caller the queue could empty. Neither handles refusals
/// and only the queue states tenants. With varied sizes the room counts
/// the largest prompt, while a caller holds the mean one. Reserving part
/// of one place for another band could exclude the largest prompt.
pub(super) fn fits(run: &Run) {
    let single = run.cell.single_request() && run.entry == "place";
    let fits = match run.ticketed {
        Ticketed::No => true,
        Ticketed::Mix | Ticketed::Queue => single && run.seconds != 0,
        Ticketed::Issue | Ticketed::Turn | Ticketed::Stopped | Ticketed::Reach | Ticketed::Full => {
            single && run.callers == 1
        }
    };
    assert!(
        fits,
        "--admission enforced-issue, -turn, -stopped, -reach and -full: a single request's cell, one caller, --entry place; enforced-mix and enforced-queue: such a cell and entry, under --seconds"
    );
    assert!(
        run.ticketed != Ticketed::Full || (run.order.is_none() && !run.bands && run.reserve == 0),
        "--admission enforced-full: its one queue of the requests' band is the bench's own: no --order, --bands or --reserve"
    );
    assert!(
        !run.ticketed.by_many() || run.limit.is_none(),
        "--limit: no run of enforced-mix or enforced-queue takes one: a refused request is none of its kinds"
    );
    assert!(
        run.room == 0 || run.ticketed == Ticketed::Queue,
        "--room: a run of enforced-queue"
    );
    assert!(
        run.ticketed != Ticketed::Queue || room(run) < run.callers.max(2),
        "--room: fewer requests than the run has callers, so that every request takes a ticket"
    );
    assert!(
        !run.elsewhere || !run.cell.name.starts_with("pair_"),
        "--admission elsewhere: a single request's cell or an encode request's"
    );
    assert!(
        !run.elsewhere_pair || run.cell.name.starts_with("encode_"),
        "--admission elsewhere-pair: an encode request's cell"
    );
    assert!(
        !run.beside || run.cell.name.starts_with("encode_"),
        "--admission beside: an encode request's cell"
    );
    assert!(
        run.line == Term::Requests || run.ticketed == Ticketed::No,
        "--line: a run that times a ticket names no metric: its load limit counts requests, \
         or tokens under --sizes"
    );
    let windowed =
        run.cell.single_request() && run.admission.is_some() && run.ticketed == Ticketed::No;
    assert!(
        !run.window || (windowed && run.line == Term::Requests && run.labels == 0),
        "--window: a single request's cell under an admission that times no ticket, with \
         the load limit of requests and no --labels: each worker states a window"
    );
    assert!(
        !run.bands || !(run.ticketed == Ticketed::No || run.ticketed.by_many()),
        "--bands: a run that times one caller's ticket"
    );
    assert!(
        run.order.is_none() || !matches!(run.ticketed, Ticketed::No | Ticketed::Mix),
        "--order: a run that times one caller's ticket, or a run of enforced-queue"
    );
    assert!(
        run.order.is_none() || !run.bands,
        "--order: its entry is the one entry of the requests' band, beside no --bands"
    );
    assert!(
        run.ticketed != Ticketed::Reach || run.order.is_some(),
        "--admission enforced-reach: a run that names its order (--order), whose entry holds the tickets that stand"
    );
    assert!(
        run.queues == 0 || run.admission == Some(true),
        "--queues: a run whose admission holds its requests' band"
    );
    assert!(
        run.sizes == 0 || run.ticketed == Ticketed::Queue,
        "--sizes: a run of enforced-queue"
    );
    assert!(
        run.sizes as usize <= place::PROMPT.len(),
        "--sizes: no more sizes than the plain prompt has tokens"
    );
    // The room counts the largest prompt, and a caller holds the mean one:
    // half the smallest and the largest together.
    let sizes = run.sizes as usize;
    assert!(
        sizes == 0 || 2 * sizes * room(run) < run.callers.max(2) * (sizes + 1),
        "--sizes: room for fewer of the largest prompt than the callers hold of the mean one: with more, most requests would pass"
    );
    assert!(
        sizes == 0 || run.reserve == 0,
        "--sizes: beside no --reserve: a band's share of room for one would not hold the largest prompt"
    );
    assert!(
        run.reserve == 0 || run.admission == Some(true),
        "--reserve: an admission that holds the requests' band"
    );
}

/// Each timed request must take the loop and binding its switches need.
/// Moving one feature to another binding exempts only that feature.
pub(super) fn met(run: &Run) {
    let put_out = super::waited::stated(run).is_some();
    let limits_turn = states_tenants(run) || refuses(run);
    let makes_turn = run.ticketed != Ticketed::No || put_out || limits_turn;
    assert!(
        !makes_turn || run.cell.uses_standard_loop(),
        "--admission enforced-*, --put-out 2 and 3, --limit tenant, --limit both and \
         --limit-mode refused: a single request's cell whose callers ask the run's turn"
    );
    // Only the plain place turn states a tenant for a limit and counts refusals.
    let own_turn = run.entry == "place" && run.ticketed == Ticketed::No && !put_out;
    assert!(
        own_turn || !limits_turn,
        "--limit tenant, --limit both and --limit-mode refused: --entry place, with no ticket \
         and no --put-out 2 or 3"
    );
    let canary = run.canary != 0;
    assert!(
        !canary || (!run.cell.name.starts_with("encode_") && run.shadow != Shadowed::Other),
        "--canary requires a single request or pair without --shadow other"
    );
    let needs_first = charges_own_binding(run)
        || (run.labels != 0 && run.labels_at.is_none())
        || run.shadow == Shadowed::Twin
        || canary;
    assert!(
        !needs_first || run.cell.first_binding_takes_every_turn(),
        "--admission, --limit, --labels, --shadow twin and --canary on the cell's first binding \
         require it to take every timed turn"
    );
    let reads_block =
        refuses_before_pick(run) || matches!(run.ticketed, Ticketed::Issue | Ticketed::Full);
    assert!(
        run.block == Block::No || reads_block,
        "--refusal-block requires --limit-mode refused on the request's binding (excluding \
         --limit no-tenant), --admission enforced-issue or --admission enforced-full"
    );
}

/// The window each worker's label states under `--window 1`: the widest a
/// label states.
pub(super) const WINDOW: (&str, &str) = ("max_running_requests", "65535");

/// The metric that each load limit of a run's admission reads of its side's
/// sends.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Term {
    /// `sent.requests`: one a send.
    Requests,
    /// `sent.tokens`: a send's whole prompt.
    Tokens,
    /// `sent.uncached_tokens`: a send's prompt left to prefill.
    Uncached,
}

impl Term {
    /// The metric `value` names.
    pub(super) fn named(value: &str) -> Self {
        match value {
            "requests" => Self::Requests,
            "tokens" => Self::Tokens,
            "uncached" => Self::Uncached,
            other => panic!("no load limit metric {other}"),
        }
    }

    /// The metric's name as a load limit writes it.
    const fn word(self) -> &'static str {
        match self {
            Self::Requests => "sent.requests",
            Self::Tokens => "sent.tokens",
            Self::Uncached => "sent.uncached_tokens",
        }
    }
}

/// The metric of the run's load limits: what the run states (`--line`), and
/// under `--sizes` the tokens, by which a ticket fits or does not.
const fn line(run: &Run) -> Term {
    if run.sizes == 0 {
        run.line
    } else {
        Term::Tokens
    }
}

/// The limit a run's admission states: whose budget it is, and whether
/// the run's requests state a tenant.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Limit {
    /// One budget for every request of the binding.
    Admission,
    /// One budget a tenant, over requests that each state one.
    Tenant,
    /// One budget a tenant, over requests that state none.
    NoTenant,
    /// Two limits: one budget for every request of the binding, and one a
    /// tenant, over requests that each state one.
    Both,
}

/// The mode a run's admission writes each limit in.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    /// `count-only`: a limit counts, and refuses no request.
    Counted,
    /// `enforce`, in amounts no counted run reaches: every request passes.
    Enforced,
    /// `enforce`, with one request a minute: every request behind a
    /// budget's first is refused.
    Refused,
}

impl Mode {
    /// The mode `value` names.
    pub(super) fn named(value: &str) -> Self {
        match value {
            "count-only" => Self::Counted,
            "enforce" => Self::Enforced,
            "refused" => Self::Refused,
            other => panic!("no limit mode {other}"),
        }
    }

    /// The mode, as a document writes it.
    const fn word(self) -> &'static str {
        match self {
            Self::Counted => "count-only",
            Self::Enforced | Self::Refused => "enforce",
        }
    }
}

impl Limit {
    /// The limit `value` names.
    pub(super) fn named(value: &str) -> Self {
        match value {
            "admission" => Self::Admission,
            "tenant" => Self::Tenant,
            "no-tenant" => Self::NoTenant,
            "both" => Self::Both,
            other => panic!("no limit {other}"),
        }
    }

    /// The key of each limit the run's admission states, as a document
    /// writes it.
    const fn keys(self) -> &'static [&'static str] {
        match self {
            Self::Admission => &["admission"],
            Self::Tenant | Self::NoTenant => &["tenant"],
            Self::Both => &["admission", "tenant"],
        }
    }
}

/// The four kinds' budgets as a limit writes them under `--limit-kinds
/// 1`: of the amount of the limit's tokens, which no counted run reaches.
const KINDS: &str = concat!(
    r#""output_tokens_per_minute":4000000000,"#,
    r#""uncached_tokens_per_minute":4000000000,"#,
    r#""cached_tokens_per_minute":4000000000,"#,
    r#""input_tokens_per_minute":4000000000,"#,
);

/// Whether the run's requests each state a tenant: under `--limit tenant`
/// and `--limit both`.
pub(super) fn states_tenants(run: &Run) -> bool {
    matches!(run.limit, Some(Limit::Tenant | Limit::Both))
}

/// A load limit can stay on the request's binding while a rate limit moves.
fn charges_own_binding(run: &Run) -> bool {
    (run.admission.is_some() && !run.elsewhere) || own_rate_limit(run).is_some()
}

pub(super) fn own_rate_limit(run: &Run) -> Option<Limit> {
    run.limit.filter(|_| !run.elsewhere && !run.limit_elsewhere)
}

/// Refusal mode sets the budget even when another binding holds the limit.
pub(super) fn refuses(run: &Run) -> bool {
    run.limit.is_some() && run.limit_mode == Mode::Refused
}

/// A budget can run out before the list converts. Tenant limits pass requests with no tenant.
pub(super) fn refuses_before_pick(run: &Run) -> bool {
    refuses(run) && own_rate_limit(run).is_some_and(|limit| limit != Limit::NoTenant)
}

/// The scheduler's queues of a run, from the lowest, each by its priority and
/// as written, and the cap over them where one is written: the one place a
/// queue's priority is chosen ([`priorities`]).
fn scheduler_queues(run: &Run, held: bool) -> (Vec<(i32, String)>, String) {
    // The most tickets that wait at once: eight, or where many callers
    // take them two a caller where that is more, so no ticket of the
    // run is shed. The tickets that stand under `enforced-reach` wait
    // beside those eight. Under `enforced-full` the eight are the
    // tickets that stand, and the next one is shed.
    let waiting = if run.ticketed.by_many() {
        (2 * run.callers).max(8)
    } else if run.ticketed == Ticketed::Full {
        FULL
    } else {
        8 + standing(run)
    };
    // The highest band that the scheduler holds: the band of the run's
    // requests, zero. Under `--reserve 1` it holds the band over the
    // requests' too: a queue reserves room there. A run whose requests
    // are not held holds the bands under theirs.
    let most = if held {
        i32::from(run.reserve == 1)
    } else {
        -1
    };
    // A queue of its own for the band of the run's requests, inside
    // the cap and under the wait that the other bands' queues state
    // below. Where it ages, its threshold stands under its own wait. A
    // queue that says `first-fit` ages too, as the validator asks. And
    // one for the band over it, which reserves a quarter of every load
    // limit: the requests' band reads the rest. Or that one for the
    // band under it: the requests' band reads the whole.
    let mut own: Vec<(i32, String)> = Vec::new();
    // The queue of a run that names its order. It ages, as every order
    // but `fifo` asks. One caller's keeps the cap and the wait of
    // `--bands`. The queue of `enforced-queue` takes the cap and the
    // wait of the other bands, which hold a ticket of every caller. The
    // queue of `enforced-reach` holds the tickets that stand, under the
    // longest wait a queue states, and ages a millisecond under it: no
    // ticket that stands is shed or starved while the run lasts.
    if let Some(order) = &run.order {
        let stands = run.ticketed == Ticketed::Reach;
        let sized = if stands {
            format!(r#""size":{waiting},"timeout_ms":{LONGEST_MS}"#)
        } else if run.ticketed.by_many() {
            format!(r#""size":{waiting},"timeout_ms":1000"#)
        } else {
            r#""size":4,"timeout_ms":500"#.to_owned()
        };
        let age = if stands { LONGEST_MS - 1 } else { 400 };
        let words = format!(r#"{sized},"starvation_threshold_ms":{age},"order":"{order}""#);
        own.push((0, words));
    }
    if run.bands {
        let words = if run.first_fit {
            r#""size":4,"timeout_ms":500,"starvation_threshold_ms":400,"order":"first-fit""#
        } else if run.ages {
            r#""size":4,"timeout_ms":500,"starvation_threshold_ms":400"#
        } else {
            r#""size":4,"timeout_ms":500"#
        };
        own.push((0, words.to_owned()));
    }
    // The queue of `enforced-full`: the band of the run's requests, at
    // the size of the tickets that stand and under the longest wait a
    // queue states, so none of them ends while the run lasts.
    if run.ticketed == Ticketed::Full {
        own.push((0, format!(r#""size":{FULL},"timeout_ms":{LONGEST_MS}"#)));
    }
    let reserving = format!(r#""size":{waiting},"timeout_ms":1000,"reserved_share":0.25"#);
    match run.reserve {
        1 => own.push((1, reserving)),
        2 => own.push((-1, reserving)),
        _ => {}
    }
    // Under `--put-out` the queue of the requests' band says
    // `can_preempt`: the bench's `waited` file writes it. Each queue
    // under it then lets its requests be put out (`preemptible`): the
    // validator takes the right over such a queue alone.
    let right = super::waited::queue(run, waiting);
    let puts_out = right.is_some();
    own.extend(right.map(|words| (0, words)));
    // Under `--queues` every queue holds the run's tickets and ages.
    let spread = format!(r#""size":{waiting},"timeout_ms":1000,"starvation_threshold_ms":400"#);
    if run.queues != 0 && run.ticketed.by_many() && own.is_empty() {
        own.push((0, spread.clone()));
    }
    own.sort_by_key(|(band, _)| *band);
    // The scheduler's queues, from the lowest band: each band that has
    // a queue of its own, and one queue a stretch of the held bands
    // between them, with the cap and the wait of every band that no
    // queue of its own names.
    let stretch = |last: i32| {
        let reach = if puts_out && last < 0 {
            r#","preemptible":"before_first_byte""#
        } else {
            ""
        };
        format!(r#"{{"priority":{last},"size":{waiting},"timeout_ms":1000{reach}}}"#)
    };
    let mut queues = Vec::new();
    let mut least = None;
    // Under `--queues` a queue goes under the lowest only where that one reserves or puts out.
    let needs = |words: &String| words.contains("reserved_share") || words.contains("can_preempt");
    let lower = run.queues == 0 || own.first().is_some_and(|(_, words)| needs(words));
    for (band, words) in &own {
        let under = least.is_some() || lower;
        if under && least.is_none_or(|least| least < *band) {
            queues.push((band - 1, stretch(band - 1)));
        }
        queues.push((*band, format!(r#"{{"priority":{band},{words}}}"#)));
        least = Some(band + 1);
    }
    if least.is_none_or(|least| least <= most) {
        queues.push((most, stretch(most)));
    }
    // `--queues N`: the extra queues, a cap of one ticket each.
    assert!(
        run.queues == 0 || queues.len() <= run.queues,
        "--queues: no fewer than the queues that the run's other words write"
    );
    let over = run.queues.saturating_sub(queues.len());
    let more = if run.ticketed.by_many() {
        spread
    } else if run.ages || run.first_fit || run.order.is_some() {
        r#""size":1,"timeout_ms":1000,"starvation_threshold_ms":400"#.to_owned()
    } else {
        r#""size":1,"timeout_ms":1000"#.to_owned()
    };
    for priority in (most + 1..).take(over) {
        queues.push((priority, format!(r#"{{"priority":{priority},{more}}}"#)));
    }
    // The cap over all queues is written where the scheduler lists
    // more than one queue: one queue alone is its own cap.
    let cap = if own.is_empty() && over == 0 {
        String::new()
    } else {
        format!(r#""size":{waiting},"#)
    };
    (queues, cap)
}

/// The priorities the requests of a run of `--queues` state among: its
/// queues' own. None without the switch, where every request states 0.
pub(super) fn priorities(run: &Run) -> &'static [i32] {
    if run.queues == 0 {
        return &[];
    }
    let (queues, _) = scheduler_queues(run, run.admission == Some(true));
    queues
        .into_iter()
        .map(|(priority, _)| priority)
        .collect::<Vec<_>>()
        .leak()
}

/// Writes the run's admission into `document` and names it at the cell's
/// own binding (`--other-models`): nothing where the run asks for none. Under
/// `elsewhere` a copy of that binding under another model's name states
/// it, ahead of the cell's own. Under `--limit-elsewhere 1` that copy
/// states an admission of the rate limits alone, and the cell's own binding
/// keeps the admission of the load limits where the run asks for one.
pub(super) fn named(run: &Run, document: &mut PolicySpec) {
    if run.admission.is_none() && run.limit.is_none() {
        assert_eq!(run.hosts, 0, "--hosts: beside --admission or --limit");
        return;
    }
    // The cell's own binding stands behind the other models' and the one a
    // shadow of another model put ahead of it.
    let own = run.other_models + usize::from(run.shadow == Shadowed::Other);
    let binding = &document.bindings[own];
    let mut written = Vec::new();
    // Whether a load limit reads the encoders' reports: under the plan `epd`.
    let mut gated = false;
    if let Some(held) = run.admission {
        // One load limit for a single request's role or one for each of a
        // pair's roles. A binding of the plan `epd` adds one for its
        // encoders, which reads what they report: no count takes an
        // encoder's send.
        let plan = binding.plan.unwrap_or_default();
        let pools: &[&str] = if plan == PlanName::Single {
            &["single"]
        } else {
            &["prefill", "decode"]
        };
        // A run that times a ticket keeps a load limit that one request fills:
        // its ceiling, over the list's workers, is a request and a half.
        // Under `enforced-mix` it holds one request a caller, and a half,
        // and under `enforced-queue` the run's room, and a half. Under
        // `--sizes` that room is in tokens: as many of the largest prompt,
        // and half a token.
        // Any other run's load limit no run reaches, in requests or in tokens.
        let capacity = match run.ticketed {
            _ if run.window => r#""load.max_running""#.to_owned(),
            Ticketed::No if run.line != Term::Requests => "1e12".to_owned(),
            Ticketed::No => "1e9".to_owned(),
            Ticketed::Issue
            | Ticketed::Turn
            | Ticketed::Stopped
            | Ticketed::Reach
            | Ticketed::Full => (1.5 / run.workers as f64).to_string(),
            Ticketed::Mix => ((run.callers as f64 + 0.5) / run.workers as f64).to_string(),
            Ticketed::Queue if run.sizes != 0 => {
                let step = place::PROMPT.len() / run.sizes as usize;
                let tokens = room(run) * step * run.sizes as usize;
                ((tokens as f64 + 0.5) / run.workers as f64).to_string()
            }
            Ticketed::Queue => ((room(run) as f64 + 0.5) / run.workers as f64).to_string(),
        };
        let term = line(run).word();
        let load_limit = |pool: &&str| {
            format!(r#""{pool}":[{{"limit":{capacity},"metrics":[{{"name":"{term}"}}]}}]"#)
        };
        let mut load_limits: Vec<_> = pools.iter().map(load_limit).collect();
        // Under `elsewhere` no request of the run is the admission's: its
        // document writes no load limit of the encoders, but for the word that
        // asks for one.
        let load_limited = !run.elsewhere || run.elsewhere_encoders;
        gated = plan == PlanName::Epd && load_limited;
        if gated {
            let encode = r#""encode":[{"limit":1e9,"metrics":[{"name":"load.queued"}]}]"#;
            load_limits.push(encode.to_owned());
        }
        if run.shared {
            written.push(r#""share":0.5"#.to_owned());
        }
        let (queues, cap) = scheduler_queues(run, held);
        let mode = if run.enforced {
            r#""mode":"enforce","#
        } else {
            ""
        };
        // The scheduler's block, under `--refusal-block written`.
        let block = run.block.words();
        written.push(format!(
            r#""load_limits":{{{}}},
               "scheduler":{{{mode}{block}"retry_after_s":{{"min":1,"max":2}},{cap}"queues":[{}]}}"#,
            load_limits.join(","),
            queues.into_iter().map(|(_, queue)| queue).collect::<Vec<_>>().join(",")
        ));
    }
    // The limits of a run that names them at another model's binding: they
    // stand in an admission of their own.
    let mut apart = None;
    if let Some(limit) = run.limit {
        // Amounts no counted run reaches, but for a run that a limit
        // refuses: one request a minute. The tokens are left out where the
        // run states its limits of requests alone.
        let requests: u64 = if refuses(run) { 1 } else { 4_000_000_000 };
        let mode = run.limit_mode.word();
        let tokens = if run.limit_tokens {
            r#""tokens_per_minute":4000000000,"#
        } else {
            ""
        };
        let kinds = if run.limit_kinds { KINDS } else { "" };
        // Each limit's block, under `--refusal-block written`: the same
        // one, as limits that state one amount answer alike.
        let block = run.block.words();
        let one = |by: &&str| {
            format!(
                r#"{{"by":"{by}","requests_per_minute":{requests},{tokens}{kinds}{block}"mode":"{mode}"}}"#
            )
        };
        let limits: Vec<_> = limit.keys().iter().map(one).collect();
        let limits = format!(r#""rate_limits":[{}]"#, limits.join(","));
        if run.elsewhere || own_rate_limit(run).is_some() {
            written.push(limits);
        } else {
            apart = Some(limits);
        }
    }
    // Each admission of the run leaves `share` out but under `shared`,
    // and so reads `auto`: the one of the load limits, and the one of
    // limits that stand apart. Under `--hosts` its part follows the count.
    assert!(run.hosts == 0 || !run.shared, "--hosts: no run of `shared`");
    let named = |name: &str| Some(name.to_owned());
    // The admission `batch` states the run's load limits, and its rate
    // limits where they stand at the cell's own binding. A run that names
    // its rate limits elsewhere and no load limit writes none.
    let batch = run.admission.is_some() || apart.is_none();
    if charges_own_binding(run) {
        document.bindings[own].admission = named("batch");
    }
    let elsewhere = match (&apart, run.elsewhere) {
        (Some(_), _) => Some("limited"),
        (None, true) => Some("batch"),
        (None, false) => None,
    };
    if let Some(name) = elsewhere {
        // A copy of the cell's binding and of each profile it names, under
        // another model's name and ahead of the cell's own.
        let mut other = document.bindings[own].clone();
        if run.beside {
            // The cell's own model, behind a tenant that no request of the
            // run states: the model's second binding, which none takes.
            document
                .tenants
                .insert("nobody".to_owned(), TenantSpec::default());
            other.matcher.tenant = Some("nobody".to_owned());
        } else {
            "another-model".clone_into(&mut other.matcher.model);
        }
        if let Some(ProfileNames::Sides(sides)) = &mut other.profile {
            if run.elsewhere_pair {
                // The other model's binding is a pair's: its two sides, and no
                // encoders.
                other.plan = Some(PlanName::PdPair);
                sides.remove("encode");
            }
            for (side, live) in sides {
                let copy = format!("{side}-elsewhere");
                let profile = document.profiles[&*live].clone();
                document.profiles.insert(copy.clone(), profile);
                *live = copy;
            }
        }
        other.admission = named(name);
        document.bindings.insert(0, other);
    }
    if batch {
        let written = format!("{{{}}}", written.join(","));
        let admission = serde_json::from_str(&written).expect("an admission");
        document.admissions.insert("batch".to_owned(), admission);
    }
    if let Some(limits) = apart {
        let limited = format!("{{{limits}}}");
        let limited = serde_json::from_str(&limited).expect("an admission");
        document.admissions.insert("limited".to_owned(), limited);
    }
    if gated {
        // A load limit that reads a report needs the view's age limit: the
        // longest the view takes where the cell states none, a millisecond
        // under an hour, which no run reaches.
        document.view.max_report_age_ms.get_or_insert(3_599_999);
    }
}

/// Load limits can read priority bands and rate limits can count tenants.
/// Reuse the host's stage table so an apply can keep unchanged profiles.
pub(super) fn validator(
    run: &Run,
    mut catalog: StageRegistry,
) -> impl Fn(&PolicySpec) -> AppliedSpec {
    // A priority table that names tenants has the host state each request's.
    if run.priority_tenants.is_some_and(|tenants| tenants != 0) {
        catalog = catalog.stating_tenants();
    }
    if run.admission.is_some() || run.limit.is_some() {
        catalog = catalog
            .holding_labels()
            .following_first_decisions()
            .stating_tenants();
        if run.enforced {
            catalog = catalog.holding_requests();
        }
        if run.block != Block::No {
            catalog = catalog.answering_refusal_blocks();
        }
        if run.hosts != 0 {
            catalog = catalog.stating_hosts();
        }
    }
    move |document| AppliedSpec::validate_in(document, &catalog, &[]).expect("a valid document")
}

/// Under `--hosts`: states the run's count of hosts to `engine`, as a host
/// does ahead of its first request, and runs the engine's upkeep once
/// behind the word. So the run's first request reads the part of 1 over
/// that count, whether a thread turns the engine's task or none does. Any
/// other run states no count.
pub(super) fn counted(run: &Run, engine: &InProcess) {
    if let Some(hosts) = NonZeroU32::new(run.hosts) {
        engine.set_hosts(hosts);
        engine.sweep(Instant::now());
    }
}

/// Under `--admission elsewhere-asked`: the other model's own list of the
/// run's workers, as `list` publishes it, asked once ahead of the run by a
/// request of that model. The list's first ask enters its workers in the
/// admission's pool, so a load limit reads each send to them and every request
/// of the run owes its send. The run keeps the list to its end: a pool is
/// the workers of its lists that stand. `None` under any other word.
pub(super) fn pooled(
    run: &Run,
    engine: &'static InProcess,
    list: impl FnOnce() -> PublishedList,
) -> Option<PublishedList> {
    let list = run.pooled.then(list)?;
    assert!(
        !run.cell.name.starts_with("encode_"),
        "--admission elsewhere-asked: a single request's cell"
    );
    let request = PlaceRequest::of("another-model", WorkerLists::Single(list.lent()));
    drop(
        engine
            .place(&request)
            .expect("the other model's request is placed"),
    );
    Some(list)
}

/// One request of the run by the one call, with the ticket it waited on.
pub(super) fn asked<'h>(host: &'h Host, ticket: Option<Ticket>) -> Result<Placement<'h>, Unplaced> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.prompt.tokens = Some(&place::PROMPT);
    request.prompt.entry = Some(&place::Whole);
    request.ticket = ticket;
    host.engine.place(&request)
}

/// One of the prompts of a run under `--sizes`: the plain prompt's first
/// token ids, and their entry in a token tree, under no cache partition.
pub(super) struct Cut(&'static [u32]);

impl PromptEntry for Cut {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        Some(TokenKey::of(Cow::Borrowed(self.0), 0))
    }
}

/// The prompts of a run under `--sizes`, from the smallest: the plain
/// prompt cut into as many equal parts, then its first part, its first two,
/// and so on. None for a run that states no sizes. They stand to the
/// program's end, as the engine that reads them does.
pub(super) fn cuts(run: &Run) -> &'static [Cut] {
    let sizes = run.sizes as usize;
    let step = place::PROMPT.len().checked_div(sizes).unwrap_or(0);
    let cuts = (1..=sizes).map(|parts| Cut(&place::PROMPT[..parts * step]));
    cuts.collect::<Vec<_>>().leak()
}

/// What the request of a caller's turn states in a queue whose tickets
/// differ. Where the run states sizes, one of `cuts` by the upper half of
/// the turn's `seed`: `None` is the plain prompt. Where it states tenants,
/// one of `tenants` by the seed's lower half, as a run under a limit by
/// tenant names them: 0 is no tenant. So a ticket's size says nothing of
/// its tenant, and under `--queues` one of its queues' priorities ([`priorities`]).
pub(super) fn stated(
    cuts: &'static [Cut],
    (tenants, priorities): (u64, &'static [i32]),
    seed: u64,
) -> (Option<&'static Cut>, u64, i32) {
    let cut = (!cuts.is_empty()).then(|| &cuts[(seed >> 32) as usize % cuts.len()]);
    let tenant = match tenants {
        0 => 0,
        tenants => (seed % tenants + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15),
    };
    let priority = match priorities.len() {
        0 => 0,
        len => priorities[(seed >> 16) as usize % len],
    };
    (cut, tenant, priority)
}

/// [`asked`] in a queue whose tickets differ: the request states the prompt
/// `cut`, the plain one under `None`, the tenant of the fingerprint
/// `tenant`, none under 0, and the band `priority` ([`stated`]).
pub(super) fn asked_of<'h>(
    host: &'h Host,
    ticket: Option<Ticket>,
    (cut, tenant, priority): (Option<&'static Cut>, u64, i32),
) -> Result<Placement<'h>, Unplaced> {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    match cut {
        Some(cut) => {
            request.prompt.tokens = Some(cut.0);
            request.prompt.entry = Some(cut);
        }
        None => {
            request.prompt.tokens = Some(&place::PROMPT);
            request.prompt.entry = Some(&place::Whole);
        }
    }
    request.tenant_hash = tenant;
    request.priority = priority;
    request.ticket = ticket;
    host.engine.place(&request)
}

/// Under a run that times one caller's ticket: stands every worker of
/// `workers`, the host's list, but one full ahead of the run. Each such
/// worker takes one request that is never sent, so its part stays booked
/// to the run's end. One request is over a worker's share of the load
/// limit, so the worker's verdict is overloaded from then on and the
/// profile's `not-overloaded` filter passes over it: each request lands on
/// a worker not filled yet. Then one worker is left with room, every pick
/// of the run takes it, and the load limit is full wherever a turn fills
/// it. Nothing under any other run.
pub(super) fn stand(run: &Run, host: &Host, workers: &[Arc<dyn Worker>]) {
    let one_caller = matches!(
        run.ticketed,
        Ticketed::Issue | Ticketed::Turn | Ticketed::Stopped | Ticketed::Reach | Ticketed::Full
    );
    if !one_caller {
        return;
    }
    let mut filled: Vec<&Arc<dyn Worker>> = Vec::with_capacity(workers.len());
    for _ in 1..workers.len() {
        let kept = asked(host, None).expect("a worker of the list has room");
        let worker = workers
            .iter()
            .find(|worker| Arc::ptr_eq(worker, &kept.worker))
            .expect("the request lands on a worker of the list");
        assert!(
            !filled.iter().any(|full| Arc::ptr_eq(full, worker)),
            "a filled worker is overloaded, so the request lands on another"
        );
        filled.push(worker);
        std::mem::forget(kept);
    }
}

/// Keeps `placed` booked to the run's end: the request that fills the one
/// worker, which [`stand`] left free. Every worker is then full, so a
/// second request kept is one that should have taken a ticket.
fn keep(placed: Placement<'_>) {
    /// Whether the run kept its request.
    static KEPT: AtomicBool = AtomicBool::new(false);
    assert!(
        !KEPT.swap(true, Ordering::Relaxed),
        "every worker is full, so a request takes a ticket"
    );
    std::mem::forget(placed);
}

/// The ticket a request takes where the load limit is full.
fn held(host: &Host) -> Ticket {
    match asked(host, None) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full, so a request takes a ticket: {other:?}"),
    }
}

/// One turn of `enforced-issue`: a request finds the load limit full and takes
/// a ticket, and its host gives the ticket up.
///
/// The load limit is filled by the run's own turns. A held request looks no
/// report up, and a run's first requests are made until the list's
/// reports are converted: until then a turn's request is placed and
/// given up ahead of its send, which frees the load limit. The first request
/// placed behind that is never sent: its part stays booked to the run's
/// end on the one worker [`stand`] left free, so every worker is
/// full, and every turn from there is a ticket's ([`keep`]).
fn issue(host: &Host) {
    match asked(host, None) {
        Err(Unplaced::Held(ticket)) => host.engine.give_up(ticket, ReleaseReason::ClientGone),
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed or takes a ticket: {other:?}"),
    }
}

/// [`asked`] by a host that answers by a refusal's block, with no ticket:
/// the request lends `lent`, the cell that the engine writes the block in,
/// and the answer comes with what the request reads there behind the call.
fn asked_lending<'h>(
    host: &'h Host,
    lent: &'h Cell<Option<RefusalBlock>>,
) -> (Result<Placement<'h>, Unplaced>, Option<RefusalBlock>) {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    request.prompt.tokens = Some(&place::PROMPT);
    request.prompt.entry = Some(&place::Whole);
    request.refusal_block_kept = Some(lent);
    let answer = host.engine.place(&request);
    (answer, request.refusal_block())
}

/// [`issue`] by a host that answers by a refusal's block
/// (`--refusal-block`): the held request reads the scheduler's block with
/// its ticket, for the refusal that its wait may end in.
fn issue_lending(host: &Host) {
    let lent = Cell::new(None);
    let (answer, block) = asked_lending(host, &lent);
    match answer {
        Err(Unplaced::Held(ticket)) => {
            black_box(block.expect("a held request reads the scheduler's block"));
            host.engine.give_up(ticket, ReleaseReason::ClientGone);
        }
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed or takes a ticket: {other:?}"),
    }
}

/// One turn of `enforced-full`: a request finds the load limit full and
/// the queue full, and is shed.
///
/// The load limit is filled as under `enforced-issue` ([`issue`]). The
/// run's first tickets behind that, the queue's whole size ([`FULL`]), are
/// never given up: they stand to the run's end, and every turn from there
/// is a refusal. They are taken among the list's first requests, which no
/// run times.
fn full(host: &Host) {
    match asked(host, None) {
        // A ticket of the queue's own stands: nobody gives it up.
        Err(Unplaced::Held(_) | Unplaced::Shed { .. }) => {}
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed, takes a ticket or is shed: {other:?}"),
    }
}

/// [`full`] by a host that answers by a refusal's block
/// (`--refusal-block`): the request that the full queue refuses reads the
/// scheduler's block.
fn full_lending(host: &Host) {
    let lent = Cell::new(None);
    let (answer, block) = asked_lending(host, &lent);
    match answer {
        Err(Unplaced::Held(_)) => {}
        Err(Unplaced::Shed { .. }) => {
            black_box(block.expect("a full queue's refusal reads the scheduler's block"));
        }
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed, takes a ticket or is shed: {other:?}"),
    }
}

/// One turn of `enforced-turn`. A request fills the load limit on the one
/// worker that [`stand`] left free, and two more take tickets behind it. The first is given up ahead of its send, which
/// frees the load limit, and the last ticket is given up, which wakes the
/// order: the first ticket's turn comes, and its request is placed again
/// with it. That placement is given up ahead of its send too, so the next
/// turn finds the load limit free.
fn turn(host: &Host) {
    let filled = asked(host, None).expect("the load limit is free where a turn starts");
    let (waits, wakes) = (held(host), held(host));
    drop(filled);
    host.engine.give_up(wakes, ReleaseReason::ClientGone);
    let placed = asked(host, Some(waits)).expect("the first ticket's turn came");
    drop(placed);
}

/// One turn of `enforced-stopped`. A request fills the load limit, and two
/// more take tickets behind it. The last ticket is given up while the load
/// limit is full, which wakes the order: its first ticket does not fit, and
/// the order stops at it. That ticket is given up too, and then the first
/// request ahead of its send, so the next turn finds the load limit free.
fn stopped(host: &Host) {
    let filled = asked(host, None).expect("the load limit is free where a turn starts");
    let (waits, wakes) = (held(host), held(host));
    host.engine.give_up(wakes, ReleaseReason::ClientGone);
    host.engine.give_up(waits, ReleaseReason::ClientGone);
    drop(filled);
}

/// One turn of `enforced-reach`: a request takes a ticket behind a full
/// reach and its host gives the ticket up, which wakes the order while the
/// load limit is full. No ticket fits, so an order that reads on reads the
/// whole reach.
///
/// The load limit is filled as under `enforced-issue` ([`issue`]). The
/// run's first tickets behind that, as many as a pass reads
/// ([`STANDING`]), are never given up: they stand in the order to the
/// run's end, and every turn from there is a ticket's behind them. They
/// are taken among the list's first requests, which no run times.
fn reach(host: &Host) {
    /// The tickets the run took so far.
    static TAKEN: AtomicUsize = AtomicUsize::new(0);
    match asked(host, None) {
        Err(Unplaced::Held(ticket)) => {
            // The run's first tickets stand: nobody gives them up.
            if TAKEN.fetch_add(1, Ordering::Relaxed) >= STANDING {
                host.engine.give_up(ticket, ReleaseReason::ClientGone);
            }
        }
        Ok(placed) if host.conversions() == 0 => drop(placed),
        Ok(kept) => keep(kept),
        Err(other) => panic!("a request is placed or takes a ticket: {other:?}"),
    }
}

/// The turn of a run that times one caller's ticket: `None` for every
/// other run. The callers of `enforced-mix` and `enforced-queue` keep
/// requests between their turns, so their turn is their own (the bench's
/// `threads` file).
pub(super) fn turn_of(run: &Run) -> Option<fn(&Host)> {
    // A turn of its own under `--refusal-block`: no other run's turn
    // lends a cell.
    let lends = run.block != Block::No;
    match run.ticketed {
        Ticketed::No | Ticketed::Mix | Ticketed::Queue => None,
        Ticketed::Issue if lends => Some(issue_lending),
        Ticketed::Issue => Some(issue),
        Ticketed::Turn => Some(turn),
        Ticketed::Stopped => Some(stopped),
        Ticketed::Reach => Some(reach),
        Ticketed::Full if lends => Some(full_lending),
        Ticketed::Full => Some(full),
    }
}

/// The words a run's admission and limits, its tenants among them, add to
/// its result line.
pub(super) fn word(run: &Run) -> String {
    let admission = match run.admission {
        Some(_) if run.ticketed == Ticketed::Issue => " admission=enforced-issue",
        Some(_) if run.ticketed == Ticketed::Turn => " admission=enforced-turn",
        Some(_) if run.ticketed == Ticketed::Stopped => " admission=enforced-stopped",
        Some(_) if run.ticketed == Ticketed::Reach => " admission=enforced-reach",
        Some(_) if run.ticketed == Ticketed::Full => " admission=enforced-full",
        Some(_) if run.ticketed == Ticketed::Mix => " admission=enforced-mix",
        Some(_) if run.ticketed == Ticketed::Queue => " admission=enforced-queue",
        Some(true) if run.enforced => " admission=enforced",
        Some(true) if run.shared => " admission=shared",
        Some(true) => " admission=held",
        Some(false) if run.elsewhere_encoders => " admission=elsewhere-encoders",
        Some(false) if run.elsewhere_pair => " admission=elsewhere-pair",
        Some(false) if run.beside => " admission=beside",
        Some(false) if run.pooled => " admission=elsewhere-asked",
        Some(false) if run.elsewhere => " admission=elsewhere",
        Some(false) if run.enforced => " admission=enforced-unheld",
        Some(false) if run.shared => " admission=shared-unheld",
        Some(false) => " admission=unheld",
        None => "",
    };
    let bands = match (run.bands, run.ages, run.first_fit) {
        (true, _, true) => " bands=3",
        (true, true, false) => " bands=2",
        (true, false, false) => " bands=1",
        (false, ..) => "",
    };
    let reserve = match run.reserve {
        0 => "",
        1 => " reserve=1",
        _ => " reserve=2",
    };
    let load_limit = match (run.admission, line(run)) {
        (Some(_), Term::Tokens) => " load limit=tokens",
        (Some(_), Term::Uncached) => " load limit=uncached",
        (Some(_), Term::Requests) if run.window => " load limit=window",
        (Some(_), Term::Requests) | (None, _) => "",
    };
    let limit = match run.limit {
        Some(Limit::Admission) => " limit=admission",
        Some(Limit::Tenant) => " limit=tenant",
        Some(Limit::NoTenant) => " limit=no-tenant",
        Some(Limit::Both) => " limit=both",
        None => "",
    };
    let mode = match (run.limit, run.limit_mode) {
        (Some(_), Mode::Enforced) => " limit_mode=enforce",
        (Some(_), Mode::Refused) => " limit_mode=refused",
        (Some(_), Mode::Counted) | (None, _) => "",
    };
    let tokens = match run.limit {
        Some(_) if !run.limit_tokens => " limit_tokens=0",
        _ => "",
    };
    let kinds = match run.limit {
        Some(_) if run.limit_kinds => " limit_kinds=1",
        _ => "",
    };
    let at = match run.limit {
        Some(_) if run.limit_elsewhere => " limit_elsewhere=1",
        _ => "",
    };
    let room = match run.ticketed {
        Ticketed::Queue => format!(" room={}", room(run)),
        _ => String::new(),
    };
    let order = match &run.order {
        Some(order) => format!(" order={order}"),
        None => String::new(),
    };
    let sizes = match run.sizes {
        0 => String::new(),
        sizes => format!(" sizes={sizes}"),
    };
    let hosts = match run.hosts {
        0 => String::new(),
        hosts => format!(" hosts={hosts}"),
    };
    let block = match run.block {
        Block::No => "",
        Block::Lent => " refusal_block=lent",
        Block::Written => " refusal_block=written",
    };
    let queues = match run.queues {
        0 => String::new(),
        queues => format!(" queues={queues}"),
    };
    let tenants = match run.tenants {
        0 => String::new(),
        tenants => format!(" tenants={tenants}"),
    };
    format!(
        "{tenants}{admission}{room}{sizes}{bands}{order}{queues}{reserve}{load_limit}{limit}{mode}{tokens}{kinds}{at}{hosts}{block}"
    )
}

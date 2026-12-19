//! `--seconds S` replaces `--decisions` per caller with two stretches. Each has a common
//! start and a deadline S seconds later so fast callers keep competing with slow ones.
//! [`fits`] requires the standard single-request loop and excludes options the line cannot report.
//!
//! - The first stretch skips per-turn timing. It reports the sum of callers' decision rates,
//!   mean time per decision and, for `enforced-mix` and `enforced-queue`, counts by outcome.
//! - The second measures p50 and p99 per decision, including the clock read. `clock_ns` is
//!   the median cost of the same read around an empty turn.
//! - Both ticket workloads also report p50 and p99 by engine call kind ([`Kinds`]).
//!   Parking for a ticket affects throughput and decision latency but none of those five
//!   timings. Wake-up time can dominate the decision. `turned_per_s` scales the decision
//!   rate by ticket placements divided by total turns. The full rate includes passes too.
//!
//! For plain `place` requests under a tenant limit, `--tenants` defaults to 1,024 in both
//! timed and counted runs. With one tenant all callers charge the same counter.
//!
//! Use a quiet machine. Callers are unpinned, so scheduling delays show up first in p99.
//! Back-to-back calls omit host work and increase contention. Compare with the same run
//! without admission or limits in the same minute.

use std::{
    future::{pending, poll_fn, Future},
    hint::black_box,
    sync::{
        atomic::{AtomicBool, Ordering},
        Barrier,
    },
    task::Poll,
    thread,
    time::{Duration, Instant},
};

use smg_grand_central::{
    engine::{InProcess, Ticket, Turn, Unplaced},
    tracking::{Placement, ReleaseReason},
};
use tokio::runtime::{Builder, Runtime};

use super::{
    admitted::{self, Ticketed},
    calls, mix, place,
    spans::Spans,
    waited, Host, Run, CALLER_WARM,
};

/// The turns a caller makes between two looks at the deadline.
const LOOK: u64 = 32;

const CLOCK_TURNS: u64 = 1_000_000;

pub(super) fn start(run: &Run, engine: &'static InProcess) -> Option<Runtime> {
    let upkeep = Builder::new_current_thread()
        .enable_time()
        .build()
        .expect("a runtime");
    // The first poll takes the published snapshot and sweeps counters, even
    // when no thread will drive the engine during the run.
    let mut task = Box::pin(engine.run());
    let first = poll_fn(|cx| Poll::Ready(task.as_mut().poll(cx).is_pending()));
    assert!(upkeep.block_on(first), "the engine waits for its next tick");
    upkeep.spawn(task);
    if run.upkeep_thread {
        thread::spawn(move || upkeep.block_on(pending::<()>()));
        return None;
    }
    assert_eq!(run.publish_ms, 0, "the task's thread reads a publication");
    Some(upkeep)
}

/// Tenant counts need charges or queued tickets. Clock runs must report all switches.
pub(super) fn fits(run: &Run) {
    let charges = run.ticketed == Ticketed::No
        && waited::stated(run).is_none()
        && admitted::states_tenants(run)
        && admitted::own_rate_limit(run).is_some()
        && !admitted::refuses(run);
    let states = run.entry == "place"
        && run.cell.uses_standard_loop()
        && (charges || run.ticketed == Ticketed::Queue);
    assert!(
        run.tenants == 0 || states,
        "--tenants requires enforced-queue or a plain place request that charges a passing \
         tenant or both limit on its own binding, without tickets or --put-out 2 or 3"
    );
    if run.seconds == 0 {
        return;
    }
    let plain = run.cell.uses_standard_loop()
        && run.cold_kb == 0
        && run.publish_ms == 0
        && !run.new_keys
        && !run.key_body
        && run.other_models == 0
        && run.labels == 0
        && run.lists == 1
        && run.unready == 0
        && !run.overloaded
        && super::PLANTED.load(Ordering::Relaxed) == 0;
    assert!(
        plain,
        "--seconds: a single request's cell whose callers ask the run's turn, with none of --cold-kb, --publish-ms, --new-keys, --key-body, --other-models, --labels, --lists, --unready, --overloaded and --planted"
    );
    assert!(
        run.engines == 1 || !run.ticketed.by_many(),
        "--engines 2: the callers of enforced-mix and enforced-queue ask one engine"
    );
}

/// The initial requests of both ticket workloads must leave no placement outstanding.
pub(super) fn passed(host: &Host) -> Option<u32> {
    drop(admitted::asked(host, None).ok()?);
    Some(0)
}

trait Own {
    /// Discard warm-up counts and spans before the common start.
    fn warmed(&mut self);

    /// End outstanding requests after the last turn and return counts by kind if collected.
    fn rest(self) -> Option<Kinds>;
}

impl Own for () {
    fn warmed(&mut self) {}

    fn rest(self) -> Option<Kinds> {
        None
    }
}

/// An immediate placement is a `pass`, a ticket is an `issue`, and placement with it is
/// a `turn`. A wake request can also pass or take a ticket. Only giving up that second
/// ticket counts as `leave`. Releasing the held placement counts as `end`.
#[derive(Default)]
struct Kinds {
    passed: u64,
    issued: u64,
    left: u64,
    turned: u64,
    /// Tickets whose wait ran out, or whose turn was gone when asked.
    waited: u64,
    pass: Spans,
    issue: Spans,
    end: Spans,
    leave: Spans,
    turn: Spans,
}

impl Kinds {
    fn add(&mut self, other: &Self) {
        self.passed += other.passed;
        self.issued += other.issued;
        self.left += other.left;
        self.turned += other.turned;
        self.waited += other.waited;
        self.pass.add(&other.pass);
        self.issue.add(&other.issue);
        self.end.add(&other.end);
        self.leave.add(&other.leave);
        self.turn.add(&other.turn);
    }
}

/// Callers share one load limit. A held placement counts against it until released.
/// In `enforced-queue`, `--room` defaults to one. It must be one for a lone caller and
/// below the caller count otherwise. With fixed sizes, one slot serializes handoffs
/// through parked callers. More slots let callers compete for turns concurrently.
/// With `--sizes`, the token budget holds `--room` copies of the largest prompt.
struct Mixed<'h> {
    host: &'h Host,
    last: Option<Placement<'h>>,
    queues: bool,
    asks_first: bool,
    /// Prompt cuts, tenant count and priorities. Only `enforced-queue` allows `--sizes` and
    /// `--tenants` here. Both workloads can vary priority with `--queues`.
    among: (&'static [admitted::Cut], (u64, &'static [i32])),
    /// The prompt, tenant and priority of this turn's request.
    stated: (Option<&'static admitted::Cut>, u64, i32),
    waits: Runtime,
    timed: bool,
    kinds: Kinds,
}

impl<'h> Mixed<'h> {
    fn new(
        host: &'h Host,
        queues: bool,
        among: (&'static [admitted::Cut], (u64, &'static [i32])),
        timed: bool,
    ) -> Self {
        let waits = Builder::new_current_thread().enable_time().build();
        Self {
            host,
            last: None,
            queues,
            asks_first: false,
            among,
            stated: admitted::stated(among.0, among.1, 0),
            waits: waits.expect("a runtime"),
            timed,
            kinds: Kinds::default(),
        }
    }

    fn read(&self) -> Option<Instant> {
        self.timed.then(Instant::now)
    }

    /// The nanoseconds since `read`, where the clock was read.
    fn since(read: Option<Instant>) -> Option<u64> {
        read.map(|read| read.elapsed().as_nanos() as u64)
    }

    /// Without sizes, tenants or queues, use the plain prompt, no tenant and priority zero.
    const fn plain(&self) -> bool {
        self.among.0.is_empty() && self.among.1 .0 == 0 && self.among.1 .1.is_empty()
    }

    fn asked(&self, ticket: Option<Ticket>) -> Result<Placement<'h>, Unplaced> {
        if self.plain() {
            admitted::asked(self.host, ticket)
        } else {
            admitted::asked_of(self.host, ticket, self.stated)
        }
    }

    /// `enforced-mix` releases first on alternate turns so a request can pass if no ticket waits.
    /// Otherwise, and on every `enforced-queue` turn, ask before releasing any held placement.
    /// A full limit forces a ticket. Initial requests can pass while filling the limit and
    /// late ones may pass once others stop. Reuse the seed's prompt, tenant and priority on retry.
    fn turn(&mut self, seed: u64) {
        let host = self.host;
        if !self.plain() {
            self.stated = admitted::stated(self.among.0, self.among.1, seed);
        }
        self.asks_first = self.queues || !self.asks_first;
        if !self.asks_first {
            self.end();
        }
        let read = self.read();
        let answer = self.asked(None);
        let span = Self::since(read);
        match answer {
            Ok(placed) => {
                self.kinds.passed += 1;
                if let Some(span) = span {
                    self.kinds.pass.count(span);
                }
                self.end();
                self.last = Some(placed);
            }
            Err(Unplaced::Held(ticket)) => {
                self.kinds.issued += 1;
                if let Some(span) = span {
                    self.kinds.issue.count(span);
                }
                self.hand_on();
                match self.waits.block_on(host.engine.turn(ticket)) {
                    Turn::Now => self.taken_up(ticket),
                    _ => self.kinds.waited += 1,
                }
            }
            Err(other) => panic!("a request of the mix is placed or takes a ticket: {other:?}"),
        }
    }

    /// Releasing a placement alone gives no ticket its turn. A load report, upkeep pass or
    /// departing ticket can do that. Ask at the lowest priority to avoid passing waiting
    /// tickets, then give up the second ticket to wake the queue. If our turn has already
    /// come, the second request may pass instead. End it immediately.
    fn wake(&mut self) {
        let host = self.host;
        // Read ahead of the clock, as a turn reads its `stated`.
        let lowest = self.among.1 .1.iter().min().copied().unwrap_or(0);
        let read = self.read();
        let answer = if self.plain() {
            admitted::asked(host, None)
        } else {
            let (cut, tenant, _) = self.stated;
            admitted::asked_of(host, None, (cut, tenant, lowest))
        };
        let span = Self::since(read);
        match answer {
            Err(Unplaced::Held(second)) => {
                self.kinds.issued += 1;
                if let Some(span) = span {
                    self.kinds.issue.count(span);
                }
                let read = self.read();
                host.engine.give_up(second, ReleaseReason::ClientGone);
                self.kinds.left += 1;
                if let Some(span) = Self::since(read) {
                    self.kinds.leave.count(span);
                }
            }
            Ok(placed) => {
                self.kinds.passed += 1;
                if let Some(span) = span {
                    self.kinds.pass.count(span);
                }
                drop(placed);
            }
            Err(other) => panic!("a request of the mix is placed or takes a ticket: {other:?}"),
        }
    }

    /// If the ticket disappeared, the retry is a new arrival and may get a new ticket to give up.
    fn taken_up(&mut self, ticket: Ticket) {
        let host = self.host;
        let read = self.read();
        let answer = self.asked(Some(ticket));
        let span = Self::since(read);
        match answer {
            Ok(placed) => {
                self.kinds.turned += 1;
                if let Some(span) = span {
                    self.kinds.turn.count(span);
                }
                self.last = Some(placed);
            }
            Err(Unplaced::Held(again)) => {
                host.engine.give_up(again, ReleaseReason::ClientGone);
                self.kinds.waited += 1;
            }
            Err(other) => panic!("a request whose ticket's turn came is placed: {other:?}"),
        }
    }

    /// Dropping before dispatch frees capacity without waking the queue.
    fn end(&mut self) {
        let Some(last) = self.last.take() else {
            return;
        };
        let read = self.read();
        drop(last);
        if let Some(span) = Self::since(read) {
            self.kinds.end.count(span);
        }
    }

    fn hand_on(&mut self) {
        self.end();
        self.wake();
    }
}

impl Own for Mixed<'_> {
    fn warmed(&mut self) {
        // A queue caller holding a slot at the barrier could block others until tickets expire.
        if self.queues {
            self.hand_on();
        }
        self.kinds = Kinds::default();
    }

    fn rest(mut self) -> Option<Kinds> {
        // Exclude cleanup from timings and counts. Queue callers must still wake waiting tickets.
        self.timed = false;
        let kinds = std::mem::take(&mut self.kinds);
        if self.queues {
            self.hand_on();
        } else {
            self.end();
        }
        Some(kinds)
    }
}

#[derive(Default)]
struct Told {
    turns: u64,
    placed: u64,
    /// The callers' own stretches, in nanoseconds.
    nanos: u64,
    allocations: u64,
    /// Each caller's turns a second of its own stretch.
    per_second: f64,
    spans: Spans,
    kinds: Option<Kinds>,
}

impl Told {
    fn add(&mut self, other: &Self) {
        self.turns += other.turns;
        self.placed += other.placed;
        self.nanos += other.nanos;
        self.allocations += other.allocations;
        self.per_second += other.per_second;
        self.spans.add(&other.spans);
        if let Some(more) = &other.kinds {
            self.kinds.get_or_insert_with(Kinds::default).add(more);
        }
    }
}

/// With `EACH`, a span runs from the previous clock read through the end of the turn.
fn one<const EACH: bool, O: Own>(
    caller: u64,
    (start, done): (&Barrier, &AtomicBool),
    mut own: O,
    turn: &impl Fn(&mut O, u64) -> Option<u32>,
) -> Told {
    smg_grand_central::same_seeds_each_run(caller + 1);
    let seed = |at: u64| mix(caller << 40 | at);
    for at in 0..CALLER_WARM {
        black_box(turn(&mut own, seed(at)));
    }
    own.warmed();
    // Made ahead of the start: no timed turn pays for it.
    let mut spans = Spans::new();
    start.wait();
    let (allocated, started) = (calls(), Instant::now());
    let (mut at, mut placed, mut last) = (CALLER_WARM, 0, started);
    while !done.load(Ordering::Relaxed) {
        for _ in 0..LOOK {
            placed += u64::from(black_box(turn(&mut own, black_box(seed(at)))).is_some());
            at += 1;
            if EACH {
                let now = Instant::now();
                spans.count(now.duration_since(last).as_nanos() as u64);
                last = now;
            }
        }
    }
    let nanos = started.elapsed().as_nanos() as u64;
    let allocations = (calls() - allocated) as u64;
    let turns = at - CALLER_WARM;
    Told {
        turns,
        placed,
        nanos,
        allocations,
        per_second: turns as f64 * 1e9 / nanos as f64,
        spans,
        kinds: own.rest(),
    }
}

/// Build each caller's state on its own thread before the shared start.
fn stretch<const EACH: bool, O: Own>(
    run: &Run,
    own: &(impl Fn() -> O + Sync),
    turn: &(impl Fn(&mut O, u64) -> Option<u32> + Sync),
) -> Told {
    let (start, done) = (Barrier::new(run.callers + 1), AtomicBool::new(false));
    thread::scope(|scope| {
        let callers: Vec<_> = (0..run.callers as u64)
            .map(|caller| {
                let at = (&start, &done);
                scope.spawn(move || one::<EACH, O>(caller, at, own(), turn))
            })
            .collect();
        start.wait();
        thread::sleep(Duration::from_secs(run.seconds));
        done.store(true, Ordering::Relaxed);
        let mut told = Told::default();
        for caller in callers {
            told.add(&caller.join().expect("a caller that ends"));
        }
        told
    })
}

/// Calibrate in nanoseconds on the run's first thread.
fn clock_span() -> u64 {
    let mut spans = Spans::new();
    let mut last = Instant::now();
    for at in 0..CLOCK_TURNS {
        black_box(at);
        let now = Instant::now();
        spans.count(now.duration_since(last).as_nanos() as u64);
        last = now;
    }
    spans.at(0.5)
}

/// Ticket mixes and queues supply their own turn in place of `decide`.
pub(super) fn measured<'h>(
    run: &Run,
    host: &'h Host,
    decide: &(impl Fn(u64) -> Option<u32> + Sync),
) {
    let clock = clock_span();
    let (rate, times) = if run.ticketed.by_many() {
        // Count every turn as a decision, even a failed wait. See `Kinds::waited`.
        let turn = |own: &mut Mixed<'h>, seed: u64| {
            own.turn(seed);
            Some(0)
        };
        let queues = run.ticketed == Ticketed::Queue;
        let among = (
            admitted::cuts(run),
            (run.tenants, admitted::priorities(run)),
        );
        (
            stretch::<false, _>(run, &|| Mixed::new(host, queues, among, false), &turn),
            stretch::<true, _>(run, &|| Mixed::new(host, queues, among, true), &turn),
        )
    } else {
        let turn = |&mut (): &mut (), seed: u64| decide(seed);
        (
            stretch::<false, _>(run, &|| (), &turn),
            stretch::<true, _>(run, &|| (), &turn),
        )
    };
    assert_eq!(rate.placed, rate.turns, "a worker takes it");
    assert_eq!(times.placed, times.turns, "a worker takes it");
    print!(
        "cell={} workers={} callers={} seconds={} decisions={} decisions_per_s={:.0} ns_per_decision={:.1} allocations_per_decision={:.4} spans={} p50_ns={} p99_ns={} clock_ns={}",
        run.cell.name,
        run.workers,
        run.callers,
        run.seconds,
        rate.turns,
        rate.per_second,
        rate.nanos as f64 / rate.turns as f64,
        rate.allocations as f64 / rate.turns as f64,
        times.spans.spans(),
        times.spans.at(0.5),
        times.spans.at(0.99),
        clock,
    );
    if let (Some(counted), Some(timed)) = (&rate.kinds, &times.kinds) {
        print!(
            " passed={} issued={} left={} turned={} waited={}",
            counted.passed, counted.issued, counted.left, counted.turned, counted.waited
        );
        print!(
            " turned_per_s={:.0}",
            counted.turned as f64 * rate.per_second / rate.turns as f64
        );
        let kinds = [
            ("pass", &timed.pass),
            ("issue", &timed.issue),
            ("end", &timed.end),
            ("leave", &timed.leave),
            ("turn", &timed.turn),
        ];
        for (kind, spans) in kinds {
            print!(
                " {kind}_p50_ns={} {kind}_p99_ns={}",
                spans.at(0.5),
                spans.at(0.99)
            );
        }
    }
    print!(
        "{}{}{}",
        super::priority::word(),
        admitted::word(run),
        place::word()
    );
    println!("{}", (run.cell.words)());
}

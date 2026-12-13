//! `--seconds S`: a cell's callers by the clock, for a run of many callers
//! in wall-clock time.
//!
//! Under the switch every caller asks its turns until one deadline, `S`
//! seconds behind the callers' common start, where any other run has each
//! make `--decisions` of them. So all callers stand in each other's way to
//! the end, however slow one is. The run makes two such stretches. The
//! first reads no clock inside a turn: the line says the decisions a
//! second, each caller's own added up, and the time of one decision. The
//! second reads the clock once a decision and counts each span by size
//! ([`Spans`]): the line says the middle and the 99th percentile of one
//! decision's time, and `clock_ns`, the middle of the same read around a
//! turn that does nothing, which stands inside every span. A cell whose
//! callers make turns of their own refuses the switch, and so does a run
//! under a switch that adds a word of its own to a counted run's line
//! ([`fits`]).
//!
//! `--tenants N` spreads plain `place` requests under a tenant limit
//! among `N` tenants in both clock and counted runs. The default is
//! 1,024. With one tenant every caller charges the same counter.
//!
//! `--admission enforced-mix`: the callers take the tickets of one load
//! limit ([`Mixed`]; the bench's `admitted` file says the admission). The
//! line counts the requests that passed, the tickets issued, the tickets
//! given up, the turns taken up and the tickets whose wait ran out. It
//! says the turns taken up a second on their own (`turned_per_s`): the
//! decisions a second count each pass too, and no reader takes the one
//! for the other. Under the second stretch it says the middle and the
//! 99th percentile of each call of the engine by its kind: a request
//! placed at once (`pass`), one that takes a ticket (`issue`), the end of
//! a request (`end`), a ticket given up, which wakes the order (`leave`),
//! and a request placed with its ticket (`turn`). A caller waits for its
//! ticket's turn as a host does, parked ([`InProcess::turn`]). That wait
//! is no call of the engine and stands in none of those five. It stands
//! in the run's decisions a second and in the time of one decision, which
//! then say how fast a parked thread is woken and little of the engine.
//!
//! `--admission enforced-queue`: every request of the callers takes a
//! ticket. Each turn asks its request while the caller's last stands, and
//! the load limit holds fewer requests than the callers, or a lone caller's
//! one (`--room`, one by default; the line says `room`). So the turns taken
//! up a second are what the order hands on with every caller in it. Under
//! `--room 1` they pass one behind another, each behind the wake of the one
//! parked caller whose turn came. With room for more, as many turns are
//! under way at once, and the callers stand in each other's way at the
//! order. A caller that stops asking, at the start and behind the deadline,
//! ends its request and wakes the order: no ticket waits behind a request
//! that never ends. The first requests of a stretch fill the load limit and
//! pass, and so may the last ones, where other callers have stopped.
//!
//! `--sizes K` and `--tenants K` have the requests of such a queue differ:
//! each turn's request states one of `K` prompts and one of `K` tenants by
//! the turn's seed, and states them again where it is placed with its
//! ticket. The bench's `admitted` file says the prompts, and the load limit
//! that then counts their tokens. The line says `sizes` and `tenants`.
//!
//! What no such line can say. A time needs a quiet machine: on a busy one a
//! caller loses its core for a while, and the 99th percentile shows that
//! first. The callers ask back to back, with none of a host's work between
//! two requests, so they stand in each other's way more than a host's
//! requests do. No caller is held to a core. Read each line beside the
//! same run with no admission and no limit, made in the same minute.
//!
//! [`InProcess::turn`]: smg_grand_central::engine::InProcess::turn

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

/// The turns of the read that says what the clock itself takes.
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

/// A tenant count needs a turn that charges that tenant or queues its
/// ticket. Clock runs must also report every switch their callers use.
pub(super) fn fits(run: &Run) {
    let charges = run.ticketed == Ticketed::No
        && waited::stated(run).is_none()
        && admitted::states_tenants(run)
        && !run.elsewhere
        && !run.limit_elsewhere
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
        && !run.overloaded;
    assert!(
        plain,
        "--seconds: a single request's cell whose callers ask the run's turn, with none of --cold-kb, --publish-ms, --new-keys, --key-body, --other-models, --labels, --lists, --unready and --overloaded"
    );
    assert!(
        run.engines == 1 || !run.ticketed.by_many(),
        "--engines 2: the callers of enforced-mix and enforced-queue ask one engine"
    );
}

/// One request of a run of `enforced-mix` or `enforced-queue` placed and
/// ended at once: the list's first requests, which keep nothing.
pub(super) fn passed(host: &Host) -> Option<u32> {
    drop(admitted::asked(host, None).ok()?);
    Some(0)
}

/// What one caller keeps between its turns.
trait Own {
    /// Forgets what the caller counted of its first turns, ahead of the
    /// start: the line's counts and spans by kind hold the stretch alone,
    /// as its decisions do.
    fn warmed(&mut self);

    /// Ends what the caller still keeps, behind its last turn, and says its
    /// turns by kind where it counted them.
    fn rest(self) -> Option<Kinds>;
}

impl Own for () {
    fn warmed(&mut self) {}

    fn rest(self) -> Option<Kinds> {
        None
    }
}

/// The turns of `enforced-mix` and `enforced-queue` by the engine's answer,
/// and the spans of its calls by kind under a stretch that reads the clock.
#[derive(Default)]
struct Kinds {
    /// Requests placed at once.
    passed: u64,
    /// Requests that took a ticket.
    issued: u64,
    /// Tickets given up, each to wake the order.
    left: u64,
    /// Tickets whose turn came, each placed with it.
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
    /// Adds what another caller's turns were.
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

/// What a caller of `enforced-mix` or `enforced-queue` keeps between its
/// turns: its last request, which stands on the load limit until the
/// caller ends it, and the runtime on which it waits for a ticket's turn.
struct Mixed<'h> {
    host: &'h Host,
    last: Option<Placement<'h>>,
    /// Whether every turn asks its request while the last one stands
    /// (`enforced-queue`): under `enforced-mix` every second turn does.
    queues: bool,
    /// Whether this turn asks its request while the last one stands.
    asks_first: bool,
    /// The prompts and the number of tenants that the requests of a queue
    /// take turns among (`--sizes`, `--tenants`), and the
    /// priorities they state among (`--queues`): no prompt and 0 where the
    /// run states none of them, and every request is the plain one.
    among: (&'static [admitted::Cut], (u64, &'static [i32])),
    /// The prompt, tenant and priority of this turn's request.
    stated: (Option<&'static admitted::Cut>, u64, i32),
    waits: Runtime,
    /// Whether the caller reads the clock around each call of the engine.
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

    /// The clock where the caller reads it around a call.
    fn read(&self) -> Option<Instant> {
        self.timed.then(Instant::now)
    }

    /// The nanoseconds since `read`, where the clock was read.
    fn since(read: Option<Instant>) -> Option<u64> {
        read.map(|read| read.elapsed().as_nanos() as u64)
    }

    /// Whether every request is the plain one: the run states no sizes,
    /// no tenants and no queues.
    const fn plain(&self) -> bool {
        self.among.0.is_empty() && self.among.1 .0 == 0 && self.among.1 .1.is_empty()
    }

    /// This turn's request by the one call, with the ticket it waited on:
    /// the plain one, or the one of the prompt, the tenant and the
    /// priority that the turn states.
    fn asked(&self, ticket: Option<Ticket>) -> Result<Placement<'h>, Unplaced> {
        if self.plain() {
            admitted::asked(self.host, ticket)
        } else {
            admitted::asked_of(self.host, ticket, self.stated)
        }
    }

    /// One turn. Under `enforced-mix` every second turn ends the last
    /// request first, so its request is placed where no ticket waits.
    /// Every other turn, and each one under `enforced-queue`, asks its
    /// request while the last stands: where each caller keeps one, or the
    /// load limit holds fewer than the callers, the request takes a
    /// ticket. The caller then ends its last request and wakes the order
    /// ([`Self::wake`]), waits for its own ticket's turn and is placed
    /// again with it. Where the run states sizes, tenants or queues, the
    /// turn's request states the prompt, the tenant and the priority that
    /// `seed` names, each time it is asked.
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
                // The wait is the host's: no call of the engine, and in no
                // span of a kind.
                match self.waits.block_on(host.engine.turn(ticket)) {
                    Turn::Now => self.taken_up(ticket),
                    _ => self.kinds.waited += 1,
                }
            }
            Err(other) => panic!("a request of the mix is placed or takes a ticket: {other:?}"),
        }
    }

    /// Wakes the order behind an end, by the engine's own event. An end
    /// turns no ticket: a turn comes at a load report, at the upkeep's pass
    /// or where a ticket leaves. So a second request takes a ticket behind
    /// the caller's own, and the caller gives that one up, as a host does
    /// whose client left. Where the caller's own ticket has its turn by
    /// then, the second request may be placed: it ends at once.
    /// The second states the lowest priority (`--queues`), so it passes
    /// no waiting ticket.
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

    /// The request placed again with `ticket`, whose turn came. A ticket
    /// that is on file no more makes it a new arrival, which may take a
    /// ticket of its own: the caller gives that one up.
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

    /// Ends the caller's last request ahead of its send, which frees its
    /// part of the load limit and wakes no order.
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

    /// Ends the caller's last request and wakes the order: the room it
    /// frees goes to a ticket that waits.
    fn hand_on(&mut self) {
        self.end();
        self.wake();
    }
}

impl Own for Mixed<'_> {
    fn warmed(&mut self) {
        // A caller of `enforced-queue` stands at the start with no request:
        // one kept there would keep the other callers' tickets from their
        // turns, to the end of their wait.
        if self.queues {
            self.hand_on();
        }
        self.kinds = Kinds::default();
    }

    fn rest(mut self) -> Option<Kinds> {
        // Behind the stretch: the last end is in no span, and under
        // `enforced-queue` the wake behind it is in no count.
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

/// What a stretch's callers say of it, added up.
#[derive(Default)]
struct Told {
    /// The turns made behind the start.
    turns: u64,
    /// How many of them a worker took.
    placed: u64,
    /// The callers' own stretches, in nanoseconds.
    nanos: u64,
    allocations: u64,
    /// Each caller's turns a second of its own stretch.
    per_second: f64,
    /// The span of each turn, where the stretch read the clock.
    spans: Spans,
    kinds: Option<Kinds>,
}

impl Told {
    /// Adds what another caller says.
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

/// One caller's turns by `turn`: its first untimed and uncounted, then,
/// behind the start every caller waits at, its turns until the deadline.
/// Under `EACH` it reads the clock behind every turn and counts the span
/// since its last read.
fn one<const EACH: bool, O: Own>(
    caller: u64,
    (start, done): (&Barrier, &AtomicBool),
    mut own: O,
    turn: &impl Fn(&mut O, u64) -> Option<u32>,
) -> Told {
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

/// One stretch of the run: every caller's turns by `turn`, from one start
/// to one deadline, `run.seconds` behind it. Each caller makes what it
/// keeps between its turns by `own`, on its own thread.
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

/// The middle of what the clock's read takes: the span between two reads
/// around a turn that does nothing, on the run's first thread.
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

/// The run's two stretches by the clock and its one line. A caller's turn
/// is `decide`, or under `enforced-mix` and `enforced-queue` the mix's own.
pub(super) fn measured<'h>(
    run: &Run,
    host: &'h Host,
    decide: &(impl Fn(u64) -> Option<u32> + Sync),
) {
    let clock = clock_span();
    let (rate, times) = if run.ticketed.by_many() {
        // A turn of the mix counts whatever its end: the line says by kind
        // how many were placed, and how many tickets ran out of their wait.
        let turn = |own: &mut Mixed<'h>, seed: u64| {
            own.turn(seed);
            Some(0)
        };
        let queues = run.ticketed == Ticketed::Queue;
        // What the requests of a queue take turns among. A run of the mix
        // states no sizes and no tenants: its switch checks refuse both.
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
    // The mix says its turns by kind, of the stretch that read no clock,
    // and the spans of the engine's calls by kind, of the one that did.
    if let (Some(counted), Some(timed)) = (&rate.kinds, &times.kinds) {
        print!(
            " passed={} issued={} left={} turned={} waited={}",
            counted.passed, counted.issued, counted.left, counted.turned, counted.waited
        );
        // The turns taken up a second, apart from the decisions' rate, which
        // counts each pass too: the turned share of that rate.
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

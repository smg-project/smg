use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    sync::atomic::AtomicU64,
    time::{Duration, Instant},
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        framework::admission::edges::tests::logged,
        in_process::{request::Ticket, WorkerLists},
        PlaceRequest,
    },
    store::GatewayId,
    tracking::lease::{LeaseId, ReleaseReason},
};

mod aged;
mod bands;
mod best_fit;
mod earlier_lead;
mod estimate;
mod exits;
mod gateways;
mod host_calls;
mod leader_terms;
mod new_leader_full;
mod order;
mod pass;
mod prune;
mod put_out;
mod queues;
mod smallest_first;
mod tenants;
mod ticket_ends;
mod turned;

const ADMISSION: &str = "batch";
const MODEL: &str = "model-a";

const TERMS: Terms = Terms {
    queue_timeout: Duration::from_secs(10),
    queue_size: 3,
    retry_after: (2, 5),
};

const PART: Part = Part {
    tokens: 8,
    uncached: 0,
    output: 0,
};

impl Turned {
    #[cfg(feature = "controller")]
    pub(crate) fn current_wake(&self) -> Arc<Notify> {
        self.wake()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn tell(&self, id: u64) {
        self.list((Instant::now(), Reverse(0), id));
        self.wake().notify_one();
    }

    pub(crate) fn take(&self) -> Vec<u64> {
        self.take_unless(|| false).unwrap_or_default()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn tell_named(&self, lease: u64) -> bool {
        let took = self.name(lease);
        if took {
            self.wake().notify_one();
        }
        took
    }

    #[cfg(feature = "controller")]
    pub(crate) fn lock_named(&self) -> MutexGuard<'_, VecDeque<u64>> {
        self.named.lock()
    }
}

#[cfg(feature = "controller")]
impl InProcess {
    pub(crate) fn tickets_file_is_locked(&self) -> bool {
        self.tickets.file.0.try_lock().is_none()
    }
}

#[cfg(feature = "follower")]
impl Waiter {
    pub(crate) fn for_test(deadline: Instant) -> Arc<Self> {
        Arc::new(Self {
            end: AtomicU32::new(0),
            wake: Notify::new(),
            deadline,
            seed: 0,
            terms: TERMS,
            taken: AtomicBool::new(false),
        })
    }
}

impl Tickets {
    pub(in crate::engine::in_process) fn file_locked(&self) -> bool {
        self.file.0.is_locked()
    }
}

fn wake(tickets: &Tickets, admission: &str, model: &str, room: &dyn Room, now: Instant) {
    let mut file = tickets.file.lock();
    let lent = file.under;
    let passes = room.entries().passes();
    file.wake(admission, model, room, passes, lent, now);
}

pub(in crate::engine::in_process) fn take_wake(notify: &Notify) -> bool {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Waker},
    };

    let mut cx = Context::from_waker(Waker::noop());
    pin!(notify.notified()).poll(&mut cx).is_ready()
}

impl Tickets {
    pub(crate) fn turned_for(&self, id: u64, model: &str, pools: u8) -> bool {
        self.turned_under(id, model, pools).is_some()
    }

    pub(crate) fn turned_under(&self, id: u64, model: &str, pools: u8) -> Option<u64> {
        self.turned_charged(id, "", model, pools)
            .map(|(under, ..)| under)
    }

    pub(crate) fn file_is_locked(&self) -> bool {
        self.file.0.is_locked()
    }

    pub(crate) fn turn_is_aged(&self, id: u64) -> Option<bool> {
        match self.file.lock().tickets.get(&id)?.stands {
            Stands::Turned(_, TurnBooking::Aged(_)) => Some(true),
            Stands::Turned(_, TurnBooking::Room(_)) => Some(false),
            _ => None,
        }
    }
}

thread_local! {
    /// A case's step, run once where this thread's request reaches the file's lock.
    static AT_THE_FILE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// A case's step, run once at entry to `LeftCleanup::drop`'s `room.unbook`.
    static AT_THE_LEFT_CLEANUP_UNBOOK: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// Runs before a deferred seek reacquires the ticket lock.
    static AT_THE_SEEK_DEFERRED: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// Runs once on entry to `Tickets::wake_one`, before acquiring `self.file`.
    static AT_THE_WAKE_ONE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(super) fn run_at_the_file() {
    if let Some(step) = AT_THE_FILE.with(RefCell::take) {
        step();
    }
}

pub(in crate::engine::in_process) fn at_the_file(step: impl FnOnce() + 'static) {
    AT_THE_FILE.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn run_at_the_left_cleanup_unbook() {
    if let Some(step) = AT_THE_LEFT_CLEANUP_UNBOOK.with(RefCell::take) {
        step();
    }
}

pub(in crate::engine::in_process) fn at_the_left_cleanup_unbook(step: impl FnOnce() + 'static) {
    AT_THE_LEFT_CLEANUP_UNBOOK.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn run_at_the_seek_deferred() {
    if let Some(step) = AT_THE_SEEK_DEFERRED.with(RefCell::take) {
        step();
    }
}

pub(in crate::engine::in_process) fn at_the_seek_deferred(step: impl FnOnce() + 'static) {
    AT_THE_SEEK_DEFERRED.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn run_at_the_wake_one() {
    if let Some(step) = AT_THE_WAKE_ONE.with(RefCell::take) {
        step();
    }
}

pub(in crate::engine::in_process) fn at_the_wake_one(step: impl FnOnce() + 'static) {
    AT_THE_WAKE_ONE.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

static ROOMS: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
struct Pool {
    free: Cell<u32>,
    booked: Cell<u32>,
    by_tokens: Cell<bool>,
    largest: Cell<u32>,
    looks: Cell<u32>,
    measures: Cell<usize>,
    blind: Cell<bool>,
    loses: Cell<u32>,
    unstaffed: Cell<bool>,
    unlisted: Cell<bool>,
    waits: Cell<bool>,
    floor: i32,
    top: i32,
    terms: Terms,
    entries: BandEntries,
    number: u64,
    ended: RefCell<Vec<(i32, TicketEnd, Duration)>>,
    seekers: RefCell<Vec<i32>>,
    /// Of each seeker, whether its look said that it is starved.
    aged: RefCell<Vec<bool>>,
    turns: RefCell<Vec<i32>>,
    carried: RefCell<Vec<Carried>>,
    sought: Cell<(bool, bool)>,
    /// Whether an unbook hold or stale refresh is active on this mock room.
    unbooking: Cell<bool>,
}

impl Pool {
    fn with_room(free: u32) -> Self {
        Self {
            seekers: RefCell::default(),
            aged: RefCell::default(),
            turns: RefCell::default(),
            carried: RefCell::default(),
            sought: Cell::new((true, true)),
            unbooking: Cell::new(false),
            free: Cell::new(free),
            booked: Cell::new(0),
            by_tokens: Cell::new(false),
            largest: Cell::new(u32::MAX),
            looks: Cell::new(0),
            measures: Cell::new(0),
            blind: Cell::new(false),
            loses: Cell::new(0),
            unstaffed: Cell::new(false),
            unlisted: Cell::new(false),
            waits: Cell::new(false),
            floor: i32::MIN,
            top: -1,
            terms: TERMS,
            entries: BandEntries::NONE,
            number: ROOMS.fetch_add(1, Ordering::Relaxed) + 1,
            ended: RefCell::default(),
        }
    }

    fn asks(&self, part: Part) -> u32 {
        if self.by_tokens.get() {
            part.tokens
        } else {
            1
        }
    }

    fn fits(&self, part: Part, band: Option<i32>) -> bool {
        let level = band.map_or(0, |band| self.entries.level_of(band));
        let ceiling = self.entries.ceiling_of(level, f64::from(self.free.get()));
        let room = if self.by_tokens.get() {
            f64::from(self.booked.get() + part.tokens) <= ceiling
        } else {
            f64::from(self.booked.get()) < ceiling
        };
        room && part.tokens <= self.largest.get()
    }
}

impl Room for Pool {
    fn holds(&self, band: i32) -> bool {
        (self.floor..=self.top).contains(&band)
    }

    fn book(&self, part: Part, _: u8, band: Option<i32>) -> bool {
        if self.loses.get() != 0 {
            self.loses.set(self.loses.get() - 1);
            return false;
        }
        let fits = self.fits(part, band);
        if fits {
            self.booked.set(self.booked.get() + self.asks(part));
        }
        fits
    }

    fn candidate(&self, part: Part, _: u8, band: i32) -> bool {
        if self.blind.get() {
            return false;
        }
        self.looks.set(self.looks.get() + 1);
        self.fits(part, Some(band))
    }

    fn turn_stands(&self, _: Part, _: u8, band: Option<i32>) -> bool {
        let level = band.map_or(0, |band| self.entries.level_of(band));
        let ceiling = self.entries.ceiling_of(level, f64::from(self.free.get()));
        !self.unbooking.get() && f64::from(self.booked.get()) <= ceiling
    }

    /// An arrival that passes puts its part on its worker at its pick; the room's one load limit
    /// holds the part from here, as it holds a turn's.
    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        self.book(part, pools, Some(band))
    }

    /// The room's one load limit: its ceiling for the band less what is
    /// booked, in requests or in tokens, as the load limit counts.
    fn measure(&self, band: i32) -> Measure {
        self.measures.set(self.measures.get() + 1);
        let level = self.entries.level_of(band);
        let ceiling = self.entries.ceiling_of(level, f64::from(self.free.get()));
        let by_tokens = self.by_tokens.get();
        Measure {
            room: ceiling - f64::from(self.booked.get()),
            whole: ceiling,
            request: if by_tokens { 0.0 } else { 1.0 },
            token: if by_tokens { 1.0 } else { 0.0 },
            uncached: 0.0,
            pool: 1,
            ..Measure::NONE
        }
    }

    fn unbook(&self, part: Part, _: u8) {
        self.booked.set(self.booked.get() - self.asks(part));
    }

    fn unbooking_closed(&self) -> bool {
        self.unbooking.get()
    }

    fn unstaffed(&self) -> bool {
        self.unstaffed.get()
    }

    fn unlisted(&self) -> bool {
        self.unlisted.replace(false)
    }

    fn number(&self) -> u64 {
        self.number
    }

    fn waits(&self, any: bool) {
        self.waits.set(any);
    }

    fn terms(&self) -> Terms {
        self.terms
    }

    fn entries(&self) -> &BandEntries {
        &self.entries
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        self.ended.borrow_mut().push((band, end, waited));
    }

    fn put_out_checked(&self, _: Part, _: u8, (band, aged): (i32, bool), _: bool) -> PutOut {
        if self.unbooking.get() {
            return PutOut::Deferred;
        }
        self.seekers.borrow_mut().push(band);
        self.aged.borrow_mut().push(aged);
        PutOut::None
    }

    fn sought(&self, _: i32) -> (bool, bool) {
        self.sought.get()
    }

    fn took_turn(&self, _: Part, _: u8, band: i32, carried: Carried) {
        self.turns.borrow_mut().push(band);
        self.carried.borrow_mut().push(carried);
    }

    fn owing(&self) -> Option<&LoadLimits> {
        None
    }
}

fn ended(pool: &Pool) -> Vec<(i32, TicketEnd, Duration)> {
    pool.ended.borrow().clone()
}

type ByName = Vec<(String, i32, TicketEnd, Duration)>;

#[derive(Debug, Default)]
struct Spec(
    HashMap<(&'static str, &'static str), Pool>,
    u64,
    RefCell<ByName>,
);

impl Spec {
    fn of(free: u32) -> Self {
        Self::default().with(ADMISSION, MODEL, Pool::with_room(free))
    }

    fn later(mut self) -> Self {
        self.1 += 1;
        self
    }

    fn under(mut self, engine: &InProcess) -> Self {
        self.1 = engine.tickets.file.lock().under;
        self
    }

    fn with(mut self, admission: &'static str, model: &'static str, pool: Pool) -> Self {
        self.0.insert((admission, model), pool);
        self
    }

    fn pool(&self) -> &Pool {
        &self.0[&(ADMISSION, MODEL)]
    }
}

impl Rooms for Spec {
    type Room<'a> = &'a Pool;

    fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<&'a Pool> {
        let found = self
            .0
            .iter()
            .find(|((a, m), _)| *a == admission && *m == model);
        found.map(|(_, pool)| pool)
    }

    fn number(&self) -> u64 {
        self.1
    }

    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
        let told = (admission.to_owned(), band, end, waited);
        self.2.borrow_mut().push(told);
    }
}

fn by_name(spec: &Spec) -> ByName {
    let mut told = spec.2.borrow().clone();
    told.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
    told
}

fn asked(band: i32, seed: u64) -> Asked<'static> {
    Asked {
        admission: ADMISSION,
        model: MODEL,
        band,
        part: PART,
        pools: 1,
        seed,
        tenant: 0,
        ticket: None,
        wait_left: None,
        minted_under: LeaseId::OWN,
        holds: true,
        gateway: GatewayId::LOCAL,
        held_tokens: 0,
    }
}

fn held(admitted: Admitted) -> u64 {
    match admitted {
        Admitted::Held { id, .. } => id,
        other => panic!("no ticket: {other:?}"),
    }
}

/// How the wait of `id` stands, with no timer run.
fn stands(tickets: &Tickets, id: u64) -> Option<Wait> {
    tickets.waiter(id).and_then(|waiter| waiter.read())
}

#[test]
fn a_request_passes_where_it_fits_and_takes_a_ticket_where_it_does_not() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(1), Instant::now());
    let passed = tickets.admit(&asked(-100, 1), spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    assert_eq!(spec.pool().booked.get(), 1);
    assert!(!spec.pool().waits.get());

    let second = tickets.admit(&asked(-100, 2), spec.pool(), &spec, now);
    let Admitted::Held {
        id,
        max_wait_micros,
        filed: true,
    } = second
    else {
        panic!("{second:?}");
    };
    assert_eq!(max_wait_micros, 10_000_000);
    assert_ne!(id & LeaseId::OWN, 0);
    assert!(spec.pool().waits.get());
    assert_eq!(
        spec.pool().booked.get(),
        1,
        "a waiting ticket books nothing"
    );
    assert_eq!(stands(&tickets, id), None);
}

#[test]
fn the_higher_band_goes_first_then_the_earlier_arrival() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    let later = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    for (turn, first) in [high, later, low].into_iter().enumerate() {
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, first), None, "turn {turn}: no room yet");
        spec.pool().free.set(spec.pool().free.get() + 1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, first), Some(Wait::Now), "turn {turn}");
        let booked = u32::try_from(turn).expect("small") + 1;
        assert_eq!(spec.pool().booked.get(), booked, "a turn books at once");
    }
    assert!(!spec.pool().waits.get(), "the order is empty");
}

#[test]
fn a_new_arrival_passes_no_ticket_ahead_of_it() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let waiting = held(tickets.admit(&asked(-50, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);

    let same = tickets.admit(&asked(-50, 2), spec.pool(), &spec, now);
    assert!(matches!(same, Admitted::Held { .. }), "{same:?}");
    let lower = tickets.admit(&asked(-100, 3), spec.pool(), &spec, now);
    assert!(matches!(lower, Admitted::Held { .. }), "{lower:?}");
    let higher = tickets.admit(&asked(-10, 4), spec.pool(), &spec, now);
    assert_eq!(
        higher,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    assert!(spec.pool().waits.get(), "tickets still wait");
    assert_eq!(stands(&tickets, waiting), None);
}

#[test]
fn a_full_hold_refuses_a_new_ticket_and_puts_none_out() {
    let other = "model-b";
    let spec = Spec::of(0).with(ADMISSION, other, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let elsewhere = Asked {
        model: other,
        ..asked(-100, 3)
    };
    let room = spec
        .room(ADMISSION, other, 1)
        .expect("the other model's room");
    held(tickets.admit(&elsewhere, room, &spec, now));

    for seed in 0..8 {
        let full = tickets.admit(&asked(-1, seed), spec.pool(), &spec, now);
        let hint = 2 + u16::try_from(seed % 4).expect("small");
        assert_eq!(
            full,
            Admitted::Full {
                retry_after_secs: hint,
                band_alone: false,
                returned: false,
            }
        );
    }
    assert_eq!(stands(&tickets, first), None, "no ticket was put out");
}

#[test]
fn a_ticket_that_still_waits_is_answered_again_with_the_wait_it_has_left() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let later = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let again = |ticket, at| {
        let stated = Asked {
            ticket: Some(ticket),
            ..asked(-100, 1)
        };
        tickets.admit(&stated, spec.pool(), &spec, at)
    };

    let answered = again(first, now + Duration::from_secs(4));
    let waits = Admitted::Held {
        id: first,
        max_wait_micros: 6_000_000,
        filed: false,
    };
    assert_eq!(answered, waits, "the same ticket, six seconds on");
    let third = tickets.admit(&asked(-100, 3), spec.pool(), &spec, now);
    assert!(
        matches!(third, Admitted::Held { .. }),
        "two tickets under a cap of three: {third:?}"
    );
    let spent = Admitted::Held {
        id: later,
        max_wait_micros: 0,
        filed: false,
    };
    assert_eq!(again(later, now + Duration::from_secs(11)), spent);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "its place");
    assert_eq!(stands(&tickets, later), None);
}

#[test]
fn a_waiting_ticket_stated_under_another_model_is_given_up() {
    let other = "model-b";
    let spec = Spec::of(0).with(ADMISSION, other, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let elsewhere = Asked {
        model: other,
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let room = spec
        .room(ADMISSION, other, 1)
        .expect("the other model's room");
    let anew = held(tickets.admit(&elsewhere, room, &spec, now));
    assert_ne!(anew, first, "a ticket of its own model");
    assert!(tickets.waiter(first).is_none(), "the ticket left the file");

    spec.pool().free.set(1);
    let fits = tickets.admit(&asked(-100, 2), spec.pool(), &spec, now);
    let passes = Admitted::Arrived {
        booked: Some((PART, 1)),
        returned: false,
        listable: true,
    };
    assert_eq!(fits, passes, "no ticket stands ahead in its order");
}

#[test]
fn a_host_that_holds_no_request_is_refused_where_it_would_take_a_ticket() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(1), Instant::now());
    let unheld = |seed| Asked {
        holds: false,
        ..asked(-100, seed)
    };
    let fits = tickets.admit(&unheld(1), spec.pool(), &spec, now);
    assert_eq!(
        fits,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    let refused = tickets.admit(&unheld(2), spec.pool(), &spec, now);
    assert_eq!(
        refused,
        Admitted::Full {
            retry_after_secs: 4,
            band_alone: false,
            returned: false,
        }
    );
    assert!(!spec.pool().waits.get(), "no ticket waits");
    assert!(tickets.file.lock().tickets.is_empty());

    let waiting = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    let behind = tickets.admit(&unheld(5), spec.pool(), &spec, now);
    assert_eq!(
        behind,
        Admitted::Full {
            retry_after_secs: 3,
            band_alone: false,
            returned: false,
        }
    );
    assert!(spec.pool().waits.get(), "the one ticket still waits");
    assert_eq!(tickets.file.lock().tickets.len(), 1);
    assert_eq!(stands(&tickets, waiting), None);
}

#[test]
fn a_request_at_its_turn_passes_on_the_turns_booking() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let early = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    let again = tickets.admit(&early, spec.pool(), &spec, now);
    assert!(matches!(again, Admitted::Held { .. }), "{again:?}");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().booked.get(), 1);
    let larger = Asked {
        part: Part {
            tokens: 800,
            uncached: 0,
            output: 0,
        },
        ..early
    };
    let turned = tickets.admit(&larger, spec.pool(), &spec, now);
    assert_eq!(
        turned,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(
        spec.pool().booked.get(),
        1,
        "the turn's booking, not a second"
    );
    assert!(tickets.waiter(id).is_none(), "the ticket left the file");
}

#[test]
fn a_second_ticket_waits_no_longer_than_the_wait_its_request_has_left() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let again = |left| Asked {
        ticket: Some(7),
        wait_left: Some(left),
        ..asked(-100, 1)
    };
    let waits = |left| match tickets.admit(&again(left), spec.pool(), &spec, now) {
        Admitted::Held {
            id,
            max_wait_micros,
            ..
        } => (id, max_wait_micros),
        other => panic!("no ticket: {other:?}"),
    };
    assert_eq!(waits(Duration::from_secs(4)).1, 4_000_000);
    assert_eq!(
        waits(Duration::from_secs(60)).1,
        10_000_000,
        "the admission's"
    );
    let (spent, none_left) = waits(Duration::ZERO);
    assert_eq!(none_left, 0);
    tickets.sweep(&spec, now + DISPATCH_TTL);
    assert!(tickets.waiter(spent).is_none());
}

#[test]
fn a_turn_nobody_takes_up_ends_at_the_dispatch_deadline() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let next = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));

    tickets.sweep(&spec, now + DISPATCH_TTL - Duration::from_millis(1));
    assert!(tickets.waiter(first).is_some(), "inside the deadline");
    assert_eq!(stands(&tickets, next), None);

    tickets.sweep(&spec, now + DISPATCH_TTL);
    assert!(tickets.waiter(first).is_none(), "abandoned");
    assert_eq!(stands(&tickets, next), Some(Wait::Now));
    assert_eq!(
        spec.pool().booked.get(),
        1,
        "one booking: the next ticket's"
    );
}

#[test]
fn a_ticket_given_up_leaves_the_file_and_wakes_its_order() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let third = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    tickets.give_up(second, &spec, now);
    assert!(tickets.waiter(second).is_none());
    let fourth = tickets.admit(&asked(-100, 4), spec.pool(), &spec, now);
    assert!(
        matches!(fourth, Admitted::Held { .. }),
        "under the cap again"
    );

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, third), None);
    tickets.give_up(first, &spec, now);
    assert_eq!(stands(&tickets, third), Some(Wait::Now), "the freed room");
    assert_eq!(spec.pool().booked.get(), 1);

    tickets.give_up(first, &spec, now);
    tickets.give_up(7, &spec, now);
    assert_eq!(spec.pool().booked.get(), 1);
}

#[test]
fn the_close_ends_every_waiting_ticket_and_issues_none_behind_it() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(1), Instant::now());
    assert_eq!(
        tickets.admit(&asked(-100, 0), spec.pool(), &spec, now),
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    let turned = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let waiting = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let last = held(tickets.admit(&asked(-100, 7), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);

    assert_eq!(tickets.close(&spec, now), Some(2));
    assert_eq!(stands(&tickets, turned), Some(Wait::Now));
    let closed = |retry_after_secs| Some(Wait::Closed { retry_after_secs });
    assert_eq!(stands(&tickets, waiting), closed(4));
    assert_eq!(stands(&tickets, last), closed(5));
    assert!(!spec.pool().waits.get());

    let refused = tickets.admit(&asked(-100, 9), spec.pool(), &spec, now);
    assert_eq!(
        refused,
        Admitted::Closed {
            retry_after_secs: 3,
            returned: false,
        }
    );
    spec.pool().free.set(3);
    let fits = tickets.admit(&asked(-100, 9), spec.pool(), &spec, now);
    assert_eq!(
        fits,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    assert_eq!(tickets.close(&spec, now), None);
}

#[test]
fn a_pool_with_no_worker_gives_every_ticket_its_turn() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 0);
    let arrival = tickets.admit(&asked(-100, 3), spec.pool(), &spec, now);
    assert_eq!(
        arrival,
        Admitted::Arrived {
            booked: None,
            returned: false,
            listable: true,
        }
    );
}

#[test]
fn one_models_tickets_stop_no_other_models() {
    let other = "model-b";
    let spec = Spec::of(0).with(ADMISSION, other, Pool::with_room(1));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let pressed = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let elsewhere = Asked {
        model: other,
        ..asked(-100, 2)
    };
    let room = spec
        .room(ADMISSION, other, 1)
        .expect("the other model's room");
    assert_eq!(
        tickets.admit(&elsewhere, room, &spec, now),
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    wake(&tickets, ADMISSION, other, room, now);
    assert_eq!(stands(&tickets, pressed), None);
}

#[test]
fn a_ticket_handed_back_under_another_model_is_given_up() {
    let other = "model-b";
    let spec = Spec::of(0).with(ADMISSION, other, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let next = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(
        (stands(&tickets, next), spec.pool().booked.get()),
        (None, 1)
    );

    let elsewhere = Asked {
        model: other,
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let room = spec
        .room(ADMISSION, other, 1)
        .expect("the other model's room");
    let answer = tickets.admit(&elsewhere, room, &spec, now);
    assert!(matches!(answer, Admitted::Held { .. }), "{answer:?}");
    assert!(tickets.waiter(first).is_none(), "the ticket left the file");
    assert_eq!(
        stands(&tickets, next),
        Some(Wait::Now),
        "the room the ticket gave back is the next one's"
    );
    assert_eq!((spec.pool().booked.get(), room.booked.get()), (1, 0));
}

#[test]
fn a_pushed_spec_keeps_a_ticket_by_its_admissions_name() {
    let gone = "nightly";
    let before = Spec::of(1).with(gone, MODEL, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    assert_eq!(
        tickets.admit(&asked(-100, 0), before.pool(), &before, now),
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    let turned = held(tickets.admit(&asked(-10, 1), before.pool(), &before, now));
    let kept = held(tickets.admit(&asked(-20, 2), before.pool(), &before, now));
    let unheld = held(tickets.admit(&asked(-100, 3), before.pool(), &before, now));
    let left = Asked {
        admission: gone,
        ..asked(-100, 4)
    };
    let room = before
        .room(gone, MODEL, 1)
        .expect("the admission that leaves");
    let left = held(tickets.admit(&left, room, &before, now));
    before.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now);
    assert_eq!(stands(&tickets, turned), Some(Wait::Now));

    let after = Spec::default().later().with(
        ADMISSION,
        MODEL,
        Pool {
            floor: -50,
            ..Pool::with_room(0)
        },
    );
    tickets.pushing().applied(&after, now);
    assert_eq!(stands(&tickets, kept), None, "its band is still held");
    assert_eq!(stands(&tickets, unheld), Some(Wait::Now));
    assert_eq!(stands(&tickets, left), Some(Wait::Now));
    assert!(
        after.pool().waits.get(),
        "the later room hears of the ticket kept"
    );
    assert_eq!(after.pool().booked.get(), 0);

    tickets.give_up(turned, &after, now);
    tickets.give_up(unheld, &after, now);
    assert_eq!(after.pool().booked.get(), 0);

    after.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, after.pool(), now);
    assert_eq!(
        stands(&tickets, kept),
        Some(Wait::Now),
        "by the later load limits"
    );
    assert_eq!(after.pool().booked.get(), 1);
}

#[test]
fn a_turns_booking_is_its_own_documents() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let taken = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let given = held(tickets.admit(&asked(-100, 2), before.pool(), &before, now));
    let waits = held(tickets.admit(&asked(-100, 3), before.pool(), &before, now));
    before.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now);
    assert_eq!(before.pool().booked.get(), 2, "two turns, booked there");

    let after = Spec::of(0).later();
    tickets.pushing().applied(&after, now);
    let again = Asked {
        ticket: Some(taken),
        ..asked(-100, 1)
    };
    let answer = tickets.admit(&again, after.pool(), &after, now);
    assert_eq!(answer, Admitted::Passed { booked: None });
    tickets.give_up(given, &after, now);
    assert_eq!(
        after.pool().booked.get(),
        0,
        "nothing ends on the next load limits"
    );
    assert_eq!(
        before.pool().booked.get(),
        2,
        "the load limits that went keep it"
    );

    before.pool().free.set(3);
    tickets.reported(&before, now);
    tickets.sweep(&before, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert_eq!(
        stands(&tickets, waits),
        None,
        "no turn on load limits that went"
    );
    tickets.give_up(waits, &before, now);
    assert!(tickets.waiter(waits).is_some(), "left to the upkeep");
    let late = tickets.admit(&asked(-100, 4), before.pool(), &before, now);
    assert_eq!(late, Admitted::Passed { booked: None });
    assert_eq!(before.pool().booked.get(), 2, "and no part booked");

    tickets.sweep(&after, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert!(tickets.waiter(waits).is_none());
}

#[test]
fn between_two_lists_one_tickets_turn_has_the_next_list_asked() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let third = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    tickets.sweep(&spec, now);
    assert_eq!(stands(&tickets, first), None, "the tickets still wait");

    spec.pool().unlisted.set(true);
    tickets.sweep(&spec, now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, second), None, "one turn a word");
    assert_eq!(spec.pool().booked.get(), 0);
    assert!(spec.pool().waits.get(), "two wait still");
    tickets.reported(&spec, now);
    assert_eq!(stands(&tickets, second), None, "the word was taken");
    let again = Asked {
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, now);
    assert_eq!(answer, Admitted::Passed { booked: None });

    spec.pool().unlisted.set(true);
    tickets.reported(&spec, now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(stands(&tickets, third), None);
}

#[test]
fn a_ticket_past_its_longest_wait_leaves_with_a_hint_of_the_range_in_force() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let late = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let turned = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let unwatched = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    let later = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            terms: Terms {
                retry_after: (30, 30),
                ..TERMS
            },
            ..Pool::with_room(0)
        },
    );
    assert_eq!(tickets.waited(late, &later, now), Waited::Hint(30));
    assert_eq!(
        tickets.waited(late, &later, now),
        Waited::Gone,
        "it left the file"
    );

    later.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, later.pool(), now);
    assert_eq!(
        tickets.waited(turned, &later, now),
        Waited::Gone,
        "its turn came first"
    );
    later.pool().free.set(0);

    let behind = now + TERMS.queue_timeout + DISPATCH_TTL;
    tickets.sweep(&later, behind - Duration::from_millis(1));
    assert!(tickets.waiter(unwatched).is_some());
    tickets.sweep(&later, behind);
    assert!(tickets.waiter(unwatched).is_none());
    assert!(!later.pool().waits.get());
}

#[tokio::test(start_paused = true)]
async fn a_wait_ends_at_its_turn_at_the_close_and_at_its_longest_wait() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let turned = held(tickets.admit(&asked(-10, 1), spec.pool(), &spec, now));
    let closed = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let waiter = |id| tickets.waiter(id).expect("on file");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(waiter(turned).ended().await, Wait::Now);

    let waiting = waiter(closed);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let wait = tokio::spawn(async move { waiting.ended().await });
    tokio::task::yield_now().await;
    assert!(!wait.is_finished(), "nothing ended the wait yet");
    assert_eq!(tickets.close(&spec, now), Some(1));
    let ended = wait.await.expect("the wait's task");
    assert_eq!(
        ended,
        Wait::Closed {
            retry_after_secs: 4
        }
    );

    let fresh = Tickets::default();
    let late = held(fresh.admit(&asked(-100, 3), spec.pool(), &spec, Instant::now()));
    let started = tokio::time::Instant::now();
    let waiter = fresh.waiter(late).expect("on file");
    assert_eq!(waiter.ended().await, Wait::Late);
    let waited = started.elapsed();
    assert!(waited >= TERMS.queue_timeout, "{waited:?}");
    assert!(
        waited < TERMS.queue_timeout + Duration::from_secs(1),
        "{waited:?}"
    );
    assert_eq!(waiter.hint(), 5, "by the terms it was issued under");
}

fn ticket(id: u64) -> Ticket {
    Ticket {
        id,
        max_wait_micros: 0,
    }
}

#[test]
fn a_turned_ticket_is_not_held_again_under_another_admission() {
    let (gone, next) = ("nightly", "daily");
    let before = Spec::default().with(gone, MODEL, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waits = Asked {
        admission: gone,
        ..asked(-100, 1)
    };
    let room = before.room(gone, MODEL, 1).expect("the one that leaves");
    let ticket = held(tickets.admit(&waits, room, &before, now));

    let after = Spec::default()
        .later()
        .with(next, MODEL, Pool::with_room(0));
    tickets.pushing().applied(&after, now);
    assert_eq!(stands(&tickets, ticket), Some(Wait::Now));
    let again = Asked {
        admission: next,
        ticket: Some(ticket),
        ..asked(-100, 1)
    };
    let room = after.room(next, MODEL, 1).expect("the later admission");
    assert_eq!(
        tickets.admit(&again, room, &after, now),
        Admitted::Passed { booked: None },
        "its load limit is full, and the request had its turn"
    );
    assert!(tickets.waiter(ticket).is_none(), "the ticket left the file");
    assert_eq!(room.booked.get(), 0);
    assert_eq!(
        by_name(&after),
        [(gone.to_owned(), -100, TicketEnd::Turn, Duration::ZERO)]
    );
    assert!(ended(room).is_empty());

    let spec = Spec::of(0).with(next, MODEL, Pool::with_room(0));
    let tickets = Tickets::default();
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        (stands(&tickets, first), spec.pool().booked.get()),
        (Some(Wait::Now), 1)
    );
    let moved = Asked {
        admission: next,
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let other = spec.room(next, MODEL, 1).expect("the other admission");
    assert_eq!(
        tickets.admit(&moved, other, &spec, now),
        Admitted::Passed { booked: None }
    );
    assert_eq!(
        stands(&tickets, second),
        Some(Wait::Now),
        "the room the turn gave back is the next ticket's"
    );
    assert_eq!((spec.pool().booked.get(), other.booked.get()), (1, 0));
    assert_eq!(
        ended(spec.pool()),
        [(-100, TicketEnd::Turn, Duration::ZERO)]
    );
    assert!(ended(other).is_empty());
}

#[test]
fn a_turned_ticket_waits_again_when_room_disappeared_before_its_return() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 1);

    spec.pool().free.set(0);
    let again = Asked {
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let returned = tickets.admit(&again, spec.pool(), &spec, now + Duration::from_secs(1));
    assert_eq!(
        returned,
        Admitted::Held {
            id: first,
            max_wait_micros: 9_000_000,
            filed: false,
        },
        "returning turn must wait again under its original id when no worker has room"
    );
    assert_eq!(spec.pool().booked.get(), 0, "stale booking released");
    assert_eq!(stands(&tickets, first), None);
    assert!(spec.pool().waits.get());

    spec.pool().free.set(1);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        now + Duration::from_secs(2),
    );
    assert_eq!(
        stands(&tickets, first),
        Some(Wait::Now),
        "keeps front order"
    );
    assert_eq!(stands(&tickets, second), None);
    assert_eq!(
        tickets.admit(&again, spec.pool(), &spec, now + Duration::from_secs(2)),
        Admitted::Passed {
            booked: Some((PART, 1)),
        }
    );
}

#[test]
fn two_returning_turns_against_one_open_slot_admit_only_one() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().booked.get(), 2);

    spec.pool().free.set(1);
    let ask_first = Asked {
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let ask_second = Asked {
        ticket: Some(second),
        ..asked(-100, 2)
    };
    assert!(matches!(
        tickets.admit(&ask_first, spec.pool(), &spec, now + Duration::from_millis(10)),
        Admitted::Held { id, filed: false, .. } if id == first
    ));
    assert_eq!(spec.pool().booked.get(), 1);
    assert_eq!(
        tickets.admit(
            &ask_second,
            spec.pool(),
            &spec,
            now + Duration::from_millis(10)
        ),
        Admitted::Passed {
            booked: Some((PART, 1)),
        }
    );
}

#[test]
fn stale_low_band_turn_requeues_and_wakes_higher_band_waiter() {
    let entries = BandEntries::default()
        .over([-10, -100])
        .lowering([((-10, -10), 100), ((-100, -100), 50)]);
    let pool = Pool {
        entries,
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());

    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 1);

    spec.pool().free.set(1);
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, high), None);

    let low_again = Asked {
        ticket: Some(low),
        ..asked(-100, 1)
    };
    assert!(matches!(
        tickets.admit(&low_again, spec.pool(), &spec, now + Duration::from_millis(5)),
        Admitted::Held { id, filed: false, .. } if id == low
    ));
    assert_eq!(
        stands(&tickets, high),
        Some(Wait::Now),
        "releasing the low-band turn wakes the waiting higher-band ticket"
    );
    assert_eq!(spec.pool().booked.get(), 1);
}

#[test]
fn give_up_untaken_keeps_requeued_put_back_ticket() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let back = Asked {
        minted_under: PUT_BACK,
        wait_left: Some(Duration::from_secs(5)),
        ..asked(-100, 1)
    };
    let id = held(tickets.admit(&back, spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let waiter = tickets.waiter(id).expect("on file");
    waiter.take();
    drop(waiter);

    spec.pool().free.set(0);
    let again = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    assert!(matches!(
        tickets.admit(&again, spec.pool(), &spec, now + Duration::from_millis(5)),
        Admitted::Held { id: returned, filed: false, .. } if returned == id
    ));
    assert!(tickets.give_up_untaken(id, &spec, now + Duration::from_millis(10)));
    assert!(
        tickets.waiter(id).is_some(),
        "already-taken requeued put-back ticket must not be dropped"
    );
}

#[test]
fn requeued_turn_preserves_order_under_tenant_fair_smallest_first_and_raised_band() {
    use crate::document::spec::QueueOrder;

    let now = Instant::now();
    for order in [QueueOrder::TenantFair, QueueOrder::SmallestFirst] {
        let entry = BandTerms {
            bands: (-100, -100),
            queue_size: 8,
            queue_timeout_ms: 10_000,
            queue_order: order,
            starvation_threshold_ms: 5_000,
            ..Default::default()
        };
        let entries = BandEntries::of([entry]).over([-100]);
        let spec = Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                entries,
                ..Pool::with_room(0)
            },
        );
        let tickets = Tickets::default();
        let a = Asked {
            tenant: 11,
            part: Part {
                tokens: 16,
                uncached: 0,
                output: 0,
            },
            ..asked(-100, 1)
        };
        let b = Asked {
            tenant: 22,
            part: Part {
                tokens: 8,
                uncached: 0,
                output: 0,
            },
            ..asked(-100, 2)
        };
        let id_a = held(tickets.admit(&a, spec.pool(), &spec, now));
        let id_b = held(tickets.admit(&b, spec.pool(), &spec, now + Duration::from_millis(1)));

        spec.pool().free.set(1);
        wake(
            &tickets,
            ADMISSION,
            MODEL,
            spec.pool(),
            now + Duration::from_millis(2),
        );
        let turned = if order == QueueOrder::SmallestFirst {
            assert_eq!(stands(&tickets, id_b), Some(Wait::Now), "{order:?}");
            assert_eq!(stands(&tickets, id_a), None, "{order:?}");
            id_b
        } else {
            assert_eq!(stands(&tickets, id_a), Some(Wait::Now), "{order:?}");
            assert_eq!(stands(&tickets, id_b), None, "{order:?}");
            id_a
        };
        spec.pool().free.set(0);
        let raised = Asked {
            band: -10,
            ticket: Some(turned),
            tenant: if turned == id_b { 22 } else { 11 },
            ..asked(-10, 3)
        };
        assert!(matches!(
            tickets.admit(&raised, spec.pool(), &spec, now + Duration::from_millis(3)),
            Admitted::Held { id, filed: false, .. } if id == turned
        ));
        spec.pool().free.set(1);
        wake(
            &tickets,
            ADMISSION,
            MODEL,
            spec.pool(),
            now + Duration::from_millis(4),
        );
        assert_eq!(
            stands(&tickets, id_b),
            Some(Wait::Now),
            "{order:?}: id_b must win after rejoin"
        );
        assert_eq!(
            stands(&tickets, id_a),
            None,
            "{order:?}: id_a must still wait while free == 1"
        );
    }
}

#[test]
fn requeued_turn_pulls_younger_ahead_ticket_out_of_aside_and_keeps_put_back_out() {
    use crate::document::spec::QueueOrder;

    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let now = Instant::now();
    for order in [QueueOrder::TenantFair, QueueOrder::SmallestFirst] {
        let entry = BandTerms {
            bands: (-100, -100),
            queue_size: 8,
            queue_timeout_ms: 10_000,
            queue_order: order,
            starvation_threshold_ms: 5_000,
            ..Default::default()
        };
        let entries = BandEntries::of([entry]).over([-100]);
        let spec = Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                entries,
                terms: Terms {
                    queue_size: 8,
                    ..TERMS
                },
                ..Pool::with_room(0)
            },
        );
        let tickets = Tickets::default();
        let make = |seed, tenant, tokens, ticket| Asked {
            minted_under: term,
            tenant,
            ticket,
            part: Part {
                tokens,
                uncached: 0,
                output: 0,
            },
            ..asked(-100, seed)
        };
        let id_old = held(tickets.admit(&make(1, 11, 16, None), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, id_old), Some(Wait::Now));

        spec.pool().free.set(0);
        let t1 = now + Duration::from_secs(1);
        let id_y1 = held(tickets.admit(&make(2, 22, 14, Some(older | 1)), spec.pool(), &spec, t1));
        let id_y2 = held(tickets.admit(&make(3, 22, 12, Some(older | 2)), spec.pool(), &spec, t1));
        let id_t3 = held(tickets.admit(&make(4, 33, 4, None), spec.pool(), &spec, t1));

        // Rotate tenant 22 behind tenant 33 so TenantFair would pick id_t3 unless id_y2 leaves.
        if order == QueueOrder::TenantFair {
            spec.pool().free.set(2);
            wake(&tickets, ADMISSION, MODEL, spec.pool(), t1);
            assert_eq!(stands(&tickets, id_y1), Some(Wait::Now));
            let part = Part {
                tokens: 14,
                uncached: 0,
                output: 0,
            };
            assert_eq!(
                tickets.admit(&make(2, 22, 14, Some(id_y1)), spec.pool(), &spec, t1),
                Admitted::Passed {
                    booked: Some((part, 1)),
                }
            );
            spec.pool().unbook(part, 1);
            spec.pool().free.set(0);
        }

        let t2 = now + Duration::from_secs(2);
        assert!(matches!(
            tickets.admit(&make(1, 11, 16, Some(id_old)), spec.pool(), &spec, t2),
            Admitted::Held { id, filed: false, .. } if id == id_old
        ));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), t2);
        let expected_head = if order == QueueOrder::TenantFair {
            id_y2
        } else {
            id_y1
        };
        assert_eq!(
            stands(&tickets, expected_head),
            Some(Wait::Now),
            "{order:?}: younger ticket ahead of older rejoined turn must fall back to FIFO"
        );
        assert_eq!(
            stands(&tickets, id_t3),
            None,
            "{order:?}: id_t3 must not bypass"
        );
    }

    // Put-back ticket rejoining SmallestFirst behind a controller-term ticket must stay out of by_size.
    let entry = BandTerms {
        bands: (-100, -100),
        queue_size: 8,
        queue_timeout_ms: 10_000,
        queue_order: QueueOrder::SmallestFirst,
        starvation_threshold_ms: 5_000,
        ..Default::default()
    };
    let spec = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            entries: BandEntries::of([entry]).over([-100]),
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            ..Pool::with_room(0)
        },
    );
    let tickets = Tickets::default();
    let pb = Asked {
        minted_under: PUT_BACK,
        wait_left: Some(Duration::from_secs(5)),
        part: Part {
            tokens: 4,
            uncached: 0,
            output: 0,
        },
        ..asked(-100, 1)
    };
    let id_pb = held(tickets.admit(&pb, spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, id_pb), Some(Wait::Now));

    spec.pool().free.set(0);
    let ahead = Asked {
        minted_under: term,
        part: Part {
            tokens: 50,
            uncached: 0,
            output: 0,
        },
        ..asked(-100, 2)
    };
    let id_ahead = held(tickets.admit(&ahead, spec.pool(), &spec, now));
    assert!(id_ahead < id_pb);
    assert!(matches!(
        tickets.admit(
            &Asked {
                ticket: Some(id_pb),
                ..asked(-100, 1)
            },
            spec.pool(),
            &spec,
            now + Duration::from_millis(2)
        ),
        Admitted::Held { id, filed: false, .. } if id == id_pb
    ));
    spec.pool().free.set(1);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        now + Duration::from_millis(3),
    );
    assert_eq!(
        stands(&tickets, id_ahead),
        Some(Wait::Now),
        "requeued put-back must stay out of by_size and not overtake earlier term ticket"
    );
    assert_eq!(stands(&tickets, id_pb), None);
}

#[test]
fn requeued_aged_turn_resets_aged_count_before_next_normal_turn() {
    let low_entry = BandTerms {
        bands: (-100, -100),
        queue_size: 4,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 1_000,
        ..Default::default()
    };
    let high_entry = BandTerms {
        bands: (-10, -10),
        queue_size: 4,
        queue_timeout_ms: 10_000,
        ..Default::default()
    };
    let spec = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            entries: BandEntries::of([low_entry, high_entry]).over([-100, -10]),
            ..Pool::with_room(0)
        },
    );
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    let aged_at = now + Duration::from_secs(2);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), aged_at);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(stands(&tickets, high), None);

    spec.pool().free.set(0);
    let low_again = Asked {
        ticket: Some(low),
        ..asked(-100, 1)
    };
    assert!(matches!(
        tickets.admit(&low_again, spec.pool(), &spec, aged_at),
        Admitted::Held { id, filed: false, .. } if id == low
    ));
    assert!(tickets.give_up(high, &spec, aged_at));

    let after = Spec::of(1).later();
    tickets.pushing().applied(&after, aged_at);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(
        tickets.admit(&low_again, after.pool(), &after, aged_at),
        Admitted::Passed {
            booked: Some((PART, 1)),
        }
    );
    assert_eq!(
        ended(after.pool()),
        [(-100, TicketEnd::Turn, Duration::from_secs(2))],
        "requeued aged turn must reset Counts::Aged before a later non-aged turn"
    );
}

#[test]
fn returning_turn_past_deadline_or_on_unstaffed_or_closed_passes_without_reholding() {
    let now = Instant::now();
    let (tickets, spec) = (Tickets::default(), Spec::of(0));
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);
    let again = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    assert_eq!(
        tickets.admit(&again, spec.pool(), &spec, now + TERMS.queue_timeout),
        Admitted::Passed {
            booked: Some((PART, 1)),
        }
    );

    for (admission, unstaffed, holds, close) in [
        (ADMISSION, true, true, false),
        (ADMISSION, false, false, false),
        (ADMISSION, false, true, true),
        ("other", false, true, false),
    ] {
        let (tickets, spec) = (Tickets::default(), Spec::of(0));
        let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        spec.pool().free.set(0);
        spec.pool().unstaffed.set(unstaffed);
        if close {
            tickets.close(&spec, now);
        }
        let again = Asked {
            admission,
            ticket: Some(id),
            holds,
            ..asked(-100, 1)
        };
        assert_eq!(
            tickets.admit(&again, spec.pool(), &spec, now + Duration::from_secs(1)),
            Admitted::Passed {
                booked: Some((PART, 1)),
            }
        );
        if close {
            assert!(tickets.waiting().is_empty(), "closed file must stay empty");
        }
    }
}

#[test]
fn requeuing_stale_turn_enforces_admission_and_band_caps_but_exempts_put_back() {
    let now = Instant::now();

    let spec = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            terms: Terms {
                queue_size: 1,
                ..TERMS
            },
            ..Pool::with_room(0)
        },
    );
    let tickets = Tickets::default();
    let id_a = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);
    let _id_b = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(spec.pool().booked.get(), 1);
    let res = tickets.admit(
        &Asked {
            ticket: Some(id_a),
            ..asked(-100, 1)
        },
        spec.pool(),
        &spec,
        now + Duration::from_millis(5),
    );
    assert!(
        matches!(
            res,
            Admitted::Full {
                band_alone: false,
                returned: true,
                ..
            }
        ),
        "stale turn must be refused when admission queue_size is full: {res:?}"
    );
    assert_eq!(
        spec.pool().booked.get(),
        0,
        "stale booking must be released"
    );
    assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 1)]);

    let low = BandTerms {
        bands: (-100, -100),
        queue_size: 1,
        queue_timeout_ms: 10_000,
        ..Default::default()
    };
    let high = BandTerms {
        bands: (-10, -10),
        queue_size: 3,
        queue_timeout_ms: 10_000,
        ..Default::default()
    };
    let entries = BandEntries::of([low, high]).over([-100, -10]);
    let spec = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            terms: Terms {
                queue_size: 4,
                ..TERMS
            },
            entries,
            ..Pool::with_room(0)
        },
    );
    let tickets = Tickets::default();
    let id_a = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);
    let _id_b = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let res = tickets.admit(
        &Asked {
            ticket: Some(id_a),
            ..asked(-100, 1)
        },
        spec.pool(),
        &spec,
        now + Duration::from_millis(5),
    );
    assert!(
        matches!(
            res,
            Admitted::Full {
                band_alone: true,
                returned: true,
                ..
            }
        ),
        "stale turn must be refused when band cap is full: {res:?}"
    );
    assert_eq!(
        spec.pool().booked.get(),
        0,
        "stale booking must be released"
    );
    assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 1)]);

    let spec = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            terms: Terms {
                queue_size: 1,
                ..TERMS
            },
            ..Pool::with_room(0)
        },
    );
    let tickets = Tickets::default();
    let back = Asked {
        minted_under: PUT_BACK,
        wait_left: Some(Duration::from_secs(5)),
        ..asked(-100, 1)
    };
    let id_back = held(tickets.admit(&back, spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);
    let _id_fill = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let res = tickets.admit(
        &Asked {
            ticket: Some(id_back),
            ..asked(-100, 1)
        },
        spec.pool(),
        &spec,
        now + Duration::from_millis(5),
    );
    assert!(
        matches!(res, Admitted::Held { id, filed: false, .. } if id == id_back),
        "put-back stale turn must stay exempt from queue caps: {res:?}"
    );
    assert_eq!(spec.pool().booked.get(), 0);
    assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 2)]);
}

#[test]
fn returning_sized_turn_waits_past_full_queue_while_new_arrivals_and_aged_turns_shed() {
    let now = Instant::now();
    for order in [QueueOrder::FirstFit, QueueOrder::BestFit] {
        let sized = BandTerms {
            bands: (-100, -100),
            queue_size: 1,
            queue_timeout_ms: 60_000,
            queue_order: order,
            ..Default::default()
        };
        let spec = Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                terms: Terms {
                    queue_size: 1,
                    queue_timeout: Duration::from_secs(60),
                    ..TERMS
                },
                entries: BandEntries::of([sized]).over([-100]),
                ..Pool::with_room(0)
            },
        );
        let tickets = Tickets::default();
        let wake_orders = tickets.orders_wake();
        let id_a = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        spec.pool().free.set(0);
        let id_b = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
        let _ = take_wake(&wake_orders);
        spec.pool().measures.set(0);

        let returned = tickets.admit(
            &Asked {
                ticket: Some(id_a),
                ..asked(-100, 1)
            },
            spec.pool(),
            &spec,
            now + Duration::from_millis(5),
        );
        assert_eq!(
            returned,
            Admitted::Held {
                id: id_a,
                max_wait_micros: 59_995_000,
                filed: false,
            },
            "{order:?}: returning sized turn must wait past full admission cap"
        );
        assert_eq!(spec.pool().booked.get(), 0, "{order:?}: booking released");
        assert!(spec.pool().waits.get(), "{order:?}: WAITS flag stays set");
        assert_eq!(
            spec.pool().measures.get(),
            0,
            "{order:?}: waits_again must defer sized wake off the request path"
        );
        assert!(
            take_wake(&wake_orders),
            "{order:?}: deferred off-path wake must be notified"
        );
        assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 2)]);

        let newcomer = tickets.admit(
            &asked(-100, 3),
            spec.pool(),
            &spec,
            now + Duration::from_millis(6),
        );
        assert!(
            matches!(
                newcomer,
                Admitted::Full {
                    band_alone: false,
                    returned: false,
                    ..
                }
            ),
            "{order:?}: brand-new arrival must still shed while full: {newcomer:?}"
        );

        spec.pool().free.set(1);
        tickets.wake_deferred_orders(&spec, now + Duration::from_millis(10));
        assert_eq!(
            stands(&tickets, id_a),
            Some(Wait::Now),
            "{order:?}: older id_a wakes first"
        );
        assert_eq!(stands(&tickets, id_b), None, "{order:?}: id_b waits on");
        assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 1)]);

        spec.pool().free.set(0);
        let again = tickets.admit(
            &Asked {
                ticket: Some(id_a),
                ..asked(-100, 1)
            },
            spec.pool(),
            &spec,
            now + Duration::from_millis(15),
        );
        assert_eq!(
            again,
            Admitted::Held {
                id: id_a,
                max_wait_micros: 59_985_000,
                filed: false,
            },
            "{order:?}: repeated return must preserve original deadline"
        );
        assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 2)]);
        assert!(tickets.give_up(id_a, &spec, now + Duration::from_millis(20)));
        assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 1)]);
        assert!(matches!(
            tickets.waited(id_b, &spec, now + Duration::from_secs(61)),
            Waited::Hint(_)
        ));
        assert!(
            tickets.waiting().is_empty(),
            "{order:?}: timeout/drop cleanup drains queue"
        );

        let low = BandTerms {
            bands: (-100, -100),
            queue_size: 1,
            queue_timeout_ms: 60_000,
            queue_order: order,
            ..Default::default()
        };
        let high = BandTerms {
            bands: (-10, -10),
            queue_size: 3,
            queue_timeout_ms: 60_000,
            ..Default::default()
        };
        let spec = Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                terms: Terms {
                    queue_size: 4,
                    queue_timeout: Duration::from_secs(60),
                    ..TERMS
                },
                entries: BandEntries::of([low, high]).over([-100, -10]),
                ..Pool::with_room(0)
            },
        );
        let tickets = Tickets::default();
        let id_low_a = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        let id_low_b = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
        spec.pool().free.set(2);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        spec.pool().free.set(0);
        let _id_fill = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
        for (id, seed) in [(id_low_a, 1), (id_low_b, 2)] {
            let band_ret = tickets.admit(
                &Asked {
                    ticket: Some(id),
                    ..asked(-100, seed)
                },
                spec.pool(),
                &spec,
                now + Duration::from_millis(5),
            );
            assert!(
                matches!(band_ret, Admitted::Held { id: got, filed: false, .. } if got == id),
                "{order:?}: returning sized turn must wait past full band cap: {band_ret:?}"
            );
        }
        let band_new = tickets.admit(&asked(-100, 4), spec.pool(), &spec, now);
        assert!(
            matches!(
                band_new,
                Admitted::Full {
                    band_alone: true,
                    returned: false,
                    ..
                }
            ),
            "{order:?}: brand-new arrival in full band must shed band_alone: {band_new:?}"
        );
        let _id_high = held(tickets.admit(&asked(-10, 5), spec.pool(), &spec, now));
        assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 4)]);
        let high_over_cap = tickets.admit(&asked(-10, 6), spec.pool(), &spec, now);
        assert!(
            matches!(
                high_over_cap,
                Admitted::Full {
                    band_alone: false,
                    returned: false,
                    ..
                }
            ),
            "{order:?}: over-cap low returners count toward admission cap: {high_over_cap:?}"
        );
        assert_eq!(
            tickets.close(&spec, now + Duration::from_millis(20)),
            Some(4)
        );
        assert!(tickets.waiting().is_empty());

        let ageing = BandTerms {
            bands: (-100, -100),
            queue_size: 1,
            queue_timeout_ms: 60_000,
            starvation_threshold_ms: 5_000,
            queue_order: order,
            limit_percent: 50,
        };
        let spec = Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                terms: Terms {
                    queue_size: 1,
                    queue_timeout: Duration::from_secs(60),
                    ..TERMS
                },
                entries: BandEntries::of([ageing]).over([-100]),
                ..Pool::with_room(0)
            },
        );
        let tickets = Tickets::default();
        let id_aged = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        let past = now + Duration::from_secs(6);
        spec.pool().booked.set(1);
        spec.pool().free.set(2);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), past);
        assert_eq!(tickets.turn_is_aged(id_aged), Some(true));
        spec.pool().free.set(0);
        let _id_fill = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, past));
        let aged_ret = tickets.admit(
            &Asked {
                ticket: Some(id_aged),
                ..asked(-100, 1)
            },
            spec.pool(),
            &spec,
            past + Duration::from_millis(5),
        );
        assert!(
            matches!(
                aged_ret,
                Admitted::Full {
                    band_alone: false,
                    returned: true,
                    ..
                }
            ),
            "{order:?}: returning aged turn must still respect queue cap: {aged_ret:?}"
        );

        spec.pool().booked.set(0);
        spec.pool().free.set(0);
        let tickets = Tickets::default();
        let id_starved = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        spec.pool().free.set(2);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), past);
        assert_eq!(tickets.turn_is_aged(id_starved), Some(false));
        spec.pool().free.set(0);
        let _id_fill = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, past));
        let starved_ret = tickets.admit(
            &Asked {
                ticket: Some(id_starved),
                ..asked(-100, 1)
            },
            spec.pool(),
            &spec,
            past + Duration::from_millis(5),
        );
        assert!(
            matches!(
                starved_ret,
                Admitted::Held {
                    id,
                    max_wait_micros: 53_995_000,
                    filed: false,
                } if id == id_starved
            ),
            "{order:?}: starved turn booked normally must wait past full cap: {starved_ret:?}"
        );

        let bounded = BandTerms {
            bands: (-100, -100),
            queue_size: 1,
            queue_timeout_ms: 60_000,
            queue_order: order,
            ..Default::default()
        };
        let spec = Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                terms: Terms {
                    queue_size: 1,
                    queue_timeout: Duration::from_secs(60),
                    ..TERMS
                },
                entries: BandEntries::of([bounded]).over([-100]),
                ..Pool::with_room(0)
            },
        );
        let tickets = Tickets::default();
        let t1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        let t2 = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
        spec.pool().free.set(2);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        let _t3 = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
        spec.pool().free.set(0);
        for (id, seed) in [(t1, 1), (t2, 2)] {
            let ret = tickets.admit(
                &Asked {
                    ticket: Some(id),
                    ..asked(-100, seed)
                },
                spec.pool(),
                &spec,
                now + Duration::from_millis(5),
            );
            assert!(matches!(ret, Admitted::Held { id: got, filed: false, .. } if got == id));
        }
        assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 3)]);
        spec.pool().free.set(2);
        tickets.wake_deferred_orders(&spec, now + Duration::from_millis(10));
        assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 1)]);
        let shed = tickets.admit(
            &asked(-100, 4),
            spec.pool(),
            &spec,
            now + Duration::from_millis(11),
        );
        assert!(matches!(
            shed,
            Admitted::Full {
                returned: false,
                ..
            }
        ));
        spec.pool().free.set(0);
        for (id, seed) in [(t1, 1), (t2, 2)] {
            let ret = tickets.admit(
                &Asked {
                    ticket: Some(id),
                    ..asked(-100, seed)
                },
                spec.pool(),
                &spec,
                now + Duration::from_millis(12),
            );
            assert!(matches!(ret, Admitted::Held { id: got, filed: false, .. } if got == id));
        }
        assert_eq!(
            tickets.waiting(),
            vec![(Arc::from(ADMISSION), 3)],
            "{order:?}: repeated return cycles stay bounded at size + W"
        );
    }

    for order in [QueueOrder::SmallestFirst, QueueOrder::TenantFair] {
        let plain_band = BandTerms {
            bands: (-100, -100),
            queue_size: 1,
            queue_timeout_ms: 60_000,
            queue_order: order,
            ..Default::default()
        };
        let spec = Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                terms: Terms {
                    queue_size: 1,
                    queue_timeout: Duration::from_secs(60),
                    ..TERMS
                },
                entries: BandEntries::of([plain_band]).over([-100]),
                ..Pool::with_room(0)
            },
        );
        let tickets = Tickets::default();
        let id_a = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        spec.pool().free.set(0);
        let _id_b = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
        let res = tickets.admit(
            &Asked {
                ticket: Some(id_a),
                ..asked(-100, 1)
            },
            spec.pool(),
            &spec,
            now + Duration::from_millis(5),
        );
        assert!(
            matches!(res, Admitted::Full { returned: true, .. }),
            "{order:?}: non-sized returning turn must still shed at full queue: {res:?}"
        );
    }
}

#[test]
fn deferred_wake_excludes_expired_local_waiters_and_preserves_already_granted_turns() {
    let now = Instant::now();
    let band = BandTerms {
        bands: (-100, -100),
        queue_size: 4,
        queue_timeout_ms: 10,
        starvation_threshold_ms: 8,
        limit_percent: 50,
        queue_order: QueueOrder::BestFit,
    };
    let make_spec = || {
        Spec::default().with(
            ADMISSION,
            MODEL,
            Pool {
                terms: Terms {
                    queue_size: 4,
                    queue_timeout: Duration::from_millis(10),
                    ..TERMS
                },
                entries: BandEntries::of([band]).over([-100]),
                ..Pool::with_room(0)
            },
        )
    };

    let spec = make_spec();
    let tickets = Tickets::default();
    let pre_granted = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&tickets, pre_granted),
        Some(Wait::Now),
        "turn granted before expiry stands"
    );
    assert_eq!(spec.pool().booked.get(), 1);

    let expired_head = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let live_second = held(tickets.admit(
        &asked(-100, 3),
        spec.pool(),
        &spec,
        now + Duration::from_millis(2),
    ));
    let rejected = held(tickets.admit(
        &asked(-100, 4),
        spec.pool(),
        &spec,
        now + Duration::from_millis(7),
    ));
    assert!(tickets.give_up_deferred(rejected, &spec, now + Duration::from_millis(7)));
    assert_eq!(tickets.waiting(), vec![(Arc::from(ADMISSION), 2)]);

    tickets.wake_deferred_orders(&spec, now + Duration::from_millis(11));
    assert_eq!(
        stands(&tickets, expired_head),
        Some(Wait::Expired {
            retry_after_secs: TERMS.hint(2)
        }),
        "deferred wake must mark expired local waiter timed out instead of removing or turning it"
    );
    assert_eq!(
        stands(&tickets, live_second),
        Some(Wait::Now),
        "non-expired local waiter behind expired head must still receive its aged turn"
    );
    assert_eq!(
        stands(&tickets, pre_granted),
        Some(Wait::Now),
        "turn already granted before expiry must stay preserved"
    );
    let waited_count = || {
        spec.pool()
            .ended
            .borrow()
            .iter()
            .filter(|entry| **entry == (-100, TicketEnd::Waited, Duration::from_millis(10)))
            .count()
    };
    assert_eq!(
        waited_count(),
        1,
        "expired local waiter must record TicketEnd::Waited once at its deadline"
    );
    assert!(tickets.waiting().is_empty());
    tickets.sweep(&spec, now + Duration::from_millis(10) + DISPATCH_TTL);
    assert!(
        tickets.waiter(expired_head).is_none(),
        "unconsumed expired local waiter is swept after DISPATCH_TTL"
    );
    assert_eq!(
        waited_count(),
        1,
        "sweeping expired waiter must not double-count"
    );

    let remote_spec = make_spec();
    let remote_tickets = Tickets::default();
    let blocker =
        held(remote_tickets.admit(&asked(-100, 10), remote_spec.pool(), &remote_spec, now));
    remote_spec.pool().free.set(2);
    wake(&remote_tickets, ADMISSION, MODEL, remote_spec.pool(), now);
    assert_eq!(stands(&remote_tickets, blocker), Some(Wait::Now));
    let remote_ticket = held(remote_tickets.admit(
        &Asked {
            gateway: GatewayId(7),
            ..asked(-100, 11)
        },
        remote_spec.pool(),
        &remote_spec,
        now,
    ));
    let rejected_local = held(remote_tickets.admit(
        &asked(-100, 12),
        remote_spec.pool(),
        &remote_spec,
        now + Duration::from_millis(7),
    ));
    assert!(remote_tickets.give_up_deferred(
        rejected_local,
        &remote_spec,
        now + Duration::from_millis(7),
    ));
    remote_tickets.wake_deferred_orders(&remote_spec, now + Duration::from_millis(11));
    assert_eq!(
        stands(&remote_tickets, remote_ticket),
        Some(Wait::Now),
        "remote gateway waiter keeps controller clock-skew grace window"
    );
}

#[test]
fn ordinary_requeue_reuses_cached_room_without_rooms_lookup() {
    struct CountingRooms {
        spec: Spec,
        lookups: Cell<u32>,
    }

    impl Rooms for CountingRooms {
        type Room<'a> = &'a Pool;

        fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<&'a Pool> {
            self.lookups.set(self.lookups.get() + 1);
            self.spec.room(admission, model, pools)
        }

        fn number(&self) -> u64 {
            self.spec.number()
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let (tickets, now) = (Tickets::default(), Instant::now());
    let rooms = CountingRooms {
        spec: Spec::of(0),
        lookups: Cell::new(0),
    };
    let first = held(tickets.admit(&asked(-100, 1), rooms.spec.pool(), &rooms, now));
    let second = held(tickets.admit(&asked(-100, 2), rooms.spec.pool(), &rooms, now));

    rooms.spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, rooms.spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));

    rooms.spec.pool().free.set(0);
    rooms.lookups.set(0);
    let again = Asked {
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let returned = tickets.admit(
        &again,
        rooms.spec.pool(),
        &rooms,
        now + Duration::from_secs(1),
    );
    assert_eq!(
        returned,
        Admitted::Held {
            id: first,
            max_wait_micros: 9_000_000,
            filed: false,
        }
    );
    assert_eq!(
        rooms.lookups.get(),
        0,
        "ordinary requeue must reuse the cached room without calling Rooms::room"
    );
    assert_eq!(rooms.spec.pool().booked.get(), 0);

    rooms.spec.pool().free.set(1);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        rooms.spec.pool(),
        now + Duration::from_secs(2),
    );
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, second), None);
}

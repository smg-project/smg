//! The file of tickets, over rooms a case writes: what a request of a held
//! band is answered, whose turn comes, and how a wait ends.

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
mod put_out;
mod queues;
mod smallest_first;
mod tenants;
mod ticket_ends;
mod turned;

const ADMISSION: &str = "batch";
const MODEL: &str = "model-a";

/// The terms the cases' admissions state: a wait of ten seconds, a cap of
/// three tickets, and a retry hint between two and five seconds.
const TERMS: Terms = Terms {
    queue_timeout: Duration::from_secs(10),
    queue_size: 3,
    retry_after: (2, 5),
};

/// The part the cases' requests state.
const PART: Part = Part {
    tokens: 8,
    uncached: 0,
};

impl Turned {
    /// Lists the number `id` at this instant: the way of a session's
    /// case, for a number that stands for no ticket on file.
    #[cfg(feature = "controller")]
    pub(crate) fn tell(&self, id: u64) {
        self.list((Instant::now(), Reverse(0), id));
    }

    /// [`Self::take_unless`] with no word asked: a case's read of the
    /// list.
    pub(crate) fn take(&self) -> Vec<u64> {
        self.take_unless(|| false).unwrap_or_default()
    }

    /// Names the lease of number `lease` to be put out, and answers whether
    /// the list took the name: the way of a session's case, for a number
    /// that stands for no lease on file.
    #[cfg(feature = "controller")]
    pub(crate) fn tell_named(&self, lease: u64) -> bool {
        self.name(lease)
    }
}

/// Room may have opened in `admission`'s load limits for `model`: a case wakes
/// one order by the file's own call. The engine wakes every order that
/// holds a ticket ([`Tickets::reported`], [`Tickets::sweep`]). It reads
/// the word of the room's entries for the call, as the file's callers do.
fn wake(tickets: &Tickets, admission: &str, model: &str, room: &dyn Room, now: Instant) {
    let mut file = tickets.file.lock();
    let lent = file.under;
    let ages = room.entries().ages();
    file.wake(admission, model, room, ages, lent, now);
}

thread_local! {
    /// A case's step, run once where this thread's request reaches the file's lock.
    static AT_THE_FILE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// A case's step, run once at entry to `LeftCleanup::drop`'s `room.unbook`.
    static AT_THE_LEFT_CLEANUP_UNBOOK: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    /// A case's step, run once when `Tickets::seek_with` enters `PutOut::Deferred`
    /// before acquiring `self.file`.
    static AT_THE_SEEK_DEFERRED: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// Runs and takes away the case's step: [`Tickets::admit`] calls it ahead
/// of the file's lock.
pub(super) fn run_at_the_file() {
    if let Some(step) = AT_THE_FILE.with(RefCell::take) {
        step();
    }
}

/// Runs `step` once, where this thread's next request reaches the file's lock.
pub(in crate::engine::in_process) fn at_the_file(step: impl FnOnce() + 'static) {
    AT_THE_FILE.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

/// Runs and takes away the case's step at entry to `LeftCleanup::drop`'s `room.unbook`.
pub(super) fn run_at_the_left_cleanup_unbook() {
    if let Some(step) = AT_THE_LEFT_CLEANUP_UNBOOK.with(RefCell::take) {
        step();
    }
}

/// Runs `step` once at entry to `LeftCleanup::drop`'s `room.unbook`.
pub(in crate::engine::in_process) fn at_the_left_cleanup_unbook(step: impl FnOnce() + 'static) {
    AT_THE_LEFT_CLEANUP_UNBOOK.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

/// Runs and takes away the case's step on entering `PutOut::Deferred` before `self.file`.
pub(super) fn run_at_the_seek_deferred() {
    if let Some(step) = AT_THE_SEEK_DEFERRED.with(RefCell::take) {
        step();
    }
}

/// Runs `step` once when `Tickets::seek_with` enters `PutOut::Deferred` before `self.file`.
pub(in crate::engine::in_process) fn at_the_seek_deferred(step: impl FnOnce() + 'static) {
    AT_THE_SEEK_DEFERRED.with(|at| *at.borrow_mut() = Some(Box::new(step)));
}

/// The rooms the cases made so far: the next one's number.
static ROOMS: AtomicU64 = AtomicU64::new(0);

/// A room a case writes: one load limit that counts requests, with `free` of
/// them left, held for the bands from `floor` up to `top`. It keeps the ends
/// counted on it, in order, with each request's band, its ticket's end
/// and its wait.
#[derive(Debug)]
struct Pool {
    free: Cell<u32>,
    booked: Cell<u32>,
    /// Whether the load limit counts tokens: `free` and `booked` are then
    /// tokens, and a part asks its own. Requests, but in the cases of an
    /// order that reads a part's size.
    by_tokens: Cell<bool>,
    /// The most tokens a part may state and still fit: every part's, but
    /// in the cases of a ticket that room opens for and that does not fit.
    largest: Cell<u32>,
    /// The looks taken at a part so far ([`Room::candidate`]).
    looks: Cell<u32>,
    /// Whether a look sees no room, whatever fits, and is not counted:
    /// the entry's own order then finds no ticket to give. Not so, but in
    /// the cases of a pass that an order of their own makes.
    blind: Cell<bool>,
    /// How many bookings fail next, whatever fits: the room a look saw
    /// went to another request. None, but in the cases of such a look.
    loses: Cell<u32>,
    unstaffed: Cell<bool>,
    /// The word that no list of the pool stands: taken at its read.
    unlisted: Cell<bool>,
    waits: Cell<bool>,
    floor: i32,
    top: i32,
    terms: Terms,
    /// What the entries of the admission's `bands` say: none, but in the
    /// cases of a band's own words. A band books under the room that the
    /// reserves of the entries over it leave.
    entries: BandEntries,
    number: u64,
    ended: RefCell<Vec<(i32, TicketEnd, Duration)>>,
    /// The arrivals that asked the room to put a request out
    /// ([`Room::put_out`]), each by its band, in their order. The room
    /// puts nobody out: it frees no room by it.
    seekers: RefCell<Vec<i32>>,
    /// The requests that took a turn up and told the room so
    /// ([`Room::took_turn`]), each by its band, in their order.
    turns: RefCell<Vec<i32>>,
    /// The room's two words to an arrival behind its ticket's filing
    /// ([`Room::sought`]): its request may be listed, and a request stands
    /// listed that it may put out. Both yes, but in the cases of one no.
    sought: Cell<(bool, bool)>,
    /// Whether an unbook hold or stale refresh is active on this mock room.
    unbooking: Cell<bool>,
    /// Whether `begin_unbook_hold` engages an unbook hold on this mock room.
    holds_unbook: Cell<bool>,
}

impl Pool {
    fn with_room(free: u32) -> Self {
        Self {
            seekers: RefCell::default(),
            turns: RefCell::default(),
            sought: Cell::new((true, true)),
            unbooking: Cell::new(false),
            holds_unbook: Cell::new(false),
            free: Cell::new(free),
            booked: Cell::new(0),
            by_tokens: Cell::new(false),
            largest: Cell::new(u32::MAX),
            looks: Cell::new(0),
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

    /// What `part` asks of the load limit: one request, or its tokens
    /// where the load limit counts tokens.
    fn asks(&self, part: Part) -> u32 {
        if self.by_tokens.get() {
            part.tokens
        } else {
            1
        }
    }

    /// Whether a part of `band` fits now: under the band's own ceiling,
    /// the room less the reserves of the entries over the band, and no
    /// larger than the largest part the room takes. A load limit that
    /// counts tokens holds the part's own beside what is booked.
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

    /// An arrival that passes puts its part on its worker at its pick: the
    /// room's one load limit holds the part from here, as it holds a
    /// turn's.
    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        self.book(part, pools, Some(band))
    }

    fn claim_turn(&self, _: u8, band: Option<i32>) -> bool {
        if self.unstaffed.get() {
            return true;
        }
        let level = band.map_or(0, |band| self.entries.level_of(band));
        !self.unbooking.get() && self.entries.ceiling_of(level, f64::from(self.free.get())) > 0.0
    }

    /// The room's one load limit: its ceiling for the band less what is
    /// booked, in requests or in tokens, as the load limit counts.
    fn measure(&self, band: i32) -> Measure {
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
        }
    }

    fn unbook(&self, part: Part, _: u8) {
        self.booked.set(self.booked.get() - self.asks(part));
    }

    fn begin_unbook_hold(&self) -> bool {
        if !self.holds_unbook.get() {
            return false;
        }
        self.unbooking.set(true);
        true
    }

    fn end_unbook_hold(&self) {
        self.unbooking.set(false);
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

    /// Each stated entry is a queue, and every other band a queue of its own.
    fn entries(&self) -> &BandEntries {
        &self.entries
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        self.ended.borrow_mut().push((band, end, waited));
    }

    fn put_out(&self, _: Part, _: u8, band: i32) -> bool {
        self.seekers.borrow_mut().push(band);
        false
    }

    fn put_out_checked(&self, _: Part, _: u8, band: i32) -> PutOut {
        if self.unbooking.get() {
            return PutOut::Deferred;
        }
        self.seekers.borrow_mut().push(band);
        PutOut::None
    }

    fn sought(&self, _: i32) -> (bool, bool) {
        self.sought.get()
    }

    fn took_turn(&self, _: Part, _: u8, band: i32, _: Carried) {
        self.turns.borrow_mut().push(band);
    }

    fn owing(&self) -> Option<&LoadLimits> {
        None
    }
}

/// The ends counted on `pool`, in their order.
fn ended(pool: &Pool) -> Vec<(i32, TicketEnd, Duration)> {
    pool.ended.borrow().clone()
}

/// The ends a document counted under a name, for tickets it holds no
/// more, each with its admission, its request's band, its end and its wait.
type ByName = Vec<(String, i32, TicketEnd, Duration)>;

/// A document a case writes: its rooms by admission and model, its
/// number, and the ends it counted under a name ([`Rooms::unheld`]). It
/// counts under every name it is told: whether an admission of the name
/// is on is the engine's to say.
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

    /// The spec as the document behind the cases' first: a later number.
    fn later(mut self) -> Self {
        self.1 += 1;
        self
    }

    /// The spec as the document `engine` holds in force: the number its
    /// file stands under.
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

/// The ends `spec` counted under a name, by the name and then the band.
fn by_name(spec: &Spec) -> ByName {
    let mut told = spec.2.borrow().clone();
    told.sort_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)));
    told
}

/// A new arrival of `band` under the cases' admission and model.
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
        held_blocks: 0,
    }
}

/// The ticket a held request was issued.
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

/// A request that fits passes with its part booked, and no word of a
/// waiting ticket is left behind it. One that does not fit takes a ticket
/// that states the admission's longest wait, under the bit of a host's own
/// ids, and the room is told that a ticket waits.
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

/// The higher band goes first, then the earlier arrival, and only the
/// first takes a turn: a wake over room for one gives one ticket its
/// turn, which books, and the next wake finds no room.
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

/// A new arrival passes no ticket of its band or of a higher one, though
/// it would fit. One of a higher band than every waiting ticket is first
/// in the order, and passes where it fits.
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

/// At its cap an admission refuses each new request that would take a
/// ticket, a higher band's too, and puts no ticket out. The cap is one in
/// a host: the tickets of another model count toward it. The hint is a
/// second of the range, drawn by the request's seed.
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

/// A request asked again with a ticket that still waits is answered that
/// ticket, with the wait the ticket has left on the file's clock: none,
/// past its longest wait. No second ticket is filed, so the cap counts the
/// request once, and the ticket keeps its place ahead of a later arrival.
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

/// A ticket that still waits is given up where a request of another model
/// states it. It leaves the file and its order, and the request is a new
/// arrival of its own model. A later arrival of the ticket's model then
/// passes where it fits, with no ticket ahead of it.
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

/// A request whose host holds no request passes where it fits, as any
/// does. Where it would take a ticket it is refused as at the cap, with
/// the hint its seed draws. No ticket is filed, and the room's word that
/// a ticket waits stands as it stood.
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

/// A ticket's request, asked again at its turn, passes on the turn's
/// booking, and the ticket leaves the file. It is handed the part the turn
/// booked, the one its ticket was issued for, where it states another
/// size at its turn: what its caller ends is what was booked. Asked with
/// a ticket whose turn has not come, it is answered that ticket again.
/// Asked with one that is on file no more, it is a new arrival.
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

/// A request asked again with a ticket that is on file no more is a new
/// arrival. The ticket it takes waits no longer than the wait its host
/// states with the first: the lesser of that and the admission's longest
/// wait, from the second ticket's issue. With none stated the ticket
/// waits no time, and the upkeep takes it a dispatch deadline on.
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

/// A turn that no ask follows within a lease's dispatch deadline ends as
/// abandoned: the upkeep takes the ticket off the file, frees its booking
/// and gives the next ticket its turn. A turn inside the deadline stands.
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

/// A host gives a ticket up in either state. A waiting one leaves its
/// order and no longer counts toward the cap. One whose turn came frees
/// its booking, and the next ticket takes the room. A second give-up, and
/// one of a number never issued, change nothing.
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

/// The close ends every waiting ticket with a hint drawn by its own seed,
/// and says how many ended. Behind it a request that would take a ticket
/// is refused as closed, one that fits still passes, and a second close
/// finds the step closed. A ticket whose turn came stands: its host places
/// it.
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

/// A pool left with no worker gives every ticket its turn at once, with
/// nothing booked, and a new arrival passes the step there: the profile
/// sheds each with no endpoint.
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

/// One order a model: a pressed model's tickets stop no other model's. A
/// wake of one model's order gives no turn in the other's.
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

/// A ticket handed back with a request of another model is no pass. The
/// ticket leaves the file: its turn's booking ends on its own room, and
/// the next ticket of its order takes that room. Its request is a new
/// arrival of its own model, and takes a ticket where that model's room
/// is full.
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

/// A pushed spec, by the admission's name. A ticket whose admission still
/// holds its band keeps its place, and the later load limits decide its turn. A
/// ticket whose band the later spec holds no more, and one whose
/// admission left, has its turn at once with nothing booked. A turn
/// booked on the load limits that went names their room: given up under the
/// later spec, it takes nothing off the later load limits.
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

    // Given up, the turn that stood booked takes nothing off the later
    // load limits, and the tickets released booked nothing there.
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

/// A turn books on the room of one document, and names it. Under the
/// next document its request passes with nothing booked, and a give-up
/// ends nothing: no call takes a part off load limits that never held it. A
/// call that still holds the earlier document behind the next one's
/// apply changes nothing. Its wake gives no turn on load limits that went, its
/// give-up leaves the ticket to the upkeep, and a request decided under
/// it takes no ticket and books no part.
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

    // A call that read the earlier document ahead of the apply.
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

    // The upkeep under the document in force ends the ticket given up.
    tickets.sweep(&after, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert!(tickets.waiter(waits).is_none());
}

/// Between two lists of its host a pool's load limits count no worker, and a
/// request alone asks the next list. The list falls and the upkeep
/// passes: the tickets still wait. Where the room says that no list
/// stands, one ticket's turn comes with nothing booked, and the others
/// wait: its request has the next list asked. The room says it once a
/// pass of its load limits.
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

    // The load limits' next pass finds no list still, and says so again.
    spec.pool().unlisted.set(true);
    tickets.reported(&spec, now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(stands(&tickets, third), None);
}

/// The longest wait: the file takes the ticket off and answers a hint
/// from the range in force, which a later spec may have changed. It
/// answers nothing where the ticket's turn came first. A ticket nobody
/// waits on leaves at the upkeep, a dispatch deadline behind its longest
/// wait.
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
    assert_eq!(tickets.waited(late, &later, now), Some(30));
    assert_eq!(tickets.waited(late, &later, now), None, "it left the file");

    later.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, later.pool(), now);
    assert_eq!(
        tickets.waited(turned, &later, now),
        None,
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

/// A host's wait ends by itself: at the ticket's turn, at the close with
/// the hint, and at its longest wait, each on the paused clock with no
/// timer of the host's. A word said ahead of the wait's first poll is not
/// lost.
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

/// What a host hands back of the ticket of number `id`.
fn ticket(id: u64) -> Ticket {
    Ticket {
        id,
        max_wait_micros: 0,
    }
}

/// A request whose turn came is not held again, whichever admission the
/// later spec names for it. Its ticket's admission left at the apply, so
/// its turn came with nothing booked. Handed back under the admission the
/// later spec binds its model to, whose load limit is full, the request passes
/// with nothing booked and takes no second ticket. A turn that stood
/// booked on another admission's room ends there, and the next ticket of
/// that order takes the room. Each ticket is counted once, as a turn:
/// under its admission's name where the later spec was applied, and on
/// its own room where the ask took its turn up.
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
    // Its end was counted where the later spec was applied, under its
    // admission's name: the ask that hands it back counts none.
    assert_eq!(
        by_name(&after),
        [(gone.to_owned(), -100, TicketEnd::Turn, Duration::ZERO)]
    );
    assert!(ended(room).is_empty());

    // A turn booked on its own admission's room, handed back under
    // another admission of the document in force.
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
    // The ask took the turn up: its end is a turn's, on the ticket's own
    // room, and the other admission's room counts none.
    assert_eq!(
        ended(spec.pool()),
        [(-100, TicketEnd::Turn, Duration::ZERO)]
    );
    assert!(ended(other).is_empty());
}

#[test]
fn a_turned_ticket_waits_again_when_room_disappeared_before_its_return() {
    let spec = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        (
            stands(&tickets, first),
            stands(&tickets, second),
            spec.pool().booked.get(),
        ),
        (Some(Wait::Now), Some(Wait::Now), 2)
    );

    // Room vanishes while both turned tickets are returning.
    spec.pool().free.set(0);
    let later = now + Duration::from_millis(10);
    let first_again = Asked {
        ticket: Some(first),
        ..asked(-100, 1)
    };
    let second_again = Asked {
        ticket: Some(second),
        ..asked(-100, 2)
    };
    assert!(
        matches!(
            tickets.admit(&first_again, spec.pool(), &spec, later),
            Admitted::Held {
                id,
                filed: false,
                ..
            } if id == first
        ),
        "first turned ticket must wait again under its id when no worker has room"
    );
    assert_eq!(spec.pool().booked.get(), 1, "stale turn released");
    assert!(spec.pool().waits.get(), "room marked waiting");
    assert_eq!(stands(&tickets, first), None, "first has a fresh waiter");

    assert!(
        matches!(
            tickets.admit(&second_again, spec.pool(), &spec, later),
            Admitted::Held {
                id,
                filed: false,
                ..
            } if id == second
        ),
        "second turned ticket must wait again under its id when no worker has room"
    );
    assert_eq!(spec.pool().booked.get(), 0, "both stale turns released");
    assert!(ended(spec.pool()).is_empty(), "neither turn ended yet");

    // When one worker reopens, the first ticket goes ahead of the second and passes.
    spec.pool().free.set(1);
    let reopened = later + Duration::from_millis(10);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), reopened);
    assert_eq!(
        (
            stands(&tickets, first),
            stands(&tickets, second),
            spec.pool().booked.get(),
        ),
        (Some(Wait::Now), None, 1)
    );
    assert!(matches!(
        tickets.admit(&first_again, spec.pool(), &spec, reopened),
        Admitted::Passed { booked: Some(_) }
    ));
    assert_eq!(
        ended(spec.pool()),
        [(-100, TicketEnd::Turn, Duration::from_millis(20))]
    );
}

#[test]
fn a_stale_turn_keeps_its_original_part_through_requeue_and_booking() {
    use crate::engine::framework::admission::BandTerms;

    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 8,
        queue_order: QueueOrder::SmallestFirst,
        reserved_share: 0.0,
    };
    let pool = Pool {
        entries: BandEntries::of([entry]),
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let original = Part {
        tokens: 500,
        uncached: 400,
    };
    let first = held(tickets.admit(
        &Asked {
            part: original,
            ..asked(-100, 1)
        },
        spec.pool(),
        &spec,
        now,
    ));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);

    let later = now + Duration::from_millis(10);
    let smaller_retry = Asked {
        ticket: Some(first),
        part: Part {
            tokens: 100,
            uncached: 50,
        },
        ..asked(-100, 1)
    };
    assert!(matches!(
        tickets.admit(&smaller_retry, spec.pool(), &spec, later),
        Admitted::Held {
            id,
            filed: false,
            ..
        } if id == first
    ));
    assert_eq!(
        tickets.file.lock().tickets[&first].part,
        original,
        "re-queued stale ticket must preserve its original Part"
    );

    // A newer 200-token ticket is smaller than original (500) but larger than retry (100).
    let second = held(tickets.admit(
        &Asked {
            part: Part {
                tokens: 200,
                uncached: 200,
            },
            ..asked(-100, 2)
        },
        spec.pool(),
        &spec,
        later,
    ));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), later);
    assert_eq!(
        (stands(&tickets, second), stands(&tickets, first)),
        (Some(Wait::Now), None),
        "smallest-first must index the stale ticket by its original 500-token Part"
    );

    // Reopen a second slot and verify first's booked Part stays the original 500/400.
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), later);
    match tickets.admit(&smaller_retry, spec.pool(), &spec, later) {
        Admitted::Passed {
            booked: Some((part, _)),
        } => assert_eq!(
            part, original,
            "returning stale ticket must book its original Part"
        ),
        other => panic!("expected Passed with original Part, got {other:?}"),
    }
}

#[test]
fn dropping_preemptible_after_stale_requeue_does_not_cancel_the_ticket() {
    let spec = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let back_ask = Asked {
        minted_under: PUT_BACK,
        ..asked(-100, 1)
    };
    let id = held(tickets.admit(&back_ask, spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    tickets.waiter(id).expect("waiter on file").take();

    spec.pool().free.set(0);
    let later = now + Duration::from_millis(10);
    let returning = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    assert!(matches!(
        tickets.admit(&returning, spec.pool(), &spec, later),
        Admitted::Held {
            id: kept,
            filed: false,
            ..
        } if kept == id
    ));

    // Preemptible::drop runs before the host calls turn() on the replacement ticket.
    assert!(tickets.give_up_untaken(id, &spec, later));
    assert!(
        tickets.file.lock().tickets.contains_key(&id),
        "give_up_untaken must not cancel a replacement ticket whose first turn was already taken"
    );
}

#[test]
fn a_stale_put_back_is_not_relisted_for_a_second_eviction() {
    use crate::{document::spec::QueuePreemptible, engine::framework::admission::BandTerms};

    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 0,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        reserved_share: 0.0,
    };
    let entries = BandEntries::of([entry]).putting_out([(true, QueuePreemptible::BeforeFirstByte)]);
    let pool = Pool {
        entries,
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let id = held(tickets.admit(
        &Asked {
            minted_under: PUT_BACK,
            ..asked(-100, 1)
        },
        spec.pool(),
        &spec,
        now,
    ));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);

    // Returning host supplies LeaseId::OWN, not PUT_BACK.
    let later = now + Duration::from_millis(10);
    let returning = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    assert!(matches!(
        tickets.admit(&returning, spec.pool(), &spec, later),
        Admitted::Held {
            id: kept,
            filed: false,
            ..
        } if kept == id
    ));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), later);
    assert!(matches!(
        tickets.admit(&returning, spec.pool(), &spec, later),
        Admitted::Passed { booked: Some(_) }
    ));
    assert!(
        spec.pool().turns.borrow().is_empty(),
        "stale put-back must not be listed for a second eviction"
    );
}

#[test]
fn an_ordinary_stale_turn_respects_waiting_caps_while_a_put_back_is_exempt() {
    let pool = Pool {
        terms: Terms {
            queue_size: 1,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());

    // Ordinary ticket A takes the one slot, gets a turn (freeing the slot), and B fills it.
    let a = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);
    let _b = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    // A's stale return must be refused under the cap rather than pushing waiting past 1.
    let later = now + Duration::from_millis(10);
    let a_again = Asked {
        ticket: Some(a),
        ..asked(-100, 1)
    };
    assert!(
        matches!(
            tickets.admit(&a_again, spec.pool(), &spec, later),
            Admitted::Full {
                band_alone: false,
                returned: true,
                ..
            }
        ),
        "ordinary stale turn must obey admission waiting cap"
    );
    assert_eq!(spec.pool().booked.get(), 0, "refused stale turn unbooked");
    assert_eq!(tickets.file.lock().held[ADMISSION].waiting, 1);

    // Put-back P is exempt from the cap even while B still occupies the one slot.
    let p = held(tickets.admit(
        &Asked {
            minted_under: PUT_BACK,
            ..asked(-100, 3)
        },
        spec.pool(),
        &spec,
        later,
    ));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), later);
    spec.pool().free.set(0);
    let p_again = Asked {
        ticket: Some(p),
        ..asked(-100, 3)
    };
    assert!(
        matches!(
            tickets.admit(&p_again, spec.pool(), &spec, later),
            Admitted::Held {
                id,
                filed: false,
                ..
            } if id == p
        ),
        "stale put-back remains exempt from the waiting cap"
    );
}

#[test]
fn a_stale_turn_refreshes_unobservable_state_outside_the_file_lock() {
    struct CheckedRooms<'a> {
        spec: &'a Spec,
        tickets: &'a Tickets,
        refreshed: Cell<bool>,
    }

    impl Rooms for CheckedRooms<'_> {
        type Room<'a>
            = &'a Pool
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<&'a Pool> {
            self.spec.room(admission, model, pools)
        }

        fn number(&self) -> u64 {
            self.spec.number()
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }

        fn refresh_unobservable(&self, room: &&Pool) {
            assert!(
                !self.tickets.file.is_locked(),
                "stale-return refresh must not hold the ticket-file mutex"
            );
            assert!(
                room.unbooking.get(),
                "unbook hold must stay active across refresh so the latch cannot reopen prematurely"
            );
            self.refreshed.set(true);
        }
    }

    let spec = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    spec.pool().free.set(0);
    spec.pool().holds_unbook.set(true);

    let rooms = CheckedRooms {
        spec: &spec,
        tickets: &tickets,
        refreshed: Cell::new(false),
    };
    let returning = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    assert!(matches!(
        tickets.admit(&returning, spec.pool(), &rooms, now),
        Admitted::Held {
            id: kept,
            filed: false,
            ..
        } if kept == id
    ));
    assert!(rooms.refreshed.get(), "refresh_unobservable ran");
    assert!(!spec.pool().unbooking.get(), "unbook hold ended cleanly");
}

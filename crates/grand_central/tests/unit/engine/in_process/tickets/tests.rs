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

mod bands;
mod estimate;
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

/// Room may have opened in `admission`'s load limits for `model`: a case wakes
/// one order by the file's own call. The engine wakes every order that
/// holds a ticket ([`Tickets::reported`], [`Tickets::sweep`]).
fn wake(tickets: &Tickets, admission: &str, model: &str, room: &dyn Room, now: Instant) {
    let mut file = tickets.file.lock();
    let lent = file.under;
    file.wake(admission, model, room, lent, now);
}

/// The rooms the cases made so far: the next one's number.
static ROOMS: AtomicU64 = AtomicU64::new(0);

/// A room a case writes: one load limit that counts requests, with `free` of
/// them left, held for the bands from `floor` up to -1. It keeps the ends
/// that were counted on it, in their order: each ticket's band, its end
/// and its wait.
#[derive(Debug)]
struct Pool {
    free: Cell<u32>,
    booked: Cell<u32>,
    unstaffed: Cell<bool>,
    /// The word that no list of the pool stands: taken at its read.
    unlisted: Cell<bool>,
    waits: Cell<bool>,
    floor: i32,
    terms: Terms,
    /// What the entries of the admission's `bands` say: none, but in the
    /// cases of a band's own words.
    entries: BandEntries,
    number: u64,
    ended: RefCell<Vec<(i32, TicketEnd, Duration)>>,
}

impl Pool {
    fn with_room(free: u32) -> Self {
        Self {
            free: Cell::new(free),
            booked: Cell::new(0),
            unstaffed: Cell::new(false),
            unlisted: Cell::new(false),
            waits: Cell::new(false),
            floor: i32::MIN,
            terms: TERMS,
            entries: BandEntries::NONE,
            number: ROOMS.fetch_add(1, Ordering::Relaxed) + 1,
            ended: RefCell::default(),
        }
    }
}

impl Room for Pool {
    fn holds(&self, band: i32) -> bool {
        (self.floor..0).contains(&band)
    }

    fn book(&self, _: Part, _: u8) -> bool {
        let fits = self.booked.get() < self.free.get();
        if fits {
            self.booked.set(self.booked.get() + 1);
        }
        fits
    }

    fn unbook(&self, _: Part, _: u8) {
        self.booked.set(self.booked.get() - 1);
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
}

/// The ends counted on `pool`, in their order.
fn ended(pool: &Pool) -> Vec<(i32, TicketEnd, Duration)> {
    pool.ended.borrow().clone()
}

/// The ends a document counted under a name, for tickets it holds no
/// more: each one's admission, its band, its end and its wait.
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
            booked: Some((PART, 1))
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
            booked: Some((PART, 1))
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
                retry_after_secs: hint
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
    };
    assert_eq!(fits, passes, "no ticket stands ahead in its order");
}

/// A ticket's turn is listed for the gateway that holds it, in the order
/// the turns come, and the list's word ends the wait of that gateway's
/// session. The list is taken once. A host's own ticket is listed
/// nowhere: its host waits on the ticket.
#[tokio::test]
async fn a_turn_is_listed_for_the_gateway_that_holds_its_ticket() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&theirs(1), spec.pool(), &spec, now));
    let own = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let second = held(tickets.admit(&theirs(3), spec.pool(), &spec, now));
    let turns = tickets.turned_of(north);
    assert!(turns.take().is_empty(), "no turn came yet");

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let said = tokio::time::timeout(Duration::from_secs(5), turns.told()).await;
    said.expect("the list's word was said");
    assert_eq!(turns.take(), [first, second], "in the turns' order");
    assert!(turns.take().is_empty(), "taken once");
    assert_eq!(stands(&tickets, own), Some(Wait::Now));
    let locals = tickets.turned_of(GatewayId::LOCAL);
    assert!(locals.take().is_empty(), "a host's own ticket");
}

/// A ticket whose turn comes where a later document is put in force is
/// listed for its gateway too: the later document holds its band no more.
#[test]
fn a_turn_at_a_later_document_is_listed_for_its_gateway() {
    let (tickets, before, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let theirs = Asked {
        gateway: north,
        ..asked(-100, 1)
    };
    let id = held(tickets.admit(&theirs, before.pool(), &before, now));
    let pool = Pool {
        floor: -50,
        ..Pool::with_room(0)
    };
    // The list is held ahead: a session that starts lists a turn anew.
    let turns = tickets.turned_of(north);
    tickets.applied(&Spec::default().with(ADMISSION, MODEL, pool), now);
    assert_eq!(turns.take(), [id]);
}

/// A session that starts is told every turn that stands for its gateway,
/// in the order the turns came, and its wait ends at once. A session
/// before it may have taken a turn that its stream never carried. A turn
/// that was given up is listed no more, and one that came since is told
/// behind the turns that stood before it. A ticket that waits and
/// another gateway's turn are not listed.
#[tokio::test]
async fn a_session_that_starts_is_told_every_turn_that_stands() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let (north, south) = (GatewayId(7), GatewayId(8));
    let of = |gateway, seed| Asked {
        gateway,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&of(north, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&of(north, 2), spec.pool(), &spec, now));
    let _theirs = held(tickets.admit(&of(south, 3), spec.pool(), &spec, now));
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    // The three turns took the room: the next request waits.
    let waits = held(tickets.admit(&of(north, 4), spec.pool(), &spec, now));
    let patience = Duration::from_secs(5);
    // The session that stands is woken and takes the list. Its stream
    // ends with the frame.
    let stood = tickets.turned_of(north);
    let said = tokio::time::timeout(patience, stood.told()).await;
    said.expect("the list's word was said");
    assert_eq!(stood.take(), [first, second]);

    let turns = tickets.turned_of(north);
    let said = tokio::time::timeout(patience, turns.told()).await;
    said.expect("the word is said for the session that starts");
    assert_eq!(turns.take(), [first, second], "every turn that stands");

    // The room the first gives up is the waiting ticket's. Its turn is
    // listed as it comes, and the turn that stood before it is told ahead.
    tickets.give_up(first, &spec, now);
    let turns = tickets.turned_of(north).take();
    assert_eq!(turns, [second, waits], "in the order the turns came");
}

/// A gateway's list holds no ticket that left the file, whatever a
/// session takes of it. Here no session takes a turn. Each ticket whose
/// turn came leaves the list where it leaves the file: by its host's
/// give-up, by the ask that takes its turn, and at the upkeep's pass
/// behind a turn that no ask followed. The list then holds the one turn
/// that stands.
#[test]
fn a_ticket_that_leaves_the_file_leaves_its_gateways_list() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let later = now + Duration::from_millis(1);
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let waits = |seed, at| held(tickets.admit(&theirs(seed), spec.pool(), &spec, at));
    let ids = [1, 2, 3].map(|seed| waits(seed, now));
    // The list is the gateway's from here, and no session takes it.
    let turns = tickets.turned_of(north);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);

    // Given up: the room it frees is the third ticket's, a moment later.
    tickets.give_up(ids[0], &spec, later);
    assert_eq!(stands(&tickets, ids[2]), Some(Wait::Now));
    // Asked again at its turn: the request passes, and its ticket leaves.
    let asks = Asked {
        ticket: Some(ids[1]),
        ..theirs(2)
    };
    let passed = tickets.admit(&asks, spec.pool(), &spec, later);
    assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    // A fourth request waits. The upkeep ends the third ticket's turn,
    // which no ask followed, and the fourth takes the room.
    let fourth = waits(4, later);
    tickets.sweep(&spec, later + DISPATCH_TTL);
    let left = ids.map(|id| tickets.waiter(id).is_none());
    assert_eq!(left, [true, true, true], "all three left the file");
    assert_eq!(turns.take(), [fourth], "and the list with it");
}

/// A gateway that its controller lets go takes its tickets with it. One
/// that waits leaves its order, one whose turn stood booked ends its
/// booking, and the list of its turns goes. The room that opens is the
/// next ticket's, another gateway's.
///
/// The list goes behind the tickets. A ticket that leaves can give the
/// gateway's next ticket its turn, which is listed until that one leaves
/// too. The case runs with the turn on the gateway's first ticket and
/// then on its second: whichever the file yields first, one run has the
/// turned ticket leave ahead of the waiting one.
#[test]
fn a_gateway_that_is_let_go_takes_its_tickets_with_it() {
    for second in [-100, -10] {
        let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
        let (north, south) = (GatewayId(7), GatewayId(8));
        let of = |gateway, band, seed| Asked {
            gateway,
            ..asked(band, seed)
        };
        let first = held(tickets.admit(&of(north, -100, 1), spec.pool(), &spec, now));
        let later = held(tickets.admit(&of(north, second, 2), spec.pool(), &spec, now));
        let theirs = held(tickets.admit(&of(south, -100, 3), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(spec.pool().booked.get(), 1, "the first turn stands booked");
        assert_eq!(stands(&tickets, theirs), None);
        let souths = tickets.turned_of(south);

        tickets.let_go(north, &spec, now);
        let listed = tickets.file.lock().turned.contains_key(&north);
        assert!(!listed, "its list went, with the turn its own leave gave");
        let left = [first, later].map(|id| tickets.waiter(id).is_none());
        assert_eq!(left, [true, true], "both left the file");
        let ends = ended(spec.pool());
        let given_up = [TicketEnd::Client; 2].map(|end| (end, Duration::ZERO));
        let ends: Vec<_> = ends
            .into_iter()
            .map(|(_, end, waited)| (end, waited))
            .collect();
        assert_eq!(ends, given_up, "each as its host's give-up");
        assert!(tickets.turned_of(north).take().is_empty(), "its list went");
        assert_eq!(stands(&tickets, theirs), Some(Wait::Now));
        assert_eq!(spec.pool().booked.get(), 1, "the next turn, booked");
        assert_eq!(souths.take(), [theirs], "listed as its turn came");
    }
}

/// A gateway's give-up and a gateway let go keep the rule of a host's own
/// give-up ([`Tickets::give_up`]). A call that is lent an earlier document
/// than the file last heard put in force takes no ticket off. A turn's
/// booking stands on the load limits in force, which that call could not end.
/// The same calls under the document in force take the tickets, and end
/// the booking there. Each call answers whether it was taken: the engine's
/// door asks once more where it was not.
#[cfg(feature = "controller")]
#[test]
fn a_gateways_tickets_stay_where_a_call_is_lent_an_earlier_document() {
    let (before, after) = (Spec::of(0), Spec::of(0).later());
    let (tickets, now) = (Tickets::default(), Instant::now());
    tickets.applied(&after, now);
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let turned = held(tickets.admit(&theirs(1), after.pool(), &after, now));
    let waiting = held(tickets.admit(&theirs(2), after.pool(), &after, now));
    after.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, after.pool(), now);
    assert_eq!(after.pool().booked.get(), 1, "the turn, booked in force");

    // Calls that read the earlier document ahead of the apply.
    assert!(
        !tickets.give_up_of(north, turned, &before, now),
        "not taken"
    );
    assert!(!tickets.let_go(north, &before, now), "not taken");
    let stay = [turned, waiting].map(|id| tickets.waiter(id).is_some());
    assert_eq!(stay, [true, true], "both are left to the upkeep");
    assert_eq!(after.pool().booked.get(), 1, "the booking stands");
    assert_eq!(tickets.turned_of(north).take(), [turned], "and the list");

    assert!(tickets.give_up_of(north, turned, &after, now), "taken");
    assert!(tickets.waiter(turned).is_none(), "given up in force");
    let given_up = (-100, TicketEnd::Client, Duration::ZERO);
    assert_eq!(ended(after.pool()), [given_up], "counted as its host's");
    assert_eq!(tickets.turned_of(north).take(), [waiting], "the next turn");
    assert!(tickets.let_go(north, &after, now), "taken");
    assert!(tickets.waiter(waiting).is_none(), "let go in force");
    assert_eq!(ended(after.pool()), [given_up; 2], "and the one let go");
    assert_eq!(after.pool().booked.get(), 0, "no part stays booked");
}

/// A door of the engine asks the file once more where its first ask was
/// not taken, and no more than that. An ask that was taken is not asked
/// again.
#[cfg(feature = "controller")]
#[test]
fn a_door_asks_once_more_where_its_ask_was_not_taken() {
    let asks = Cell::new(0);
    let answer = |taken: bool| {
        asks.set(asks.get() + 1);
        taken
    };
    once_more(|| answer(false));
    assert_eq!(asks.replace(0), 2, "asked again, and no more");
    once_more(|| answer(true));
    assert_eq!(asks.get(), 1, "taken at once");
}

/// A gateway's request at its turn is not held again either, whichever
/// admission the document in force names for it: a controller reads the
/// rule of a host's own ticket. The turn's booking ends on the ticket's
/// own room, and the next ticket of that order takes the room. A ticket
/// that still waits is answered again under its own admission alone.
/// Stated under another one it leaves the file, and its request is a new
/// arrival there.
#[test]
fn a_gateways_ticket_under_another_admission_passes_at_its_turn_and_is_new_before_it() {
    let next = "daily";
    let spec = Spec::of(0).with(next, MODEL, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&theirs(1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&theirs(2), spec.pool(), &spec, now));
    let third = held(tickets.admit(&theirs(3), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().booked.get(), 1, "the first turn, booked");

    let other = spec.room(next, MODEL, 1).expect("the other admission");
    let moved = |seed, ticket| Asked {
        admission: next,
        ticket: Some(ticket),
        ..theirs(seed)
    };
    // At its turn: the request passes, and its room is the next ticket's.
    assert_eq!(
        tickets.admit(&moved(1, first), other, &spec, now),
        Admitted::Passed { booked: None }
    );
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!((spec.pool().booked.get(), other.booked.get()), (1, 0));
    // Before its turn: the ticket leaves, and the request waits anew.
    let anew = held(tickets.admit(&moved(3, third), other, &spec, now));
    assert_ne!(anew, third, "a ticket of the other admission");
    assert!(tickets.waiter(third).is_none(), "the ticket left the file");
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
            booked: Some((PART, 1))
        }
    );
    let refused = tickets.admit(&unheld(2), spec.pool(), &spec, now);
    assert_eq!(
        refused,
        Admitted::Full {
            retry_after_secs: 4
        }
    );
    assert!(!spec.pool().waits.get(), "no ticket waits");
    assert!(tickets.file.lock().tickets.is_empty());

    let waiting = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    let behind = tickets.admit(&unheld(5), spec.pool(), &spec, now);
    assert_eq!(
        behind,
        Admitted::Full {
            retry_after_secs: 3
        }
    );
    assert!(spec.pool().waits.get(), "the one ticket still waits");
    assert_eq!(tickets.file.lock().tickets.len(), 1);
    assert_eq!(stands(&tickets, waiting), None);
}

/// A ticket's number under a controller's term bears the term in the half
/// over its count, as a lease's id does. The count keeps the low half: one
/// past that half does not reach the term. It starts behind the file's
/// base, which a file its engine builds draws in the count's lower half.
/// Under a host's own word the count keeps every bit below the word, and
/// starts at one over any base.
#[test]
fn a_number_under_a_term_keeps_the_term_over_its_count() {
    let term = 3 << LeaseId::MINTED_UNDER;
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let under = |seed| Asked {
        minted_under: term,
        ..asked(-100, seed)
    };
    assert_eq!(
        held(tickets.admit(&under(1), spec.pool(), &spec, now)),
        term | 1
    );
    assert_eq!(
        held(tickets.admit(&under(2), spec.pool(), &spec, now)),
        term | 2
    );

    let past_the_half = (1 << LeaseId::MINTED_UNDER) | 5;
    assert_eq!(number(term, past_the_half, 0), term | 5);
    assert_eq!(number(term, 1, 40), term | 41, "behind the base");
    assert_eq!(number(term, 2, COUNT), term | 1, "inside its half");
    assert_eq!(
        number(LeaseId::OWN, past_the_half, 40),
        LeaseId::OWN | past_the_half
    );
    assert!(Tickets::under(&spec).file.lock().base <= COUNT >> 1);
}

/// A new leader's file holds no ticket of an older leader. A request
/// that states one and must wait is filed under that number, so it stands
/// in its band ahead of the tickets the new leader minted since its
/// start. Asked again while it waits, it is answered the number again.
/// Its turn comes first, and its gateway is told that number. The
/// leader's count of its own tickets does not move.
#[test]
fn a_ticket_of_an_older_term_keeps_its_place_behind_a_new_leaders_start() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let under = |seed| Asked {
        minted_under: term,
        gateway: north,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&under(1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&under(2), spec.pool(), &spec, now));
    assert_eq!((first, second), (term | 1, term | 2));

    let kept = older | 9;
    let stated = Asked {
        ticket: Some(kept),
        ..under(3)
    };
    let filed = tickets.admit(&stated, spec.pool(), &spec, now);
    assert_eq!(held(filed), kept, "under its own number");
    let again = tickets.admit(&stated, spec.pool(), &spec, now);
    assert_eq!(held(again), kept, "the ticket that waits, again");
    assert_eq!(tickets.file.lock().tickets.len(), 3);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, kept), Some(Wait::Now));
    assert_eq!(stands(&tickets, first), None, "behind the older ticket");
    assert_eq!(tickets.turned_of(north).take(), [kept]);
    let next = held(tickets.admit(&under(4), spec.pool(), &spec, now));
    assert_eq!(next, term | 3, "the leader's own third");
}

/// An older leader's tickets stand by band, then by number, as every
/// ticket does: behind a higher band's ticket that the new leader minted,
/// and among themselves by the numbers they bear, whichever was stated
/// first.
#[test]
fn an_older_terms_tickets_stand_by_band_then_by_number() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let under = |band, ticket| Asked {
        minted_under: term,
        ticket,
        ..asked(band, 1)
    };
    let high = held(tickets.admit(&under(-10, None), spec.pool(), &spec, now));
    let (late, early) = (older | 9, older | 4);
    for stated in [late, early] {
        let filed = tickets.admit(&under(-100, Some(stated)), spec.pool(), &spec, now);
        assert_eq!(held(filed), stated);
    }

    for (turn, first) in [high, early, late].into_iter().enumerate() {
        assert_eq!(stands(&tickets, first), None, "turn {turn}: no room yet");
        spec.pool().free.set(spec.pool().free.get() + 1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, first), Some(Wait::Now), "turn {turn}");
    }
}

/// A request that states an older leader's ticket passes where it fits
/// and no ticket stands ahead of that number: the tickets the new leader
/// minted for its band stand behind it. The pass is a new arrival's: this
/// leader's file holds no ticket of that number. An older number of its
/// band that waits stands ahead, and so does a higher band's ticket.
#[test]
fn an_older_terms_ticket_passes_no_ticket_ahead_of_its_number() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let under = |band, ticket| Asked {
        minted_under: term,
        ticket,
        ..asked(band, 1)
    };
    let own = held(tickets.admit(&under(-100, None), spec.pool(), &spec, now));
    let waits = older | 4;
    let filed = tickets.admit(&under(-100, Some(waits)), spec.pool(), &spec, now);
    assert_eq!(held(filed), waits);
    // Room for one opens, and no wake ran yet.
    spec.pool().free.set(1);

    let behind = tickets.admit(&under(-100, Some(older | 9)), spec.pool(), &spec, now);
    assert_eq!(held(behind), older | 9, "an older number waits ahead");
    let first = tickets.admit(&under(-100, Some(older | 2)), spec.pool(), &spec, now);
    assert_eq!(
        first,
        Admitted::Arrived {
            booked: Some((PART, 1))
        },
        "ahead of every ticket that waits"
    );
    assert_eq!(stands(&tickets, own), None);
    assert_eq!(stands(&tickets, waits), None);

    // Behind a higher band's ticket an older number waits too.
    let (tickets, spec) = (Tickets::default(), Spec::of(0));
    let high = held(tickets.admit(&under(-10, None), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    let lower = tickets.admit(&under(-100, Some(older | 2)), spec.pool(), &spec, now);
    assert_eq!(held(lower), older | 2);
    assert_eq!(stands(&tickets, high), None);
}

/// No other number is kept. One of the leader's own term that its file
/// holds no more, one of a later term, one a gateway minted and one that
/// bears no term are no word of their request: it is a new arrival, and
/// takes the leader's next number. A host's own file is no leader's: a
/// controller's number stated there takes the host's next.
#[test]
fn a_number_no_older_leader_minted_is_a_new_arrivals() {
    let term = 3 << LeaseId::MINTED_UNDER;
    let (spec, now) = (Spec::of(0), Instant::now());
    let later = 4 << LeaseId::MINTED_UNDER;
    for stated in [term | 77, later | 1, LeaseId::OWN | 5, 5] {
        let tickets = Tickets::default();
        let again = Asked {
            ticket: Some(stated),
            minted_under: term,
            ..asked(-100, 1)
        };
        let taken = held(tickets.admit(&again, spec.pool(), &spec, now));
        assert_eq!(taken, term | 1, "stated {stated:#x}");
    }

    let tickets = Tickets::default();
    let own = Asked {
        ticket: Some((2 << LeaseId::MINTED_UNDER) | 9),
        ..asked(-100, 1)
    };
    let taken = held(tickets.admit(&own, spec.pool(), &spec, now));
    assert_eq!(taken, LeaseId::OWN | 1);
}

/// An older leader's ticket is one more ticket of the file. The number
/// one gateway's request keeps is no other gateway's: stated by another,
/// it is a new arrival's, and the first stands. At the cap the file
/// refuses a request that states an older ticket, as it refuses a new
/// arrival, and so it refuses one whose host holds no request.
#[test]
fn an_older_terms_ticket_is_one_more_ticket_of_the_file() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let (north, south) = (GatewayId(7), GatewayId(8));
    let of = |gateway, ticket| Asked {
        minted_under: term,
        gateway,
        ticket,
        ..asked(-100, 1)
    };
    let kept = older | 9;
    let theirs = tickets.admit(&of(north, Some(kept)), spec.pool(), &spec, now);
    assert_eq!(held(theirs), kept);
    let no_hold = Asked {
        holds: false,
        ..of(south, Some(older | 3))
    };
    let refused = tickets.admit(&no_hold, spec.pool(), &spec, now);
    assert!(matches!(refused, Admitted::Full { .. }), "{refused:?}");

    let other = tickets.admit(&of(south, Some(kept)), spec.pool(), &spec, now);
    assert_eq!(held(other), term | 1, "another gateway's request");
    let file = tickets.file.lock();
    assert_eq!(file.tickets[&kept].gateway, north, "the first stands");
    assert_eq!(file.held[ADMISSION].waiting, 2);
    drop(file);

    let third = tickets.admit(&of(south, Some(older | 5)), spec.pool(), &spec, now);
    assert_eq!(held(third), older | 5);
    let full = tickets.admit(&of(south, Some(older | 1)), spec.pool(), &spec, now);
    assert!(matches!(full, Admitted::Full { .. }), "{full:?}");
    assert_eq!(tickets.file.lock().tickets.len(), 3);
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
            booked: Some((PART, 1))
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
            retry_after_secs: 3
        }
    );
    spec.pool().free.set(3);
    let fits = tickets.admit(&asked(-100, 9), spec.pool(), &spec, now);
    assert_eq!(
        fits,
        Admitted::Arrived {
            booked: Some((PART, 1))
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
    assert_eq!(arrival, Admitted::Arrived { booked: None });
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
            booked: Some((PART, 1))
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
            booked: Some((PART, 1))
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
    tickets.applied(&after, now);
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
    tickets.applied(&after, now);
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

/// One end a ticket, counted on the room in force under the ticket's
/// band. A turn counts where its request takes it up, at the ask that
/// follows, and the wait counted ran from the issue to the turn. A turn
/// nobody takes up counts once, as abandoned, with the wait to its turn.
/// A turn that stands is no end, and its ticket waits no more: the count
/// of the tickets that wait is the one the cap bounds.
#[test]
fn a_turn_counts_where_its_request_takes_it_up_and_as_abandoned_where_none_does() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let taken = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let left = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    assert_eq!(tickets.waiting(), [(Arc::<str>::from(ADMISSION), 2)]);
    spec.pool().free.set(2);
    let turn = now + Duration::from_secs(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), turn);
    assert!(
        ended(spec.pool()).is_empty(),
        "a turn that stands is no end"
    );
    assert_eq!(tickets.waiting(), [(Arc::<str>::from(ADMISSION), 0)]);

    let again = Asked {
        ticket: Some(taken),
        ..asked(-100, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, turn + Duration::from_secs(3));
    assert!(matches!(answer, Admitted::Passed { .. }), "{answer:?}");
    let waited = Duration::from_secs(2);
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Turn, waited)]);

    tickets.sweep(&spec, turn + DISPATCH_TTL);
    let both = [
        (-100, TicketEnd::Turn, waited),
        (-10, TicketEnd::Abandoned, waited),
    ];
    assert_eq!(ended(spec.pool()), both);
    tickets.sweep(&spec, turn + DISPATCH_TTL * 2);
    tickets.give_up(left, &spec, turn + DISPATCH_TTL * 2);
    tickets.give_up(taken, &spec, turn + DISPATCH_TTL * 2);
    assert_eq!(ended(spec.pool()), both, "each ticket ended once");
}

/// A ticket past its longest wait counts as waited, with the wait it was
/// issued, however late the word comes: by its host's call, and by the
/// upkeep where nobody waited on it.
#[test]
fn a_longest_wait_counts_the_wait_the_ticket_was_issued() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let late = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let unwatched = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    let wait = TERMS.queue_timeout;
    let hint = tickets.waited(late, &spec, now + wait + Duration::from_millis(3));
    assert!(hint.is_some(), "its longest wait passed");
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Waited, wait)]);
    tickets.sweep(&spec, now + wait + DISPATCH_TTL);
    assert!(tickets.waiter(unwatched).is_none(), "the upkeep took it");
    assert_eq!(
        ended(spec.pool()),
        [
            (-100, TicketEnd::Waited, wait),
            (-10, TicketEnd::Waited, wait),
        ]
    );
}

/// A ticket its host gives up counts as its client's. One that waits
/// counts the time it waited, and one whose turn came the time to that
/// turn. A ticket handed back under another model is given up: it counts
/// on its own model's room, and the request's own room counts none.
#[test]
fn a_give_up_counts_as_the_clients_in_either_state() {
    let other = "model-b";
    let spec = Spec::of(0).with(ADMISSION, other, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waiting = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let turned = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    let handed = held(tickets.admit(&asked(-20, 3), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        now + Duration::from_secs(1),
    );
    assert_eq!(stands(&tickets, waiting), None, "the lowest band waits on");

    let later = now + Duration::from_secs(4);
    tickets.give_up(waiting, &spec, later);
    tickets.give_up(turned, &spec, later);
    let elsewhere = Asked {
        model: other,
        ticket: Some(handed),
        ..asked(-20, 3)
    };
    let room = spec
        .room(ADMISSION, other, 1)
        .expect("the other model's room");
    let answer = tickets.admit(&elsewhere, room, &spec, later);
    assert!(matches!(answer, Admitted::Held { .. }), "{answer:?}");
    assert_eq!(
        ended(spec.pool()),
        [
            (-100, TicketEnd::Client, Duration::from_secs(4)),
            (-10, TicketEnd::Client, Duration::from_secs(1)),
            (-20, TicketEnd::Client, Duration::from_secs(1)),
        ]
    );
    assert!(ended(room).is_empty(), "the ticket was its own model's");
}

/// The close counts each ticket it ends, as closed, with the time the
/// ticket waited, and none waits behind it. The ticket stays on file for
/// its host to read: the give-up that follows counts none, and neither
/// does the upkeep that takes a ticket nobody read.
#[test]
fn the_close_counts_each_ticket_it_ends_and_a_give_up_behind_it_counts_none() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let read = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let unread = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    let closed_at = now + Duration::from_secs(3);
    assert_eq!(tickets.close(&spec, closed_at), Some(2));
    assert_eq!(tickets.waiting(), [(Arc::<str>::from(ADMISSION), 0)]);
    let closed = |band| (band, TicketEnd::Closed, Duration::from_secs(3));
    let mut counted = ended(spec.pool());
    counted.sort_by_key(|(band, ..)| *band);
    assert_eq!(counted, [closed(-100), closed(-10)]);

    tickets.give_up(read, &spec, closed_at + Duration::from_secs(1));
    tickets.sweep(&spec, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert!(tickets.waiter(unread).is_none(), "the upkeep took it");
    assert_eq!(
        ended(spec.pool()).len(),
        2,
        "each counted once, at the close"
    );
}

/// The close counts a ticket whose turn came and that no ask took up yet
/// too, as closed, by the wait that ran to its turn. The turn stands: its
/// request passes on it behind the close. Neither that ask nor a give-up
/// nor the upkeep counts such a ticket again.
#[test]
fn the_close_counts_a_turn_that_stands_and_its_take_up_counts_none() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let taken = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let left = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    let turn = now + Duration::from_secs(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), turn);
    assert!(
        ended(spec.pool()).is_empty(),
        "a turn that stands is no end"
    );

    let closed_at = turn + Duration::from_secs(5);
    assert_eq!(tickets.close(&spec, closed_at), Some(0), "no ticket waited");
    let closed = |band| (band, TicketEnd::Closed, Duration::from_secs(2));
    let mut counted = ended(spec.pool());
    counted.sort_by_key(|(band, ..)| *band);
    assert_eq!(
        counted,
        [closed(-100), closed(-10)],
        "by the wait to its turn"
    );

    let again = Asked {
        ticket: Some(taken),
        ..asked(-100, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, closed_at);
    assert!(matches!(answer, Admitted::Passed { .. }), "{answer:?}");
    tickets.give_up(left, &spec, closed_at);
    tickets.sweep(&spec, turn + DISPATCH_TTL);
    assert_eq!(tickets.close(&spec, turn + DISPATCH_TTL), None);
    assert_eq!(
        ended(spec.pool()).len(),
        2,
        "each counted once, at the close"
    );
}

/// A ticket that a pushed spec holds no more has its turn where the spec
/// is applied. It counts there as a turn, under its admission's name,
/// with the time it waited: the later spec decides its request with no
/// step, so no ask hands the ticket back and no later end of it counts.
/// No room counts it: the name's own count does, where the name stands
/// in the later spec. A ticket the later spec keeps counts at its end, on
/// the later room.
#[test]
fn a_ticket_a_pushed_spec_holds_no_more_counts_as_a_turn_where_the_spec_is_applied() {
    let gone = "nightly";
    let before = Spec::of(0).with(gone, MODEL, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let kept = held(tickets.admit(&asked(-20, 1), before.pool(), &before, now));
    let unheld = held(tickets.admit(&asked(-100, 2), before.pool(), &before, now));
    let left = Asked {
        admission: gone,
        ..asked(-100, 3)
    };
    let room = before
        .room(gone, MODEL, 1)
        .expect("the admission that leaves");
    let left = held(tickets.admit(&left, room, &before, now));

    let after = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            floor: -50,
            ..Pool::with_room(0)
        },
    );
    let applied = now + Duration::from_secs(2);
    tickets.applied(&after, applied);
    let waited = Duration::from_secs(2);
    let freed = |name: &str| (name.to_owned(), -100, TicketEnd::Turn, waited);
    assert_eq!(by_name(&after), [freed(ADMISSION), freed(gone)]);
    let rooms = [after.pool(), before.pool(), room];
    assert!(
        rooms.iter().all(|room| ended(room).is_empty()),
        "no room counts a ticket the spec holds no more"
    );

    // No ask takes the two turns up: the upkeep takes both tickets, and
    // counts neither.
    tickets.sweep(&after, applied + DISPATCH_TTL);
    assert!(tickets.waiter(unheld).is_none() && tickets.waiter(left).is_none());
    assert_eq!(by_name(&after).len(), 2);

    tickets.give_up(kept, &after, applied + Duration::from_secs(6));
    assert_eq!(
        ended(after.pool()),
        [(-20, TicketEnd::Client, Duration::from_secs(8))]
    );
    assert_eq!(by_name(&after).len(), 2);
}

/// A pushed spec is in force before the file hears of it
/// ([`Tickets::applied`]). A ticket that leaves in between, under that
/// spec, where it holds the ticket no more, has its end counted under its
/// admission's name, as the end it was: a give-up, a longest wait, and
/// the upkeep's take of a ticket nobody read. No room counts it, and the
/// push's own pass finds none of the three on file.
#[test]
fn a_ticket_that_leaves_ahead_of_the_push_counts_its_end_under_its_name() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let given_up = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let waited = held(tickets.admit(&asked(-20, 2), before.pool(), &before, now));
    let unread = held(tickets.admit(&asked(-10, 3), before.pool(), &before, now));

    // The later spec holds no request of the admission, and the file has
    // not heard of it yet.
    let after = Spec::default().later();
    tickets.give_up(given_up, &after, now + Duration::from_secs(2));
    let late = now + TERMS.queue_timeout;
    assert!(tickets.waited(waited, &after, late).is_some());
    tickets.sweep(&after, late + DISPATCH_TTL);
    assert!(tickets.waiter(unread).is_none(), "the upkeep took it");
    let named = |band, end, secs| (ADMISSION.to_owned(), band, end, Duration::from_secs(secs));
    let counted = [
        named(-100, TicketEnd::Client, 2),
        named(-20, TicketEnd::Waited, 10),
        named(-10, TicketEnd::Waited, 10),
    ];
    assert_eq!(by_name(&after), counted);
    assert!(ended(before.pool()).is_empty(), "no room counts them");

    tickets.applied(&after, late + DISPATCH_TTL);
    assert_eq!(by_name(&after), counted, "the push finds none on file");
}

/// The close under a pushed spec the file has not heard of yet counts a
/// ticket that spec holds no more as closed, under its admission's name.
/// Neither the push's own pass nor the give-up behind it counts the
/// ticket again.
#[test]
fn the_close_ahead_of_the_push_counts_a_ticket_under_its_name() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waiting = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));

    let after = Spec::default().later();
    let closed_at = now + Duration::from_secs(3);
    assert_eq!(tickets.close(&after, closed_at), Some(1));
    let closed = [(
        ADMISSION.to_owned(),
        -100,
        TicketEnd::Closed,
        Duration::from_secs(3),
    )];
    assert_eq!(by_name(&after), closed);
    assert!(ended(before.pool()).is_empty(), "no room counts it");

    tickets.applied(&after, closed_at);
    tickets.give_up(waiting, &after, closed_at);
    assert_eq!(by_name(&after), closed, "counted once, at the close");
}

/// A ticket whose turn stood where a spec is pushed. One whose band the
/// later spec holds no more counts as a turn there, with the wait to its
/// turn, and the give-up that follows counts none. One the later spec still
/// holds counts where its request takes the turn up, on the later room: the
/// load limits its turn booked went, so it passes with nothing booked.
#[test]
fn a_turn_that_stood_counts_at_the_push_where_the_later_spec_holds_it_no_more() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let freed = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let kept = held(tickets.admit(&asked(-20, 2), before.pool(), &before, now));
    before.pool().free.set(2);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        before.pool(),
        now + Duration::from_secs(1),
    );

    let after = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            floor: -50,
            ..Pool::with_room(2)
        },
    );
    let applied = now + Duration::from_secs(3);
    tickets.applied(&after, applied);
    let turned = Duration::from_secs(1);
    let at_the_push = [(ADMISSION.to_owned(), -100, TicketEnd::Turn, turned)];
    assert_eq!(by_name(&after), at_the_push);
    tickets.give_up(freed, &after, applied);
    assert_eq!(by_name(&after), at_the_push, "counted once, at the push");

    let again = Asked {
        ticket: Some(kept),
        ..asked(-20, 2)
    };
    let answer = tickets.admit(&again, after.pool(), &after, applied + turned);
    assert_eq!(answer, Admitted::Passed { booked: None });
    assert_eq!(ended(after.pool()), [(-20, TicketEnd::Turn, turned)]);
    assert!(ended(before.pool()).is_empty());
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

/// An engine as its host holds it, under a stock document: one that keeps
/// no admission, so the tickets of a case are put on its file by the case.
fn engine() -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

/// What a host hands back of the ticket of number `id`.
fn ticket(id: u64) -> Ticket {
    Ticket {
        id,
        max_wait_micros: 0,
    }
}

/// The wait a host makes on a ticket travels with its request: the future
/// is `Send` and borrows nothing of its caller's frame.
fn travels<F: Future + Send + 'static>(wait: F) -> F {
    wait
}

/// The engine's wait, through the call a host makes. A ticket that is on
/// file no more has its turn at once, and so has one whose turn came. A
/// ticket whose longest wait runs out is refused with a hint of its own
/// terms, and leaves the file. A request states no ticket by itself.
#[tokio::test(start_paused = true)]
async fn a_hosts_wait_ends_by_itself_through_the_engines_call() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    assert_eq!(travels(engine.turn(ticket(7))).await, Turn::Now);
    assert!(PlaceRequest::of(MODEL, WorkerLists::None).ticket.is_none());

    let turned = held(
        engine
            .tickets
            .admit(&asked(-10, 1), spec.pool(), &spec, Instant::now()),
    );
    let late = held(
        engine
            .tickets
            .admit(&asked(-100, 3), spec.pool(), &spec, Instant::now()),
    );
    spec.pool().free.set(1);
    let tickets = &engine.tickets;
    wake(tickets, ADMISSION, MODEL, spec.pool(), Instant::now());
    assert_eq!(engine.turn(ticket(turned)).await, Turn::Now);
    assert!(
        engine.tickets.waiter(turned).is_some(),
        "its request is still to ask"
    );

    let waited = engine.turn(ticket(late)).await;
    assert_eq!(
        waited,
        Turn::Waited {
            retry_after_secs: 5
        }
    );
    assert!(engine.tickets.waiter(late).is_none());
}

/// A wait dropped before it ends gives its ticket up, with no call of the
/// host's: the ticket leaves its order. The give-up call takes a ticket
/// off the file in any state, and a second call changes nothing.
#[tokio::test(start_paused = true)]
async fn a_dropped_wait_and_the_hosts_call_give_a_ticket_up() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let dropped = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, Instant::now()),
    );
    let given = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );

    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(dropped)));
    tokio::task::yield_now().await;
    assert!(!wait.is_finished());
    wait.abort();
    assert!(wait.await.expect_err("aborted").is_cancelled());
    assert!(
        engine.tickets.waiter(dropped).is_none(),
        "given up at the drop"
    );

    engine.give_up(ticket(given), ReleaseReason::Abandoned);
    assert!(engine.tickets.waiter(given).is_none());
    engine.give_up(ticket(given), ReleaseReason::Abandoned);
}

/// A ticket this engine never issued, as a controller's queue names one:
/// its wait ends at once as a turn, giving it up changes nothing, and the
/// close ends no wait of it. No call panics, and none waits without an
/// end, behind the close too.
#[tokio::test(start_paused = true)]
async fn a_ticket_the_engine_never_issued_ends_every_call_at_once() {
    let (engine, unknown) = (engine(), ticket(7));
    assert_eq!(engine.turn(unknown).await, Turn::Now);
    engine.give_up(unknown, ReleaseReason::ClientGone);
    engine.close_admission();
    assert_eq!(engine.turn(unknown).await, Turn::Now, "behind the close");
    engine.give_up(unknown, ReleaseReason::Abandoned);
}

/// The close, through the call a host makes at its shutdown: a wait that
/// stands ends as closed, with the hint, and its ticket leaves the file.
/// A second close ends nothing.
#[tokio::test(start_paused = true)]
async fn the_hosts_close_ends_a_wait_as_closed() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let id = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(id)));
    tokio::task::yield_now().await;
    engine.close_admission();
    let ended = wait.await.expect("the wait's task");
    assert_eq!(
        ended,
        Turn::Closed {
            retry_after_secs: 4
        }
    );
    assert!(engine.tickets.waiter(id).is_none());
    engine.close_admission();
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
    tickets.applied(&after, now);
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

/// A wait stands from the call that asks for it, and not from its first
/// poll. Dropped before any poll, as by a host whose other arm was ready
/// first, it gives its ticket up: the ticket leaves the file, and the
/// next ticket of its band takes the turn. A wait on a ticket that is on
/// file no more gives nothing up.
#[test]
fn a_wait_dropped_before_any_poll_gives_its_ticket_up() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let now = Instant::now();
    let first = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, now),
    );
    let next = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, now),
    );
    let wait = engine.turn(ticket(first));
    assert!(
        engine.tickets.waiter(first).is_some(),
        "a wait that stands gives nothing up"
    );
    drop(wait);
    assert!(
        engine.tickets.waiter(first).is_none(),
        "given up at the drop, with no poll"
    );

    // Room for one opens: the ticket that left takes none of it.
    spec.pool().free.set(1);
    wake(&engine.tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&engine.tickets, next),
        Some(Wait::Now),
        "the next ticket of its band takes the turn"
    );
    assert_eq!(spec.pool().booked.get(), 1);
    drop(engine.turn(ticket(first)));
    assert_eq!(spec.pool().booked.get(), 1, "nothing is given up twice");
}

/// The close is written to the log once, by the call that closes the
/// step: one line of information with the requests it refuses, which are
/// the tickets it ended. This engine's document keeps no admission, so
/// the line is written for those tickets. A second close finds the step
/// closed and writes nothing.
#[test]
fn the_hosts_close_is_said_once_with_the_requests_it_refuses() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    for seed in [2, 3] {
        let asked = asked(-100, seed);
        held(
            engine
                .tickets
                .admit(&asked, spec.pool(), &spec, Instant::now()),
        );
    }
    let said = logged(|| engine.close_admission());
    assert_eq!(said.lines().count(), 1, "{said}");
    for word in ["INFO", "the admission step closed", "refused=2"] {
        assert!(said.contains(word), "{word}: {said}");
    }
    assert_eq!(logged(|| engine.close_admission()), "");
}

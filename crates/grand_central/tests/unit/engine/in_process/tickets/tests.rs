//! The file of tickets, over rooms a case writes: what a request of a held
//! band is answered, whose turn comes, and how a wait ends.

use std::{
    cell::Cell,
    collections::HashMap,
    sync::atomic::AtomicU64,
    time::{Duration, Instant},
};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        framework::admission::edges::tests::logged,
        in_process::{place::Ticket, WorkerLists},
        PlaceRequest,
    },
    tracking::lease::{LeaseId, ReleaseReason},
};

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
    requests: 1,
    tokens: 8,
};

/// Room may have opened in `admission`'s lines for `model`: a case wakes
/// one order by the file's own call. The engine wakes every order that
/// holds a ticket ([`Tickets::reported`], [`Tickets::sweep`]).
fn wake(tickets: &Tickets, admission: &str, model: &str, room: &dyn Room, now: Instant) {
    let mut file = tickets.file.lock();
    let lent = file.under;
    file.wake(admission, model, room, lent, now);
}

/// The rooms the cases made so far: the next one's number.
static ROOMS: AtomicU64 = AtomicU64::new(0);

/// A room a case writes: one line that counts requests, with `free` of
/// them left, held for the bands from `floor` up to -1.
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
    number: u64,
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
            number: ROOMS.fetch_add(1, Ordering::Relaxed) + 1,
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
}

/// A document a case writes: its rooms by admission and model, and its
/// number.
#[derive(Debug, Default)]
struct Spec(HashMap<(&'static str, &'static str), Pool>, u64);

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
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(spec.pool().booked.get(), 1);
    assert!(!spec.pool().waits.get());

    let second = tickets.admit(&asked(-100, 2), spec.pool(), &spec, now);
    let Admitted::Held {
        id,
        max_wait_micros,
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
        Admitted::Passed {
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

/// A ticket's request, asked again at its turn, passes on the turn's
/// booking, and the ticket leaves the file. It is handed the part the turn
/// booked, the one its ticket was issued for, where it states another
/// size at its turn: what its caller ends is what was booked. Asked with
/// a ticket whose turn has not come, or that is on file no more, it is a
/// new arrival.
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
            requests: 1,
            tokens: 800,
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
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    let turned = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let waiting = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let last = held(tickets.admit(&asked(-100, 7), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);

    assert_eq!(tickets.close(&spec), Some(2));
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
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(tickets.close(&spec), None);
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
    assert_eq!(arrival, Admitted::Passed { booked: None });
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
        Admitted::Passed {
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
/// holds its band keeps its place, and the later lines decide its turn. A
/// ticket whose band the later spec holds no more, and one whose
/// admission left, has its turn at once with nothing booked. A turn
/// booked on the lines that went names their room: given up under the
/// later spec, it takes nothing off the later lines.
#[test]
fn a_pushed_spec_keeps_a_ticket_by_its_admissions_name() {
    let gone = "nightly";
    let before = Spec::of(1).with(gone, MODEL, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    assert_eq!(
        tickets.admit(&asked(-100, 0), before.pool(), &before, now),
        Admitted::Passed {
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
    // lines, and the tickets released booked nothing there.
    tickets.give_up(turned, &after, now);
    tickets.give_up(unheld, &after, now);
    assert_eq!(after.pool().booked.get(), 0);

    after.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, after.pool(), now);
    assert_eq!(
        stands(&tickets, kept),
        Some(Wait::Now),
        "by the later lines"
    );
    assert_eq!(after.pool().booked.get(), 1);
}

/// A turn books on the room of one document, and names it. Under the
/// next document its request passes with nothing booked, and a give-up
/// ends nothing: no call takes a part off lines that never held it. A
/// call that still holds the earlier document behind the next one's
/// apply changes nothing. Its wake gives no turn on lines that went, its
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
        "nothing ends on the next lines"
    );
    assert_eq!(before.pool().booked.get(), 2, "the lines that went keep it");

    // A call that read the earlier document ahead of the apply.
    before.pool().free.set(3);
    tickets.reported(&before, now);
    tickets.sweep(&before, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert_eq!(stands(&tickets, waits), None, "no turn on lines that went");
    tickets.give_up(waits, &before, now);
    assert!(tickets.waiter(waits).is_some(), "left to the upkeep");
    let late = tickets.admit(&asked(-100, 4), before.pool(), &before, now);
    assert_eq!(late, Admitted::Passed { booked: None });
    assert_eq!(before.pool().booked.get(), 2, "and no part booked");

    // The upkeep under the document in force ends the ticket given up.
    tickets.sweep(&after, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert!(tickets.waiter(waits).is_none());
}

/// Between two lists of its host a pool's lines count no worker, and a
/// request alone asks the next list. The list falls and the upkeep
/// passes: the tickets still wait. Where the room says that no list
/// stands, one ticket's turn comes with nothing booked, and the others
/// wait: its request has the next list asked. The room says it once a
/// pass of its lines.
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

    // The lines' next pass finds no list still, and says so again.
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
    assert_eq!(tickets.close(&spec), Some(1));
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
/// later spec binds its model to, whose line is full, the request passes
/// with nothing booked and takes no second ticket. A turn that stood
/// booked on another admission's room ends there, and the next ticket of
/// that order takes the room.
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
        "its line is full, and the request had its turn"
    );
    assert!(tickets.waiter(ticket).is_none(), "the ticket left the file");
    assert_eq!(room.booked.get(), 0);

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

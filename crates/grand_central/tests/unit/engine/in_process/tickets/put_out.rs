//! An arrival that may put a placed request out, in the file of tickets:
//! where the look behind its ticket's filing has the room put one out, and
//! what its ticket tells the room where its request takes the turn up.

use super::*;
use crate::{document::spec::QueuePreemptible, engine::framework::admission::BandTerms};

/// A document whose one room has no free place and holds eight tickets at
/// the most, under `entries`.
fn full(entries: BandEntries) -> Spec {
    let pool = Pool {
        entries,
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// The bands of the arrivals that asked the room of `spec` to put a
/// request out, in their order.
fn seekers(spec: &Spec) -> Vec<i32> {
    spec.pool().seekers.borrow().clone()
}

/// The bands of the requests that told the room of `spec` of their turn's
/// take-up, in their order.
fn turns(spec: &Spec) -> Vec<i32> {
    spec.pool().turns.borrow().clone()
}

/// The request of `band` that was issued the ticket `id`, asking again
/// with it.
fn again(band: i32, id: u64) -> Asked<'static> {
    Asked {
        ticket: Some(id),
        ..asked(band, id)
    }
}

/// The ask of an arrival under entries that may put a request out, as the
/// hold's road makes it: the file's own ask, and behind the ticket that it
/// files the arrival's look ([`Tickets::sought`]). It answers the ticket.
fn sought(tickets: &Tickets, asked: &Asked<'_>, spec: &Spec, now: Instant) -> u64 {
    let id = held(tickets.admit(asked, spec.pool(), spec, now));
    tickets.sought(id, spec.pool(), asked.band, now);
    id
}

/// An arrival asks its room to put a request out where its ticket stands
/// first in its order: no ticket of its band or of a higher one waits
/// ahead of it. It asks once, behind its filing. The file's own ask never
/// does.
#[test]
fn an_arrival_whose_ticket_stands_first_asks_its_room_once() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    sought(&tickets, &asked(-50, 1), &spec, now);
    assert_eq!(seekers(&spec), [-50], "no ticket waits: it stands first");
    // An arrival of the band stands behind that ticket, and so does one of
    // a lower band: the room would go to the ticket ahead.
    sought(&tickets, &asked(-50, 2), &spec, now);
    sought(&tickets, &asked(-100, 3), &spec, now);
    assert_eq!(seekers(&spec), [-50]);
    // A higher band's ticket stands ahead of them all.
    sought(&tickets, &asked(-10, 4), &spec, now);
    assert_eq!(seekers(&spec), [-50, -10]);
    held(tickets.admit(&asked(-5, 5), spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-50, -10], "the file's own ask asks nobody");
}

/// A ticket whose turn came between its filing and the look asks nobody:
/// room opened for it. Its request tells the room of the take-up all the
/// same. A number that the file holds no ticket under asks nobody either.
#[test]
fn a_ticket_that_waits_no_more_asks_nobody() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let id = held(tickets.admit(&asked(-50, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    tickets.sought(id, spec.pool(), -50, now);
    assert!(seekers(&spec).is_empty(), "its turn came");
    let passed = tickets.admit(&again(-50, id), spec.pool(), &spec, now);
    assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    assert_eq!(turns(&spec), [-50], "the look wrote the ticket's word");
    tickets.sought(id, spec.pool(), -50, now);
    assert!(seekers(&spec).is_empty(), "the ticket left the file");
}

/// The room says what there is to do, read with no lock. Where no request
/// stands listed that the arrival may put out, it asks for none, and its
/// ticket tells the room of its turn all the same. Where its own request
/// can never be listed, its ticket tells the room nothing, and it asks.
/// Where the room says no to both, neither comes.
#[test]
fn an_arrival_does_what_its_room_says_there_is_to_do() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().sought.set((true, false));
    let told = sought(&tickets, &asked(-10, 1), &spec, now);
    assert!(seekers(&spec).is_empty(), "nobody stands listed for it");
    // A higher band's ticket stands first behind its filing.
    spec.pool().sought.set((false, true));
    let untold = sought(&tickets, &asked(-5, 2), &spec, now);
    assert_eq!(seekers(&spec), [-5], "it stands first, and asks");
    spec.pool().sought.set((false, false));
    let neither = sought(&tickets, &asked(-1, 3), &spec, now);
    assert_eq!(seekers(&spec), [-5], "no to both: the file is read no more");

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    for (band, id) in [(-10, told), (-5, untold), (-1, neither)] {
        let passed = tickets.admit(&again(band, id), spec.pool(), &spec, now);
        assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    }
    assert_eq!(turns(&spec), [-10], "the one request that may be listed");
}

/// A request asked again with its number after a take of the lead looks for nobody, yet is listed.
#[test]
fn a_request_asked_again_after_a_take_of_the_lead_tells_its_room_of_its_turn() {
    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        reserved_share: 0.0,
    };
    let entries = BandEntries::of([entry]).putting_out([(true, QueuePreemptible::Never)]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let term = |term: u64| term << LeaseId::MINTED_UNDER;
    let first = Asked {
        minted_under: term(1),
        ..asked(-100, 1)
    };
    let id = held(tickets.admit(&first, spec.pool(), &spec, now));
    let looked = seekers(&spec);
    assert!(tickets.lead_taken(&spec, term(3), now));

    let asked_again = Asked {
        ticket: Some(id),
        minted_under: term(3),
        ..asked(-100, 1)
    };
    assert_eq!(
        held(tickets.admit(&asked_again, spec.pool(), &spec, now)),
        id
    );
    assert_eq!(seekers(&spec), looked, "it looks for nobody");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let passed = tickets.admit(&asked_again, spec.pool(), &spec, now);
    assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    assert_eq!(turns(&spec), [-100], "listed, so it can be put out");
}

/// An arrival behind a starved ticket asks nobody, whatever its band: room
/// that opens goes to the starved ticket first. Under the threshold the
/// lower ticket is not ahead of it, and it asks.
#[test]
fn an_arrival_behind_a_starved_ticket_asks_nobody() {
    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        reserved_share: 0.0,
    };
    let spec = full(BandEntries::of([entry]));
    let (tickets, now) = (Tickets::default(), Instant::now());
    held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let starved = now + Duration::from_millis(500);
    sought(&tickets, &asked(-10, 2), &spec, starved);
    assert!(seekers(&spec).is_empty(), "the low ticket is starved");

    let spec = full(BandEntries::of([entry]));
    let tickets = Tickets::default();
    held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let under = now + Duration::from_millis(499);
    sought(&tickets, &asked(-10, 2), &spec, under);
    assert_eq!(seekers(&spec), [-10], "a millisecond under the threshold");
}

/// The ticket of such an arrival tells its room where its request takes
/// the turn up, and counts its end as any ticket does. A ticket that
/// nobody looked for tells nothing.
#[test]
fn a_ticket_filed_so_tells_its_room_of_its_turns_take_up() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let told = sought(&tickets, &asked(-50, 1), &spec, now);
    let plain = held(tickets.admit(&asked(-50, 2), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(
        turns(&spec).is_empty(),
        "a turn that came tells nothing yet"
    );
    for id in [told, plain] {
        let passed = tickets.admit(&again(-50, id), spec.pool(), &spec, now);
        assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    }
    assert_eq!(turns(&spec), [-50], "the one ticket that was filed so");
    let ends: Vec<_> = ended(spec.pool()).into_iter().map(|end| end.1).collect();
    assert_eq!(ends, [TicketEnd::Turn, TicketEnd::Turn]);
}

/// A turn that comes to such a ticket starved is counted as aged, and the
/// room is told nothing of that request: the ticket keeps one word of its
/// end.
#[test]
fn a_starved_turn_tells_the_room_nothing() {
    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        reserved_share: 0.0,
    };
    let spec = full(BandEntries::of([entry]));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = sought(&tickets, &asked(-100, 1), &spec, now);
    let starved = now + Duration::from_millis(500);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), starved);
    let passed = tickets.admit(&again(-100, low), spec.pool(), &spec, starved);
    assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    assert!(turns(&spec).is_empty());
    let ends: Vec<_> = ended(spec.pool()).into_iter().map(|end| end.1).collect();
    assert_eq!(ends, [TicketEnd::Aged]);
}

/// A turn tells the room only where its request takes it up with its part
/// booked on that room. One that came with nothing booked, at a pool that
/// held no worker, tells the room nothing: its request books no part there,
/// and no arrival would free room by putting it out.
#[test]
fn a_turn_taken_up_with_nothing_booked_tells_the_room_nothing() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let id = sought(&tickets, &asked(-50, 1), &spec, now);
    // The pool holds no worker: the ticket's turn comes with nothing booked.
    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let passed = tickets.admit(&again(-50, id), spec.pool(), &spec, now);
    assert_eq!(passed, Admitted::Passed { booked: None });
    assert!(turns(&spec).is_empty(), "nothing stands booked for it");
}

/// A later document may let a band's request be listed where the document
/// that filed its ticket did not, and the other way round. A ticket that the
/// later document keeps reads the later room's word at the apply: its
/// request tells that room where it takes the turn up, or tells it nothing.
#[test]
fn a_kept_ticket_reads_the_later_documents_word_at_the_apply() {
    let before = full(BandEntries::NONE);
    before.pool().sought.set((false, false));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let unlisted = sought(&tickets, &asked(-50, 1), &before, now);
    let after = full(BandEntries::NONE).later();
    tickets.pushing().applied(&after, now);
    after.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, after.pool(), now);
    let passed = tickets.admit(&again(-50, unlisted), after.pool(), &after, now);
    assert!(
        matches!(passed, Admitted::Passed { booked: Some(_) }),
        "{passed:?}"
    );
    assert_eq!(turns(&after), [-50], "the later document says yes");

    // A ticket filed under the word, kept by a document without it.
    let listed = sought(&tickets, &asked(-50, 2), &after, now);
    let last = full(BandEntries::NONE).later().later();
    last.pool().sought.set((false, false));
    tickets.pushing().applied(&last, now);
    last.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, last.pool(), now);
    let passed = tickets.admit(&again(-50, listed), last.pool(), &last, now);
    assert!(
        matches!(passed, Admitted::Passed { booked: Some(_) }),
        "{passed:?}"
    );
    assert!(turns(&last).is_empty(), "the later document says no");
}

/// An arrival lent another document than the file stands under asks no
/// starved ticket: the push may have moved the tickets to other queues.
#[test]
fn an_arrival_whose_document_is_not_the_files_asks_nobody() {
    let before = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let id = held(tickets.admit(&asked(-50, 1), before.pool(), &before, now));
    let after = full(BandEntries::NONE).later();
    tickets.pushing().applied(&after, now);
    tickets.sought(id, before.pool(), -50, now);
    assert!(seekers(&before).is_empty(), "a push came between");
    assert!(seekers(&after).is_empty());

    let last = full(BandEntries::NONE).later().later();
    let ahead = sought(&tickets, &asked(-10, 2), &last, now);
    assert!(seekers(&last).is_empty(), "its document is not in force");
    assert_eq!(stands(&tickets, ahead), None, "it waits all the same");
}

/// A deferred seek claimed by an earlier `File::left` inside `let_go` or
/// `sweep` must be dropped before releasing the file lock if a later step of
/// the same locked pass already granted that ticket its turn.
#[test]
fn a_deferred_seek_turned_later_in_the_same_locked_pass_does_not_evict() {
    // 1) `let_go` (`leave_as_given_up`): first leaving ticket claims the
    //    deferred head while `book` loses once; second leaving ticket grants
    //    the head its turn in the same locked pass.
    {
        let spec = full(BandEntries::NONE);
        let (tickets, now) = (Tickets::default(), Instant::now());
        let gateway = GatewayId(7);
        let gw_asked = |seed| Asked {
            gateway,
            ..asked(-100, seed)
        };
        let _w1 = held(tickets.admit(&gw_asked(1), spec.pool(), &spec, now));
        let _w2 = held(tickets.admit(&gw_asked(2), spec.pool(), &spec, now));

        spec.pool().unbooking.set(true);
        let head = sought(&tickets, &asked(-10, 3), &spec, now);
        assert!(seekers(&spec).is_empty(), "deferred while unbooking");
        spec.pool().unbooking.set(false);

        // Room has 1 free slot, but the first `wake` loses once (claiming
        // `head` as deferred) before the second `left` turns `head`.
        spec.pool().free.set(1);
        spec.pool().loses.set(1);
        assert!(tickets.let_go(gateway, &spec, now));
        assert_eq!(
            stands(&tickets, head),
            Some(Wait::Now),
            "later left() in let_go granted head its turn"
        );
        assert!(
            seekers(&spec).is_empty(),
            "turned head must not trigger an unnecessary eviction after let_go"
        );
    }

    // 2) `sweep`: a stale waiting ticket's `left` claims the deferred head
    //    while `book` loses once, then `wake_all` in the same locked pass
    //    grants the head its turn.
    {
        let spec = full(BandEntries::NONE);
        let (tickets, now) = (Tickets::default(), Instant::now());
        let _stale = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

        // File the high-band head later so only `_stale` expires at `later`.
        let later_issue = now + Duration::from_secs(60);
        spec.pool().unbooking.set(true);
        let head = sought(&tickets, &asked(-10, 2), &spec, later_issue);
        assert!(seekers(&spec).is_empty(), "deferred while unbooking");
        spec.pool().unbooking.set(false);

        let sweep_at = now + TERMS.queue_timeout + DISPATCH_TTL;
        spec.pool().free.set(1);
        spec.pool().loses.set(1);
        tickets.sweep(&spec, sweep_at);
        assert_eq!(
            stands(&tickets, head),
            Some(Wait::Now),
            "wake_all in sweep granted head its turn"
        );
        assert!(
            seekers(&spec).is_empty(),
            "turned head must not trigger an unnecessary eviction after sweep"
        );
    }
}

/// In a multi-order `seek_all` pass, each deferred candidate must be
/// revalidated under the file lock right before claiming its eviction attempt:
/// if an earlier eviction's synchronous callback cancels, turns, or advances
/// the document past a later candidate, that later candidate must not evict.
#[test]
fn a_deferred_seek_canceled_or_turned_by_an_earlier_eviction_in_seek_all_does_not_evict() {
    const MODEL_B: &str = "model-b";

    struct HookRoom<'a, F: Fn(&'static str)> {
        model: &'static str,
        pool: &'a Pool,
        on_put_out: &'a F,
    }

    impl<F: Fn(&'static str)> Room for HookRoom<'_, F> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn unbooking_closed(&self) -> bool {
            self.pool.unbooking_closed()
        }
        fn unstaffed(&self) -> bool {
            self.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.pool.unlisted()
        }
        fn number(&self) -> u64 {
            self.pool.number()
        }
        fn waits(&self, any: bool) {
            self.pool.waits(any);
        }
        fn terms(&self) -> Terms {
            self.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.pool.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.pool.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.put_out(part, pools, band)
        }
        fn put_out_checked(&self, part: Part, pools: u8, band: i32) -> PutOut {
            let res = self.pool.put_out_checked(part, pools, band);
            if !matches!(res, PutOut::Deferred) {
                (self.on_put_out)(self.model);
            }
            res
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.pool.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.pool.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            self.pool.owing()
        }
    }

    struct HookRooms<'a, F: Fn(&'static str)> {
        spec: &'a Spec,
        on_put_out: F,
    }

    impl<F: Fn(&'static str)> Rooms for HookRooms<'_, F> {
        type Room<'a>
            = HookRoom<'a, F>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let ((_, m), pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(HookRoom {
                model: m,
                pool,
                on_put_out: &self.on_put_out,
            })
        }

        fn number(&self) -> u64 {
            self.spec.number()
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let two_orders = || {
        let make_pool = || Pool {
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        let spec = Spec::default().with(ADMISSION, MODEL, make_pool()).with(
            ADMISSION,
            MODEL_B,
            make_pool(),
        );
        let (tickets, now) = (Tickets::default(), Instant::now());
        spec.0[&(ADMISSION, MODEL)].unbooking.set(true);
        spec.0[&(ADMISSION, MODEL_B)].unbooking.set(true);
        let ask_a = asked(-10, 1);
        let ask_b = Asked {
            model: MODEL_B,
            ..asked(-10, 2)
        };
        let head_a = held(tickets.admit(&ask_a, &spec.0[&(ADMISSION, MODEL)], &spec, now));
        tickets.sought(head_a, &spec.0[&(ADMISSION, MODEL)], -10, now);
        let head_b = held(tickets.admit(&ask_b, &spec.0[&(ADMISSION, MODEL_B)], &spec, now));
        tickets.sought(head_b, &spec.0[&(ADMISSION, MODEL_B)], -10, now);
        spec.0[&(ADMISSION, MODEL)].unbooking.set(false);
        spec.0[&(ADMISSION, MODEL_B)].unbooking.set(false);
        (spec, tickets, now, head_a, head_b)
    };

    // (a) First eviction synchronously cancels the second order's head.
    {
        let (spec, tickets, now, head_a, head_b) = two_orders();
        let wrapped = HookRooms {
            spec: &spec,
            on_put_out: |first_model| {
                let other = if first_model == MODEL { head_b } else { head_a };
                tickets.give_up(other, &spec, now);
            },
        };
        tickets.reported(&wrapped, now);
        let total = spec.0[&(ADMISSION, MODEL)].seekers.borrow().len()
            + spec.0[&(ADMISSION, MODEL_B)].seekers.borrow().len();
        assert_eq!(
            total, 1,
            "canceled second deferred head must not execute an eviction"
        );
    }

    // (b) First eviction synchronously grants the second order's head its turn.
    {
        let (spec, tickets, now, head_a, head_b) = two_orders();
        let turned_other = Cell::new(0u64);
        let wrapped = HookRooms {
            spec: &spec,
            on_put_out: |first_model| {
                let (other_model, other_id) = if first_model == MODEL {
                    (MODEL_B, head_b)
                } else {
                    (MODEL, head_a)
                };
                let other_pool = &spec.0[&(ADMISSION, other_model)];
                other_pool.free.set(1);
                wake(&tickets, ADMISSION, other_model, other_pool, now);
                turned_other.set(other_id);
            },
        };
        tickets.reported(&wrapped, now);
        assert_eq!(
            stands(&tickets, turned_other.get()),
            Some(Wait::Now),
            "second deferred head received its turn during first eviction"
        );
        let total = spec.0[&(ADMISSION, MODEL)].seekers.borrow().len()
            + spec.0[&(ADMISSION, MODEL_B)].seekers.borrow().len();
        assert_eq!(
            total, 1,
            "turned second deferred head must not execute an eviction"
        );
    }

    // (c) First eviction synchronously advances the applied document.
    {
        let (spec, tickets, now, _head_a, _head_b) = two_orders();
        let next = full(BandEntries::NONE).later();
        let wrapped = HookRooms {
            spec: &spec,
            on_put_out: |_| {
                tickets.pushing().applied(&next, now);
            },
        };
        tickets.reported(&wrapped, now);
        let total = spec.0[&(ADMISSION, MODEL)].seekers.borrow().len()
            + spec.0[&(ADMISSION, MODEL_B)].seekers.borrow().len();
        assert_eq!(
            total, 1,
            "stale-document second deferred head must not execute an eviction"
        );
    }
}

/// If a later order's `refresh_unobservable` panics inside `File::wake_all`,
/// an earlier order's `Seek::Deferred` head must remain `Deferred` (not
/// pre-claimed) so the next `sweep` still executes its preemption attempt.
#[test]
fn a_refresh_panic_in_wake_all_does_not_consume_another_orders_deferred_seek() {
    const MODEL_B: &str = "model-b";

    struct PanicOnSecondRefresh {
        spec: Spec,
        panic_on_call: Cell<u32>,
        calls: Cell<u32>,
    }

    impl Rooms for PanicOnSecondRefresh {
        type Room<'a>
            = &'a Pool
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<&'a Pool> {
            self.spec.room(admission, model, pools)
        }

        fn refresh_unobservable(&self, _room: &Self::Room<'_>) {
            let call = self.calls.get() + 1;
            self.calls.set(call);
            assert_ne!(
                self.panic_on_call.get(),
                call,
                "simulated unobservable refresh panic on second order in wake_all"
            );
        }

        fn number(&self) -> u64 {
            self.spec.number()
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let make_pool = || Pool {
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec =
        Spec::default()
            .with(ADMISSION, MODEL, make_pool())
            .with(ADMISSION, MODEL_B, make_pool());
    let (tickets, now) = (Tickets::default(), Instant::now());

    spec.0[&(ADMISSION, MODEL)].unbooking.set(true);
    spec.0[&(ADMISSION, MODEL_B)].unbooking.set(true);
    let ask_a = asked(-10, 1);
    let ask_b = Asked {
        model: MODEL_B,
        ..asked(-10, 2)
    };
    let head_a = held(tickets.admit(&ask_a, &spec.0[&(ADMISSION, MODEL)], &spec, now));
    tickets.sought(head_a, &spec.0[&(ADMISSION, MODEL)], -10, now);
    let head_b = held(tickets.admit(&ask_b, &spec.0[&(ADMISSION, MODEL_B)], &spec, now));
    tickets.sought(head_b, &spec.0[&(ADMISSION, MODEL_B)], -10, now);
    spec.0[&(ADMISSION, MODEL)].unbooking.set(false);
    spec.0[&(ADMISSION, MODEL_B)].unbooking.set(false);

    // Note: `sweep` calls `hand_owed` (2 refreshes) then `wake_all` (2 refreshes).
    // Panic on the 4th refresh call, which is the 2nd order inside `wake_all`
    // right after the 1st order's deferred head has been collected.
    let wrapped = PanicOnSecondRefresh {
        spec,
        panic_on_call: Cell::new(4),
        calls: Cell::new(0),
    };
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tickets.sweep(&wrapped, now);
    }));
    assert!(
        unwound.is_err(),
        "second order refresh in wake_all panicked"
    );
    assert!(wrapped.spec.0[&(ADMISSION, MODEL)]
        .seekers
        .borrow()
        .is_empty());
    assert!(wrapped.spec.0[&(ADMISSION, MODEL_B)]
        .seekers
        .borrow()
        .is_empty());

    // Subsequent sweep with panic disarmed must still execute BOTH deferred heads.
    wrapped.panic_on_call.set(0);
    tickets.sweep(&wrapped, now);
    assert_eq!(
        *wrapped.spec.0[&(ADMISSION, MODEL)].seekers.borrow(),
        [-10],
        "first order's deferred seek survived the wake_all refresh panic"
    );
    assert_eq!(
        *wrapped.spec.0[&(ADMISSION, MODEL_B)].seekers.borrow(),
        [-10],
        "second order's deferred seek executed on subsequent sweep"
    );
}

/// If a deferred candidate fails revalidation because a higher-priority
/// non-preempting ticket temporarily jumped ahead of it, it must stay
/// `Seek::Deferred` rather than being permanently marked `Seek::Claimed`, so
/// canceling the newcomer restores its unattempted preemption.
#[test]
fn a_deferred_seek_displaced_by_a_higher_band_ticket_stays_deferred_until_head_again() {
    const MODEL_B: &str = "model-b";

    struct HookRoom<'a, F: Fn(&'static str)> {
        model: &'static str,
        pool: &'a Pool,
        on_put_out: &'a F,
    }

    impl<F: Fn(&'static str)> Room for HookRoom<'_, F> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn unbooking_closed(&self) -> bool {
            self.pool.unbooking_closed()
        }
        fn unstaffed(&self) -> bool {
            self.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.pool.unlisted()
        }
        fn number(&self) -> u64 {
            self.pool.number()
        }
        fn waits(&self, any: bool) {
            self.pool.waits(any);
        }
        fn terms(&self) -> Terms {
            self.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.pool.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.pool.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.put_out(part, pools, band)
        }
        fn put_out_checked(&self, part: Part, pools: u8, band: i32) -> PutOut {
            let res = self.pool.put_out_checked(part, pools, band);
            if !matches!(res, PutOut::Deferred) {
                (self.on_put_out)(self.model);
            }
            res
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.pool.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.pool.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            self.pool.owing()
        }
    }

    struct HookRooms<'a, F: Fn(&'static str)> {
        spec: &'a Spec,
        on_put_out: F,
    }

    impl<F: Fn(&'static str)> Rooms for HookRooms<'_, F> {
        type Room<'a>
            = HookRoom<'a, F>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let ((_, m), pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(HookRoom {
                model: m,
                pool,
                on_put_out: &self.on_put_out,
            })
        }

        fn number(&self) -> u64 {
            self.spec.number()
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let make_pool = || Pool {
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec =
        Spec::default()
            .with(ADMISSION, MODEL, make_pool())
            .with(ADMISSION, MODEL_B, make_pool());
    let (tickets, now) = (Tickets::default(), Instant::now());

    spec.0[&(ADMISSION, MODEL)].unbooking.set(true);
    spec.0[&(ADMISSION, MODEL_B)].unbooking.set(true);
    let ask_a = asked(-10, 1);
    let ask_b = Asked {
        model: MODEL_B,
        ..asked(-10, 2)
    };
    let head_a = held(tickets.admit(&ask_a, &spec.0[&(ADMISSION, MODEL)], &spec, now));
    tickets.sought(head_a, &spec.0[&(ADMISSION, MODEL)], -10, now);
    let head_b = held(tickets.admit(&ask_b, &spec.0[&(ADMISSION, MODEL_B)], &spec, now));
    tickets.sought(head_b, &spec.0[&(ADMISSION, MODEL_B)], -10, now);
    spec.0[&(ADMISSION, MODEL)].unbooking.set(false);
    spec.0[&(ADMISSION, MODEL_B)].unbooking.set(false);

    // During the first order's eviction, file a higher-priority non-preempting
    // ticket (`-5`) ahead of the second order's deferred `-10` head.
    let newcomer = Cell::new(0u64);
    let displaced_model = Cell::new("");
    let wrapped = HookRooms {
        spec: &spec,
        on_put_out: |first_model| {
            let other_model = if first_model == MODEL { MODEL_B } else { MODEL };
            let other_pool = &spec.0[&(ADMISSION, other_model)];
            let higher = Asked {
                model: other_model,
                ..asked(-5, 3)
            };
            let id = held(tickets.admit(&higher, other_pool, &spec, now));
            newcomer.set(id);
            displaced_model.set(other_model);
        },
    };
    tickets.reported(&wrapped, now);
    let displaced = displaced_model.get();
    assert!(!displaced.is_empty());
    assert!(
        spec.0[&(ADMISSION, displaced)].seekers.borrow().is_empty(),
        "displaced deferred head must not evict behind a higher-priority newcomer"
    );

    // Cancel the higher-priority newcomer: the original `-10` head must still
    // be `Seek::Deferred` and execute its unattempted eviction now.
    tickets.give_up(newcomer.get(), &spec, now);
    assert_eq!(
        *spec.0[&(ADMISSION, displaced)].seekers.borrow(),
        [-10],
        "canceling the higher-priority newcomer must restore the displaced head's deferred eviction"
    );
}

/// A deferred preemption check that races an unlisted wake keeps `Seek::Deferred`
/// and runs once the unbook hold clears and the ticket returns to waiting.
#[test]
fn a_deferred_seek_racing_an_unlisted_wake_survives_and_evicts() {
    use std::rc::Rc;

    let spec = Rc::new(Spec::of(0));
    let tickets = Rc::new(Tickets::default());
    let now = Instant::now();

    spec.pool().unbooking.set(true);
    let head = held(tickets.admit(&asked(-10, 1), spec.pool(), &*spec, now));

    // Between `put_out_checked` returning `PutOut::Deferred` and `file.defer_seek`,
    // an unlisted sweep transitions `head` to `Stands::Asked`.
    let spec_hook = Rc::clone(&spec);
    let tickets_hook = Rc::clone(&tickets);
    at_the_seek_deferred(move || {
        spec_hook.pool().unlisted.set(true);
        tickets_hook.sweep(&*spec_hook, now);
    });
    tickets.sought(head, spec.pool(), -10, now);
    assert_eq!(stands(&tickets, head), Some(Wait::Now));

    // The unbook hold clears and the asked ticket returns with no free room: it
    // returns to `Waiting` and its deferred preemption must run, not stay stranded.
    spec.pool().unbooking.set(false);
    let again = Asked {
        ticket: Some(head),
        ..asked(-10, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &*spec, now);
    assert!(matches!(
        answer,
        Admitted::Held {
            id,
            filed: false,
            ..
        } if id == head
    ));
    tickets.reported(&*spec, now);
    assert_eq!(
        *spec.pool().seekers.borrow(),
        [-10],
        "deferred seek must not stay stranded in Seek::Claimed after an unlisted wake"
    );
}

/// Rearming a put-back ticket after an unlisted wake keeps host ownership across
/// waiter replacement so dropping `Preemptible` does not discard the live ticket.
#[test]
fn a_rearmed_asked_ticket_keeps_host_ownership_against_give_up_untaken() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

    spec.pool().unlisted.set(true);
    tickets.sweep(&spec, now);
    assert_eq!(stands(&tickets, id), Some(Wait::Now));

    // Host finishes `turn_of` on the asked wake, marking the waiter taken.
    let waiter = tickets.waiter(id).expect("ticket on file");
    waiter.take();
    drop(waiter);

    // Retry over a full replacement pool rearms the ticket back to `Waiting`.
    let again = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, now);
    assert!(matches!(
        answer,
        Admitted::Held {
            id: held_id,
            filed: false,
            ..
        } if held_id == id
    ));

    // Dropping the original `Preemptible` before starting the next wait must not drop the ticket.
    assert!(tickets.give_up_untaken(id, &spec, now));
    assert!(
        tickets.waiter(id).is_some(),
        "rearmed ticket must keep host ownership when give_up_untaken runs"
    );
}

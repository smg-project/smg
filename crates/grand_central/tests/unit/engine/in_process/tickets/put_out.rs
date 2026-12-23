use super::*;
use crate::{document::spec::QueuePreemptible, engine::framework::admission::BandTerms};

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

fn seekers(spec: &Spec) -> Vec<i32> {
    spec.pool().seekers.borrow().clone()
}

fn turns(spec: &Spec) -> Vec<i32> {
    spec.pool().turns.borrow().clone()
}

fn again(band: i32, id: u64) -> Asked<'static> {
    Asked {
        ticket: Some(id),
        ..asked(band, id)
    }
}

fn sought(tickets: &Tickets, asked: &Asked<'_>, spec: &Spec, now: Instant) -> u64 {
    let id = held(tickets.admit(asked, spec.pool(), spec, now));
    tickets.sought(id, spec.pool(), asked.band, now);
    id
}

#[test]
fn an_arrival_whose_ticket_stands_first_asks_its_room_once() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    sought(&tickets, &asked(-50, 1), &spec, now);
    assert_eq!(seekers(&spec), [-50], "no ticket waits: it stands first");
    sought(&tickets, &asked(-50, 2), &spec, now);
    sought(&tickets, &asked(-100, 3), &spec, now);
    assert_eq!(seekers(&spec), [-50]);
    sought(&tickets, &asked(-10, 4), &spec, now);
    assert_eq!(seekers(&spec), [-50, -10]);
    held(tickets.admit(&asked(-5, 5), spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-50, -10], "the file's own ask asks nobody");
}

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

#[test]
fn an_arrival_does_what_its_room_says_there_is_to_do() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().sought.set((true, false));
    let told = sought(&tickets, &asked(-10, 1), &spec, now);
    assert!(seekers(&spec).is_empty(), "nobody stands listed for it");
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

#[test]
fn a_request_asked_again_after_a_take_of_the_lead_tells_its_room_of_its_turn() {
    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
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

#[test]
fn an_arrival_behind_a_starved_ticket_asks_nobody() {
    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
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

#[test]
fn a_starved_turn_tells_the_room_nothing() {
    let entry = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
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

#[test]
fn a_turn_taken_up_with_nothing_booked_tells_the_room_nothing() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let id = sought(&tickets, &asked(-50, 1), &spec, now);
    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let passed = tickets.admit(&again(-50, id), spec.pool(), &spec, now);
    assert_eq!(passed, Admitted::Passed { booked: None });
    assert!(turns(&spec).is_empty(), "nothing stands booked for it");
}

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

#[test]
fn a_deferred_seek_turned_later_in_the_same_locked_pass_does_not_evict() {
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

        spec.pool().free.set(1);
        // The first booking fails, so head is handed back deferred and a later step turns it.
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

    {
        let spec = full(BandEntries::NONE);
        let (tickets, now) = (Tickets::default(), Instant::now());
        let _stale = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

        let later_issue = now + Duration::from_secs(60);
        spec.pool().unbooking.set(true);
        let head = sought(&tickets, &asked(-10, 2), &spec, later_issue);
        assert!(seekers(&spec).is_empty(), "deferred while unbooking");
        spec.pool().unbooking.set(false);

        let sweep_at = now + TERMS.queue_timeout + DISPATCH_TTL;
        spec.pool().free.set(1);
        // The first booking fails, so head is handed back deferred and a later step turns it.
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
        fn put_out_checked(&self, part: Part, pools: u8, band: i32, aged: bool) -> PutOut {
            let res = self.pool.put_out_checked(part, pools, band, aged);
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

        fn needs_unobservable_refresh(&self, _room: &Self::Room<'_>) -> bool {
            true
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

    let wrapped = PanicOnSecondRefresh {
        spec,
        // Each order refreshes once in wake_all: call 2 is wake_all's second order.
        panic_on_call: Cell::new(2),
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
        fn put_out_checked(&self, part: Part, pools: u8, band: i32, aged: bool) -> PutOut {
            let res = self.pool.put_out_checked(part, pools, band, aged);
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

    tickets.give_up(newcomer.get(), &spec, now);
    assert_eq!(
        *spec.0[&(ADMISSION, displaced)].seekers.borrow(),
        [-10],
        "canceling the higher-priority newcomer must restore the displaced head's deferred eviction"
    );
}

#[test]
fn waiting_tickets_promoted_to_head_seek_once_across_turn_cancel_timeout_and_starved_exit() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);

    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let t1 = held(tickets.admit(&asked(-5, 1), spec.pool(), &spec, now));
    let t2 = held(tickets.admit(&asked(-5, 2), spec.pool(), &spec, now));
    let t3 = held(tickets.admit(&asked(-5, 3), spec.pool(), &spec, now));
    let t4 = held(tickets.admit(&asked(-5, 4), spec.pool(), &spec, now));
    let low = held(tickets.admit(&asked(-50, 5), spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-5], "only the initial head sought");

    spec.pool().free.set(1);
    tickets.reported(&spec, now);
    assert_eq!(stands(&tickets, t1), Some(Wait::Now), "head took its turn");
    assert_eq!(
        seekers(&spec),
        [-5, -5],
        "promoted second ticket sought after first took its turn"
    );

    tickets.reported(&spec, now);
    assert_eq!(
        seekers(&spec),
        [-5, -5],
        "promoted head must not seek more than once"
    );

    assert!(tickets.give_up(t2, &spec, now));
    assert_eq!(
        seekers(&spec),
        [-5, -5, -5],
        "promoted third ticket sought after head canceled"
    );

    assert!(matches!(tickets.waited(t3, &spec, now), Waited::Hint(_)));
    assert_eq!(
        seekers(&spec),
        [-5, -5, -5, -5],
        "promoted fourth ticket sought after head timed out"
    );

    assert!(tickets.give_up(t4, &spec, now));
    assert_eq!(
        seekers(&spec),
        [-5, -5, -5, -5],
        "lower non-preempting ticket must not seek when promoted to head"
    );
    assert!(tickets.give_up(low, &spec, now));

    let spec = full(entries);
    let tickets = Tickets::default();
    let _starved = held(tickets.admit(&asked(-50, 10), spec.pool(), &spec, now));
    let later = now + Duration::from_millis(500);
    let high = held(tickets.admit(&asked(-5, 11), spec.pool(), &spec, later));
    assert!(
        seekers(&spec).is_empty(),
        "blocked while low ticket is starved"
    );

    spec.pool().free.set(1);
    tickets.reported(&spec, later);
    assert_eq!(
        seekers(&spec),
        [-5],
        "high ticket sought once starved lower ticket took its turn"
    );
    assert!(tickets.give_up(high, &spec, later));

    let spec = full(entries);
    let tickets = Tickets::default();
    let _starved = held(tickets.admit(&asked(-50, 12), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-5, 13), spec.pool(), &spec, later));
    assert!(
        seekers(&spec).is_empty(),
        "blocked while low ticket is starved"
    );
    spec.pool().free.set(1);
    let _behind = held(tickets.admit(&asked(-5, 14), spec.pool(), &spec, later));
    assert_eq!(
        seekers(&spec),
        [-5],
        "starved_ahead during admit unblocks deferred head once starved ticket leaves"
    );
    assert!(tickets.give_up(high, &spec, later));

    let spec = full(entries);
    let tickets = Tickets::default();
    let term = |term: u64| term << LeaseId::MINTED_UNDER;
    let first = Asked {
        minted_under: term(1),
        ..asked(-5, 20)
    };
    let carried = held(tickets.admit(&first, spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-5]);
    assert!(tickets.lead_taken(&spec, term(3), now));
    let restated = Asked {
        ticket: Some(carried),
        minted_under: term(3),
        ..asked(-5, 20)
    };
    assert_eq!(
        held(tickets.admit(&restated, spec.pool(), &spec, now)),
        carried
    );
    tickets.reported(&spec, now);
    assert_eq!(
        seekers(&spec),
        [-5],
        "ticket re-asked with stated id must not seek on subsequent wakes"
    );

    let spec = full(entries);
    let tickets = Tickets::default();
    let put_back_asked = Asked {
        minted_under: PUT_BACK,
        wait_left: Some(Duration::from_secs(5)),
        ..asked(-5, 30)
    };
    let _pb = held(tickets.admit(&put_back_asked, spec.pool(), &spec, now));
    tickets.reported(&spec, now);
    assert!(
        seekers(&spec).is_empty(),
        "put-back ticket in a can_preempt queue must never seek"
    );
}

#[test]
fn expired_promoted_head_does_not_seek_when_earlier_ticket_times_out() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);

    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let t1 = held(tickets.admit(&asked(-5, 1), spec.pool(), &spec, now));
    let t2 = held(tickets.admit(&asked(-5, 2), spec.pool(), &spec, now));
    let t3 = held(tickets.admit(
        &asked(-5, 3),
        spec.pool(),
        &spec,
        now + Duration::from_secs(5),
    ));
    assert_eq!(seekers(&spec), [-5], "initial head sought once");

    let expired = now + Duration::from_secs(10);
    assert!(matches!(
        tickets.waited(t1, &spec, expired),
        Waited::Hint(_)
    ));
    assert_eq!(
        seekers(&spec),
        [-5],
        "expired promoted ticket must not seek before its own timeout runs"
    );

    assert!(matches!(
        tickets.waited(t2, &spec, expired),
        Waited::Hint(_)
    ));
    assert_eq!(
        seekers(&spec),
        [-5, -5],
        "unexpired third ticket seeks once promoted past the expired second ticket"
    );
    assert!(tickets.give_up(t3, &spec, expired));
}

#[test]
fn promoted_head_past_its_own_starvation_threshold_still_seeks() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 1_000,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);

    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let t1 = held(tickets.admit(&asked(-5, 1), spec.pool(), &spec, now));
    let t2 = held(tickets.admit(&asked(-5, 2), spec.pool(), &spec, now));
    let low = held(tickets.admit(&asked(-50, 3), spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-5]);

    let high_aged = now + Duration::from_millis(500);
    assert!(tickets.give_up(t1, &spec, high_aged));
    assert_eq!(
        seekers(&spec),
        [-5, -5],
        "promoted head past its own starvation threshold must still seek when no other ticket is starved"
    );
    assert!(tickets.give_up(t2, &spec, high_aged));

    let t3 = held(tickets.admit(&asked(-5, 4), spec.pool(), &spec, high_aged));
    let low_aged = now + Duration::from_millis(1_000);
    let t4 = held(tickets.admit(&asked(-5, 5), spec.pool(), &spec, low_aged));
    assert_eq!(seekers(&spec), [-5, -5, -5]);
    assert!(tickets.give_up(t3, &spec, low_aged));
    assert_eq!(
        seekers(&spec),
        [-5, -5, -5],
        "a starved lower-band ticket must still block the promoted high head"
    );
    assert!(tickets.give_up(low, &spec, low_aged));
    assert_eq!(
        seekers(&spec),
        [-5, -5, -5, -5],
        "high head seeks once the starved lower-band ticket leaves"
    );
    assert!(tickets.give_up(t4, &spec, low_aged));
}

#[test]
fn starved_exit_with_arrived_caller_seeks_unblocked_deferred_head() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-20, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -21),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);

    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let _starved = held(tickets.admit(&asked(-50, 1), spec.pool(), &spec, now));
    let later = now + Duration::from_millis(500);
    let mid = held(tickets.admit(&asked(-15, 2), spec.pool(), &spec, later));
    assert!(seekers(&spec).is_empty(), "blocked by starved low ticket");

    spec.pool().free.set(2);
    let answer = tickets.admit(&asked(-5, 3), spec.pool(), &spec, later);
    assert!(
        matches!(answer, Admitted::Arrived { .. }),
        "higher arrival takes the second free slot: {answer:?}"
    );
    assert_eq!(
        seekers(&spec),
        [-15],
        "starved_ahead unblocking seeks the deferred head even on Admitted::Arrived"
    );
    assert!(tickets.give_up(mid, &spec, later));
}

#[test]
fn non_fifo_lines_up_and_full_queue_starved_exit_promote_deferred_head_once() {
    let best_fit_entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 10_000,
            queue_size: 8,
            queue_order: QueueOrder::BestFit,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);

    let make_best_fit = || {
        let pool = Pool {
            by_tokens: Cell::new(true),
            entries: best_fit_entries,
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };
    let of_tokens = |seed: u64, tokens: u32| Asked {
        part: Part {
            tokens,
            uncached: 0,
            output: 0,
        },
        ..asked(-5, seed)
    };

    // Case 1: lines_up -> fits_behind turns old head t1, promoting deferred head t2 (head != id).
    let spec = make_best_fit();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let t1 = held(tickets.admit(&of_tokens(1, 32), spec.pool(), &spec, now));
    let t2 = held(tickets.admit(&of_tokens(2, 64), spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-5]);
    spec.pool().free.set(32);
    let _t3 = held(tickets.admit(&of_tokens(3, 16), spec.pool(), &spec, now));
    assert_eq!(
        stands(&tickets, t1),
        Some(Wait::Now),
        "lines_up best-fit pass turned old head t1"
    );
    assert_eq!(
        seekers(&spec),
        [-5, -5],
        "promoted deferred head t2 sought once after lines_up turned t1"
    );
    assert!(tickets.give_up(t2, &spec, now));

    // Case 2: lines_up turns old head t1, leaving the arrival itself at head (head == id).
    let spec = make_best_fit();
    let tickets = Tickets::default();
    let t1 = held(tickets.admit(&of_tokens(10, 32), spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-5]);
    spec.pool().free.set(32);
    let t2 = held(tickets.admit(&of_tokens(11, 16), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, t1), Some(Wait::Now));
    assert_eq!(
        seekers(&spec),
        [-5, -5],
        "arrival promoted to head by lines_up seeks exactly once"
    );
    assert!(tickets.give_up(t2, &spec, now));

    // Case 3: starved_ahead turns starved low ticket while non-holding arrival answers Full.
    let spec = full(best_fit_entries);
    let tickets = Tickets::default();
    let _starved = held(tickets.admit(&asked(-50, 20), spec.pool(), &spec, now));
    let later = now + Duration::from_millis(500);
    let high = held(tickets.admit(&asked(-5, 21), spec.pool(), &spec, later));
    assert!(seekers(&spec).is_empty(), "blocked by starved low ticket");

    spec.pool().free.set(1);
    let non_holding = Asked {
        holds: false,
        ..asked(-5, 22)
    };
    let answer = tickets.admit(&non_holding, spec.pool(), &spec, later);
    assert!(
        matches!(answer, Admitted::Full { .. }),
        "non-holding arrival must answer Full: {answer:?}"
    );
    assert_eq!(
        seekers(&spec),
        [-5],
        "woke_starved at end of admit_with_aged seeks the unblocked deferred head"
    );
    assert!(tickets.give_up(high, &spec, later));
}

#[test]
fn non_fifo_and_ageing_arrivals_behind_turns_out_head_do_not_rescan() {
    struct TurnsOutRoom<'a> {
        pool: &'a Pool,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Room for TurnsOutRoom<'_> {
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
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if self.turns_out.get() {
                PutOut::TurnsOut
            } else {
                PutOut::Evicted(-50)
            }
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

    struct TurnsOutRooms<'a> {
        spec: &'a Spec,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Rooms for TurnsOutRooms<'_> {
        type Room<'a>
            = TurnsOutRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(TurnsOutRoom {
                pool,
                turns_out: self.turns_out,
                calls: self.calls,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    for order in [QueueOrder::BestFit, QueueOrder::Fifo] {
        let entries = BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 10_000,
                queue_size: 8,
                queue_order: order,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 5_000,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]);
        let spec = full(entries);
        let turns_out = Cell::new(true);
        let calls = Cell::new(0);
        let rooms = TurnsOutRooms {
            spec: &spec,
            turns_out: &turns_out,
            calls: &calls,
        };
        let room = TurnsOutRoom {
            pool: spec.pool(),
            turns_out: &turns_out,
            calls: &calls,
        };
        let (tickets, now) = (Tickets::default(), Instant::now());
        let t1 = held(tickets.admit(&asked(-5, 1), &room, &rooms, now));
        assert_eq!(calls.get(), 1, "{order:?}: head seeks once at filing");
        let t2 = held(tickets.admit(&asked(-5, 2), &room, &rooms, now));
        let t3 = held(tickets.admit(&asked(-5, 3), &room, &rooms, now));
        let t4 = held(tickets.admit(&asked(-5, 4), &room, &rooms, now));
        assert_eq!(
            calls.get(),
            1,
            "{order:?}: arrivals behind a TurnsOut-deferred head must not rescan it"
        );
        turns_out.set(false);
        tickets.reported(&rooms, now);
        assert_eq!(
            calls.get(),
            2,
            "{order:?}: head retries once when the turn-release wake runs"
        );
        for id in [t1, t2, t3, t4] {
            assert!(tickets.give_up(id, &rooms, now));
        }
    }
}

#[test]
fn older_term_retained_ticket_unblocking_starved_queue_seeks_head() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let term2 = 2_u64 << LeaseId::MINTED_UNDER;
    let older = (1_u64 << LeaseId::MINTED_UNDER) | 1;
    let ask = |band: i32, seed: u64, ticket: Option<u64>| Asked {
        minted_under: term2,
        ticket,
        ..asked(band, seed)
    };
    let s = held(tickets.admit(&ask(-50, 1, None), spec.pool(), &spec, now));
    let later = now + Duration::from_millis(500);
    let h = held(tickets.admit(&ask(-5, 2, None), spec.pool(), &spec, later));
    assert!(seekers(&spec).is_empty(), "starved low ticket blocks head");

    // Retained older-term ID sorts ahead of starved `s` with fresh `issued = later`, unblocking `h`.
    let retained = held(tickets.admit(&ask(-50, 3, Some(older)), spec.pool(), &spec, later));
    assert_eq!(retained, older);
    assert_eq!(
        seekers(&spec),
        [-5],
        "retained older-term ID replacing starved queue head must trigger preempting head's seek"
    );
    // Refiling another older-term ID when no ageing queue is starved must not rescan.
    let older2 = (1_u64 << LeaseId::MINTED_UNDER) | 2;
    let retained2 = held(tickets.admit(&ask(-50, 4, Some(older2)), spec.pool(), &spec, later));
    assert_eq!(retained2, older2);
    assert_eq!(seekers(&spec), [-5]);
    for id in [h, retained, retained2, s] {
        assert!(tickets.give_up(id, &spec, later));
    }
}

#[test]
fn wake_during_claimed_turns_out_retries_even_while_second_turn_remains() {
    struct WakingRoom<'a> {
        pool: &'a Pool,
        tickets: &'a Tickets,
        spec: &'a Spec,
        now: Instant,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
        wake_on_first: &'a Cell<bool>,
        evict_on_call: &'a Cell<usize>,
    }

    impl Room for WakingRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
        }
        fn unstaffed(&self) -> bool {
            self.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.pool.unlisted()
        }
        fn terms(&self) -> Terms {
            self.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.pool.entries()
        }
        fn number(&self) -> u64 {
            self.pool.number()
        }
        fn waits(&self, any: bool) {
            self.pool.waits(any);
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.pool.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.put_out(part, pools, band)
        }
        fn put_out_checked(&self, _part: Part, _pools: u8, _band: i32, _aged: bool) -> PutOut {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if n == 1 && self.wake_on_first.replace(false) {
                let rooms = WakingRooms {
                    spec: self.spec,
                    tickets: self.tickets,
                    now: self.now,
                    turns_out: self.turns_out,
                    calls: self.calls,
                    wake_on_first: self.wake_on_first,
                    evict_on_call: self.evict_on_call,
                };
                self.tickets.reported(&rooms, self.now);
            }
            if n == self.evict_on_call.get() {
                PutOut::Evicted(-100)
            } else if self.turns_out.get() {
                PutOut::TurnsOut
            } else {
                PutOut::None
            }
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

    struct WakingRooms<'a> {
        spec: &'a Spec,
        tickets: &'a Tickets,
        now: Instant,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
        wake_on_first: &'a Cell<bool>,
        evict_on_call: &'a Cell<usize>,
    }

    impl Rooms for WakingRooms<'_> {
        type Room<'a>
            = WakingRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(WakingRoom {
                pool,
                tickets: self.tickets,
                spec: self.spec,
                now: self.now,
                turns_out: self.turns_out,
                calls: self.calls,
                wake_on_first: self.wake_on_first,
                evict_on_call: self.evict_on_call,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let turns_out = Cell::new(true);
    let calls = Cell::new(0);
    let wake_on_first = Cell::new(true);
    let evict_on_call = Cell::new(3);
    let rooms = WakingRooms {
        spec: &spec,
        tickets: &tickets,
        now,
        turns_out: &turns_out,
        calls: &calls,
        wake_on_first: &wake_on_first,
        evict_on_call: &evict_on_call,
    };
    let room = WakingRoom {
        pool: spec.pool(),
        tickets: &tickets,
        spec: &spec,
        now,
        turns_out: &turns_out,
        calls: &calls,
        wake_on_first: &wake_on_first,
        evict_on_call: &evict_on_call,
    };

    // Call 1 sees a concurrent release wake while another turn still holds `turns_out = true`.
    // Call 2 retries immediately, sees no further wake, and stops cleanly without spinning.
    let head = held(tickets.admit(&asked(-5, 1), &room, &rooms, now));
    assert_eq!(
        calls.get(),
        2,
        "release wake during Claimed TurnsOut must trigger one retry even while a second turn remains out"
    );

    // Subsequent wake claims the still-Deferred head and evicts on call 3.
    tickets.reported(&rooms, now);
    assert_eq!(calls.get(), 3);
    tickets.reported(&rooms, now);
    assert_eq!(calls.get(), 3, "evicted head must not seek again");
    assert!(tickets.give_up(head, &rooms, now));
}

#[test]
fn wake_crossing_starvation_threshold_while_claimed_retries_as_aged() {
    struct AgedWakingRoom<'a> {
        pool: &'a Pool,
        tickets: &'a Tickets,
        spec: &'a Spec,
        wake_at: Instant,
        turns_out: &'a Cell<bool>,
        aged_calls: &'a RefCell<Vec<bool>>,
        wake_on_first: &'a Cell<bool>,
    }

    impl Room for AgedWakingRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
        }
        fn unstaffed(&self) -> bool {
            self.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.pool.unlisted()
        }
        fn terms(&self) -> Terms {
            self.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.pool.entries()
        }
        fn number(&self) -> u64 {
            self.pool.number()
        }
        fn waits(&self, any: bool) {
            self.pool.waits(any);
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.pool.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.put_out(part, pools, band)
        }
        fn put_out_checked(&self, _part: Part, _pools: u8, _band: i32, aged: bool) -> PutOut {
            self.aged_calls.borrow_mut().push(aged);
            if self.aged_calls.borrow().len() == 1 && self.wake_on_first.replace(false) {
                let rooms = AgedWakingRooms {
                    spec: self.spec,
                    tickets: self.tickets,
                    wake_at: self.wake_at,
                    turns_out: self.turns_out,
                    aged_calls: self.aged_calls,
                    wake_on_first: self.wake_on_first,
                };
                self.tickets.reported(&rooms, self.wake_at);
                return PutOut::TurnsOut;
            }
            PutOut::Evicted(-100)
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

    struct AgedWakingRooms<'a> {
        spec: &'a Spec,
        tickets: &'a Tickets,
        wake_at: Instant,
        turns_out: &'a Cell<bool>,
        aged_calls: &'a RefCell<Vec<bool>>,
        wake_on_first: &'a Cell<bool>,
    }

    impl Rooms for AgedWakingRooms<'_> {
        type Room<'a>
            = AgedWakingRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(AgedWakingRoom {
                pool,
                tickets: self.tickets,
                spec: self.spec,
                wake_at: self.wake_at,
                turns_out: self.turns_out,
                aged_calls: self.aged_calls,
                wake_on_first: self.wake_on_first,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::FirstFit,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let wake_at = now + Duration::from_millis(500);
    let turns_out = Cell::new(true);
    let aged_calls = RefCell::new(Vec::new());
    let wake_on_first = Cell::new(true);
    let rooms = AgedWakingRooms {
        spec: &spec,
        tickets: &tickets,
        wake_at,
        turns_out: &turns_out,
        aged_calls: &aged_calls,
        wake_on_first: &wake_on_first,
    };
    let room = AgedWakingRoom {
        pool: spec.pool(),
        tickets: &tickets,
        spec: &spec,
        wake_at,
        turns_out: &turns_out,
        aged_calls: &aged_calls,
        wake_on_first: &wake_on_first,
    };

    let head = held(tickets.admit(&asked(-5, 1), &room, &rooms, now));
    assert_eq!(
        *aged_calls.borrow(),
        vec![false, true],
        "release wake crossing starvation threshold during Claimed TurnsOut must retry with aged=true"
    );
    assert!(tickets.give_up(head, &rooms, wake_at));
}

#[test]
fn retained_id_displacing_starved_queue_does_not_rescan_turns_out_head() {
    struct CountingTurnsOutRoom<'a> {
        pool: &'a Pool,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Room for CountingTurnsOutRoom<'_> {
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
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if self.turns_out.get() {
                PutOut::TurnsOut
            } else {
                PutOut::Evicted(-50)
            }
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

    struct CountingTurnsOutRooms<'a> {
        spec: &'a Spec,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Rooms for CountingTurnsOutRooms<'_> {
        type Room<'a>
            = CountingTurnsOutRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(CountingTurnsOutRoom {
                pool,
                turns_out: self.turns_out,
                calls: self.calls,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 10_000,
            queue_size: 8,
            queue_order: QueueOrder::FirstFit,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let turns_out = Cell::new(true);
    let calls = Cell::new(0);
    let room = CountingTurnsOutRoom {
        pool: spec.pool(),
        turns_out: &turns_out,
        calls: &calls,
    };
    let rooms = CountingTurnsOutRooms {
        spec: &spec,
        turns_out: &turns_out,
        calls: &calls,
    };
    let term2 = 2_u64 << LeaseId::MINTED_UNDER;
    let older = (1_u64 << LeaseId::MINTED_UNDER) | 1;
    let ask = |band: i32, seed: u64, ticket: Option<u64>| Asked {
        minted_under: term2,
        ticket,
        ..asked(band, seed)
    };

    // Head tries once and parks on TurnsOut while a turn remains out.
    let head = held(tickets.admit(&ask(-5, 1, None), &room, &rooms, now));
    assert_eq!(calls.get(), 1);
    let low = held(tickets.admit(&ask(-50, 2, None), &room, &rooms, now));
    assert_eq!(calls.get(), 1);

    // After `low` starves, a retained older-term ID displaces `low` with no turn ending.
    let later = now + Duration::from_millis(500);
    let retained = held(tickets.admit(&ask(-50, 3, Some(older)), &room, &rooms, later));
    assert_eq!(retained, older);
    assert_eq!(
        calls.get(),
        1,
        "retained-ID filing must not rescan an unchanged TurnsOut head while a turn remains out"
    );

    // Once the turn ends and wakes the order, the TurnsOut head retries and evicts.
    turns_out.set(false);
    tickets.reported(&rooms, later);
    assert_eq!(calls.get(), 2);
    for id in [head, retained, low] {
        assert!(tickets.give_up(id, &rooms, later));
    }
}

#[test]
fn release_while_starved_retries_turns_out_head_when_retained_id_unblocks() {
    struct StarvedReleaseRoom<'a> {
        pool: &'a Pool,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Room for StarvedReleaseRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if self.turns_out.get() {
                PutOut::TurnsOut
            } else {
                PutOut::Evicted(-50)
            }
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

    struct StarvedReleaseRooms<'a> {
        spec: &'a Spec,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Rooms for StarvedReleaseRooms<'_> {
        type Room<'a>
            = StarvedReleaseRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(StarvedReleaseRoom {
                pool,
                turns_out: self.turns_out,
                calls: self.calls,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 10_000,
            queue_size: 8,
            queue_order: QueueOrder::FirstFit,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let turns_out = Cell::new(true);
    let calls = Cell::new(0);
    let room = StarvedReleaseRoom {
        pool: spec.pool(),
        turns_out: &turns_out,
        calls: &calls,
    };
    let rooms = StarvedReleaseRooms {
        spec: &spec,
        turns_out: &turns_out,
        calls: &calls,
    };
    let term2 = 2_u64 << LeaseId::MINTED_UNDER;
    let older_1 = (1_u64 << LeaseId::MINTED_UNDER) | 2;
    let older_2 = (1_u64 << LeaseId::MINTED_UNDER) | 1;
    let ask = |band: i32, seed: u64, ticket: Option<u64>| Asked {
        minted_under: term2,
        ticket,
        ..asked(band, seed)
    };

    let head = held(tickets.admit(&ask(-5, 1, None), &room, &rooms, now));
    assert_eq!(calls.get(), 1);
    let low = held(tickets.admit(&ask(-50, 2, None), &room, &rooms, now));

    // One of two turns releases while `low` is starved; a second turn still holds `turns_out = true`.
    let later = now + Duration::from_millis(500);
    tickets.reported(&rooms, later);
    assert_eq!(calls.get(), 1, "starved lower queue blocks seek on release");

    // A retained older-term ID displaces `low`, making `head` eligible while the second turn stays out.
    let retained_1 = held(tickets.admit(&ask(-50, 3, Some(older_1)), &room, &rooms, later));
    assert_eq!(retained_1, older_1);
    assert_eq!(
        calls.get(),
        2,
        "pending release during starvation must retry TurnsOut head once retained ID unblocks it"
    );

    // Without another release, a second retained ID displacing the queue again must not rescan.
    let later_2 = later + Duration::from_millis(500);
    let retained_2 = held(tickets.admit(&ask(-50, 4, Some(older_2)), &room, &rooms, later_2));
    assert_eq!(retained_2, older_2);
    assert_eq!(
        calls.get(),
        2,
        "no second rescan without an intervening release"
    );
    for id in [head, retained_2, retained_1, low] {
        assert!(tickets.give_up(id, &rooms, later_2));
    }
}

#[test]
fn cross_order_refile_unwind_in_old_order_seek_does_not_strand_new_head() {
    struct HookRoom<'a> {
        pool: &'a Pool,
        panic_on_seek: bool,
        calls: &'a Cell<usize>,
    }

    impl Room for HookRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            assert!(!self.panic_on_seek, "old order waker unwind");
            PutOut::Evicted(-100)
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

    struct HookRooms<'a> {
        spec: &'a Spec,
        panic_a: bool,
        calls_a: &'a Cell<usize>,
        calls_b: &'a Cell<usize>,
    }

    impl Rooms for HookRooms<'_> {
        type Room<'a>
            = HookRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            let is_a = model == MODEL;
            Some(HookRoom {
                pool,
                panic_on_seek: is_a && self.panic_a,
                calls: if is_a { self.calls_a } else { self.calls_b },
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-3, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-10, -4),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (false, QueuePreemptible::Never),
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let pool_a = Pool {
        entries,
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        number: 1,
        ..Pool::with_room(0)
    };
    let pool_b = Pool {
        entries,
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        number: 2,
        ..Pool::with_room(0)
    };
    let spec = Spec::default()
        .with(ADMISSION, MODEL, pool_a)
        .with(ADMISSION, "b", pool_b);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let (calls_a, calls_b) = (Cell::new(0), Cell::new(0));
    let rooms = HookRooms {
        spec: &spec,
        panic_a: true,
        calls_a: &calls_a,
        calls_b: &calls_b,
    };
    let room_a = HookRoom {
        pool: &spec.0[&(ADMISSION, MODEL)],
        panic_on_seek: true,
        calls: &calls_a,
    };
    let room_b = HookRoom {
        pool: &spec.0[&(ADMISSION, "b")],
        panic_on_seek: false,
        calls: &calls_b,
    };

    let a1 = held(tickets.admit(&asked(-3, 1), &room_a, &rooms, now));
    let a2 = held(tickets.admit(&asked(-5, 2), &room_a, &rooms, now));
    let b_starved = held(tickets.admit(
        &Asked {
            model: "b",
            ..asked(-3, 3)
        },
        &room_b,
        &rooms,
        now,
    ));
    let b_head = held(tickets.admit(
        &Asked {
            model: "b",
            ..asked(-5, 4)
        },
        &room_b,
        &rooms,
        now,
    ));
    assert_eq!((calls_a.get(), calls_b.get()), (0, 0));

    let later = now + Duration::from_millis(500);
    spec.0[&(ADMISSION, "b")].free.set(1);
    let reask = Asked {
        model: "b",
        ticket: Some(a1),
        ..asked(-5, 5)
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tickets.admit(&reask, &room_b, &rooms, later)
    }));
    assert!(res.is_err(), "old order seek must unwind");
    assert_eq!(calls_a.get(), 1);
    assert_eq!(calls_b.get(), 0);

    let quiet = HookRooms {
        spec: &spec,
        panic_a: false,
        calls_a: &calls_a,
        calls_b: &calls_b,
    };
    tickets.reported(&quiet, later);
    assert_eq!(
        calls_b.get(),
        1,
        "unwind in deferred_left must not leave destination head stranded in Seek::Claimed"
    );
    for id in [a2, b_starved, b_head] {
        let _ = tickets.give_up(id, &quiet, later);
    }
}

#[test]
fn cross_order_refile_does_not_evict_new_head_canceled_by_old_order_seek() {
    struct CancelRoom<'a> {
        pool: &'a Pool,
        tickets: &'a Tickets,
        spec: &'a Spec,
        now: Instant,
        cancel_target: Option<u64>,
        calls: &'a Cell<usize>,
    }

    impl Room for CancelRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if let Some(target) = self.cancel_target {
                assert!(self.tickets.give_up(target, self.spec, self.now));
            }
            PutOut::Evicted(-100)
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

    struct CancelRooms<'a> {
        spec: &'a Spec,
        tickets: &'a Tickets,
        now: Instant,
        cancel_target: u64,
        calls_a: &'a Cell<usize>,
        calls_b: &'a Cell<usize>,
    }

    impl Rooms for CancelRooms<'_> {
        type Room<'a>
            = CancelRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            let is_a = model == MODEL;
            Some(CancelRoom {
                pool,
                tickets: self.tickets,
                spec: self.spec,
                now: self.now,
                cancel_target: is_a.then_some(self.cancel_target),
                calls: if is_a { self.calls_a } else { self.calls_b },
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    for holds in [true, false] {
        let entries = BandEntries::of([
            BandTerms {
                bands: (-3, -1),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 500,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-10, -4),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (false, QueuePreemptible::Never),
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]);
        let pool_a = Pool {
            entries,
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            number: 1,
            ..Pool::with_room(0)
        };
        let pool_b = Pool {
            entries,
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            number: 2,
            ..Pool::with_room(0)
        };
        let spec = Spec::default()
            .with(ADMISSION, MODEL, pool_a)
            .with(ADMISSION, "b", pool_b);
        let (tickets, now) = (Tickets::default(), Instant::now());
        let (calls_a, calls_b) = (Cell::new(0), Cell::new(0));
        let later = now + Duration::from_millis(500);

        let a1 = held(tickets.admit(&asked(-3, 1), &spec.0[&(ADMISSION, MODEL)], &spec, now));
        let a2 = held(tickets.admit(&asked(-5, 2), &spec.0[&(ADMISSION, MODEL)], &spec, now));
        let b_starved = held(tickets.admit(
            &Asked {
                model: "b",
                ..asked(-3, 3)
            },
            &spec.0[&(ADMISSION, "b")],
            &spec,
            now,
        ));
        let b_head = held(tickets.admit(
            &Asked {
                model: "b",
                ..asked(-5, 4)
            },
            &spec.0[&(ADMISSION, "b")],
            &spec,
            now,
        ));

        let rooms = CancelRooms {
            spec: &spec,
            tickets: &tickets,
            now: later,
            cancel_target: b_head,
            calls_a: &calls_a,
            calls_b: &calls_b,
        };
        let room_b = CancelRoom {
            pool: &spec.0[&(ADMISSION, "b")],
            tickets: &tickets,
            spec: &spec,
            now: later,
            cancel_target: None,
            calls: &calls_b,
        };
        spec.0[&(ADMISSION, "b")].free.set(1);
        let reask = Asked {
            model: "b",
            ticket: Some(a1),
            holds,
            ..asked(-5, 5)
        };
        let _ = tickets.admit(&reask, &room_b, &rooms, later);
        assert_eq!(calls_a.get(), 1, "old order seek ran (holds={holds})");
        assert_eq!(
            calls_b.get(),
            0,
            "destination head canceled during deferred_left must not evict (holds={holds})"
        );
        for id in [a2, b_starved] {
            let _ = tickets.give_up(id, &spec, later);
        }
    }
}

#[test]
fn cross_order_refile_does_not_evict_new_head_expiring_during_old_order_seek() {
    struct DelayRoom<'a> {
        pool: &'a Pool,
        wait_until: Option<Instant>,
        calls: &'a Cell<usize>,
    }

    impl Room for DelayRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if let Some(until) = self.wait_until {
                while Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            PutOut::Evicted(-100)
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

    struct DelayRooms<'a> {
        spec: &'a Spec,
        wait_until: Instant,
        calls_a: &'a Cell<usize>,
        calls_b: &'a Cell<usize>,
    }

    impl Rooms for DelayRooms<'_> {
        type Room<'a>
            = DelayRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            let is_a = model == MODEL;
            Some(DelayRoom {
                pool,
                wait_until: is_a.then_some(self.wait_until),
                calls: if is_a { self.calls_a } else { self.calls_b },
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    for holds in [true, false] {
        let entries = BandEntries::of([
            BandTerms {
                bands: (-3, -1),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 1,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-10, -4),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (false, QueuePreemptible::Never),
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]);
        let pool_a = Pool {
            entries,
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            number: 1,
            ..Pool::with_room(0)
        };
        let pool_b = Pool {
            entries,
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            number: 2,
            ..Pool::with_room(0)
        };
        let spec = Spec::default()
            .with(ADMISSION, MODEL, pool_a)
            .with(ADMISSION, "b", pool_b);
        let (tickets, t0) = (Tickets::default(), Instant::now());
        let (calls_a, calls_b) = (Cell::new(0), Cell::new(0));
        let later = t0 + Duration::from_millis(5);
        let wait_until = t0 + Duration::from_millis(85);

        let a1 = held(tickets.admit(&asked(-3, 1), &spec.0[&(ADMISSION, MODEL)], &spec, t0));
        let a2 = held(tickets.admit(&asked(-5, 2), &spec.0[&(ADMISSION, MODEL)], &spec, t0));
        let b_starved = held(tickets.admit(
            &Asked {
                model: "b",
                ..asked(-3, 3)
            },
            &spec.0[&(ADMISSION, "b")],
            &spec,
            t0,
        ));
        let b_head = held(tickets.admit(
            &Asked {
                model: "b",
                wait_left: Some(Duration::from_millis(80)),
                ..asked(-5, 4)
            },
            &spec.0[&(ADMISSION, "b")],
            &spec,
            t0,
        ));

        let rooms = DelayRooms {
            spec: &spec,
            wait_until,
            calls_a: &calls_a,
            calls_b: &calls_b,
        };
        let room_b = DelayRoom {
            pool: &spec.0[&(ADMISSION, "b")],
            wait_until: None,
            calls: &calls_b,
        };
        spec.0[&(ADMISSION, "b")].free.set(1);
        let reask = Asked {
            model: "b",
            ticket: Some(a1),
            holds,
            ..asked(-5, 5)
        };
        let _ = tickets.admit(&reask, &room_b, &rooms, later);
        assert_eq!(calls_a.get(), 1, "old order seek ran (holds={holds})");
        assert_eq!(
            calls_b.get(),
            0,
            "destination head expiring during deferred_left must not evict (holds={holds})"
        );
        for id in [a2, b_starved, b_head] {
            let _ = tickets.give_up(id, &spec, wait_until);
        }
    }
}

#[tokio::test(start_paused = true)]
async fn seek_all_does_not_evict_second_order_head_expiring_during_first_seek() {
    use std::sync::mpsc;

    use tokio::{runtime::Handle, sync::oneshot};

    struct MultiDelayRoom<'a> {
        pool: &'a Pool,
        calls: &'a Cell<usize>,
        hit_tx: &'a RefCell<Option<oneshot::Sender<()>>>,
        go_rx: &'a RefCell<Option<mpsc::Receiver<()>>>,
    }

    impl Room for MultiDelayRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if let Some(tx) = self.hit_tx.borrow_mut().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.go_rx.borrow_mut().take() {
                let _ = rx.recv();
            }
            PutOut::Evicted(-100)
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

    struct MultiDelayRooms<'a> {
        spec: &'a Spec,
        calls: &'a Cell<usize>,
        hit_tx: &'a RefCell<Option<oneshot::Sender<()>>>,
        go_rx: &'a RefCell<Option<mpsc::Receiver<()>>>,
    }

    impl Rooms for MultiDelayRooms<'_> {
        type Room<'a>
            = MultiDelayRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(MultiDelayRoom {
                pool,
                calls: self.calls,
                hit_tx: self.hit_tx,
                go_rx: self.go_rx,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let handle = Handle::current();
    let t0 = tokio::time::Instant::now().into_std();
    let (hit_tx, hit_rx) = oneshot::channel();
    let (go_tx, go_rx) = mpsc::channel();
    let (done_tx, done_rx) = oneshot::channel();

    let worker = std::thread::spawn(move || {
        let _entered = handle.enter();
        let entries = BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 10_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]);
        let make_pool = |number| Pool {
            entries,
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            number,
            ..Pool::with_room(0)
        };
        let spec =
            Spec::default()
                .with(ADMISSION, MODEL, make_pool(1))
                .with(ADMISSION, "b", make_pool(2));
        let tickets = Tickets::default();

        spec.0[&(ADMISSION, MODEL)].unbooking.set(true);
        spec.0[&(ADMISSION, "b")].unbooking.set(true);
        let a2 = held(tickets.admit(
            &Asked {
                wait_left: Some(Duration::from_millis(80)),
                ..asked(-5, 2)
            },
            &spec.0[&(ADMISSION, MODEL)],
            &spec,
            t0,
        ));
        let b2 = held(tickets.admit(
            &Asked {
                model: "b",
                wait_left: Some(Duration::from_millis(80)),
                ..asked(-5, 4)
            },
            &spec.0[&(ADMISSION, "b")],
            &spec,
            t0,
        ));
        spec.0[&(ADMISSION, MODEL)].unbooking.set(false);
        spec.0[&(ADMISSION, "b")].unbooking.set(false);

        let calls = Cell::new(0);
        let hit_tx = RefCell::new(Some(hit_tx));
        let go_rx = RefCell::new(Some(go_rx));
        let rooms = MultiDelayRooms {
            spec: &spec,
            calls: &calls,
            hit_tx: &hit_tx,
            go_rx: &go_rx,
        };
        tickets.reported(&rooms, t0 + Duration::from_millis(5));
        let end = tokio::time::Instant::now().into_std();
        for id in [a2, b2] {
            let _ = tickets.give_up(id, &spec, end);
        }
        let _ = done_tx.send(calls.get());
    });

    hit_rx.await.expect("first seek entered callback");
    tokio::time::advance(Duration::from_millis(85)).await;
    go_tx.send(()).expect("resume first callback");
    let calls = done_rx.await.expect("seek_all finished");
    worker.join().expect("worker joined");

    assert_eq!(
        calls, 1,
        "second order head expiring during first order's seek_all callback must not evict"
    );
}

#[test]
fn routine_sweep_and_non_turn_leave_do_not_rearm_turns_out_head_before_retained_id_unblock() {
    struct SweepTurnsOutRoom<'a> {
        pool: &'a Pool,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Room for SweepTurnsOutRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if self.turns_out.get() {
                PutOut::TurnsOut
            } else {
                PutOut::Evicted(-50)
            }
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

    struct SweepTurnsOutRooms<'a> {
        spec: &'a Spec,
        turns_out: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Rooms for SweepTurnsOutRooms<'_> {
        type Room<'a>
            = SweepTurnsOutRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(SweepTurnsOutRoom {
                pool,
                turns_out: self.turns_out,
                calls: self.calls,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 10_000,
            queue_size: 8,
            queue_order: QueueOrder::FirstFit,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 500,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let turns_out = Cell::new(true);
    let calls = Cell::new(0);
    let room = SweepTurnsOutRoom {
        pool: spec.pool(),
        turns_out: &turns_out,
        calls: &calls,
    };
    let rooms = SweepTurnsOutRooms {
        spec: &spec,
        turns_out: &turns_out,
        calls: &calls,
    };
    let term2 = 2_u64 << LeaseId::MINTED_UNDER;
    let older_1 = (1_u64 << LeaseId::MINTED_UNDER) | 2;
    let older_2 = (1_u64 << LeaseId::MINTED_UNDER) | 1;
    let ask = |band: i32, seed: u64, ticket: Option<u64>| Asked {
        minted_under: term2,
        ticket,
        ..asked(band, seed)
    };

    let head = held(tickets.admit(&ask(-5, 1, None), &room, &rooms, now));
    assert_eq!(calls.get(), 1);
    let low = held(tickets.admit(&ask(-50, 2, None), &room, &rooms, now));
    let low_2 = held(tickets.admit(&ask(-50, 3, None), &room, &rooms, now));

    // Routine sweep, routine load publication, and non-turn leave while `low` is starved must not
    // rearm `TurnsOut`.
    let later = now + Duration::from_millis(500);
    tickets.sweep(&rooms, later);
    tickets.wake_orders(&rooms, later, (true, false));
    assert!(tickets.give_up(low_2, &rooms, later));
    assert_eq!(calls.get(), 1);

    let retained_1 = held(tickets.admit(&ask(-50, 4, Some(older_1)), &room, &rooms, later));
    assert_eq!(retained_1, older_1);
    assert_eq!(
        calls.get(),
        1,
        "routine sweep and non-turn leave must not rearm TurnsOut head before retained-ID unblock"
    );

    // An actual owed release wake while `older_1` is starved retries once when unblocked.
    let later_2 = later + Duration::from_millis(500);
    tickets.woken(&rooms, later_2);
    assert_eq!(calls.get(), 1);
    let retained_2 = held(tickets.admit(&ask(-50, 5, Some(older_2)), &room, &rooms, later_2));
    assert_eq!(retained_2, older_2);
    assert_eq!(
        calls.get(),
        2,
        "owed release wake while starved must still retry TurnsOut head when unblocked"
    );
    for id in [head, retained_2, retained_1, low] {
        assert!(tickets.give_up(id, &rooms, later_2));
    }
}

#[test]
fn displaced_turns_out_head_retries_once_after_intervening_release_only() {
    struct DisplacedRoom<'a> {
        pool: &'a Pool,
        turns_out: &'a Cell<bool>,
        evict: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Room for DisplacedRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if self.evict.get() {
                PutOut::Evicted(-50)
            } else {
                PutOut::TurnsOut
            }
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

    struct DisplacedRooms<'a> {
        spec: &'a Spec,
        turns_out: &'a Cell<bool>,
        evict: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Rooms for DisplacedRooms<'_> {
        type Room<'a>
            = DisplacedRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(DisplacedRoom {
                pool,
                turns_out: self.turns_out,
                evict: self.evict,
                calls: self.calls,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-3, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-10, -4),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (false, QueuePreemptible::Never),
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let (turns_out, evict, calls) = (Cell::new(true), Cell::new(false), Cell::new(0));
    let room = DisplacedRoom {
        pool: spec.pool(),
        turns_out: &turns_out,
        evict: &evict,
        calls: &calls,
    };
    let rooms = DisplacedRooms {
        spec: &spec,
        turns_out: &turns_out,
        evict: &evict,
        calls: &calls,
    };

    let head = held(tickets.admit(&asked(-5, 1), &room, &rooms, now));
    assert_eq!(calls.get(), 1, "head parks in TurnsOut");

    let hp_no_rel = held(tickets.admit(&asked(-2, 2), &room, &rooms, now));
    tickets.sweep(&rooms, now);
    assert!(tickets.give_up(hp_no_rel, &rooms, now));
    assert_eq!(
        calls.get(),
        1,
        "restored TurnsOut head must not retry when no release occurred while displaced"
    );

    let hp_rel = held(tickets.admit(&asked(-2, 3), &room, &rooms, now));
    tickets.woken(&rooms, now);
    assert_eq!(calls.get(), 1, "non-preempting head does not seek");
    assert!(tickets.give_up(hp_rel, &rooms, now));
    assert_eq!(
        calls.get(),
        2,
        "restored TurnsOut head must retry once after a release occurred while displaced"
    );

    tickets.sweep(&rooms, now);
    let hp_again = held(tickets.admit(&asked(-2, 4), &room, &rooms, now));
    assert!(tickets.give_up(hp_again, &rooms, now));
    assert_eq!(
        calls.get(),
        2,
        "re-parked TurnsOut head must stay parked without another release"
    );

    let hp_evict = held(tickets.admit(&asked(-2, 5), &room, &rooms, now));
    evict.set(true);
    tickets.woken(&rooms, now);
    assert!(tickets.give_up(hp_evict, &rooms, now));
    assert_eq!(calls.get(), 3, "eligible victim evicted after restore");
    assert!(tickets.give_up(head, &rooms, now));
}

#[test]
fn delayed_wake_all_does_not_reclaim_head_parked_in_turns_out_by_inline_seek() {
    use std::cell::Cell;

    struct DelayedRoom<'a> {
        pool: &'a Pool,
        turns_out: &'a Cell<bool>,
        evict: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Room for DelayedRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.pool.unbook(part, pools);
        }
        fn has_turns_out(&self) -> bool {
            self.turns_out.get()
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
        fn put_out_checked(&self, _: Part, _: u8, _: i32, _: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            if self.evict.get() {
                PutOut::Evicted(-50)
            } else {
                PutOut::TurnsOut
            }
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

    struct DelayedRooms<'a> {
        spec: &'a Spec,
        turns_out: &'a Cell<bool>,
        evict: &'a Cell<bool>,
        calls: &'a Cell<usize>,
    }

    impl Rooms for DelayedRooms<'_> {
        type Room<'a>
            = DelayedRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            let (_, pool) = self
                .spec
                .0
                .iter()
                .find(|((a, m), _)| *a == admission && *m == model)?;
            Some(DelayedRoom {
                pool,
                turns_out: self.turns_out,
                evict: self.evict,
                calls: self.calls,
            })
        }

        fn number(&self) -> u64 {
            self.spec.1
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let entries = BandEntries::of([
        BandTerms {
            bands: (-3, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-10, -4),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
    ])
    .putting_out([
        (false, QueuePreemptible::Never),
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let (turns_out, evict, calls) = (Cell::new(true), Cell::new(false), Cell::new(0));
    let room = DelayedRoom {
        pool: spec.pool(),
        turns_out: &turns_out,
        evict: &evict,
        calls: &calls,
    };
    let rooms = DelayedRooms {
        spec: &spec,
        turns_out: &turns_out,
        evict: &evict,
        calls: &calls,
    };

    let hp = held(tickets.admit(&asked(-2, 1), &room, &rooms, now));
    let head = held(tickets.admit(&asked(-5, 2), &room, &rooms, now));
    // Promote head without running its seek yet, then let wake_all collect a DeferredSeek.
    let _ = tickets.file.lock().leave(hp);
    let delayed = {
        let mut f = tickets.file.lock();
        File::wake_all(&mut f, &rooms, now, (false, false), (false, true))
    };
    assert_eq!(delayed.len(), 1, "wake_all collected promoted head");

    // Inline promotion check parks head in TurnsOut before the delayed wake reaches seek_all.
    tickets.seek_id(Some(head), &room, (rooms.number(), now, false));
    assert_eq!(calls.get(), 1, "inline seek parked head in TurnsOut");

    // A new booking closes the pool without any release; the delayed wake must not reclaim head.
    evict.set(true);
    tickets.seek_all(delayed, now, true);
    assert_eq!(
        calls.get(),
        1,
        "delayed seek_all must recheck seek_ready for TurnsOut and must not evict without a release"
    );

    // Control: a genuine release promotes head and evicts.
    tickets.woken(&rooms, now);
    assert_eq!(calls.get(), 2, "genuine release must rearm head and evict");
    assert!(tickets.give_up(head, &rooms, now));
}

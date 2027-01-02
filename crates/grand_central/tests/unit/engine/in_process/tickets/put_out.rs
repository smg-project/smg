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
fn a_starved_first_ticket_asks_unless_a_lower_one_has_starved_too() {
    let entry = |bands, starvation_threshold_ms| BandTerms {
        bands,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms,
        queue_size: 8,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    };
    let entries = || BandEntries::of([entry((-100, -11), 700), entry((-10, -1), 500)]);
    let looks: [(u64, &[bool]); 4] = [(499, &[false]), (500, &[true]), (699, &[true]), (700, &[])];
    for (waited, aged) in looks {
        let spec = full(entries());
        let (tickets, now) = (Tickets::default(), Instant::now());
        held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
        let first = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
        let later = now + Duration::from_millis(waited);
        tickets.sought(first, spec.pool(), -10, later);
        assert_eq!(*spec.pool().aged.borrow(), aged, "after {waited} ms");
        assert_eq!(seekers(&spec), vec![-10; aged.len()]);
    }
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
fn starved_ahead_and_fits_behind_promotions_keep_next_waiter_unarmed() {
    // starved_ahead promotes a non-starved waiter behind a starved head without arming it.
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
    let _h1 = held(tickets.admit(&asked(-5, 1), spec.pool(), &spec, now));
    let _h2 = held(tickets.admit(
        &asked(-5, 2),
        spec.pool(),
        &spec,
        now + Duration::from_millis(400),
    ));
    assert_eq!(seekers(&spec), [-5]);

    spec.pool().free.set(1);
    let starved = now + Duration::from_millis(550);
    let _h3 = held(tickets.admit(&asked(-5, 3), spec.pool(), &spec, starved));
    spec.pool().free.set(0);
    tickets.wake_deferred_orders(&spec, starved);
    assert_eq!(
        seekers(&spec),
        [-5],
        "starved_ahead promotion must leave the promoted waiter unarmed"
    );

    // fits_behind (first-fit) promotes a lower-band waiter via defer_order without arming it.
    let ff_entries = BandEntries::of([
        BandTerms {
            bands: (-5, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::FirstFit,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-10, -6),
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
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let ff_spec = full(ff_entries);
    ff_spec.pool().by_tokens.set(true);
    let tickets_ff = Tickets::default();
    let ask_tok = |band, seed, tokens| Asked {
        part: Part {
            tokens,
            uncached: 0,
            output: 0,
        },
        ..asked(band, seed)
    };
    let f1 = held(tickets_ff.admit(&ask_tok(-1, 1, 10), ff_spec.pool(), &ff_spec, now));
    let f2 = held(tickets_ff.admit(&ask_tok(-8, 2, 50), ff_spec.pool(), &ff_spec, now));
    assert_eq!(seekers(&ff_spec), [-1]);

    ff_spec.pool().free.set(60);
    let f3 = held(tickets_ff.admit(&ask_tok(-1, 3, 50), ff_spec.pool(), &ff_spec, now));
    assert_eq!(stands(&tickets_ff, f1), Some(Wait::Now), "f1 must turn");
    assert_eq!(stands(&tickets_ff, f3), Some(Wait::Now), "f3 must turn");
    assert_eq!(
        tickets_ff.file.lock().held[ADMISSION].orders[MODEL].first(),
        Some(&(Reverse(-6), f2)),
        "f2 must be promoted to order head by fits_behind"
    );
    ff_spec.pool().free.set(0);
    tickets_ff.wake_deferred_orders(&ff_spec, now);
    assert_eq!(
        seekers(&ff_spec),
        [-1],
        "fits_behind promotion must leave the promoted waiter unarmed"
    );
}

#[test]
fn higher_band_cancel_leaves_lower_waiter_unarmed() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-5, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-10, -6),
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
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let hi = held(tickets.admit(&asked(-1, 1), spec.pool(), &spec, now));
    let _lo = held(tickets.admit(&asked(-8, 2), spec.pool(), &spec, now));
    assert_eq!(seekers(&spec), [-1]);

    assert!(tickets.give_up(hi, &spec, now));
    assert_eq!(
        seekers(&spec),
        [-1],
        "canceling a higher-band head must leave the lower-band waiter unarmed"
    );
}

#[test]
fn only_eligible_filings_can_claim_a_seek() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-5, -1),
            queue_timeout_ms: 10_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-10, -6),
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
        (false, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let spec = full(entries);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let head = held(tickets.admit(&asked(-1, 1), spec.pool(), &spec, now));
    let behind = held(tickets.admit(&asked(-1, 2), spec.pool(), &spec, now));
    let no_right = held(tickets.admit(&asked(-8, 3), spec.pool(), &spec, now));
    let file = tickets.file.lock();
    assert_eq!(file.tickets[&head].seek, Seek::Claimed);
    assert_eq!(file.tickets[&behind].seek, Seek::Idle);
    assert_eq!(file.tickets[&no_right].seek, Seek::Ineligible);
}

#[test]
fn in_flight_deferred_seek_cannot_rearm_requeued_stale_turn() {
    struct RequeueOnSeek<'a> {
        pool: &'a Pool,
        tickets: &'a Tickets,
        spec: &'a Spec,
        now: Instant,
        ticket_id: &'a Cell<u64>,
        calls: &'a Cell<usize>,
    }

    impl Room for RequeueOnSeek<'_> {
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
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if n == 1 {
                let id = self.ticket_id.get();
                self.pool.free.set(1);
                wake(self.tickets, ADMISSION, MODEL, self.pool, self.now);
                self.pool.free.set(0);
                assert!(matches!(
                    self.tickets.admit(
                        &again(-5, id),
                        self.pool,
                        self.spec,
                        self.now + Duration::from_millis(5),
                    ),
                    Admitted::Held { id: requeued, filed: false, .. } if requeued == id
                ));
                return PutOut::Deferred;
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
    spec.pool().unbooking.set(true);
    let t1 = held(tickets.admit(&asked(-5, 1), spec.pool(), &spec, now));
    spec.pool().unbooking.set(false);
    assert_eq!(tickets.file.lock().tickets[&t1].seek, Seek::Deferred);

    let (ticket_id, calls) = (Cell::new(t1), Cell::new(0));
    let hook = RequeueOnSeek {
        pool: spec.pool(),
        tickets: &tickets,
        spec: &spec,
        now,
        ticket_id: &ticket_id,
        calls: &calls,
    };
    tickets.seek_deferred_on(t1, spec.number(), &hook, now);
    assert_eq!(
        calls.get(),
        1,
        "in-flight PutOut::Deferred must not re-arm a stale turn requeued by waits_again"
    );
    assert_eq!(
        tickets.file.lock().tickets[&t1].seek,
        Seek::Idle,
        "a stale seek must not rearm a requeued turn"
    );
    assert!(
        tickets.file.lock().tickets[&t1]
            .waiter
            .taken
            .load(Ordering::Acquire),
        "requeued stale turn keeps waiter.taken set so arm_promoted skips it"
    );
}

#[tokio::test(start_paused = true)]
async fn seek_all_skips_second_order_head_expiring_during_first_seek() {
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
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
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
            self.spec.number()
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
        const MODEL_B: &str = "model-b";
        let _entered = handle.enter();
        let make_pool = || Pool {
            terms: Terms {
                queue_size: 8,
                queue_timeout: Duration::from_secs(1),
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        let spec = Spec::default().with(ADMISSION, MODEL, make_pool()).with(
            ADMISSION,
            MODEL_B,
            make_pool(),
        );
        let tickets = Tickets::default();
        spec.0[&(ADMISSION, MODEL)].unbooking.set(true);
        spec.0[&(ADMISSION, MODEL_B)].unbooking.set(true);
        let head_a = held(tickets.admit(&asked(-10, 1), &spec.0[&(ADMISSION, MODEL)], &spec, t0));
        tickets.sought(head_a, &spec.0[&(ADMISSION, MODEL)], -10, t0);
        let ask_b = Asked {
            model: MODEL_B,
            ..asked(-10, 2)
        };
        let head_b = held(tickets.admit(&ask_b, &spec.0[&(ADMISSION, MODEL_B)], &spec, t0));
        tickets.sought(head_b, &spec.0[&(ADMISSION, MODEL_B)], -10, t0);
        spec.0[&(ADMISSION, MODEL)].unbooking.set(false);
        spec.0[&(ADMISSION, MODEL_B)].unbooking.set(false);

        let calls = Cell::new(0usize);
        let wrapped = MultiDelayRooms {
            spec: &spec,
            calls: &calls,
            hit_tx: &RefCell::new(Some(hit_tx)),
            go_rx: &RefCell::new(Some(go_rx)),
        };
        tickets.reported(&wrapped, t0);
        let _ = done_tx.send(calls.get());
    });

    hit_rx.await.expect("first seek entered put_out_checked");
    tokio::time::advance(Duration::from_secs(2)).await;
    go_tx.send(()).expect("resume seek_all");
    let calls = done_rx.await.expect("worker finished");
    worker.join().expect("worker joined");
    assert_eq!(
        calls, 1,
        "second order head that expired during first seek must not evict"
    );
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
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, part: Part, pools: u8, band: (i32, bool), scan: bool) -> PutOut {
            let res = self.pool.put_out_checked(part, pools, band, scan);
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
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, part: Part, pools: u8, band: (i32, bool), scan: bool) -> PutOut {
            let res = self.pool.put_out_checked(part, pools, band, scan);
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
fn stale_turn_requeue_runs_deferred_preemption_seek() {
    let spec = full(BandEntries::NONE);
    let (tickets, now) = (Tickets::default(), Instant::now());

    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    spec.pool().free.set(0);
    spec.pool().unbooking.set(true);
    let _high = sought(&tickets, &asked(-10, 2), &spec, now);
    spec.pool().unbooking.set(false);
    assert!(seekers(&spec).is_empty());

    assert!(matches!(
        tickets.admit(
            &again(-100, low),
            spec.pool(),
            &spec,
            now + Duration::from_millis(5)
        ),
        Admitted::Held { id, filed: false, .. } if id == low
    ));
    assert_eq!(
        seekers(&spec),
        [-10],
        "requeuing stale low-band turn must run deferred preemption seek for waiting head"
    );
}

#[test]
fn reopened_eviction_wakes_next_waiter_even_when_seeker_leaves_and_promotes_behind() {
    struct ReopenOnSeek<'a> {
        pool: &'a Pool,
        tickets: &'a Tickets,
        spec: &'a Spec,
        now: Instant,
        cancel_first: Option<u64>,
        reopen: PutOut,
        calls: &'a Cell<usize>,
    }

    impl Room for ReopenOnSeek<'_> {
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
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if n == 1 {
                if let Some(cancel_id) = self.cancel_first {
                    assert!(self.tickets.give_up(cancel_id, self.spec, self.now));
                }
                self.pool.free.set(1);
                return self.reopen;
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

    let entries = || {
        BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ])
    };

    // Case 1: seeker t1 cancels concurrently during PutOut::Reopened; t2 wakes and t3 seeks.
    let spec = full(entries());
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().unbooking.set(true);
    let t1 = held(tickets.admit(&asked(-5, 1), spec.pool(), &spec, now));
    let t2 = held(tickets.admit(&asked(-5, 2), spec.pool(), &spec, now));
    let t3 = held(tickets.admit(&asked(-5, 3), spec.pool(), &spec, now));
    spec.pool().unbooking.set(false);
    let calls = Cell::new(0);
    let hook = ReopenOnSeek {
        pool: spec.pool(),
        tickets: &tickets,
        spec: &spec,
        now,
        cancel_first: Some(t1),
        reopen: PutOut::Reopened(Some(-100)),
        calls: &calls,
    };
    tickets.seek_deferred_on(t1, spec.number(), &hook, now);
    assert_eq!(
        stands(&tickets, t2),
        Some(Wait::Now),
        "PutOut::Reopened must wake next waiter t2 even when seeker t1 cancelled"
    );
    assert_eq!(
        calls.get(),
        2,
        "promoted head t3 behind woken t2 must immediately seek a second victim"
    );
    assert_eq!(stands(&tickets, t3), None);

    // Case 2: seeker t1 stays and wakes on PutOut::Reopened; t2 behind it is promoted and seeks.
    let spec2 = full(entries());
    let tickets2 = Tickets::default();
    spec2.pool().unbooking.set(true);
    let a1 = held(tickets2.admit(&asked(-5, 11), spec2.pool(), &spec2, now));
    let a2 = held(tickets2.admit(&asked(-5, 12), spec2.pool(), &spec2, now));
    spec2.pool().unbooking.set(false);
    let calls2 = Cell::new(0);
    let hook2 = ReopenOnSeek {
        pool: spec2.pool(),
        tickets: &tickets2,
        spec: &spec2,
        now,
        cancel_first: None,
        reopen: PutOut::Reopened(None),
        calls: &calls2,
    };
    tickets2.seek_deferred_on(a1, spec2.number(), &hook2, now);
    assert_eq!(stands(&tickets2, a1), Some(Wait::Now));
    assert_eq!(
        calls2.get(),
        2,
        "promoted head a2 behind woken seeker a1 must seek a second victim"
    );
    assert_eq!(stands(&tickets2, a2), None);
}

#[test]
fn higher_band_can_preempt_during_lower_queues_aged_cooldown() {
    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -10),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 0,
            queue_size: 16,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 500,
            queue_size: 16,
            queue_order: QueueOrder::Fifo,
            limit_percent: 50,
        },
    ])
    .over([-10, -100])
    .putting_out([
        (true, QueuePreemptible::Never),
        (false, QueuePreemptible::BeforeFirstByte),
    ]);
    let pool = Pool {
        entries,
        terms: Terms {
            queue_size: 16,
            ..TERMS
        },
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    spec.pool().booked.set(2);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let l1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let l2 = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    let at_age = now + Duration::from_millis(500);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), at_age);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));
    assert_eq!(stands(&tickets, l2), None);
    spec.pool().booked.set(4);

    let in_cooldown = at_age + Duration::from_millis(10);
    let h1 = sought(&tickets, &asked(-10, 3), &spec, in_cooldown);
    assert_eq!(
        seekers(&spec),
        [-10],
        "high priority may preempt while aged lower queue is in cooldown"
    );
    assert!(tickets.give_up(h1, &spec, in_cooldown));

    let next_window = at_age + Duration::from_millis(500);
    sought(&tickets, &asked(-10, 4), &spec, next_window);
    assert_eq!(
        seekers(&spec),
        [-10],
        "once lower queue's aged cooldown ends, lower ticket would take the freed room"
    );
}

#[test]
fn aged_head_in_cooldown_seeks_under_own_limit_percent_until_next_interval() {
    let entries = BandEntries::of([BandTerms {
        bands: (-10, -10),
        queue_timeout_ms: 30_000,
        starvation_threshold_ms: 500,
        queue_size: 16,
        queue_order: QueueOrder::Fifo,
        limit_percent: 50,
    }])
    .over([-10])
    .putting_out([(true, QueuePreemptible::Never)]);
    let pool = Pool {
        entries,
        terms: Terms {
            queue_size: 16,
            ..TERMS
        },
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    spec.pool().booked.set(2);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-10, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    spec.pool().aged.borrow_mut().clear();

    let at_age = now + Duration::from_millis(500);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), at_age);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, second), None);

    let in_cooldown = at_age + Duration::from_millis(10);
    tickets.sought(second, spec.pool(), -10, in_cooldown);
    assert_eq!(
        *spec.pool().aged.borrow(),
        [false],
        "head ticket in aged cooldown must seek under its own limit_percent"
    );

    let third = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));
    assert!(tickets.give_up(second, &spec, in_cooldown));
    tickets.sought(third, spec.pool(), -10, at_age + Duration::from_millis(500));
    assert_eq!(
        *spec.pool().aged.borrow(),
        [false, true],
        "head ticket seeks as aged once the next starvation interval starts"
    );
}

#[test]
fn stale_all_overflow_enqueues_observable_deferred_seek_only_once() {
    use std::collections::HashMap;

    use rustc_hash::FxHashSet;

    struct CountRoom<'a> {
        pool: &'a Pool,
        calls: Option<&'a Cell<usize>>,
    }

    impl Room for CountRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, part: Part, pools: u8, band: (i32, bool), scan: bool) -> PutOut {
            if let Some(calls) = self.calls {
                calls.set(calls.get() + 1);
                return PutOut::OffPath;
            }
            self.pool.put_out_checked(part, pools, band, scan)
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
        fn needs_unobservable_refresh(&self) -> bool {
            self.calls.is_none()
        }
    }

    struct OverflowSpec {
        obs: Pool,
        obs_calls: Cell<usize>,
        unobs: HashMap<String, Pool>,
    }

    impl Rooms for OverflowSpec {
        type Room<'a>
            = CountRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            if admission != ADMISSION {
                return None;
            }
            if model == MODEL {
                return Some(CountRoom {
                    pool: &self.obs,
                    calls: Some(&self.obs_calls),
                });
            }
            self.unobs
                .get(model)
                .map(|pool| CountRoom { pool, calls: None })
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}

        fn needs_unobservable_refresh(&self, room: &Self::Room<'_>) -> bool {
            room.calls.is_none()
        }

        fn refresh_unobservable(&self, _: &Self::Room<'_>) {}

        fn refresh_stale_unobservable(&self, seen: &mut FxHashSet<u64>) {
            for pool in self.unobs.values() {
                seen.insert(pool.number());
            }
        }
    }

    let make_pool = || Pool {
        terms: Terms {
            queue_size: 256,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let count = OWED_ORDERS_CAP + 1;
    let mut unobs = HashMap::with_capacity(count);
    for idx in 0..count {
        unobs.insert(format!("model-unobs-{idx}"), make_pool());
    }
    let spec = OverflowSpec {
        obs: make_pool(),
        obs_calls: Cell::new(0),
        unobs,
    };
    let (tickets, now) = (Tickets::default(), Instant::now());

    spec.obs.unbooking.set(true);
    let obs_room = CountRoom {
        pool: &spec.obs,
        calls: Some(&spec.obs_calls),
    };
    let obs_id = held(tickets.admit(&asked(-10, 1), &obs_room, &spec, now));
    tickets.sought(obs_id, &obs_room, -10, now);
    spec.obs.unbooking.set(false);

    for idx in 0..count {
        let model = format!("model-unobs-{idx}");
        let pool = &spec.unobs[&model];
        let room = CountRoom { pool, calls: None };
        let seed = u64::try_from(idx + 2).expect("seed fits u64");
        let ask = Asked {
            model: &model,
            ..asked(-10, seed)
        };
        let id = held(tickets.admit(&ask, &room, &spec, now));
        pool.free.set(1);
        wake(&tickets, ADMISSION, &model, &room, now);
        pool.free.set(0);
        let ret = Asked {
            model: &model,
            ticket: Some(id),
            ..asked(-10, seed)
        };
        assert!(matches!(
            tickets.admit(&ret, &room, &spec, now + Duration::from_millis(5)),
            Admitted::Held { filed: false, .. }
        ));
    }

    spec.obs_calls.set(0);
    tickets.wake_deferred_orders(&spec, now + Duration::from_millis(10));
    assert_eq!(
        spec.obs_calls.get(),
        1,
        "stale_all overflow must enqueue observable deferred seek only once"
    );
}

#[test]
fn upkeep_off_path_busy_restate_leaves_seek_deferred_without_self_notifying() {
    struct BusyRoom<'a> {
        pool: &'a Pool,
        busy: &'a Cell<bool>,
        calls: &'a Cell<usize>,
        last_scan: &'a Cell<Option<bool>>,
    }

    impl Room for BusyRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.pool.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.pool.candidate(part, pools, band)
        }
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), scan_open: bool) -> PutOut {
            self.calls.set(self.calls.get() + 1);
            self.last_scan.set(Some(scan_open));
            if self.busy.get() {
                return PutOut::OffPath;
            }
            self.pool.free.set(1);
            PutOut::Reopened(None)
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

    struct BusySpec {
        pool: Pool,
        busy: Cell<bool>,
        calls: Cell<usize>,
        last_scan: Cell<Option<bool>>,
    }

    impl Rooms for BusySpec {
        type Room<'a>
            = BusyRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == ADMISSION && model == MODEL).then_some(BusyRoom {
                pool: &self.pool,
                busy: &self.busy,
                calls: &self.calls,
                last_scan: &self.last_scan,
            })
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    for via_sweep in [false, true] {
        let spec = BusySpec {
            pool: Pool {
                terms: Terms {
                    queue_size: 8,
                    ..TERMS
                },
                ..Pool::with_room(0)
            },
            busy: Cell::new(true),
            calls: Cell::new(0),
            last_scan: Cell::new(None),
        };
        let (tickets, now) = (Tickets::default(), Instant::now());
        let wake_orders = tickets.orders_wake();
        let room = spec.room(ADMISSION, MODEL, 1).expect("room");
        let id = held(tickets.admit(&asked(-10, 1), &room, &spec, now));
        tickets.sought(id, &room, -10, now);
        assert_eq!(spec.calls.get(), 1);
        assert_eq!(spec.last_scan.get(), Some(false));
        assert!(
            take_wake(&wake_orders),
            "request-path OffPath (!scan_open) must notify upkeep once"
        );

        // Upkeep retries with scan_open = true while the restate is still odd: must NOT self-notify.
        tickets.wake_deferred_orders(&spec, now + Duration::from_millis(1));
        assert_eq!(spec.calls.get(), 2);
        assert_eq!(spec.last_scan.get(), Some(true));
        assert!(
            !take_wake(&wake_orders),
            "via_sweep={via_sweep}: upkeep OffPath (scan_open=true) must not immediately re-notify orders"
        );

        // Without another event, an extra wake_deferred_orders call must not rerun the busy seek.
        tickets.wake_deferred_orders(&spec, now + Duration::from_millis(2));
        assert_eq!(
            spec.calls.get(),
            2,
            "via_sweep={via_sweep}: deferred order must not stay queued in owed after upkeep OffPath"
        );

        // Once the restate ends, report completion or the periodic sweep retries the deferred seek.
        spec.busy.set(false);
        if via_sweep {
            tickets.sweep(&spec, now + Duration::from_millis(100));
        } else {
            tickets.reported(&spec, now + Duration::from_millis(10));
        }
        assert_eq!(spec.calls.get(), 3);
        assert_eq!(
            stands(&tickets, id),
            Some(Wait::Now),
            "via_sweep={via_sweep}: ticket seek stayed Deferred and woke once restate settled"
        );
    }
}

#[test]
fn reopened_wake_canceling_promoted_ticket_synchronously_does_not_evict_for_it() {
    use std::{
        future::Future,
        rc::Rc,
        sync::atomic::{AtomicBool, Ordering::SeqCst},
        task::{Context, Wake, Waker},
    };

    thread_local! {
        static ON_WAKE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    struct CancelOnWake(AtomicBool);

    impl Wake for CancelOnWake {
        fn wake(self: Arc<Self>) {
            self.0.store(true, SeqCst);
            if let Some(f) = ON_WAKE.with(RefCell::take) {
                f();
            }
        }
    }

    struct ReopenOnce<'a> {
        pool: &'a Pool,
        calls: &'a Cell<usize>,
    }

    impl Room for ReopenOnce<'_> {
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
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.pool.turn_stands(part, pools, band)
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
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if n == 1 {
                self.pool.free.set(1);
                return PutOut::Reopened(None);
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

    let entries = BandEntries::of([
        BandTerms {
            bands: (-10, -1),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 0,
            queue_size: 8,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -11),
            queue_timeout_ms: 30_000,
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
    let spec = Rc::new(full(entries));
    let tickets = Rc::new(Tickets::default());
    let now = Instant::now();
    spec.pool().unbooking.set(true);
    let t1 = held(tickets.admit(&asked(-5, 1), spec.pool(), &*spec, now));
    let t2 = held(tickets.admit(&asked(-5, 2), spec.pool(), &*spec, now));
    spec.pool().unbooking.set(false);

    let tickets_cb = Rc::clone(&tickets);
    let spec_cb = Rc::clone(&spec);
    ON_WAKE.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(move || {
            assert!(tickets_cb.give_up(t2, &*spec_cb, now));
        }));
    });
    let on_wake = Arc::new(CancelOnWake(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&on_wake));
    let mut cx = Context::from_waker(&waker);
    let waiter1 = Arc::clone(&tickets.file.lock().tickets[&t1].waiter);
    let mut notified1 = std::pin::pin!(waiter1.wake.notified());
    assert!(notified1.as_mut().poll(&mut cx).is_pending());

    let calls = Cell::new(0);
    let hook = ReopenOnce {
        pool: spec.pool(),
        calls: &calls,
    };
    tickets.seek_deferred_on(t1, spec.number(), &hook, now);
    drop(ON_WAKE.with(RefCell::take));

    assert!(
        on_wake.0.load(SeqCst),
        "synchronous wake of t1 must cancel promoted ticket t2 before t2's seek runs"
    );
    assert_eq!(stands(&tickets, t1), Some(Wait::Now));
    assert_eq!(
        calls.get(),
        1,
        "canceled promoted ticket t2 must not execute a second put_out_checked eviction"
    );
}

#[test]
fn deferred_sized_reopened_wake_arms_promoted_head_to_seek() {
    struct FirstFitReopenSpec<'a> {
        pool: Pool,
        tickets: &'a Tickets,
        cancel_first: Cell<Option<u64>>,
        calls: Cell<usize>,
    }

    struct FirstFitRoom<'a> {
        spec: &'a FirstFitReopenSpec<'a>,
        now: Instant,
    }

    impl Room for FirstFitRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.spec.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.spec.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.spec.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.spec.pool.candidate(part, pools, band)
        }
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.spec.pool.turn_stands(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.spec.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.spec.pool.unbook(part, pools);
        }
        fn unbooking_closed(&self) -> bool {
            self.spec.pool.unbooking_closed()
        }
        fn unstaffed(&self) -> bool {
            self.spec.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.spec.pool.unlisted()
        }
        fn number(&self) -> u64 {
            self.spec.pool.number()
        }
        fn waits(&self, any: bool) {
            self.spec.pool.waits(any);
        }
        fn terms(&self) -> Terms {
            self.spec.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.spec.pool.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.pool.ended(band, end, waited);
        }
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
            let n = self.spec.calls.get() + 1;
            self.spec.calls.set(n);
            if n == 1 {
                if let Some(id) = self.spec.cancel_first.take() {
                    assert!(self.spec.tickets.give_up(id, self.spec, self.now));
                }
                self.spec.pool.free.set(1);
                return PutOut::Reopened(Some(-100));
            }
            PutOut::Evicted(-100)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.spec.pool.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.spec.pool.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            self.spec.pool.owing()
        }
    }

    impl Rooms for FirstFitReopenSpec<'_> {
        type Room<'a>
            = FirstFitRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == ADMISSION && model == MODEL).then_some(FirstFitRoom {
                spec: self,
                now: Instant::now(),
            })
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let entries = || {
        BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::FirstFit,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::FirstFit,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ])
    };

    // Cases 0-1: wake_deferred_orders with t1 canceled vs kept.
    // Cases 2-3: reported() or sweep() before upkeep with t1 canceled.
    for case in 0..4 {
        let (tickets, now) = (Tickets::default(), Instant::now());
        let spec = FirstFitReopenSpec {
            pool: Pool {
                entries: entries(),
                terms: Terms {
                    queue_size: 8,
                    ..TERMS
                },
                ..Pool::with_room(0)
            },
            tickets: &tickets,
            cancel_first: Cell::new(None),
            calls: Cell::new(0),
        };
        spec.pool.unbooking.set(true);
        let t1 = held(tickets.admit(&asked(-5, 1), &spec.pool, &spec, now));
        let t2 = held(tickets.admit(&asked(-5, 2), &spec.pool, &spec, now));
        let t3 = held(tickets.admit(&asked(-5, 3), &spec.pool, &spec, now));
        spec.pool.unbooking.set(false);
        if case != 1 {
            spec.cancel_first.set(Some(t1));
        }
        let room = FirstFitRoom { spec: &spec, now };
        tickets.seek_deferred_on(t1, spec.number(), &room, now);
        assert_eq!(spec.calls.get(), 1);
        let expected_woken = if case == 1 { t1 } else { t2 };
        let expected_promoted = if case == 1 { t2 } else { t3 };
        assert_eq!(
            stands(&tickets, expected_woken),
            None,
            "case={case}: first-fit request-path reopen must defer wake to upkeep"
        );
        match case {
            0 | 1 => tickets.wake_deferred_orders(&spec, now),
            2 => tickets.reported(&spec, now),
            _ => tickets.sweep(&spec, now),
        }
        assert_eq!(
            stands(&tickets, expected_woken),
            Some(Wait::Now),
            "case={case}: deferred wake must turn waiting head"
        );
        assert_eq!(
            spec.calls.get(),
            2,
            "case={case}: promoted head behind deferred first-fit Reopened wake must seek a second victim"
        );
        assert_eq!(stands(&tickets, expected_promoted), None);
    }
}

#[test]
fn first_fit_filing_consumes_deferred_reopen_and_arms_promoted_head() {
    struct Spec<'a> {
        pool: Pool,
        tickets: &'a Tickets,
        cancel_first: Cell<Option<u64>>,
        calls: Cell<usize>,
    }

    struct RoomRef<'a> {
        spec: &'a Spec<'a>,
        now: Instant,
    }

    impl Room for RoomRef<'_> {
        fn holds(&self, band: i32) -> bool {
            self.spec.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.spec.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.spec.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.spec.pool.candidate(part, pools, band)
        }
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.spec.pool.turn_stands(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.spec.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.spec.pool.unbook(part, pools);
        }
        fn unbooking_closed(&self) -> bool {
            self.spec.pool.unbooking_closed()
        }
        fn unstaffed(&self) -> bool {
            self.spec.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.spec.pool.unlisted()
        }
        fn number(&self) -> u64 {
            self.spec.pool.number()
        }
        fn waits(&self, any: bool) {
            self.spec.pool.waits(any);
        }
        fn terms(&self) -> Terms {
            self.spec.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.spec.pool.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.pool.ended(band, end, waited);
        }
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
            let n = self.spec.calls.get() + 1;
            self.spec.calls.set(n);
            if n == 1 {
                if let Some(id) = self.spec.cancel_first.take() {
                    assert!(self.spec.tickets.give_up(id, self.spec, self.now));
                }
                self.spec.pool.free.set(1);
                return PutOut::Reopened(Some(-100));
            }
            PutOut::Evicted(-100)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.spec.pool.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.spec.pool.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            self.spec.pool.owing()
        }
    }

    impl Rooms for Spec<'_> {
        type Room<'a>
            = RoomRef<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == ADMISSION && model == MODEL).then_some(RoomRef {
                spec: self,
                now: Instant::now(),
            })
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let entries = || {
        BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::FirstFit,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::FirstFit,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ])
    };

    for unrelated_before_upkeep in [false, true] {
        let (tickets, now) = (Tickets::default(), Instant::now());
        let spec = Spec {
            pool: Pool {
                entries: entries(),
                terms: Terms {
                    queue_size: 8,
                    ..TERMS
                },
                ..Pool::with_room(0)
            },
            tickets: &tickets,
            cancel_first: Cell::new(None),
            calls: Cell::new(0),
        };
        spec.pool.unbooking.set(true);
        let t1 = held(tickets.admit(&asked(-5, 1), &spec.pool, &spec, now));
        let t2 = held(tickets.admit(&asked(-5, 2), &spec.pool, &spec, now));
        let t3 = held(tickets.admit(&asked(-5, 3), &spec.pool, &spec, now));
        spec.pool.unbooking.set(false);
        spec.cancel_first.set(Some(t1));
        let room = RoomRef { spec: &spec, now };
        tickets.seek_deferred_on(t1, spec.number(), &room, now);
        assert_eq!(spec.calls.get(), 1);
        assert_eq!(stands(&tickets, t2), None);

        let t4 = held(tickets.admit(&asked(-5, 4), &spec.pool, &spec, now));
        assert_eq!(
            stands(&tickets, t2),
            Some(Wait::Now),
            "first-fit filing pass turns t2 using the reopened slot"
        );
        if unrelated_before_upkeep {
            spec.pool.free.set(2);
        }
        tickets.wake_deferred_orders(&spec, now);
        if unrelated_before_upkeep {
            assert_eq!(stands(&tickets, t3), Some(Wait::Now));
            assert_eq!(stands(&tickets, t4), None);
            assert_eq!(
                spec.calls.get(),
                1,
                "consumed reopen marker must not arm t4 when t3 takes unrelated capacity"
            );
        } else {
            assert_eq!(
                spec.calls.get(),
                2,
                "first-fit filing pass turning t2 must arm promoted t3 to seek on upkeep"
            );
            assert_eq!(stands(&tickets, t3), None);
            assert_eq!(stands(&tickets, t4), None);
        }
    }
}

#[test]
fn canceled_order_discards_deferred_reopen_marker_for_later_order() {
    struct Spec<'a> {
        pool: Pool,
        tickets: &'a Tickets,
        cancel_in_seek: Cell<Option<u64>>,
        calls: Cell<usize>,
    }

    struct RoomRef<'a> {
        spec: &'a Spec<'a>,
        now: Instant,
    }

    impl Room for RoomRef<'_> {
        fn holds(&self, band: i32) -> bool {
            self.spec.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.spec.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.spec.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.spec.pool.candidate(part, pools, band)
        }
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.spec.pool.turn_stands(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.spec.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.spec.pool.unbook(part, pools);
        }
        fn unbooking_closed(&self) -> bool {
            self.spec.pool.unbooking_closed()
        }
        fn unstaffed(&self) -> bool {
            self.spec.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.spec.pool.unlisted()
        }
        fn number(&self) -> u64 {
            self.spec.pool.number()
        }
        fn waits(&self, any: bool) {
            self.spec.pool.waits(any);
        }
        fn terms(&self) -> Terms {
            self.spec.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.spec.pool.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.pool.ended(band, end, waited);
        }
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
            let n = self.spec.calls.get() + 1;
            self.spec.calls.set(n);
            if n == 1 {
                if let Some(id) = self.spec.cancel_in_seek.take() {
                    assert!(self.spec.tickets.give_up(id, self.spec, self.now));
                }
                return PutOut::Reopened(Some(-100));
            }
            PutOut::Evicted(-100)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.spec.pool.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.spec.pool.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            self.spec.pool.owing()
        }
    }

    impl Rooms for Spec<'_> {
        type Room<'a>
            = RoomRef<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == ADMISSION && model == MODEL).then_some(RoomRef {
                spec: self,
                now: Instant::now(),
            })
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let entries = || {
        BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::FirstFit,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 8,
                queue_order: QueueOrder::FirstFit,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ])
    };

    for cancel_after_record in [false, true] {
        let (tickets, now) = (Tickets::default(), Instant::now());
        let spec = Spec {
            pool: Pool {
                entries: entries(),
                terms: Terms {
                    queue_size: 8,
                    ..TERMS
                },
                ..Pool::with_room(0)
            },
            tickets: &tickets,
            cancel_in_seek: Cell::new(None),
            calls: Cell::new(0),
        };
        spec.pool.unbooking.set(true);
        let t1 = held(tickets.admit(&asked(-5, 1), &spec.pool, &spec, now));
        let t2 =
            cancel_after_record.then(|| held(tickets.admit(&asked(-5, 2), &spec.pool, &spec, now)));
        spec.pool.unbooking.set(false);
        spec.cancel_in_seek.set(Some(t1));
        let room = RoomRef { spec: &spec, now };
        tickets.seek_deferred_on(t1, spec.number(), &room, now);
        assert_eq!(spec.calls.get(), 1);
        if let Some(t2) = t2 {
            assert!(tickets.give_up(t2, &spec, now));
        }
        tickets.wake_deferred_orders(&spec, now);

        spec.pool.unbooking.set(true);
        let n1 = held(tickets.admit(&asked(-5, 10), &spec.pool, &spec, now));
        let n2 = held(tickets.admit(&asked(-5, 11), &spec.pool, &spec, now));
        spec.pool.unbooking.set(false);
        spec.pool.free.set(1);
        tickets.reported(&spec, now);
        assert_eq!(stands(&tickets, n1), Some(Wait::Now));
        assert_eq!(stands(&tickets, n2), None);
        assert_eq!(
            spec.calls.get(),
            1,
            "cancel_after_record={cancel_after_record}: canceled order must not leave a reopen marker for a later order"
        );
    }
}

#[test]
fn overflowing_deferred_sized_reopens_does_not_arm_unrelated_order() {
    struct Entry {
        pool: Pool,
        cancel_first: Cell<Option<u64>>,
        calls: Cell<usize>,
    }

    struct MultiSpec<'a> {
        entries: FxHashMap<String, Entry>,
        tickets: &'a Tickets,
    }

    struct MultiRoom<'a> {
        spec: &'a MultiSpec<'a>,
        entry: &'a Entry,
        now: Instant,
    }

    impl Room for MultiRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.entry.pool.holds(band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            self.entry.pool.arrives(part, pools, band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.entry.pool.book(part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.entry.pool.candidate(part, pools, band)
        }
        fn turn_stands(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            self.entry.pool.turn_stands(part, pools, band)
        }
        fn measure(&self, band: i32) -> Measure {
            self.entry.pool.measure(band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            self.entry.pool.unbook(part, pools);
        }
        fn unbooking_closed(&self) -> bool {
            self.entry.pool.unbooking_closed()
        }
        fn unstaffed(&self) -> bool {
            self.entry.pool.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.entry.pool.unlisted()
        }
        fn number(&self) -> u64 {
            self.entry.pool.number()
        }
        fn waits(&self, any: bool) {
            self.entry.pool.waits(any);
        }
        fn terms(&self) -> Terms {
            self.entry.pool.terms()
        }
        fn entries(&self) -> &BandEntries {
            self.entry.pool.entries()
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.entry.pool.ended(band, end, waited);
        }
        fn put_out_checked(&self, _: Part, _: u8, _: (i32, bool), _: bool) -> PutOut {
            let n = self.entry.calls.get() + 1;
            self.entry.calls.set(n);
            if n == 1 {
                if let Some(id) = self.entry.cancel_first.take() {
                    assert!(self.spec.tickets.give_up(id, self.spec, self.now));
                }
                self.entry.pool.free.set(1);
                return PutOut::Reopened(Some(-100));
            }
            PutOut::Evicted(-100)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.entry.pool.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            self.entry.pool.took_turn(part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            self.entry.pool.owing()
        }
    }

    impl Rooms for MultiSpec<'_> {
        type Room<'a>
            = MultiRoom<'a>
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<Self::Room<'a>> {
            (admission == ADMISSION)
                .then(|| self.entries.get(model))
                .flatten()
                .map(|entry| MultiRoom {
                    spec: self,
                    entry,
                    now: Instant::now(),
                })
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let make_pool = |order: QueueOrder| Pool {
        entries: BandEntries::of([
            BandTerms {
                bands: (-10, -1),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 512,
                queue_order: order,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -11),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 512,
                queue_order: order,
                limit_percent: 100,
            },
        ])
        .putting_out([
            (true, QueuePreemptible::Never),
            (false, QueuePreemptible::BeforeFirstByte),
        ]),
        terms: Terms {
            queue_size: 512,
            ..TERMS
        },
        ..Pool::with_room(0)
    };

    let (tickets, now) = (Tickets::default(), Instant::now());
    let count = OWED_ORDERS_CAP + 1;
    let mut entries = FxHashMap::default();
    for i in 0..count {
        entries.insert(
            format!("m-{i}"),
            Entry {
                pool: make_pool(QueueOrder::FirstFit),
                cancel_first: Cell::new(None),
                calls: Cell::new(0),
            },
        );
    }
    entries.insert(
        "other".to_owned(),
        Entry {
            pool: make_pool(QueueOrder::Fifo),
            cancel_first: Cell::new(None),
            calls: Cell::new(0),
        },
    );
    let spec = MultiSpec {
        entries,
        tickets: &tickets,
    };

    let ask_on = |model: &'static str, seed: u64| Asked {
        model,
        ..asked(-5, seed)
    };
    let mut expected_woken = Vec::with_capacity(count);
    for i in 0..count {
        let model = format!("m-{i}");
        let entry = &spec.entries[&model];
        entry.pool.unbooking.set(true);
        let a1 = Asked {
            model: &model,
            ..asked(-5, (i as u64) * 3 + 1)
        };
        let a2 = Asked {
            model: &model,
            ..asked(-5, (i as u64) * 3 + 2)
        };
        let a3 = Asked {
            model: &model,
            ..asked(-5, (i as u64) * 3 + 3)
        };
        let t1 = held(tickets.admit(&a1, &entry.pool, &spec, now));
        let t2 = held(tickets.admit(&a2, &entry.pool, &spec, now));
        let _t3 = held(tickets.admit(&a3, &entry.pool, &spec, now));
        entry.pool.unbooking.set(false);
        entry.cancel_first.set(Some(t1));
        let room = MultiRoom {
            spec: &spec,
            entry,
            now,
        };
        tickets.seek_deferred_on(t1, spec.number(), &room, now);
        assert_eq!(entry.calls.get(), 1);
        expected_woken.push((model, t2));
    }

    let other = &spec.entries["other"];
    other.pool.unbooking.set(true);
    let h1 = held(tickets.admit(&ask_on("other", 10_001), &other.pool, &spec, now));
    let h2 = held(tickets.admit(&ask_on("other", 10_002), &other.pool, &spec, now));
    other.pool.unbooking.set(false);

    other.pool.free.set(1);
    tickets.woken(&spec, now);
    assert_eq!(stands(&tickets, h1), Some(Wait::Now));
    assert_eq!(stands(&tickets, h2), None);
    assert_eq!(
        other.calls.get(),
        0,
        "overflowing 65 pending sized reopens must not arm unrelated order promoted head h2"
    );

    tickets.wake_deferred_orders(&spec, now);
    for (model, t2) in &expected_woken {
        assert_eq!(
            stands(&tickets, *t2),
            Some(Wait::Now),
            "{model}: deferred reopen must still wake t2 after overflow"
        );
        assert_eq!(
            spec.entries[model].calls.get(),
            2,
            "{model}: deferred reopen must still arm promoted t3 after overflow"
        );
    }
    assert_eq!(
        other.calls.get(),
        0,
        "unrelated order must still have zero evictions after upkeep wake"
    );
}

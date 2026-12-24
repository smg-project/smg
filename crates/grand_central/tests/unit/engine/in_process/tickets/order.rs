use smg_worker::load::state::LoadSnapshot;

use super::*;
use crate::engine::{
    framework::admission::{
        booked::{DECODES, FIRST},
        Admitted as AdmissionRoom, BandTerms,
    },
    in_process::tickets::order::Starved,
    records::DecisionClock,
    view::WorkerId,
};

const AGE: Duration = Duration::from_millis(500);

const LARGE: Part = Part {
    tokens: 64,
    uncached: 0,
    output: 0,
};

fn entry(bands: (i32, i32)) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 64,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    }
}

fn first_fit(bands: (i32, i32)) -> BandTerms {
    BandTerms {
        queue_order: QueueOrder::FirstFit,
        ..entry(bands)
    }
}

fn fitting(entries: &[((i32, i32), bool)]) -> Spec {
    let listed = entries.iter().map(|&(bands, chooses)| {
        if chooses {
            first_fit(bands)
        } else {
            entry(bands)
        }
    });
    let pool = Pool {
        entries: BandEntries::of(listed),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn large(band: i32, seed: u64) -> Asked<'static> {
    Asked {
        part: LARGE,
        ..asked(band, seed)
    }
}

fn again(band: i32, id: u64) -> Asked<'static> {
    Asked {
        ticket: Some(id),
        ..asked(band, id)
    }
}

fn sized() -> Spec {
    let pool = Pool {
        by_tokens: Cell::new(true),
        entries: BandEntries::of([first_fit((-100, -100))]),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn of_sizes<const N: usize>(
    tickets: &Tickets,
    spec: &Spec,
    now: Instant,
    sizes: [u32; N],
) -> [u64; N] {
    let mut seed = 0;
    sizes.map(|tokens| {
        seed += 1;
        let part = Part {
            tokens,
            uncached: 0,
            output: 0,
        };
        let asked = Asked {
            part,
            ..asked(-100, seed)
        };
        held(tickets.admit(&asked, spec.pool(), spec, now))
    })
}

#[test]
fn the_earliest_ticket_that_fits_goes_where_the_first_does_not() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let next = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, first), None, "the first one waits on");
    assert_eq!(stands(&tickets, next), None, "the room went once");
    assert_eq!(spec.pool().booked.get(), 1, "the turn books its part");
    assert!(spec.pool().waits.get(), "tickets wait still");

    let passed = tickets.admit(&again(-100, small), spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(
        ended(spec.pool()),
        [(-100, TicketEnd::Turn, Duration::ZERO)]
    );
}

#[test]
fn under_fifo_no_ticket_passes_the_first() {
    let spec = fitting(&[((-100, -100), false), ((-50, -50), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "it waits behind the first");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 0, "`fifo` takes no look");
}

#[test]
fn a_pass_reads_the_first_32_tickets_of_the_band_and_no_more() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let ahead: Vec<u64> = (1..=32)
        .map(|seed| held(tickets.admit(&large(-100, seed), spec.pool(), &spec, now)))
        .collect();
    let small = held(tickets.admit(&asked(-100, 33), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "the 33rd is not read");
    assert_eq!(spec.pool().looks.get(), 32, "one look a ticket");

    tickets.give_up(ahead[0], &spec, now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the 32nd is");
    assert_eq!(spec.pool().looks.get(), 64);
}

#[test]
fn a_part_over_the_measures_room_gets_no_look() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, over, small] = of_sizes(&tickets, &spec, now, [64, 32, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, over), None, "it asks 32 of the 8 left");
    assert_eq!(stands(&tickets, first), None);
    let looks = spec.pool().looks.get();
    assert_eq!(looks, 2, "the first ticket's, and the one that fits");
}

#[test]
fn a_pass_ends_at_a_full_measure() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waiting = of_sizes(&tickets, &spec, now, [8, 128, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(64);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    for id in waiting {
        assert_eq!(stands(&tickets, id), None, "no room is left");
    }
    assert_eq!(spec.pool().looks.get(), 1, "the first ticket's alone");
}

#[test]
fn an_order_of_one_ticket_runs_no_pass() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [lone] = of_sizes(&tickets, &spec, now, [64]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), None, "it asks 64 of the 8 left");
    assert_eq!(spec.pool().looks.get(), 0, "nothing to choose among");

    spec.pool().booked.set(0);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lone), Some(Wait::Now), "by arrival");
    assert_eq!(
        spec.pool().looks.get(),
        0,
        "a turn by arrival looks at none"
    );
}

#[test]
fn the_measure_is_read_again_behind_a_turn() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, over, last] = of_sizes(&tickets, &spec, now, [64, 8, 16, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(48);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!(stands(&tickets, last), Some(Wait::Now), "8 were left");
    assert_eq!(stands(&tickets, over), None, "it asks 16 of the 8 left");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 3, "the first's, and one a turn");
    assert_eq!(spec.pool().booked.get(), 64);
}

#[test]
fn a_turn_that_fills_the_room_leaves_one_look_behind_it() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let [first, second, third, last] = of_sizes(&tickets, &spec, now, [64, 8, 8, 8]);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, second), Some(Wait::Now), "8 were left");
    for id in [first, third, last] {
        assert_eq!(stands(&tickets, id), None, "the turn filled the room");
    }
    let looks = spec.pool().looks.get();
    assert_eq!(
        looks, 3,
        "the first's, the turn's, and one at the full room"
    );
    assert_eq!(spec.pool().booked.get(), 64);
}

#[test]
fn nobody_passes_a_starved_ticket() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, small), None, "the first one is starved");
    assert_eq!(stands(&tickets, first), None, "and it does not fit");
    assert_eq!(spec.pool().looks.get(), 0, "no look is taken behind it");

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "not starved yet");
}

#[test]
fn a_pass_ends_at_a_starved_ticket_inside_the_reach() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now + AGE));
    let starved = held(tickets.admit(&large(-100, 2), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now + AGE));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(spec.pool().looks.get(), 1, "the first alone is read");
    for id in [first, starved, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes ticket 2");
    }
}

#[test]
fn a_starved_ticket_over_the_measures_room_ends_the_pass() {
    let spec = sized();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let file = |tokens, seed, at| {
        let part = Part {
            tokens,
            uncached: 0,
            output: 0,
        };
        let asked = Asked {
            part,
            ..asked(-100, seed)
        };
        held(tickets.admit(&asked, spec.pool(), &spec, at))
    };
    let first = file(64, 1, now + AGE);
    let starved = file(32, 2, now);
    let small = file(8, 3, now + AGE);

    spec.pool().looks.set(0);
    spec.pool().free.set(64);
    spec.pool().booked.set(56);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(spec.pool().looks.get(), 1, "the first alone is read");
    for id in [first, starved, small] {
        assert_eq!(stands(&tickets, id), None, "nobody passes ticket 2");
    }
}

#[test]
fn a_tickets_age_is_one_compare_of_two_times() {
    let now = Instant::now() + Duration::from_secs(3600);
    let step = Duration::from_nanos(1);
    let ages = [Duration::ZERO, step, AGE - step, AGE, AGE + step];
    for threshold in [Duration::ZERO, AGE, Duration::MAX] {
        let starved = Starved::of((-100, now, threshold));
        let issues = ages.map(|age| now - age).into_iter().chain([now + AGE]);
        for issued in issues {
            let waited = now.saturating_duration_since(issued);
            assert_eq!(
                starved.at(issued),
                waited >= threshold,
                "waited {waited:?}, the threshold {threshold:?}"
            );
        }
    }
}

#[test]
fn no_lower_band_goes_where_no_ticket_of_the_first_band_fits() {
    let spec = fitting(&[((-50, -50), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-50, 1), spec.pool(), &spec, now));
    let lower = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lower), None, "a lower band waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 1, "the first band alone is read");

    let spec = fitting(&[((-100, -100), true)]);
    let tickets = Tickets::default();
    let first = held(tickets.admit(&large(-50, 1), spec.pool(), &spec, now));
    let _large = held(tickets.admit(&large(-100, 2), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), None, "the first band is `fifo`");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 0);
}

#[test]
fn a_pass_reads_its_queues_tickets_of_every_band() {
    let spec = fitting(&[((-100, -91), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-91, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits");
    assert_eq!(stands(&tickets, first), None, "the queue's first waits on");
}

#[test]
fn a_pass_reads_the_band_where_the_order_stops() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let higher = held(tickets.admit(&asked(-50, 1), spec.pool(), &spec, now));
    let first = held(tickets.admit(&large(-100, 2), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, higher), Some(Wait::Now), "its band's turn");
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it passes");
    assert_eq!(stands(&tickets, first), None, "the first one waits on");
    assert_eq!(spec.pool().looks.get(), 2, "the lower band alone is read");
}

#[test]
fn an_arrival_that_fits_is_chosen_behind_its_filing() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "at its filing");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().looks.get(), 3, "its own, then the pass's two");
    assert!(spec.pool().waits.get(), "the first one waits still");

    let passed = tickets.admit(&again(-100, small), spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
}

#[test]
fn the_pass_behind_a_filing_keeps_the_rules_of_a_pass() {
    let now = Instant::now();
    let filed = |spec: &Spec, tickets: &Tickets, seed: u64, at: Instant| {
        spec.pool().looks.set(0);
        let id = held(tickets.admit(&asked(-100, seed), spec.pool(), spec, at));
        (stands(tickets, id), spec.pool().looks.get())
    };

    let (spec, tickets) = (fitting(&[((-100, -100), true)]), Tickets::default());
    let _first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    assert_eq!(filed(&spec, &tickets, 2, now + AGE), (None, 1));

    let (spec, tickets) = (fitting(&[((-100, -100), true)]), Tickets::default());
    for seed in 1..=32 {
        let _ahead = held(tickets.admit(&large(-100, seed), spec.pool(), &spec, now));
    }
    spec.pool().free.set(1);
    assert_eq!(filed(&spec, &tickets, 33, now), (None, 33));

    let (spec, tickets) = (fitting(&[((-100, -100), true)]), Tickets::default());
    let _higher = held(tickets.admit(&large(-50, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    assert_eq!(filed(&spec, &tickets, 2, now), (None, 1));

    let later = fitting(&[((-100, -100), true)]).later();
    let tickets = Tickets::default();
    let _first = held(tickets.admit(&large(-100, 1), later.pool(), &later, now));
    later.pool().free.set(1);
    assert_eq!(filed(&later, &tickets, 2, now), (None, 0));
}

#[test]
fn the_pass_behind_a_filing_takes_the_earliest_ticket_that_fits() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let earlier = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    let new = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, earlier), Some(Wait::Now), "the earliest");
    assert_eq!(stands(&tickets, new), None, "the room went");
    assert_eq!(stands(&tickets, first), None);
}

#[test]
fn a_filing_that_would_not_fit_asks_no_pass() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let _first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    let _new = held(tickets.admit(&large(-100, 3), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, small), None, "no pass ran");
    assert_eq!(spec.pool().looks.get(), 1);
}

#[test]
fn a_look_judges_a_part_under_its_bands_ceiling() {
    let half = BandTerms {
        limit_percent: 50,
        ..first_fit((-100, -100))
    };
    let pool = Pool {
        entries: BandEntries::of([half, entry((-10, -1))]),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().booked.set(2);
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    spec.pool().looks.set(0);
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(stands(&tickets, small), None, "none under its ceiling");
    assert_eq!(spec.pool().looks.get(), 1, "its own look, and no pass");

    spec.pool().booked.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "it fits now");
    assert_eq!(stands(&tickets, first), None, "the large one waits on");
}

#[test]
fn an_ask_that_states_its_waiting_ticket_runs_no_pass() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let _first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let small = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    spec.pool().looks.set(0);
    spec.pool().free.set(1);
    let stated = tickets.admit(&again(-100, small), spec.pool(), &spec, now);
    assert!(matches!(stated, Admitted::Held { filed: false, .. }));
    assert_eq!(stands(&tickets, small), None, "it waits for its turn");
    assert_eq!(spec.pool().looks.get(), 0);
}

#[test]
fn the_entries_say_first_fit_where_one_of_them_does() {
    let (low, high) = ((-100, -100), (-50, -50));
    assert!(!BandEntries::NONE.chooses());
    let plain = BandEntries::of([entry(low), entry(high)]);
    assert!(!plain.chooses() && !plain.walks() && !plain.passes());

    let second = BandEntries::of([entry(low), first_fit(high)]);
    assert!(second.chooses());
    assert!(second.passes() && !second.ages());
    assert!(second.walks(), "its first tickets go by arrival");
    assert!(!second.every_turn());
    let until = 500;
    assert_eq!(second.order_of(-50), (QueueOrder::FirstFit, until));
    assert_eq!(second.order_of(-100), (QueueOrder::Fifo, until));
    assert_eq!(second.order_of(0), (QueueOrder::Fifo, 0), "no entry");
}

#[test]
fn a_look_whose_room_went_books_nothing_and_the_pass_goes_on() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let lost = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let next = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    spec.pool().loses.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, lost), None, "its booking found no room");
    assert_eq!(stands(&tickets, next), Some(Wait::Now), "the pass went on");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(spec.pool().booked.get(), 1);
}

#[test]
fn a_pushed_spec_changes_the_order_and_puts_no_ticket_out() {
    let before = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), before.pool(), &before, now));
    let small = held(tickets.admit(&asked(-100, 2), before.pool(), &before, now));

    let fifo = fitting(&[((-100, -100), false)]).later();
    fifo.pool().free.set(1);
    tickets.pushing().applied(&fifo, now);
    assert_eq!(stands(&tickets, small), None, "`fifo`: it waits");
    assert_eq!(stands(&tickets, first), None);
    assert_eq!(tickets.waiting(), [(Arc::from(ADMISSION), 2)]);

    let fits = fitting(&[((-100, -100), true)]).later().later();
    fits.pool().free.set(1);
    tickets.pushing().applied(&fits, now);
    assert_eq!(stands(&tickets, small), Some(Wait::Now), "the later word");
    assert_eq!(stands(&tickets, first), None);
}

#[test]
fn a_gateways_ticket_that_passes_is_listed_for_its_session() {
    let spec = fitting(&[((-100, -100), true)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let north = GatewayId(7);
    let of = |asked: Asked<'static>| Asked {
        gateway: north,
        ..asked
    };
    let _first = held(tickets.admit(&of(large(-100, 1)), spec.pool(), &spec, now));
    let small = held(tickets.admit(&of(asked(-100, 2)), spec.pool(), &spec, now));
    let turns = tickets.turned_of(north);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turns.take(), [small], "the turn of the ticket that fits");
}

#[test]
fn wake_all_respects_first_fit_reach_when_another_order_needs_refresh() {
    struct OneUnobservable {
        spec: Spec,
        unobs_room: u64,
        refreshes: Cell<u32>,
    }

    impl Rooms for OneUnobservable {
        type Room<'a>
            = &'a Pool
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<&'a Pool> {
            self.spec.room(admission, model, pools)
        }

        fn needs_unobservable_refresh(&self, room: &Self::Room<'_>) -> bool {
            room.number() == self.unobs_room
        }

        fn refresh_unobservable(&self, _room: &Self::Room<'_>) {
            self.refreshes.set(self.refreshes.get() + 1);
        }

        fn number(&self) -> u64 {
            self.spec.number()
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let models = ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7"];
    let mut spec = Spec::default();
    for model in models {
        let pool = Pool {
            entries: BandEntries::of([first_fit((-100, -100))]),
            largest: Cell::new(PART.tokens),
            terms: Terms {
                queue_size: 64,
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        spec = spec.with(model, model, pool);
    }
    let unobs_pool = Pool {
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let unobs_room = unobs_pool.number();
    spec = spec.with("unobs", "unobs", unobs_pool);

    let (tickets, now) = (Tickets::default(), Instant::now());
    let mut seed = 1_u64;
    let mut pairs = Vec::new();
    for model in models {
        let pool = &spec.0[&(model, model)];
        for _ in 0..31 {
            let ask = Asked {
                admission: model,
                model,
                ..large(-100, seed)
            };
            seed += 1;
            let _ = held(tickets.admit(&ask, pool, &spec, now));
        }
        let fit_32 = held(tickets.admit(
            &Asked {
                admission: model,
                model,
                ..asked(-100, seed)
            },
            pool,
            &spec,
            now,
        ));
        seed += 1;
        let fit_33 = held(tickets.admit(
            &Asked {
                admission: model,
                model,
                ..asked(-100, seed)
            },
            pool,
            &spec,
            now,
        ));
        seed += 1;
        pairs.push((model, fit_32, fit_33));
    }
    let _unobs = held(tickets.admit(
        &Asked {
            admission: "unobs",
            model: "unobs",
            ..asked(-100, seed)
        },
        &spec.0[&("unobs", "unobs")],
        &spec,
        now,
    ));

    for model in models {
        spec.0[&(model, model)].free.set(2);
    }
    let wrapped = OneUnobservable {
        spec,
        unobs_room,
        refreshes: Cell::new(0),
    };
    tickets.reported(&wrapped, now);
    assert_eq!(wrapped.refreshes.get(), 1);
    for (model, fit_32, fit_33) in pairs {
        assert_eq!(
            stands(&tickets, fit_32),
            Some(Wait::Now),
            "{model}: ticket 32 must wake within REACH"
        );
        assert_eq!(
            stands(&tickets, fit_33),
            None,
            "{model}: ticket 33 must not wake in the same report (beyond REACH=32)"
        );
    }
}

#[test]
fn wake_all_resolves_observable_orders_in_one_pass() {
    struct CountingRooms {
        spec: Spec,
        lookups: Cell<u32>,
    }

    impl Rooms for CountingRooms {
        type Room<'a>
            = &'a Pool
        where
            Self: 'a;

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

    let make_pool = || Pool {
        terms: Terms {
            queue_size: 8,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default()
        .with("m0", "m0", make_pool())
        .with("m1", "m1", make_pool());
    let (tickets, now) = (Tickets::default(), Instant::now());
    let t0 = held(tickets.admit(
        &Asked {
            admission: "m0",
            model: "m0",
            ..asked(-100, 1)
        },
        &spec.0[&("m0", "m0")],
        &spec,
        now,
    ));
    let t1 = held(tickets.admit(
        &Asked {
            admission: "m1",
            model: "m1",
            ..asked(-100, 2)
        },
        &spec.0[&("m1", "m1")],
        &spec,
        now,
    ));

    spec.0[&("m0", "m0")].free.set(1);
    spec.0[&("m1", "m1")].free.set(1);
    let wrapped = CountingRooms {
        spec,
        lookups: Cell::new(0),
    };
    tickets.reported(&wrapped, now);
    assert_eq!(
        wrapped.lookups.get(),
        2,
        "observable wake_all must resolve each waiting order once, not twice"
    );
    assert_eq!(stands(&tickets, t0), Some(Wait::Now));
    assert_eq!(stands(&tickets, t1), Some(Wait::Now));
}

#[test]
fn a_threshold_ends_no_pass_and_half_wait_bounds_passing() {
    let aged = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 100,
        queue_size: 64,
        queue_order: QueueOrder::FirstFit,
        limit_percent: 100,
    };
    let pool = Pool {
        entries: BandEntries::of([aged]),
        largest: Cell::new(PART.tokens),
        terms: Terms {
            queue_size: 64,
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&large(-100, 1), spec.pool(), &spec, now));
    let at_threshold = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let under_half = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    let at_half = held(tickets.admit(&asked(-100, 4), spec.pool(), &spec, now));

    // At starvation_threshold_ms (100 ms < 500 ms), `first` is starved but still cannot fit;
    // passing continues until half of timeout_ms (500 ms).
    spec.pool().free.set(1);
    tickets.reported(&spec, now + Duration::from_millis(100));
    assert_eq!(
        stands(&tickets, at_threshold),
        Some(Wait::Now),
        "a threshold alone does not stop passing under half of timeout_ms"
    );
    assert_eq!(stands(&tickets, first), None);

    spec.pool().free.set(2);
    tickets.reported(&spec, now + Duration::from_millis(499));
    assert_eq!(
        stands(&tickets, under_half),
        Some(Wait::Now),
        "a millisecond under half of timeout_ms still passes"
    );

    spec.pool().free.set(3);
    tickets.reported(&spec, now + Duration::from_millis(500));
    assert_eq!(
        stands(&tickets, at_half),
        None,
        "at half of timeout_ms no ticket passes"
    );
}

#[test]
fn half_a_wait_is_rounded_up_to_a_whole_millisecond() {
    for (wait_ms, expected) in [
        (1, 1),
        (2, 1),
        (3, 2),
        (1_000, 500),
        (1_001, 501),
        (3_599_999, 1_800_000),
    ] {
        let own = BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: wait_ms,
            starvation_threshold_ms: 0,
            queue_size: 4,
            queue_order: QueueOrder::FirstFit,
            limit_percent: 100,
        };
        let entries = BandEntries::of([own]);
        assert_eq!(
            entries.order_of(-100),
            (QueueOrder::FirstFit, expected),
            "timeout_ms={wait_ms}"
        );
    }
}

struct AgedRoom(Pool);

impl Room for AgedRoom {
    fn holds(&self, band: i32) -> bool {
        self.0.holds(band)
    }

    fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
        if band.is_none() {
            if self.0.booked.get() < self.0.free.get() {
                self.0.booked.set(self.0.booked.get() + 1);
                return true;
            }
            return false;
        }
        self.0.book(part, pools, band)
    }

    fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
        self.0.candidate(part, pools, band)
    }

    fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
        self.0.arrives(part, pools, band)
    }

    fn measure(&self, band: i32) -> Measure {
        self.0.measure(band)
    }

    fn unbook(&self, part: Part, pools: u8) {
        self.0.unbook(part, pools);
    }

    fn unstaffed(&self) -> bool {
        self.0.unstaffed()
    }

    fn unlisted(&self) -> bool {
        self.0.unlisted()
    }

    fn number(&self) -> u64 {
        self.0.number()
    }

    fn waits(&self, any: bool) {
        self.0.waits(any);
    }

    fn terms(&self) -> Terms {
        self.0.terms()
    }

    fn entries(&self) -> &BandEntries {
        self.0.entries()
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        self.0.ended(band, end, waited);
    }

    fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
        self.0.put_out(part, pools, band)
    }

    fn sought(&self, band: i32) -> (bool, bool) {
        self.0.sought(band)
    }

    fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
        self.0.took_turn(part, pools, band, carried);
    }

    fn owing(&self) -> Option<&LoadLimits> {
        self.0.owing()
    }
}

#[test]
fn a_starved_promotion_schedules_an_off_request_wake_without_measuring_another_band() {
    struct AgedSpec(AgedRoom);

    impl Rooms for AgedSpec {
        type Room<'a>
            = &'a AgedRoom
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<&'a AgedRoom> {
            (admission == ADMISSION && model == MODEL).then_some(&self.0)
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    for queue_order in [QueueOrder::FirstFit, QueueOrder::BestFit] {
        let high = BandTerms {
            bands: (-10, -10),
            queue_timeout_ms: 100,
            starvation_threshold_ms: 60,
            queue_size: 64,
            queue_order,
            limit_percent: 100,
        };
        let low = entry((-100, -100));
        let spec = AgedSpec(AgedRoom(Pool {
            entries: BandEntries::of([high, low]),
            largest: Cell::new(0),
            terms: Terms {
                queue_size: 64,
                ..TERMS
            },
            ..Pool::with_room(0)
        }));
        let (tickets, now) = (Tickets::default(), Instant::now());
        let wake_orders = tickets.orders_wake();
        let sized_ask = |band: i32, tokens: u32, seed: u64| Asked {
            part: Part {
                tokens,
                uncached: 0,
                output: 0,
            },
            ..asked(band, seed)
        };

        let head_8 = held(tickets.admit(&sized_ask(-10, 8, 1), &spec.0, &spec, now));
        let follower_2 = held(tickets.admit(
            &sized_ask(-10, 2, 2),
            &spec.0,
            &spec,
            now + Duration::from_millis(40),
        ));

        spec.0 .0.free.set(2);
        spec.0 .0.largest.set(5);
        wake(
            &tickets,
            ADMISSION,
            MODEL,
            &spec.0,
            now + Duration::from_millis(55),
        );
        assert_eq!(stands(&tickets, head_8), None, "{queue_order:?}: 8 > 5");
        assert_eq!(
            stands(&tickets, follower_2),
            None,
            "{queue_order:?}: passing stopped at 50 ms"
        );
        assert!(!take_wake(&wake_orders));

        spec.0 .0.measures.set(0);
        let _unpromoted = held(tickets.admit(
            &sized_ask(-100, 2, 3),
            &spec.0,
            &spec,
            now + Duration::from_millis(59),
        ));
        assert_eq!(
            stands(&tickets, head_8),
            None,
            "{queue_order:?}: under 60 ms"
        );
        assert_eq!(
            spec.0 .0.measures.get(),
            0,
            "{queue_order:?}: unpromoted lower arrival must not measure higher band"
        );
        assert!(
            !take_wake(&wake_orders),
            "{queue_order:?}: unpromoted lower arrival must not schedule an owed wake"
        );

        let _promoted_by = held(tickets.admit(
            &sized_ask(-100, 2, 4),
            &spec.0,
            &spec,
            now + Duration::from_millis(60),
        ));
        assert_eq!(
            stands(&tickets, head_8),
            Some(Wait::Now),
            "{queue_order:?}: head promoted at 60 ms"
        );
        assert_eq!(
            stands(&tickets, follower_2),
            None,
            "{queue_order:?}: follower deferred off-request"
        );
        assert_eq!(
            spec.0 .0.measures.get(),
            0,
            "{queue_order:?}: lower arrival must not measure higher band on request path"
        );
        assert!(
            take_wake(&wake_orders),
            "{queue_order:?}: promotion exposing work must schedule an off-request wake"
        );

        tickets.wake_deferred_orders(&spec, now + Duration::from_millis(60));
        assert_eq!(
            stands(&tickets, follower_2),
            Some(Wait::Now),
            "{queue_order:?}: off-request wake grants runnable follower"
        );
    }
}

#[test]
fn a_deferred_order_wake_scans_only_the_owed_model_and_falls_back_over_cap() {
    struct MultiModelSpec {
        rooms: HashMap<String, AgedRoom>,
    }

    impl Rooms for MultiModelSpec {
        type Room<'a>
            = &'a AgedRoom
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<&'a AgedRoom> {
            (admission == ADMISSION)
                .then(|| self.rooms.get(model))
                .flatten()
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    const OTHER: &str = "model-b";
    let make_room = |queue_timeout_ms, starvation_threshold_ms| {
        let high = BandTerms {
            bands: (-10, -10),
            queue_timeout_ms,
            starvation_threshold_ms,
            queue_size: 512,
            queue_order: QueueOrder::BestFit,
            limit_percent: 100,
        };
        let low = BandTerms {
            queue_size: 512,
            ..entry((-100, -100))
        };
        AgedRoom(Pool {
            entries: BandEntries::of([high, low]),
            largest: Cell::new(0),
            terms: Terms {
                queue_size: 512,
                ..TERMS
            },
            ..Pool::with_room(0)
        })
    };

    let mut rooms = HashMap::new();
    rooms.insert(MODEL.to_owned(), make_room(100, 60));
    rooms.insert(OTHER.to_owned(), make_room(1000, 0));
    for idx in 0..OWED_ORDERS_CAP {
        rooms.insert(format!("model-exact-{idx}"), make_room(100, 60));
    }
    for idx in 0..=OWED_ORDERS_CAP {
        rooms.insert(format!("model-cap-{idx}"), make_room(100, 60));
    }
    let spec = MultiModelSpec { rooms };
    let (tickets, now) = (Tickets::default(), Instant::now());
    let wake_orders = tickets.orders_wake();
    let ask_for = |model: &'static str, band: i32, tokens: u32, seed: u64| Asked {
        model,
        part: Part {
            tokens,
            uncached: 0,
            output: 0,
        },
        ..asked(band, seed)
    };

    // Queue an unrelated best-fit model with room available for its follower.
    let other_room = spec.rooms.get(OTHER).unwrap();
    let _other_head = held(tickets.admit(&ask_for(OTHER, -10, 8, 1), other_room, &spec, now));
    let other_follower = held(tickets.admit(
        &ask_for(OTHER, -10, 2, 2),
        other_room,
        &spec,
        now + Duration::from_millis(10),
    ));
    other_room.0.free.set(2);
    other_room.0.largest.set(5);
    other_room.0.measures.set(0);

    // Promote a starved head on MODEL; only MODEL should be scanned on wake_deferred_orders.
    let model_room = spec.rooms.get(MODEL).unwrap();
    let head = held(tickets.admit(&ask_for(MODEL, -10, 8, 3), model_room, &spec, now));
    let follower = held(tickets.admit(
        &ask_for(MODEL, -10, 2, 4),
        model_room,
        &spec,
        now + Duration::from_millis(40),
    ));
    model_room.0.free.set(2);
    model_room.0.largest.set(5);
    model_room.0.measures.set(0);

    let _promoted_by = held(tickets.admit(
        &ask_for(MODEL, -100, 2, 5),
        model_room,
        &spec,
        now + Duration::from_millis(60),
    ));
    assert_eq!(stands(&tickets, head), Some(Wait::Now));
    assert_eq!(stands(&tickets, follower), None);
    assert!(take_wake(&wake_orders));

    tickets.wake_deferred_orders(&spec, now + Duration::from_millis(60));
    assert_eq!(
        stands(&tickets, follower),
        Some(Wait::Now),
        "owed model's follower wakes on deferred wake"
    );
    assert_eq!(
        other_room.0.measures.get(),
        0,
        "unrelated model's best-fit queue must not be measured by another model's deferred wake"
    );
    assert_eq!(
        stands(&tickets, other_follower),
        None,
        "unrelated model's queue must remain untouched by another model's deferred wake"
    );

    // A second wake_deferred_orders with nothing owed must also leave the unrelated model untouched.
    tickets.wake_deferred_orders(&spec, now + Duration::from_millis(60));
    assert_eq!(other_room.0.measures.get(), 0);
    assert_eq!(stands(&tickets, other_follower), None);

    let mut seed = 100_u64;
    let mut queue_promoted = |prefix: &str, count: usize| {
        let mut followers = Vec::with_capacity(count);
        for idx in 0..count {
            let name = format!("{prefix}-{idx}");
            let room = spec.rooms.get(&name).unwrap();
            let make_ask = |band: i32, tokens: u32, s: u64| Asked {
                model: &name,
                part: Part {
                    tokens,
                    uncached: 0,
                    output: 0,
                },
                ..asked(band, s)
            };
            let _h = held(tickets.admit(&make_ask(-10, 8, seed), room, &spec, now));
            let f = held(tickets.admit(
                &make_ask(-10, 2, seed + 1),
                room,
                &spec,
                now + Duration::from_millis(40),
            ));
            room.0.free.set(2);
            room.0.largest.set(5);
            let _p = held(tickets.admit(
                &make_ask(-100, 2, seed + 2),
                room,
                &spec,
                now + Duration::from_millis(60),
            ));
            followers.push(f);
            seed += 3;
        }
        followers
    };

    // Exactly OWED_ORDERS_CAP distinct models stays on the selective path and wakes every follower.
    let exact_followers = queue_promoted("model-exact", OWED_ORDERS_CAP);
    assert!(take_wake(&wake_orders));
    assert_eq!(other_room.0.measures.get(), 0);

    tickets.wake_deferred_orders(&spec, now + Duration::from_millis(60));
    for (idx, f) in exact_followers.into_iter().enumerate() {
        assert_eq!(
            stands(&tickets, f),
            Some(Wait::Now),
            "selective wake at exact OWED_ORDERS_CAP must grant follower {idx}"
        );
    }
    assert_eq!(
        other_room.0.measures.get(),
        0,
        "exact OWED_ORDERS_CAP batch must stay selective without measuring unrelated model"
    );
    assert_eq!(
        stands(&tickets, other_follower),
        None,
        "exact OWED_ORDERS_CAP batch must leave unrelated model untouched"
    );

    // Exceeding OWED_ORDERS_CAP distinct models falls back to scanning all held orders.
    let cap_followers = queue_promoted("model-cap", OWED_ORDERS_CAP + 1);
    assert!(take_wake(&wake_orders));
    assert_eq!(
        other_room.0.measures.get(),
        0,
        "cap overflow has not scanned unrelated model yet"
    );

    tickets.wake_deferred_orders(&spec, now + Duration::from_millis(60));
    assert!(
        other_room.0.measures.get() > 0,
        "overflowing OWED_ORDERS_CAP falls back to full scan"
    );
    assert_eq!(
        stands(&tickets, other_follower),
        Some(Wait::Now),
        "fallback full scan wakes unrelated model too"
    );
    for (idx, f) in cap_followers.into_iter().enumerate() {
        assert_eq!(
            stands(&tickets, f),
            Some(Wait::Now),
            "fallback full scan must grant follower {idx}"
        );
    }
}

#[test]
fn woken_without_refresh_preserves_deferred_orders_and_cap_overflow_for_wake_deferred_orders() {
    struct UnobsMultiModelSpec {
        rooms: HashMap<String, AgedRoom>,
        unobs: FxHashSet<u64>,
        refreshes: Cell<usize>,
    }

    impl Rooms for UnobsMultiModelSpec {
        type Room<'a>
            = &'a AgedRoom
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, _: u8) -> Option<&'a AgedRoom> {
            (admission == ADMISSION)
                .then(|| self.rooms.get(model))
                .flatten()
        }

        fn needs_unobservable_refresh(&self, room: &Self::Room<'_>) -> bool {
            self.unobs.contains(&room.number())
        }

        fn refresh_unobservable(&self, room: &Self::Room<'_>) {
            self.refreshes.set(self.refreshes.get() + 1);
            room.0.free.set(4);
            room.0.largest.set(u32::MAX);
        }

        fn number(&self) -> u64 {
            0
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    let make_room = || {
        let high = BandTerms {
            bands: (-10, -10),
            queue_timeout_ms: 100,
            starvation_threshold_ms: 60,
            queue_size: 512,
            queue_order: QueueOrder::Fifo,
            limit_percent: 50,
        };
        let low = BandTerms {
            queue_size: 512,
            limit_percent: high.limit_percent,
            ..entry((-100, -100))
        };
        AgedRoom(Pool {
            entries: BandEntries::of([high, low]),
            largest: Cell::new(0),
            terms: Terms {
                queue_size: 512,
                ..TERMS
            },
            ..Pool::with_room(0)
        })
    };

    for overflow in [false, true] {
        let count = if overflow { OWED_ORDERS_CAP + 1 } else { 1 };
        let mut rooms = HashMap::new();
        let mut unobs = FxHashSet::default();
        for idx in 0..count {
            let room = make_room();
            unobs.insert(room.number());
            rooms.insert(format!("model-unobs-{idx}"), room);
        }
        let spec = UnobsMultiModelSpec {
            rooms,
            unobs,
            refreshes: Cell::new(0),
        };
        let (tickets, now) = (Tickets::default(), Instant::now());
        let wake_orders = tickets.orders_wake();
        let mut followers = Vec::with_capacity(count);
        let mut seed = 1_u64;
        for idx in 0..count {
            let name = format!("model-unobs-{idx}");
            let room = spec.rooms.get(&name).unwrap();
            let make_ask = |band: i32, s: u64| Asked {
                model: &name,
                ..asked(band, s)
            };
            let head = held(tickets.admit(&make_ask(-10, seed), room, &spec, now));
            let follower = held(tickets.admit(
                &make_ask(-10, seed + 1),
                room,
                &spec,
                now + Duration::from_millis(40),
            ));
            room.0.free.set(1);
            let _low = held(tickets.admit(
                &make_ask(-100, seed + 2),
                room,
                &spec,
                now + Duration::from_millis(60),
            ));
            assert_eq!(stands(&tickets, head), Some(Wait::Now));
            assert_eq!(stands(&tickets, follower), None);
            followers.push(follower);
            seed += 3;
        }
        assert!(take_wake(&wake_orders));

        let at = now + Duration::from_millis(60);
        tickets.woken(&spec, at);
        assert_eq!(
            spec.refreshes.get(),
            0,
            "overflow={overflow}: woken must not refresh unobservable rooms"
        );
        for (idx, &f) in followers.iter().enumerate() {
            assert_eq!(
                stands(&tickets, f),
                None,
                "overflow={overflow}: follower {idx} waits until unobservable refresh runs"
            );
        }

        tickets.wake_deferred_orders(&spec, at);
        assert_eq!(
            spec.refreshes.get(),
            count,
            "overflow={overflow}: wake_deferred_orders must still refresh every deferred room after woken"
        );
        for (idx, f) in followers.into_iter().enumerate() {
            assert_eq!(
                stands(&tickets, f),
                Some(Wait::Now),
                "overflow={overflow}: follower {idx} must wake after woken preserved deferred keys"
            );
        }
    }
}

/// A sizing restate finishing mid-scan must not let an equally sized FirstFit follower steal head's turn.
#[test]
fn first_fit_deferred_sizing_restate_preserves_head_over_equally_sized_follower() {
    use std::{
        cell::Cell,
        sync::{mpsc, Arc},
        thread,
    };

    use smg_worker::{
        identity::basic::Worker,
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        test_support::ready_worker,
    };

    use crate::{
        document::spec::QueueOrder,
        engine::{
            decision::{Pair, Target},
            framework::admission::{
                booked::{DECODES, FIRST},
                on_restate_worker, Admitted as AdmissionRoom, BandEntries, BandTerms,
                DeferredDrops, Hold, LoadLimitRule, LoadLimits,
            },
            records::{worker_id, DecisionClock},
            view::WorkerId,
        },
        stages::cost_terms::{Coefficients, CostTerm, LoadField},
        tracking::dispatch_credit::{DispatchCredit, SentSettings},
    };

    struct RestateSpec {
        room: Arc<LoadLimits>,
    }

    impl Rooms for RestateSpec {
        type Room<'a> = &'a LoadLimits;

        fn room<'a>(&'a self, _: &str, _: &str, _: u8) -> Option<Self::Room<'a>> {
            Some(&*self.room)
        }

        fn number(&self) -> u64 {
            1
        }

        fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
    }

    struct MidScanReleaseRoom<'a> {
        inner: &'a LoadLimits,
        admitted: Arc<AdmissionRoom>,
        target: Target,
        now: Instant,
        p0_id: WorkerId,
        defer_on_call: usize,
        calls: Cell<usize>,
        woke: Cell<bool>,
    }

    impl MidScanReleaseRoom<'_> {
        fn check_with<T>(&self, run: impl FnOnce(&LoadLimits) -> T) -> T {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if n != self.defer_on_call {
                return run(self.inner);
            }
            let (enter_tx, enter_rx) = mpsc::sync_channel(0);
            let (exit_tx, exit_rx) = mpsc::sync_channel(0);
            let adm = Arc::clone(&self.admitted);
            let target = self.target;
            let p0_id = self.p0_id;
            let now = self.now;
            let restater = thread::spawn(move || {
                let clock = DecisionClock::new();
                let mut fired = false;
                let _hook = on_restate_worker(move |(id, _)| {
                    if id == p0_id && !fired {
                        fired = true;
                        let _ = enter_tx.send(());
                        let _ = exit_rx.recv_timeout(Duration::from_secs(5));
                    }
                });
                adm.restated_of_added(&target, &clock, now)
            });
            enter_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("restate entered sizing hold");
            let out = run(self.inner);
            let _ = exit_tx.send(());
            let (woke, faults) = restater.join().expect("restater joins");
            assert_eq!(faults, 0);
            self.woke.set(woke);
            out
        }
    }

    impl Room for MidScanReleaseRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.inner.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            Room::book(self.inner, part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.check_with(|inner| Room::candidate(inner, part, pools, band))
        }
        fn try_band(&self, part: Part, pools: u8, band: i32, book: bool) -> Option<bool> {
            if book {
                Room::try_band(self.inner, part, pools, band, true)
            } else {
                self.check_with(|inner| Room::try_band(inner, part, pools, band, false))
            }
        }
        fn measure(&self, band: i32) -> Measure {
            Room::measure(self.inner, band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            Room::arrives(self.inner, part, pools, band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            Room::unbook(self.inner, part, pools);
        }
        fn unstaffed(&self) -> bool {
            self.inner.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.inner.unlisted()
        }
        fn number(&self) -> u64 {
            self.inner.number()
        }
        fn waits(&self, any: bool) {
            self.inner.waits(any);
        }
        fn terms(&self) -> Terms {
            Room::terms(self.inner)
        }
        fn entries(&self) -> &BandEntries {
            Room::entries(self.inner)
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.inner.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            Room::put_out(self.inner, part, pools, band)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.inner.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            Room::took_turn(self.inner, part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            Room::owing(self.inner)
        }
    }

    let entries = BandEntries::of([BandTerms {
        bands: (-100, -1),
        queue_timeout_ms: 5_000,
        queue_size: 16,
        queue_order: QueueOrder::FirstFit,
        ..BandTerms::default()
    }]);
    let hold = Hold {
        enforce: true,
        share: 1.0,
        queue_timeout_ms: 5_000,
        queue_size: 16,
        retry_after_s: (1, 2),
        entries,
    };
    let p_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let d_tally = Arc::new(DispatchCredit::new(SentSettings::default()));
    let rule = |role, index, pool, sent: &Arc<DispatchCredit>| LoadLimitRule {
        role,
        index,
        pool,
        terms: Coefficients::of(&[
            (CostTerm::Load(LoadField::Queued), 1.0),
            (CostTerm::SentTokens, 1.0),
        ]),
        request_terms: Default::default(),
        loads: true,
        bound: 100.0,
        rest: 100,
        reopen: 100,
        sent: Some(Arc::clone(sent)),
        untold: None,
        uncached: 0.0,
        left: None,
        signals: Box::default(),
        capacity: None,
    };
    let mut admitted = AdmissionRoom::new(1);
    admitted.admit(
        ADMISSION,
        (i32::MIN, -1),
        vec![
            rule("prefill", 0, 0, &p_tally),
            rule("decode", 1, 1, &d_tally),
        ],
        hold,
        [0],
    );
    let admitted = Arc::new(admitted);
    let limits = admitted.load_limits(0, MODEL).expect("pd room");
    let clock = DecisionClock::new();
    let t0 = Instant::now();

    let p0 = ready_worker("http://ff-prefill:8000", MODEL);
    let d0 = ready_worker("http://ff-decode:8000", MODEL);
    let (p0_id, d0_id) = (worker_id(&*p0), worker_id(&*d0));
    let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&p0)]);
    let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&d0)]);
    let snap = |q, at| {
        let mut r = one_rank_load_reqs_only(q, 0.0, 0.0);
        r.sampled_at = Some(at);
        LoadSnapshot::from_loads_for_test(
            [
                ("http://ff-prefill:8000".to_owned(), r.clone()),
                ("http://ff-decode:8000".to_owned(), r),
            ]
            .into_iter()
            .collect(),
        )
    };
    let mut drops = DeferredDrops::default();
    admitted.staffed_into_pools(
        &limits,
        &[
            Some((0, (&prefill_list, None, &[p0_id], None, 0))),
            Some((1, (&decode_list, None, &[d0_id], None, 0))),
        ],
        Some(&snap(100, t0)),
        (&clock, t0),
        &mut drops,
        (|_| true, |_| {}),
    );

    let spec = RestateSpec {
        room: Arc::clone(&limits),
    };
    let tickets = Tickets::default();
    let ask = |tokens, seed| Asked {
        part: Part {
            tokens,
            uncached: 0,
            output: 0,
        },
        pools: FIRST | DECODES,
        ..asked(-50, seed)
    };
    // Head t_big (80) cannot fit 50 remaining room (80 <= cap 100); t1 (40) and t2 (40) both fit.
    let t_big = held(tickets.admit(&ask(80, 1), &*limits, &spec, t0));
    let t1 = held(tickets.admit(&ask(40, 2), &*limits, &spec, t0));
    let t2 = held(tickets.admit(&ask(40, 3), &*limits, &spec, t0));

    let t1_at = t0 + Duration::from_secs(1);
    assert_eq!(admitted.reported(&snap(50, t1_at), &clock, t1_at), 0);

    let target = Target {
        id: p0_id,
        pair: Some(Pair {
            decode_id: d0_id,
            ..Pair::default()
        }),
        ..Target::default()
    };
    // Call 1 is t_big (non-fit); call 2 is t1 (defers during sizing restate, which ends before t2).
    let wrapper = MidScanReleaseRoom {
        inner: &limits,
        admitted: Arc::clone(&admitted),
        target,
        now: t1_at,
        p0_id,
        defer_on_call: 2,
        calls: Cell::new(0),
        woke: Cell::new(false),
    };
    wake(&tickets, ADMISSION, MODEL, &wrapper, t1_at);
    assert!(
        wrapper.woke.get(),
        "restate must owe wake for deferred FirstFit scan"
    );
    assert_eq!(
        stands(&tickets, t2),
        None,
        "equally sized follower t2 must not steal t1's turn after mid-scan sizing restate"
    );
    assert_eq!(stands(&tickets, t1), None);
    assert_eq!(stands(&tickets, t_big), None);

    // Post-restate wake restarts selection from the head: t1 (older) takes the only turn.
    wake(&tickets, ADMISSION, MODEL, &*limits, t1_at);
    assert_eq!(stands(&tickets, t1), Some(Wait::Now));
    assert_eq!(stands(&tickets, t2), None);
    assert_eq!(stands(&tickets, t_big), None);
}

/// A sized prefill/decode room under one `best-fit` band: one worker in each pool, each with
/// room for 100 tokens less what it reports queued.
struct BestFitPair {
    admitted: Arc<AdmissionRoom>,
    limits: Arc<LoadLimits>,
    ids: (WorkerId, WorkerId),
    clock: DecisionClock,
}

impl Rooms for BestFitPair {
    type Room<'a> = &'a LoadLimits;

    fn room<'a>(&'a self, _: &str, _: &str, _: u8) -> Option<Self::Room<'a>> {
        Some(&*self.limits)
    }

    fn number(&self) -> u64 {
        1
    }

    fn unheld(&self, _: &str, _: i32, _: TicketEnd, _: Duration) {}
}

impl BestFitPair {
    const POOLS: u8 = FIRST | DECODES;

    fn snapshot(queued: i32, at: Instant) -> Arc<LoadSnapshot> {
        use smg_worker::load::state::one_rank_load_reqs_only;

        let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
        report.sampled_at = Some(at);
        let urls = ["http://bf-prefill:8000", "http://bf-decode:8000"];
        LoadSnapshot::from_loads_for_test(urls.map(|url| (url.to_owned(), report.clone())).into())
    }

    fn staffed(queued: i32, at: Instant) -> Self {
        use smg_worker::{identity::basic::Worker, test_support::ready_worker};

        use crate::{
            engine::{
                framework::admission::{DeferredDrops, Hold, LoadLimitRule},
                records::worker_id,
            },
            stages::cost_terms::{Coefficients, CostTerm, LoadField},
            tracking::dispatch_credit::{DispatchCredit, SentSettings},
        };

        let entries = BandEntries::of([BandTerms {
            bands: (-100, -1),
            queue_timeout_ms: 5_000,
            queue_size: 16,
            queue_order: QueueOrder::BestFit,
            ..BandTerms::default()
        }]);
        let hold = Hold {
            enforce: true,
            share: 1.0,
            queue_timeout_ms: 5_000,
            queue_size: 16,
            retry_after_s: (1, 2),
            entries,
        };
        let rule = |role, index, pool| LoadLimitRule {
            role,
            index,
            pool,
            terms: Coefficients::of(&[
                (CostTerm::Load(LoadField::Queued), 1.0),
                (CostTerm::SentTokens, 1.0),
            ]),
            request_terms: Default::default(),
            loads: true,
            bound: 100.0,
            rest: 100,
            reopen: 100,
            sent: Some(Arc::new(DispatchCredit::new(SentSettings::default()))),
            untold: None,
            uncached: 0.0,
            left: None,
            signals: Box::default(),
            capacity: None,
        };
        let mut admitted = AdmissionRoom::new(1);
        admitted.admit(
            ADMISSION,
            (i32::MIN, -1),
            vec![rule("prefill", 0, 0), rule("decode", 1, 1)],
            hold,
            [0],
        );
        let limits = admitted.load_limits(0, MODEL).expect("pd room");
        let clock = DecisionClock::new();
        let prefiller = ready_worker("http://bf-prefill:8000", MODEL);
        let decoder = ready_worker("http://bf-decode:8000", MODEL);
        let ids = (worker_id(&*prefiller), worker_id(&*decoder));
        let prefill_list: Arc<[Arc<dyn Worker>]> = Arc::from([prefiller]);
        let decode_list: Arc<[Arc<dyn Worker>]> = Arc::from([decoder]);
        admitted.staffed_into_pools(
            &limits,
            &[
                Some((0, (&prefill_list, None, &[ids.0], None, 0))),
                Some((1, (&decode_list, None, &[ids.1], None, 0))),
            ],
            Some(&Self::snapshot(queued, at)),
            (&clock, at),
            &mut DeferredDrops::default(),
            (|_| true, |_| {}),
        );
        Self {
            admitted: Arc::new(admitted),
            limits,
            ids,
            clock,
        }
    }

    fn reports(&self, queued: i32, at: Instant) {
        let faults = self
            .admitted
            .reported(&Self::snapshot(queued, at), &self.clock, at);
        assert_eq!(faults, 0);
    }

    /// A ticket of `tokens` under the band, taken while the room has none to give.
    fn waits(&self, tickets: &Tickets, tokens: u32, seed: u64, now: Instant) -> u64 {
        let part = Part {
            tokens,
            uncached: 0,
            output: 0,
        };
        let asked = Asked {
            part,
            pools: Self::POOLS,
            ..asked(-50, seed)
        };
        held(tickets.admit(&asked, &*self.limits, self, now))
    }
}

/// A sizing restate under way mid-scan must end the `best-fit` pass with no turn given: the
/// first ticket must not go by arrival in place of the best fit.
#[test]
fn best_fit_deferred_sizing_restate_does_not_fall_back_to_fifo_head() {
    use std::{
        cell::Cell,
        sync::{atomic::AtomicBool, mpsc::sync_channel, Arc},
        thread,
    };

    use crate::engine::{decision::Pair, framework::admission::on_restate_worker, Target};

    struct MidBestFitRoom<'a> {
        inner: &'a LoadLimits,
        admitted: Arc<AdmissionRoom>,
        target: Target,
        now: Instant,
        p0_id: WorkerId,
        defer_on_call: usize,
        calls: Cell<usize>,
        woke: Cell<bool>,
    }

    impl MidBestFitRoom<'_> {
        fn check_with<T>(&self, run: impl FnOnce(&LoadLimits) -> T) -> T {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if n != self.defer_on_call {
                return run(self.inner);
            }
            let (enter_tx, enter_rx) = sync_channel(0);
            let (exit_tx, exit_rx) = sync_channel(0);
            let saw = Arc::new(AtomicBool::new(false));
            let h_saw = Arc::clone(&saw);
            let adm = Arc::clone(&self.admitted);
            let target = self.target;
            let now = self.now;
            let p0_id = self.p0_id;
            let restater = thread::spawn(move || {
                let clock = DecisionClock::new();
                let _hook = on_restate_worker(move |(id, _)| {
                    if id == p0_id && !h_saw.swap(true, Ordering::SeqCst) {
                        enter_tx.send(()).expect("signal mid-restate");
                        exit_rx
                            .recv_timeout(Duration::from_secs(5))
                            .expect("resume restate");
                    }
                });
                adm.restated_of_added(&target, &clock, now)
            });
            enter_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("restate reached midpoint");
            let out = run(self.inner);
            exit_tx.send(()).expect("release restate");
            let (woke, faults) = restater.join().expect("restater joins");
            assert_eq!(faults, 0);
            self.woke.set(woke);
            assert!(saw.load(Ordering::SeqCst));
            out
        }
    }

    impl Room for MidBestFitRoom<'_> {
        fn holds(&self, band: i32) -> bool {
            self.inner.holds(band)
        }
        fn book(&self, part: Part, pools: u8, band: Option<i32>) -> bool {
            Room::book(self.inner, part, pools, band)
        }
        fn candidate(&self, part: Part, pools: u8, band: i32) -> bool {
            self.check_with(|inner| Room::candidate(inner, part, pools, band))
        }
        fn try_band(&self, part: Part, pools: u8, band: i32, book: bool) -> Option<bool> {
            if book {
                Room::try_band(self.inner, part, pools, band, true)
            } else {
                self.check_with(|inner| Room::try_band(inner, part, pools, band, false))
            }
        }
        fn measure(&self, band: i32) -> Measure {
            Room::measure(self.inner, band)
        }
        fn arrives(&self, part: Part, pools: u8, band: i32) -> bool {
            Room::arrives(self.inner, part, pools, band)
        }
        fn unbook(&self, part: Part, pools: u8) {
            Room::unbook(self.inner, part, pools);
        }
        fn unstaffed(&self) -> bool {
            self.inner.unstaffed()
        }
        fn unlisted(&self) -> bool {
            self.inner.unlisted()
        }
        fn number(&self) -> u64 {
            self.inner.number()
        }
        fn waits(&self, any: bool) {
            self.inner.waits(any);
        }
        fn terms(&self) -> Terms {
            Room::terms(self.inner)
        }
        fn entries(&self) -> &BandEntries {
            Room::entries(self.inner)
        }
        fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
            self.inner.ended(band, end, waited);
        }
        fn put_out(&self, part: Part, pools: u8, band: i32) -> bool {
            Room::put_out(self.inner, part, pools, band)
        }
        fn sought(&self, band: i32) -> (bool, bool) {
            self.inner.sought(band)
        }
        fn took_turn(&self, part: Part, pools: u8, band: i32, carried: Carried) {
            Room::took_turn(self.inner, part, pools, band, carried);
        }
        fn owing(&self) -> Option<&LoadLimits> {
            Room::owing(self.inner)
        }
    }

    let t0 = Instant::now();
    let pair = BestFitPair::staffed(100, t0);
    let tickets = Tickets::default();
    // The report leaves 50 tokens; of the tickets [10, 30, 50], the last is the exact fit.
    let t10 = pair.waits(&tickets, 10, 1, t0);
    let t30 = pair.waits(&tickets, 30, 2, t0);
    let t50 = pair.waits(&tickets, 50, 3, t0);
    let t1_at = t0 + Duration::from_secs(1);
    pair.reports(50, t1_at);

    let target = Target {
        id: pair.ids.0,
        pair: Some(Pair {
            decode_id: pair.ids.1,
            ..Pair::default()
        }),
        ..Target::default()
    };
    // Call 1 checks t10 (fits); call 2 checks t30 (defers during sizing restate, which ends
    // immediately so a FIFO fallback in turns_ahead would book t10 instead of retrying for t50).
    let wrapper = MidBestFitRoom {
        inner: &pair.limits,
        admitted: Arc::clone(&pair.admitted),
        target,
        now: t1_at,
        p0_id: pair.ids.0,
        defer_on_call: 2,
        calls: Cell::new(0),
        woke: Cell::new(false),
    };
    wake(&tickets, ADMISSION, MODEL, &wrapper, t1_at);
    assert!(
        wrapper.woke.get(),
        "restate must owe wake for deferred BestFit scan"
    );
    assert_eq!(
        stands(&tickets, t10),
        None,
        "deferred BestFit must not fall back to FIFO head t10"
    );
    assert_eq!(stands(&tickets, t30), None);
    assert_eq!(stands(&tickets, t50), None);

    // Post-restate wake restarts BestFit from scratch: t50 (exact fit) takes the only turn.
    wake(&tickets, ADMISSION, MODEL, &*pair.limits, t1_at);
    assert_eq!(stands(&tickets, t50), Some(Wait::Now));
    assert_eq!(stands(&tickets, t10), None);
    assert_eq!(stands(&tickets, t30), None);
}

/// A pass that books through a handed room takes it: the hand-off must report the room gone.
#[test]
fn a_pass_that_books_a_handed_room_takes_it() {
    let t0 = Instant::now();
    let pair = BestFitPair::staffed(100, t0);
    let tickets = Tickets::under(&pair);
    let t10 = pair.waits(&tickets, 10, 1, t0);
    let t50 = pair.waits(&tickets, 50, 2, t0);
    let t1_at = t0 + Duration::from_secs(1);
    pair.reports(50, t1_at);

    let order = (MODEL, BestFitPair::POOLS);
    let (taken, _, _wakes) = tickets.handed(&pair.limits, order, &pair, t1_at);
    assert_eq!(stands(&tickets, t50), Some(Wait::Now), "the best fit");
    assert_eq!(stands(&tickets, t10), None);
    assert!(taken, "the pass booked the handed room for the best fit");
}

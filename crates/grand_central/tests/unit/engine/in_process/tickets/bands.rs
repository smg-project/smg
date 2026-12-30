use super::*;
use crate::engine::framework::admission::BandTerms;

fn entry(bands: (i32, i32), cap: u16, wait_ms: u32) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: wait_ms,
        starvation_threshold_ms: 0,
        queue_size: cap,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    }
}

fn banded(entries: &[BandTerms]) -> Spec {
    let pool = Pool {
        entries: BandEntries::of(entries.iter().copied()),
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn told(admitted: Admitted) -> u32 {
    match admitted {
        Admitted::Held {
            max_wait_micros, ..
        } => max_wait_micros,
        other => panic!("no ticket: {other:?}"),
    }
}

#[test]
fn a_ticket_waits_its_bands_own_longest_wait() {
    let spec = banded(&[entry((-100, -100), 3, 250), entry((-50, -40), 3, 60_000)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let short = tickets.admit(&asked(-100, 1), spec.pool(), &spec, now);
    let Admitted::Held {
        id,
        max_wait_micros,
        filed: true,
    } = short
    else {
        panic!("{short:?}");
    };
    assert_eq!(max_wait_micros, 250_000);
    let waiter = tickets.waiter(id).expect("the ticket is on file");
    assert_eq!(waiter.deadline, now + Duration::from_millis(250));

    let long = tickets.admit(&asked(-45, 2), spec.pool(), &spec, now);
    assert_eq!(told(long), 60_000_000, "an entry may wait longer");
    let unnamed = tickets.admit(&asked(-10, 3), spec.pool(), &spec, now);
    assert_eq!(told(unnamed), 10_000_000, "the admission's own wait");
}

#[test]
fn a_bands_own_wait_stands_beside_the_wait_a_request_has_left() {
    let spec = banded(&[entry((-100, -100), 3, 250)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let less = Asked {
        wait_left: Some(Duration::from_millis(100)),
        ..asked(-100, 1)
    };
    assert_eq!(told(tickets.admit(&less, spec.pool(), &spec, now)), 100_000);
    let more = Asked {
        wait_left: Some(Duration::from_secs(5)),
        ..asked(-100, 2)
    };
    assert_eq!(told(tickets.admit(&more, spec.pool(), &spec, now)), 250_000);
}

#[test]
fn a_band_at_its_own_cap_is_refused_while_another_band_takes_a_ticket() {
    let spec = banded(&[entry((-100, -100), 1, 10_000)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let full = tickets.admit(&asked(-100, 6), spec.pool(), &spec, now);
    assert_eq!(
        full,
        Admitted::Full {
            retry_after_secs: 4,
            band_alone: true,
            returned: false,
        }
    );

    held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));
    let over = tickets.admit(&asked(-10, 4), spec.pool(), &spec, now);
    let admissions = Admitted::Full {
        retry_after_secs: 2,
        band_alone: false,
        returned: false,
    };
    assert_eq!(over, admissions, "the admission's three");
    assert_eq!(stands(&tickets, first), None, "no ticket was put out");
    assert_eq!(tickets.waiting(), [(Arc::from(ADMISSION), 3)]);
}

#[test]
fn the_admissions_cap_bounds_the_bands_of_every_entry_together() {
    let spec = banded(&[entry((-100, -51), 3, 10_000), entry((-50, -1), 3, 10_000)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));
    for band in [-100, -10] {
        let over = tickets.admit(&asked(band, 4), spec.pool(), &spec, now);
        let admissions = matches!(
            over,
            Admitted::Full {
                band_alone: false,
                ..
            }
        );
        assert!(admissions, "{band}: {over:?}");
    }
}

#[test]
fn an_entrys_cap_refuses_alone_while_the_admissions_hold_has_room() {
    let spec = banded(&[entry((-100, -100), 2, 10_000)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let alone = |admitted: Admitted| match admitted {
        Admitted::Full { band_alone, .. } => band_alone,
        other => panic!("no refusal: {other:?}"),
    };
    held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let over = tickets.admit(&asked(-100, 3), spec.pool(), &spec, now);
    assert!(alone(over), "the entry's cap, with room in the admission's");
    let unheld = Asked {
        holds: false,
        ..asked(-100, 4)
    };
    let refused = tickets.admit(&unheld, spec.pool(), &spec, now);
    assert!(!alone(refused), "its host holds no request");

    held(tickets.admit(&asked(-10, 5), spec.pool(), &spec, now));
    let both = tickets.admit(&asked(-100, 6), spec.pool(), &spec, now);
    assert!(!alone(both), "both caps stand reached");
    let other = tickets.admit(&asked(-10, 7), spec.pool(), &spec, now);
    assert!(!alone(other), "the admission's cap");
}

#[test]
fn a_ticket_that_waits_no_more_gives_its_bands_place_back() {
    let spec = banded(&[entry((-100, -100), 1, 250)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let full = |tickets: &Tickets, seed: u64| {
        let over = tickets.admit(&asked(-100, seed), spec.pool(), &spec, now);
        assert!(matches!(over, Admitted::Full { .. }), "{seed}: {over:?}");
    };
    let given = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    full(&tickets, 2);
    tickets.give_up(given, &spec, now);

    let late = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    full(&tickets, 4);
    let past = now + Duration::from_millis(251);
    assert!(matches!(tickets.waited(late, &spec, past), Waited::Hint(_)));

    let turned = held(tickets.admit(&asked(-100, 5), spec.pool(), &spec, now));
    full(&tickets, 6);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, turned), Some(Wait::Now));

    held(tickets.admit(&asked(-100, 7), spec.pool(), &spec, now));
    full(&tickets, 8);
}

#[test]
fn a_later_documents_entries_count_the_tickets_on_file_and_put_none_out() {
    let before = banded(&[entry((-100, -1), 3, 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = tickets.admit(&asked(-60, 1), before.pool(), &before, now);
    let second = tickets.admit(&asked(-60, 2), before.pool(), &before, now);
    let waits = [held(first), held(second)];

    let after = banded(&[entry((-100, -76), 3, 10_000), entry((-75, -1), 1, 10_000)]).later();
    tickets.pushing().applied(&after, now);
    let full = tickets.admit(&asked(-60, 3), after.pool(), &after, now);
    assert!(matches!(full, Admitted::Full { .. }), "{full:?}");
    for id in waits {
        assert_eq!(stands(&tickets, id), None, "no ticket was put out");
        let waiter = tickets.waiter(id).expect("the ticket is on file");
        let told = now + Duration::from_millis(500);
        assert_eq!(waiter.deadline, told, "it keeps the wait it was told");
    }
    held(tickets.admit(&asked(-90, 4), after.pool(), &after, now));

    let last = Spec::of(0).later().later();
    tickets.pushing().applied(&last, now);
    let over = tickets.admit(&asked(-60, 5), last.pool(), &last, now);
    assert!(
        matches!(over, Admitted::Full { .. }),
        "three tickets wait: {over:?}"
    );
    tickets.give_up(waits[0], &last, now);
    held(tickets.admit(&asked(-60, 6), last.pool(), &last, now));
}

#[test]
fn an_entry_counts_the_tickets_of_its_own_bands_alone() {
    let spec = banded(&[entry((-60, -40), 2, 10_000)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    held(tickets.admit(&asked(-39, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-61, 2), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-40, 3), spec.pool(), &spec, now));
    assert_eq!(tickets.waiting(), [(Arc::from(ADMISSION), 3)]);

    let spec = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            entries: BandEntries::of([entry((-60, -40), 2, 10_000)]),
            terms: Terms {
                queue_size: 8,
                ..TERMS
            },
            ..Pool::with_room(0)
        },
    );
    held(tickets.admit(&asked(-60, 4), spec.pool(), &spec, now));
    for band in [-60, -50, -40] {
        let full = tickets.admit(&asked(band, 5), spec.pool(), &spec, now);
        assert!(matches!(full, Admitted::Full { .. }), "{band}: {full:?}");
    }
    held(tickets.admit(&asked(-39, 6), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-61, 7), spec.pool(), &spec, now));
    assert_eq!(tickets.waiting(), [(Arc::from(ADMISSION), 6)]);
}

#[test]
fn an_entrys_cap_counts_its_bands_over_every_model() {
    let other = "model-b";
    let entries = [entry((-100, -100), 1, 10_000)];
    let pool = Pool {
        entries: BandEntries::of(entries),
        ..Pool::with_room(0)
    };
    let spec = banded(&entries).with(ADMISSION, other, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let room = spec
        .room(ADMISSION, other, 1)
        .expect("the other model's room");
    let elsewhere = |band: i32, seed: u64| Asked {
        model: other,
        ..asked(band, seed)
    };
    let full = tickets.admit(&elsewhere(-100, 2), room, &spec, now);
    assert!(matches!(full, Admitted::Full { .. }), "{full:?}");
    held(tickets.admit(&elsewhere(-10, 3), room, &spec, now));

    tickets.give_up(first, &spec, now);
    held(tickets.admit(&elsewhere(-100, 4), room, &spec, now));
}

#[test]
fn a_bands_level_counts_the_lower_ceilings_at_or_over_it() {
    let stating = |bands: (i32, i32), percent: u8| BandTerms {
        limit_percent: percent,
        ..entry(bands, 3, 10_000)
    };
    let entries = BandEntries::of([
        stating((0, 0), 50),
        stating((100, 100), 100),
        stating((10, 20), 75),
        stating((1, 9), 75),
    ]);
    assert!(entries.lowers());
    for band in [200, 100, 50, 21] {
        assert_eq!(entries.level_of(band), 0, "band {band}");
    }
    for band in [20, 15, 10, 9, 5, 1] {
        assert_eq!(entries.level_of(band), 1, "band {band}");
    }
    assert_eq!(entries.level_of(0), 2);
    assert_eq!(entries.level_of(-1), 2);
    assert_eq!(entries.level_of(i32::MIN), 2);
    assert_eq!(entries.ceiling_of(0, 80.0).to_bits(), 80.0_f64.to_bits());
    assert_eq!(entries.ceiling_of(1, 80.0).to_bits(), 60.0_f64.to_bits());
    assert_eq!(entries.ceiling_of(2, 80.0).to_bits(), 40.0_f64.to_bits());

    let plain = BandEntries::of([entry((0, 0), 3, 10_000)]);
    assert!(!plain.lowers());
    assert_eq!(plain.level_of(-5), 0);
    assert_eq!(plain.ceiling_of(0, 80.0).to_bits(), 80.0_f64.to_bits());
    assert!(!BandEntries::NONE.lowers());
    assert_eq!(BandEntries::NONE.level_of(0), 0);
}

#[test]
fn a_lower_band_waits_at_its_own_ceiling_while_a_higher_band_takes_the_room_over_it() {
    let half = BandTerms {
        limit_percent: 50,
        ..entry((-100, -11), 3, 10_000)
    };
    let pool = Pool {
        entries: BandEntries::of([half]),
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let books = |admitted: Admitted| {
        matches!(
            admitted,
            Admitted::Arrived {
                booked: Some(_),
                ..
            }
        )
    };
    assert!(books(tickets.admit(
        &asked(-100, 1),
        spec.pool(),
        &spec,
        now
    )));
    assert!(books(tickets.admit(
        &asked(-100, 2),
        spec.pool(),
        &spec,
        now
    )));
    let waiting = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    assert!(books(tickets.admit(&asked(-5, 4), spec.pool(), &spec, now)));
    assert!(books(tickets.admit(&asked(-5, 5), spec.pool(), &spec, now)));
    assert_eq!(spec.pool().booked.get(), 4);

    spec.pool().booked.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let still = stands(&tickets, waiting);
    assert_eq!(still, None, "no place under its band's ceiling");
    spec.pool().booked.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, waiting), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 2);
}

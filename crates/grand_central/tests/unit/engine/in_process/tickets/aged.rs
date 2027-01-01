use super::*;
use crate::engine::framework::admission::BandTerms;

const AGE: Duration = Duration::from_millis(500);

fn entry(bands: (i32, i32), starves_ms: u32) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: starves_ms,
        queue_size: 3,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    }
}

fn ageing(entries: &[BandTerms]) -> Spec {
    let pool = Pool {
        entries: BandEntries::of(entries.iter().copied()),
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn again(band: i32, id: u64) -> Asked<'static> {
    Asked {
        ticket: Some(id),
        ..asked(band, id)
    }
}

#[test]
fn a_starved_ticket_takes_the_next_room_ahead_of_a_higher_band() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    let under = now + AGE - Duration::from_millis(1);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, high), Some(Wait::Now));
    assert_eq!(stands(&tickets, low), None, "not starved yet");

    let next = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, under));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    assert_eq!(stands(&tickets, next), None, "the higher band waits");
    assert_eq!(spec.pool().booked.get(), 2, "a starved turn books at once");

    let passed = tickets.admit(&again(-100, low), spec.pool(), &spec, now + AGE);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Aged, AGE)]);
}

#[test]
fn a_starved_ticket_reads_the_whole_room_over_every_entrys_own_ceiling() {
    let stating = |bands: (i32, i32), starves_ms: u32, percent: u8| BandTerms {
        limit_percent: percent,
        ..entry(bands, starves_ms)
    };
    let entries = [
        stating((-100, -11), 500, 50),
        stating((-10, i32::MAX), 0, 75),
    ];
    let pool = Pool {
        entries: BandEntries::of(entries),
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().booked.set(3);
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, low), None, "not starved yet");
    assert_eq!(stands(&tickets, high), None, "at its entry's ceiling");

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the whole room");
    assert_eq!(stands(&tickets, high), None, "still at its ceiling");
    assert_eq!(spec.pool().booked.get(), 4);
}

#[test]
fn a_band_that_states_no_threshold_does_not_age() {
    let spec = ageing(&[entry((-100, -100), 0), entry((-50, -50), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let unaged = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let unnamed = held(tickets.admit(&asked(-70, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    let late = now + Duration::from_secs(9);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), late);
    assert_eq!(stands(&tickets, high), Some(Wait::Now));
    assert_eq!(stands(&tickets, unaged), None, "its entry states no age");
    assert_eq!(stands(&tickets, unnamed), None, "no entry names its band");
}

#[test]
fn the_lowest_band_is_tried_first_among_the_starved() {
    let spec = ageing(&[entry((-50, -50), 500), entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let mid = held(tickets.admit(&asked(-50, 1), spec.pool(), &spec, now));
    let low = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the lowest band");
    assert_eq!(stands(&tickets, mid), None);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, mid), Some(Wait::Now), "the next entry");
    assert_eq!(stands(&tickets, high), None, "both went ahead of it");

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, high), Some(Wait::Now));
}

#[test]
fn the_order_goes_on_past_a_starved_ticket_that_does_not_fit() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let large = Asked {
        part: Part {
            tokens: 64,
            uncached: 0,
            output: 0,
        },
        ..asked(-100, 1)
    };
    let low = held(tickets.admit(&large, spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    spec.pool().largest.set(PART.tokens);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), None, "starved, and it does not fit");
    assert_eq!(stands(&tickets, high), Some(Wait::Now), "the order went on");
}

#[test]
fn a_starved_ticket_goes_ahead_of_an_arrival_of_a_higher_band() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    let under = now + AGE - Duration::from_millis(1);
    let passed = tickets.admit(&asked(-10, 2), spec.pool(), &spec, under);
    assert_eq!(
        passed,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    assert_eq!(stands(&tickets, low), None, "not starved yet");

    spec.pool().free.set(2);
    let arrived = tickets.admit(&asked(-10, 3), spec.pool(), &spec, now + AGE);
    assert!(matches!(arrived, Admitted::Held { .. }), "{arrived:?}");
    assert_eq!(
        stands(&tickets, low),
        Some(Wait::Now),
        "the starved one went"
    );
    assert_eq!(spec.pool().booked.get(), 2);
}

#[test]
fn an_arrival_passes_with_the_room_a_starved_turn_left() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    let arrived = tickets.admit(&asked(-100, 2), spec.pool(), &spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "it went first");
    assert_eq!(
        arrived,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        },
        "room is left, and nobody waits"
    );
    assert_eq!(spec.pool().booked.get(), 2);
}

#[test]
fn an_arrival_takes_the_place_a_starved_turn_freed_in_a_full_queue() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    let next = tickets.admit(&asked(-10, 4), spec.pool(), &spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    assert!(matches!(next, Admitted::Held { .. }), "{next:?}");
    assert_eq!(spec.pool().booked.get(), 1, "the starved turn's alone");
}

#[test]
fn an_arrival_of_a_full_entry_is_refused_behind_the_pass() {
    let capped = BandTerms {
        queue_size: 2,
        ..entry((-100, -100), 500)
    };
    let spec = ageing(&[capped]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    let refused = tickets.admit(&asked(-100, 3), spec.pool(), &spec, now + AGE);
    assert!(matches!(refused, Admitted::Full { .. }), "{refused:?}");
}

#[test]
fn a_starved_turn_that_nobody_takes_up_ends_as_abandoned() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    tickets.sweep(&spec, now + AGE + DISPATCH_TTL);
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Abandoned, AGE)]);
    assert_eq!(spec.pool().booked.get(), 0, "its booking ended");
}

#[test]
fn the_upkeeps_pass_tries_a_ticket_that_turned_starved() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    tickets.sweep(&spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(stands(&tickets, high), None);
}

#[test]
fn the_room_a_ticket_leaves_goes_to_a_starved_ticket_first() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let leaves = held(tickets.admit(&asked(-10, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, leaves), Some(Wait::Now), "it has the room");
    let low = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    tickets.give_up(leaves, &spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved, it went");
    assert_eq!(stands(&tickets, high), None, "the higher band waits");
    assert_eq!(spec.pool().booked.get(), 1);
}

#[test]
fn an_entrys_first_ticket_is_its_earliest_whatever_band_its_request_states() {
    let spec = ageing(&[entry((-100, -90), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let older = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let young = now + Duration::from_millis(400);
    let later = held(tickets.admit(&asked(-90, 2), spec.pool(), &spec, young));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, young));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(
        stands(&tickets, older),
        Some(Wait::Now),
        "the entry's first, starved"
    );
    assert_eq!(stands(&tickets, later), None, "behind it in its queue");
    assert_eq!(stands(&tickets, high), None, "the higher queue waits");

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, high), Some(Wait::Now), "nobody is starved");
    assert_eq!(stands(&tickets, later), None, "no room is left for it");
}

#[test]
fn a_ticket_of_an_entrys_lowest_band_ages_where_it_is_the_entrys_first() {
    let spec = ageing(&[entry((-100, -50), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    assert_eq!(stands(&tickets, high), None, "it went ahead");
}

#[test]
fn a_higher_entrys_threshold_does_not_age_the_first_ticket_of_a_lower_band() {
    let spec = ageing(&[entry((-100, -100), 5_000), entry((-50, -50), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

    // Past the higher entry's threshold, and under its own.
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the order's turn");
    let passed = tickets.admit(&again(-100, low), spec.pool(), &spec, now + AGE);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Turn, AGE)]);
}

#[test]
fn a_turn_that_books_nothing_is_not_aged() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 0, "nothing is booked");

    let passed = tickets.admit(&again(-100, low), spec.pool(), &spec, now + AGE);
    assert_eq!(passed, Admitted::Passed { booked: None });
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Turn, AGE)]);
}

#[test]
fn between_two_lists_a_starved_ticket_keeps_its_place_in_the_order() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, high), Some(Wait::Now), "the order's first");
    assert_eq!(stands(&tickets, low), None, "the starved ticket waits");
    assert_eq!(spec.pool().booked.get(), 0, "nothing is booked");

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the next list");
    assert_eq!(spec.pool().booked.get(), 1);
}

#[test]
fn the_next_ticket_of_an_entry_waits_for_the_next_starvation_interval() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, first), Some(Wait::Now), "first aged turn");
    assert_eq!(
        stands(&tickets, high),
        Some(Wait::Now),
        "higher band takes remaining room during cooldown"
    );
    assert_eq!(
        stands(&tickets, second),
        None,
        "second aged ticket waits for next starvation interval"
    );

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(
        stands(&tickets, second),
        Some(Wait::Now),
        "second ticket promotes once the next interval starts"
    );
}

#[test]
fn a_starved_turn_frees_its_place_in_the_queue() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));
    let full = tickets.admit(&asked(-10, 4), spec.pool(), &spec, now);
    assert!(matches!(full, Admitted::Full { .. }), "{full:?}");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    let next = tickets.admit(&asked(-10, 5), spec.pool(), &spec, now + AGE);
    assert!(matches!(next, Admitted::Held { .. }), "{next:?}");
}

#[test]
fn a_starved_turn_taken_up_under_the_next_document_counts_as_aged() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(before.pool().booked.get(), 1, "the turn booked there");

    let after = ageing(&[entry((-100, -100), 500)]).later();
    tickets.pushing().applied(&after, now + AGE);
    let passed = tickets.admit(&again(-100, low), after.pool(), &after, now + AGE);
    assert_eq!(passed, Admitted::Passed { booked: None });
    assert_eq!(ended(after.pool()), [(-100, TicketEnd::Aged, AGE)]);
}

#[test]
fn a_starved_turn_that_stood_counts_as_aged_where_the_next_document_holds_it_no_more() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    let after = Spec::default().later();
    let applied = now + AGE + Duration::from_secs(1);
    tickets.pushing().applied(&after, applied);
    let at_the_apply = [(ADMISSION.to_owned(), -100, TicketEnd::Aged, AGE)];
    assert_eq!(by_name(&after), at_the_apply);
    tickets.give_up(low, &after, applied);
    assert_eq!(by_name(&after), at_the_apply, "counted once, at the apply");
}

#[test]
fn a_starved_turn_taken_up_ahead_of_the_apply_counts_as_aged_under_its_name() {
    let next = "daily";
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    let after = Spec::default()
        .later()
        .with(next, MODEL, Pool::with_room(0));
    let room = after.room(next, MODEL, 1).expect("the later admission");
    let theirs = Asked {
        admission: next,
        ..again(-100, low)
    };
    let passed = tickets.admit(&theirs, room, &after, now + AGE);
    assert_eq!(passed, Admitted::Passed { booked: None });
    let counted = [(ADMISSION.to_owned(), -100, TicketEnd::Aged, AGE)];
    assert_eq!(by_name(&after), counted);
    assert!(ended(room).is_empty(), "no room counts it");

    tickets.pushing().applied(&after, now + AGE);
    assert_eq!(by_name(&after), counted, "the apply finds none on file");
}

#[test]
fn the_close_counts_a_starved_turn_that_stands_as_closed() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    let after = Spec::default().later();
    let closed_at = now + AGE + Duration::from_secs(3);
    assert_eq!(tickets.close(&after, closed_at), Some(0), "none waited");
    let closed = [(ADMISSION.to_owned(), -100, TicketEnd::Closed, AGE)];
    assert_eq!(by_name(&after), closed);
    tickets.give_up(low, &after, closed_at);
    assert_eq!(by_name(&after), closed, "counted once, at the close");
}

#[test]
fn an_arrival_lent_a_later_document_tries_no_starved_ticket() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));

    let after = ageing(&[entry((-100, -100), 500)]).later();
    after.pool().free.set(2);
    let arrived = tickets.admit(&asked(-10, 2), after.pool(), &after, now + AGE);
    assert_eq!(
        arrived,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    assert_eq!(stands(&tickets, low), None, "the file heard no apply yet");
    assert_eq!(after.pool().booked.get(), 1, "the arrival's own part");

    tickets.pushing().applied(&after, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "at the apply");
    assert_eq!(after.pool().booked.get(), 2);
}

#[test]
fn a_later_documents_threshold_ages_the_tickets_on_file() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let high = held(tickets.admit(&asked(-10, 2), before.pool(), &before, now));

    let after = ageing(&[entry((-100, -100), 500)]).later();
    after.pool().free.set(1);
    tickets.pushing().applied(&after, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(stands(&tickets, high), None);
}

#[test]
fn a_starved_turn_is_told_to_its_gateways_session() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let north = GatewayId(7);
    let theirs = |band: i32, seed: u64| Asked {
        gateway: north,
        ..asked(band, seed)
    };
    let low = held(tickets.admit(&theirs(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&theirs(-10, 2), spec.pool(), &spec, now));
    let turns = tickets.turned_of(north);
    assert!(turns.take().is_empty(), "no turn came yet");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(turns.take(), [low]);
    assert_eq!(stands(&tickets, high), None);
}

#[test]
fn a_starved_turn_keeps_reserved_headroom_across_close() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let at_age = now + AGE;
    let normal = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, at_age));
    let ungranted = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, at_age));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), at_age);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(stands(&tickets, normal), Some(Wait::Now));
    assert_eq!(stands(&tickets, ungranted), None);

    let room_num = spec.pool().number();
    assert_eq!(tickets.reserved_room(low, GatewayId::LOCAL), Some(room_num));
    assert_eq!(tickets.reserved_room(normal, GatewayId::LOCAL), None);
    assert_eq!(tickets.reserved_room(ungranted, GatewayId::LOCAL), None);

    let closed_at = at_age + Duration::from_secs(1);
    assert_eq!(tickets.close(&spec, closed_at), Some(1));
    assert_eq!(tickets.close(&spec, closed_at), None);
    let closed_ends = ended(spec.pool());
    assert_eq!(closed_ends.len(), 3);
    assert!(closed_ends
        .iter()
        .all(|(_, end, _)| *end == TicketEnd::Closed));

    assert_eq!(
        tickets.reserved_room(low, GatewayId::LOCAL),
        Some(room_num),
        "already-granted aged turn must retain reserved_room after close"
    );
    assert_eq!(
        tickets.reserved_room(low, GatewayId(9)),
        None,
        "wrong gateway must not see reserved_room after close"
    );
    assert_eq!(
        tickets.reserved_room(normal, GatewayId::LOCAL),
        None,
        "ordinary turn must not gain reserved_room after close"
    );
    assert_eq!(
        tickets.reserved_room(ungranted, GatewayId::LOCAL),
        None,
        "closed waiting ticket must not hold reserved_room"
    );
    assert!(
        matches!(
            tickets.inspect_ticket(
                (low, GatewayId::LOCAL, LeaseId::OWN),
                (ADMISSION, MODEL, 1),
                spec.pool(),
                &spec,
                closed_at,
            ),
            TicketState::Reserved(r) if r == room_num
        ),
        "inspect_ticket must report Reserved for aged turn after close"
    );
    assert!(
        matches!(
            tickets.inspect_ticket(
                (normal, GatewayId::LOCAL, LeaseId::OWN),
                (ADMISSION, MODEL, 1),
                spec.pool(),
                &spec,
                closed_at,
            ),
            TicketState::Continue
        ),
        "ordinary turn must inspect as Continue after close"
    );
    assert!(
        matches!(
            tickets.inspect_ticket(
                (ungranted, GatewayId::LOCAL, LeaseId::OWN),
                (ADMISSION, MODEL, 1),
                spec.pool(),
                &spec,
                closed_at,
            ),
            TicketState::Continue
        ),
        "closed waiting ticket must inspect as Continue after close"
    );

    let (passed, taken) =
        tickets.admit_with_aged(&again(-100, low), spec.pool(), &spec, closed_at, None);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(
        taken.and_then(|(aged, ..)| aged),
        Some((Arc::from(MODEL), true)),
        "admit_with_aged must keep aged headroom after close"
    );

    let (passed, taken) =
        tickets.admit_with_aged(&again(-10, normal), spec.pool(), &spec, closed_at, None);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(
        taken.and_then(|(aged, ..)| aged),
        Some((Arc::from(MODEL), false)),
        "ordinary turn must not report aged after close"
    );

    let (admitted, taken) =
        tickets.admit_with_aged(&again(-100, ungranted), spec.pool(), &spec, closed_at, None);
    assert!(matches!(admitted, Admitted::Closed { .. }));
    assert!(taken.is_none());
    assert!(tickets.give_up(ungranted, &spec, closed_at));
    assert_eq!(
        ended(spec.pool()),
        closed_ends,
        "take-up and give-up after close must count nothing"
    );
}

#[test]
fn a_closed_starved_turn_has_no_reserved_headroom_on_a_later_document() {
    let entry_50 = BandTerms {
        limit_percent: 50,
        ..entry((-100, -100), 500)
    };
    let before = ageing(&[entry_50]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let at_age = now + AGE;
    before.pool().booked.set(1);
    before.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, before.pool(), at_age);
    assert_eq!(tickets.close(&before, at_age), Some(0));

    let after = ageing(&[entry_50]).later();
    tickets.pushing().applied(&after, at_age);
    assert_ne!(before.pool().number(), after.pool().number());
    assert_eq!(
        tickets.reserved_room(low, GatewayId::LOCAL),
        Some(before.pool().number())
    );
    assert!(matches!(
        tickets.inspect_ticket(
            (low, GatewayId::LOCAL, LeaseId::OWN),
            (ADMISSION, MODEL, 1),
            after.pool(),
            &after,
            at_age,
        ),
        TicketState::Continue
    ));
    let (passed, taken) =
        tickets.admit_with_aged(&again(-100, low), after.pool(), &after, at_age, None);
    assert_eq!(passed, Admitted::Passed { booked: None });
    let (aged, paid_id, _) = taken.expect("granted turn preserves paid record");
    assert_eq!(aged, None);
    assert_eq!(paid_id, low);
    assert!(ended(after.pool()).is_empty());
}

#[test]
fn a_starved_turn_given_up_after_close_unbooks_without_recounting() {
    let spec = ageing(&[BandTerms {
        limit_percent: 50,
        ..entry((-100, -100), 500)
    }]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let at_age = now + AGE;
    spec.pool().booked.set(1);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), at_age);
    let room_num = spec.pool().number();
    assert_eq!(spec.pool().booked.get(), 2);
    assert_eq!(tickets.reserved_room(low, GatewayId::LOCAL), Some(room_num));

    let closed_at = at_age + Duration::from_secs(1);
    assert_eq!(tickets.close(&spec, closed_at), Some(0));
    let closed_ends = [(-100, TicketEnd::Closed, AGE)];
    assert_eq!(ended(spec.pool()), closed_ends);
    assert_eq!(spec.pool().booked.get(), 2);
    assert_eq!(tickets.reserved_room(low, GatewayId::LOCAL), Some(room_num));

    assert!(tickets.give_up(low, &spec, closed_at));
    assert_eq!(
        spec.pool().booked.get(),
        1,
        "give_up after close must release the aged booking"
    );
    assert_eq!(
        tickets.reserved_room(low, GatewayId::LOCAL),
        None,
        "give_up after close must clear reserved_room"
    );
    assert_eq!(
        ended(spec.pool()),
        closed_ends,
        "give_up after close must not recount the ticket end"
    );
}

#[test]
fn a_ticket_of_an_entry_with_no_threshold_goes_ahead_of_no_higher_band() {
    let low = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 1_000,
        starvation_threshold_ms: 0,
        queue_size: 3,
        queue_order: QueueOrder::FirstFit,
        limit_percent: 100,
    };
    let spec = ageing(&[low]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let lower = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let higher = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    tickets.reported(&spec, now + Duration::from_millis(999));
    assert_eq!(
        stands(&tickets, higher),
        Some(Wait::Now),
        "higher band goes"
    );
    assert_eq!(
        stands(&tickets, lower),
        None,
        "lower ordered queue without threshold never goes ahead of higher band"
    );
}

#[test]
fn aged_backlog_cannot_invert_sustained_high_priority_flood() {
    let entries = [
        BandTerms {
            bands: (-10, 100),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 0,
            queue_size: 200,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: 60_000,
            starvation_threshold_ms: 500,
            queue_size: 200,
            queue_order: QueueOrder::Fifo,
            limit_percent: 60,
        },
    ];
    let pool = Pool {
        entries: BandEntries::of(entries).over([100, -100]),
        top: 100,
        terms: Terms {
            queue_size: 400,
            queue_timeout: Duration::from_secs(60),
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());

    let lows: Vec<u64> = (1..=50_u64)
        .map(|seed| held(tickets.admit(&asked(-100, seed), spec.pool(), &spec, now)))
        .collect();
    let mut highs = Vec::new();
    let mut low_turns = Vec::new();
    let mut high_turns = 0usize;

    for step in 0..=30_u32 {
        let at = now + AGE + Duration::from_millis(u64::from(step) * 50);
        let h = held(tickets.admit(&asked(100, 1_000 + u64::from(step)), spec.pool(), &spec, at));
        highs.push(h);
        spec.pool().free.set(step + 1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), at);
        let low_now = lows
            .iter()
            .filter(|&&id| stands(&tickets, id) == Some(Wait::Now))
            .count();
        let high_now = highs
            .iter()
            .filter(|&&id| stands(&tickets, id) == Some(Wait::Now))
            .count();
        if low_now > low_turns.len() {
            low_turns.push(step);
        }
        high_turns = high_now;
    }

    assert_eq!(
        low_turns,
        vec![0, 10, 20, 30],
        "aged low-priority queue gets exactly one promotion per starvation_threshold_ms"
    );
    assert_eq!(
        high_turns, 27,
        "sustained high-priority flood must receive every other slot without inversion"
    );
}

#[test]
fn multi_worker_aged_backlog_caps_limit_percent_bypass_per_interval() {
    let entries = [
        BandTerms {
            bands: (-10, 100),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 0,
            queue_size: 200,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: 60_000,
            starvation_threshold_ms: 500,
            queue_size: 200,
            queue_order: QueueOrder::Fifo,
            limit_percent: 60,
        },
    ];
    let pool = Pool {
        entries: BandEntries::of(entries).over([100, -100]),
        top: 100,
        terms: Terms {
            queue_size: 400,
            queue_timeout: Duration::from_secs(60),
            ..TERMS
        },
        ..Pool::with_room(20)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().booked.set(12);

    let lows: Vec<u64> = (1..=50_u64)
        .map(|seed| held(tickets.admit(&asked(-100, seed), spec.pool(), &spec, now)))
        .collect();

    let first_high = tickets.admit(&asked(100, 100), spec.pool(), &spec, now + AGE);
    assert!(
        matches!(
            first_high,
            Admitted::Arrived {
                booked: Some(_),
                ..
            }
        ),
        "high-priority arrival keeps headroom after one aged promotion: {first_high:?}"
    );
    assert_eq!(stands(&tickets, lows[0]), Some(Wait::Now));
    assert_eq!(
        stands(&tickets, lows[1]),
        None,
        "second aged low ticket must not flood open workers past limit_percent"
    );
    assert_eq!(spec.pool().booked.get(), 14);

    for step in 1..=5_u64 {
        let at = now + AGE + Duration::from_millis(step * 80);
        let arrived = tickets.admit(&asked(100, 100 + step), spec.pool(), &spec, at);
        assert!(
            matches!(
                arrived,
                Admitted::Arrived {
                    booked: Some(_),
                    ..
                }
            ),
            "step {step}: high-priority arrival passes during aged cooldown: {arrived:?}"
        );
    }
    assert_eq!(
        lows.iter()
            .filter(|&&id| stands(&tickets, id) == Some(Wait::Now))
            .count(),
        1,
        "no additional aged bypass may occur inside starvation_threshold_ms"
    );
    assert_eq!(spec.pool().booked.get(), 19);

    let next_window = now + AGE + AGE;
    let last_high = tickets.admit(&asked(100, 200), spec.pool(), &spec, next_window);
    assert!(matches!(last_high, Admitted::Held { .. }));
    assert_eq!(
        stands(&tickets, lows[1]),
        Some(Wait::Now),
        "second aged low ticket promotes once the next interval begins"
    );
    assert_eq!(stands(&tickets, lows[2]), None);
    assert_eq!(spec.pool().booked.get(), 20);
}

#[test]
fn steady_low_priority_stream_cannot_reset_aged_rate_cap_when_next_head_is_young() {
    let entries = [
        BandTerms {
            bands: (-10, 100),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 0,
            queue_size: 100,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-100, -100),
            queue_timeout_ms: 60_000,
            starvation_threshold_ms: 500,
            queue_size: 100,
            queue_order: QueueOrder::Fifo,
            limit_percent: 60,
        },
    ];
    let pool = Pool {
        entries: BandEntries::of(entries).over([100, -100]),
        top: 100,
        terms: Terms {
            queue_size: 200,
            queue_timeout: Duration::from_secs(60),
            ..TERMS
        },
        ..Pool::with_room(10)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().booked.set(6);

    let lows: Vec<u64> = (0..10_u64)
        .map(|i| {
            let at = now + Duration::from_millis(i * 50);
            held(tickets.admit(&asked(-100, i + 1), spec.pool(), &spec, at))
        })
        .collect();

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, lows[0]), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 7);

    let t_young = now + AGE + Duration::from_millis(10);
    spec.pool().booked.set(10);
    let h1 = held(tickets.admit(&asked(100, 101), spec.pool(), &spec, t_young));
    spec.pool().booked.set(9);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t_young);
    assert_eq!(stands(&tickets, h1), Some(Wait::Now));
    assert_eq!(stands(&tickets, lows[1]), None);

    let t_second_aged = now + AGE + Duration::from_millis(50);
    let h2 = held(tickets.admit(&asked(100, 102), spec.pool(), &spec, t_second_aged));
    spec.pool().booked.set(9);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t_second_aged);
    assert_eq!(
        stands(&tickets, h2),
        Some(Wait::Now),
        "young head between wakes must not clear the aged cooldown"
    );
    assert_eq!(stands(&tickets, lows[1]), None);

    spec.pool().booked.set(9);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(stands(&tickets, lows[1]), Some(Wait::Now));
}

#[test]
fn multi_queue_starvation_paces_each_queue_independently_without_starving_either() {
    let entries = [
        BandTerms {
            bands: (-10, 100),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 0,
            queue_size: 16,
            queue_order: QueueOrder::Fifo,
            limit_percent: 100,
        },
        BandTerms {
            bands: (-50, -50),
            queue_timeout_ms: 30_000,
            starvation_threshold_ms: 500,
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
            limit_percent: 100,
        },
    ];
    let pool = Pool {
        entries: BandEntries::of(entries).over([100, -50, -100]),
        top: 100,
        terms: Terms {
            queue_size: 48,
            queue_timeout: Duration::from_secs(30),
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());

    let bulk1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let bulk2 = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let batch1 = held(tickets.admit(&asked(-50, 3), spec.pool(), &spec, now));
    let batch2 = held(tickets.admit(&asked(-50, 4), spec.pool(), &spec, now));
    let high1 = held(tickets.admit(&asked(100, 5), spec.pool(), &spec, now));
    let high2 = held(tickets.admit(&asked(100, 6), spec.pool(), &spec, now));

    spec.pool().free.set(4);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, bulk1), Some(Wait::Now));
    assert_eq!(stands(&tickets, batch1), Some(Wait::Now));
    assert_eq!(stands(&tickets, high1), Some(Wait::Now));
    assert_eq!(stands(&tickets, high2), Some(Wait::Now));
    assert_eq!(stands(&tickets, bulk2), None);
    assert_eq!(stands(&tickets, batch2), None);

    spec.pool().free.set(6);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE + AGE);
    assert_eq!(stands(&tickets, bulk2), Some(Wait::Now));
    assert_eq!(stands(&tickets, batch2), Some(Wait::Now));
}

#[test]
fn aged_cooldown_still_allows_normal_draining_below_limit_percent() {
    let entries = [BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 30_000,
        starvation_threshold_ms: 500,
        queue_size: 16,
        queue_order: QueueOrder::Fifo,
        limit_percent: 50,
    }];
    let pool = Pool {
        entries: BandEntries::of(entries).over([-100]),
        terms: Terms {
            queue_size: 16,
            queue_timeout: Duration::from_secs(30),
            ..TERMS
        },
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().sought.set((true, false));
    spec.pool().booked.set(2);

    let file = |seed| {
        let id = held(tickets.admit(&asked(-100, seed), spec.pool(), &spec, now));
        tickets.sought(id, spec.pool(), -100, now);
        id
    };
    let (t1, t2, t3, t4) = (file(1), file(2), file(3), file(4));

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, t1), Some(Wait::Now));
    assert_eq!(stands(&tickets, t2), None);
    assert_eq!(stands(&tickets, t3), None);
    assert_eq!(stands(&tickets, t4), None);
    assert_eq!(spec.pool().booked.get(), 3);

    spec.pool().booked.set(0);
    let under = now + AGE + Duration::from_millis(10);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, t2), Some(Wait::Now));
    assert_eq!(stands(&tickets, t3), Some(Wait::Now));
    assert_eq!(
        stands(&tickets, t4),
        None,
        "fourth ticket stops at limit_percent during aged cooldown"
    );
    assert_eq!(spec.pool().booked.get(), 2);

    let room_num = spec.pool().number();
    assert_eq!(tickets.reserved_room(t1, GatewayId::LOCAL), Some(room_num));
    assert_eq!(tickets.reserved_room(t2, GatewayId::LOCAL), None);
    assert_eq!(tickets.reserved_room(t3, GatewayId::LOCAL), None);

    for id in [t1, t2, t3] {
        assert!(matches!(
            tickets.admit(&again(-100, id), spec.pool(), &spec, under),
            Admitted::Passed { booked: Some(_) }
        ));
    }
    let ends: Vec<_> = ended(spec.pool())
        .into_iter()
        .map(|(_, end, _)| end)
        .collect();
    assert_eq!(
        ends,
        [TicketEnd::Aged, TicketEnd::Aged, TicketEnd::Aged],
        "non-bypassing starved turns during cooldown still count as aged"
    );
    assert!(
        spec.pool().turns.borrow().is_empty(),
        "non-bypassing starved turns during cooldown are never listed for eviction"
    );
}

#[test]
fn starved_head_behind_higher_band_during_cooldown_still_ends_aged_and_stays_unlisted() {
    let expected_ends = [
        (-100, TicketEnd::Aged),
        (100, TicketEnd::Turn),
        (-100, TicketEnd::Aged),
    ];
    let mut failures = Vec::new();
    for queue_order in [
        QueueOrder::Fifo,
        QueueOrder::FirstFit,
        QueueOrder::BestFit,
        QueueOrder::SmallestFirst,
        QueueOrder::TenantFair,
    ] {
        let make_spec = || {
            let entries = [
                BandTerms {
                    bands: (100, 100),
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
                    queue_order,
                    limit_percent: 50,
                },
            ];
            let pool = Pool {
                entries: BandEntries::of(entries).over([100, -100]),
                top: 100,
                terms: Terms {
                    queue_size: 32,
                    queue_timeout: Duration::from_secs(30),
                    ..TERMS
                },
                ..Pool::with_room(4)
            };
            let spec = Spec::default().with(ADMISSION, MODEL, pool);
            spec.pool().sought.set((true, false));
            spec
        };

        // Two-wake case: H waits while -100 is in cooldown, then load drops to 0.
        let spec = make_spec();
        let (tickets, now) = (Tickets::default(), Instant::now());
        spec.pool().booked.set(2);
        let file = |band, seed, at| {
            let id = held(tickets.admit(&asked(band, seed), spec.pool(), &spec, at));
            tickets.sought(id, spec.pool(), band, at);
            id
        };
        let l1 = file(-100, 1, now);
        let l2 = file(-100, 2, now);
        let l3 = file(-100, 3, now);

        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
        assert_eq!(stands(&tickets, l1), Some(Wait::Now), "{queue_order:?}");
        assert_eq!(stands(&tickets, l2), None, "{queue_order:?}");

        let under = now + AGE + Duration::from_millis(10);
        spec.pool().booked.set(4);
        let h = file(100, 4, under);
        spec.pool().booked.set(0);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
        assert_eq!(stands(&tickets, h), Some(Wait::Now), "{queue_order:?}");
        assert_eq!(stands(&tickets, l2), Some(Wait::Now), "{queue_order:?}");
        assert_eq!(
            stands(&tickets, l3),
            None,
            "{queue_order:?}: stops at limit_percent"
        );
        assert_eq!(tickets.reserved_room(l2, GatewayId::LOCAL), None);

        for (band, id) in [(-100, l1), (100, h), (-100, l2)] {
            assert!(matches!(
                tickets.admit(&again(band, id), spec.pool(), &spec, under),
                Admitted::Passed { booked: Some(_) }
            ));
        }
        let ends: Vec<_> = ended(spec.pool())
            .into_iter()
            .map(|(b, end, _)| (b, end))
            .collect();
        if ends != expected_ends || *spec.pool().turns.borrow() != [100] {
            failures.push(format!(
                "{queue_order:?} two-wake: ends={ends:?} turns={:?}",
                *spec.pool().turns.borrow()
            ));
        }

        // Single-wake case: [H, L1, L2, L3] with 6-slot room (limit_percent 50% -> 3).
        let spec = make_spec();
        spec.pool().free.set(6);
        let (tickets, now) = (Tickets::default(), Instant::now());
        spec.pool().booked.set(6);
        let file = |band, seed| {
            let id = held(tickets.admit(&asked(band, seed), spec.pool(), &spec, now));
            tickets.sought(id, spec.pool(), band, now);
            id
        };
        let l1 = file(-100, 11);
        let l2 = file(-100, 12);
        let l3 = file(-100, 13);
        let h = file(100, 14);

        spec.pool().booked.set(0);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
        assert_eq!(stands(&tickets, l1), Some(Wait::Now), "{queue_order:?}");
        assert_eq!(stands(&tickets, h), Some(Wait::Now), "{queue_order:?}");
        assert_eq!(stands(&tickets, l2), Some(Wait::Now), "{queue_order:?}");
        assert_eq!(
            stands(&tickets, l3),
            None,
            "{queue_order:?}: single-wake stops at limit_percent"
        );
        assert_eq!(tickets.reserved_room(l2, GatewayId::LOCAL), None);

        for (band, id) in [(-100, l1), (100, h), (-100, l2)] {
            assert!(matches!(
                tickets.admit(&again(band, id), spec.pool(), &spec, now + AGE),
                Admitted::Passed { booked: Some(_) }
            ));
        }
        let ends: Vec<_> = ended(spec.pool())
            .into_iter()
            .map(|(b, end, _)| (b, end))
            .collect();
        if ends != expected_ends || *spec.pool().turns.borrow() != [100] {
            failures.push(format!(
                "{queue_order:?} single-wake: ends={ends:?} turns={:?}",
                *spec.pool().turns.borrow()
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "starved heads booked after H during cooldown must end aged and stay unlisted:\n{}",
        failures.join("\n")
    );
}

#[test]
fn spec_reload_preserves_recalculates_or_prunes_aged_cooldown() {
    let make = |starves_ms: u32| {
        let entries = [
            BandTerms {
                bands: (-10, 100),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: 0,
                queue_size: 16,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
            BandTerms {
                bands: (-100, -100),
                queue_timeout_ms: 30_000,
                starvation_threshold_ms: starves_ms,
                queue_size: 16,
                queue_order: QueueOrder::Fifo,
                limit_percent: 100,
            },
        ];
        let pool = Pool {
            entries: BandEntries::of(entries).over([100, -100]),
            top: 100,
            terms: Terms {
                queue_size: 32,
                queue_timeout: Duration::from_secs(30),
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };
    let s1 = make(500);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let l1 = held(tickets.admit(&asked(-100, 1), s1.pool(), &s1, now));
    let l2 = held(tickets.admit(&asked(-100, 2), s1.pool(), &s1, now));
    let l3 = held(tickets.admit(&asked(-100, 3), s1.pool(), &s1, now));
    let h1 = held(tickets.admit(&asked(100, 4), s1.pool(), &s1, now));
    let h2 = held(tickets.admit(&asked(100, 5), s1.pool(), &s1, now));

    s1.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, s1.pool(), now + AGE);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));

    let s2 = make(500).later();
    s2.pool().free.set(1);
    let t_same = now + AGE + Duration::from_millis(100);
    tickets.pushing().applied(&s2, t_same);
    assert_eq!(
        stands(&tickets, h1),
        Some(Wait::Now),
        "reloading with same threshold must preserve aged cooldown"
    );
    assert_eq!(stands(&tickets, l2), None);

    let s3 = make(100).later().later();
    s3.pool().free.set(1);
    tickets.pushing().applied(&s3, t_same);
    assert_eq!(
        stands(&tickets, l2),
        Some(Wait::Now),
        "lowering starvation_threshold_ms takes effect immediately against last aged time"
    );
    assert_eq!(stands(&tickets, h2), None);

    let s4 = make(0).later().later().later();
    tickets.pushing().applied(&s4, t_same);
    assert_eq!(stands(&tickets, l3), None);
    let s5 = make(500).later().later().later().later();
    s5.pool().free.set(1);
    tickets.pushing().applied(&s5, t_same);
    assert_eq!(
        stands(&tickets, l3),
        Some(Wait::Now),
        "removing ageing pruned stale cooldown before ageing was re-enabled"
    );
}

#[test]
fn idle_order_reset_and_reversed_clock_keep_aged_rate_cap_sound() {
    let entries = [
        BandTerms {
            bands: (-10, 100),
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
            limit_percent: 100,
        },
    ];
    let pool = Pool {
        entries: BandEntries::of(entries).over([100, -100]),
        top: 100,
        terms: Terms {
            queue_size: 32,
            queue_timeout: Duration::from_secs(30),
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());

    let l1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let l2 = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let h1 = held(tickets.admit(&asked(100, 3), spec.pool(), &spec, now));

    let first_at = now + AGE + Duration::from_millis(10);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), first_at);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));

    // Reversed clock earlier than last_aged_at (while l2 is still aged) must not bypass cooldown.
    spec.pool().free.set(2);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        first_at - Duration::from_millis(5),
    );
    assert_eq!(stands(&tickets, h1), Some(Wait::Now));
    assert_eq!(stands(&tickets, l2), None);

    // Drain the order completely to verify idle reset prunes held state.
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), first_at + AGE);
    assert_eq!(stands(&tickets, l2), Some(Wait::Now));
    assert!(tickets.file.lock().held.is_empty());

    let fresh_at = first_at + AGE + Duration::from_millis(1);
    let l3 = held(tickets.admit(&asked(-100, 4), spec.pool(), &spec, fresh_at));
    let h2 = held(tickets.admit(&asked(100, 5), spec.pool(), &spec, fresh_at));
    spec.pool().free.set(4);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        fresh_at + AGE - Duration::from_millis(1),
    );
    assert_eq!(stands(&tickets, h2), Some(Wait::Now));
    assert_eq!(stands(&tickets, l3), None);
    spec.pool().free.set(5);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), fresh_at + AGE);
    assert_eq!(stands(&tickets, l3), Some(Wait::Now));
}

#[test]
fn normally_fitting_aged_turn_uses_band_limited_booking_and_revalidates_limit_percent() {
    let make = || {
        let entries = [
            BandTerms {
                bands: (0, 100),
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
        ];
        let pool = Pool {
            entries: BandEntries::of(entries).over([100, -100]),
            top: 100,
            terms: Terms {
                queue_size: 32,
                queue_timeout: Duration::from_secs(30),
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        let spec = Spec::default().with(ADMISSION, MODEL, pool);
        spec.pool().sought.set((true, false));
        spec
    };

    let spec = make();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let l1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let l2 = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let t_age = now + AGE;
    spec.pool().free.set(4);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t_age);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));
    assert_eq!(stands(&tickets, l2), Some(Wait::Now));
    assert_eq!(
        tickets.reserved_room(l1, GatewayId::LOCAL),
        None,
        "normally fitting aged head must use a band-limited Room booking"
    );
    assert_eq!(
        tickets.reserved_room(l2, GatewayId::LOCAL),
        None,
        "second normally fitting aged head must use a band-limited Room booking"
    );

    spec.pool().free.set(2);
    assert!(
        matches!(
            tickets.admit(&again(-100, l1), spec.pool(), &spec, t_age),
            Admitted::Held { id, .. } if id == l1
        ),
        "load rise over limit_percent before take-up must fail band revalidation"
    );
    assert_eq!(
        tickets.reserved_room(l1, GatewayId::LOCAL),
        Some(spec.pool().number),
        "requeued l1 now spends the interval's single aged bypass over limit_percent"
    );
    assert!(
        matches!(
            tickets.admit(&again(-100, l2), spec.pool(), &spec, t_age),
            Admitted::Held { id, .. } if id == l2
        ),
        "second normally fitting aged turn must also revalidate against limit_percent"
    );
    assert_eq!(
        stands(&tickets, l2),
        None,
        "l2 cannot bypass limit_percent inside the cooldown consumed by l1"
    );

    let spec = make();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let l1 = held(tickets.admit(&asked(-100, 11), spec.pool(), &spec, now));
    let l2 = held(tickets.admit(&asked(-100, 12), spec.pool(), &spec, now));
    let l3 = held(tickets.admit(&asked(-100, 13), spec.pool(), &spec, now));
    let t_age = now + AGE;
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t_age);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));
    assert_eq!(stands(&tickets, l2), Some(Wait::Now));
    assert_eq!(stands(&tickets, l3), None);
    assert_eq!(
        tickets.reserved_room(l1, GatewayId::LOCAL),
        None,
        "l1 fit below limit_percent without consuming cooldown"
    );
    assert_eq!(
        tickets.reserved_room(l2, GatewayId::LOCAL),
        Some(spec.pool().number),
        "l2 spent the single bypass over limit_percent while l3 waited in cooldown"
    );
    assert!(matches!(
        tickets.admit(&again(-100, l2), spec.pool(), &spec, t_age),
        Admitted::Passed { booked: Some(_) }
    ));
    spec.pool().unbook(Part::default(), 1);
    assert!(matches!(
        tickets.admit(&again(-100, l1), spec.pool(), &spec, t_age),
        Admitted::Passed { booked: Some(_) }
    ));
    let ends: Vec<_> = ended(spec.pool())
        .into_iter()
        .map(|(b, end, _)| (b, end))
        .collect();
    assert_eq!(
        ends,
        vec![(-100, TicketEnd::Aged), (-100, TicketEnd::Aged)],
        "normally fitting aged turn still records Counts::Aged"
    );
    assert!(
        spec.pool().turns.borrow().is_empty(),
        "normally fitting aged turn stays unlisted for eviction"
    );
}

#[test]
fn draining_order_retains_aged_cooldown_while_granted_turn_can_requeue() {
    let make = || {
        let entries = [
            BandTerms {
                bands: (-10, 100),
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
                limit_percent: 100,
            },
        ];
        let pool = Pool {
            entries: BandEntries::of(entries).over([100, -100]),
            top: 100,
            terms: Terms {
                queue_size: 32,
                queue_timeout: Duration::from_secs(30),
                ..TERMS
            },
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };

    let spec = make();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let l1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let h1 = held(tickets.admit(&asked(100, 2), spec.pool(), &spec, now));
    let l2 = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));
    let t_age = now + AGE;
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t_age);
    assert_eq!(stands(&tickets, l1), Some(Wait::Now));
    assert_eq!(stands(&tickets, h1), Some(Wait::Now));
    assert_eq!(stands(&tickets, l2), Some(Wait::Now));
    assert!(tickets.file.lock().held.is_empty());

    let t1 = t_age + Duration::from_millis(10);
    assert!(matches!(
        tickets.admit(&again(-100, l1), spec.pool(), &spec, t1),
        Admitted::Passed { booked: Some(_) }
    ));
    assert!(matches!(
        tickets.admit(&again(100, h1), spec.pool(), &spec, t1),
        Admitted::Passed { booked: Some(_) }
    ));
    spec.pool().free.set(2);
    let h2 = held(tickets.admit(&asked(100, 4), spec.pool(), &spec, t1));
    assert!(matches!(
        tickets.admit(&again(-100, l2), spec.pool(), &spec, t1),
        Admitted::Held { id, .. } if id == l2
    ));
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t1);
    assert_eq!(
        stands(&tickets, h2),
        Some(Wait::Now),
        "retained cooldown must keep requeued l2 from bypassing newly queued h2"
    );
    assert_eq!(stands(&tickets, l2), None);
    spec.pool().free.set(4);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t_age + AGE);
    assert_eq!(stands(&tickets, l2), Some(Wait::Now));

    let spec = make();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let l1 = held(tickets.admit(&asked(-100, 11), spec.pool(), &spec, now));
    let h1 = held(tickets.admit(&asked(100, 12), spec.pool(), &spec, now));
    let l2 = held(tickets.admit(&asked(-100, 13), spec.pool(), &spec, now));
    let t_age = now + AGE;
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), t_age);
    assert!(tickets.file.lock().held.is_empty());
    let t1 = t_age + Duration::from_millis(10);
    assert!(matches!(
        tickets.admit(&again(-100, l1), spec.pool(), &spec, t1),
        Admitted::Passed { booked: Some(_) }
    ));
    assert!(matches!(
        tickets.admit(&again(100, h1), spec.pool(), &spec, t1),
        Admitted::Passed { booked: Some(_) }
    ));
    spec.pool().free.set(2);
    assert!(matches!(
        tickets.admit(&again(-100, l2), spec.pool(), &spec, t1),
        Admitted::Held { id, .. } if id == l2
    ));
    spec.pool().free.set(3);
    assert!(
        matches!(
            tickets.admit(&asked(100, 14), spec.pool(), &spec, t1),
            Admitted::Arrived {
                booked: Some(_),
                ..
            }
        ),
        "requeued l2 alone in a recreated order must not bypass arriving h2 during cooldown"
    );
    assert_eq!(stands(&tickets, l2), None);
    assert!(tickets.give_up(l2, &spec, t1));
    assert!(
        tickets.file.lock().retained_aged.0.is_empty(),
        "retained cooldown clears once no outstanding booked turn can rejoin"
    );
}

#[test]
fn retained_aged_sweep_and_reload_keep_only_live_booked_orders() {
    let make_pool = |number: u64| Pool {
        entries: BandEntries::of([
            BandTerms {
                bands: (-10, 100),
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
                limit_percent: 100,
            },
        ])
        .over([100, -100]),
        top: 100,
        number,
        terms: Terms {
            queue_size: 32,
            queue_timeout: Duration::from_secs(30),
            ..TERMS
        },
        ..Pool::with_room(0)
    };
    let ask_model = |model: &'static str, band: i32, seed: u64| Asked {
        model,
        ..asked(band, seed)
    };

    let spec = Spec::default()
        .with(ADMISSION, "m1", make_pool(1))
        .with(ADMISSION, "m2", make_pool(2))
        .with(ADMISSION, "m3", make_pool(3));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let mut ids = Vec::new();
    for (idx, model) in ["m1", "m2", "m3"].into_iter().enumerate() {
        let base = u64::try_from(idx + 1).expect("idx fits") * 10;
        let pool = &spec.0[&(ADMISSION, model)];
        let l1 = held(tickets.admit(&ask_model(model, -100, base + 1), pool, &spec, now));
        let h1 = held(tickets.admit(&ask_model(model, 100, base + 2), pool, &spec, now));
        let l2 = held(tickets.admit(&ask_model(model, -100, base + 3), pool, &spec, now));
        ids.push((model, l1, h1, l2));
    }
    let t_age = now + AGE;
    for (model, _, _, _) in &ids {
        let pool = &spec.0[&(ADMISSION, *model)];
        pool.free.set(3);
        wake(&tickets, ADMISSION, model, pool, t_age);
    }
    {
        let file = tickets.file.lock();
        assert!(file.retained_aged.contains(ADMISSION, "m1"));
        assert!(file.retained_aged.contains(ADMISSION, "m2"));
        assert!(file.retained_aged.contains(ADMISSION, "m3"));
    }

    let t1 = t_age + Duration::from_millis(10);
    for id in [ids[1].1, ids[1].2, ids[1].3] {
        assert!(tickets.give_up(id, &spec, t1));
    }
    tickets.sweep(&spec, t1);
    {
        let file = tickets.file.lock();
        assert!(file.retained_aged.contains(ADMISSION, "m1"));
        assert!(!file.retained_aged.contains(ADMISSION, "m2"));
        assert!(file.retained_aged.contains(ADMISSION, "m3"));
    }

    let reloaded = Spec::default()
        .later()
        .with(ADMISSION, "m1", make_pool(1))
        .with(ADMISSION, "m3", make_pool(99));
    tickets.pushing().applied(&reloaded, t1);
    {
        let file = tickets.file.lock();
        assert!(
            file.retained_aged.contains(ADMISSION, "m1"),
            "matching room number keeps retained cooldown across reload"
        );
        assert!(
            !file.retained_aged.contains(ADMISSION, "m3"),
            "replaced room number drops retained cooldown on reload"
        );
    }

    tickets.sweep(&reloaded, t_age + AGE);
    assert!(
        tickets.file.lock().retained_aged.0.is_empty(),
        "expired retained cooldowns clear on sweep"
    );
}

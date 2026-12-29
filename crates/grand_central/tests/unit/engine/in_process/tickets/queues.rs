use super::*;
use crate::engine::framework::admission::BandTerms;

fn queue(bands: (i32, i32)) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 0,
        queue_size: 3,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    }
}

fn queued(queues: &[BandTerms]) -> Spec {
    let pool = Pool {
        entries: BandEntries::of(queues.iter().copied()).over(queues.iter().map(|q| q.bands.1)),
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

fn one_more(tickets: &Tickets, spec: &Spec, now: Instant) {
    let pool = spec.pool();
    pool.free.set(pool.free.get() + 1);
    wake(tickets, ADMISSION, MODEL, pool, now);
}

#[test]
fn the_tickets_of_one_queue_go_by_arrival_whatever_bands_they_state() {
    let spec = queued(&[queue((-10, -1))]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let lowest = held(tickets.admit(&asked(-10, 1), spec.pool(), &spec, now));
    let highest = held(tickets.admit(&asked(-1, 2), spec.pool(), &spec, now));
    let middle = held(tickets.admit(&asked(-5, 3), spec.pool(), &spec, now));
    let all = [lowest, highest, middle];
    for turn in 0..all.len() {
        one_more(&tickets, &spec, now);
        for (place, id) in all.iter().enumerate() {
            let turned = stands(&tickets, *id) == Some(Wait::Now);
            assert_eq!(turned, place <= turn, "turn {turn}, ticket {place}");
        }
    }
    assert!(!spec.pool().waits.get(), "the order is empty");
}

#[test]
fn a_higher_queues_ticket_goes_ahead_of_an_earlier_one_of_a_lower_queue() {
    let spec = queued(&[queue((-10, -1)), queue((-20, -11))]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let lower = held(tickets.admit(&asked(-11, 1), spec.pool(), &spec, now));
    let upper = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    one_more(&tickets, &spec, now);
    assert_eq!(stands(&tickets, upper), Some(Wait::Now));
    assert_eq!(stands(&tickets, lower), None, "its queue stands under");
}

#[test]
fn an_arrival_passes_no_ticket_of_its_queue_by_a_higher_band() {
    let spec = queued(&[queue((-10, -1)), queue((-20, -11))]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waiting = held(tickets.admit(&asked(-20, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    let same = tickets.admit(&asked(-11, 2), spec.pool(), &spec, now);
    assert!(matches!(same, Admitted::Held { .. }), "{same:?}");
    let higher = tickets.admit(&asked(-10, 3), spec.pool(), &spec, now);
    assert_eq!(
        higher,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: true,
        }
    );
    assert_eq!(stands(&tickets, waiting), None);
}

#[test]
fn a_tickets_end_is_counted_by_the_band_its_request_stated() {
    let spec = queued(&[queue((-10, -1))]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-7, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-3, 2), spec.pool(), &spec, now));
    tickets.give_up(first, &spec, now);
    tickets.give_up(second, &spec, now);
    let bands: Vec<i32> = ended(spec.pool()).iter().map(|told| told.0).collect();
    assert_eq!(bands, [-7, -3]);
}

#[test]
fn a_pushed_document_files_a_waiting_ticket_under_its_requests_new_queue() {
    let spec = queued(&[queue((-10, -1))]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-8, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-3, 2), spec.pool(), &spec, now));

    let later = queued(&[queue((-5, -1)), queue((-10, -6))]).later();
    tickets.pushing().applied(&later, now);
    assert_eq!(stands(&tickets, low), None, "it waits on");
    assert_eq!(stands(&tickets, high), None, "it waits on");
    one_more(&tickets, &later, now);
    assert_eq!(
        stands(&tickets, high),
        Some(Wait::Now),
        "of the upper queue now"
    );
    assert_eq!(stands(&tickets, low), None);
    one_more(&tickets, &later, now);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert!(!later.pool().waits.get(), "the order is empty");
}

#[test]
fn a_pushed_document_that_joins_two_queues_files_their_tickets_by_arrival() {
    let spec = queued(&[queue((-5, -1)), queue((-10, -6))]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-8, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-3, 2), spec.pool(), &spec, now));

    let later = queued(&[queue((-10, -1))]).later();
    tickets.pushing().applied(&later, now);
    one_more(&tickets, &later, now);
    assert_eq!(
        stands(&tickets, low),
        Some(Wait::Now),
        "the earlier arrival"
    );
    assert_eq!(stands(&tickets, high), None);
}

fn told_to_ask(tickets: &Tickets, spec: &Spec, now: Instant, id: u64) {
    spec.pool().unlisted.set(true);
    tickets.sweep(spec, now);
    assert_eq!(stands(tickets, id), Some(Wait::Now), "it is to ask");
}

#[test]
fn a_ticket_whose_request_asks_the_next_list_keeps_its_place_under_both_caps() {
    let by_entry = queued(&[queue((-20, -1))]);
    let mut by_entry_alone = queued(&[queue((-20, -1))]);
    let pools = by_entry_alone.0.values_mut();
    pools.for_each(|pool| pool.terms.queue_size = 64);
    for spec in [Spec::of(0), by_entry, by_entry_alone] {
        let (tickets, now) = (Tickets::default(), Instant::now());
        let waits = |seed| held(tickets.admit(&asked(-20, seed), spec.pool(), &spec, now));
        let ids = [1, 2, 3].map(waits);
        spec.pool().unlisted.set(true);
        tickets.sweep(&spec, now);
        let fourth = tickets.admit(&asked(-20, 4), spec.pool(), &spec, now);
        assert!(matches!(fourth, Admitted::Full { .. }), "{fourth:?}");
        assert!(ids.iter().all(|&id| tickets.file.lock().still_waiting(id)));
    }
}

#[test]
fn a_push_files_a_ticket_whose_request_asks_the_next_list_under_its_new_queue() {
    let split = [queue((-10, -1)), queue((-20, -11))];
    let joined = [queue((-20, -1))];
    let pushes = [
        // The one behind the push states a higher band, of a queue of its own.
        (&joined[..], &split[..], -1, [false, true]),
        // It states the same band, and came later.
        (&split[..], &joined[..], -20, [true, false]),
    ];
    for (before, after, band, first) in pushes {
        let (before, after) = (queued(before), queued(after).later());
        let (tickets, now) = (Tickets::default(), Instant::now());
        let asks = held(tickets.admit(&asked(-20, 1), before.pool(), &before, now));
        told_to_ask(&tickets, &before, now, asks);
        tickets.pushing().applied(&after, now);
        let other = held(tickets.admit(&asked(band, 2), after.pool(), &after, now));
        let back = Asked {
            ticket: Some(asks),
            ..asked(-20, 1)
        };
        let again = tickets.admit(&back, after.pool(), &after, now);
        assert_eq!(held(again), asks);
        one_more(&tickets, &after, now);
        let turned = [asks, other].map(|id| stands(&tickets, id) == Some(Wait::Now));
        assert_eq!(turned, first, "the other states {band}");
    }
}

#[test]
fn a_request_that_asks_the_next_list_behind_a_push_waits_under_its_new_queues_percent() {
    let half = BandTerms {
        limit_percent: 50,
        ..queue((-20, -11))
    };
    let before = queued(&[queue((-20, -1))]);
    let after = queued(&[queue((-10, -1)), half]).later();
    let (tickets, now) = (Tickets::default(), Instant::now());
    let asks = held(tickets.admit(&asked(-20, 1), before.pool(), &before, now));
    told_to_ask(&tickets, &before, now, asks);
    tickets.pushing().applied(&after, now);

    after.pool().free.set(2);
    after.pool().booked.set(1);
    wake(&tickets, ADMISSION, MODEL, after.pool(), now);
    let back = Asked {
        ticket: Some(asks),
        ..asked(-20, 1)
    };
    let answer = tickets.admit(&back, after.pool(), &after, now);
    assert_eq!(held(answer), asks, "one of two is half");
}

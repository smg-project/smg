//! A queue in the file of tickets. A request's own number picks its queue
//! and plays no part inside it. The tickets of a `fifo` queue stand by their
//! arrival, whatever bands their requests state. Each ticket's end is
//! counted by the band its request stated. A later document that moves its
//! queues files each waiting ticket under the queue that it gives the
//! ticket's request.

use super::*;
use crate::engine::framework::admission::BandTerms;

/// One queue: the bands from `bands.0` to `bands.1`, a cap of three
/// tickets and a longest wait of ten seconds. It reserves nothing, does
/// not age and is `fifo`.
fn queue(bands: (i32, i32)) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 0,
        queue_size: 3,
        queue_order: QueueOrder::Fifo,
        reserved_share: 0.0,
    }
}

/// A document whose one room has no free place and states `queues`.
fn queued(queues: &[BandTerms]) -> Spec {
    let pool = Pool {
        entries: BandEntries::of(queues.iter().copied()),
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// Opens one place more in the room of `spec` and wakes the order on it.
fn one_more(tickets: &Tickets, spec: &Spec, now: Instant) {
    let pool = spec.pool();
    pool.free.set(pool.free.get() + 1);
    wake(tickets, ADMISSION, MODEL, pool, now);
}

/// The tickets of a `fifo` queue take their turns by arrival. The first
/// request states the queue's lowest band and the two behind it state
/// higher ones.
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

/// The higher queue goes first. Its request states the lowest priority
/// the queue holds, while the earlier request states the highest priority
/// of the lower queue.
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

/// A new arrival passes no waiting ticket of its queue, even if it fits
/// and states a higher priority than the waiting request. An arrival in
/// a higher queue passes where it fits.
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
            booked: Some((PART, 1))
        }
    );
    assert_eq!(stands(&tickets, waiting), None);
}

/// A ticket's end is counted by the band its request stated, and not by
/// its queue's own priority: a count keeps a request's own number.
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

/// A later document may move its queues. A ticket that waits is then filed
/// under the queue that the later document gives the band its request
/// stated, and stands there by its arrival. Here two tickets of one queue
/// stand by arrival. The later document splits their requests between two
/// queues, so the second ticket goes first in the upper queue.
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

/// A later document that joins two queues files their tickets in the one
/// queue by arrival. The ticket from the lower queue, filed first, goes ahead
/// of the one that stood in the upper queue.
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

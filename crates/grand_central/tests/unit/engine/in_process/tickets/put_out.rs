//! An arrival that may put a placed request out, in the file of tickets:
//! where the look behind its ticket's filing has the room put one out, and
//! what its ticket tells the room where its request takes the turn up.

use super::*;
use crate::engine::framework::admission::BandTerms;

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

/// An arrival whose look comes behind a later document's push asks nobody.
/// The entries lent to it are the earlier document's, and the push may
/// have filed the tickets under other queues: a range of those entries
/// would miss a starved ticket. An arrival that a later document lends
/// ahead of its own push asks nobody either.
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

    // Ahead of its own document's push: the file stands under `after`.
    let last = full(BandEntries::NONE).later().later();
    let ahead = sought(&tickets, &asked(-10, 2), &last, now);
    assert!(seekers(&last).is_empty(), "its document is not in force");
    assert_eq!(stands(&tickets, ahead), None, "it waits all the same");
}

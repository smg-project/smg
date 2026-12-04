//! The read the limits' step makes of a ticket, ahead of the hold: it says
//! a turn exactly where the file passes a request on one.

use super::*;

/// A ticket reads turned for a request of its own model and pools, behind
/// its turn, and for no other: one whose turn has not come, one of another
/// model or of other pools, and a number the file never issued are no
/// turn. The read takes nothing. The file then answers as the read said:
/// it passes the ticket's own request on the turn's booking, and the
/// ticket is on file no more.
#[test]
fn a_ticket_reads_turned_exactly_where_the_file_passes_its_request() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let reads = |model: &str, pools: u8| tickets.turned_for(id, model, pools);
    assert!(!reads(MODEL, 1), "its turn has not come");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(reads(MODEL, 1), "its own turn");
    assert!(reads(MODEL, 1), "the read takes nothing");
    assert!(!reads("model-b", 1), "another model");
    assert!(!reads(MODEL, 3), "other pools");
    let never = tickets.turned_for(id + 1, MODEL, 1);
    assert!(!never, "a number the file never issued");

    let own = Asked {
        ticket: Some(id),
        ..asked(-100, 1)
    };
    let passed = tickets.admit(&own, spec.pool(), &spec, now);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert!(!reads(MODEL, 1), "the ticket left the file");
}

/// The read asks no admission's name, as the file's pass asks none. A
/// request that hands its turned ticket back under another admission's
/// name, behind an apply that names its admission otherwise, reads its
/// turn, and the file passes it.
#[test]
fn a_turn_is_read_whichever_admission_its_request_is_named_for() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(tickets.turned_for(id, MODEL, 1), "by its model and pools");

    let renamed = Asked {
        ticket: Some(id),
        admission: "renamed",
        ..asked(-100, 1)
    };
    let passed = tickets.admit(&renamed, spec.pool(), &spec, now);
    assert!(
        matches!(passed, Admitted::Passed { .. }),
        "the file passes the turn: {passed:?}"
    );
}

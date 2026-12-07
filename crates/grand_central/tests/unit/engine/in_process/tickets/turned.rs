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

/// The read of a ticket that a controller's ask states says the request's
/// own exactly where the file answers the ask by the ticket: while it
/// waits under the request's admission, where the file answers it again,
/// and behind its turn, under any admission's name. A ticket that waits
/// under another admission is none of the request's, and neither is one
/// that another gateway holds, waiting or turned.
#[test]
fn a_gateways_ticket_reads_as_its_requests_own_waiting_and_turned() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let (north, south) = (GatewayId(7), GatewayId(8));
    let theirs = Asked {
        gateway: north,
        ..asked(-100, 1)
    };
    let id = held(tickets.admit(&theirs, spec.pool(), &spec, now));
    let reads =
        |gateway: GatewayId, admission: &str| tickets.own_for(id, gateway, admission, MODEL, 1);
    assert!(reads(north, ADMISSION), "it waits under its admission");
    assert!(!reads(north, "renamed"), "it waits under another one");
    assert!(!reads(south, ADMISSION), "another gateway, while it waits");
    let again = Asked {
        ticket: Some(id),
        ..theirs
    };
    let answered = tickets.admit(&again, spec.pool(), &spec, now);
    assert_eq!(held(answered), id, "the file answers the ticket again");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(reads(north, ADMISSION), "its own turn");
    assert!(reads(north, "renamed"), "a turn asks no admission's name");
    assert!(!reads(south, ADMISSION), "another gateway, behind its turn");
    let other = tickets.own_for(id, north, ADMISSION, "model-b", 1);
    assert!(!other, "another model");
    let wider = tickets.own_for(id, north, ADMISSION, MODEL, 3);
    assert!(!wider, "other pools");
}

/// A ticket keeps the tokens that the limits charged its request as
/// cached, said behind its issue, and the read of its turn hands them with
/// the number of the document that issued it. That read says a turn
/// exactly where the plain read does. A number the file never issued is
/// said nothing, and keeps nothing.
#[test]
fn a_ticket_keeps_what_its_request_was_charged_as_cached_for_its_turn() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    tickets.charged_cached(id, 4_096);
    tickets.charged_cached(id + 1, 7);
    let reads = |model: &str, pools: u8| tickets.turned_charged(id, model, pools);
    assert_eq!(reads(MODEL, 1), None, "its turn has not come");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let under = tickets.turned_under(id, MODEL, 1).expect("its own turn");
    assert_eq!(reads(MODEL, 1), Some((under, 4_096)));
    assert_eq!(reads("model-b", 1), None, "another model");
    assert_eq!(reads(MODEL, 3), None, "other pools");
    assert_eq!(tickets.turned_charged(id + 1, MODEL, 1), None);
}

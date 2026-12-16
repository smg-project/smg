//! The tickets a replica issued in an earlier lead, in its file at its
//! next lead: one its gateway asks again keeps its place, and one nobody
//! asks again stands ahead of a held request that did.

use super::*;

const NORTH: GatewayId = GatewayId(7);
const SOUTH: GatewayId = GatewayId(8);

/// A held request of `gateway` under the controller's term `term`.
fn under(term: u64, gateway: GatewayId, seed: u64) -> Asked<'static> {
    Asked {
        minted_under: term << LeaseId::MINTED_UNDER,
        gateway,
        ..asked(-100, seed)
    }
}

/// A ticket the replica issued under term 1, asked again under term 3,
/// is answered the same number and goes ahead of an arrival of term 3.
#[test]
fn a_ticket_of_an_earlier_lead_asked_again_keeps_its_place() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));

    let arrival = held(tickets.admit(&under(3, SOUTH, 2), spec.pool(), &spec, now));
    let again = Asked {
        ticket: Some(first),
        ..under(3, NORTH, 1)
    };
    assert_eq!(held(tickets.admit(&again, spec.pool(), &spec, now)), first);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, arrival), None);
}

/// The replica issued a ticket under term 1 whose request another leader
/// then served, so its gateway never asks again. Under term 3 a gateway
/// asks with the ticket of term 2: the first turn is that request's.
#[test]
#[ignore = "finding: an unasked ticket of a replica's earlier lead takes the turn of a request that asked"]
fn a_ticket_of_an_earlier_lead_nobody_asks_again_takes_no_turn_ahead_of_one_that_asked() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let unasked = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));

    let kept = (2 << LeaseId::MINTED_UNDER) | 9;
    let stated = Asked {
        ticket: Some(kept),
        ..under(3, SOUTH, 2)
    };
    assert_eq!(held(tickets.admit(&stated, spec.pool(), &spec, now)), kept);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        (stands(&tickets, kept), stands(&tickets, unasked)),
        (Some(Wait::Now), None),
        "the turn went to the ticket nobody asked again"
    );
}

/// What happens to a request's ticket between its limits' step and its filing.
#[derive(Clone, Copy)]
enum Between {
    Nothing,
    Swept,
    SweptBeforeTheLookup,
    SweptAndItsNumberFiledBySouth,
    SweptUnderALaterSpec,
}

/// Whether a request's ticket gives back at its turn under term 3 depends on the spec and term
/// that charged the request, whatever leaves the file between its lookup and its filing.
#[test]
fn a_ticket_gives_back_only_where_its_request_was_charged_whatever_leaves_between() {
    let cases: [(&str, u64, Between, bool); 6] = [
        ("term 1's ticket still held", 1, Between::Nothing, false),
        (
            "term 1's ticket swept after the lookup",
            1,
            Between::Swept,
            false,
        ),
        (
            "term 1's number then filed by another gateway",
            1,
            Between::SweptAndItsNumberFiledBySouth,
            false,
        ),
        (
            "term 1's ticket swept before the lookup",
            1,
            Between::SweptBeforeTheLookup,
            true,
        ),
        (
            "term 3's ticket swept after the lookup",
            3,
            Between::Swept,
            true,
        ),
        (
            "term 3's ticket swept, then a later spec",
            3,
            Between::SweptUnderALaterSpec,
            false,
        ),
    ];
    for (case, term, between, gives_back) in cases {
        let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
        let first = held(tickets.admit(&under(term, NORTH, 1), spec.pool(), &spec, now));
        let later = now + TERMS.queue_timeout + DISPATCH_TTL;
        let again = Asked {
            ticket: Some(first),
            ..under(3, NORTH, 1)
        };
        let own = |id| tickets.own_under(id, NORTH, ADMISSION, MODEL, 1);
        if matches!(between, Between::SweptBeforeTheLookup) {
            // The lookup that found the ticket is this thread's last; a miss must forget it.
            assert!(own(first).is_some(), "{case}");
            tickets.sweep(&spec, later);
        }
        assert_eq!(
            own(first).is_some(),
            !matches!(between, Between::SweptBeforeTheLookup),
            "{case}"
        );
        let spec = match between {
            Between::Nothing | Between::SweptBeforeTheLookup => spec,
            Between::Swept | Between::SweptAndItsNumberFiledBySouth => {
                tickets.sweep(&spec, later);
                spec
            }
            Between::SweptUnderALaterSpec => {
                tickets.sweep(&spec, later);
                spec.later()
            }
        };
        if matches!(between, Between::SweptAndItsNumberFiledBySouth) {
            let south = Asked {
                ticket: Some(first),
                ..under(3, SOUTH, 2)
            };
            assert_eq!(
                held(tickets.admit(&south, spec.pool(), &spec, later)),
                first
            );
        }
        let filed = held(tickets.admit(&again, spec.pool(), &spec, later));
        let (charged_under, filed_under) = own(filed).expect(case);
        let gives = charged_under == spec.number() && filed_under == again.minted_under;
        assert_eq!(gives, gives_back, "{case}");
    }
}

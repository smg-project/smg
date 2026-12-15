//! The tickets a replica issued in an earlier lead leave their orders at its
//! next lead: one its gateway asks again keeps its place and its charge, and one nobody
//! asks again stands ahead of no request that did nor fills the hold.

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

/// The controller's word of a take of the lead under `term`.
fn led(term: u64) -> u64 {
    term << LeaseId::MINTED_UNDER
}

/// A ticket the replica issued under term 1, asked again under term 3,
/// is answered the same number and goes ahead of an arrival of term 3.
#[test]
fn a_ticket_of_an_earlier_lead_asked_again_keeps_its_place() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3)));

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
fn a_ticket_of_an_earlier_lead_nobody_asks_again_takes_no_turn_ahead_of_one_that_asked() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let unasked = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3)));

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

/// Three tickets of term 1 filled the hold: under term 3 it takes three
/// arrivals, and none is refused as full.
#[test]
fn a_hold_an_earlier_lead_filled_takes_the_next_leads_arrivals() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    for seed in 1..=3 {
        held(tickets.admit(&under(1, NORTH, seed), spec.pool(), &spec, now));
    }
    let fourth = tickets.admit(&under(1, NORTH, 0), spec.pool(), &spec, now);
    assert!(
        matches!(fourth, Admitted::Full { .. }),
        "the hold is full before the take: {fourth:?}"
    );
    assert!(tickets.lead_taken(&spec, led(3)));

    for seed in 4..=6 {
        held(tickets.admit(&under(3, SOUTH, seed), spec.pool(), &spec, now));
    }
}

/// A dropped ticket is still on file, and its request, asked again by its own gateway with its
/// number, is charged no second time.
#[test]
fn a_ticket_of_an_earlier_lead_asked_again_is_not_charged_again() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let asked = Asked {
        held_blocks: 5,
        ..under(1, NORTH, 1)
    };
    let id = held(tickets.admit(&asked, spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3)));

    assert_eq!(
        tickets.own_under(id, NORTH, ADMISSION, MODEL, 1),
        Some(spec.number())
    );
    assert_eq!(tickets.held_blocks(id, NORTH, MODEL), Some(5));
}

/// A dropped ticket is its own gateway's, for its model and plan: any other asker is a new
/// arrival, and so is a number the take did not drop.
#[test]
fn a_dropped_ticket_is_charged_for_its_own_gateway_only() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3)));

    assert!(!tickets.own_for(id, SOUTH, ADMISSION, MODEL, 1));
    assert!(!tickets.own_for(id, NORTH, ADMISSION, "model-b", 1));
    assert!(!tickets.own_for(id, NORTH, ADMISSION, MODEL, 2));
    assert!(!tickets.own_for(id, NORTH, "other", MODEL, 1));
    assert!(!tickets.own_for(id + 1, NORTH, ADMISSION, MODEL, 1));
    assert_eq!(tickets.held_blocks(id, SOUTH, MODEL), None);
}

/// A dropped ticket stays dropped through the next take, and ends when its wait and a lease's
/// dispatch deadline have passed.
#[test]
fn a_dropped_ticket_stays_through_the_next_take_until_the_sweep_ends_it() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3)));
    let second = held(tickets.admit(&under(3, NORTH, 2), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(5)));

    assert!(tickets.own_for(first, NORTH, ADMISSION, MODEL, 1));
    assert!(tickets.own_for(second, NORTH, ADMISSION, MODEL, 1));

    tickets.sweep(&spec, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert!(!tickets.own_for(first, NORTH, ADMISSION, MODEL, 1));
    assert!(!tickets.own_for(second, NORTH, ADMISSION, MODEL, 1));
}

/// A request asked again files under the spec that charged it, so its turn gives back to that
/// spec's limits and to no other.
#[test]
fn a_ticket_of_an_earlier_lead_asked_again_files_under_the_spec_that_charged_it() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3)));

    let later = Spec::of(0).later();
    let again = Asked {
        ticket: Some(first),
        ..under(3, NORTH, 1)
    };
    assert_eq!(
        held(tickets.admit(&again, later.pool(), &later, now)),
        first
    );
    assert_eq!(
        tickets.own_under(first, NORTH, ADMISSION, MODEL, 1),
        Some(spec.number())
    );

    tickets.give_up(first, &later, now);
    assert_eq!(tickets.own_under(first, NORTH, ADMISSION, MODEL, 1), None);
}

/// A dropped ticket ends as any ticket does: by its gateway's give-up, its gateway's release,
/// or the sweep. A foreign asker that states its number ends nothing and hides nothing.
#[cfg(feature = "controller")]
#[test]
fn a_dropped_ticket_ends_by_every_end_a_ticket_has() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let ticket = |seed| held(tickets.admit(&under(1, NORTH, seed), spec.pool(), &spec, now));
    let (by_give_up, by_release) = (ticket(1), ticket(2));
    assert!(tickets.lead_taken(&spec, led(3)));

    let foreign = Asked {
        ticket: Some(by_give_up),
        ..under(3, SOUTH, 3)
    };
    held(tickets.admit(&foreign, spec.pool(), &spec, now));
    assert!(tickets.own_for(by_give_up, NORTH, ADMISSION, MODEL, 1));

    assert!(tickets.give_up_of(NORTH, by_give_up, &spec, now));
    assert!(!tickets.own_for(by_give_up, NORTH, ADMISSION, MODEL, 1));
    assert!(tickets.own_for(by_release, NORTH, ADMISSION, MODEL, 1));
    assert!(tickets.let_go(NORTH, &spec, now));
    assert!(!tickets.own_for(by_release, NORTH, ADMISSION, MODEL, 1));
}

/// A request asked again with a dropped ticket's number is a new arrival that keeps its number:
/// the file answers it, and gives it its turn, as on a replica that never led.
#[test]
fn a_request_asked_again_after_a_take_is_answered_as_on_a_replica_that_never_led() {
    let rows = [
        (-100, None),
        (0, None),
        (-100, Some(Duration::from_secs(2))),
    ];
    for (band, wait_left) in rows {
        let (led_before, never_led, now) = (Tickets::default(), Tickets::default(), Instant::now());
        let (before, never) = (Spec::of(0), Spec::of(0));
        let first = held(led_before.admit(&under(1, NORTH, 1), before.pool(), &before, now));
        assert!(led_before.lead_taken(&before, led(3)));
        assert!(never_led.lead_taken(&never, led(3)));

        let again = Asked {
            ticket: Some(first),
            band,
            wait_left,
            ..under(3, NORTH, 1)
        };
        let answers = [(&led_before, &before), (&never_led, &never)].map(|(tickets, spec)| {
            let answer = tickets.admit(&again, spec.pool(), spec, now);
            spec.pool().free.set(1);
            wake(tickets, ADMISSION, MODEL, spec.pool(), now);
            (answer, stands(tickets, first))
        });
        assert_eq!(
            answers[0], answers[1],
            "band {band}, wait left {wait_left:?}"
        );
    }
}

/// A decision still running under term 2 when the take of term 3 happens files no ticket,
/// whether it states an older number or none.
#[test]
fn a_decision_of_an_older_term_files_no_ticket_after_a_take() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    assert!(tickets.lead_taken(&spec, led(3)));

    let stated = Asked {
        ticket: Some((1 << LeaseId::MINTED_UNDER) | 9),
        ..under(2, NORTH, 1)
    };
    for asked in [under(2, NORTH, 2), stated] {
        let answer = tickets.admit(&asked, spec.pool(), &spec, now);
        assert!(
            matches!(answer, Admitted::Passed { booked: None }),
            "{answer:?}"
        );
    }
    held(tickets.admit(&under(3, NORTH, 3), spec.pool(), &spec, now));
}

/// A dropped ticket's end is counted where its request ends, not by the take.
#[test]
fn a_take_of_the_lead_counts_no_end_of_the_tickets_it_drops() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3)));

    assert!(ended(spec.pool()).is_empty());
}

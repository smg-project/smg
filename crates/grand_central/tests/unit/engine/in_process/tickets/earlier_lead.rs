//! The tickets a replica issued in an earlier lead leave its file at its
//! next lead: one its gateway asks again keeps its place, and one nobody
//! asks again stands ahead of no request that did nor fills the hold.

use super::{
    aged::{ageing, entry, AGE},
    *,
};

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
    assert!(tickets.lead_taken(&spec, now));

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
    assert!(tickets.lead_taken(&spec, now));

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
    assert!(tickets.lead_taken(&spec, now));

    for seed in 4..=6 {
        held(tickets.admit(&under(3, SOUTH, seed), spec.pool(), &spec, now));
    }
}

/// The take drops the ticket whole: its request, asked again, is a new arrival to the limits'
/// step, which charges it as it charges any request whose ticket is not on file.
#[test]
fn a_ticket_of_an_earlier_lead_is_not_on_file_after_the_take() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.own_for(id, NORTH, ADMISSION, MODEL, 1));
    assert!(tickets.lead_taken(&spec, now));

    assert!(tickets.waiter(id).is_none());
    assert!(!tickets.own_for(id, NORTH, ADMISSION, MODEL, 1));
    assert_eq!(tickets.held_blocks(id, NORTH, MODEL), None);
}

/// A dropped ticket's end is counted where its request ends, not by the take.
#[test]
fn a_take_of_the_lead_counts_no_end_of_the_tickets_it_drops() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, now));

    assert!(ended(spec.pool()).is_empty());
}

/// A starved ticket the drain grants when the ticket ahead of it leaves is dropped too, and
/// counts nothing either.
#[test]
fn a_take_of_the_lead_counts_no_end_of_a_starved_ticket_it_grants_on_the_way() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    for seed in 1..=2 {
        held(tickets.admit(&under(1, NORTH, seed), spec.pool(), &spec, now));
    }
    spec.pool().free.set(1);

    assert!(tickets.lead_taken(&spec, now + AGE));
    assert!(ended(spec.pool()).is_empty());
}

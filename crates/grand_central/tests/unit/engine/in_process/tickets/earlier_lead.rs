//! The tickets a replica issued in an earlier lead leave their orders at its
//! next lead: one its gateway asks again keeps its place and its charge, and one nobody
//! asks again stands ahead of no request that did nor fills the hold.

use super::*;
use crate::{document::spec::QueuePreemptible, engine::framework::admission::BandTerms};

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
    assert!(tickets.lead_taken(&spec, led(3), now));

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
    assert!(tickets.lead_taken(&spec, led(3), now));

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
    Taken,
    TakenBeforeTheLookup,
    TakenAndSweptAfterTheLookup,
    /// Its binding counts no tokens, so its step looks no ticket up.
    TakenAndNotLookedUp,
}

/// Whether a request's ticket gives back at its turn under term 3 depends on the spec and term
/// that charged the request, whatever leaves the file between its lookup and its filing.
#[test]
fn a_ticket_gives_back_only_where_its_request_was_charged_whatever_leaves_between() {
    let cases: [(&str, u64, Between, bool); 10] = [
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
        (
            "term 1's ticket dropped at a take after the lookup",
            1,
            Between::Taken,
            false,
        ),
        (
            "term 1's ticket dropped at a take before the lookup",
            1,
            Between::TakenBeforeTheLookup,
            false,
        ),
        (
            "term 1's dropped ticket swept after the lookup",
            1,
            Between::TakenAndSweptAfterTheLookup,
            false,
        ),
        (
            "term 1's dropped ticket, its request not looked up",
            1,
            Between::TakenAndNotLookedUp,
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
        // The thread's last lookup is another request's.
        assert_eq!(own(first + 1), None, "{case}");
        match between {
            Between::SweptBeforeTheLookup => {
                // The lookup that found the ticket is this thread's last; a miss must forget it.
                assert!(own(first).is_some(), "{case}");
                tickets.sweep(&spec, later);
                assert_eq!(own(first), None, "{case}");
            }
            Between::TakenBeforeTheLookup | Between::TakenAndSweptAfterTheLookup => {
                assert!(tickets.lead_taken(&spec, led(3), now), "{case}");
                assert!(own(first).is_some(), "{case}");
            }
            Between::TakenAndNotLookedUp => {
                assert!(tickets.lead_taken(&spec, led(3), now), "{case}");
            }
            _ => assert!(own(first).is_some(), "{case}"),
        }
        let spec = match between {
            Between::Swept
            | Between::SweptAndItsNumberFiledBySouth
            | Between::TakenAndSweptAfterTheLookup => {
                tickets.sweep(&spec, later);
                spec
            }
            Between::SweptUnderALaterSpec => {
                tickets.sweep(&spec, later);
                spec.later()
            }
            Between::Taken => {
                assert!(tickets.lead_taken(&spec, led(3), now), "{case}");
                spec
            }
            _ => spec,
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
    assert!(tickets.lead_taken(&spec, led(3), now));

    for seed in 4..=6 {
        held(tickets.admit(&under(3, SOUTH, seed), spec.pool(), &spec, now));
    }
}

/// A dropped ticket is off the file, and its request, asked again by its own gateway with its
/// number, is charged no second time.
#[test]
fn a_ticket_of_an_earlier_lead_asked_again_is_not_charged_again() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert_eq!(
        tickets.own_under(id, NORTH, ADMISSION, MODEL, 1),
        Some((spec.number(), led(1)))
    );
}

/// A dropped ticket is its own gateway's, for its model and plan: any other asker is a new
/// arrival, and so is a number the take did not drop.
#[test]
fn a_dropped_ticket_is_charged_for_its_own_gateway_only() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert!(!tickets.own_for(id, SOUTH, ADMISSION, MODEL, 1));
    assert!(!tickets.own_for(id, NORTH, ADMISSION, "model-b", 1));
    assert!(!tickets.own_for(id, NORTH, ADMISSION, MODEL, 2));
    assert!(!tickets.own_for(id, NORTH, "other", MODEL, 1));
    assert!(!tickets.own_for(id + 1, NORTH, ADMISSION, MODEL, 1));
}

/// A charge outlives a take that finds no ticket, as a take the log rejects: it goes only once
/// the sweep would have ended its ticket.
#[test]
fn a_charge_a_take_kept_stays_through_the_next_take_until_its_ticket_would_have_ended() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));
    assert!(tickets.lead_taken(&spec, led(5), now));
    assert!(tickets.own_for(first, NORTH, ADMISSION, MODEL, 1));

    let ended = now + TERMS.queue_timeout + DISPATCH_TTL;
    assert!(tickets.lead_taken(&spec, led(7), ended));
    assert!(!tickets.own_for(first, NORTH, ADMISSION, MODEL, 1));
}

/// A request answered again after a take is charged no more by later asks, whatever the answer:
/// here it is passed at once.
#[test]
fn a_request_answered_again_after_a_take_is_no_longer_charged_here() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    spec.pool().unstaffed.set(true);
    let again = Asked {
        ticket: Some(first),
        ..under(3, NORTH, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, now);
    assert!(matches!(answer, Admitted::Arrived { .. }), "{answer:?}");
    assert!(!tickets.own_for(first, NORTH, ADMISSION, MODEL, 1));
}

/// A dropped ticket's count of held blocks stays its request's, for its gateway only.
#[test]
fn a_dropped_ticket_keeps_its_count_of_held_blocks_for_its_gateway_only() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let asked = Asked {
        held_blocks: 5,
        ..under(1, NORTH, 1)
    };
    let id = held(tickets.admit(&asked, spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert_eq!(tickets.held_blocks(id, NORTH, MODEL), Some(5));
    assert_eq!(tickets.held_blocks(id, SOUTH, MODEL), None);
    assert_eq!(tickets.held_blocks(id, NORTH, "model-b"), None);
}

/// A turn granted before the take, a booking on the room, goes back with its ticket, and its
/// request, asked again, is charged no second time under any admission.
#[test]
fn a_turn_granted_before_a_take_gives_its_booking_back() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().booked.get(), 1, "the turn books at once");

    assert!(tickets.lead_taken(&spec, led(3), now));
    assert_eq!(spec.pool().booked.get(), 0, "the booking went back");
    assert!(tickets.own_for(id, NORTH, "other", MODEL, 1));
}

/// A request asked again files under the spec that charged it, so its turn gives back to that
/// spec's limits and to no other.
#[test]
fn a_ticket_of_an_earlier_lead_asked_again_files_under_the_spec_that_charged_it() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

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
        tickets
            .own_under(first, NORTH, ADMISSION, MODEL, 1)
            .map(|(number, _)| number),
        Some(spec.number())
    );

    tickets.give_up(first, &later, now);
    assert_eq!(tickets.own_under(first, NORTH, ADMISSION, MODEL, 1), None);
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
        assert!(led_before.lead_taken(&before, led(3), now));
        assert!(never_led.lead_taken(&never, led(3), now));

        let again = Asked {
            ticket: Some(first),
            band,
            wait_left,
            ..under(3, NORTH, 1)
        };
        let answers = [(&led_before, &before), (&never_led, &never)].map(|(tickets, spec)| {
            // Whether the hold counts the request held is its own case below.
            let answer = match tickets.admit(&again, spec.pool(), spec, now) {
                Admitted::Held {
                    id,
                    max_wait_micros,
                    ..
                } => Admitted::Held {
                    id,
                    max_wait_micros,
                    filed: true,
                },
                other => other,
            };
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

/// A request asked again after a take is not counted held again: this replica counted it at its first ask.
#[test]
fn a_request_asked_again_after_a_take_is_not_counted_held_again() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    let again = Asked {
        ticket: Some(first),
        ..under(3, NORTH, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, now);
    assert!(
        matches!(answer, Admitted::Held { id, filed: false, .. } if id == first),
        "{answer:?}"
    );
    let other = Asked {
        ticket: Some((2 << LeaseId::MINTED_UNDER) | 9),
        ..under(3, SOUTH, 2)
    };
    let answer = tickets.admit(&other, spec.pool(), &spec, now);
    assert!(
        matches!(answer, Admitted::Held { filed: true, .. }),
        "{answer:?}"
    );
}

/// A request asked again after a take that fits at once, or finds the hold full, is answered as
/// returned; so is no one stating a number another leader minted.
#[test]
fn a_request_asked_again_after_a_take_that_is_decided_at_once_is_answered_as_returned() {
    let other = (2 << LeaseId::MINTED_UNDER) | 9;
    for (stated, returned) in [(None, true), (Some(other), false)] {
        let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
        let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
        assert!(tickets.lead_taken(&spec, led(3), now));
        let again = Asked {
            ticket: Some(stated.unwrap_or(first)),
            ..under(3, NORTH, 1)
        };

        spec.pool().free.set(1);
        let fits = tickets.admit(&again, spec.pool(), &spec, now);
        assert!(
            matches!(fits, Admitted::Arrived { returned: r, .. } if r == returned),
            "{fits:?}"
        );
    }
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));
    for seed in 4..=6 {
        held(tickets.admit(&under(3, SOUTH, seed), spec.pool(), &spec, now));
    }
    let again = Asked {
        ticket: Some(first),
        ..under(3, NORTH, 1)
    };
    let full = tickets.admit(&again, spec.pool(), &spec, now);
    assert!(
        matches!(full, Admitted::Full { returned: true, .. }),
        "{full:?}"
    );
}

/// A decision still running under term 2 when the take of term 3 happens files no ticket,
/// whether it states an older number or none.
#[test]
fn a_decision_of_an_older_term_files_no_ticket_after_a_take() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    assert!(tickets.lead_taken(&spec, led(3), now));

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
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert!(ended(spec.pool()).is_empty());
}

/// A dropped ticket's charge ends when the sweep would have ended its ticket, whether the sweep
/// runs after the take or the take comes that late.
#[test]
fn a_charge_of_a_dropped_ticket_ends_when_the_sweep_would_have_ended_its_ticket() {
    let ended = |now: Instant| now + TERMS.queue_timeout + DISPATCH_TTL;
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));
    assert!(tickets.own_for(id, NORTH, ADMISSION, MODEL, 1));
    tickets.sweep(&spec, ended(now));
    assert!(!tickets.own_for(id, NORTH, ADMISSION, MODEL, 1));

    let (tickets, spec) = (Tickets::default(), Spec::of(0));
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), ended(now)));
    assert!(!tickets.own_for(id, NORTH, ADMISSION, MODEL, 1));
}

/// Another gateway stating a dropped ticket's number is a new arrival under a number of its own:
/// the number and the charge stay the first gateway's.
#[test]
fn a_gateway_stating_the_number_of_a_dropped_ticket_of_another_is_given_a_new_number() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    let stated = Asked {
        ticket: Some(id),
        ..under(3, SOUTH, 2)
    };
    assert_ne!(held(tickets.admit(&stated, spec.pool(), &spec, now)), id);
    assert!(tickets.own_for(id, NORTH, ADMISSION, MODEL, 1));
}

/// A request asked again keeps the count of held blocks its dropped ticket kept, though the ask
/// takes no estimate.
#[test]
fn a_ticket_of_an_earlier_lead_asked_again_keeps_its_count_of_held_blocks() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = Asked {
        held_blocks: 5,
        ..under(1, NORTH, 1)
    };
    let id = held(tickets.admit(&first, spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    let again = Asked {
        ticket: Some(id),
        ..under(3, NORTH, 1)
    };
    assert_eq!(held(tickets.admit(&again, spec.pool(), &spec, now)), id);
    assert_eq!(tickets.held_blocks(id, NORTH, MODEL), Some(5));
}

/// A take wakes no order: with every ticket going, no turn is looked for or booked.
#[test]
fn a_take_of_the_lead_looks_for_no_turn() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    for seed in 1..=3 {
        held(tickets.admit(&under(1, NORTH, seed), spec.pool(), &spec, now));
    }
    spec.pool().free.set(1);
    spec.pool().looks.set(0);
    spec.pool().loses.set(1);

    assert!(tickets.lead_taken(&spec, led(3), now));
    assert_eq!(spec.pool().looks.get(), 0);
    assert_eq!(spec.pool().loses.get(), 1, "no booking was tried");
}

/// What a request paid is no one's once its gateway gives the request up or lets go: a later ask
/// of that number is a new arrival, charged as one. Another gateway's release leaves it.
#[cfg(feature = "controller")]
#[test]
fn a_charge_of_a_dropped_ticket_goes_when_its_gateway_gives_it_up_or_lets_go() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let given_up = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    let kept = held(tickets.admit(&under(1, NORTH, 2), spec.pool(), &spec, now));
    let theirs = held(tickets.admit(&under(1, SOUTH, 3), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert!(tickets.give_up_of(SOUTH, given_up, TicketEnd::Client, &spec, now));
    assert!(tickets.own_for(given_up, NORTH, ADMISSION, MODEL, 1));
    assert!(tickets.give_up_of(NORTH, given_up, TicketEnd::Client, &spec, now));
    assert!(!tickets.own_for(given_up, NORTH, ADMISSION, MODEL, 1));

    assert!(tickets.let_go(NORTH, &spec, now));
    assert!(!tickets.own_for(kept, NORTH, ADMISSION, MODEL, 1));
    assert!(tickets.own_for(theirs, SOUTH, ADMISSION, MODEL, 1));
}

/// A dropped ticket ends once, whichever way its request goes on: its wait runs from its first
/// issue, or from its filing again where its request is held again.
#[cfg(feature = "controller")]
#[test]
fn a_ticket_a_take_drops_ends_once_by_how_its_request_goes_on() {
    type GoesOn = fn(&Tickets, &Spec, u64, Instant);
    type Case = (&'static str, GoesOn, Option<(TicketEnd, Duration)>);
    fn asks_again(tickets: &Tickets, spec: &Spec, id: u64, at: Instant) -> Admitted {
        let again = Asked {
            ticket: Some(id),
            ..under(3, NORTH, 1)
        };
        tickets.admit(&again, spec.pool(), spec, at)
    }
    let fits: GoesOn = |tickets, spec, id, at| {
        spec.pool().free.set(1);
        let answer = asks_again(tickets, spec, id, at);
        assert!(matches!(answer, Admitted::Arrived { .. }), "{answer:?}");
    };
    let finds_the_hold_full: GoesOn = |tickets, spec, id, at| {
        for seed in 4..=6 {
            held(tickets.admit(&under(3, SOUTH, seed), spec.pool(), spec, at));
        }
        let answer = asks_again(tickets, spec, id, at);
        assert!(matches!(answer, Admitted::Full { .. }), "{answer:?}");
    };
    let finds_the_hold_closed: GoesOn = |tickets, spec, id, at| {
        assert_eq!(tickets.close(spec, at), Some(0), "no ticket on file");
        let answer = asks_again(tickets, spec, id, at);
        assert!(matches!(answer, Admitted::Closed { .. }), "{answer:?}");
    };
    let held_again_then_given_up: GoesOn = |tickets, spec, id, at| {
        held(asks_again(tickets, spec, id, at));
        assert!(tickets.give_up_of(NORTH, id, TicketEnd::Client, spec, at));
    };
    let held_again_then_swept: GoesOn = |tickets, spec, id, at| {
        held(asks_again(tickets, spec, id, at));
        tickets.sweep(spec, at + TERMS.queue_timeout + DISPATCH_TTL);
    };
    let another_model: GoesOn = |tickets, spec, id, at| {
        let again = Asked {
            ticket: Some(id),
            model: "model-b",
            ..under(3, NORTH, 1)
        };
        held(tickets.admit(&again, spec.pool(), spec, at));
    };
    let given_up: GoesOn = |tickets, spec, id, at| {
        assert!(tickets.give_up_of(NORTH, id, TicketEnd::Client, spec, at));
    };
    let given_up_as_expired: GoesOn = |tickets, spec, id, at| {
        assert!(tickets.give_up_of(NORTH, id, TicketEnd::Waited, spec, at));
    };
    let given_up_as_expired_late: GoesOn = |tickets, spec, id, at| {
        let late = at + TERMS.queue_timeout;
        assert!(tickets.give_up_of(NORTH, id, TicketEnd::Waited, spec, late));
    };
    let let_go: GoesOn = |tickets, spec, _, at| {
        assert!(tickets.let_go(NORTH, spec, at));
    };
    let swept: GoesOn = |tickets, spec, _, at| {
        tickets.sweep(spec, at + TERMS.queue_timeout + DISPATCH_TTL);
    };
    let nothing: GoesOn = |_, _, _, _| {};
    let later = Duration::from_millis(30);
    let cases: [Case; 12] = [
        ("fits", fits, Some((TicketEnd::Turn, later))),
        (
            "full",
            finds_the_hold_full,
            Some((TicketEnd::Client, later)),
        ),
        (
            "closed",
            finds_the_hold_closed,
            Some((TicketEnd::Closed, later)),
        ),
        (
            "held again",
            held_again_then_given_up,
            Some((TicketEnd::Client, Duration::ZERO)),
        ),
        (
            "held again, swept",
            held_again_then_swept,
            Some((TicketEnd::Waited, TERMS.queue_timeout)),
        ),
        (
            "another model",
            another_model,
            Some((TicketEnd::Client, later)),
        ),
        ("given up", given_up, Some((TicketEnd::Client, later))),
        (
            "given up as expired",
            given_up_as_expired,
            Some((TicketEnd::Waited, later)),
        ),
        (
            "given up as expired, behind its deadline",
            given_up_as_expired_late,
            Some((TicketEnd::Waited, TERMS.queue_timeout)),
        ),
        ("let go", let_go, Some((TicketEnd::Client, later))),
        (
            "swept",
            swept,
            Some((TicketEnd::Waited, TERMS.queue_timeout)),
        ),
        ("no ask", nothing, None),
    ];
    for (case, goes_on, want) in cases {
        let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
        let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
        assert!(tickets.lead_taken(&spec, led(3), now));
        goes_on(&tickets, &spec, id, now + later);

        let named = by_name(&spec)
            .into_iter()
            .map(|(_, _, end, waited)| (end, waited));
        let on_file = ended(spec.pool())
            .into_iter()
            .map(|(_, end, waited)| (end, waited));
        let ends: Vec<_> = named.chain(on_file).collect();
        assert_eq!(ends, want.as_slice(), "{case}");
    }
}

/// A dropped ticket whose turn came before the take counts its wait to that turn, also where
/// its gateway gives it up as expired: its client was refused for a wait that ran out.
#[cfg(feature = "controller")]
#[test]
fn a_dropped_ticket_whose_turn_came_before_the_take_ends_expired_with_its_wait_to_the_turn() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    let turn = now + Duration::from_millis(20);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), turn);
    assert!(tickets.lead_taken(&spec, led(3), turn));

    let word = turn + Duration::from_secs(1);
    assert!(tickets.give_up_of(NORTH, id, TicketEnd::Waited, &spec, word));
    let named = by_name(&spec).into_iter();
    let ends: Vec<_> = named.map(|(.., end, waited)| (end, waited)).collect();
    assert_eq!(ends, [(TicketEnd::Waited, turn - now)]);
    assert!(
        ended(spec.pool()).is_empty(),
        "counted once, under its name"
    );
}

/// A turn that came starved before a take keeps its request off the eviction list and ends aged.
#[test]
fn a_turn_that_came_starved_before_a_take_keeps_its_request_starved() {
    let ages = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 3,
        queue_order: QueueOrder::Fifo,
        reserved_share: 0.0,
    };
    let pool = Pool {
        entries: BandEntries::of([ages]),
        ..Pool::with_room(0)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    let aged = now + Duration::from_millis(500);
    let higher = Asked {
        band: -10,
        ..under(1, SOUTH, 2)
    };
    tickets.admit(&higher, spec.pool(), &spec, aged);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert!(tickets.lead_taken(&spec, led(3), aged));

    spec.pool().free.set(10);
    let again = Asked {
        ticket: Some(low),
        ..under(3, NORTH, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, aged);
    assert_eq!(
        answer,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: true,
            listable: false,
        }
    );
    let ends: Vec<_> = by_name(&spec).into_iter().map(|(.., end, _)| end).collect();
    assert_eq!(ends, [TicketEnd::Aged]);
}

/// A later spec that holds a dropped ticket's admission no more counts its end, as it does a
/// ticket's on file, unless the sweep would have ended the ticket by then: its request asked
/// again is counted held as a new arrival.
#[cfg(feature = "controller")]
#[test]
fn a_dropped_ticket_whose_admission_a_later_spec_holds_no_more_ends_at_that_spec() {
    let past_its_end = TERMS.queue_timeout + DISPATCH_TTL;
    let cases = [
        (
            Duration::from_secs(2),
            TicketEnd::Turn,
            Duration::from_secs(2),
        ),
        (past_its_end, TicketEnd::Waited, TERMS.queue_timeout),
    ];
    for ((after, end, waited), asks_again) in
        cases.into_iter().flat_map(|c| [(c, false), (c, true)])
    {
        let (tickets, before, now) = (Tickets::default(), Spec::of(0), Instant::now());
        let id = held(tickets.admit(&under(1, NORTH, 1), before.pool(), &before, now));
        assert!(tickets.lead_taken(&before, led(3), now));
        let (gone, applied) = (Spec::default().later(), now + after);
        tickets.pushing().applied(&gone, applied);
        assert_eq!(by_name(&gone), [(ADMISSION.to_owned(), -100, end, waited)]);

        let back = Spec::of(0).later();
        if asks_again {
            let again = Asked {
                ticket: Some(id),
                ..under(3, NORTH, 1)
            };
            let answer = tickets.admit(&again, back.pool(), &back, applied);
            assert!(
                matches!(answer, Admitted::Held { filed: true, .. }),
                "{answer:?}"
            );
        } else {
            assert!(tickets.give_up_of(NORTH, id, TicketEnd::Client, &back, applied));
            assert!(by_name(&back).is_empty(), "its end was counted at the spec");
        }
    }
}

/// When a spec that holds the admission no more counts a dropped ticket's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Counted {
    Never,
    BeforeTheTake,
    AfterTheTake,
}

/// A request whose turn came starved before a take is never put out, however its end was counted
/// and however it is answered again; it keeps its charge, and filed again it takes an ordinary turn.
#[cfg(feature = "controller")]
#[test]
fn a_request_whose_turn_came_starved_before_a_take_is_never_put_out() {
    let ages = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 3,
        queue_order: QueueOrder::Fifo,
        reserved_share: 0.0,
    };
    let spec = || {
        let entries = BandEntries::of([ages]).putting_out([(true, QueuePreemptible::Never)]);
        let pool = Pool {
            entries,
            ..Pool::with_room(0)
        };
        Spec::default().with(ADMISSION, MODEL, pool)
    };
    let counted = [
        Counted::Never,
        Counted::BeforeTheTake,
        Counted::AfterTheTake,
    ];
    let rows = counted.into_iter().flat_map(|counted| {
        [(false, false), (false, true), (true, false), (true, true)]
            .map(|(starved, fits)| (counted, starved, fits))
    });
    for (counted, starved, fits) in rows {
        let case = format!("{counted:?}, starved {starved}, fits {fits}");
        let (tickets, before, now) = (Tickets::default(), spec(), Instant::now());
        let id = held(tickets.admit(&under(1, NORTH, 1), before.pool(), &before, now));
        let aged = now + Duration::from_millis(500);
        if starved {
            before.pool().free.set(2);
            let higher = Asked {
                band: -10,
                ..under(1, SOUTH, 2)
            };
            tickets.admit(&higher, before.pool(), &before, aged);
            assert_eq!(stands(&tickets, id), Some(Wait::Now), "{case}");
        }
        let gone = Spec::default().later();
        if counted == Counted::BeforeTheTake {
            tickets.pushing().applied(&gone, aged);
            assert!(tickets.lead_taken(&gone, led(3), aged));
        } else {
            assert!(tickets.lead_taken(&before, led(3), aged));
        }
        if counted == Counted::AfterTheTake {
            tickets.pushing().applied(&gone, aged);
        }
        let back = spec().later().later();
        tickets.pushing().applied(&back, aged);
        let charged = || {
            tickets
                .own_under(id, NORTH, ADMISSION, MODEL, 1)
                .map(|(number, _)| number)
        };
        assert_eq!(charged(), Some(before.number()), "{case}");

        let owed = counted == Counted::Never;
        back.pool().free.set(if fits { 10 } else { 0 });
        let again = Asked {
            ticket: Some(id),
            ..under(3, NORTH, 1)
        };
        let answer = tickets.admit(&again, back.pool(), &back, aged);
        if fits {
            let arrived = Admitted::Arrived {
                booked: Some((PART, 1)),
                returned: owed,
                listable: !starved,
            };
            assert_eq!(answer, arrived, "{case}");
            continue;
        }
        let filed = matches!(answer, Admitted::Held { filed, .. } if filed != owed);
        assert!(filed, "{case}: {answer:?}");
        back.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, back.pool(), aged);
        assert_eq!(tickets.reserved_room(id, NORTH), None, "{case}");
        let passed = tickets.admit(&again, back.pool(), &back, aged);
        assert!(
            matches!(passed, Admitted::Passed { .. }),
            "{case}: {passed:?}"
        );
        let told = back.pool().turns.borrow().clone();
        assert_eq!(told, if starved { vec![] } else { vec![-100] }, "{case}");
        let ends: Vec<_> = ended(back.pool())
            .into_iter()
            .map(|(_, end, _)| end)
            .collect();
        assert_eq!(ends, [TicketEnd::Turn], "{case}");
    }
}

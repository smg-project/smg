use super::*;
#[cfg(feature = "controller")]
use crate::document::spec::QueuePreemptible;
use crate::engine::framework::admission::BandTerms;

const NORTH: GatewayId = GatewayId(7);
const SOUTH: GatewayId = GatewayId(8);

fn under(term: u64, gateway: GatewayId, seed: u64) -> Asked<'static> {
    Asked {
        minted_under: term << LeaseId::MINTED_UNDER,
        gateway,
        ..asked(-100, seed)
    }
}

fn led(term: u64) -> u64 {
    term << LeaseId::MINTED_UNDER
}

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
    TakenAndNotLookedUp,
}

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
        let own = |id| {
            tickets
                .own_under(id, NORTH, ADMISSION, MODEL, 1)
                .map(|(u, f, _)| (u, f))
        };
        assert_eq!(own(first + 1), None, "{case}");
        match between {
            Between::SweptBeforeTheLookup => {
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

#[test]
fn a_ticket_of_an_earlier_lead_asked_again_is_not_charged_again() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert_eq!(
        tickets
            .own_under(id, NORTH, ADMISSION, MODEL, 1)
            .map(|(u, f, _)| (u, f)),
        Some((spec.number(), led(1)))
    );
}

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

#[test]
fn a_dropped_ticket_keeps_its_count_of_held_tokens_for_its_gateway_only() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let asked = Asked {
        held_tokens: 5,
        ..under(1, NORTH, 1)
    };
    let id = held(tickets.admit(&asked, spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert_eq!(tickets.held_tokens(id, NORTH, MODEL), Some(5));
    assert_eq!(tickets.held_tokens(id, SOUTH, MODEL), None);
    assert_eq!(tickets.held_tokens(id, NORTH, "model-b"), None);
}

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
            .map(|(number, ..)| number),
        Some(spec.number())
    );

    tickets.give_up(first, &later, now);
    assert_eq!(tickets.own_under(first, NORTH, ADMISSION, MODEL, 1), None);
}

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

#[test]
fn a_take_of_the_lead_counts_no_end_of_the_tickets_it_drops() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    held(tickets.admit(&under(1, NORTH, 1), spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    assert!(ended(spec.pool()).is_empty());
}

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

#[test]
fn a_ticket_of_an_earlier_lead_asked_again_keeps_its_count_of_held_tokens() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let first = Asked {
        held_tokens: 5,
        ..under(1, NORTH, 1)
    };
    let id = held(tickets.admit(&first, spec.pool(), &spec, now));
    assert!(tickets.lead_taken(&spec, led(3), now));

    let again = Asked {
        ticket: Some(id),
        ..under(3, NORTH, 1)
    };
    assert_eq!(held(tickets.admit(&again, spec.pool(), &spec, now)), id);
    assert_eq!(tickets.held_tokens(id, NORTH, MODEL), Some(5));
}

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

/// A dropped ticket turned before the take counts `waited` to its turn on `Expired`.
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
        limit_percent: 100,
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

#[cfg(feature = "controller")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Counted {
    Never,
    BeforeTheTake,
    AfterTheTake,
}

#[cfg(feature = "controller")]
#[test]
fn a_request_whose_turn_came_starved_before_a_take_is_never_put_out() {
    let ages = BandTerms {
        bands: (-100, -100),
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: 500,
        queue_size: 3,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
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
                .map(|(number, ..)| number)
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

#[test]
fn leave_all_keeps_waits_for_a_ticket_filed_during_an_unlocked_refresh() {
    struct FileInGap<'a> {
        spec: Spec,
        tickets: &'a Tickets,
        now: Instant,
        calls: Cell<u32>,
    }

    impl Rooms for FileInGap<'_> {
        type Room<'a>
            = &'a Pool
        where
            Self: 'a;

        fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<&'a Pool> {
            self.spec.room(admission, model, pools)
        }

        fn needs_unobservable_refresh(&self, _room: &&Pool) -> bool {
            self.calls.get() == 0
        }

        fn refresh_unobservable(&self, room: &&Pool) {
            let call = self.calls.get();
            self.calls.set(call + 1);
            if call == 0 {
                let put_back = Asked {
                    minted_under: PUT_BACK,
                    ..asked(-100, 99)
                };
                let _ = self.tickets.admit(&put_back, *room, &self.spec, self.now);
            }
        }

        fn number(&self) -> u64 {
            self.spec.number()
        }

        fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
            self.spec.unheld(admission, band, end, waited);
        }
    }

    let (tickets, now) = (Tickets::default(), Instant::now());
    let wrapped = FileInGap {
        spec: Spec::of(0),
        tickets: &tickets,
        now,
        calls: Cell::new(0),
    };
    let _first = held(tickets.admit(&under(1, NORTH, 1), wrapped.spec.pool(), &wrapped.spec, now));
    let _second = held(tickets.admit(&under(1, NORTH, 2), wrapped.spec.pool(), &wrapped.spec, now));
    assert!(tickets.lead_taken(&wrapped, led(2), now));
    assert_eq!(wrapped.calls.get(), 1);
    assert!(
        wrapped.spec.pool().waits.get(),
        "ticket filed during unlocked refresh in leave_all must keep room WAITS set"
    );
}

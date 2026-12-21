use super::*;

fn estimated(seed: u64, held_tokens: u32) -> Asked<'static> {
    Asked {
        held_tokens,
        ..asked(-100, seed)
    }
}

fn kept(tickets: &Tickets, id: u64) -> Option<u32> {
    tickets.held_tokens(id, GatewayId::LOCAL, MODEL)
}

fn one_ticket() -> (Tickets, Spec, u64, Instant) {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&estimated(1, 9), spec.pool(), &spec, now));
    assert_eq!(kept(&tickets, id), Some(9));
    (tickets, spec, id, now)
}

#[test]
fn a_ticket_keeps_the_count_its_request_stated() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let seven = held(tickets.admit(&estimated(1, 7), spec.pool(), &spec, now));
    let zero = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(kept(&tickets, seven), Some(7));
    assert_eq!(kept(&tickets, zero), Some(0));
    assert_eq!(kept(&tickets, seven), Some(7), "a read takes nothing");

    let elsewhere = tickets.held_tokens(seven, GatewayId::LOCAL, "model-b");
    assert_eq!(elsewhere, None, "another model's request");
    let theirs = tickets.held_tokens(seven, GatewayId(7), MODEL);
    assert_eq!(theirs, None, "another gateway's request");
    assert_eq!(kept(&tickets, seven + 100), None, "never issued");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, seven), Some(Wait::Now));
    assert_eq!(kept(&tickets, seven), Some(7), "its turn came");
}

#[test]
fn a_tickets_count_leaves_the_file_with_the_ticket() {
    let (tickets, spec, id, now) = one_ticket();
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(kept(&tickets, id), Some(9), "read ahead of the take-up");
    let back = Asked {
        ticket: Some(id),
        ..estimated(1, 9)
    };
    let passed = tickets.admit(&back, spec.pool(), &spec, now);
    let booked = Some((PART, 1));
    assert_eq!(passed, Admitted::Passed { booked });
    assert_eq!(kept(&tickets, id), None, "the turn was taken up");

    let (tickets, spec, id, now) = one_ticket();
    assert!(matches!(tickets.waited(id, &spec, now), Waited::Hint(_)));
    assert_eq!(kept(&tickets, id), None, "its longest wait passed");

    let (tickets, spec, id, now) = one_ticket();
    tickets.give_up(id, &spec, now);
    assert_eq!(kept(&tickets, id), None, "its host gave it up");

    let (tickets, spec, id, now) = one_ticket();
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    tickets.sweep(&spec, now + DISPATCH_TTL - Duration::from_millis(1));
    assert_eq!(kept(&tickets, id), Some(9), "inside the deadline");
    tickets.sweep(&spec, now + DISPATCH_TTL);
    assert_eq!(kept(&tickets, id), None, "no ask took its turn up");

    let (tickets, spec, id, now) = one_ticket();
    assert_eq!(tickets.close(&spec, now), Some(1));
    assert_eq!(kept(&tickets, id), None, "the close ended it");
}

#[test]
fn a_ticket_a_pushed_spec_holds_no_more_keeps_its_count_to_its_end() {
    let (tickets, _, id, now) = one_ticket();
    let after = Spec::default().with("nightly", MODEL, Pool::with_room(0));
    let applied = now + Duration::from_secs(2);
    tickets.pushing().applied(&after, applied);
    assert_eq!(stands(&tickets, id), Some(Wait::Now));
    assert_eq!(kept(&tickets, id), Some(9));
    tickets.sweep(&after, applied + DISPATCH_TTL);
    assert_eq!(kept(&tickets, id), None);
}

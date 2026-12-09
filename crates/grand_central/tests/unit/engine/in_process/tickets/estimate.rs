//! The count a ticket keeps of its request's first call: the leading
//! blocks of the prompt that a worker held where that call estimated the
//! request's uncached tokens. The count enters the file with the ticket,
//! is read by the ask that hands the ticket back, and leaves the file
//! with the ticket, at each end a ticket has.

use super::*;

/// A new arrival of the band -100 whose facts state `held_blocks`.
fn estimated(seed: u64, held_blocks: u16) -> Asked<'static> {
    Asked {
        held_blocks,
        ..asked(-100, seed)
    }
}

/// The count ticket `id` keeps for a request of the cases' model that a
/// host's own process hands the ticket back with.
fn kept(tickets: &Tickets, id: u64) -> Option<u16> {
    tickets.held_blocks(id, GatewayId::LOCAL, MODEL)
}

/// A file that holds one ticket, of a request whose call's estimate took
/// nine blocks, over a pool with no room: the file, its document, the
/// ticket's number and the instant of its issue.
fn one_ticket() -> (Tickets, Spec, u64, Instant) {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let id = held(tickets.admit(&estimated(1, 9), spec.pool(), &spec, now));
    assert_eq!(kept(&tickets, id), Some(9));
    (tickets, spec, id, now)
}

/// A ticket keeps the count its request stated where it took the ticket:
/// zero for a request whose call took no estimate, as for one no block of
/// which a worker held. The count is read with nothing taken, while the
/// ticket waits and once its turn came, for a request that is the
/// ticket's own as far as a request says ahead of its binding: its
/// gateway's, and of its model. Any other request reads none, and so
/// does a number the file never issued.
#[test]
fn a_ticket_keeps_the_count_its_request_stated() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let seven = held(tickets.admit(&estimated(1, 7), spec.pool(), &spec, now));
    let zero = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    assert_eq!(kept(&tickets, seven), Some(7));
    assert_eq!(kept(&tickets, zero), Some(0));
    assert_eq!(kept(&tickets, seven), Some(7), "a read takes nothing");

    let elsewhere = tickets.held_blocks(seven, GatewayId::LOCAL, "model-b");
    assert_eq!(elsewhere, None, "another model's request");
    let theirs = tickets.held_blocks(seven, GatewayId(7), MODEL);
    assert_eq!(theirs, None, "another gateway's request");
    assert_eq!(kept(&tickets, seven + 100), None, "never issued");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, seven), Some(Wait::Now));
    assert_eq!(kept(&tickets, seven), Some(7), "its turn came");
}

/// A ticket's count leaves the file with the ticket, at each end a ticket
/// has. The ask that takes its turn up reads the count first and takes
/// the ticket. Its longest wait, its host's give-up and the upkeep behind
/// a turn that no ask took up each take the ticket with its count unread.
/// The close ends a waiting ticket where it stands on file: its count is
/// read no more.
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
    assert!(tickets.waited(id, &spec, now).is_some());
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

/// A ticket that a pushed spec holds no more has its turn where the spec
/// is applied, and stays on file for its request. Its count stands until
/// then: the request placed again under the later spec states it. The
/// upkeep takes the ticket and its count a dispatch deadline on.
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

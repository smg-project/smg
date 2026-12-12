//! A key's room given back under a rule without a TTL: a key whose request
//! ended with no worker leaves the table where that request alone read it,
//! past the table's one instant. It stays where another call read it, and
//! where its request read no later than that instant: the newest read that
//! dated a key a walk took out, or a read a full table kept no row of. A
//! life may have begun behind such a read. Under a TTL every key stays to
//! its end at each instant a clock reaches. An entry a claim made is no
//! such life: it gives its room back at that claim's withdrawal, where
//! the claim's decision alone read it.

use super::*;

/// A rule without a TTL, on a table no pass sweeps.
const NO_TTL: SessionRule = SessionRule {
    ttl_micros: None,
    sweep_micros: 0,
    ..ORIGINAL
};

/// Under a rule without a TTL a key whose claim is withdrawn with no
/// target gives its room back, where the claim's decision alone read it.
/// Under a TTL the key stays to its end.
#[test]
fn a_withdrawn_claims_key_gives_its_room_back_under_no_ttl() {
    let table = SessionTable::new(0);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(table.len(), 1);
    table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
    assert_eq!(table.len(), 0, "the key of the withdrawn claim left");
    assert_eq!(table.pins(s(1)), None);

    let pins = table.lookup(s(2), 20, &RULE);
    assert_eq!(
        table.claim(s(2), pins, WorkerId(2), 20, &RULE),
        Claim::Made(WorkerId(2))
    );
    table.move_claim(s(2), WorkerId(2), WorkerId(0), 20);
    assert_eq!(table.len(), 1, "under a TTL the key stays to its end");
}

/// A key whose decision named no worker gives its room back under a rule
/// without a TTL, where that decision alone read it. A key that holds a
/// claim or a pin stays, and so does every key under a TTL.
#[test]
fn a_key_no_worker_was_named_for_gives_its_room_back_under_no_ttl() {
    let table = SessionTable::new(0);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(table.len(), 1);
    table.unplaced(s(1), pins, 10);
    assert_eq!(table.len(), 0, "the key no worker was named for left");

    let pins = table.lookup(s(2), 20, &NO_TTL);
    assert_eq!(
        table.claim(s(2), pins, WorkerId(2), 20, &NO_TTL),
        Claim::Made(WorkerId(2))
    );
    table.unplaced(s(2), pins, 20);
    let pins = table.lookup(s(3), 20, &NO_TTL);
    table.dispatched(s(3), SessionVerdict::Pinned, WorkerId(3), 20);
    table.unplaced(s(3), pins, 20);
    let pins = table.lookup(s(4), 20, &RULE);
    table.unplaced(s(4), pins, 20);
    assert_eq!(table.len(), 3, "a claim, a pin and a TTL keep their keys");
    assert_eq!(table.pins(s(2)), Some([WorkerId(2), WorkerId(0)]));
    assert_eq!(table.pins(s(3)), Some([WorkerId(3), WorkerId(0)]));
}

/// A key a second request read stays behind the withdrawal of the first
/// request's claim: the second request followed that claim, and its
/// dispatch pins the key. The second request reads at a later instant,
/// or at the first one's own.
#[test]
fn a_request_sent_behind_a_withdrawn_claim_pins_its_key_under_no_ttl() {
    for second in [20, 10] {
        let table = SessionTable::new(0);
        let pins = table.lookup(s(1), 10, &NO_TTL);
        assert_eq!(
            table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
            Claim::Made(WorkerId(1))
        );
        assert_eq!(
            table.lookup(s(1), second, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the second request follows the claim"
        );
        table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), second);
        assert_eq!(
            table.lookup(s(1), 30, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the key follows the worker its second request, read at {second}, was sent to"
        );
    }
}

/// A claim call that finds pins its decision did not read marks the
/// life: a second call read it. The call here states no instant, so it
/// lowers no date and the dates do not tell it. The key stays behind the
/// withdrawal of the claim the call followed, and the call's dispatch
/// pins the key.
#[test]
fn a_claim_call_at_no_instant_keeps_the_key_it_followed_under_no_ttl() {
    let table = SessionTable::new(0);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(
        table.claim(s(1), [WorkerId(0); 2], WorkerId(2), 0, &NO_TTL),
        Claim::Standing(WorkerId(1), [WorkerId(1), WorkerId(0)]),
        "the second call follows the claim"
    );
    table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
    assert_eq!(table.len(), 1, "the key the second call read stays");
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its second request was sent to"
    );
}

/// A claim makes its key's entry behind a read that a full table kept no
/// row of, and every target then refuses its commit. The claim's decision
/// alone read the entry: the key gives its room back. The table's one
/// instant stands at that decision's own, and is not asked of an entry no
/// read began.
#[test]
fn a_withdrawn_claim_gives_back_the_room_of_the_entry_it_made_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(2), 5, &NO_TTL);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(9), 5);
    // The count stands for the keys no test inserts: the table is full.
    table.room.keys.store(KEYS, Ordering::Relaxed);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(table.pins(s(1)), None, "a full table keeps no row");
    // The forgotten worker's key leaves, and room is back.
    table.forget_workers(&[WorkerId(9)]);
    let held = table.len();
    assert_eq!(
        table.claim(s(1), read, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(table.len(), held + 1, "the claim made the key's entry");
    table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
    assert_eq!(table.len(), held, "the key of the withdrawn claim left");
    assert_eq!(table.pins(s(1)), None);
}

/// The entry a claim made stays where another request read it between
/// the claim and its withdrawal, at a later instant or at an older one.
/// That request followed the claim's pin, and its dispatch behind the
/// withdrawal writes the pin a later read finds.
#[test]
fn a_request_that_read_a_claims_entry_keeps_it_behind_the_withdrawal_under_no_ttl() {
    let pinned = [WorkerId(1), WorkerId(0)];
    for other in [20, 5] {
        let table = SessionTable::new(0);
        assert_eq!(
            table.claim(s(1), [WorkerId(0); 2], WorkerId(1), 10, &NO_TTL),
            Claim::Made(WorkerId(1))
        );
        assert_eq!(
            table.lookup(s(1), other, &NO_TTL),
            pinned,
            "the request of {other} follows the claim"
        );
        table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
        assert_eq!(table.len(), 1, "the entry a request of {other} read stays");
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), other);
        assert_eq!(
            table.lookup(s(1), 30, &NO_TTL),
            pinned,
            "the key follows the worker the request of {other} was sent to"
        );
    }
}

/// The entry a claim made stays where a second call read it at the
/// claim's own instant: a read, or a claim call that follows the claim.
#[test]
fn a_second_call_at_a_claims_instant_keeps_the_entry_it_made_under_no_ttl() {
    let pinned = [WorkerId(1), WorkerId(0)];
    for reads in [true, false] {
        let table = SessionTable::new(0);
        assert_eq!(
            table.claim(s(1), [WorkerId(0); 2], WorkerId(1), 10, &NO_TTL),
            Claim::Made(WorkerId(1))
        );
        if reads {
            assert_eq!(table.lookup(s(1), 10, &NO_TTL), pinned);
        } else {
            assert_eq!(
                table.claim(s(1), [WorkerId(0); 2], WorkerId(2), 10, &NO_TTL),
                Claim::Standing(WorkerId(1), pinned)
            );
        }
        let key = s(1).get();
        let entry = table.shard(key).lock().get(&key).copied();
        let hidden = entry.map(|entry| entry.hidden_reader);
        assert_eq!(hidden, Some(true), "a dated second call is hidden: {reads}");
        table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
        assert_eq!(table.len(), 1, "a second call read the entry: {reads}");
    }
}

/// A claim call that takes no claim makes its key's entry too, where the
/// key left the table under the call's decision. The worker of the pin
/// that decision read was forgotten. No call of that decision gives the
/// entry back. Where its request is never sent, the entry stays with no
/// pin until a request of the key is sent. A later request claims its
/// worker there, and its refused claim leaves the entry too.
#[test]
fn an_entry_a_claim_call_took_no_claim_on_stays_unsent_under_no_ttl() {
    let none = [WorkerId(0); 2];
    let table = SessionTable::new(0);
    table.lookup(s(1), 5, &NO_TTL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(9), 5);
    let read = table.lookup(s(1), 10, &NO_TTL);
    table.forget_workers(&[WorkerId(9)]);
    assert_eq!(table.len(), 0, "the key of the forgotten worker left");
    assert_eq!(
        table.claim(s(1), read, WorkerId(2), 10, &NO_TTL),
        Claim::Standing(WorkerId(2), none),
        "the call names its own pick and takes no claim"
    );
    // Every target refuses the commit. A pick that claimed nothing takes
    // nothing back, and a decision that read a pin gives nothing back.
    table.move_claim(s(1), WorkerId(2), WorkerId(0), 10);
    table.unplaced(s(1), read, 10);
    assert_eq!(table.held(s(1)), Some((none, SessionExpiry::Never)));
    let pins = table.lookup(s(1), 20, &NO_TTL);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(3), 20, &NO_TTL),
        Claim::Made(WorkerId(3))
    );
    table.move_claim(s(1), WorkerId(3), WorkerId(0), 20);
    assert_eq!(table.held(s(1)), Some((none, SessionExpiry::Never)));
}

/// A request that states no instant reads a key behind its first
/// request's claim, and follows the claim. Its read lowers the life's
/// oldest date to none, as in an entry no read began, so the life says
/// that a second call read it. The key stays behind the withdrawal of
/// that claim, and the follower's dispatch pins it.
#[test]
fn a_request_at_no_instant_keeps_the_key_it_followed_under_no_ttl() {
    let pinned = [WorkerId(1), WorkerId(0)];
    let table = SessionTable::new(0);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(
        table.lookup(s(1), 0, &NO_TTL),
        pinned,
        "the request at no instant follows the claim"
    );
    table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
    assert_eq!(table.len(), 1, "the key its follower read stays");
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 0);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        pinned,
        "the key follows the worker its follower was sent to"
    );
}

/// An entry a claim made stays behind that claim's withdrawal where a
/// second request read it, and no later request gives it back. The
/// second request followed the claim's pin and is sent late. A third
/// request reads the entry empty and is its newest reader. Its own claim
/// is refused, or it names no worker: the entry stays, and the second
/// request's dispatch writes the pin a later read finds.
#[test]
fn a_later_request_leaves_an_entry_that_outlasted_its_claim_under_no_ttl() {
    let (none, pinned) = ([WorkerId(0); 2], [WorkerId(1), WorkerId(0)]);
    for claims in [true, false] {
        let table = SessionTable::new(0);
        assert_eq!(
            table.claim(s(1), none, WorkerId(1), 10, &NO_TTL),
            Claim::Made(WorkerId(1))
        );
        assert_eq!(table.lookup(s(1), 20, &NO_TTL), pinned);
        table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
        let read = table.lookup(s(1), 30, &NO_TTL);
        assert_eq!(read, none, "the third request reads no pin");
        if claims {
            assert_eq!(
                table.claim(s(1), read, WorkerId(1), 30, &NO_TTL),
                Claim::Made(WorkerId(1))
            );
            table.move_claim(s(1), WorkerId(1), WorkerId(0), 30);
        } else {
            table.unplaced(s(1), read, 30);
        }
        assert_eq!(
            table.len(),
            1,
            "the entry stays, the third claims: {claims}"
        );
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 20);
        assert_eq!(
            table.lookup(s(1), 40, &NO_TTL),
            pinned,
            "the key follows the worker its second request was sent to"
        );
    }
}

/// An entry a claim made holds a pin once a dispatch confirmed the claim.
/// A second request follows that pin and is sent late. A third finds the
/// pin's worker down and claims another, and a walk forgets the first
/// worker under that claim. Every target then refuses the third request.
/// The dates do not tell the second request, so the walk marked the
/// entry: it stays, and the second request's dispatch writes the pin a
/// later read finds.
#[test]
fn a_walk_under_a_later_claim_keeps_an_entry_a_claim_made_under_no_ttl() {
    let (none, first) = ([WorkerId(0); 2], [WorkerId(1), WorkerId(0)]);
    let table = SessionTable::new(0);
    assert_eq!(
        table.claim(s(1), none, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(table.lookup(s(1), 20, &NO_TTL), first, "the second follows");
    let read = table.lookup(s(1), 30, &NO_TTL);
    assert_eq!(
        table.claim(s(1), read, WorkerId(2), 30, &NO_TTL),
        Claim::Made(WorkerId(2))
    );
    table.forget_workers(&[WorkerId(1)]);
    assert_eq!(table.pins(s(1)), Some([WorkerId(2), WorkerId(0)]));
    table.move_claim(s(1), WorkerId(2), WorkerId(0), 30);
    assert_eq!(table.len(), 1, "the entry the second request read stays");
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(3), 20);
    assert_eq!(
        table.lookup(s(1), 40, &NO_TTL),
        [WorkerId(3), WorkerId(0)],
        "the key follows the worker its second request was sent to"
    );
}

/// A key a second request read stays where that request names no
/// worker: the first request's claim and dispatch pin the key. The
/// second request reads at a later instant, or at the first one's own.
#[test]
fn a_claim_behind_another_decisions_end_pins_its_key_under_no_ttl() {
    for second in [20, 10] {
        let table = SessionTable::new(0);
        let pins = table.lookup(s(1), 10, &NO_TTL);
        let read = table.lookup(s(1), second, &NO_TTL);
        table.unplaced(s(1), read, second);
        assert_eq!(table.pins(s(1)), Some([WorkerId(0); 2]), "the key stays");
        assert_eq!(
            table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
            Claim::Made(WorkerId(1))
        );
        table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
        assert_eq!(
            table.lookup(s(1), 30, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the key follows the worker its first request claimed, beside a read at {second}"
        );
    }
}

/// A pair's decode call reads the key its first decision read, at a later
/// instant or at that decision's own, and is told under that decision's
/// lease. The key stays behind the withdrawal of the first decision's
/// claim, and the call's dispatch pins it.
#[test]
fn a_decode_call_behind_its_pairs_withdrawn_claim_pins_its_key_under_no_ttl() {
    for call in [20, 10] {
        let table = SessionTable::new(0);
        let pins = table.lookup(s(1), 10, &NO_TTL);
        assert_eq!(
            table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
            Claim::Made(WorkerId(1))
        );
        assert_eq!(
            table.lookup(s(1), call, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the decode call follows its first decision's claim"
        );
        table.told_under(s(1), None, call, 10, WorkerId(1));
        table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
        assert_eq!(table.len(), 1, "the key its decode call read stays");
        table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), call);
        assert_eq!(
            table.lookup(s(1), 30, &NO_TTL),
            [WorkerId(1), WorkerId(0)],
            "the key follows the worker its decode call, read at {call}, was sent to"
        );
    }
}

/// A key whose last pin was a forgotten worker's leaves the table, and
/// the request that reads it next makes it again. A request that read the
/// pin before that follows the second request's claim by its own claim
/// call, at the same instant: the key stays behind the withdrawal of that
/// claim, and the follower's dispatch pins it.
#[test]
fn a_request_that_follows_a_claim_on_a_key_made_again_pins_its_key_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(1), 5, &NO_TTL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(9), 5);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(read, [WorkerId(9), WorkerId(0)]);
    table.forget_workers(&[WorkerId(9)]);
    assert_eq!(table.len(), 0, "the key of the forgotten worker left");
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    assert_eq!(
        table.claim(s(1), read, WorkerId(2), 10, &NO_TTL),
        Claim::Standing(WorkerId(1), [WorkerId(1), WorkerId(0)]),
        "the request that read the forgotten pin follows the claim"
    );
    table.move_claim(s(1), WorkerId(1), WorkerId(0), 10);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its first request was sent to"
    );
}

/// A request that read a forgotten worker's pin names no worker, beside a
/// second request that read the key made again at the same instant: the
/// key stays, and the second request's claim and dispatch pin it.
#[test]
fn a_claim_on_a_key_made_again_outlasts_another_requests_end_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(1), 5, &NO_TTL);
    table.dispatched(s(1), SessionVerdict::Pinned, WorkerId(9), 5);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(read, [WorkerId(9), WorkerId(0)]);
    table.forget_workers(&[WorkerId(9)]);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(table.pins(s(1)), Some([WorkerId(0); 2]), "the key stays");
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its second request claimed"
    );
}

/// A request reads a key that holds no pin. Another request claims a
/// worker in that life, and the worker is forgotten: the key leaves the
/// table. A third request that reads the key at the first one's instant
/// begins a new life. The first request names no worker: its end leaves
/// the life it did not read, and the third request's claim and dispatch
/// pin the key.
#[test]
fn a_request_that_names_no_worker_leaves_a_life_begun_since_its_read_under_no_ttl() {
    let table = SessionTable::new(0);
    let read = table.lookup(s(1), 10, &NO_TTL);
    let other = table.lookup(s(1), 11, &NO_TTL);
    assert_eq!(
        table.claim(s(1), other, WorkerId(9), 11, &NO_TTL),
        Claim::Made(WorkerId(9))
    );
    table.forget_workers(&[WorkerId(9)]);
    assert_eq!(table.len(), 0, "the key of the forgotten worker left");
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(table.pins(s(1)), Some([WorkerId(0); 2]), "the key stays");
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its third request claimed"
    );
}

/// The same behind a pin: the request sent to the forgotten worker pinned
/// the key before the worker left.
#[test]
fn a_request_that_names_no_worker_leaves_a_life_begun_since_a_pin_left_under_no_ttl() {
    let table = SessionTable::new(0);
    let read = table.lookup(s(1), 10, &NO_TTL);
    let other = table.lookup(s(1), 11, &NO_TTL);
    assert_eq!(
        table.claim(s(1), other, WorkerId(9), 11, &NO_TTL),
        Claim::Made(WorkerId(9))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(9)), WorkerId(9), 11);
    table.forget_workers(&[WorkerId(9)]);
    assert_eq!(table.len(), 0, "the key of the forgotten worker left");
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(table.pins(s(1)), Some([WorkerId(0); 2]), "the key stays");
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its third request claimed"
    );
}

/// A request whose claim lands in a life begun since its read, at its own
/// instant, has its commit refused: the withdrawal leaves that life, and
/// the claim and dispatch of the request that began it pin the key.
#[test]
fn a_withdrawn_claim_leaves_a_life_begun_since_its_read_under_no_ttl() {
    let table = SessionTable::new(0);
    let read = table.lookup(s(1), 10, &NO_TTL);
    let other = table.lookup(s(1), 11, &NO_TTL);
    assert_eq!(
        table.claim(s(1), other, WorkerId(9), 11, &NO_TTL),
        Claim::Made(WorkerId(9))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(9)), WorkerId(9), 11);
    table.forget_workers(&[WorkerId(9)]);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(
        table.claim(s(1), read, WorkerId(2), 10, &NO_TTL),
        Claim::Made(WorkerId(2))
    );
    table.move_claim(s(1), WorkerId(2), WorkerId(0), 10);
    assert_eq!(table.pins(s(1)), Some([WorkerId(0); 2]), "the key stays");
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its third request claimed"
    );
}

/// A request whose read a full table kept no row for names no worker.
/// Room came back meanwhile, and another request began the key's life at
/// the same instant: the first request's end leaves that life, and the
/// other's claim and dispatch pin the key.
#[test]
fn a_read_a_full_table_refused_leaves_a_life_begun_since_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(2), 5, &NO_TTL);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(9), 5);
    // The count stands for the keys no test inserts: the table is full.
    table.room.keys.store(KEYS, Ordering::Relaxed);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(read, [WorkerId(0); 2]);
    assert_eq!(
        table.pins(s(1)),
        None,
        "a full table keeps no row of the read"
    );
    // The forgotten worker's key leaves, and room is back.
    table.forget_workers(&[WorkerId(9)]);
    let pins = table.lookup(s(1), 10, &NO_TTL);
    table.unplaced(s(1), read, 10);
    assert_eq!(table.pins(s(1)), Some([WorkerId(0); 2]), "the key stays");
    assert_eq!(
        table.claim(s(1), pins, WorkerId(1), 10, &NO_TTL),
        Claim::Made(WorkerId(1))
    );
    table.dispatched(s(1), SessionVerdict::Claimed(WorkerId(1)), WorkerId(1), 10);
    assert_eq!(
        table.lookup(s(1), 30, &NO_TTL),
        [WorkerId(1), WorkerId(0)],
        "the key follows the worker its other request claimed"
    );
}

/// A walk that takes keys out writes the newest read that dated one of
/// them, whichever of them it meets last: a request that read its key at
/// or before that read gives no room back, and one past it does. The two
/// keys of the forgotten worker fall in one shard and are read in both
/// orders, so the key the walk meets last holds the older read in one.
#[test]
fn a_walk_writes_the_newest_read_among_the_keys_it_takes_out_under_no_ttl() {
    for reads in [[10, 20], [20, 10]] {
        let table = SessionTable::new(0);
        assert!(
            std::ptr::eq(table.shard(s(1).get()), table.shard(s(2).get())),
            "one shard holds both keys"
        );
        for (key, read) in [s(1), s(2)].into_iter().zip(reads) {
            table.lookup(key, read, &NO_TTL);
            table.dispatched(key, SessionVerdict::Pinned, WorkerId(9), read);
        }
        table.forget_workers(&[WorkerId(9)]);
        assert_eq!(table.len(), 0, "the keys of the forgotten worker left");
        // A request of 15 read its key behind the older of the two reads
        // and ahead of the newer, and a request of 20 at the newer read's
        // own instant: neither end gives room back.
        for (key, at) in [(s(3), 15), (s(5), 20)] {
            let read = table.lookup(key, at, &NO_TTL);
            table.unplaced(key, read, at);
        }
        assert_eq!(table.len(), 2, "read at {reads:?}: requests of 15 and 20");
        // A request past the newer read gives its room back.
        let read = table.lookup(s(4), 21, &NO_TTL);
        table.unplaced(s(4), read, 21);
        assert_eq!(table.len(), 2, "read at {reads:?}: a request of 21");
    }
}

//! Without a TTL, an unplaced request that saw no pin or a claim withdrawn without a target
//! can free a key only if no pin or claim remains and the request was its sole reader.
//! Its timestamp must be nonzero. If a read created the entry, it must also exceed
//! `Room::instant`, the latest timestamp among reads of keys removed by a walk and reads
//! refused by a full table. At or before that instant a request may have missed a new life.
//! A claim that created the entry skips this comparison on withdrawal.
//! With a TTL, neither call frees the key before expiry.

use super::*;

const NO_TTL: SessionRule = SessionRule {
    ttl_micros: None,
    sweep_micros: 0,
    ..ORIGINAL
};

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

/// An undated claim call that finds changed pins must mark a second reader without changing dates.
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

/// The claim creates the entry at `Room::instant`. Every target then refuses the commit.
#[test]
fn a_withdrawn_claim_gives_back_the_room_of_the_entry_it_made_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(2), 5, &NO_TTL);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(9), 5);
    // The count stands for the keys no test inserts: the table is full.
    table.room.keys.store(KEYS, Ordering::Relaxed);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(table.pins(s(1)), None, "a full table keeps no row");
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

/// A follower can read between claim and withdrawal even if its timestamp predates the claim.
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

/// The dates cannot distinguish a lookup or a following claim at the original claim's instant.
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

/// A claim call can recreate a key without claiming it. Even a later withdrawal leaves that key.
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
    // All targets refused. No claim to withdraw, and `unplaced` ignores reads that saw a pin.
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

/// This undated lookup sets the oldest date to zero. `hidden_reader` records the second read.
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

/// The late follower still needs the entry, so even the newest reader cannot give it back.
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

/// With no oldest reader date, removing the first pin must mark the entry for the late follower.
#[test]
fn a_walk_under_a_later_claim_keeps_an_entry_a_claim_made_under_no_ttl() {
    // The third request finds the first worker down and every target refuses its commit.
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

/// A decode call counts as another read even under the first decision's lease.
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

/// The old pin's reader can follow the new claim even when both reads have the same date.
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

/// The old request saw a pin, so `unplaced` must leave the new entry alone.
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

/// The reads at 10 µs see no pins but belong to different lives.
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

/// The first request can claim in a new life begun at the same instant as its earlier read.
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

/// A refused read can share a timestamp with a later read that creates the entry.
#[test]
fn a_read_a_full_table_refused_leaves_a_life_begun_since_under_no_ttl() {
    let table = SessionTable::new(0);
    table.lookup(s(2), 5, &NO_TTL);
    table.dispatched(s(2), SessionVerdict::Pinned, WorkerId(9), 5);
    table.room.keys.store(KEYS, Ordering::Relaxed);
    let read = table.lookup(s(1), 10, &NO_TTL);
    assert_eq!(read, [WorkerId(0); 2]);
    assert_eq!(
        table.pins(s(1)),
        None,
        "a full table keeps no row of the read"
    );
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

/// Swap the dates within one shard so the walk encounters the older read last in one case.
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
        for (key, at) in [(s(3), 15), (s(5), 20)] {
            let read = table.lookup(key, at, &NO_TTL);
            table.unplaced(key, read, at);
        }
        assert_eq!(table.len(), 2, "read at {reads:?}: requests of 15 and 20");
        let read = table.lookup(s(4), 21, &NO_TTL);
        table.unplaced(s(4), read, 21);
        assert_eq!(table.len(), 2, "read at {reads:?}: a request of 21");
    }
}

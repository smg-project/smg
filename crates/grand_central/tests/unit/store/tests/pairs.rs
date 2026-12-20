//! A pair's sides share a record. A chosen decode has no booking or deadline of its own.
//! A decode call can issue it while prefill is dispatched and held.

use super::*;

#[test]
fn a_pairs_record_stands_until_its_decode_side_completes() {
    let store = hosted(MemoryStore::new());
    let leases: &MemoryStore = &store;
    let now = Instant::now();
    let gateway = GatewayId(1);
    let pair = lease(gateway, 5, 0, now);
    let decode = decode_side(WorkerId(8));
    assert_eq!(leases.issue_pair(pair, decode), Ok(()));
    let mut outcome = Outcome {
        side: Side::Prefill,
        served: WorkerId(7),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    assert!(leases.completed(gateway, LeaseId(5), &outcome));
    assert!(
        leases.get(gateway, LeaseId(5)).is_some(),
        "the room lives on"
    );
    outcome.side = Side::Decode;
    assert!(leases.completed(gateway, LeaseId(5), &outcome));
    assert!(leases.get(gateway, LeaseId(5)).is_none());
}

/// Filing a pair must preserve each side's `untold` flag for the pick in a decode notification.
#[test]
fn the_door_that_files_a_pair_keeps_each_sides_word_of_a_kept_request() {
    let store = hosted(MemoryStore::new());
    let [p, d] = ["p", "d"].map(|name| ready(&store, &format!("http://{name}:1")));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let kept = LeaseRecord {
        untold: true,
        ..booking(gateway, 1, p, now)
    };
    leases.issue(kept).expect("free");
    let single = leases.get(gateway, LeaseId(1)).expect("on file");
    assert!(single.untold, "a single's word");
    let states = [[false, false], [true, false], [false, true], [true, true]];
    for (id, untold) in (2..).zip(states) {
        let (record, decode) = pair(id, p, &[d], now);
        let record = LeaseRecord {
            untold: untold[0],
            ..record
        };
        let decode = DecodeSide {
            untold: untold[1],
            ..decode
        };
        issue_pair(leases, (record, decode)).expect("free");
        let filed = leases.sides(gateway, LeaseId(id)).expect("on file");
        let side = filed.decode.expect("a pair's decode side");
        assert_eq!([filed.record.untold, side.untold], untold);
        let sent = Said::Dispatched(on(Side::Decode, 0), now);
        let mut lent = Vec::new();
        filed.with_held_pair(sent, |held, _| {
            let pick = held.decision.pick().expect("a pick is lent");
            lent.push([pick.untold(), pick.decode_untold()]);
        });
        assert_eq!(lent, [untold]);
    }
}

fn sides(store: &MemoryStore, id: u64) -> Option<(LeaseState, LeaseState)> {
    let found = MemoryStore::sides(store, GatewayId(1), LeaseId(id))?;
    Some((found.record.state, found.decode?.state))
}

#[test]
fn a_chosen_decode_side_books_nothing_and_waits_under_no_deadline() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, id, now) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);
    let (record, decode) = chosen_pair(1, p, &[d], now);
    issue_pair(leases, (record, decode)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    assert!(decode.state.is_chosen());
    assert!(!decode.state.is_live());
    assert!(!decode.state.is_issued());
    assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
    assert!(leases.expire(now + Duration::from_secs(9)).is_empty());
    assert_eq!(store.queued(), 0);
    assert_eq!(
        sides(&store, 1),
        Some((LeaseState::Dispatched { at: now }, LeaseState::Chosen))
    );
}

#[test]
fn a_call_issues_the_chosen_side_afresh_and_books_it_once() {
    let store = hosted(MemoryStore::new()).with_decision_slots(2);
    let [p, d0, d1] = ["http://p:1", "http://d0:1", "http://d1:1"].map(|key| ready(&store, key));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let (_, mut decode) = pair(0, p, &[d1, d0], now);
    decode.session = Session::from_raw(42);
    decode.tokens = 24;
    decode.target_index = 1;

    let id = LeaseId(1);
    issue_pair(leases, chosen_pair(id.0, p, &[d0], now)).expect("the key is free");
    assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
    let prefill = leases.get(gateway, id);
    assert_eq!(leases.issue_decode(gateway, id, decode, now), Ok(()));
    let filed = leases.sides(gateway, id).expect("on file");
    assert_eq!(Some(filed.record), prefill);
    assert_eq!(
        filed.decode,
        Some(DecodeSide {
            target_index: 0,
            ..decode
        })
    );
    assert_eq!(filed.target_of(Side::Decode, 0), Some((d1, 0)));
    assert_eq!(filed.target_of(Side::Decode, 1), Some((d0, 0)));
    assert_eq!(booked(&store, &[p, d0, d1]), [1, 0, 1]);
    assert!(leases.released(gateway, id, None, ReleaseReason::ClientGone));

    // Here term 0 has no retained table, so block 1 maps to file 1 by block number.
    let id = LeaseId(1 << 20 | 2);
    assert_eq!(store.file_of(id), 1);
    issue_pair(leases, chosen_pair(id.0, p, &[d0], now)).expect("the key is free");
    assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
    let mut heard = None;
    assert!(store.unlocked());
    let (issued, _) = store
        .issue_decided_decode(gateway, id, decode, now, |lease| {
            assert!(!store.unlocked(), "the issue is told under the turn");
            heard = Some(*lease);
        })
        .expect("the prefill holds the chosen side");
    assert_eq!(heard, Some(issued));
    assert_eq!(
        (
            issued.id,
            issued.side,
            issued.booked,
            issued.target_index,
            issued.session,
            issued.tokens
        ),
        (id, Side::Decode, d1, 0, decode.session, decode.tokens)
    );
    assert_eq!(
        booked(&store, &[p, d0, d1]),
        [1, 0, 1],
        "the door asks the host for the decode's count"
    );
}

/// A claim names the worker at issue, even if dispatch later moves the booking.
#[test]
fn a_decode_side_keeps_its_own_session_verdict_on_file() {
    let store = hosted(MemoryStore::new());
    let [p, d0, d1] = ["http://p:1", "http://d0:1", "http://d1:1"].map(|key| ready(&store, key));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let claimed = |id| Some(SessionVerdict::Claimed(id));
    let verdicts = |id: u64| {
        let filed = leases.sides(gateway, LeaseId(id)).expect("on file");
        let stated = |side| filed.side(side).map(|(lease, _)| lease.session_verdict);
        let kept = filed.decode.map(|side| side.session_verdict);
        [kept, stated(Side::Prefill), stated(Side::Decode)]
    };
    let (mut record, mut decode) = pair(1, p, &[d0, d1], now);
    record.lease.session_verdict = SessionVerdict::Claimed(p);
    decode.session_verdict = SessionVerdict::Claimed(d0);
    issue_pair(leases, (record, decode)).expect("the key is free");
    let own = [claimed(d0), claimed(p), claimed(d0)];
    assert_eq!(verdicts(1), own);
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Decode, 1), now));
    let moved = leases.sides(gateway, LeaseId(1)).expect("on file").decode;
    assert_eq!(moved.map(|side| side.target), Some(d1));
    assert_eq!(verdicts(1), own, "the worker claimed at the issue");

    let (mut record, mut chosen) = chosen_pair(2, p, &[d0], now);
    record.lease.session_verdict = SessionVerdict::Claimed(p);
    chosen.session_verdict = SessionVerdict::Claimed(d0);
    issue_pair(leases, (record, chosen)).expect("the key is free");
    assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Prefill, 0), now));
    let call = DecodeSide {
        session_verdict: SessionVerdict::Pinned,
        ..decode_side(d0)
    };
    assert_eq!(leases.issue_decode(gateway, LeaseId(2), call, now), Ok(()));
    let pinned = Some(SessionVerdict::Pinned);
    assert_eq!(verdicts(2), [pinned, claimed(p), pinned]);
}

#[test]
fn the_call_starts_the_dispatch_deadline_again() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, id, t0) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);
    issue_pair(leases, chosen_pair(1, p, &[d], t0)).expect("the key is free");
    assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), t0));
    let pending = DecodeSide {
        state: LeaseState::Chosen,
        ..decode_side(d)
    };
    let now = t0 + Duration::from_secs(8);
    assert_eq!(leases.issue_decode(gateway, id, pending, now), Ok(()));
    assert_eq!(
        sides(&store, 1),
        Some((LeaseState::Dispatched { at: t0 }, LeaseState::ISSUED))
    );
    assert!(leases.expire(t0 + Duration::from_secs(9)).is_empty());
    assert_eq!(store.queued(), 1);
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    let swept = leases.expire(t0 + Duration::from_secs(14));
    let filed = leases.sides(gateway, id).expect("the prefill still stands");
    assert_eq!(swept, [filed]);
    assert_eq!(filed.record.state, LeaseState::Dispatched { at: t0 });
    assert_eq!(
        filed.decode.map(|side| side.state),
        Some(LeaseState::Released(ReleaseReason::Abandoned))
    );
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
}

#[test]
fn the_call_is_refused_by_name() {
    use DecodeRefused::{DecodeStands, NoLease, NotChosen, PrefillNotHeld};

    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let (mut ended, decode) = chosen_pair(4, p, &[d], now);
    ended.state = LeaseState::Completed;
    issue_pair(leases, (ended, decode)).expect("the key is free");
    leases
        .issue(booking(gateway, 1, p, now))
        .expect("the key is free");
    issue_pair(leases, pair(2, p, &[d], now)).expect("the key is free");
    for id in [3, 5, 6] {
        issue_pair(leases, chosen_pair(id, p, &[d], now)).expect("the key is free");
    }
    for id in [2, 5, 6] {
        assert!(leases.dispatched(gateway, LeaseId(id), on(Side::Prefill, 0), now));
    }
    let decode = decode_side(d);
    assert_eq!(
        leases.issue_decode(gateway, LeaseId(5), decode, now),
        Ok(())
    );
    assert!(leases.dispatched(gateway, LeaseId(6), on(Side::Decode, 0), now));
    let refused = |owner, id, reason| {
        let before = (
            leases.sides(gateway, id),
            booked(&store, &[p, d]),
            store.queued(),
        );
        let later = now + Duration::from_secs(8);
        assert_eq!(
            leases.issue_decode(owner, id, decode, later),
            Err(reason),
            "{owner:?} {id:?}"
        );
        assert_eq!(
            (
                leases.sides(gateway, id),
                booked(&store, &[p, d]),
                store.queued()
            ),
            before
        );
    };
    refused(GatewayId(2), LeaseId(5), NoLease);
    refused(gateway, LeaseId(1), NotChosen);
    refused(gateway, LeaseId(2), NotChosen);
    refused(gateway, LeaseId(3), PrefillNotHeld);
    refused(gateway, LeaseId(4), PrefillNotHeld);
    refused(gateway, LeaseId(5), DecodeStands);
    refused(gateway, LeaseId(6), DecodeStands);
    for id in [2, 5, 6] {
        assert!(leases.completed(gateway, LeaseId(id), &done(Side::Decode)));
    }
    refused(gateway, LeaseId(2), NotChosen);
    refused(gateway, LeaseId(5), DecodeStands);
    refused(gateway, LeaseId(6), DecodeStands);
    assert!(leases.completed(gateway, LeaseId(3), &done(Side::Prefill)));
    refused(gateway, LeaseId(3), NoLease);
}

#[test]
fn a_dispatch_on_a_chosen_side_books_it_once_as_it_lands() {
    let store = hosted(MemoryStore::new());
    let [p, d0, d1] = ["http://p:1", "http://d0:1", "http://d1:1"].map(|key| ready(&store, key));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for (index, target, counts) in [(1, d1, [1, 0, 1]), (0, d0, [1, 1, 0])] {
        let id = LeaseId(u64::from(index) + 1);
        let (record, decode) = chosen_pair(id.0, p, &[d0, d1], now);
        issue_pair(leases, (record, decode)).expect("the key is free");
        assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
        assert!(leases.expire(now + DISPATCH_TTL).is_empty());
        assert_eq!(store.queued(), 0);
        let at = now + Duration::from_secs(8);
        assert!(leases.dispatched(gateway, id, on(Side::Decode, index), at));
        let filed = leases.sides(gateway, id).expect("on file");
        assert_eq!(
            filed.decode,
            Some(DecodeSide {
                target,
                target_index: index,
                state: LeaseState::Dispatched { at },
                ..decode
            })
        );
        assert_eq!(booked(&store, &[p, d0, d1]), counts);
        assert_eq!(store.queued(), 0);
        assert!(leases.dispatched(gateway, id, on(Side::Decode, 1 - index), now));
        assert_eq!(leases.sides(gateway, id), Some(filed));
        assert_eq!(booked(&store, &[p, d0, d1]), counts);
        assert!(leases.released(gateway, id, None, ReleaseReason::ClientGone));
        assert_eq!(booked(&store, &[p, d0, d1]), [0, 0, 0]);
    }
}

/// For a chosen decode, `dispatched` can report a lease on file even if the index names no worker.
#[test]
fn a_dispatch_at_an_index_its_pick_holds_no_target_at_leaves_a_chosen_side_as_it_stood() {
    let store = hosted(MemoryStore::new());
    let keys = ["p", "d0", "d1", "d2", "d3"].map(|name| format!("http://{name}:1"));
    let workers = keys.map(|key| ready(&store, &key));
    let [p, d0, d1, d2, d3] = workers;
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let at = now + Duration::from_secs(8);
    // A record holds at most four targets, so index 4 is always out of range.
    let past_its_pick = |id: u64| {
        let id = LeaseId(id);
        let (record, decode) = chosen_pair(id.0, p, &[d0, d1, d2, d3], now);
        issue_pair(leases, (record, decode)).expect("the key is free");
        assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
        let filed = leases.sides(gateway, id);
        for index in [4, u8::MAX] {
            assert!(leases.dispatched(gateway, id, on(Side::Decode, index), at));
        }
        assert_eq!(leases.sides(gateway, id), filed);
        assert_eq!(filed.and_then(|sides| sides.decode), Some(decode));
        assert_eq!(booked(&store, &workers), [1, 0, 0, 0, 0]);
        id
    };

    let id = past_its_pick(1);
    let (_, called) = pair(id.0, p, &[d1, d0], now);
    assert_eq!(leases.issue_decode(gateway, id, called, now), Ok(()));
    assert_eq!(booked(&store, &workers), [1, 0, 1, 0, 0]);
    assert!(leases.released(gateway, id, None, ReleaseReason::ClientGone));

    let id = past_its_pick(2);
    assert!(leases.dispatched(gateway, id, on(Side::Decode, 3), at));
    let sent = (
        LeaseState::Dispatched { at: now },
        LeaseState::Dispatched { at },
    );
    assert_eq!(sides(&store, id.0), Some(sent));
    assert_eq!(booked(&store, &workers), [1, 0, 0, 0, 1]);
    assert!(leases.released(gateway, id, None, ReleaseReason::ClientGone));

    let id = past_its_pick(3);
    assert!(leases.released(gateway, id, Some(Side::Decode), ReleaseReason::ClientGone));
    let gone = LeaseState::Released(ReleaseReason::ClientGone);
    let ended = (LeaseState::Dispatched { at: now }, gone);
    assert_eq!(sides(&store, id.0), Some(ended));
    assert_eq!(booked(&store, &workers), [1, 0, 0, 0, 0]);
    assert!(leases.completed(gateway, id, &done(Side::Prefill)));
    assert_eq!(booked(&store, &workers), [0, 0, 0, 0, 0]);
}

#[test]
fn a_chosen_side_ends_with_its_prefill() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, id, now) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);
    issue_pair(leases, chosen_pair(1, p, &[d], now)).expect("the key is free");
    assert!(leases.dispatched(gateway, id, on(Side::Prefill, 0), now));
    assert!(leases.released(gateway, id, Some(Side::Decode), ReleaseReason::ClientGone));
    let gone = LeaseState::Released(ReleaseReason::ClientGone);
    assert_eq!(
        sides(&store, 1),
        Some((LeaseState::Dispatched { at: now }, gone))
    );
    let decode = chosen_pair(1, p, &[d], now).1;
    assert_eq!(
        leases.issue_decode(gateway, id, decode, now),
        Err(DecodeRefused::DecodeStands)
    );
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    assert!(leases.completed(gateway, id, &done(Side::Prefill)));
    assert_eq!(leases.sides(gateway, id), None);
    assert_eq!(store.paired(), [vec![], vec![]]);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
}

#[test]
fn a_chosen_side_dispatched_by_a_handed_frame_is_told_once() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (id, now) = (LeaseId(1), Instant::now());
    leases.set_term(1);
    store.tell_through(heard);
    issue_pair(leases, chosen_pair(1, p, &[d], now)).expect("the key is free");
    drop(told_sides());
    let hand = Hand::new(GatewayId(1));
    let sent = |side| Said::Dispatched(on(side, 0), now);
    store.hand(&hand, id, sent(Side::Prefill));
    store.hand(&hand, id, sent(Side::Decode));
    store.hand(&hand, id, sent(Side::Decode));
    // Each notification carries the state before its frame, so both see a chosen decode.
    let told: Vec<_> = told_sides()
        .into_iter()
        .map(|(found, said)| (found.decode.map(|side| side.state), said))
        .collect();
    let chosen = Some(LeaseState::Chosen);
    assert_eq!(
        told,
        [(chosen, sent(Side::Prefill)), (chosen, sent(Side::Decode))]
    );
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
}

#[test]
fn a_release_of_every_side_frees_a_chosen_side_s_place() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, id, now) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);
    issue_pair(leases, chosen_pair(1, p, &[d], now)).expect("the key is free");
    assert!(leases.released(gateway, id, None, ReleaseReason::ClientGone));
    assert_eq!(leases.sides(gateway, id), None);
    assert_eq!(store.paired(), [vec![], vec![]]);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
}

#[test]
fn the_sweep_s_answer_tells_a_decode_side_that_completed_from_one_it_abandoned() {
    let store = hosted(MemoryStore::new());
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    let (p, d) = (WorkerId(7), WorkerId(8));
    leases.set_term(1);
    store.tell_through(heard);
    drop(told_sides());
    for id in [1, 2] {
        issue_pair(leases, pair(id, p, &[d], now)).expect("the key is free");
    }
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Decode, 0), now));
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Decode)));
    let expired = leases.expire(now + Duration::from_secs(2));
    let states = expired.iter().map(|sides| {
        (
            sides.record.lease.id,
            sides.record.state,
            sides.decode.map(|side| side.state),
        )
    });
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(
        states.collect::<Vec<_>>(),
        [
            (LeaseId(1), abandoned, Some(LeaseState::Completed)),
            (LeaseId(2), abandoned, Some(abandoned)),
        ]
    );
    assert_eq!(leases.live(gateway), 0);
    let told = |id, side| {
        (
            LeaseId(id),
            Said::Released(Some(side), ReleaseReason::Abandoned),
        )
    };
    let ends = told_sides()
        .into_iter()
        .map(|(sides, said)| (sides.record.lease.id, said));
    assert_eq!(
        ends.collect::<Vec<_>>(),
        [
            told(1, Side::Prefill),
            told(2, Side::Prefill),
            told(2, Side::Decode)
        ]
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_pair_s_decode_side_is_told_issued_on_the_decode_worker() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    store.set_term(1);
    let (mut record, mut decode) = pair(0, p, &[d], Instant::now());
    record.lease.booked = p;
    decode.session = Session::from_raw(41);
    decode.tokens = 24;
    let heard = RefCell::new(Vec::new());
    let prefill = store
        .issue_decided_pair(record, decode, (false, 0), |lease| {
            heard.borrow_mut().push(*lease);
        })
        .expect("minted under the store's term");
    let decode = Lease {
        side: Side::Decode,
        booked: d,
        session: decode.session,
        tokens: decode.tokens,
        ..prefill
    };
    assert_eq!(heard.into_inner(), [prefill, decode]);
}

#[test]
fn a_pair_with_both_sides_waiting_takes_one_place_of_the_queue() {
    let store = hosted(MemoryStore::new());
    store.set_term(1);
    let (p, d) = (WorkerId(7), WorkerId(8));
    issue_pair(&store, pair(1, p, &[d], Instant::now())).expect("the key is free");
    assert_eq!(store.queued(), 1);
}

#[test]
fn a_pair_filed_with_an_ended_side_books_the_side_that_lives() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let ended = LeaseState::Completed;
    let (record, side) = pair(1, p, &[d], now);
    let half = DecodeSide {
        state: ended,
        ..side
    };
    leases.issue_pair(record, half).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    let (mut half, side) = pair(2, p, &[d], now);
    half.state = ended;
    leases.issue_pair(half, side).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    assert_eq!(leases.live(gateway), 2);
}

/// The lease for a notification names the side's booked worker even if the filed lease names none.
#[test]
fn a_side_s_lease_names_the_worker_its_record_books() {
    let now = Instant::now();
    let (p, d) = (WorkerId(3), WorkerId(5));
    let booked = |lease: Option<Lease>| lease.map(|lease| lease.booked);
    let told = |sides: &Sides, side| booked(sides.side(side).map(|(lease, _)| lease));
    let record = lease(GatewayId(1), 1, 1, now);
    let single = Sides {
        record,
        decode: None,
    };
    assert_eq!(record.lease.booked, WorkerId(0), "filed with no word");
    assert_eq!(told(&single, Side::Single), Some(record.target));
    let whole = Said::Released(None, ReleaseReason::ClientGone);
    let lent = single.with_held_single(whole, |held| held.lease.booked);
    assert_eq!(lent, Some(record.target));
    let (record, decode) = pair(2, p, &[d], now);
    let both = Sides {
        record,
        decode: Some(decode),
    };
    assert_eq!(told(&both, Side::Prefill), Some(p));
    assert_eq!(told(&both, Side::Decode), Some(d));
    // This whole release reports both workers once, with the decode in the target's pair.
    let mut ended = Vec::new();
    both.with_held_pair(whole, |held, said| {
        let decode = held.target.pair.map(|pair| pair.decode_id);
        ended.push((said, held.lease.booked, decode));
    });
    assert_eq!(ended, [(whole, p, Some(d))]);
}

#[test]
fn a_pairs_sides_are_dispatched_and_ended_each_by_its_own_frame() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, key, now) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);
    issue_pair(leases, pair(1, p, &[d], now)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    assert_eq!(leases.live(gateway), 1);
    let at = now + Duration::from_millis(3);
    let dispatched = LeaseState::Dispatched { at };
    assert!(leases.dispatched(gateway, key, on(Side::Decode, 0), at));
    assert_eq!(sides(&store, 1), Some((LeaseState::ISSUED, dispatched)));
    assert!(leases.dispatched(gateway, key, on(Side::Prefill, 0), at));
    assert_eq!(sides(&store, 1), Some((dispatched, dispatched)));
    assert!(leases.dispatched(gateway, key, on(Side::Single, 0), now));
    assert!(leases.completed(gateway, key, &done(Side::Encode)));
    let gone = ReleaseReason::ClientGone;
    assert!(leases.released(gateway, key, Some(Side::Single), gone));
    assert_eq!(sides(&store, 1), Some((dispatched, dispatched)));
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    for _ in 0..2 {
        assert!(leases.completed(gateway, key, &done(Side::Prefill)));
        assert_eq!(booked(&store, &[p, d]), [0, 1]);
        assert_eq!(sides(&store, 1), Some((LeaseState::Completed, dispatched)));
        assert_eq!(leases.live(gateway), 1);
    }
    assert!(leases.completed(gateway, key, &done(Side::Decode)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!(leases.get(gateway, key), None);
    assert!(!leases.completed(gateway, key, &done(Side::Decode)));
}

#[test]
fn a_decodes_dispatch_on_an_alternate_moves_the_decodes_booking_alone() {
    let store = hosted(MemoryStore::new());
    let [p, d0, d1] = ["http://p:1", "http://d0:1", "http://d1:1"].map(|key| ready(&store, key));
    let leases: &MemoryStore = &store;
    let (gateway, key, now) = (GatewayId(1), LeaseId(1), Instant::now());
    leases.set_term(1);
    issue_pair(leases, pair(1, p, &[d0, d1], now)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d0, d1]), [1, 1, 0]);
    // All targets of a pair share one prefill, so its dispatch on another index moves no booking.
    assert!(leases.dispatched(gateway, key, on(Side::Prefill, 1), now));
    assert_eq!(booked(&store, &[p, d0, d1]), [1, 1, 0]);
    assert!(leases.dispatched(gateway, key, on(Side::Decode, 1), now));
    assert_eq!(booked(&store, &[p, d0, d1]), [1, 0, 1]);
    let filed = leases.sides(gateway, key).expect("on file");
    let record = filed.record;
    assert_eq!((record.target, record.lease.target_index), (p, 0));
    let decode = filed.decode.expect("a pair's lease");
    assert_eq!((decode.target, decode.target_index), (d1, 1));
    assert_eq!(filed.target_of(Side::Decode, 1), Some((d1, 0)));
    assert!(leases.completed(gateway, key, &done(Side::Decode)));
    assert_eq!(booked(&store, &[p, d0, d1]), [1, 0, 0]);
}

#[test]
fn a_release_ends_the_side_it_names_and_with_no_side_every_side() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now, gone) = (GatewayId(1), Instant::now(), ReleaseReason::ClientGone);
    leases.set_term(1);
    issue_pair(leases, pair(1, p, &[d], now)).expect("the key is free");
    assert!(leases.released(gateway, LeaseId(1), Some(Side::Decode), gone));
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    let released = LeaseState::Released(gone);
    assert_eq!(sides(&store, 1), Some((LeaseState::ISSUED, released)));
    assert!(leases.released(gateway, LeaseId(1), Some(Side::Prefill), gone));
    assert_eq!(leases.get(gateway, LeaseId(1)), None);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    issue_pair(leases, pair(2, p, &[d], now)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    assert!(leases.released(gateway, LeaseId(2), None, gone));
    assert_eq!(leases.get(gateway, LeaseId(2)), None);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!(leases.live(gateway), 0);
}

/// Filing with prefill already dispatched still leaves a deadline to renew for the waiting decode.
#[test]
fn a_pair_filed_with_its_decode_side_alone_waiting_is_asked_at_its_deadline() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let dispatched = LeaseState::Dispatched { at: now };
    let (mut record, decode) = pair(1, p, &[d], now);
    record.state = dispatched;
    issue_pair(leases, (record, decode)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    let later = now + Duration::from_secs(2);
    store
        .issue_decided(booking(gateway, 0, p, later), |_| ())
        .expect("minted under the store's term");
    assert_eq!(sides(&store, 1), Some((dispatched, LeaseState::ISSUED)));
    assert_eq!(booked(&store, &[p, d]), [2, 1]);
    let filed = leases.get(gateway, LeaseId(1)).expect("the lease stands");
    assert_eq!(filed.dispatch_deadline, later + DISPATCH_TTL);
}

/// The next pair in the same file reuses the place just freed.
#[test]
fn the_list_of_places_is_as_long_as_the_most_pairs_that_stood_at_once() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in 1..=3 {
        issue_pair(leases, pair(id, p, &[d], now)).expect("the key is free");
    }
    assert_eq!(store.places(), 3);
    for id in 4..=9 {
        assert!(leases.released(gateway, LeaseId(id - 3), None, ReleaseReason::ClientGone));
        issue_pair(leases, pair(id, p, &[d], now)).expect("the key is free");
        assert_eq!(store.places(), 3, "pair {id}");
    }
}

#[test]
fn the_dispatch_deadline_ends_each_side_that_waits_and_a_dispatched_side_stands() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in [1, 2] {
        issue_pair(leases, pair(id, p, &[d], now)).expect("the key is free");
    }
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Decode, 0), now));
    assert_eq!(booked(&store, &[p, d]), [2, 2]);
    // When both sides expire together, the store must report prefill first.
    let later = now + Duration::from_secs(2);
    store.tell_through(heard);
    drop(told_sides());
    store
        .issue_decided(booking(gateway, 0, p, later), |_| ())
        .expect("minted under the store's term");
    let ended = told_sides().into_iter().map(|(found, said)| {
        let Said::Released(side, ReleaseReason::Abandoned) = said else {
            panic!("this issue tells the deadline's ends alone: {said:?}");
        };
        // Each report covers just the named side as the deadline found it.
        let mut lent = Vec::new();
        found.with_held_pair(said, |_, said| lent.push(said));
        assert_eq!(lent, [said]);
        (found.record.lease.id.0, side)
    });
    assert_eq!(
        ended.collect::<Vec<_>>(),
        [
            (1, Some(Side::Prefill)),
            (2, Some(Side::Prefill)),
            (2, Some(Side::Decode)),
        ]
    );
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    let dispatched = LeaseState::Dispatched { at: now };
    assert_eq!(sides(&store, 1), Some((abandoned, dispatched)));
    assert_eq!(leases.get(gateway, LeaseId(2)), None);
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    assert!(leases.completed(gateway, LeaseId(1), &done(Side::Decode)));
    assert_eq!(leases.get(gateway, LeaseId(1)), None);
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    issue_pair(leases, pair(3, p, &[d], later)).expect("the key is free");
    assert!(leases.dispatched(gateway, LeaseId(3), on(Side::Decode, 0), later));
    let swept = leases.expire(later + Duration::from_secs(9));
    let third =
        |found: &Sides| (found.record.lease.id, found.record.state) == (LeaseId(3), abandoned);
    assert!(swept.iter().any(third));
    let at = LeaseState::Dispatched { at: later };
    assert_eq!(sides(&store, 3), Some((abandoned, at)));
}

/// While prefill runs, deadlines cannot free a waiting decode issued with it.
#[test]
fn the_dispatch_deadline_ends_no_decode_side_that_waits_behind_its_dispatched_prefill() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in [1, 2] {
        issue_pair(leases, pair(id, p, &[d], now)).expect("the key is free");
    }
    let dispatched = LeaseState::Dispatched { at: now };
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Prefill, 0), now));
    assert_eq!(sides(&store, 1), Some((dispatched, LeaseState::ISSUED)));
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Decode, 0), now));
    assert_eq!(sides(&store, 1), Some((dispatched, dispatched)));
    assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Prefill, 0), now));
    let later = now + Duration::from_secs(2);
    store.tell_through(heard);
    drop(told_sides());
    store
        .issue_decided(booking(gateway, 0, p, later), |_| ())
        .expect("minted under the store's term");
    assert!(told_sides().is_empty(), "no end is told");
    assert_eq!(sides(&store, 1), Some((dispatched, dispatched)));
    assert_eq!(sides(&store, 2), Some((dispatched, LeaseState::ISSUED)));
    assert_eq!(booked(&store, &[p, d]), [3, 2]);
    let deadline = |id| {
        leases
            .get(gateway, LeaseId(id))
            .map(|filed| filed.dispatch_deadline)
    };
    assert_eq!(deadline(2), Some(later + DISPATCH_TTL));
    let swept = leases.expire(later + DISPATCH_TTL);
    let ended: Vec<_> = swept.iter().map(|found| found.record.target).collect();
    assert_eq!(ended, [p], "the single's lease, issued at the first pass");
    assert_eq!(sides(&store, 2), Some((dispatched, LeaseState::ISSUED)));
    assert_eq!(deadline(2), Some(later + DISPATCH_TTL * 2));
    assert_eq!(booked(&store, &[p, d]), [2, 2]);
    let sent = now + Duration::from_secs(60);
    assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Decode, 0), sent));
    let decode_sent = LeaseState::Dispatched { at: sent };
    assert_eq!(sides(&store, 2), Some((dispatched, decode_sent)));
    assert_eq!(booked(&store, &[p, d]), [2, 2]);
    assert!(leases.expire(sent + DISPATCH_TTL).is_empty());
}

/// A waiting decode issued with prefill gets one full TTL at the first due pass after prefill ends.
#[test]
fn a_decode_side_has_a_whole_deadline_behind_its_prefills_end() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in [1, 2] {
        issue_pair(leases, pair(id, p, &[d], now)).expect("the key is free");
        assert!(leases.dispatched(gateway, LeaseId(id), on(Side::Prefill, 0), now));
        assert!(leases.completed(gateway, LeaseId(id), &done(Side::Prefill)));
    }
    let waiting = Some((LeaseState::Completed, LeaseState::ISSUED));
    assert_eq!((sides(&store, 1), sides(&store, 2)), (waiting, waiting));
    assert_eq!(booked(&store, &[p, d]), [0, 2]);
    let first = now + Duration::from_secs(1);
    store.tell_through(heard);
    drop(told_sides());
    assert!(leases.expire(first).is_empty());
    assert!(told_sides().is_empty(), "no end is told");
    assert_eq!((sides(&store, 1), sides(&store, 2)), (waiting, waiting));
    let deadline = |id| {
        leases
            .get(gateway, LeaseId(id))
            .map(|filed| filed.dispatch_deadline)
    };
    assert_eq!(deadline(1), Some(first + DISPATCH_TTL));
    assert_eq!(deadline(2), Some(first + DISPATCH_TTL));
    let sent = first + Duration::from_millis(1);
    assert!(leases.dispatched(gateway, LeaseId(1), on(Side::Decode, 0), sent));
    let decode_sent = LeaseState::Dispatched { at: sent };
    assert_eq!(sides(&store, 1), Some((LeaseState::Completed, decode_sent)));
    assert_eq!(booked(&store, &[p, d]), [0, 2]);
    drop(told_sides());
    let own = first + DISPATCH_TTL;
    assert!(leases.expire(own - Duration::from_millis(1)).is_empty());
    assert_eq!(sides(&store, 2), waiting);
    let swept = leases.expire(own);
    let abandoned = LeaseState::Released(ReleaseReason::Abandoned);
    let second = |found: &Sides| {
        (found.record.lease.id, found.record.state) == (LeaseId(2), LeaseState::Completed)
            && found.decode.is_some_and(|decode| decode.state == abandoned)
    };
    assert_eq!(swept.len(), 1);
    assert!(swept.iter().all(second));
    let told: Vec<_> = told_sides().into_iter().map(|(_, said)| said).collect();
    assert_eq!(
        told,
        [Said::Released(Some(Side::Decode), ReleaseReason::Abandoned)]
    );
    assert_eq!(leases.get(gateway, LeaseId(2)), None);
    assert_eq!(sides(&store, 1), Some((LeaseState::Completed, decode_sent)));
    assert_eq!(booked(&store, &[p, d]), [0, 1]);
}

/// While prefill waits, a reported encode defers expiry regardless of the decode's state.
#[test]
fn the_dispatch_deadline_ends_no_pair_whose_requests_encode_is_out() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    // Pair 3 has the same one-second deadline but no encode dispatch.
    issue_pair(leases, pair(1, p, &[d], now)).expect("the key is free");
    let (mut second, decode) = chosen_pair(2, p, &[d], now);
    second.dispatch_deadline = now + Duration::from_secs(1);
    issue_pair(leases, (second, decode)).expect("the key is free");
    issue_pair(leases, pair(3, p, &[d], now)).expect("the key is free");
    for id in [1, 2] {
        assert!(leases.dispatched(gateway, LeaseId(id), on(Side::Encode, 0), now));
    }
    let waiting = Some((LeaseState::ISSUED, LeaseState::ISSUED));
    let chosen = Some((LeaseState::ISSUED, LeaseState::Chosen));
    assert_eq!((sides(&store, 1), sides(&store, 2)), (waiting, chosen));
    assert_eq!(booked(&store, &[p, d]), [3, 2]);

    let later = now + Duration::from_secs(2);
    store.tell_through(heard);
    drop(told_sides());
    store
        .issue_decided(booking(gateway, 0, p, later), |_| ())
        .expect("minted under the store's term");
    let told = told_sides();
    assert!(!told.is_empty(), "the pair that said nothing ends");
    let third = |(found, _): &(Sides, Said)| found.record.lease.id == LeaseId(3);
    assert!(told.iter().all(third), "and no other");
    assert_eq!(leases.get(gateway, LeaseId(3)), None);
    assert_eq!((sides(&store, 1), sides(&store, 2)), (waiting, chosen));
    assert_eq!(booked(&store, &[p, d]), [3, 1]);
    let deadline = |id| {
        leases
            .get(gateway, LeaseId(id))
            .map(|filed| filed.dispatch_deadline)
    };
    let next = Some(later + DISPATCH_TTL);
    assert_eq!((deadline(1), deadline(2)), (next, next));
    let swept = leases.expire(later + DISPATCH_TTL);
    let ended: Vec<_> = swept.iter().map(|found| found.record.target).collect();
    assert_eq!(ended, [p], "the single's lease, issued at the first pass");
    for behind in [60, 600] {
        let at = now + Duration::from_secs(behind);
        assert!(leases.expire(at).is_empty(), "{behind} seconds behind");
        assert_eq!((sides(&store, 1), sides(&store, 2)), (waiting, chosen));
        let next = Some(at + DISPATCH_TTL);
        assert_eq!((deadline(1), deadline(2)), (next, next));
    }
    assert_eq!(booked(&store, &[p, d]), [2, 1]);

    // After prefill dispatch, only the decode issued alongside it has a deadline.
    let sent = now + Duration::from_secs(601);
    for id in [1, 2] {
        assert!(leases.dispatched(gateway, LeaseId(id), on(Side::Prefill, 0), sent));
    }
    let dispatched = LeaseState::Dispatched { at: sent };
    assert_eq!(sides(&store, 1), Some((dispatched, LeaseState::ISSUED)));
    assert_eq!(sides(&store, 2), Some((dispatched, LeaseState::Chosen)));
    assert!(leases.expire(sent + DISPATCH_TTL * 3).is_empty());
    assert_eq!(booked(&store, &[p, d]), [2, 1]);
}

/// Encode cannot hold a decode issued with prefill once prefill dispatches, in either frame order.
#[test]
fn the_hold_of_a_pair_whose_encode_is_out_ends_with_the_pairs_own_words() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    issue_pair(leases, pair(1, p, &[d], now)).expect("the key is free");
    issue_pair(leases, chosen_pair(2, p, &[d], now)).expect("the key is free");
    for id in [1, 2] {
        assert!(leases.dispatched(gateway, LeaseId(id), on(Side::Encode, 0), now));
    }
    let later = now + Duration::from_secs(60);
    assert!(leases.expire(later).is_empty());
    assert_eq!(booked(&store, &[p, d]), [2, 1]);
    // The first pair's host gives the request up: its encode failed.
    let abandoned = ReleaseReason::Abandoned;
    assert!(leases.released(gateway, LeaseId(1), None, abandoned));
    assert_eq!(leases.get(gateway, LeaseId(1)), None);
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    // The second pair's gateway is gone past its grace.
    assert_eq!(leases.drop_gateways(&[gateway]), [1]);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert!(leases.expire(later + DISPATCH_TTL).is_empty());

    let again = later + Duration::from_secs(60);
    issue_pair(leases, pair(3, p, &[d], again)).expect("the key is free");
    assert!(leases.dispatched(gateway, LeaseId(3), on(Side::Prefill, 0), again));
    assert!(leases.dispatched(gateway, LeaseId(3), on(Side::Encode, 0), again));
    assert!(leases.completed(gateway, LeaseId(3), &done(Side::Prefill)));
    let first = again + Duration::from_secs(1);
    assert!(leases.expire(first).is_empty(), "the side's own deadline");
    let swept = leases.expire(first + DISPATCH_TTL);
    assert_eq!(swept.len(), 1, "and no second one");
    assert_eq!(leases.get(gateway, LeaseId(3)), None);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);

    // In client order, the last deadline renewed during encode comes due before decode's own TTL.
    let ordered = again + Duration::from_secs(60);
    issue_pair(leases, pair(5, p, &[d], ordered)).expect("the key is free");
    assert!(leases.dispatched(gateway, LeaseId(5), on(Side::Encode, 0), ordered));
    let sent = ordered + Duration::from_secs(60);
    assert!(leases.expire(sent).is_empty(), "held through the encode");
    assert!(leases.dispatched(gateway, LeaseId(5), on(Side::Prefill, 0), sent));
    assert!(leases.completed(gateway, LeaseId(5), &done(Side::Prefill)));
    let first = sent + DISPATCH_TTL;
    assert!(leases.expire(first).is_empty(), "the side's own deadline");
    assert_eq!(booked(&store, &[p, d]), [0, 1]);
    let swept = leases.expire(first + DISPATCH_TTL);
    assert_eq!(swept.len(), 1, "and no second one");
    assert_eq!(leases.get(gateway, LeaseId(5)), None);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);

    // A single's lease is its one lease under any side.
    let single = booking(gateway, 4, p, again);
    leases.issue(single).expect("the key is free");
    assert!(leases.dispatched(gateway, LeaseId(4), on(Side::Encode, 0), again));
    let filed = leases.get(gateway, LeaseId(4)).map(|filed| filed.state);
    assert_eq!(filed, Some(LeaseState::Dispatched { at: again }));
}

/// With no frames queued, `held_pair` runs the issue check and releases the turn without changes.
#[cfg(feature = "controller")]
#[test]
fn the_held_pair_names_the_prefill_and_the_decode_of_the_target_its_dispatch_took() {
    use DecodeRefused::{DecodeStands, NoLease, NotChosen, PrefillNotHeld};

    let store = hosted(MemoryStore::new());
    let keys = ["http://p:1", "http://d0:1", "http://d1:1", "http://d2:1"];
    let [p, d0, d1, d2] = keys.map(|key| ready(&store, key));
    let (gateway, now) = (GatewayId(1), Instant::now());
    store.set_term(1);
    // Distinct ranks identify which original decode the prefill dispatch selected.
    let filed = |id: u64, later: bool| {
        let (mut record, mut decode) = pair(id, p, &[d0, d1, d2], now);
        let mut targets = Targets::new();
        for (decode_id, decode_dp_rank) in [(d0, 2), (d1, 3), (d2, 5)] {
            let pair = decision::Pair {
                decode_id,
                decode_dp_rank,
                ..Default::default()
            };
            targets.push(Target {
                id: p,
                pair: Some(pair),
                ..Target::default()
            });
        }
        (record.picked, decode.picked) =
            (PickRecord::of(&targets), PickRecord::of_decodes(&targets));
        if later {
            decode.state = LeaseState::Chosen;
        }
        // Each lease is dated by its id, a thousand microseconds an id.
        record.lease.issued_micros = id * 1_000;
        issue_pair(&store, (record, decode)).expect("the key is free");
    };
    for id in 1..=3 {
        filed(id, true);
    }
    filed(4, false);
    store
        .issue(booking(gateway, 5, p, now))
        .expect("the key is free");
    let file = || {
        let sides = [1, 2, 3, 4, 5].map(|id| MemoryStore::sides(&store, gateway, LeaseId(id)));
        (sides, booked(&store, &[p, d0, d1, d2]), store.queued())
    };
    let held = |owner: GatewayId, id: u64| {
        let before = file();
        let held = store.held_pair(owner, LeaseId(id));
        assert!(store.unlocked(), "the turn is given back");
        assert_eq!(file(), before, "the read moves nothing");
        held.map(|held| (held.prefill, held.decode, held.issued_micros))
    };
    assert_eq!(held(gateway, 1), Err(PrefillNotHeld));
    assert!(store.dispatched(gateway, LeaseId(1), on(Side::Prefill, 0), now));
    assert!(store.dispatched(gateway, LeaseId(2), on(Side::Prefill, 2), now));
    assert!(store.dispatched(gateway, LeaseId(4), on(Side::Prefill, 0), now));
    assert_eq!(held(gateway, 1), Ok((p, Some((d0, 2)), 1_000)));
    assert_eq!(held(gateway, 2), Ok((p, Some((d2, 5)), 2_000)));
    assert_eq!(held(GatewayId(2), 1), Err(NoLease));
    assert_eq!(held(gateway, 3), Err(PrefillNotHeld));
    assert_eq!(held(gateway, 4), Err(NotChosen));
    assert_eq!(held(gateway, 5), Err(NotChosen));
    let moved = DecodeSide {
        picked: PickRecord::default(),
        ..decode_side(d1)
    };
    assert_eq!(store.issue_decode(gateway, LeaseId(2), moved, now), Ok(()));
    assert_eq!(held(gateway, 2), Err(DecodeStands));
    assert_eq!(
        store.issue_decode(gateway, LeaseId(2), moved, now),
        Err(DecodeStands)
    );
    // Taking the call back restores the original decode and rank at the dispatched index.
    assert!(store.take_back_decode(gateway, LeaseId(2), ReleaseReason::Abandoned));
    assert_eq!(held(gateway, 2), Ok((p, Some((d2, 5)), 2_000)));
}

/// The first decision sets the canary flag and prefill row. Without one they use `(false, 0)`.
#[cfg(feature = "controller")]
#[test]
fn the_held_pair_says_its_decisions_word_of_the_canary_through_an_issue_and_its_take_back() {
    let store = hosted(MemoryStore::new());
    let keys = ["http://p:1", "http://d0:1", "http://d1:1"];
    let [p, d0, d1] = keys.map(|key| ready(&store, key));
    let (gateway, now) = (GatewayId(1), Instant::now());
    store.set_term(1);
    let decided = |said: (bool, u64)| {
        let (record, decode) = chosen_pair(0, p, &[d0, d1], now);
        let lease = store.issue_decided_pair(record, decode, said, |_| ());
        lease.expect("minted under the store's term").id
    };
    let (taken, left, whole) = (decided((true, 7)), decided((false, 9)), LeaseId(900));
    issue_pair(&store, chosen_pair(whole.0, p, &[d0, d1], now)).expect("the key is free");
    for id in [taken, left, whole] {
        assert!(store.dispatched(gateway, id, on(Side::Prefill, 0), now));
    }
    let says = |id: LeaseId| {
        let held = store.held_pair(gateway, id);
        held.map(|held| (held.canary, held.prefill_row))
    };
    assert_eq!(
        [says(taken), says(left), says(whole)],
        [Ok((true, 7)), Ok((false, 9)), Ok((false, 0))]
    );
    let moved = DecodeSide {
        picked: PickRecord::default(),
        ..decode_side(d1)
    };
    assert_eq!(store.issue_decode(gateway, taken, moved, now), Ok(()));
    assert_eq!(says(taken), Err(DecodeRefused::DecodeStands));
    assert!(store.take_back_decode(gateway, taken, ReleaseReason::Abandoned));
    assert_eq!(says(taken), Ok((true, 7)));
}

/// For a pick outside the store, check without issuing. `None` means the lease accepts a decode.
#[cfg(feature = "controller")]
#[test]
fn a_decodes_refusal_is_read_behind_what_was_handed_at_its_leases_file() {
    use DecodeRefused::{NoLease, PrefillNotHeld};

    let store = Arc::new(hosted(MemoryStore::new()));
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (gateway, id, now) = (GatewayId(1), LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    issue_pair(&store, chosen_pair(id.0, p, &[d], now)).expect("the key is free");
    assert_eq!(store.decode_refused(gateway, id), Some(PrefillNotHeld));
    assert!(store.dispatched(gateway, id, on(Side::Prefill, 0), now));
    assert_eq!(store.decode_refused(gateway, id), None);
    let decode = sides(&store, 1).map(|(_, decode)| decode);
    assert_eq!(decode, Some(LeaseState::Chosen), "the read issued nothing");
    // The read must apply this queued release under the lease file's turn before checking.
    let hand = Hand::new(gateway);
    let at_work = store.at_work();
    store.hand(&hand, id, GONE);
    assert_eq!(booked(&store, &[p, d]), [1, 0], "the release waits");
    assert_eq!(store.decode_refused(gateway, id), Some(NoLease));
    assert_eq!(booked(&store, &[p, d]), [0, 0], "the read applied it");
    drop(at_work);
}

/// The refusal check follows the lease ID even when the caller acts at another file.
#[cfg(feature = "controller")]
#[test]
fn a_decodes_refusal_is_read_at_the_file_its_leases_id_names() {
    let store = MemoryStore::new().with_decision_slots(2);
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (gateway, now) = (GatewayId(1), Instant::now());
    store.set_term(1);
    let id = LeaseId(1 << 20 | 2);
    assert_eq!(store.file_of(id), 1);
    issue_pair(&store, chosen_pair(id.0, p, &[d], now)).expect("the key is free");
    assert!(store.dispatched(gateway, id, on(Side::Prefill, 0), now));
    assert_eq!(store.decode_refused(gateway, id), None);
}

/// The place counts decode issues so a stale undo cannot free a later booking.
#[cfg(feature = "controller")]
#[test]
fn an_undo_takes_back_its_own_issue_of_a_decode_side_and_no_other() {
    let store = hosted(MemoryStore::new());
    let [p, d0, d1] = ["http://p:1", "http://d0:1", "http://d1:1"].map(|key| ready(&store, key));
    let (gateway, id, now) = (GatewayId(1), LeaseId(1), Instant::now());
    store.set_term(1);
    issue_pair(&store, chosen_pair(id.0, p, &[d0, d1], now)).expect("the key is free");
    assert!(store.dispatched(gateway, id, on(Side::Prefill, 0), now));
    let file = || {
        let sides = MemoryStore::sides(&store, gateway, id);
        (sides, booked(&store, &[p, d0, d1]))
    };
    let chosen = file();
    assert_eq!(chosen.1, [1, 0, 0]);
    let call = || {
        let issued = store.issue_decided_decode(gateway, id, decode_side(d1), now, |_| ());
        issued.expect("the prefill holds the chosen side").1
    };
    let first = call();
    assert_eq!(file().1, [1, 0, 1]);
    assert!(store.take_back_decode(gateway, id, ReleaseReason::Abandoned));
    assert_eq!(file(), chosen);
    assert!(store.tell_through(heard));
    drop(told_sides());
    let late = ReleaseReason::LateDecision;
    let undo = |issue| store.unissue_decode(gateway, id, issue, late);
    assert!(!undo(first), "its issue ended");
    assert_eq!(file(), chosen);
    let second = call();
    let issued = file();
    assert_eq!(issued.1, [1, 0, 1]);
    assert!(!undo(first), "another's issue");
    assert_eq!(file(), issued);
    assert!(told_sides().is_empty());
    assert!(undo(second));
    assert_eq!(file(), chosen);
    assert!(!undo(second), "undone once");
    let told: Vec<_> = told_sides().into_iter().map(|(_, said)| said).collect();
    assert_eq!(told, [Said::Released(Some(Side::Decode), late)]);
    // Undoing the current issue after prefill ends removes the pair or the choice would linger.
    let third = call();
    let gone = ReleaseReason::ClientGone;
    assert!(store.released(gateway, id, Some(Side::Prefill), gone));
    assert!(file().0.is_some(), "the issued decode stands");
    assert!(undo(third));
    assert_eq!(file(), (None, vec![0, 0, 0]));
}

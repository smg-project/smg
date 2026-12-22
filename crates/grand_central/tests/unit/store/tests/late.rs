use super::*;
use crate::tracking::lease::{REMEMBERED, REMEMBERED_FOR};

const GATEWAY: GatewayId = GatewayId(1);

const SENT: Dispatch = Dispatch {
    target_index: 0,
    side: Side::Single,
    since_decision_micros: 0,
};

fn bed() -> (MemoryStore, WorkerId) {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    (store, a)
}

fn ended(
    store: &MemoryStore,
    a: WorkerId,
    ids: std::ops::RangeInclusive<u64>,
    t0: Instant,
) -> Instant {
    let leases = usize::try_from(ids.end() - ids.start() + 1).expect("a case's count");
    for id in ids {
        store
            .issue(booking(GATEWAY, id, a, t0))
            .expect("the key is free");
    }
    let end = t0 + Duration::from_secs(2);
    assert_eq!(
        store.expire(end).len(),
        leases,
        "each waited out its second"
    );
    end
}

#[test]
fn a_dispatch_behind_4097_ends_meets_no_lease_for_the_first_and_files_the_second_again() {
    let (store, a) = bed();
    let ends = REMEMBERED as u64 + 1;
    let end = ended(&store, a, 1..=ends, Instant::now());
    assert_eq!(in_flight(&store), [(a, 0)], "each end gave its count back");
    assert_eq!(store.remembered(), (REMEMBERED, REMEMBERED));
    assert!(
        !store.dispatched(GATEWAY, LeaseId(1), SENT, end),
        "the first end left at the 4,097th"
    );
    assert!(store.dispatched(GATEWAY, LeaseId(2), SENT, end));
    assert!(store.dispatched(GATEWAY, LeaseId(ends), SENT, end));
    assert_eq!(in_flight(&store), [(a, 2)], "a lease filed again is booked");
    assert_eq!(store.live(GATEWAY), 2);
}

#[test]
fn a_dispatch_one_second_inside_the_age_files_its_lease_again_and_one_at_the_age_meets_none() {
    let (store, a) = bed();
    let end = ended(&store, a, 1..=2, Instant::now());
    assert_eq!(REMEMBERED_FOR, Duration::from_secs(120));
    let inside = end + REMEMBERED_FOR - Duration::from_secs(1);
    assert!(store.dispatched(GATEWAY, LeaseId(1), SENT, inside));
    assert!(
        !store.dispatched(GATEWAY, LeaseId(2), SENT, end + REMEMBERED_FOR),
        "at its age"
    );
    let filed = store.get(GATEWAY, LeaseId(1)).expect("on file again");
    assert_eq!(filed.state, LeaseState::Dispatched { at: inside });
    assert_eq!(in_flight(&store), [(a, 1)]);
    assert!(store.completed(GATEWAY, LeaseId(1), &done(Side::Single)));
    assert_eq!(in_flight(&store), [(a, 0)]);
    assert!(!store.dispatched(GATEWAY, LeaseId(1), SENT, inside));
}

#[test]
fn a_late_dispatch_that_names_no_target_of_the_pick_files_nothing() {
    let (store, a) = bed();
    let end = ended(&store, a, 1..=1, Instant::now());
    let outside = Dispatch {
        target_index: 7,
        ..SENT
    };
    assert!(!store.dispatched(GATEWAY, LeaseId(1), outside, end));
    assert_eq!(in_flight(&store), [(a, 0)], "nothing is booked");
    assert_eq!(store.remembered(), (1, 1), "the lease stays remembered");
    assert!(store.dispatched(GATEWAY, LeaseId(1), SENT, end));
    assert_eq!(in_flight(&store), [(a, 1)]);
}

#[test]
fn the_sweep_is_asked_at_the_first_remembered_leases_age_and_lets_the_aged_go() {
    let (store, a) = bed();
    let end = ended(&store, a, 1..=3, Instant::now());
    assert_eq!(store.remembered(), (3, 3));
    let inside = end + REMEMBERED_FOR - Duration::from_secs(1);
    assert!(store.expire(inside).is_empty());
    assert_eq!(store.remembered(), (3, 3), "inside their age");
    assert!(
        store.expire(end + REMEMBERED_FOR).is_empty(),
        "no lease ends"
    );
    assert_eq!(store.remembered(), (0, 0), "the sweep let them go");
}

#[test]
fn a_release_or_an_end_that_names_a_remembered_lease_finds_none_and_the_file_forgets_it() {
    let (store, a) = bed();
    let end = ended(&store, a, 1..=4, Instant::now());
    let gone = ReleaseReason::ClientGone;
    assert!(!store.released(GATEWAY, LeaseId(1), None, gone));
    assert!(!store.released(GATEWAY, LeaseId(2), Some(Side::Single), gone));
    assert!(!store.completed(GATEWAY, LeaseId(3), &done(Side::Single)));
    assert_eq!(store.remembered().0, 1, "the three they named are gone");
    for id in 1..=3 {
        assert!(!store.dispatched(GATEWAY, LeaseId(id), SENT, end), "{id}");
    }
    assert!(store.dispatched(GATEWAY, LeaseId(4), SENT, end));
    assert_eq!(in_flight(&store), [(a, 1)]);
}

#[test]
fn a_gateway_that_is_let_go_or_restored_takes_what_the_file_remembers_of_it() {
    let (store, a) = bed();
    let t0 = Instant::now();
    let (gone, restored, stays) = (GatewayId(1), GatewayId(2), GatewayId(3));
    for gateway in [gone, restored, stays] {
        store
            .issue(booking(gateway, 1, a, t0))
            .expect("the key is free");
    }
    let end = t0 + Duration::from_secs(2);
    assert_eq!(store.expire(end).len(), 3);
    assert_eq!(store.drop_gateways(&[gone]), [0], "none of it is on file");
    assert_eq!(store.restore(restored, &[]), 0);
    assert_eq!(store.remembered().0, 1);
    assert!(!store.dispatched(gone, LeaseId(1), SENT, end));
    assert!(!store.dispatched(restored, LeaseId(1), SENT, end));
    assert!(store.dispatched(stays, LeaseId(1), SENT, end));
}

#[test]
fn a_file_emptied_by_a_restore_remembers_nothing() {
    let (store, a) = bed();
    let end = ended(&store, a, 1..=2, Instant::now());
    assert_eq!(store.remembered(), (2, 2));
    let mut cut = hosted(MemoryStore::new()).checkpoint();
    cut.at.term = 2;
    assert!(store.restore_from(cut));
    assert_eq!(store.remembered(), (0, 0));
    assert!(!store.dispatched(GATEWAY, LeaseId(1), SENT, end));
}

#[test]
fn a_record_filed_under_a_remembered_key_replaces_what_the_file_remembers() {
    let (store, a) = bed();
    let t0 = Instant::now();
    let end = ended(&store, a, 1..=1, t0);
    store
        .issue(booking(GATEWAY, 1, a, end))
        .expect("the key is free");
    assert_eq!(store.remembered().0, 0);
    assert!(store.released(GATEWAY, LeaseId(1), None, ReleaseReason::ClientGone));
    assert!(!store.dispatched(GATEWAY, LeaseId(1), SENT, end));
    assert_eq!(in_flight(&store), [(a, 0)]);
}

#[test]
fn a_late_dispatch_is_told_with_the_lease_as_its_deadlines_end_left_it() {
    let (store, a) = bed();
    store.tell_through(heard);
    let end = ended(&store, a, 1..=3, Instant::now());
    let abandoned = Said::Released(None, ReleaseReason::Abandoned);
    assert_eq!(told_ids(), [1, 2, 3].map(|id| (id, abandoned)));
    let hand = Hand::new(GATEWAY);
    let late = Said::Dispatched(SENT, end + Duration::from_secs(30));
    store.hand(&hand, LeaseId(1), late);
    let told = told_sides();
    let [(found, said)] = told[..] else {
        panic!("one word: {told:?}");
    };
    assert_eq!(said, late);
    let left = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(
        (found.record.lease.id, found.record.state),
        (LeaseId(1), left)
    );
    assert_eq!(in_flight(&store), [(a, 1)]);
    let ended = Said::Completed(done(Side::Single));
    store.hand(&hand, LeaseId(1), ended);
    assert_eq!(told_ids(), [(1, ended)]);
    assert_eq!(in_flight(&store), [(a, 0)]);
    store.hand(&hand, LeaseId(2), GONE);
    store.hand(&hand, LeaseId(3), ended);
    assert!(told_ids().is_empty());
    assert_eq!(store.remembered().0, 0);
    store.hand(&hand, LeaseId(2), late);
    store.hand(&hand, LeaseId(3), late);
    assert!(told_ids().is_empty());
    assert_eq!(in_flight(&store), [(a, 0)]);
}

#[test]
fn a_dispatch_a_lease_on_file_took_nothing_of_files_no_remembered_lease_over_it() {
    let (store, a) = bed();
    let id = 1 << 32 | 1;
    let end = ended(&store, a, id..=id, Instant::now());
    assert_eq!(store.remembered(), (1, 1));
    let record = LeaseRecord {
        target: a,
        ..lease(GATEWAY, 0, 1, end)
    };
    let minted = store.issue_decided(record, |_| ());
    let minted = minted.expect("minted under the store's term");
    assert_eq!(minted.id, LeaseId(id), "the mint names the id filed first");
    let hand = Hand::new(GATEWAY);
    let sent = Said::Dispatched(SENT, end);
    store.hand(&hand, LeaseId(id), sent);
    // Sent twice on purpose: the lease on file takes nothing of the second dispatch.
    store.hand(&hand, LeaseId(id), sent);
    assert_eq!(store.remembered(), (1, 1), "nothing is filed over it");
    let filed = store.get(GATEWAY, LeaseId(id)).expect("on file");
    assert_eq!(filed.state, LeaseState::Dispatched { at: end });
    assert_eq!(filed.request, record.request, "the minted lease's record");
    assert_eq!(in_flight(&store), [(a, 1)]);
    store.hand(&hand, LeaseId(id), Said::Completed(done(Side::Single)));
    assert!(store.get(GATEWAY, LeaseId(id)).is_none());
    assert_eq!(store.remembered(), (1, 1));
    assert_eq!(in_flight(&store), [(a, 0)]);
    store.hand(&hand, LeaseId(id), sent);
    let filed = store.get(GATEWAY, LeaseId(id)).expect("filed again");
    assert_eq!(filed.state, LeaseState::Dispatched { at: end });
    assert_eq!(store.remembered().0, 0);
    assert_eq!(in_flight(&store), [(a, 1)]);
}

#[test]
fn a_pair_the_deadline_took_whole_is_filed_again_by_its_prefills_dispatch() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (id, t0) = (LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    issue_pair(&store, pair(id.0, p, &[d], t0)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    let end = t0 + Duration::from_secs(2);
    assert_eq!(store.expire(end).len(), 1);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);

    assert!(
        !store.dispatched(GATEWAY, id, on(Side::Single, 0), end),
        "a single side said for a pair"
    );
    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), end));
    assert_eq!(booked(&store, &[p, d]), [1, 1], "each side that waited");
    let sides = store.sides(GATEWAY, id).expect("on file again");
    assert_eq!(sides.record.state, LeaseState::Dispatched { at: end });
    assert_eq!(sides.record.dispatch_deadline, end + DISPATCH_TTL);
    let decode = sides.decode.expect("its decode side beside it");
    assert_eq!(decode.state, LeaseState::ISSUED);

    assert!(store.dispatched(GATEWAY, id, on(Side::Decode, 0), end));
    assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
    assert!(store.completed(GATEWAY, id, &done(Side::Decode)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

#[test]
fn a_pair_the_deadline_took_whole_is_filed_again_by_its_decodes_dispatch() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (id, t0) = (LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    issue_pair(&store, pair(id.0, p, &[d], t0)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 1);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);

    let late = end + Duration::from_secs(10);
    assert!(
        store.dispatched(GATEWAY, id, on(Side::Decode, 0), late),
        "decode-first parallel dispatch recovers an expired pair"
    );
    assert_eq!(booked(&store, &[p, d]), [1, 1], "each side that waited");
    let sides = store.sides(GATEWAY, id).expect("on file again");
    assert_eq!(sides.record.state, LeaseState::ISSUED);
    assert_eq!(sides.record.dispatch_deadline, late + DISPATCH_TTL);
    let decode = sides.decode.expect("its decode side beside it");
    assert_eq!(decode.state, LeaseState::Dispatched { at: late });

    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), late));
    let sides = store.sides(GATEWAY, id).expect("both sides dispatched");
    assert_eq!(sides.record.state, LeaseState::Dispatched { at: late });
    assert_eq!(
        sides.decode.map(|side| side.state),
        Some(LeaseState::Dispatched { at: late })
    );

    assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
    assert_eq!(booked(&store, &[p, d]), [0, 1]);
    let sweep1 = late + DISPATCH_TTL + Duration::from_secs(1);
    let sweep2 = sweep1 + DISPATCH_TTL + Duration::from_secs(1);
    assert!(store.expire(sweep1).is_empty(), "decode stays dispatched");
    assert!(store.expire(sweep2).is_empty(), "decode not abandoned");
    assert_eq!(booked(&store, &[p, d]), [0, 1]);
    assert_eq!(store.live(GATEWAY), 1);

    assert!(store.completed(GATEWAY, id, &done(Side::Decode)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

#[test]
fn a_chosen_decode_stands_chosen_in_a_pair_filed_again() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (id, t0) = (LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    issue_pair(&store, chosen_pair(id.0, p, &[d], t0)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 1);
    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), end));
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    let decode = store.sides(GATEWAY, id).and_then(|sides| sides.decode);
    assert_eq!(decode.map(|decode| decode.state), Some(LeaseState::Chosen));
    assert!(store.dispatched(GATEWAY, id, on(Side::Decode, 0), end));
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
}

#[test]
fn a_chosen_decode_dispatch_files_an_expired_pair_ahead_of_its_waiting_prefill() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (id, t0) = (LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    issue_pair(&store, chosen_pair(id.0, p, &[d], t0)).expect("the key is free");
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 1);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);

    let late = end + Duration::from_secs(10);
    assert!(
        store.dispatched(GATEWAY, id, on(Side::Decode, 0), late),
        "decode-first parallel dispatch recovers an expired after-prefill pair"
    );
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    let sides = store.sides(GATEWAY, id).expect("on file again");
    assert_eq!(sides.record.state, LeaseState::ISSUED);
    assert_eq!(sides.record.dispatch_deadline, late + DISPATCH_TTL);
    assert_eq!(
        sides.decode.map(|side| side.state),
        Some(LeaseState::Dispatched { at: late })
    );

    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), late));
    assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
    assert_eq!(booked(&store, &[p, d]), [0, 1]);
    assert_eq!(
        store
            .sides(GATEWAY, id)
            .and_then(|sides| sides.decode)
            .map(|side| side.state),
        Some(LeaseState::Dispatched { at: late })
    );
    let sweep1 = late + DISPATCH_TTL + Duration::from_secs(1);
    let sweep2 = sweep1 + DISPATCH_TTL + Duration::from_secs(1);
    assert!(store.expire(sweep1).is_empty(), "decode stays dispatched");
    assert!(store.expire(sweep2).is_empty(), "decode not abandoned");
    assert_eq!(booked(&store, &[p, d]), [0, 1]);
    assert_eq!(store.live(GATEWAY), 1);

    assert!(store.completed(GATEWAY, id, &done(Side::Decode)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

#[cfg(feature = "controller")]
#[test]
fn a_pair_filed_again_says_its_first_decisions_word_of_the_canary() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let t0 = Instant::now();
    MemoryStore::set_term(&store, 1);
    let decided = |said: (bool, u64, u32)| {
        let (record, decode) = chosen_pair(0, p, &[d], t0);
        let lease = store.issue_decided_pair(record, decode, said, |_| ());
        lease.expect("minted under the store's term").id
    };
    let (taken, left) = (decided((true, 7, 32)), decided((false, 0, 0)));
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 2, "each waited out its deadline");
    for id in [taken, left] {
        assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), end));
    }
    let says = |id: LeaseId| {
        let held = store.held_pair(GATEWAY, id);
        held.map(|held| (held.canary, held.prefill_row))
    };
    assert_eq!([says(taken), says(left)], [Ok((true, 7)), Ok((false, 0))]);
}

#[test]
fn a_pair_one_side_of_which_had_ended_is_filed_again_by_the_side_that_waited() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let t0 = Instant::now();
    MemoryStore::set_term(&store, 1);
    let (sent, given_up) = (LeaseId(1), LeaseId(2));
    issue_pair(&store, pair(sent.0, p, &[d], t0)).expect("the key is free");
    issue_pair(&store, pair(given_up.0, p, &[d], t0)).expect("the key is free");
    assert!(store.dispatched(GATEWAY, sent, on(Side::Prefill, 0), t0));
    assert!(store.completed(GATEWAY, sent, &done(Side::Prefill)));
    let gone = ReleaseReason::ClientGone;
    assert!(store.released(GATEWAY, given_up, Some(Side::Decode), gone));
    let first = t0 + Duration::from_secs(2);
    let ended = store.expire(first);
    assert_eq!(ended.len(), 1, "the prefill whose decode was given up");
    assert_eq!(ended[0].record.lease.id, given_up);
    let second = first + DISPATCH_TTL;
    assert_eq!(
        store.expire(second).len(),
        1,
        "the decode behind its prefill"
    );
    assert_eq!((store.live(GATEWAY), store.remembered()), (0, (2, 2)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);

    assert!(!store.dispatched(GATEWAY, sent, on(Side::Prefill, 0), second));
    assert!(!store.dispatched(GATEWAY, given_up, on(Side::Decode, 0), second));
    assert_eq!(booked(&store, &[p, d]), [0, 0], "nothing is booked");
    assert_eq!(store.remembered().0, 2, "both stay remembered");

    assert!(store.dispatched(GATEWAY, sent, on(Side::Decode, 0), second));
    assert_eq!(booked(&store, &[p, d]), [0, 1], "the decode that waited");
    let sides = store.sides(GATEWAY, sent).expect("on file again");
    assert_eq!(sides.record.state, LeaseState::Completed);
    let decode = sides.decode.map(|decode| decode.state);
    assert_eq!(decode, Some(LeaseState::Dispatched { at: second }));

    assert!(store.dispatched(GATEWAY, given_up, on(Side::Prefill, 0), second));
    assert_eq!(booked(&store, &[p, d]), [1, 1], "the prefill that waited");
    let sides = store.sides(GATEWAY, given_up).expect("on file again");
    assert_eq!(sides.record.state, LeaseState::Dispatched { at: second });
    let decode = sides.decode.map(|decode| decode.state);
    assert_eq!(decode, Some(LeaseState::Released(gone)));

    assert!(store.completed(GATEWAY, sent, &done(Side::Decode)));
    assert!(store.completed(GATEWAY, given_up, &done(Side::Prefill)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

#[test]
fn a_decodes_late_dispatch_names_a_target_of_the_decodes_own_pick() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let e = ready(&store, "http://e:1");
    let (id, t0) = (LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    issue_pair(&store, chosen_pair(id.0, p, &[d, e], t0)).expect("the key is free");
    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), t0));
    assert_eq!(store.issue_decode(GATEWAY, id, decode_side(e), t0), Ok(()));
    assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 1, "the decode the call issued");
    assert_eq!((store.live(GATEWAY), store.remembered()), (0, (1, 1)));

    assert!(!store.dispatched(GATEWAY, id, on(Side::Decode, 1), end));
    assert_eq!(booked(&store, &[p, d, e]), [0, 0, 0], "nothing is booked");
    assert_eq!(store.remembered(), (1, 1), "the lease stays remembered");
    assert!(store.dispatched(GATEWAY, id, on(Side::Decode, 0), end));
    assert_eq!(booked(&store, &[p, d, e]), [0, 0, 1], "the call's decode");
    assert!(store.completed(GATEWAY, id, &done(Side::Decode)));
    assert_eq!(booked(&store, &[p, d, e]), [0, 0, 0]);
}

#[test]
fn a_decodes_late_dispatch_is_told_with_the_pair_as_its_deadlines_end_left_it() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (id, t0) = (LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    store.tell_through(heard);
    issue_pair(&store, pair(id.0, p, &[d], t0)).expect("the key is free");
    let hand = Hand::new(GATEWAY);
    store.hand(&hand, id, Said::Dispatched(on(Side::Prefill, 0), t0));
    store.hand(&hand, id, Said::Completed(done(Side::Prefill)));
    let first = t0 + Duration::from_secs(2);
    assert!(store.expire(first).is_empty(), "the decode's own deadline");
    let second = first + DISPATCH_TTL;
    assert_eq!(store.expire(second).len(), 1);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    drop(told_sides());

    let late = Said::Dispatched(on(Side::Decode, 0), second + Duration::from_secs(30));
    store.hand(&hand, id, late);
    let told = told_sides();
    let [(found, said)] = told[..] else {
        panic!("one word: {told:?}");
    };
    assert_eq!(said, late);
    let left = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(found.record.state, LeaseState::Completed);
    assert_eq!(found.decode.map(|decode| decode.state), Some(left));
    assert_eq!(booked(&store, &[p, d]), [0, 1]);
    let ended = Said::Completed(done(Side::Decode));
    store.hand(&hand, id, ended);
    assert_eq!(told_ids(), [(1, ended)]);
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
}

fn pair_bed() -> (MemoryStore, WorkerId, WorkerId) {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    MemoryStore::set_term(&store, 1);
    (store, p, d)
}

fn ended_beside_a_side_in_flight(
    store: &MemoryStore,
    p: WorkerId,
    d: WorkerId,
) -> (LeaseId, LeaseId, Instant) {
    let t0 = Instant::now();
    let (called, first) = (LeaseId(1), LeaseId(2));
    issue_pair(store, chosen_pair(called.0, p, &[d], t0)).expect("the key is free");
    assert!(store.dispatched(GATEWAY, called, on(Side::Prefill, 0), t0));
    let issued = store.issue_decode(GATEWAY, called, decode_side(d), t0);
    assert_eq!(issued, Ok(()));
    issue_pair(store, pair(first.0, p, &[d], t0)).expect("the key is free");
    assert!(store.dispatched(GATEWAY, first, on(Side::Decode, 0), t0));
    assert_eq!(booked(store, &[p, d]), [2, 2]);
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 2, "the side of each that waited");
    assert_eq!((store.live(GATEWAY), store.remembered()), (2, (2, 2)));
    assert_eq!(booked(store, &[p, d]), [1, 1]);
    (called, first, end)
}

#[test]
fn a_side_the_deadline_ends_beside_one_in_flight_is_taken_up_again_on_file() {
    let (store, p, d) = pair_bed();
    let (called, first, end) = ended_beside_a_side_in_flight(&store, p, d);
    assert!(store.dispatched(GATEWAY, called, on(Side::Prefill, 0), end));
    assert!(store.dispatched(GATEWAY, first, on(Side::Decode, 0), end));
    assert_eq!(booked(&store, &[p, d]), [1, 1], "the side in flight again");
    assert_eq!(store.remembered().0, 2);

    let late = end + Duration::from_secs(30);
    assert!(store.dispatched(GATEWAY, called, on(Side::Decode, 0), late));
    assert_eq!(booked(&store, &[p, d]), [1, 2], "the call's decode");
    assert!(store.dispatched(GATEWAY, first, on(Side::Prefill, 0), late));
    assert_eq!(booked(&store, &[p, d]), [2, 2], "the prefill");
    assert_eq!((store.live(GATEWAY), store.remembered().0), (2, 0));
    let sent = LeaseState::Dispatched { at: late };
    let sides = store.sides(GATEWAY, called).expect("on file");
    assert_eq!(sides.decode.map(|decode| decode.state), Some(sent));
    let sides = store.sides(GATEWAY, first).expect("on file");
    assert_eq!(sides.record.state, sent);

    for id in [called, first] {
        assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
        assert!(store.completed(GATEWAY, id, &done(Side::Decode)));
    }
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

#[test]
fn a_side_the_deadline_ended_is_filed_again_behind_the_end_of_the_side_in_flight() {
    let (store, p, d) = pair_bed();
    let (called, first, end) = ended_beside_a_side_in_flight(&store, p, d);
    let gone = ReleaseReason::ClientGone;
    assert!(store.completed(GATEWAY, called, &done(Side::Prefill)));
    assert!(store.released(GATEWAY, first, Some(Side::Decode), gone));
    assert_eq!((store.live(GATEWAY), store.remembered()), (0, (2, 2)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);

    let late = end + Duration::from_secs(30);
    assert!(store.dispatched(GATEWAY, called, on(Side::Decode, 0), late));
    assert!(store.dispatched(GATEWAY, first, on(Side::Prefill, 0), late));
    assert_eq!(booked(&store, &[p, d]), [1, 1], "each side that waited");
    let sides = store.sides(GATEWAY, called).expect("on file again");
    assert_eq!(sides.record.state, LeaseState::Completed);
    let sides = store.sides(GATEWAY, first).expect("on file again");
    let decode = sides.decode.map(|decode| decode.state);
    assert_eq!(decode, Some(LeaseState::Released(gone)));
    assert!(store.completed(GATEWAY, called, &done(Side::Decode)));
    assert!(store.completed(GATEWAY, first, &done(Side::Prefill)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

#[test]
fn a_word_on_the_side_the_deadline_ended_ends_what_the_file_remembers_of_it() {
    let (store, p, d) = pair_bed();
    let (called, first, end) = ended_beside_a_side_in_flight(&store, p, d);
    let gone = ReleaseReason::ClientGone;
    assert!(store.completed(GATEWAY, called, &done(Side::Decode)));
    assert!(store.released(GATEWAY, first, Some(Side::Prefill), gone));
    assert_eq!((store.live(GATEWAY), store.remembered().0), (2, 0));

    let late = end + Duration::from_secs(30);
    assert!(store.dispatched(GATEWAY, called, on(Side::Decode, 0), late));
    assert!(store.dispatched(GATEWAY, first, on(Side::Prefill, 0), late));
    assert_eq!(booked(&store, &[p, d]), [1, 1], "each side stays ended");
    assert!(store.completed(GATEWAY, called, &done(Side::Prefill)));
    assert!(store.completed(GATEWAY, first, &done(Side::Decode)));
    assert_eq!(store.remembered().0, 0, "the last end writes nothing");
    assert!(!store.dispatched(GATEWAY, called, on(Side::Decode, 0), late));
    assert!(!store.dispatched(GATEWAY, first, on(Side::Prefill, 0), late));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
}

#[test]
fn a_lease_that_leaves_whole_or_by_an_abandoned_side_takes_no_late_dispatch() {
    let (store, p, d) = pair_bed();
    let (called, first, end) = ended_beside_a_side_in_flight(&store, p, d);
    let late = end + Duration::from_secs(30);
    assert!(store.released(GATEWAY, called, None, ReleaseReason::ClientGone));
    assert_eq!(store.remembered().0, 2, "no end of the side is written");
    assert!(!store.dispatched(GATEWAY, called, on(Side::Decode, 0), late));
    assert_eq!(store.remembered().0, 1, "it leaves at that word");

    let abandoned = ReleaseReason::Abandoned;
    assert!(store.released(GATEWAY, first, Some(Side::Decode), abandoned));
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
    assert!(!store.dispatched(GATEWAY, first, on(Side::Prefill, 0), late));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
}

#[test]
fn a_side_is_taken_up_at_a_target_of_its_own_pick_and_inside_its_age() {
    let (store, p, d) = pair_bed();
    let (called, first, end) = ended_beside_a_side_in_flight(&store, p, d);
    let inside = end + REMEMBERED_FOR - Duration::from_secs(1);
    assert!(store.dispatched(GATEWAY, called, on(Side::Decode, 1), inside));
    assert_eq!(booked(&store, &[p, d]), [1, 1], "no target there");
    assert_eq!(store.remembered().0, 2, "the lease stays remembered");
    assert!(store.dispatched(GATEWAY, called, on(Side::Decode, 0), inside));
    assert_eq!(booked(&store, &[p, d]), [1, 2]);

    assert!(store.dispatched(GATEWAY, first, on(Side::Prefill, 0), end + REMEMBERED_FOR));
    assert_eq!(booked(&store, &[p, d]), [1, 2], "at its age");
    let sides = store.sides(GATEWAY, first).expect("on file");
    let left = LeaseState::Released(ReleaseReason::Abandoned);
    assert_eq!(sides.record.state, left);
}

#[cfg(feature = "controller")]
#[test]
fn a_side_of_a_lease_on_file_that_bears_no_mark_is_not_taken_up() {
    let (store, p, d) = pair_bed();
    let t0 = Instant::now();
    let id = LeaseId(1 << 32 | 1);
    issue_pair(&store, pair(id.0, p, &[d], t0)).expect("the key is free");
    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), t0));
    assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
    let first = t0 + Duration::from_secs(2);
    assert!(store.expire(first).is_empty(), "the decode's own deadline");
    let second = first + DISPATCH_TTL;
    assert_eq!(store.expire(second).len(), 1);
    assert_eq!(store.remembered(), (1, 1));

    let (record, decode) = pair(0, p, &[d], second);
    let minted = store.issue_decided_pair(record, decode, (false, 0, 0), |_| ());
    let minted = minted.expect("minted under the store's term");
    assert_eq!(minted.id, id, "the mint names the id filed first");
    let abandoned = ReleaseReason::Abandoned;
    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), second));
    assert!(store.released(GATEWAY, id, Some(Side::Decode), abandoned));
    assert_eq!(booked(&store, &[p, d]), [1, 0]);
    assert!(store.dispatched(GATEWAY, id, on(Side::Decode, 0), second));
    assert_eq!(booked(&store, &[p, d]), [1, 0], "nothing is taken up");
    assert_eq!(store.remembered(), (1, 1), "the other stays remembered");
    let decode = store.sides(GATEWAY, id).and_then(|sides| sides.decode);
    let left = LeaseState::Released(abandoned);
    assert_eq!(decode.map(|decode| decode.state), Some(left));
}

#[test]
fn a_frames_late_dispatch_of_a_side_taken_up_is_told_with_the_lease_as_it_stood() {
    let (store, p, d) = pair_bed();
    store.tell_through(heard);
    let (called, first, end) = ended_beside_a_side_in_flight(&store, p, d);
    drop(told_sides());
    let hand = Hand::new(GATEWAY);
    let when = end + Duration::from_secs(30);
    let left = LeaseState::Released(ReleaseReason::Abandoned);
    let flies = |state: LeaseState| matches!(state, LeaseState::Dispatched { .. });
    store.hand(&hand, called, Said::Dispatched(on(Side::Prefill, 0), when));
    store.hand(&hand, first, Said::Dispatched(on(Side::Decode, 0), when));
    assert!(told_sides().is_empty(), "the side in flight, said again");
    assert_eq!(booked(&store, &[p, d]), [1, 1]);
    assert_eq!(store.remembered().0, 2);

    let late = Said::Dispatched(on(Side::Decode, 0), when);
    store.hand(&hand, called, late);
    let told = told_sides();
    let [(found, said)] = told[..] else {
        panic!("one word: {told:?}");
    };
    assert_eq!(said, late);
    assert!(flies(found.record.state), "the prefill in flight");
    assert_eq!(found.decode.map(|decode| decode.state), Some(left));

    let late = Said::Dispatched(on(Side::Prefill, 0), when);
    store.hand(&hand, first, late);
    let told = told_sides();
    let [(found, said)] = told[..] else {
        panic!("one word: {told:?}");
    };
    assert_eq!(said, late);
    assert_eq!(found.record.state, left);
    assert!(found.decode.is_some_and(|decode| flies(decode.state)));
    assert_eq!(booked(&store, &[p, d]), [2, 2]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (2, 0));
}

#[cfg(feature = "controller")]
#[test]
fn a_calls_decode_taken_up_again_keeps_the_chosen_side_the_call_replaced() {
    let (store, p, d) = pair_bed();
    store.tell_through(heard);
    let (t0, hand) = (Instant::now(), Hand::new(GATEWAY));
    let [taken_up, named, left] = [1, 2, 3].map(LeaseId);
    for id in [taken_up, named, left] {
        issue_pair(&store, chosen_pair(id.0, p, &[d], t0)).expect("the key is free");
        assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), t0));
        let issued = store.issue_decode(GATEWAY, id, decode_side(d), t0);
        assert_eq!(issued, Ok(()));
    }
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 3, "each call's decode");
    drop(told_sides());
    let when = end + Duration::from_secs(30);
    let late = Said::Dispatched(on(Side::Decode, 0), when);
    let gone = Said::Released(Some(Side::Decode), ReleaseReason::ClientGone);
    let decodes = || {
        let told = told_sides().into_iter();
        let states = told.map(|(found, _)| found.decode.map(|decode| decode.state));
        states.collect::<Vec<_>>()
    };
    let abandoned = Some(LeaseState::Released(ReleaseReason::Abandoned));
    let sent = Some(LeaseState::Dispatched { at: when });
    let chosen = Some(LeaseState::Chosen);

    store.hand(&hand, taken_up, late);
    store.hand(&hand, taken_up, gone);
    assert_eq!(decodes(), [abandoned, sent, chosen], "taken up, released");

    store.hand(&hand, named, gone);
    store.hand(&hand, named, late);
    assert_eq!(decodes(), [abandoned], "named while it stood ended");

    store.hand(&hand, left, Said::Completed(done(Side::Prefill)));
    store.hand(&hand, left, late);
    store.hand(&hand, left, gone);
    assert_eq!(decodes(), [abandoned, abandoned, sent], "filed again");
    assert_eq!(booked(&store, &[p, d]), [2, 0]);
}

#[test]
fn a_pair_with_a_side_its_host_released_as_abandoned_is_not_remembered() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let t0 = Instant::now();
    MemoryStore::set_term(&store, 1);
    let (no_decode, no_prefill) = (LeaseId(1), LeaseId(2));
    issue_pair(&store, pair(no_decode.0, p, &[d], t0)).expect("the key is free");
    issue_pair(&store, pair(no_prefill.0, p, &[d], t0)).expect("the key is free");
    let abandoned = ReleaseReason::Abandoned;
    assert!(store.released(GATEWAY, no_decode, Some(Side::Decode), abandoned));
    assert!(store.released(GATEWAY, no_prefill, Some(Side::Prefill), abandoned));
    let first = t0 + Duration::from_secs(2);
    assert_eq!(store.expire(first).len(), 1, "the prefill that waited");
    let second = first + DISPATCH_TTL;
    assert_eq!(store.expire(second).len(), 1, "the decode that waited");
    assert_eq!((store.live(GATEWAY), store.remembered()), (0, (0, 0)));
    assert!(!store.dispatched(GATEWAY, no_decode, on(Side::Prefill, 0), second));
    assert!(!store.dispatched(GATEWAY, no_prefill, on(Side::Decode, 0), second));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
}

#[test]
fn a_lease_remembered_through_a_rise_of_the_term_is_found_in_its_file() {
    let store = hosted(MemoryStore::new()).with_decision_slots(3);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let t0 = Instant::now();
    // Slot 2 claims the first block so the block number alone cannot identify its file.
    let before = {
        let _acting = DecisionSlot::new(2).enter();
        let record = LeaseRecord {
            target: a,
            ..lease(GATEWAY, 0, 1, t0)
        };
        let issued = store.issue_decided(record, |_| ());
        issued.expect("minted under the store's term").id
    };
    let end = t0 + Duration::from_secs(2);
    assert_eq!(store.expire(end).len(), 1);
    MemoryStore::set_term(&store, 2);
    assert_eq!(store.kept_terms(), [1], "a lease of the term is remembered");
    assert!(store.dispatched(GATEWAY, before, SENT, end));
    assert_eq!(in_flight(&store), [(a, 1)]);
}

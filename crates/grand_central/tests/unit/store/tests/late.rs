//! A dispatch said behind the end its lease's dispatch deadline gave: what
//! a file remembers of such a lease, for how long and how many, how a
//! remembered lease is filed again, and each way it leaves what the file
//! remembers.

use super::*;
use crate::tracking::lease::{REMEMBERED, REMEMBERED_FOR};

/// The gateway of these cases' leases.
const GATEWAY: GatewayId = GatewayId(1);

/// A single's dispatch on the pick's first target.
const SENT: Dispatch = Dispatch {
    target_index: 0,
    side: Side::Single,
    since_decision_micros: 0,
};

/// A store under term 1 with the cases' host and one ready worker.
fn bed() -> (MemoryStore, WorkerId) {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    (store, a)
}

/// Files the leases `ids` of [`GATEWAY`] on `a` at `t0`, each with one
/// second for its dispatch, and ends every one by the sweep: the instant
/// of that sweep, two seconds behind `t0`.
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

/// The count's bound: of 4,097 leases the deadline ended, a dispatch that
/// names the first meets no lease, and one that names the second files it
/// again and books its worker.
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

/// The age's bound, by the instants the case hands the store: a dispatch
/// one second inside the age files its lease again, and one at the age
/// meets none. The lease filed again stands dispatched at the instant its
/// dispatch was read.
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
    // From there it is a lease on file: its end gives the count back, and
    // a dispatch behind that end names nothing the file remembers.
    assert!(store.completed(GATEWAY, LeaseId(1), &done(Side::Single)));
    assert_eq!(in_flight(&store), [(a, 0)]);
    assert!(!store.dispatched(GATEWAY, LeaseId(1), SENT, inside));
}

/// A dispatch that names no target of the pick files no lease again. Its
/// teller would tell nothing of it, so the file writes nothing either: the
/// lease stays remembered for a dispatch that names a target.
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

/// No timer runs for the age: the sweep that ends due leases is asked for
/// a file at its first remembered lease's age, and lets the aged ones go.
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

/// A release, a release of one side and a completion that name a
/// remembered lease find none, as they did, and the file remembers the
/// lease no more: no send of it will come.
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

/// A gateway that is let go takes what the files remember of it, and of no
/// other gateway. So does the restore of a gateway's own pages.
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

/// A file emptied remembers nothing: a standby's restore takes every lease
/// off its files, and what the files remembered with them.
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

/// A record filed under a key the file remembers a lease under replaces
/// that lease: behind the new record's end a dispatch names nothing.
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

/// What a frame's late dispatch tells: the lease as its deadline's end left
/// it, with the dispatch, once. A release and a completion that name a
/// remembered lease tell nothing.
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
    // Its end is a lease's end, told once.
    let ended = Said::Completed(done(Side::Single));
    store.hand(&hand, LeaseId(1), ended);
    assert_eq!(told_ids(), [(1, ended)]);
    assert_eq!(in_flight(&store), [(a, 0)]);
    // A word that names a remembered lease, and no send: nothing is told.
    store.hand(&hand, LeaseId(2), GONE);
    store.hand(&hand, LeaseId(3), ended);
    assert!(told_ids().is_empty());
    assert_eq!(store.remembered().0, 0);
    // A dispatch said behind such a word meets no lease.
    store.hand(&hand, LeaseId(2), late);
    store.hand(&hand, LeaseId(3), late);
    assert!(told_ids().is_empty());
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// A key can name a lease on file and one the file remembers: the store
/// minted an id another door had filed before. A dispatch the lease on
/// file takes nothing of files nothing over it. The lease on file stands
/// as it stood, and the other stays remembered: the end of the lease on
/// file asks the file nothing, and a dispatch said behind that end files
/// the remembered lease again.
#[test]
fn a_dispatch_a_lease_on_file_took_nothing_of_files_no_remembered_lease_over_it() {
    let (store, a) = bed();
    // The id of the store's first mint under its term, filed by hand first.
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
    // The second dispatch moves nothing of the lease on file.
    store.hand(&hand, LeaseId(id), sent);
    assert_eq!(store.remembered(), (1, 1), "nothing is filed over it");
    let filed = store.get(GATEWAY, LeaseId(id)).expect("on file");
    assert_eq!(filed.state, LeaseState::Dispatched { at: end });
    assert_eq!(filed.request, record.request, "the minted lease's record");
    assert_eq!(in_flight(&store), [(a, 1)]);
    // The lease on file ends: the other stays remembered.
    store.hand(&hand, LeaseId(id), Said::Completed(done(Side::Single)));
    assert!(store.get(GATEWAY, LeaseId(id)).is_none());
    assert_eq!(store.remembered(), (1, 1));
    assert_eq!(in_flight(&store), [(a, 0)]);
    // A dispatch said behind that end files the remembered lease again.
    store.hand(&hand, LeaseId(id), sent);
    let filed = store.get(GATEWAY, LeaseId(id)).expect("filed again");
    assert_eq!(filed.state, LeaseState::Dispatched { at: end });
    assert_eq!(store.remembered().0, 0);
    assert_eq!(in_flight(&store), [(a, 1)]);
}

/// A pair the deadline took whole, each side waiting, is filed again by its
/// prefill's dispatch: both sides book their workers again, the prefill
/// stands dispatched and the decode side issued, under a deadline of its
/// own. A decode said first meets no lease.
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
        !store.dispatched(GATEWAY, id, on(Side::Decode, 0), end),
        "a decode said first"
    );
    assert!(store.dispatched(GATEWAY, id, on(Side::Prefill, 0), end));
    assert_eq!(booked(&store, &[p, d]), [1, 1], "each side that waited");
    let sides = store.sides(GATEWAY, id).expect("on file again");
    assert_eq!(sides.record.state, LeaseState::Dispatched { at: end });
    assert_eq!(sides.record.dispatch_deadline, end + DISPATCH_TTL);
    let decode = sides.decode.expect("its decode side beside it");
    assert_eq!(decode.state, LeaseState::ISSUED);

    // From there it is a pair on file.
    assert!(store.dispatched(GATEWAY, id, on(Side::Decode, 0), end));
    assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
    assert!(store.completed(GATEWAY, id, &done(Side::Decode)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

/// A decode side that stood chosen stands chosen in the pair filed again:
/// it books nothing until a dispatch names it.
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

/// A pair filed again says its first decision's word of the canary: the
/// deadline's end keeps the word with the pair it takes off the file, so
/// the decode call behind a late dispatch follows the pair as it would
/// have inside the deadline. A pair its canary left says none. That
/// decision's word of its prefill's row is kept the same way, so the call
/// behind a late dispatch is held to the row the pair was decided on.
#[cfg(feature = "controller")]
#[test]
fn a_pair_filed_again_says_its_first_decisions_word_of_the_canary() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let t0 = Instant::now();
    MemoryStore::set_term(&store, 1);
    let decided = |said: (bool, u64)| {
        let (record, decode) = chosen_pair(0, p, &[d], t0);
        let lease = store.issue_decided_pair(record, decode, said, |_| ());
        lease.expect("minted under the store's term").id
    };
    let (taken, left) = (decided((true, 7)), decided((false, 0)));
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

/// A pair one side of which had ended leaves the file at the deadline's end
/// of its other side, and is remembered. A decode issued with its prefill
/// and ended by its own deadline behind that prefill's end is filed again
/// by its own late dispatch. So is the prefill of a pair whose decode side
/// its host had released alone. Each books its worker again, and the side
/// that had ended stands as it ended. A dispatch on that side files
/// nothing, and the lease stays remembered.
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
    // The first pass ends the prefill that waited, and starts the deadline
    // of the decode whose prefill ended. The pass behind ends that decode.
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

    // The side that had ended takes no dispatch: nothing is filed.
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

    // From there each is a pair on file: its one side in flight ends it.
    assert!(store.completed(GATEWAY, sent, &done(Side::Decode)));
    assert!(store.completed(GATEWAY, given_up, &done(Side::Prefill)));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

/// A decode a call issued, which its deadline ended behind its prefill's
/// end, is filed again by its own late dispatch at a target of its own
/// pick. The call's side holds one target where the pair's first pick
/// holds two. A dispatch at the second index names no target of the side:
/// it files nothing, and the lease stays remembered.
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

/// What a frame's late dispatch tells of a decode behind its prefill's end:
/// the pair as the decode's deadline left it, its prefill completed and its
/// decode released as abandoned, with the dispatch, once. Its end is a
/// side's end, told once.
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

/// A store under term 1 with the cases' host, a prefill worker and a decode
/// worker.
fn pair_bed() -> (MemoryStore, WorkerId, WorkerId) {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    MemoryStore::set_term(&store, 1);
    (store, p, d)
}

/// Files two pairs of [`GATEWAY`] on `p` and `d`, and lets the deadline end
/// a side of each while its other side is in flight: `called`, whose decode
/// a call issued while its prefill is held, and `first`, whose decode was
/// sent first. Their ids in that order, and the instant of the pass. Each
/// lease stands on file by its side in flight, the side that waited gave
/// its count back, and the file remembers both.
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

/// A pair with a side in flight at the deadline's end of its other side
/// stays on file by that side, and the file remembers it too. The late
/// dispatch of the side the deadline ended takes that side up again on
/// file: it books its worker and stands dispatched, and the file remembers
/// the lease no more. Both shapes: a decode a call issued while its prefill
/// is held, and a prefill whose decode was sent first. A second dispatch of
/// the side in flight moves nothing, and the lease stays remembered.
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

    // From there each is a pair on file with both sides in flight.
    for id in [called, first] {
        assert!(store.completed(GATEWAY, id, &done(Side::Prefill)));
        assert!(store.completed(GATEWAY, id, &done(Side::Decode)));
    }
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
    assert_eq!((store.live(GATEWAY), store.remembered().0), (0, 0));
}

/// Where the side in flight ends first, the lease leaves the file, and the
/// file remembers it as it left: the side the deadline ended reads issued,
/// and the other as it ended. The late dispatch then files the lease again
/// on that one side, as it files any pair one side of which had ended.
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

/// A completion or a release that names the side the deadline ended says no
/// send of it will come: the file remembers the lease no more. A later
/// dispatch of that side writes nothing, on file and behind the lease's end.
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

/// A lease that leaves the file whole takes no late dispatch: what the file
/// kept of it still reads a side in flight, and it leaves at the dispatch
/// that names it. So a release that names no side ends the lease. A side in
/// flight its gateway releases as abandoned takes the lease off the file
/// too, and the file remembers no pair with such a side.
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

/// The side the deadline ended is taken up at a target of its own pick and
/// inside its age. A dispatch at an index the side's pick holds no target
/// at writes nothing, and the lease stays remembered. A dispatch at the age
/// writes nothing either: the side stays ended on file.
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

/// A lease on file that bears no mark takes up nothing, whatever the file
/// remembers under its key: the store minted an id another door had filed
/// before. The remembered pair's decode waited behind its prefill's end.
/// The pair on file holds a decode its gateway released as abandoned beside
/// its prefill in flight: a dispatch on that decode moves and books nothing.
#[cfg(feature = "controller")]
#[test]
fn a_side_of_a_lease_on_file_that_bears_no_mark_is_not_taken_up() {
    let (store, p, d) = pair_bed();
    let t0 = Instant::now();
    // The id of the store's first mint under its term, filed by hand first.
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
    let minted = store.issue_decided_pair(record, decode, (false, 0), |_| ());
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

/// What a frame's late dispatch tells of a side taken up again on file: the
/// lease as it stood, that side released as abandoned and the other in
/// flight, with the dispatch, once. A second dispatch of the side in flight
/// takes up nothing and tells nothing: the other side stays ended, and the
/// lease stays remembered.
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

/// A decode a call issued, taken up again on file, stands as any side a
/// call issued: a release that ends it tells the release of the chosen side
/// that call replaced too, alone. A release that names the side while it
/// stands ended tells no chosen side, and a dispatch behind it writes
/// nothing. Filed again behind its prefill's end the side is a plain issued
/// side: its release tells no chosen side.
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
    // The decode's state in each lease the teller was handed, in order.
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

/// A pair a side of which its host released as abandoned is not remembered
/// behind the deadline's end of its other side: a prefill whose decode was
/// released so, and a decode whose prefill was. A lease filed again is told
/// by that state: each side that reads so is told its issue again.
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
    // The first pass ends the prefill that waited, and starts the deadline
    // of the decode whose prefill ended. The pass behind ends that decode.
    let first = t0 + Duration::from_secs(2);
    assert_eq!(store.expire(first).len(), 1, "the prefill that waited");
    let second = first + DISPATCH_TTL;
    assert_eq!(store.expire(second).len(), 1, "the decode that waited");
    assert_eq!((store.live(GATEWAY), store.remembered()), (0, (0, 0)));
    assert!(!store.dispatched(GATEWAY, no_decode, on(Side::Prefill, 0), second));
    assert!(!store.dispatched(GATEWAY, no_prefill, on(Side::Decode, 0), second));
    assert_eq!(booked(&store, &[p, d]), [0, 0]);
}

/// A lease a file remembers through a rise of the store's term is found in
/// that file: the rise keeps the table of a term a remembered lease is of,
/// as it keeps a filed lease's.
#[test]
fn a_lease_remembered_through_a_rise_of_the_term_is_found_in_its_file() {
    let store = hosted(MemoryStore::new()).with_decision_slots(3);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let t0 = Instant::now();
    // The third decider claims the first block of term 1: its file is
    // none the block's number names by itself.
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

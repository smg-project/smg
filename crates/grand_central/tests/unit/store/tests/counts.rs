//! When a worker leaves, its outstanding leases still release the counts they currently book.
//! This host counts by id. A host with worker objects counts a new registration on its new object.

use super::*;

#[test]
fn a_rows_count_reads_the_leases_on_file_that_book_its_worker() {
    let store = hosted(MemoryStore::new());
    let (a, b) = (ready(&store, "http://a:1"), ready(&store, "http://b:1"));
    let (first, second) = (a.min(b), a.max(b));
    let (gateway, now) = (GatewayId(1), Instant::now());
    store.set_term(1);
    assert_eq!(in_flight(&store), [(first, 0), (second, 0)]);
    for (id, target) in [(1, a), (2, a), (3, b)] {
        MemoryStore::issue(&store, booking(gateway, id, target, now)).expect("filed");
    }
    let of = |a_holds, b_holds| {
        let mut rows = [(a, a_holds), (b, b_holds)];
        rows.sort_unstable();
        rows
    };
    assert_eq!(in_flight(&store), of(2, 1));
    assert!(MemoryStore::dispatched(
        &store,
        gateway,
        LeaseId(1),
        Dispatch::default(),
        now
    ));
    assert_eq!(in_flight(&store), of(2, 1));
    let c = ready(&store, "http://c:1");
    let mut rows = in_flight(&store);
    rows.retain(|&(id, _)| id != c);
    assert_eq!(rows, of(2, 1), "a member that joined moved no count");
    assert!(in_flight(&store).contains(&(c, 0)));
    let revision = store.row(b).expect("the row").revision;
    assert!(store.remove(b, revision).is_some());
    let leases: &MemoryStore = &store;
    assert!(leases.released(gateway, LeaseId(3), None, ReleaseReason::WorkerRemoved));
    let mut left = [(a, 2), (c, 0)];
    left.sort_unstable();
    assert_eq!(in_flight(&store), left);
}

#[test]
fn a_members_count_is_its_own_whoever_leaves_or_joins_beside_it() {
    let keys = ["http://a:1", "http://b:1", "http://c:1"];
    for leaver in 0..keys.len() {
        let store = hosted(MemoryStore::new());
        let ids: Vec<WorkerId> = keys.iter().map(|key| ready(&store, key)).collect();
        let leases: &MemoryStore = &store;
        let (gateway, now) = (GatewayId(1), Instant::now());
        leases.set_term(1);
        let (mut id, mut its) = (0, Vec::new());
        for (count, &target) in (1..).zip(&ids) {
            for _ in 0..count {
                id += 1;
                let filed = leases.issue(booking(gateway, id, target, now));
                assert_eq!(filed, Ok(()));
                if target == ids[leaver] {
                    its.push(LeaseId(id));
                }
            }
        }
        let revision = store.row(ids[leaver]).expect("the row");
        assert!(store.remove(ids[leaver], revision.revision).is_some());
        let joined = ready(&store, "http://d:1");
        let stayers = (1..).zip(&ids).filter(|&(_, &id)| id != ids[leaver]);
        let mut stand: Vec<(WorkerId, u32)> = stayers.map(|(count, &id)| (id, count)).collect();
        stand.push((joined, 0));
        stand.sort_unstable();
        assert_eq!(in_flight(&store), stand, "worker {leaver} left");
        for lease in its {
            assert!(leases.released(gateway, lease, None, ReleaseReason::WorkerRemoved));
        }
        assert_eq!(in_flight(&store), stand, "worker {leaver}'s leases ended");
    }
}

/// The booking survives the refresh that gives the worker its first model.
#[test]
fn a_lease_on_a_member_in_no_pool_books_its_count() {
    let store = hosted(MemoryStore::new());
    let built = ready(&store, "http://a:1");
    let bare = WorkerFacts {
        models: Vec::new(),
        ..facts("http://b:1", 1)
    };
    let owed = store.upsert(bare).id();
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    assert_eq!(leases.issue(booking(gateway, 1, owed, now)), Ok(()));
    assert_eq!(in_flight(&store), [(built, 0)], "it serves no model");
    assert_eq!(booked_on(&store, owed), Some(1), "booked, in no pool");
    assert_eq!(store.upsert(facts("http://b:1", 1)).id(), owed);
    let revision = store.row(owed).expect("the row").revision;
    store
        .set_status(owed, WorkerStatus::Ready, revision)
        .expect("ready");
    let mut rows = [(built, 0), (owed, 1)];
    rows.sort_unstable();
    assert_eq!(in_flight(&store), rows);
}

#[test]
fn a_lease_books_on_a_standby_behind_a_followed_refresh() {
    let leader = hosted(MemoryStore::new());
    let bare = WorkerFacts {
        models: Vec::new(),
        ..facts("http://b:1", 1)
    };
    let owed = leader.upsert(bare).id();
    let revision = leader.row(owed).expect("the row").revision;
    leader
        .set_status(owed, WorkerStatus::Ready, revision)
        .expect("ready");
    let standby = hosted(MemoryStore::new());
    assert!(standby.restore_from(leader.checkpoint()));
    // The leader gives the member its first model and the standby follows.
    let unjournaled = Position::default();
    let refresh = leader.upsert(facts("http://b:1", 1));
    let row = leader.row(owed);
    standby.follow(unjournaled, MemoryStore::epoch(&leader), refresh, row);
    let leases: &MemoryStore = &standby;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    assert_eq!(leases.issue(booking(gateway, 1, owed, now)), Ok(()));
    assert_eq!(in_flight(&standby), [(owed, 1)]);
}

#[test]
fn the_leases_of_a_member_that_left_end_on_the_count_they_booked() {
    let store = hosted(MemoryStore::new());
    let (stays, leaves) = (ready(&store, "http://a:1"), ready(&store, "http://b:1"));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for id in 1..=2 {
        assert_eq!(leases.issue(booking(gateway, id, leaves, now)), Ok(()));
    }
    let row = store.row(leaves).expect("the row");
    assert!(store.remove(leaves, row.revision).is_some());
    // Rejoining with the same key and incarnation reuses the id while old leases are still live.
    let back = ready(&store, "http://b:1");
    assert_eq!(back, leaves);
    let stand = |held| {
        let mut stand = [(stays, 0), (back, held)];
        stand.sort_unstable();
        stand
    };
    assert_eq!(in_flight(&store), stand(2), "on the count they booked");
    for id in 1..=2 {
        assert!(leases.released(gateway, LeaseId(id), None, ReleaseReason::WorkerRemoved));
    }
    assert_eq!(in_flight(&store), stand(0));
}

/// Listing the same lease twice on a restore page must leave just one booking.
#[test]
fn a_record_filed_over_one_on_file_gives_the_firsts_count_back() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let page = booking(gateway, 7, a, now);
    assert_eq!(leases.restore(gateway, &[page, page]), 1);
    assert_eq!(in_flight(&store), [(a, 1)]);
}

#[test]
fn a_sweeps_one_write_gives_back_the_counts_of_every_gateway_that_goes() {
    let store = hosted(MemoryStore::new());
    let (a, b) = (ready(&store, "http://a:1"), ready(&store, "http://b:1"));
    let leases: &MemoryStore = &store;
    let now = Instant::now();
    leases.set_term(1);
    for (gateway, id, target) in [(1, 1, a), (1, 2, b), (2, 3, a), (2, 4, a), (3, 5, b)] {
        let filed = leases.issue(booking(GatewayId(gateway), id, target, now));
        filed.expect("the key is free");
    }
    let of = |a_holds, b_holds| {
        let mut rows = [(a, a_holds), (b, b_holds)];
        rows.sort_unstable();
        rows
    };
    assert_eq!(in_flight(&store), of(3, 2));
    assert_eq!(leases.drop_gateways(&[GatewayId(3), GatewayId(1)]), [1, 2]);
    assert_eq!(in_flight(&store), of(2, 0));
    assert_eq!(leases.live(GatewayId(2)), 2);
}

#[test]
fn a_dispatch_on_another_target_of_the_pick_moves_the_leases_count() {
    let store = hosted(MemoryStore::new());
    let (a, b) = (ready(&store, "http://a:1"), ready(&store, "http://b:1"));
    let (gateway, now) = (GatewayId(1), Instant::now());
    store.set_term(1);
    let of = |a_holds, b_holds| {
        let mut rows = [(a, a_holds), (b, b_holds)];
        rows.sort_unstable();
        rows
    };
    let mut targets = Targets::new();
    for id in [a, b] {
        targets.push(Target {
            id,
            ..Target::default()
        });
    }
    let picked = |id: u64| LeaseRecord {
        picked: PickRecord::of(&targets),
        ..booking(gateway, id, a, now)
    };
    let leases: &MemoryStore = &store;
    leases.issue(picked(1)).expect("filed");
    assert_eq!(in_flight(&store), of(1, 0));
    let on = |target_index| Dispatch {
        target_index,
        ..Dispatch::default()
    };
    assert!(leases.dispatched(gateway, LeaseId(1), on(1), now));
    assert_eq!(in_flight(&store), of(0, 1));
    let filed = leases.get(gateway, LeaseId(1)).expect("on file");
    assert_eq!((filed.target, filed.lease.target_index), (b, 1));
    assert!(leases.dispatched(gateway, LeaseId(1), on(0), now));
    assert_eq!(in_flight(&store), of(0, 1));
    assert!(leases.released(gateway, LeaseId(1), None, ReleaseReason::ClientGone));
    assert_eq!(in_flight(&store), of(0, 0));
    // An out-of-range index on first dispatch changes the state but preserves the count and index.
    leases.issue(picked(2)).expect("filed");
    assert!(leases.dispatched(gateway, LeaseId(2), on(2), now));
    assert_eq!(in_flight(&store), of(1, 0));
    let filed = leases.get(gateway, LeaseId(2)).expect("on file");
    assert_eq!(
        (filed.state, filed.lease.target_index),
        (LeaseState::Dispatched { at: now }, 0)
    );
}

/// A repeat dispatch cannot change the first dispatch's timestamp, target or booking.
#[test]
fn a_second_dispatch_on_a_third_target_of_the_pick_moves_nothing() {
    let store = hosted(MemoryStore::new());
    let workers = ["http://a:1", "http://b:1", "http://c:1"].map(|key| ready(&store, key));
    let [a, b, c] = workers;
    let (gateway, now) = (GatewayId(1), Instant::now());
    store.set_term(1);
    let of = |held: [u32; 3]| {
        let mut rows = [(a, held[0]), (b, held[1]), (c, held[2])];
        rows.sort_unstable();
        rows
    };
    let mut targets = Targets::new();
    for id in workers {
        targets.push(Target {
            id,
            ..Target::default()
        });
    }
    let record = LeaseRecord {
        picked: PickRecord::of(&targets),
        ..booking(gateway, 1, a, now)
    };
    let leases: &MemoryStore = &store;
    leases.issue(record).expect("filed");
    let on = |target_index| Dispatch {
        target_index,
        ..Dispatch::default()
    };
    assert!(leases.dispatched(gateway, LeaseId(1), on(1), now));
    assert_eq!(in_flight(&store), of([0, 1, 0]));
    let later = now + Duration::from_secs(1);
    assert!(leases.dispatched(gateway, LeaseId(1), on(2), later));
    assert_eq!(
        in_flight(&store),
        of([0, 1, 0]),
        "the second target's count"
    );
    let filed = leases.get(gateway, LeaseId(1)).expect("on file");
    assert_eq!(
        (filed.target, filed.lease.target_index, filed.state),
        (b, 1, LeaseState::Dispatched { at: now })
    );
}

#[test]
fn a_dispatch_on_another_rank_of_the_leases_worker_moves_the_index_alone() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let (gateway, now) = (GatewayId(1), Instant::now());
    store.set_term(1);
    let mut targets = Targets::new();
    for dp_rank in [0, 3] {
        targets.push(Target {
            id: a,
            dp_rank,
            ..Target::default()
        });
    }
    let record = LeaseRecord {
        picked: PickRecord::of(&targets),
        ..booking(gateway, 1, a, now)
    };
    let leases: &MemoryStore = &store;
    leases.issue(record).expect("filed");
    let on = Dispatch {
        target_index: 1,
        ..Dispatch::default()
    };
    assert!(leases.dispatched(gateway, LeaseId(1), on, now));
    assert_eq!(in_flight(&store), [(a, 1)], "the worker's count stands");
    let filed = leases.get(gateway, LeaseId(1)).expect("on file");
    assert_eq!((filed.target, filed.lease.target_index), (a, 1));
    assert_eq!(filed.target_at(1), Some((a, 3)), "the rank dispatched to");
}

/// The decode places and pair marks must both agree with the independent map at each check.
#[test]
fn a_decode_side_is_on_file_for_each_record_that_carries_the_mark_and_for_no_other() {
    let store = hosted(MemoryStore::new());
    let [p, d0, d1] = ["p", "d0", "d1"].map(|name| ready(&store, &format!("http://{name}:1")));
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    let gone = ReleaseReason::ClientGone;
    leases.set_term(1);
    let mut filed = std::collections::BTreeMap::<u64, bool>::new();
    let mut seen = Vec::new();
    let mut read = |door: &str, filed: &std::collections::BTreeMap<u64, bool>| {
        let [sides, marks] = store.paired();
        assert_eq!(sides, marks, "{door}: a decode side for each mark");
        let pairs = filed.iter().filter(|(_, pair)| **pair);
        let pairs: Vec<_> = pairs.map(|(id, _)| (gateway, *id)).collect();
        assert_eq!(sides, pairs, "{door}: the pairs on file");
        seen.extend(filed.keys().copied());
        for id in &seen {
            let found = leases.sides(gateway, LeaseId(*id));
            let pair = found.map(|found| found.decode.is_some());
            assert_eq!(pair, filed.get(id).copied(), "{door}: lease {id}");
        }
    };
    // A mark alone cannot make a single into a pair.
    leases.issue(booking(gateway, 1, p, now)).expect("free");
    issue_pair(leases, pair(2, p, &[d0], now)).expect("free");
    issue_pair(leases, pair(3, p, &[d0, d1], now)).expect("free");
    let alone = LeaseRecord {
        decode: Some(DecodeMark),
        ..booking(gateway, 4, p, now)
    };
    leases.issue(alone).expect("free");
    filed.extend([(1, false), (2, true), (3, true), (4, false)]);
    read("an issue", &filed);
    assert_eq!(
        leases.get(gateway, LeaseId(4)).expect("on file").decode,
        None
    );
    assert_eq!(
        leases.get(gateway, LeaseId(2)).expect("on file").decode,
        Some(DecodeMark)
    );
    // The mark and decode side stay together until the last side ends.
    assert!(leases.dispatched(gateway, LeaseId(2), on(Side::Prefill, 0), now));
    assert!(leases.dispatched(gateway, LeaseId(3), on(Side::Decode, 1), now));
    read("a side's dispatch", &filed);
    assert!(leases.completed(gateway, LeaseId(2), &done(Side::Prefill)));
    read("a side's completion", &filed);
    assert!(leases.completed(gateway, LeaseId(2), &done(Side::Decode)));
    filed.remove(&2);
    read("the last side's completion", &filed);
    assert!(leases.released(gateway, LeaseId(3), Some(Side::Decode), gone));
    read("a side's release", &filed);
    assert!(leases.released(gateway, LeaseId(3), Some(Side::Prefill), gone));
    filed.remove(&3);
    read("the last side's release", &filed);
    let single = store.issue_decided(booking(gateway, 0, p, now), |_| ());
    let single = single.expect("minted under the store's term").id;
    issue_pair(leases, pair(10, p, &[d0], now)).expect("free");
    filed.extend([(single.0, false), (10, true)]);
    read("a decision's issue", &filed);
    assert!(leases.released(gateway, LeaseId(10), None, gone));
    filed.remove(&10);
    read("a pair's release whole", &filed);
    // A dispatched decode keeps its pair on file when the prefill times out.
    issue_pair(leases, pair(5, p, &[d0], now)).expect("free");
    issue_pair(leases, pair(6, p, &[d0], now)).expect("free");
    assert!(leases.dispatched(gateway, LeaseId(6), on(Side::Decode, 0), now));
    filed.extend([(5, true), (6, true)]);
    read("two pairs more", &filed);
    leases.expire(now + Duration::from_secs(2));
    filed.retain(|id, _| *id == 6);
    read("the dispatch deadline", &filed);
    // A frame applied through a hand, by whoever holds the turn next.
    let hand = Hand::new(gateway);
    store.hand(&hand, LeaseId(6), Said::Completed(done(Side::Decode)));
    store.hand_back(hand);
    filed.remove(&6);
    read("a handed frame", &filed);
    // These restore pages carry records alone, so a listed record replaces the pair with a single.
    issue_pair(leases, pair(7, p, &[d0], now)).expect("free");
    issue_pair(leases, pair(8, p, &[d0], now)).expect("free");
    filed.extend([(7, true), (8, true)]);
    read("two pairs for a restore", &filed);
    assert_eq!(leases.restore(gateway, &[pair(7, p, &[d0], now).0]), 1);
    filed = [(7, false)].into();
    read("a restore", &filed);
    issue_pair(leases, pair(9, p, &[d1], now)).expect("free");
    filed.insert(9, true);
    read("a pair beside a restored lease", &filed);
    assert_eq!(leases.drop_gateways(&[gateway]), [2]);
    filed.clear();
    read("the gateway's end", &filed);
    assert_eq!(booked(&store, &[p, d0, d1]), [0, 0, 0]);
}

#[test]
fn every_door_that_takes_a_lease_off_the_file_gives_its_count_back() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let ok = Outcome {
        side: Side::Single,
        served: a,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    let key = LeaseId(1);
    let doors: [(&str, &dyn Fn()); 5] = [
        ("a completion", &|| {
            assert!(leases.completed(gateway, key, &ok));
        }),
        ("a release", &|| {
            assert!(leases.released(gateway, key, None, ReleaseReason::ClientGone));
        }),
        ("the dispatch deadline", &|| {
            assert_eq!(leases.expire(now + Duration::from_secs(2)).len(), 1);
        }),
        ("a restore that omits it", &|| {
            assert_eq!(leases.restore(gateway, &[]), 0);
        }),
        ("its gateway's end", &|| {
            assert_eq!(leases.drop_gateways(&[gateway]), [1]);
        }),
    ];
    for (door, through) in doors {
        leases
            .issue(booking(gateway, 1, a, now))
            .expect("the key is free");
        assert_eq!(in_flight(&store), [(a, 1)], "{door}: the lease books");
        through();
        assert_eq!(in_flight(&store), [(a, 0)], "{door}: the count is back");
        assert_eq!(leases.get(gateway, key), None, "{door}");
    }
    let pages = [booking(gateway, 1, a, now), booking(gateway, 2, a, now)];
    assert_eq!(leases.restore(gateway, &pages), 2);
    assert_eq!(in_flight(&store), [(a, 2)]);
    assert_eq!(leases.restore(gateway, &pages[..1]), 1);
    assert_eq!(in_flight(&store), [(a, 1)]);
}

use super::*;

#[test]
fn a_lease_above_the_stores_term_is_refused_and_one_below_is_kept() {
    let store = hosted(MemoryStore::new());
    let leases: &MemoryStore = &store;
    let now = Instant::now();
    let gateway = GatewayId(1);
    leases.set_term(3);
    leases.set_term(2);
    assert_eq!(leases.term(), 3, "a term never goes back");
    assert_eq!(
        leases.issue(lease(gateway, 1, 4, now)),
        Err(LeaseRefused::TermAhead { lease: 4, store: 3 })
    );
    assert_eq!(leases.issue(lease(gateway, 1, 2, now)), Ok(()));
    assert_eq!(
        leases.issue(lease(gateway, 1, 3, now)),
        Err(LeaseRefused::Duplicate)
    );
    assert_eq!(leases.issue(lease(gateway, 2, 3, now)), Ok(()));
    assert_eq!(leases.live(gateway), 2);
    assert!(leases.dispatched(gateway, LeaseId(1), Dispatch::default(), now));
    assert!(!leases.dispatched(GatewayId(2), LeaseId(1), Dispatch::default(), now));
    let expired = leases.expire(now + Duration::from_secs(2));
    assert_eq!(
        expired.len(),
        1,
        "the undispatched lease passed its deadline"
    );
    assert_eq!(expired[0].record.lease.id, LeaseId(2));
    assert_eq!(
        expired[0].record.state,
        LeaseState::Released(ReleaseReason::Abandoned)
    );
    assert_eq!(leases.live(gateway), 1);
    let outcome = Outcome {
        side: Side::Single,
        served: WorkerId(7),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    assert!(leases.completed(gateway, LeaseId(1), &outcome));
    assert!(!leases.released(gateway, LeaseId(1), None, ReleaseReason::ClientGone));
    assert_eq!(leases.live(gateway), 0);
}

const NONE: [u64; 0] = [];

#[test]
fn the_store_mints_a_decisions_lease_under_its_own_term_alone() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    let decided = |term: u64| {
        let record = LeaseRecord {
            term,
            ..booking(gateway, 0, a, now)
        };
        let issued = store.issue_decided(record, |_| ());
        issued.map(|lease| lease.id.0)
    };
    leases.set_term(3);
    assert_eq!(decided(3), Ok(3 << 32 | 1), "the term over its first count");
    assert_eq!(decided(3), Ok(3 << 32 | 2));
    let ahead = LeaseRefused::TermAhead { lease: 4, store: 3 };
    assert_eq!(decided(4), Err(ahead));
    let behind = LeaseRefused::Unminted { lease: 2, store: 3 };
    assert_eq!(decided(2), Err(behind), "a term the store left mints none");
    assert_eq!(in_flight(&store), [(a, 2)], "a refused lease books nothing");
    let second = LeaseId(3 << 32 | 2);
    let filed = leases.get(gateway, second).expect("under its minted id");
    assert_eq!(
        (filed.lease.id, filed.term, filed.target, filed.state),
        (second, 3, a, LeaseState::ISSUED)
    );
    leases.set_term(4);
    let restored = lease(gateway, 4 << 32 | 2, 4, now);
    leases.issue(restored).expect("the key is free");
    assert_eq!(decided(4), Ok(4 << 32 | 1));
    assert_eq!(decided(4), Ok(4 << 32 | 3), "the id on file is passed over");
    store.spend_ids(1);
    assert_eq!(decided(4), Ok(4 << 32 | u64::from(u32::MAX)));
    let spent = LeaseRefused::Unminted { lease: 4, store: 4 };
    assert_eq!((decided(4), decided(4)), (Err(spent), Err(spent)));
    leases.set_term(5);
    assert_eq!(decided(5), Ok(5 << 32 | 1), "the next term mints again");
    // A term past the 31 bits an id carries it in mints none.
    leases.set_term(1 << 31);
    let wide = LeaseRefused::Unminted {
        lease: 1 << 31,
        store: 1 << 31,
    };
    assert_eq!(decided(1 << 31), Err(wide));
}

#[test]
fn a_rise_keeps_the_table_of_a_term_whose_lease_is_on_file() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(3);
    let record = LeaseRecord {
        term: 3,
        ..booking(gateway, 0, a, now)
    };
    let issued = store.issue_decided(record, |_| ());
    issued.expect("minted under the store's term");
    leases.set_term(4);
    assert_eq!(store.kept_terms(), [3], "a lease of the term is on file");
    leases.set_term(5);
    assert_eq!(store.kept_terms(), [3], "through the rises that follow");
    assert_eq!(leases.drop_gateways(&[gateway]), [1]);
    assert_eq!(store.kept_terms(), [3], "until the next rise");
    leases.set_term(6);
    assert!(
        store.kept_terms().is_empty(),
        "the first rise behind its end"
    );
}

#[test]
fn a_restore_that_raises_the_term_starts_the_blocks_under_it() {
    let standby = hosted(MemoryStore::new());
    let term: &MemoryStore = &standby;
    term.set_term(3);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let held = standby.issue_decided(lease(gateway, 0, 3, now), |_| ());
    held.expect("minted under the term the standby stood at");
    let mut cut = hosted(MemoryStore::new()).checkpoint();
    cut.at.term = 7;
    assert!(standby.restore_from(cut));
    assert_eq!(term.term(), 7);
    assert_eq!(
        standby.kept_terms(),
        [3],
        "the rise is told the ids on file"
    );
    let issued = standby.issue_decided(lease(gateway, 1, 7, now), |_| ());
    assert_eq!(issued.map(|lease| lease.id.0), Ok(7 << 32 | 1));
}

#[test]
fn an_issue_ends_two_leases_past_their_dispatch_deadline_at_most() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, t0) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    let id = |counter: u64| LeaseId(1 << 32 | counter);
    for counter in 1..=5 {
        assert_eq!(issued_at(&store, a, t0), (counter, vec![]));
    }
    assert!(leases.dispatched(gateway, id(2), Dispatch::default(), t0));
    assert!(leases.released(gateway, id(4), None, ReleaseReason::ClientGone));
    assert_eq!(in_flight(&store), [(a, 4)]);
    assert_eq!(issued_at(&store, a, t0 + Duration::from_secs(4)).1, NONE);
    let late = t0 + Duration::from_secs(6);
    assert_eq!(issued_at(&store, a, late).1, [1, 3]);
    assert_eq!(issued_at(&store, a, late).1, [5]);
    assert_eq!(issued_at(&store, a, late).1, NONE);
    for ended in [1, 3, 5] {
        assert_eq!(leases.get(gateway, id(ended)), None);
    }
    assert_eq!(leases.live(gateway), 5);
    assert_eq!(in_flight(&store), [(a, 5)]);
}

#[test]
fn an_issue_steps_over_four_places_of_the_deadline_queue_at_most() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, t0) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    // The six released leases still occupy queue slots, more than one issue can skip.
    for counter in 1..=7 {
        assert_eq!(issued_at(&store, a, t0).0, counter);
    }
    for counter in 1..=6 {
        let id = LeaseId(1 << 32 | counter);
        assert!(leases.released(gateway, id, None, ReleaseReason::ClientGone));
    }
    let late = t0 + Duration::from_secs(6);
    assert_eq!(issued_at(&store, a, late).1, NONE);
    assert_eq!(leases.live(gateway), 2, "the seventh still stands");
    assert_eq!(issued_at(&store, a, late).1, [7]);
    assert_eq!(in_flight(&store), [(a, 2)]);
}

#[test]
fn a_lease_that_left_or_was_dispatched_leaves_the_deadline_queue_at_the_next_issues() {
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    let leases: &MemoryStore = &store;
    let (gateway, t0) = (GatewayId(1), Instant::now());
    let id = |counter: u64| LeaseId(1 << 32 | counter);
    leases.set_term(1);
    // Only the last release and the new issue can still occupy slots here.
    for counter in 1..=100 {
        assert_eq!(issued_at(&store, a, t0), (counter, NONE.to_vec()));
        assert!(store.queued() <= 2, "at lease {counter}");
        assert!(leases.released(gateway, id(counter), None, ReleaseReason::ClientGone));
    }
    assert_eq!(issued_at(&store, a, t0).0, 101);
    for counter in 102..=105 {
        assert_eq!(issued_at(&store, a, t0).0, counter);
        assert!(leases.released(gateway, id(counter), None, ReleaseReason::ClientGone));
    }
    assert_eq!(store.queued(), 5);
    assert!(leases.dispatched(gateway, id(101), Dispatch::default(), t0));
    assert_eq!(issued_at(&store, a, t0), (106, NONE.to_vec()));
    assert_eq!(store.queued(), 2);
    assert_eq!(
        in_flight(&store),
        [(a, 2)],
        "the dispatched lease and the last one"
    );
}

#[test]
fn the_dispatch_deadlines_fall_due_in_their_own_order_whatever_order_they_were_filed_in() {
    let store = hosted(MemoryStore::new());
    let leases: &MemoryStore = &store;
    let (gateway, now) = (GatewayId(1), Instant::now());
    leases.set_term(1);
    for (id, secs) in [(1, 5), (2, 1), (3, 3)] {
        let record = LeaseRecord {
            dispatch_deadline: now + Duration::from_secs(secs),
            ..lease(gateway, id, 1, now)
        };
        leases.issue(record).expect("the key is free");
    }
    let due = |secs: u64| {
        let ended = leases.expire(now + Duration::from_secs(secs));
        let ids = ended.iter().map(|found| found.record.lease.id.0);
        ids.collect::<Vec<u64>>()
    };
    assert_eq!(due(0), NONE);
    assert_eq!(due(2), [2]);
    assert_eq!(due(2), NONE, "an ended lease is ended once");
    let again = LeaseRecord {
        dispatch_deadline: now + Duration::from_secs(9),
        ..lease(gateway, 3, 1, now)
    };
    assert_eq!(leases.restore(gateway, &[again]), 1);
    assert_eq!(due(8), NONE, "the first lease left at the restore");
    assert_eq!(due(9), [3]);
    assert_eq!(leases.live(gateway), 0);
}

#[cfg(feature = "controller")]
#[test]
fn the_replayed_and_restored_marks_do_not_read_as_each_other() {
    let store = hosted(MemoryStore::new());
    let (p, d) = (ready(&store, "http://p:1"), ready(&store, "http://d:1"));
    let (id, t0) = (LeaseId(1), Instant::now());
    MemoryStore::set_term(&store, 1);
    let (record, decode) = pair(id.0, p, &[d], t0);
    store.issue_pair(record, decode).expect("the key is free");
    let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
    assert_eq!(store.expire(end).len(), 1);
    let late = end + Duration::from_secs(5);
    assert!(store.dispatched(
        GatewayId(1),
        id,
        Dispatch {
            side: Side::Decode,
            target_index: 0,
            since_decision_micros: 0,
        },
        late,
    ));
    let replayed = store
        .sides(GatewayId(1), id)
        .and_then(|sides| sides.decode)
        .expect("replayed decode on file");
    assert_eq!(replayed.replayed_at(), Some(late));
    assert!(
        !replayed.picked.restored(),
        "a replayed decode must not carry the restored mark"
    );

    let restored = DecodeSide {
        picked: PickRecord::default().as_restored(),
        state: LeaseState::Dispatched { at: late },
        ..decode
    };
    assert!(restored.picked.restored());
    assert_eq!(
        restored.replayed_at(),
        None,
        "a restored decode must not carry the replayed mark"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_decode_filed_again_beside_its_prefill_dates_only_index_zero_without_setting_issued_after() {
    for side in [Side::Prefill, Side::Encode] {
        let store = hosted(MemoryStore::new());
        let (p, d0, d1) = (
            ready(&store, "http://p:1"),
            ready(&store, "http://d:1"),
            ready(&store, "http://d:2"),
        );
        let (id, t0) = (LeaseId(1), Instant::now());
        MemoryStore::set_term(&store, 1);
        let (record, decode) = pair(id.0, p, &[d0, d1], t0);
        store.issue_pair(record, decode).expect("the key is free");
        let end = t0 + DISPATCH_TTL + Duration::from_secs(1);
        assert_eq!(store.expire(end).len(), 1);
        let reissued = end + Duration::from_secs(5);
        assert!(store.dispatched(
            GatewayId(1),
            id,
            Dispatch {
                side,
                target_index: 0,
                since_decision_micros: 0,
            },
            reissued,
        ));
        let held = store.sides(GatewayId(1), id).expect("pair on file");
        let decode = held.decode.expect("decode side");
        assert_eq!(decode.picked.issued_after(), 0);
        let dated = decode
            .reissued_at(held.record.issued_at)
            .expect("reissue instant recorded");
        assert!(dated <= reissued && reissued.duration_since(dated) < Duration::from_micros(2));

        assert!(store.dispatched(
            GatewayId(1),
            id,
            Dispatch {
                side: Side::Decode,
                target_index: 1,
                since_decision_micros: 0,
            },
            reissued + Duration::from_secs(1),
        ));
        let moved = store
            .sides(GatewayId(1), id)
            .and_then(|sides| sides.decode)
            .expect("moved decode");
        assert_eq!(
            moved.reissued_at(held.record.issued_at),
            None,
            "an alternate decode target is dated by its own dispatch, not prefill reissue"
        );
    }
}

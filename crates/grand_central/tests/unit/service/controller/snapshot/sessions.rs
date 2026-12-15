//! Session pins are independent of the model filter.

use super::*;
use crate::{
    document::spec::{Assignment, Recovery, RulePlaced},
    engine::sticky_sessions::{SessionRule, SessionSides},
};

/// Keys expire on the first 100 ms boundary at or after one second of inactivity.
const RULE: SessionRule = SessionRule {
    assignment: Assignment::Delegate,
    inflight_cap: 2,
    ttl_micros: Some(1_000_000),
    sweep_micros: 100_000,
    recovery: Recovery::Latest,
    rule_placed: RulePlaced::Told,
    sides: SessionSides::Any,
};

const MILLI: Duration = Duration::from_millis(1);

/// The table treats the store's instant zero as unset.
fn start() -> Instant {
    Instant::now() + Duration::from_secs(1)
}

fn asking(keys: Vec<u64>) -> proto::SnapshotRequest {
    proto::SnapshotRequest {
        session_keys: keys,
        ..naming(&[Slice::Sessions])
    }
}

fn refusal(request: proto::SnapshotRequest) -> String {
    let refused = asked(request).expect_err("refused");
    assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
    refused.message().to_owned()
}

/// With `Recovery::Latest`, a new pin takes the lead and the prior leader becomes its failover.
fn served_on(store: &MemoryStore, key: u64, worker: WorkerId, at: Instant) {
    let (key, at) = (Session::from_raw(key), store.micros(at));
    store.deciding(|world| {
        let table = world.spec().engine().sessions();
        table.lookup(key, at, &RULE);
        table.dispatched(key, SessionVerdict::Pinned, worker, 0);
    });
}

fn keys_held(store: &MemoryStore) -> usize {
    store.deciding(|world| world.spec().engine().sessions().len())
}

fn told(
    request: proto::SnapshotRequest,
    objects: &Objects<Members>,
    store: &Arc<MemoryStore>,
    now: Instant,
) -> proto::Snapshot {
    let asked = asked(request).expect("served");
    let loads = no_report();
    let generations = Generations::new(Arc::clone(store), Arc::new(StageRegistry::builtin()));
    let read = || -> Rows { panic!("the sessions read no worker row") };
    let held = held(objects, store, &loads);
    taken(&asked, 3, "controller-0", read, &held, &generations, now).expect("the sessions")
}

fn row(key: u64, worker: WorkerId, dp_rank: u32, idle_ms: u32) -> proto::SessionRow {
    proto::SessionRow {
        key,
        worker_id: worker.0,
        dp_rank,
        idle_ms,
        model: String::new(),
    }
}

/// The limit applies before deduplication. Each key keeps its first position.
#[test]
fn the_sessions_slice_is_asked_by_128_keys_at_most() {
    let most = asked(asking((1..=128).collect())).expect("the bound itself is served");
    assert_eq!(most.sessions.len(), SESSION_KEYS);
    assert_eq!(
        refusal(asking((1..=129).collect())),
        "session_keys: a snapshot asks at most 128 session keys"
    );
    assert_eq!(
        refusal(asking(vec![7; 129])),
        "session_keys: a snapshot asks at most 128 session keys"
    );
    assert_eq!(
        refusal(asking(vec![7, 0, 9])),
        "session_keys: 0 is no session's value"
    );
    assert_eq!(
        refusal(asking(Vec::new())),
        "session_keys: SLICE_SESSIONS tells where the keys asked are pinned, and none is asked"
    );
    let beside = proto::SnapshotRequest {
        session_keys: vec![7],
        ..naming(&[Slice::Workers, Slice::Leases])
    };
    assert_eq!(
        refusal(beside),
        "session_keys: read by SLICE_SESSIONS alone, which is not asked"
    );

    let twice = asked(asking(vec![9, 7, 9, 7])).expect("served");
    let keys: Vec<u64> = twice.sessions.iter().map(|key| key.get()).collect();
    assert_eq!(keys, [9, 7]);
    let beside = proto::SnapshotRequest {
        session_keys: vec![7],
        ..naming(&[Slice::Sessions, Slice::Workers])
    };
    let beside = asked(beside).expect("served");
    assert!(beside.workers && !beside.leases && beside.sessions.len() == 1);
    assert!(asked(naming(&[Slice::Workers])).is_ok_and(|rows| rows.sessions.is_empty()));
}

/// A missing worker row gives the pin rank zero. Idle time runs from the last decision
/// that read the key, across all its pins.
#[test]
fn a_key_tells_where_it_is_pinned_its_preferred_worker_first() {
    let (objects, store) = (holder(), Arc::new(MemoryStore::new()));
    let lay = |facts: WorkerFacts| {
        let written = objects.upsert(&store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    let plain = stated(&url(1), "model-a");
    let above = WorkerFacts {
        key: format!("{}@3", url(1)),
        dp_rank: 3,
        dp_size: 4,
        ..plain.clone()
    };
    let (first, third) = (lay(plain), lay(above));
    let gone = WorkerId(99);
    let t0 = start();
    served_on(&store, 7, first, t0);
    served_on(&store, 7, third, t0 + 100 * MILLI);
    served_on(&store, 9, gone, t0 + 150 * MILLI);
    let held_before = keys_held(&store);
    assert_eq!(held_before, 2);

    let answer = told(
        asking(vec![9, 11, 7, 9]),
        &objects,
        &store,
        t0 + 400 * MILLI,
    );
    assert_eq!(
        answer.sessions,
        [
            row(9, gone, 0, 250),
            row(7, third, 3, 300),
            row(7, first, 0, 300),
        ]
    );
    assert!(!answer.truncated);
    assert!(answer.workers.is_empty() && answer.leases.is_empty() && answer.gateways.is_empty());
    assert_eq!(keys_held(&store), held_before, "the take makes no key");
    let named = proto::SnapshotRequest {
        models: vec!["model-b".to_owned()],
        ..asking(vec![9, 7])
    };
    let named = told(named, &objects, &store, t0 + 400 * MILLI);
    assert_eq!(named.sessions, answer.sessions);
}

/// A snapshot skips expired keys without removing them.
#[test]
fn a_take_renews_no_key_and_a_key_past_its_end_tells_no_row() {
    let (objects, store) = (holder(), Arc::new(MemoryStore::new()));
    let t0 = start();
    served_on(&store, 7, WorkerId(5), t0);
    let idle = |after: u32| {
        let answer = told(asking(vec![7]), &objects, &store, t0 + after * MILLI);
        let idle = answer.sessions.iter().map(|row| row.idle_ms);
        idle.collect::<Vec<u32>>()
    };
    assert_eq!(idle(400), [400]);
    assert_eq!(idle(900), [900], "the first call renewed nothing");
    assert!(idle(1_100).is_empty(), "past its end");
    assert_eq!(keys_held(&store), 1, "the take forgets no key");
}

/// The limit counts rows, so it can split a key's pins.
#[test]
fn a_limit_keeps_the_first_session_rows_and_says_so() {
    let (objects, store) = (holder(), Arc::new(MemoryStore::new()));
    let t0 = start();
    served_on(&store, 7, WorkerId(5), t0);
    served_on(&store, 7, WorkerId(6), t0);
    served_on(&store, 9, WorkerId(5), t0);
    let limited = |limit: u32| {
        let request = proto::SnapshotRequest {
            limit,
            ..asking(vec![7, 9])
        };
        let answer = told(request, &objects, &store, t0);
        let pins = answer.sessions.iter().map(|row| (row.key, row.worker_id));
        (pins.collect::<Vec<(u64, u64)>>(), answer.truncated)
    };
    let all = vec![(7, 6), (7, 5), (9, 5)];
    assert_eq!(limited(0), (all.clone(), false));
    assert_eq!(limited(3), (all.clone(), false));
    assert_eq!(limited(2), (all[..2].to_vec(), true));
    assert_eq!(limited(1), (all[..1].to_vec(), true));
}

//! A gateway's copy of its controller's rows through a controller started
//! anew and through a worker's next life.

use std::{iter, sync::Arc, time::Instant};

use smg_worker::{
    health::circuit_breaker::CircuitState, load::inflight::WorkerLoadGuard,
    registry::event::WorkerEvent as RegistryEvent, worker::WorkerStatus as ObjectStatus,
};
use tokio::sync::broadcast;

use super::{facts, laid, object_of, opens, watched, watching, Told, WatchPositionLost, Watcher};
use crate::{
    engine::view::WorkerId,
    service::{
        controller::workers::worker_wire,
        proto::{self, worker_event::Event},
    },
    store::{MembershipChange, MemoryStore, Position, WorkerStatus},
    worker_host::Members,
};

const A: &str = "grpc://10.0.0.1:8000";
const B: &str = "grpc://10.0.0.2:8000";
/// The term of a controller started anew.
const TERM_ANEW: u64 = super::TERM + 1;

/// A controller with one model's two workers, both ready, and a watcher
/// that followed its snapshot.
fn two_ready() -> (Told, Watcher<Members>, [WorkerId; 2]) {
    let told = Told::new();
    let rows = [A, B].map(|key| {
        let id = told.store.upsert(facts(key, 1)).id();
        let ready = told
            .store
            .set_status(id, WorkerStatus::Ready, told.row(id).revision);
        ready.expect("the row turns ready");
        id
    });
    let watcher = watching(&told, 8);
    (told, watcher, rows)
}

/// The watcher follows a controller started anew: its stream is bid start
/// again, and the controller's snapshot tells the same rows, each under
/// another id and in `status`. The new ids, as the snapshot tells them.
fn started_anew(
    told: &Told,
    watcher: &mut Watcher<Members>,
    status: WorkerStatus,
) -> Vec<WorkerId> {
    let now = Instant::now();
    let word = worker_wire::start_again(Position::default());
    assert_eq!(watcher.take(&word, now), Err(WatchPositionLost::Required));
    assert_eq!(watcher.request().resume_seq, 0);
    let mut cut = told.store.checkpoint();
    for row in &mut cut.rows {
        row.id = WorkerId(row.id.0 ^ 0x5a5a_5a5a);
        row.status = status;
    }
    let page = proto::WorkerSnapshot {
        workers: cut.rows.iter().map(worker_wire::row).collect(),
        last: true,
    };
    let event = worker_wire::event(
        Event::Snapshot(page),
        told.seq + 7,
        cut.epoch + 1,
        TERM_ANEW,
    );
    assert_eq!(watcher.take(&event, now), Ok(()));
    cut.rows.iter().map(|row| row.id).collect()
}

fn heard(events: &mut broadcast::Receiver<RegistryEvent>) -> Vec<&'static str> {
    iter::from_fn(|| events.try_recv().ok())
        .map(|event| match event {
            RegistryEvent::Registered { .. } => "registered",
            RegistryEvent::Replaced { .. } => "replaced",
            RegistryEvent::Removed { .. } => "removed",
            RegistryEvent::StatusChanged { .. } => "status",
        })
        .collect()
}

/// No model stands with no worker, and a request in flight still counts.
#[test]
fn a_snapshot_of_a_controller_started_anew_replaces_each_object_and_removes_none() {
    let cases = [
        (WorkerStatus::Ready, ObjectStatus::Ready, 0),
        (WorkerStatus::Pending, ObjectStatus::Pending, 0),
        (WorkerStatus::Draining, ObjectStatus::Draining, 2),
    ];
    for (status, object_status, changes) in cases {
        let (told, mut watcher, _) = two_ready();
        let registry = Arc::clone(watcher.objects().registry());
        let before = registry.get_by_url(A).expect("an object");
        let in_flight = WorkerLoadGuard::with_key(Arc::clone(&before), None);
        let mut events = registry.subscribe_events();
        let mut wanted = started_anew(&told, &mut watcher, status);
        laid(&watcher);
        let (_, rows) = watched(&watcher);
        let mut followed: Vec<WorkerId> = rows.iter().map(|row| row.0).collect();
        followed.sort_by_key(|id| id.0);
        wanted.sort_by_key(|id| id.0);
        assert_eq!(followed, wanted, "the new ids, {status:?}");
        let (told_statuses, writes): (Vec<_>, Vec<_>) = heard(&mut events)
            .into_iter()
            .partition(|&event| event == "status");
        assert_eq!(writes, ["replaced", "replaced"], "{status:?}");
        assert_eq!(told_statuses.len(), changes, "{status:?}");
        assert_eq!(registry.len(), 2);
        let after = registry.get_by_url(A).expect("an object");
        assert_eq!(after.load(), 1, "the request in flight, {status:?}");
        for url in [A, B] {
            let object = registry.get_by_url(url).expect("an object");
            assert_eq!(object.status(), object_status, "{url}, {status:?}");
        }
        drop(in_flight);
        assert_eq!(after.load(), 0, "its end");
    }
}

/// The controller tells the next life of `old`'s key, and the watcher
/// takes it. The next life's id.
fn next_life(
    told: &mut Told,
    watcher: &mut Watcher<Members>,
    old: WorkerId,
    incarnation: u64,
) -> WorkerId {
    let before = told.row(old);
    let change = told.store.upsert(facts(&before.facts.key, incarnation));
    let MembershipChange::Replaced { new, .. } = change else {
        panic!("a next life replaces the row: {change:?}");
    };
    let event = told.event(change, Some(&before));
    assert_eq!(watcher.take(&event, Instant::now()), Ok(()));
    new
}

/// The controller writes `to` on `id`, and the watcher takes it.
fn turns(told: &mut Told, watcher: &mut Watcher<Members>, id: WorkerId, to: WorkerStatus) {
    let change = told.store.set_status(id, to, told.row(id).revision);
    let event = told.event(change.expect("a status change"), None);
    assert_eq!(watcher.take(&event, Instant::now()), Ok(()));
}

/// A same-worker next life stays ready; one behind a drain starts pending.
#[test]
fn a_next_lifes_open_breaker_passes_on_and_goes_on_trial_when_it_turns_ready() {
    let (mut told, mut watcher, [first, _]) = two_ready();
    opens(&watcher, first);
    let second = next_life(&mut told, &mut watcher, first, 2);
    let object = object_of(&watcher, second);
    assert_eq!(object.status(), ObjectStatus::Ready, "the same worker");
    assert_eq!(object.circuit_breaker_state(), CircuitState::Open);
    turns(&mut told, &mut watcher, second, WorkerStatus::Draining);
    let third = next_life(&mut told, &mut watcher, second, 3);
    assert_eq!(
        told.row(third).status,
        WorkerStatus::Pending,
        "behind a drain"
    );
    let object = object_of(&watcher, third);
    assert_eq!(object.status(), ObjectStatus::Pending, "behind a drain");
    assert_eq!(object.circuit_breaker_state(), CircuitState::Open);
    turns(&mut told, &mut watcher, third, WorkerStatus::Ready);
    let object = object_of(&watcher, third);
    assert_eq!(object.status(), ObjectStatus::Ready);
    assert_eq!(object.circuit_breaker_state(), CircuitState::HalfOpen);
}

/// The breaker passes to a pending row under a new id, and is tried at ready.
#[test]
fn a_snapshot_under_another_id_hands_on_an_open_breaker_that_goes_on_trial_at_ready() {
    let (told, mut watcher, [first, _]) = two_ready();
    opens(&watcher, first);
    let ids = started_anew(&told, &mut watcher, WorkerStatus::Pending);
    let object = watcher
        .objects()
        .registry()
        .get_by_url(A)
        .expect("an object");
    assert_eq!(object.status(), ObjectStatus::Pending);
    assert_eq!(object.circuit_breaker_state(), CircuitState::Open);
    let renamed = WorkerId(first.0 ^ 0x5a5a_5a5a);
    assert!(ids.contains(&renamed), "{ids:?}");
    let ready =
        worker_wire::status_changed(renamed, WorkerStatus::Pending, WorkerStatus::Ready, false);
    let epoch = MemoryStore::epoch(watcher.store()) + 1;
    let event = worker_wire::event(ready, told.seq + 10, epoch, TERM_ANEW);
    assert_eq!(watcher.take(&event, Instant::now()), Ok(()));
    let object = object_of(&watcher, renamed);
    assert_eq!(object.status(), ObjectStatus::Ready);
    assert_eq!(object.circuit_breaker_state(), CircuitState::HalfOpen);
}

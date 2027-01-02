use tokio::time::advance;

use super::*;
use crate::routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder};

fn registration(registry: &WorkerRegistry, url: &str) -> (WorkerId, Arc<DispatchGate>) {
    let id = registry
        .register(Arc::new(BasicWorkerBuilder::new(url).build()))
        .unwrap();
    let gate = registry.observe_http_drain(&id).unwrap().into_parts().2;
    (id, gate)
}

fn remove(registry: &WorkerRegistry, id: &WorkerId) {
    smg_worker::test_support::fence_http(registry, registry.get(id).unwrap().url());
    registry.remove(id).unwrap();
}

fn fill_pending(registry: &WorkerRegistry, store: &DrainReceiptStore, count: usize) {
    registry.batch_membership(count, || {
        for index in 0..count {
            let (id, gate) = registration(registry, &format!("http://fill-{index}:8000"));
            store.reserve(&id, gate).unwrap().commit();
        }
    });
}

fn assert_series(store: &DrainReceiptStore, rows: &[&str]) {
    let mut series = String::new();
    store.render_series(&mut series);
    for &row in rows {
        assert!(series.lines().any(|line| line == row), "{row}: {series}");
    }
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_expiry_is_from_reservation_not_commit_or_lookup() {
    let registry = WorkerRegistry::new();
    let (id, gate) = registration(&registry, "http://expires:8000");
    let store = DrainReceiptStore::new(Uuid::now_v7());
    let reserve = || store.reserve(&id, gate.clone()).unwrap();
    let lookup = |key| store.lookup(store.gateway_instance_id, key);
    let early = reserve();
    assert!(lookup(early.receipt_id).is_none());
    advance(Duration::from_secs(1)).await;
    let early = early.commit();
    let retry = reserve().commit();
    assert_eq!(early.receipt_id, retry.receipt_id);
    let (later_id, later_gate) = registration(&registry, "http://later:8000");
    let later = store
        .reserve(&later_id, later_gate.clone())
        .unwrap()
        .commit();
    advance(Duration::from_secs(1)).await;
    let (last_id, last_gate) = registration(&registry, "http://last:8000");
    let last = store.reserve(&last_id, last_gate).unwrap().commit();
    let tick = Duration::from_nanos(1);
    advance(RECEIPT_TTL - Duration::from_secs(2) - tick).await;
    assert_eq!(lookup(early.receipt_id).unwrap().state, "pending");
    advance(tick).await;
    assert!(lookup(early.receipt_id).is_none());
    assert!(lookup(later.receipt_id).is_some());
    assert!(lookup(last.receipt_id).is_some());
    assert_eq!(store.metrics_snapshot().expirations, 1);

    let owner = later_gate.clone().try_reserve().unwrap().first_polled();
    remove(&registry, &later_id);
    assert_eq!(lookup(later.receipt_id).unwrap().state, "stopped");
    let weak = Arc::downgrade(&later_gate);
    drop(later_gate);
    let held = weak.strong_count();
    advance(Duration::from_secs(1) - tick).await;
    assert!(lookup(later.receipt_id).is_some());
    advance(tick).await;
    assert!(lookup(later.receipt_id).is_none());
    assert_eq!(weak.strong_count(), held - 1);
    let gate = weak.upgrade().unwrap();
    assert_eq!(gate.state(), DrainState::Stopped);
    drop(owner);
    assert_eq!(gate.state(), DrainState::Drained);
    assert_eq!(store.metrics_snapshot().expirations, 2);
    advance(Duration::from_secs(1) - tick).await;
    assert!(lookup(last.receipt_id).is_some());
    advance(tick).await;
    assert!(lookup(last.receipt_id).is_none());
    assert_eq!(store.metrics_snapshot().expirations, 3);
}

#[tokio::test(start_paused = true)]
async fn snapshot_and_receipt_release_independent_roots() {
    let registry = WorkerRegistry::new();
    let store = DrainReceiptStore::new(Uuid::now_v7());
    for snapshot_first in [true, false] {
        let (id, gate) = registration(&registry, "http://churn:8000");
        let snapshot = registry.global_generation();
        let old = Arc::downgrade(&snapshot);
        let worker = Arc::downgrade(&registry.get(&id).unwrap());
        let retired = Arc::downgrade(&gate);
        let receipt = store.reserve(&id, gate.clone()).unwrap().commit();
        let lookup = || store.lookup(receipt.gateway_instance_id, receipt.receipt_id);
        let handoff = gate.try_reserve().unwrap();
        let upload = handoff.fork();
        let edge = handoff.first_polled();
        let relay = edge.fork();
        let owners = [upload, edge, relay];
        remove(&registry, &id);
        for owner in owners {
            assert_eq!(lookup().unwrap().state, "stopped");
            drop(owner);
        }
        assert_eq!(lookup().unwrap().state, "drained");

        let mut pinned = Some(snapshot);
        if snapshot_first {
            drop(pinned.take());
            assert!(old.upgrade().is_none());
            assert!(worker.upgrade().is_none());
            assert_eq!(retired.upgrade().unwrap().state(), DrainState::Drained);
        }
        advance(RECEIPT_TTL).await;
        assert!(lookup().is_none());
        assert_eq!(store.metrics_snapshot().occupied, 0);
        if !snapshot_first {
            assert!(old.upgrade().is_some());
            assert!(worker.upgrade().is_some());
            assert_eq!(retired.upgrade().unwrap().state(), DrainState::Drained);
        }
        drop(pinned);
        assert!(old.upgrade().is_none());
        assert!(worker.upgrade().is_none());
        assert!(retired.upgrade().is_none());
    }
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_provisional_claims_cancel_independently_and_cannot_revive() {
    let registry = WorkerRegistry::new();
    let (id, gate) = registration(&registry, "http://shared:8000");
    let store = DrainReceiptStore::new(Uuid::now_v7());
    let reserve = || store.reserve(&id, gate.clone()).unwrap();
    let lookup = |key| store.lookup(store.gateway_instance_id, key);

    let first = reserve();
    let second = reserve();
    let shared = first.receipt_id;
    assert_eq!(second.receipt_id, shared);
    drop(first);
    assert_eq!(store.metrics_snapshot().occupied, 1);
    assert!(lookup(shared).is_none());
    drop(second);
    assert_eq!(store.metrics_snapshot().occupied, 0);

    let late = reserve();
    let cancelled = reserve();
    assert_ne!(late.receipt_id, shared);
    let accepted = reserve().commit();
    assert_eq!(late.receipt_id, accepted.receipt_id);
    drop(cancelled);
    assert_eq!(lookup(accepted.receipt_id).unwrap().state, "pending");
    let abandoned = reserve();
    advance(RECEIPT_TTL).await;
    let current = reserve();
    assert_ne!(current.receipt_id, accepted.receipt_id);
    let expired = late.commit();
    drop(abandoned);
    assert!(lookup(expired.receipt_id).is_none());
    assert!(lookup(current.receipt_id).is_none());
    let current = current.commit();
    assert!(lookup(current.receipt_id).is_some());
    let metrics = store.metrics_snapshot();
    assert_eq!(metrics.occupied, 1);
    assert_eq!(metrics.expirations, 1);
}

thread_local! {
    pub(super) static AFTER_READ: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

fn concurrent_pressure(busy: bool) {
    use std::sync::mpsc::sync_channel;

    let registry = WorkerRegistry::new();
    let store = DrainReceiptStore::new(Uuid::now_v7());
    let (a, first) = registration(&registry, "http://first:8000");
    let older = store.reserve(&a, first.clone()).unwrap().commit();
    let duplicate = busy.then(|| store.reserve(&a, first.clone()).unwrap());
    let held_a = (!busy).then(|| first.try_reserve().unwrap().first_polled());
    remove(&registry, &a);
    fill_pending(&registry, &store, RECEIPT_CAPACITY - 2);
    let (b, second) = registration(&registry, "http://second:8000");
    let younger = store.reserve(&b, second.clone()).unwrap().commit();
    let held_b = second.try_reserve().unwrap().first_polled();
    remove(&registry, &b);
    let (id, gate) = registration(&registry, "http://incoming:8000");

    std::thread::scope(|scope| {
        let (finish, start) = sync_channel(1);
        let (done, finished) = sync_channel(1);
        let limit = Duration::from_secs(5);
        scope.spawn(move || {
            start.recv_timeout(limit).unwrap();
            drop(duplicate);
            done.send(()).unwrap();
        });
        // A drains (or its duplicate finishes) before B drains. B is never
        // the oldest eligible terminal, even if the scan initially missed A.
        AFTER_READ.set(Some(Box::new(move || {
            drop(held_a);
            finish.send(()).unwrap();
            finished.recv_timeout(limit).unwrap();
            drop(held_b);
        })));
        store.reserve(&id, gate).unwrap().commit();
        assert!(AFTER_READ.take().is_none());
    });
    let lookup = |key| store.lookup(store.gateway_instance_id, key);
    assert!(lookup(older.receipt_id).is_none());
    assert_eq!(lookup(younger.receipt_id).unwrap().state, "drained");
    let metrics = store.metrics_snapshot();
    assert_eq!((metrics.evictions, metrics.refusals), (1, 0));
}

#[test]
fn drain_receipt_pressure_rescans_when_an_older_duplicate_finishes() {
    concurrent_pressure(true);
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_pressure_evicts_only_the_oldest_idle_terminal() {
    concurrent_pressure(false);
    let registry = WorkerRegistry::new();
    let store = DrainReceiptStore::new(Uuid::now_v7());
    let lookup = |key| store.lookup(store.gateway_instance_id, key);

    // The clock is frozen: ties must respect reservation order, not hash order
    // or the order in which the gates reached terminal states.
    let (pending, gate) = registration(&registry, "http://pending:8000");
    let pending_receipt = store.reserve(&pending, gate.clone()).unwrap().commit();
    let (stopped, active) = registration(&registry, "http://stopped:8000");
    let owner = active.clone().try_reserve().unwrap().first_polled();
    let stopped_receipt = store.reserve(&stopped, active).unwrap().commit();
    remove(&registry, &stopped);

    let (new, unseen) = registration(&registry, "http://provisional:8000");
    let provisional = store.reserve(&new, unseen).unwrap();
    remove(&registry, &new);
    let (retry, busy) = registration(&registry, "http://retry:8000");
    let busy_receipt = store.reserve(&retry, busy.clone()).unwrap().commit();
    let submitting = store.reserve(&retry, busy).unwrap();
    remove(&registry, &retry);

    let url = "http://replaced:8000";
    let (replaced, old) = registration(&registry, url);
    let oldest = store.reserve(&replaced, old).unwrap().commit();
    let (removed, ended) = registration(&registry, "http://removed:8000");
    let next = store.reserve(&removed, ended).unwrap().commit();
    remove(&registry, &removed);
    assert!(registry.replace(&replaced, Arc::new(BasicWorkerBuilder::new(url).build())));

    let remaining = RECEIPT_CAPACITY - store.metrics_snapshot().occupied;
    fill_pending(&registry, &store, remaining);
    let duplicate = store.reserve(&pending, gate).unwrap().commit();
    assert_eq!(duplicate.receipt_id, pending_receipt.receipt_id);
    assert_eq!(store.metrics_snapshot().evictions, 0);

    let successor = registry.observe_http_drain(&replaced).unwrap();
    let replacement = store
        .reserve(&replaced, successor.gate().clone())
        .unwrap()
        .commit();
    assert_ne!(replacement.receipt_id, oldest.receipt_id);
    assert_ne!(
        replacement.registration_revision,
        oldest.registration_revision
    );
    assert!(lookup(oldest.receipt_id).is_none());
    assert_eq!(lookup(next.receipt_id).unwrap().state, "drained");
    let (id, gate) = registration(&registry, "http://another:8000");
    store.reserve(&id, gate).unwrap().commit();
    assert!(lookup(next.receipt_id).is_none());

    let (id, gate) = registration(&registry, "http://overflow:8000");
    for _ in 0..2 {
        assert!(store.reserve(&id, gate.clone()).is_none());
    }
    assert_eq!(lookup(pending_receipt.receipt_id).unwrap().state, "pending");
    assert_eq!(lookup(stopped_receipt.receipt_id).unwrap().state, "stopped");
    assert_eq!(lookup(busy_receipt.receipt_id).unwrap().state, "drained");
    assert!(lookup(provisional.receipt_id).is_none());
    assert_eq!(store.metrics_snapshot().evictions, 2);
    drop(submitting);
    store.reserve(&id, gate).unwrap().commit();
    assert!(lookup(busy_receipt.receipt_id).is_none());
    let published = provisional.commit();
    assert_eq!(lookup(published.receipt_id).unwrap().state, "drained");
    assert_eq!(store.metrics_snapshot().occupied, RECEIPT_CAPACITY);
    drop(owner);
    advance(RECEIPT_TTL).await;
    let (id, gate) = registration(&registry, "http://fresh:8000");
    store.reserve(&id, gate).unwrap().commit();
    assert_series(
        &store,
        &[
            "smg_worker_drain_receipts 1",
            "smg_worker_drain_receipt_capacity_refusals_total 2",
            "smg_worker_drain_receipt_evictions_total 3",
            &format!("smg_worker_drain_receipt_expirations_total {RECEIPT_CAPACITY}"),
        ],
    );
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_metrics_sample_only_committed_pending_gates() {
    let registry = WorkerRegistry::new();
    let store = DrainReceiptStore::new(Uuid::now_v7());
    let (id, gate) = registration(&registry, "http://active:8000");
    let (provisional, uncommitted) = registration(&registry, "http://provisional:8000");
    let pending = store.reserve(&provisional, uncommitted).unwrap();
    advance(Duration::from_secs(10)).await;
    let (old, first) = registration(&registry, "http://old:8000");
    store.reserve(&old, first).unwrap().commit();
    advance(Duration::from_millis(3500)).await;
    store.reserve(&id, gate.clone()).unwrap().commit();
    advance(Duration::from_secs(2)).await;
    let age = || store.metrics_snapshot().oldest_pending;
    assert_series(
        &store,
        &[
            "smg_worker_drain_receipts 3",
            "smg_worker_drain_oldest_pending_age_seconds 5.5",
        ],
    );
    assert!(registry.replace(
        &old,
        Arc::new(BasicWorkerBuilder::new("http://old:8000").build())
    ));
    assert_eq!(age(), Duration::from_secs(2));
    let active = gate.try_reserve().unwrap().first_polled();
    remove(&registry, &id);
    assert_eq!(age(), Duration::ZERO);
    drop(active);
    assert_eq!(age(), Duration::ZERO);
    advance(RECEIPT_TTL).await;
    assert_eq!(store.metrics_snapshot().occupied, 0);
    drop(pending);
    assert_eq!(store.metrics_snapshot().expirations, 3);
}

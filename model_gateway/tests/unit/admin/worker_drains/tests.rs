use tokio::time::advance;

use super::*;
use crate::routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder};

fn registration(registry: &WorkerRegistry, url: &str) -> (WorkerId, Arc<HttpDispatchGate>) {
    let id = registry
        .register(Arc::new(BasicWorkerBuilder::new(url).build()))
        .unwrap();
    let gate = registry.observe_http_drain(&id).unwrap().into_parts().2;
    (id, gate)
}

#[tokio::test(start_paused = true)]
async fn issue_9777_drain_receipt_expiry_is_from_reservation_not_commit_or_lookup() {
    let registry = WorkerRegistry::new();
    let (id, gate) = registration(&registry, "http://expires:8000");
    let store = DrainReceiptStore::new();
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
    let tick = Duration::from_nanos(1);
    advance(RECEIPT_TTL - Duration::from_secs(1) - tick).await;
    assert_eq!(lookup(early.receipt_id).unwrap().state, "pending");
    advance(tick).await;
    assert!(lookup(early.receipt_id).is_none());
    assert!(lookup(later.receipt_id).is_some());
    assert_eq!(store.metrics_snapshot().expirations, 1);

    let owner = later_gate.clone().try_reserve().unwrap().first_polled();
    registry.remove(&later_id).unwrap();
    assert_eq!(lookup(later.receipt_id).unwrap().state, "stopped");
    let weak = Arc::downgrade(&later_gate);
    drop(later_gate);
    let held = weak.strong_count();
    advance(Duration::from_secs(1)).await;
    assert!(lookup(later.receipt_id).is_none());
    assert_eq!(weak.strong_count(), held - 1);
    let gate = weak.upgrade().unwrap();
    assert_eq!(gate.state(), HttpDrainState::Stopped);
    drop(owner);
    assert_eq!(gate.state(), HttpDrainState::Drained);
    assert_eq!(store.metrics_snapshot().expirations, 2);
}

#[tokio::test(start_paused = true)]
async fn issue_9777_drain_receipt_provisional_claims_cancel_independently_and_cannot_revive() {
    let registry = WorkerRegistry::new();
    let (id, gate) = registration(&registry, "http://shared:8000");
    let store = DrainReceiptStore::new();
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

#[tokio::test(start_paused = true)]
async fn issue_9777_drain_receipt_pressure_evicts_only_the_oldest_idle_terminal() {
    let registry = WorkerRegistry::new();
    let store = DrainReceiptStore::new();
    let lookup = |key| store.lookup(store.gateway_instance_id, key);

    // The clock is frozen: ties must respect reservation order, not hash order
    // or the order in which the gates reached terminal states.
    let (pending, gate) = registration(&registry, "http://pending:8000");
    let pending_receipt = store.reserve(&pending, gate.clone()).unwrap().commit();
    let (stopped, active) = registration(&registry, "http://stopped:8000");
    let owner = active.clone().try_reserve().unwrap().first_polled();
    let stopped_receipt = store.reserve(&stopped, active).unwrap().commit();
    registry.remove(&stopped).unwrap();

    let (new, unseen) = registration(&registry, "http://provisional:8000");
    let provisional = store.reserve(&new, unseen).unwrap();
    registry.remove(&new).unwrap();
    let (retry, busy) = registration(&registry, "http://retry:8000");
    let busy_receipt = store.reserve(&retry, busy.clone()).unwrap().commit();
    let submitting = store.reserve(&retry, busy).unwrap();
    registry.remove(&retry).unwrap();

    let url = "http://replaced:8000";
    let (replaced, old) = registration(&registry, url);
    let oldest = store.reserve(&replaced, old).unwrap().commit();
    let (removed, ended) = registration(&registry, "http://removed:8000");
    let next = store.reserve(&removed, ended).unwrap().commit();
    registry.remove(&removed).unwrap();
    assert!(registry.replace(&replaced, Arc::new(BasicWorkerBuilder::new(url).build())));

    let remaining = RECEIPT_CAPACITY - store.metrics_snapshot().occupied;
    registry.batch_membership(remaining, || {
        for index in 0..remaining {
            let (id, gate) = registration(&registry, &format!("http://fill-{index}:8000"));
            store.reserve(&id, gate).unwrap().commit();
        }
    });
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
    assert!(store.reserve(&id, gate.clone()).is_none());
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
    let metrics = store.metrics_snapshot();
    assert_eq!(metrics.occupied, 1);
    assert_eq!(metrics.evictions, 3);
    assert_eq!(metrics.expirations, RECEIPT_CAPACITY as u64);
}

#[tokio::test(start_paused = true)]
async fn issue_9777_drain_receipt_metrics_sample_only_committed_pending_gates() {
    let registry = WorkerRegistry::new();
    let store = DrainReceiptStore::new();
    let (id, gate) = registration(&registry, "http://active:8000");
    let (provisional, uncommitted) = registration(&registry, "http://provisional:8000");
    let pending = store.reserve(&provisional, uncommitted).unwrap();
    advance(Duration::from_secs(10)).await;
    let (old, first) = registration(&registry, "http://old:8000");
    store.reserve(&old, first).unwrap().commit();
    advance(Duration::from_secs(3)).await;
    store.reserve(&id, gate.clone()).unwrap().commit();
    advance(Duration::from_secs(2)).await;
    let age = || store.metrics_snapshot().oldest_pending;
    assert_eq!(age(), Duration::from_secs(5));
    assert!(registry.replace(
        &old,
        Arc::new(BasicWorkerBuilder::new("http://old:8000").build())
    ));
    assert_eq!(age(), Duration::from_secs(2));
    let active = gate.try_reserve().unwrap().first_polled();
    registry.remove(&id).unwrap();
    assert_eq!(age(), Duration::ZERO);
    drop(active);
    assert_eq!(age(), Duration::ZERO);
    advance(RECEIPT_TTL).await;
    assert_eq!(store.metrics_snapshot().occupied, 0);
    drop(pending);
    assert_eq!(store.metrics_snapshot().expirations, 3);
}

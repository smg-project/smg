use tokio::time::advance;

use super::*;
use crate::routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder};

fn registration(registry: &WorkerRegistry, url: &str) -> (WorkerId, Arc<HttpDispatchGate>) {
    let id = registry
        .register(Arc::new(BasicWorkerBuilder::new(url).build()))
        .unwrap();
    let gate = registry.observe_http_drain(&id).unwrap().gate;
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
    let later = reserve().commit();
    let tick = Duration::from_nanos(1);
    advance(RECEIPT_TTL - Duration::from_secs(1) - tick).await;
    assert_eq!(lookup(early.receipt_id).unwrap().state, "pending");
    advance(tick).await;
    assert!(lookup(early.receipt_id).is_none());
    assert!(lookup(later.receipt_id).is_some());
    assert_eq!(store.metrics_snapshot().expirations, 1);

    let owner = gate.clone().try_reserve().unwrap().first_polled();
    registry.remove(&id).unwrap();
    assert_eq!(lookup(later.receipt_id).unwrap().state, "stopped");
    let weak = Arc::downgrade(&gate);
    drop(gate);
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
async fn issue_9777_drain_receipt_provisional_slots_share_capacity_and_cannot_be_revived() {
    let registry = WorkerRegistry::new();
    let (id, gate) = registration(&registry, "http://capacity:8000");
    let store = DrainReceiptStore::new();
    let reserve = || store.reserve(&id, gate.clone());
    let accepted = reserve().unwrap().commit();
    registry.remove(&id).unwrap();
    let late = reserve().unwrap();
    let cancelled = reserve().unwrap();
    for _ in 3..RECEIPT_CAPACITY {
        reserve().unwrap().commit();
    }
    assert!(reserve().is_none());
    assert_eq!(
        store
            .lookup(accepted.gateway_instance_id, accepted.receipt_id)
            .unwrap()
            .state,
        "drained"
    );
    drop(cancelled);
    let abandoned = reserve().unwrap();
    assert_eq!(store.metrics_snapshot().occupied, RECEIPT_CAPACITY);
    advance(RECEIPT_TTL).await;
    let current = reserve().unwrap().commit();
    let expired = late.commit();
    drop(abandoned);
    assert!(store
        .lookup(expired.gateway_instance_id, expired.receipt_id)
        .is_none());
    assert!(store
        .lookup(current.gateway_instance_id, current.receipt_id)
        .is_some());
    let metrics = store.metrics_snapshot();
    assert_eq!(metrics.occupied, 1);
    assert_eq!(metrics.refusals, 1);
    assert_eq!(metrics.expirations, RECEIPT_CAPACITY as u64);
}

#[tokio::test(start_paused = true)]
async fn issue_9777_drain_receipt_metrics_sample_only_committed_pending_gates() {
    let registry = WorkerRegistry::new();
    let store = DrainReceiptStore::new();
    let (id, gate) = registration(&registry, "http://active:8000");
    let pending = store.reserve(&id, gate.clone()).unwrap();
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

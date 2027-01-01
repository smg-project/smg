use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::atomic::{AtomicUsize, Ordering as AtomicOrdering},
    thread,
};

use async_trait::async_trait;

use super::*;
use crate::{
    rate_limit::{
        backend::{RateLimitBackend, ReserveOutcome, ReserveRequest},
        config::{RateLimitYaml, TenantPolicySpec},
        local_backend::LocalRateLimitBackend,
        policy::CompiledPolicySet,
    },
    tenant::TenantKey,
};

#[derive(Default)]
struct CountingBackend {
    settle_calls: AtomicUsize,
    close_calls: AtomicUsize,
    abandon_calls: AtomicUsize,
}

#[async_trait]
impl RateLimitBackend for CountingBackend {
    async fn reserve(&self, _request: ReserveRequest<'_>) -> ReserveOutcome {
        ReserveOutcome::Admitted
    }

    async fn settle_success(&self, _request_charge_id: Uuid, _usage: UsageSettlement) {
        self.settle_calls.fetch_add(1, AtomicOrdering::SeqCst);
    }

    async fn close_reserved_only(&self, _request_charge_id: Uuid) {
        self.close_calls.fetch_add(1, AtomicOrdering::SeqCst);
    }

    async fn abandon(&self, _request_charge_id: Uuid) {
        self.abandon_calls.fetch_add(1, AtomicOrdering::SeqCst);
    }
}

#[tokio::test]
async fn settle_then_drop_does_not_also_abandon() {
    let backend = Arc::new(CountingBackend::default());
    let handle = Arc::new(SharedReservationHandle::new(
        backend.clone() as Arc<dyn RateLimitBackend>,
        Uuid::now_v7(),
    ));
    handle.settle_success(UsageSettlement::default()).await;
    assert_eq!(backend.settle_calls.load(AtomicOrdering::SeqCst), 1);

    let attachment = ReservationAttachment::new(handle);
    drop(attachment);
    tokio::task::yield_now().await;

    assert_eq!(backend.settle_calls.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(backend.close_calls.load(AtomicOrdering::SeqCst), 0);
    assert_eq!(backend.abandon_calls.load(AtomicOrdering::SeqCst), 0);
}

#[tokio::test]
async fn drop_without_explicit_settle_abandons_exactly_once() {
    let backend = Arc::new(CountingBackend::default());
    let handle = Arc::new(SharedReservationHandle::new(
        backend.clone() as Arc<dyn RateLimitBackend>,
        Uuid::now_v7(),
    ));
    let attachment = ReservationAttachment::new(handle);
    drop(attachment);
    tokio::task::yield_now().await;

    assert_eq!(backend.abandon_calls.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(backend.settle_calls.load(AtomicOrdering::SeqCst), 0);
    assert_eq!(backend.close_calls.load(AtomicOrdering::SeqCst), 0);
}

#[tokio::test]
async fn double_close_is_a_no_op() {
    let backend = Arc::new(CountingBackend::default());
    let handle = Arc::new(SharedReservationHandle::new(
        backend.clone() as Arc<dyn RateLimitBackend>,
        Uuid::now_v7(),
    ));
    handle.close_reserved_only().await;
    handle.close_reserved_only().await;
    handle.settle_success(UsageSettlement::default()).await;

    assert_eq!(backend.close_calls.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(backend.settle_calls.load(AtomicOrdering::SeqCst), 0);
}

fn local_backend_with_budget(tpm: u32, rpm: u32) -> Arc<LocalRateLimitBackend> {
    let yaml = RateLimitYaml {
        default_policy: TenantPolicySpec {
            tenant_key: None,
            tokens_per_minute: tpm,
            requests_per_minute: rpm,
            model_rules: Vec::new(),
        },
        tenants: Vec::new(),
    };
    Arc::new(LocalRateLimitBackend::new(
        CompiledPolicySet::compile(&yaml).unwrap(),
    ))
}

fn charge_request(charge_id: Uuid, tokens: u32) -> ReserveRequest<'static> {
    ReserveRequest {
        request_charge_id: charge_id,
        tenant_key: TenantKey::new("auth:drop-test"),
        model_id: None,
        estimated_input_tokens: tokens,
    }
}

#[test]
fn drop_dyn_backend_outside_tokio_runtime_does_not_panic() {
    let backend = Arc::new(CountingBackend::default());
    let handle = Arc::new(SharedReservationHandle::new(
        backend.clone() as Arc<dyn RateLimitBackend>,
        Uuid::now_v7(),
    ));
    let attachment = ReservationAttachment::new(Arc::clone(&handle));

    let joined = thread::spawn(move || drop(attachment)).join();
    assert!(
        joined.is_ok(),
        "dropping Dyn ReservationAttachment off-runtime must not panic"
    );
    assert_eq!(backend.abandon_calls.load(AtomicOrdering::SeqCst), 0);

    // Transition to Abandoned already took effect; later settlement must be a no-op.
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    rt.block_on(handle.settle_success(UsageSettlement::default()));
    assert_eq!(backend.settle_calls.load(AtomicOrdering::SeqCst), 0);
}

#[test]
fn drop_dyn_backend_during_unwind_outside_tokio_runtime_does_not_abort() {
    let backend = Arc::new(CountingBackend::default());
    let handle = Arc::new(SharedReservationHandle::new(
        backend.clone() as Arc<dyn RateLimitBackend>,
        Uuid::now_v7(),
    ));

    let outcome = thread::spawn(move || {
        catch_unwind(AssertUnwindSafe(|| {
            let _attachment = ReservationAttachment::new(handle);
            panic!("deliberate unwind with open Dyn reservation");
        }))
    })
    .join()
    .expect("thread must not double-panic abort");
    assert!(outcome.is_err());
    assert_eq!(backend.abandon_calls.load(AtomicOrdering::SeqCst), 0);
}

#[test]
fn drop_local_backend_outside_tokio_runtime_removes_active_row_synchronously() {
    let backend = local_backend_with_budget(100, 100);
    let charge_id = Uuid::now_v7();
    assert_eq!(
        backend.reserve_now(charge_request(charge_id, 100)),
        ReserveOutcome::Admitted
    );
    // While active, re-reserving the same charge_id hits the idempotent Occupied fast path.
    assert_eq!(
        backend.reserve_now(charge_request(charge_id, 100)),
        ReserveOutcome::Admitted
    );

    let handle = Arc::new(SharedReservationHandle::new(
        Backend::Local(Arc::clone(&backend)),
        charge_id,
    ));
    let attachment = ReservationAttachment::new(Arc::clone(&handle));
    let joined = thread::spawn(move || drop(attachment)).join();
    assert!(
        joined.is_ok(),
        "dropping Local ReservationAttachment off-runtime must not panic"
    );

    // Active row was removed without refunding the debit, so reusing charge_id now hits the empty bucket.
    assert!(
        matches!(
            backend.reserve_now(charge_request(charge_id, 100)),
            ReserveOutcome::Denied { .. }
        ),
        "Local off-runtime drop must remove active reservation row synchronously"
    );
}

#[test]
fn drop_local_backend_during_unwind_outside_tokio_runtime_removes_active_row() {
    let backend = local_backend_with_budget(100, 100);
    let charge_id = Uuid::now_v7();
    assert_eq!(
        backend.reserve_now(charge_request(charge_id, 100)),
        ReserveOutcome::Admitted
    );
    let handle = Arc::new(SharedReservationHandle::new(
        Backend::Local(Arc::clone(&backend)),
        charge_id,
    ));

    let outcome = thread::spawn(move || {
        catch_unwind(AssertUnwindSafe(|| {
            let _attachment = ReservationAttachment::new(handle);
            panic!("deliberate unwind with open Local reservation");
        }))
    })
    .join()
    .expect("thread must not double-panic abort");
    assert!(outcome.is_err());
    assert!(matches!(
        backend.reserve_now(charge_request(charge_id, 100)),
        ReserveOutcome::Denied { .. }
    ));
}

#[tokio::test]
async fn drop_local_backend_inside_runtime_removes_active_row_without_yielding() {
    let backend = local_backend_with_budget(100, 100);
    let charge_id = Uuid::now_v7();
    assert_eq!(
        backend.reserve_now(charge_request(charge_id, 100)),
        ReserveOutcome::Admitted
    );
    let handle = Arc::new(SharedReservationHandle::new(
        Backend::Local(Arc::clone(&backend)),
        charge_id,
    ));
    drop(ReservationAttachment::new(handle));

    assert!(
        matches!(
            backend.reserve_now(charge_request(charge_id, 100)),
            ReserveOutcome::Denied { .. }
        ),
        "Local drop must remove the active row synchronously without awaiting a spawned task"
    );
}

use std::time::Duration;
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
use std::{
    future::Future,
    hint::black_box,
    pin::Pin,
    task::{Context, Poll, Waker},
};

use tokio::sync::watch;

use super::*;
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
use crate::routers::grpc::testing::bytes_allocated_during;

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
fn poll_ready<F: Future>(fut: F) -> F::Output {
    let mut fut = std::pin::pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match Pin::as_mut(&mut fut).poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("fast-path admit must complete without yielding"),
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn admit_fast_path_moves_request_id_without_cloning_or_extra_allocations() {
    let settings = default_settings();
    let scheduler = PriorityScheduler::new(&settings, 256).expect("scheduler");
    let long_id = format!("sched-{}", "x".repeat(4096));

    // Warm up `AdmissionOrder`'s backing `Vec` so subsequent fast-path admissions measure only
    // per-request allocations.
    drop(
        scheduler
            .acquire_inflight(Class::Default, RequestId(long_id.clone()))
            .expect("warmup slot"),
    );

    let probe = RequestId(long_id.clone());
    let one_clone_bytes = bytes_allocated_during(|| drop(black_box(probe.clone())));
    assert!(
        one_clone_bytes >= 4096,
        "allocator counter did not observe a 4 KiB RequestId clone ({one_clone_bytes} bytes)"
    );

    let baseline_id = RequestId(long_id.clone());
    let baseline_ptr = baseline_id.0.as_ptr();
    let mut baseline_permit = None;
    let acquire_bytes = bytes_allocated_during(|| {
        baseline_permit = scheduler.acquire_inflight(Class::Default, baseline_id);
    });
    let baseline_permit = baseline_permit.expect("baseline slot");
    assert_eq!(
        baseline_permit.handle().request_id().0.as_ptr(),
        baseline_ptr
    );
    drop(baseline_permit);

    let fast_id = RequestId(long_id.clone());
    let fast_ptr = fast_id.0.as_ptr();
    let cancel = CancellationToken::new();
    let mut outcome = None;
    let admit_bytes = bytes_allocated_during(|| {
        outcome = Some(poll_ready(scheduler.admit(
            Class::Default,
            fast_id,
            cancel.clone(),
        )));
    });
    let permit = match outcome.expect("outcome") {
        AdmitOutcome::Admitted(permit) => permit,
        AdmitOutcome::Rejected(reason) => panic!("expected Admitted, got {reason:?}"),
    };

    assert_eq!(
        permit.handle().request_id().0.as_ptr(),
        fast_ptr,
        "fast-path admit must move RequestId without cloning its backing String"
    );
    assert_eq!(
        admit_bytes, acquire_bytes,
        "fast-path admit allocated {admit_bytes} bytes vs acquire_inflight {acquire_bytes} bytes"
    );
    assert!(
        admit_bytes < one_clone_bytes,
        "fast-path admit allocated {admit_bytes} bytes (one RequestId clone is {one_clone_bytes})"
    );
    assert_eq!(scheduler.inflight_for_test(Class::Default), 1);
    assert!(registered(&scheduler, &RequestId(long_id.clone())));

    drop(permit);
    assert_eq!(scheduler.inflight_for_test(Class::Default), 0);
    assert!(!registered(&scheduler, &RequestId(long_id)));
}

#[tokio::test]
async fn admit_preemption_and_queue_paths_move_request_id_without_cloning() {
    let settings = preempt_settings();
    let scheduler = PriorityScheduler::new(&settings, 1).expect("scheduler");
    let (_cap_tx, cap_rx) = watch::channel(1u16);
    scheduler.spawn_dispatcher(cap_rx);

    // Preemption path: victim releases within PREEMPTION_WAIT_BUDGET and `wait_for_slot` moves id.
    let victim = scheduler
        .acquire_inflight(Class::Bulk, rid("bulk-victim-1"))
        .expect("bulk slot");
    let victim_cancel = victim.cancel_token();
    let preempt_id = RequestId(format!("sys-preempt-{}", "p".repeat(128)));
    let preempt_ptr = preempt_id.0.as_ptr();
    let (outcome, ()) = tokio::join!(
        scheduler.admit(Class::System, preempt_id, CancellationToken::new()),
        async {
            victim_cancel.cancelled().await;
            drop(victim);
        }
    );
    let permit = match outcome {
        AdmitOutcome::Admitted(permit) => permit,
        AdmitOutcome::Rejected(reason) => panic!("preempt admit failed: {reason:?}"),
    };
    assert_eq!(
        permit.handle().request_id().0.as_ptr(),
        preempt_ptr,
        "preemption path must move RequestId without cloning"
    );
    drop(permit);

    // Preemption-budget fallback -> queued path: hold victim until `wait_for_slot` expires and
    // returns `Err(request_id)` into the System queue, then release and verify admission.
    let slow_victim = scheduler
        .acquire_inflight(Class::Bulk, rid("bulk-victim-2"))
        .expect("bulk slot");
    let slow_cancel = slow_victim.cancel_token();
    let queued_id = RequestId(format!("sys-queued-{}", "q".repeat(128)));
    let queued_ptr = queued_id.0.as_ptr();
    let (outcome, ()) = tokio::join!(
        scheduler.admit(Class::System, queued_id, CancellationToken::new()),
        async {
            slow_cancel.cancelled().await;
            tokio::time::timeout(Duration::from_secs(2), async {
                while scheduler.class_queues[Class::System as usize].depth() < 1 {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await
            .expect("fallback request must enter System queue after preemption budget expires");
            assert_eq!(scheduler.class_queues[Class::System as usize].depth(), 1);
            drop(slow_victim);
        }
    );
    let permit = match outcome {
        AdmitOutcome::Admitted(permit) => permit,
        AdmitOutcome::Rejected(reason) => panic!("fallback queue admit failed: {reason:?}"),
    };
    assert_eq!(
        permit.handle().request_id().0.as_ptr(),
        queued_ptr,
        "fallback queue path must preserve the original RequestId returned by wait_for_slot"
    );
    drop(permit);

    // Cancellation during `wait_for_slot` still returns `ClientCancelled` without leaking slots.
    let stuck_victim = scheduler
        .acquire_inflight(Class::Bulk, rid("bulk-victim-3"))
        .expect("bulk slot");
    let caller_cancel = CancellationToken::new();
    let cancel_trigger = caller_cancel.clone();
    let (cancelled, ()) = tokio::join!(
        scheduler.admit(Class::System, rid("sys-cancelled"), caller_cancel),
        async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            cancel_trigger.cancel();
        }
    );
    assert!(matches!(
        cancelled,
        AdmitOutcome::Rejected(RejectionReason::ClientCancelled)
    ));
    drop(stuck_victim);
    assert_eq!(scheduler.inflight_for_test(Class::System), 0);
    assert_eq!(scheduler.inflight_for_test(Class::Bulk), 0);
}

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};

use openai_protocol::worker::WorkerStatus;
use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, identity::basic::WorkerType};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};

use super::{test_support::select_worker, *};
use crate::{
    config::types::PolicyConfig,
    policies::PolicyRegistry,
    routers::{
        common::{
            pair_index::PdPairIndex,
            placement::{
                select_pair,
                tests::{hearing_pairs_on, one_pair, pairs_of, MODEL},
                PairFailure, PlacedPair, PlacementInputs, Stated,
            },
            prefill_load::tests::{handed_on, worker},
            snapshot::WorkerRegistry,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

#[expect(
    clippy::disallowed_methods,
    reason = "the test joins (and where it must, aborts) the task before it ends"
)]
fn plain_attempt(
    admission: &PrefillAdmission,
    worker: &Arc<dyn Worker>,
) -> JoinHandle<Result<AdmittedPrefill<()>, PrefillAdmissionRejection>> {
    let admission = admission.clone();
    let worker = Arc::clone(worker);
    tokio::spawn(async move { admission.admit(None, select_worker(&worker)).await })
}

async fn wait_for_queued(admission: &PrefillAdmission, expected: usize) {
    for _ in 0..1_000 {
        if admission.queued_requests() == expected {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!(
        "queue depth did not reach {expected}; actual={}",
        admission.queued_requests()
    );
}

#[tokio::test]
async fn one_client_request_uses_one_worker_slot() {
    let admission = PrefillAdmission::new(1, 0, Duration::from_secs(1));
    let worker = worker("http://prefill-one");

    let admitted = admission
        .admit(None, {
            let worker = Arc::clone(&worker);
            move |capacity| capacity.select(Arc::clone(&worker), "selected")
        })
        .await
        .unwrap();

    assert_eq!(admitted.selected, "selected");
    assert_eq!(worker.load(), 1);
    drop(admitted.reservation);
    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn zero_size_queue_rejects_at_capacity() {
    let admission = PrefillAdmission::new(1, 0, Duration::from_secs(1));
    let worker = worker("http://prefill-no-queue");
    let first = admission.admit(None, select_worker(&worker)).await.unwrap();

    let result = admission.admit(None, select_worker(&worker)).await;
    assert!(matches!(result, Err(PrefillAdmissionRejection::QueueFull)));
    drop(first);
}

#[tokio::test]
async fn full_queue_rejects_without_bypassing_waiter() {
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(1));
    let worker = worker("http://prefill-full-queue");
    let first = admission.admit(None, select_worker(&worker)).await.unwrap();

    let waiter = plain_attempt(&admission, &worker);
    wait_for_queued(&admission, 1).await;

    let policy_called = Arc::new(AtomicBool::new(false));
    let result = admission
        .admit(None, {
            let policy_called = Arc::clone(&policy_called);
            let worker = Arc::clone(&worker);
            move |capacity| {
                if !capacity.has_capacity(&worker) {
                    return PrefillAdmissionAttempt::AtCapacity;
                }
                policy_called.store(true, Ordering::Relaxed);
                capacity.select(Arc::clone(&worker), ())
            }
        })
        .await;
    assert!(matches!(result, Err(PrefillAdmissionRejection::QueueFull)));
    assert!(!policy_called.load(Ordering::Relaxed));

    waiter.abort();
    assert!(matches!(
        waiter.await,
        Err(error) if error.is_cancelled()
    ));
    drop(first);
}

#[tokio::test(start_paused = true)]
async fn queued_request_times_out_and_removes_its_ticket() {
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let worker = worker("http://prefill-timeout");
    let first = admission.admit(None, select_worker(&worker)).await.unwrap();

    let waiter = plain_attempt(&admission, &worker);
    wait_for_queued(&admission, 1).await;

    tokio::time::advance(Duration::from_secs(5)).await;
    assert!(matches!(
        waiter.await.unwrap(),
        Err(PrefillAdmissionRejection::QueueTimeout)
    ));
    assert_eq!(admission.queued_requests(), 0);
    drop(first);
}

#[tokio::test]
async fn released_worker_load_is_visible_to_the_next_selection() {
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(1));
    let worker = worker("http://prefill-release-order");
    let first = admission.admit(None, select_worker(&worker)).await.unwrap();

    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let waiter = tokio::spawn({
        let admission = admission.clone();
        let worker = Arc::clone(&worker);
        async move {
            admission
                .admit(None, move |capacity| {
                    if !capacity.has_capacity(&worker) {
                        return PrefillAdmissionAttempt::AtCapacity;
                    }
                    assert_eq!(worker.load(), 0);
                    capacity.select(Arc::clone(&worker), ())
                })
                .await
        }
    });
    wait_for_queued(&admission, 1).await;

    drop(first);
    let admitted = waiter.await.unwrap().unwrap();
    drop(admitted);
}

#[tokio::test]
async fn queued_requests_are_admitted_in_strict_fifo_order() {
    let admission = PrefillAdmission::new(1, 2, Duration::from_secs(1));
    let worker = worker("http://prefill-fifo");
    let initial = admission.admit(None, select_worker(&worker)).await.unwrap();
    let (acquired_tx, mut acquired_rx) = mpsc::unbounded_channel();
    let (release_first_tx, release_first_rx) = oneshot::channel();

    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let first = tokio::spawn({
        let admission = admission.clone();
        let worker = Arc::clone(&worker);
        let acquired_tx = acquired_tx.clone();
        async move {
            let admitted = admission.admit(None, select_worker(&worker)).await.unwrap();
            acquired_tx.send(1).unwrap();
            let _ = release_first_rx.await;
            drop(admitted);
        }
    });
    wait_for_queued(&admission, 1).await;

    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let second = tokio::spawn({
        let admission = admission.clone();
        let worker = Arc::clone(&worker);
        async move {
            let admitted = admission.admit(None, select_worker(&worker)).await.unwrap();
            acquired_tx.send(2).unwrap();
            drop(admitted);
        }
    });
    wait_for_queued(&admission, 2).await;

    drop(initial);
    assert_eq!(acquired_rx.recv().await, Some(1));
    assert!(acquired_rx.try_recv().is_err());
    release_first_tx.send(()).unwrap();
    assert_eq!(acquired_rx.recv().await, Some(2));

    first.await.unwrap();
    second.await.unwrap();
    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn admitted_head_wakes_next_head_while_capacity_remains() {
    let admission = PrefillAdmission::new(2, 2, Duration::from_secs(1));
    let worker = worker("http://prefill-drain");
    let available = Arc::new(AtomicBool::new(false));
    let (acquired_tx, mut acquired_rx) = mpsc::unbounded_channel();
    let (release_first_tx, release_first_rx) = oneshot::channel();

    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let first = tokio::spawn({
        let admission = admission.clone();
        let worker = Arc::clone(&worker);
        let available = Arc::clone(&available);
        let acquired_tx = acquired_tx.clone();
        async move {
            let admitted = admission
                .admit(None, move |capacity| {
                    if available.load(Ordering::Relaxed) {
                        capacity.select(Arc::clone(&worker), ())
                    } else {
                        PrefillAdmissionAttempt::AtCapacity
                    }
                })
                .await
                .unwrap();
            acquired_tx.send(1).unwrap();
            let _ = release_first_rx.await;
            drop(admitted);
        }
    });
    wait_for_queued(&admission, 1).await;

    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let second = tokio::spawn({
        let admission = admission.clone();
        let worker = Arc::clone(&worker);
        let available = Arc::clone(&available);
        async move {
            let admitted = admission
                .admit(None, move |capacity| {
                    if available.load(Ordering::Relaxed) {
                        capacity.select(Arc::clone(&worker), ())
                    } else {
                        PrefillAdmissionAttempt::AtCapacity
                    }
                })
                .await
                .unwrap();
            acquired_tx.send(2).unwrap();
            drop(admitted);
        }
    });
    wait_for_queued(&admission, 2).await;

    available.store(true, Ordering::Relaxed);
    admission.notify_capacity_changed();
    assert_eq!(acquired_rx.recv().await, Some(1));
    assert_eq!(acquired_rx.recv().await, Some(2));
    release_first_tx.send(()).unwrap();

    first.await.unwrap();
    second.await.unwrap();
    assert_eq!(worker.load(), 0);
}

#[tokio::test(start_paused = true)]
async fn queue_head_rechecks_circuit_breaker_recovery_without_event() {
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(5));
    let full = worker("http://prefill-full");
    let occupied = admission.admit(None, select_worker(&full)).await.unwrap();
    let recovering: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://prefill-recovering")
            .worker_type(WorkerType::Prefill)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::from_secs(3600),
                ..Default::default()
            })
            .build(),
    );
    recovering.set_status(WorkerStatus::Ready);
    recovering.record_circuit_breaker_outcome(false);
    assert!(!recovering.is_available());

    let queued = admission.admit(None, {
        let full = Arc::clone(&full);
        let recovering = Arc::clone(&recovering);
        move |capacity| {
            if recovering.is_available() {
                capacity.select(Arc::clone(&recovering), ())
            } else {
                capacity.select(Arc::clone(&full), ())
            }
        }
    });
    let recovery = async {
        wait_for_queued(&admission, 1).await;
        let on_trial = recovering.readmit_circuit_breaker();
        assert!(on_trial, "the open circuit goes on trial");
    };
    let (admitted, ()) = tokio::join!(queued, recovery);
    let admitted = admitted.expect("queue head should recheck a silently recovered worker");

    assert_eq!(full.load(), 1);
    assert_eq!(recovering.load(), 1);
    drop(admitted);
    drop(occupied);
    assert_eq!(full.load(), 0);
    assert_eq!(recovering.load(), 0);
}

#[tokio::test]
async fn cancelled_waiters_are_removed_without_blocking_fifo() {
    let admission = PrefillAdmission::new(1, 2, Duration::from_secs(1));
    let worker = worker("http://prefill-cancel-head");
    let initial = admission.admit(None, select_worker(&worker)).await.unwrap();

    let cancelled = plain_attempt(&admission, &worker);
    wait_for_queued(&admission, 1).await;

    let middle = plain_attempt(&admission, &worker);
    wait_for_queued(&admission, 2).await;
    middle.abort();
    assert!(matches!(
        middle.await,
        Err(error) if error.is_cancelled()
    ));
    wait_for_queued(&admission, 1).await;

    let attempts = Arc::new(AtomicUsize::new(0));
    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let next = tokio::spawn({
        let admission = admission.clone();
        let worker = Arc::clone(&worker);
        let attempts = Arc::clone(&attempts);
        async move {
            admission
                .admit(None, move |capacity| {
                    attempts.fetch_add(1, Ordering::Relaxed);
                    capacity.select(Arc::clone(&worker), ())
                })
                .await
        }
    });
    wait_for_queued(&admission, 2).await;

    cancelled.abort();
    assert!(matches!(
        cancelled.await,
        Err(error) if error.is_cancelled()
    ));
    wait_for_queued(&admission, 1).await;
    for _ in 0..1_000 {
        if attempts.load(Ordering::Relaxed) > 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(attempts.load(Ordering::Relaxed) > 0);

    drop(initial);
    let admitted = next.await.unwrap().unwrap();
    drop(admitted);
}

#[tokio::test]
async fn queued_request_selects_again_without_worker_binding() {
    let admission = PrefillAdmission::new(1, 1, Duration::from_secs(1));
    let first_worker = worker("http://prefill-a");
    let second_worker = worker("http://prefill-b");
    let first = admission
        .admit(None, select_worker(&first_worker))
        .await
        .unwrap();
    let second = admission
        .admit(None, select_worker(&second_worker))
        .await
        .unwrap();
    let policy_calls = Arc::new(AtomicUsize::new(0));

    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let waiter = tokio::spawn({
        let admission = admission.clone();
        let first_worker = Arc::clone(&first_worker);
        let second_worker = Arc::clone(&second_worker);
        let policy_calls = Arc::clone(&policy_calls);
        async move {
            admission
                .admit(None, move |capacity| {
                    let selected = if capacity.has_capacity(&first_worker) {
                        Some(Arc::clone(&first_worker))
                    } else if capacity.has_capacity(&second_worker) {
                        Some(Arc::clone(&second_worker))
                    } else {
                        None
                    };
                    let Some(selected) = selected else {
                        return PrefillAdmissionAttempt::AtCapacity;
                    };
                    policy_calls.fetch_add(1, Ordering::Relaxed);
                    let url = selected.url().to_owned();
                    capacity.select(selected, url)
                })
                .await
        }
    });
    wait_for_queued(&admission, 1).await;
    assert_eq!(policy_calls.load(Ordering::Relaxed), 0);

    drop(second);
    let admitted = waiter.await.unwrap().unwrap();
    assert_eq!(admitted.selected, "http://prefill-b");
    assert_eq!(policy_calls.load(Ordering::Relaxed), 1);
    drop(admitted);
    drop(first);
}

#[tokio::test]
async fn unavailable_head_exposes_the_next_waiter() {
    let admission = PrefillAdmission::new(1, 2, Duration::from_secs(1));
    let worker = worker("http://prefill-unavailable-head");
    let unavailable = Arc::new(AtomicBool::new(false));

    #[expect(
        clippy::disallowed_methods,
        reason = "test waiter task is joined before the test ends"
    )]
    let first = tokio::spawn({
        let admission = admission.clone();
        let unavailable = Arc::clone(&unavailable);
        async move {
            admission
                .admit(None, move |_| {
                    if unavailable.load(Ordering::Relaxed) {
                        PrefillAdmissionAttempt::<()>::Unavailable
                    } else {
                        PrefillAdmissionAttempt::AtCapacity
                    }
                })
                .await
        }
    });
    wait_for_queued(&admission, 1).await;

    let second = plain_attempt(&admission, &worker);
    wait_for_queued(&admission, 2).await;

    unavailable.store(true, Ordering::Relaxed);
    admission.notify_capacity_changed();
    assert!(matches!(
        first.await.unwrap(),
        Err(PrefillAdmissionRejection::Unavailable)
    ));
    let admitted = second.await.unwrap().unwrap();
    drop(admitted);
}

#[tokio::test]
async fn unavailable_is_not_queued() {
    let admission = PrefillAdmission::new(1, 2, Duration::from_secs(1));
    let worker = worker("http://prefill-unavailable");
    let occupied = admission.admit(None, select_worker(&worker)).await.unwrap();

    let queued = plain_attempt(&admission, &worker);
    wait_for_queued(&admission, 1).await;

    let result = admission
        .admit(None, |_| PrefillAdmissionAttempt::<()>::Unavailable)
        .await;

    assert!(matches!(
        result,
        Err(PrefillAdmissionRejection::Unavailable)
    ));
    assert_eq!(admission.queued_requests(), 1);

    queued.abort();
    assert!(matches!(
        queued.await,
        Err(error) if error.is_cancelled()
    ));
    drop(occupied);
}

#[tokio::test]
async fn an_admitted_prefill_reports_completion_when_its_reservation_drops() {
    use smg_worker::identity::basic::{RequestCompletionSink, Worker, WorkerType};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;
    #[derive(Debug, Default)]
    struct CompletionSpy(std::sync::Mutex<Vec<String>>);
    impl RequestCompletionSink for CompletionSpy {
        fn request_completed(&self, worker: &dyn Worker) {
            self.0.lock().unwrap().push(worker.url().to_string());
        }
    }

    let spy = Arc::new(CompletionSpy::default());
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill-admitted")
            .worker_type(WorkerType::Prefill)
            .build(),
    );
    worker.set_completion_sink(Some(spy.clone() as Arc<dyn RequestCompletionSink>));
    let admission = PrefillAdmission::new(1, 0, Duration::from_secs(1));
    let admitted = admission
        .admit(None, select_worker(&worker))
        .await
        .expect("admitted");
    assert_eq!(worker.load(), 1);
    assert!(spy.0.lock().unwrap().is_empty());
    drop(admitted);
    assert_eq!(worker.load(), 0);
    assert_eq!(
        spy.0.lock().unwrap().as_slice(),
        ["grpc://prefill-admitted"]
    );
}

fn pair_selection<'a>(
    registry: &'a WorkerRegistry,
    policies: &'a PolicyRegistry,
    pairs: &'a PdPairIndex,
) -> impl for<'c> FnMut(Option<&PrefillSelectionContext<'c>>) -> Result<PlacedPair, Box<PairFailure>>
       + Send
       + 'a {
    move |capacity| {
        let inputs = PlacementInputs::default();
        select_pair(
            registry,
            policies,
            MODEL,
            pairs,
            None,
            capacity,
            inputs,
            Stated::nothing,
            None,
        )
    }
}

#[tokio::test]
async fn the_engines_pair_answers_prefills_at_their_limit_as_the_wait() {
    let registry = one_pair();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let _heard = hearing_pairs_on(&policies, false);
    let pairs = pairs_of(&registry, &policies);
    let admission = PrefillAdmission::new(1, 0, Duration::from_secs(1));
    let acquire = || {
        acquire_prefill(
            Some(&admission),
            None,
            |pair: &PlacedPair| &pair.prefill,
            pair_selection(&registry, &policies, &pairs),
            handed_on,
        )
    };
    let Ok(held) = acquire().await else {
        panic!("the first pair is admitted");
    };

    let mut verdicts = Vec::new();
    let mut select = pair_selection(&registry, &policies, &pairs);
    let second = admission
        .admit(None, |capacity| match select(Some(capacity)) {
            Ok(pair) => capacity.select(pair.prefill.into_worker(), ()),
            Err(failure) => {
                verdicts.push(failure.is_at_capacity());
                PrefillAdmissionAttempt::AtCapacity
            }
        })
        .await;
    assert!(matches!(second, Err(PrefillAdmissionRejection::QueueFull)));
    assert_eq!(verdicts, [true], "the engine's own answer is the wait");
    assert!(matches!(
        acquire().await,
        Err(PrefillAcquireError::Rejected(
            PrefillAdmissionRejection::QueueFull
        ))
    ));

    drop(held);
    assert!(acquire().await.is_ok(), "a released prefill takes the next");
}

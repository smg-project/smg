use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;

use super::*;
use crate::{
    definition::{StepDefinition, WorkflowDefinition},
    event::EventSubscriber,
    executor::StepExecutor,
    types::{BackoffStrategy, RetryPolicy, StepId, StepResult, WorkflowId},
};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct TimerData;

impl WorkflowData for TimerData {
    fn workflow_type() -> &'static str {
        "timer-test"
    }
}

struct AlwaysFail;

#[async_trait]
impl StepExecutor<TimerData> for AlwaysFail {
    async fn execute(&self, _ctx: &mut WorkflowContext<TimerData>) -> WorkflowResult<StepResult> {
        Err(WorkflowError::StepFailed {
            step_id: StepId::new("fail"),
            message: "forced failure".to_string(),
        })
    }
}

#[test]
fn clamp_cleanup_interval_bounds_zero_default_and_extreme_values() {
    assert_eq!(clamp_cleanup_interval(None), Duration::from_secs(300));
    assert_eq!(
        clamp_cleanup_interval(Some(Duration::ZERO)),
        Duration::from_millis(1)
    );
    assert_eq!(
        clamp_cleanup_interval(Some(Duration::from_nanos(1))),
        Duration::from_millis(1)
    );
    assert_eq!(
        clamp_cleanup_interval(Some(Duration::from_millis(20))),
        Duration::from_millis(20)
    );
    assert_eq!(
        clamp_cleanup_interval(Some(Duration::from_secs(31_536_000))),
        Duration::from_secs(31_536_000)
    );
    assert_eq!(
        clamp_cleanup_interval(Some(Duration::from_secs(31_536_001))),
        Duration::from_secs(31_536_000)
    );
    assert_eq!(
        clamp_cleanup_interval(Some(Duration::MAX)),
        Duration::from_secs(31_536_000)
    );
}

#[tokio::test(start_paused = true)]
async fn cleanup_task_clamps_zero_and_max_intervals_without_panicking() {
    for interval in [Duration::ZERO, Duration::MAX] {
        let engine = WorkflowEngine::<TimerData>::new();
        let mut expired = WorkflowState::new(
            WorkflowInstanceId::new(),
            WorkflowId::new("expired-wf"),
            TimerData,
        );
        expired.status = WorkflowStatus::Completed;
        expired.updated_at = Utc::now() - chrono::Duration::seconds(10);
        let expired_id = expired.instance_id;
        engine.state_store.save(expired).await.unwrap();

        let handle = engine.start_cleanup_task(Some(Duration::from_secs(1)), Some(interval));
        tokio::time::advance(Duration::from_millis(2)).await;
        tokio::task::yield_now().await;
        assert!(
            matches!(
                engine.state_store.load(expired_id).await,
                Err(WorkflowError::NotFound(_))
            ),
            "clamped cleanup interval {interval:?} must still remove expired workflows"
        );
        engine.shutdown();
        timeout(Duration::from_secs(2), handle)
            .await
            .expect("cleanup task must stop on shutdown")
            .expect("cleanup task must not panic");
    }
}

#[tokio::test(start_paused = true)]
async fn wait_before_retry_handles_zero_finite_and_overflowing_delays() {
    let engine = WorkflowEngine::<TimerData>::new();
    let step = StepDefinition::new("retry-step", "Retry Step", Arc::new(AlwaysFail));
    let state = WorkflowState::new(WorkflowInstanceId::new(), WorkflowId::new("wf"), TimerData);
    let instance_id = state.instance_id;
    engine.state_store.save(state).await.unwrap();

    let mut zero_backoff =
        WorkflowEngine::<TimerData>::create_backoff(&BackoffStrategy::Fixed(Duration::ZERO));
    let t0 = tokio::time::Instant::now();
    engine
        .wait_before_retry(instance_id, &step, &mut zero_backoff, 0)
        .await;
    assert_eq!(t0.elapsed(), Duration::ZERO);

    let mut finite_backoff = WorkflowEngine::<TimerData>::create_backoff(&BackoffStrategy::Fixed(
        Duration::from_millis(400),
    ));
    let t1 = tokio::time::Instant::now();
    engine
        .wait_before_retry(instance_id, &step, &mut finite_backoff, 0)
        .await;
    assert!(t1.elapsed() >= Duration::from_millis(400));

    let mut huge_backoff =
        WorkflowEngine::<TimerData>::create_backoff(&BackoffStrategy::Fixed(Duration::MAX));
    let t2 = tokio::time::Instant::now();
    tokio::join!(
        engine.wait_before_retry(instance_id, &step, &mut huge_backoff, 0),
        async {
            tokio::time::advance(Duration::from_millis(300)).await;
            tokio::task::yield_now().await;
            engine.cancel_workflow(instance_id).await.unwrap();
            tokio::time::advance(Duration::from_millis(300)).await;
        }
    );
    assert!(t2.elapsed() >= CANCELLATION_READ_INTERVAL);
}

#[tokio::test(start_paused = true)]
async fn workflow_with_max_retry_delay_cancels_cleanly_without_panicking() {
    struct OnRetrying(Arc<Notify>);
    #[async_trait]
    impl EventSubscriber for OnRetrying {
        async fn on_event(&self, event: &WorkflowEvent) {
            if matches!(event, WorkflowEvent::StepRetrying { .. }) {
                self.0.notify_one();
            }
        }
    }

    let engine = WorkflowEngine::<TimerData>::new();
    let retrying = Arc::new(Notify::new());
    engine
        .event_bus()
        .subscribe(Arc::new(OnRetrying(Arc::clone(&retrying))))
        .await;
    let def = WorkflowDefinition::new("max-retry-wf", "Max Retry").add_step(
        StepDefinition::new("fail", "Fail", Arc::new(AlwaysFail)).with_retry(RetryPolicy {
            max_attempts: 2,
            backoff: BackoffStrategy::Fixed(Duration::MAX),
        }),
    );
    engine.register_workflow(def).unwrap();

    let id = engine
        .start_workflow(WorkflowId::new("max-retry-wf"), TimerData)
        .await
        .unwrap();

    timeout(Duration::from_secs(5), retrying.notified())
        .await
        .expect("step must enter retry wait");

    engine.cancel_workflow(id).await.unwrap();
    let outcome = engine
        .wait_for_completion(id, "max-retry", Duration::from_secs(5))
        .await;
    assert!(
        outcome
            .as_deref()
            .is_err_and(|msg| msg.contains("cancelled")),
        "expected cancelled outcome, got {outcome:?}"
    );
}

#[test]
fn linear_backoff_saturates_instead_of_overflowing() {
    let mut backoff = LinearBackoff::new(Duration::MAX, Duration::MAX);
    assert_eq!(backoff.next_backoff(), Duration::MAX);
    assert_eq!(backoff.next_backoff(), Duration::MAX);

    let mut capped = LinearBackoff::new(
        Duration::from_secs(u64::MAX / 2 + 1),
        Duration::from_secs(10),
    );
    let _ = capped.next_backoff();
    assert_eq!(capped.next_backoff(), Duration::from_secs(10));
}

#[tokio::test(start_paused = true)]
async fn step_delay_and_schedule_wait_overflow_do_not_panic_and_cancel_cleanly() {
    let step = StepDefinition::new("delayed", "Delayed", Arc::new(AlwaysFail))
        .with_delay(Duration::MAX)
        .scheduled_at(Utc::now() + chrono::Duration::seconds(60));
    assert_eq!(
        WorkflowEngine::<TimerData>::calculate_wait_duration(&step),
        Some(Duration::MAX)
    );

    let engine = WorkflowEngine::<TimerData>::new();
    let def = WorkflowDefinition::new("max-delay-wf", "Max Delay").add_step(
        StepDefinition::new("delayed", "Delayed", Arc::new(AlwaysFail)).with_delay(Duration::MAX),
    );
    engine.register_workflow(def).unwrap();

    let id = engine
        .start_workflow(WorkflowId::new("max-delay-wf"), TimerData)
        .await
        .unwrap();

    tokio::time::advance(Duration::from_millis(250)).await;
    tokio::task::yield_now().await;
    let state = engine.state_store.load(id).await.expect("state present");
    assert_eq!(state.status, WorkflowStatus::Running);

    engine.cancel_workflow(id).await.unwrap();
    let outcome = engine
        .wait_for_completion(id, "max-delay", Duration::from_secs(5))
        .await;
    assert!(
        outcome
            .as_deref()
            .is_err_and(|msg| msg.contains("cancelled")),
        "expected cancelled outcome, got {outcome:?}"
    );
}

#[test]
fn waiting_tracker_handles_unbounded_zero_and_finite_delays() {
    let mut tracker = StepTracker::default();
    tracker.set_waiting(0, None);
    assert_eq!(time_to_next_wait(&tracker), Duration::MAX);
    assert!(tracker.get_ready_waiting_indices().is_empty());

    let def = WorkflowDefinition::new("delay-mix-wf", "Delay Mix")
        .add_step(
            StepDefinition::new("zero", "Zero", Arc::new(AlwaysFail)).with_delay(Duration::ZERO),
        )
        .add_step(
            StepDefinition::new("finite", "Finite", Arc::new(AlwaysFail))
                .with_delay(Duration::from_secs(60)),
        )
        .add_step(
            StepDefinition::new("max", "Max", Arc::new(AlwaysFail)).with_delay(Duration::MAX),
        );
    let mut tracker = StepTracker::default();
    let scan = ReadyScan {
        wait_ready: vec![],
        deps_ready: vec![0, 1, 2],
        total_processed: 0,
        running: 0,
        waiting: 0,
    };
    let (ready, added) = WorkflowEngine::<TimerData>::schedule_ready(&mut tracker, &def, &scan);
    assert_eq!(ready, vec![0]);
    assert_eq!(added, 2);
    assert_eq!(tracker.waiting_until.get(&2), Some(&None));
    let wait = time_to_next_wait(&tracker);
    assert!(wait > Duration::from_secs(50) && wait <= Duration::from_secs(60));
    assert!(tracker.get_ready_waiting_indices().is_empty());
}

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
    let wait_fut = engine.wait_before_retry(instance_id, &step, &mut huge_backoff, 0);
    tokio::pin!(wait_fut);
    assert!(
        timeout(Duration::from_millis(600), &mut wait_fut)
            .await
            .is_err(),
        "overflowing retry delay must remain pending before cancellation"
    );
    engine.cancel_workflow(instance_id).await.unwrap();
    timeout(Duration::from_secs(1), &mut wait_fut)
        .await
        .expect("cancelled overflowing retry wait must complete within bounded time");

    let live_state = WorkflowState::new(
        WorkflowInstanceId::new(),
        WorkflowId::new("wf-lin"),
        TimerData,
    );
    let live_id = live_state.instance_id;
    engine.state_store.save(live_state).await.unwrap();
    let mut capped_linear = WorkflowEngine::<TimerData>::create_backoff(&BackoffStrategy::Linear {
        increment: Duration::MAX,
        max: Duration::from_secs(10),
    });
    let t3 = tokio::time::Instant::now();
    timeout(
        Duration::from_secs(15),
        engine.wait_before_retry(live_id, &step, &mut capped_linear, 0),
    )
    .await
    .expect("linear backoff with finite max must not wait indefinitely");
    assert!(t3.elapsed() >= Duration::from_secs(10));

    let mut capped_exp =
        WorkflowEngine::<TimerData>::create_backoff(&BackoffStrategy::Exponential {
            base: Duration::MAX,
            max: Duration::from_secs(10),
        });
    let t4 = tokio::time::Instant::now();
    timeout(
        Duration::from_secs(20),
        engine.wait_before_retry(live_id, &step, &mut capped_exp, 0),
    )
    .await
    .expect("exponential backoff with finite max must not wait indefinitely");
    assert!(
        t4.elapsed() >= Duration::from_secs(5)
            && t4.elapsed() <= Duration::from_secs(15) + Duration::from_millis(1)
    );

    engine
        .wait_before_retry(live_id, &step, &mut zero_backoff, u32::MAX)
        .await;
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
    assert_eq!(capped.next_backoff(), Duration::from_secs(10));
    assert_eq!(capped.next_backoff(), Duration::from_secs(10));

    let mut max_inc = LinearBackoff::new(Duration::MAX, Duration::from_secs(10));
    assert_eq!(max_inc.next_backoff(), Duration::from_secs(10));
    assert_eq!(max_inc.next_backoff(), Duration::from_secs(10));

    let mut normal = LinearBackoff::new(Duration::from_secs(3), Duration::from_secs(10));
    assert_eq!(normal.next_backoff(), Duration::from_secs(3));
    assert_eq!(normal.next_backoff(), Duration::from_secs(6));
    assert_eq!(normal.next_backoff(), Duration::from_secs(9));
    assert_eq!(normal.next_backoff(), Duration::from_secs(10));
    assert_eq!(normal.next_backoff(), Duration::from_secs(10));
}

#[test]
fn exponential_backoff_caps_initial_interval_to_max() {
    let max = Duration::from_secs(10);
    let upper = Duration::from_secs(15) + Duration::from_nanos(1);
    for initial in [Duration::from_secs(60), Duration::MAX] {
        let mut low = ExponentialBackoff::new(initial, max);
        assert_eq!(low.next_delay(0.0), Duration::from_secs(5));
        assert_eq!(low.next_delay(0.0), Duration::from_secs(5));

        let mut high = ExponentialBackoff::new(initial, max);
        let first = high.next_delay(1.0 - f64::EPSILON);
        assert!(
            first >= Duration::from_secs(5) && first <= upper,
            "initial={initial:?} produced first delay {first:?} above {upper:?}"
        );
        let second = high.next_delay(1.0 - f64::EPSILON);
        assert!(second >= Duration::from_secs(5) && second <= upper);
    }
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
    assert_eq!(
        engine.active_workflows.load(Ordering::Acquire),
        1,
        "delayed workflow task must remain active before cancellation"
    );
    let state = engine.state_store.load(id).await.expect("state present");
    assert_eq!(state.status, WorkflowStatus::Running);

    engine.cancel_workflow(id).await.unwrap();
    assert!(
        engine.wait_for_shutdown(Duration::from_secs(5)).await,
        "delayed workflow task must exit within timeout after cancellation"
    );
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

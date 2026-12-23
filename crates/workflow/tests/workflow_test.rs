use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc,
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tokio::{
    sync::Notify,
    time::{sleep, timeout},
};
use wfaas::{
    BackoffStrategy, EventSubscriber, FailureAction, InMemoryStore, LoggingSubscriber, RetryPolicy,
    StateStore, StepDefinition, StepExecutor, StepId, StepResult, StepStatus, ValidationError,
    WorkflowContext, WorkflowData, WorkflowDefinition, WorkflowEngine, WorkflowError,
    WorkflowEvent, WorkflowInstanceId, WorkflowResult, WorkflowState, WorkflowStatus,
};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct TestWorkflowData {
    pub execution_count: u32,
    pub test_key: Option<String>,
}

impl WorkflowData for TestWorkflowData {
    fn workflow_type() -> &'static str {
        "test_workflow"
    }
}

struct CountingStep {
    counter: Arc<AtomicU32>,
    should_succeed_after: u32,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for CountingStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let count = self.counter.fetch_add(1, Ordering::SeqCst) + 1;

        context.data.execution_count = count;

        if count >= self.should_succeed_after {
            Ok(StepResult::Success)
        } else {
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("counting_step"),
                message: format!("Not ready yet, attempt {count}"),
            })
        }
    }
}

struct AlwaysSucceedStep;

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for AlwaysSucceedStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        Ok(StepResult::Success)
    }
}

struct AlwaysFailStep;

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for AlwaysFailStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        Ok(StepResult::Failure)
    }
}

struct TrackingStep {
    counter: Arc<AtomicU32>,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for TrackingStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        self.counter.fetch_add(1, Ordering::SeqCst);
        Ok(StepResult::Success)
    }
}

#[tokio::test]
async fn test_simple_workflow_execution() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    engine
        .event_bus()
        .subscribe(Arc::new(LoggingSubscriber))
        .await;

    let workflow = WorkflowDefinition::new("test_workflow", "Simple Test Workflow")
        .add_step(StepDefinition::new(
            "step1",
            "First Step",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(StepDefinition::new(
            "step2",
            "Second Step",
            Arc::new(AlwaysSucceedStep),
        ));

    let instance_id = started(&engine, workflow).await.unwrap();

    sleep(Duration::from_millis(100)).await;

    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(state.step_states.len(), 2);
}

#[tokio::test]
async fn test_workflow_with_retry() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    engine
        .event_bus()
        .subscribe(Arc::new(LoggingSubscriber))
        .await;

    let counter = Arc::new(AtomicU32::new(0));

    let workflow = WorkflowDefinition::new("retry_workflow", "Workflow with Retry").add_step(
        StepDefinition::new(
            "retry_step",
            "Step that retries",
            Arc::new(CountingStep {
                counter: Arc::clone(&counter),
                should_succeed_after: 3,
            }),
        )
        .with_retry(RetryPolicy {
            max_attempts: 5,
            backoff: BackoffStrategy::Fixed(Duration::from_millis(10)),
        })
        .with_timeout(Duration::from_secs(5)),
    );

    let instance_id = started(&engine, workflow).await.unwrap();

    sleep(Duration::from_millis(500)).await;

    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);

    let step_state = state.step_states.get(&StepId::new("retry_step")).unwrap();
    assert_eq!(step_state.status, StepStatus::Succeeded);
    assert_eq!(step_state.attempt, 3); // Should have taken 3 attempts

    assert_eq!(counter.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn test_workflow_failure_after_max_retries() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    engine
        .event_bus()
        .subscribe(Arc::new(LoggingSubscriber))
        .await;

    let counter = Arc::new(AtomicU32::new(0));

    let workflow = WorkflowDefinition::new("failing_workflow", "Workflow that Fails").add_step(
        StepDefinition::new(
            "failing_step",
            "Step that always fails",
            Arc::new(CountingStep {
                counter: Arc::clone(&counter),
                should_succeed_after: 10, // Will never succeed within max_attempts
            }),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::from_millis(10)),
        })
        .with_failure_action(FailureAction::FailWorkflow),
    );

    let instance_id = started(&engine, workflow).await.unwrap();

    sleep(Duration::from_millis(500)).await;

    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Failed);

    let step_state = state.step_states.get(&StepId::new("failing_step")).unwrap();
    assert_eq!(step_state.status, StepStatus::Failed);
    assert_eq!(step_state.attempt, 3); // Should have tried 3 times

    assert_eq!(counter.load(Ordering::SeqCst), 3);
}

struct PanickingStep;

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for PanickingStep {
    #[expect(clippy::panic, reason = "the case needs a step that panics")]
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        panic!("the step's own words");
    }
}

#[tokio::test]
async fn a_step_that_panics_ends_its_run_as_failed() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let workflow = WorkflowDefinition::new("panicking_workflow", "A step panics").add_step(
        StepDefinition::new(
            "panicking_step",
            "Step that panics",
            Arc::new(PanickingStep),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::from_millis(10)),
        })
        .with_failure_action(FailureAction::FailWorkflow),
    );
    let instance_id = started(&engine, workflow).await.unwrap();

    let state = engine
        .wait_for_terminal_state(instance_id, "panicking", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(state.status, WorkflowStatus::Failed);
    let step_state = state
        .step_states
        .get(&StepId::new("panicking_step"))
        .unwrap();
    assert_eq!(step_state.status, StepStatus::Failed);
    assert_eq!(step_state.attempt, 1);
    assert_eq!(step_state.last_error.as_deref(), Some("Step failed"));
    assert_eq!(
        wfaas::completion_outcome(&state, "panicking"),
        Err("Workflow failed at step panicking_step: Step failed".to_string())
    );
    assert!(!format!("{state:?}").contains("the step's own words"));
}

#[derive(Debug, Clone, Copy)]
enum PanicsIn {
    RunIf,
    IsRetryable,
    OnSuccess,
    OnFailure,
}

struct HookPanics {
    at: PanicsIn,
    entered: Arc<AtomicU32>,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for HookPanics {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        match self.at {
            PanicsIn::RunIf | PanicsIn::OnSuccess => Ok(StepResult::Success),
            PanicsIn::IsRetryable | PanicsIn::OnFailure => Err(WorkflowError::StepFailed {
                step_id: StepId::new("hooked_step"),
                message: "its own failure".to_string(),
            }),
        }
    }

    #[expect(clippy::panic, reason = "the case needs a retry answer that panics")]
    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        if matches!(self.at, PanicsIn::IsRetryable) {
            self.entered.fetch_add(1, Ordering::SeqCst);
            panic!("the retry answer's own words");
        }
        false
    }

    #[expect(clippy::panic, reason = "the case needs a hook that panics")]
    async fn on_success(&self, _context: &WorkflowContext<TestWorkflowData>) -> WorkflowResult<()> {
        if matches!(self.at, PanicsIn::OnSuccess) {
            self.entered.fetch_add(1, Ordering::SeqCst);
            panic!("the success hook's own words");
        }
        Ok(())
    }

    #[expect(clippy::panic, reason = "the case needs a hook that panics")]
    async fn on_failure(
        &self,
        _context: &WorkflowContext<TestWorkflowData>,
        _error: &WorkflowError,
    ) -> WorkflowResult<()> {
        if matches!(self.at, PanicsIn::OnFailure) {
            self.entered.fetch_add(1, Ordering::SeqCst);
            panic!("the failure hook's own words");
        }
        Ok(())
    }
}

#[tokio::test]
async fn a_panic_in_a_steps_condition_or_hooks_ends_its_run() {
    const FAILURE: &str = "Step failed: hooked_step - its own failure";
    let rows = [
        (
            PanicsIn::RunIf,
            WorkflowStatus::Failed,
            StepStatus::Failed,
            Some("Step failed"),
        ),
        (
            PanicsIn::IsRetryable,
            WorkflowStatus::Failed,
            StepStatus::Failed,
            Some(FAILURE),
        ),
        (
            PanicsIn::OnSuccess,
            WorkflowStatus::Completed,
            StepStatus::Succeeded,
            None,
        ),
        (
            PanicsIn::OnFailure,
            WorkflowStatus::Failed,
            StepStatus::Failed,
            Some(FAILURE),
        ),
    ];
    for (panics_in, run, step, error) in rows {
        let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
        let entered = Arc::new(AtomicU32::new(0));
        let mut hooked = StepDefinition::new(
            "hooked_step",
            "Step whose other code panics",
            Arc::new(HookPanics {
                at: panics_in,
                entered: Arc::clone(&entered),
            }),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::from_millis(10)),
        })
        .with_failure_action(FailureAction::FailWorkflow);
        if matches!(panics_in, PanicsIn::RunIf) {
            let entered = Arc::clone(&entered);
            let condition = move |_: &WorkflowContext<TestWorkflowData>| -> bool {
                entered.fetch_add(1, Ordering::SeqCst);
                panic!("the condition's own words")
            };
            hooked = hooked.run_if(condition);
        }
        let workflow = WorkflowDefinition::new("hooked_workflow", "A step's other code panics")
            .add_step(hooked);
        let instance_id = started(&engine, workflow).await.unwrap();

        let state = engine
            .wait_for_terminal_state(instance_id, "hooked", Duration::from_secs(5))
            .await
            .map_err(|error| format!("{panics_in:?}: {error}"))
            .unwrap();

        assert_eq!(state.status, run, "{panics_in:?}");
        let step_state = state.step_states.get(&StepId::new("hooked_step")).unwrap();
        assert_eq!(step_state.status, step, "{panics_in:?}");
        assert_eq!(step_state.last_error.as_deref(), error, "{panics_in:?}");
        if matches!(panics_in, PanicsIn::IsRetryable) {
            assert_eq!(step_state.attempt, 1, "a panicked answer allows no retry");
        }
        assert_eq!(entered.load(Ordering::SeqCst), 1, "{panics_in:?} ran once");
    }
}

#[derive(Debug, Clone, Copy)]
enum Call {
    Execute,
    OnSuccess,
    OnFailure,
}

type Boxed<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

struct PanicsAtCall(Call);

impl StepExecutor<TestWorkflowData> for PanicsAtCall {
    #[expect(clippy::panic, reason = "the case needs a call that panics")]
    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        _context: &'life1 mut WorkflowContext<TestWorkflowData>,
    ) -> Boxed<'async_trait, WorkflowResult<StepResult>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        match self.0 {
            Call::Execute => panic!("the call's own words"),
            Call::OnSuccess => Box::pin(async { Ok(StepResult::Success) }),
            Call::OnFailure => Box::pin(async {
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("called_step"),
                    message: "its own failure".to_string(),
                })
            }),
        }
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }

    #[expect(clippy::panic, reason = "the case needs a call that panics")]
    fn on_success<'life0, 'life1, 'async_trait>(
        &'life0 self,
        _context: &'life1 WorkflowContext<TestWorkflowData>,
    ) -> Boxed<'async_trait, WorkflowResult<()>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        if matches!(self.0, Call::OnSuccess) {
            panic!("the call's own words");
        }
        Box::pin(async { Ok(()) })
    }

    #[expect(clippy::panic, reason = "the case needs a call that panics")]
    fn on_failure<'life0, 'life1, 'life2, 'async_trait>(
        &'life0 self,
        _context: &'life1 WorkflowContext<TestWorkflowData>,
        _error: &'life2 WorkflowError,
    ) -> Boxed<'async_trait, WorkflowResult<()>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        Self: 'async_trait,
    {
        if matches!(self.0, Call::OnFailure) {
            panic!("the call's own words");
        }
        Box::pin(async { Ok(()) })
    }
}

#[tokio::test]
async fn a_method_that_panics_as_it_is_called_is_caught() {
    let rows = [
        (
            Call::Execute,
            WorkflowStatus::Failed,
            StepStatus::Failed,
            Some("Step failed"),
        ),
        (
            Call::OnSuccess,
            WorkflowStatus::Completed,
            StepStatus::Succeeded,
            None,
        ),
        (
            Call::OnFailure,
            WorkflowStatus::Failed,
            StepStatus::Failed,
            Some("Step failed: called_step - its own failure"),
        ),
    ];
    for (call, run, step, error) in rows {
        let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
        let workflow = WorkflowDefinition::new("called_workflow", "A call panics").add_step(
            StepDefinition::new(
                "called_step",
                "Step whose call panics",
                Arc::new(PanicsAtCall(call)),
            )
            .with_failure_action(FailureAction::FailWorkflow),
        );
        let instance_id = started(&engine, workflow).await.unwrap();

        let state = engine
            .wait_for_terminal_state(instance_id, "called", Duration::from_secs(5))
            .await
            .map_err(|error| format!("{call:?}: {error}"))
            .unwrap();

        assert_eq!(state.status, run, "{call:?}");
        let step_state = state.step_states.get(&StepId::new("called_step")).unwrap();
        assert_eq!(step_state.status, step, "{call:?}");
        assert_eq!(step_state.last_error.as_deref(), error, "{call:?}");
    }
}

#[tokio::test]
async fn a_condition_that_panics_ends_its_run_by_the_steps_failure_action() {
    const FAILURE: &str = "Step failed";
    let rows = [
        (
            FailureAction::FailWorkflow,
            WorkflowStatus::Failed,
            StepStatus::Failed,
            Err(format!("Workflow failed at step gated_step: {FAILURE}")),
        ),
        (
            FailureAction::ContinueNextStep,
            WorkflowStatus::Completed,
            StepStatus::Skipped,
            Ok("gated completed successfully via workflow".to_string()),
        ),
    ];
    for (action, run, step, outcome) in rows {
        let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
        let condition =
            |_: &WorkflowContext<TestWorkflowData>| -> bool { panic!("the condition's own words") };
        let workflow = WorkflowDefinition::new("gated_workflow", "A condition panics").add_step(
            StepDefinition::new(
                "gated_step",
                "Step whose condition panics",
                Arc::new(HookPanics {
                    at: PanicsIn::RunIf,
                    entered: Arc::default(),
                }),
            )
            .with_failure_action(action)
            .run_if(condition),
        );
        let instance_id = started(&engine, workflow).await.unwrap();

        let state = engine
            .wait_for_terminal_state(instance_id, "gated", Duration::from_secs(5))
            .await
            .unwrap();

        assert_eq!(state.status, run, "{action:?}");
        let step_state = state.step_states.get(&StepId::new("gated_step")).unwrap();
        assert_eq!(step_state.status, step, "{action:?}");
        assert_eq!(
            step_state.last_error.as_deref(),
            Some(FAILURE),
            "{action:?}"
        );
        assert_eq!(
            wfaas::completion_outcome(&state, "gated"),
            outcome,
            "{action:?}"
        );
    }
}

struct FailsForGood;

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for FailsForGood {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        Err(WorkflowError::StepFailed {
            step_id: StepId::new("fails"),
            message: "its own words".to_string(),
        })
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

fn a_failure_beside_a_later_attempt(id: &str) -> WorkflowDefinition<TestWorkflowData> {
    WorkflowDefinition::new(id, "A failure beside a later attempt")
        .add_step(StepDefinition::new(
            "fails",
            "Fails for good",
            Arc::new(FailsForGood),
        ))
        .add_step(
            StepDefinition::new(
                "retries",
                "Succeeds at its second attempt",
                Arc::new(CountingStep {
                    counter: Arc::new(AtomicU32::new(0)),
                    should_succeed_after: 2,
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 2,
                backoff: BackoffStrategy::Fixed(Duration::from_millis(50)),
            }),
        )
}

const FAILED_AT_FAILS: &str = "Workflow failed at step fails: Step failed: fails - its own words";

#[tokio::test]
async fn a_failed_runs_outcome_names_the_step_that_failed() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let workflow = a_failure_beside_a_later_attempt("two_branches");
    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Failed);
    assert_eq!(
        state.step_states[&StepId::new("retries")].status,
        StepStatus::Succeeded
    );
    assert_eq!(
        wfaas::completion_outcome(&state, "two branches"),
        Err(FAILED_AT_FAILS.to_string())
    );
}

#[tokio::test]
async fn a_blocked_runs_outcome_names_the_step_that_failed() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let workflow = a_failure_beside_a_later_attempt("a_blocked_branch").add_step(
        StepDefinition::new(
            "waits",
            "Waits on the step that fails",
            Arc::new(AlwaysSucceedStep),
        )
        .depends_on(&["fails"]),
    );
    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Failed);
    assert_eq!(
        state.step_states[&StepId::new("retries")].status,
        StepStatus::Succeeded
    );
    assert_eq!(
        wfaas::completion_outcome(&state, "a blocked branch"),
        Err(FAILED_AT_FAILS.to_string())
    );
}

struct FailsLater(Duration);

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for FailsLater {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        sleep(self.0).await;
        Err(WorkflowError::StepFailed {
            step_id: StepId::new("fails_later"),
            message: "its later words".to_string(),
        })
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[derive(Default)]
struct FailedSteps(parking_lot::Mutex<Vec<StepId>>);

#[async_trait::async_trait]
impl EventSubscriber for FailedSteps {
    async fn on_event(&self, event: &WorkflowEvent) {
        if let WorkflowEvent::WorkflowFailed { failed_step, .. } = event {
            self.0.lock().push(failed_step.clone());
        }
    }
}

#[tokio::test]
async fn a_run_of_two_failed_steps_is_named_by_the_first_to_fail() {
    // A set of the failed steps gives either first, so one run proves little: sixteen do.
    const RUNS: usize = 16;
    let failed = Arc::new(FailedSteps::default());
    for run in 0..RUNS {
        let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
        let events: Arc<dyn EventSubscriber> = Arc::clone(&failed) as _;
        engine.event_bus().subscribe(events).await;
        let workflow = WorkflowDefinition::new("two_failures", "Two failures")
            .add_step(StepDefinition::new(
                "fails",
                "Fails for good",
                Arc::new(FailsForGood),
            ))
            .add_step(StepDefinition::new(
                "fails_later",
                "Fails for good, later",
                Arc::new(FailsLater(Duration::from_millis(20))),
            ));
        let instance_id = started(&engine, workflow).await.unwrap();

        let state = wait_until_settled(&engine, instance_id).await.unwrap();
        assert_eq!(
            wfaas::completion_outcome(&state, "two failures"),
            Err(FAILED_AT_FAILS.to_string()),
            "run {run}"
        );
    }

    // The bus tells its subscribers on tasks of their own, so the events are waited for.
    timeout(Duration::from_secs(5), async {
        while failed.0.lock().len() < RUNS {
            sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("every run's failed event arrives");
    assert_eq!(*failed.0.lock(), vec![StepId::new("fails"); RUNS]);
}

#[tokio::test]
async fn a_step_that_fails_at_its_condition_is_the_current_step_at_once() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let workflow = WorkflowDefinition::new("failed_gate", "A failed gate in a running workflow")
        .add_step(StepDefinition::new(
            "before",
            "Runs first",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(
            StepDefinition::new(
                "gated",
                "Fails at its condition",
                Arc::new(AlwaysSucceedStep),
            )
            .depends_on(&["before"])
            .run_if(|_| panic!("the condition's own words")),
        )
        .add_step(
            StepDefinition::new("later", "Keeps the run going", Arc::new(AlwaysSucceedStep))
                .with_delay(Duration::from_secs(60)),
        );
    let instance_id = started(&engine, workflow).await.unwrap();
    let gated = StepId::new("gated");

    let running = timeout(Duration::from_secs(5), async {
        loop {
            let state = engine.get_status(instance_id).await.unwrap();
            if state.step_states[&gated].status == StepStatus::Failed {
                break state;
            }
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the gate fails");
    assert_eq!(running.status, WorkflowStatus::Running);
    assert_eq!(running.current_step, Some(gated.clone()));

    engine.cancel_workflow(instance_id).await.unwrap();
    assert!(engine.wait_for_shutdown(Duration::from_secs(5)).await);
    let cancelled = engine
        .wait_for_terminal_state(instance_id, "failed gate", Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(cancelled.status, WorkflowStatus::Cancelled);
    assert_eq!(cancelled.current_step, Some(gated));
}

#[tokio::test]
async fn test_workflow_continue_on_failure() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    engine
        .event_bus()
        .subscribe(Arc::new(LoggingSubscriber))
        .await;

    let counter = Arc::new(AtomicU32::new(0));

    let workflow = WorkflowDefinition::new("continue_workflow", "Continue on Failure")
        .add_step(
            StepDefinition::new(
                "failing_step",
                "Step that fails",
                Arc::new(CountingStep {
                    counter: Arc::clone(&counter),
                    should_succeed_after: 10,
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 2,
                backoff: BackoffStrategy::Fixed(Duration::from_millis(10)),
            })
            .with_failure_action(FailureAction::ContinueNextStep),
        )
        .add_step(StepDefinition::new(
            "success_step",
            "Step that succeeds",
            Arc::new(AlwaysSucceedStep),
        ));

    let instance_id = started(&engine, workflow).await.unwrap();

    sleep(Duration::from_millis(500)).await;

    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);

    let step1_state = state.step_states.get(&StepId::new("failing_step")).unwrap();
    assert_eq!(step1_state.status, StepStatus::Skipped);

    let step2_state = state.step_states.get(&StepId::new("success_step")).unwrap();
    assert_eq!(step2_state.status, StepStatus::Succeeded);
}

#[tokio::test]
async fn test_workflow_context_sharing() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    struct ContextWriterStep {
        value: String,
    }

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for ContextWriterStep {
        async fn execute(
            &self,
            context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            context.data.test_key = Some(self.value.clone());
            Ok(StepResult::Success)
        }
    }

    struct ContextReaderStep {
        expected_value: String,
    }

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for ContextReaderStep {
        async fn execute(
            &self,
            context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            let value = context
                .data
                .test_key
                .as_ref()
                .ok_or_else(|| WorkflowError::ContextValueNotFound("test_key".to_string()))?;

            if value == &self.expected_value {
                Ok(StepResult::Success)
            } else {
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("reader"),
                    message: format!("Expected {}, got {}", self.expected_value, value),
                })
            }
        }
    }

    let workflow = WorkflowDefinition::new("context_workflow", "Context Sharing Test")
        .add_step(StepDefinition::new(
            "writer",
            "Write to context",
            Arc::new(ContextWriterStep {
                value: "test_value".to_string(),
            }),
        ))
        .add_step(StepDefinition::new(
            "reader",
            "Read from context",
            Arc::new(ContextReaderStep {
                expected_value: "test_value".to_string(),
            }),
        ));

    let instance_id = started(&engine, workflow).await.unwrap();

    sleep(Duration::from_millis(100)).await;

    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);
}

type Timeline = Arc<parking_lot::RwLock<Vec<(String, std::time::Instant)>>>;

struct TimingStep {
    step_name: String,
    duration_ms: u64,
    start_times: Timeline,
    end_times: Timeline,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for TimingStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let start = std::time::Instant::now();
        self.start_times
            .write()
            .push((self.step_name.clone(), start));

        sleep(Duration::from_millis(self.duration_ms)).await;

        let end = std::time::Instant::now();
        self.end_times.write().push((self.step_name.clone(), end));

        Ok(StepResult::Success)
    }
}

fn timing_step(
    name: &str,
    duration_ms: u64,
    start_times: &Timeline,
    end_times: &Timeline,
) -> Arc<dyn StepExecutor<TestWorkflowData>> {
    Arc::new(TimingStep {
        step_name: name.to_string(),
        duration_ms,
        start_times: Arc::clone(start_times),
        end_times: Arc::clone(end_times),
    })
}

async fn started(
    engine: &WorkflowEngine<TestWorkflowData>,
    workflow: WorkflowDefinition<TestWorkflowData>,
) -> Result<WorkflowInstanceId, String> {
    let workflow_id = workflow.id.clone();
    engine
        .register_workflow(workflow)
        .map_err(|error| error.to_string())?;
    engine
        .start_workflow(workflow_id, TestWorkflowData::default())
        .await
        .map_err(|error| error.to_string())
}

async fn wait_until_settled(
    engine: &WorkflowEngine<TestWorkflowData>,
    instance_id: WorkflowInstanceId,
) -> WorkflowResult<WorkflowState<TestWorkflowData>> {
    let mut state = engine.get_status(instance_id).await?;
    for _ in 0..100 {
        if state.status != WorkflowStatus::Running && state.status != WorkflowStatus::Pending {
            break;
        }
        sleep(Duration::from_millis(50)).await;
        state = engine.get_status(instance_id).await?;
    }
    Ok(state)
}

#[tokio::test]
async fn test_parallel_execution_no_dependencies() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let start_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));
    let end_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));

    let workflow = WorkflowDefinition::new("parallel_workflow", "Parallel Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            timing_step("step_a", 100, &start_times, &end_times),
        ))
        .add_step(StepDefinition::new(
            "step_b",
            "Step B",
            timing_step("step_b", 100, &start_times, &end_times),
        ))
        .add_step(StepDefinition::new(
            "step_c",
            "Step C",
            timing_step("step_c", 100, &start_times, &end_times),
        ));

    let workflow_id = workflow.id.clone();
    engine.register_workflow(workflow).unwrap();

    let overall_start = std::time::Instant::now();
    let instance_id = engine
        .start_workflow(workflow_id, TestWorkflowData::default())
        .await
        .unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();

    let overall_duration = overall_start.elapsed();
    assert_eq!(state.status, WorkflowStatus::Completed);

    assert_eq!(end_times.read().len(), 3);

    let starts = start_times.read();
    let first_start = starts.iter().map(|(_, t)| t).min().unwrap();
    let last_start = starts.iter().map(|(_, t)| t).max().unwrap();

    let start_spread = last_start.duration_since(*first_start);
    assert!(
        start_spread < Duration::from_millis(100),
        "Steps did not start in parallel, spread: {start_spread:?}",
    );

    assert!(
        overall_duration < Duration::from_millis(500),
        "Parallel execution took too long: {overall_duration:?}",
    );
}

#[tokio::test]
async fn test_dag_with_dependencies() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let start_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));
    let end_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));

    let workflow = WorkflowDefinition::new("dag_workflow", "DAG Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            timing_step("step_a", 50, &start_times, &end_times),
        ))
        .add_step(StepDefinition::new(
            "step_b",
            "Step B",
            timing_step("step_b", 100, &start_times, &end_times),
        ))
        .add_step(
            StepDefinition::new(
                "step_c",
                "Step C",
                timing_step("step_c", 50, &start_times, &end_times),
            )
            .depends_on(&["step_a", "step_b"]),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);

    let starts = start_times.read();
    let ends = end_times.read();

    let c_start = starts.iter().find(|(n, _)| n == "step_c").unwrap().1;
    let a_end = ends.iter().find(|(n, _)| n == "step_a").unwrap().1;
    let b_end = ends.iter().find(|(n, _)| n == "step_b").unwrap().1;

    assert!(c_start >= a_end, "Step C started before Step A finished");
    assert!(c_start >= b_end, "Step C started before Step B finished");
}

#[tokio::test]
async fn test_dag_dependency_failure_blocks_dependents() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let b_executed = Arc::new(AtomicU32::new(0));

    struct FailingStep;

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for FailingStep {
        async fn execute(
            &self,
            _context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("failing"),
                message: "Intentional failure".to_string(),
            })
        }

        fn is_retryable(&self, _error: &WorkflowError) -> bool {
            false // Disable retries for this test
        }
    }

    let workflow = WorkflowDefinition::new("blocked_workflow", "Blocked Test")
        .add_step(
            StepDefinition::new("step_a", "Step A", Arc::new(FailingStep))
                .with_failure_action(FailureAction::FailWorkflow),
        )
        .add_step(
            StepDefinition::new(
                "step_b",
                "Step B",
                Arc::new(TrackingStep {
                    counter: Arc::clone(&b_executed),
                }),
            )
            .depends_on(&["step_a"]),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Failed);

    assert_eq!(b_executed.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn test_dag_failed_step_leaves_its_independent_sibling_running() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let c_executed = Arc::new(AtomicU32::new(0));

    struct FailingStep;

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for FailingStep {
        async fn execute(
            &self,
            _context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("step_b"),
                message: "Intentional failure".to_string(),
            })
        }

        fn is_retryable(&self, _error: &WorkflowError) -> bool {
            false
        }
    }

    let workflow = WorkflowDefinition::new("sibling_workflow", "Sibling Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(
            StepDefinition::new("step_b", "Step B", Arc::new(FailingStep))
                .with_failure_action(FailureAction::FailWorkflow)
                .depends_on(&["step_a"]),
        )
        .add_step(
            StepDefinition::new(
                "step_c",
                "Step C",
                Arc::new(TrackingStep {
                    counter: Arc::clone(&c_executed),
                }),
            )
            .depends_on(&["step_a"]),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Failed);
    assert_eq!(c_executed.load(Ordering::SeqCst), 1);
    assert_eq!(
        state.step_states[&StepId::new("step_c")].status,
        StepStatus::Succeeded
    );
    assert_eq!(
        state.step_states[&StepId::new("step_b")].status,
        StepStatus::Failed
    );
}

#[test]
fn test_dag_validation_cycle_detection() {
    let mut workflow = WorkflowDefinition::new("cyclic_workflow", "Cyclic Test")
        .add_step(
            StepDefinition::new("step_a", "Step A", Arc::new(AlwaysSucceedStep))
                .depends_on(&["step_c"]),
        )
        .add_step(
            StepDefinition::new("step_b", "Step B", Arc::new(AlwaysSucceedStep))
                .depends_on(&["step_a"]),
        )
        .add_step(
            StepDefinition::new("step_c", "Step C", Arc::new(AlwaysSucceedStep))
                .depends_on(&["step_b"]),
        );

    let result = workflow.validate();
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        ValidationError::CycleDetected(_)
    ));
}

#[test]
fn test_dag_validation_missing_dependency() {
    let mut workflow = WorkflowDefinition::new("missing_dep_workflow", "Missing Dep Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(
            StepDefinition::new("step_b", "Step B", Arc::new(AlwaysSucceedStep))
                .depends_on(&["nonexistent_step"]),
        );

    let result = workflow.validate();
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        ValidationError::MissingDependency { .. }
    ));
}

#[test]
fn test_dag_validation_valid_workflow() {
    let mut workflow = WorkflowDefinition::new("valid_workflow", "Valid Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(StepDefinition::new(
            "step_b",
            "Step B",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(
            StepDefinition::new("step_c", "Step C", Arc::new(AlwaysSucceedStep))
                .depends_on(&["step_a", "step_b"]),
        )
        .add_step(
            StepDefinition::new("step_d", "Step D", Arc::new(AlwaysSucceedStep))
                .depends_on(&["step_c"]),
        );

    let result = workflow.validate();
    assert!(result.is_ok());
}

/// Each test judges the delay on the step's recorded start against a clock taken before the run,
/// not on the run's length, which the completion waiter's polls (the first 100 ms in) set
/// regardless.
const STEP_DELAY: Duration = Duration::from_millis(100);

async fn completed(
    engine: &WorkflowEngine<TestWorkflowData>,
    workflow: WorkflowDefinition<TestWorkflowData>,
) -> Result<(), String> {
    let instance_id = started(engine, workflow).await?;
    engine
        .wait_for_completion(instance_id, "test", Duration::from_secs(5))
        .await?;
    Ok(())
}

#[tokio::test]
async fn test_step_delay() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let start_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));
    let end_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));

    let workflow = WorkflowDefinition::new("delay_workflow", "Delay Test").add_step(
        StepDefinition::new(
            "delayed_step",
            "Delayed Step",
            timing_step("delayed_step", 0, &start_times, &end_times),
        )
        .with_delay(STEP_DELAY),
    );

    let clock = std::time::Instant::now();
    completed(&engine, workflow).await.unwrap();

    let waited = start_times.read()[0].1.duration_since(clock);
    assert!(
        waited >= STEP_DELAY,
        "Step delay not applied, the step started after {waited:?}",
    );
}

#[tokio::test]
async fn test_step_scheduled_at() {
    use chrono::Utc;

    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let start_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));
    let end_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));

    let clock = std::time::Instant::now();
    let scheduled_time = Utc::now() + chrono::Duration::from_std(STEP_DELAY).unwrap();

    let workflow = WorkflowDefinition::new("scheduled_workflow", "Scheduled Test").add_step(
        StepDefinition::new(
            "scheduled_step",
            "Scheduled Step",
            timing_step("scheduled_step", 0, &start_times, &end_times),
        )
        .scheduled_at(scheduled_time),
    );

    completed(&engine, workflow).await.unwrap();

    let waited = start_times.read()[0].1.duration_since(clock);
    assert!(
        waited >= STEP_DELAY,
        "Scheduled time not respected, the step started after {waited:?}",
    );
}

#[tokio::test]
async fn test_run_if_true() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let executed = Arc::new(AtomicU32::new(0));
    let executed_clone = Arc::clone(&executed);

    let workflow = WorkflowDefinition::new("run_if_true_workflow", "Run If True Test").add_step(
        StepDefinition::new(
            "conditional_step",
            "Conditional Step",
            Arc::new(TrackingStep { counter: executed }),
        )
        .run_if(|_ctx| true),
    );

    let instance_id = started(&engine, workflow).await.unwrap();

    engine
        .wait_for_completion(instance_id, "test", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(executed_clone.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_run_if_false() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let executed = Arc::new(AtomicU32::new(0));
    let executed_clone = Arc::clone(&executed);

    let workflow = WorkflowDefinition::new("run_if_false_workflow", "Run If False Test").add_step(
        StepDefinition::new(
            "conditional_step",
            "Conditional Step",
            Arc::new(TrackingStep { counter: executed }),
        )
        .run_if(|_ctx| false),
    );

    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();

    assert_eq!(state.status, WorkflowStatus::Completed);

    assert_eq!(executed_clone.load(Ordering::SeqCst), 0);

    let step_state = state
        .step_states
        .get(&StepId::new("conditional_step"))
        .unwrap();
    assert_eq!(step_state.status, StepStatus::Skipped);
}

#[tokio::test]
async fn test_run_if_context_based() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    struct SetKeyStep;

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for SetKeyStep {
        async fn execute(
            &self,
            context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            context.data.test_key = Some("execute_next".to_string());
            Ok(StepResult::Success)
        }
    }

    let executed = Arc::new(AtomicU32::new(0));
    let executed_clone = Arc::clone(&executed);

    let workflow = WorkflowDefinition::new("context_run_if_workflow", "Context Run If Test")
        .add_step(StepDefinition::new(
            "set_key_step",
            "Set Key",
            Arc::new(SetKeyStep),
        ))
        .add_step(
            StepDefinition::new(
                "conditional_step",
                "Conditional Step",
                Arc::new(TrackingStep { counter: executed }),
            )
            .depends_on(&["set_key_step"])
            .run_if(|ctx| ctx.data.test_key.as_deref() == Some("execute_next")),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    engine
        .wait_for_completion(instance_id, "test", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(executed_clone.load(Ordering::SeqCst), 1);
}

/// The skip signal must be sent in the same tracker lock scope as the removal from `running`,
/// otherwise the scheduler can observe running == 0 with the completion unsent.
#[tokio::test]
async fn test_run_if_skip_chain_no_spurious_deadlock() {
    for i in 0..50 {
        let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

        let workflow = WorkflowDefinition::new(
            "run_if_skip_chain_workflow",
            "Run If Skip Chain Deadlock Regression",
        )
        .add_step(
            StepDefinition::new("root", "Root", Arc::new(AlwaysSucceedStep)).run_if(|_ctx| false),
        )
        .add_step(
            StepDefinition::new("mid", "Mid", Arc::new(AlwaysSucceedStep))
                .depends_on(&["root"])
                .run_if(|_ctx| false),
        )
        .add_step(
            StepDefinition::new("leaf", "Leaf", Arc::new(AlwaysSucceedStep)).depends_on(&["mid"]),
        );

        let instance_id = started(&engine, workflow).await.unwrap();

        let result = engine
            .wait_for_completion(instance_id, "skip-chain", Duration::from_secs(5))
            .await;
        assert!(result.is_ok(), "iteration {i} failed: {result:?}");
    }
}

#[tokio::test]
async fn test_run_if_false_mid_chain_completes() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let executed = Arc::new(AtomicU32::new(0));
    let executed_clone = Arc::clone(&executed);

    let workflow = WorkflowDefinition::new("run_if_mid_chain_workflow", "Run If Mid Chain Test")
        .add_step(StepDefinition::new("a", "A", Arc::new(AlwaysSucceedStep)))
        .add_step(
            StepDefinition::new("b", "B", Arc::new(AlwaysSucceedStep))
                .depends_on(&["a"])
                .run_if(|_ctx| false),
        )
        .add_step(
            StepDefinition::new("c", "C", Arc::new(TrackingStep { counter: executed }))
                .depends_on(&["b"]),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();

    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(
        state.step_states.get(&StepId::new("b")).unwrap().status,
        StepStatus::Skipped
    );
    assert_eq!(executed_clone.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_depends_on_any() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let start_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));
    let end_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));

    let workflow = WorkflowDefinition::new("depends_on_any_workflow", "Depends On Any Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            timing_step("step_a", 50, &start_times, &end_times),
        ))
        .add_step(StepDefinition::new(
            "step_b",
            "Step B",
            timing_step("step_b", 200, &start_times, &end_times),
        ))
        .add_step(
            StepDefinition::new(
                "step_c",
                "Step C",
                timing_step("step_c", 50, &start_times, &end_times),
            )
            .depends_on_any(&["step_a", "step_b"]),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    engine
        .wait_for_completion(instance_id, "test", Duration::from_secs(5))
        .await
        .unwrap();

    let starts = start_times.read();
    let ends = end_times.read();

    let c_start = starts.iter().find(|(n, _)| n == "step_c").unwrap().1;
    let a_end = ends.iter().find(|(n, _)| n == "step_a").unwrap().1;
    let b_end = ends.iter().find(|(n, _)| n == "step_b").unwrap().1;

    assert!(
        c_start >= a_end,
        "Step C should start after Step A finishes"
    );
    assert!(
        c_start < b_end,
        "Step C should start before Step B finishes (any_of semantics)"
    );
}

#[tokio::test]
async fn test_depends_on_any_combined_with_depends_on() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let start_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));
    let end_times: Timeline = Arc::new(parking_lot::RwLock::new(Vec::new()));

    let workflow = WorkflowDefinition::new("combined_deps_workflow", "Combined Dependencies Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            timing_step("step_a", 50, &start_times, &end_times),
        ))
        .add_step(StepDefinition::new(
            "step_b",
            "Step B",
            timing_step("step_b", 100, &start_times, &end_times),
        ))
        .add_step(StepDefinition::new(
            "step_d",
            "Step D",
            timing_step("step_d", 200, &start_times, &end_times),
        ))
        .add_step(
            StepDefinition::new(
                "step_c",
                "Step C",
                timing_step("step_c", 50, &start_times, &end_times),
            )
            .depends_on(&["step_a"]) // Must wait for A
            .depends_on_any(&["step_b", "step_d"]), // AND any of B or D
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    engine
        .wait_for_completion(instance_id, "test", Duration::from_secs(5))
        .await
        .unwrap();

    let starts = start_times.read();
    let ends = end_times.read();

    let c_start = starts.iter().find(|(n, _)| n == "step_c").unwrap().1;
    let a_end = ends.iter().find(|(n, _)| n == "step_a").unwrap().1;
    let b_end = ends.iter().find(|(n, _)| n == "step_b").unwrap().1;
    let d_end = ends.iter().find(|(n, _)| n == "step_d").unwrap().1;

    assert!(
        c_start >= a_end,
        "Step C should start after Step A (depends_on)"
    );
    assert!(
        c_start >= b_end || c_start >= d_end,
        "Step C should start after at least one of B or D (depends_on_any)"
    );
    assert!(
        c_start < d_end,
        "Step C should start before D finishes (any_of semantics)"
    );
}

#[test]
fn test_dag_validation_depends_on_any_missing() {
    let mut workflow = WorkflowDefinition::new("missing_any_dep_workflow", "Missing Any Dep Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(
            StepDefinition::new("step_b", "Step B", Arc::new(AlwaysSucceedStep))
                .depends_on_any(&["nonexistent_step"]),
        );

    let result = workflow.validate();
    assert!(result.is_err());
    assert!(matches!(
        result.unwrap_err(),
        ValidationError::MissingDependency { .. }
    ));
}

#[tokio::test]
async fn test_depends_on_any_all_fail() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let c_executed = Arc::new(AtomicU32::new(0));
    let c_executed_clone = Arc::clone(&c_executed);

    let workflow = WorkflowDefinition::new("all_any_fail_workflow", "All Any Fail Test")
        .add_step(StepDefinition::new(
            "step_a",
            "Step A (fails)",
            Arc::new(AlwaysFailStep),
        ))
        .add_step(StepDefinition::new(
            "step_b",
            "Step B (fails)",
            Arc::new(AlwaysFailStep),
        ))
        .add_step(
            StepDefinition::new(
                "step_c",
                "Step C (depends on any of A, B)",
                Arc::new(TrackingStep {
                    counter: c_executed,
                }),
            )
            .depends_on_any(&["step_a", "step_b"]),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();

    assert_eq!(state.status, WorkflowStatus::Failed);

    assert_eq!(c_executed_clone.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn test_depends_on_any_one_fails_one_succeeds() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let c_executed = Arc::new(AtomicU32::new(0));
    let c_executed_clone = Arc::clone(&c_executed);

    // Step A uses ContinueNextStep so its failure does not fail the workflow while another path
    // succeeds.
    let workflow = WorkflowDefinition::new("one_any_fail_workflow", "One Any Fail Test")
        .add_step(
            StepDefinition::new("step_a", "Step A (fails)", Arc::new(AlwaysFailStep))
                .with_failure_action(FailureAction::ContinueNextStep),
        )
        .add_step(StepDefinition::new(
            "step_b",
            "Step B (succeeds)",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(
            StepDefinition::new(
                "step_c",
                "Step C (depends on any of A, B)",
                Arc::new(TrackingStep {
                    counter: c_executed,
                }),
            )
            .depends_on_any(&["step_a", "step_b"]),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    let state = wait_until_settled(&engine, instance_id).await.unwrap();

    assert_eq!(state.status, WorkflowStatus::Completed);

    assert_eq!(c_executed_clone.load(Ordering::SeqCst), 1);
}

/// A `Skip` step must not persist its stale context copy back to shared state: the engine writes
/// the whole context back, so a skip after a sibling's commit would clobber it.
#[tokio::test]
async fn test_skip_does_not_clobber_parallel_context_mutation() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    // The delays order the writes: skip reads None (t0), writer persists Some (t40), skip persists
    // (t120).

    struct WriterStep;
    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for WriterStep {
        async fn execute(
            &self,
            context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            sleep(Duration::from_millis(40)).await;
            context.data.test_key = Some("survived".to_string());
            Ok(StepResult::Success)
        }
    }

    struct SlowSkipStep;
    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for SlowSkipStep {
        async fn execute(
            &self,
            _context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            sleep(Duration::from_millis(120)).await;
            Ok(StepResult::Skip)
        }
    }

    let workflow = WorkflowDefinition::new("skip_clobber", "Skip must not clobber")
        .add_step(StepDefinition::new(
            "writer",
            "Writer",
            Arc::new(WriterStep),
        ))
        .add_step(StepDefinition::new(
            "slow_skip",
            "Slow skip",
            Arc::new(SlowSkipStep),
        ));

    let instance_id = started(&engine, workflow).await.unwrap();

    sleep(Duration::from_millis(250)).await;

    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(
        state.context.data.test_key.as_deref(),
        Some("survived"),
        "a Skip step clobbered a parallel step's committed context mutation"
    );
}

async fn wait_until_completed(
    engine: &WorkflowEngine<TestWorkflowData>,
    instance_id: WorkflowInstanceId,
) -> bool {
    for _ in 0..50 {
        if engine
            .get_status(instance_id)
            .await
            .is_ok_and(|state| state.status == WorkflowStatus::Completed)
        {
            return true;
        }
        sleep(Duration::from_millis(20)).await;
    }
    false
}

fn single_step_workflow(id: &str) -> WorkflowDefinition<TestWorkflowData> {
    WorkflowDefinition::new(id, "Single Step").add_step(StepDefinition::new(
        "step1",
        "Step 1",
        Arc::new(AlwaysSucceedStep),
    ))
}

struct BlockUntilNotifiedStep {
    notify: Arc<Notify>,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for BlockUntilNotifiedStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        self.notify.notified().await;
        Ok(StepResult::Success)
    }
}

fn blocked_workflow(id: &str, notify: Arc<Notify>) -> WorkflowDefinition<TestWorkflowData> {
    WorkflowDefinition::new(id, "Blocked").add_step(StepDefinition::new(
        "blocked_step",
        "Blocked Step",
        Arc::new(BlockUntilNotifiedStep { notify }),
    ))
}

#[tokio::test]
async fn test_sweep_reclaims_state_after_waiter_timeout() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let notify = Arc::new(Notify::new());

    let workflow = blocked_workflow("waiter_timeout", Arc::clone(&notify));
    let instance_id = started(&engine, workflow).await.unwrap();

    let err = engine
        .wait_for_completion(instance_id, "test", Duration::from_millis(50))
        .await
        .unwrap_err();
    assert!(
        err.contains("timeout"),
        "expected timeout error, got: {err}"
    );

    assert_eq!(
        engine.get_status(instance_id).await.unwrap().status,
        WorkflowStatus::Running
    );
    assert_eq!(
        engine
            .state_store()
            .cleanup_old_workflows(Duration::ZERO)
            .await,
        0
    );

    notify.notify_one();
    assert!(
        wait_until_completed(&engine, instance_id).await,
        "workflow did not complete after notify"
    );

    assert_eq!(
        engine
            .state_store()
            .cleanup_old_workflows(Duration::ZERO)
            .await,
        1
    );
    assert!(matches!(
        engine.get_status(instance_id).await,
        Err(WorkflowError::NotFound(_))
    ));
}

#[tokio::test(start_paused = true)]
async fn test_waiter_reads_the_end_of_a_run_that_ends_in_its_last_sleep() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let notify = Arc::new(Notify::new());

    let workflow = blocked_workflow("timeout_terminal", Arc::clone(&notify));
    let instance_id = started(&engine, workflow).await.unwrap();

    // On the paused clock the order holds under any load: the waiter reads Running at t=0, sleeps
    // 100ms past its 50ms timeout, and the workflow ends mid-sleep (notify at 20ms).
    let (result, ()) = tokio::join!(
        engine.wait_for_completion(instance_id, "test", Duration::from_millis(50)),
        async {
            sleep(Duration::from_millis(20)).await;
            notify.notify_one();
        }
    );
    let message = result.expect("the run ended before the read past the timeout");
    assert!(
        message.contains("completed"),
        "expected the end of the run, got: {message}"
    );
    assert!(matches!(
        engine.get_status(instance_id).await,
        Err(WorkflowError::NotFound(_))
    ));
}

#[tokio::test]
async fn test_wait_for_completion_removes_terminal_state() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();

    let workflow = single_step_workflow("terminal_cleanup");
    let instance_id = started(&engine, workflow).await.unwrap();

    engine
        .wait_for_completion(instance_id, "test", Duration::from_secs(5))
        .await
        .unwrap();

    assert!(matches!(
        engine.get_status(instance_id).await,
        Err(WorkflowError::NotFound(_))
    ));
}

#[tokio::test]
async fn test_cleanup_task_reclaims_state_and_stops_on_shutdown() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let handle = engine.start_cleanup_task(Some(Duration::ZERO), Some(Duration::from_millis(20)));

    let workflow = single_step_workflow("cleanup_task");
    let instance_id = started(&engine, workflow).await.unwrap();

    let mut reclaimed = false;
    for _ in 0..50 {
        if matches!(
            engine.get_status(instance_id).await,
            Err(WorkflowError::NotFound(_))
        ) {
            reclaimed = true;
            break;
        }
        sleep(Duration::from_millis(20)).await;
    }
    assert!(reclaimed, "cleanup task did not reclaim terminal state");

    engine.shutdown();
    timeout(Duration::from_secs(1), handle)
        .await
        .expect("cleanup task did not stop on shutdown")
        .unwrap();
}

struct HeldFailingStep {
    attempts: Arc<AtomicU32>,
    first_attempt_running: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for HeldFailingStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        if self.attempts.fetch_add(1, Ordering::SeqCst) == 0 {
            self.first_attempt_running.notify_one();
            self.release.notified().await;
        }
        Err(WorkflowError::StepFailed {
            step_id: StepId::new("held_step"),
            message: "fails every time".to_string(),
        })
    }
}

#[tokio::test]
async fn a_cancelled_workflow_stops_before_the_next_attempt() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let attempts = Arc::new(AtomicU32::new(0));
    let first_attempt_running = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());

    let workflow = WorkflowDefinition::new("cancel_before_retry_workflow", "Cancel Before Retry")
        .add_step(
            StepDefinition::new(
                "held_step",
                "Step held in its first attempt",
                Arc::new(HeldFailingStep {
                    attempts: Arc::clone(&attempts),
                    first_attempt_running: Arc::clone(&first_attempt_running),
                    release: Arc::clone(&release),
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 10,
                backoff: BackoffStrategy::Fixed(Duration::from_millis(10)),
            })
            .with_timeout(Duration::from_secs(5)),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    timeout(Duration::from_secs(5), first_attempt_running.notified())
        .await
        .expect("the first attempt runs");
    engine.cancel_workflow(instance_id).await.unwrap();
    release.notify_one();

    for _ in 0..250 {
        if engine.active_workflow_count() == 0 {
            break;
        }
        sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        engine.active_workflow_count(),
        0,
        "the workflow's task ended"
    );
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "no attempt after the cancellation"
    );
    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Cancelled);
}

#[tokio::test]
async fn a_cancelled_workflow_ends_its_step_s_backoff_wait() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let attempts = Arc::new(AtomicU32::new(0));
    let first_attempt_running = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());

    let workflow = WorkflowDefinition::new("cancel_in_backoff_workflow", "Cancel In Backoff")
        .add_step(
            StepDefinition::new(
                "held_step",
                "Step held in its first attempt",
                Arc::new(HeldFailingStep {
                    attempts: Arc::clone(&attempts),
                    first_attempt_running: Arc::clone(&first_attempt_running),
                    release: Arc::clone(&release),
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(30)),
            })
            .with_timeout(Duration::from_secs(5)),
        );

    let instance_id = started(&engine, workflow).await.unwrap();
    timeout(Duration::from_secs(5), first_attempt_running.notified())
        .await
        .expect("the first attempt runs");
    release.notify_one();

    let mut retrying = false;
    for _ in 0..250 {
        let state = engine.get_status(instance_id).await.unwrap();
        if state.step_states[&StepId::new("held_step")].status == StepStatus::Retrying {
            retrying = true;
            break;
        }
        sleep(Duration::from_millis(20)).await;
    }
    assert!(retrying, "the step waits out its backoff");

    let cancelled_at = std::time::Instant::now();
    engine.cancel_workflow(instance_id).await.unwrap();

    for _ in 0..100 {
        if engine.active_workflow_count() == 0 {
            break;
        }
        sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        engine.active_workflow_count(),
        0,
        "the workflow's task ended {:?} after the cancellation, inside the 30 s backoff",
        cancelled_at.elapsed()
    );
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        1,
        "no attempt after the cancellation"
    );
    let state = engine.get_status(instance_id).await.unwrap();
    assert_eq!(state.status, WorkflowStatus::Cancelled);
}

#[tokio::test]
async fn a_retry_indefinitely_step_keeps_retrying_past_the_policy_s_attempts() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let counter = Arc::new(AtomicU32::new(0));

    let workflow = WorkflowDefinition::new("retry_indefinitely_workflow", "Retry Indefinitely")
        .add_step(
            StepDefinition::new(
                "stubborn_step",
                "Step that succeeds on its fifth attempt",
                Arc::new(CountingStep {
                    counter: Arc::clone(&counter),
                    should_succeed_after: 5,
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 2,
                backoff: BackoffStrategy::Fixed(Duration::from_millis(1)),
            })
            .with_failure_action(FailureAction::RetryIndefinitely)
            .with_timeout(Duration::from_secs(5)),
        );

    let instance_id = started(&engine, workflow).await.unwrap();

    let mut completed = false;
    for _ in 0..250 {
        if engine
            .get_status(instance_id)
            .await
            .is_ok_and(|state| state.status == WorkflowStatus::Completed)
        {
            completed = true;
            break;
        }
        sleep(Duration::from_millis(20)).await;
    }
    assert!(completed, "the workflow completes once the step succeeds");

    let state = engine.get_status(instance_id).await.unwrap();
    let step_state = state
        .step_states
        .get(&StepId::new("stubborn_step"))
        .unwrap();
    assert_eq!(step_state.status, StepStatus::Succeeded);
    assert_eq!(step_state.attempt, 5);
    assert_eq!(counter.load(Ordering::SeqCst), 5);
}

#[tokio::test]
async fn a_cancelled_workflow_s_terminal_state_keeps_its_completed_steps() {
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let attempts = Arc::new(AtomicU32::new(0));
    let first_attempt_running = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let workflow = WorkflowDefinition::new("cancel_after_a_step_workflow", "Cancel After A Step")
        .add_step(StepDefinition::new(
            "done_step",
            "Step that completes",
            Arc::new(AlwaysSucceedStep),
        ))
        .add_step(
            StepDefinition::new(
                "held_step",
                "Step held in its first attempt",
                Arc::new(HeldFailingStep {
                    attempts: Arc::clone(&attempts),
                    first_attempt_running: Arc::clone(&first_attempt_running),
                    release: Arc::clone(&release),
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(30)),
            })
            .with_timeout(Duration::from_secs(5))
            .depends_on(&["done_step"]),
        );
    let instance_id = started(&engine, workflow).await.unwrap();
    timeout(Duration::from_secs(5), first_attempt_running.notified())
        .await
        .expect("the held step runs after the completed one");
    engine.cancel_workflow(instance_id).await.unwrap();
    release.notify_one();
    let state = engine
        .wait_for_terminal_state(instance_id, "cancel after a step", Duration::from_secs(10))
        .await
        .unwrap();
    assert_eq!(state.status, WorkflowStatus::Cancelled);
    assert_eq!(
        state.step_states[&StepId::new("done_step")].status,
        StepStatus::Succeeded,
        "the completed step stays readable in the terminal state"
    );
    assert_eq!(
        state.step_states[&StepId::new("held_step")].status,
        StepStatus::Cancelled,
        "the step cancelled in its backoff reads so, not retrying"
    );
    assert_eq!(
        wfaas::completion_outcome(&state, "cancel after a step"),
        Err("Workflow cancelled for cancel after a step".to_string())
    );
}

struct HeldSucceedingStep {
    running: Arc<Notify>,
    release: Arc<Notify>,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for HeldSucceedingStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        self.running.notify_one();
        self.release.notified().await;
        Ok(StepResult::Success)
    }
}

#[tokio::test]
async fn a_cancelled_workflow_s_terminal_state_waits_for_a_step_past_its_cancel_read() {
    let engine = WorkflowEngine::<TestWorkflowData>::new();
    let running = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let workflow = WorkflowDefinition::new("cancel_under_a_step_workflow", "Cancel Under A Step")
        .add_step(StepDefinition::new(
            "held_ok_step",
            "Step held in its attempt, then succeeding",
            Arc::new(HeldSucceedingStep {
                running: Arc::clone(&running),
                release: Arc::clone(&release),
            }),
        ))
        .add_step(
            StepDefinition::new("next_step", "Step after it", Arc::new(AlwaysSucceedStep))
                .depends_on(&["held_ok_step"]),
        );
    let instance_id = started(&engine, workflow).await.unwrap();
    timeout(Duration::from_secs(5), running.notified())
        .await
        .expect("the held step runs");
    engine.cancel_workflow(instance_id).await.unwrap();
    let (state, ()) = tokio::join!(
        timeout(
            Duration::from_secs(5),
            engine.wait_for_terminal_state(
                instance_id,
                "cancel under a step",
                Duration::from_secs(10),
            ),
        ),
        async {
            sleep(Duration::from_millis(300)).await;
            release.notify_one();
        }
    );
    let state = state.expect("the waiter ends once the step has").unwrap();
    assert_eq!(
        state.step_states[&StepId::new("held_ok_step")].status,
        StepStatus::Succeeded,
        "the state carries the held step's own end, not the running record"
    );
    assert_ne!(
        state.step_states[&StepId::new("next_step")].status,
        StepStatus::Succeeded,
        "the step after the cancellation did not run"
    );
}

#[tokio::test]
async fn completion_after_the_deadline_read_wins_over_late_cancellation() {
    let engine = WorkflowEngine::<TestWorkflowData>::new();
    let running = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let workflow = WorkflowDefinition::new("deadline_completion_race", "Deadline Completion Race")
        .add_step(StepDefinition::new(
            "held",
            "Held",
            Arc::new(HeldSucceedingStep {
                running: Arc::clone(&running),
                release: Arc::clone(&release),
            }),
        ));
    let instance_id = started(&engine, workflow).await.unwrap();
    timeout(Duration::from_secs(5), running.notified())
        .await
        .unwrap();
    assert!(engine
        .wait_for_terminal_state(instance_id, "deadline", Duration::ZERO)
        .await
        .is_err());
    release.notify_one();
    timeout(Duration::from_secs(5), async {
        while engine.get_status(instance_id).await.unwrap().status != WorkflowStatus::Completed {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert!(!engine.cancel_workflow_if_active(instance_id).await.unwrap());
    let settled = engine
        .wait_for_terminal_state(instance_id, "deadline", Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(settled.status, WorkflowStatus::Completed);
    assert!(wfaas::completion_outcome(&settled, "deadline").is_ok());
}

struct AttemptSkipStep;

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for AttemptSkipStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        Ok(StepResult::Skip)
    }
}

#[tokio::test]
async fn a_step_that_skips_in_its_attempt_reads_skipped() {
    let engine = WorkflowEngine::<TestWorkflowData>::new();
    let workflow = WorkflowDefinition::new("attempt_skip_workflow", "Attempt Skip")
        .add_step(StepDefinition::new(
            "skipping_step",
            "Step that skips in its attempt",
            Arc::new(AttemptSkipStep),
        ))
        .add_step(
            StepDefinition::new("next_step", "Step after it", Arc::new(AlwaysSucceedStep))
                .depends_on(&["skipping_step"]),
        );
    let instance_id = started(&engine, workflow).await.unwrap();
    let state = engine
        .wait_for_terminal_state(instance_id, "attempt skip", Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(
        state.step_states[&StepId::new("skipping_step")].status,
        StepStatus::Skipped,
        "the attempt's skip is the step's record"
    );
    assert_eq!(
        state.step_states[&StepId::new("next_step")].status,
        StepStatus::Succeeded
    );
}

/// Cancels the workflow just after the engine's cancel read number `cancel_on_read`, counted from
/// 0, which still returns false. Read 0 is the scheduler's before it dispatches the step, read 1
/// the step's before its first attempt.
#[derive(Clone)]
struct CancelAfterTheStepsRead {
    inner: InMemoryStore<TestWorkflowData>,
    reads: Arc<AtomicU32>,
    cancel_on_read: u32,
}

#[async_trait::async_trait]
impl StateStore<TestWorkflowData> for CancelAfterTheStepsRead {
    async fn save(&self, state: WorkflowState<TestWorkflowData>) -> WorkflowResult<()> {
        self.inner.save(state).await
    }

    async fn load(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<WorkflowState<TestWorkflowData>> {
        self.inner.load(instance_id).await
    }

    async fn update<F>(&self, instance_id: WorkflowInstanceId, f: F) -> WorkflowResult<()>
    where
        F: FnOnce(&mut WorkflowState<TestWorkflowData>) + Send,
    {
        self.inner.update(instance_id, f).await
    }

    async fn delete(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<()> {
        self.inner.delete(instance_id).await
    }

    async fn list_active(&self) -> WorkflowResult<Vec<WorkflowState<TestWorkflowData>>> {
        self.inner.list_active().await
    }

    async fn list_all(&self) -> WorkflowResult<Vec<WorkflowState<TestWorkflowData>>> {
        self.inner.list_all().await
    }

    async fn is_cancelled(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<bool> {
        let read = self.inner.is_cancelled(instance_id).await?;
        if self.reads.fetch_add(1, Ordering::SeqCst) == self.cancel_on_read {
            self.inner
                .update(instance_id, |state| {
                    state.status = WorkflowStatus::Cancelled;
                })
                .await?;
        }
        Ok(read)
    }

    async fn cleanup_old_workflows(&self, ttl: Duration) -> usize {
        self.inner.cleanup_old_workflows(ttl).await
    }

    async fn get_context(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<WorkflowContext<TestWorkflowData>> {
        self.inner.get_context(instance_id).await
    }

    async fn cleanup_if_terminal(&self, instance_id: WorkflowInstanceId) -> bool {
        self.inner.cleanup_if_terminal(instance_id).await
    }
}

struct RanStep {
    ran: Arc<AtomicU32>,
}

#[async_trait::async_trait]
impl StepExecutor<TestWorkflowData> for RanStep {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        self.ran.fetch_add(1, Ordering::SeqCst);
        Ok(StepResult::Success)
    }
}

#[tokio::test]
async fn a_step_whose_cancel_lands_after_its_read_does_not_start() {
    let store = CancelAfterTheStepsRead {
        inner: InMemoryStore::new(),
        reads: Arc::new(AtomicU32::new(0)),
        cancel_on_read: 1,
    };
    let engine: WorkflowEngine<TestWorkflowData, CancelAfterTheStepsRead> =
        WorkflowEngine::with_store(store.clone());
    let ran = Arc::new(AtomicU32::new(0));
    let workflow = WorkflowDefinition::new("cancel_after_read_workflow", "Cancel After Read")
        .add_step(StepDefinition::new(
            "only_step",
            "Step whose cancel lands after its read",
            Arc::new(RanStep {
                ran: Arc::clone(&ran),
            }),
        ));
    let workflow_id = workflow.id.clone();
    engine
        .register_workflow(workflow)
        .map_err(|error| error.to_string())
        .unwrap();
    let instance_id = engine
        .start_workflow(workflow_id, TestWorkflowData::default())
        .await
        .unwrap();
    let state = engine
        .wait_for_terminal_state(instance_id, "cancel after read", Duration::from_secs(5))
        .await
        .unwrap();
    assert!(
        store.reads.load(Ordering::SeqCst) >= 2,
        "the step read the cancel before its attempt"
    );
    assert_eq!(state.status, WorkflowStatus::Cancelled);
    assert_eq!(
        ran.load(Ordering::SeqCst),
        0,
        "the step's executor never ran"
    );
    assert_ne!(
        state.step_states[&StepId::new("only_step")].status,
        StepStatus::Succeeded,
        "the step did not run on under the cancelled workflow"
    );
}

#[tokio::test]
async fn on_failure_runs_once_when_workflow_is_cancelled_before_retry() {
    struct CountingRetryFailStep {
        failed_once: Arc<Notify>,
        on_failure_calls: Arc<AtomicU32>,
    }

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for CountingRetryFailStep {
        async fn execute(
            &self,
            _context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            self.failed_once.notify_one();
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("retry_step"),
                message: "transient".into(),
            })
        }

        async fn on_failure(
            &self,
            _context: &WorkflowContext<TestWorkflowData>,
            _error: &WorkflowError,
        ) -> WorkflowResult<()> {
            self.on_failure_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    let engine = WorkflowEngine::<TestWorkflowData>::new();
    let failed_once = Arc::new(Notify::new());
    let on_failure_calls = Arc::new(AtomicU32::new(0));
    let workflow = WorkflowDefinition::new("cancel_before_retry", "Cancel Before Retry").add_step(
        StepDefinition::new(
            "retry_step",
            "Step cancelled during backoff",
            Arc::new(CountingRetryFailStep {
                failed_once: Arc::clone(&failed_once),
                on_failure_calls: Arc::clone(&on_failure_calls),
            }),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::from_secs(5)),
        }),
    );
    let instance_id = started(&engine, workflow).await.unwrap();
    timeout(Duration::from_secs(5), failed_once.notified())
        .await
        .expect("attempt 1 ran");
    engine.cancel_workflow(instance_id).await.unwrap();
    let state = engine
        .wait_for_terminal_state(instance_id, "cancel before retry", Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(state.status, WorkflowStatus::Cancelled);
    assert_eq!(
        state.step_states[&StepId::new("retry_step")].status,
        StepStatus::Cancelled
    );
    assert_eq!(
        on_failure_calls.load(Ordering::SeqCst),
        1,
        "on_failure must run once when a failed attempt will not be retried due to cancellation"
    );
}

#[tokio::test(start_paused = true)]
async fn short_waiter_timeout_on_cancelled_retrying_workflow_retains_state_and_runs_on_failure() {
    struct OnRetrying(Arc<Notify>);
    #[async_trait::async_trait]
    impl EventSubscriber for OnRetrying {
        async fn on_event(&self, event: &WorkflowEvent) {
            if matches!(event, WorkflowEvent::StepRetrying { .. }) {
                self.0.notify_one();
            }
        }
    }

    struct RetryFailHookStep {
        on_failure_calls: Arc<AtomicU32>,
        on_failure_done: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for RetryFailHookStep {
        async fn execute(
            &self,
            _context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("retry_step"),
                message: "transient".into(),
            })
        }

        async fn on_failure(
            &self,
            _context: &WorkflowContext<TestWorkflowData>,
            _error: &WorkflowError,
        ) -> WorkflowResult<()> {
            self.on_failure_calls.fetch_add(1, Ordering::SeqCst);
            self.on_failure_done.notify_one();
            Ok(())
        }
    }

    let engine = WorkflowEngine::<TestWorkflowData>::new();
    let retrying = Arc::new(Notify::new());
    engine
        .event_bus()
        .subscribe(Arc::new(OnRetrying(Arc::clone(&retrying))))
        .await;
    let on_failure_calls = Arc::new(AtomicU32::new(0));
    let on_failure_done = Arc::new(Notify::new());
    let workflow = WorkflowDefinition::new("short_wait_cancel_retry", "Short Wait Cancel Retry")
        .add_step(
            StepDefinition::new(
                "retry_step",
                "Step cancelled with short waiter timeout during backoff",
                Arc::new(RetryFailHookStep {
                    on_failure_calls: Arc::clone(&on_failure_calls),
                    on_failure_done: Arc::clone(&on_failure_done),
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(30)),
            }),
        );
    let instance_id = started(&engine, workflow).await.unwrap();
    timeout(Duration::from_secs(5), retrying.notified())
        .await
        .expect("step entered retry backoff");
    engine.cancel_workflow(instance_id).await.unwrap();

    let err = engine
        .wait_for_terminal_state(instance_id, "short cancel wait", Duration::from_millis(50))
        .await
        .unwrap_err();
    assert!(err.contains("timeout"), "expected short timeout, got {err}");
    assert!(
        !engine.state_store().cleanup_if_terminal(instance_id).await,
        "cleanup_if_terminal must retain cancelled state while a step is Retrying"
    );
    assert_eq!(
        engine
            .state_store()
            .cleanup_old_workflows(Duration::ZERO)
            .await,
        0,
        "cleanup sweep must retain cancelled state while a step is Retrying"
    );
    let pending = engine
        .get_status(instance_id)
        .await
        .expect("cancelled state must remain while retry step settles");
    assert_eq!(pending.status, WorkflowStatus::Cancelled);
    assert_eq!(
        pending.step_states[&StepId::new("retry_step")].status,
        StepStatus::Retrying
    );

    let state = engine
        .wait_for_terminal_state(instance_id, "settle cancel", Duration::from_secs(5))
        .await
        .unwrap();
    assert_eq!(state.status, WorkflowStatus::Cancelled);
    assert_eq!(
        state.step_states[&StepId::new("retry_step")].status,
        StepStatus::Cancelled
    );
    assert_eq!(
        on_failure_calls.load(Ordering::SeqCst),
        1,
        "on_failure must run once after a short waiter timeout on a cancelled retrying workflow"
    );
    assert!(matches!(
        engine.get_status(instance_id).await,
        Err(WorkflowError::NotFound(_))
    ));

    let running = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let running_wf = WorkflowDefinition::new("short_wait_cancel_running", "Short Wait Running")
        .add_step(StepDefinition::new(
            "held_step",
            "Step held while cancelled",
            Arc::new(HeldSucceedingStep {
                running: Arc::clone(&running),
                release: Arc::clone(&release),
            }),
        ));
    let running_id = started(&engine, running_wf).await.unwrap();
    timeout(Duration::from_secs(5), running.notified())
        .await
        .expect("held step running");
    engine.cancel_workflow(running_id).await.unwrap();
    let err = engine
        .wait_for_terminal_state(running_id, "short running wait", Duration::from_millis(50))
        .await
        .unwrap_err();
    assert!(err.contains("timeout"), "expected short timeout, got {err}");
    assert!(
        !engine.state_store().cleanup_if_terminal(running_id).await,
        "cleanup_if_terminal must retain cancelled state while a step is Running"
    );
    assert_eq!(
        engine
            .state_store()
            .cleanup_old_workflows(Duration::ZERO)
            .await,
        0,
        "cleanup sweep must retain cancelled state while a step is Running"
    );
    assert_eq!(
        engine.get_status(running_id).await.unwrap().status,
        WorkflowStatus::Cancelled
    );
    release.notify_one();
    for _ in 0..50 {
        if engine.get_status(running_id).await.unwrap().step_states[&StepId::new("held_step")]
            .status
            == StepStatus::Succeeded
        {
            break;
        }
        sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        engine
            .state_store()
            .cleanup_old_workflows(Duration::ZERO)
            .await,
        1,
        "settled cancelled workflow is reclaimed by cleanup sweep"
    );

    let deleted_calls = Arc::new(AtomicU32::new(0));
    let deleted_done = Arc::new(Notify::new());
    let deleted_wf = WorkflowDefinition::new("deleted_during_backoff", "Deleted During Backoff")
        .add_step(
            StepDefinition::new(
                "retry_step",
                "Step whose state is removed during backoff",
                Arc::new(RetryFailHookStep {
                    on_failure_calls: Arc::clone(&deleted_calls),
                    on_failure_done: Arc::clone(&deleted_done),
                }),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::from_secs(30)),
            }),
        );
    let deleted_id = started(&engine, deleted_wf).await.unwrap();
    timeout(Duration::from_secs(5), retrying.notified())
        .await
        .expect("step entered backoff before delete");
    engine.state_store().delete(deleted_id).await.unwrap();
    timeout(Duration::from_secs(5), deleted_done.notified())
        .await
        .expect("on_failure still runs if state disappears during retry backoff");
    assert_eq!(deleted_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn on_failure_runs_when_cancel_lands_before_retry_begin_attempt() {
    struct CountingRetryFailStep {
        attempts: Arc<AtomicU32>,
        on_failure_calls: Arc<AtomicU32>,
    }

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for CountingRetryFailStep {
        async fn execute(
            &self,
            _context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("retry_step"),
                message: "transient".into(),
            })
        }

        async fn on_failure(
            &self,
            _context: &WorkflowContext<TestWorkflowData>,
            _error: &WorkflowError,
        ) -> WorkflowResult<()> {
            self.on_failure_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    let store = CancelAfterTheStepsRead {
        inner: InMemoryStore::new(),
        reads: Arc::new(AtomicU32::new(0)),
        cancel_on_read: 2,
    };
    let engine: WorkflowEngine<TestWorkflowData, CancelAfterTheStepsRead> =
        WorkflowEngine::with_store(store.clone());
    let attempts = Arc::new(AtomicU32::new(0));
    let on_failure_calls = Arc::new(AtomicU32::new(0));
    let workflow = WorkflowDefinition::new(
        "cancel_before_retry_begin_attempt",
        "Cancel Before Retry Begin Attempt",
    )
    .add_step(
        StepDefinition::new(
            "retry_step",
            "Step cancelled between attempt 2 is_cancelled read and begin_attempt",
            Arc::new(CountingRetryFailStep {
                attempts: Arc::clone(&attempts),
                on_failure_calls: Arc::clone(&on_failure_calls),
            }),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            // Zero, so the backoff makes no cancel read and read 2 is the second attempt's check.
            backoff: BackoffStrategy::Fixed(Duration::ZERO),
        }),
    );
    let workflow_id = workflow.id.clone();
    engine.register_workflow(workflow).unwrap();
    let instance_id = engine
        .start_workflow(workflow_id, TestWorkflowData::default())
        .await
        .unwrap();
    let state = engine
        .wait_for_terminal_state(
            instance_id,
            "cancel before retry begin_attempt",
            Duration::from_secs(5),
        )
        .await
        .unwrap();
    assert!(
        store.reads.load(Ordering::SeqCst) >= 3,
        "retry attempt read cancellation before begin_attempt rejected it"
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 1);
    assert_eq!(state.status, WorkflowStatus::Cancelled);
    assert_eq!(
        state.step_states[&StepId::new("retry_step")].status,
        StepStatus::Cancelled
    );
    assert_eq!(
        on_failure_calls.load(Ordering::SeqCst),
        1,
        "on_failure must run when begin_attempt stops a retry after a failed attempt"
    );
}

#[test]
fn workflow_context_attempt_defaults_to_zero_outside_engine_and_preserves_struct_layout() {
    let instance_id = WorkflowInstanceId::new();
    let ctx = WorkflowContext::new(instance_id, TestWorkflowData::default());
    assert_eq!(ctx.attempt(), 0);

    let literal = WorkflowContext {
        instance_id,
        data: TestWorkflowData::default(),
    };
    assert_eq!(literal.attempt(), 0);
    let WorkflowContext {
        instance_id: unpacked_id,
        data: _,
    } = literal;
    assert_eq!(unpacked_id, instance_id);
}

#[tokio::test]
async fn workflow_context_attempt_advances_across_retries_and_matches_hooks() {
    struct RecordingStep {
        seen_execute: Arc<std::sync::Mutex<Vec<u32>>>,
        seen_other_instance: Arc<std::sync::Mutex<Vec<u32>>>,
        seen_success: Arc<AtomicU32>,
        succeed_on: u32,
    }

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for RecordingStep {
        async fn execute(
            &self,
            context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            let attempt = context.attempt();
            self.seen_execute.lock().unwrap().push(attempt);
            let other =
                WorkflowContext::new(WorkflowInstanceId::new(), TestWorkflowData::default());
            self.seen_other_instance
                .lock()
                .unwrap()
                .push(other.attempt());
            if attempt >= self.succeed_on {
                Ok(StepResult::Success)
            } else {
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("record"),
                    message: format!("retry after attempt {attempt}"),
                })
            }
        }

        async fn on_success(
            &self,
            context: &WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<()> {
            self.seen_success.store(context.attempt(), Ordering::SeqCst);
            Ok(())
        }
    }

    let seen_execute = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_other_instance = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_success = Arc::new(AtomicU32::new(0));
    let seen_run_if = Arc::new(AtomicU32::new(99));
    let run_if_probe = Arc::clone(&seen_run_if);

    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let workflow = WorkflowDefinition::new("attempt_progress", "Attempt Progress").add_step(
        StepDefinition::new(
            "record",
            "Record Attempt",
            Arc::new(RecordingStep {
                seen_execute: Arc::clone(&seen_execute),
                seen_other_instance: Arc::clone(&seen_other_instance),
                seen_success: Arc::clone(&seen_success),
                succeed_on: 3,
            }),
        )
        .run_if(move |ctx| {
            run_if_probe.store(ctx.attempt(), Ordering::SeqCst);
            true
        })
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::ZERO),
        }),
    );

    let instance_id = started(&engine, workflow).await.unwrap();
    let state = engine
        .wait_for_terminal_state(instance_id, "attempt_progress", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(seen_run_if.load(Ordering::SeqCst), 0);
    assert_eq!(*seen_execute.lock().unwrap(), vec![1, 2, 3]);
    assert_eq!(*seen_other_instance.lock().unwrap(), vec![0, 0, 0]);
    assert_eq!(seen_success.load(Ordering::SeqCst), 3);
    assert_eq!(state.step_states[&StepId::new("record")].attempt, 3);
    assert_eq!(state.context.attempt(), 0);
}

#[tokio::test]
async fn workflow_context_attempt_in_on_failure_reports_last_failed_attempt() {
    struct AlwaysFailRecordingStep {
        seen_execute: Arc<std::sync::Mutex<Vec<u32>>>,
        seen_failure: Arc<AtomicU32>,
    }

    #[async_trait::async_trait]
    impl StepExecutor<TestWorkflowData> for AlwaysFailRecordingStep {
        async fn execute(
            &self,
            context: &mut WorkflowContext<TestWorkflowData>,
        ) -> WorkflowResult<StepResult> {
            self.seen_execute.lock().unwrap().push(context.attempt());
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("fail_step"),
                message: "transient".into(),
            })
        }

        async fn on_failure(
            &self,
            context: &WorkflowContext<TestWorkflowData>,
            _error: &WorkflowError,
        ) -> WorkflowResult<()> {
            self.seen_failure.store(context.attempt(), Ordering::SeqCst);
            Ok(())
        }
    }

    let seen_execute = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_failure = Arc::new(AtomicU32::new(0));
    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let workflow = WorkflowDefinition::new("fail_attempt", "Fail Attempt").add_step(
        StepDefinition::new(
            "fail_step",
            "Always Fail",
            Arc::new(AlwaysFailRecordingStep {
                seen_execute: Arc::clone(&seen_execute),
                seen_failure: Arc::clone(&seen_failure),
            }),
        )
        .with_retry(RetryPolicy {
            max_attempts: 2,
            backoff: BackoffStrategy::Fixed(Duration::ZERO),
        }),
    );

    let instance_id = started(&engine, workflow).await.unwrap();
    let state = engine
        .wait_for_terminal_state(instance_id, "fail_attempt", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(state.status, WorkflowStatus::Failed);
    assert_eq!(*seen_execute.lock().unwrap(), vec![1, 2]);
    assert_eq!(seen_failure.load(Ordering::SeqCst), 2);

    let cancelled_execute = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cancelled_failure = Arc::new(AtomicU32::new(0));
    let store = CancelAfterTheStepsRead {
        inner: InMemoryStore::new(),
        reads: Arc::new(AtomicU32::new(0)),
        cancel_on_read: 2,
    };
    let cancel_engine: WorkflowEngine<TestWorkflowData, CancelAfterTheStepsRead> =
        WorkflowEngine::with_store(store);
    let cancel_workflow = WorkflowDefinition::new("cancel_attempt", "Cancel Attempt").add_step(
        StepDefinition::new(
            "fail_step",
            "Cancelled Before Retry",
            Arc::new(AlwaysFailRecordingStep {
                seen_execute: Arc::clone(&cancelled_execute),
                seen_failure: Arc::clone(&cancelled_failure),
            }),
        )
        .with_retry(RetryPolicy {
            max_attempts: 3,
            backoff: BackoffStrategy::Fixed(Duration::ZERO),
        }),
    );
    let cancel_wf_id = cancel_workflow.id.clone();
    cancel_engine.register_workflow(cancel_workflow).unwrap();
    let cancel_id = cancel_engine
        .start_workflow(cancel_wf_id, TestWorkflowData::default())
        .await
        .unwrap();
    let cancel_state = cancel_engine
        .wait_for_terminal_state(cancel_id, "cancel_attempt", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(cancel_state.status, WorkflowStatus::Cancelled);
    assert_eq!(*cancelled_execute.lock().unwrap(), vec![1]);
    assert_eq!(cancelled_failure.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn workflow_context_attempt_stays_isolated_across_parallel_steps() {
    let seen_fast = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_slow = Arc::new(std::sync::Mutex::new(Vec::new()));
    let slow_on_attempt_2 = Arc::new(Notify::new());
    let fast_reread = Arc::new(Notify::new());

    let fast_log = Arc::clone(&seen_fast);
    let fast_wait = Arc::clone(&slow_on_attempt_2);
    let fast_done = Arc::clone(&fast_reread);
    let fast_step = wfaas::FunctionStep::new(move |ctx: &mut WorkflowContext<TestWorkflowData>| {
        let log = Arc::clone(&fast_log);
        let wait = Arc::clone(&fast_wait);
        let done = Arc::clone(&fast_done);
        Box::pin(async move {
            let before = ctx.attempt();
            wait.notified().await;
            tokio::task::yield_now().await;
            let after = ctx.attempt();
            log.lock().unwrap().extend([before, after]);
            done.notify_one();
            Ok(StepResult::Success)
        })
    });

    let slow_log = Arc::clone(&seen_slow);
    let slow_ready = Arc::clone(&slow_on_attempt_2);
    let slow_release = Arc::clone(&fast_reread);
    let slow_step = wfaas::FunctionStep::new(move |ctx: &mut WorkflowContext<TestWorkflowData>| {
        let log = Arc::clone(&slow_log);
        let ready = Arc::clone(&slow_ready);
        let release = Arc::clone(&slow_release);
        Box::pin(async move {
            let attempt = ctx.attempt();
            log.lock().unwrap().push(attempt);
            if attempt == 2 {
                ready.notify_one();
                release.notified().await;
                log.lock().unwrap().push(ctx.attempt());
            }
            if attempt < 3 {
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("slow"),
                    message: format!("attempt {attempt}"),
                })
            } else {
                Ok(StepResult::Success)
            }
        })
    });

    let engine: WorkflowEngine<TestWorkflowData> = WorkflowEngine::new();
    let workflow = WorkflowDefinition::new("parallel_attempts", "Parallel Attempts")
        .add_step(StepDefinition::new("fast", "Fast", Arc::new(fast_step)))
        .add_step(
            StepDefinition::new("slow", "Slow", Arc::new(slow_step)).with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(Duration::ZERO),
            }),
        );

    let instance_id = started(&engine, workflow).await.unwrap();
    let state = engine
        .wait_for_terminal_state(instance_id, "parallel_attempts", Duration::from_secs(5))
        .await
        .unwrap();

    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(*seen_fast.lock().unwrap(), vec![1, 1]);
    assert_eq!(*seen_slow.lock().unwrap(), vec![1, 2, 2, 3]);
}

/// Its armed `load` releases the held step, then sleeps before it returns the state it read. A
/// paused clock moves only once every task waits, so the caller gets a `Running` read of a run
/// that has completed, with the clock past the sleep.
#[derive(Clone)]
struct CompletesAfterTheRead {
    inner: InMemoryStore<TestWorkflowData>,
    armed: Arc<AtomicBool>,
    release: Arc<Notify>,
}

#[async_trait::async_trait]
impl StateStore<TestWorkflowData> for CompletesAfterTheRead {
    async fn save(&self, state: WorkflowState<TestWorkflowData>) -> WorkflowResult<()> {
        self.inner.save(state).await
    }

    async fn load(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<WorkflowState<TestWorkflowData>> {
        let read = self.inner.load(instance_id).await;
        if self.armed.swap(false, Ordering::SeqCst) {
            self.release.notify_one();
            sleep(Duration::from_millis(100)).await;
        }
        read
    }

    async fn update<F>(&self, instance_id: WorkflowInstanceId, f: F) -> WorkflowResult<()>
    where
        F: FnOnce(&mut WorkflowState<TestWorkflowData>) + Send,
    {
        self.inner.update(instance_id, f).await
    }

    async fn delete(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<()> {
        self.inner.delete(instance_id).await
    }

    async fn list_active(&self) -> WorkflowResult<Vec<WorkflowState<TestWorkflowData>>> {
        self.inner.list_active().await
    }

    async fn list_all(&self) -> WorkflowResult<Vec<WorkflowState<TestWorkflowData>>> {
        self.inner.list_all().await
    }

    async fn is_cancelled(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<bool> {
        self.inner.is_cancelled(instance_id).await
    }

    async fn cleanup_old_workflows(&self, ttl: Duration) -> usize {
        self.inner.cleanup_old_workflows(ttl).await
    }

    async fn get_context(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<WorkflowContext<TestWorkflowData>> {
        self.inner.get_context(instance_id).await
    }

    async fn cleanup_if_terminal(&self, instance_id: WorkflowInstanceId) -> bool {
        self.inner.cleanup_if_terminal(instance_id).await
    }
}

#[tokio::test(start_paused = true)]
async fn a_hooked_wait_that_times_out_leaves_a_completion_it_did_not_read() {
    let running = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let armed = Arc::new(AtomicBool::new(false));
    let engine: WorkflowEngine<TestWorkflowData, CompletesAfterTheRead> =
        WorkflowEngine::with_store(CompletesAfterTheRead {
            inner: InMemoryStore::new(),
            armed: Arc::clone(&armed),
            release: Arc::clone(&release),
        });
    let workflow = WorkflowDefinition::new("completes_after_the_read", "Completes After The Read")
        .add_step(StepDefinition::new(
            "held",
            "Held",
            Arc::new(HeldSucceedingStep {
                running: Arc::clone(&running),
                release,
            }),
        ));
    let workflow_id = workflow.id.clone();
    engine.register_workflow(workflow).unwrap();
    let instance_id = engine
        .start_workflow(workflow_id, TestWorkflowData::default())
        .await
        .unwrap();
    timeout(Duration::from_secs(5), running.notified())
        .await
        .expect("the held step runs");

    armed.store(true, Ordering::SeqCst);
    let hook_calls = AtomicU32::new(0);
    let timed_out = engine
        .wait_for_terminal_state_with(instance_id, "short", Duration::from_millis(50), |_| {
            hook_calls.fetch_add(1, Ordering::SeqCst);
        })
        .await
        .unwrap_err();
    assert!(
        timed_out.contains("timeout"),
        "expected a timeout, got {timed_out}"
    );
    assert_eq!(
        hook_calls.load(Ordering::SeqCst),
        0,
        "the timed-out wait read no completion to hand to on_completed"
    );
    let left = engine
        .get_status(instance_id)
        .await
        .expect("a timed-out wait must leave the state of a run that completed after its read");
    assert_eq!(left.status, WorkflowStatus::Completed);

    let state = engine
        .wait_for_terminal_state_with(instance_id, "next", Duration::from_secs(5), |read| {
            assert_eq!(read.status, WorkflowStatus::Completed);
            hook_calls.fetch_add(1, Ordering::SeqCst);
        })
        .await
        .expect("the next waiter reads the completion");
    assert_eq!(state.status, WorkflowStatus::Completed);
    assert_eq!(
        hook_calls.load(Ordering::SeqCst),
        1,
        "the next waiter runs on_completed once before it removes the state"
    );
    assert!(matches!(
        engine.get_status(instance_id).await,
        Err(WorkflowError::NotFound(_))
    ));
}

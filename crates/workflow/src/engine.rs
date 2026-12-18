//! Runs ready DAG steps in parallel under the dependency rules in [`StepDefinition`].

use std::{
    any::Any,
    collections::{HashMap, HashSet, VecDeque},
    future::Future,
    panic::{catch_unwind, AssertUnwindSafe},
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    task::{self, Poll},
    time::Duration,
};

use chrono::Utc;
use parking_lot::RwLock;
use tokio::{
    sync::{mpsc, watch},
    time::timeout,
};

use crate::{
    definition::{StepDefinition, WorkflowDefinition},
    event::{EventBus, WorkflowEvent},
    state::{InMemoryStore, StateStore},
    types::*,
};

/// How often a step waiting out its backoff reads its workflow's cancellation.
const CANCELLATION_READ_INTERVAL: Duration = Duration::from_millis(250);
/// The error text of a step that failed without an error of its own: a plain
/// `Failure` result, or a panic whose message goes to the log only.
const PLAIN_FAILURE: &str = "Step failed";

#[derive(Default)]
struct StepTracker {
    completed: HashSet<StepId>,
    failed: HashSet<StepId>,
    /// The first step to fail: the step a failed run is named by.
    first_failed: Option<StepId>,
    skipped: HashSet<StepId>,
    running: HashSet<StepId>,
    /// Step indices let the scheduler scan just the waiting map for expired waits.
    waiting_until: HashMap<usize, std::time::Instant>,
}

/// One tracker read covers both readiness and the counts used to detect a blocked run.
struct ReadyScan {
    wait_ready: Vec<usize>,
    deps_ready: Vec<usize>,
    total_processed: usize,
    running: usize,
    waiting: usize,
}

fn scan_ready<D: WorkflowData>(
    t: &StepTracker,
    definition: &WorkflowDefinition<D>,
    pending_check: &mut VecDeque<usize>,
) -> ReadyScan {
    let wait_ready: Vec<usize> = t.get_ready_waiting_indices();

    let deps_ready: Vec<usize> = pending_check
        .drain(..)
        .filter(|&idx| {
            let step = &definition.steps[idx];
            t.is_step_processable(&step.id, idx)
                && t.are_dependencies_satisfied(&step.depends_on)
                && t.is_any_dependency_satisfied(&step.depends_on_any)
                && !t.has_failed_dependency(&step.depends_on)
                && !t.have_all_any_deps_failed(&step.depends_on_any)
        })
        .collect();

    ReadyScan {
        wait_ready,
        deps_ready,
        total_processed: t.total_processed(),
        running: t.running.len(),
        waiting: t.waiting_until.len(),
    }
}

/// Returns true if any completion arrived, even if it queued no dependents.
fn drain_completions<D: WorkflowData>(
    rx: &mut mpsc::Receiver<(StepId, StepResult)>,
    definition: &WorkflowDefinition<D>,
    pending_check: &mut VecDeque<usize>,
    when: &'static str,
) -> bool {
    let mut drained = false;
    while let Ok((step_id, result)) = rx.try_recv() {
        drained = true;
        tracing::debug!(
            step_id = %step_id,
            result = ?result,
            when,
            "Step completed"
        );
        enqueue_dependents(definition, &step_id, result, pending_check);
    }
    drained
}

fn enqueue_dependents<D: WorkflowData>(
    definition: &WorkflowDefinition<D>,
    step_id: &StepId,
    result: StepResult,
    pending_check: &mut VecDeque<usize>,
) {
    if matches!(result, StepResult::Success | StepResult::Skip) {
        for &dep_idx in definition.get_dependent_indices(step_id) {
            pending_check.push_back(dep_idx);
        }
    }
}

/// Use a short tick if no wait has a future deadline.
fn time_to_next_wait(t: &StepTracker) -> Duration {
    let now = std::time::Instant::now();
    t.waiting_until
        .values()
        .filter_map(|&ready_at| {
            if ready_at > now {
                Some(ready_at - now)
            } else {
                None
            }
        })
        .min()
        .unwrap_or(Duration::from_millis(10))
}

impl StepTracker {
    fn total_processed(&self) -> usize {
        self.completed.len() + self.failed.len() + self.skipped.len()
    }

    fn is_step_processable(&self, step_id: &StepId, step_idx: usize) -> bool {
        !self.completed.contains(step_id)
            && !self.failed.contains(step_id)
            && !self.skipped.contains(step_id)
            && !self.running.contains(step_id)
            && !self.waiting_until.contains_key(&step_idx)
    }

    fn get_ready_waiting_indices(&self) -> Vec<usize> {
        let now = std::time::Instant::now();
        self.waiting_until
            .iter()
            .filter(|(_, &ready_at)| now >= ready_at)
            .map(|(&idx, _)| idx)
            .collect()
    }

    fn set_waiting(&mut self, step_idx: usize, ready_at: std::time::Instant) {
        self.waiting_until.insert(step_idx, ready_at);
    }

    fn clear_waiting(&mut self, step_idx: usize) {
        self.waiting_until.remove(&step_idx);
    }

    fn are_dependencies_satisfied(&self, depends_on: &[StepId]) -> bool {
        depends_on
            .iter()
            .all(|dep| self.completed.contains(dep) || self.skipped.contains(dep))
    }

    fn is_any_dependency_satisfied(&self, depends_on_any: &[StepId]) -> bool {
        depends_on_any.is_empty()
            || depends_on_any
                .iter()
                .any(|dep| self.completed.contains(dep) || self.skipped.contains(dep))
    }

    fn has_failed_dependency(&self, depends_on: &[StepId]) -> bool {
        depends_on.iter().any(|dep| self.failed.contains(dep))
    }

    fn have_all_any_deps_failed(&self, depends_on_any: &[StepId]) -> bool {
        !depends_on_any.is_empty() && depends_on_any.iter().all(|dep| self.failed.contains(dep))
    }
}

/// A context read error bypasses the failure action. A `run_if` panic follows it
/// and uses the same fixed error as a panic in `execute`.
enum Gate {
    Run,
    Skip,
    Fail(String),
    Panic(String),
}

/// The signal selects the tracker set. Record any outstanding state before
/// signalling so readers of a finished workflow can see the step's status and error.
struct Completion {
    signal: StepResult,
    state: Option<(StepStatus, Option<String>)>,
}

impl Completion {
    /// `ContinueNextStep` replaces a failed attempt's `Failed` status with `Skipped`
    /// and signals a skip to dependents. Cancellation bypasses the failure action.
    fn of(result: WorkflowResult<StepResult>, on_failure: FailureAction) -> Self {
        match result {
            Ok(StepResult::Success) => Self {
                signal: StepResult::Success,
                state: None,
            },
            // An attempt that skips would otherwise still appear to be running.
            Ok(StepResult::Skip) => Self {
                signal: StepResult::Skip,
                state: Some((StepStatus::Skipped, None)),
            },
            // Clear Running or Retrying between attempts so cancellation waiters
            // can see that the step has stopped.
            Err(WorkflowError::Cancelled(_)) => Self {
                signal: StepResult::Failure,
                state: Some((StepStatus::Cancelled, None)),
            },
            Ok(StepResult::Failure) | Err(_) => match on_failure {
                FailureAction::FailWorkflow | FailureAction::RetryIndefinitely => Self {
                    signal: StepResult::Failure,
                    state: None,
                },
                FailureAction::ContinueNextStep => Self {
                    signal: StepResult::Skip,
                    state: Some((StepStatus::Skipped, None)),
                },
            },
        }
    }

    fn skipped() -> Self {
        Self {
            signal: StepResult::Skip,
            state: Some((StepStatus::Skipped, None)),
        }
    }

    fn failed(error: String) -> Self {
        Self {
            signal: StepResult::Failure,
            state: Some((StepStatus::Failed, Some(error))),
        }
    }

    /// A condition panic keeps its error even when `ContinueNextStep` turns it into a skip.
    fn panicked(error: String, on_failure: FailureAction) -> Self {
        match on_failure {
            FailureAction::FailWorkflow | FailureAction::RetryIndefinitely => Self::failed(error),
            FailureAction::ContinueNextStep => Self {
                signal: StepResult::Skip,
                state: Some((StepStatus::Skipped, Some(error))),
            },
        }
    }
}

/// The end hooks read the context from this attempt.
struct Attempt<D: WorkflowData> {
    outcome: Outcome,
    context: WorkflowContext<D>,
    duration: Duration,
}

enum Outcome {
    Success,
    Skip,
    /// Timeouts are retryable. The executor decides for its own errors.
    /// A plain `Failure` or a panic in `execute` or `is_retryable` rules out retries.
    Failed {
        error: String,
        retryable: bool,
    },
}

/// An uncaught panic can leave a step marked running and waiters stuck until timeout.
/// Call the step method inside the guarded future to catch panics even before
/// the method returns its future.
struct CatchPanic<F>(F);

impl<F: Future + Unpin> Future for CatchPanic<F> {
    type Output = Result<F::Output, Box<dyn Any + Send>>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut task::Context<'_>) -> Poll<Self::Output> {
        let inner = Pin::new(&mut self.0);
        match catch_unwind(AssertUnwindSafe(|| inner.poll(cx))) {
            Ok(Poll::Ready(output)) => Poll::Ready(Ok(output)),
            Ok(Poll::Pending) => Poll::Pending,
            Err(panic) => Poll::Ready(Err(panic)),
        }
    }
}

fn panic_words(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message")
}

/// Hook errors and panics are logged without changing the step outcome.
fn log_hook_end<E: std::fmt::Debug>(
    step_id: &StepId,
    hook: &'static str,
    end: Result<Result<(), E>, Box<dyn Any + Send>>,
) {
    match end {
        Ok(Ok(())) => {}
        Ok(Err(error)) => tracing::warn!(step_id = %step_id, error = ?error, "{hook} hook failed"),
        Err(panic) => tracing::warn!(
            step_id = %step_id,
            panic = panic_words(panic.as_ref()),
            "{hook} hook panicked"
        ),
    }
}

struct FixedBackoff(Duration);

impl FixedBackoff {
    fn next_backoff(&mut self) -> Duration {
        self.0
    }
}

struct LinearBackoff {
    current: Duration,
    increment: Duration,
    max: Duration,
}

impl LinearBackoff {
    fn new(increment: Duration, max: Duration) -> Self {
        Self {
            current: increment,
            increment,
            max,
        }
    }

    fn next_backoff(&mut self) -> Duration {
        let next = self.current;
        self.current = (self.current + self.increment).min(self.max);
        next
    }
}

/// Each delay varies by ±50% of the current interval. After each draw the interval
/// grows by half up to `max`. There is no elapsed time limit.
struct ExponentialBackoff {
    current: Duration,
    max: Duration,
}

impl ExponentialBackoff {
    const MULTIPLIER: f64 = 1.5;
    const RANDOMIZATION_FACTOR: f64 = 0.5;

    fn new(initial: Duration, max: Duration) -> Self {
        Self {
            current: initial,
            max,
        }
    }

    fn next_backoff(&mut self) -> Duration {
        self.next_delay(rand::random::<f64>())
    }

    /// For `random` in `[0, 1)`, adding one nanosecond to the range lets the
    /// draw reach the upper whole nanosecond after truncation.
    fn next_delay(&mut self, random: f64) -> Duration {
        let current = duration_to_nanos(self.current);
        let delta = Self::RANDOMIZATION_FACTOR * current;
        let delay = nanos_to_duration(current - delta + random * (2.0 * delta + 1.0));
        self.current = if current >= duration_to_nanos(self.max) / Self::MULTIPLIER {
            self.max
        } else {
            nanos_to_duration(current * Self::MULTIPLIER)
        };
        delay
    }
}

fn duration_to_nanos(duration: Duration) -> f64 {
    duration.as_secs() as f64 * 1_000_000_000.0 + f64::from(duration.subsec_nanos())
}

/// Whole nanoseconds, the fraction dropped.
fn nanos_to_duration(nanos: f64) -> Duration {
    Duration::new(
        (nanos / 1_000_000_000.0) as u64,
        (nanos as u64 % 1_000_000_000) as u32,
    )
}

/// Enum-based backoff implementation to avoid heap allocation
enum BackoffImpl {
    Fixed(FixedBackoff),
    Exponential(ExponentialBackoff),
    Linear(LinearBackoff),
}

impl BackoffImpl {
    fn next_backoff(&mut self) -> Duration {
        match self {
            BackoffImpl::Fixed(b) => b.next_backoff(),
            BackoffImpl::Exponential(b) => b.next_backoff(),
            BackoffImpl::Linear(b) => b.next_backoff(),
        }
    }
}

/// This shutdown example assumes a task from [`Self::start_cleanup_task`] is listening.
///
/// ```ignore
/// // Trigger shutdown - stops accepting new workflows
/// engine.shutdown();
///
/// // Wait for all running workflows to complete (with timeout)
/// if !engine.wait_for_shutdown(Duration::from_secs(30)).await {
///     // Force cancel remaining workflows
///     engine.force_cancel_all().await;
/// }
/// ```
pub struct WorkflowEngine<D: WorkflowData, S: StateStore<D> = InMemoryStore<D>> {
    definitions: Arc<RwLock<HashMap<WorkflowId, Arc<WorkflowDefinition<D>>>>>,
    state_store: S,
    event_bus: Arc<EventBus>,
    shutdown_tx: Arc<watch::Sender<bool>>,
    active_workflows: Arc<AtomicUsize>,
}

impl<D: WorkflowData> WorkflowEngine<D, InMemoryStore<D>> {
    pub fn new() -> Self {
        Self::with_store(InMemoryStore::new())
    }
}

impl<D: WorkflowData, S: StateStore<D> + 'static> WorkflowEngine<D, S> {
    pub fn with_store(state_store: S) -> Self {
        let (shutdown_tx, _) = watch::channel(false);
        Self {
            definitions: Arc::new(RwLock::new(HashMap::new())),
            state_store,
            event_bus: Arc::new(EventBus::new()),
            shutdown_tx: Arc::new(shutdown_tx),
            active_workflows: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn is_shutting_down(&self) -> bool {
        *self.shutdown_tx.borrow()
    }

    /// With a cleanup task subscribed, the signal stops cleanup and blocks new workflows.
    /// Without a receiver the channel discards the signal. Running workflows can finish.
    /// Use [`Self::wait_for_shutdown`] to wait for them.
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
        tracing::info!("Workflow engine shutdown initiated");
    }

    /// Polls the active count during shutdown. Returns true on seeing zero,
    /// or false on reaching the timeout with workflows still active.
    pub async fn wait_for_shutdown(&self, timeout_duration: Duration) -> bool {
        let start = tokio::time::Instant::now();

        loop {
            let active = self.active_workflows.load(Ordering::Acquire);
            if active == 0 {
                tracing::info!("All workflows completed, shutdown complete");
                return true;
            }

            if start.elapsed() >= timeout_duration {
                tracing::warn!(
                    remaining_workflows = active,
                    "Shutdown timeout reached with workflows still running"
                );
                return false;
            }

            tracing::debug!(
                active_workflows = active,
                "Waiting for workflows to complete"
            );

            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// After [`Self::wait_for_shutdown`] times out, try to cancel active workflows
    /// in the store. Running steps may still finish.
    pub async fn force_cancel_all(&self) -> usize {
        let active_states = match self.state_store.list_active().await {
            Ok(states) => states,
            Err(e) => {
                tracing::error!(error = ?e, "Failed to list active workflows for force cancel");
                return 0;
            }
        };

        let mut cancelled = 0;
        for state in active_states {
            if let Err(e) = self.cancel_workflow(state.instance_id).await {
                tracing::warn!(
                    instance_id = %state.instance_id,
                    error = ?e,
                    "Failed to cancel workflow during force shutdown"
                );
            } else {
                cancelled += 1;
            }
        }

        tracing::info!(cancelled_count = cancelled, "Force cancelled workflows");
        cancelled
    }

    pub fn active_workflow_count(&self) -> usize {
        self.active_workflows.load(Ordering::Acquire)
    }

    fn workflow_finished(&self) {
        self.active_workflows.fetch_sub(1, Ordering::Release);
    }

    fn calculate_wait_duration(step: &StepDefinition<D>) -> Option<Duration> {
        let now = Utc::now();

        let schedule_wait = step.scheduled_at.and_then(|scheduled_time| {
            if now < scheduled_time {
                (scheduled_time - now).to_std().ok()
            } else {
                tracing::debug!(
                    step_id = %step.id,
                    scheduled_time = %scheduled_time,
                    "Step scheduled_at is in the past, proceeding immediately"
                );
                None
            }
        });

        match (step.delay, schedule_wait) {
            (Some(delay), Some(schedule)) => Some(delay + schedule),
            (Some(delay), None) => Some(delay),
            (None, Some(schedule)) => Some(schedule),
            (None, None) => None,
        }
    }

    fn active_workflow_guard(&self) -> ActiveWorkflowGuard {
        ActiveWorkflowGuard {
            active_workflows: Arc::clone(&self.active_workflows),
        }
    }

    /// Limits memory growth by removing terminal workflows past their TTL.
    /// The default TTL is one hour and the default cleanup interval is five minutes.
    /// [`Self::shutdown`] stops the task. The returned handle can also abort it.
    pub fn start_cleanup_task(
        &self,
        ttl: Option<Duration>,
        interval: Option<Duration>,
    ) -> tokio::task::JoinHandle<()> {
        let state_store = self.state_store.clone();
        let ttl = ttl.unwrap_or(Duration::from_secs(3600));
        let interval = interval.unwrap_or(Duration::from_secs(300));
        let mut shutdown_rx = self.shutdown_tx.subscribe();

        #[expect(
            clippy::disallowed_methods,
            reason = "periodic cleanup task with bounded lifetime via shutdown signal"
        )]
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        state_store.cleanup_old_workflows(ttl).await;
                    }
                    _ = shutdown_rx.changed() => {
                        tracing::info!("Cleanup task stopping due to shutdown");
                        break;
                    }
                }
            }
        })
    }

    /// Validates and indexes dependencies once at registration.
    #[must_use = "registration result should be checked"]
    pub fn register_workflow(
        &self,
        mut definition: WorkflowDefinition<D>,
    ) -> Result<(), super::definition::ValidationError> {
        definition.validate()?;

        let id = definition.id.clone();
        self.definitions.write().insert(id, Arc::new(definition));
        Ok(())
    }

    pub fn event_bus(&self) -> Arc<EventBus> {
        Arc::clone(&self.event_bus)
    }

    pub fn state_store(&self) -> &S {
        &self.state_store
    }

    /// Returns `Err(WorkflowError::ShuttingDown)` if the engine is shutting down.
    #[must_use = "workflow instance ID should be stored or awaited"]
    pub async fn start_workflow(
        &self,
        definition_id: WorkflowId,
        data: D,
    ) -> WorkflowResult<WorkflowInstanceId> {
        let guard = StartGuard::new(self);

        if self.is_shutting_down() {
            return Err(WorkflowError::ShuttingDown);
        }

        let definition = self
            .definitions
            .read()
            .get(&definition_id)
            .cloned()
            .ok_or_else(|| WorkflowError::DefinitionNotFound(definition_id.clone()))?;

        let instance_id = WorkflowInstanceId::new();
        let mut state = WorkflowState::new(instance_id, definition_id.clone(), data);
        state.status = WorkflowStatus::Running;

        state.step_states.reserve(definition.steps.len());
        for step in &definition.steps {
            state
                .step_states
                .insert(step.id.clone(), StepState::default());
        }

        self.state_store.save(state).await?;

        self.event_bus
            .publish(WorkflowEvent::WorkflowStarted {
                instance_id,
                definition_id,
            })
            .await;

        guard.commit();

        let engine = self.clone_for_execution();
        let def = Arc::clone(&definition);
        #[expect(
            clippy::disallowed_methods,
            reason = "detached workflow execution; caller receives instance_id to track progress via state store"
        )]
        tokio::spawn(async move {
            let _guard = engine.active_workflow_guard();
            let result = engine.execute_workflow(instance_id, def).await;
            if let Err(e) = result {
                tracing::error!(instance_id = %instance_id, error = ?e, "Workflow execution failed");
            }
        });

        Ok(instance_id)
    }

    /// After the initial scan, only a success or skip queues dependents for
    /// another check. Delays and schedules have their own waiting map.
    async fn execute_workflow(
        &self,
        instance_id: WorkflowInstanceId,
        definition: Arc<WorkflowDefinition<D>>,
    ) -> WorkflowResult<()> {
        let start_time = std::time::Instant::now();
        let step_count = definition.steps.len();

        let tracker: Arc<RwLock<StepTracker>> = Arc::new(RwLock::new(StepTracker::default()));
        let (tx, mut rx) = mpsc::channel::<(StepId, StepResult)>(step_count.max(1));

        let mut pending_check: VecDeque<usize> = definition
            .get_initial_step_indices()
            .iter()
            .copied()
            .collect();

        loop {
            if self.state_store.is_cancelled(instance_id).await? {
                self.event_bus
                    .publish(WorkflowEvent::WorkflowCancelled { instance_id })
                    .await;
                return Ok(());
            }

            drain_completions(&mut rx, &definition, &mut pending_check, "startup drain");

            let scan = scan_ready(&tracker.read(), &definition, &mut pending_check);
            let (ready_to_launch, steps_added_to_waiting) =
                Self::schedule_ready(&mut tracker.write(), &definition, &scan);
            let (total_processed, current_running, current_waiting) =
                (scan.total_processed, scan.running, scan.waiting);

            if total_processed == step_count {
                break;
            }

            // The scan predates any waits added by `schedule_ready`.
            let effective_waiting = current_waiting + steps_added_to_waiting;
            if ready_to_launch.is_empty()
                && current_running == 0
                && effective_waiting == 0
                && pending_check.is_empty()
            {
                // A fast step can finish between the drain and the tracker read.
                // Even with zero running steps, its completion may still be queued.
                // Drain again before declaring deadlock (see `settle`).
                if drain_completions(
                    &mut rx,
                    &definition,
                    &mut pending_check,
                    "deadlock-check drain",
                ) {
                    continue;
                }

                return self.fail_blocked(instance_id, &tracker).await;
            }

            let tasks_launched = ready_to_launch.len();
            if tasks_launched > 0 {
                let mut t = tracker.write();
                for &idx in &ready_to_launch {
                    t.running.insert(definition.steps[idx].id.clone());
                }
            }

            for step_idx in ready_to_launch {
                let engine = self.clone_for_execution();
                let def = Arc::clone(&definition);
                let tx = tx.clone();
                let tracker = Arc::clone(&tracker);

                #[expect(
                    clippy::disallowed_methods,
                    reason = "parallel step execution; results sent back via channel tx"
                )]
                tokio::spawn(async move {
                    engine
                        .run_step(def, step_idx, instance_id, tx, tracker)
                        .await;
                });
            }

            let (has_running, has_waiting) = {
                let t = tracker.read();
                (
                    tasks_launched > 0 || !t.running.is_empty(),
                    !t.waiting_until.is_empty(),
                )
            };

            if has_running {
                if let Some((completed_step_id, result)) = rx.recv().await {
                    tracing::debug!(
                        step_id = %completed_step_id,
                        result = ?result,
                        "Step completed"
                    );
                    enqueue_dependents(&definition, &completed_step_id, result, &mut pending_check);
                }
            } else if has_waiting {
                let sleep_duration = time_to_next_wait(&tracker.read());

                // Sleep until the next step is ready (with a cap to allow cancellation checks)
                let capped_sleep = sleep_duration.min(Duration::from_millis(100));
                tokio::time::sleep(capped_sleep).await;
            }
        }

        self.finish(instance_id, &tracker, start_time).await
    }

    /// Work remains but nothing is ready, running or waiting. Treat this as
    /// deadlock only if the tracker recorded no failed step.
    async fn fail_blocked(
        &self,
        instance_id: WorkflowInstanceId,
        tracker: &Arc<RwLock<StepTracker>>,
    ) -> WorkflowResult<()> {
        let failed_step = tracker.read().first_failed.clone();
        // Use &'static str to avoid allocation in common error paths
        let error_message: &'static str = if failed_step.is_some() {
            "Workflow failed due to step dependency failure"
        } else {
            "Workflow deadlocked: no steps ready and none running"
        };

        if !self
            .set_terminal_status_if_active(
                instance_id,
                WorkflowStatus::Failed,
                failed_step.as_ref(),
            )
            .await?
        {
            return Ok(());
        }
        self.event_bus
            .publish(WorkflowEvent::WorkflowFailed {
                instance_id,
                failed_step: failed_step.unwrap_or_else(|| StepId::new("internal_scheduler")),
                error: error_message.to_string(),
            })
            .await;
        Ok(())
    }

    async fn run_step(
        self,
        def: Arc<WorkflowDefinition<D>>,
        step_idx: usize,
        instance_id: WorkflowInstanceId,
        tx: mpsc::Sender<(StepId, StepResult)>,
        tracker: Arc<RwLock<StepTracker>>,
    ) {
        let engine = self;
        let step = &def.steps[step_idx];
        let step_id = step.id.clone();

        let completion = match engine.run_if_gate(instance_id, step).await {
            Gate::Run => {
                let result = engine
                    .execute_step_with_retry(instance_id, step, &def)
                    .await;
                Completion::of(result, step.on_failure)
            }
            Gate::Skip => Completion::skipped(),
            Gate::Fail(error) => Completion::failed(error),
            Gate::Panic(error) => Completion::panicked(error, step.on_failure),
        };

        if let Some((status, last_error)) = completion.state {
            engine
                .record_step_status(instance_id, &step_id, status, last_error)
                .await;
        }

        Self::settle(&tracker, &tx, &step_id, completion.signal);
    }

    async fn run_if_gate(&self, instance_id: WorkflowInstanceId, step: &StepDefinition<D>) -> Gate {
        let Some(condition) = step.run_if.as_ref() else {
            return Gate::Run;
        };
        match self.state_store.get_context(instance_id).await {
            Ok(ctx) => match catch_unwind(AssertUnwindSafe(|| condition(&ctx))) {
                Ok(true) => Gate::Run,
                Ok(false) => {
                    tracing::debug!(
                        step_id = %step.id,
                        "Step skipped due to run_if condition"
                    );
                    Gate::Skip
                }
                Err(panic) => {
                    tracing::error!(
                        instance_id = %instance_id,
                        step_id = %step.id,
                        panic = panic_words(panic.as_ref()),
                        "run_if panicked"
                    );
                    Gate::Panic(PLAIN_FAILURE.to_string())
                }
            },
            Err(e) => {
                tracing::error!(
                    step_id = %step.id,
                    error = ?e,
                    "Failed to get context for run_if evaluation, failing step"
                );
                Gate::Fail(format!("run_if context error: {e}"))
            }
        }
    }

    /// Hold the tracker lock through `try_send` so the deadlock check cannot see
    /// `running` empty before the last step attempts to send its completion.
    fn settle(
        tracker: &RwLock<StepTracker>,
        tx: &mpsc::Sender<(StepId, StepResult)>,
        step_id: &StepId,
        signal: StepResult,
    ) {
        let mut t = tracker.write();
        t.running.remove(step_id);
        match signal {
            StepResult::Success => t.completed.insert(step_id.clone()),
            StepResult::Skip => t.skipped.insert(step_id.clone()),
            StepResult::Failure => {
                t.first_failed.get_or_insert_with(|| step_id.clone());
                t.failed.insert(step_id.clone())
            }
        };

        if let Err(e) = tx.try_send((step_id.clone(), signal)) {
            use mpsc::error::TrySendError;
            match e {
                TrySendError::Full(_) => {
                    tracing::error!(
                        step_id = %step_id,
                        "Channel full when sending step completion - this is a bug"
                    );
                }
                TrySendError::Closed(_) => {
                    tracing::debug!(
                        step_id = %step_id,
                        "Channel closed, workflow likely cancelled"
                    );
                }
            }
        }
    }

    async fn record_step_status(
        &self,
        instance_id: WorkflowInstanceId,
        step_id: &StepId,
        status: StepStatus,
        last_error: Option<String>,
    ) {
        if let Err(e) = self
            .state_store
            .update(instance_id, |s| {
                // No attempt set `current_step` for a failure at the gate.
                if status == StepStatus::Failed {
                    s.current_step = Some(step_id.clone());
                }
                if let Some(step_state) = s.step_states.get_mut(step_id) {
                    step_state.status = status;
                    if last_error.is_some() {
                        step_state.last_error = last_error;
                    }
                }
            })
            .await
        {
            tracing::warn!(
                step_id = %step_id,
                error = ?e,
                "Failed to update step state to {status:?}"
            );
        }
    }

    fn schedule_ready(
        t: &mut StepTracker,
        definition: &WorkflowDefinition<D>,
        scan: &ReadyScan,
    ) -> (Vec<usize>, usize) {
        let now = std::time::Instant::now();
        let mut added_to_waiting = 0usize;

        for &idx in &scan.wait_ready {
            t.clear_waiting(idx);
        }

        // Each satisfied `depends_on_any` entry can queue the same step. Launch it at most once.
        let mut seen = HashSet::new();
        let mut ready: Vec<usize> = Vec::new();
        for &idx in &scan.wait_ready {
            if seen.insert(idx) {
                ready.push(idx);
            }
        }

        for &idx in &scan.deps_ready {
            let step = &definition.steps[idx];
            let wait_duration = Self::calculate_wait_duration(step);

            if let Some(duration) = wait_duration {
                if duration > Duration::ZERO {
                    let ready_at = now + duration;
                    tracing::debug!(
                        step_id = %step.id,
                        wait_ms = duration.as_millis(),
                        "Step waiting for delay/schedule"
                    );
                    t.set_waiting(idx, ready_at);
                    added_to_waiting += 1;
                    continue;
                }
            }
            if seen.insert(idx) {
                ready.push(idx);
            }
        }

        (ready, added_to_waiting)
    }

    async fn finish(
        &self,
        instance_id: WorkflowInstanceId,
        tracker: &Arc<RwLock<StepTracker>>,
        start_time: std::time::Instant,
    ) -> WorkflowResult<()> {
        let failed_step = tracker.read().first_failed.clone();

        if let Some(ref step) = failed_step {
            if !self
                .set_terminal_status_if_active(instance_id, WorkflowStatus::Failed, Some(step))
                .await?
            {
                return Ok(());
            }
            self.event_bus
                .publish(WorkflowEvent::WorkflowFailed {
                    instance_id,
                    failed_step: step.clone(),
                    error: "One or more steps failed".into(),
                })
                .await;
        } else {
            if !self
                .set_terminal_status_if_active(instance_id, WorkflowStatus::Completed, None)
                .await?
            {
                return Ok(());
            }

            let duration = start_time.elapsed();
            self.event_bus
                .publish(WorkflowEvent::WorkflowCompleted {
                    instance_id,
                    duration,
                })
                .await;
        }

        Ok(())
    }

    async fn execute_step_with_retry(
        &self,
        instance_id: WorkflowInstanceId,
        step: &StepDefinition<D>,
        definition: &WorkflowDefinition<D>,
    ) -> WorkflowResult<StepResult> {
        let retry_policy = definition.get_retry_policy(step);
        let step_timeout = definition.get_timeout(step);

        let mut attempt = 1;
        let max_attempts = if matches!(step.on_failure, FailureAction::RetryIndefinitely) {
            u32::MAX
        } else {
            retry_policy.max_attempts
        };

        let mut backoff = Self::create_backoff(&retry_policy.backoff);

        loop {
            if self.state_store.is_cancelled(instance_id).await? {
                return Err(WorkflowError::Cancelled(instance_id));
            }

            self.begin_attempt(instance_id, step, attempt).await?;
            let Attempt {
                outcome,
                context,
                duration,
            } = self.run_once(instance_id, step, step_timeout).await?;

            match outcome {
                Outcome::Success => {
                    self.succeed(instance_id, step, &context, duration).await?;
                    return Ok(StepResult::Success);
                }
                Outcome::Skip => return Ok(StepResult::Skip),
                Outcome::Failed { error, retryable } => {
                    let will_retry = retryable && attempt < max_attempts;
                    self.record_failure(instance_id, step, &error, will_retry)
                        .await?;
                    if !will_retry {
                        self.give_up(step, &context, error).await;
                        return Ok(StepResult::Failure);
                    }
                    self.wait_before_retry(instance_id, step, &mut backoff, attempt)
                        .await;
                    attempt += 1;
                }
            }
        }
    }

    async fn begin_attempt(
        &self,
        instance_id: WorkflowInstanceId,
        step: &StepDefinition<D>,
        attempt: u32,
    ) -> WorkflowResult<()> {
        // Check cancellation and start the attempt in one update. The earlier
        // `is_cancelled` check alone could let a step start after cancellation,
        // outside the waiter's snapshot of running and retrying steps.
        let mut cancelled = false;
        self.state_store
            .update(instance_id, |s| {
                if s.status == WorkflowStatus::Cancelled {
                    cancelled = true;
                    return;
                }
                s.current_step = Some(step.id.clone());
                if let Some(step_state) = s.step_states.get_mut(&step.id) {
                    step_state.status = if attempt == 1 {
                        StepStatus::Running
                    } else {
                        StepStatus::Retrying
                    };
                    step_state.attempt = attempt;
                    step_state.started_at = Some(Utc::now());
                }
            })
            .await?;
        if cancelled {
            return Err(WorkflowError::Cancelled(instance_id));
        }

        self.event_bus
            .publish(WorkflowEvent::StepStarted {
                instance_id,
                step_id: step.id.clone(),
                attempt,
            })
            .await;
        Ok(())
    }

    /// The executor runs on a copy under the step timeout. Each attempt writes back
    /// the whole context except on `Skip`, which assumes no mutation. Writing that stale
    /// copy could erase another branch's changes.
    async fn run_once(
        &self,
        instance_id: WorkflowInstanceId,
        step: &StepDefinition<D>,
        step_timeout: Duration,
    ) -> WorkflowResult<Attempt<D>> {
        let mut context = self.state_store.get_context(instance_id).await?;

        let step_start = std::time::Instant::now();
        let result = {
            let attempt = pin!(async { step.executor.execute(&mut context).await });
            timeout(step_timeout, CatchPanic(attempt)).await
        };
        let duration = step_start.elapsed();

        let outcome = match result {
            Ok(Ok(Ok(StepResult::Success))) => Outcome::Success,
            Ok(Ok(Ok(StepResult::Skip))) => Outcome::Skip,
            Ok(Ok(Ok(StepResult::Failure))) => Outcome::Failed {
                error: PLAIN_FAILURE.to_string(),
                retryable: false,
            },
            Ok(Ok(Err(e))) => Outcome::Failed {
                error: format!("{e}"),
                retryable: catch_unwind(AssertUnwindSafe(|| step.executor.is_retryable(&e)))
                    .unwrap_or_else(|panic| {
                        tracing::warn!(
                            step_id = %step.id,
                            panic = panic_words(panic.as_ref()),
                            "is_retryable panicked, no further attempt"
                        );
                        false
                    }),
            },
            Ok(Err(panic)) => {
                tracing::error!(
                    instance_id = %instance_id,
                    step_id = %step.id,
                    panic = panic_words(panic.as_ref()),
                    "Step panicked"
                );
                Outcome::Failed {
                    error: PLAIN_FAILURE.to_string(),
                    retryable: false,
                }
            }
            Err(_) => Outcome::Failed {
                error: format!("Step timeout after {step_timeout:?}"),
                retryable: true,
            },
        };

        if !matches!(outcome, Outcome::Skip) {
            self.state_store
                .update(instance_id, |s| {
                    s.context = context.clone();
                })
                .await?;
        }

        Ok(Attempt {
            outcome,
            context,
            duration,
        })
    }

    async fn succeed(
        &self,
        instance_id: WorkflowInstanceId,
        step: &StepDefinition<D>,
        context: &WorkflowContext<D>,
        duration: Duration,
    ) -> WorkflowResult<()> {
        self.state_store
            .update(instance_id, |s| {
                if let Some(step_state) = s.step_states.get_mut(&step.id) {
                    step_state.status = StepStatus::Succeeded;
                    step_state.completed_at = Some(Utc::now());
                }
            })
            .await?;

        self.event_bus
            .publish(WorkflowEvent::StepSucceeded {
                instance_id,
                step_id: step.id.clone(),
                duration,
            })
            .await;

        let hook = pin!(async { step.executor.on_success(context).await });
        log_hook_end(&step.id, "on_success", CatchPanic(hook).await);
        Ok(())
    }

    async fn record_failure(
        &self,
        instance_id: WorkflowInstanceId,
        step: &StepDefinition<D>,
        error: &str,
        will_retry: bool,
    ) -> WorkflowResult<()> {
        self.state_store
            .update(instance_id, |s| {
                if let Some(step_state) = s.step_states.get_mut(&step.id) {
                    step_state.status = if will_retry {
                        StepStatus::Retrying
                    } else {
                        StepStatus::Failed
                    };
                    step_state.last_error = Some(error.to_string());
                    if !will_retry {
                        step_state.completed_at = Some(Utc::now());
                    }
                }
            })
            .await?;

        self.event_bus
            .publish(WorkflowEvent::StepFailed {
                instance_id,
                step_id: step.id.clone(),
                error: error.to_string(),
                will_retry,
            })
            .await;
        Ok(())
    }

    async fn wait_before_retry(
        &self,
        instance_id: WorkflowInstanceId,
        step: &StepDefinition<D>,
        backoff: &mut BackoffImpl,
        attempt: u32,
    ) {
        let delay = backoff.next_backoff();

        self.event_bus
            .publish(WorkflowEvent::StepRetrying {
                instance_id,
                step_id: step.id.clone(),
                attempt: attempt + 1,
                delay,
            })
            .await;

        // Backoff can last minutes. End the wait early on cancellation or a read
        // error so the next attempt's check can report cancellation or missing state.
        let deadline = tokio::time::Instant::now() + delay;
        loop {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return;
            }
            tokio::time::sleep((deadline - now).min(CANCELLATION_READ_INTERVAL)).await;
            if self
                .state_store
                .is_cancelled(instance_id)
                .await
                .unwrap_or(true)
            {
                return;
            }
        }
    }

    async fn give_up(&self, step: &StepDefinition<D>, context: &WorkflowContext<D>, error: String) {
        let hook_error = WorkflowError::StepFailed {
            step_id: step.id.clone(),
            message: error,
        };
        let hook = pin!(async { step.executor.on_failure(context, &hook_error).await });
        log_hook_end(&step.id, "on_failure", CatchPanic(hook).await);
    }

    fn create_backoff(strategy: &BackoffStrategy) -> BackoffImpl {
        match strategy {
            BackoffStrategy::Fixed(duration) => BackoffImpl::Fixed(FixedBackoff(*duration)),
            BackoffStrategy::Exponential { base, max } => {
                BackoffImpl::Exponential(ExponentialBackoff::new(*base, *max))
            }
            BackoffStrategy::Linear { increment, max } => {
                BackoffImpl::Linear(LinearBackoff::new(*increment, *max))
            }
        }
    }

    /// Explicit cancellation can override a result that settled after selection.
    /// For deadlines use [`Self::cancel_workflow_if_active`].
    pub async fn cancel_workflow(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<()> {
        self.state_store
            .update(instance_id, |state| {
                state.status = WorkflowStatus::Cancelled;
            })
            .await?;
        self.event_bus
            .publish(WorkflowEvent::WorkflowCancelled { instance_id })
            .await;
        Ok(())
    }

    /// Cancel only if a terminal outcome has not already won. The status
    /// check and write share the state store's update lock.
    pub async fn cancel_workflow_if_active(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<bool> {
        let cancelled = self
            .set_terminal_status_if_active(instance_id, WorkflowStatus::Cancelled, None)
            .await?;
        if cancelled {
            self.event_bus
                .publish(WorkflowEvent::WorkflowCancelled { instance_id })
                .await;
        }
        Ok(cancelled)
    }

    /// Completion, failure and cancellation compete under the same lock;
    /// a task finishing after cancellation cannot overwrite its outcome.
    async fn set_terminal_status_if_active(
        &self,
        instance_id: WorkflowInstanceId,
        status: WorkflowStatus,
        failed_step: Option<&StepId>,
    ) -> WorkflowResult<bool> {
        let mut changed = false;
        self.state_store
            .update(instance_id, |s| {
                if matches!(
                    s.status,
                    WorkflowStatus::Pending | WorkflowStatus::Running | WorkflowStatus::Paused
                ) {
                    s.status = status;
                    if let Some(step) = failed_step {
                        s.current_step = Some(step.clone());
                    }
                    changed = true;
                }
            })
            .await?;
        Ok(changed)
    }

    pub async fn get_status(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<WorkflowState<D>> {
        self.state_store.load(instance_id).await
    }

    /// Uses [`Self::wait_for_terminal_state`] for polling and cleanup. Returns a success
    /// message on completion and an error on failure, timeout or cancellation.
    pub async fn wait_for_completion(
        &self,
        instance_id: WorkflowInstanceId,
        label: &str,
        timeout_duration: Duration,
    ) -> Result<String, String> {
        let state = self
            .wait_for_terminal_state(instance_id, label, timeout_duration)
            .await?;
        completion_outcome(&state, label)
    }

    /// Polls adaptively and returns the workflow and step states read before cleanup.
    /// Returns a cancelled state only when no step is `Running` or `Retrying`.
    /// Cancellation is recorded immediately, but a step past its check may still succeed
    /// or fail. A step cancelled between attempts records `Cancelled`.
    /// On timeout, returns an error and requests cleanup only of terminal state.
    /// A still-running workflow stays readable for periodic cleanup after it terminates.
    pub async fn wait_for_terminal_state(
        &self,
        instance_id: WorkflowInstanceId,
        label: &str,
        timeout_duration: Duration,
    ) -> Result<WorkflowState<D>, String> {
        // The runtime's clock, which a step's own timeout reads too.
        let start = tokio::time::Instant::now();
        let mut poll_interval = Duration::from_millis(100);
        let max_poll_interval = Duration::from_millis(2000);
        let poll_backoff = Duration::from_millis(200);
        loop {
            let state = self
                .get_status(instance_id)
                .await
                .map_err(|e| format!("Failed to get workflow status: {e:?}"))?;
            let step_on_its_task = state
                .step_states
                .values()
                .any(|step| matches!(step.status, StepStatus::Running | StepStatus::Retrying));
            match state.status {
                WorkflowStatus::Cancelled if step_on_its_task => {}
                WorkflowStatus::Completed | WorkflowStatus::Failed | WorkflowStatus::Cancelled => {
                    self.state_store.cleanup_if_terminal(instance_id).await;
                    return Ok(state);
                }
                WorkflowStatus::Pending | WorkflowStatus::Paused | WorkflowStatus::Running => {}
            }
            // Check status first so a run that ended during the last sleep beats the timeout.
            if start.elapsed() > timeout_duration {
                self.state_store.cleanup_if_terminal(instance_id).await;
                return Err(format!(
                    "Workflow timeout after {}s for {}",
                    timeout_duration.as_secs(),
                    label
                ));
            }
            tokio::time::sleep(poll_interval).await;
            poll_interval = (poll_interval + poll_backoff).min(max_poll_interval);
        }
    }

    fn clone_for_execution(&self) -> Self {
        Self {
            definitions: Arc::clone(&self.definitions),
            state_store: self.state_store.clone(),
            event_bus: Arc::clone(&self.event_bus),
            shutdown_tx: Arc::clone(&self.shutdown_tx),
            active_workflows: Arc::clone(&self.active_workflows),
        }
    }
}

/// Releases the active count even if the workflow task panics.
struct ActiveWorkflowGuard {
    active_workflows: Arc<AtomicUsize>,
}

impl Drop for ActiveWorkflowGuard {
    fn drop(&mut self) {
        self.active_workflows.fetch_sub(1, Ordering::Release);
    }
}

/// Drop undoes the initial increment unless `commit` hands it off to `ActiveWorkflowGuard`.
struct StartGuard<'a, D: WorkflowData, S: StateStore<D> + 'static> {
    engine: &'a WorkflowEngine<D, S>,
    committed: bool,
}

impl<'a, D: WorkflowData, S: StateStore<D> + 'static> StartGuard<'a, D, S> {
    fn new(engine: &'a WorkflowEngine<D, S>) -> Self {
        engine.active_workflows.fetch_add(1, Ordering::AcqRel);
        Self {
            engine,
            committed: false,
        }
    }

    fn commit(mut self) {
        self.committed = true;
    }
}

impl<D: WorkflowData, S: StateStore<D> + 'static> Drop for StartGuard<'_, D, S> {
    fn drop(&mut self) {
        if !self.committed {
            self.engine.workflow_finished();
        }
    }
}

/// Shallow clone: shares all Arc-held state; used for spawning execution tasks.
impl<D: WorkflowData, S: StateStore<D> + 'static> Clone for WorkflowEngine<D, S> {
    fn clone(&self) -> Self {
        self.clone_for_execution()
    }
}

impl<D: WorkflowData> Default for WorkflowEngine<D, InMemoryStore<D>> {
    fn default() -> Self {
        Self::new()
    }
}

impl<D: WorkflowData, S: StateStore<D> + 'static> std::fmt::Debug for WorkflowEngine<D, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkflowEngine")
            .field("definitions_count", &self.definitions.read().len())
            .finish()
    }
}

/// Reports completion, the failing step's error or cancellation for a terminal state.
pub fn completion_outcome<D: WorkflowData>(
    state: &WorkflowState<D>,
    label: &str,
) -> Result<String, String> {
    match state.status {
        WorkflowStatus::Completed => Ok(format!("{label} completed successfully via workflow")),
        WorkflowStatus::Failed => {
            let current_step = state.current_step.as_ref();
            let step_name = current_step
                .map(|s| s.to_string())
                .unwrap_or_else(|| "unknown".to_string());
            let error_msg = current_step
                .and_then(|step_id| state.step_states.get(step_id))
                .and_then(|s| s.last_error.as_deref())
                .unwrap_or("Unknown error");
            Err(format!("Workflow failed at step {step_name}: {error_msg}"))
        }
        WorkflowStatus::Cancelled => Err(format!("Workflow cancelled for {label}")),
        WorkflowStatus::Pending | WorkflowStatus::Paused | WorkflowStatus::Running => {
            Err(format!("Workflow still running for {label}"))
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/engine/scheduler_tests.rs"]
mod scheduler_tests;

#[cfg(test)]
#[path = "../tests/unit/engine/backoff_tests.rs"]
mod backoff_tests;

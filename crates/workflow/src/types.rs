use std::{collections::HashMap, fmt, time::Duration};

use chrono::{DateTime, Utc};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use uuid::Uuid;

/// Persistence and recovery require serializable state except for fields marked `#[serde(skip)]`.
pub trait WorkflowData: Serialize + DeserializeOwned + Send + Sync + Clone + 'static {
    /// A short name that tells this kind of workflow apart from the others.
    fn workflow_type() -> &'static str;
}

/// Unique identifier for a workflow definition.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorkflowId(String);

impl WorkflowId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl fmt::Display for WorkflowId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unique identifier for a workflow instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorkflowInstanceId(Uuid);

impl WorkflowInstanceId {
    pub fn new() -> Self {
        Self(Uuid::now_v7())
    }
}

impl Default for WorkflowInstanceId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for WorkflowInstanceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unique identifier for a workflow step.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StepId(String);

impl StepId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

impl fmt::Display for StepId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetryPolicy {
    pub max_attempts: u32,
    pub backoff: BackoffStrategy,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            backoff: BackoffStrategy::Exponential {
                base: Duration::from_secs(1),
                max: Duration::from_secs(30),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BackoffStrategy {
    Fixed(Duration),
    Exponential { base: Duration, max: Duration },
    Linear { increment: Duration, max: Duration },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FailureAction {
    /// Fails the workflow once it settles. Independent steps can still run.
    FailWorkflow,
    /// Records the failed step as Skipped, so its dependents run and the workflow can complete.
    ContinueNextStep,
    /// Replaces the policy limit with `u32::MAX` attempts. Only retryable failures
    /// qualify, and cancellation stops further attempts.
    RetryIndefinitely,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkflowStatus {
    Pending,
    Running,
    Paused,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepStatus {
    Pending,
    Running,
    Succeeded,
    Failed,
    Retrying,
    Skipped,
    /// The workflow was cancelled before the step's next attempt began.
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepState {
    pub status: StepStatus,
    pub attempt: u32,
    pub last_error: Option<String>,
    pub started_at: Option<DateTime<Utc>>,
    pub completed_at: Option<DateTime<Utc>>,
}

impl Default for StepState {
    fn default() -> Self {
        Self {
            status: StepStatus::Pending,
            attempt: 0,
            last_error: None,
            started_at: None,
            completed_at: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D: Serialize",
    deserialize = "D: serde::de::DeserializeOwned"
))]
pub struct WorkflowState<D: WorkflowData> {
    pub instance_id: WorkflowInstanceId,
    pub definition_id: WorkflowId,
    pub status: WorkflowStatus,
    pub current_step: Option<StepId>,
    pub step_states: HashMap<StepId, StepState>,
    pub context: WorkflowContext<D>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl<D: WorkflowData> WorkflowState<D> {
    pub fn new(instance_id: WorkflowInstanceId, definition_id: WorkflowId, data: D) -> Self {
        let now = Utc::now();
        Self {
            instance_id,
            definition_id,
            status: WorkflowStatus::Pending,
            current_step: None,
            step_states: HashMap::new(),
            context: WorkflowContext::new(instance_id, data),
            created_at: now,
            updated_at: now,
        }
    }
}

/// What a step runs on: the instance's ID and the data `D` that its steps share.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(
    serialize = "D: Serialize",
    deserialize = "D: serde::de::DeserializeOwned"
))]
pub struct WorkflowContext<D: WorkflowData> {
    pub instance_id: WorkflowInstanceId,
    pub data: D,
}

tokio::task_local! {
    static STEP_ATTEMPT: (WorkflowInstanceId, u32);
}

pub(crate) async fn with_step_attempt<F: std::future::Future>(
    instance_id: WorkflowInstanceId,
    attempt: u32,
    future: F,
) -> F::Output {
    STEP_ATTEMPT.scope((instance_id, attempt), future).await
}

impl<D: WorkflowData> WorkflowContext<D> {
    pub fn new(instance_id: WorkflowInstanceId, data: D) -> Self {
        Self { instance_id, data }
    }

    /// 1-based attempt number of the step executing this context (matching [`StepState::attempt`]),
    /// or `0` outside a step attempt or in a detached task.
    pub fn attempt(&self) -> u32 {
        STEP_ATTEMPT
            .try_with(|&(id, attempt)| if id == self.instance_id { attempt } else { 0 })
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepResult {
    Success,
    Failure,
    Skip,
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum WorkflowError {
    #[error("Workflow not found: {0}")]
    NotFound(WorkflowInstanceId),

    #[error("Workflow definition not found: {0}")]
    DefinitionNotFound(WorkflowId),

    #[error("Step failed: {step_id} - {message}")]
    StepFailed { step_id: StepId, message: String },

    #[error("Step timeout: {step_id}")]
    StepTimeout { step_id: StepId },

    #[error("Workflow cancelled: {0}")]
    Cancelled(WorkflowInstanceId),

    #[error("Invalid state transition: {from:?} -> {to:?}")]
    InvalidStateTransition {
        from: WorkflowStatus,
        to: WorkflowStatus,
    },

    #[error("Context value not found: {0}")]
    ContextValueNotFound(String),

    #[error("Type mismatch: expected {expected}, got {actual}")]
    TypeMismatch {
        expected: &'static str,
        actual: &'static str,
    },

    #[error("Engine is shutting down, not accepting new workflows")]
    ShuttingDown,
}

pub type WorkflowResult<T> = Result<T, WorkflowError>;

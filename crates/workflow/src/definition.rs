use std::{
    collections::{HashMap, HashSet},
    fmt,
    sync::Arc,
    time::Duration,
};

use chrono::{DateTime, Utc};

use crate::{
    executor::StepExecutor,
    types::{FailureAction, RetryPolicy, StepId, WorkflowContext, WorkflowData, WorkflowId},
};

pub type StepCondition<D> = Arc<dyn Fn(&WorkflowContext<D>) -> bool + Send + Sync>;

#[derive(Debug, Clone, thiserror::Error)]
pub enum ValidationError {
    #[error("Step '{step}' depends on non-existent step '{dependency}'")]
    MissingDependency { step: StepId, dependency: StepId },

    #[error("Cycle detected involving step '{0}'")]
    CycleDetected(StepId),
}

/// A dependency is satisfied when it succeeds or is skipped. Both lists apply.
/// - Every `depends_on` entry must be satisfied. One failure in this list blocks the step.
/// - At least one entry in a nonempty `depends_on_any` must be satisfied.
///   Failures in this list block the step only if every entry fails.
///
/// With both lists empty, the step is eligible for parallel scheduling at startup.
pub struct StepDefinition<D: WorkflowData> {
    pub id: StepId,
    pub name: String,
    pub executor: Arc<dyn StepExecutor<D>>,
    pub retry_policy: Option<RetryPolicy>,
    pub timeout: Option<Duration>,
    pub on_failure: FailureAction,
    pub depends_on: Vec<StepId>,
    pub depends_on_any: Vec<StepId>,
    pub delay: Option<Duration>,
    pub scheduled_at: Option<DateTime<Utc>>,
    pub run_if: Option<StepCondition<D>>,
}

impl<D: WorkflowData> fmt::Debug for StepDefinition<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepDefinition")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("retry_policy", &self.retry_policy)
            .field("timeout", &self.timeout)
            .field("on_failure", &self.on_failure)
            .field("depends_on", &self.depends_on)
            .field("depends_on_any", &self.depends_on_any)
            .field("delay", &self.delay)
            .field("scheduled_at", &self.scheduled_at)
            .field("run_if", &self.run_if.as_ref().map(|_| "<condition>"))
            .finish_non_exhaustive()
    }
}

impl<D: WorkflowData> StepDefinition<D> {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        executor: Arc<dyn StepExecutor<D>>,
    ) -> Self {
        Self {
            id: StepId::new(id.into()),
            name: name.into(),
            executor,
            retry_policy: None,
            timeout: None,
            on_failure: FailureAction::FailWorkflow,
            depends_on: Vec::new(),
            depends_on_any: Vec::new(),
            delay: None,
            scheduled_at: None,
            run_if: None,
        }
    }

    pub fn with_retry(mut self, policy: RetryPolicy) -> Self {
        self.retry_policy = Some(policy);
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    pub fn with_failure_action(mut self, action: FailureAction) -> Self {
        self.on_failure = action;
        self
    }

    /// An empty slice clears this list without changing `depends_on_any`.
    /// See [`StepDefinition`] for the combined requirements.
    pub fn depends_on(mut self, deps: &[&str]) -> Self {
        self.depends_on = deps.iter().map(|s| StepId::new(*s)).collect();
        self
    }

    /// A nonempty list adds a requirement to `depends_on`. See [`StepDefinition`].
    pub fn depends_on_any(mut self, deps: &[&str]) -> Self {
        self.depends_on_any = deps.iter().map(|s| StepId::new(*s)).collect();
        self
    }

    /// The delay starts once dependencies are satisfied and any scheduled time has passed.
    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = Some(delay);
        self
    }

    /// The step cannot start before this time. If it has passed when the step becomes
    /// ready, the engine logs at debug level and skips just the scheduled wait.
    /// See [`Self::with_delay`] for how the waits combine.
    pub fn scheduled_at(mut self, time: DateTime<Utc>) -> Self {
        self.scheduled_at = Some(time);
        self
    }

    /// A false condition marks the step `Skipped` (see [`StepDefinition`]).
    /// Failure to load the context fails the step. The closure cannot be serialized,
    /// so workflows using `run_if` cannot be persisted and resumed from external storage.
    pub fn run_if<F>(mut self, condition: F) -> Self
    where
        F: Fn(&WorkflowContext<D>) -> bool + Send + Sync + 'static,
    {
        self.run_if = Some(Arc::new(condition));
        self
    }

    pub fn all_dependencies(&self) -> impl Iterator<Item = &StepId> {
        self.depends_on.iter().chain(self.depends_on_any.iter())
    }
}

pub struct WorkflowDefinition<D: WorkflowData> {
    pub id: WorkflowId,
    pub name: String,
    pub steps: Vec<StepDefinition<D>>,
    pub default_retry_policy: RetryPolicy,
    pub default_timeout: Duration,
    reverse_deps: HashMap<StepId, Vec<usize>>,
    initial_step_indices: Vec<usize>,
}

impl<D: WorkflowData> fmt::Debug for WorkflowDefinition<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkflowDefinition")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("steps", &self.steps)
            .field("default_retry_policy", &self.default_retry_policy)
            .field("default_timeout", &self.default_timeout)
            .finish_non_exhaustive()
    }
}

impl<D: WorkflowData> WorkflowDefinition<D> {
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: WorkflowId::new(id.into()),
            name: name.into(),
            steps: Vec::new(),
            default_retry_policy: RetryPolicy::default(),
            default_timeout: Duration::from_secs(300), // 5 minutes
            reverse_deps: HashMap::new(),
            initial_step_indices: Vec::new(),
        }
    }

    pub fn add_step(mut self, step: StepDefinition<D>) -> Self {
        self.steps.push(step);
        self
    }

    pub fn with_default_retry(mut self, policy: RetryPolicy) -> Self {
        self.default_retry_policy = policy;
        self
    }

    pub fn with_default_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    /// Get the retry policy for a step (step-specific or default)
    pub fn get_retry_policy<'a>(&'a self, step: &'a StepDefinition<D>) -> &'a RetryPolicy {
        step.retry_policy
            .as_ref()
            .unwrap_or(&self.default_retry_policy)
    }

    /// Get the timeout for a step (step-specific or default)
    pub fn get_timeout(&self, step: &StepDefinition<D>) -> Duration {
        step.timeout.unwrap_or(self.default_timeout)
    }

    /// Rejects missing dependencies and cycles across both dependency lists.
    /// On success, caches initial step indices and indexes dependents for O(1) lookup.
    #[must_use = "validation result should be checked"]
    pub fn validate(&mut self) -> Result<(), ValidationError> {
        let steps_map: HashMap<&StepId, &StepDefinition<D>> =
            self.steps.iter().map(|s| (&s.id, s)).collect();

        for step in &self.steps {
            for dep in step.all_dependencies() {
                if !steps_map.contains_key(dep) {
                    return Err(ValidationError::MissingDependency {
                        step: step.id.clone(),
                        dependency: dep.clone(),
                    });
                }
            }
        }

        let mut visited = HashSet::new();
        let mut rec_stack = HashSet::new();

        for step in &self.steps {
            if !visited.contains(&step.id)
                && Self::has_cycle(&step.id, &steps_map, &mut visited, &mut rec_stack)
            {
                return Err(ValidationError::CycleDetected(step.id.clone()));
            }
        }

        self.reverse_deps.clear();
        for (idx, step) in self.steps.iter().enumerate() {
            for dep_id in step.all_dependencies() {
                self.reverse_deps
                    .entry(dep_id.clone())
                    .or_default()
                    .push(idx);
            }
        }

        self.initial_step_indices = self
            .steps
            .iter()
            .enumerate()
            .filter(|(_, s)| s.depends_on.is_empty() && s.depends_on_any.is_empty())
            .map(|(i, _)| i)
            .collect();

        Ok(())
    }

    fn has_cycle<'a>(
        step_id: &'a StepId,
        steps_map: &HashMap<&'a StepId, &'a StepDefinition<D>>,
        visited: &mut HashSet<&'a StepId>,
        rec_stack: &mut HashSet<&'a StepId>,
    ) -> bool {
        if rec_stack.contains(step_id) {
            return true;
        }
        if visited.contains(step_id) {
            return false;
        }

        visited.insert(step_id);
        rec_stack.insert(step_id);

        if let Some(step) = steps_map.get(step_id) {
            for dep in step.all_dependencies() {
                if Self::has_cycle(dep, steps_map, visited, rec_stack) {
                    return true;
                }
            }
        }

        rec_stack.remove(step_id);
        false
    }

    pub fn get_dependent_indices(&self, step_id: &StepId) -> &[usize] {
        self.reverse_deps
            .get(step_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn get_initial_step_indices(&self) -> &[usize] {
        &self.initial_step_indices
    }
}

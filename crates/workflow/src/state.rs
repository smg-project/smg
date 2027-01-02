use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use parking_lot::RwLock;

use crate::types::{
    StepStatus, WorkflowContext, WorkflowData, WorkflowError, WorkflowInstanceId, WorkflowResult,
    WorkflowState, WorkflowStatus,
};

/// Where the engine keeps the state of each workflow instance.
#[async_trait]
pub trait StateStore<D: WorkflowData>: Send + Sync + Clone {
    async fn save(&self, state: WorkflowState<D>) -> WorkflowResult<()>;

    /// The state of `instance_id`; errors with `NotFound` when the store has none.
    async fn load(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<WorkflowState<D>>;

    /// Applies `f` to the state of `instance_id` in place; errors with `NotFound` when there is
    /// none.
    async fn update<F>(&self, instance_id: WorkflowInstanceId, f: F) -> WorkflowResult<()>
    where
        F: FnOnce(&mut WorkflowState<D>) + Send;

    async fn delete(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<()>;

    /// Running or Pending only: `force_cancel_all` cancels each one it returns.
    async fn list_active(&self) -> WorkflowResult<Vec<WorkflowState<D>>>;

    async fn list_all(&self) -> WorkflowResult<Vec<WorkflowState<D>>>;

    /// Whether `instance_id` is cancelled, without copying its state; errors with `NotFound` when
    /// there is none.
    async fn is_cancelled(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<bool>;

    /// Keeps Running, Pending and Paused workflows, and Cancelled ones while a step is Running or
    /// Retrying; removes the others not updated within `ttl`.
    async fn cleanup_old_workflows(&self, ttl: Duration) -> usize;

    /// A copy of the context of `instance_id` without the rest of its state; errors with `NotFound`
    /// when there is none.
    async fn get_context(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<WorkflowContext<D>>;

    /// Removes a Completed, Failed or Cancelled workflow and returns whether it did. Keeps a
    /// Cancelled one while a step is Running or Retrying, since the step still reads its state.
    async fn cleanup_if_terminal(&self, instance_id: WorkflowInstanceId) -> bool;
}

/// A [`StateStore`] that keeps the state of every workflow instance in memory.
#[derive(Clone)]
pub struct InMemoryStore<D: WorkflowData> {
    states: Arc<RwLock<HashMap<WorkflowInstanceId, WorkflowState<D>>>>,
}

impl<D: WorkflowData> InMemoryStore<D> {
    pub fn new() -> Self {
        Self {
            states: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Check cancellation at a synchronous commit boundary without suspending
    /// while the caller holds its write lock.
    pub fn is_cancelled_now(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<bool> {
        self.states
            .read()
            .get(&instance_id)
            .map(|s| s.status == WorkflowStatus::Cancelled)
            .ok_or(WorkflowError::NotFound(instance_id))
    }

    pub fn count_by_status(&self, status: WorkflowStatus) -> usize {
        self.states
            .read()
            .values()
            .filter(|s| s.status == status)
            .count()
    }

    /// The number of workflow instances held, whatever their status.
    pub fn count(&self) -> usize {
        self.states.read().len()
    }
}

impl<D: WorkflowData> Default for InMemoryStore<D> {
    fn default() -> Self {
        Self::new()
    }
}

fn is_unsettled_cancelled<D: WorkflowData>(state: &WorkflowState<D>) -> bool {
    state.status == WorkflowStatus::Cancelled
        && state
            .step_states
            .values()
            .any(|s| matches!(s.status, StepStatus::Running | StepStatus::Retrying))
}

#[async_trait]
impl<D: WorkflowData> StateStore<D> for InMemoryStore<D> {
    async fn save(&self, state: WorkflowState<D>) -> WorkflowResult<()> {
        self.states.write().insert(state.instance_id, state);
        Ok(())
    }

    async fn load(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<WorkflowState<D>> {
        self.states
            .read()
            .get(&instance_id)
            .cloned()
            .ok_or(WorkflowError::NotFound(instance_id))
    }

    async fn update<F>(&self, instance_id: WorkflowInstanceId, f: F) -> WorkflowResult<()>
    where
        F: FnOnce(&mut WorkflowState<D>) + Send,
    {
        let mut states = self.states.write();
        let state = states
            .get_mut(&instance_id)
            .ok_or(WorkflowError::NotFound(instance_id))?;
        f(state);
        state.updated_at = chrono::Utc::now();
        Ok(())
    }

    async fn delete(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<()> {
        self.states.write().remove(&instance_id);
        Ok(())
    }

    async fn list_active(&self) -> WorkflowResult<Vec<WorkflowState<D>>> {
        let states = self.states.read();
        Ok(states
            .values()
            .filter(|s| matches!(s.status, WorkflowStatus::Running | WorkflowStatus::Pending))
            .cloned()
            .collect())
    }

    async fn list_all(&self) -> WorkflowResult<Vec<WorkflowState<D>>> {
        let states = self.states.read();
        Ok(states.values().cloned().collect())
    }

    async fn is_cancelled(&self, instance_id: WorkflowInstanceId) -> WorkflowResult<bool> {
        self.is_cancelled_now(instance_id)
    }

    async fn cleanup_old_workflows(&self, ttl: Duration) -> usize {
        let now = chrono::Utc::now();
        let mut states = self.states.write();
        let initial_count = states.len();

        states.retain(|_, state| {
            if matches!(
                state.status,
                WorkflowStatus::Running | WorkflowStatus::Pending | WorkflowStatus::Paused
            ) || is_unsettled_cancelled(state)
            {
                return true;
            }

            let age = now
                .signed_duration_since(state.updated_at)
                .to_std()
                .unwrap_or_default();
            age < ttl
        });

        let removed_count = initial_count - states.len();
        if removed_count > 0 {
            tracing::info!(
                removed = removed_count,
                remaining = states.len(),
                "Cleaned up old workflow states"
            );
        }
        // A burst of instances grows the table and nothing else shrinks it.
        states.shrink_to_fit();
        removed_count
    }

    async fn get_context(
        &self,
        instance_id: WorkflowInstanceId,
    ) -> WorkflowResult<WorkflowContext<D>> {
        self.states
            .read()
            .get(&instance_id)
            .map(|s| s.context.clone())
            .ok_or(WorkflowError::NotFound(instance_id))
    }

    async fn cleanup_if_terminal(&self, instance_id: WorkflowInstanceId) -> bool {
        let mut states = self.states.write();
        if let Some(state) = states.get(&instance_id) {
            if matches!(
                state.status,
                WorkflowStatus::Completed | WorkflowStatus::Failed | WorkflowStatus::Cancelled
            ) && !is_unsettled_cancelled(state)
            {
                states.remove(&instance_id);
                return true;
            }
        }
        false
    }
}

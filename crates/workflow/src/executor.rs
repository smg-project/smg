use async_trait::async_trait;

use crate::types::{StepResult, WorkflowContext, WorkflowData, WorkflowError, WorkflowResult};

/// The work of one workflow step, with its retry rule and what runs after it succeeds or fails.
#[async_trait]
pub trait StepExecutor<D: WorkflowData>: Send + Sync {
    async fn execute(&self, context: &mut WorkflowContext<D>) -> WorkflowResult<StepResult>;

    /// Whether an attempt that failed with this error may be retried; by default every error is.
    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        true
    }

    /// Called when the step succeeds.
    async fn on_success(&self, _context: &WorkflowContext<D>) -> WorkflowResult<()> {
        Ok(())
    }

    /// Called once, when a failed attempt will not be retried.
    async fn on_failure(
        &self,
        _context: &WorkflowContext<D>,
        _error: &WorkflowError,
    ) -> WorkflowResult<()> {
        Ok(())
    }
}

/// A [`StepExecutor`] that runs a closure.
pub struct FunctionStep<D, F>
where
    D: WorkflowData,
    F: Fn(
            &mut WorkflowContext<D>,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = WorkflowResult<StepResult>> + Send + '_>,
        > + Send
        + Sync,
{
    func: F,
    _phantom: std::marker::PhantomData<D>,
}

impl<D, F> FunctionStep<D, F>
where
    D: WorkflowData,
    F: Fn(
            &mut WorkflowContext<D>,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = WorkflowResult<StepResult>> + Send + '_>,
        > + Send
        + Sync,
{
    pub fn new(func: F) -> Self {
        Self {
            func,
            _phantom: std::marker::PhantomData,
        }
    }
}

#[async_trait]
impl<D, F> StepExecutor<D> for FunctionStep<D, F>
where
    D: WorkflowData,
    F: Fn(
            &mut WorkflowContext<D>,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = WorkflowResult<StepResult>> + Send + '_>,
        > + Send
        + Sync,
{
    async fn execute(&self, context: &mut WorkflowContext<D>) -> WorkflowResult<StepResult> {
        (self.func)(context).await
    }
}

#[cfg(test)]
#[path = "../tests/unit/executor/tests.rs"]
mod tests;

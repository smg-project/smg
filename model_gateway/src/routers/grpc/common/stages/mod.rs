//! Ingress stages run on [`RequestContext`], which owns the parsed request; dispatch stages run on
//! [`DispatchContext`], which has no request field.

use async_trait::async_trait;
use axum::response::Response;

use crate::routers::grpc::{
    context::{BuildOutput, DispatchContext, RequestContext},
    spec::ResponseSpec,
};

/// Ingress-phase stage: full access to the parsed request.
#[async_trait]
pub trait PipelineStage: Send + Sync {
    async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response>;

    /// Stage name for logging.
    fn name(&self) -> &'static str;
}

/// Final ingress stage: the last reader of the parsed request.
#[async_trait]
pub trait BuildStage: Send + Sync {
    async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response>;

    fn name(&self) -> &'static str;

    /// Compared against golden literals in the pipeline parity test.
    #[cfg(test)]
    fn signature(&self) -> String;
}

/// Returns `Ok(Some(response))` for an early (streaming) response returned as-is, `Ok(None)` when
/// the final response is stored in `ctx.response`.
#[async_trait]
pub trait ProcessStage: Send + Sync {
    async fn process(
        &self,
        ctx: &mut DispatchContext,
        spec: ResponseSpec,
    ) -> Result<Option<Response>, Response>;

    fn name(&self) -> &'static str;
}

pub(crate) mod cache_partition;
mod client_acquisition;
mod context_length;
mod dispatch_metadata;
pub(crate) mod encode;
mod grouped_dp;
pub(crate) mod helpers;
pub(crate) mod pd_protocol;
mod rate_limit;
pub(crate) mod request_execution;
mod worker_selection;

pub(crate) use client_acquisition::{acquire_clients, mark_failed_engine, note_failed_engines};
pub(crate) use context_length::{
    context_length_exceeded, enforce_context_length, enforce_decisions_context_length,
    enforce_output_budget, selection_context_length, smallest_context_length, ContextRequirements,
};
pub(crate) use dispatch_metadata::prepare_dispatch_metadata;
pub(crate) use encode::EncodeStage;
#[cfg(test)]
pub(crate) use rate_limit::RateLimitOutcome;
pub(crate) use rate_limit::{iteration_charge, RateLimitCell, RateLimitReserveStage};
pub(crate) use request_execution::execute_plan;
#[cfg(any(test, feature = "test-util"))]
pub use worker_selection::SelectionBench;
pub(crate) use worker_selection::{
    encoder_feeds, MovedDecode, RequestAgain, WorkerSelectionMode, WorkerSelectionStage,
    SELECTION_QUEUE_TIMEOUT_ERROR_CODE,
};

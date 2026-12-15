//! Ingress attempts a tenant reservation at most once per logical request using
//! preparation's exact input token count. Retries reuse the plan without repeating ingress.
//! The router supplies one [`RateLimitCell`] per typed request and the pipeline one per
//! Responses iteration (see [`iteration_charge`]). The cell holds the outcome for buffered
//! settlement, streaming handoff or closing an unsettled reservation after failure.

use std::sync::Arc;

use axum::response::Response;
use tracing::warn;
use uuid::Uuid;

pub(crate) use crate::routers::common::rate_limit_cell::{RateLimitCell, RateLimitOutcome};
use crate::{
    middleware::TenantRequestMeta,
    rate_limit::{rejection_response, RateLimitManager},
    routers::grpc::context::{stage_output, RequestContext},
};

/// Each Responses tool-loop iteration is a separate generation for the same tenant.
/// Give it a fresh charge ID. The backend reserves idempotently per ID so retries
/// reuse the reservation, and it may retain the ID after resolution.
pub(crate) fn iteration_charge(meta: &TenantRequestMeta) -> TenantRequestMeta {
    let mut iteration = meta.clone();
    iteration.request_charge_id = Uuid::now_v7();
    iteration
}

/// Skip reservation without a manager (disabled) or a cell (possible in unit tests).
pub(crate) struct RateLimitReserveStage {
    manager: Option<Arc<RateLimitManager>>,
}

impl RateLimitReserveStage {
    pub fn new(manager: Option<Arc<RateLimitManager>>) -> Self {
        Self { manager }
    }

    /// Calling this directly avoids boxing a `PipelineStage` future per request.
    pub(crate) async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let Some(manager) = &self.manager else {
            return Ok(());
        };
        let Some(cell) = ctx.input.rate_limit_cell.as_ref() else {
            return Ok(());
        };

        match cell.peek() {
            Some(RateLimitOutcome::Admitted(_)) => Ok(()),
            // A cached denial is unexpected on the single ingress pass.
            Some(RateLimitOutcome::Denied) => Err(rejection_response(0)),
            None => {
                let Some(tenant_meta) = ctx.input.tenant_request_meta.as_ref() else {
                    // Fail open on missing identity, unexpected after `tenant_resolution`.
                    warn!(
                        function = "RateLimitReserveStage::execute",
                        "tenant_request_meta missing; skipping rate-limit reservation"
                    );
                    return Ok(());
                };
                let prep = stage_output(
                    ctx.state.preparation.as_ref(),
                    "RateLimitReserveStage::execute",
                )?;

                cell.reserve(
                    manager,
                    tenant_meta,
                    &ctx.input.model_id,
                    prep.total_input_token_count() as u32,
                )
                .await
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/stages/rate_limit/iteration_charge_tests.rs"]
mod iteration_charge_tests;

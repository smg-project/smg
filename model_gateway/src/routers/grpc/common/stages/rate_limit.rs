//! Ingress reserves at most once per logical request; retries reuse the plan without repeating
//! ingress.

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

/// The backend reserves idempotently per charge ID, so retries reuse the reservation and it may
/// retain the ID after resolution.
pub(crate) fn iteration_charge(meta: &TenantRequestMeta) -> TenantRequestMeta {
    let mut iteration = meta.clone();
    iteration.request_charge_id = Uuid::now_v7();
    iteration
}

pub(crate) struct RateLimitReserveStage {
    manager: Option<Arc<RateLimitManager>>,
}

impl RateLimitReserveStage {
    pub fn new(manager: Option<Arc<RateLimitManager>>) -> Self {
        Self { manager }
    }

    pub(crate) async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let Some(manager) = &self.manager else {
            return Ok(());
        };
        let Some(cell) = ctx.input.rate_limit_cell.as_ref() else {
            return Ok(());
        };

        match cell.peek() {
            Some(RateLimitOutcome::Admitted(_)) => Ok(()),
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

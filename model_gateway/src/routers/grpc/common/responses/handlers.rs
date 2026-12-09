//! Shared response handlers of the Responses implementation
//!
//! These handlers retrieve and cancel stored responses.

use axum::response::Response;

use super::{background, ResponsesContext};

/// Implementation for POST /v1/responses/{response_id}/cancel
///
/// A background response this gateway runs is stopped and answered as
/// `cancelled`; see [`background::cancel`] for the other cases.
pub(crate) async fn cancel_response_impl(
    ctx: &ResponsesContext,
    tenant: Option<&str>,
    response_id: &str,
) -> Response {
    background::cancel(ctx, tenant, response_id).await
}

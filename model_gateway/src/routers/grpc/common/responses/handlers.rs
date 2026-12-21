use axum::response::Response;

use super::{background, ResponsesContext};

pub(crate) async fn cancel_response_impl(
    ctx: &ResponsesContext,
    tenant: Option<&str>,
    response_id: &str,
) -> Response {
    background::cancel(ctx, tenant, response_id).await
}

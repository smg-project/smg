use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
};

use crate::gemini::{
    context::RequestContext,
    state::{RequestState, StepResult},
};

pub(crate) async fn previous_interaction_loading(
    ctx: &mut RequestContext,
) -> Result<StepResult, Response> {
    // TODO: implement previous interaction loading.

    if ctx.input.original_request.previous_interaction_id.is_some() {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            "previous interaction loading not yet implemented",
        )
            .into_response());
    }

    ctx.state = RequestState::BuildRequest;
    Ok(StepResult::Continue)
}

#[cfg(test)]
#[path = "../../../tests/unit/gemini/steps/previous_interaction_loading/tests.rs"]
mod tests;

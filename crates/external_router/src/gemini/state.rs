use axum::response::Response;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RequestState {
    SelectWorker,
    LoadPreviousInteraction,
    BuildRequest,

    NonStreamRequest,
    ProcessResponse,

    StreamRequestWithTool,
    StreamRequest,
}

pub(crate) enum StepResult {
    /// The driver next runs the step for `ctx.state`; leaving it unchanged repeats this step.
    Continue,
    Response(Response),
}

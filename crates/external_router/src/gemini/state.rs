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
    Continue,
    Response(Response),
}

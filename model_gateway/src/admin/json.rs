//! The JSON body extractor of the control-plane management endpoints: a body the type does not take
//! is refused in the `{"error", "code"}` envelope, not the framework's plain-text 422.

use axum::{
    extract::{
        rejection::{BytesRejection, FailedToBufferBody, JsonRejection},
        FromRequest, OptionalFromRequest, Request,
    },
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use openai_protocol::{
    validated::{broken_gzip_message, gunzipped, with_accept_encoding_identity},
    worker::WorkerErrorResponse,
};
use serde::de::DeserializeOwned;

pub(crate) struct AdminJson<T>(pub T);

impl<S, T> FromRequest<S> for AdminJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let req = gunzipped(req).map_err(unsupported_encoding)?;
        match <Json<T> as FromRequest<S>>::from_request(req, state).await {
            Ok(Json(body)) => Ok(Self(body)),
            Err(rejection) => Err(refuse(rejection)),
        }
    }
}

/// No `Content-Type` header is read as no body, as the framework reads it.
impl<S, T> OptionalFromRequest<S> for AdminJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Option<Self>, Self::Rejection> {
        let req = gunzipped(req).map_err(unsupported_encoding)?;
        match <Json<T> as OptionalFromRequest<S>>::from_request(req, state).await {
            Ok(Some(Json(body))) => Ok(Some(Self(body))),
            Ok(None) => Ok(None),
            Err(rejection) => Err(refuse(rejection)),
        }
    }
}

fn unsupported_encoding(message: String) -> Response {
    with_accept_encoding_identity(refusal(
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "UNSUPPORTED_MEDIA_TYPE",
        message,
    ))
}

/// The status matches the data plane: 413 past the payload limit, 400 for everything the client can
/// fix.
fn refuse(rejection: JsonRejection) -> Response {
    if let Some(message) = broken_gzip_message(&rejection) {
        return refusal(StatusCode::BAD_REQUEST, "BAD_REQUEST", message);
    }
    let (status, code, error) = match rejection {
        JsonRejection::BytesRejection(BytesRejection::FailedToBufferBody(
            FailedToBufferBody::LengthLimitError(_),
        )) => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "PAYLOAD_TOO_LARGE",
            "Request body exceeded the payload limit (max_payload_size)".to_string(),
        ),
        JsonRejection::JsonDataError(e) => (
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
            format!("Invalid JSON data: {e}"),
        ),
        JsonRejection::JsonSyntaxError(e) => (
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
            format!("JSON syntax error: {e}"),
        ),
        JsonRejection::MissingJsonContentType(_) => (
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
            "Missing Content-Type: application/json header".to_string(),
        ),
        other => (
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
            format!("Failed to parse JSON: {other}"),
        ),
    };
    refusal(status, code, error)
}

pub(crate) fn refusal(status: StatusCode, code: &str, error: String) -> Response {
    (
        status,
        Json(WorkerErrorResponse {
            error,
            code: code.to_string(),
        }),
    )
        .into_response()
}

#[cfg(test)]
#[path = "../../tests/unit/admin/json/tests.rs"]
mod tests;

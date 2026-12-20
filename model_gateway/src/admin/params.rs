//! Extractors that refuse a bad query or path in the control plane's `{"error": ..., "code": ...}`
//! envelope, not the framework's plain-text 400.

use axum::{
    extract::{
        rejection::{PathRejection, QueryRejection},
        FromRequestParts, Path, Query,
    },
    http::{request::Parts, StatusCode},
    response::{IntoResponse, Response},
};
use serde::de::DeserializeOwned;

use super::json::refusal;

pub(crate) struct AdminQuery<T>(pub T);

impl<S, T> FromRequestParts<S> for AdminQuery<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Query::<T>::from_request_parts(parts, state).await {
            Ok(Query(value)) => Ok(Self(value)),
            Err(err) => Err(refuse_query(&err)),
        }
    }
}

pub(crate) struct AdminPath<T>(pub T);

impl<S, T> FromRequestParts<S> for AdminPath<T>
where
    T: DeserializeOwned + Send,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, state: &S) -> Result<Self, Self::Rejection> {
        match Path::<T>::from_request_parts(parts, state).await {
            Ok(Path(value)) => Ok(Self(value)),
            Err(err) => Err(refuse_path(err)),
        }
    }
}

fn refuse_query(err: &QueryRejection) -> Response {
    refusal(StatusCode::BAD_REQUEST, "BAD_REQUEST", err.body_text())
}

/// A path rejection that is not a 400 comes from the route itself, not the client, so it keeps the
/// framework's answer (a 500).
fn refuse_path(err: PathRejection) -> Response {
    if err.status() == StatusCode::BAD_REQUEST {
        refusal(StatusCode::BAD_REQUEST, "BAD_REQUEST", err.body_text())
    } else {
        err.into_response()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/admin/params/tests.rs"]
mod tests;

use axum::{
    http::{header::LOCATION, StatusCode},
    routing::get,
    Json, Router,
};
use serde_json::json;
use tokio::net::TcpListener;

use super::probe_models_owned_by;
use crate::server::{http_client, worker_client_builder};

#[tokio::test]
async fn probe_models_owned_by_accepts_nvidia_as_local() {
    async fn models() -> Json<serde_json::Value> {
        Json(json!({
            "data": [{
                "id": "test-model",
                "object": "model",
                "owned_by": "nvidia"
            }],
            "object": "list"
        }))
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only mock /v1/models server; handle is aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, Router::new().route("/v1/models", get(models)))
            .await
            .unwrap();
    });

    let owned_by = probe_models_owned_by(&format!("http://{addr}"), 5, &http_client(), None)
        .await
        .unwrap();
    server.abort();

    assert_eq!(owned_by, "nvidia");
}

/// A `/v1/models` route that answers every request with `status`, a
/// `Location` and a list a local backend would serve.
async fn models_route_answering(status: StatusCode) -> String {
    let app = Router::new().fallback(move || async move {
        (
            status,
            [(LOCATION, "/elsewhere")],
            Json(json!({ "data": [{ "id": "test-model", "owned_by": "vllm" }] })),
        )
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "the server lives for the duration of the case"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

/// A worker client follows no redirect, so a redirect answer of the models
/// route lists no model: the probe reads no owner from its body, and reads
/// the owner from the same body under a 2xx.
#[tokio::test]
async fn a_redirect_answer_of_the_models_route_names_no_owner() {
    let client = worker_client_builder().build().unwrap();
    let redirecting = models_route_answering(StatusCode::TEMPORARY_REDIRECT).await;
    let listing = models_route_answering(StatusCode::OK).await;

    assert_eq!(
        probe_models_owned_by(&redirecting, 5, &client, None).await,
        None
    );
    assert_eq!(
        probe_models_owned_by(&listing, 5, &client, None)
            .await
            .as_deref(),
        Some("vllm")
    );
}

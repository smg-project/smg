use axum::{
    body::Body,
    extract::Request,
    response::Response,
    routing::{post, MethodRouter},
};
use bytes::Bytes;

pub(crate) const ECHO_PATH: &str = "/echo";

pub(crate) fn echo_route() -> MethodRouter {
    post(|body: Bytes| async move { body })
}

pub(crate) fn echo_request(body: Body) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(ECHO_PATH)
        .body(body)
        .unwrap()
}

pub(crate) async fn json_of(response: Response) -> serde_json::Value {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    serde_json::from_slice(&bytes).expect("a JSON body")
}

pub(crate) async fn text_of(response: Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response body");
    String::from_utf8(bytes.to_vec()).expect("a UTF-8 body")
}

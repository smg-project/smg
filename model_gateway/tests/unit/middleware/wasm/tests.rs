use std::{io, sync::Arc, time::Duration};

use axum::{
    body::{Body, Bytes},
    extract::{FromRequest, Request},
    http::{header, HeaderMap, StatusCode},
    response::Response,
};
use openai_protocol::validated::{ValidatedJson, ValueBody};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use super::{
    super::request_start::RequestStarted, apply_modify, frame_body, frame_decoded, is_streaming,
    rebuild_response, run_request_hook, run_response_hook, RequestHook,
};
use crate::wasm::{
    module::{MiddlewareAttachPoint, WasmModule, WasmModuleAttachPoint, WasmModuleMeta},
    module_manager::WasmModuleManager,
    spec::smg::gateway::middleware_types::{Header, ModifyAction},
    WasmRuntimeConfig,
};

/// A request extension the hook must carry across its reconstruction.
#[derive(Clone, Debug, PartialEq)]
struct Marker(&'static str);

/// A manager with one module at both middleware hooks whose component is
/// valid but exports nothing, so running it yields no action: the hooks
/// walk their whole path (list, take apart, read, run, put back
/// together) with no module changing the message.
fn manager_with_an_inert_module() -> WasmModuleManager {
    manager_with_an_inert_module_under(WasmRuntimeConfig::default())
}

/// [`manager_with_an_inert_module`] under `config` (a small body cap, say).
fn manager_with_an_inert_module_under(config: WasmRuntimeConfig) -> WasmModuleManager {
    use wasm_encoder::{Component, Module, ModuleSection, TypeSection};
    let mut module = Module::new();
    module.section(&TypeSection::new());
    let mut component = Component::new();
    component.section(&ModuleSection(&module));
    let bytes = component.as_slice().to_vec();
    let manager = WasmModuleManager::new(config);
    manager
        .register_module_internal(WasmModule {
            module_uuid: Uuid::now_v7(),
            module_meta: WasmModuleMeta {
                name: "inert".to_string(),
                file_path: String::new(),
                sha256_hash: [0; 32],
                size_bytes: bytes.len() as u64,
                created_at: 0,
                last_accessed_at: 0,
                access_count: 0,
                attach_points: vec![
                    WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnRequest),
                    WasmModuleAttachPoint::Middleware(MiddlewareAttachPoint::OnResponse),
                ],
                wasm_bytes: Arc::new(bytes),
            },
        })
        .expect("the inert module registers");
    manager
}

async fn body_of(body: Body) -> Vec<u8> {
    axum::body::to_bytes(body, usize::MAX)
        .await
        .expect("the body reads")
        .to_vec()
}

/// The request hook puts a request back together with its extensions,
/// method, uri, headers and body when no module changes it.
#[tokio::test]
async fn the_request_hook_keeps_the_requests_extensions_and_parts() {
    let manager = manager_with_an_inert_module();
    let mut request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions?x=1")
        .header("x-kept", "yes")
        .body(Body::from("{\"k\":1}"))
        .expect("a request");
    request.extensions_mut().insert(Marker("kept"));

    let RequestHook::Run(request) = run_request_hook(&manager, request, "req-1", usize::MAX).await
    else {
        panic!("the request runs");
    };
    assert_eq!(manager.get_metrics().0, 1, "the module ran once");
    assert_eq!(request.extensions().get::<Marker>(), Some(&Marker("kept")));
    assert_eq!(request.method(), "POST");
    assert_eq!(request.uri(), "/v1/chat/completions?x=1");
    assert_eq!(
        request.headers().get("x-kept").map(|v| v.as_bytes()),
        Some(&b"yes"[..])
    );
    assert_eq!(body_of(request.into_body()).await, b"{\"k\":1}");
}

/// A manager without a module at the request hook passes the request on
/// as it is.
#[tokio::test]
async fn the_request_hook_passes_a_request_through_an_empty_hook() {
    let manager = WasmModuleManager::with_default_config();
    let request = Request::builder()
        .uri("/v1/models")
        .body(Body::from("body"))
        .expect("a request");
    let RequestHook::Run(request) = run_request_hook(&manager, request, "req-2", usize::MAX).await
    else {
        panic!("the request runs");
    };
    assert_eq!(request.uri(), "/v1/models");
    assert_eq!(body_of(request.into_body()).await, b"body");
}

/// The request hook reads its body through the measure of the body
/// layer: with a module loaded, a body that comes in two parts with a
/// pause before each leaves the two pauses in the request's stamp at the
/// hook's read, and the route's read of the body the hook hands on adds
/// nothing to it. A hook without a module reads no body and writes
/// nothing.
#[tokio::test(start_paused = true)]
async fn the_request_hook_measures_the_upload_wait_at_its_own_read() {
    const PAUSE: Duration = Duration::from_secs(2);
    const WAIT: Duration = Duration::from_secs(100);
    let post = || {
        let parts = futures::StreamExt::then(
            futures::stream::iter(["{\"k\"", ":1}"]),
            |part| async move {
                tokio::time::sleep(PAUSE).await;
                Ok::<_, std::convert::Infallible>(part)
            },
        );
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .body(Body::from_stream(parts))
            .expect("a request")
    };

    let hooked = manager_with_an_inert_module();
    let left = RequestStarted::now()
        .scope(async {
            let RequestHook::Run(request) =
                run_request_hook(&hooked, post(), "req-1", usize::MAX).await
            else {
                panic!("the request runs");
            };
            // What runs behind the hook (authentication, the wait for an
            // admission permit), then the route's reader.
            tokio::time::advance(PAUSE).await;
            body_of(request.into_body()).await;
            RequestStarted::carried()
                .expect("the request's stamp")
                .less_upload_wait(WAIT)
        })
        .await;
    assert_eq!(
        left,
        WAIT - 2 * PAUSE,
        "the upload wait is the two pauses of the hook's read"
    );

    let unhooked = WasmModuleManager::with_default_config();
    let left = RequestStarted::now()
        .scope(async {
            let RequestHook::Run(_) =
                run_request_hook(&unhooked, post(), "req-2", usize::MAX).await
            else {
                panic!("the request runs");
            };
            RequestStarted::carried()
                .expect("the request's stamp")
                .less_upload_wait(WAIT)
        })
        .await;
    assert_eq!(left, WAIT, "a hook without a module read no body");
}

/// A streaming response passes the response hook untouched, and no
/// module runs: an event stream, newline-delimited JSON, or a chunked
/// transfer.
#[tokio::test]
async fn the_response_hook_leaves_a_streaming_response_alone() {
    let manager = manager_with_an_inert_module();
    for (name, value) in [
        (header::CONTENT_TYPE, "text/event-stream"),
        (header::CONTENT_TYPE, "application/x-ndjson"),
        (header::TRANSFER_ENCODING, "chunked"),
    ] {
        let response = Response::builder()
            .status(StatusCode::OK)
            .header(name.clone(), value)
            .header("x-stream", "1")
            .body(Body::from("data: x\n\n"))
            .expect("a response");
        let response = run_response_hook(&manager, response).await;
        assert_eq!(manager.get_metrics().0, 0, "{value}: no module ran");
        assert_eq!(response.status(), StatusCode::OK, "{value}");
        assert_eq!(
            response.headers().get(&name).map(|v| v.as_bytes()),
            Some(value.as_bytes()),
            "{value}"
        );
        assert_eq!(
            response.headers().get("x-stream").map(|v| v.as_bytes()),
            Some(&b"1"[..])
        );
        assert_eq!(
            body_of(response.into_body()).await,
            b"data: x\n\n",
            "{value}"
        );
    }
}

/// A body of `len` bytes with no length ahead of it, as a relayed stream
/// carries.
fn unsized_body(len: usize) -> Body {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(1);
    tx.try_send(Ok(Bytes::from(vec![b'x'; len])))
        .expect("the channel takes one item");
    drop(tx);
    Body::from_stream(ReceiverStream::new(rx))
}

/// An event stream passes the response hook untouched however its media
/// type is spelled. A relayed stream carries no length and no transfer
/// encoding: one the hook does not know by its type is read into memory,
/// and over the cap it is answered with the hook's own error.
#[tokio::test]
async fn the_response_hook_leaves_an_event_stream_alone_however_its_type_is_spelled() {
    let manager = manager_with_an_inert_module_under(small_cap());
    for value in ["Text/Event-Stream", "TEXT/EVENT-STREAM; charset=utf-8"] {
        let response = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, value)
            .body(unsized_body(2048))
            .expect("a response");
        let response = run_response_hook(&manager, response).await;
        assert_eq!(manager.get_metrics().0, 0, "{value}: no module ran");
        assert_eq!(response.status(), StatusCode::OK, "{value}");
        assert_eq!(body_of(response.into_body()).await.len(), 2048, "{value}");
    }
}

/// A plain response is read and put back together with its status,
/// headers and body when no module changes it.
#[tokio::test]
async fn the_response_hook_rebuilds_a_plain_response_unchanged() {
    let manager = manager_with_an_inert_module();
    let response = Response::builder()
        .status(StatusCode::CREATED)
        .header(header::CONTENT_TYPE, "application/json")
        .header("x-kept", "yes")
        .body(Body::from("{\"ok\":true}"))
        .expect("a response");
    let response = run_response_hook(&manager, response).await;
    assert_eq!(manager.get_metrics().0, 1, "the module ran once");
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(
        response.headers().get("x-kept").map(|v| v.as_bytes()),
        Some(&b"yes"[..])
    );
    assert_eq!(body_of(response.into_body()).await, b"{\"ok\":true}");
}

/// The streaming check reads the content type and the transfer encoding.
#[test]
fn a_response_streams_by_its_content_type_or_transfer_encoding() {
    let with = |name: header::HeaderName, value: &str| {
        Response::builder()
            .header(name, value)
            .body(Body::empty())
            .expect("a response")
    };
    assert!(is_streaming(&with(
        header::CONTENT_TYPE,
        "text/event-stream; charset=utf-8"
    )));
    assert!(is_streaming(&with(
        header::CONTENT_TYPE,
        "application/x-ndjson"
    )));
    assert!(is_streaming(&with(header::TRANSFER_ENCODING, "chunked")));
    assert!(!is_streaming(&with(
        header::CONTENT_TYPE,
        "application/json"
    )));
    assert!(!is_streaming(&Response::new(Body::empty())));
}

/// The status, the `X-SMG-Error-Code` header and the JSON body of
/// `response`.
async fn envelope_of(response: Response) -> (StatusCode, String, serde_json::Value) {
    let status = response.status();
    let code = response
        .headers()
        .get("x-smg-error-code")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let body: serde_json::Value =
        serde_json::from_slice(&body_of(response.into_body()).await).expect("a JSON body");
    (status, code, body)
}

fn unreadable_body() -> Body {
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(1);
    tx.try_send(Err(io::Error::other("the stream broke")))
        .expect("the channel takes one item");
    drop(tx);
    Body::from_stream(ReceiverStream::new(rx))
}

/// A request body that cannot be read answers in the gateway's error
/// envelope, not a bare text under `error`: a 400 with the code
/// `wasm_request_body_unreadable` and the envelope's `type`.
#[tokio::test]
async fn the_request_hook_answers_an_unreadable_body_with_the_error_envelope() {
    let manager = manager_with_an_inert_module();
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .body(unreadable_body())
        .expect("a request");
    let RequestHook::Answer(response) =
        run_request_hook(&manager, request, "req-1", usize::MAX).await
    else {
        panic!("an unreadable body is answered, not forwarded");
    };
    let (status, code, body) = envelope_of(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(code, "wasm_request_body_unreadable");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "wasm_request_body_unreadable");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.starts_with("Failed to read request body")),
        "{body}"
    );
}

/// A response body that cannot be read answers in the gateway's error
/// envelope: a 500 with the code `wasm_response_body_unreadable` and the
/// envelope's `type`.
#[tokio::test]
async fn the_response_hook_answers_an_unreadable_body_with_the_error_envelope() {
    let manager = manager_with_an_inert_module();
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(unreadable_body())
        .expect("a response");
    let response = run_response_hook(&manager, response).await;
    let (status, code, body) = envelope_of(response).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(code, "wasm_response_body_unreadable");
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "wasm_response_body_unreadable");
    assert_eq!(body["error"]["message"], "Failed to read response body");
}

fn small_cap() -> WasmRuntimeConfig {
    WasmRuntimeConfig {
        max_body_size: 1024,
        ..WasmRuntimeConfig::default()
    }
}

/// A request body over a limit (the edge limit or the WASM cap) is the
/// gateway's 413 `request_body_too_large`, not a read failure.
#[tokio::test]
async fn the_request_hook_answers_a_body_over_the_cap_with_the_gateways_413() {
    let manager = manager_with_an_inert_module_under(small_cap());
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .body(Body::from(vec![b'x'; 4096]))
        .expect("a request");
    let RequestHook::Answer(response) =
        run_request_hook(&manager, request, "req-2", usize::MAX).await
    else {
        panic!("a body over the cap is answered, not forwarded");
    };
    let (status, code, body) = envelope_of(response).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(code, "request_body_too_large");
    assert_eq!(body["error"]["code"], "request_body_too_large");
}

/// A body the hook forwards is framed as it is now: the length is the
/// body's, not the one the upstream declared for the body a module
/// replaced; a transfer encoding no longer applies to a body held whole;
/// the content encoding is not the framing's to touch.
#[test]
fn a_forwarded_body_is_framed_as_it_is_now() {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_LENGTH, "5".parse().unwrap());
    headers.insert(header::TRANSFER_ENCODING, "chunked".parse().unwrap());
    frame_body(&mut headers, 12, true);
    assert_eq!(headers[header::CONTENT_LENGTH], "12");
    assert!(headers.get(header::TRANSFER_ENCODING).is_none());

    let mut kept = HeaderMap::new();
    kept.insert(header::CONTENT_ENCODING, "gzip".parse().unwrap());
    frame_body(&mut kept, 7, false);
    assert_eq!(kept[header::CONTENT_LENGTH], "7");
    assert_eq!(kept[header::CONTENT_ENCODING], "gzip");

    let mut head = HeaderMap::new();
    head.insert(header::CONTENT_LENGTH, "5".parse().unwrap());
    frame_body(&mut head, 0, false);
    assert_eq!(
        head[header::CONTENT_LENGTH],
        "5",
        "a HEAD answer keeps the entity's length"
    );
    let mut bodiless = HeaderMap::new();
    frame_body(&mut bodiless, 0, false);
    assert!(bodiless.get(header::CONTENT_LENGTH).is_none());
    let mut emptied = HeaderMap::new();
    emptied.insert(header::CONTENT_LENGTH, "5".parse().unwrap());
    frame_body(&mut emptied, 0, true);
    assert_eq!(
        emptied[header::CONTENT_LENGTH],
        "0",
        "a body a module emptied is framed empty"
    );
}

fn modify(body: Option<&[u8]>, set: &[(&str, &str)]) -> ModifyAction {
    ModifyAction {
        status: None,
        headers_set: set
            .iter()
            .map(|(name, value)| Header {
                name: (*name).to_string(),
                value: (*value).to_string(),
            })
            .collect(),
        headers_add: vec![],
        headers_remove: vec![],
        body_replace: body.map(<[u8]>::to_vec),
    }
}

/// A module's replacement carries its own encoding: the one declared for
/// the body it replaces goes, a declaration the module makes alongside
/// its replacement stays, and a body left in place keeps its encoding.
#[test]
fn a_modules_replacement_carries_its_own_encoding() {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_ENCODING, "gzip".parse().unwrap());
    let mut body = b"gzipped upstream".to_vec();
    assert!(apply_modify(
        &mut headers,
        &mut body,
        modify(Some(b"plain".as_slice()), &[])
    ));
    assert!(headers.get(header::CONTENT_ENCODING).is_none());
    assert_eq!(body, b"plain");

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_ENCODING, "br".parse().unwrap());
    let mut body = b"brotli upstream".to_vec();
    let encoded = modify(
        Some(b"\x1f\x8b gzipped by the module".as_slice()),
        &[("content-encoding", "gzip")],
    );
    assert!(apply_modify(&mut headers, &mut body, encoded));
    assert_eq!(headers[header::CONTENT_ENCODING], "gzip");
    assert_eq!(body, b"\x1f\x8b gzipped by the module");

    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_ENCODING, "gzip".parse().unwrap());
    let mut body = b"left in place".to_vec();
    assert!(!apply_modify(
        &mut headers,
        &mut body,
        modify(None, &[("x-seen", "1")])
    ));
    assert_eq!(headers[header::CONTENT_ENCODING], "gzip");
    assert_eq!(headers["x-seen"], "1");
    assert_eq!(body, b"left in place");
}

/// A rejection is rebuilt from the response's parts too: the status is
/// the module's, the body is framed, and the extensions stay.
#[test]
fn a_rejection_keeps_the_responses_extensions() {
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_LENGTH, "40")
        .body(Body::empty())
        .expect("a response");
    response.extensions_mut().insert(Marker("permit"));
    let (parts, _) = response.into_parts();
    let headers = parts.headers.clone();
    let rejected = rebuild_response(parts, StatusCode::FORBIDDEN, headers, b"no".to_vec(), true);
    assert_eq!(rejected.status(), StatusCode::FORBIDDEN);
    assert_eq!(rejected.headers()[header::CONTENT_LENGTH], "2");
    assert_eq!(
        rejected.extensions().get::<Marker>(),
        Some(&Marker("permit"))
    );
}

/// The response the hook rebuilds declares the body it carries, whatever
/// the upstream declared for the body before the modules ran, and keeps
/// the extensions the layers inside handed the edge.
#[tokio::test]
async fn the_response_hook_frames_the_body_it_forwards_and_keeps_the_extensions() {
    let manager = manager_with_an_inert_module();
    let payload = b"twenty bytes of body".to_vec();
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, "3")
        .body(Body::from(payload.clone()))
        .expect("a response");
    response.extensions_mut().insert(Marker("permit"));
    let response = run_response_hook(&manager, response).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_LENGTH],
        payload.len().to_string()
    );
    assert_eq!(
        response.extensions().get::<Marker>(),
        Some(&Marker("permit"))
    );
    assert_eq!(body_of(response.into_body()).await, payload);
}

/// The request the hook forwards declares the body it carries, not the
/// length the client declared for the body before the modules ran.
#[tokio::test]
async fn the_request_hook_frames_the_body_it_forwards() {
    let manager = manager_with_an_inert_module();
    let payload = b"{\"model\":\"m\"}".to_vec();
    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_LENGTH, "3")
        .body(Body::from(payload.clone()))
        .expect("a request");
    let RequestHook::Run(request) = run_request_hook(&manager, request, "req", usize::MAX).await
    else {
        panic!("the hook forwards the request");
    };
    assert_eq!(
        request.headers()[header::CONTENT_LENGTH],
        payload.len().to_string()
    );
    assert_eq!(body_of(request.into_body()).await, payload);
}

/// A response that declares a length over the cap passes through the hook
/// untouched, as a streaming response does.
#[tokio::test]
async fn the_response_hook_passes_a_declared_body_over_the_cap_through() {
    let manager = manager_with_an_inert_module_under(small_cap());
    let payload = vec![b'y'; 4096];
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, payload.len())
        .body(Body::from(payload.clone()))
        .expect("a response");
    let response = run_response_hook(&manager, response).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_of(response.into_body()).await, payload);
}

/// A response whose body is already in memory, over the cap, passes
/// through as a declared one does though it declares no length: a typed
/// JSON response carries none before it is written out.
#[tokio::test]
async fn the_response_hook_passes_an_in_memory_body_over_the_cap_through() {
    let manager = manager_with_an_inert_module_under(small_cap());
    let payload = vec![b'y'; 4096];
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.clone()))
        .expect("a response");
    assert!(response.headers().get(header::CONTENT_LENGTH).is_none());
    let response = run_response_hook(&manager, response).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(body_of(response.into_body()).await, payload);
}

/// A response over the cap whose size is not known before the read (a
/// stream) cannot be relayed once read: its refusal carries its own code,
/// not the unreadable one.
#[tokio::test]
async fn the_response_hook_names_a_streamed_body_over_the_cap() {
    let manager = manager_with_an_inert_module_under(small_cap());
    let (tx, rx) = mpsc::channel::<Result<Bytes, io::Error>>(4);
    for _ in 0..3 {
        tx.try_send(Ok(Bytes::from(vec![b'z'; 1024])))
            .expect("the channel takes the chunks");
    }
    drop(tx);
    let response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .expect("a response");
    let response = run_response_hook(&manager, response).await;
    let (status, code, body) = envelope_of(response).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(code, "wasm_response_body_too_large");
    assert_eq!(body["error"]["code"], "wasm_response_body_too_large");
}

/// A chat request as JSON.
const CHAT: &[u8] = br#"{"model":"mock-model","messages":[{"role":"user","content":"hi"}]}"#;

/// [`CHAT`] as a gzip stream (`gzip -9n`).
const CHAT_GZIP: &[u8] = &[
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0xca, 0xcd, 0x4f, 0x49,
    0xcd, 0x51, 0xb2, 0x52, 0xca, 0xcd, 0x4f, 0xce, 0xd6, 0x85, 0x70, 0x74, 0x94, 0x72, 0x53, 0x8b,
    0x8b, 0x13, 0xd3, 0x53, 0x8b, 0x95, 0xac, 0xa2, 0xab, 0x95, 0x8a, 0xf2, 0x73, 0x52, 0x95, 0xac,
    0x94, 0x4a, 0x8b, 0x53, 0x8b, 0x94, 0x74, 0x94, 0x92, 0xf3, 0xf3, 0x4a, 0x52, 0xf3, 0x4a, 0x94,
    0xac, 0x94, 0x32, 0x32, 0x95, 0x6a, 0x63, 0x6b, 0x01, 0x89, 0xf0, 0x71, 0x20, 0x42, 0x00, 0x00,
    0x00,
];

/// A JSON POST of `body` under the `Content-Encoding` `coding`.
fn encoded(coding: &str, body: Vec<u8>) -> Request {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, coding)
        .header(header::CONTENT_LENGTH, body.len())
        .body(Body::from(body))
        .expect("a request")
}

/// With a module attached, a body under `gzip` alone is decoded ahead of
/// the modules: the buffer each is shown, which is the buffer that goes on,
/// holds the decoded JSON, and the request names no `Content-Encoding` and
/// the decoded length, so a module judges the bytes the handler reads. A
/// body under a coding the gateway does not decode goes on as it came.
#[tokio::test]
async fn the_request_hook_decodes_a_gzip_body_ahead_of_the_modules() {
    let manager = manager_with_an_inert_module();
    let request = encoded("gzip", CHAT_GZIP.to_vec());
    let RequestHook::Run(request) = run_request_hook(&manager, request, "req", usize::MAX).await
    else {
        panic!("the hook forwards the request");
    };
    assert!(!request.headers().contains_key(header::CONTENT_ENCODING));
    assert_eq!(
        request.headers()[header::CONTENT_LENGTH],
        CHAT.len().to_string()
    );
    assert_eq!(body_of(request.into_body()).await, CHAT);

    let request = encoded("br", CHAT_GZIP.to_vec());
    let RequestHook::Run(request) = run_request_hook(&manager, request, "req", usize::MAX).await
    else {
        panic!("the hook forwards the request");
    };
    assert_eq!(request.headers()[header::CONTENT_ENCODING], "br");
    assert_eq!(body_of(request.into_body()).await, CHAT_GZIP);
}

/// A chat request whose one message is 1.5 MiB of the letter `a`, as a gzip
/// stream (`gzip -9n`): 1,616 bytes on the wire, a run of 1,523 zero bytes
/// between a head and a tail, that decode to 1,572,928.
fn chat_of_one_long_run_gzip() -> Vec<u8> {
    const HEAD: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xed, 0xc7, 0xb1, 0x0d, 0xc2,
        0x30, 0x00, 0x04, 0xc0, 0x5d, 0xbe, 0x0e, 0x0b, 0x78, 0x15, 0x44, 0x11, 0x05, 0x8b, 0x82,
        0x38, 0x96, 0xe2, 0x50, 0x45, 0xd9, 0x9d, 0x82, 0x19, 0xe8, 0xee, 0xba, 0x3b, 0xd3, 0xfa,
        0xb3, 0xae, 0x29, 0x69, 0x7d, 0x79, 0xdf, 0x7e, 0x99, 0xd2, 0xea, 0x18, 0xf3, 0xab, 0x8e,
        0x94, 0xfb, 0x99, 0xbd, 0xaf, 0x35, 0x25, 0x9f, 0x51, 0xf7, 0x4c, 0x59, 0xfa, 0x76, 0xd4,
        0xed, 0x48, 0xc9, 0x0c,
    ];
    const TAIL: &[u8] = &[
        0xf0, 0x67, 0xb9, 0x1e, 0xd7, 0x17, 0xd8, 0xf3, 0x1e, 0x91, 0x40, 0x00, 0x18, 0x00,
    ];
    let mut wire = HEAD.to_vec();
    wire.resize(HEAD.len() + 1523, 0);
    wire.extend_from_slice(TAIL);
    wire
}

/// A body under `gzip` that the decode refuses reads the same status, code
/// and message with a module attached, where the hook's read of it fails,
/// as without one, where the JSON extractor's read fails: a body that is no
/// gzip stream, a stream cut short, one past the bound on members, and one
/// that decodes past the bound on its ratio, so no module is shown decoded
/// what the handler's read refuses.
#[tokio::test]
async fn a_broken_gzip_body_reads_the_same_answer_with_a_module_as_without() {
    let manager = manager_with_an_inert_module();
    // An empty gzip member (`gzip -9n` of nothing).
    let empty: &[u8] = &[
        0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0x02, 0x03, 0x03, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let cut = CHAT_GZIP[..CHAT_GZIP.len() - 9].to_vec();
    let mut members = CHAT_GZIP.to_vec();
    members.extend(empty.repeat(64));
    const BROKEN: &str = "not a valid gzip stream";
    for (what, says, body) in [
        ("no gzip stream", BROKEN, CHAT.to_vec()),
        ("a stream cut short", BROKEN, cut),
        ("past the bound on members", BROKEN, members),
        (
            "past the bound on the ratio",
            "it decodes to more than 200 times its size",
            chat_of_one_long_run_gzip(),
        ),
    ] {
        let request = encoded("gzip", body.clone());
        let unhooked = match ValidatedJson::<ValueBody>::from_request(request, &()).await {
            Ok(_) => panic!("{what}: the extractor reads the body"),
            Err(response) => envelope_of(response).await,
        };
        let request = encoded("gzip", body);
        let RequestHook::Answer(response) =
            run_request_hook(&manager, request, "req", usize::MAX).await
        else {
            panic!("{what}: the hook forwards the request");
        };
        let hooked = envelope_of(response).await;
        assert_eq!(hooked.0, StatusCode::BAD_REQUEST, "{what}");
        assert_eq!(hooked.0, unhooked.0, "{what}");
        for field in ["code", "message"] {
            assert_eq!(
                hooked.2["error"][field], unhooked.2["error"][field],
                "{what}"
            );
        }
        let message = hooked.2["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains(says), "{what}: {message}");
    }
}

/// A chat request whose one message repeats one sentence 200 times, as a
/// gzip stream (`gzip -9n`): 151 bytes on the wire that decode to 8,863.
const LONG_CHAT_GZIP: &[u8] = &[
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xed, 0xca, 0xcb, 0x0d, 0xc2, 0x30,
    0x10, 0x84, 0xe1, 0x56, 0x56, 0x3e, 0x43, 0x03, 0x69, 0x05, 0x71, 0x08, 0xce, 0x12, 0x20, 0xb6,
    0x17, 0x6c, 0x87, 0x57, 0x94, 0xde, 0x31, 0xa2, 0x0c, 0xfe, 0xd3, 0x68, 0x66, 0xbe, 0xc5, 0x45,
    0x1b, 0x34, 0xb8, 0xae, 0xa5, 0x9f, 0xb6, 0xbf, 0xb2, 0x71, 0x51, 0x4b, 0xe9, 0x47, 0x2d, 0xae,
    0xdb, 0x2d, 0x2e, 0x5b, 0xd0, 0x06, 0xe6, 0xa2, 0xb9, 0x5d, 0xde, 0x52, 0xd5, 0x54, 0xdb, 0x50,
    0x4f, 0x2a, 0xb7, 0xf9, 0xec, 0x27, 0x39, 0x64, 0x7b, 0x24, 0x39, 0xda, 0x53, 0x2e, 0x73, 0xbc,
    0x16, 0xb1, 0xbb, 0x66, 0xf9, 0xde, 0xa1, 0x7f, 0xbf, 0x64, 0xb0, 0x51, 0xb0, 0x58, 0x2c, 0x16,
    0x8b, 0xc5, 0x62, 0xb1, 0x58, 0x2c, 0x16, 0x8b, 0xc5, 0x62, 0xb1, 0x58, 0x2c, 0x16, 0x8b, 0xc5,
    0x62, 0xb1, 0x58, 0x2c, 0x16, 0x8b, 0xc5, 0x62, 0xb1, 0x7f, 0x67, 0xdd, 0xba, 0x5f, 0x3f, 0x50,
    0x53, 0x19, 0x46, 0x9f, 0x22, 0x00, 0x00,
];

/// `request` as the edge hands it on under a payload limit of `limit`: it
/// carries the limit an extractor reads its body under.
async fn under_the_payload_limit(limit: usize, request: Request) -> Request {
    let edge = tower::ServiceBuilder::new()
        .layer(axum::extract::DefaultBodyLimit::max(limit))
        .service_fn(|request: Request| async move { Ok::<_, std::convert::Infallible>(request) });
    tower::ServiceExt::oneshot(edge, request)
        .await
        .expect("the edge hands the request on")
}

/// With a module attached, what a gzip body decodes to is held to the
/// payload limit, which the edge counts the wire against: under a limit
/// below the manager's cap, a body whose wire is within the limit and that
/// decodes past it reads the 413 the JSON extractor answers without a
/// module, in its code and message, from the hook's own read, so no module
/// is shown a body the handler's read refuses: the count of module runs
/// stays where it stood. Under a limit that holds what it decodes to, the
/// same request goes on and the module runs.
#[tokio::test]
async fn a_gzip_body_that_decodes_past_the_payload_limit_is_the_413_ahead_of_the_modules() {
    const LIMIT: usize = 4096;
    let manager = manager_with_an_inert_module();
    let request = encoded("gzip", LONG_CHAT_GZIP.to_vec());
    let RequestHook::Run(request) = run_request_hook(&manager, request, "req", usize::MAX).await
    else {
        panic!("the hook forwards a body within every limit");
    };
    assert_eq!(manager.get_metrics().0, 1, "the module ran once");
    let decoded = body_of(request.into_body()).await.len();
    assert!(LONG_CHAT_GZIP.len() <= LIMIT && LIMIT < decoded);
    assert!(decoded <= manager.get_max_body_size());

    let request = under_the_payload_limit(LIMIT, encoded("gzip", LONG_CHAT_GZIP.to_vec())).await;
    let unhooked = match ValidatedJson::<ValueBody>::from_request(request, &()).await {
        Ok(_) => panic!("the extractor reads a body past its limit"),
        Err(response) => envelope_of(response).await,
    };
    let request = encoded("gzip", LONG_CHAT_GZIP.to_vec());
    let RequestHook::Answer(response) = run_request_hook(&manager, request, "req", LIMIT).await
    else {
        panic!("the modules are shown a body past the payload limit");
    };
    assert_eq!(manager.get_metrics().0, 1, "no module ran before the 413");
    let hooked = envelope_of(response).await;
    assert_eq!(hooked.0, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(hooked.2["error"]["code"], "request_body_too_large");
    assert_eq!(hooked.0, unhooked.0);
    for field in ["code", "message"] {
        assert_eq!(hooked.2["error"][field], unhooked.2["error"][field]);
    }
}

/// With a module attached, a request that names `gzip` and holds no byte
/// goes on, as it does without a module, where a route that reads no body
/// answers it: a wire of no byte is a body of no byte, whether the body
/// says its end before it is read or only yields no frame, and the request
/// that goes on declares no length. On a JSON route a body of zero bytes
/// under `gzip` reads the same 400 with a module as without: the answer of
/// an empty plain body.
#[tokio::test]
async fn a_request_that_names_gzip_and_holds_no_byte_goes_through_the_hook() {
    let manager = manager_with_an_inert_module();
    let no_frame = Body::from_stream(tokio_stream::empty::<Result<Vec<u8>, io::Error>>());
    for (what, body) in [
        ("a body at its end", Body::empty()),
        ("a body of no frame", no_frame),
    ] {
        let request = Request::builder()
            .method("GET")
            .uri("/v1/responses/resp_1")
            .header(header::CONTENT_ENCODING, "gzip")
            .body(body)
            .expect("a request");
        let RequestHook::Run(request) =
            run_request_hook(&manager, request, "req", usize::MAX).await
        else {
            panic!("{what}: the hook answers the request");
        };
        assert!(
            !request.headers().contains_key(header::CONTENT_LENGTH),
            "{what}"
        );
        assert!(body_of(request.into_body()).await.is_empty(), "{what}");
    }

    let request = encoded("gzip", Vec::new());
    let unhooked = match ValidatedJson::<ValueBody>::from_request(request, &()).await {
        Ok(_) => panic!("the extractor reads an empty body"),
        Err(response) => envelope_of(response).await,
    };
    let request = encoded("gzip", Vec::new());
    let RequestHook::Run(request) = run_request_hook(&manager, request, "req", usize::MAX).await
    else {
        panic!("the hook answers a JSON request of zero bytes");
    };
    let hooked = match ValidatedJson::<ValueBody>::from_request(request, &()).await {
        Ok(_) => panic!("the extractor reads an empty body behind the hook"),
        Err(response) => envelope_of(response).await,
    };
    assert_eq!(hooked.0, StatusCode::BAD_REQUEST);
    assert_eq!(hooked.0, unhooked.0);
    for field in ["code", "message"] {
        assert_eq!(hooked.2["error"][field], unhooked.2["error"][field]);
    }
}

/// The modules are shown a gzip body the hook decoded as the body held in
/// memory that goes on: under its length and no transfer encoding where
/// the wire came chunked, and under no length where it holds no byte.
#[test]
fn a_decoded_body_is_framed_before_the_modules_are_shown_it() {
    let mut chunked = HeaderMap::new();
    chunked.insert(header::TRANSFER_ENCODING, "chunked".parse().unwrap());
    frame_decoded(&mut chunked, 9);
    assert_eq!(chunked[header::CONTENT_LENGTH], "9");
    assert!(!chunked.contains_key(header::TRANSFER_ENCODING));

    let mut empty = HeaderMap::new();
    empty.insert(header::TRANSFER_ENCODING, "chunked".parse().unwrap());
    frame_decoded(&mut empty, 0);
    assert!(empty.is_empty());
}

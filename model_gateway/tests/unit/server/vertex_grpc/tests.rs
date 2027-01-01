use std::{
    convert::Infallible,
    future::pending,
    pin::Pin,
    sync::{mpsc, Mutex},
    task::Context,
};

use axum::{
    routing::{get, post},
    Json,
};
use chrono::{DateTime, Utc};
use http::{uri::PathAndQuery, HeaderName};
use openai_protocol::model_card::ModelCard;
use prost::Message;
use tokio::runtime::Builder;
use tonic::{client::Grpc, codec::CompressionEncoding, Request as Call};

use super::*;
use crate::{
    config::RouterConfig, middleware::RequestBodyTimeouts,
    routers::grpc::backend_client::BasicWorkerBuilder,
};

const EVENTS: &str = "text/event-stream";
const METHOD: &str = "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions";
const LIMIT: usize = 1024 * 1024;

/// A gRPC client of the method in front of an app whose chat route is `route`.
fn client(route: axum::routing::MethodRouter, models: &[&str]) -> Grpc<Router> {
    client_within(LIMIT, route, models)
}

fn client_within(
    limit: usize,
    route: axum::routing::MethodRouter,
    models: &[&str],
) -> Grpc<Router> {
    let workers = WorkerRegistry::new();
    for model in models {
        let worker = BasicWorkerBuilder::new(format!("http://{model}:80"))
            .model(ModelCard::new(*model))
            .build();
        workers.register(Arc::new(worker)).expect("a new worker");
    }
    let app = Router::new().route("/v1/chat/completions", route);
    Grpc::new(mount(app, Arc::new(workers), limit))
}

fn chat(json: impl Into<Bytes>) -> Call<ChatCompletionsRequest> {
    Call::new(ChatCompletionsRequest {
        endpoint: "projects/p/locations/l/endpoints/e".to_owned(),
        http_body: Some(HttpBody {
            content_type: Bytes::from_static(b"application/json"),
            data: json.into(),
        }),
    })
}

/// The headers and the messages of the answer, and the status it ended with.
async fn answer(
    client: &mut Grpc<Router>,
    call: Call<ChatCompletionsRequest>,
) -> (HeaderMap, Vec<HttpBody>, Status) {
    answer_at(client, call, METHOD).await
}

async fn answer_at(
    client: &mut Grpc<Router>,
    call: Call<ChatCompletionsRequest>,
    method: &'static str,
) -> (HeaderMap, Vec<HttpBody>, Status) {
    client.ready().await.expect("the app is ready");
    let codec = ProstCodec::<_, HttpBody>::default();
    let path = PathAndQuery::from_static(method);
    let response = match client.server_streaming(call, path, codec).await {
        Ok(response) => response,
        Err(status) => return (HeaderMap::new(), Vec::new(), status),
    };
    let headers = response.metadata().clone().into_headers();
    let mut stream = response.into_inner();
    let mut messages = Vec::new();
    loop {
        match stream.message().await {
            Ok(Some(message)) => messages.push(message),
            Ok(None) => return (headers, messages, Status::ok("")),
            Err(status) => return (headers, messages, status),
        }
    }
}

fn events(chunks: Vec<Result<&'static str, std::io::Error>>) -> Response {
    let body = Body::from_stream(stream::iter(chunks));
    ([(header::CONTENT_TYPE, EVENTS)], body).into_response()
}

/// A body of which only the least size is known, as of one whose first frame was read ahead.
struct ReadAhead(Body, u64);

impl http_body::Body for ReadAhead {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, axum::Error>>> {
        Pin::new(&mut self.0).poll_frame(cx)
    }

    fn size_hint(&self) -> http_body::SizeHint {
        let mut hint = http_body::SizeHint::new();
        hint.set_lower(self.1);
        hint
    }
}

/// The call's one message as it goes over the wire.
fn framed(json: impl Into<Bytes>) -> Vec<u8> {
    let message = chat(json).into_inner().encode_to_vec();
    let length = u32::try_from(message.len()).expect("a length");
    [&[0][..], &length.to_be_bytes(), &message].concat()
}

/// The headers of the answer to `body`.
async fn called(app: Router, body: Body) -> HeaderMap {
    let request = http::Request::post(METHOD)
        .header(header::CONTENT_TYPE, GRPC)
        .body(body)
        .expect("a request");
    let app = mount(app, Arc::new(WorkerRegistry::new()), LIMIT);
    let Ok(response) = app.oneshot(request).await;
    response.headers().clone()
}

/// The `grpc-status` in the headers of the answer to `body`, which only a refused call has there.
async fn refused(app: Router, body: Body) -> Option<String> {
    let headers = called(app, body).await;
    let status = headers.get("grpc-status")?;
    Some(status.to_str().expect("a status").to_owned())
}

/// Sets its flag when the work that holds it is dropped.
struct Work(Arc<AtomicBool>);

impl Drop for Work {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn a_call_is_the_chat_request_it_carries() {
    let route = post(
        |path: MatchedPath, headers: HeaderMap, body: String| async move {
            let seen = |name| {
                headers
                    .get(name)
                    .map(|value| value.to_str().map(str::to_owned))
            };
            let seen = |name| seen(name).and_then(Result::ok);
            let said = json!({
                "body": body,
                "authorization": seen("authorization"),
                "content-type": seen("content-type"),
                "te": seen("te"),
                "route": path.as_str(),
            });
            ([("x-request-id", "chatcmpl-1")], Json(said))
        },
    );
    let mut client = client(route, &[]);
    let mut call = chat(r#"{"model":"m", "seed":1}"#);
    let key = "Bearer key".parse().expect("a value");
    call.metadata_mut().insert("authorization", key);

    let (headers, messages, status) = answer(&mut client, call).await;
    assert_eq!(status.code(), Code::Ok, "{status}");
    assert_eq!(headers["x-request-id"], "chatcmpl-1");
    let [message] = messages.as_slice() else {
        panic!("one message: {messages:?}");
    };
    assert_eq!(message.content_type, "application/json");
    assert_eq!(
        serde_json::from_slice::<Value>(&message.data).expect("the route's JSON"),
        json!({
            "body": r#"{"model":"m", "seed":1}"#,
            "authorization": "Bearer key",
            "content-type": "application/json",
            "te": null,
            "route": "/v1/chat/completions",
        })
    );
}

#[tokio::test]
async fn a_compressed_call_is_refused_with_the_encoding_that_is_served() {
    let route = post(|| async { "{}" });
    let mut client = client(route, &[]).send_compressed(CompressionEncoding::Gzip);
    let (_, messages, status) = answer(&mut client, chat("{}")).await;
    assert!(messages.is_empty());
    assert_eq!(status.code(), Code::Unimplemented, "{status}");
    let served = status.metadata().get("grpc-accept-encoding");
    assert_eq!(served.expect("an encoding"), "identity");
}

#[tokio::test]
async fn a_message_of_a_stream_is_one_event() {
    let route = post(|| async {
        events(vec![
            Ok("data: 1\n"),
            Ok("\ndata: 2\r\n\r\ndata"),
            Ok(": 3\n\n: ping\n\n"),
            Ok("data: [DONE]\n\n"),
        ])
    });
    let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
    assert_eq!(status.code(), Code::Ok, "{status}");
    let data: Vec<_> = messages.iter().map(|message| &message.data[..]).collect();
    let expected: [&[u8]; 5] = [
        b"data: 1\n\n",
        b"data: 2\r\n\r\n",
        b"data: 3\n\n",
        b": ping\n\n",
        b"data: [DONE]\n\n",
    ];
    assert_eq!(data, expected);
    assert!(messages
        .iter()
        .all(|message| message.content_type == EVENTS));
}

#[tokio::test]
async fn a_stream_reads_the_same_wherever_it_is_cut() {
    const ERROR: &str = "\u{feff}data: {\"\\u0065rror\":\"lost\"}";
    let ends = [ERROR, "data: 2"].join("\r\n\r\n");
    let long = ["data: 1", "data: 22", "data: 333"].join("\r\n\r\n");
    for (whole, limit, sent, code) in [
        (ends, LIMIT, vec![ERROR], Code::Internal),
        (long, 8, vec!["data: 1", "data: 22"], Code::Unavailable),
    ] {
        let whole = Bytes::from(whole);
        for one in 0..=whole.len() {
            for two in one..=whole.len() {
                let chunks = [
                    whole.slice(..one),
                    whole.slice(one..two),
                    whole.slice(two..),
                ];
                let route = post(move || async move {
                    let chunks = stream::iter(chunks).map(Ok::<_, Infallible>);
                    ([(header::CONTENT_TYPE, EVENTS)], Body::from_stream(chunks))
                });
                let mut client = client_within(limit, route, &[]);
                let (_, messages, status) = answer(&mut client, chat("{}")).await;
                assert_eq!(status.code(), code, "cut at {one} and {two}: {status}");
                let data = messages.iter().map(|message| message.data.trim_ascii_end());
                let sent = sent.iter().map(|event| event.as_bytes());
                assert!(data.eq(sent), "cut at {one} and {two}: {messages:?}");
            }
        }
    }
}

#[tokio::test]
async fn an_event_is_held_whole_up_to_the_limit_of_a_workers_answer() {
    const ONE: &str = "data: 1\n\n";
    for (length, code) in [(LIMIT, Code::Ok), (LIMIT + 1, Code::Unavailable)] {
        let event = "x".repeat(length);
        for chunks in [
            vec![ONE.to_owned(), event.clone(), "\n\n".to_owned()],
            vec![
                ONE.to_owned(),
                event.clone(),
                "\r\n".to_owned(),
                "\r\n".to_owned(),
            ],
            vec![ONE.to_owned(), format!("{event}\n\n")],
            vec![format!("{ONE}{event}"), "\n\n".to_owned()],
            vec![format!("{ONE}{event}")],
        ] {
            let sent: usize = chunks.iter().map(String::len).sum();
            let route = post(move || async move {
                let chunks = stream::iter(chunks).map(Ok::<_, Infallible>);
                ([(header::CONTENT_TYPE, EVENTS)], Body::from_stream(chunks))
            });
            let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
            assert_eq!(status.code(), code, "{status}");
            let lengths: Vec<_> = messages.iter().map(|message| message.data.len()).collect();
            let expected = [ONE.len(), sent - ONE.len()];
            assert_eq!(lengths, expected[..1 + usize::from(code == Code::Ok)]);
        }
    }
}

#[tokio::test]
async fn a_refusal_becomes_a_status_with_the_error_in_its_details() {
    for (http, code) in [
        (400, Code::InvalidArgument),
        (401, Code::Unauthenticated),
        (403, Code::PermissionDenied),
        (404, Code::NotFound),
        (408, Code::DeadlineExceeded),
        (409, Code::Aborted),
        (413, Code::InvalidArgument),
        (415, Code::InvalidArgument),
        (422, Code::InvalidArgument),
        (429, Code::ResourceExhausted),
        (499, Code::Cancelled),
        (500, Code::Internal),
        (501, Code::Unimplemented),
        (502, Code::Unavailable),
        (503, Code::Unavailable),
        (504, Code::DeadlineExceeded),
    ] {
        let route = post(move || async move {
            let error = json!({
                "message": "only 0, 0.6 or 1 is allowed",
                "type": "invalid_request_error",
                "param": "temperature",
                "code": "temperature_not_allowed",
            });
            (
                StatusCode::from_u16(http).expect("a status"),
                [(header::RETRY_AFTER, "7")],
                Json(json!({ "error": error })),
            )
        });
        let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
        assert!(messages.is_empty());
        assert_eq!(status.code(), code, "{http}");
        assert_eq!(status.message(), "only 0, 0.6 or 1 is allowed");
        let details = status.get_error_details();
        let info = details.error_info().expect("an ErrorInfo");
        assert_eq!(info.reason, "TEMPERATURE_NOT_ALLOWED");
        assert_eq!(info.metadata["code"], "temperature_not_allowed");
        assert_eq!(info.metadata["type"], "invalid_request_error");
        assert_eq!(info.metadata["param"], "temperature");
        assert_eq!(info.metadata["http_status"], http.to_string());
        let retry = details.retry_info().and_then(|retry| retry.retry_delay);
        assert_eq!(retry, Some(Duration::from_secs(7)));
    }
}

#[test]
fn a_retry_after_is_a_number_of_seconds_or_a_date() {
    let hour = Duration::from_secs(3600);
    assert_eq!(retry_after("3600"), Some(hour));
    assert_eq!(retry_after("soon"), None);
    // The form that is sent, and the two older ones that a reader has to take.
    for form in [
        "%a, %d %b %Y %H:%M:%S GMT",
        "%A, %d-%b-%y %H:%M:%S GMT",
        "%a %b %e %H:%M:%S %Y",
    ] {
        let told = |at: DateTime<Utc>| retry_after(&at.format(form).to_string());
        let ahead = told(Utc::now() + hour).expect(form);
        assert!(ahead <= hour && ahead > hour - Duration::from_secs(60));
        assert_eq!(told(Utc::now() - hour), Some(Duration::ZERO), "{form}");
    }
}

#[tokio::test]
async fn a_refusal_in_an_engines_own_form_is_read_too() {
    let route = post(|| async {
        let error = json!({
            "object": "error",
            "message": "the prompt is too long",
            "type": "BadRequestError",
            "param": null,
            "code": 400,
        });
        (StatusCode::BAD_REQUEST, Json(error))
    });
    let (_, _, status) = answer(&mut client(route, &[]), chat("{}")).await;
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(status.message(), "the prompt is too long");
    let details = status.get_error_details();
    let info = details.error_info().expect("an ErrorInfo");
    assert_eq!(info.reason, "BADREQUESTERROR");
    assert_eq!(info.metadata["code"], "400");
}

#[tokio::test]
async fn a_refusal_without_an_openai_error_repeats_its_text() {
    let route = post(|| async { (StatusCode::BAD_GATEWAY, "no upstream") });
    let (_, _, status) = answer(&mut client(route, &[]), chat("{}")).await;
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(status.message(), "502 Bad Gateway: no upstream");
}

#[tokio::test]
async fn any_other_answer_is_one_message_within_the_limit_of_a_workers_answer() {
    let json = [("content-type", "application/json")];
    let route = post(move || async move {
        let chunks = stream::iter(["{\"a\":", "1}"].map(Ok::<_, Infallible>));
        (json, Body::from_stream(chunks))
    });
    let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
    assert_eq!(status.code(), Code::Ok, "{status}");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].data, "{\"a\":1}");

    let long = Bytes::from(vec![b' '; LIMIT + 1]);
    let streamed = |long: Bytes| Body::from_stream(stream::iter([Ok::<_, Infallible>(long)]));
    let read_ahead = Body::new(ReadAhead(streamed(long.clone()), LIMIT as u64 + 1));
    for (body, code) in [
        (Body::from(long.clone()), Code::Ok),
        (streamed(long), Code::Unavailable),
        (read_ahead, Code::Unavailable),
    ] {
        let body = Arc::new(Mutex::new(Some(body)));
        let route = post(move || async move {
            let body = body.lock().expect("the body").take();
            (json, body.expect("one call"))
        });
        let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
        assert_eq!(status.code(), code, "{status}");
        assert_eq!(messages.len(), usize::from(code == Code::Ok));
    }
}

#[tokio::test]
async fn a_stream_that_fails_ends_with_the_failures_status() {
    for (event, code, message) in [
        (
            "data: {\"error\":{\"message\":\"lost\",\"type\":\"stream_error\"}}\n\n",
            Code::Unavailable,
            "lost",
        ),
        (
            "data: {\ndata: \"error\": {\"message\": \"lost\"}\ndata: }\n\n",
            Code::Internal,
            "lost",
        ),
        (
            "data: {\"error\":\"serialization_failed\"}\n\n",
            Code::Internal,
            "serialization_failed",
        ),
        (
            "data: {\"error\":{\"reason\":7}}\n\n",
            Code::Internal,
            "{\"reason\":7}",
        ),
        (
            "data: {\"error\":{\"message\":\"lost\",\"at\":1e400}}\n\n",
            Code::Internal,
            "{\"message\":\"lost\",\"at\":1e400}",
        ),
        (
            "data: {\"error\":{\"message\":\"lost\",\"type\":\"SERVICE_UNAVAILABLE\",\"code\":503}}\n\n",
            Code::Unavailable,
            "lost",
        ),
        (
            "data: {\"object\":\"error\",\"message\":\"lost\",\"code\":400}\n\n",
            Code::InvalidArgument,
            "lost",
        ),
        (
            "data: {\"object\":\"\\u0065rror\",\"code\":503,\"at\":1e400}\n\n",
            Code::Internal,
            "{\"object\":\"\\u0065rror\",\"code\":503,\"at\":1e400}",
        ),
        ("data: {\"error\":null}\n\n", Code::Ok, ""),
        ("data: {\"error\":\"\"}\n\n", Code::Ok, ""),
        ("data: {\"error\":false}\n\n", Code::Ok, ""),
    ] {
        let route = post(move || async move {
            let chunks = [event, "data: 2\n\n"].map(Ok::<_, Infallible>);
            let body = Body::from_stream(stream::iter(chunks));
            // A media type is read in any case.
            ([(header::CONTENT_TYPE, "Text/Event-Stream")], body)
        });
        let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
        assert_eq!(messages.len(), 1 + usize::from(code == Code::Ok), "{event}");
        assert_eq!(messages[0].data, event);
        assert_eq!((status.code(), status.message()), (code, message));
    }

    let cut = || Err(std::io::Error::other("cut"));
    let route = post(move || async move { events(vec![Ok("data: 1\n\n"), Ok("data"), cut()]) });
    let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
    assert_eq!(messages.len(), 1);
    assert_eq!(status.code(), Code::Unavailable);

    // The answer of a request preempted behind the head of a 200.
    for nothing in ["", "\r\n", ": ping\n\n"] {
        let route = post(move || async move { events(vec![Ok(nothing)]) });
        let (_, _, status) = answer(&mut client(route, &[]), chat("{}")).await;
        assert_eq!(status.code(), Code::Unavailable);
    }
}

#[tokio::test(start_paused = true)]
async fn a_stream_ends_with_its_last_event_whatever_its_body_does_then() {
    const ONE: &str = "data: 1\n\n";
    const DONE: &str = "data: [DONE]\n\n";
    const LOST: &str = "data: {\"error\":{\"message\":\"lost\"}}\n\n";
    const COMMENT: &str = ": data: [DONE]\n\n";
    const PING: &str = ": ping\n\n";
    const MARKED: &str = "\u{feff}data: [DONE]\n\n";
    for (events, sent, code) in [
        (&[ONE, DONE, COMMENT, ONE][..], &[ONE, DONE][..], Code::Ok),
        (&[ONE, LOST, DONE], &[ONE, LOST], Code::Internal),
        (&[COMMENT, ONE, DONE], &[COMMENT, ONE, DONE], Code::Ok),
        (
            &["data: 1\r\r", "data: [DONE]\r\n\n", ONE],
            &["data: 1\r\r", "data: [DONE]\r\n\n"],
            Code::Ok,
        ),
        (
            &["data: 1\n\r\n", LOST, DONE],
            &["data: 1\n\r\n", LOST],
            Code::Internal,
        ),
        (
            &["data: {\"\\u0065rror\":\"lost\"}\n\n", DONE],
            &["data: {\"\\u0065rror\":\"lost\"}\n\n"],
            Code::Internal,
        ),
        // A byte order mark counts at the very start of the stream alone.
        (&[MARKED, ONE], &[MARKED], Code::Ok),
        (&[ONE, MARKED, LOST], &[ONE, MARKED, LOST], Code::Internal),
        (&[PING, MARKED, LOST], &[PING, MARKED, LOST], Code::Internal),
        (&["\n", MARKED, LOST], &[MARKED, LOST], Code::Internal),
    ] {
        let whole: &'static str = events.concat().leak();
        for chunks in [events.to_vec(), vec![whole]] {
            let route = post(move || async move {
                let chunks = stream::iter(chunks).map(Ok::<_, Infallible>);
                let body = Body::from_stream(chunks.chain(stream::pending()));
                ([(header::CONTENT_TYPE, EVENTS)], body)
            });
            let (_, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
            assert_eq!(status.code(), code, "{status}");
            let data: Vec<_> = messages.iter().map(|message| &message.data[..]).collect();
            assert_eq!(data.concat(), sent.concat().as_bytes());
        }
    }
}

#[tokio::test]
async fn an_error_of_any_length_fits_the_headers_of_a_status() {
    let route = post(|| async {
        let long = "x".repeat(LIMIT / 8);
        let message = "\u{e9}".repeat(LIMIT / 8);
        let error = json!({"message": message, "param": long, "type": long, "code": long});
        (StatusCode::BAD_REQUEST, Json(json!({ "error": error })))
    });
    let app = Router::new().route("/v1/chat/completions", route);
    let headers = called(app, Body::from(framed("{}"))).await;
    let length = |(name, value): (&HeaderName, &HeaderValue)| name.as_str().len() + value.len();
    let length: usize = headers.iter().map(length).sum();
    let message = headers["grpc-message"].to_str().expect("a message");
    assert!(message.starts_with("%C3%A9"), "{message}");
    assert!(length < 8 * 1024, "{length} bytes of headers");
}

#[tokio::test]
async fn a_workers_grpc_headers_stay_behind_and_its_stream_is_read_to_its_end() {
    let ended = Arc::new(AtomicBool::new(false));
    let end = Arc::clone(&ended);
    let route = post(move || async move {
        let done = stream::iter([Ok::<_, Infallible>("data: [DONE]\n\n")]);
        let end = stream::poll_fn(move |_| {
            end.store(true, Ordering::SeqCst);
            Poll::Ready(None)
        });
        let headers = [("content-type", EVENTS), ("grpc-status", "13")];
        (headers, Body::from_stream(done.chain(end)))
    });
    let (headers, messages, status) = answer(&mut client(route, &[]), chat("{}")).await;
    assert_eq!(headers.get("grpc-status"), None);
    assert_eq!((messages.len(), status.code()), (1, Code::Ok), "{status}");
    assert!(ended.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_deadline_ends_the_call_and_the_work_behind_it() {
    for streams in [false, true] {
        let dropped = Arc::new(AtomicBool::new(false));
        let work = Arc::clone(&dropped);
        let route = post(move || async move {
            let work = Work(work);
            if !streams {
                pending::<()>().await;
            }
            let first = stream::once(async { Ok::<_, std::io::Error>("data: 1\n\n") });
            let rest = stream::once(async move {
                let _work = work;
                pending().await
            });
            let body = Body::from_stream(first.chain(rest));
            ([(header::CONTENT_TYPE, EVENTS)], body)
        });
        let mut call = chat("{}");
        call.set_timeout(Duration::from_millis(50));
        let (_, messages, status) = answer(&mut client(route, &[]), call).await;
        assert_eq!(status.code(), Code::DeadlineExceeded, "{status}");
        assert_eq!(messages.len(), usize::from(streams));
        assert!(dropped.load(Ordering::SeqCst));
    }
}

#[tokio::test(start_paused = true)]
async fn an_upload_that_goes_on_is_not_a_stalled_one() {
    let config = RouterConfig {
        stream_body_stall_timeout_secs: 5,
        ..RouterConfig::default()
    };
    for (pause, status) in [(4, None), (6, Some("4"))] {
        let parts: Vec<Bytes> = framed("{}")
            .chunks(16)
            .map(Bytes::copy_from_slice)
            .collect();
        let body = stream::iter(parts).then(move |part| async move {
            tokio::time::sleep(Duration::from_secs(pause)).await;
            Ok::<_, Infallible>(part)
        });
        let route = post(|body: Bytes| async { body });
        let app = Router::new()
            .route("/v1/chat/completions", route)
            .layer(RequestBodyTimeouts::from_config(&config).layer());
        let said = refused(app, Body::from_stream(body)).await;
        assert_eq!(said.as_deref(), status, "{pause} s between two frames");
    }
}

#[tokio::test]
async fn a_call_has_one_message() {
    for (messages, status) in [(1, None), (2, Some("3"))] {
        let route = post(|body: Bytes| async { body });
        let app = Router::new().route("/v1/chat/completions", route);
        let said = refused(app, Body::from(framed("{}").repeat(messages))).await;
        assert_eq!(said.as_deref(), status, "{messages} messages");
    }
}

#[tokio::test]
async fn a_message_that_cannot_be_read_is_the_callers_fault() {
    let mut without_body = chat("{}");
    without_body.get_mut().http_body = None;
    let timeout = |value: &str| {
        let mut call = chat("{}");
        let value = value.parse().expect("a value");
        call.metadata_mut().insert("grpc-timeout", value);
        call
    };
    let too_large = chat(vec![b' '; LIMIT + ENVELOPE_BYTES]);
    for (call, said) in [
        (without_body, "http_body is missing"),
        (timeout("soon"), "grpc-timeout is not a timeout"),
        (timeout(""), "grpc-timeout is not a timeout"),
        (too_large, "message length too large"),
    ] {
        let mut client = client(post(|body: Bytes| async { body }), &[]);
        let (_, _, status) = answer(&mut client, call).await;
        assert_eq!(status.code(), Code::InvalidArgument, "{said}");
        assert!(status.message().contains(said), "{status}");
    }
}

#[tokio::test]
async fn a_request_that_names_no_model_goes_to_the_only_one() {
    let past_the_limit = format!("{{{}}}", " ".repeat(LIMIT));
    for (models, sent, received) in [
        (
            &["m"][..],
            r#" {"seed": 1.0}"#,
            r#" {"model":"m","seed": 1.0}"#,
        ),
        (&["m"], r#"{"model": " "}"#, r#"{"model": "m"}"#),
        (&["m"], r#"{"model": null}"#, r#"{"model": "m"}"#),
        (&["m"], "{}", r#"{"model":"m"}"#),
        // The route judges a field that is there twice.
        (
            &["m"],
            r#"{"mod\u0065l": "", "n": 1, "n": 2}"#,
            r#"{"mod\u0065l": "m", "n": 1, "n": 2}"#,
        ),
        (&["m"], r#"{"model": "other"}"#, r#"{"model": "other"}"#),
        (&["m"], r#"{"model": 7}"#, r#"{"model": 7}"#),
        (&["m", "n"], r#"{"seed": 1}"#, r#"{"seed": 1}"#),
        (&["m", "n", "o"], r#"{"seed": 1}"#, r#"{"seed": 1}"#),
        (&[], r#"{"seed": 1}"#, r#"{"seed": 1}"#),
        (&["m"], "[not json", "[not json"),
        (&["m"], &past_the_limit, &past_the_limit),
    ] {
        let mut client = client(post(|body: Bytes| async { body }), models);
        let (_, messages, status) = answer(&mut client, chat(sent.to_owned())).await;
        assert_eq!(status.code(), Code::Ok, "{status}");
        assert_eq!(messages[0].data, received, "{models:?}");
    }
}

#[test]
fn a_long_request_is_read_on_a_runtime_of_one_thread_and_of_many() {
    for mut runtime in [Builder::new_current_thread(), Builder::new_multi_thread()] {
        let call = async {
            let route = post(|request: Request| async {
                let read = to_bytes(request.into_body(), usize::MAX).await;
                read.expect("the request").slice(..12)
            });
            let mut client = client_within(2 * MOST_SEARCHED, route, &["m"]);
            for (padding, received) in [
                (LONG_JSON, r#"{"model":"m""#),
                (MOST_SEARCHED, r#"{"pad": "   "#),
            ] {
                let long = format!("{{\"pad\": \"{}\"}}", " ".repeat(padding));
                let (_, messages, status) = answer(&mut client, chat(long)).await;
                assert_eq!(status.code(), Code::Ok, "{status}");
                assert_eq!(messages[0].data, received);
            }
        };
        let runtime = runtime.enable_all().build().expect("a runtime");
        let called = runtime.block_on(runtime.spawn(call));
        called.expect("the call");
    }
}

#[test]
fn other_tasks_run_while_a_long_request_is_read() {
    let mut runtime = Builder::new_multi_thread();
    let runtime = runtime.worker_threads(1).build().expect("a runtime");
    let heard = runtime.block_on(runtime.spawn(async {
        set_apart(|| {
            let (tell, hear) = mpsc::channel();
            Handle::current().spawn(async move { tell.send(()) });
            hear.recv_timeout(Duration::from_secs(60))
        })
    }));
    assert_eq!(heard.expect("the task"), Ok(()));
}

#[tokio::test]
async fn only_the_chat_method_is_served_and_only_over_grpc() {
    let app = mount(Router::new(), Arc::new(WorkerRegistry::new()), LIMIT);
    let ask = |path: String, content_type: &str| {
        let request = http::Request::post(path)
            .header(header::CONTENT_TYPE, content_type)
            .body(Body::empty())
            .expect("a request");
        app.clone().oneshot(request)
    };
    let other = METHOD.replace("ChatCompletions", "RawPredict");
    let Ok(response) = ask(other, GRPC).await;
    assert_eq!(response.headers()["grpc-status"], "12");
    for other in ["application/json", "application/grpc-web+proto"] {
        let Ok(response) = ask(METHOD.to_owned(), other).await;
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
}

#[tokio::test]
async fn every_version_of_the_service_serves_the_method() {
    let v1 = "/google.cloud.aiplatform.v1.PredictionService/ChatCompletions";
    for method in [METHOD, v1] {
        let mut client = client(post(|| async { Json(json!({"id": "chatcmpl-1"})) }), &[]);
        let (_, messages, status) = answer_at(&mut client, chat("{}"), method).await;
        assert_eq!(status.code(), Code::Ok, "{method}: {status:?}");
        assert_eq!(messages.len(), 1, "{method}");
        assert_eq!(&messages[0].data[..], br#"{"id":"chatcmpl-1"}"#, "{method}");
    }
}

#[tokio::test]
async fn a_path_that_names_no_service_of_the_api_is_answered_by_the_app() {
    let fallback = |request: Request| async move {
        let matched = request.extensions().get::<MatchedPath>();
        let matched = matched.map(|path| path.as_str().to_owned());
        (StatusCode::NOT_FOUND, format!("{matched:?}"))
    };
    let app = Router::new()
        .route("/v1/models", get(|| async { "models" }))
        .fallback(fallback);
    let mounted = mount(app.clone(), Arc::new(WorkerRegistry::new()), LIMIT);
    for (method, path) in [
        (Method::POST, "/foo/bar"),
        (
            Method::POST,
            "/google.cloud.aiplatform.v1.Other/ChatCompletions",
        ),
        (
            Method::POST,
            "/google.cloud.aiplatform..PredictionService/ChatCompletions",
        ),
        (
            Method::POST,
            "/google.cloud.aiplatform.V1.PredictionService/ChatCompletions",
        ),
        (
            Method::POST,
            "/google.cloud.aiplatform.123.PredictionService/ChatCompletions",
        ),
        (
            Method::GET,
            "/google.cloud.aiplatform.v1.PredictionService/ChatCompletions",
        ),
        (Method::POST, "/v1/models"),
        (Method::GET, "/v1/models"),
    ] {
        let ask = || {
            let request = http::Request::builder().method(method.clone()).uri(path);
            let request = request.header(header::CONTENT_TYPE, GRPC);
            request.body(Body::empty()).expect("a request")
        };
        let Ok(alone) = app.clone().oneshot(ask()).await;
        let Ok(behind) = mounted.clone().oneshot(ask()).await;
        assert_eq!(behind.status(), alone.status(), "{method} {path}");
        let body = |response: Response| to_bytes(response.into_body(), LIMIT);
        let (behind, alone) = (body(behind).await, body(alone).await);
        assert_eq!(
            behind.expect("a body"),
            alone.expect("a body"),
            "{method} {path}"
        );
    }
}

//! The cases of a stream's usage frame on this router's typed routes, under
//! a limit of tokens. The body a chat or completions stream's worker is
//! sent asks for the frame, and a client that did not ask reads no frame.
//! It reads the stream it read before where its worker writes its other
//! chunks alike, asked or not. A worker that writes a `null` `usage` member
//! on them once it is asked shows that member to it. Each case's worker
//! writes the frame where its request asks for it and nowhere else, as an
//! engine does. One case hosts a spec whose admission limits tokens, and
//! the word comes of that spec. The others set the callers' word by hand
//! ([`limiting_tokens_on`]), beside an engine that hears a request's end
//! or beside none.

use std::{sync::Mutex, time::Duration};

use http_body_util::BodyExt;
use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
};
use serde_json::{json, Value};
use smg_grand_central::document::{AppliedSpec, PolicySpec};

use super::{
    tests::{plain_worker, streaming_router},
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::common::{
        place_request::callers::limiting_tokens_on,
        placement::{
            hold::limited_spec,
            tests::{engine_on, hearing_engine_on, Heard},
        },
    },
    tenant::TenantKey,
};

/// How a worker writes the `usage` member of a chunk that states no count:
/// not at all, as `null` on every chunk whether it is asked for the frame
/// or not, or as `null` on every chunk once it is asked and not at all
/// before.
#[derive(Clone, Copy)]
pub(crate) enum Writes {
    NoMember,
    Null,
    NullOnceAsked,
}

/// The frame of usage a worker writes where its request asks for it.
const FRAME: &str =
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9}}\n\n";

/// The event stream a worker that `writes` so answers: a chunk and the
/// end, and between them the frame of usage where its request `asked`.
pub(crate) fn stream_of(writes: Writes, asked: bool) -> String {
    let null = match writes {
        Writes::NoMember => false,
        Writes::Null => true,
        Writes::NullOnceAsked => asked,
    };
    let member = if null { ",\"usage\":null" } else { "" };
    let frame = if asked { FRAME } else { "" };
    format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"a\"}}}}]{member}}}\n\n\
         {frame}data: [DONE]\n\n"
    )
}

/// The bodies a worker was sent, as JSON.
pub(crate) type Sent = Arc<Mutex<Vec<Value>>>;

/// A worker's server that answers every request with its stream
/// ([`stream_of`]), asked where the request's body asks for the usage
/// frame, and the bodies it was sent.
pub(crate) fn streaming_worker(writes: Writes) -> (axum::Router, Sent) {
    let sent = Sent::default();
    let log = Arc::clone(&sent);
    let app = axum::Router::new().fallback(axum::routing::any(move |body: Bytes| {
        let log = Arc::clone(&log);
        async move {
            let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let asked = body["stream_options"]["include_usage"] == json!(true);
            log.lock().expect("the sent bodies").push(body);
            (
                [(CONTENT_TYPE, "text/event-stream")],
                stream_of(writes, asked),
            )
        }
    }));
    (app, sent)
}

/// A router over one worker that `writes` so, and the bodies that worker
/// was sent.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn router_over_a_worker_that(writes: Writes) -> (Router, Sent) {
    let (app, sent) = streaming_worker(writes);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let workers = vec![plain_worker(&url)];
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    (router, sent)
}

/// What the client reads of `response`, to its end.
async fn read(response: Response) -> String {
    assert_eq!(response.status(), StatusCode::OK);
    let body = response.into_body().collect().await.expect("the body");
    String::from_utf8(body.to_bytes().to_vec()).expect("an event stream")
}

/// One streamed chat through `router`, whose `stream_options` are
/// `options` where it states them: what the client reads.
async fn chat_stream(router: &Router, options: Option<Value>) -> String {
    let mut written = json!({
        "model": "m",
        "stream": true,
        "messages": [{"role": "user", "content": "hello"}],
    });
    if let Some(options) = options {
        written["stream_options"] = options;
    }
    let request: ChatCompletionRequest = serde_json::from_value(written).expect("a chat request");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let response = router.route_chat(None, &tenant, Arc::new(request), UNKNOWN_MODEL_ID);
    read(response.await).await
}

/// The `stream_options` of the body the worker was sent last: `None`
/// where that body states none.
fn options_sent(sent: &Sent) -> Option<Value> {
    let sent = sent.lock().expect("the sent bodies");
    let body = sent.last().expect("a request reached the worker");
    body.get("stream_options").cloned()
}

/// The end the engine heard last, once it heard `ends` of them: a stream's
/// relay tells its end from a task of its own.
async fn end_heard(heard: &Heard, ends: usize) -> String {
    let completed = |heard: &Heard| -> Vec<String> {
        let heard = heard.lock().expect("the stage heard");
        let ends = heard.iter().filter(|word| word.starts_with("completed"));
        ends.cloned().collect()
    };
    for _ in 0..2_000 {
        if completed(heard).len() >= ends {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    completed(heard).pop().unwrap_or_default()
}

/// Under a spec that limits tokens, the worker of a chat stream whose
/// client asked no usage frame is asked for it, and the engine hears the
/// frame's counts at the request's end. The
/// client reads the stream it read before, byte for byte. A client that
/// states the continuous counts without the frame reads that stream too.
/// A client that asks for the frame itself is sent on as it wrote, and
/// reads the frame. Under a spec with no such limit no worker is asked,
/// and no count is heard. One round a shape of worker that writes its
/// other chunks alike, asked or not.
#[tokio::test]
async fn a_chat_streams_worker_is_asked_for_the_usage_frame_under_a_limit_of_tokens() {
    for writes in [Writes::NoMember, Writes::Null] {
        let (router, sent) = router_over_a_worker_that(writes).await;
        let heard = hearing_engine_on(&router.policy_registry);
        let unasked = stream_of(writes, false);
        let asked = json!({"include_usage": true});

        assert_eq!(chat_stream(&router, None).await, unasked);
        assert_eq!(options_sent(&sent), None);
        assert_eq!(end_heard(&heard, 1).await, "completed Ok 200");

        limiting_tokens_on(&router.policy_registry);
        assert_eq!(chat_stream(&router, None).await, unasked);
        assert_eq!(options_sent(&sent), Some(asked.clone()));
        assert_eq!(end_heard(&heard, 2).await, "completed Ok 200 in 7 out 9");

        let set = json!({"continuous_usage_stats": true});
        assert_eq!(chat_stream(&router, Some(set)).await, unasked);
        assert_eq!(options_sent(&sent), Some(asked));

        let own = json!({"include_usage": true, "continuous_usage_stats": true});
        let read = chat_stream(&router, Some(own.clone())).await;
        assert_eq!(read, stream_of(writes, true));
        assert_eq!(options_sent(&sent), Some(own));
        assert_eq!(end_heard(&heard, 4).await, "completed Ok 200 in 7 out 9");
    }
}

/// A worker that writes the member as `null` on every chunk once it is
/// asked for the frame, and not at all before. Under a spec that limits
/// tokens a client that did not ask reads that member: the route takes
/// nothing out of a chunk that holds a choice. It still reads no frame of
/// usage, and the engine hears the frame's counts.
#[tokio::test]
async fn a_client_reads_the_null_member_that_its_worker_writes_once_asked() {
    let (router, sent) = router_over_a_worker_that(Writes::NullOnceAsked).await;
    let heard = hearing_engine_on(&router.policy_registry);
    let unasked = stream_of(Writes::NullOnceAsked, false);

    assert_eq!(chat_stream(&router, None).await, unasked);
    assert_eq!(options_sent(&sent), None);
    assert_eq!(end_heard(&heard, 1).await, "completed Ok 200");

    limiting_tokens_on(&router.policy_registry);
    let read = chat_stream(&router, None).await;
    assert_eq!(options_sent(&sent), Some(json!({"include_usage": true})));
    // The asked stream less its frame: the member stays on the chunk.
    assert_eq!(
        read,
        stream_of(Writes::NullOnceAsked, true).replace(FRAME, "")
    );
    assert_ne!(read, unasked);
    assert!(read.contains("\"usage\":null") && !read.contains("prompt_tokens"));
    assert_eq!(end_heard(&heard, 2).await, "completed Ok 200 in 7 out 9");
}

/// The callers' word comes of the spec in force. Under a hosted spec whose
/// admission limits tokens a chat stream's worker is asked for the frame,
/// and under one that limits requests alone no worker is asked. The client
/// reads one stream under both.
#[tokio::test]
async fn a_spec_whose_admission_limits_tokens_asks_a_chat_streams_worker() {
    let rounds = [
        ("requests_per_minute", None),
        ("tokens_per_minute", Some(json!({"include_usage": true}))),
    ];
    for (unit, asked) in rounds {
        let (router, sent) = router_over_a_worker_that(Writes::NoMember).await;
        let document = PolicySpec::preset("round_robin").expect("a stock preset");
        let limits = json!([{"by": "admission", unit: 1_000_000, "mode": "enforce"}]);
        let spec = AppliedSpec::validate(&limited_spec(document, limits));
        engine_on(&router.policy_registry, spec.expect("a valid document"));

        let read = chat_stream(&router, None).await;
        assert_eq!(read, stream_of(Writes::NoMember, false), "{unit}");
        assert_eq!(options_sent(&sent), asked, "{unit}");
    }
}

/// A completions stream's worker is asked as a chat stream's is. A
/// request that does not stream is asked nothing, and neither is a stream
/// of a route whose answers state their counts another way.
#[tokio::test]
async fn a_completions_streams_worker_is_asked_and_no_other_requests() {
    let (router, sent) = router_over_a_worker_that(Writes::NoMember).await;
    let _heard = hearing_engine_on(&router.policy_registry);
    limiting_tokens_on(&router.policy_registry);
    let unasked = stream_of(Writes::NoMember, false);
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let completion = |stream: bool| -> CompletionRequest {
        let written = json!({"model": "m", "prompt": "hello", "stream": stream});
        serde_json::from_value(written).expect("a completions request")
    };

    let streamed = router.route_completion(None, &tenant, completion(true), UNKNOWN_MODEL_ID);
    assert_eq!(read(streamed.await).await, unasked);
    assert_eq!(options_sent(&sent), Some(json!({"include_usage": true})));

    let whole = router.route_completion(None, &tenant, completion(false), UNKNOWN_MODEL_ID);
    drop(whole.await);
    assert_eq!(options_sent(&sent), None);

    let written = json!({"text": "hello", "stream": true});
    let generate: GenerateRequest = serde_json::from_value(written).expect("a generate request");
    let streamed = router.route_typed_request(None, None, generate, "/generate", UNKNOWN_MODEL_ID);
    assert_eq!(read(streamed.await).await, unasked);
    assert_eq!(options_sent(&sent), None);
}

/// A stream whose worker the route asked is scanned whoever reads its
/// usage. Under a placement whose end no stage hears, where the callers'
/// word alone says a limit of tokens, the client still reads the stream it
/// read before.
#[tokio::test]
async fn an_asked_stream_is_kept_where_nobody_reads_its_usage() {
    let (router, sent) = router_over_a_worker_that(Writes::NoMember).await;
    limiting_tokens_on(&router.policy_registry);

    let read = chat_stream(&router, None).await;
    assert_eq!(read, stream_of(Writes::NoMember, false));
    assert_eq!(options_sent(&sent), Some(json!({"include_usage": true})));
}

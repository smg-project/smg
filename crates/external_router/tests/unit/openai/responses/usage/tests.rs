//! What each form of the route states of a scripted provider's answers.

use std::{
    io,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::{
    body::{Body, Bytes},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::any,
    Router,
};
use futures_util::{stream, StreamExt};
use openai_protocol::responses::ResponsesRequest;
use serde_json::json;
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage, ResponseId,
    ResponseStorage, ResponseStorageError, StoredResponse,
};
use smg_mcp::{BuiltinToolType, McpConfig, McpOrchestrator, McpServerConfig, McpTransport};
use tokio::sync::{mpsc, watch};

use super::{
    super::{handle_non_streaming_response, handle_streaming_response},
    *,
};
use crate::{
    openai::{
        context::{
            ComponentRefs, PayloadState, RequestContext, ResponsesComponents, WorkerSelection,
        },
        provider::OpenAIProvider,
    },
    tenant::{RouteRequestMeta, TenantKey},
    test_support::{text_of, StubWorker},
};

/// A call that states no usage.
const UNKNOWN: CallUsage = CallUsage {
    input: 0,
    output: 0,
    cached: 0,
};

fn used(input: u32, output: u32, cached: u32) -> CallUsage {
    CallUsage {
        input,
        output,
        cached,
    }
}

fn usage(input: u32, output: u32, cached: u32) -> Value {
    json!({
        "input_tokens": input,
        "output_tokens": output,
        "total_tokens": input + output,
        "input_tokens_details": { "cached_tokens": cached },
    })
}

/// How the provider's body ends behind the events or the JSON of a turn.
#[derive(Clone, Copy, PartialEq)]
enum End {
    Whole,
    /// The connection breaks.
    Cut,
    /// Held until the test lets it go on, then `rest` follows.
    Held,
    /// As `Held`, and the connection stays open behind `rest`.
    Open,
}

#[derive(Clone)]
struct Turn {
    status: StatusCode,
    head: String,
    rest: String,
    end: End,
}

fn whole(response: &Value) -> Turn {
    Turn {
        status: StatusCode::OK,
        head: response.to_string(),
        rest: String::new(),
        end: End::Whole,
    }
}

fn event(kind: &str, more: Value) -> String {
    let mut data = json!({ "type": kind, "sequence_number": 0 });
    for (key, value) in more.as_object().into_iter().flatten() {
        data[key] = value.clone();
    }
    format!("event: {kind}\ndata: {data}\n\n")
}

fn response(status: &str, output: Value, usage: Value) -> Value {
    json!({
        "id": "resp_1", "object": "response", "created_at": 1, "model": "m",
        "status": status, "output": output, "usage": usage,
    })
}

fn created() -> String {
    event(
        "response.created",
        json!({ "response": response("in_progress", json!([]), Value::Null) }),
    )
}

fn ends(kind: &str, usage: Value) -> String {
    let status = kind.trim_start_matches("response.");
    let response = response(status, json!([]), usage);
    event(kind, json!({ "response": response }))
}

fn streamed(events: &[String]) -> Turn {
    Turn {
        status: StatusCode::OK,
        head: events.concat(),
        rest: String::new(),
        end: End::Whole,
    }
}

fn call() -> Value {
    json!({
        "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup",
        "arguments": "{}", "status": "completed",
    })
}

/// The events of a turn that calls a tool of the loop, up to the call's end.
fn calls() -> String {
    let mut opened = call();
    opened["arguments"] = json!("");
    let done = json!({ "output_index": 0, "item_id": "fc_1", "arguments": "{}" });
    [
        created(),
        event(
            "response.output_item.added",
            json!({ "output_index": 0, "item": opened }),
        ),
        event("response.function_call_arguments.done", done),
        event(
            "response.output_item.done",
            json!({ "output_index": 0, "item": call() }),
        ),
    ]
    .concat()
}

type Stored<T> = Result<T, ResponseStorageError>;

/// Never finishes a write.
struct Stalled;

#[async_trait]
impl ResponseStorage for Stalled {
    async fn store_response(&self, _: StoredResponse) -> Stored<ResponseId> {
        std::future::pending().await
    }

    async fn get_response(&self, _: &ResponseId) -> Stored<Option<StoredResponse>> {
        Ok(None)
    }

    async fn delete_response(&self, _: &ResponseId) -> Stored<()> {
        Ok(())
    }

    async fn list_identifier_responses(
        &self,
        _: &str,
        _: Option<&str>,
        _: Option<usize>,
    ) -> Stored<Vec<StoredResponse>> {
        Ok(Vec::new())
    }

    async fn delete_identifier_responses(&self, _: &str, _: Option<&str>) -> Stored<usize> {
        Ok(0)
    }
}

struct Asked {
    stated: watch::Receiver<Vec<CallUsage>>,
    let_go: watch::Sender<bool>,
}

impl Asked {
    /// Waits until as many calls as `expected` are stated.
    async fn states(&mut self, expected: &[CallUsage]) {
        let reached = self
            .stated
            .wait_for(|stated| stated.len() >= expected.len());
        let stated = timeout(Duration::from_secs(20), reached).await;
        let stated = stated.expect("the calls are stated").expect("the sink");
        assert_eq!(*stated, expected);
    }

    /// What was stated once the last handle on the sink is gone: no more can be.
    async fn stated_at_the_end(&mut self) -> Vec<CallUsage> {
        let closed = async { while self.stated.changed().await.is_ok() {} };
        let closed = timeout(Duration::from_secs(20), closed).await;
        closed.expect("the router's work ends");
        self.stated.borrow().clone()
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub provider lives for the duration of the test process"
)]
async fn provider(turns: Vec<Turn>, go_on: watch::Receiver<bool>) -> String {
    let turns = Arc::new(Mutex::new(turns.into_iter()));
    let app = Router::new().fallback(any(move || {
        let turn = turns
            .lock()
            .expect("the turns")
            .next()
            .expect("no more calls than turns");
        let mut go_on = go_on.clone();
        async move {
            let head = stream::iter([Ok::<_, io::Error>(Bytes::from(turn.head))]);
            let open = turn.end == End::Open;
            let rest = stream::once(async move {
                match turn.end {
                    End::Whole => Ok(Bytes::new()),
                    End::Cut => {
                        // The events are on the wire before the connection breaks.
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        Err(io::Error::other("cut"))
                    }
                    End::Held | End::Open => {
                        let _ = go_on.wait_for(|go_on| *go_on).await;
                        Ok(Bytes::from(turn.rest))
                    }
                }
            });
            let sent = head.chain(rest);
            let body = if open {
                Body::from_stream(sent.chain(stream::pending()))
            } else {
                Body::from_stream(sent)
            };
            (turn.status, body).into_response()
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a listener");
    let url = format!("http://{}", listener.local_addr().expect("its address"));
    tokio::spawn(async move { axum::serve(listener, app).await });
    url
}

async fn orchestrator() -> Arc<McpOrchestrator> {
    let server = McpServerConfig {
        name: "search".to_string(),
        transport: McpTransport::Sse {
            url: "http://localhost:3000/sse".to_string(),
            token: None,
            headers: Default::default(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: Some(BuiltinToolType::WebSearchPreview),
        builtin_tool_name: Some("search".to_string()),
        internal: false,
    };
    let config = McpConfig {
        servers: vec![server],
        ..Default::default()
    };
    Arc::new(McpOrchestrator::new(config).await.expect("an orchestrator"))
}

/// A request with `more` in its body, to a provider that answers with `turns`.
async fn asks(
    storage: Arc<dyn ResponseStorage>,
    more: Value,
    turns: Vec<Turn>,
) -> (RequestContext, Asked) {
    let (let_go, go_on) = watch::channel(false);
    let url = provider(turns, go_on).await;
    let mut body = json!({ "model": "m", "input": "hi" });
    for (key, value) in more.as_object().into_iter().flatten() {
        body[key] = value.clone();
    }
    let request: ResponsesRequest = serde_json::from_value(body.clone()).expect("a request");
    let components = ResponsesComponents {
        mcp_orchestrator: orchestrator().await,
        mcp_format_registry: Default::default(),
        response_storage: storage,
        conversation_storage: Arc::new(MemoryConversationStorage::new()),
        conversation_item_storage: Arc::new(MemoryConversationItemStorage::new()),
    };
    let components = ComponentRefs::Responses(Arc::new(components));
    let mut ctx = RequestContext::for_responses(Arc::new(request), None, None, components);
    let (tell, stated) = watch::channel(Vec::new());
    let sink = move |call| tell.send_modify(|stated: &mut Vec<_>| stated.push(call));
    let caller = RouteRequestMeta::new(TenantKey::new("auth:a"));
    ctx.tenant_request_meta = Some(caller.with_extension(UsageSink(Arc::new(sink))));
    ctx.state.worker = Some(WorkerSelection {
        worker: StubWorker::at(&url),
        provider: Arc::new(OpenAIProvider),
    });
    ctx.state.payload = Some(PayloadState {
        json: body,
        url: format!("{url}/v1/responses"),
    });
    (ctx, Asked { stated, let_go })
}

fn memory() -> Arc<dyn ResponseStorage> {
    Arc::new(MemoryResponseStorage::new())
}

async fn answer(ctx: RequestContext) -> Response {
    if ctx.is_streaming() {
        handle_streaming_response(ctx).await
    } else {
        handle_non_streaming_response(ctx).await
    }
}

/// The two forms of a request, with and without a loop of tools.
fn form(stream: bool, tool: bool) -> Value {
    let mut more = json!({ "stream": stream });
    if tool {
        more["tools"] = json!([{ "type": "web_search_preview" }]);
    }
    more
}

/// One finished call in each form, or two with a tool.
fn turns(stream: bool, tool: bool, first: Value, second: Value) -> Vec<Turn> {
    let last = if stream {
        streamed(&[created(), ends("response.completed", second)])
    } else {
        whole(&response("completed", json!([]), second))
    };
    if !tool {
        return vec![last];
    }
    let calling = if stream {
        streamed(&[calls(), ends("response.completed", first)])
    } else {
        whole(&response("completed", json!([call()]), first))
    };
    vec![calling, last]
}

const FORMS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

#[tokio::test]
async fn each_form_states_its_finished_calls_and_changes_no_byte() {
    for (stream, tool) in FORMS {
        let turns = || turns(stream, tool, usage(10, 20, 0), usage(40, 50, 30));
        let (ctx, mut asked) = asks(memory(), form(stream, tool), turns()).await;
        let counted = answer(ctx).await;
        assert_eq!(counted.status(), StatusCode::OK, "{stream} {tool}");
        let counted = text_of(counted).await;
        let stated = asked.stated_at_the_end().await;
        let last = used(40, 50, 30);
        let expected = if tool {
            vec![used(10, 20, 0), last]
        } else {
            vec![last]
        };
        assert_eq!(stated, expected, "streamed: {stream}, a loop: {tool}");

        let (mut ctx, _asked) = asks(memory(), form(stream, tool), turns()).await;
        ctx.tenant_request_meta = Some(RouteRequestMeta::new(TenantKey::new("auth:a")));
        assert_eq!(text_of(answer(ctx).await).await, counted, "{stream} {tool}");
    }
}

/// The storage never answers, so a statement behind the write would never come.
#[tokio::test]
async fn a_call_is_stated_ahead_of_its_answers_storage() {
    for (stream, tool) in FORMS {
        let turns = turns(stream, tool, usage(10, 20, 0), usage(40, 50, 0));
        let (ctx, mut asked) = asks(Arc::new(Stalled), form(stream, tool), turns).await;
        let mut expected = vec![used(10, 20, 0), used(40, 50, 0)];
        if !tool {
            expected.remove(0);
        }
        let read = async { text_of(answer(ctx).await).await };
        tokio::select! {
            text = read => panic!("the answer ends behind its storage: {text}"),
            () = asked.states(&expected) => {}
        }
    }
}

#[tokio::test]
async fn a_stream_counts_the_end_that_is_read_though_its_caller_leaves() {
    let delta = event("response.output_text.delta", json!({ "delta": "more" }));
    let ended = delta.clone() + &ends("response.completed", usage(10, 200, 0));
    for (why, store, rest, end, expected) in [
        ("stored", true, &ended, End::Held, used(10, 200, 0)),
        (
            "its end is read at once",
            false,
            &ended,
            End::Held,
            used(10, 200, 0),
        ),
        // The router's work ends, though the provider would go on.
        (
            "its end is still to come",
            false,
            &delta,
            End::Open,
            UNKNOWN,
        ),
    ] {
        let turn = Turn {
            rest: rest.clone(),
            end,
            ..streamed(&[created()])
        };
        let mut more = form(true, false);
        more["store"] = json!(store);
        let (ctx, mut asked) = asks(memory(), more, vec![turn]).await;
        let mut body = answer(ctx).await.into_body().into_data_stream();
        let first = body.next().await.expect("an event").expect("no error");
        assert!(first.starts_with(b"event: response.created"));
        drop(body);
        asked.let_go.send_replace(true);
        assert_eq!(asked.stated_at_the_end().await, [expected], "{why}");
    }
}

/// The deltas fill the client's channel, so that the loop stands at an event of the tool.
#[tokio::test]
async fn a_turn_counts_when_it_ends_though_its_caller_leaves_during_the_tool() {
    let delta = event("response.output_text.delta", json!({ "delta": "x" }));
    for deltas in [27, 28] {
        let calling = delta.repeat(deltas) + &calls().replacen(&created(), "", 1);
        let end = ends("response.completed", usage(10, 5000, 0));
        let turn = streamed(&[created(), calling, end]);
        let (ctx, mut asked) = asks(memory(), form(true, true), vec![turn]).await;
        let body = answer(ctx).await.into_body();
        let counted = [used(10, 5000, 0)];
        asked.states(&counted).await;
        drop(body);
        assert_eq!(asked.stated_at_the_end().await, counted, "{deltas} deltas");
    }
}

#[tokio::test]
async fn an_end_counts_in_every_shape_and_form() {
    let end = ends("response.completed", usage(10, 20, 0));
    let null = ends("response.completed", Value::Null);
    for (why, text) in [
        ("no blank line behind it", end.trim_end().to_string()),
        (
            "its type in the data alone",
            end.replacen("event: response.completed", "event: message", 1),
        ),
        ("behind one with no usage", null + &end),
    ] {
        for (store, tool) in [(true, false), (false, false), (true, true), (false, true)] {
            let mut more = form(true, tool);
            more["store"] = json!(store);
            let turn = streamed(&[created(), text.clone()]);
            let (ctx, mut asked) = asks(memory(), more, vec![turn]).await;
            drop(text_of(answer(ctx).await).await);
            let stated = asked.stated_at_the_end().await;
            assert_eq!(
                stated,
                [used(10, 20, 0)],
                "{why}, stored: {store}, a loop: {tool}"
            );
        }
    }
}

#[tokio::test]
async fn a_streamed_turn_counts_by_its_first_end_alone() {
    let (one, other) = (usage(10, 20, 0), usage(1, 2, 0));
    let completed = |usage: &Value| ends("response.completed", usage.clone());
    let incomplete = |usage: &Value| ends("response.incomplete", usage.clone());
    let named = json!({ "delta": "response.completed", "response": { "usage": one } });
    let mut long = response("completed", json!([]), one.clone());
    long["output"] = json!([{ "type": "message", "text": "long ".repeat(400_000) }]);
    let counted = used(10, 20, 0);
    for (why, events, expected) in [
        ("completed", vec![completed(&one)], counted),
        ("incomplete", vec![incomplete(&one)], counted),
        (
            "two ends",
            vec![completed(&one), completed(&other)],
            counted,
        ),
        (
            "an end behind an end",
            vec![incomplete(&one), completed(&other)],
            counted,
        ),
        (
            "a long end",
            vec![event("response.completed", json!({ "response": long }))],
            counted,
        ),
        (
            "a text that names the end",
            vec![event("response.output_text.delta", named)],
            UNKNOWN,
        ),
        (
            "failed",
            vec![ends("response.failed", one.clone())],
            UNKNOWN,
        ),
        ("no usage", vec![completed(&Value::Null)], UNKNOWN),
        ("no end", Vec::new(), UNKNOWN),
    ] {
        for tool in [false, true] {
            let turn = streamed(&[vec![created()], events.clone()].concat());
            let (ctx, mut asked) = asks(memory(), form(true, tool), vec![turn]).await;
            drop(text_of(answer(ctx).await).await);
            let stated = asked.stated_at_the_end().await;
            assert_eq!(stated, [expected], "{why}, a loop: {tool}");
        }
    }
}

/// The estimate stands for it, so a later call is not to take the estimate's place.
#[tokio::test]
async fn a_turn_without_a_usage_is_stated_as_unknown() {
    let end = || ends("response.completed", usage(10, 20, 0));
    let cut = |events: &[String]| Turn {
        end: End::Cut,
        ..streamed(events)
    };
    let ended = used(10, 20, 0);
    let last = || streamed(&[created(), end()]);
    let first = || streamed(&[calls(), end()]);
    for (why, tool, turns, expected) in [
        ("cut", false, vec![cut(&[created()])], vec![UNKNOWN]),
        (
            "cut behind its end",
            false,
            vec![cut(&[created(), end()])],
            vec![ended],
        ),
        (
            "cut behind a call",
            true,
            vec![cut(&[calls()]), last()],
            vec![UNKNOWN, ended],
        ),
        (
            "a later one, cut",
            true,
            vec![first(), cut(&[calls()]), last()],
            vec![ended, UNKNOWN, ended],
        ),
    ] {
        let (ctx, mut asked) = asks(memory(), form(true, tool), turns).await;
        let mut body = answer(ctx).await.into_body().into_data_stream();
        while let Some(Ok(_)) = body.next().await {}
        assert_eq!(asked.stated_at_the_end().await, expected, "{why}");
    }
    for stream in [false, true] {
        let turns = turns(stream, true, Value::Null, usage(10, 20, 0));
        let (ctx, mut asked) = asks(memory(), form(stream, true), turns).await;
        drop(text_of(answer(ctx).await).await);
        let stated = asked.stated_at_the_end().await;
        assert_eq!(stated, [UNKNOWN, ended], "none stated, streamed: {stream}");
    }
}

#[tokio::test]
async fn a_loop_counts_the_calls_that_ended_ahead_of_a_failure() {
    let failed = || Turn {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        ..whole(&json!({ "error": { "message": "no" }, "usage": usage(9, 9, 9) }))
    };
    for stream in [false, true] {
        let first = turns(stream, true, usage(10, 20, 0), Value::Null).remove(0);
        for (turns, expected) in [
            (vec![first, failed()], vec![used(10, 20, 0)]),
            (vec![failed()], Vec::new()),
        ] {
            let (ctx, mut asked) = asks(memory(), form(stream, true), turns).await;
            drop(text_of(answer(ctx).await).await);
            let stated = asked.stated_at_the_end().await;
            assert_eq!(stated, expected, "streamed: {stream}");
        }
    }
}

#[tokio::test]
async fn a_turn_that_the_call_limit_ends_is_counted() {
    for (stream, limit) in [(true, 0), (true, 1), (false, 0), (false, 1)] {
        let calling = |used| turns(stream, true, used, Value::Null).remove(0);
        let turns = vec![calling(usage(10, 5000, 0)), calling(usage(30, 40, 0))];
        let mut more = form(stream, true);
        more["max_tool_calls"] = json!(limit);
        let (ctx, mut asked) = asks(memory(), more, turns).await;
        drop(text_of(answer(ctx).await).await);
        let expected = &[used(10, 5000, 0), used(30, 40, 0)][..=limit];
        let stated = asked.stated_at_the_end().await;
        assert_eq!(stated, expected, "streamed: {stream}, a limit of {limit}");
    }
}

/// The provider ends the turn only once the client has its whole answer.
#[tokio::test]
async fn the_rest_of_a_turn_at_the_call_limit_is_read_behind_the_answer() {
    let turn = Turn {
        rest: ends("response.completed", usage(10, 5000, 0)),
        end: End::Held,
        ..streamed(&[calls()])
    };
    let mut more = form(true, true);
    more["max_tool_calls"] = json!(0);
    let (ctx, mut asked) = asks(memory(), more, vec![turn]).await;
    let text = timeout(Duration::from_secs(20), text_of(answer(ctx).await)).await;
    let text = text.expect("the answer does not wait for the provider");
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    asked.let_go.send_replace(true);
    assert_eq!(asked.stated_at_the_end().await, [used(10, 5000, 0)]);
}

fn told() -> (UsageSink, mpsc::UnboundedReceiver<CallUsage>) {
    let (tell, told) = mpsc::unbounded_channel();
    let sink = UsageSink(Arc::new(move |call| {
        tell.send(call).expect("the test listens");
    }));
    (sink, told)
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_answer_that_does_not_end_is_read_on_to_the_bound_alone() {
    let (sink, mut told) = told();
    let open = stream::pending::<reqwest::Result<Bytes>>();
    let read = CountedStream::new(open, Some(sink)).read_on(Duration::from_millis(50));
    let read = timeout(Duration::from_secs(20), read).await;
    read.expect("the answer is left at the bound");
    assert_eq!(told.recv().await, Some(UNKNOWN));
    assert!(logs_contain("was still open at the bound"));
}

#[tokio::test]
async fn an_event_that_does_not_end_is_kept_to_the_bound_alone() {
    let (sink, mut told) = told();
    let read = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&read);
    let part = Bytes::from(vec![b'x'; 1024 * 1024]);
    let parts = stream::repeat(part).take(64).map(move |part| {
        counted.fetch_add(1, Ordering::Relaxed);
        reqwest::Result::Ok(part)
    });
    CountedStream::new(parts, Some(sink))
        .read_on(Duration::from_secs(20))
        .await;
    assert_eq!(read.load(Ordering::Relaxed), 9, "the parts of 1 MiB");
    assert_eq!(told.recv().await, Some(UNKNOWN));
    assert_eq!(told.recv().await, None, "stated once");
}

/// What a stream of `sent` states, cut at each of `cuts`; its bytes pass unchanged.
async fn stated_of(sent: &Bytes, cuts: &[usize]) -> Vec<CallUsage> {
    let ends = cuts.iter().copied().chain([sent.len()]);
    let mut from = 0;
    let parts: Vec<_> = ends
        .map(|to| Ok(sent.slice(std::mem::replace(&mut from, to)..to)))
        .collect();
    let (sink, mut told) = told();
    let read = CountedStream::new(stream::iter(parts), Some(sink));
    let read: Vec<reqwest::Result<Bytes>> = read.collect().await;
    let read: Vec<_> = read.into_iter().map(|part| part.expect("a part")).collect();
    assert!(read.concat() == sent[..], "the same bytes");
    let mut stated = Vec::new();
    while let Some(call) = told.recv().await {
        stated.push(call);
    }
    stated
}

/// An end behind the event tells what became of it: that end counts only behind one that passes.
#[tokio::test]
async fn an_event_is_over_the_bound_by_its_length_in_every_cut() {
    let (end, delta) = ("response.completed", "response.output_text.delta");
    let behind = ends(end, usage(1, 2, 0));
    // The bytes behind the event that complete it: `\r\n\r` is a line end and an empty line.
    for (eol, closing) in [("\n", 2), ("\r\n", 3), ("\r", 2)] {
        for (kind, blank, over) in [
            (end, 0, 0),
            (end, 0, 1),
            (end, 1, 0),
            (end, 1, 1),
            (end, 2, 0),
            (end, 3, 0),
            (end, 3, 1),
            (delta, 1, 0),
            (delta, 1, 1),
        ] {
            let sized = |pad: usize| {
                let own = json!({ "usage": usage(10, 20, 0) });
                let data = json!({ "type": kind, "response": own, "pad": "x".repeat(pad) });
                format!("event: {kind}{eol}data: {data}")
            };
            let block = sized(EVENT_BOUND + over - closing - sized(0).len());
            let ahead = created().replace('\n', eol);
            let start = ahead.len() + blank * eol.len();
            let closed = start + block.len() + 2 * eol.len();
            let sent = [&ahead, &eol.repeat(blank), &block, eol, eol, &behind].concat();
            let sent = Bytes::from(sent);
            let expected = match (over, kind == end) {
                (0, true) => used(10, 20, 0),
                (0, false) => used(1, 2, 0),
                _ => UNKNOWN,
            };
            let near: Vec<_> = (ahead.len()..=start).chain(closed - 5..=closed).collect();
            for cuts in [&[], &near[..]].into_iter().chain(near.chunks(1)) {
                let stated = stated_of(&sent, cuts).await;
                let why = format!("{kind}, {blank} blank lines, {over} over, {eol:?}, {cuts:?}");
                assert_eq!(stated, [expected], "{why}");
            }
        }
    }
}

#[tokio::test]
async fn a_last_event_without_a_blank_line_counts_up_to_the_bound() {
    for eol in ["", "\n", "\r\n", "\r"] {
        let sized = |pad: usize| {
            let own = json!({ "usage": usage(10, 20, 0) });
            let data =
                json!({ "type": "response.completed", "response": own, "pad": "x".repeat(pad) });
            format!("data: {data}{eol}")
        };
        let last = Bytes::from(sized(EVENT_BOUND - sized(0).len()));
        assert_eq!(last.len(), EVENT_BOUND);
        assert_eq!(stated_of(&last, &[]).await, [used(10, 20, 0)], "{eol:?}");
    }
}

#[tokio::test]
async fn an_end_counts_alike_in_every_cut_of_every_shape() {
    let data = json!({
        "type": "response.completed",
        "response": response("completed", json!([]), usage(10, 20, 0)),
        "text": "\u{e9}\u{1f600}",
    });
    // Sent as a byte that no UTF-8 holds.
    const INVALID: char = '\u{1}';
    let untyped = json!({ "response": data["response"] });
    let pretty = serde_json::to_string_pretty(&data).expect("JSON");
    let lines: Vec<_> = pretty.lines().map(|line| format!("data: {line}")).collect();
    for shape in [
        format!("event: response.completed\ndata: {data}\n\n"),
        format!(": a comment\nid: 4\nretry: 5\ndata: {data}\n: another\n\n"),
        format!(": ping\n\n   \n\n\n\ndata:{data}\n\n"),
        format!("\u{feff}event: response.completed\ndata: {data}\n\n"),
        format!("{}\n\n", lines.join("\n")),
        format!("event:  response.completed \ndata: {untyped}\n\n"),
        format!(": {INVALID}\ndata: {data}\n\n"),
        format!("data: {data}\n: {INVALID}"),
        format!("data: {data}\n"),
        format!("data: {data}"),
    ] {
        for eol in ["\n", "\r\n", "\r"] {
            let mut sent = shape.replace('\n', eol).into_bytes();
            for byte in sent.iter_mut().filter(|byte| **byte == INVALID as u8) {
                *byte = 0xff;
            }
            let sent = Bytes::from(sent);
            let every: Vec<_> = (1..sent.len()).collect();
            for cuts in [&[], &every[..]].into_iter().chain(every.chunks(1)) {
                let stated = stated_of(&sent, cuts).await;
                assert_eq!(stated, [used(10, 20, 0)], "{shape:?}, {eol:?}, {cuts:?}");
            }
        }
    }
}

#[tokio::test]
async fn an_event_over_the_bound_changes_no_byte() {
    for tool in [false, true] {
        let turn = || {
            Turn {
            rest: "\"}\n\n".to_string() + &ends("response.completed", usage(10, 20, 0)),
            end: End::Held,
            ..streamed(&[
                created(),
                format!(
                    "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"delta\":\"{}",
                    "x".repeat(EVENT_BOUND)
                ),
            ])
        }
        };
        let (ctx, mut asked) = asks(memory(), form(true, tool), vec![turn()]).await;
        let counted = answer(ctx).await;
        asked.states(&[UNKNOWN]).await;
        asked.let_go.send_replace(true);
        let counted = text_of(counted).await;
        assert_eq!(asked.stated_at_the_end().await, [UNKNOWN], "a loop: {tool}");

        let (mut ctx, asked) = asks(memory(), form(true, tool), vec![turn()]).await;
        ctx.tenant_request_meta = Some(RouteRequestMeta::new(TenantKey::new("auth:a")));
        asked.let_go.send_replace(true);
        assert!(
            text_of(answer(ctx).await).await == counted,
            "a loop: {tool}"
        );
        assert!(counted.len() > EVENT_BOUND, "a loop: {tool}");
    }
}

#[tokio::test]
async fn a_failed_answer_states_no_usage_in_any_form() {
    let counted = used(40, 50, 0);
    for (stream, tool) in FORMS {
        for (status, expected) in [("failed", UNKNOWN), ("incomplete", counted)] {
            let mut turns = turns(stream, tool, usage(10, 20, 0), Value::Null);
            let last = turns.last_mut().expect("the last call");
            *last = if stream {
                streamed(&[
                    created(),
                    ends(&format!("response.{status}"), usage(40, 50, 0)),
                ])
            } else {
                whole(&response(status, json!([]), usage(40, 50, 0)))
            };
            let mut expected = vec![expected];
            if tool {
                expected.insert(0, used(10, 20, 0));
            }
            let (ctx, mut asked) = asks(memory(), form(stream, tool), turns).await;
            drop(text_of(answer(ctx).await).await);
            let stated = asked.stated_at_the_end().await;
            assert_eq!(
                stated, expected,
                "{status}, streamed: {stream}, a loop: {tool}"
            );
        }
    }
}

#[test]
fn a_usage_is_read_in_both_layouts_and_only_whole() {
    let classic = json!({
        "prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
        "prompt_tokens_details": { "cached_tokens": 4 },
    });
    let bare = json!({ "input_tokens": 10, "output_tokens": 20 });
    let huge = json!({ "input_tokens": u64::MAX, "output_tokens": 0 });
    for (usage, expected) in [
        (usage(10, 20, 4), Some(used(10, 20, 4))),
        (classic, Some(used(10, 20, 4))),
        (bare, Some(used(10, 20, 0))),
        (huge, Some(used(u32::MAX, 0, 0))),
        (json!({ "input_tokens": 10 }), None),
        (json!({ "output_tokens": 20 }), None),
        (json!({ "input_tokens": -1, "output_tokens": 20 }), None),
        (json!({ "input_tokens": "10", "output_tokens": 20 }), None),
        (json!("none"), None),
        (Value::Null, None),
    ] {
        assert_eq!(usage_of(&json!({ "usage": usage })), expected, "{usage}");
    }
    assert_eq!(usage_of(&json!({})), None);
}

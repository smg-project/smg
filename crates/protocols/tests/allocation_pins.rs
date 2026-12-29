//! What the Responses id generator, the read of a rerank answer, the strict
//! schema walk, the cleanup of a replayed history, the merge of the root
//! messages of a chat request, the read of the text of message evidence and
//! the path a refused body is answered with allocate, pinned at today's
//! counts, so the next change that formats an id or a path piece by piece,
//! copies the keys of an answer or the call ids of a history, builds a new
//! text for every merged message, or lets the text of the evidence grow push
//! by push, fails a test rather than moving a number inside a benchmark's
//! noise.
//! The drain of a part the transcription form does not read is pinned by
//! the bytes it holds at its peak.
//! Entry-check reads for each family, multi-turn structured requests, and
//! Responses content-part/reasoning and 128-part shapes are printed as
//! `RESULT` lines and pinned at today's calls. Messages tool pairing is pinned
//! at no allocation with at most one pending call a turn, and at one with many.
//! A separate executable, so it can declare the counting allocator the pins need.

#![expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]
#![expect(
    unsafe_code,
    reason = "a counting global allocator is the only way to see what a call allocated"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    collections::HashSet,
};

use openai_protocol::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent},
    common::strict_schema_missing_additional_properties,
    decisions::DecisionsRequest,
    rerank::RerankWorkerResponse,
    responses::{generate_id, without_outputs_of_missing_calls, ResponseInputOutputItem},
    validated::Normalizable,
};
use serde_json::{json, Value};

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
    static ASKED: Cell<usize> = const { Cell::new(0) };
}

fn ask(bytes: usize) {
    ASKED.with(|asked| asked.set(asked.get() + bytes));
}

fn hold(delta: isize) {
    let live = LIVE.with(|live| {
        live.set(live.get() + delta);
        live.get()
    });
    PEAK.with(|peak| peak.set(peak.get().max(live)));
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        ask(layout.size());
        hold(layout.size() as isize);
        // SAFETY: the same layout contract as the caller's, forwarded to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        hold(-(layout.size() as isize));
        // SAFETY: `ptr` came from `alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        ask(new_size);
        hold(new_size as isize - layout.size() as isize);
        // SAFETY: `ptr` came from `alloc` with this layout; the caller upholds `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = CALLS.with(Cell::get);
    let out = work();
    (out, CALLS.with(Cell::get) - before)
}

#[cfg(feature = "axum")]
fn peak_held_during<T>(work: impl FnOnce() -> T) -> (T, isize) {
    let start = LIVE.with(Cell::get);
    PEAK.with(|peak| peak.set(start));
    let out = work();
    (out, PEAK.with(Cell::get) - start)
}

#[test]
fn generating_an_id_allocates_once() {
    assert!(generate_id("warm").starts_with("warm_"));
    let (id, calls) = allocations_during(|| generate_id("resp"));
    eprintln!("allocation calls per generated id: {calls}");
    assert_eq!(&id[..5], "resp_");
    assert_eq!(id.len(), "resp_".len() + 50);
    assert!(
        id[5..]
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "the digits after the underscore are lowercase hex: {id}"
    );
    assert_eq!(calls, 1, "one allocation per id");
}

#[test]
fn reading_a_rerank_answer_copies_no_key() {
    let answer = r#"{"id":"rerank-1","results":[{"index":0,"relevance_score":0.9,"document":{"text":"alpha"}},{"index":1,"relevance_score":0.1,"document":{"text":"beta"}}],"usage":{"prompt_tokens":3,"total_tokens":3}}"#;
    let (response, calls) =
        allocations_during(|| serde_json::from_str::<RerankWorkerResponse>(answer));
    let response = response.expect("the answer reads");
    eprintln!("allocation calls per rerank answer of two documents: {calls}");
    assert_eq!(response.results.len(), 2);
    assert_eq!(response.results[1].document.as_deref(), Some("beta"));
    assert_eq!(calls, 8, "no allocation for a key or untagged id copy");
}

#[test]
fn an_ignored_key_of_a_rerank_answer_costs_nothing() {
    let read = |answer: &str| {
        let (response, calls) =
            allocations_during(|| serde_json::from_str::<RerankWorkerResponse>(answer));
        (response.expect("the answer reads"), calls)
    };
    let (empty, empty_calls) = read(r#"{"model":"m","object":"list","results":[]}"#);
    let (plain, plain_calls) =
        read(r#"{"results":[{"index":0,"relevance_score":0.9,"document":"alpha"}]}"#);
    let (object, object_calls) = read(
        r#"{"results":[{"index":0,"relevance_score":0.9,"document":{"title":"a","text":"alpha"}}]}"#,
    );
    eprintln!(
        "allocation calls per rerank answer: {empty_calls} for ignored keys alone, \
         {plain_calls} with a plain document, {object_calls} with a text object"
    );
    assert!(empty.results.is_empty());
    assert_eq!(plain.results[0].document.as_deref(), Some("alpha"));
    assert_eq!(object.results[0].document.as_deref(), Some("alpha"));
    assert_eq!(
        empty_calls, 0,
        "no allocation for an ignored key: 3 with owned keys"
    );
    assert_eq!(
        object_calls, plain_calls,
        "a text object costs what the plain text costs: 2 more with owned keys"
    );
}

#[test]
fn walking_a_pinned_strict_schema_allocates_nothing() {
    let schema = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "array", "items": {"type": "integer"}},
            "place": {
                "type": "object",
                "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}},
                "additionalProperties": false
            },
            "unit": {"anyOf": [{"type": "string"}, {"type": "null"}]}
        },
        "additionalProperties": false
    });
    let (missing, calls) =
        allocations_during(|| strict_schema_missing_additional_properties(&schema));
    eprintln!("allocation calls per walk of a pinned strict schema: {calls}");
    assert_eq!(missing, None);
    assert_eq!(
        calls, 0,
        "a schema that holds the rule is walked without an allocation"
    );
}

#[cfg(feature = "axum")]
#[test]
fn refusing_a_body_allocates_by_the_doublings_of_its_path() {
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use openai_protocol::validated::ValidatedJson;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime of one thread");
    let heads_of = |heads: usize| {
        ["a", "b", "c"]
            .into_iter()
            .cycle()
            .take(heads)
            .collect::<Vec<_>>()
    };
    let posted = |heads: usize| {
        let key = heads_of(heads).join(": ");
        Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(format!("{{\"metadata\":{{\"{key}\":5}}}}")))
            .expect("the request builds")
    };
    let read = |request: Request<Body>| {
        runtime.block_on(ValidatedJson::<ChatCompletionRequest>::from_request(
            request,
            &(),
        ))
    };
    assert!(read(posted(2)).is_err(), "a number is no text of metadata");
    let calls_of = |heads: usize| {
        let request = posted(heads);
        let (refused, calls) = allocations_during(|| read(request));
        let response = refused.err().expect("a number is no text of metadata");
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = runtime
            .block_on(to_bytes(response.into_body(), usize::MAX))
            .expect("the answer is read");
        let answer: Value = serde_json::from_slice(&body).expect("the answer is JSON");
        let path = format!("metadata.{}", heads_of(heads).join("."));
        assert_eq!(
            answer.pointer("/error/param").and_then(Value::as_str),
            Some(path.as_str()),
            "the path of {heads} heads holds them in order, a dot between two"
        );
        calls
    };
    let two = calls_of(2);
    let (small, large) = (calls_of(1_000), calls_of(8_000));
    eprintln!("allocation calls per refusal: {two}, {small} and {large}");
    assert!(
        small <= two + 32,
        "a longer path costs the doublings of its buffers: {small} against {two}"
    );
    assert!(
        large <= small + 8,
        "eight times the path costs three more doublings of each buffer: {large} against {small}"
    );
    assert!(
        large > small,
        "the count sees the path grow: {large} against {small}"
    );
}

#[cfg(feature = "axum")]
fn calls_and_bytes_during<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    let (calls, asked) = (CALLS.with(Cell::get), ASKED.with(Cell::get));
    let out = work();
    (
        out,
        CALLS.with(Cell::get) - calls,
        ASKED.with(Cell::get) - asked,
    )
}

/// Reads `body` as `T` through the entry check twice on one thread, once to
/// warm and once counted, prints the count as a `RESULT` line (the
/// allocation calls and the bytes asked from the posted request to the
/// parsed, normalized and validated value) and returns the accepted value
/// with its counts. A body the check refuses is the error, as the text of
/// its answer.
#[cfg(feature = "axum")]
fn read_through_entry_check<T>(
    family: &str,
    body: &'static str,
) -> Result<(T, usize, usize), String>
where
    T: serde::de::DeserializeOwned + validator::Validate + Normalizable + Send + 'static,
{
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
        http::Request,
        response::Response,
    };
    use openai_protocol::validated::ValidatedJson;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .map_err(|err| err.to_string())?;
    let posted = || {
        Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .map_err(|err| err.to_string())
    };
    let read =
        |request: Request<Body>| runtime.block_on(ValidatedJson::<T>::from_request(request, &()));
    let refusal = |refused: Response| {
        runtime
            .block_on(to_bytes(refused.into_body(), usize::MAX))
            .map_or_else(
                |err| err.to_string(),
                |answer| String::from_utf8_lossy(&answer).into_owned(),
            )
    };
    // Warm: what the first read of a thread sets up is not the count's.
    read(posted()?).map_err(refusal)?;
    let request = posted()?;
    let (accepted, calls, bytes) = calls_and_bytes_during(|| read(request));
    let ValidatedJson(value) = accepted.map_err(refusal)?;
    eprintln!("RESULT family={family} calls={calls} bytes={bytes}");
    Ok((value, calls, bytes))
}

/// Pins the allocation calls of `family` at `pinned`, today's count. A count
/// that falls fails as one that rises does, so a change that saves an
/// allocation lowers the pin with it, and a read that moves to another
/// thread, where the counters of this one do not see it, fails rather than
/// passing as a saving.
#[cfg(feature = "axum")]
fn assert_entry_check_pin(family: &str, calls: usize, bytes: usize, pinned: usize) {
    assert_eq!(
        calls, pinned,
        "a {family} request reads through the entry check in {calls} allocation calls \
         ({bytes} bytes), {pinned} pinned: a count that falls lowers the pin with it"
    );
}

#[cfg(feature = "axum")]
fn entry_check_allocations<T>(family: &str, pinned: usize, body: &'static str) -> Result<(), String>
where
    T: serde::de::DeserializeOwned + validator::Validate + Normalizable + Send + 'static,
{
    let (_, calls, bytes) = read_through_entry_check::<T>(family, body)?;
    assert_entry_check_pin(family, calls, bytes, pinned);
    Ok(())
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_chat_request_through_the_entry_check() {
    entry_check_allocations::<ChatCompletionRequest>(
        "chat",
        5,
        r#"{"model":"m","messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Hello!"}]}"#,
    )
    .expect("the body is accepted");
}

/// A chat request carrying system-message `tools`, assistant `reasoning_content`,
/// and unknown message keys across all four `via`-read roles so a return to
/// `#[serde(flatten)]` buffering fails CI. A message's unknown keys are kept
/// for the request written back (#10949): its first costs four calls, its
/// name, the two tables of the map and the map's `Arc`.
#[cfg(feature = "axum")]
#[test]
fn reading_a_chat_request_with_message_extensions_through_the_entry_check() {
    entry_check_allocations::<ChatCompletionRequest>(
        "chat-message-extensions",
        31,
        r#"{"model":"m","messages":[{"role":"system","content":"You are a helpful assistant.","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]},{"role":"developer","content":"Be brief.","ww":1},{"role":"user","content":"Hello!","zz":1},{"role":"assistant","content":"Done.","reasoning_content":"step","yy":1}]}"#,
    )
    .expect("the body is accepted");
}
#[cfg(feature = "axum")]
#[test]
fn reading_a_chat_request_with_a_tool_through_the_entry_check() {
    entry_check_allocations::<ChatCompletionRequest>(
        "chat-tools",
        34,
        r#"{"model":"m","messages":[{"role":"user","content":"What is the weather like in Boston today?"}],"tools":[{"type":"function","function":{"name":"get_current_weather","description":"Get the current weather in a given location","parameters":{"type":"object","properties":{"location":{"type":"string","description":"The city and state, e.g. San Francisco, CA"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]}}}],"tool_choice":"auto"}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_completion_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::completion::CompletionRequest>(
        "completion",
        3,
        r#"{"model":"m","prompt":"Say this is a test","max_tokens":7,"temperature":0}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_generate_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::generate::GenerateRequest>(
        "generate",
        3,
        r#"{"model":"m","text":"The capital of France is","sampling_params":{"max_new_tokens":16,"temperature":0}}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_responses_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::responses::ResponsesRequest>(
        "responses",
        3,
        r#"{"model":"m","input":"Tell me a three sentence bedtime story about a unicorn."}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_messages_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::messages::CreateMessageRequest>(
        "messages",
        4,
        r#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":"Hello, world"}]}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_an_embeddings_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::embedding::EmbeddingRequest>(
        "embeddings",
        4,
        r#"{"model":"m","input":"The food was delicious and the waiter was friendly.","encoding_format":"float"}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_rerank_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::rerank::RerankRequest>(
        "rerank",
        6,
        r#"{"model":"m","query":"What is the capital of France?","documents":["Paris is the capital of France.","Berlin is the capital of Germany."]}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_tokenize_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::tokenize::TokenizeRequest>(
        "tokenize",
        3,
        r#"{"model":"m","prompt":"Hello, world"}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_classify_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::classify::ClassifyRequest>(
        "classify",
        3,
        r#"{"model":"m","input":"I loved this film."}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_an_interactions_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::interactions::InteractionsRequest>(
        "interactions",
        3,
        r#"{"model":"m","input":"Tell me a short joke."}"#,
    )
    .expect("the body is accepted");
    let late_esc: &'static str =
        Box::leak(format!(r#"{{"model":"m","input":"{}\n"}}"#, "a".repeat(4096)).into_boxed_str());
    entry_check_allocations::<openai_protocol::interactions::InteractionsRequest>(
        "interactions-4k-late-esc",
        3,
        late_esc,
    )
    .expect("the 4k late-escape body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_decisions_request_through_the_entry_check() {
    entry_check_allocations::<DecisionsRequest>(
        "decisions",
        5,
        r#"{"model":"m","input":"The food was delicious and the waiter was friendly.","questions":[{"type":"predicate","instructions":"Is this review positive?"}]}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_system_one_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::systemone::SystemOneRequest>(
        "systemone",
        7,
        r#"{"model":"m","state":"The connection failed again after the update.","questions":{"urgent":{"type":"noul","instructions":"Is it urgent?"}}}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_realtime_session_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::realtime_session::RealtimeSessionCreateRequest>(
        "realtime-session",
        3,
        r#"{"type":"realtime","model":"m"}"#,
    )
    .expect("the body is accepted");
    entry_check_allocations::<openai_protocol::realtime_session::RealtimeSessionCreateRequest>(
        "realtime-session-reversed",
        3,
        r#"{"model":"m","type":"realtime"}"#,
    )
    .expect("the reversed-order body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_an_empty_conversations_body_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::validated::ValueBody>(
        "conversations-empty",
        1,
        "{}",
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_structured_requests_through_the_entry_check() {
    use openai_protocol::{
        common::ContentPart,
        messages::{CreateMessageRequest, InputContent, InputContentBlock},
        responses::{ResponseContentPart, ResponseInput, ResponsesRequest, StringOrContentParts},
    };

    const CHAT_STRUCTURED: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"What city is in this photo, and what is the weather there?"},{"type":"image_url","image_url":{"url":"https://example.com/boston.jpg","detail":"auto"}}]},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"location\":\"Boston, MA\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"{\"temp_c\":18,\"condition\":\"sunny\"}"},{"role":"user","content":"Should I bring a jacket?"}]}"#;
    const MESSAGES_STRUCTURED: &str = r#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":[{"type":"text","text":"Check the weather in Boston and suggest what to wear."}]},{"role":"assistant","content":[{"type":"text","text":"I will check the current weather in Boston."},{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{"location":"Boston, MA","unit":"celsius"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_01","content":"18 C and sunny"}]},{"role":"assistant","content":[{"type":"text","text":"It is 18 C and sunny in Boston, so a light layer is enough."}]},{"role":"user","content":[{"type":"text","text":"What about tonight?"}]}]}"#;
    const RESPONSES_STRUCTURED: &str = r#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"What city is in this photo, and what is the weather there?"},{"type":"input_image","image_url":"https://example.com/boston.jpg","detail":"auto"}]},{"type":"reasoning","id":"rs_01","summary":[{"type":"summary_text","text":"Identify Boston from the skyline and look up the forecast."}],"status":"completed"},{"type":"function_call","id":"fc_01","call_id":"call_1","name":"get_weather","arguments":"{\"location\":\"Boston, MA\"}","status":"completed"},{"type":"function_call_output","call_id":"call_1","output":"{\"temp_c\":18,\"condition\":\"sunny\"}"},{"type":"message","id":"msg_01","role":"assistant","status":"completed","content":[{"type":"output_text","text":"That is Boston, where it is currently 18 C and sunny.","annotations":[]}]},{"type":"message","role":"user","content":[{"type":"input_text","text":"Should I bring a jacket?"}]}]}"#;

    let (chat_req, chat_calls, chat_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-structured", CHAT_STRUCTURED)
            .expect("the chat-structured body is accepted");
    let (msg_req, msg_calls, msg_bytes) = read_through_entry_check::<CreateMessageRequest>(
        "messages-structured",
        MESSAGES_STRUCTURED,
    )
    .expect("the messages-structured body is accepted");
    let (resp_req, resp_calls, resp_bytes) =
        read_through_entry_check::<ResponsesRequest>("responses-structured", RESPONSES_STRUCTURED)
            .expect("the responses-structured body is accepted");

    let total_calls = chat_calls + msg_calls + resp_calls;
    let total_bytes = chat_bytes + msg_bytes + resp_bytes;
    eprintln!("RESULT family=structured-total calls={total_calls} bytes={total_bytes}");

    assert_eq!(chat_req.messages.len(), 4);
    assert!(matches!(
        &chat_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(parts.as_slice(), [ContentPart::Text { .. }, ContentPart::ImageUrl { .. }])
            && parts.capacity() == parts.len()
    ));
    assert!(matches!(
        &chat_req.messages[1],
        ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } if calls.len() == 1 && calls.capacity() == calls.len()
    ));
    assert!(matches!(&chat_req.messages[2], ChatMessage::Tool { .. }));
    assert!(matches!(
        &chat_req.messages[3],
        ChatMessage::User {
            content: MessageContent::Text(_),
            ..
        }
    ));

    assert_eq!(msg_req.messages.len(), 5);
    assert!(matches!(
        &msg_req.messages[0].content,
        InputContent::Blocks(blocks) if matches!(blocks.as_slice(), [InputContentBlock::Text(_)])
    ));
    assert!(matches!(
        &msg_req.messages[1].content,
        InputContent::Blocks(blocks)
            if matches!(blocks.as_slice(), [InputContentBlock::Text(_), InputContentBlock::ToolUse(_)])
    ));
    assert!(matches!(
        &msg_req.messages[2].content,
        InputContent::Blocks(blocks) if matches!(blocks.as_slice(), [InputContentBlock::ToolResult(_)])
    ));
    assert!(matches!(
        &msg_req.messages[3].content,
        InputContent::Blocks(blocks) if matches!(blocks.as_slice(), [InputContentBlock::Text(_)])
    ));
    assert!(matches!(
        &msg_req.messages[4].content,
        InputContent::Blocks(blocks) if matches!(blocks.as_slice(), [InputContentBlock::Text(_)])
    ));

    let ResponseInput::Items(items) = &resp_req.input else {
        panic!("expected ResponseInput::Items, got {:?}", resp_req.input);
    };
    assert_eq!(items.len(), 6);
    assert!(matches!(
        &items[0],
        ResponseInputOutputItem::SimpleInputMessage {
            content: StringOrContentParts::Array(parts),
            ..
        } if matches!(
            parts.as_slice(),
            [ResponseContentPart::InputText { .. }, ResponseContentPart::InputImage { .. }]
        )
    ));
    assert!(matches!(
        &items[1],
        ResponseInputOutputItem::Reasoning { summary, .. } if summary.len() == 1
    ));
    assert!(matches!(
        &items[2],
        ResponseInputOutputItem::FunctionToolCall { .. }
    ));
    assert!(matches!(
        &items[3],
        ResponseInputOutputItem::FunctionCallOutput { .. }
    ));
    assert!(matches!(
        &items[4],
        ResponseInputOutputItem::Message { content, .. }
            if matches!(content.as_slice(), [ResponseContentPart::OutputText { .. }])
    ));
    assert!(matches!(
        &items[5],
        ResponseInputOutputItem::SimpleInputMessage {
            content: StringOrContentParts::Array(parts),
            ..
        } if matches!(parts.as_slice(), [ResponseContentPart::InputText { .. }])
    ));

    assert_entry_check_pin("chat-structured", chat_calls, chat_bytes, 16);
    assert_entry_check_pin("messages-structured", msg_calls, msg_bytes, 22);
    assert_entry_check_pin("responses-structured", resp_calls, resp_bytes, 26);
}

/// Pins `ResponseContentPart`, `SummaryTextContent`, and
/// `ResponseReasoningContent` variants in leading-`type` and sorted-key orders.
#[cfg(feature = "axum")]
#[test]
fn reading_responses_parts_and_reasoning_shapes_through_the_entry_check() {
    use openai_protocol::responses::{
        ResponseContentPart, ResponseInput, ResponseReasoningContent, ResponsesRequest,
        StringOrContentParts, SummaryTextContent,
    };

    const LEADING_TYPE: &str = r#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"},{"type":"input_image","image_url":"https://example.com/a.jpg","detail":"auto"},{"type":"input_file","filename":"a.pdf","detail":"high"},{"type":"refusal","refusal":"no"}]},{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"sum"}],"content":[{"type":"reasoning_text","text":"step"}]},{"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"done","annotations":[{"type":"container_file_citation","container_id":"c1","file_id":"f1","filename":"a.txt","start_index":0,"end_index":4}]}]},{"type":"function_call_output","call_id":"c1","output":[{"type":"input_text","text":"ok"}]}]}"#;
    const SORTED_KEYS: &str = r#"{"model":"m","input":[{"content":[{"text":"hello","type":"input_text"},{"detail":"auto","image_url":"https://example.com/a.jpg","type":"input_image"},{"detail":{"high":{}},"file_data":"AA==","file_id":"f1","file_url":"https://example.com/a.pdf","filename":"a.pdf","type":"input_file"},{"refusal":"no","type":"refusal"}],"role":"user","type":"message"},{"content":[{"text":"step","type":"reasoning_text"}],"id":"rs_1","summary":[{"text":"sum","type":"summary_text"}],"type":"reasoning"},{"content":[{"annotations":[{"container_id":"c1","end_index":4,"file_id":"f1","filename":"a.txt","start_index":0,"type":"container_file_citation"}],"text":"done","type":"output_text"}],"id":"msg_1","role":"assistant","type":"message"},{"call_id":"c1","output":[{"text":"ok","type":"input_text"}],"type":"function_call_output"}]}"#;

    let mut results = Vec::new();
    for (family, body, pinned) in [
        ("responses-parts-all-variants", LEADING_TYPE, 51),
        ("responses-parts-sorted-keys", SORTED_KEYS, 52),
    ] {
        let (req, calls, bytes) = read_through_entry_check::<ResponsesRequest>(family, body)
            .expect("the responses parts shape is accepted");
        let ResponseInput::Items(items) = &req.input else {
            panic!("expected ResponseInput::Items, got {:?}", req.input);
        };
        assert_eq!(items.len(), 4);
        assert!(matches!(
            &items[0],
            ResponseInputOutputItem::SimpleInputMessage {
                content: StringOrContentParts::Array(parts),
                ..
            } if matches!(
                parts.as_slice(),
                [
                    ResponseContentPart::InputText { .. },
                    ResponseContentPart::InputImage { .. },
                    ResponseContentPart::InputFile { .. },
                    ResponseContentPart::Refusal { .. },
                ]
            )
        ));
        assert!(matches!(
            &items[1],
            ResponseInputOutputItem::Reasoning { summary, content, .. }
                if matches!(summary.as_slice(), [SummaryTextContent::SummaryText { .. }])
                    && matches!(content.as_slice(), [ResponseReasoningContent::ReasoningText { .. }])
        ));
        assert!(matches!(
            &items[2],
            ResponseInputOutputItem::Message { content, .. }
                if matches!(content.as_slice(), [ResponseContentPart::OutputText { .. }])
        ));
        assert!(matches!(
            &items[3],
            ResponseInputOutputItem::FunctionCallOutput {
                output: StringOrContentParts::Array(parts),
                ..
            } if matches!(parts.as_slice(), [ResponseContentPart::InputText { .. }])
        ));
        results.push((family, calls, bytes, pinned));
    }
    for (family, calls, bytes, pinned) in results {
        assert_entry_check_pin(family, calls, bytes, pinned);
    }
}

/// Pins 128-part Responses messages: one-shot preallocation (within 1 MiB) and
/// direct sequence-form reads, plus no output preallocation on part-0 refusal.
#[cfg(feature = "axum")]
#[test]
fn reading_a_128_part_responses_message_preallocates_lazily_without_doubling() {
    use axum::{
        body::Body,
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use bytes::Bytes;
    use openai_protocol::{
        responses::{ResponseInput, ResponsesRequest},
        validated::ValidatedJson,
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ExpectShape {
        Refusal,
        Message,
        SimpleSlice,
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime of one thread");
    let run = |family: &str, body: Bytes, expected: ExpectShape| -> (usize, usize) {
        let expect_ok = expected != ExpectShape::Refusal;
        let posted = || {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body.clone()))
                .expect("the request builds")
        };
        let read = |request: Request<Body>| {
            runtime.block_on(ValidatedJson::<ResponsesRequest>::from_request(
                request,
                &(),
            ))
        };
        // Warm outside the counted region, checking the outcome matches.
        let warm = read(posted());
        assert_eq!(warm.is_ok(), expect_ok, "{family} warm outcome");
        let request = posted();
        let (outcome, calls, bytes) = calls_and_bytes_during(|| read(request));
        match outcome {
            Ok(ValidatedJson(req)) => {
                let ResponseInput::Items(items) = &req.input else {
                    panic!("expected ResponseInput::Items");
                };
                match expected {
                    ExpectShape::Message => assert!(matches!(
                        items.as_slice(),
                        [ResponseInputOutputItem::Message { content, .. }] if content.len() == 128
                    )),
                    ExpectShape::SimpleSlice => assert!(matches!(
                        items.as_slice(),
                        [ResponseInputOutputItem::SimpleInputMessage {
                            content: openai_protocol::responses::StringOrContentParts::Array(parts),
                            ..
                        }] if parts.len() == 128 && parts.capacity() == 128
                    )),
                    ExpectShape::Refusal => panic!("{family} should refuse"),
                }
            }
            Err(resp) => {
                assert!(!expect_ok, "{family} should accept");
                assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{family} status");
            }
        }
        eprintln!("RESULT family={family} calls={calls} bytes={bytes}");
        (calls, bytes)
    };

    let seq_parts: String = (0..128)
        .map(|i| format!(r#"["input_text","part {i} payload text"]"#))
        .collect::<Vec<_>>()
        .join(",");
    let seq_body = Bytes::from(format!(
        r#"{{"model":"m","input":[{{"type":"message","id":"msg_1","role":"assistant","content":[{seq_parts}]}}]}}"#
    ));
    let slice_parts: String = (0..128)
        .map(|i| match i {
            0 => r#"["input_text","part 0 payload text"]"#.to_string(),
            _ => format!(r#"{{"type":"input_text","text":"part {i} payload text"}}"#),
        })
        .collect::<Vec<_>>()
        .join(",");
    let slice_body = Bytes::from(format!(
        r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{slice_parts}]}}]}}"#
    ));
    let refusal_tail: String = (0..127)
        .map(|i| format!(r#"{{"type":"input_text","text":"t{i}"}}"#))
        .collect::<Vec<_>>()
        .join(",");
    let refusal_body = Bytes::from(format!(
        r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{{"type":"unknown_part","text":"hi"}},{refusal_tail}]}}]}}"#
    ));

    let (seq_calls, seq_bytes) = run("responses-parts-seq-128", seq_body, ExpectShape::Message);
    let (slice_calls, slice_bytes) = run(
        "responses-parts-slice-128",
        slice_body,
        ExpectShape::SimpleSlice,
    );
    let (refusal_calls, refusal_bytes) = run(
        "responses-parts-refusal-128",
        refusal_body,
        ExpectShape::Refusal,
    );
    assert_entry_check_pin("responses-parts-seq-128", seq_calls, seq_bytes, 525);
    assert_entry_check_pin("responses-parts-slice-128", slice_calls, slice_bytes, 270);
    assert_entry_check_pin(
        "responses-parts-refusal-128",
        refusal_calls,
        refusal_bytes,
        873,
    );

    let zeros = ",0".repeat(100_000);
    let first_bad = Bytes::from(format!(
        r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[0{zeros}]}}]}}"#
    ));
    let second_bad = Bytes::from(format!(
        r#"{{"model":"m","input":[{{"type":"message","role":"user","content":[{{"type":"input_text","text":"ok"}}{zeros}]}}]}}"#
    ));
    let (_, first_bad_bytes) = run(
        "responses-parts-first-refusal-100k",
        first_bad,
        ExpectShape::Refusal,
    );
    let (_, second_bad_bytes) = run(
        "responses-parts-second-refusal-100k",
        second_bad,
        ExpectShape::Refusal,
    );
    let extra = second_bad_bytes.saturating_sub(first_bad_bytes);
    assert!(
        extra <= 1024 * 1024 + 4096,
        "second-element refusal must cap slice preallocation at 1 MiB, added {extra} B \
         (first={first_bad_bytes} B, second={second_bad_bytes} B)"
    );
}

/// The call id of the `index`th call of [`history`].
fn call_id(index: usize) -> String {
    format!("call_{index:024}")
}

fn history(calls: usize, answered: bool) -> Value {
    let mut items = vec![json!({"type": "message", "id": "msg_1", "role": "user",
        "content": [{"type": "input_text", "text": "hi"}]})];
    for index in 0..calls {
        let call = json!({"type": "function_call", "call_id": call_id(index), "name": "calc",
            "arguments": "{}", "status": "completed"});
        items.push(call);
        if answered {
            let output = json!({"type": "function_call_output", "call_id": call_id(index),
                "output": "1"});
            items.push(output);
        }
    }
    Value::Array(items)
}

#[test]
fn cleaning_a_history_with_no_tool_output_allocates_nothing() {
    let items: Vec<ResponseInputOutputItem> =
        serde_json::from_value(history(64, false)).expect("the items deserialize");
    let before = serde_json::to_value(&items).expect("the items serialize");
    let (kept, calls) = allocations_during(|| without_outputs_of_missing_calls(items));
    eprintln!("allocation calls per cleanup of 64 calls with no output: {calls}");
    assert_eq!(
        serde_json::to_value(&kept).expect("the items serialize"),
        before
    );
    assert_eq!(
        calls, 0,
        "a history with no tool output is handed back as it came"
    );
}

#[test]
fn cleaning_a_history_with_nothing_to_remove_copies_no_call_id() {
    let items: Vec<ResponseInputOutputItem> =
        serde_json::from_value(history(64, true)).expect("the items deserialize");
    let before = serde_json::to_value(&items).expect("the items serialize");
    // Read the set's growth here so the pin does not rest on the hash table's growth rule; the
    // filter keeps the iterator's lower size hint at zero, as the cleanup's `filter_map` does, so
    // the set grows step by step.
    let ids: Vec<String> = (0..64).map(call_id).collect();
    let (set, set_calls) = allocations_during(|| {
        ids.iter()
            .filter(|id| !id.is_empty())
            .map(String::as_str)
            .collect::<HashSet<&str>>()
    });
    assert_eq!(set.len(), 64);
    let (kept, calls) = allocations_during(|| without_outputs_of_missing_calls(items));
    eprintln!(
        "allocation calls per cleanup of 64 answered calls: {calls} (the set of borrowed ids alone: {set_calls})"
    );
    assert_eq!(
        serde_json::to_value(&kept).expect("the items serialize"),
        before
    );
    assert_eq!(
        calls, set_calls,
        "the set of the borrowed ids alone: no mask is built and no id is copied"
    );
}

#[test]
fn merging_root_messages_allocates_by_the_doublings_not_by_the_root() {
    let text = "r".repeat(100);
    let request = |roots: usize| -> ChatCompletionRequest {
        let mut messages = vec![json!({"role": "user", "content": "hi"})];
        messages.extend((0..roots).map(|_| json!({"role": "root", "content": text})));
        serde_json::from_value(json!({"model": "MiniMax-M3", "messages": messages}))
            .expect("the request deserializes")
    };
    request(2).normalize();
    let calls_of = |roots: usize| {
        let mut req = request(roots);
        let expected = vec![text.as_str(); roots].join("\n\n");
        let ((), calls) = allocations_during(|| req.normalize());
        assert_eq!(req.messages.len(), 2, "one root and the user message");
        assert!(
            matches!(
                req.messages.first(),
                Some(ChatMessage::Root { content: MessageContent::Text(joined), .. })
                    if *joined == expected
            ),
            "the texts of {roots} roots in order, a blank line between two"
        );
        calls
    };
    let two = calls_of(2);
    let (small, large) = (calls_of(1_000), calls_of(8_000));
    eprintln!(
        "allocation calls per normalize of 2, of 1,000 and of 8,000 root messages: {two}, {small} and {large}"
    );
    assert!(
        small <= two + 32,
        "1,000 roots cost the doublings of two buffers over two roots: {small} against {two}"
    );
    assert!(
        large <= small + 8,
        "eight times the roots cost three more doublings of each buffer: {large} against {small}"
    );
}

#[test]
fn reading_the_text_of_message_evidence_allocates_once() {
    let read = |input: Value| {
        let req: DecisionsRequest = serde_json::from_value(json!({
            "model": "decision-model",
            "input": input,
            "questions": [{"type": "predicate", "instructions": "Is this positive?"}]
        }))
        .expect("the request deserializes");
        allocations_during(|| req.input.text())
    };
    let image = json!({"type": "input_image", "image_url": "data:image/png;base64,AA=="});
    let empty = json!({"type": "input_text", "text": ""});

    let (joined, calls) = read(json!([
        {"role": "user", "content": "text 0"},
        {"role": "user", "content": [
            {"type": "input_text", "text": "part 1"},
            image,
            empty,
            {"type": "input_text", "text": "tail"}
        ]}
    ]));
    assert_eq!(joined, "text 0 part 1 tail");
    assert_eq!(
        (calls, joined.capacity()),
        (1, joined.len()),
        "the text of two messages is one buffer of its size"
    );

    let (alone, calls) = read(json!([
        {"role": "user", "content": [empty, {"type": "input_text", "text": "only"}, image]}
    ]));
    assert_eq!(alone, "only");
    assert_eq!(
        (calls, alone.capacity()),
        (1, alone.len()),
        "a text that stands alone is one buffer of its size"
    );

    let (none, calls) = read(json!([{"role": "user", "content": [image, empty]}]));
    assert_eq!((none.as_str(), calls), ("", 0), "no text, no buffer");
}

#[test]
fn validating_messages_tool_pairing_with_at_most_one_pending_call_allocates_nothing() {
    use openai_protocol::messages::CreateMessageRequest;
    use validator::Validate;

    let req: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Check the weather."}]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Boston"}}
            ]},
            {"role": "system", "content": "stay brief"},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": "18 C"}
            ]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_02", "name": "get_weather", "input": {"city": "Boston"}},
                {"type": "tool_use", "id": "toolu_02", "name": "get_weather", "input": {"city": "Boston"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_02", "content": "18 C"}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "It is 18 C."}]},
            {"role": "user", "content": "Thanks"}
        ]
    }))
    .expect("the request deserializes");

    req.validate().expect("the request is valid");
    let (result, calls) = allocations_during(|| req.validate());
    result.expect("the request is valid");
    eprintln!("allocation calls per messages validation with 0/1 pending tool call: {calls}");
    assert_eq!(
        calls, 0,
        "tool pairing with at most one pending call per turn allocates nothing"
    );
}

#[test]
fn validating_messages_tool_pairing_with_many_pending_calls_allocates_once() {
    use openai_protocol::messages::CreateMessageRequest;
    use validator::Validate;

    // 29 is one past what a 32-bucket table holds (28), so a map sized even one id short regrows.
    let calls_count = 29usize;
    let uses: Vec<Value> = (0..calls_count)
        .map(|i| {
            json!({"type": "tool_use", "id": format!("toolu_{i:02}"), "name": "f", "input": {}})
        })
        .collect();
    let results: Vec<Value> = (0..calls_count)
        .map(|i| {
            json!({"type": "tool_result", "tool_use_id": format!("toolu_{i:02}"), "content": "ok"})
        })
        .collect();
    let req: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": uses},
            {"role": "user", "content": results}
        ]
    }))
    .expect("the request deserializes");

    req.validate().expect("the request is valid");
    let (result, calls) = allocations_during(|| req.validate());
    result.expect("the request is valid");
    eprintln!(
        "allocation calls per messages validation with {calls_count} pending tool calls: {calls}"
    );
    assert_eq!(
        calls, 1,
        "tool pairing with multiple pending calls pre-sizes one HashMap without rehashing"
    );
}

#[cfg(feature = "axum")]
#[test]
fn draining_an_ignored_part_holds_a_chunk_not_the_part() {
    use std::{
        convert::Infallible,
        pin::Pin,
        task::{Context, Poll},
    };

    use axum::{
        body::Body,
        extract::DefaultBodyLimit,
        handler::Handler,
        http::{Request, StatusCode},
    };
    use bytes::Bytes;
    use openai_protocol::multipart::AudioTranscriptionMultipart;

    const BOUNDARY: &str = "pinboundary";
    const FRAME: usize = 64 << 10;

    struct Arriving {
        head: Option<Bytes>,
        left: usize,
        tail: Option<Bytes>,
        polled: bool,
    }

    impl http_body::Body for Arriving {
        type Data = Bytes;
        type Error = Infallible;

        fn poll_frame(
            mut self: Pin<&mut Self>,
            cx: &mut Context<'_>,
        ) -> Poll<Option<Result<http_body::Frame<Bytes>, Infallible>>> {
            if !self.polled {
                self.polled = true;
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }
            self.polled = false;
            let frame = if let Some(head) = self.head.take() {
                head
            } else if self.left > 0 {
                let len = self.left.min(FRAME);
                self.left -= len;
                Bytes::from(vec![b'x'; len])
            } else if let Some(tail) = self.tail.take() {
                tail
            } else {
                return Poll::Ready(None);
            };
            Poll::Ready(Some(Ok(http_body::Frame::data(frame))))
        }
    }

    let form = |ignored: usize| {
        let head = format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nm\r\n\
             --{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRIFFWAVE\r\n\
             --{BOUNDARY}\r\nContent-Disposition: form-data; name=\"extra\"; filename=\"x.bin\"\r\n\r\n"
        );
        let body = Arriving {
            head: Some(Bytes::from(head)),
            left: ignored,
            tail: Some(Bytes::from(format!("\r\n--{BOUNDARY}--\r\n"))),
            polled: false,
        };
        Request::builder()
            .method("POST")
            .header(
                "content-type",
                format!("multipart/form-data; boundary={BOUNDARY}"),
            )
            .body(Body::new(body))
            .expect("the request builds")
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime of one thread");
    let handler = (|form: AudioTranscriptionMultipart| async move {
        assert_eq!(
            form.audio.bytes.as_ref(),
            b"RIFFWAVE",
            "the audio part is read"
        );
        StatusCode::OK
    })
    .layer(DefaultBodyLimit::max(32 << 20));
    let held = |ignored: usize| {
        let request = form(ignored);
        let (response, peak) =
            peak_held_during(|| runtime.block_on(Handler::call(handler.clone(), request, ())));
        assert_eq!(response.status(), StatusCode::OK);
        peak
    };
    held(FRAME);
    let (one, sixteen) = (held(1 << 20), held(16 << 20));
    eprintln!("peak bytes held draining an ignored part of 1 MiB and 16 MiB: {one} and {sixteen}");
    assert!(
        sixteen <= one + FRAME as isize,
        "a part sixteen times larger holds no more than one frame more: {sixteen} against {one}"
    );
}

/// Deserializing each of the six `Arc<String>` media fields allocates directly
/// into `Arc::new` without serde's intermediate `Box<String>` allocation.
#[test]
fn deserializing_media_arc_strings_skips_the_temporary_box() {
    use openai_protocol::{
        common::{AudioUrl, ImageUrl, InputAudio, VideoUrl},
        messages::ImageSource,
    };

    let (img, img_calls) = allocations_during(|| {
        serde_json::from_str::<ImageUrl>(r#"{"url":"https://example.com/a.jpg"}"#)
            .expect("image_url deserializes")
    });
    let (aud, aud_calls) = allocations_during(|| {
        serde_json::from_str::<AudioUrl>(r#"{"url":"https://example.com/a.wav"}"#)
            .expect("audio_url deserializes")
    });
    let (in_aud, in_aud_calls) = allocations_during(|| {
        serde_json::from_str::<InputAudio>(r#"{"data":"UklGRg==","format":"wav"}"#)
            .expect("input_audio deserializes")
    });
    let (vid, vid_calls) = allocations_during(|| {
        serde_json::from_str::<VideoUrl>(r#"{"url":"https://example.com/a.mp4"}"#)
            .expect("video_url deserializes")
    });
    let (src_b64, src_b64_calls) = allocations_during(|| {
        serde_json::from_str::<ImageSource>(
            r#"{"type":"base64","media_type":"image/png","data":"iVBORw=="}"#,
        )
        .expect("base64 image source deserializes")
    });
    let (src_url, src_url_calls) = allocations_during(|| {
        serde_json::from_str::<ImageSource>(r#"{"type":"url","url":"https://example.com/i.png"}"#)
            .expect("url image source deserializes")
    });

    eprintln!(
        "allocation calls per media Arc<String> read: image_url {img_calls}, audio_url {aud_calls}, input_audio {in_aud_calls}, video_url {vid_calls}, image_source_base64 {src_b64_calls}, image_source_url {src_url_calls}"
    );
    assert_eq!(img.url.as_str(), "https://example.com/a.jpg");
    assert_eq!(aud.url.as_str(), "https://example.com/a.wav");
    assert_eq!(in_aud.data.as_str(), "UklGRg==");
    assert_eq!(in_aud.format, "wav");
    assert_eq!(vid.url.as_str(), "https://example.com/a.mp4");
    assert!(
        matches!(src_b64, ImageSource::Base64 { ref data, ref media_type } if data.as_str() == "iVBORw==" && media_type == "image/png")
    );
    assert!(
        matches!(src_url, ImageSource::Url { ref url } if url.as_str() == "https://example.com/i.png")
    );

    assert_eq!(img_calls, 2, "String buffer + ArcInner, no temporary Box");
    assert_eq!(aud_calls, 2, "String buffer + ArcInner, no temporary Box");
    assert_eq!(
        in_aud_calls, 3,
        "data buffer + ArcInner + format buffer, no temporary Box"
    );
    assert_eq!(vid_calls, 2, "String buffer + ArcInner, no temporary Box");
    assert_eq!(
        src_b64_calls, 4,
        "tagged Content buffer + media_type + data + ArcInner, no temporary Box"
    );
    assert_eq!(
        src_url_calls, 3,
        "tagged Content buffer + url + ArcInner, no temporary Box"
    );
}

#[cfg(feature = "axum")]
#[test]
fn nested_tag_last_documents_and_tool_results_allocate_linearly() {
    use axum::{body::Body, extract::FromRequest, http::Request};
    use bytes::Bytes;
    use openai_protocol::{messages::CountMessageTokensRequest, validated::ValidatedJson};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime of one thread");
    let count_calls = |body: Bytes| -> usize {
        let posted = || {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body.clone()))
                .expect("the request builds")
        };
        let read = |request: Request<Body>| {
            runtime
                .block_on(ValidatedJson::<CountMessageTokensRequest>::from_request(
                    request,
                    &(),
                ))
                .expect("nested count_tokens request parses")
        };
        let _ = read(posted());
        let request = posted();
        let (_, calls, _) = calls_and_bytes_during(|| read(request));
        calls
    };

    let wrap_seq_doc = |depth: usize| -> Bytes {
        let mut block = r#"{"type":"text","text":"leaf"}"#.to_string();
        for _ in 0..depth {
            block = format!(r#"{{"source":["content",[{block}]],"type":"document"}}"#);
        }
        Bytes::from(format!(
            r#"{{"model":"claude-3-5-sonnet","messages":[{{"role":"user","content":[{block}]}}]}}"#
        ))
    };
    let (seq_4, seq_8, seq_16) = (
        count_calls(wrap_seq_doc(4)),
        count_calls(wrap_seq_doc(8)),
        count_calls(wrap_seq_doc(16)),
    );
    eprintln!("nested sequence DocumentSource calls: d4={seq_4}, d8={seq_8}, d16={seq_16}");
    assert!(
        seq_16.saturating_sub(seq_8) <= 2 * seq_8.saturating_sub(seq_4) + 8,
        "sequence DocumentSource buffering must grow linearly (d4={seq_4}, d8={seq_8}, d16={seq_16})"
    );

    let wrap_alt_tr_doc = |depth: usize| -> Bytes {
        let mut block = r#"{"type":"text","text":"leaf"}"#.to_string();
        for _ in 0..depth {
            block = format!(
                r#"{{"type":"tool_result","tool_use_id":"t","content":[{{"type":"document","source":{{"content":[{block}],"type":"content"}}}}]}}"#
            );
        }
        Bytes::from(format!(
            r#"{{"model":"claude-3-5-sonnet","messages":[{{"role":"user","content":[{block}]}}]}}"#
        ))
    };
    let (alt_4, alt_8, alt_16) = (
        count_calls(wrap_alt_tr_doc(4)),
        count_calls(wrap_alt_tr_doc(8)),
        count_calls(wrap_alt_tr_doc(16)),
    );
    eprintln!("alternating tool_result/document calls: d4={alt_4}, d8={alt_8}, d16={alt_16}");
    assert!(
        alt_16.saturating_sub(alt_8) <= 2 * alt_8.saturating_sub(alt_4) + 8,
        "alternating tool_result/document buffering must grow linearly (d4={alt_4}, d8={alt_8}, d16={alt_16})"
    );

    let multi_turn_tag_first = Bytes::from_static(
        br#"{"model":"claude-3-5-sonnet","messages":[{"role":"user","content":[{"type":"text","text":"t1"}]},{"role":"assistant","content":[{"type":"text","text":"t2"}]},{"role":"user","content":[{"type":"text","text":"t3"}]},{"role":"assistant","content":[{"type":"text","text":"t4"}]}]}"#,
    );
    let multi_turn_tag_last = Bytes::from_static(
        br#"{"model":"claude-3-5-sonnet","messages":[{"role":"user","content":[{"text":"t1","type":"text"}]},{"role":"assistant","content":[{"text":"t2","type":"text"}]},{"role":"user","content":[{"text":"t3","type":"text"}]},{"role":"assistant","content":[{"text":"t4","type":"text"}]}]}"#,
    );
    let first_calls = count_calls(multi_turn_tag_first);
    let last_calls = count_calls(multi_turn_tag_last);
    eprintln!("multi-turn short Messages calls: tag_first={first_calls}, tag_last={last_calls}");
    assert_eq!(
        last_calls, first_calls,
        "short type-last Messages blocks must stay in inline slots without heap scratch allocations"
    );

    let seq_doc_ignored = |zeros: usize| -> Bytes {
        let mut s = String::from(
            r#"{"model":"claude-3-5-sonnet","messages":[{"role":"user","content":[["document",{"type":"text","data":"ok","extra":["#,
        );
        for i in 0..zeros {
            if i > 0 {
                s.push(',');
            }
            s.push('0');
        }
        s.push_str("]},null,null,null,null]]}]}");
        Bytes::from(s)
    };
    let peak_bytes = |body: Bytes| -> isize {
        let posted = || {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body.clone()))
                .expect("request builds")
        };
        let _ = runtime
            .block_on(ValidatedJson::<CountMessageTokensRequest>::from_request(
                posted(),
                &(),
            ))
            .expect("warm sequence-form document block");
        let (res, peak) = peak_held_during(|| {
            runtime.block_on(ValidatedJson::<CountMessageTokensRequest>::from_request(
                posted(),
                &(),
            ))
        });
        assert!(res.is_ok());
        peak
    };
    let (seq_16_peak, seq_4096_peak) = (
        peak_bytes(seq_doc_ignored(16)),
        peak_bytes(seq_doc_ignored(4096)),
    );
    eprintln!(
        "sequence-form DocumentSource ignored-array peak bytes: n16={seq_16_peak}, n4096={seq_4096_peak}"
    );
    assert!(
        seq_4096_peak <= seq_16_peak + 1024,
        "sequence-form ignored arrays must stream without buffering (n16={seq_16_peak}, n4096={seq_4096_peak})"
    );
}

#[cfg(feature = "axum")]
#[test]
fn chat_large_array_fallback_returns_live_bytes_to_baseline() {
    use axum::{body::Body, extract::FromRequest, http::Request};
    use openai_protocol::validated::ValidatedJson;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let body: &'static str = Box::leak(
        format!(
            r#"{{"model":"gpt\u002d4","messages":[{{"role":"user","content":"hi"}}],"ext":[{}0]}}"#,
            "0,".repeat(1250)
        )
        .into_boxed_str(),
    );
    let posted = || {
        Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("request builds")
    };
    let warm = runtime
        .block_on(ValidatedJson::<ChatCompletionRequest>::from_request(
            posted(),
            &(),
        ))
        .expect("warm large array-ext fallback must succeed");
    assert_eq!(warm.0.model, "gpt-4");
    drop(warm);

    let live_before = LIVE.with(Cell::get);
    let parsed = runtime
        .block_on(ValidatedJson::<ChatCompletionRequest>::from_request(
            posted(),
            &(),
        ))
        .expect("large array-ext fallback must succeed");
    assert_eq!(parsed.0.messages.len(), 1);
    drop(parsed);
    let live_after = LIVE.with(Cell::get);
    eprintln!(
        "chat large array-ext fallback live delta: {}",
        live_after - live_before
    );
    assert_eq!(
        live_after,
        live_before,
        "large array-ext replay leaked {} bytes",
        live_after - live_before
    );
}

#[cfg(feature = "axum")]
#[test]
fn reading_multiturn_escaped_and_tool_round_chat_requests() {
    let esc_turn = format!(
        r#"{{"role":"user","content":"{}"}}"#,
        "line of conversation text with a newline\\n".repeat(12)
    );
    let plain_turn = format!(
        r#"{{"role":"user","content":"{}"}}"#,
        "line of conversation text with a newline  ".repeat(12)
    );
    let esc_10: &'static str = Box::leak(
        format!(
            r#"{{"model":"m","messages":[{}]}}"#,
            vec![esc_turn; 10].join(",")
        )
        .into_boxed_str(),
    );
    let plain_10: &'static str = Box::leak(
        format!(
            r#"{{"model":"m","messages":[{}]}}"#,
            vec![plain_turn; 10].join(",")
        )
        .into_boxed_str(),
    );

    let mut tool_msgs = vec![
        format!(
            r#"{{"role":"system","content":"{}"}}"#,
            "Follow all instructions carefully and cite sources.\\n".repeat(30)
        ),
        r#"{"role":"user","content":"Inspect all ten services and summarize status."}"#.to_string(),
    ];
    for i in 0..10 {
        tool_msgs.push(format!(
            r#"{{"role":"assistant","content":null,"tool_calls":[{{"id":"call_{i}","type":"function","function":{{"name":"lookup_{i}","arguments":"{{\"key\":\"svc-{i}\",\"fields\":[\"a\",\"b\",\"c\"],\"limit\":10}}"}}}}]}}"#
        ));
        tool_msgs.push(format!(
            r#"{{"role":"tool","tool_call_id":"call_{i}","content":"{{\"key\":\"svc-{i}\",\"status\":\"ok\",\"notes\":\"shard healthy for svc-{i}\",\"metrics\":[1,2,3]}}"}}"#
        ));
    }
    let tool_rounds_10: &'static str = Box::leak(
        format!(r#"{{"model":"m","messages":[{}]}}"#, tool_msgs.join(",")).into_boxed_str(),
    );

    let mut stress_msgs = vec![
        format!(
            r#"{{"role":"system","content":"{}"}}"#,
            "alpha beta gamma delta ".repeat(10)
        ),
        r#"{"role":"user","content":"Run lookup tools for this tenant."}"#.to_string(),
    ];
    for t in 0..2 {
        stress_msgs.push(format!(
            r#"{{"role":"assistant","content":null,"tool_calls":[{{"id":"call_0_{t}","type":"function","function":{{"name":"lookup_{t}","arguments":"{{\"fields\":[\"a\",\"b\",\"c\"],\"key\":\"k0-{t}\",\"limit\":10}}"}}}}]}}"#
        ));
        stress_msgs.push(format!(
            r#"{{"role":"tool","tool_call_id":"call_0_{t}","content":"{{\"a\":\"one two three four five six\",\"b\":{t},\"c\":[1,2,3],\"key\":\"k0-{t}\"}}"}}"#
        ));
        stress_msgs.push(format!(
            r#"{{"role":"user","content":"Follow up on turn {t} results."}}"#
        ));
    }
    let mut stress_tools = Vec::new();
    for t in 0..4 {
        stress_tools.push(format!(
            r#"{{"type":"function","function":{{"name":"lookup_{t}","description":"Lookup records for key","parameters":{{"type":"object","properties":{{"key":{{"type":"string"}},"fields":{{"type":"array","items":{{"type":"string"}}}},"limit":{{"type":"integer"}}}},"required":["key"]}}}}}}"#
        ));
    }
    let stress_body: &'static str = Box::leak(
        format!(
            r#"{{"model":"m","messages":[{}],"tools":[{}],"tool_choice":"auto","max_tokens":16,"stream":false}}"#,
            stress_msgs.join(","),
            stress_tools.join(",")
        )
        .into_boxed_str(),
    );

    let (r_esc, esc_calls, esc_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-multiturn-escaped", esc_10)
            .expect("escaped 10-turn accepted");
    let (r_plain, plain_calls, plain_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-multiturn-plain", plain_10)
            .expect("plain 10-turn accepted");
    let (r_tools, tool_calls, tool_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-tool-rounds-10", tool_rounds_10)
            .expect("10-round tool conversation accepted");
    let (r_stress, stress_calls, stress_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-stress-tools", stress_body)
            .expect("stress tools body accepted");

    assert_eq!(r_esc.messages.len(), 10);
    assert_eq!(r_plain.messages.len(), 10);
    assert_eq!(r_tools.messages.len(), 22);
    assert_eq!(r_stress.messages.len(), 8);
    assert_eq!(
        esc_calls, plain_calls,
        "escaped plain turns must not allocate extra scratch buffers (esc={esc_calls}/{esc_bytes}B vs plain={plain_calls}/{plain_bytes}B)"
    );
    assert_entry_check_pin("chat-multiturn-escaped", esc_calls, esc_bytes, 15);
    assert_entry_check_pin("chat-tool-rounds-10", tool_calls, tool_bytes, 78);
    assert_entry_check_pin("chat-stress-tools", stress_calls, stress_bytes, 156);

    // 10 rounds of reasoning_content (~400 B w/ \n) + tool_calls + plain tool turn.
    let mut reasoning_msgs = vec![
        format!(
            r#"{{"role":"system","content":"{}"}}"#,
            "Follow all instructions carefully and cite sources.\\n".repeat(30)
        ),
        r#"{"role":"user","content":"Inspect all ten services and summarize status."}"#.to_string(),
    ];
    let reason_body = "Step by step analysis of the service metrics and logs.\\n".repeat(7);
    for i in 0..10 {
        reasoning_msgs.push(format!(
            r#"{{"role":"assistant","content":null,"reasoning_content":"{reason_body}","tool_calls":[{{"id":"call_{i}","type":"function","function":{{"name":"lookup_{i}","arguments":"{{\"key\":\"svc-{i}\",\"fields\":[\"a\",\"b\",\"c\"],\"limit\":10}}"}}}}]}}"#
        ));
        reasoning_msgs.push(format!(
            r#"{{"role":"tool","tool_call_id":"call_{i}","content":"{{\"key\":\"svc-{i}\",\"status\":\"ok\",\"notes\":\"shard healthy for svc-{i}\",\"metrics\":[1,2,3]}}"}}"#
        ));
    }
    let reasoning_rounds_10: &'static str = Box::leak(
        format!(
            r#"{{"model":"m","messages":[{}]}}"#,
            reasoning_msgs.join(",")
        )
        .into_boxed_str(),
    );
    let (r_reason, reason_calls, reason_bytes) = read_through_entry_check::<ChatCompletionRequest>(
        "chat-reasoning-tool-rounds-10",
        reasoning_rounds_10,
    )
    .expect("10-round reasoning+tool conversation accepted");
    assert_eq!(r_reason.messages.len(), 22);
    assert_entry_check_pin(
        "chat-reasoning-tool-rounds-10",
        reason_calls,
        reason_bytes,
        88,
    );

    // 11-turn history with vs without a trailing `name`: only the `name` field allocates.
    let plain_11: &'static str = Box::leak(
        format!(
            r#"{{"model":"m","messages":[{}]}}"#,
            [r#"{"role":"user","content":"plain conversation turn text"}"#; 11].join(",")
        )
        .into_boxed_str(),
    );
    let mut late_name_turns =
        vec![r#"{"role":"user","content":"plain conversation turn text"}"#; 10];
    late_name_turns
        .push(r#"{"role":"user","content":"plain conversation turn text","name":"alice"}"#);
    let late_name_11: &'static str = Box::leak(
        format!(
            r#"{{"model":"m","messages":[{}]}}"#,
            late_name_turns.join(",")
        )
        .into_boxed_str(),
    );
    let (_, p11_calls, p11_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-plain-11", plain_11)
            .expect("11-turn plain accepted");
    let (_, ln11_calls, ln11_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-plain-10-late-name", late_name_11)
            .expect("10-plain + late name accepted");
    assert_eq!(
        ln11_calls,
        p11_calls + 1,
        "only the trailing name field should add an allocation (plain={p11_calls}/{p11_bytes}B vs late_name={ln11_calls}/{ln11_bytes}B)"
    );

    let tc_then_reasoning = r#"{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":"{\"k\":\"v\"}"}}],"reasoning_content":"step 1\nstep 2"}]}"#;
    let reasoning_then_tc = r#"{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"assistant","content":null,"reasoning_content":"step 1\nstep 2","tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":"{\"k\":\"v\"}"}}]}]}"#;
    let (_, tc_r_calls, tc_r_bytes) = read_through_entry_check::<ChatCompletionRequest>(
        "chat-tc-then-reasoning",
        tc_then_reasoning,
    )
    .expect("tool_calls then reasoning_content accepted");
    let (_, r_tc_calls, r_tc_bytes) = read_through_entry_check::<ChatCompletionRequest>(
        "chat-reasoning-then-tc",
        reasoning_then_tc,
    )
    .expect("reasoning_content then tool_calls accepted");
    assert_eq!(
        tc_r_calls, r_tc_calls,
        "tool_calls before reasoning_content must not parse tool_calls twice (tc_first={tc_r_calls}/{tc_r_bytes}B vs reasoning_first={r_tc_calls}/{r_tc_bytes}B)"
    );

    let img_ext_first = r#"{"model":"m","messages":[{"role":"user","content":[{"extra":1,"type":"image_url","image_url":{"url":"https://example.com/a.jpg","detail":"high"}}]}]}"#;
    let img_ext_last = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.jpg","detail":"high"},"extra":1}]}]}"#;
    let (_, ext_f_calls, ext_f_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-img-ext-first", img_ext_first)
            .expect("image_url with leading extension accepted");
    let (_, ext_l_calls, ext_l_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-img-ext-last", img_ext_last)
            .expect("image_url with trailing extension accepted");
    assert_eq!(
        ext_l_calls, ext_f_calls,
        "trailing extension on image_url must not allocate URL twice (ext_last={ext_l_calls}/{ext_l_bytes}B vs ext_first={ext_f_calls}/{ext_f_bytes}B)"
    );
}

#[cfg(feature = "axum")]
#[test]
fn short_escaped_strings_retain_exact_capacity() {
    use openai_protocol::{
        common::StringOrArray,
        embedding::EmbeddingRequest,
        generate::GenerateRequest,
        rerank::RerankRequest,
        responses::{
            ResponseInput, ResponseInputOutputItem, ResponsesRequest, StringOrContentParts,
        },
    };

    let (emb, _, _) = read_through_entry_check::<EmbeddingRequest>(
        "escaped-cap-embedding",
        r#"{"model":"m","input":["\n"]}"#,
    )
    .expect("embedding parses");
    assert_eq!(emb.input[0].as_str().map(str::len), Some(1));
    assert!(matches!(&emb.input[0], Value::String(s) if s.capacity() == s.len()));

    let (rer, _, _) = read_through_entry_check::<RerankRequest>(
        "escaped-cap-rerank",
        r#"{"model":"m","query":"q","documents":["\n"]}"#,
    )
    .expect("rerank parses");
    assert_eq!(rer.documents[0].capacity(), rer.documents[0].len());

    let (rsp, _, _) = read_through_entry_check::<ResponsesRequest>(
        "escaped-cap-responses",
        "{\"model\":\"m\",\"input\":[{\"role\":\"user\",\"content\":\"\\u000a\"},{\"role\":\"user\",\"content\":\"é\\n\"}]}",
    )
    .expect("responses parses");
    let ResponseInput::Items(items) = rsp.input else {
        panic!("expected items");
    };
    for item in &items {
        assert!(matches!(
            item,
            ResponseInputOutputItem::SimpleInputMessage {
                content: StringOrContentParts::String(s),
                ..
            } if s.capacity() == s.len()
        ));
    }

    let (gen_req, _, _) = read_through_entry_check::<GenerateRequest>(
        "escaped-cap-generate",
        r#"{"text":"hi","sampling_params":{"stop":["\n"]}}"#,
    )
    .expect("generate parses");
    let Some(StringOrArray::Array(stops)) = gen_req.sampling_params.and_then(|p| p.stop) else {
        panic!("expected stop array");
    };
    assert_eq!(stops[0].capacity(), stops[0].len());
}

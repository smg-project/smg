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
//! The read of one accepted request of each family, of three multi-turn
//! structured requests, and of chat content-part shapes through the entry check
//! is counted, in calls and in bytes asked, printed as a `RESULT` line and
//! pinned at today's calls.
//! A separate executable, so it can declare the counting allocator the pins
//! need.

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
    /// Allocation and reallocation calls this thread made.
    static CALLS: Cell<usize> = const { Cell::new(0) };
    /// Bytes this thread holds from the allocator.
    static LIVE: Cell<isize> = const { Cell::new(0) };
    /// The most [`LIVE`] reached since the last [`peak_held_during`] began.
    static PEAK: Cell<isize> = const { Cell::new(0) };
    /// Bytes this thread asked the allocator for: the size of every
    /// allocation and the new size of every reallocation.
    static ASKED: Cell<usize> = const { Cell::new(0) };
}

/// Adds `bytes` to [`ASKED`].
fn ask(bytes: usize) {
    ASKED.with(|asked| asked.set(asked.get() + bytes));
}

/// Moves [`LIVE`] by `delta` bytes and [`PEAK`] along when it rises past it.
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

/// What `work` returns, and the allocation calls this thread made during it.
fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = CALLS.with(Cell::get);
    let out = work();
    (out, CALLS.with(Cell::get) - before)
}

/// What `work` returns, and the most bytes this thread held during it
/// beyond what it held when `work` began.
#[cfg(feature = "axum")]
fn peak_held_during<T>(work: impl FnOnce() -> T) -> (T, isize) {
    let start = LIVE.with(Cell::get);
    PEAK.with(|peak| peak.set(start));
    let out = work();
    (out, PEAK.with(Cell::get) - start)
}

/// An id is its prefix, an underscore and 50 lowercase hex digits, built in
/// the one string that is returned: one allocation per id.
#[test]
fn generating_an_id_allocates_once() {
    // Warm: the thread's random generator is set up by the first call, not the pin's.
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

/// An engine's rerank answer is read with its keys compared in place: the
/// read allocates for the results, the document texts, the id and the
/// usage, and makes no owned copy of a key. The id and the usage are
/// buffered as a `Value` first, so a dependency that stores a `Value` in
/// another way moves this figure; the case below holds the same claim on
/// answers that buffer nothing.
#[test]
fn reading_a_rerank_answer_copies_no_key() {
    let answer = r#"{"id":"rerank-1","results":[{"index":0,"relevance_score":0.9,"document":{"text":"alpha"}},{"index":1,"relevance_score":0.1,"document":{"text":"beta"}}],"usage":{"prompt_tokens":3,"total_tokens":3}}"#;
    let (response, calls) =
        allocations_during(|| serde_json::from_str::<RerankWorkerResponse>(answer));
    let response = response.expect("the answer reads");
    eprintln!("allocation calls per rerank answer of two documents: {calls}");
    assert_eq!(response.results.len(), 2);
    assert_eq!(response.results[1].document.as_deref(), Some("beta"));
    assert_eq!(calls, 9, "no allocation for a key: 14 with owned keys");
}

/// A key the visitors ignore costs no allocation either, on answers that
/// buffer nothing, so neither figure rests on how a dependency stores a
/// map: an answer of ignored keys around an empty list reads without one
/// allocation, and a `{text}` object beside an ignored key costs what the
/// same text costs as a plain string.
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

/// A strict schema that pins every object node is the common request: the
/// walk that looks for an unpinned node allocates nothing on it.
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

/// The path a refused body is answered with is one text extended in place, so
/// what a refusal allocates grows with the doublings of its buffers.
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
    // The heads differ from one to the next, so the path shows their order.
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
    // Warm: what the first read of a thread sets up is not the pin's.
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

/// What `work` returns, the allocation calls this thread made during it and
/// the bytes it asked for.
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

#[cfg(feature = "axum")]
enum EntryCheckOutcome<T> {
    Accepted(T),
    Refused(axum::http::StatusCode, String),
}

/// Reads `body` as `T` through the entry check twice on one thread (once to
/// warm, once counted), verifies that the warm-up read matches
/// `expect_accepted` (and for refusals matches the counted refusal) outside
/// the counted region, and returns the counted extraction outcome alongside
/// its allocation counts.
#[cfg(feature = "axum")]
fn run_entry_check<T>(
    family: &str,
    body: &'static str,
    expect_accepted: bool,
) -> Result<(EntryCheckOutcome<T>, usize, usize), String>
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
    let to_outcome =
        |result: Result<ValidatedJson<T>, Response>| -> Result<EntryCheckOutcome<T>, String> {
            match result {
                Ok(ValidatedJson(value)) => Ok(EntryCheckOutcome::Accepted(value)),
                Err(response) => {
                    let status = response.status();
                    let answer = runtime
                        .block_on(to_bytes(response.into_body(), usize::MAX))
                        .map_err(|err| err.to_string())?;
                    Ok(EntryCheckOutcome::Refused(
                        status,
                        String::from_utf8_lossy(&answer).into_owned(),
                    ))
                }
            }
        };
    // Warm: what the first read of a thread sets up is not the count's.
    let warm = to_outcome(read(posted()?))?;
    let warm_refusal = match (expect_accepted, warm) {
        (true, EntryCheckOutcome::Accepted(_)) => None,
        (true, EntryCheckOutcome::Refused(_, answer)) => return Err(answer),
        (false, EntryCheckOutcome::Accepted(_)) => {
            return Err(format!("{family} warm-up read was unexpectedly accepted"))
        }
        (false, EntryCheckOutcome::Refused(status, answer)) => Some((status, answer)),
    };
    let request = posted()?;
    let (result, calls, bytes) = calls_and_bytes_during(|| read(request));
    let outcome = to_outcome(result)?;
    if let (Some((warm_status, warm_answer)), EntryCheckOutcome::Refused(status, answer)) =
        (&warm_refusal, &outcome)
    {
        if (warm_status, warm_answer) != (status, answer) {
            return Err(format!(
                "{family} warm-up refusal ({warm_status}: {warm_answer}) differed from counted refusal ({status}: {answer})"
            ));
        }
    }
    Ok((outcome, calls, bytes))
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
    let (outcome, calls, bytes) = run_entry_check::<T>(family, body, true)?;
    let value = match outcome {
        EntryCheckOutcome::Accepted(value) => value,
        EntryCheckOutcome::Refused(_, answer) => return Err(answer),
    };
    eprintln!("RESULT family={family} calls={calls} bytes={bytes}");
    Ok((value, calls, bytes))
}

/// Reads a refused `body` as `T` through the entry check, prints its `RESULT`
/// line, and returns the status code, raw refusal text, and allocation counts.
#[cfg(feature = "axum")]
fn read_refusal_through_entry_check<T>(
    family: &str,
    body: &'static str,
) -> Result<(axum::http::StatusCode, String, usize, usize), String>
where
    T: serde::de::DeserializeOwned + validator::Validate + Normalizable + Send + 'static,
{
    let (outcome, calls, bytes) = run_entry_check::<T>(family, body, false)?;
    let (status, answer) = match outcome {
        EntryCheckOutcome::Accepted(_) => {
            return Err(format!("{family} was unexpectedly accepted"))
        }
        EntryCheckOutcome::Refused(status, answer) => (status, answer),
    };
    eprintln!("RESULT family={family} calls={calls} bytes={bytes}");
    Ok((status, answer, calls, bytes))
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

/// Reads `body` as `T` through the entry check and pins its calls at
/// `pinned`.
#[cfg(feature = "axum")]
fn entry_check_allocations<T>(family: &str, pinned: usize, body: &'static str) -> Result<(), String>
where
    T: serde::de::DeserializeOwned + validator::Validate + Normalizable + Send + 'static,
{
    let (_, calls, bytes) = read_through_entry_check::<T>(family, body)?;
    assert_entry_check_pin(family, calls, bytes, pinned);
    Ok(())
}

/// A chat request of a system and a user message.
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

/// A chat request of one user message and one function tool.
#[cfg(feature = "axum")]
#[test]
fn reading_a_chat_request_with_a_tool_through_the_entry_check() {
    entry_check_allocations::<ChatCompletionRequest>(
        "chat-tools",
        36,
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
        4,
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
        6,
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
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_decisions_request_through_the_entry_check() {
    entry_check_allocations::<DecisionsRequest>(
        "decisions",
        6,
        r#"{"model":"m","input":"The food was delicious and the waiter was friendly.","questions":[{"type":"predicate","instructions":"Is this review positive?"}]}"#,
    )
    .expect("the body is accepted");
}

#[cfg(feature = "axum")]
#[test]
fn reading_a_system_one_request_through_the_entry_check() {
    entry_check_allocations::<openai_protocol::systemone::SystemOneRequest>(
        "systemone",
        8,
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
}

/// An empty body of a route that reads a JSON value (the Conversations
/// routes): what the entry check costs before a field is read.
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

/// Three multi-turn structured requests (Chat Completions with content parts
/// and tool turns, Messages with content blocks and paired tool turns, and
/// Responses with structured input items) read through the entry check on one
/// thread: each cell prints its own `RESULT` line and is pinned individually,
/// alongside their combined `structured-total` `RESULT` line.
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

    // Confirm each structured body parsed into its typed variants without fallback.
    assert_eq!(chat_req.messages.len(), 4);
    assert!(matches!(
        &chat_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(parts.as_slice(), [ContentPart::Text { .. }, ContentPart::ImageUrl { .. }])
    ));
    assert!(matches!(
        &chat_req.messages[1],
        ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } if calls.len() == 1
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

    assert_entry_check_pin("chat-structured", chat_calls, chat_bytes, 21);
    assert_entry_check_pin("messages-structured", msg_calls, msg_bytes, 40);
    assert_entry_check_pin("responses-structured", resp_calls, resp_bytes, 121);
}

/// Pins allocation counts for seven chat content-part shapes through the entry
/// check.
///
/// The seven shapes pin an unknown `type` (`ContentPart::Unknown`), two-part
/// and eight-part bodies with `"type"` last (buffered once without
/// `KnownContentPart`), and a repeated-key refusal (retried on the buffered
/// path). They also pin leading-`"type"` known parts streamed directly: one
/// with an unknown key, one with escaped keys, and one spanning the six known
/// kinds. Empty `{}` parts, positional struct arrays, objects with more than
/// eight keys, non-string leading `type` values (null, bool, signed/unsigned
/// integers, float, array, object), and missing, malformed, or repeated fields
/// on parts whose `type` is not first are exercised by
/// `chat::content_tests::direct_content_parts_match_buffered_read` instead of
/// being pinned here. Each of the seven shapes prints its `RESULT` line before
/// its pin is asserted.
#[cfg(feature = "axum")]
#[test]
fn reading_chat_content_part_shapes_through_the_entry_check() {
    use axum::http::StatusCode;
    use openai_protocol::common::ContentPart;

    const UNKNOWN_TYPE: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"vendor_media","payload":{"items":[1],"label":"a"}}]}]}"#;
    const SORTED_KEYS: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"text":"What city is in this photo?","type":"text"},{"image_url":{"detail":"auto","url":"https://example.com/boston.jpg"},"type":"image_url"}]}]}"#;
    const SORTED_KEYS_8PARTS: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"text":"p0","type":"text"},{"image_url":{"detail":"auto","url":"https://example.com/0.jpg"},"type":"image_url"},{"text":"p1","type":"text"},{"image_url":{"detail":"low","url":"https://example.com/1.jpg"},"type":"image_url"},{"audio_url":{"url":"https://example.com/2.wav"},"type":"audio_url"},{"input_audio":{"data":"UklGRg==","format":"wav"},"type":"input_audio"},{"video_url":{"detail":"low","fps":2.0,"url":"https://example.com/3.mp4"},"type":"video_url"},{"text":"p7","type":"text"}]}]}"#;
    const UNKNOWN_KEY: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hello","extra":{"a":1,"b":[2,3]}}]}]}"#;
    const ESCAPED_KEY: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","\u0074ext":"hello"},{"type":"image_url","image_url":{"\u0075rl":"https://example.com/a.jpg","detail":"low"}}]}]}"#;
    const REPEATED_KEY: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a","text":"b"}]}]}"#;
    const ALL_KNOWN_KINDS: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"describe media"},{"type":"image_url","image_url":{"url":"https://example.com/a.jpg","detail":"auto","max_long_side_pixel":1024}},{"type":"audio_url","audio_url":{"url":"https://example.com/a.wav"}},{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"video_url","video_url":{"url":"https://example.com/a.mp4","detail":"low","fps":2.0,"max_long_side_pixel":504}}]},{"role":"assistant","content":[{"type":"text","text":"cannot comply"},{"type":"refusal","refusal":"policy refusal"}]}]}"#;

    let (unknown_type_req, unknown_type_calls, unknown_type_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-parts-unknown-type", UNKNOWN_TYPE)
            .expect("unknown-type body is accepted");
    let (sorted_req, sorted_calls, sorted_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-parts-sorted-keys", SORTED_KEYS)
            .expect("sorted-keys body is accepted");
    let (sorted8_req, sorted8_calls, sorted8_bytes) =
        read_through_entry_check::<ChatCompletionRequest>(
            "chat-parts-sorted-keys-8parts",
            SORTED_KEYS_8PARTS,
        )
        .expect("sorted-keys-8parts body is accepted");
    let (unknown_key_req, unknown_key_calls, unknown_key_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-parts-unknown-key", UNKNOWN_KEY)
            .expect("unknown-key body is accepted");
    let (escaped_req, escaped_calls, escaped_bytes) =
        read_through_entry_check::<ChatCompletionRequest>("chat-parts-escaped-key", ESCAPED_KEY)
            .expect("escaped-key body is accepted");
    let (repeated_status, repeated_body, repeated_calls, repeated_bytes) =
        read_refusal_through_entry_check::<ChatCompletionRequest>(
            "chat-parts-repeated-key",
            REPEATED_KEY,
        )
        .expect("repeated-key body is refused");
    let (all_kinds_req, all_kinds_calls, all_kinds_bytes) =
        read_through_entry_check::<ChatCompletionRequest>(
            "chat-parts-all-known-kinds",
            ALL_KNOWN_KINDS,
        )
        .expect("all-known-kinds body is accepted");

    assert!(matches!(
        &unknown_type_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(parts.as_slice(), [ContentPart::Unknown(_)])
    ));
    assert!(matches!(
        &sorted_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(parts.as_slice(), [ContentPart::Text { .. }, ContentPart::ImageUrl { .. }])
    ));
    assert!(matches!(
        &sorted8_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(
            parts.as_slice(),
            [
                ContentPart::Text { .. },
                ContentPart::ImageUrl { .. },
                ContentPart::Text { .. },
                ContentPart::ImageUrl { .. },
                ContentPart::AudioUrl { .. },
                ContentPart::InputAudio { .. },
                ContentPart::VideoUrl { .. },
                ContentPart::Text { .. },
            ]
        )
    ));
    assert!(matches!(
        &unknown_key_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(parts.as_slice(), [ContentPart::Text { text }] if text == "hello")
    ));
    assert!(matches!(
        &escaped_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(parts.as_slice(), [ContentPart::Text { .. }, ContentPart::ImageUrl { .. }])
    ));
    assert_eq!(repeated_status, StatusCode::BAD_REQUEST);
    assert!(
        repeated_body.contains("duplicate field `text`, in `content[0]`"),
        "{repeated_body}"
    );
    assert!(matches!(
        &all_kinds_req.messages[0],
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } if matches!(
            parts.as_slice(),
            [
                ContentPart::Text { .. },
                ContentPart::ImageUrl { .. },
                ContentPart::AudioUrl { .. },
                ContentPart::InputAudio { .. },
                ContentPart::VideoUrl { .. },
            ]
        )
    ));
    assert!(matches!(
        &all_kinds_req.messages[1],
        ChatMessage::Assistant {
            content: Some(MessageContent::Parts(parts)),
            ..
        } if matches!(parts.as_slice(), [ContentPart::Text { .. }, ContentPart::Refusal { .. }])
    ));

    // Per-part buffered pass-through shape.
    assert_entry_check_pin(
        "chat-parts-unknown-type",
        unknown_type_calls,
        unknown_type_bytes,
        15,
    );
    // Non-leading `"type"` shapes (single strict-map buffer, converted without `KnownContentPart`).
    assert_entry_check_pin("chat-parts-sorted-keys", sorted_calls, sorted_bytes, 23);
    assert_entry_check_pin(
        "chat-parts-sorted-keys-8parts",
        sorted8_calls,
        sorted8_bytes,
        87,
    );
    // Leading-`"type"` direct-streamed shapes.
    assert_entry_check_pin(
        "chat-parts-unknown-key",
        unknown_key_calls,
        unknown_key_bytes,
        5,
    );
    assert_entry_check_pin("chat-parts-escaped-key", escaped_calls, escaped_bytes, 12);
    assert_entry_check_pin(
        "chat-parts-all-known-kinds",
        all_kinds_calls,
        all_kinds_bytes,
        24,
    );
    // Refused shape (rejected in direct mode, then retried on the buffered path).
    assert_entry_check_pin(
        "chat-parts-repeated-key",
        repeated_calls,
        repeated_bytes,
        78,
    );
}

/// The call id of the `index`th call of [`history`].
fn call_id(index: usize) -> String {
    format!("call_{index:024}")
}

/// A user message and `calls` function calls behind it, each followed by its
/// output where `answered`: the JSON a stored history is read from.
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

/// A history that holds no tool output has nothing the cleanup could remove:
/// it comes back as it came, without an allocation.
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

/// A history whose outputs all have their calls keeps every item: the cleanup
/// allocates the set of the borrowed call ids and nothing else: it builds no
/// mask and copies no id.
#[test]
fn cleaning_a_history_with_nothing_to_remove_copies_no_call_id() {
    let items: Vec<ResponseInputOutputItem> =
        serde_json::from_value(history(64, true)).expect("the items deserialize");
    let before = serde_json::to_value(&items).expect("the items serialize");
    // What a set of 64 borrowed ids allocates as it grows, read here so that
    // the pin does not rest on the growth rule of the hash table. The filter
    // removes nothing: it keeps the lower size hint of the iterator at zero,
    // as the `filter_map` of the cleanup does, so that this set grows step by
    // step like the set of the cleanup. Without it the set would reserve its
    // room in one allocation and the two counts would differ.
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

/// The root messages of a chat request are merged into one by appending each
/// text to the first, so what a normalize allocates grows with the doublings
/// of two buffers (the list of the roots and the joined text) and not with
/// the count of the roots. A join that builds a new text for every root
/// allocates for each of them and copies the text gathered so far every time:
/// the bytes copied then grow with the square of the count.
#[test]
fn merging_root_messages_allocates_by_the_doublings_not_by_the_root() {
    let text = "r".repeat(100);
    let request = |roots: usize| -> ChatCompletionRequest {
        let mut messages = vec![json!({"role": "user", "content": "hi"})];
        messages.extend((0..roots).map(|_| json!({"role": "root", "content": text})));
        serde_json::from_value(json!({"model": "MiniMax-M3", "messages": messages}))
            .expect("the request deserializes")
    };
    // Warm: what the first normalize of a thread sets up is not the pin's.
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

/// The text of message evidence is every text of the messages in order, one
/// space between two, and its length is known before a byte is copied: a read
/// that gives a text allocates once, a buffer of the size of that text, and a
/// read that gives none allocates nothing. A buffer that grows push by push
/// allocates again at every doubling and copies what it gathered so far.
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

    // A plain text, then parts: an image and a part with no text take no room.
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

/// A part the transcription form does not read (here a file under another
/// name) is drained one chunk at a time: while the body arrives frame by
/// frame, a part sixteen times larger holds at most one frame more at the peak.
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

    /// The form, its ignored part made frame by frame, each frame behind one
    /// pending poll, as a body read from a connection.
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
    // Warm: what the first call of a thread sets up is not the pin's.
    held(FRAME);
    let (one, sixteen) = (held(1 << 20), held(16 << 20));
    eprintln!("peak bytes held draining an ignored part of 1 MiB and 16 MiB: {one} and {sixteen}");
    assert!(
        sixteen <= one + FRAME as isize,
        "a part sixteen times larger holds no more than one frame more: {sixteen} against {one}"
    );
}

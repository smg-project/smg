//! Recorded specification cases for the published API families, with each
//! difference from the published reference recorded as data alongside its
//! status and rationale.
//!
//! Cases are written from the public API reference pages and stored beside
//! this test so every run stays offline. Each family's data file lists its
//! known departures, request cases (driven through `ValidatedJson`), unary
//! response cases, and stream chunk cases.

use std::collections::{BTreeMap, HashMap, HashSet};

use openai_protocol::{
    chat::{
        ChatChoice, ChatCompletionMessage, ChatCompletionResponse, ChatCompletionStreamResponse,
    },
    common::{FunctionCallResponse, ToolCall, Usage},
    messages::{ContentBlock, Message, StopReason, Usage as MessagesUsage},
};
use serde::Deserialize;
use serde_json::Value;

const CHAT_COMPLETIONS_DATA: &str = include_str!("recorded_cases/chat_completions.json");
const MESSAGES_DATA: &str = include_str!("recorded_cases/messages.json");
const SUITES: &[(&str, &str)] = &[
    ("chat_completions", CHAT_COMPLETIONS_DATA),
    ("messages", MESSAGES_DATA),
];

#[derive(Debug, Deserialize)]
struct FamilySuite {
    family: String,
    spec: String,
    read_on: String,
    reference_pages: Vec<String>,
    #[serde(default)]
    note: Option<String>,
    departures: Vec<Departure>,
    request_cases: Vec<RequestCase>,
    response_cases: Vec<ShapeCase>,
    stream_cases: Vec<ShapeCase>,
}

#[derive(Debug, Deserialize)]
struct Departure {
    id: String,
    field: String,
    today: String,
    documented: String,
    kind: DepartureKind,
    source: String,
    reason: String,
    case_ids: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DepartureKind {
    ByDesign,
    Undecided,
}

#[derive(Debug, Deserialize)]
struct RequestCase {
    id: String,
    page: String,
    read_on: String,
    field: String,
    /// Sub-endpoint within a family when it serves more than one route
    /// (`count_tokens` on Messages); omitted for the family's primary route.
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    departure: Option<String>,
    #[serde(default)]
    content_type: Option<String>,
    #[serde(default)]
    body: Option<Value>,
    #[serde(default)]
    raw_body: Option<String>,
    expect: RequestExpectation,
    #[serde(default)]
    note: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
enum RequestExpectation {
    Accept {
        #[serde(default)]
        passthrough_keys: Vec<String>,
        #[serde(default)]
        re_serialized: BTreeMap<String, Value>,
    },
    Refuse {
        status: u16,
        error_type: String,
        code: String,
        param: Option<String>,
    },
}

#[derive(Debug, Deserialize)]
struct ShapeCase {
    id: String,
    page: String,
    read_on: String,
    fixture: String,
    #[serde(default)]
    departure: Option<String>,
    required_kinds: BTreeMap<String, String>,
    exact_values: BTreeMap<String, Value>,
    absent_pointers: Vec<String>,
    #[serde(default)]
    note: Option<String>,
}

fn load_suite(name: &str, data: &str) -> Result<FamilySuite, String> {
    let suite: FamilySuite =
        serde_json::from_str(data).map_err(|err| format!("{name} failed to parse: {err}"))?;
    if suite.family != name {
        return Err(format!(
            "suite {name} declared mismatched family {:?}",
            suite.family
        ));
    }
    Ok(suite)
}

/// Checks that every case cites a listed reference page and read date, and that
/// departures and their backing cases link symmetrically in both directions.
fn verify_suite_metadata(suite: &FamilySuite) {
    assert!(!suite.family.is_empty(), "suite must name its family");
    assert!(!suite.spec.is_empty(), "suite must name its specification");
    assert!(!suite.read_on.is_empty(), "suite must carry its read date");
    assert!(
        !suite.reference_pages.is_empty(),
        "suite {} must name at least one public reference page",
        suite.family
    );
    let reference_pages: HashSet<&str> = suite.reference_pages.iter().map(String::as_str).collect();
    for page in &reference_pages {
        assert!(
            !page.is_empty(),
            "suite {} has empty reference page",
            suite.family
        );
    }
    if let Some(note) = &suite.note {
        assert!(
            !note.trim().is_empty(),
            "suite {} has a blank note",
            suite.family
        );
    }

    let mut case_departures: HashMap<&str, Option<&str>> = HashMap::new();

    for case in &suite.request_cases {
        assert!(!case.id.is_empty(), "request case lacks an id");
        assert!(
            case_departures
                .insert(case.id.as_str(), case.departure.as_deref())
                .is_none(),
            "duplicate case id: {}",
            case.id
        );
        assert!(
            reference_pages.contains(case.page.as_str()),
            "case {} cites unlisted reference page {}",
            case.id,
            case.page
        );
        assert!(
            !case.read_on.is_empty(),
            "case {} lacks a read_on date",
            case.id
        );
        assert!(!case.field.is_empty(), "case {} lacks a field", case.id);
        if let Some(endpoint) = &case.endpoint {
            assert!(
                !endpoint.trim().is_empty(),
                "case {} has an empty endpoint",
                case.id
            );
        }
        if suite.family == "messages" {
            let cites_count_tokens = case.page.ends_with("/messages-count-tokens");
            assert!(
                matches!(
                    (case.endpoint.as_deref(), cites_count_tokens),
                    (None, false) | (Some("count_tokens"), true)
                ),
                "case {}: endpoint {:?} does not match page {}",
                case.id,
                case.endpoint,
                case.page
            );
        }
        if let Some(content_type) = &case.content_type {
            assert!(
                !content_type.is_empty(),
                "case {} has an empty content_type",
                case.id
            );
        }
        assert!(
            case.body.is_some() ^ case.raw_body.is_some(),
            "case {} must set exactly one of body or raw_body",
            case.id
        );
        match &case.expect {
            RequestExpectation::Accept {
                passthrough_keys,
                re_serialized,
            } => {
                if !passthrough_keys.is_empty() {
                    let body_obj = case.body.as_ref().and_then(Value::as_object);
                    assert!(
                        body_obj.is_some(),
                        "case {} lists passthrough_keys but body is not a JSON object",
                        case.id
                    );
                    if let Some(body_obj) = body_obj {
                        for key in passthrough_keys {
                            assert!(
                                !key.is_empty(),
                                "case {} lists an empty passthrough key",
                                case.id
                            );
                            assert!(
                                body_obj.contains_key(key),
                                "case {} lists passthrough key {key:?} absent from input body",
                                case.id
                            );
                        }
                    }
                }
                for pointer in re_serialized.keys() {
                    assert!(
                        pointer.starts_with('/'),
                        "case {} re_serialized pointer {pointer:?} must start with '/'",
                        case.id
                    );
                }
            }
            RequestExpectation::Refuse {
                status,
                error_type,
                code,
                param,
            } => {
                assert!(
                    *status >= 400,
                    "case {} refusal status {status} must be >= 400",
                    case.id
                );
                assert!(
                    !error_type.is_empty(),
                    "case {} refusal lacks error_type",
                    case.id
                );
                assert!(!code.is_empty(), "case {} refusal lacks code", case.id);
                if let Some(param_name) = param {
                    assert!(
                        !param_name.is_empty(),
                        "case {} refusal has an empty param name",
                        case.id
                    );
                }
            }
        }
        if let Some(note) = &case.note {
            assert!(!note.trim().is_empty(), "case {} has a blank note", case.id);
        }
    }
    for case in suite.response_cases.iter().chain(&suite.stream_cases) {
        assert!(!case.id.is_empty(), "shape case lacks an id");
        assert!(
            case_departures
                .insert(case.id.as_str(), case.departure.as_deref())
                .is_none(),
            "duplicate case id: {}",
            case.id
        );
        assert!(
            reference_pages.contains(case.page.as_str()),
            "case {} cites unlisted reference page {}",
            case.id,
            case.page
        );
        assert!(
            !case.read_on.is_empty(),
            "case {} lacks a read_on date",
            case.id
        );
        for pointer in case
            .required_kinds
            .keys()
            .chain(case.exact_values.keys())
            .chain(&case.absent_pointers)
        {
            assert!(
                pointer.starts_with('/'),
                "case {} shape pointer {pointer:?} must start with '/'",
                case.id
            );
        }
        if let Some(note) = &case.note {
            assert!(!note.trim().is_empty(), "case {} has a blank note", case.id);
        }
    }

    let mut departure_ids = HashSet::new();
    let mut departure_case_links = HashSet::new();
    for dep in &suite.departures {
        assert!(!dep.id.is_empty(), "departure lacks an id");
        assert!(
            departure_ids.insert(dep.id.as_str()),
            "duplicate departure id: {}",
            dep.id
        );
        match dep.kind {
            DepartureKind::ByDesign | DepartureKind::Undecided => {}
        }
        assert!(
            !dep.field.is_empty()
                && !dep.today.is_empty()
                && !dep.documented.is_empty()
                && !dep.reason.is_empty(),
            "departure {} must fill field, today, documented and reason",
            dep.id
        );
        assert!(
            reference_pages.contains(dep.source.as_str()),
            "departure {} cites unlisted reference page {}",
            dep.id,
            dep.source
        );
        assert!(
            !dep.case_ids.is_empty(),
            "departure {} must name at least one backing case",
            dep.id
        );
        for case_id in &dep.case_ids {
            assert!(
                departure_case_links.insert((dep.id.as_str(), case_id.as_str())),
                "departure {} lists duplicate case_id {}",
                dep.id,
                case_id
            );
            let linked_departure = case_departures.get(case_id.as_str()).copied();
            assert_eq!(
                linked_departure,
                Some(Some(dep.id.as_str())),
                "departure {} lists case_id {}, whose case.departure is {:?}",
                dep.id,
                case_id,
                linked_departure
            );
        }
    }

    for (case_id, dep_opt) in &case_departures {
        if let Some(dep_id) = dep_opt {
            assert!(
                departure_ids.contains(dep_id),
                "case {case_id} references unlisted departure {dep_id}"
            );
            assert!(
                departure_case_links.contains(&(*dep_id, *case_id)),
                "case {case_id} references departure {dep_id}, which does not list it in case_ids"
            );
        }
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(num) if num.is_i64() || num.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn check_shape(case: &ShapeCase, actual: &Value) -> Result<(), String> {
    for (pointer, expected_kind) in &case.required_kinds {
        let value = actual
            .pointer(pointer)
            .ok_or_else(|| format!("case {}: missing pointer {pointer} in {actual}", case.id))?;
        let actual_kind = json_kind(value);
        if actual_kind != expected_kind.as_str() {
            return Err(format!(
                "case {}: pointer {pointer} has value {value} (kind {actual_kind}), expected {expected_kind}",
                case.id
            ));
        }
    }
    for (pointer, expected) in &case.exact_values {
        let value = actual
            .pointer(pointer)
            .ok_or_else(|| format!("case {}: missing pointer {pointer} in {actual}", case.id))?;
        if value != expected {
            return Err(format!(
                "case {}: pointer {pointer} mismatch: got {value}, expected {expected} in {actual}",
                case.id
            ));
        }
    }
    for pointer in &case.absent_pointers {
        if actual.pointer(pointer).is_some() {
            return Err(format!(
                "case {}: expected pointer {pointer} to be absent in {actual}",
                case.id
            ));
        }
    }
    Ok(())
}

fn build_response_fixture(name: &str) -> Result<Value, String> {
    let response = match name {
        "unary_text" => ChatCompletionResponse::builder("chatcmpl-recorded-1", "m")
            .created(1_700_000_000)
            .add_choice(ChatChoice {
                index: 0,
                message: ChatCompletionMessage {
                    role: "assistant".to_string(),
                    content: Some("Hello!".to_string()),
                    refusal: None,
                    annotations: Vec::new(),
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
                finish_reason: Some("stop".to_string()),
                matched_stop: None,
                hidden_states: None,
            })
            .usage(Usage::from_counts(5, 2).with_complete_details())
            .build(),
        "unary_forced_tool_call" => ChatCompletionResponse::builder("chatcmpl-recorded-2", "m")
            .created(1_700_000_000)
            .add_choice(ChatChoice {
                index: 0,
                message: ChatCompletionMessage {
                    role: "assistant".to_string(),
                    content: None,
                    refusal: None,
                    annotations: Vec::new(),
                    tool_calls: Some(vec![ToolCall {
                        id: "call_1".to_string(),
                        tool_type: "function".to_string(),
                        function: FunctionCallResponse {
                            name: "get_weather".to_string(),
                            arguments: Some(r#"{"city":"Boston"}"#.to_string()),
                        },
                    }]),
                    reasoning_content: None,
                },
                logprobs: None,
                finish_reason: Some("tool_calls".to_string()),
                matched_stop: None,
                hidden_states: None,
            })
            .usage(Usage::from_counts(8, 4).with_complete_details())
            .build(),
        other => return Err(format!("unknown response fixture: {other}")),
    };
    serde_json::to_value(&response).map_err(|err| format!("response failed to serialize: {err}"))
}

fn build_stream_fixture(name: &str) -> Result<Value, String> {
    let chunk = match name {
        "stream_opening" => ChatCompletionStreamResponse::builder("chatcmpl-stream-1", "m")
            .created(1_700_000_000)
            .add_choice_content(0, "assistant", "Hi")
            .build(),
        "stream_tool_call_delta" => ChatCompletionStreamResponse::builder("chatcmpl-stream-2", "m")
            .created(1_700_000_000)
            .add_choice_tool_name(0, "call_1", "get_weather")
            .build(),
        "stream_finish" => ChatCompletionStreamResponse::builder("chatcmpl-stream-3", "m")
            .created(1_700_000_000)
            .add_choice_finish_reason(0, "stop", None)
            .build(),
        "stream_final_usage" => {
            // Intermediate chunks carry `"usage": null` when `include_usage` is
            // enabled; verify the protocol type deserializes that placeholder.
            let intermediate: ChatCompletionStreamResponse = serde_json::from_str(
                r#"{"id":"chatcmpl-stream-4","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[],"usage":null}"#,
            )
            .map_err(|err| format!("stream chunk with usage: null failed to deserialize: {err}"))?;
            if intermediate.usage.is_some() {
                return Err("stream chunk with usage: null deserialized to Some".to_string());
            }

            ChatCompletionStreamResponse::builder("chatcmpl-stream-4", "m")
                .created(1_700_000_000)
                .usage(Usage::from_counts(5, 2).with_complete_details())
                .build()
        }
        other => return Err(format!("unknown stream fixture: {other}")),
    };
    serde_json::to_value(&chunk).map_err(|err| format!("stream chunk failed to serialize: {err}"))
}

fn build_messages_response_fixture(name: &str) -> Result<Value, String> {
    let message = match name {
        "unary_text" => Message {
            id: "msg_recorded_1".to_string(),
            message_type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![ContentBlock::Text {
                text: "Hello!".to_string(),
                citations: None,
            }],
            model: "m".to_string(),
            stop_reason: Some(StopReason::EndTurn),
            stop_sequence: None,
            stop_details: None,
            usage: MessagesUsage::from_counts(5, 2),
            container: None,
        },
        other => return Err(format!("unknown messages response fixture: {other}")),
    };
    serde_json::to_value(&message).map_err(|err| format!("message failed to serialize: {err}"))
}

#[test]
fn recorded_cases_metadata_and_shapes_hold() -> Result<(), String> {
    for &(name, data) in SUITES {
        let suite = load_suite(name, data)?;
        verify_suite_metadata(&suite);
        match suite.family.as_str() {
            "chat_completions" => {
                for case in &suite.response_cases {
                    check_shape(case, &build_response_fixture(&case.fixture)?)?;
                }
                for case in &suite.stream_cases {
                    check_shape(case, &build_stream_fixture(&case.fixture)?)?;
                }
            }
            "messages" => {
                for case in &suite.response_cases {
                    check_shape(case, &build_messages_response_fixture(&case.fixture)?)?;
                }
                assert!(
                    suite.stream_cases.is_empty(),
                    "messages stream cases have no fixtures yet"
                );
            }
            other => return Err(format!("unhandled family in shape test: {other}")),
        }
    }
    Ok(())
}

/// A request type driven through `ValidatedJson` by recorded cases, with the
/// passthrough map holding unknown top-level fields.
#[cfg(feature = "axum")]
trait RecordedRequest:
    serde::de::DeserializeOwned
    + serde::Serialize
    + validator::Validate
    + openai_protocol::validated::Normalizable
    + std::fmt::Debug
    + Send
    + 'static
{
    fn passthrough(&self) -> &serde_json::Map<String, Value>;
}

#[cfg(feature = "axum")]
impl RecordedRequest for openai_protocol::chat::ChatCompletionRequest {
    fn passthrough(&self) -> &serde_json::Map<String, Value> {
        &self.other
    }
}

#[cfg(feature = "axum")]
impl RecordedRequest for openai_protocol::messages::CreateMessageRequest {
    fn passthrough(&self) -> &serde_json::Map<String, Value> {
        &self.other
    }
}

#[cfg(feature = "axum")]
impl RecordedRequest for openai_protocol::messages::CountMessageTokensRequest {
    fn passthrough(&self) -> &serde_json::Map<String, Value> {
        &self.other
    }
}

/// Drives one request case through `ValidatedJson::<T>` and verifies the
/// outcome against the case's expectation.
#[cfg(feature = "axum")]
fn drive_request_case<T: RecordedRequest>(
    runtime: &tokio::runtime::Runtime,
    case: &RequestCase,
) -> Result<(), String> {
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
        http::Request,
    };
    use openai_protocol::validated::ValidatedJson;

    let content_type = case.content_type.as_deref().unwrap_or("application/json");
    let payload = match (&case.raw_body, &case.body) {
        (Some(raw), None) => raw.clone(),
        (None, Some(json)) => serde_json::to_string(json)
            .map_err(|err| format!("case {}: body failed to serialize: {err}", case.id))?,
        _ => {
            return Err(format!(
                "case {} must set exactly one of body or raw_body",
                case.id
            ));
        }
    };
    let request = Request::builder()
        .method("POST")
        .header("content-type", content_type)
        .body(Body::from(payload))
        .map_err(|err| format!("case {}: HTTP request failed to build: {err}", case.id))?;

    let outcome = runtime.block_on(ValidatedJson::<T>::from_request(request, &()));

    match (&case.expect, outcome) {
        (
            RequestExpectation::Accept {
                passthrough_keys,
                re_serialized,
            },
            Ok(ValidatedJson(parsed)),
        ) => {
            let body_obj = case.body.as_ref().and_then(Value::as_object);
            for key in passthrough_keys {
                let expected = body_obj.and_then(|obj| obj.get(key)).ok_or_else(|| {
                    format!(
                        "case {}: passthrough key {key:?} missing from input body",
                        case.id
                    )
                })?;
                assert_eq!(
                    parsed.passthrough().get(key),
                    Some(expected),
                    "case {}: passthrough key {key:?} mismatch in other={:?}",
                    case.id,
                    parsed.passthrough()
                );
            }
            if !passthrough_keys.is_empty() || !re_serialized.is_empty() {
                let wire = serde_json::to_value(&parsed).map_err(|err| {
                    format!(
                        "case {}: accepted request failed to serialize: {err}",
                        case.id
                    )
                })?;
                for key in passthrough_keys {
                    let expected = body_obj.and_then(|obj| obj.get(key)).ok_or_else(|| {
                        format!(
                            "case {}: passthrough key {key:?} missing from input body",
                            case.id
                        )
                    })?;
                    assert_eq!(
                        wire.get(key),
                        Some(expected),
                        "case {}: passthrough key {key:?} mismatch in re-serialized {wire}",
                        case.id
                    );
                }
                for (pointer, expected) in re_serialized {
                    let actual = wire.pointer(pointer).ok_or_else(|| {
                        format!(
                            "case {}: missing pointer {pointer} in re-serialized {wire}",
                            case.id
                        )
                    })?;
                    assert_eq!(
                        actual, expected,
                        "case {}: pointer {pointer} mismatch in {wire}",
                        case.id
                    );
                }
            }
        }
        (RequestExpectation::Accept { .. }, Err(response)) => {
            let status = response.status();
            let bytes = runtime
                .block_on(to_bytes(response.into_body(), usize::MAX))
                .map_err(|err| err.to_string())?;
            let text = String::from_utf8_lossy(&bytes);
            return Err(format!(
                "case {}: expected accept, got {status} with body {text}",
                case.id
            ));
        }
        (
            RequestExpectation::Refuse {
                status: expected_status,
                error_type,
                code,
                param,
            },
            Err(response),
        ) => {
            let actual_status = response.status().as_u16();
            let bytes = runtime
                .block_on(to_bytes(response.into_body(), usize::MAX))
                .map_err(|err| err.to_string())?;
            let envelope: Value = serde_json::from_slice(&bytes).map_err(|err| {
                format!("case {}: refusal body is not valid JSON: {err}", case.id)
            })?;

            assert_eq!(
                actual_status, *expected_status,
                "case {}: status mismatch, envelope={envelope}",
                case.id
            );
            assert_eq!(
                envelope.pointer("/error/type").and_then(Value::as_str),
                Some(error_type.as_str()),
                "case {}: error.type mismatch, envelope={envelope}",
                case.id
            );
            assert_eq!(
                envelope.pointer("/error/code").and_then(Value::as_str),
                Some(code.as_str()),
                "case {}: error.code mismatch, envelope={envelope}",
                case.id
            );
            let actual_param = envelope.pointer("/error/param").ok_or_else(|| {
                format!(
                    "case {}: missing /error/param in envelope={envelope}",
                    case.id
                )
            })?;
            let expected_param = param
                .as_deref()
                .map_or(Value::Null, |value| Value::String(value.to_string()));
            assert_eq!(
                actual_param, &expected_param,
                "case {}: error.param mismatch, envelope={envelope}",
                case.id
            );
        }
        (RequestExpectation::Refuse { .. }, Ok(ValidatedJson(parsed))) => {
            return Err(format!(
                "case {}: expected refusal, but request was accepted: {parsed:?}",
                case.id
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "axum")]
#[test]
#[expect(
    clippy::print_stderr,
    reason = "prints the recorded-cases RESULT summary line when run with --nocapture"
)]
fn recorded_cases_hold_every_published_family() -> Result<(), String> {
    use openai_protocol::{
        chat::ChatCompletionRequest,
        messages::{CountMessageTokensRequest, CreateMessageRequest},
    };

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .map_err(|err| err.to_string())?;

    let mut cases = 0usize;
    let mut departures = 0usize;
    let mut undecided_departures = 0usize;

    for &(name, data) in SUITES {
        let suite = load_suite(name, data)?;
        match suite.family.as_str() {
            "chat_completions" => {
                for case in &suite.request_cases {
                    match case.endpoint.as_deref() {
                        None => drive_request_case::<ChatCompletionRequest>(&runtime, case)?,
                        Some(other) => {
                            return Err(format!("case {}: unknown endpoint {other}", case.id));
                        }
                    }
                }
            }
            "messages" => {
                for case in &suite.request_cases {
                    let cites_count_tokens = case.page.ends_with("/messages-count-tokens");
                    match (case.endpoint.as_deref(), cites_count_tokens) {
                        (None, false) => {
                            drive_request_case::<CreateMessageRequest>(&runtime, case)?;
                        }
                        (Some("count_tokens"), true) => {
                            drive_request_case::<CountMessageTokensRequest>(&runtime, case)?;
                        }
                        (endpoint, _) => {
                            return Err(format!(
                                "case {}: endpoint {endpoint:?} does not match page {}",
                                case.id, case.page
                            ));
                        }
                    }
                }
            }
            other => {
                return Err(format!("unhandled family in request test: {other}"));
            }
        }

        cases += suite.request_cases.len() + suite.response_cases.len() + suite.stream_cases.len();
        departures += suite.departures.len();
        undecided_departures += suite
            .departures
            .iter()
            .filter(|dep| dep.kind == DepartureKind::Undecided)
            .count();
    }

    let families = SUITES.len();
    eprintln!(
        "RESULT families={families} cases={cases} departures={departures} \
         undecided_departures={undecided_departures}"
    );
    Ok(())
}

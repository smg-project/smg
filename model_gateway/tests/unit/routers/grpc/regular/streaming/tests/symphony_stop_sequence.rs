//! A stop sequence of the request's that matched inside a call reaches Symphony as another
//! finish than the model's stop: it never completes the call. The model's own stop closes a call
//! where the table says it does (a stop row, or the tagged syntax's close at the stop); the stop
//! sequence leaves the call cut, its bytes as the model wrote them, on every driver. The client's
//! finish reason is the same either way. Which word ends the call (`CallEnd`), which no client
//! reads, is pinned by the reader's tests.

use std::{sync::Arc, time::Instant};

use openai_protocol::{
    chat::ChatChoice,
    common::{StringOrArray, Tool},
};
use serde_json::{json, Value};
use smg_grpc_client::{
    tokenspeed_proto::{self, generate_complete::MatchedStop as TokenSpeedMatchedStop},
    vllm_engine::proto::{self, generate_complete::MatchedStop},
};
use symphony::{
    formats::{minimax_m3, minimax_m3::SEPARATOR, muse_spark},
    Format,
};

use super::{
    super::*,
    eof::{
        chat_spec, chat_text, chunk, collect_events, complete, dispatch, processor,
        scripted_stream, CharacterTokenizer,
    },
    symphony_chat::{assigned, assigned_message, message_events},
};
use crate::routers::grpc::{
    proto_wrapper::ProtoGenerateComplete, regular::processor::ResponseProcessor,
};

/// A `lookup` call as a table writes it, ended by a stop: what the model wrote up to there
/// (`prefix`), the text the request names as a stop sequence (`stop`), and what the model went
/// on to write (`rest`). `closed` is the arguments a client reads when the model's own stop ends
/// the output after `prefix`, `cut` when the stop sequence does; `closed_input` and `cut_input`
/// are the whole Messages answer's `input` for each.
struct StoppedCall {
    name: &'static str,
    format: fn() -> Format,
    prompt: &'static str,
    prefix: String,
    stop: &'static str,
    rest: String,
    closed: &'static str,
    cut: &'static str,
    closed_input: Value,
    cut_input: Value,
}

/// The `lookup` tool with its parameters declared, so that a tagged syntax writes a value as it
/// arrives: `city` a string, `days` an integer.
fn declared_tools() -> Arc<[Tool]> {
    serde_json::from_value::<Vec<Tool>>(json!([{
        "type": "function", "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string"}, "days": {"type": "integer"}
            }}
        }
    }]))
    .expect("tools")
    .into()
}

/// MiniMax M3's template writes its separator before every tag.
fn separated(text: &str) -> String {
    text.replace('<', &format!("{SEPARATOR}<"))
}

impl StoppedCall {
    /// Muse Spark, whose stop row closes the call the model's stop finds open, the stop sequence
    /// the next parameter's tag. The call is given as data, which closes its object at the end
    /// of its text whatever ended it: the client reads the same arguments at either stop.
    fn muse_spark() -> Self {
        Self {
            name: "muse_spark",
            format: muse_spark,
            prompt: "<|start|>assistant",
            prefix: concat!(
                " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n",
                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
            )
            .to_string(),
            stop: "<atem:parameter name=\"days\">",
            rest: "3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>".to_string(),
            closed: r#"{"city": "Paris"}"#,
            cut: r#"{"city": "Paris"}"#,
            closed_input: json!({"city": "Paris"}),
            cut_input: json!({"city": "Paris"}),
        }
    }

    /// MiniMax M3, the stop sequence the next parameter's tag: the model's stop between two
    /// parameters closes the object.
    fn minimax_m3_between_parameters() -> Self {
        Self {
            name: "minimax_m3 between parameters",
            format: minimax_m3,
            prompt: "",
            prefix: format!(
                "{}{SEPARATOR}",
                separated("<tool_call>\n<invoke name=\"lookup\">\n<city>Seattle</city>\n")
            ),
            stop: "<days>",
            rest: separated("3</days>\n</invoke>\n</tool_call>"),
            closed: r#"{"city": "Seattle"}"#,
            cut: r#"{"city": "Seattle""#,
            closed_input: json!({"city": "Seattle"}),
            cut_input: json!({"city": "Seattle"}),
        }
    }

    /// MiniMax M3, the stop sequence inside a parameter's value: the model's stop there closes
    /// the string and the object, where the cut leaves no member whole.
    fn minimax_m3_inside_a_value() -> Self {
        Self {
            name: "minimax_m3 inside a value",
            format: minimax_m3,
            prompt: "",
            prefix: separated("<tool_call>\n<invoke name=\"lookup\">\n<city>Se"),
            stop: "attle",
            rest: separated("</city>\n</invoke>\n</tool_call>"),
            closed: r#"{"city": "Se"}"#,
            cut: r#"{"city": "Se"#,
            closed_input: json!({"city": "Se"}),
            cut_input: json!({}),
        }
    }

    /// Every call the tests read.
    fn all() -> [Self; 3] {
        [
            Self::muse_spark(),
            Self::minimax_m3_between_parameters(),
            Self::minimax_m3_inside_a_value(),
        ]
    }

    /// The whole output the model wrote, the stop sequence in it.
    fn output(&self) -> String {
        format!("{}{}{}", self.prefix, self.stop, self.rest)
    }

    fn chat_spec(&self) -> ChatResponseSpec {
        let mut spec = assigned(chat_spec(true), (self.format)(), self.prompt);
        spec.tools = Some(declared_tools());
        spec
    }

    fn message_spec(&self) -> MessagesResponseSpec {
        let mut spec = assigned_message((self.format)(), self.prompt, false);
        spec.chat_tools = declared_tools();
        spec
    }
}

/// How the output ended.
#[derive(Clone, Copy, Debug)]
enum End {
    /// The model's own stop after the prefix: the engine's `stop`, no stop sequence matched.
    ModelStop,
    /// The gateway's stop decoder matched the request's stop sequence.
    DecoderMatched,
    /// The engine matched the request's stop sequence and reports the string.
    EngineMatched,
    /// The token limit cut the output after the prefix: the call a cut finds open.
    TokenLimit,
}

const ENDS: [End; 3] = [End::ModelStop, End::DecoderMatched, End::EngineMatched];

impl End {
    /// Whether a stop sequence ended the output.
    fn stop_sequence(self) -> bool {
        matches!(self, End::DecoderMatched | End::EngineMatched)
    }

    /// The arguments a client reads for `call` ended this way.
    fn arguments(self, call: &StoppedCall) -> &'static str {
        match self {
            End::ModelStop => call.closed,
            End::DecoderMatched | End::EngineMatched | End::TokenLimit => call.cut,
        }
    }

    /// The text the engine sends: the whole output where the gateway's decoder stops it, the
    /// prefix where the model or the engine ended it there.
    fn engine_output(self, call: &StoppedCall) -> String {
        match self {
            End::DecoderMatched => call.output(),
            End::ModelStop | End::EngineMatched | End::TokenLimit => call.prefix.clone(),
        }
    }

    /// The stop sequence the request gives the gateway's decoder.
    fn decoder_stop(self, call: &StoppedCall) -> Option<&'static str> {
        matches!(self, End::DecoderMatched).then_some(call.stop)
    }

    /// The matched stop the client is told.
    fn matched_stop(self, call: &StoppedCall) -> Value {
        match self {
            End::ModelStop | End::TokenLimit => Value::Null,
            End::DecoderMatched | End::EngineMatched => Value::String(call.stop.to_string()),
        }
    }

    /// The engine's finish reason.
    fn reason(self) -> &'static str {
        match self {
            End::TokenLimit => "length",
            End::ModelStop | End::DecoderMatched | End::EngineMatched => "stop",
        }
    }

    /// The engine's Complete frame for this end.
    fn complete(self, call: &StoppedCall) -> proto::GenerateResponse {
        let mut frame = complete(0, self.reason());
        if let (End::EngineMatched, Some(proto::generate_response::Response::Complete(done))) =
            (self, frame.response.as_mut())
        {
            done.matched_stop = Some(MatchedStop::MatchedStopStr(call.stop.to_string()));
        }
        frame
    }

    /// What a stop of this kind does to the call, for an assertion's message.
    fn expected(self) -> &'static str {
        match self {
            End::ModelStop => "the model's stop closes the call",
            End::DecoderMatched | End::EngineMatched => "a stop sequence leaves the call cut",
            End::TokenLimit => "the token limit leaves the call cut",
        }
    }
}

/// The engine's frames for `call` ended as `end`: the prefix as one chunk, the rest (where the
/// engine sends it) as another, then the engine's Complete when `completed`.
fn frames(call: &StoppedCall, end: End, completed: bool) -> Vec<proto::GenerateResponse> {
    let output = end.engine_output(call);
    let (head, tail) = output.split_at(call.prefix.len());
    let mut responses = vec![chunk(0, head)];
    if !tail.is_empty() {
        responses.push(chunk(0, tail));
    }
    if completed {
        responses.push(end.complete(call));
    }
    responses
}

/// The whole chat choice for `call` ended as `end`, read by the non-streaming driver.
async fn whole_choice(call: &StoppedCall, end: End) -> ChatChoice {
    let output_ids: Vec<u32> = end.engine_output(call).chars().map(u32::from).collect();
    let complete = ProtoGenerateComplete::TokenSpeed(tokenspeed_proto::GenerateComplete {
        output_ids,
        finish_reason: end.reason().to_string(),
        matched_stop: matches!(end, End::EngineMatched)
            .then(|| TokenSpeedMatchedStop::MatchedStopStr(call.stop.to_string())),
        ..Default::default()
    });
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let stop = end
        .decoder_stop(call)
        .map(|stop| StringOrArray::String(stop.to_string()));
    let mut decoder =
        utils::create_stop_decoder(&tokenizer, stop.as_ref(), None, false, false, true);
    let processor = ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::disabled(),
    );
    let (choice, _) = processor
        .process_single_choice(
            "test-request",
            &complete,
            0,
            &call.chat_spec(),
            "test-model",
            &tokenizer,
            &mut decoder,
            0,
            false,
            false,
            None,
            None,
        )
        .await
        .expect("a choice");
    choice
}

/// The chat stream's events for `call` ended as `end`.
async fn streamed_chat(call: &StoppedCall, end: End) -> Vec<Value> {
    let (stream, server) = scripted_stream(frames(call, end, true), "0").await;
    let (tx, rx) = sse_channel();
    let stop = end
        .decoder_stop(call)
        .map(|stop| StringOrArray::String(stop.to_string()));
    let result = processor(true)
        .process_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            (stop, None, false, false, false),
            call.chat_spec(),
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(
        result.is_ok(),
        "{} {end:?}: the stream ends whole: {result:?}",
        call.name
    );
    events
}

/// The tool-call arguments of choice 0 as streamed, joined, the name of each call that started,
/// and the finish chunk's reason and matched stop.
fn streamed_call(events: &[Value]) -> (Vec<String>, String, String, Value) {
    let mut names = Vec::new();
    let mut arguments = String::new();
    for call in events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["tool_calls"].as_array())
        .flatten()
    {
        if let Some(name) = call["function"]["name"].as_str() {
            names.push(name.to_string());
        }
        arguments.push_str(call["function"]["arguments"].as_str().unwrap_or(""));
    }
    let finish = events
        .iter()
        .find(|event| event["choices"][0]["finish_reason"].is_string())
        .expect("a finish chunk");
    (
        names,
        arguments,
        finish["choices"][0]["finish_reason"]
            .as_str()
            .expect("the reason")
            .to_string(),
        finish["choices"][0]["matched_stop"].clone(),
    )
}

#[tokio::test]
async fn a_whole_call_a_stop_sequence_ended_stays_cut_where_the_models_stop_closes_it() {
    for call in StoppedCall::all() {
        for end in ENDS {
            let name = call.name;
            let choice = whole_choice(&call, end).await;
            let calls = choice.message.tool_calls.as_ref().expect("the call");
            assert_eq!(
                calls.len(),
                1,
                "{name} {end:?}: one call is read: {choice:?}"
            );
            assert_eq!(
                calls[0].function.name, "lookup",
                "{name} {end:?}: the call's name"
            );
            assert_eq!(
                calls[0].function.arguments.as_deref(),
                Some(end.arguments(&call)),
                "{name} {end:?}: {}: {choice:?}",
                end.expected()
            );
            assert_eq!(
                choice.message.content, None,
                "{name} {end:?}: nothing of the call is content"
            );
            assert_eq!(
                choice.finish_reason.as_deref(),
                Some("tool_calls"),
                "{name} {end:?}: a stop after a call finishes `tool_calls`, whichever stop it was"
            );
            assert_eq!(
                choice.matched_stop.clone().unwrap_or(Value::Null),
                end.matched_stop(&call),
                "{name} {end:?}: the matched stop is the client's as before"
            );
        }
    }
}

#[tokio::test]
async fn a_streamed_call_a_stop_sequence_ended_stays_cut_where_the_models_stop_closes_it() {
    for call in StoppedCall::all() {
        let name = call.name;
        // What the client reads beside a call the token limit cut at the same place: a table may
        // release text it held when a cut finds the call open (MiniMax M3's newline before the
        // next tag, as a malformed run's text, which is content).
        let beside_a_cut = chat_text(&streamed_chat(&call, End::TokenLimit).await, 0, "content");
        for end in ENDS {
            let events = streamed_chat(&call, end).await;
            let (names, arguments, finish, matched_stop) = streamed_call(&events);
            assert_eq!(
                names,
                ["lookup"],
                "{name} {end:?}: one call starts: {events:#?}"
            );
            assert_eq!(
                arguments,
                end.arguments(&call),
                "{name} {end:?}: {}: {events:#?}",
                end.expected()
            );
            let beside = if end.stop_sequence() {
                beside_a_cut.as_str()
            } else {
                ""
            };
            assert_eq!(
                chat_text(&events, 0, "content"),
                beside,
                "{name} {end:?}: nothing of a closed call is content, and beside a cut one what \
                 the token limit's cut leaves: {events:#?}"
            );
            assert_eq!(
                finish, "tool_calls",
                "{name} {end:?}: a stop after a call finishes `tool_calls`, whichever stop it was"
            );
            assert_eq!(
                matched_stop,
                end.matched_stop(&call),
                "{name} {end:?}: the matched stop is the client's as before"
            );
        }
    }
}

/// A Messages stream's `tool_use` input as streamed, joined, and its stop reason and stop
/// sequence.
fn streamed_input(events: &[Value]) -> (String, Value, Value) {
    let input = events
        .iter()
        .filter(|event| event["type"] == "content_block_delta")
        .filter_map(|event| event["delta"]["partial_json"].as_str())
        .collect();
    let delta = events
        .iter()
        .find(|event| event["type"] == "message_delta")
        .expect("a message_delta");
    (
        input,
        delta["delta"]["stop_reason"].clone(),
        delta["delta"]["stop_sequence"].clone(),
    )
}

/// The Messages stream ends at the engine's Complete or, where the gateway's decoder matched
/// the stop sequence, also at the transport's end with no Complete: both ends read the stop as
/// the stop it was.
#[tokio::test]
async fn a_streamed_message_call_a_stop_sequence_ended_stays_cut() {
    for call in StoppedCall::all() {
        let name = call.name;
        for (end, completed) in [
            (End::ModelStop, true),
            (End::DecoderMatched, true),
            (End::DecoderMatched, false),
            (End::EngineMatched, true),
        ] {
            let (result, events) = message_events(
                frames(&call, end, completed),
                call.message_spec(),
                end.decoder_stop(&call),
            )
            .await;
            assert!(
                result.is_ok(),
                "{name} {end:?} completed={completed}: the stream ends whole: {result:?}"
            );
            let (input, stop_reason, stop_sequence) = streamed_input(&events);
            assert_eq!(
                input,
                end.arguments(&call),
                "{name} {end:?} completed={completed}: {}: {events:#?}",
                end.expected()
            );
            assert_eq!(
                stop_reason, "tool_use",
                "{name} {end:?} completed={completed}: a call made stops for the call"
            );
            assert_eq!(
                stop_sequence,
                Value::Null,
                "{name} {end:?} completed={completed}: a stop for the call names no sequence"
            );
        }
    }
}

/// The whole Messages answer's `input` is the value the arguments' complete members make: a stop
/// sequence between two parameters gives the members the model's stop does, one inside a value
/// leaves that member out, where the model's stop closes the value.
#[tokio::test]
async fn a_whole_message_call_a_stop_sequence_ended_keeps_its_complete_members_alone() {
    for call in StoppedCall::all() {
        let name = call.name;
        for end in ENDS {
            let mut frame = end.complete(&call);
            if let Some(proto::generate_response::Response::Complete(done)) = &mut frame.response {
                done.output_ids = end.engine_output(&call).chars().map(u32::from).collect();
                done.completion_tokens = done.output_ids.len() as u32;
            }
            let (stream, server) = scripted_stream(vec![frame], "0").await;
            let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
            let stop = end
                .decoder_stop(&call)
                .map(|stop| StringOrArray::String(stop.to_string()));
            let mut decoder =
                utils::create_stop_decoder(&tokenizer, stop.as_ref(), None, false, false, true);
            let result = ResponseProcessor::new(
                ToolParserFactory::new(),
                ReasoningParserFactory::new(),
                utils::ParserResolver::disabled(),
            )
            .process_non_streaming_messages_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                call.message_spec(),
                dispatch(),
                tokenizer,
                &mut decoder,
            )
            .await;
            server.abort();
            let Ok((message, _)) = result else {
                panic!("{name} {end:?}: the message is answered, not refused");
            };
            let message = serde_json::to_value(&message).expect("the message");
            let content = message["content"].as_array().expect("the content");
            assert_eq!(
                content.len(),
                1,
                "{name} {end:?}: one block, the call: {message:#}"
            );
            assert_eq!(
                (&content[0]["type"], &content[0]["name"]),
                (&json!("tool_use"), &json!("lookup")),
                "{name} {end:?}: the block is the call: {message:#}"
            );
            let input = if end.stop_sequence() {
                &call.cut_input
            } else {
                &call.closed_input
            };
            assert_eq!(
                &content[0]["input"],
                input,
                "{name} {end:?}: {}: {message:#}",
                end.expected()
            );
            assert_eq!(
                message["stop_reason"], "tool_use",
                "{name} {end:?}: a call made stops for the call"
            );
            assert_eq!(
                message["stop_sequence"],
                Value::Null,
                "{name} {end:?}: a stop for the call names no sequence"
            );
        }
    }
}

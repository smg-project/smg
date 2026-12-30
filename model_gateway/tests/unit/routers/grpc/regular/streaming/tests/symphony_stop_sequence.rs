use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Instant,
};

use llm_tokenizer::{
    chat_template::ChatTemplateParams,
    traits::{Decoder, Encoder, Encoding},
};
use openai_protocol::{
    chat::{ChatChoice, ChatCompletionRequest},
    common::{StringOrArray, Tool},
};
use serde_json::{json, Value};
use smg_grpc_client::{
    mlx_engine::proto as mlx_proto,
    sglang_proto::{self as sglang, generate_response::Response as SchedulerEvent},
    tokenspeed_proto::{self, generate_complete::MatchedStop as TokenSpeedMatchedStop},
    trtllm_proto,
    vllm_engine::proto::{self, generate_complete::MatchedStop},
};
use symphony::{
    formats::{glm4, minimax_m3, minimax_m3::SEPARATOR, muse_spark, qwen3},
    CallSyntax, Format,
};
use tokio::task::JoinHandle;

use super::{
    super::*,
    eof::{
        byte_fallback_reasoning_tokenizer, chat_spec, chat_text, chunk, chunk_of_ids,
        chunk_with_logprobs, collect_events, complete, dispatch, processor, scripted_stream,
        CharacterTokenizer,
    },
    symphony_chat::{
        assigned, assigned_message, message_blocks, message_events, scraped, series_line,
    },
    usage::scheduler_stream,
};
use crate::routers::grpc::{
    proto_wrapper::ProtoGenerateComplete,
    regular::{
        processor::ResponseProcessor,
        symphony::{asked, reasoning_open_for, Assignment, Reading, StopRest},
    },
};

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

fn separated(text: &str) -> String {
    text.replace('<', &format!("{SEPARATOR}<"))
}

impl StoppedCall {
    /// The call is given as data, which closes its object at the end of its text whatever ended it,
    /// so the model's stop and the stop sequence give the same arguments.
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

    fn all() -> [Self; 3] {
        [
            Self::muse_spark(),
            Self::minimax_m3_between_parameters(),
            Self::minimax_m3_inside_a_value(),
        ]
    }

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

#[derive(Clone, Copy, Debug)]
enum End {
    ModelStop,
    DecoderMatched,
    EngineMatched,
    TokenLimit,
}

const ENDS: [End; 3] = [End::ModelStop, End::DecoderMatched, End::EngineMatched];

impl End {
    fn stop_sequence(self) -> bool {
        matches!(self, End::DecoderMatched | End::EngineMatched)
    }

    fn arguments(self, call: &StoppedCall) -> &'static str {
        match self {
            End::ModelStop => call.closed,
            End::DecoderMatched | End::EngineMatched | End::TokenLimit => call.cut,
        }
    }

    fn engine_output(self, call: &StoppedCall) -> String {
        match self {
            End::DecoderMatched => call.output(),
            End::ModelStop | End::EngineMatched | End::TokenLimit => call.prefix.clone(),
        }
    }

    fn decoder_stop(self, call: &StoppedCall) -> Option<&'static str> {
        matches!(self, End::DecoderMatched).then_some(call.stop)
    }

    fn matched_stop(self, call: &StoppedCall) -> Value {
        match self {
            End::ModelStop | End::TokenLimit => Value::Null,
            End::DecoderMatched | End::EngineMatched => Value::String(call.stop.to_string()),
        }
    }

    fn reason(self) -> &'static str {
        match self {
            End::TokenLimit => "length",
            End::ModelStop | End::DecoderMatched | End::EngineMatched => "stop",
        }
    }

    fn complete(self, call: &StoppedCall) -> proto::GenerateResponse {
        let mut frame = complete(0, self.reason());
        if let (End::EngineMatched, Some(proto::generate_response::Response::Complete(done))) =
            (self, frame.response.as_mut())
        {
            done.matched_stop = Some(MatchedStop::MatchedStopStr(call.stop.to_string()));
        }
        frame
    }

    fn expected(self) -> &'static str {
        match self {
            End::ModelStop => "the model's stop closes the call",
            End::DecoderMatched | End::EngineMatched => "a stop sequence leaves the call cut",
            End::TokenLimit => "the token limit leaves the call cut",
        }
    }
}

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
    let processor = ResponseProcessor::new();
    let (choice, _) = processor
        .process_single_choice(
            "test-request",
            &complete,
            0,
            &call.chat_spec(),
            "test-model",
            &tokenizer,
            &mut decoder,
        )
        .await
        .expect("a choice");
    choice
}

async fn streamed_chat(call: &StoppedCall, end: End) -> Vec<Value> {
    let (stream, server) = scripted_stream(frames(call, end, true), "0").await;
    let (tx, rx) = sse_channel();
    let stop = end
        .decoder_stop(call)
        .map(|stop| StringOrArray::String(stop.to_string()));
    let result = processor()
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
        // A table may release text it held when a cut finds the call open, such as MiniMax M3's
        // newline before the next tag.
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
            let result = ResponseProcessor::new()
                .process_non_streaming_messages_response(
                    context::ExecutionResult::Single {
                        stream,
                        dispatch_start: Instant::now(),
                    },
                    call.message_spec(),
                    dispatch(),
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

/// The ids the test tokenizer gives the thought's two markers: past every character.
const OPEN: u32 = 0x11_0000;
const CLOSE: u32 = 0x11_0001;
const MARKERS: [(&str, u32); 2] = [("<think>", OPEN), ("</think>", CLOSE)];

#[derive(Default)]
struct Marked {
    characters: CharacterTokenizer,
    decoded_ids: AtomicUsize,
}

impl Encoder for Marked {
    fn encode(&self, text: &str, _add_special_tokens: bool) -> anyhow::Result<Encoding> {
        let mut ids = Vec::new();
        let mut rest = text;
        while let Some(character) = rest.chars().next() {
            let marker = MARKERS.iter().find(|(marker, _)| rest.starts_with(marker));
            let (id, len) = marker.map_or_else(
                || (u32::from(character), character.len_utf8()),
                |found| (found.1, found.0.len()),
            );
            ids.push(id);
            rest = &rest[len..];
        }
        Ok(Encoding::Plain(ids))
    }

    fn encode_batch(
        &self,
        texts: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        texts
            .iter()
            .map(|text| self.encode(text, add_special_tokens))
            .collect()
    }
}

impl Decoder for Marked {
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.decoded_ids.fetch_add(ids.len(), Ordering::Relaxed);
        ids.iter()
            .map(|id| match MARKERS.iter().find(|(_, marker)| marker == id) {
                Some((marker, _)) => Ok((*marker).to_string()),
                None => self.characters.decode(&[*id], skip_special_tokens),
            })
            .collect()
    }
}

impl Tokenizer for Marked {
    fn apply_chat_template(
        &self,
        _messages: &[Value],
        _params: ChatTemplateParams<'_>,
    ) -> anyhow::Result<String> {
        Ok(OPENED.to_owned())
    }

    fn vocab_size(&self) -> usize {
        self.characters.vocab_size() + MARKERS.len()
    }

    fn get_special_tokens(&self) -> &llm_tokenizer::SpecialTokens {
        self.characters.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        MARKERS
            .iter()
            .find(|(marker, _)| *marker == token)
            .map(|(_, id)| *id)
            .or_else(|| self.characters.token_to_id(token))
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.decode(&[id], false).ok()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

const OPENED: &str = "<|im_start|>assistant\n<think>\n";
const STOP: &str = "STOP";
const THOUGHT: &str = "weigh the STOP sign";

fn thought_output() -> Vec<u32> {
    marked_ids(&format!("{THOUGHT}</think>Hello {STOP} and more"))
}

fn marked_ids(text: &str) -> Vec<u32> {
    Marked::default()
        .encode(text, false)
        .expect("ids")
        .token_ids()
        .to_vec()
}

fn span_for(assignment: &Assignment, stop: &str) -> Arc<StopRest> {
    let read = Reading(Arc::clone(&assignment.format), false);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(Marked::default());
    let stop = StringOrArray::String(stop.to_string());
    StopRest::prepare(
        Some(&read),
        Some(reasoning_open_for(&read, &assignment.prompt, false)),
        || false,
        true,
        &assignment.prompt,
        false,
        &utils::create_stop_decoder(&tokenizer, Some(&stop), None, false, false, false),
    )
    .expect("a streamed, unconstrained request with both markers in the vocabulary")
}

#[test]
fn the_string_stops_rest_in_the_thought_where_both_markers_are_one_token() {
    use llm_tokenizer::mock::MockTokenizer;

    let reading = Reading(Arc::new(qwen3(CallSyntax::Json)), false);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(Marked::default());
    let first_stop = |prompt: &str,
                      off: bool,
                      streamed: bool,
                      stops: Option<&StringOrArray>,
                      served: &Arc<dyn Tokenizer>| {
        let mut decoder = utils::create_stop_decoder(served, stops, None, false, false, false);
        let rest = StopRest::prepare(
            Some(&reading),
            Some(reasoning_open_for(&reading, prompt, false)),
            || {
                assert!(stops.is_some(), "no thinking lookup without stops");
                off
            },
            streamed,
            prompt,
            false,
            &decoder,
        )?;
        rest.apply(&mut decoder, None, 0);
        decoder
            .process_tokens(&marked_ids(STOP))
            .expect("first stop");
        Some(decoder.is_stopped())
    };

    let stop = StringOrArray::String(STOP.to_string());
    for (prompt, off, streamed, expected) in [
        (OPENED, false, true, Some(false)),
        ("<|im_start|>assistant\n", false, true, Some(true)),
        (OPENED, true, true, None),
        (
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            false,
            true,
            None,
        ),
        (OPENED, false, false, None),
    ] {
        assert_eq!(
            first_stop(prompt, off, streamed, Some(&stop), &tokenizer),
            expected,
            "{prompt:?} off={off} streamed={streamed}"
        );
    }
    for markers in [&MARKERS[..1], &MARKERS[1..], &[]] {
        let served: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new().with_tokens(markers));
        assert_eq!(first_stop(OPENED, false, true, Some(&stop), &served), None);
    }
    for marker in ["</think>", "<think>", "</think>\n\n", "prefix<think>"] {
        let stops = StringOrArray::Array(vec![STOP.to_string(), marker.to_string()]);
        assert_eq!(
            first_stop(OPENED, false, true, Some(&stops), &tokenizer),
            None,
            "{marker:?}"
        );
    }
    assert_eq!(first_stop(OPENED, false, true, None, &tokenizer), None);
    let decoder = utils::create_stop_decoder(&tokenizer, Some(&stop), None, false, false, false);
    assert!(StopRest::prepare(None, None, || false, true, OPENED, false, &decoder).is_none());
}

async fn marked_chat(mut spec: ChatResponseSpec, output: &[u32], split: usize) -> Vec<Value> {
    spec.expected_choices = 1;
    spec.stream_options.get_or_insert_default().include_usage = Some(true);
    let (head, tail) = output.split_at(split);
    let frames = vec![
        chunk_of_ids(0, head.to_vec()),
        chunk_of_ids(0, tail.to_vec()),
        complete(0, "stop"),
    ];
    marked_events(spec, frames, "0").await
}

async fn marked_events(
    spec: ChatResponseSpec,
    frames: Vec<proto::GenerateResponse>,
    status: &'static str,
) -> Vec<Value> {
    marked_stream(spec, scripted_stream(frames, status).await).await
}

async fn marked_stream(
    mut spec: ChatResponseSpec,
    (stream, server): (ProtoStream, JoinHandle<()>),
) -> Vec<Value> {
    let (tx, rx) = sse_channel();
    let result = processor()
        .process_streaming_chunks_inner(
            Instant::now(),
            None,
            stream,
            &dispatch(),
            Arc::new(Marked::default()),
            spec.skip_special_tokens,
            &mut spec,
            &tx,
            None,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    events
}

fn streaming_spec(prompt: &str, stop: &str, min_tokens: u32, choices: u32) -> ChatResponseSpec {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "qwen3", "messages": [], "stream": true, "separate_reasoning": true,
        "stop": [stop], "min_tokens": min_tokens, "n": choices
    }))
    .expect("chat request");
    let mut spec = assigned(
        ChatResponseSpec::from(&request),
        qwen3(CallSyntax::Json),
        prompt,
    );
    spec.stop_rest = Some(span_for(&spec.symphony, stop));
    spec
}

#[tokio::test]
async fn prepared_text_streams_protect_thoughts_and_forced_json_keeps_its_stops() {
    use crate::routers::grpc::{
        context::{
            ClientSelection, ExecutionPlan, ExecutionPlanKind, PlanSettings, RequestContext,
        },
        proto_wrapper::ProtoRequest,
        regular::stages::{
            chat::{ChatPreparationStage, ChatRequestBuildingStage},
            testing::{components, mock_backend_client},
        },
        spec::ResponseSpec,
    };

    const MODEL: &str = "Qwen/Qwen3-8B";
    const TEXT: &str = "plan STOP</think>answer STOP more";
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(Marked::default());
    let components = components();
    components
        .tokenizer_registry
        .load(MODEL, MODEL, "mock", || async move { Ok(tokenizer) })
        .await
        .expect("register tokenizer");
    let (client, engine) = mock_backend_client(MODEL).await;
    let builder = ChatRequestBuildingStage::new(PlanSettings {
        inject_pd_metadata: false,
        plan_kind: ExecutionPlanKind::Single,
    });
    for (mut body, output) in [
        (json!({}), TEXT),
        (json!({"response_format": {"type": "text"}}), TEXT),
        (
            json!({"tool_choice": {"type": "function", "function": {"name": "lookup"}}}),
            r#"{"city":"ParSTOPis"}"#,
        ),
        (
            json!({"tool_choice": "required"}),
            r#"[{"name":"lookup","parameters":{"city":"ParSTOPis"}}]"#,
        ),
    ] {
        let forced = body.get("tool_choice").is_some();
        if forced {
            body["tools"] = json!(declared_tools().as_ref());
        }
        body["model"] = json!(MODEL);
        body["messages"] = json!([{"role": "user", "content": "hi"}]);
        body["stream"] = json!(true);
        body["separate_reasoning"] = json!(true);
        body["stop"] = json!([STOP]);
        let request = serde_json::from_value(body).expect("chat request");
        let mut ctx =
            RequestContext::for_chat(Arc::new(request), None, MODEL.into(), components.clone());
        ChatPreparationStage::new(&[])
            .prepare(&mut ctx)
            .await
            .map_err(|response| response.status())
            .expect("prepared");
        ctx.state.clients = Some(ClientSelection::Single {
            client: client.clone(),
        });
        let built = builder
            .build_plan(&mut ctx)
            .await
            .map_err(|response| response.status())
            .expect("built");
        let ExecutionPlan::Single(ProtoRequest::Generate(mut wire)) = built.plan else {
            panic!("expected one worker request");
        };
        let ResponseSpec::Chat(spec) = built.spec else {
            panic!("expected a chat response");
        };
        assert_eq!(wire.json_schema().is_some(), forced, "{output}");
        assert_eq!(
            wire.take_stop_strings(),
            forced.then_some(STOP).as_slice(),
            "{output}"
        );
        let events = marked_chat(*spec, &marked_ids(output), 1).await;
        let (names, arguments, _, matched) = streamed_call(&events);
        assert_eq!(matched, STOP, "{output}");
        if forced {
            assert_eq!(names, ["lookup"]);
            assert_eq!(arguments, r#"{"city":"Par"#);
            assert_eq!(chat_text(&events, 0, "reasoning_content"), "");
        } else {
            assert_eq!(chat_text(&events, 0, "reasoning_content"), "plan STOP");
            assert_eq!(chat_text(&events, 0, "content"), "answer ");
        }
    }
    engine.abort();
}

#[tokio::test]
async fn string_stops_follow_the_readers_thoughts_across_tokens_and_chunks() {
    const TURN: &str = "<|im_start|>assistant\n";
    for (prompt, output, thought, answer) in [
        (TURN, "Hello STOP more", "", "Hello "),
        (OPENED, "plan</think>Hello STOP more", "plan", "Hello "),
        (
            OPENED,
            "plan</think>preface<think>STOP</think>answer STOP more",
            "planSTOP",
            "prefaceanswer ",
        ),
        (
            TURN,
            "preface<think>STOP</think>Hello STOP more",
            "STOP",
            "prefaceHello ",
        ),
    ] {
        let spec = streaming_spec(prompt, STOP, 0, 1);
        for ids in [marked_ids(output), output.chars().map(u32::from).collect()] {
            let split = ids.len() / 2;
            let events = marked_chat(spec.clone(), &ids, split).await;
            assert_eq!(chat_text(&events, 0, "content"), answer, "{output}");
            assert_eq!(
                chat_text(&events, 0, "reasoning_content"),
                thought,
                "{output}"
            );
            assert_eq!(streamed_call(&events).3, STOP, "{output}");
        }
    }
}

#[tokio::test]
async fn each_choices_string_stops_count_only_after_min_tokens() {
    for (stop, min_tokens, first, next, expected) in [
        ("X", 3, "X", "yX tail", "Xy"),
        ("XX", 4, "XX", "X tail", "X"),
        (STOP, 5, "STO", "P tail", ""),
        (STOP, 6, STOP, " again STOP tail", "STOP again "),
    ] {
        let spec = streaming_spec(OPENED, stop, min_tokens, 2);
        let head = marked_ids(&format!("a</think>{first}"));
        let frames = vec![
            chunk_of_ids(0, head.clone()),
            chunk_of_ids(1, head),
            chunk(1, next),
            chunk(0, next),
            complete(0, "length"),
            complete(1, "length"),
        ];
        let events = marked_events(spec, frames, "0").await;
        for index in [0, 1] {
            assert_eq!(
                chat_text(&events, index, "content"),
                expected,
                "{stop} at {min_tokens}"
            );
            let finish = events
                .iter()
                .map(|event| &event["choices"][0])
                .find(|choice| choice["index"] == index && choice["finish_reason"].is_string())
                .expect("choice finished");
            assert_eq!(finish["matched_stop"], stop);
        }
    }
}

fn scored_tokens(events: &[Value], index: u32) -> String {
    events
        .iter()
        .filter(|event| event["choices"][0]["index"] == index)
        .filter_map(|event| event["choices"][0]["logprobs"]["content"].as_array())
        .flatten()
        .filter_map(|row| row["token"].as_str())
        .collect()
}

#[tokio::test]
async fn sparse_delta_scores_follow_generated_positions_across_a_local_stop() {
    use proto::generate_response::Response::Chunk;

    for (stop, chunks, expected, matched) in [
        (STOP, &[("aa<t", "a<t"), ("x", "")][..], "a<t", false),
        (STOP, &[("t<t", "t"), ("x", "x")], "tx", false),
        (STOP, &[("t<t", "t")], "t", false),
        ("!", &[("a!x", "!x")], "!", true),
        ("!", &[("a!x", "x")], "", true),
        ("!", &[("ab!x", "b!x")], "b!", true),
        ("!", &[("a!a", "a")], "", true),
        ("!", &[("a!a", "a!")], "a!", true),
        ("!", &[("a!a", "!a")], "!", true),
        ("!", &[("aa!x", "a!x")], "a!", true),
        ("!", &[("a!x", "yx")], "", true),
        ("<", &[("a<t", "<t"), ("x", "")], "<", true),
        ("<", &[("a<t", "t")], "", true),
        ("<", &[("t<t", "t"), ("x", "")], "", true),
        ("<", &[("t<t", "t"), ("hink>b</think><x", "")], "t", true),
        (
            "<",
            &[("a<t", "<t"), ("hink>b</think>answer <x", "")],
            "<t",
            true,
        ),
        (
            "<",
            &[("a<t", "<t"), ("hink>bb</think>", "b"), ("<x", "")],
            "<tb",
            true,
        ),
    ] {
        let mut spec = streaming_spec("<|im_start|>assistant\n", stop, 0, 1);
        spec.logprobs = true;
        let mut frames = Vec::new();
        for &(generated, scored) in chunks {
            if scored.is_empty() {
                frames.push(chunk(0, generated));
                continue;
            }
            let mut response = chunk_with_logprobs(0, scored);
            let Some(Chunk(frame)) = &mut response.response else {
                panic!("expected a chunk");
            };
            frame.token_ids = marked_ids(generated);
            frame.completion_tokens = frame.token_ids.len() as u32;
            frames.push(response);
        }
        frames.push(complete(0, "length"));
        let events = marked_events(spec, frames, "0").await;
        assert_eq!(
            streamed_call(&events).3.as_str(),
            matched.then_some(stop),
            "{events:?}"
        );
        assert_eq!(scored_tokens(&events, 0), expected, "{chunks:?}");
    }
}

#[tokio::test]
async fn each_chunks_score_list_scores_its_own_tokens_alone() {
    let frame = |text, scores| {
        let ids = marked_ids(scores);
        sglang::GenerateResponse {
            response: Some(SchedulerEvent::Chunk(sglang::GenerateStreamChunk {
                token_ids: marked_ids(text),
                output_logprobs: Some(sglang::OutputLogProbs {
                    token_logprobs: vec![-0.5; ids.len()],
                    token_ids: ids,
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        }
    };
    for (stop, chunks, expected) in [
        ("z", &[("a", "ab"), ("c", "c"), ("d", "d")][..], "acd"),
        (
            "z",
            &[("a", "a"), ("b", "ab"), ("c", ""), ("e", "abce")],
            "abe",
        ),
        ("z", &[("ab", "b"), ("c", "abc")], "bc"),
        ("z", &[("cdef", "bdef")], "def"),
        ("z", &[("ab", "ab"), ("c", "c")], "abc"),
        ("z", &[("ab", "b"), ("c", "c")], "bc"),
        ("z", &[("a", "a"), ("b", ""), ("c", "c")], "ac"),
        ("!", &[("a", "a"), ("b!x", "b!xy")], "ab!"),
        ("!", &[("a", "a"), ("b!x", "!x")], "a!"),
        ("!", &[("a", "a"), ("b!", "b!x")], "ab!"),
        ("d", &[("ab", "b"), ("cdef", "bdef")], "bd"),
        ("d", &[("ab", "b"), ("cdef", "bcdef")], "bcd"),
    ] {
        let mut spec = streaming_spec("<|im_start|>assistant\n", stop, 0, 1);
        spec.logprobs = true;
        let frames = chunks.iter().map(|&(text, scores)| frame(text, scores));
        let events = marked_stream(spec, scheduler_stream(frames.collect()).await).await;
        assert_eq!(scored_tokens(&events, 0), expected, "{chunks:?}");
    }
}

#[tokio::test]
async fn chat_logprobs_end_with_the_token_that_completed_the_local_stop() {
    for (stop, chunks, expected) in [
        (STOP, &["answer STOP extra"][..], "answer STOP"),
        (STOP, &["answer ST", "OP extra"], "answer STOP"),
        (STOP, &["answer ", "STOP extra"], "answer STOP"),
        // The decoder holds a literal U+FFFD until the token that releases it.
        ("�", &["answer �<think>extra"], "answer �<"),
        ("�", &["answer �", "<think>extra"], "answer �<"),
        ("�", &["answer �", "�", "<think>extra"], "answer ��<"),
        ("�", &["answer ��"], "answer ��"),
        ("<", &["answer <tx"], "answer <"),
        ("<", &["answer <", "t", "x"], "answer <"),
        ("th", &["answer <t", "h", "ix"], "answer <th"),
        ("<", &["answer <thi"], "answer <"),
        (
            "<",
            &["answer <th", "ink>b</think><end"],
            "answer <think>b</think><",
        ),
    ] {
        let mut spec = streaming_spec(OPENED, stop, 0, 1);
        spec.logprobs = true;
        let mut frames = vec![chunk_of_ids(0, marked_ids("plan</think>"))];
        frames.extend(chunks.iter().map(|text| chunk_with_logprobs(0, text)));
        frames.push(complete(0, "length"));
        let events = marked_events(spec, frames, "0").await;
        let answer = if stop == "th" { "answer <" } else { "answer " };
        assert_eq!(chat_text(&events, 0, "content"), answer, "{chunks:?}");
        assert_eq!(streamed_call(&events).3, stop);
        assert_eq!(scored_tokens(&events, 0), expected, "{chunks:?}");
    }
}

fn tail_count(scrape: &str) -> Option<u64> {
    series_line(scrape, "smg_router_local_stop_tail_tokens_total", &[]).map(|line| {
        line.split_whitespace()
            .next_back()
            .expect("counter value")
            .parse()
            .expect("token count")
    })
}

fn continuous_spec(prompt: &str, stop: &str, min_tokens: u32, choices: u32) -> ChatResponseSpec {
    let mut spec = streaming_spec(prompt, stop, min_tokens, choices);
    let options = spec.stream_options.get_or_insert_default();
    options.include_usage = Some(true);
    options.continuous_usage_stats = Some(true);
    spec
}

#[tokio::test]
async fn usage_counts_through_the_chunk_that_completed_the_local_stop() {
    for (stop, chunks, counted, completes, tail) in [
        (
            STOP,
            &["answer ST", "OP extra", "more"][..],
            2,
            true,
            Some(0),
        ),
        ("<", &["answer <", "t", "x", "more"], 1, true, Some(2)),
        ("<", &["answer <", "", "t", "", "x"], 1, true, Some(2)),
        ("<", &["answer <", "xyz"], 1, true, Some(3)),
        ("th", &["answer <t", "h", "ix"], 2, true, Some(2)),
        ("<", &["answer <", "t"], 1, true, None),
        ("<", &["answer <", "t"], 1, false, None),
    ] {
        let head = marked_ids("plan</think>");
        let tokens = head.len()
            + chunks[..counted]
                .iter()
                .map(|text| text.len())
                .sum::<usize>();
        let mut frames = vec![chunk_of_ids(0, head)];
        frames.extend(chunks.iter().map(|text| chunk(0, text)));
        if completes {
            frames.push(complete(0, "length"));
        }

        let spec = continuous_spec(OPENED, stop, 0, 1);
        let (events, scrape) = scraped(marked_events(spec, frames.clone(), "0")).await;
        assert_eq!(tail_count(&scrape), tail, "chat {chunks:?}");
        let usage = &events.last().expect("usage chunk")["usage"];
        assert_eq!(
            usage["completion_tokens"], tokens,
            "chat {chunks:?} {completes}"
        );
        let finish = events
            .iter()
            .find(|event| event["choices"][0]["finish_reason"].is_string())
            .expect("finish chunk");
        let finish_usage = &finish["usage"]["completion_tokens"];
        assert_eq!(finish_usage, tokens, "{chunks:?} {completes}");

        let (events, scrape) = scraped(marked_message(stop, true, frames, "0")).await;
        assert_eq!(tail_count(&scrape), tail, "message {chunks:?}");
        let delta = events
            .iter()
            .find(|event| event["type"] == "message_delta")
            .expect("message_delta");
        assert_eq!(
            delta["usage"]["output_tokens"], tokens,
            "message {chunks:?} {completes}"
        );
    }
}

#[tokio::test]
async fn continuous_usage_never_bills_another_choices_lookahead() {
    for (next, floor, total) in [("x", 0, 2), ("hink>a", 0, 9), ("x", 1, 4), ("", 1, 3)] {
        let spec = continuous_spec("<|im_start|>assistant\n", "<", floor, 2);
        let mut frames = vec![chunk(0, "<"), chunk(0, "t"), chunk(1, "b")];
        if !next.is_empty() {
            frames.push(chunk(0, next));
        }
        frames.extend([complete(0, "stop"), complete(1, "stop")]);
        let events = marked_events(spec, frames, "0").await;
        let counts: Vec<_> = events
            .iter()
            .filter_map(|event| event["usage"]["completion_tokens"].as_u64())
            .collect();
        assert!(counts.is_sorted(), "{next:?} at {floor}: {counts:?}");
        assert_eq!(counts.last(), Some(&total), "{events:?}");
        let sibling = events
            .iter()
            .find(|event| event["choices"][0]["delta"]["content"] == "b")
            .expect("second choice");
        assert_eq!(sibling["usage"]["completion_tokens"], 2, "{events:?}");
    }
}

#[tokio::test]
async fn a_complete_after_a_delayed_stop_does_not_count_the_tail_twice() {
    for (later, expected) in [(None, 2), (Some("more"), 6)] {
        let spec = streaming_spec("<|im_start|>assistant\n", "<", 0, 2);
        let mut frames = vec![chunk(0, "<"), chunk(0, "t"), chunk(0, "x")];
        if let Some(text) = later {
            frames.push(chunk(0, text));
        }
        frames.extend([complete(0, "length"), chunk(1, "b<x")]);
        let (_, scrape) = scraped(marked_events(spec, frames, "0")).await;
        assert_eq!(tail_count(&scrape), Some(expected), "{scrape}");
    }
}

#[tokio::test]
async fn prediction_counts_must_cover_the_same_chunks_as_completion_usage() {
    use proto::generate_response::Response::Complete;

    let terminal = |index, completion_tokens, spec_accepted_tokens| proto::GenerateResponse {
        response: Some(Complete(proto::GenerateComplete {
            index,
            finish_reason: "length".into(),
            completion_tokens,
            spec_accepted_tokens,
            spec_draft_tokens: spec_accepted_tokens + 1,
            ..Default::default()
        })),
    };
    for (chunks, count, accepted, sibling, billed, predictions, rejected) in [
        (&["<", "thin"][..], 5, 3, false, 1, 0, Some(0)),
        (&["<", "thin"], 5, 1, true, 2, 1, None),
        (&["<", "x"], 2, 1, true, 2, 1, None),
        (&["<", "x", "more"], 6, 3, true, 2, 1, None),
        (&["<"], 1, 1, true, 2, 2, Some(2)),
        (&["<"], 1, 1, false, 1, 1, Some(1)),
        (&["a", "b<"], 2, 1, false, 3, 1, Some(1)),
        (&["<x"], 2, 1, true, 3, 2, Some(2)),
        (&["<", "think>"], 7, 3, false, 7, 3, Some(1)),
    ] {
        let spec = continuous_spec("<|im_start|>assistant\n", "<", 0, 1 + u32::from(sibling));
        let mut frames: Vec<_> = chunks.iter().map(|text| chunk(0, text)).collect();
        frames.push(terminal(0, count, accepted));
        if sibling {
            frames.extend([chunk(1, "b"), terminal(1, 1, 1)]);
        }
        let events = marked_events(spec, frames, "0").await;
        let finished: Vec<_> = events
            .iter()
            .filter(|event| {
                event["choices"][0]["finish_reason"].is_string() || event["choices"] == json!([])
            })
            .collect();
        assert_eq!(finished.len(), 2 + usize::from(sibling), "{events:?}");
        for event in finished {
            let usage = &event["usage"];
            assert_eq!(usage["completion_tokens"], billed, "{chunks:?} {event}");
            let details = &usage["completion_tokens_details"];
            assert_eq!(
                details["accepted_prediction_tokens"], predictions,
                "{chunks:?} {event}"
            );
            assert_eq!(
                details.get("rejected_prediction_tokens"),
                rejected.map(|n| json!(n)).as_ref(),
                "{chunks:?} {event}"
            );
        }
    }
}

async fn events_with_stop(
    (stream, server): (ProtoStream, JoinHandle<()>),
    tokenizer: Arc<dyn Tokenizer>,
    prompt: &str,
    stop: &str,
    chat_choices: Option<u32>,
    reservation: Option<Arc<SharedReservationHandle>>,
) -> Vec<Value> {
    let (tx, rx) = sse_channel();
    let stops = (
        Some(StringOrArray::String(stop.into())),
        None,
        false,
        false,
        false,
    );
    let result = if let Some(choices) = chat_choices {
        let spec = continuous_spec(prompt, stop, 0, choices);
        processor()
            .process_streaming_chunks(stream, dispatch(), tokenizer, stops, spec, &tx, reservation)
            .await
    } else {
        let mut spec = assigned_message(qwen3(CallSyntax::Json), prompt, true);
        spec.stop_rest = Some(span_for(&spec.symphony, stop));
        processor()
            .process_messages_streaming_chunks(
                stream,
                dispatch(),
                tokenizer,
                stops,
                spec,
                &tx,
                reservation,
            )
            .await
    };
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    result.expect("stream");
    assert!(!events.is_empty());
    events
}

#[tokio::test]
async fn a_local_stop_settles_completion_and_reasoning_from_the_same_chunk() {
    use crate::rate_limit::{test_support::RecordingBackend, UsageSettlement};

    // Rows with no second chunk count the prompt on the Complete alone. A Complete of 4 counts an
    // end token trimmed past the stop, one of 2 lags the IDs.
    let frame = |text, completion_tokens, reasoning_tokens, prompt| sglang::GenerateResponse {
        response: Some(SchedulerEvent::Chunk(sglang::GenerateStreamChunk {
            token_ids: marked_ids(text),
            prompt_tokens: 8 * prompt,
            completion_tokens,
            cached_tokens: 2 * prompt,
            reasoning_tokens,
            ..Default::default()
        })),
        ..Default::default()
    };
    for (reported, next, count, reasoning, complete) in [
        (3, Some("x<think>abcd</think>"), 10, 5, false),
        (3, Some("t"), 4, 2, true),
        (3, Some("t"), 4, 2, false),
        (3, None, 3, 1, true),
        (3, None, 4, 1, true),
        (1, None, 3, 1, true),
        (1, None, 4, 1, true),
        (1, None, 2, 1, true),
    ] {
        let prompt = u32::from(next.is_some());
        let mut frames = vec![frame("a</think><", reported, 1, prompt)];
        frames.extend(next.map(|text| frame(text, count, reasoning, prompt)));
        if complete {
            frames.push(sglang::GenerateResponse {
                response: Some(SchedulerEvent::Complete(sglang::GenerateComplete {
                    finish_reason: "length".into(),
                    prompt_tokens: 8,
                    completion_tokens: count,
                    cached_tokens: 2,
                    reasoning_tokens: reasoning,
                    spec_accepted_tokens: 2,
                    spec_draft_tokens: 3,
                    ..Default::default()
                })),
                ..Default::default()
            });
        }
        for chat in [true, false] {
            let (handle, backend) = RecordingBackend::reservation();
            let events = events_with_stop(
                scheduler_stream(frames.clone()).await,
                Arc::new(Marked::default()),
                OPENED,
                "<",
                chat.then_some(1),
                Some(handle),
            )
            .await;
            let expected = UsageSettlement {
                actual_input_tokens: 8,
                completion_tokens: 3,
                cached_input_tokens: 2,
                reasoning_tokens: 1,
            };
            assert_eq!(
                backend.settlements(),
                [expected],
                "chat={chat} {next:?} {complete}"
            );
            if chat {
                for event in &events[usize::from(reported != 3)..] {
                    let usage = &event["usage"];
                    assert_eq!(usage["completion_tokens"], 3, "{event}");
                    assert_eq!(
                        usage["completion_tokens_details"]["reasoning_tokens"], 1,
                        "{event}"
                    );
                }
                let [accepted, rejected] = if count <= 3 { [2, 1] } else { [0, 0] };
                let details = &events.last().expect("usage")["usage"]["completion_tokens_details"];
                assert_eq!(details["accepted_prediction_tokens"], accepted, "{next:?}");
                assert_eq!(details["rejected_prediction_tokens"], rejected, "{next:?}");
            } else {
                let delta = events
                    .iter()
                    .find(|event| event["type"] == "message_delta")
                    .expect("usage");
                assert_eq!(delta["usage"]["output_tokens"], 3, "{delta}");
                assert_eq!(
                    delta["usage"]["output_tokens_details"]["thinking_tokens"], 1,
                    "{delta}"
                );
            }
        }
    }
}

#[tokio::test]
async fn each_recovered_choice_warns_once_when_its_reader_ends() {
    use crate::observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove};

    let tokenizer = byte_fallback_reasoning_tokenizer();
    let prompt = "<|im_start|>assistant\n";
    let t = u32::from(b't') + 1;
    let stray = 0xA9 + 1;
    let de = tokenizer.token_to_id("de").expect("text token");
    for (ids, choices, terminal, expected) in [
        (vec![t, stray, de], 1, false, 1),
        (vec![t, stray, de], 2, true, 2),
        (vec![t, stray], 1, true, 1),
        (vec![t, stray], 1, false, 1),
        (vec![t, de], 1, false, 0),
    ] {
        let mut frames = Vec::new();
        for index in 0..choices {
            frames.push(chunk_of_ids(index, ids.clone()));
            if terminal {
                frames.push(complete(index, "length"));
            }
        }
        for chat in [true, false] {
            if !chat && choices > 1 {
                continue;
            }
            let logs = LinesAtWarnOrAbove::default();
            let _subscriber = test_subscriber(logs.clone());
            let events = events_with_stop(
                scripted_stream(frames.clone(), "0").await,
                tokenizer.clone(),
                prompt,
                "de",
                chat.then_some(choices),
                None,
            )
            .await;
            let matches = events
                .iter()
                .filter(|event| {
                    event["choices"][0]["matched_stop"] == "de"
                        || event["delta"]["stop_sequence"] == "de"
                })
                .count();
            let stops = if ids.contains(&de) { choices } else { 0 };
            assert_eq!(matches, stops as usize, "{events:?}");
            let recoveries = logs
                .lines()
                .iter()
                .filter(|(_, text)| text.contains("the decoder rewrote"))
                .count();
            assert_eq!(
                recoveries, expected,
                "chat={chat} {ids:?} terminal={terminal}"
            );
        }
    }
}

#[tokio::test]
async fn the_last_local_string_stop_finishes_chat_before_a_worker_error() {
    let spec = streaming_spec(OPENED, STOP, 0, 2);
    let frames = vec![
        chunk_of_ids(0, marked_ids("a</think>first STOP")),
        chunk_of_ids(1, marked_ids("b</think>second STOP")),
    ];
    let events = marked_events(spec, frames, "13").await;
    for (index, answer) in [(0, "first "), (1, "second ")] {
        assert_eq!(chat_text(&events, index, "content"), answer);
        assert!(events.iter().any(|event| {
            let choice = &event["choices"][0];
            choice["index"] == index && choice["matched_stop"] == STOP
        }));
    }
}

#[test]
fn a_local_stop_limits_the_logprob_rows_of_its_chunk() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let stop = StringOrArray::String("d".into());
    let stop_ids = marked_ids("g");
    let engine_stop_ids = marked_ids("h");
    let mut decoder = utils::create_stop_decoder(
        &tokenizer,
        Some(&stop),
        Some(&stop_ids),
        false,
        false,
        false,
    );
    decoder
        .process_tokens(&marked_ids("abcdef"))
        .expect("tokens");
    assert_eq!(decoder.matched_stop(), Some("d"));
    // Row `n` of a list scores -(n + 0.5), so a published row names its source.
    let check =
        |chunk: ProtoGenerateStreamChunk, prior: usize, scored: &str, published: &[usize]| {
            let counted = Arc::new(Marked::default());
            let tokenizer: Arc<dyn Tokenizer> = counted.clone();
            let Some(scores) = PendingLogprobs::default().read(
                &chunk,
                prior,
                &decoder,
                &engine_stop_ids,
                &tokenizer,
                Some(1),
            ) else {
                assert!(published.is_empty(), "{scored}: no rows");
                return;
            };
            let scores = scores.into_chat(&tokenizer, Some(1));
            assert_eq!(counted.decoded_ids.load(Ordering::Relaxed), published.len());
            let rows = serde_json::to_value(scores).expect("scores");
            let rows = rows["content"].as_array().expect("positions");
            assert_eq!(rows.len(), published.len(), "{scored}");
            for (row, &source) in rows.iter().zip(published) {
                let expected = &scored[source..=source];
                assert_eq!(row["token"], expected, "{scored}");
                assert_eq!(row["logprob"], json!(-(source as f32) - 0.5), "{scored}");
                assert_eq!(row["bytes"], json!(expected.as_bytes()));
                assert_eq!(row["top_logprobs"].as_array().expect("candidates").len(), 1);
                assert_eq!(row["top_logprobs"][0]["token"], expected);
            }
        };
    // TokenSpeed's gRPC list, cut from a running list, counts only as the chunk's own run after the
    // first chunk; every other wire scores its own chunk alone.
    for (chunk, scored, running, own) in [
        ("cdef", "cdef", &[0, 1][..], &[0, 1][..]),
        ("cdef", "cdefg", &[0, 1], &[0, 1]),
        ("cdef", "def", &[], &[0]),
        ("cdef", "cdefc", &[0, 1], &[0, 1]),
        ("cdef", "cf", &[], &[0]),
        ("cdef", "cbd", &[], &[2]),
        ("cdef", "cbe", &[], &[]),
        ("cd", "dg", &[], &[0]),
        ("cd", "bdg", &[], &[1]),
        ("cd", "dh", &[], &[0]),
        ("cd", "ch", &[], &[0]),
        ("adef", "ab", &[], &[]),
        ("abcd", "bcdg", &[0, 1, 2], &[0, 1, 2]),
        ("abcd", "bdh", &[0, 1], &[0, 1]),
    ] {
        let prior = if "abcdef".starts_with(chunk) { 0 } else { 2 };
        let ids = marked_ids(scored);
        let token_logprobs: Vec<f32> = (0..ids.len()).map(|row| -(row as f32) - 0.5).collect();
        let top = |id| (vec![-0.5, -1.5], vec![id, u32::from('z')]);
        let token_ids = marked_ids(chunk);
        let frame = ProtoGenerateStreamChunk::TokenSpeed(tokenspeed_proto::GenerateStreamChunk {
            token_ids: token_ids.clone(),
            output_logprobs: Some(tokenspeed_proto::OutputLogProbs {
                token_logprobs: token_logprobs.clone(),
                top_logprobs: ids
                    .iter()
                    .map(|&id| {
                        let (values, token_ids) = top(id);
                        tokenspeed_proto::TopLogProbs { values, token_ids }
                    })
                    .collect(),
                token_ids: ids.clone(),
            }),
            ..Default::default()
        });
        check(frame, prior, scored, running);
        let frame = ProtoGenerateStreamChunk::Vllm(proto::GenerateStreamChunk {
            token_ids: token_ids.clone(),
            output_logprobs: Some(proto::OutputLogProbs {
                token_logprobs: token_logprobs.clone(),
                top_logprobs: ids
                    .iter()
                    .map(|&id| {
                        let (values, token_ids) = top(id);
                        proto::TopLogProbs { values, token_ids }
                    })
                    .collect(),
                token_ids: ids.clone(),
            }),
            ..Default::default()
        });
        check(frame, prior, scored, own);
        let frame = ProtoGenerateStreamChunk::Sglang(sglang::GenerateStreamChunk {
            token_ids: token_ids.clone(),
            output_logprobs: Some(sglang::OutputLogProbs {
                token_logprobs: token_logprobs.clone(),
                top_logprobs: ids
                    .iter()
                    .map(|&id| {
                        let (values, token_ids) = top(id);
                        sglang::TopLogProbs { values, token_ids }
                    })
                    .collect(),
                token_ids: ids.clone(),
                ..Default::default()
            }),
            ..Default::default()
        });
        check(frame, prior, scored, own);
        let frame = ProtoGenerateStreamChunk::Mlx(mlx_proto::GenerateStreamChunk {
            token_ids: token_ids.clone(),
            output_logprobs: Some(mlx_proto::OutputLogProbs {
                token_logprobs: token_logprobs.clone(),
                top_logprobs: ids
                    .iter()
                    .map(|&id| {
                        let (values, token_ids) = top(id);
                        mlx_proto::TopLogProbs { values, token_ids }
                    })
                    .collect(),
                token_ids: ids.clone(),
            }),
            ..Default::default()
        });
        check(frame, prior, scored, own);
        let logprobs = ids
            .iter()
            .zip(&token_logprobs)
            .map(|(&token_id, &logprob)| trtllm_proto::TokenLogprob {
                token_id,
                logprob,
                top_logprobs: vec![trtllm_proto::TopLogprob {
                    token_id,
                    logprob: -0.5,
                }],
            })
            .collect();
        let frame = ProtoGenerateStreamChunk::Trtllm(trtllm_proto::GenerateStreamChunk {
            token_ids,
            logprobs,
            ..Default::default()
        });
        check(frame, prior, scored, own);
    }
}

#[tokio::test]
async fn a_streamed_chat_reads_a_stop_inside_the_thought_as_thought_where_its_span_is_set() {
    let one = thought_output();
    let two = marked_ids(&format!(
        "{THOUGHT}</think>\n\n<think>\nSTOP again\n</think>Hello {STOP} and more"
    ));
    let both = format!("{THOUGHT}\nSTOP again");
    for (span, output, thought, answer) in [
        (false, &one, "weigh the", ""),
        (false, &two, "weigh the", ""),
        (true, &one, THOUGHT, "Hello"),
        (true, &two, both.as_str(), "Hello"),
    ] {
        let mut spec = assigned(chat_spec(false), qwen3(CallSyntax::Json), OPENED);
        spec.stop = Some(StringOrArray::String(STOP.to_string()));
        spec.stop_rest = span.then(|| span_for(&spec.symphony, STOP));
        let events = marked_chat(spec, output, 4).await;
        assert_eq!(
            chat_text(&events, 0, "reasoning_content").trim(),
            thought,
            "{span:?} {thought:?}"
        );
        assert_eq!(
            chat_text(&events, 0, "content").trim(),
            answer,
            "{span:?} {thought:?}"
        );
        let finish = events
            .iter()
            .rev()
            .find_map(|event| event["choices"][0]["finish_reason"].as_str());
        assert_eq!(finish, Some("stop"), "{span:?}: {events:#?}");
    }
}

#[tokio::test]
async fn string_stops_leave_each_opener_whole_and_count_the_reasoning_tokens() {
    let qwen = assigned(chat_spec(false), qwen3(CallSyntax::Json), OPENED);
    let glm = assigned(chat_spec(false), glm4(), "<|assistant|>");
    for (spec, prefix, stop, thought, tokens) in [
        (&qwen, "a</think>", ">END", "ab", 2),
        (&qwen, "a</think>", "<", "ab", 2),
        (&qwen, "a</think>", "think", "ab", 2),
        (&glm, "\n", "<", "b", 1),
        (&glm, "\n", ">END", "b", 1),
    ] {
        let mut spec = spec.clone();
        spec.stop = Some(StringOrArray::String(stop.to_string()));
        spec.stop_rest = Some(span_for(&spec.symphony, stop));
        let text = format!("{prefix}<think>b</think>Hello {stop}end");
        let ids = marked_ids(&text);
        let open = ids.iter().position(|&id| id == OPEN).expect("opener");
        let spelled: Vec<u32> = text.chars().map(u32::from).collect();
        for (output, split) in [
            (&ids, open),
            (&ids, open + 1),
            (&ids, open + 2),
            (&spelled, prefix.len() + 3),
        ] {
            let events = marked_chat(spec.clone(), output, split).await;
            assert_eq!(
                chat_text(&events, 0, "reasoning_content"),
                thought,
                "{stop:?}"
            );
            assert_eq!(chat_text(&events, 0, "content"), "Hello ", "{stop:?}");
            assert_eq!(streamed_call(&events).3, stop);
            let usage = &events.last().expect("usage chunk")["usage"];
            assert_eq!(
                usage["completion_tokens_details"]["reasoning_tokens"], tokens,
                "{stop:?} split at {split}: {events:#?}"
            );
        }
    }
}

#[tokio::test]
async fn a_literal_prefix_of_the_close_belongs_to_its_own_reasoning_tokens() {
    for thought in ["<", "</", "</thi", "</think"] {
        let ids = marked_ids(&format!("{thought}</think>Hi STOP extra"));
        for split in 1..=thought.len() {
            let spec = streaming_spec(OPENED, STOP, 0, 1);
            let events = marked_chat(spec, &ids, split).await;
            assert_eq!(chat_text(&events, 0, "reasoning_content"), thought);
            assert_eq!(chat_text(&events, 0, "content"), "Hi ");
            let usage = &events.last().expect("usage chunk")["usage"];
            assert_eq!(
                usage["completion_tokens_details"]["reasoning_tokens"],
                thought.len(),
                "{thought:?} at {split}"
            );
        }
    }
}

#[tokio::test]
async fn showing_reasoning_as_content_keeps_the_same_stop_boundaries() {
    for (prompt, output, answer) in [
        (
            OPENED,
            "plan STOP</think>answer STOP more",
            "plan STOP</think>answer ",
        ),
        (
            "<|im_start|>assistant\n<tool_call>",
            "<think>STOP more",
            "<think>",
        ),
    ] {
        let mut spec = streaming_spec(prompt, STOP, 0, 1);
        spec.symphony.format =
            Arc::new(qwen3(CallSyntax::Json).without_calls().without_reasoning());
        let events = marked_chat(spec, &marked_ids(output), 1).await;
        assert_eq!(chat_text(&events, 0, "content"), answer, "{prompt}");
        assert_eq!(chat_text(&events, 0, "reasoning_content"), "");
        assert_eq!(streamed_call(&events).3, STOP);
    }
}

#[tokio::test]
async fn a_literal_opener_in_a_tool_argument_leaves_answer_stops_active() {
    let ids = marked_ids(concat!(
        r#"plan</think><tool_call>{"name":"lookup","arguments":{"city":"<think>"}}"#,
        "</tool_call>Hello STOP more"
    ));
    let mut spec = streaming_spec(OPENED, STOP, 0, 1);
    spec.tools = Some(declared_tools());
    let events = marked_chat(spec, &ids, 5).await;
    let (names, arguments, finish, matched) = streamed_call(&events);
    assert_eq!(names, ["lookup"]);
    let arguments: Value = serde_json::from_str(&arguments).expect("lookup arguments");
    assert_eq!(arguments, json!({"city": "<think>"}));
    assert_eq!(chat_text(&events, 0, "content"), "Hello ");
    assert_eq!(finish, "tool_calls");
    assert_eq!(matched, STOP);
}

#[test]
fn a_stop_can_cross_a_literal_marker_in_a_call_even_at_eof() {
    use llm_tokenizer::mock::MockTokenizer;

    let prefix = r#"plan</think><tool_call>{"name":"lookup","arguments":{"city":"<think"#;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new().with_tokens(&[
        ("<think>", OPEN),
        ("</think>", CLOSE),
        (&format!("{prefix}>x"), 5001),
        (&format!("{prefix}>x�"), 5002),
    ]));
    let stop = StringOrArray::String(">x".into());
    let spec = streaming_spec(OPENED, ">x", 0, 1);
    let rest = spec.stop_rest.as_ref().expect("local stops");
    for (id, held) in [(5001, false), (5002, true)] {
        let mut decoder =
            utils::create_stop_decoder(&tokenizer, Some(&stop), None, false, false, false);
        rest.apply(&mut decoder, Some(declared_tools()), 0);
        let mut text = String::new();
        decoder.process_token_into(id, &mut text).expect("token");
        assert_eq!(text.is_empty(), held);
        decoder.finish_into(&mut text).expect("end");
        assert_eq!(decoder.matched_stop(), Some(">x"), "held={held}");
        assert_eq!(text, prefix, "held={held}");
    }
}

#[test]
fn a_token_held_until_after_the_close_counts_at_the_token_that_releases_it() {
    use llm_tokenizer::mock::MockTokenizer;

    let prefix = r#"plan</think><tool_call>{"name":"lookup","arguments":{"city":"<think"#;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new().with_tokens(&[
        ("<think>", OPEN),
        ("</think>", CLOSE),
        (&format!("{prefix}>x�"), 5002),
    ]));
    let stop = StringOrArray::String(">x".into());
    let spec = streaming_spec(OPENED, ">x", 0, 1);
    let rest = spec.stop_rest.as_ref().expect("local stops");
    for (min_tokens, matched) in [(0, Some(">x")), (1, Some(">x")), (2, None)] {
        let mut decoder =
            utils::create_stop_decoder(&tokenizer, Some(&stop), None, false, false, false);
        rest.apply(&mut decoder, Some(declared_tools()), min_tokens);
        let mut text = String::new();
        for id in [5002, 1] {
            decoder.process_token_into(id, &mut text).expect("token");
        }
        decoder.finish_into(&mut text).expect("end");
        assert_eq!(decoder.matched_stop(), matched, "min_tokens {min_tokens}");
        assert_eq!(decoder.tokens_resolved(), 2);
    }
}

async fn marked_message(
    stop: &str,
    span: bool,
    frames: Vec<proto::GenerateResponse>,
    status: &'static str,
) -> Vec<Value> {
    let (stream, server) = scripted_stream(frames, status).await;
    let (tx, rx) = sse_channel();
    let mut spec = assigned_message(qwen3(CallSyntax::Json), OPENED, true);
    spec.stop_rest = span.then(|| span_for(&spec.symphony, stop));
    let sequences = Some(StringOrArray::String(stop.to_string()));
    let result = processor()
        .process_messages_streaming_chunks(
            stream,
            dispatch(),
            Arc::new(Marked::default()),
            (sequences, None, false, false, false),
            spec,
            &tx,
            None,
        )
        .await;
    drop(tx);
    let events = collect_events(rx).await;
    server.abort();
    assert!(
        result.is_ok(),
        "{stop:?}: the stream ends whole: {result:?}"
    );
    events
}

#[tokio::test]
async fn a_streamed_message_reads_a_stop_inside_the_thought_as_thought_where_its_span_is_set() {
    for (span, stop, output, thought, answer) in [
        (false, STOP, thought_output(), "weigh the", ""),
        (true, STOP, thought_output(), THOUGHT, "Hello"),
        (
            true,
            "<",
            marked_ids("a</think><think>b</think>Hello <end"),
            "ab",
            "Hello",
        ),
    ] {
        let (head, tail) = output.split_at(3);
        let mut frames = vec![
            chunk_of_ids(0, head.to_vec()),
            chunk_of_ids(0, tail.to_vec()),
        ];
        let status = if span {
            "13"
        } else {
            frames.push(complete(0, "stop"));
            "0"
        };
        let events = marked_message(stop, span, frames, status).await;
        let blocks = message_blocks(&events);
        let text_of = |kind: &str| -> String {
            blocks
                .iter()
                .filter(|(block, _, _)| block == kind)
                .filter_map(|(_, _, body)| body.as_str())
                .collect()
        };
        assert_eq!(text_of("thinking").trim(), thought, "{span:?}: the thought");
        assert_eq!(text_of("text").trim(), answer, "{span:?}: the answer");
        let (_, stop_reason, stop_sequence) = streamed_input(&events);
        assert_eq!(stop_reason, "stop_sequence", "{span:?}: {events:#?}");
        assert_eq!(stop_sequence, stop, "{span:?}: the stop the message names");
    }
}

/// A stop token arrives while the beginning of a resting stop string is held: what was held is
/// the reply's, and under `no_stop_trim` the token's own text follows it.
#[tokio::test]
async fn a_stop_token_ends_a_rested_stream_with_what_its_stop_string_held() {
    let token = u32::from('|');
    let output = marked_ids("plan STOP</think>Hello ST|more");
    let at = output
        .iter()
        .position(|&id| id == token)
        .expect("the stop token");
    for (visible, answer) in [(false, "Hello ST"), (true, "Hello ST|")] {
        let mut spec = streaming_spec(OPENED, STOP, 0, 1);
        spec.stop_token_ids = Some(vec![token]);
        spec.no_stop_trim = visible;
        for split in [3, at - 1, at, at + 1] {
            let events = marked_chat(spec.clone(), &output, split).await;
            let said = format!("no_stop_trim {visible}, split at {split}: {events:#?}");
            assert_eq!(
                chat_text(&events, 0, "reasoning_content"),
                "plan STOP",
                "{said}"
            );
            assert_eq!(chat_text(&events, 0, "content"), answer, "{said}");
            let (_, _, finish, matched) = streamed_call(&events);
            assert_eq!((finish.as_str(), matched), ("stop", Value::Null), "{said}");
            let usage = &events.last().expect("usage chunk")["usage"];
            assert_eq!(
                usage["completion_tokens_details"]["reasoning_tokens"], 9,
                "{said}"
            );
        }

        let (head, tail) = output.split_at(at);
        let frames = vec![
            chunk_of_ids(0, head.to_vec()),
            chunk_of_ids(0, tail.to_vec()),
            complete(0, "stop"),
        ];
        let (stream, server) = scripted_stream(frames, "0").await;
        let (tx, rx) = sse_channel();
        let mut message = assigned_message(qwen3(CallSyntax::Json), OPENED, true);
        message.stop_rest = Some(span_for(&message.symphony, STOP));
        let stops = (
            Some(StringOrArray::String(STOP.to_string())),
            Some(vec![token]),
            false,
            visible,
            false,
        );
        let result = processor()
            .process_messages_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(Marked::default()),
                stops,
                message,
                &tx,
                None,
            )
            .await;
        drop(tx);
        let events = collect_events(rx).await;
        server.abort();
        assert!(result.is_ok(), "no_stop_trim {visible}: {result:?}");
        let blocks = message_blocks(&events);
        let text_of = |kind: &str| -> String {
            blocks
                .iter()
                .filter(|(block, _, _)| block == kind)
                .filter_map(|(_, _, body)| body.as_str())
                .collect()
        };
        assert_eq!(text_of("thinking"), "plan STOP", "no_stop_trim {visible}");
        assert_eq!(text_of("text"), answer, "no_stop_trim {visible}");
        let (_, stop_reason, stop_sequence) = streamed_input(&events);
        assert_eq!(
            (stop_reason, stop_sequence),
            (json!("end_turn"), Value::Null),
            "no_stop_trim {visible}: {events:#?}"
        );
    }
}

/// What a run of events says, however the engine cut its text into events.
#[derive(Debug, Default, PartialEq)]
struct Heard {
    content: String,
    reasoning: String,
    /// Each call's index, name, arguments, source bytes and end.
    calls: Vec<(u32, String, String, String, String)>,
    marks: Vec<(String, String)>,
    order: Vec<String>,
    tokens: [u32; 4],
    finish: String,
}

impl Heard {
    /// What the output says whatever deltas brought it: an engine says some things once a read.
    fn of_any_deltas(self) -> impl PartialEq + std::fmt::Debug {
        let mut marks = std::collections::BTreeMap::<String, String>::new();
        for (kind, text) in self.marks {
            marks.entry(kind).or_default().push_str(&text);
        }
        (
            self.content,
            self.reasoning,
            self.calls,
            marks,
            self.tokens,
            self.finish,
        )
    }
}

fn heard(events: &[Event<'_>]) -> Heard {
    let mut heard = Heard::default();
    let count = |tokens: Option<u32>| tokens.expect("a counted text");
    for event in events {
        let kind = match event {
            Event::Content(text) => {
                heard.content.push_str(&text.text);
                heard.tokens[0] += count(text.tokens);
                "content".to_string()
            }
            Event::Reasoning(text) => {
                heard.reasoning.push_str(&text.text);
                heard.tokens[1] += count(text.tokens);
                "reasoning".to_string()
            }
            Event::ReasoningStart => "thought opens".to_string(),
            Event::ReasoningEnd => "thought closes".to_string(),
            Event::ToolCallStart {
                index,
                name,
                source,
                ..
            } => {
                heard.calls.push((
                    *index,
                    name.clone(),
                    String::new(),
                    source.text.to_string(),
                    String::new(),
                ));
                heard.tokens[2] += count(source.tokens);
                "call".to_string()
            }
            Event::ToolCallArguments {
                index,
                json,
                source,
            } => {
                let at = heard.calls.iter().rposition(|call| call.0 == *index);
                let at = at.unwrap_or_else(|| {
                    heard.calls.push((
                        *index,
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                    ));
                    heard.calls.len() - 1
                });
                heard.calls[at].2.push_str(json);
                heard.calls[at].3.push_str(&source.text);
                heard.tokens[2] += count(source.tokens);
                "call".to_string()
            }
            Event::ToolCallEnd {
                index,
                source,
                ended,
            } => {
                let at = heard.calls.iter().rposition(|call| call.0 == *index);
                let at = at.unwrap_or_else(|| {
                    heard.calls.push((
                        *index,
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                    ));
                    heard.calls.len() - 1
                });
                heard.calls[at].3.push_str(&source.text);
                heard.calls[at].4 = format!("{ended:?}");
                heard.tokens[2] += count(source.tokens);
                "call".to_string()
            }
            Event::Dropped { text, why } => {
                heard.tokens[3] += count(text.tokens);
                let kind = format!("dropped {why:?}");
                match heard.marks.last_mut() {
                    Some((last, held)) if *last == kind => held.push_str(&text.text),
                    _ => heard.marks.push((kind.clone(), text.text.to_string())),
                }
                kind
            }
            Event::Malformed { text, why } => {
                heard.tokens[3] += count(text.tokens);
                let kind = format!("malformed {why:?}");
                match heard.marks.last_mut() {
                    Some((last, held)) if *last == kind => held.push_str(&text.text),
                    _ => heard.marks.push((kind.clone(), text.text.to_string())),
                }
                kind
            }
            Event::Finish {
                reason,
                tool_calls,
                reasoning_tokens,
            } => {
                heard.finish = format!("{reason:?} {tool_calls} {reasoning_tokens}");
                "finish".to_string()
            }
        };
        if heard.order.last() != Some(&kind) {
            heard.order.push(kind);
        }
    }
    heard
}

fn span_of(id: u32, text: &str, continued: bool) -> [symphony::TokenSpan; 1] {
    [symphony::TokenSpan {
        token_id: id,
        start: 0,
        end: text.len(),
        continued,
    }]
}

/// Over generated replies on every table that bounds its thoughts, an engine given the stop
/// strings reads each token as the stop decoder with its own parser and an engine behind it do,
/// and reads the same from deltas of several tokens.
#[test]
fn an_engine_given_the_stops_reads_as_the_decoder_and_its_own_parser_did() {
    use symphony::{
        formats::Table, Declared, Engine, EngineFinish, Event, Events, Input, Parser, StopStrings,
    };

    const CASES: usize = 3_000;

    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = |bound: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % bound as u64) as usize
    };
    let (mut tables, mut rested, mut stopped, mut late, mut shown) = (0, 0, 0, 0, 0);
    let mut read_ahead = 0;
    for (table, odd) in Table::ALL
        .into_iter()
        .flat_map(|table| [(table, false), (table, true)])
    {
        let shared = table.shared();
        let Some((open, _)) = shared.thought_opener_and_close() else {
            continue;
        };
        // With a marker that ends as the opener begins, where the engine stands cannot say what
        // an opener is, and a copy of it reads ahead.
        let base = if odd {
            Arc::new(
                (*shared)
                    .clone()
                    .ignores("odd", &format!("!{}", &open[..1])),
            )
        } else {
            Arc::clone(&shared)
        };
        let (open, close) = base.thought_opener_and_close().expect("the pair");
        tables += usize::from(!odd);
        let markers: Vec<String> = base.terminal_texts().map(str::to_owned).collect();
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(character_tokenizer::MarkerTokens::new(markers.clone()));
        let read = Reading(Arc::clone(&base), false);
        let last = |text: &str| text[text.len() - 1..].to_string();
        let mut pieces: Vec<String> = markers.clone();
        for _ in 0..2 {
            pieces.extend([open.to_string(), close.to_string()]);
        }
        pieces.extend([
            open[..1].to_string(),
            open[..2].to_string(),
            open[1..].to_string(),
            open[..open.len() - 1].to_string(),
            last(open),
            close[..2].to_string(),
            close[..close.len() - 1].to_string(),
            last(close),
        ]);
        pieces.extend(
            [
                "plan ",
                "answer ",
                "STOP",
                "ST",
                "OP",
                "END",
                "\n",
                " ",
                "x",
                "y",
                "é",
                r#"{"name":"lookup","arguments":{"city":""#,
                r#""}}"#,
                r#"{"name": "lookup", "arguments": {"days": 3}}"#,
            ]
            .map(str::to_string),
        );
        let stops: Vec<String> = [
            "STOP".to_string(),
            "END".to_string(),
            "x".to_string(),
            "an".to_string(),
            "é".to_string(),
            "OP\n".to_string(),
            "\n\n".to_string(),
            "xx".to_string(),
            // Stops that share bytes with the opener or the close.
            open[..1].to_string(),
            open[..2].to_string(),
            open[1..open.len() - 1].to_string(),
            format!("{}x", last(open)),
            format!("x{}", &open[..1]),
            format!("y{}", &open[..2]),
            format!(" {}", &open[..open.len() - 1]),
            format!("{}END", last(open)),
            close[..2].to_string(),
            format!("{}x", last(close)),
            // Stops that run from a marker's end, or over a whole marker, into the opener.
            format!("{}{}", last(&markers[2]), &open[..1]),
            format!("{}\n{}", last(open), &open[..2]),
            format!("{}{}", markers[2], &open[..1]),
            format!("l{}", &open[..1]),
        ]
        .to_vec();
        let prompts = [
            String::new(),
            format!("{open}\n"),
            "<|im_start|>assistant\n".to_string(),
        ];
        for case in 0..CASES {
            let mut chosen = vec![stops[below(stops.len())].clone()];
            if below(4) == 0 {
                chosen.push(stops[below(stops.len())].clone());
            }
            let visible = below(5) == 0;
            let prompt = &prompts[below(prompts.len())];
            let tools = (below(2) == 0).then(declared_tools);
            let no_reasoning = below(4) == 0;
            let min_tokens = below(5) as u32;
            let finish = if below(2) == 0 {
                EngineFinish::Length
            } else {
                EngineFinish::Stop
            };
            let mut text = String::new();
            let mut ids = Vec::new();
            for _ in 0..=below(28) {
                let piece = &pieces[below(pieces.len())];
                text.push_str(piece);
                if below(3) == 0 {
                    ids.extend(piece.chars().map(u32::from));
                } else {
                    ids.extend(tokenizer.encode(piece, false).expect("ids").token_ids());
                }
            }
            let request = StringOrArray::Array(chosen.clone());
            let decoder = |stops: Option<&StringOrArray>| {
                utils::create_stop_decoder(&tokenizer, stops, None, false, visible, false)
            };
            let Some(rest) = StopRest::prepare(
                Some(&read),
                Some(reasoning_open_for(&read, prompt, false)),
                || false,
                true,
                prompt,
                false,
                &decoder(Some(&request)),
            ) else {
                continue;
            };
            rested += 1;
            read_ahead += usize::from(odd);
            shown += usize::from(no_reasoning);
            let said = |step: &dyn std::fmt::Debug| {
                format!(
                    "{} case {case}, {step:?}: {text:?} as {ids:?}, stops {chosen:?} visible {visible}, prompt {prompt:?}, min_tokens {min_tokens}, tools {}, no_reasoning {no_reasoning}, {finish:?}",
                    table.name(),
                    tools.is_some(),
                )
            };
            let variant = asked(Arc::clone(&base), tools.is_none(), no_reasoning);
            let declared = Declared::shared(tools.clone().unwrap_or_default());
            let replayed = base.replay(prompt);
            let engine = || {
                let mut engine = Engine::shared(Arc::clone(&variant), declared.clone());
                let mut out = Events::new();
                let prompt = Input::Prompt {
                    token_ids: &[],
                    text: replayed,
                };
                (
                    engine.feed(prompt, &mut out).map(|()| engine),
                    out.into_owned().drain(),
                )
            };
            let strings = if visible {
                StopStrings::new(&base, &[], &chosen)
            } else {
                StopStrings::new(&base, &chosen, &[])
            }
            .after(min_tokens);
            assert!(strings.rest_in_thoughts());

            let mut waiting = decoder(Some(&request));
            rest.apply(&mut waiting, tools.clone(), min_tokens);
            let (behind, _) = engine();
            let mut behind = behind.expect("the prompt");
            let mut plain = decoder(None);
            let mut given = {
                let mut engine =
                    Engine::shared(Arc::clone(&variant), declared.clone()).stopping_at(&strings);
                let mut out = Events::new();
                let prompt = Input::Prompt {
                    token_ids: &[],
                    text: replayed,
                };
                engine.feed(prompt, &mut out).expect("the prompt");
                engine
            };
            let (mut was, mut is): (Vec<Event<'static>>, Vec<Event<'static>>) =
                (Vec::new(), Vec::new());
            let mut ended = false;
            for (at, &id) in ids.iter().enumerate() {
                let mut released = String::new();
                let a = waiting
                    .process_token_into(id, &mut released)
                    .expect("the decoder's step")
                    .stopped();
                let mut out = Events::new();
                let delta = Input::Delta {
                    token_ids: &[id],
                    text: &released,
                    spans: &span_of(id, &released, false),
                };
                behind.feed(delta, &mut out).expect("a delta");
                let stepped_was = out.into_owned().drain();

                let mut decoded = String::new();
                let b = plain
                    .process_token_into(id, &mut decoded)
                    .expect("the plain decoder's step")
                    .stopped();
                assert!(!b, "{}", said(&at));
                let mut out = Events::new();
                let delta = Input::Delta {
                    token_ids: &[id],
                    text: &decoded,
                    spans: &span_of(id, &decoded, false),
                };
                given.feed(delta, &mut out).expect("a delta");
                let stepped_is = out.into_owned().drain();

                assert_eq!(
                    (
                        heard(&stepped_was),
                        a,
                        waiting.matched_stop(),
                        waiting.tokens_resolved()
                    ),
                    (
                        heard(&stepped_is),
                        given.stopped_at().is_some(),
                        given.stopped_at(),
                        given.tokens_resolved().expect("an engine with stops")
                    ),
                    "{}",
                    said(&at)
                );
                late += usize::from(waiting.tokens_resolved() < at + 1);
                was.extend(stepped_was);
                is.extend(stepped_is);
                if a {
                    ended = true;
                    break;
                }
            }
            let last_id = ids.last().copied().unwrap_or(0);
            let (mut tail_was, mut tail_is) = (String::new(), String::new());
            if !ended {
                waiting
                    .finish_into(&mut tail_was)
                    .expect("the decoder's end");
                plain
                    .finish_into(&mut tail_is)
                    .expect("the plain decoder's end");
            }
            let (span_was, span_is) = (
                span_of(last_id, &tail_was, true),
                span_of(last_id, &tail_is, true),
            );
            let (mut end_was, mut end_is) = (Events::new(), Events::new());
            if !ended {
                if !tail_was.is_empty() {
                    let delta = Input::Delta {
                        token_ids: &[],
                        text: &tail_was,
                        spans: &span_was,
                    };
                    behind.feed(delta, &mut end_was).expect("the tail");
                }
                if !tail_is.is_empty() {
                    let delta = Input::Delta {
                        token_ids: &[],
                        text: &tail_is,
                        spans: &span_is,
                    };
                    given.feed(delta, &mut end_is).expect("the tail");
                }
                given.settle_stops(&mut end_is);
            }
            assert_eq!(
                (waiting.matched_stop(), waiting.tokens_resolved()),
                (
                    given.stopped_at(),
                    given.tokens_resolved().expect("an engine with stops")
                ),
                "{}",
                said(&"the end")
            );
            let driver_finish = if waiting.matched_stop().is_some() {
                EngineFinish::Other("stop".to_string())
            } else {
                finish.clone()
            };
            behind
                .feed(
                    Input::End {
                        finish: driver_finish,
                    },
                    &mut end_was,
                )
                .expect("the end");
            given
                .feed(
                    Input::End {
                        finish: finish.clone(),
                    },
                    &mut end_is,
                )
                .expect("the end");
            let (end_was, end_is) = (end_was.into_owned().drain(), end_is.into_owned().drain());
            assert_eq!(
                heard(&end_was),
                heard(&end_is),
                "{}",
                said(&"the end's events")
            );
            was.extend(end_was);
            is.extend(end_is);
            assert_eq!(heard(&was), heard(&is), "{}", said(&"the whole output"));
            stopped += usize::from(waiting.matched_stop().is_some());

            // The same tokens in deltas of several: the same output, stop and settled tokens.
            let mut plain = decoder(None);
            let mut several =
                Engine::shared(Arc::clone(&variant), declared.clone()).stopping_at(&strings);
            let mut whole: Vec<Event<'static>> = Vec::new();
            let mut out = Events::new();
            let prompt = Input::Prompt {
                token_ids: &[],
                text: replayed,
            };
            several.feed(prompt, &mut out).expect("the prompt");
            drop(out);
            let mut rest_ids = ids.as_slice();
            while !rest_ids.is_empty() && several.stopped_at().is_none() {
                let (delta_ids, after) = rest_ids.split_at((1 + below(6)).min(rest_ids.len()));
                rest_ids = after;
                let mut delta = String::new();
                let mut spans = Vec::new();
                for &id in delta_ids {
                    let start = delta.len();
                    plain.process_token_into(id, &mut delta).expect("a token");
                    spans.push(symphony::TokenSpan {
                        token_id: id,
                        start,
                        end: delta.len(),
                        continued: false,
                    });
                }
                let mut out = Events::new();
                let input = Input::Delta {
                    token_ids: delta_ids,
                    text: &delta,
                    spans: &spans,
                };
                several.feed(input, &mut out).expect("a delta");
                whole.extend(out.into_owned().drain());
            }
            let mut tail = String::new();
            if several.stopped_at().is_none() {
                plain.finish_into(&mut tail).expect("the end");
            }
            let span = span_of(last_id, &tail, true);
            let mut out = Events::new();
            if !tail.is_empty() {
                let input = Input::Delta {
                    token_ids: &[],
                    text: &tail,
                    spans: &span,
                };
                several.feed(input, &mut out).expect("the tail");
            }
            let end = Input::End {
                finish: finish.clone(),
            };
            several.feed(end, &mut out).expect("the end");
            whole.extend(out.into_owned().drain());
            assert_eq!(
                heard(&whole).of_any_deltas(),
                heard(&is).of_any_deltas(),
                "{}",
                said(&"in deltas of several tokens")
            );
            assert_eq!(
                (several.stopped_at(), several.tokens_resolved()),
                (given.stopped_at(), given.tokens_resolved()),
                "{}",
                said(&"in deltas of several tokens")
            );
        }
    }
    assert_eq!(
        tables, 20,
        "the tables whose thoughts one opener and one close bound"
    );
    assert!(rested > 30_000, "{rested} cases rested their stops");
    assert!(read_ahead > 30_000, "{read_ahead} of them by reading ahead");
    assert!(stopped > 5_000, "{stopped} cases stopped");
    assert!(late > 5_000, "{late} steps left a token unsettled");
    assert!(shown > 5_000, "{shown} cases showed the thought as content");
}

use openai_protocol::chat::ChatCompletionRequest;
use smg_grpc_client::tokenspeed_proto::GenerateComplete;

use super::*;

#[expect(
    dead_code,
    reason = "this shared fixture also supports multi-turn MCP tests"
)]
mod scripted_tokenizer {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_harness/src/scripted_tokenizer.rs"
    ));
}

/// The Messages tool choice read as its chat form decides the JSON-schema
/// path exactly as the chat choice does: a named tool and `any` force a
/// call, `auto` and `none` do not, and a native format never takes it.
#[test]
fn a_messages_choice_forces_a_call_as_its_chat_form_does() {
    let named = messages::ToolChoice::Tool {
        name: "lookup".to_string(),
        disable_parallel_tool_use: None,
    };
    let any = messages::ToolChoice::Any {
        disable_parallel_tool_use: None,
    };
    let auto = messages::ToolChoice::Auto {
        disable_parallel_tool_use: None,
    };
    for (choice, forces) in [
        (named, true),
        (any, true),
        (auto, false),
        (messages::ToolChoice::None, false),
    ] {
        let chat = ToolChoice::from(&choice);
        assert_eq!(
            forced_call_shapes_output(false, Some(&chat)),
            forces,
            "{choice:?}"
        );
        assert!(
            !forced_call_shapes_output(true, Some(&chat)),
            "{choice:?} native"
        );
    }
    assert!(!forced_call_shapes_output(false, None));
}

/// Without a parser the split leaves the text whole.
#[test]
fn splitting_without_a_reasoning_parser_leaves_the_text_whole() {
    let processor = ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::disabled(),
    );
    let split = processor.split_reasoning(
        "<think>a</think>b".to_string(),
        &[8, 9, 17],
        ReasoningSource {
            wanted: true,
            in_prefill: false,
            json_mode: false,
            parser_name: None,
            model: "no-such-model",
        },
    );
    assert_eq!(split.content, "<think>a</think>b");
    assert_eq!((split.reasoning, split.reasoning_tokens), (None, 0));
}

/// One decode for every reader: the text, where each token's text ends,
/// whether a stop fired; the finish and the matched stop read from it.
#[tokio::test]
async fn decoding_a_choice_reports_its_text_token_ends_and_stop() {
    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(scripted_tokenizer::ScriptedTokenizer::from_chunks(vec![
            "Hel".into(),
            "lo ".into(),
            "world".into(),
            "!".into(),
        ]));
    let complete = ProtoGenerateComplete::TokenSpeed(GenerateComplete {
        finish_reason: "length".into(),
        ..Default::default()
    });

    // Without a stop: every token's text end, the last at the text's end.
    let mut decoder = StopSequenceDecoder::new(
        tokenizer.clone(),
        llm_tokenizer::StopSequenceConfig::default(),
        false,
    );
    let decoded = decode_complete(&mut decoder, &[100, 101, 102, 103], "req", 0)
        .await
        .unwrap();
    assert_eq!(decoded.text, "Hello world!");
    assert_eq!(decoded.token_ends, vec![3, 6, 11, 12]);
    assert!(!decoded.stopped);
    assert_eq!(
        finish_after_local_stop(decoded.stopped, &complete),
        "length"
    );
    assert_eq!(matched_stop_value(&decoder, &complete), None);

    // A string stop: the text ends before it, the stop fired and is the
    // finish and the matched stop, whatever the engine said.
    let mut decoder = StopSequenceDecoder::new(
        tokenizer.clone(),
        llm_tokenizer::StopSequenceConfig {
            stop_sequences: vec!["world".to_string()],
            ..Default::default()
        },
        false,
    );
    let decoded = decode_complete(&mut decoder, &[100, 101, 102, 103], "req", 0)
        .await
        .unwrap();
    assert_eq!(decoded.text, "Hello ");
    assert!(decoded.stopped);
    assert_eq!(decoded.token_ends.last(), Some(&decoded.text.len()));
    assert_eq!(finish_after_local_stop(decoded.stopped, &complete), "stop");
    assert_eq!(
        matched_stop_value(&decoder, &complete),
        Some(serde_json::Value::String("world".into()))
    );
    assert_eq!(
        matched_stop_string(&decoder, &complete).as_deref(),
        Some("world")
    );
}

#[tokio::test]
async fn parsed_tool_call_preserves_engine_length_finish() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(scripted_tokenizer::ScriptedTokenizer::new(
        "<tool_call>\n{\"name\":\"user_tool\",\"arguments\":{}}\n</tool_call>",
    ));
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model":"test-model","messages":[{"role":"user","content":"call the tool"}],
        "tools":[{"type":"function","function":{"name":"user_tool","parameters":{"type":"object","properties":{}}}}]
    })).unwrap();
    let processor = ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::disabled(),
    );
    for (finish, expected) in [("stop", "tool_calls"), ("length", "length")] {
        let complete = ProtoGenerateComplete::TokenSpeed(GenerateComplete {
            output_ids: vec![100],
            finish_reason: finish.into(),
            ..Default::default()
        });
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let (choice, _) = processor
            .process_single_choice(
                "test-request",
                &complete,
                0,
                &ChatResponseSpec::from(&request),
                "test-model",
                &tokenizer,
                &mut decoder,
                0,
                false,
                true,
                None,
                Some("qwen"),
            )
            .await
            .unwrap();
        assert_eq!(choice.finish_reason.as_deref(), Some(expected));
        assert_eq!(choice.message.tool_calls.as_ref().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn vllm_json_tool_nonstream_keeps_prefilled_reasoning() {
    let processor = ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::disabled(),
    );
    for (tool_choice, output) in [
        (
            serde_json::json!("required"),
            r#"plan</think>[{"name":"lookup","parameters":{"q":"Paris"}}]"#,
        ),
        (
            serde_json::json!({"type":"function", "function":{"name":"lookup"}}),
            r#"plan</think>{"q":"Paris"}"#,
        ),
    ] {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"test-model", "messages":[], "separate_reasoning":true,
            "tool_choice":tool_choice,
            "tools":[{"type":"function","function":{"name":"lookup",
                "parameters":{"type":"object","properties":{"q":{"type":"string"}}}}}]
        }))
        .unwrap();
        let mut spec = ChatResponseSpec::from(&request);
        spec.reasoning_in_prefill = true;
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(scripted_tokenizer::ScriptedTokenizer::new(output));
        let complete = ProtoGenerateComplete::TokenSpeed(GenerateComplete {
            output_ids: vec![100],
            finish_reason: "stop".into(),
            ..Default::default()
        });
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let (choice, _) = processor
            .process_single_choice(
                "test-request",
                &complete,
                0,
                &spec,
                "test-model",
                &tokenizer,
                &mut decoder,
                0,
                true,
                true,
                Some("qwen3"),
                Some("qwen_coder"),
            )
            .await
            .unwrap();
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
        assert!(choice.message.content.is_none());
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("plan"));
        let calls = choice.message.tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "lookup");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                calls[0].function.arguments.as_deref().unwrap()
            )
            .unwrap(),
            serde_json::json!({"q":"Paris"})
        );
    }
}

#[tokio::test]
async fn gemma4_nonstream_native_tool_choices_preserve_reasoning_and_arguments() {
    let output = r#"<|channel>thought
plan<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#;
    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(scripted_tokenizer::ScriptedTokenizer::new(output));
    let processor = ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::disabled(),
    );
    for tool_choice in [
        serde_json::json!("auto"),
        serde_json::json!("required"),
        serde_json::json!({"type":"function", "function":{"name":"get_weather"}}),
    ] {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"test-model", "messages":[], "separate_reasoning":true,
            "tool_choice":tool_choice,
            "tools":[{"type":"function","function":{"name":"get_weather",
                "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]
        }))
        .unwrap();
        let complete = ProtoGenerateComplete::TokenSpeed(GenerateComplete {
            output_ids: vec![100],
            finish_reason: "stop".into(),
            ..Default::default()
        });
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let (choice, _) = processor
            .process_single_choice(
                "test-request",
                &complete,
                0,
                &ChatResponseSpec::from(&request),
                "test-model",
                &tokenizer,
                &mut decoder,
                0,
                true,
                true,
                Some("gemma4"),
                Some("gemma4"),
            )
            .await
            .unwrap();
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
        assert!(choice.message.content.is_none());
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("plan"));
        let calls = choice.message.tool_calls.unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(
                calls[0].function.arguments.as_deref().unwrap()
            )
            .unwrap(),
            serde_json::json!({"city":"Paris"})
        );
    }
}

/// `parallel_tool_calls: false` returns the first of the calls a model
/// writes; unset or true, all of them.
#[tokio::test]
async fn parallel_tool_calls_false_returns_the_first_call() {
    let call = |q: u32| {
        format!("<tool_call>\n{{\"name\":\"user_tool\",\"arguments\":{{\"q\":{q}}}}}\n</tool_call>")
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(scripted_tokenizer::ScriptedTokenizer::new(
        &format!("{}\n{}", call(1), call(2)),
    ));
    let processor = ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::disabled(),
    );
    for (parallel, calls) in [(None, 2), (Some(true), 2), (Some(false), 1)] {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"test-model","messages":[{"role":"user","content":"call the tool"}],
            "tools":[{"type":"function","function":{"name":"user_tool","parameters":{"type":"object","properties":{"q":{"type":"integer"}}}}}],
            "parallel_tool_calls": parallel
        })).unwrap();
        let complete = ProtoGenerateComplete::TokenSpeed(GenerateComplete {
            output_ids: vec![100],
            finish_reason: "stop".into(),
            ..Default::default()
        });
        let mut decoder = StopSequenceDecoder::new(
            tokenizer.clone(),
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let (choice, _) = processor
            .process_single_choice(
                "test-request",
                &complete,
                0,
                &ChatResponseSpec::from(&request),
                "test-model",
                &tokenizer,
                &mut decoder,
                0,
                false,
                true,
                None,
                Some("qwen"),
            )
            .await
            .unwrap();
        let got = choice.message.tool_calls.unwrap();
        assert_eq!(got.len(), calls, "{parallel:?}");
        assert_eq!(got[0].function.arguments.as_deref(), Some("{\"q\":1}"));
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
    }
}

/// The decode of a choice as it ran in one piece: every token through the
/// decoder in one loop, then the decoder's end.
fn decoded_in_one_piece(
    decoder: &mut StopSequenceDecoder,
    ids: &[u32],
) -> (String, Vec<usize>, bool, bool) {
    decoder.reset();
    let mut text = String::new();
    let (mut stopped, mut held) = (false, false);
    let mut token_ends = Vec::new();
    for &id in ids {
        match decoder.process_token_into(id, &mut text).unwrap() {
            SequenceDecoderStep::Held => held = true,
            step => stopped |= step.stopped(),
        }
        token_ends.push(text.len());
        if stopped {
            break;
        }
    }
    let tail = decoder.finish_into(&mut text).unwrap();
    if matches!(
        tail,
        SequenceDecoderStep::Text | SequenceDecoderStep::StoppedWithText
    ) {
        if let Some(last) = token_ends.last_mut() {
            *last = text.len();
        }
    }
    stopped |= decoder.is_stopped();
    (text, token_ends, stopped, held)
}

/// A whole output decoded in chunks reads as the same output decoded in one
/// piece: its text, where each token's text ends, the stop and the hold. The
/// outputs run from no token to more than two chunks, with a run of U+FFFD
/// tokens the decoder keeps back until the next character, and a stop string
/// of two tokens at every place of a long output, so across every chunk
/// boundary. On the test's one thread another task has its turns while a
/// long output decodes.
#[tokio::test(flavor = "current_thread")]
async fn a_whole_output_decoded_in_chunks_reads_as_decoded_in_one_piece() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const TOKENS: usize = 600;
    const SWEPT: usize = 300;
    let chunks = |stop_at: Option<usize>| -> Vec<String> {
        (0..TOKENS)
            .map(|at| match stop_at {
                Some(stop) if at == stop => "ST".to_string(),
                Some(stop) if at == stop + 1 => "OP".to_string(),
                _ if (250..262).contains(&at) => "\u{FFFD}".to_string(),
                _ => format!("w{at} "),
            })
            .collect()
    };
    let ids: Vec<u32> = (100..100 + TOKENS as u32).collect();
    let decoder = |chunks: Vec<String>, stop_sequences: Vec<String>| {
        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(scripted_tokenizer::ScriptedTokenizer::from_chunks(chunks));
        StopSequenceDecoder::new(
            tokenizer,
            llm_tokenizer::StopSequenceConfig {
                stop_sequences,
                ..Default::default()
            },
            false,
        )
    };
    let cases = [0, 1, 2, 255, 256, 257, 511, 512, 513, TOKENS]
        .into_iter()
        .map(|len| (None, len))
        .chain((0..SWEPT - 1).map(|stop| (Some(stop), SWEPT)));
    let mut stops = 0;
    for (stop_at, len) in cases {
        let stop_sequences: Vec<String> = stop_at.map(|_| "STOP".to_string()).into_iter().collect();
        let mut one_piece = decoder(chunks(stop_at), stop_sequences.clone());
        let mut chunked = decoder(chunks(stop_at), stop_sequences);
        let expected = decoded_in_one_piece(&mut one_piece, &ids[..len]);
        let decoded = decode_complete(&mut chunked, &ids[..len], "req", 0)
            .await
            .unwrap();
        stops += usize::from(decoded.stopped);
        assert_eq!(
            (
                decoded.text,
                decoded.token_ends,
                decoded.stopped,
                decoded.held
            ),
            expected,
            "a stop at {stop_at:?}, {len} tokens"
        );
    }
    assert_eq!(stops, SWEPT - 1, "every swept stop fired");

    let turns = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&turns);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test aborts the task before it ends"
    )]
    let other = tokio::spawn(async move {
        loop {
            counted.fetch_add(1, Ordering::Relaxed);
            tokio::task::yield_now().await;
        }
    });
    let mut long = decoder(chunks(None), Vec::new());
    let decoded = decode_complete(&mut long, &ids, "req", 0).await.unwrap();
    other.abort();
    assert_eq!(decoded.token_ends.len(), TOKENS);
    assert!(
        turns.load(Ordering::Relaxed) > 0,
        "the decode of a long output held the thread to its end"
    );
}

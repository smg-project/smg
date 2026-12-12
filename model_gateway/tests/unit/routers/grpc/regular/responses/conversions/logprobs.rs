use serde_json::json;
use smg_test_harness::scripted_tokenizer::ScriptedTokenizer;

use super::*;

async fn scored_choice(
    spec: &ChatResponseSpec,
    tokenizer: Arc<dyn TokenizerTrait>,
    ids: Vec<u32>,
    finish: &str,
) -> ChatChoice {
    choice_with_alternative(spec, tokenizer, ids, finish, 0)
        .await
        .expect("a parsed chat choice")
}

async fn choice_with_alternative(
    spec: &ChatResponseSpec,
    tokenizer: Arc<dyn TokenizerTrait>,
    ids: Vec<u32>,
    finish: &str,
    alternative: u32,
) -> Result<ChatChoice, String> {
    use smg_grpc_client::mlx_proto::{GenerateComplete, OutputLogProbs, TopLogProbs};

    use crate::routers::grpc::{proto_wrapper::ProtoGenerateComplete, utils::create_stop_decoder};

    let mut decoder = create_stop_decoder(
        &tokenizer,
        spec.stop.as_ref(),
        spec.stop_token_ids.as_ref(),
        spec.skip_special_tokens,
        spec.no_stop_trim,
        spec.ignore_eos,
    );
    let complete = ProtoGenerateComplete::Mlx(GenerateComplete {
        output_ids: ids.clone(),
        finish_reason: finish.to_string(),
        output_logprobs: Some(OutputLogProbs {
            token_logprobs: (1..=ids.len()).map(|i| -(i as f32)).collect(),
            top_logprobs: ids
                .iter()
                .map(|&id| TopLogProbs {
                    token_ids: vec![alternative, id],
                    values: vec![-0.5, -1.0],
                })
                .collect(),
            token_ids: ids,
        }),
        ..Default::default()
    });
    let processor = ResponseProcessor::new();
    let read = processor.process_single_choice(
        "req",
        &complete,
        0,
        spec,
        "test-model",
        &tokenizer,
        &mut decoder,
    );
    ResponseProcessor::responses_turn()
        .scope((), read)
        .await
        .map(|(choice, _)| choice)
}

fn glm_spec(chat: &ChatCompletionRequest) -> ChatResponseSpec {
    use crate::routers::grpc::{regular::symphony::Asks, testing::output_assignment};

    let assignment = output_assignment(
        Asks::Chat(chat),
        Some("glm"),
        Some("glm"),
        "<|assistant|><think>",
        false,
    );
    ChatResponseSpec::for_request(chat, ProviderProfile::for_model(&chat.model), assignment)
}

#[tokio::test]
async fn zero_alternatives_still_asks_mlx_for_the_sampled_score() {
    use smg_grpc_client::MlxEngineClient;

    use crate::routers::grpc::test_engine::mock_engine;

    let (url, server) = mock_engine("test-model").await;
    let client = MlxEngineClient::connect(&url).await.expect("mock engine");
    for (count, requested, returned) in [(Some(0), 1, 0), (None, 1, 0), (Some(2), 2, 2)] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model", "input": "Say hello", "top_logprobs": count,
            "include": ["message.output_text.logprobs"]
        }))
        .expect("a request for scores");
        let chat = responses_to_chat(&request).expect("a chat request");
        let wire = client
            .build_generate_request_from_chat(
                "req".to_string(),
                &chat,
                String::new(),
                vec![1],
                Default::default(),
            )
            .expect("MLX request");
        let params = wire.sampling_params.expect("sampling parameters");
        assert_eq!(params.logprobs, Some(requested), "{count:?}");
        let spec = ChatResponseSpec::from(&chat);
        let tokenizer = ScriptedTokenizer::from_chunks(vec!["Hello".to_string(), "Hi".to_string()]);
        let choice = choice_with_alternative(&spec, Arc::new(tokenizer), vec![100], "stop", 101)
            .await
            .expect("a scored answer");
        let output = scored_output(choice, &request);
        let row = &output[0]["content"][0]["logprobs"][0];
        assert_eq!(row["logprob"], -1.0, "{count:?}");
        assert_eq!(row["top_logprobs"].as_array().map(Vec::len), Some(returned));
    }
    server.abort();
}

#[tokio::test]
async fn responses_scores_only_the_answer_while_chat_scores_the_whole_generation() {
    use axum::body::to_bytes;
    use openai_protocol::model_card::ModelCard;
    use smg_test_harness::{
        engine_answers::TokenSpeedAnswers,
        grpc_harness::{health_checks_off, serve_engine},
        scripted_worker::ScriptedWorker,
    };
    use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};

    use crate::{
        config::RoutingMode,
        middleware::TenantRequestMeta,
        routers::{
            grpc::{
                backend_client::BasicWorkerBuilder, mode::Mode, router::GrpcRouter,
                testing::grpc_ctx_with_tool_parser,
            },
            RouterTrait,
        },
        tenant::TenantKey,
    };

    const MODEL: &str = "test-model";
    let worker = ScriptedWorker {
        output_tokens: 4,
        finish_reasons: vec!["stop"],
        generation: Default::default(),
        requests: Default::default(),
    };
    let port = serve_engine(worker.into_server()).await;
    let ctx = Box::pin(grpc_ctx_with_tool_parser(
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        Some("glm"),
    ))
    .await;
    let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .health_config(health_checks_off())
        .build();
    ctx.worker_registry
        .register(Arc::new(worker))
        .expect("worker");
    let tokens = ["plan", "</think>", "Hello", "</s>"];
    let tokenizer: Arc<dyn TokenizerTrait> = Arc::new(
        ScriptedTokenizer::from_chunks(tokens.map(str::to_string).to_vec())
            .with_prompt_tail("<|assistant|><think>")
            .with_eos_tokens(&["</s>"]),
    );
    ctx.tokenizer_registry
        .load(MODEL, MODEL, "test", || async move { Ok(tokenizer) })
        .await
        .expect("tokenizer");
    let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL, "input": "Say hello", "store": false,
        "include": ["message.output_text.logprobs"], "top_logprobs": 1
    }))
    .expect("a request for scores");
    let chat = responses_to_chat(&request).expect("a chat request");
    let (response, completion) = tokio::join!(
        router.route_responses(None, &tenant, request, MODEL),
        router.route_chat(None, &tenant, Arc::new(chat), MODEL),
    );
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("response");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("response body");
    let part = &body["output"][1]["content"][0];
    assert_eq!(part["text"], "Hello", "{body}");
    assert_eq!(
        part["logprobs"],
        json!([{
            "token": "Hello", "logprob": -3.0, "bytes": b"Hello",
            "top_logprobs": [{"token": "Hello", "logprob": -3.0, "bytes": b"Hello"}]
        }]),
        "{body}"
    );
    let bytes = to_bytes(completion.into_body(), usize::MAX)
        .await
        .expect("completion");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("chat body");
    let scores = &body["choices"][0]["logprobs"]["content"];
    assert_eq!(
        scores.as_array().map(Vec::len),
        Some(tokens.len()),
        "{body}"
    );
    for (i, token) in tokens.iter().enumerate() {
        assert_eq!(scores[i]["token"], *token);
        assert_eq!(scores[i]["logprob"], -((i + 1) as f64));
    }
}

#[tokio::test]
async fn output_text_logprobs_cover_only_the_tokens_of_the_parsed_answer() {
    #[derive(Clone, Copy)]
    struct Answer {
        text: &'static str,
        thought: Option<&'static str>,
        called: bool,
    }
    type Turn<'a> = (&'a [&'a str], Answer, &'a [f64]);
    const HELLO: Answer = Answer {
        text: "Hello",
        thought: None,
        called: false,
    };
    const CALLED: Answer = Answer {
        called: true,
        ..HELLO
    };
    const PLAN: Answer = Answer {
        thought: Some("plan"),
        ..HELLO
    };
    const REPEATED: Answer = Answer {
        thought: Some("Hello"),
        ..HELLO
    };
    const BOTH: Answer = Answer {
        thought: Some("考"),
        ..CALLED
    };
    const HI: Answer = Answer {
        text: "hi",
        ..HELLO
    };
    const SPLIT: Answer = Answer {
        text: ">2",
        ..CALLED
    };
    const END: &str = "</think>";
    const CALL: &str =
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>here</arg_value></tool_call>";
    const ARGUMENT: &str = "<tool_call>lookup<arg_key>q</arg_key><arg_value>";
    const CLOSE: &str = "</arg_value></tool_call>";
    const OPEN_CALL: &str = "<tool_call>lookup<arg_key>q</arg_key><arg_value>here</arg_value>";
    const REFUSED: &str = "<tool_call>lookup(q=1)</tool_call>";

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "Say hello", "stop": "<stop>",
        "include": ["message.output_text.logprobs"], "parallel_tool_calls": false,
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}]
    }))
    .expect("a request for output text logprobs");
    let chat = responses_to_chat(&request).expect("a chat request");
    assert!(chat.logprobs);
    let spec = glm_spec(&chat);
    let cases: &[Turn<'_>] = &[
        (&["plan", END, "Hello"], PLAN, &[-3.0]),
        (&[END, "Hello"], HELLO, &[-2.0]),
        (&[END, "hi"], HI, &[-2.0]),
        (&["Hello", END, "Hello"], REPEATED, &[-3.0]),
        (&[END, "Hello", CALL], CALLED, &[-2.0]),
        (&[END, CALL, "Hello"], CALLED, &[-3.0]),
        (
            &["plan", END, REFUSED, "</s>"],
            Answer {
                text: REFUSED,
                ..PLAN
            },
            &[-3.0],
        ),
        (&[END, REFUSED, "Hello"], HELLO, &[-3.0]),
        (&["考", END, "Hel", "lo", CALL, ""], BOTH, &[-3.0, -4.0]),
        (&[END, "Hel", CALL, "lo"], CALLED, &[-2.0, -4.0]),
        (&[END, "Hel", CALL, CALL, "lo"], CALLED, &[-2.0, -5.0]),
        (
            &[END, "Hel", ARGUMENT, "Hello", CLOSE, "lo"],
            CALLED,
            &[-2.0, -6.0],
        ),
        (
            &[END, "Hello", OPEN_CALL, "</tool_call><stop>"],
            CALLED,
            &[-2.0],
        ),
        (&[END, "Hello", "<stop>", "Hello"], HELLO, &[-2.0]),
        (&[END, "Hello", "</s>", "Hello"], HELLO, &[-2.0]),
        (&[END, "Hel", "<|skip|>", "lo"], HELLO, &[-2.0, -4.0]),
        (&[END, "Hello", ""], HELLO, &[-2.0]),
        (&[END, "Hello", "<st", "op>"], HELLO, &[-2.0]),
        (&["</think>Hello"], HELLO, &[]),
        (&[END, "Hello<stop>"], HELLO, &[]),
        (&["Hello", "</think>Hello"], REPEATED, &[]),
        (
            &[END, "Hello<tool_call>", "lookup</tool_call>"],
            CALLED,
            &[],
        ),
        (&[END, ">", OPEN_CALL, "</tool_call", ">2"], SPLIT, &[]),
    ];
    for &(tokens, answer, expected) in cases {
        let tokenizer =
            ScriptedTokenizer::from_chunks(tokens.iter().map(|&token| token.to_string()).collect())
                .with_special_tokens("</s>");
        let ids = (100..100 + tokens.len() as u32).collect();
        let choice = scored_choice(&spec, Arc::new(tokenizer), ids, "stop").await;
        assert_eq!(
            choice.message.reasoning_content.as_deref(),
            answer.thought,
            "{tokens:?}"
        );
        let output = scored_output(choice, &request);
        let message = usize::from(answer.thought.is_some());
        let parts = &output[message]["content"];
        let reasoned = output[0]["type"] == "reasoning";
        let has_call = output[message + 1]["type"] == "function_call";
        assert_eq!(
            output.as_array().expect("output items").len(),
            message + 1 + usize::from(answer.called),
            "{tokens:?}"
        );
        assert_eq!(
            (reasoned, has_call),
            (answer.thought.is_some(), answer.called),
            "{output}"
        );
        let text = &parts[0];
        assert_eq!(text["text"], answer.text, "{tokens:?}");
        let scores = text.get("logprobs").map(|entries| {
            let rows = entries.as_array().expect("a bare list of scores");
            let spelled: String = rows
                .iter()
                .map(|row| row["token"].as_str().expect("token"))
                .collect();
            assert_eq!(spelled, answer.text, "{tokens:?}");
            rows.iter()
                .map(|row| row["logprob"].as_f64().expect("score"))
                .collect::<Vec<_>>()
        });
        let expected = (!expected.is_empty()).then_some(expected);
        assert_eq!(scores.as_deref(), expected, "{tokens:?}");
    }
}

#[tokio::test]
async fn the_stop_decoder_limits_the_scores_to_whole_answer_tokens() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "Say hi", "stop": "!Hi",
        "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for scores");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    for (tokens, text, scores) in [
        (["Hello", "</s>"], "Hello", Some(vec![-1.0])),
        (["Hi!", "Hi"], "Hi", None),
        (["Hi!", "x"], "Hi!x", Some(vec![-1.0, -2.0])),
        (["Hi", "!"], "Hi!", Some(vec![-1.0, -2.0])),
    ] {
        let tokenizer = ScriptedTokenizer::from_chunks(tokens.map(str::to_string).to_vec())
            .with_eos_tokens(&["</s>"]);
        let choice = scored_choice(&spec, Arc::new(tokenizer), vec![100, 101], "stop").await;
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], text, "{tokens:?}");
        let got = part.get("logprobs").map(|rows| {
            rows.as_array()
                .expect("token rows")
                .iter()
                .map(|row| row["logprob"].as_f64().expect("score"))
                .collect::<Vec<_>>()
        });
        assert_eq!(got, scores, "{tokens:?}");
    }
}

#[tokio::test]
async fn the_assigned_response_template_decides_which_tokens_are_visible() {
    use smg_response_template::{load_response_template, to_symphony::compile};

    let template = load_response_template(&json!({
        "start_anchor": "<assistant>",
        "fields": {
            "thinking": {"open": "<notes>", "close": "</notes>", "content": "text"},
            "content": {"open": "<reply>", "close": "</reply>", "content": "text"}
        }
    }))
    .expect("a response template");
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "zai-org/GLM-5.3-Flash", "input": "Say hello",
        "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for scores");
    let mut spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    spec.symphony.format = Arc::new(compile(&template, &[]).expect("template table").format);
    spec.symphony.prompt = "<assistant>".to_string();
    let tokens = [
        "<notes>", "Hello", "</notes>", "<reply>", "Hello", "</reply>",
    ];
    let tokenizer = ScriptedTokenizer::from_chunks(tokens.map(str::to_string).to_vec());
    let choice = scored_choice(&spec, Arc::new(tokenizer), (100..106).collect(), "stop").await;
    assert_eq!(choice.message.reasoning_content.as_deref(), Some("Hello"));
    let output = scored_output(choice, &request);
    let part = &output[1]["content"][0];
    assert_eq!(part["text"], "Hello");
    assert_eq!(part["logprobs"][0]["logprob"], -5.0, "{output}");
    assert_eq!(part["logprobs"].as_array().map(Vec::len), Some(1));
}

#[tokio::test]
async fn a_call_cut_by_the_token_limit_keeps_the_scores_before_it() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "zai-org/GLM-5.3-Flash", "input": "Say hello",
        "include": ["message.output_text.logprobs"],
        "tools": [{"type": "function", "name": "lookup", "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}}
        }}]
    }))
    .expect("a request for scores");
    let spec = glm_spec(&responses_to_chat(&request).expect("a chat request"));
    let tokens = [
        "</think>",
        "Hello",
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>he",
    ];
    let tokenizer = ScriptedTokenizer::from_chunks(tokens.map(str::to_string).to_vec());
    let choice = scored_choice(&spec, Arc::new(tokenizer), vec![100, 101, 102], "length").await;
    assert_eq!(choice.finish_reason.as_deref(), Some("length"));
    let output = scored_output(choice, &request);
    assert_eq!(output[1]["type"], "function_call", "{output}");
    assert_eq!(output[1]["status"], "incomplete");
    let part = &output[0]["content"][0];
    assert_eq!(part["text"], "Hello");
    assert_eq!(part["logprobs"][0]["logprob"], -2.0, "{output}");
    assert_eq!(part["logprobs"].as_array().map(Vec::len), Some(1));
}

fn rank_tokenizer(ranks: &[&[u8]]) -> Arc<dyn TokenizerTrait> {
    use std::fmt::Write;

    use base64::{engine::general_purpose::STANDARD, Engine as _};
    use llm_tokenizer::TiktokenTokenizer;

    let mut model = String::new();
    for (id, bytes) in ranks.iter().enumerate() {
        writeln!(model, "{} {id}", STANDARD.encode(bytes)).expect("write rank");
    }
    let dir = tempfile::tempdir().expect("tokenizer directory");
    let file = dir.path().join("tiktoken.model");
    std::fs::write(&file, model).expect("write byte vocabulary");
    let skipped = ranks.len() as u32;
    let config = json!({
        "added_tokens_decoder": {
            (skipped.to_string()): {"content": "<|skip|>", "special": true}
        }
    });
    std::fs::write(dir.path().join("tokenizer_config.json"), config.to_string())
        .expect("write special token");
    Arc::new(TiktokenTokenizer::from_file(&file).expect("byte tokenizer"))
}

#[tokio::test]
async fn byte_ranks_keep_their_scores_with_or_without_a_vocabulary_spelling() {
    use llm_tokenizer::CachedTokenizer;

    let ranks: &[&[u8]] = &[
        b"\xc3",
        b"a",
        b"\xa9",
        b"\xa9\xc3",
        "�".as_bytes(),
        b"\xef",
        b"\xbf\xbd",
        b"\xef\xbf",
        b"\xbd",
        b"\xbf",
        b"\xf0",
        b"\x9f",
        b"\x98",
        b"\x80",
        b"\xa9\xef",
        b"\xbf\xbd\xc3",
    ];
    let skipped = ranks.len() as u32;
    let tokenizer = rank_tokenizer(ranks);
    assert_eq!(tokenizer.id_to_token(0), None);
    assert_eq!(tokenizer.id_to_token(4).as_deref(), Some("�"));
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "stop": "a",
        "include": ["message.output_text.logprobs"], "top_logprobs": 2
    }))
    .expect("a request for scores");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    let cached: Arc<dyn TokenizerTrait> =
        Arc::new(CachedTokenizer::new(tokenizer.clone(), Default::default()));
    let mut run = vec![3; 17];
    run[0] = 0;
    run[16] = 2;
    let repeated = "é".repeat(16);
    for (ids, text) in [
        (vec![0, 2], "é"),
        (vec![0, 2, 0, 2], "éé"),
        (vec![4, 0, 2], "�é"),
        (run, repeated.as_str()),
        (vec![4], "�"),
        (vec![5, 6], "�"),
        (vec![7, 8], "�"),
        (vec![5, 9, 8], "�"),
        (vec![5, skipped, skipped, 9, 8], "�"),
        (vec![10, 11, 12, 13], "😀"),
        (vec![10, 11, skipped, skipped, 12, 13], "😀"),
        (vec![0, 14, 15, 2], "é�é"),
    ] {
        for (finish, tokenizer) in [("stop", &tokenizer), ("length", &cached)] {
            let mut tokens = ids.clone();
            if finish == "stop" {
                tokens.push(1);
            }
            let choice = scored_choice(&spec, tokenizer.clone(), tokens, finish).await;
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], text, "{ids:?} {finish}");
            let rows = part["logprobs"].as_array().expect("visible ranks scored");
            let mut entries = rows.iter();
            for (i, &id) in ids.iter().enumerate() {
                if id == skipped {
                    continue;
                }
                let row = entries.next().expect("one score per visible rank");
                let bytes = json!(ranks[id as usize]);
                assert_eq!(row["bytes"], bytes, "{ids:?} {finish}");
                assert_eq!(row["logprob"], -((i + 1) as f64));
                let candidates = &row["top_logprobs"];
                assert_eq!(candidates[1]["bytes"], bytes);
                assert_eq!(candidates[0]["bytes"], json!(ranks[0]), "{ids:?} {finish}");
            }
            assert_eq!(entries.next(), None, "{ids:?} {finish}");
        }
    }
}

#[tokio::test]
async fn a_literal_replacement_can_span_the_only_two_ranks() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for scores");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    for split in [1, 2] {
        let (head, tail) = "�".as_bytes().split_at(split);
        let tokenizer = rank_tokenizer(&[head, tail]);
        let choice = scored_choice(&spec, tokenizer, vec![0, 1], "length").await;
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], "�");
        assert_eq!(part["logprobs"][0]["bytes"], json!(head));
        assert_eq!(part["logprobs"][1]["bytes"], json!(tail));
    }
}

#[tokio::test]
async fn unchosen_byte_ranks_do_not_depend_on_the_sampled_text() {
    let ranks: &[&[u8]] = &[
        b"a",
        b"\xc3",
        b"\xa9",
        b"\xe2",
        b"\xbf\xbd",
        b"\xf0",
        b"\x9f",
        b"\x98\x80",
        b"h\xf0\x9f",
        b"\xa9\xc3",
        b"\x9f\x98\x80",
        b"\xff",
    ];
    let tokenizer = rank_tokenizer(ranks);
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "top_logprobs": 2,
        "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for scores");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    for (id, &bytes) in ranks.iter().enumerate().skip(1) {
        let choice =
            choice_with_alternative(&spec, tokenizer.clone(), vec![0, 0], "length", id as u32)
                .await
                .expect("a known alternative");
        let output = scored_output(choice, &request);
        let rows = output[0]["content"][0]["logprobs"]
            .as_array()
            .expect("two scores");
        assert_eq!(rows.len(), 2);
        for row in rows {
            let candidates = row["top_logprobs"].as_array().expect("ranked alternatives");
            assert_eq!(row["bytes"], json!(b"a"));
            assert_eq!(candidates.last().expect("sample")["bytes"], json!(b"a"));
            if bytes == b"\xff" {
                assert_eq!(candidates.len(), 1, "no candidate with invented bytes");
            } else {
                assert_eq!(candidates.len(), 2, "rank {id}");
                assert_eq!(candidates[0]["bytes"], json!(bytes), "rank {id}");
                assert_eq!(
                    candidates[0]["token"],
                    String::from_utf8_lossy(bytes).as_ref()
                );
            }
        }
    }
}

#[tokio::test]
async fn an_unknown_candidate_is_an_error_only_when_its_score_would_be_returned() {
    let ranks = rank_tokenizer(&[b"Hello", b" world"]);
    let words = hf_tokenizer(
        json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        json!({"Hello": 0, "world": 1, "[UNK]": 2}),
    );
    for (include, count) in [(false, 1), (true, 0), (true, 1)] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model", "input": "hello", "top_logprobs": count,
            "include": include.then_some(["message.output_text.logprobs"])
        }))
        .expect("a request for scores");
        let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
        for tokenizer in [&ranks, &words] {
            let result =
                choice_with_alternative(&spec, tokenizer.clone(), vec![0, 1], "stop", 42).await;
            if include && count > 0 {
                let error = result.expect_err("42 is outside this vocabulary");
                assert!(error.contains("alternative token 42"), "{error}");
            } else {
                let choice = result.expect("the unrequested candidate is never decoded");
                assert_eq!(choice.logprobs.is_some(), include);
                let output = scored_output(choice, &request);
                let rows = &output[0]["content"][0]["logprobs"];
                if include {
                    assert_eq!(rows[0]["top_logprobs"], json!([]));
                } else {
                    assert!(rows.is_null(), "{output}");
                }
            }
        }
    }
}

fn hf_tokenizer(decoder: serde_json::Value, vocab: serde_json::Value) -> Arc<dyn TokenizerTrait> {
    use llm_tokenizer::HuggingFaceTokenizer;
    use tempfile::NamedTempFile;

    let file = NamedTempFile::new().expect("a tokenizer file");
    let definition = json!({
        "version": "1.0", "decoder": decoder,
        "added_tokens": [{
            "id": vocab.as_object().expect("a vocabulary").len(), "content": "<|skip|>",
            "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
            "special": true
        }],
        "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab}
    });
    std::fs::write(file.path(), definition.to_string()).expect("write tokenizer");
    let tokenizer = HuggingFaceTokenizer::from_file(file.path().to_str().expect("path"))
        .expect("load tokenizer");
    Arc::new(tokenizer)
}

#[tokio::test]
async fn sampled_and_alternative_tokens_use_the_same_position_even_when_text_is_delayed() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "top_logprobs": 2,
        "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for alternatives");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    let metaspace = hf_tokenizer(
        json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}),
        json!({"▁hello": 0, "▁": 1, "▁world": 2, "[UNK]": 3}),
    );
    let wordpiece = hf_tokenizer(
        json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        json!({"hello": 0, "x�": 1, "world": 2, "[UNK]": 3}),
    );
    for (tokenizer, ids, tokens, alternatives) in [
        (&metaspace, vec![1, 2], vec![" world"], vec![" hello"]),
        (&metaspace, vec![4, 2], vec!["world"], vec!["hello"]),
        (&metaspace, vec![1, 4, 2], vec![" world"], vec![" hello"]),
        (
            &wordpiece,
            vec![1, 2],
            vec!["x�", " world"],
            vec!["hello", " hello"],
        ),
        (
            &wordpiece,
            vec![2, 1],
            vec!["world", " x�"],
            vec!["hello", " hello"],
        ),
        (
            &wordpiece,
            vec![2, 1, 2],
            vec!["world", " x�", " world"],
            vec!["hello", " hello", " hello"],
        ),
    ] {
        let choice = scored_choice(&spec, tokenizer.clone(), ids.clone(), "length").await;
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], tokens.concat(), "{ids:?}");
        let rows = part["logprobs"]
            .as_array()
            .expect("all visible tokens scored");
        assert_eq!(rows.len(), tokens.len(), "{ids:?}");
        let skipped = ids.len() - tokens.len();
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["logprob"], -((i + skipped + 1) as f64), "{ids:?}");
            assert_eq!(row["token"], tokens[i], "{ids:?}");
            assert_eq!(row["bytes"], json!(tokens[i].as_bytes()), "{ids:?}");
            let candidates = &row["top_logprobs"];
            assert_eq!(candidates[0]["token"], alternatives[i], "{ids:?}");
            assert_eq!(
                candidates[0]["bytes"],
                json!(alternatives[i].as_bytes()),
                "{ids:?}"
            );
            assert_eq!(candidates[1]["bytes"], row["bytes"], "{ids:?}");
        }
    }
}

#[tokio::test]
async fn unchosen_tokens_keep_their_bytes_at_the_sampled_position() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "top_logprobs": 2,
        "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for alternatives");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
    });
    for (decoder, piece, first, later) in [
        (byte_level.clone(), "Ã", vec![0xc3], vec![0xc3]),
        (byte_level.clone(), "ðŁ", vec![0xf0, 0x9f], vec![0xf0, 0x9f]),
        (byte_level.clone(), "Ġà", vec![0x20, 0xe0], vec![0x20, 0xe0]),
        (
            byte_level,
            "ï¿½",
            vec![0xef, 0xbf, 0xbd],
            vec![0xef, 0xbf, 0xbd],
        ),
        (
            json!({"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}),
            "<0xC3>",
            vec![0xc3],
            vec![0xc3],
        ),
        (
            json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}),
            "▁world",
            b"world".to_vec(),
            b" world".to_vec(),
        ),
        (
            json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
            "##ing",
            b"##ing".to_vec(),
            b"ing".to_vec(),
        ),
    ] {
        let vocab = json!({(piece): 0, "Hello": 1, "[UNK]": 2});
        let choice = scored_choice(&spec, hf_tokenizer(decoder, vocab), vec![1, 1], "stop").await;
        let output = scored_output(choice, &request);
        let rows = &output[0]["content"][0]["logprobs"];
        assert_eq!(rows[0]["bytes"], json!(b"Hello"));
        for (i, bytes) in [first, later].into_iter().enumerate() {
            let token = String::from_utf8_lossy(&bytes);
            assert_eq!(
                rows[i]["top_logprobs"][0],
                json!({"token": token, "bytes": bytes, "logprob": -0.5}),
                "{piece} at {i}"
            );
        }
    }
}

#[tokio::test]
async fn a_length_cut_may_hide_a_token_but_cannot_score_part_of_one() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for scores");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    let byte_level = hf_tokenizer(
        json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true}),
        json!({"[UNK]": 0, "h": 1, "Ġà": 2, "¤": 3, "¾": 4, "Ã": 5, "Ġ": 6, "ï¿½": 7,
               "©ÿa": 8, "©ï¿½a": 9, "à": 10, "ła": 11, "ð": 12, "Łĺa": 13,
               "ï¿": 14, "ł": 15, "ðŁ": 16}),
    );
    let ranks = rank_tokenizer(&[
        b"a",
        b"h",
        b" \xe0",
        b"\xa4",
        b"\xbe",
        b"\xc3",
        b" ",
        "�".as_bytes(),
        b"\xa9\xffa",
        b"\xa9\xef\xbf\xbda",
        b"\xe0",
        b"\xa0a",
        b"\xf0",
        b"\x9f\x98a",
        b"\xef\xbf",
        b"\xa0",
        b"\xf0\x9f",
    ]);
    let both = |bytes: serde_json::Value| [Some(bytes.clone()), Some(bytes)];
    for (ids, text, expected) in [
        (vec![1, 2], "h ", [None, None]),
        (vec![1, 2, 3], "h ", [None, None]),
        (vec![1, 5], "h", both(json!([[104]]))),
        (vec![1, 6, 5], "h ", both(json!([[104], [32]]))),
        (vec![1, 3], "h�", [None, None]),
        (vec![5, 8], "é�a", [None, None]),
        (vec![10, 11], "�a", [None, None]),
        (vec![12, 13], "�a", [None, None]),
        (vec![14, 15, 1, 14, 16], "￠h�", [None, None]),
        // Only ByteLevel gives FF and EF BF BD distinct vocabulary spellings here.
        (
            vec![5, 9],
            "é�a",
            [Some(json!([[0xc3], [0xa9, 0xef, 0xbf, 0xbd, 97]])), None],
        ),
        (vec![1, 7], "h�", both(json!([[104], [0xef, 0xbf, 0xbd]]))),
        (
            vec![1, 7, 5],
            "h�",
            both(json!([[104], [0xef, 0xbf, 0xbd]])),
        ),
        (
            vec![1, 2, 3, 4],
            "h ा",
            both(json!([[104], [32, 0xe0], [0xa4], [0xbe]])),
        ),
    ] {
        for ((kind, tokenizer), scores) in [("ByteLevel", &byte_level), ("tiktoken", &ranks)]
            .into_iter()
            .zip(expected)
        {
            let choice = scored_choice(&spec, tokenizer.clone(), ids.clone(), "length").await;
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], text, "{ids:?}");
            let bytes = part.get("logprobs").map(|rows| {
                rows.as_array()
                    .expect("token scores")
                    .iter()
                    .map(|row| row["bytes"].clone())
                    .collect::<serde_json::Value>()
            });
            assert_eq!(bytes, scores, "{kind} {ids:?}");
        }
    }
}

#[tokio::test]
async fn output_text_scores_keep_the_bytes_each_token_contributed_to_the_sequence() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "zai-org/GLM-5.3-Flash", "input": "hello", "stop": "<stop>",
        "include": ["message.output_text.logprobs"], "top_logprobs": 2
    }))
    .expect("a request for scores");
    let chat = responses_to_chat(&request).expect("a chat request");
    let plain = ChatResponseSpec::from(&chat);
    let glm = glm_spec(&chat);
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
    });
    let split = json!({"[UNK]": 0, "Ã": 1, "©": 2, "</think>": 3, "<stop>": 4, "Hello": 5});
    let metaspace = json!({
        "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true
    });
    let words = json!({
        "world": 0, "▁hello": 1, "▁world": 2, "▁": 3, "x": 4, "y": 5, "</think>": 6, "[UNK]": 7
    });
    for (spec, decoder, vocab, ids, text, bytes, first) in [
        (
            &plain,
            byte_level.clone(),
            split.clone(),
            vec![1, 2],
            "é",
            json!([[0xc3], [0xa9]]),
            1,
        ),
        (
            &plain,
            byte_level.clone(),
            split.clone(),
            vec![1, 2, 4],
            "é",
            json!([[0xc3], [0xa9]]),
            1,
        ),
        (
            &glm,
            byte_level.clone(),
            split.clone(),
            vec![3, 1, 2],
            "é",
            json!([[0xc3], [0xa9]]),
            2,
        ),
        (
            &glm,
            byte_level.clone(),
            split,
            vec![1, 2, 3, 5],
            "Hello",
            json!([b"Hello"]),
            4,
        ),
        (
            &plain,
            byte_level.clone(),
            json!({"[UNK]": 0, "ï¿½": 1, "<stop>": 2}),
            vec![1, 2],
            "�",
            json!([[0xef, 0xbf, 0xbd]]),
            1,
        ),
        (
            &plain,
            byte_level,
            json!({"[UNK]": 0, "ðŁ": 1, "ĺĢ": 2}),
            vec![1, 2],
            "😀",
            json!([[0xf0, 0x9f], [0x98, 0x80]]),
            1,
        ),
        (
            &plain,
            json!({"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}),
            json!({"[UNK]": 0, "<0xC3>": 1, "<0xA9>": 2}),
            vec![1, 2],
            "é",
            json!([[0xc3], [0xa9]]),
            1,
        ),
        (
            &plain,
            metaspace.clone(),
            words.clone(),
            vec![1, 2],
            "hello world",
            json!([b"hello", b" world"]),
            1,
        ),
        (
            &plain,
            metaspace.clone(),
            words.clone(),
            vec![4, 3, 5],
            "x y",
            json!([b"x", b" ", b"y"]),
            1,
        ),
        (
            &glm,
            metaspace,
            words,
            vec![6, 2],
            " world",
            json!([b" world"]),
            2,
        ),
    ] {
        let choice = scored_choice(spec, hf_tokenizer(decoder, vocab), ids, "stop").await;
        let message = usize::from(choice.message.reasoning_content.is_some());
        let output = scored_output(choice, &request);
        let part = &output[message]["content"][0];
        assert_eq!(part["text"], text);
        let rows = part["logprobs"].as_array().expect("visible tokens scored");
        assert_eq!(
            rows.len(),
            bytes.as_array().expect("token bytes").len(),
            "{output}"
        );
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["bytes"], bytes[i], "{output}");
            assert_eq!(row["logprob"], -((i + first) as f64));
            let candidates = &row["top_logprobs"];
            assert_eq!(candidates[1]["token"], row["token"], "{output}");
            assert_eq!(candidates[1]["bytes"], row["bytes"], "{output}");
            if row["bytes"] == json!(b" world") {
                assert_eq!(row["token"], " world");
                assert_eq!(candidates[0]["token"], "world");
            }
        }
    }
}

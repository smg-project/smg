use std::{
    any::Any,
    sync::atomic::{AtomicUsize, Ordering},
    thread::{self, ThreadId},
};

use llm_tokenizer::{DecodeStep, Decoder, Encoder, Encoding, SpecialTokens};
use serde_json::json;

use self::scripted_tokenizer::ScriptedTokenizer;
use super::*;
use crate::routers::grpc::{proto_wrapper::ProtoGenerateComplete, utils::create_stop_decoder};

mod raw_bytes;
mod vllm_rows;
#[expect(dead_code, reason = "this shared fixture also serves other suites")]
mod scripted_tokenizer {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/test_harness/src/scripted_tokenizer.rs"
    ));
}

fn scoring_request(count: u32) -> (ResponsesRequest, ChatResponseSpec) {
    let request = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "top_logprobs": count,
        "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for scores");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    (request, spec)
}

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
    let complete = scored_completion(ids, finish, alternative);
    read_choice(spec, &tokenizer, &tokenizer, &complete).await
}

fn scored_completion(ids: Vec<u32>, finish: &str, alternative: u32) -> ProtoGenerateComplete {
    use smg_grpc_client::mlx_proto::{GenerateComplete, OutputLogProbs, TopLogProbs};

    ProtoGenerateComplete::Mlx(GenerateComplete {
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
    })
}

async fn read_choice(
    spec: &ChatResponseSpec,
    parser: &Arc<dyn TokenizerTrait>,
    tokenizer: &Arc<dyn TokenizerTrait>,
    complete: &ProtoGenerateComplete,
) -> Result<ChatChoice, String> {
    let mut decoder = create_stop_decoder(
        parser,
        spec.stop.as_ref(),
        spec.stop_token_ids.as_ref(),
        spec.skip_special_tokens,
        spec.no_stop_trim,
        spec.ignore_eos,
    );
    let processor = ResponseProcessor::new();
    let read = processor.process_single_choice(
        "req",
        complete,
        0,
        spec,
        "test-model",
        tokenizer,
        &mut decoder,
    );
    let result = if SCORE_LAYOUT.try_get().is_ok() {
        read.await
    } else {
        SCORE_LAYOUT.scope(Default::default(), read).await
    };
    result.map(|(choice, _)| choice)
}

fn letter_tokenizer() -> Arc<dyn TokenizerTrait> {
    let letters = ('a'..='u').map(|letter| letter.to_string()).collect();
    Arc::new(ScriptedTokenizer::from_chunks(letters))
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_visible_score_requires_the_entire_sampled_sequence_in_order() {
    use smg_grpc_client::{trtllm_proto as trtllm, vllm_proto as vllm};

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hello", "stop": "ab",
        "include": ["message.output_text.logprobs"]
    }))
    .expect("a request for scores");
    let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
    let tokenizer = letter_tokenizer();
    let ids = [100, 100, 101];
    let scores = [-1.0, -2.0, -3.0];
    let extra_id = [100, 100, 101, 100];
    let extra_score = [-1.0, -2.0, -3.0, -4.0];
    let mut mismatches = 0;
    for (token_ids, token_logprobs, expected) in [
        (ids.to_vec(), scores.to_vec(), Some(-1.0)),
        (ids[1..].to_vec(), scores[1..].to_vec(), None),
        (vec![100, 101, 100], scores.to_vec(), None),
        (ids.to_vec(), scores[1..].to_vec(), None),
        (ids[1..].to_vec(), scores.to_vec(), None),
        (extra_id.to_vec(), scores.to_vec(), None),
        (ids.to_vec(), extra_score.to_vec(), None),
        (extra_id.to_vec(), extra_score.to_vec(), None),
    ] {
        let counts = format!(
            "sampled_ids={} sampled_scores={}",
            token_ids.len(),
            token_logprobs.len()
        );
        let records = (token_ids.len() == token_logprobs.len()).then(|| {
            ProtoGenerateComplete::Trtllm(trtllm::GenerateComplete {
                output_token_ids: ids.to_vec(),
                finish_reason: "stop".to_string(),
                logprobs: token_ids
                    .iter()
                    .zip(&token_logprobs)
                    .map(|(&token_id, &logprob)| trtllm::TokenLogprob {
                        token_id,
                        logprob,
                        top_logprobs: Vec::new(),
                    })
                    .collect(),
                ..Default::default()
            })
        });
        let columns = ProtoGenerateComplete::Vllm(Box::new(vllm::GenerateComplete {
            output_ids: ids.to_vec(),
            finish_reason: "stop".to_string(),
            output_logprobs: Some(vllm::OutputLogProbs {
                token_logprobs,
                token_ids,
                ..Default::default()
            }),
            ..Default::default()
        }));
        for complete in std::iter::once(columns).chain(records) {
            let choice = read_choice(&spec, &tokenizer, &tokenizer, &complete)
                .await
                .expect("the answer survives a score mismatch");
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], "a");
            let score = part.get("logprobs").map(|rows| {
                assert_eq!(rows.as_array().map(Vec::len), Some(1));
                rows[0]["logprob"].as_f64().expect("the first a's score")
            });
            assert_eq!(score, expected, "{output}");
            if expected.is_none() {
                mismatches += 1;
                assert!(logs_contain(&counts), "{counts}");
            }
            logs_assert(|lines| {
                log_count(
                    lines,
                    &[
                        "WARN",
                        "Engine logprobs do not match the generated tokens",
                        "request_id=\"req\"",
                    ],
                    mismatches,
                )
            });
        }
    }
}

#[tracing_test::traced_test]
#[tokio::test]
async fn ranked_rows_need_one_slot_per_sample_even_when_the_first_slot_is_empty() {
    use smg_grpc_client::sglang_proto::{GenerateComplete, OutputLogProbs, TopLogProbs};

    let (request, spec) = scoring_request(1);
    let tokenizer = letter_tokenizer();
    let row = |token_ids, values| TopLogProbs { token_ids, values };
    let first = || row(vec![100], vec![-0.25]);
    let second = || row(vec![101], vec![-0.75]);
    let empty = TopLogProbs::default;
    let missing_id = row(vec![101], vec![-0.25, -0.75]);
    let missing_value = row(vec![100, 101], vec![-0.75]);
    for (ranked, expected) in [
        (vec![second()], [None, None]),
        (vec![empty(), second()], [None, Some(("b", -0.75))]),
        (vec![first(), empty()], [Some(("a", -0.25)), None]),
        (vec![first(), second(), empty()], [None, None]),
        (vec![missing_id, second()], [None, Some(("b", -0.75))]),
        (vec![first(), missing_value], [Some(("a", -0.25)), None]),
        (vec![], [None, None]),
    ] {
        let complete = ProtoGenerateComplete::Sglang(GenerateComplete {
            output_ids: vec![100, 101],
            finish_reason: "length".to_string(),
            output_logprobs: Some(OutputLogProbs {
                token_ids: vec![100, 101],
                token_logprobs: vec![-1.0, -2.0],
                top_logprobs: ranked,
                ..Default::default()
            }),
            ..Default::default()
        });
        let choice = read_choice(&spec, &tokenizer, &tokenizer, &complete)
            .await
            .expect("the sampled scores survive missing alternatives");
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], "ab");
        let rows = part["logprobs"].as_array().expect("sampled scores");
        assert_eq!(rows.len(), 2);
        for (index, candidate) in expected.into_iter().enumerate() {
            let row = &rows[index];
            assert_eq!(row["logprob"], -((index + 1) as f64));
            let expected = candidate.map_or_else(
                || json!([]),
                |(token, score)| json!([{"token": token, "bytes": token.as_bytes(), "logprob": score}]),
            );
            assert_eq!(row["top_logprobs"], expected, "{output} at {index}");
        }
    }
    assert!(logs_contain("ranked_rows=1"));
    assert!(logs_contain("ranked_rows=3"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn only_finite_samples_and_alternatives_reach_the_wire() {
    use smg_grpc_client::mlx_proto::{GenerateComplete, OutputLogProbs, TopLogProbs};

    let (request, spec) = scoring_request(2);
    let tokenizer = letter_tokenizer();
    let finite = json!([{
        "token": "a", "bytes": [97], "logprob": -1.0,
        "top_logprobs": [{"token": "a", "bytes": [97], "logprob": -1.0}]
    }]);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (sample, candidate, expected) in [(invalid, -0.5, None), (-1.0, invalid, Some(&finite))]
        {
            let complete = ProtoGenerateComplete::Mlx(GenerateComplete {
                output_ids: vec![100],
                finish_reason: "length".to_string(),
                output_logprobs: Some(OutputLogProbs {
                    token_ids: vec![100],
                    token_logprobs: vec![sample],
                    top_logprobs: vec![TopLogProbs {
                        token_ids: vec![101, 100],
                        values: vec![candidate, -1.0],
                    }],
                }),
                ..Default::default()
            });
            let choice = read_choice(&spec, &tokenizer, &tokenizer, &complete)
                .await
                .expect("the answer survives a non-finite score");
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], "a");
            assert_eq!(part.get("logprobs"), expected, "{sample} {candidate}");
        }
    }
    logs_assert(|lines| {
        log_count(
            lines,
            &["WARN", "non-finite sampled logprob", "request_id=\"req\""],
            3,
        )
    });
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
async fn responses_and_completions_keep_the_requested_ranks_on_each_wire() {
    use std::time::Duration;

    use axum::body::to_bytes;
    use engine_servicer::{
        ServicerConfig, TokenSpeedModelInfo, TokenSpeedServicerConfig, TokenSpeedServicerServer,
        VllmModelInfo, VllmServicerConfig, VllmServicerServer,
    };
    use engine_zmq_client::{
        codec::{decode_msgpack, encode_msgpack},
        mock_engine::{connect_to_frontend, default_ready_response, EngineInbound, MOCK_DEADLINE},
        protocol::tokenspeed::{
            output::{
                BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, OUTPUT_TOP_LOGPROBS_IDX,
                OUTPUT_TOP_LOGPROBS_VAL,
            },
            request::TokenizedGenerateReqInput,
        },
        EngineId,
    };
    use openai_protocol::{
        model_card::ModelCard,
        worker::{
            ConnectionMode::{Grpc, Zmq},
            RuntimeType::{TokenSpeed, Vllm},
        },
    };

    use crate::{
        config::RoutingMode,
        middleware::TenantRequestMeta,
        routers::{
            grpc::{
                backend_client::{BackendClient, BasicWorkerBuilder},
                mode::Mode,
                router::GrpcRouter,
                testing::grpc_ctx,
                zmq_client::{EosTokenIds, ZmqEngineClient},
            },
            RouterTrait,
        },
        tenant::TenantKey,
    };

    enum Expected {
        Responses(&'static str),
        Completion(serde_json::Value),
        Chat { stream: bool, ranks: &'static str },
    }
    use Expected::{Chat, Completion, Responses};

    let outside = json!({"a": -3.0, "b": -0.25});
    let tied = json!({"a": -3.0, "b": -3.0});
    let vllm = json!({"a": -5.0, "b": -1.0});
    let short = |stream| Chat { stream, ranks: "a" };
    const MODEL: &str = "test-model";
    for (runtime, mode, ranked, limit, sample_rank, expected) in [
        (TokenSpeed, Zmq, false, 1, 3, Responses("")),
        (TokenSpeed, Zmq, true, 0, 3, Responses("")),
        (TokenSpeed, Zmq, true, 1, 3, Responses("b")),
        (TokenSpeed, Zmq, true, 1, 1, Responses("a")),
        (TokenSpeed, Grpc, false, 1, 3, Responses("")),
        (TokenSpeed, Grpc, true, 0, 3, Responses("")),
        (TokenSpeed, Grpc, true, 1, 3, Responses("b")),
        (TokenSpeed, Zmq, true, 1, 1, short(false)),
        (TokenSpeed, Grpc, true, 1, 1, short(false)),
        (TokenSpeed, Zmq, true, 1, 1, Completion(json!({"a": -3.0}))),
        (TokenSpeed, Grpc, true, 1, 1, Completion(json!({"a": -3.0}))),
        (TokenSpeed, Zmq, true, 1, 3, Completion(outside)),
        (TokenSpeed, Grpc, true, 2, 1, Completion(tied)),
        (Vllm, Zmq, true, 1, 5, Completion(vllm)),
        (Vllm, Zmq, true, 2, 1, short(false)),
        (Vllm, Zmq, true, 2, 1, short(true)),
        (Vllm, Zmq, true, 2, 1, Responses("a")),
        (Vllm, Zmq, true, 1, 5, Responses("b")),
        (Vllm, Zmq, true, 5, 5, Responses("bcdea")),
        (Vllm, Zmq, true, 5, 6, Responses("bcdef")),
        (Vllm, Zmq, true, 19, 20, Responses("bcdefghijklmnopqrst")),
        (Vllm, Zmq, true, 20, 20, Responses("bcdefghijklmnopqrsta")),
        (Vllm, Zmq, true, 20, 21, Responses("bcdefghijklmnopqrstu")),
        (Vllm, Grpc, true, 1, 1, Responses("a")),
        (Vllm, Grpc, true, 1, 5, Responses("b")),
        (Vllm, Grpc, true, 2, 1, short(false)),
        (Vllm, Grpc, true, 2, 1, short(true)),
        (Vllm, Grpc, true, 2, 1, Responses("a")),
        (Vllm, Grpc, true, 2, 4, Responses("b")),
    ] {
        let mut ready = default_ready_response();
        if runtime == TokenSpeed && ranked {
            ready.positional_layouts.insert(
                BATCH_TOKEN_ID_OUT_SLIM_TAG.to_string(),
                BASE_COLUMN_NAMES
                    .into_iter()
                    .chain([OUTPUT_TOP_LOGPROBS_VAL, OUTPUT_TOP_LOGPROBS_IDX])
                    .map(str::to_string)
                    .collect(),
            );
        }
        let dir = tempfile::tempdir().expect("socket directory");
        let endpoint = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (endpoint("hs"), endpoint("in"), endpoint("out"));
        let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready);
        let tokenspeed_server;
        let vllm_server;
        let (worker, engine) = if mode == Grpc && runtime == Vllm {
            vllm_server = VllmServicerServer::start(VllmServicerConfig {
                servicer: ServicerConfig::new("127.0.0.1:0", endpoint("engine"), &handshake),
                model: VllmModelInfo {
                    model_path: MODEL.into(),
                    served_model_name: MODEL.into(),
                    is_generation: true,
                    data_parallel_size: 1,
                    ..Default::default()
                },
                parallel_config: Default::default(),
                media_processor: None,
            })
            .expect("vLLM servicer");
            let engine = engine.await.expect("engine handshake");
            tokio::time::timeout(MOCK_DEADLINE, async {
                while !vllm_server.engine_ready() {
                    assert!(vllm_server.running(), "{:?}", vllm_server.last_error());
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("vLLM servicer ready");
            (
                BasicWorkerBuilder::new(format!("grpc://{}", vllm_server.address())),
                engine,
            )
        } else if mode == Grpc {
            tokenspeed_server = TokenSpeedServicerServer::start(TokenSpeedServicerConfig {
                servicer: ServicerConfig::new("127.0.0.1:0", endpoint("engine"), &handshake),
                model: TokenSpeedModelInfo {
                    model_path: MODEL.into(),
                    served_model_name: MODEL.into(),
                    data_parallel_size: 1,
                    ..Default::default()
                },
            })
            .expect("TokenSpeed servicer");
            let engine = engine.await.expect("scheduler handshake");
            tokio::time::timeout(MOCK_DEADLINE, async {
                while !tokenspeed_server.engine_ready() {
                    assert!(
                        tokenspeed_server.running(),
                        "{:?}",
                        tokenspeed_server.last_error()
                    );
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("TokenSpeed servicer ready");
            (
                BasicWorkerBuilder::new(format!("grpc://{}", tokenspeed_server.address())),
                engine,
            )
        } else {
            let (client, engine) = tokio::join!(
                ZmqEngineClient::connect(
                    &handshake,
                    &input,
                    &output,
                    1,
                    MODEL.to_string(),
                    EosTokenIds::default(),
                    runtime,
                    Duration::from_secs(10)
                ),
                engine
            );
            let worker = BasicWorkerBuilder::new(endpoint("worker"))
                .engine_connection(BackendClient::Zmq(client.expect("ZMQ client")));
            (worker, engine.expect("mock engine"))
        };
        let (mut input, mut output) = engine.split();
        let worker = worker
            .connection_mode(mode)
            .runtime_type(runtime)
            .model(ModelCard::new(MODEL))
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        let ctx = Box::pin(grpc_ctx(RoutingMode::Regular {
            worker_urls: vec![],
        }))
        .await;
        ctx.worker_registry
            .register(Arc::new(worker))
            .expect("worker");
        ctx.tokenizer_registry
            .load(MODEL, MODEL, "test", || async { Ok(letter_tokenizer()) })
            .await
            .expect("tokenizer");
        let router = GrpcRouter::new(&ctx, Mode::Regular).expect("router");
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let answer = async {
            if runtime == Vllm {
                let EngineInbound::Add(request) = input.recv().await.expect("vLLM request") else {
                    panic!("expected a generate request");
                };
                assert_eq!(request.prompt_token_ids.as_deref(), Some(&[1][..]));
                let count = request
                    .sampling_params
                    .expect("sampling parameters")
                    .logprobs;
                assert_eq!(count, Some(limit as i32));
                let filled = match &expected {
                    Responses(ranks) | Chat { ranks, .. } => ranks.len() as u32,
                    Completion(_) => limit,
                };
                let batch = vllm_rows::engine_batch(request.request_id, sample_rank, filled);
                output.send_outputs(&batch).await.expect("vLLM answer");
            } else {
                let frames = input.recv_frames().await.expect("TokenSpeed request");
                let request: TokenizedGenerateReqInput =
                    decode_msgpack(&frames[1]).expect("TokenSpeed payload");
                assert_eq!(request.input_ids, [1]);
                assert!(request.return_logprob);
                assert_eq!(request.sampling_params.max_new_tokens, Some(1));
                let wire_count = if ranked && limit > 0 { 2 } else { 0 };
                assert_eq!(request.top_logprobs_num, wire_count);
                let mut batch = json!([
                    BATCH_TOKEN_ID_OUT_SLIM_TAG,
                    [request.rid],
                    [[100]],
                    ["length"],
                    [1],
                    [1],
                    [0],
                    [[-3.0]],
                    [[100]],
                    0,
                    0,
                    0,
                    4,
                    100
                ]);
                if wire_count > 0 {
                    let columns = if sample_rank == 1 {
                        [json!([[[-3.0, -3.0]]]), json!([[[100, 101]]])]
                    } else {
                        [json!([[[-0.25, -1.5]]]), json!([[[101, 102]]])]
                    };
                    batch.as_array_mut().expect("batch").extend(columns);
                }
                output
                    .send_frames(vec![encode_msgpack(&batch).expect("batch").into()])
                    .await
                    .expect("TokenSpeed answer");
            }
        };
        let response = match &expected {
            Chat { stream, .. } => {
                let request = serde_json::from_value(json!({
                    "model": MODEL, "stream": stream, "max_tokens": 1,
                    "logprobs": true, "top_logprobs": limit,
                    "messages": [{"role": "user", "content": "Hello"}]
                }))
                .expect("a chat with ranked tokens");
                router.route_chat(None, &tenant, Arc::new(request), MODEL)
            }
            Responses(_) => {
                let request = serde_json::from_value(json!({
                    "model": MODEL, "input": "Hello", "store": false, "max_output_tokens": 1,
                    "include": ["message.output_text.logprobs"], "top_logprobs": limit
                }))
                .expect("a request for ranked tokens");
                router.route_responses(None, &tenant, request, MODEL)
            }
            Completion(_) => {
                let request = serde_json::from_value(json!({
                    "model": MODEL, "prompt": "Hello", "logprobs": limit, "max_tokens": 1
                }))
                .expect("a completion with ranked tokens");
                router.route_completion(None, &tenant, request, MODEL)
            }
        };
        let read = async {
            let response = response.await;
            let status = response.status();
            let bytes = to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("response");
            (status, bytes)
        };
        tokio::pin!(read);
        let (status, bytes) = tokio::select! {
            () = answer => read.await,
            early = &mut read => early,
        };
        assert!(
            status.is_success(),
            "{mode:?} {runtime:?} ranked={ranked} limit={limit} {status} {bytes:?}"
        );
        let body: serde_json::Value = match &expected {
            Chat { stream: true, .. } => vllm_rows::scored_chunk(&bytes),
            _ => serde_json::from_slice(&bytes).expect("response body"),
        };
        let (row, expected) = match expected {
            Completion(map) => {
                let choice = &body["choices"][0];
                assert_eq!(choice["text"], "a", "{body}");
                assert_eq!(choice["logprobs"]["top_logprobs"], json!([map]), "{body}");
                continue;
            }
            Chat { ranks, .. } => {
                let rows = body["choices"][0]["logprobs"]["content"]
                    .as_array()
                    .expect("chat scores");
                assert_eq!(rows.len(), 1, "{body}");
                (&rows[0], ranks)
            }
            Responses(tokens) => {
                let part = &body["output"][0]["content"][0];
                assert_eq!(part["text"], "a", "{body}");
                (&part["logprobs"][0], tokens)
            }
        };
        assert_eq!(row["token"], "a", "{body}");
        let sample = if runtime == Vllm {
            -(sample_rank as f32)
        } else {
            -3.0
        };
        assert_eq!(row["logprob"], sample);
        let candidates = row["top_logprobs"].as_array().expect("ranked tokens");
        assert_eq!(
            candidates.len(),
            expected.len(),
            "{mode:?} {runtime:?} {row}"
        );
        for (index, (entry, byte)) in candidates.iter().zip(expected.bytes()).enumerate() {
            let score = match runtime {
                Vllm => -((index + 1) as f32),
                _ if byte == b'a' => sample,
                _ => -0.25,
            };
            assert_eq!(
                entry,
                &json!({"token": char::from(byte), "logprob": score, "bytes": [byte]})
            );
        }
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
    rank_tokenizer_with_skip(ranks, ranks.len() as u32)
}

fn rank_tokenizer_with_skip(ranks: &[&[u8]], skipped: u32) -> Arc<dyn TokenizerTrait> {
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
    let config = json!({
        "added_tokens_decoder": {
            (skipped.to_string()): {"content": "<|skip|>", "special": true}
        }
    });
    std::fs::write(dir.path().join("tokenizer_config.json"), config.to_string())
        .expect("write special token");
    Arc::new(TiktokenTokenizer::from_file(&file).expect("byte tokenizer"))
}

#[test]
fn a_byte_vocabulary_gives_each_rank_its_own_bytes() {
    let ranks: &[&[u8]] = &[b"a", b"\xff", b"\xa9\xc3"];
    let dense = rank_tokenizer(ranks);
    let sparse = rank_tokenizer_with_skip(ranks, 100_000_000);
    for (tokenizer, skipped) in [(dense, 3), (sparse, 100_000_000)] {
        for (id, &bytes) in ranks.iter().enumerate() {
            assert_eq!(tokenizer.token_bytes(id as u32).as_deref(), Some(bytes));
        }
        assert_eq!(tokenizer.id_to_token(1), None, "not text");
        assert_eq!(tokenizer.token_bytes(skipped), None, "a special token");
    }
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
        b"\xa9\xef\xbf\xbdz",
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
        (vec![0, skipped, 16], "é�z"),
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
    let (request, spec) = scoring_request(0);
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
        b"a\xff",
        b"\xc0",
    ];
    let dense = rank_tokenizer(ranks);
    let sparse = rank_tokenizer_with_skip(ranks, 100_000_000);
    assert!(dense.incremental_decoder(false).is_some());
    assert!(sparse.incremental_decoder(false).is_none());
    let (request, spec) = scoring_request(2);
    for tokenizer in [dense, sparse] {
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
                assert_eq!(candidates.len(), 2, "rank {id}");
                assert_eq!(candidates[0]["bytes"], json!(bytes), "rank {id}");
                assert_eq!(
                    candidates[0]["token"],
                    String::from_utf8_lossy(bytes).as_ref()
                );
                assert_eq!(candidates[0]["logprob"], -0.5);
            }
        }
    }
}

#[tokio::test]
async fn a_continuation_rank_keeps_its_bytes_even_when_the_lead_is_far_away() {
    let (request, spec) = scoring_request(1);
    let padding: Vec<_> = (0..256).map(|id| format!("pad{id}")).collect();
    let mut ranks: Vec<&[u8]> = vec![b"a", b"\xa9"];
    ranks.extend(padding.iter().map(String::as_bytes));
    ranks.push(b"\xc3");
    let choice = choice_with_alternative(&spec, rank_tokenizer(&ranks), vec![0], "length", 1)
        .await
        .expect("a known continuation");
    let output = scored_output(choice, &request);
    let candidates = &output[0]["content"][0]["logprobs"][0]["top_logprobs"];
    assert_eq!(
        candidates,
        &json!([{"token": "�", "bytes": [169], "logprob": -0.5}])
    );
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_unknown_candidate_leaves_the_answer_and_other_scores_intact() {
    let ranks = rank_tokenizer(&[b"Hello", b" world"]);
    let sparse = rank_tokenizer_with_skip(&[b"Hello", b" world"], 100_000_000);
    let words = hf_tokenizer(
        json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        json!({"Hello": 0, "world": 1, "[UNK]": 2}),
    );
    let mut warnings = 0;
    for (include, count) in [(false, 1), (true, 0), (true, 1), (true, 2)] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model", "input": "hello", "top_logprobs": count,
            "include": include.then_some(["message.output_text.logprobs"])
        }))
        .expect("a request for scores");
        let spec = ChatResponseSpec::from(&responses_to_chat(&request).expect("a chat request"));
        for tokenizer in [&ranks, &sparse, &words] {
            let choice = choice_with_alternative(&spec, tokenizer.clone(), vec![0, 1], "stop", 42)
                .await
                .expect("an unknown candidate cannot fail the turn");
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], "Hello world");
            warnings += usize::from(include && count > 0);
            logs_assert(|lines| {
                log_count(
                    lines,
                    &["WARN", "request_id=\"req\"", "token_id=42"],
                    warnings,
                )
            });
            if !include {
                assert!(part.get("logprobs").is_none());
                continue;
            }
            let rows = part["logprobs"].as_array().expect("both samples scored");
            assert_eq!(rows.len(), 2);
            for (index, row) in rows.iter().enumerate() {
                assert_eq!(row["logprob"], -((index + 1) as f64));
                let candidates = &row["top_logprobs"];
                if count == 2 {
                    assert_eq!(candidates.as_array().map(Vec::len), Some(1));
                    assert_eq!(candidates[0]["bytes"], row["bytes"]);
                } else {
                    assert_eq!(candidates, &json!([]));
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

struct Counted {
    inner: Arc<dyn TokenizerTrait>,
    decoded: AtomicUsize,
    panic_outside: Option<ThreadId>,
}

impl Encoder for Counted {
    fn encode(&self, input: &str, special: bool) -> anyhow::Result<Encoding> {
        self.inner.encode(input, special)
    }

    fn encode_batch(&self, inputs: &[&str], special: bool) -> anyhow::Result<Vec<Encoding>> {
        self.inner.encode_batch(inputs, special)
    }
}

impl Decoder for Counted {
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        self.inner.token_bytes(id)
    }

    fn uses_byte_fallback(&self) -> bool {
        self.inner.uses_byte_fallback()
    }

    fn decode(&self, ids: &[u32], skip: bool) -> anyhow::Result<String> {
        self.decoded.fetch_add(ids.len(), Ordering::Relaxed);
        self.inner.decode(ids, skip)
    }

    fn decode_step(
        &self,
        id: u32,
        ids: &mut Vec<u32>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip: bool,
    ) -> anyhow::Result<Option<String>> {
        self.decoded.fetch_add(ids.len() + 1, Ordering::Relaxed);
        self.inner.decode_step(id, ids, prefix, prefix_index, skip)
    }

    fn finish_decode(
        &self,
        ids: &mut Vec<u32>,
        prefix: &mut String,
        prefix_index: &mut usize,
        skip: bool,
    ) -> anyhow::Result<DecodeStep> {
        self.decoded.fetch_add(ids.len(), Ordering::Relaxed);
        self.inner.finish_decode(ids, prefix, prefix_index, skip)
    }
}

impl TokenizerTrait for Counted {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        self.inner.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    fn as_any(&self) -> &dyn Any {
        assert!(
            self.panic_outside
                .is_none_or(|caller| thread::current().id() == caller),
            "decoder inspection failed"
        );
        self.inner.as_any()
    }
}

#[tokio::test]
async fn aligned_byte_ranks_need_no_decoder_replay() {
    let ranks: &[&[u8]] = &[b"\xc3", b"\xa9", " �".as_bytes()];
    let ids = [0, 1, 2].repeat(64);
    let source = "é �".repeat(64);
    for skip in [3, 100_000_000] {
        let tokenizer = Arc::new(Counted {
            inner: rank_tokenizer_with_skip(ranks, skip),
            decoded: AtomicUsize::new(0),
            panic_outside: None,
        });
        let scorer: Arc<dyn TokenizerTrait> = tokenizer.clone();
        let (_, ends, _) = token_boundaries(&ids, &scorer, true, &source, source.len())
            .await
            .expect("aligned byte ranks");
        assert_eq!(ends[..4], [0, 1, 2, 6]);
        assert_eq!(ends.len(), ids.len() + 1);
        assert_eq!(ends.last(), Some(&source.len()));
        assert_eq!(tokenizer.decoded.load(Ordering::Relaxed), 0);
    }
}

#[tokio::test]
async fn a_panic_while_preparing_decoder_windows_reaches_the_choice_boundary() {
    use crate::routers::grpc::utils::isolation::isolated;

    let tokenizer = Arc::new(Counted {
        inner: hf_tokenizer(
            json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
            json!({"�": 0, "word": 1, "[UNK]": 2}),
        ),
        decoded: AtomicUsize::new(0),
        panic_outside: Some(thread::current().id()),
    });
    let (_, spec) = scoring_request(0);
    let mut ids = vec![0; 64];
    ids.push(1);
    let read = choice_with_alternative(&spec, tokenizer, ids, "length", 0);
    let panic = isolated(read)
        .await
        .expect_err("a tokenizer panic reaches the choice boundary");
    assert_eq!(panic.message(), "decoder inspection failed");
}

#[tokio::test]
async fn skipped_and_delayed_tokens_cost_linear_decode_work_between_visible_words() {
    let wordpiece = |cleanup: bool| {
        hf_tokenizer(
            json!({"type": "WordPiece", "prefix": "##", "cleanup": cleanup}),
            json!({"there": 0, "Hello": 1, "world": 2, "[UNK]": 3, "�": 4, "x�": 5}),
        )
    };
    let fallback = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}),
        json!({" there": 0, "Hello": 1, " world": 2, "[UNK]": 3, " �": 4, " x�": 5}),
    );
    let sentencepiece = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]}),
        json!({"▁there": 0, "Hello": 1, "▁world": 2, "[UNK]": 3, "▁�": 4, "▁x�": 5}),
    );
    let counted = |inner| {
        Arc::new(Counted {
            inner,
            decoded: AtomicUsize::new(0),
            panic_outside: None,
        })
    };
    let tokenizers = [wordpiece(false), wordpiece(true), fallback, sentencepiece].map(counted);
    let rewriting = counted(hf_tokenizer(
        json!({"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Replace", "pattern": {"String": "Hello there"}, "content": "Hi"}
        ]}),
        json!({" there": 0, "Hello": 1, " world": 2, "[UNK]": 3, " �": 4, "</think>": 5}),
    ));
    let sparse = counted(rank_tokenizer_with_skip(
        &[b" there", b"Hello", b" world", b"x", " �".as_bytes()],
        100_000_000,
    ));
    for count in [0, 2] {
        let (request, spec) = scoring_request(count);
        for counted in &tokenizers {
            for (id, held, size) in [
                (6, "", 64),
                (6, "", 1024),
                (4, " �", 64),
                (4, " �", 4096),
                (5, " x�", 1024),
            ] {
                let mut ids = vec![id; size + 2];
                ids[0] = 1;
                ids[size + 1] = 2;
                let choice = raw_bytes::counted_choice(&spec, counted, ids, 0).await;
                let decoded = counted.decoded.swap(0, Ordering::Relaxed);
                let output = scored_output(choice, &request);
                let part = &output[0]["content"][0];
                assert_eq!(part["text"], format!("Hello{} world", held.repeat(size)));
                let rows = part["logprobs"].as_array().expect("visible tokens scored");
                assert_eq!(rows.len(), if held.is_empty() { 2 } else { size + 2 });
                assert_eq!(rows[0]["logprob"], -1.0);
                for (index, row) in rows.iter().enumerate().skip(1) {
                    let last = index + 1 == rows.len();
                    let position = if last { size + 2 } else { index + 1 };
                    assert_eq!(row["logprob"], -(position as f64));
                    assert_eq!(row["token"], if last { " world" } else { held });
                    if count == 2 {
                        assert_eq!(row["top_logprobs"][0]["token"], " there");
                        assert_eq!(row["top_logprobs"][1]["bytes"], row["bytes"]);
                    }
                }
                assert!(
                    decoded <= 16 * (size + 2),
                    "{decoded} IDs decoded for {size} copies of {id}, top_logprobs={count}"
                );
            }
        }
        let mut ids = vec![4; 66];
        ids[0] = 1;
        ids[65] = 2;
        for (tokenizer, first_alternative) in [(&rewriting, "i"), (&sparse, " there")] {
            let choice = raw_bytes::counted_choice(&spec, tokenizer, ids.clone(), 0).await;
            let decoded = tokenizer.decoded.swap(0, Ordering::Relaxed);
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], format!("Hello{} world", " �".repeat(64)));
            assert!(
                decoded <= 16 * ids.len(),
                "{decoded} IDs across a long hold"
            );
            let rows = part["logprobs"].as_array().expect("all 66 tokens scored");
            assert_eq!(rows.len(), ids.len());
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row["logprob"], -((i + 1) as f64));
                if count == 2 {
                    let candidate = if i == 1 { first_alternative } else { " there" };
                    assert_eq!(row["top_logprobs"][0]["token"], candidate, "{i}");
                }
            }
        }

        ids.extend([5, 1]);
        let glm = glm_spec(&responses_to_chat(&request).expect("a chat request"));
        let choice = scored_choice(&glm, rewriting.clone(), ids, "length").await;
        rewriting.decoded.store(0, Ordering::Relaxed);
        let output = scored_output(choice, &request);
        let part = &output[1]["content"][0];
        assert_eq!(part["text"], "Hello");
        assert_eq!(part["logprobs"][0]["logprob"], -68.0);
    }
}

#[tokio::test]
async fn a_rewritten_prefix_scores_only_the_remainder_for_samples_and_alternatives() {
    let tokenizer = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Replace", "pattern": {"String": "regular suffix"}, "content": "X"},
            {"type": "Replace", "pattern": {"String": "regular other"}, "content": "reg!"},
            {"type": "Replace", "pattern": {"String": "regular� suffix"}, "content": "regular�Y"},
            {"type": "Replace", "pattern": {"String": "regular� other"}, "content": "regular�Z"},
            {"type": "Replace", "pattern": {"String": "regular���� suffix"}, "content": "regular����Y"},
            {"type": "Replace", "pattern": {"String": "regular���� other"}, "content": "regular����Z"},
            {"type": "Replace", "pattern": {"String": "regularquiet"}, "content": "reg"},
            {"type": "Replace", "pattern": {"String": "reg suffix"}, "content": "wrong"},
            {"type": "Replace", "pattern": {"String": "start�"}, "content": "Y"}
        ]}),
        json!({" suffix": 0, "regular": 1, " other": 2, "plain": 3, "�": 4,
               "quiet": 5, "[UNK]": 6, "start": 7, "<0xF2>": 8}),
    );
    let (request, spec) = scoring_request(2);
    for (ids, candidate, text, sample, alternative) in [
        (vec![1, 3], 0, "regularplain", "plain", "X"),
        (vec![1, 0], 2, "regularX", "X", "!"),
        (vec![1, 2], 0, "regular!", "!", "X"),
        (vec![1, 9, 0], 2, "regularX", "X", "!"),
        (vec![1, 4, 3], 0, "regular�plain", "plain", "Y"),
        (vec![1, 4, 0], 2, "regular�Y", "Y", "Z"),
        (vec![1, 4, 9, 2], 0, "regular�Z", "Z", "Y"),
        (vec![1, 4, 4, 4, 4, 0], 2, "regular����Y", "Y", "Z"),
        (vec![1, 5, 0], 2, "regular suffix", " suffix", " other"),
        (vec![1, 5, 3], 0, "regularplain", "plain", " suffix"),
        (vec![3, 1, 0], 2, "plainregularX", "X", "!"),
        (vec![1, 0, 3], 0, "regularXplain", "plain", " suffix"),
        (vec![7, 8], 0, "startY", "Y", " suffix"),
        (vec![7, 3], 8, "startplain", "plain", "Y"),
    ] {
        let choice =
            choice_with_alternative(&spec, tokenizer.clone(), ids.clone(), "length", candidate)
                .await
                .expect("a choice after a rewrite");
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], text, "{ids:?}");
        let rows = part["logprobs"].as_array().expect("visible scores");
        assert_eq!(
            rows.len(),
            ids.iter().filter(|&&id| id != 5 && id != 9).count()
        );
        let row = rows.last().expect("last token");
        assert_eq!(row["logprob"], -(ids.len() as f64));
        assert_eq!(row["token"], sample, "{ids:?}");
        assert_eq!(row["bytes"], json!(sample.as_bytes()), "{ids:?}");
        assert_eq!(
            row["top_logprobs"][0],
            json!({"token": alternative, "bytes": alternative.as_bytes(), "logprob": -0.5}),
            "{ids:?}"
        );
        assert_eq!(row["top_logprobs"][1]["bytes"], row["bytes"]);
    }
}

#[tokio::test]
async fn byte_fallback_scores_use_the_decoder_window_at_each_position() {
    let tokenizer = hf_tokenizer(
        json!({"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}),
        json!({"<0x74>": 0, "<0xC3>": 1, "<0xA9>": 2, "<0x78>": 3, "[UNK]": 4,
               "p": 5, "<0xEF>": 6, "<0xBF>": 7, "<0xBD>": 8}),
    );
    let (request, spec) = scoring_request(2);
    let mut replacements = [6, 7, 8].repeat(12);
    replacements.push(0);
    let repeated = format!("{}t", "�".repeat(12));
    for (ids, text) in [
        (vec![1, 2, 0], "ét"),
        (vec![1, 2, 3], "éx"),
        (vec![1, 2, 0, 1, 2, 3], "étéx"),
        (vec![1, 9, 2, 0], "ét"),
        (vec![5, 1, 2, 0], "pét"),
        (replacements, repeated.as_str()),
    ] {
        let choice = scored_choice(&spec, tokenizer.clone(), ids.clone(), "length").await;
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], text, "{ids:?}");
        let rows = part["logprobs"].as_array().expect("all bytes scored");
        assert_eq!(rows.len(), text.len(), "{ids:?}");
        let positions = ids.iter().enumerate().filter(|&(_, &id)| id != 9);
        for ((row, byte), (position, _)) in rows.iter().zip(text.bytes()).zip(positions) {
            assert_eq!(row["logprob"], -((position + 1) as f64));
            assert_eq!(row["bytes"], json!([byte]), "{ids:?}");
            assert_eq!(row["top_logprobs"][0]["bytes"], json!(b"t"), "{ids:?}");
            assert_eq!(row["top_logprobs"][1]["bytes"], json!([byte]), "{ids:?}");
        }
    }
}

#[tokio::test]
async fn sampled_and_alternative_tokens_use_the_same_position_even_when_text_is_delayed() {
    let (request, spec) = scoring_request(2);
    let metaspace = hf_tokenizer(
        json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}),
        json!({"▁hello": 0, "▁": 1, "▁world": 2, "[UNK]": 3}),
    );
    let wordpiece = hf_tokenizer(
        json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
        json!({"hello": 0, "x�": 1, "world": 2, "[UNK]": 3}),
    );
    let ctc = hf_tokenizer(
        json!({
            "type": "CTC", "pad_token": "<pad>", "word_delimiter_token": "|", "cleanup": false
        }),
        json!({"x": 0, "a": 1, "b": 2, "[UNK]": 3}),
    );
    for (tokenizer, ids, expected) in [
        (
            &ctc,
            vec![1, 2, 1],
            vec![(1, "a", "x"), (2, "b", "x"), (3, "a", "x")],
        ),
        (
            &ctc,
            vec![0, 1, 2],
            vec![(1, "x", "x"), (2, "a", ""), (3, "b", "x")],
        ),
        (&ctc, vec![0, 4, 1], vec![(1, "x", "x"), (3, "a", "")]),
        (&metaspace, vec![1, 2], vec![(2, " world", " hello")]),
        (&metaspace, vec![4, 2], vec![(2, "world", "hello")]),
        (&metaspace, vec![1, 4, 2], vec![(3, " world", " hello")]),
        (
            &wordpiece,
            vec![1, 2],
            vec![(1, "x�", "hello"), (2, " world", " hello")],
        ),
        (
            &wordpiece,
            vec![2, 1],
            vec![(1, "world", "hello"), (2, " x�", " hello")],
        ),
        (
            &wordpiece,
            vec![2, 1, 2],
            vec![
                (1, "world", "hello"),
                (2, " x�", " hello"),
                (3, " world", " hello"),
            ],
        ),
    ] {
        let choice = scored_choice(&spec, tokenizer.clone(), ids.clone(), "length").await;
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        let text: String = expected.iter().map(|&(_, token, _)| token).collect();
        assert_eq!(part["text"], text, "{ids:?}");
        let rows = part["logprobs"]
            .as_array()
            .expect("all visible tokens scored");
        assert_eq!(rows.len(), expected.len(), "{ids:?}");
        for (row, (position, token, candidate)) in rows.iter().zip(expected) {
            assert_eq!(row["logprob"], -f64::from(position), "{ids:?}");
            assert_eq!(row["token"], token, "{ids:?}");
            assert_eq!(row["bytes"], json!(token.as_bytes()), "{ids:?}");
            let candidates = &row["top_logprobs"];
            assert_eq!(candidates[0]["token"], candidate, "{ids:?}");
            assert_eq!(
                candidates[0]["bytes"],
                json!(candidate.as_bytes()),
                "{ids:?}"
            );
            assert_eq!(candidates[1]["bytes"], row["bytes"], "{ids:?}");
        }
    }
}

#[tokio::test]
async fn unchosen_tokens_keep_their_bytes_at_the_sampled_position() {
    let (request, spec) = scoring_request(2);
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
    });
    let replacement = "�".as_bytes();
    let before_fallback = |text: &str| {
        json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "<0xc3>"}, "content": text},
            {"type": "ByteFallback"}
        ]})
    };
    for (decoder, piece, expected) in [
        (byte_level.clone(), "Ã", [b"\xc3".as_slice(); 2]),
        (
            json!({"type": "Replace", "pattern": {"String": "Ã"}, "content": "�"}),
            "Ã",
            [replacement; 2],
        ),
        (byte_level.clone(), "ðŁ", [b"\xf0\x9f".as_slice(); 2]),
        (byte_level.clone(), "Ġà", [b" \xe0".as_slice(); 2]),
        (before_fallback("ok�"), "<0xc3>", ["ok�".as_bytes(); 2]),
        (before_fallback("�"), "<0xc3>", [replacement; 2]),
        (before_fallback("ok�"), "<0xC3>", [b"\xc3".as_slice(); 2]),
        (
            json!({"type": "Sequence", "decoders": [
                byte_level, {"type": "Replace", "pattern": {"String": "t"}, "content": "�"}
            ]}),
            "t",
            [replacement; 2],
        ),
        (byte_level, "ï¿½", [replacement; 2]),
        (
            json!({"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]}),
            "<0xC3>",
            [b"\xc3".as_slice(); 2],
        ),
        (
            json!({"type": "Sequence", "decoders": [
                {"type": "ByteFallback"}, {"type": "Fuse"},
                {"type": "Replace", "pattern": {"String": "Hellot"}, "content": "Hello�"}
            ]}),
            "<0x74>",
            [b"t".as_slice(), replacement],
        ),
        (
            json!({"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}),
            "▁world",
            [b"world".as_slice(), b" world".as_slice()],
        ),
        (
            json!({"type": "WordPiece", "prefix": "##", "cleanup": false}),
            "##ing",
            [b"##ing".as_slice(), b"ing".as_slice()],
        ),
    ] {
        let vocab = json!({(piece): 0, "Hello": 1, "[UNK]": 2});
        let choice = scored_choice(&spec, hf_tokenizer(decoder, vocab), vec![1, 1], "stop").await;
        let output = scored_output(choice, &request);
        let rows = &output[0]["content"][0]["logprobs"];
        assert_eq!(rows[0]["bytes"], json!(b"Hello"));
        for (i, bytes) in expected.into_iter().enumerate() {
            let token = String::from_utf8_lossy(bytes);
            assert_eq!(
                rows[i]["top_logprobs"][0],
                json!({"token": token, "bytes": bytes, "logprob": -0.5}),
                "{piece} at {i}"
            );
        }
    }
}

#[tokio::test]
async fn byte_level_chains_keep_the_same_bytes_for_samples_and_alternatives() {
    let (request, spec) = scoring_request(2);
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true
    });
    let chain = json!({"type": "Sequence", "decoders": [byte_level]});
    for decoder in [
        json!({"type": "Sequence", "decoders": [
            byte_level, {"type": "Replace", "pattern": {"String": "t"}, "content": "�"}
        ]}),
        byte_level,
        chain.clone(),
        json!({"type": "Sequence", "decoders": [chain, {"type": "Fuse"}]}),
    ] {
        let tokenizer = hf_tokenizer(decoder, json!({"Ã": 0, "©": 1, "x": 2, "[UNK]": 3}));
        for (ids, text, candidate, expected) in [
            (vec![0, 1], "é", 0, 0xc3),
            (vec![2, 2], "xx", 0, 0xc3),
            (vec![0, 1, 2], "éx", 1, 0xa9),
            (vec![2, 0, 4, 1], "xé", 0, 0xc3),
        ] {
            let choice =
                choice_with_alternative(&spec, tokenizer.clone(), ids, "length", candidate)
                    .await
                    .expect("a scored choice");
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], text, "{output}");
            let rows = part["logprobs"].as_array().expect("every byte has a score");
            assert_eq!(rows.len(), text.len());
            for (row, byte) in rows.iter().zip(text.bytes()) {
                assert_eq!(row["bytes"], json!([byte]));
                assert_eq!(row["top_logprobs"][0]["bytes"], json!([expected]));
                assert_eq!(row["top_logprobs"][1]["bytes"], row["bytes"]);
            }
        }
    }
}

#[tokio::test]
async fn a_replacement_decoder_scores_the_text_it_writes() {
    use llm_tokenizer::CachedTokenizer;

    let (request, spec) = scoring_request(1);
    for (piece, pattern, fallback) in [("Ã", "Ã", false), ("Ã", "Ã", true), ("<0x74>", "t", true)]
    {
        let replace = json!({"type": "Replace", "pattern": {"String": pattern}, "content": "�"});
        let decoder = if fallback {
            json!({"type": "Sequence", "decoders": [
                {"type": "ByteFallback"}, {"type": "Fuse"}, replace
            ]})
        } else {
            replace
        };
        let tokenizer = hf_tokenizer(decoder, json!({(piece): 0, "a": 1, "[UNK]": 2}));
        let cached: Arc<dyn TokenizerTrait> =
            Arc::new(CachedTokenizer::new(tokenizer.clone(), Default::default()));
        for tokenizer in [tokenizer, cached] {
            let choice = scored_choice(&spec, tokenizer, vec![0, 1], "length").await;
            let output = scored_output(choice, &request);
            let part = &output[0]["content"][0];
            assert_eq!(part["text"], "�a", "{piece}");
            let rows = &part["logprobs"];
            assert_eq!(rows[0]["bytes"], json!("�".as_bytes()), "{piece}");
            assert_eq!(rows[1]["bytes"], json!(b"a"));
            assert_eq!(rows[1]["top_logprobs"][0]["bytes"], json!("�".as_bytes()));
        }
    }
}

#[tokio::test]
async fn a_length_cut_may_hide_a_token_but_cannot_score_part_of_one() {
    let (request, spec) = scoring_request(0);
    let byte_level = hf_tokenizer(
        json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true}),
        json!({"[UNK]": 0, "h": 1, "Ġà": 2, "¤": 3, "¾": 4, "Ã": 5, "Ġ": 6, "ï¿½": 7,
               "©ÿa": 8, "©ï¿½a": 9, "à": 10, "ła": 11, "ð": 12, "Łĺa": 13,
               "ï¿": 14, "ł": 15, "ðŁ": 16}),
    );
    let pieces: &[&[u8]] = &[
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
    ];
    let ranks = rank_tokenizer(pieces);
    let sparse = rank_tokenizer_with_skip(pieces, 100_000_000);
    for (ids, text, expected) in [
        (vec![1, 2], "h ", None),
        (vec![1, 2, 3], "h ", None),
        (vec![1, 5], "h", Some(json!([[104]]))),
        (vec![1, 6, 5], "h ", Some(json!([[104], [32]]))),
        (vec![1, 3], "h�", None),
        (vec![5, 8], "é�a", None),
        (vec![10, 11], "�a", None),
        (vec![12, 13], "�a", None),
        (vec![14, 15, 1, 14, 16], "￠h�", None),
        (
            vec![5, 9],
            "é�a",
            Some(json!([[0xc3], [0xa9, 0xef, 0xbf, 0xbd, 97]])),
        ),
        (vec![1, 7], "h�", Some(json!([[104], [0xef, 0xbf, 0xbd]]))),
        (
            vec![1, 7, 5],
            "h�",
            Some(json!([[104], [0xef, 0xbf, 0xbd]])),
        ),
        (
            vec![1, 2, 3, 4],
            "h ा",
            Some(json!([[104], [32, 0xe0], [0xa4], [0xbe]])),
        ),
    ] {
        for (kind, tokenizer) in [
            ("ByteLevel", &byte_level),
            ("tiktoken", &ranks),
            ("sparse", &sparse),
        ] {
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
            assert_eq!(bytes, expected, "{kind} {ids:?}");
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
            json!({"type": "Sequence", "decoders": [
                byte_level, {"type": "Replace", "pattern": {"String": "�"}, "content": "ok�"}
            ]}),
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

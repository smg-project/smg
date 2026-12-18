use std::sync::Arc;

use engine_zmq_client::{
    mock_engine::{default_ready_response, sglang_ready_response, EngineInbound, MockEngine},
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::{
            logprobs::{Logprobs, PositionLogprobs, TokenLogprob},
            output::{EngineCoreOutputs, RequestBatchOutputs},
            request::EngineCoreRequestType,
        },
    },
};
use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};
use openai_protocol::worker::RuntimeType;

use super::*;
use crate::{
    eos::EosTokenIds,
    stops::take_vllm_string_stops,
    test_support::{
        connected_pair, connected_pair_declaring, connected_pair_declaring_in,
        two_logprob_chunks_then_the_complete,
    },
};

fn batch(
    request_id: &str,
    token: u32,
    logprob: Option<f32>,
    finish: Option<EngineCoreFinishReason>,
) -> EngineCoreOutputs {
    let finished = finish.map(|_| BTreeSet::from([request_id.to_string()]));
    let new_logprobs = logprob.map(|lp| Logprobs {
        positions: vec![PositionLogprobs {
            entries: vec![TokenLogprob {
                token_id: token,
                logprob: lp,
                rank: 1,
            }],
        }],
    });
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: request_id.into(),
            new_token_ids: vec![token],
            new_logprobs,
            finish_reason: finish,
            ..Default::default()
        }],
        finished_requests: finished,
        ..Default::default()
    })
}

/// End-to-end over ipc://: the adapter translates a vLLM-proto request to
/// EngineCore, and maps the engine's outputs back to vLLM-proto responses.
#[tokio::test]
async fn generate_e2e_translates_and_streams_vllm_proto() {
    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;

    #[expect(
        clippy::disallowed_methods,
        reason = "engine task ends after responding"
    )]
    let engine_task = tokio::spawn(async move {
        let (mut input, mut output) = engine.split();
        let inbound = input.recv().await.unwrap();
        let request = match inbound {
            EngineInbound::Add(request) => request,
            other => panic!("expected Add, got {other:?}"),
        };
        assert_eq!(request.request_id, "r1");
        assert_eq!(
            request
                .reasoning_parser_kwargs
                .as_ref()
                .unwrap()
                .chat_template_kwargs["thinking_mode"],
            "enabled"
        );
        assert_eq!(request.prompt_token_ids, Some(vec![1, 2, 3]));
        assert_eq!(request.sampling_params.as_ref().unwrap().max_tokens, 2);
        output
            .send_outputs(&batch("r1", 10, Some(-0.5), None))
            .await
            .unwrap();
        output
            .send_outputs(&batch(
                "r1",
                11,
                Some(-1.25),
                Some(EngineCoreFinishReason::Length),
            ))
            .await
            .unwrap();
        // Keep the peer alive until the frontend has consumed the replies.
        (input, output)
    });

    let req = vllm::GenerateRequest {
        request_id: "r1".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(2),
            logprobs: Some(1),
            ..Default::default()
        }),
        chat_template_kwargs_json: Some(r#"{"thinking_mode":"enabled"}"#.into()),
        stream: true,
        ..Default::default()
    };
    let mut stream = client.generate_vllm(req).await.expect("generate");

    two_logprob_chunks_then_the_complete(&mut stream).await;

    engine_task.await.unwrap();
}

#[test]
fn output_logprobs_keep_each_returned_rank_once() {
    // (requested ranks, the sample's rank, ranks the engine filled)
    for (count, sample_rank, filled) in [
        (0, 1, 0),
        (1, 1, 1),
        (1, 5, 1),
        (5, 3, 5),
        (5, 5, 5),
        (5, 6, 5),
        (20, 21, 20),
        (2, 1, 1),
        (5, 2, 3),
        (3, 4, 2),
    ] {
        let entries: Vec<_> = std::iter::once(sample_rank)
            .chain(1..=filled)
            .map(|rank| TokenLogprob {
                token_id: rank * 10,
                logprob: -(rank as f32),
                rank,
            })
            .collect();
        let row = shape_output_top_logprobs(&entries, count as usize);
        let ranks: Vec<_> = (1..=filled).collect();
        assert_eq!(
            row.token_ids,
            ranks.iter().map(|rank| rank * 10).collect::<Vec<_>>(),
            "count={count}, sample={sample_rank}, filled={filled}"
        );
        assert_eq!(
            row.values,
            ranks.iter().map(|&rank| -(rank as f32)).collect::<Vec<_>>()
        );
    }
}

#[tokio::test]
async fn generate_keeps_all_requested_logprobs_beside_an_outside_sample() {
    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;

    // EngineCore sends the sample before the ranks. The response has separate columns.
    let position = PositionLogprobs {
        entries: vec![
            TokenLogprob {
                token_id: 10,
                logprob: -0.5,
                rank: 5,
            },
            TokenLogprob {
                token_id: 20,
                logprob: -0.1,
                rank: 1,
            },
            TokenLogprob {
                token_id: 30,
                logprob: -0.3,
                rank: 2,
            },
        ],
    };
    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "r1".into(),
            new_token_ids: vec![10],
            new_logprobs: Some(Logprobs {
                positions: vec![position],
            }),
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        }],
        finished_requests: Some(BTreeSet::from(["r1".to_string()])),
        ..Default::default()
    });

    #[expect(
        clippy::disallowed_methods,
        reason = "engine task ends after responding"
    )]
    let engine_task = tokio::spawn(async move {
        let (mut input, mut output) = engine.split();
        let inbound = input.recv().await.unwrap();
        let request = match inbound {
            EngineInbound::Add(request) => request,
            other => panic!("expected Add, got {other:?}"),
        };
        assert_eq!(request.sampling_params.as_ref().unwrap().logprobs, Some(2));
        output.send_outputs(&outputs).await.unwrap();
        // Keep the peer alive until the frontend has consumed the replies.
        (input, output)
    });

    let req = vllm::GenerateRequest {
        request_id: "r1".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(1),
            logprobs: Some(2),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };
    let mut stream = client.generate_vllm(req).await.expect("generate");

    let expected_top = vec![vllm::TopLogProbs {
        values: vec![-0.1, -0.3],
        token_ids: vec![20, 30],
    }];

    // The finish tick carried a token, so the delta streams as a chunk.
    let chunk = stream.next().await.expect("chunk item").expect("chunk ok");
    match chunk.response {
        Some(vllm::generate_response::Response::Chunk(chunk)) => {
            let logprobs = chunk.output_logprobs.expect("chunk logprobs");
            assert_eq!(logprobs.token_logprobs, vec![-0.5]);
            assert_eq!(logprobs.token_ids, vec![10]);
            assert_eq!(logprobs.top_logprobs, expected_top);
        }
        other => panic!("expected chunk, got {other:?}"),
    }
    let complete = stream
        .next()
        .await
        .expect("complete item")
        .expect("complete ok");
    match complete.response {
        Some(vllm::generate_response::Response::Complete(complete)) => {
            let logprobs = complete.output_logprobs.expect("complete logprobs");
            assert_eq!(logprobs.token_logprobs, vec![-0.5]);
            assert_eq!(logprobs.token_ids, vec![10]);
            assert_eq!(logprobs.top_logprobs, expected_top);
        }
        other => panic!("expected complete, got {other:?}"),
    }
    assert!(stream.next().await.is_none());

    engine_task.await.unwrap();
}

/// Prompt logprobs end to end: the request carries `prompt_logprobs` to the
/// engine, and the engine's prompt tensors come back as `input_logprobs` on
/// the first token-bearing chunk (once) and on the terminal `Complete`.
#[tokio::test]
async fn generate_streams_prompt_logprobs() {
    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;

    // Prompt position for input token 2 (the engine scores every prompt
    // token but the first), with one ranked candidate behind it.
    let prompt_tensors = Logprobs {
        positions: vec![PositionLogprobs {
            entries: vec![
                TokenLogprob {
                    token_id: 2,
                    logprob: -0.5,
                    rank: 3,
                },
                TokenLogprob {
                    token_id: 20,
                    logprob: -0.1,
                    rank: 1,
                },
            ],
        }],
    };
    let prefill = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "r1".into(),
            new_token_ids: vec![10],
            new_prompt_logprobs_tensors: Some(prompt_tensors),
            ..Default::default()
        }],
        ..Default::default()
    });
    let decode = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "r1".into(),
            new_token_ids: vec![11],
            finish_reason: Some(EngineCoreFinishReason::Length),
            ..Default::default()
        }],
        finished_requests: Some(BTreeSet::from(["r1".to_string()])),
        ..Default::default()
    });

    #[expect(
        clippy::disallowed_methods,
        reason = "engine task ends after responding"
    )]
    let engine_task = tokio::spawn(async move {
        let (mut input, mut output) = engine.split();
        let inbound = input.recv().await.unwrap();
        let request = match inbound {
            EngineInbound::Add(request) => request,
            other => panic!("expected Add, got {other:?}"),
        };
        assert_eq!(
            request.sampling_params.as_ref().unwrap().prompt_logprobs,
            Some(1),
            "prompt_logprobs reaches the engine"
        );
        output.send_outputs(&prefill).await.unwrap();
        output.send_outputs(&decode).await.unwrap();
        // Keep the peer alive until the frontend has consumed the replies.
        (input, output)
    });

    let req = vllm::GenerateRequest {
        request_id: "r1".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(2),
            prompt_logprobs: Some(1),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };
    let mut stream = client.generate_vllm(req).await.expect("generate");

    // Prompt token 1 leads with a null logprob (nothing precedes it); the
    // requested count of 1 keeps the prompt token's own ranked entry.
    let expect_input_logprobs = |logprobs: Option<vllm::InputLogProbs>, whose: &str| {
        let logprobs = logprobs.unwrap_or_else(|| panic!("{whose} input logprobs"));
        assert_eq!(logprobs.token_ids, vec![1, 2]);
        assert_eq!(
            logprobs.token_logprobs,
            vec![
                vllm::InputTokenLogProb { value: None },
                vllm::InputTokenLogProb { value: Some(-0.5) },
            ]
        );
        assert_eq!(
            logprobs.top_logprobs,
            vec![
                vllm::TopLogProbs::default(),
                vllm::TopLogProbs {
                    values: vec![-0.5],
                    token_ids: vec![2],
                },
            ]
        );
    };

    let first = stream.next().await.expect("chunk item").expect("chunk ok");
    match first.response {
        Some(vllm::generate_response::Response::Chunk(chunk)) => {
            expect_input_logprobs(chunk.input_logprobs, "first chunk");
        }
        other => panic!("expected chunk, got {other:?}"),
    }
    // The finish tick carried a token, so its delta streams as a chunk
    // first — without repeating the prompt logprobs.
    let second = stream.next().await.expect("chunk item").expect("chunk ok");
    match second.response {
        Some(vllm::generate_response::Response::Chunk(chunk)) => {
            assert!(
                chunk.input_logprobs.is_none(),
                "prompt logprobs ride the first chunk only"
            );
        }
        other => panic!("expected chunk, got {other:?}"),
    }
    let complete = stream
        .next()
        .await
        .expect("complete item")
        .expect("complete ok");
    match complete.response {
        Some(vllm::generate_response::Response::Complete(complete)) => {
            expect_input_logprobs(complete.input_logprobs, "complete");
        }
        other => panic!("expected complete, got {other:?}"),
    }

    engine_task.await.unwrap();
}

#[test]
fn finish_reasons_map_to_vllm_strings() {
    assert_eq!(finish_reason_str(EngineCoreFinishReason::Length), "length");
    assert_eq!(
        finish_reason_str(EngineCoreFinishReason::Repetition),
        "stop"
    );
    assert_eq!(finish_reason_str(EngineCoreFinishReason::Abort), "abort");
}

fn tokenized_req(sampling: vllm::SamplingParams) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: "r1".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(sampling),
        stream: true,
        ..Default::default()
    }
}

/// A grammar the gateway led for a first-token start reaches the engine
/// with `reasoning_ended = true`, the gate behind its reasoning parser
/// taken as passed; a grammar the gateway did not shape, and a request
/// that constrains nothing, say nothing of it.
#[test]
fn a_grammar_led_for_the_first_token_starts_there_whatever_the_engines_parser() {
    let translated = |sampling| {
        translate_request(
            tokenized_req(sampling),
            4096,
            ModelDtype::BFloat16,
            &EosTokenIds::default(),
        )
        .expect("translated")
    };
    let led = translated(vllm::SamplingParams {
        constraint: Some(vllm::sampling_params::Constraint::JsonObject(true)),
        grammar_from_first_token: true,
        ..Default::default()
    });
    assert_eq!(led.reasoning_ended, Some(true));
    let unshaped = translated(vllm::SamplingParams {
        constraint: Some(vllm::sampling_params::Constraint::JsonObject(true)),
        ..Default::default()
    });
    assert_eq!(unshaped.reasoning_ended, None);
    let free = translated(vllm::SamplingParams {
        grammar_from_first_token: true,
        ..Default::default()
    });
    assert_eq!(free.reasoning_ended, None, "no grammar, nothing to start");
}

#[test]
fn vllm_forwards_prompt_logprobs() {
    // Prompt logprobs ride the wire sampling params verbatim.
    let request = translate_request(
        tokenized_req(vllm::SamplingParams {
            prompt_logprobs: Some(2),
            ..Default::default()
        }),
        4096,
        ModelDtype::BFloat16,
        &EosTokenIds::default(),
    )
    .expect("translated");
    assert_eq!(
        request.sampling_params.as_ref().unwrap().prompt_logprobs,
        Some(2)
    );
}

#[test]
fn kv_transfer_params_prefer_json_then_the_legacy_pair() {
    let mut req = tokenized_req(vllm::SamplingParams::default());
    assert_eq!(kv_transfer_params(&req).unwrap(), None);

    req.kv_transfer_params = Some(vllm::KvTransferParams {
        remote_host: "10.0.0.1".to_string(),
        remote_port: 5600,
    });
    assert_eq!(
        kv_transfer_params(&req).unwrap(),
        Some(serde_json::json!({"remote_host": "10.0.0.1", "remote_port": 5600}))
    );
    // The JSON field wins over the legacy pair.
    req.kv_transfer_params_json = Some(r#"{"do_remote_decode":true}"#.to_string());
    assert_eq!(
        kv_transfer_params(&req).unwrap(),
        Some(serde_json::json!({"do_remote_decode": true}))
    );
    // Malformed params are the caller's error, as on the Python servicer.
    req.kv_transfer_params_json = Some("[1]".to_string());
    assert!(kv_transfer_params(&req)
        .unwrap_err()
        .contains("JSON object"));
    req.kv_transfer_params_json = Some("{".to_string());
    assert!(kv_transfer_params(&req).unwrap_err().contains("invalid"));
    req.kv_transfer_params_json = None;
    req.kv_transfer_params = Some(vllm::KvTransferParams {
        remote_host: String::new(),
        remote_port: 5600,
    });
    assert!(kv_transfer_params(&req)
        .unwrap_err()
        .contains("remote_host"));
}

/// Out-of-vocab ids fault the GPU (a `logit_bias` key of 999999999 indexes
/// past the logits tensor and raises a CUDA illegal-address error on the
/// rank), so they are refused with vLLM's own messages; in-vocab ids pass.
#[test]
fn out_of_vocab_token_ids_are_refused() {
    const VOCAB: u32 = 1000;
    let check = |req: &vllm::GenerateRequest| {
        validate_token_ids(req, &[], VocabBounds::new(VOCAB, None), None)
    };
    let ok = tokenized_req(vllm::SamplingParams {
        stop_token_ids: vec![0, 999],
        logit_bias: [(0, 1.0), (999, -5.0)].into_iter().collect(),
        ..Default::default()
    });
    assert_eq!(check(&ok), Ok(()));

    let bias = tokenized_req(vllm::SamplingParams {
        logit_bias: [(5, 1.0), (999_999_999, 5.0)].into_iter().collect(),
        ..Default::default()
    });
    let error = check(&bias).unwrap_err();
    assert!(error.contains("[999999999] in logit_bias"), "{error}");
    assert!(error.contains("Vocabulary size: 1000"), "{error}");

    let negative = tokenized_req(vllm::SamplingParams {
        logit_bias: [(-1, 1.0)].into_iter().collect(),
        ..Default::default()
    });
    assert!(check(&negative).unwrap_err().contains("[-1] in logit_bias"));

    let stop = tokenized_req(vllm::SamplingParams {
        stop_token_ids: vec![1000, 7, 1000],
        ..Default::default()
    });
    assert!(check(&stop)
        .unwrap_err()
        .contains("[1000] in stop_token_ids"));

    let mut prompt = tokenized_req(vllm::SamplingParams::default());
    if let Some(vllm::generate_request::Input::Tokenized(t)) = prompt.input.as_mut() {
        t.input_ids = vec![1, 4000, 2];
    }
    assert_eq!(
        check(&prompt).unwrap_err(),
        "Token id 4000 is out of vocabulary"
    );
    assert_eq!(validate_prompt_ids(&[0, 999], &[], VOCAB, VOCAB), Ok(()));
    assert_eq!(validate_prompt_ids(&[], &[], VOCAB, VOCAB), Ok(()));
}

/// The outer bound is the larger of the model's vocabulary and the
/// tokenizer's (its largest id plus one); an unknown tokenizer leaves the
/// model's.
#[test]
fn the_outer_bound_is_the_larger_vocabulary() {
    assert_eq!(
        VocabBounds::new(1000, Some(1004)),
        VocabBounds {
            model: 1000,
            outer: 1005
        }
    );
    assert_eq!(VocabBounds::new(1000, Some(500)).outer, 1000);
    assert_eq!(VocabBounds::new(1000, None).outer, 1000);
    assert_eq!(VocabBounds::new(1000, Some(u32::MAX)).outer, u32::MAX);
}

/// Embed-position runs from `(start, end)` pairs.
fn runs(pairs: &[(usize, usize)]) -> Vec<Range<usize>> {
    pairs.iter().map(|&(start, end)| start..end).collect()
}

/// A request whose prompt is `prompt` with one image batch: an item over
/// `placeholder` (offset, length), its pixels inline, and `im_token_id` the
/// placeholder token.
fn image_req(
    prompt: Vec<u32>,
    placeholder: (u32, u32),
    im_token_id: Option<u32>,
) -> vllm::GenerateRequest {
    let mut req = tokenized_req(vllm::SamplingParams::default());
    if let Some(vllm::generate_request::Input::Tokenized(t)) = req.input.as_mut() {
        t.input_ids = prompt;
    }
    req.mm_inputs = Some(vllm::MultimodalInputs {
        pixel_values: Some(vllm::TensorData {
            shape: vec![1, 4],
            dtype: "float32".to_string(),
            payload: Some(vllm::tensor_data::Payload::Inline(
                [0.0f32, 1.0, 2.0, 3.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
                    .into(),
            )),
        }),
        im_token_id,
        mm_placeholders: vec![vllm::PlaceholderRange {
            offset: placeholder.0,
            length: placeholder.1,
        }],
        mm_hashes: vec!["h0".to_string()],
        batched_keys: vec!["pixel_values".to_string()],
        modality: smg_grpc_client::common_proto::Modality::Image as i32,
        ..Default::default()
    });
    req
}

/// The prompt-id bound is per position: a placeholder id past the model's
/// vocabulary (some multimodal models' image token is) passes where the
/// image's embedding replaces it, up to the tokenizer's bound, and the same
/// id at a text position, or at a structural position inside the placeholder
/// range that `is_embed` leaves to the table, is refused.
#[test]
fn an_out_of_vocab_id_passes_at_an_image_position_only() {
    // The model's 1000 rows; the tokenizer's ids reach 1000, the image token.
    let check_within = |mut req: vllm::GenerateRequest, bounds| {
        let media = translate_media(&mut req, ModelDtype::BFloat16).expect("translated");
        validate_token_ids(&req, &media.embed_positions, bounds, None)
            .map(|()| media.embed_positions)
    };
    let check = |req| check_within(req, VocabBounds::new(1000, Some(1000)));

    // The image token 1000 at the image's positions 1..4.
    let accepted = check(image_req(vec![5, 1000, 1000, 1000, 6], (1, 3), Some(1000)));
    assert_eq!(accepted, Ok(runs(&[(1, 4)])));
    // No `im_token_id`: the whole range takes the embedding.
    let accepted = check(image_req(vec![5, 1000, 1000, 1000, 6], (1, 3), None));
    assert_eq!(accepted, Ok(runs(&[(1, 4)])));

    // The same id at text position 0.
    assert_eq!(
        check(image_req(
            vec![1000, 1000, 1000, 1000, 6],
            (1, 3),
            Some(1000)
        )),
        Err("Token id 1000 is out of vocabulary".to_string())
    );
    // At text position 4, past the range.
    assert_eq!(
        check(image_req(
            vec![5, 1000, 1000, 1000, 1000],
            (1, 3),
            Some(1000)
        )),
        Err("Token id 1000 is out of vocabulary".to_string())
    );
    // Inside the range but not the image token: the table embeds it, so it
    // keeps the model's bound even where the tokenizer's ids reach it.
    assert_eq!(
        check_within(
            image_req(vec![5, 1000, 1001, 1000, 6], (1, 3), Some(1000)),
            VocabBounds::new(1000, Some(1001))
        ),
        Err("Token id 1001 is out of vocabulary".to_string())
    );
    // An image position is held to the tokenizer's bound: a caller naming
    // an id past it as the image token is refused there too.
    assert_eq!(
        check(image_req(
            vec![5, 999_999_999, 999_999_999, 6],
            (1, 2),
            Some(999_999_999)
        )),
        Err("Token id 999999999 is out of vocabulary".to_string())
    );
    // Without a known tokenizer the outer bound is the model's.
    let mut req = image_req(vec![5, 1000, 1000, 6], (1, 2), Some(1000));
    let media = translate_media(&mut req, ModelDtype::BFloat16).expect("translated");
    assert_eq!(
        validate_token_ids(
            &req,
            &media.embed_positions,
            VocabBounds::new(1000, None),
            None
        ),
        Err("Token id 1000 is out of vocabulary".to_string())
    );
    // `prompt_logprobs` scores each prompt id after the first against the
    // model's logits, the image's own included.
    let scored = |prompt: Vec<u32>, placeholder| {
        let mut req = image_req(prompt, placeholder, Some(1000));
        req.sampling_params = Some(vllm::SamplingParams {
            prompt_logprobs: Some(0),
            ..Default::default()
        });
        req
    };
    assert_eq!(
        check(scored(vec![5, 1000, 1000, 6], (1, 2))),
        Err(
            "prompt_logprobs cannot score token id 1000: it lies past the model's \
             vocabulary (size 1000)"
                .to_string()
        )
    );
    // The first position is never a target.
    assert_eq!(check(scored(vec![1000, 5, 6], (0, 1))), Ok(runs(&[(0, 1)])));
    // And a text-only request gets no exemption at all.
    let mut text = tokenized_req(vllm::SamplingParams::default());
    if let Some(vllm::generate_request::Input::Tokenized(t)) = text.input.as_mut() {
        t.input_ids = vec![5, 1000, 6];
    }
    assert_eq!(
        check(text),
        Err("Token id 1000 is out of vocabulary".to_string())
    );

    // Outside a PD decode side, a tensor-less identity batch sends the engine
    // no feature, so its placeholders stay text positions, bounded like any:
    // alone (a caller naming any id its `im_token_id`), under a prefill
    // side's KV params, or beside a batch that does carry an image.
    let identity = |prompt: Vec<u32>, placeholder, im_token_id| {
        let mut req = image_req(prompt, placeholder, im_token_id);
        if let Some(mm) = req.mm_inputs.as_mut() {
            mm.pixel_values = None;
            mm.batched_keys.clear();
        }
        req
    };
    let spoof = identity(vec![5, 999_999_999, 6], (1, 1), Some(999_999_999));
    assert_eq!(
        check(spoof),
        Err("Token id 999999999 is out of vocabulary".to_string())
    );
    let mut prefill_side = identity(vec![5, 1000, 1000, 1000, 6], (1, 3), Some(1000));
    prefill_side.kv_transfer_params_json =
        Some(r#"{"do_remote_decode": true, "do_remote_prefill": false}"#.to_string());
    assert_eq!(
        check(prefill_side),
        Err("Token id 1000 is out of vocabulary".to_string())
    );
    let mut mixed = image_req(vec![5, 1000, 1000, 1000, 6, 1000, 7], (1, 3), Some(1000));
    mixed.extra_mm_inputs = identity(vec![], (5, 1), Some(1000))
        .mm_inputs
        .into_iter()
        .collect();
    assert_eq!(
        check(mixed),
        Err("Token id 1000 is out of vocabulary".to_string())
    );
    // The image's own positions still pass in that mix.
    let mut mixed = image_req(vec![5, 1000, 1000, 1000, 6, 8, 7], (1, 3), Some(1000));
    mixed.extra_mm_inputs = identity(vec![], (5, 1), Some(1000))
        .mm_inputs
        .into_iter()
        .collect();
    assert_eq!(check(mixed), Ok(runs(&[(1, 4)])));
}

/// The decode side of a PD pair (`do_remote_prefill = true`) gets the
/// prefill side's expanded prompt, its image-token run included, with the
/// media stripped (the KV it pulls supplies those positions): on an engine
/// whose connector pulls on the claim, its prompt is held to the tokenizer's
/// bound at every position but its local tail (computed on this engine, so
/// held to the model's), and its `stop_token_ids` and `logit_bias` to the
/// model's. The same prompt without the decode-side params, at `n > 1`,
/// asking `prompt_logprobs`, on an engine that does not pull on the claim,
/// or with an unknown tail is refused.
#[test]
fn a_pd_decode_side_is_held_to_the_outer_bound() {
    let bounds = VocabBounds::new(1000, Some(1000));
    let check_on = |mut req: vllm::GenerateRequest, tail: Option<usize>| {
        let media = translate_media(&mut req, ModelDtype::BFloat16).expect("translated");
        let tail = tail.and_then(NonZeroUsize::new);
        validate_token_ids(&req, &media.embed_positions, bounds, tail)
    };
    let check = |req| check_on(req, Some(1));
    // The gateway's language-model-only decode leg: the expanded ids, the
    // per-image hashes only, the KV handoff.
    let decode = |sampling: vllm::SamplingParams, params: Option<&str>| {
        let mut req = tokenized_req(sampling);
        if let Some(vllm::generate_request::Input::Tokenized(t)) = req.input.as_mut() {
            t.input_ids = vec![5, 1000, 1000, 1000, 6];
        }
        req.mm_inputs = Some(vllm::MultimodalInputs {
            mm_hashes: vec!["h0".to_string()],
            modality: smg_grpc_client::common_proto::Modality::Image as i32,
            ..Default::default()
        });
        req.kv_transfer_params_json = params.map(str::to_string);
        req
    };
    const DECODE: Option<&str> = Some(r#"{"do_remote_prefill": true, "do_remote_decode": false}"#);
    let refused = Err("Token id 1000 is out of vocabulary".to_string());

    assert_eq!(
        check(decode(vllm::SamplingParams::default(), DECODE)),
        Ok(())
    );
    // Without media at all, as well.
    let mut bare = decode(vllm::SamplingParams::default(), DECODE);
    bare.mm_inputs = None;
    assert_eq!(check(bare), Ok(()));
    assert!(consumes_remote_prefill(&decode(
        vllm::SamplingParams::default(),
        DECODE
    )));
    // An id past the tokenizer's ids too is refused there.
    let mut forged = decode(vllm::SamplingParams::default(), DECODE);
    if let Some(vllm::generate_request::Input::Tokenized(t)) = forged.input.as_mut() {
        t.input_ids = vec![5, 999_999_999, 6];
    }
    assert_eq!(
        check(forged),
        Err("Token id 999999999 is out of vocabulary".to_string())
    );

    // A forged claim on an engine with no KV connector changes nothing, nor
    // does a claim on one whose local tail is unknown.
    assert_eq!(
        check_on(decode(vllm::SamplingParams::default(), DECODE), None),
        refused
    );

    // The last prompt token is computed on the decode side whether the KV
    // is pulled or not, so it keeps the model's bound: at the end of a
    // longer prompt, and as a prompt's only token.
    for input_ids in [vec![5, 1000, 1000, 1000], vec![1000]] {
        let mut tail = decode(vllm::SamplingParams::default(), DECODE);
        if let Some(vllm::generate_request::Input::Tokenized(t)) = tail.input.as_mut() {
            t.input_ids = input_ids.clone();
        }
        assert_eq!(check(tail), refused, "{input_ids:?}");
    }
    // Where the engine computes a longer tail itself (NIXL pulls short of a
    // multi-module MTP drafter's prefill lookahead), every position of it
    // keeps the model's bound, and the positions ahead of it do not.
    let with_prompt = |input_ids: Vec<u32>| {
        let mut req = decode(vllm::SamplingParams::default(), DECODE);
        if let Some(vllm::generate_request::Input::Tokenized(t)) = req.input.as_mut() {
            t.input_ids = input_ids;
        }
        req
    };
    assert_eq!(
        check_on(with_prompt(vec![5, 1000, 1000, 1000, 6, 7, 8]), Some(3)),
        Ok(())
    );
    assert_eq!(
        check_on(with_prompt(vec![5, 1000, 1000, 1000, 1000, 7, 8]), Some(3)),
        refused
    );
    assert_eq!(
        check(with_prompt(vec![5, 1000, 1000, 1000, 1000, 7, 8])),
        Ok(())
    );

    // `prompt_logprobs` makes the engine skip reading any cached prefix, the
    // pulled KV included, so it computes the whole prompt: the first
    // position, which the scoring check leaves alone, keeps the model's bound.
    let scored = |input_ids: Vec<u32>| {
        let mut req = decode(
            vllm::SamplingParams {
                prompt_logprobs: Some(0),
                ..Default::default()
            },
            DECODE,
        );
        if let Some(vllm::generate_request::Input::Tokenized(t)) = req.input.as_mut() {
            t.input_ids = input_ids;
        }
        req
    };
    assert_eq!(check(scored(vec![1000, 5, 6])), refused);
    assert_eq!(check(with_prompt(vec![1000, 5, 6])), Ok(()));

    // Not a decode side: no params, a prefill side's, a malformed field.
    for params in [
        None,
        Some(r#"{"do_remote_prefill": false}"#),
        Some(r#"{"do_remote_prefill": "true"}"#),
    ] {
        assert_eq!(
            check(decode(vllm::SamplingParams::default(), params)),
            refused,
            "{params:?}"
        );
    }
    // Nor at `n > 1`, where the gateway relays no handoff.
    let fan_out = vllm::SamplingParams {
        n: 2,
        ..Default::default()
    };
    assert!(!consumes_remote_prefill(&decode(fan_out.clone(), DECODE)));
    assert_eq!(check(decode(fan_out, DECODE)), refused);

    // The sampling ids index the logits on every leg.
    let bias = vllm::SamplingParams {
        logit_bias: [(999_999_999, 5.0)].into_iter().collect(),
        ..Default::default()
    };
    assert!(check(decode(bias, DECODE))
        .unwrap_err()
        .contains("[999999999] in logit_bias"));
    let stop = vllm::SamplingParams {
        stop_token_ids: vec![1000],
        ..Default::default()
    };
    assert!(check(decode(stop, DECODE))
        .unwrap_err()
        .contains("[1000] in stop_token_ids"));
}

/// The legacy typed host/port pair alone is no handoff claim: every PD
/// connector in vLLM pulls only on `do_remote_prefill`, so an engine handed
/// the pair computes the prompt itself, and its prompt keeps the model's
/// bound even on a NIXL consumer (the mismatched form). JSON params beside
/// the pair decide alone, either way.
#[test]
fn a_legacy_host_port_pair_alone_is_no_handoff() {
    // A NIXL `kv_both` engine: model vocabulary 1000, tokenizer ids to 1500.
    let pulls = pulls_on_do_remote_prefill("NixlConnector", "kv_both");
    assert!(pulls);
    let check = |mut req: vllm::GenerateRequest| {
        let media = translate_media(&mut req, ModelDtype::BFloat16).expect("translated");
        validate_token_ids(
            &req,
            &media.embed_positions,
            VocabBounds::new(1000, Some(1500)),
            pulls.then_some(NonZeroUsize::MIN),
        )
    };
    let legacy = |input_ids: Vec<u32>, sampling: vllm::SamplingParams| {
        let mut req = tokenized_req(sampling);
        if let Some(vllm::generate_request::Input::Tokenized(t)) = req.input.as_mut() {
            t.input_ids = input_ids;
        }
        req.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.1".to_string(),
            remote_port: 8998,
        });
        req
    };

    let forged = legacy(vec![1, 1500], vllm::SamplingParams::default());
    assert!(!consumes_remote_prefill(&forged));
    assert_eq!(
        check(forged),
        Err("Token id 1500 is out of vocabulary".to_string())
    );
    let single = vllm::SamplingParams {
        n: 1,
        ..Default::default()
    };
    assert_eq!(
        check(legacy(vec![5, 1000, 6], single)),
        Err("Token id 1000 is out of vocabulary".to_string())
    );
    // In-vocabulary prompts pass as on any request.
    assert_eq!(
        check(legacy(vec![5, 999, 6], vllm::SamplingParams::default())),
        Ok(())
    );

    // JSON params beside the pair decide alone, either way (the id past the
    // model's vocabulary off the last position, which is always local).
    let mut prefill_json = legacy(vec![1500, 1], vllm::SamplingParams::default());
    prefill_json.kv_transfer_params_json = Some(r#"{"do_remote_prefill": false}"#.to_string());
    assert_eq!(
        check(prefill_json),
        Err("Token id 1500 is out of vocabulary".to_string())
    );
    let mut decode_json = legacy(vec![1500, 1], vllm::SamplingParams::default());
    decode_json.kv_transfer_params_json = Some(r#"{"do_remote_prefill": true}"#.to_string());
    assert_eq!(check(decode_json), Ok(()));
}

/// Only a consumer of a connector that pulls on `do_remote_prefill` lets the
/// claim loosen the bound: NIXL, Mooncake and MoRIIO as `kv_consumer` or
/// `kv_both`, a `MultiConnector` as the P2P child it is reported as. A
/// producer, a store or offloading connector, an unprojected wrapper, an
/// unknown connector or none do not.
#[test]
fn only_a_consumer_of_a_pulling_connector_honours_the_claim() {
    for (connector, role) in [
        ("NixlConnector", "kv_consumer"),
        ("NixlConnector", "kv_both"),
        ("MooncakeConnector", "kv_consumer"),
        ("MoRIIOConnector", "kv_both"),
    ] {
        assert!(
            pulls_on_do_remote_prefill(connector, role),
            "{connector} {role}"
        );
    }
    for (connector, role) in [
        ("NixlConnector", "kv_producer"),
        ("MooncakeConnector", ""),
        ("MultiConnector", "kv_both"),
        ("LMCacheConnectorV1", "kv_both"),
        ("OffloadingConnector", "kv_both"),
        ("SomeOtherConnector", "kv_consumer"),
        ("", "kv_consumer"),
        ("", ""),
    ] {
        assert!(
            !pulls_on_do_remote_prefill(connector, role),
            "{connector:?} {role:?}"
        );
    }
}

/// Worker-processed media in vLLM's own encoding: the exempt positions are
/// read from each item's `mm_position`, narrowed by its `is_embed` mask
/// whether inline or in an aux frame; a mask that cannot be read counts the
/// whole range.
#[test]
fn encoded_media_embed_positions_follow_mm_position_and_is_embed() {
    use engine_zmq_client::{
        codec::{
            encode_msgpack,
            tensor::{WireArrayData, WireTensor},
        },
        protocol::vllm::multimodal::{MmFeatureSpec, PlaceholderRange},
    };

    let feature = |offset: usize, length: usize, is_embed: Option<WireTensor>| MmFeatureSpec {
        data: None,
        modality: "image".to_string(),
        identifier: format!("h{offset}"),
        mm_position: PlaceholderRange {
            offset,
            length,
            is_embed,
        },
        mm_hash: None,
    };
    let positions = |features: Vec<MmFeatureSpec>, aux_frames: Vec<Bytes>| {
        let mut req = tokenized_req(vllm::SamplingParams::default());
        if let Some(vllm::generate_request::Input::Tokenized(t)) = req.input.as_mut() {
            t.input_ids = vec![1000; 10];
        }
        let processed = ProcessedMedia::Encoded {
            mm_features: Some(Bytes::from(encode_msgpack(&features).unwrap())),
            aux_frames,
            cache_salt: None,
        };
        translated_from_processed(&req, processed, ModelDtype::BFloat16)
            .expect("translated")
            .embed_positions
    };

    // No mask: whole ranges, sorted and clipped to the 10-token prompt.
    assert_eq!(
        positions(vec![feature(7, 5, None), feature(1, 3, None)], vec![]),
        vec![1..4, 7..10]
    );
    // An inline mask leaves its structural position (3) out.
    let inline = WireTensor::from_bool(vec![4], vec![true, true, false, true]).unwrap();
    assert_eq!(
        positions(vec![feature(1, 4, Some(inline))], vec![]),
        vec![1..3, 4..5]
    );
    // A mask in aux frame 1.
    let mut in_aux = WireTensor::from_bool(vec![3], vec![false; 3]).unwrap();
    in_aux.data = WireArrayData::AuxIndex(1);
    assert_eq!(
        positions(
            vec![feature(2, 3, Some(in_aux))],
            vec![Bytes::from_static(&[0, 1, 1])]
        ),
        runs(&[(3, 5)])
    );
    // A mask of the wrong length (or dtype) is not trusted: the whole range.
    let short = WireTensor::from_bool(vec![2], vec![true, false]).unwrap();
    assert_eq!(
        positions(vec![feature(1, 3, Some(short))], vec![]),
        runs(&[(1, 4)])
    );

    // So an id past the vocabulary passes at 1..3 and 4, not at 3.
    let runs = vec![1..3, 4..5];
    assert_eq!(
        validate_prompt_ids(&[5, 1000, 1000, 7, 1000], &runs, 1000, 1001),
        Ok(())
    );
    assert_eq!(
        validate_prompt_ids(&[5, 1000, 1000, 1000, 1000], &runs, 1000, 1001),
        Err("Token id 1000 is out of vocabulary".to_string())
    );
    assert_eq!(
        validate_prompt_ids(&[5, 1000, 1001, 7, 1000], &runs, 1000, 1001),
        Err("Token id 1001 is out of vocabulary".to_string())
    );
}

#[test]
fn kv_transfer_params_ride_the_sampling_extra_args() {
    let mut req = tokenized_req(vllm::SamplingParams::default());
    req.kv_transfer_params_json = Some(r#"{"do_remote_decode":true}"#.to_string());
    let request = translate_request(req, 4096, ModelDtype::BFloat16, &EosTokenIds::default())
        .expect("translated");
    let extra = request
        .sampling_params
        .as_ref()
        .and_then(|sp| sp.extra_args.as_ref())
        .expect("extra_args");
    assert_eq!(
        extra["kv_transfer_params"],
        serde_json::json!({"do_remote_decode": true})
    );
    // A request without sampling params still carries them.
    let mut req = tokenized_req(vllm::SamplingParams::default());
    req.sampling_params = None;
    req.kv_transfer_params_json = Some(r#"{"do_remote_decode":true}"#.to_string());
    let request = translate_request(req, 4096, ModelDtype::BFloat16, &EosTokenIds::default())
        .expect("translated");
    assert!(request
        .sampling_params
        .and_then(|sp| sp.extra_args)
        .is_some_and(|extra| extra.contains_key("kv_transfer_params")));
}

#[test]
fn returned_kv_transfer_params_land_on_the_complete() {
    let params = serde_json::json!({
        "do_remote_prefill": true,
        "remote_block_ids": [1, 2],
        "remote_host": "10.0.0.1",
        "remote_port": 5600,
    });
    // Direct Complete.
    let mut response = vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(
            vllm::GenerateComplete::default(),
        )),
    };
    let mut pending = None;
    attach_kv_transfer_params(&mut response, &mut pending, Some(params.clone()));
    let Some(vllm::generate_response::Response::Complete(complete)) = response.response else {
        panic!("complete");
    };
    let json: serde_json::Value =
        serde_json::from_str(complete.kv_transfer_params_json.as_deref().unwrap()).unwrap();
    assert_eq!(json, params);
    let legacy = complete.kv_transfer_params.unwrap();
    assert_eq!(
        (legacy.remote_host.as_str(), legacy.remote_port),
        ("10.0.0.1", 5600)
    );

    // Complete parked behind the finish tick's chunk.
    let mut response = vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Chunk(
            vllm::GenerateStreamChunk::default(),
        )),
    };
    let mut pending = Some(vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(
            vllm::GenerateComplete::default(),
        )),
    });
    attach_kv_transfer_params(
        &mut response,
        &mut pending,
        Some(serde_json::json!({"remote_engine_id": "eng-a"})),
    );
    let Some(vllm::generate_response::Response::Complete(parked)) = pending.unwrap().response
    else {
        panic!("parked complete");
    };
    assert_eq!(
        parked.kv_transfer_params_json.as_deref(),
        Some(r#"{"remote_engine_id":"eng-a"}"#)
    );
    // No host/port: no legacy mirror.
    assert!(parked.kv_transfer_params.is_none());

    // A non-finish chunk carries nothing.
    let mut response = vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Chunk(
            vllm::GenerateStreamChunk::default(),
        )),
    };
    let mut pending = None;
    attach_kv_transfer_params(&mut response, &mut pending, Some(params));
    assert!(pending.is_none());
}

#[test]
fn structured_output_backend_follows_the_engine_config() {
    use engine_zmq_client::protocol::vllm::structured_outputs::{
        StructuredOutputBackend, StructuredOutputConstraint,
    };
    use StructuredOutputsBackendConfig::{Auto, Pinned};

    assert_eq!(
        structured_outputs_backend_from_config("guidance"),
        Pinned(StructuredOutputBackend::Guidance)
    );
    assert_eq!(
        structured_outputs_backend_from_config(" outlines "),
        Pinned(StructuredOutputBackend::Outlines)
    );
    assert_eq!(
        structured_outputs_backend_from_config("lm-format-enforcer"),
        Pinned(StructuredOutputBackend::LmFormatEnforcer)
    );
    // vLLM reads the backend off an option-carrying spelling's prefix.
    assert_eq!(
        structured_outputs_backend_from_config("xgrammar:disable-any-whitespace"),
        Pinned(StructuredOutputBackend::Xgrammar)
    );
    // `auto` (and anything unknown) is the engine's own default.
    assert_eq!(structured_outputs_backend_from_config("auto"), Auto);
    assert_eq!(structured_outputs_backend_from_config(""), Auto);
    assert_eq!(StructuredOutputsBackendConfig::default(), Auto);

    let constrained = || {
        tokenized_req(vllm::SamplingParams {
            constraint: Some(vllm::sampling_params::Constraint::JsonObject(true)),
            ..Default::default()
        })
    };
    let backend_of = |request: EngineCoreRequest| {
        request
            .sampling_params
            .and_then(|sp| sp.structured_outputs)
            .map(|so| so.backend)
            .expect("structured outputs")
    };
    // Pinned by the caller: every constraint carries the engine's backend.
    let request = translate_request_with_backend(
        constrained(),
        4096,
        ModelDtype::BFloat16,
        &EosTokenIds::default(),
        Pinned(StructuredOutputBackend::Guidance),
    )
    .expect("translated");
    assert_eq!(backend_of(request), StructuredOutputBackend::Guidance);
    // Nothing configured: the engine's `auto`.
    let request = translate_request(
        constrained(),
        4096,
        ModelDtype::BFloat16,
        &EosTokenIds::default(),
    )
    .expect("translated");
    assert_eq!(backend_of(request), StructuredOutputBackend::Xgrammar);

    // `auto`: xgrammar for every constraint, the engine's one backend
    // being the one structural tags compile on. A Lark grammar goes to
    // xgrammar unchanged (vLLM 0.30 parses Lark there); a choice is
    // lowered to the grammar vLLM's frontend substitutes.
    let auto = |constraint| {
        translate_request_with_backend(
            tokenized_req(vllm::SamplingParams {
                constraint: Some(constraint),
                ..Default::default()
            }),
            4096,
            ModelDtype::BFloat16,
            &EosTokenIds::default(),
            Auto,
        )
        .expect("translated")
        .sampling_params
        .and_then(|sp| sp.structured_outputs)
        .expect("structured outputs")
    };
    let lark = "start: \"yes\" | \"no\"";
    let params = auto(vllm::sampling_params::Constraint::Grammar(lark.to_string()));
    assert_eq!(params.backend, StructuredOutputBackend::Xgrammar);
    assert_eq!(
        params.constraint,
        StructuredOutputConstraint::Grammar(lark.to_string())
    );
    let params = auto(vllm::sampling_params::Constraint::Choice(
        vllm::ChoiceConstraint {
            choices: vec!["a".to_string(), "b".to_string()],
        },
    ));
    assert_eq!(params.backend, StructuredOutputBackend::Xgrammar);
    assert_eq!(
        params.constraint,
        StructuredOutputConstraint::Grammar("root ::= \"a\" | \"b\"".to_string())
    );
}

/// A JSON schema with a feature xgrammar lacks (vLLM's own static check)
/// is refused before it reaches the engine wherever the resolved backend
/// is xgrammar, `auto` included, as vLLM's frontend refuses it under
/// `backend=xgrammar`: xgrammar would compile it with the keyword dropped
/// and the engine would answer off the schema. A pinned guidance enforces
/// such a schema and takes it as is. The tool parameters of a forced tool
/// call reach this translation as the same `JsonSchema` constraint (a
/// parser without structural tags builds one from the tools), or inside
/// a `StructuralTag` (a parser with structural tags embeds each tool's
/// parameters as a `json_schema` element), so a tool whose parameters use
/// such a keyword is refused the same way on both; the message names the
/// keyword and where it stands.
#[test]
fn a_schema_xgrammar_cannot_enforce_is_refused_wherever_xgrammar_is_the_backend() {
    use engine_zmq_client::protocol::vllm::structured_outputs::StructuredOutputConstraint;
    use StructuredOutputsBackendConfig::{Auto, Pinned};
    let schema = |text: &str| {
        tokenized_req(vllm::SamplingParams {
            constraint: Some(vllm::sampling_params::Constraint::JsonSchema(
                text.to_string(),
            )),
            ..Default::default()
        })
    };
    let translate = |request, config| {
        translate_request_with_backend(
            request,
            4096,
            ModelDtype::BFloat16,
            &EosTokenIds::default(),
            config,
        )
    };
    let multiple_of = r#"{"type":"integer","multipleOf":3}"#;
    for config in [Auto, Pinned(StructuredOutputBackend::Xgrammar)] {
        let refused = translate(schema(multiple_of), config).expect_err("refused");
        assert!(
            refused.contains("not supported by xgrammar"),
            "{config:?}: {refused}"
        );
    }
    // The parameters of a forced tool call, as a tool-call parser without
    // structural tags sends them: an array parameter with `uniqueItems`.
    let tool_parameters = r#"{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"},"uniqueItems":true}},"required":["tags"]}"#;
    let refused = translate(schema(tool_parameters), Auto).expect_err("refused");
    assert!(
        refused.contains("tool parameters of a forced tool call")
            && refused.contains("`uniqueItems` at `/properties/tags`"),
        "{refused}"
    );
    let refused = translate(schema(multiple_of), Auto).expect_err("refused");
    assert!(refused.contains("`multipleOf` at its root"), "{refused}");
    // The same parameters inside a forced call's structural tag, as a
    // parser with structural tags sends them (one `tag` per tool, the
    // parameters its `json_schema` content): refused under `auto` and a
    // pinned xgrammar, the message naming the keyword and where it
    // stands in the tag; a pinned guidance takes a tag by its
    // `structures` and `triggers`, the one it reads, as it is, keyword
    // and all; a tag whose schemas xgrammar compiles whole passes,
    // stamped xgrammar.
    let tag = |parameters: serde_json::Value| {
        let tag = serde_json::json!({"format": {"type": "triggered_tags",
            "triggers": ["<tool_call>"], "tags": [
                {"begin": "<tool_call>{\"name\": \"plain\", \"arguments\": ",
                 "content": {"type": "json_schema", "json_schema":
                    {"type": "object", "properties": {"city": {"type": "string"}}}},
                 "end": "}</tool_call>"},
                {"begin": "<tool_call>{\"name\": \"tagged\", \"arguments\": ",
                 "content": {"type": "json_schema", "json_schema": parameters},
                 "end": "}</tool_call>"},
            ], "at_least_one": true}});
        tokenized_req(vllm::SamplingParams {
            constraint: Some(vllm::sampling_params::Constraint::StructuralTag(
                tag.to_string(),
            )),
            ..Default::default()
        })
    };
    let unique_items: serde_json::Value = serde_json::from_str(tool_parameters).unwrap();
    for config in [Auto, Pinned(StructuredOutputBackend::Xgrammar)] {
        let refused = translate(tag(unique_items.clone()), config).expect_err("refused");
        assert!(
            refused.contains("structural tag constraint")
                && refused.contains(
                    "`uniqueItems` at `/format/tags/1/content/json_schema/properties/tags` \
                     (inside the tag that begins `<tool_call>{\"name\": \"tagged\", \
                     \"arguments\": `)"
                )
                && refused.contains("not supported by xgrammar"),
            "{config:?}: {refused}"
        );
    }
    let by_structures = tokenized_req(vllm::SamplingParams {
        constraint: Some(vllm::sampling_params::Constraint::StructuralTag(
            serde_json::json!({"structures": [{"begin": "<tool_call>", "schema": unique_items,
                "end": "</tool_call>"}], "triggers": ["<tool_call>"]})
            .to_string(),
        )),
        ..Default::default()
    });
    let params = translate(by_structures, Pinned(StructuredOutputBackend::Guidance))
        .expect("translated")
        .sampling_params
        .and_then(|sp| sp.structured_outputs)
        .expect("structured outputs");
    assert_eq!(params.backend, StructuredOutputBackend::Guidance);
    assert!(matches!(
        params.constraint,
        StructuredOutputConstraint::StructuralTag(_)
    ));
    let params = translate(
        tag(serde_json::json!({"type": "object", "properties": {"n": {"type": "integer"}}})),
        Auto,
    )
    .expect("translated")
    .sampling_params
    .and_then(|sp| sp.structured_outputs)
    .expect("structured outputs");
    assert_eq!(params.backend, StructuredOutputBackend::Xgrammar);
    assert!(matches!(
        params.constraint,
        StructuredOutputConstraint::StructuralTag(_)
    ));
    let params = translate(
        schema(multiple_of),
        Pinned(StructuredOutputBackend::Guidance),
    )
    .expect("translated")
    .sampling_params
    .and_then(|sp| sp.structured_outputs)
    .expect("structured outputs");
    assert_eq!(params.backend, StructuredOutputBackend::Guidance);
    assert_eq!(
        params.constraint,
        StructuredOutputConstraint::Json(serde_json::json!({"type": "integer", "multipleOf": 3}))
    );
    // A schema xgrammar compiles whole passes under `auto`.
    let params = translate(
        schema(r#"{"type":"object","properties":{"city":{"type":"string"}}}"#),
        Auto,
    )
    .expect("translated")
    .sampling_params
    .and_then(|sp| sp.structured_outputs)
    .expect("structured outputs");
    assert_eq!(params.backend, StructuredOutputBackend::Xgrammar);
}

#[test]
fn spec_decode_counts_land_on_the_complete() {
    let metrics = SpecDecodeMetrics {
        num_spec_tokens: 3,
        histogram: vec![1, 2, 0, 1],
        num_draft_tokens: 9,
        ..Default::default()
    };
    // 0*1 + 1*2 + 2*0 + 3*1 accepted draft tokens, as the Python servicer sums.
    assert_eq!(metrics.accepted_tokens(), 5);
    let mut response = vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(
            vllm::GenerateComplete::default(),
        )),
    };
    let mut pending = None;
    attach_spec_decode_counts(&mut response, &mut pending, Some(metrics));
    let Some(vllm::generate_response::Response::Complete(complete)) = response.response else {
        panic!("complete");
    };
    assert_eq!(complete.spec_accepted_tokens, 5);
    assert_eq!(complete.spec_draft_tokens, 9);
}

#[test]
fn ranked_candidate_count_maps_the_sentinels() {
    assert_eq!(ranked_candidate_count(None), 0);
    assert_eq!(ranked_candidate_count(Some(0)), 0);
    assert_eq!(ranked_candidate_count(Some(3)), 3);
    // -1 asks for every candidate the engine returned.
    assert_eq!(ranked_candidate_count(Some(-1)), usize::MAX);
}

/// Prompt bounds apply before engine admission, with or without an output limit.
#[test]
fn vllm_validates_prompt_length_even_with_explicit_max_tokens() {
    for sampling in [
        None,
        Some(vllm::SamplingParams::default()),
        Some(vllm::SamplingParams {
            max_tokens: Some(16_384),
            ..Default::default()
        }),
    ] {
        for (prompt_len, max_model_len, accepted) in [
            (0, 4, false),
            (3, 4, true),
            (4, 4, false),
            (5, 4, false),
            (1_049_692, 1_048_576, false),
            // An engine that reported no window bounds nothing but
            // emptiness (unreachable from vLLM, which always reports one).
            (1_049_692, 0, true),
            (0, 0, false),
        ] {
            let mut req = tokenized_req(vllm::SamplingParams::default());
            req.sampling_params = sampling.clone();
            req.input = Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: vec![1; prompt_len],
                    ..Default::default()
                },
            ));
            let result = translate_request(
                req,
                max_model_len,
                ModelDtype::BFloat16,
                &EosTokenIds::default(),
            );
            assert_eq!(
                result.is_ok(),
                accepted,
                "prompt_len={prompt_len}, max_model_len={max_model_len}, max_tokens={:?}",
                sampling.as_ref().and_then(|sp| sp.max_tokens)
            );
            match result {
                Err(error) => assert!(error.contains("prompt"), "{error}"),
                Ok(request) => {
                    // The request's own limit is kept; an unset one is the
                    // window's remainder, and no bound under no window.
                    if let Some(sp) = sampling.as_ref() {
                        let remainder = if max_model_len == 0 {
                            u32::MAX
                        } else {
                            u32::try_from(max_model_len - prompt_len as u64).unwrap()
                        };
                        assert_eq!(
                            request.sampling_params.expect("params").max_tokens,
                            sp.max_tokens.unwrap_or(remainder)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn vllm_defaults_unset_max_tokens_to_remaining_context() {
    let max_tokens = |sampling, max_model_len| {
        translate_request(
            tokenized_req(sampling),
            max_model_len,
            ModelDtype::BFloat16,
            &EosTokenIds::default(),
        )
        .expect("request translated")
        .sampling_params
        .expect("sampling params present")
        .max_tokens
    };

    // Unset max_tokens defaults to `max_model_len - prompt_len` (prompt is
    // 3 tokens), mirroring vLLM's bypassed OpenAI frontend.
    assert_eq!(max_tokens(vllm::SamplingParams::default(), 100), 97);
    // An explicit value is always honored.
    assert_eq!(
        max_tokens(
            vllm::SamplingParams {
                max_tokens: Some(8),
                ..Default::default()
            },
            100,
        ),
        8,
    );
}

#[test]
fn vllm_attaches_eos_stop_ids() {
    let eos = EosTokenIds::new(Some(5), vec![7]);
    let sampling = |sp| {
        translate_request(tokenized_req(sp), 4096, ModelDtype::BFloat16, &eos)
            .expect("request translated")
            .sampling_params
            .expect("sampling params present")
    };

    // Primary rides `_eos_token_id`, extras merge into `stop_token_ids`
    // without duplicating, and the union lands in `_all_stop_token_ids`.
    let sp = sampling(vllm::SamplingParams {
        stop_token_ids: vec![7, 9],
        ..Default::default()
    });
    assert_eq!(sp.eos_token_id, Some(5));
    assert_eq!(sp.stop_token_ids, vec![7, 9]);
    assert_eq!(sp.all_stop_token_ids, BTreeSet::from([5, 7, 9]));

    // ignore_eos drops the EOS stops from the wire but keeps the
    // bookkeeping set (mirrors the reference frontend).
    let sp = sampling(vllm::SamplingParams {
        stop_token_ids: vec![9],
        ignore_eos: true,
        ..Default::default()
    });
    assert_eq!(sp.eos_token_id, None);
    assert_eq!(sp.stop_token_ids, vec![9]);
    assert_eq!(sp.all_stop_token_ids, BTreeSet::from([5, 7, 9]));
}

#[test]
fn vllm_translates_structured_output_constraints() {
    use engine_zmq_client::protocol::vllm::structured_outputs::{
        StructuredOutputBackend, StructuredOutputConstraint,
    };

    let translate = |constraint| {
        translate_request(
            tokenized_req(vllm::SamplingParams {
                constraint: Some(constraint),
                ..Default::default()
            }),
            4096,
            ModelDtype::BFloat16,
            &EosTokenIds::default(),
        )
        .expect("constraint translated")
        .sampling_params
        .expect("sampling params present")
        .structured_outputs
    };

    // Each constraint mode maps onto its typed counterpart, under the
    // engine's `auto` backend when nothing configured one.
    let json_object = translate(vllm::sampling_params::Constraint::JsonObject(true))
        .expect("json_object translated");
    assert_eq!(
        json_object.constraint,
        StructuredOutputConstraint::JsonObject
    );
    assert_eq!(json_object.backend, StructuredOutputBackend::Xgrammar);

    let regex = translate(vllm::sampling_params::Constraint::Regex("a.*".to_string()))
        .expect("regex translated");
    assert_eq!(
        regex.constraint,
        StructuredOutputConstraint::Regex("a.*".to_string())
    );

    // A choice is lowered to the grammar xgrammar compiles, as vLLM's
    // frontend does before it sends one there.
    let choice = translate(vllm::sampling_params::Constraint::Choice(
        vllm::ChoiceConstraint {
            choices: vec!["yes".to_string(), "no".to_string()],
        },
    ))
    .expect("choice translated");
    assert_eq!(
        choice.constraint,
        StructuredOutputConstraint::Grammar("root ::= \"yes\" | \"no\"".to_string())
    );

    // A JSON schema string is parsed to preserve object shape.
    let json = translate(vllm::sampling_params::Constraint::JsonSchema(
        r#"{"type":"object"}"#.to_string(),
    ))
    .expect("json schema translated");
    assert_eq!(
        json.constraint,
        StructuredOutputConstraint::Json(serde_json::json!({"type": "object"}))
    );

    // json_object=false means the caller opted out: no constraint.
    assert!(translate(vllm::sampling_params::Constraint::JsonObject(false)).is_none());
}

/// n=3 fans out into 3 single-sample wire requests with unique sub-rids.
/// An explicit seed derives per-sub seeds (`seed + i`) so the samples
/// differ deterministically; no seed stays `None` per sub (the engine
/// seeds each rid independently).
#[test]
fn fan_out_splits_n_into_single_sample_requests() {
    let mut req = tokenized_req(vllm::SamplingParams {
        n: 3,
        seed: Some(7),
        ..Default::default()
    });
    req.request_id = "r1".to_string();
    req.cache_salt = Some("tenant-a".to_string());

    let subs: Vec<_> = fan_out_requests(req).collect();
    assert_eq!(subs.len(), 3);
    let rids: Vec<&str> = subs.iter().map(|sub| sub.request_id.as_str()).collect();
    assert_eq!(rids, vec!["r1-0", "r1-1", "r1-2"]);
    for (i, sub) in subs.iter().enumerate() {
        let sp = sub.sampling_params.as_ref().unwrap();
        assert_eq!(sp.n, 1);
        assert_eq!(sp.seed, Some(7 + i as i32));
        // Everything else is shared verbatim.
        assert_eq!(sub.cache_salt.as_deref(), Some("tenant-a"));
        assert_eq!(
            sub.input,
            Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                }
            ))
        );
    }

    // No explicit seed: every sub keeps None.
    let subs: Vec<_> = fan_out_requests(tokenized_req(vllm::SamplingParams {
        n: 2,
        ..Default::default()
    }))
    .collect();
    assert!(subs
        .iter()
        .all(|sub| sub.sampling_params.as_ref().unwrap().seed.is_none()));

    // n<=1 passes through untouched (rid keeps its original form).
    let single: Vec<_> = fan_out_requests(tokenized_req(vllm::SamplingParams::default())).collect();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].request_id, "r1");
}

/// The engine reads a seed of `-1` as "no seed", and a derived per-sub seed
/// can land there (`-2 + 1`): the wire carries each seed word in its
/// unsigned form, so a base `-2` (the public seed 4294967294 folded) with
/// n=2 reaches the engine as `[4294967294, 4294967295]`, distinct and both
/// seeded; a request seed of `-1` itself reaches it as `4294967295`.
#[test]
fn fan_out_seeds_reach_the_engine_unsigned() {
    let engine_seed = |req| {
        translate_request(req, 4096, ModelDtype::BFloat16, &EosTokenIds::default())
            .expect("translated")
            .sampling_params
            .expect("sampling params")
            .seed
    };
    let subs = fan_out_requests(tokenized_req(vllm::SamplingParams {
        n: 2,
        seed: Some(-2),
        ..Default::default()
    }));
    let seeds: Vec<Option<i64>> = subs.map(engine_seed).collect();
    assert_eq!(seeds, vec![Some(4_294_967_294), Some(4_294_967_295)]);

    let single = tokenized_req(vllm::SamplingParams {
        seed: Some(-1),
        ..Default::default()
    });
    assert_eq!(engine_seed(single), Some(4_294_967_295));
}

/// n=2 over a vLLM EngineCore: two engine-side requests with distinct
/// sub-rids, and the merged stream yields two `Complete`s tagged with the
/// proto `index` (0 and 1) the pipeline demuxes choices by.
#[tokio::test]
async fn generate_e2e_fans_out_n2_vllm() {
    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;

    #[expect(
        clippy::disallowed_methods,
        reason = "engine task ends after responding"
    )]
    let engine_task = tokio::spawn(async move {
        let (mut input, mut output) = engine.split();
        let mut rids = Vec::new();
        for _ in 0..2 {
            let request = match input.recv().await.unwrap() {
                EngineInbound::Add(request) => request,
                other => panic!("expected Add, got {other:?}"),
            };
            // Each sub is a single-sample request with a derived seed.
            let sp = request.sampling_params.as_ref().unwrap();
            assert_eq!(sp.max_tokens, 4);
            rids.push((request.request_id.clone(), sp.seed));
        }
        assert_eq!(
            rids,
            vec![("r1-0".to_string(), Some(5)), ("r1-1".to_string(), Some(6))],
            "sub-rids must be unique and seeds derived per sub"
        );
        output
            .send_outputs(&batch("r1-0", 10, None, Some(EngineCoreFinishReason::Stop)))
            .await
            .unwrap();
        output
            .send_outputs(&batch("r1-1", 11, None, Some(EngineCoreFinishReason::Stop)))
            .await
            .unwrap();
        // Keep the peer alive until the frontend has consumed the replies.
        (input, output)
    });

    let mut req = tokenized_req(vllm::SamplingParams {
        n: 2,
        seed: Some(5),
        max_tokens: Some(4),
        ..Default::default()
    });
    req.request_id = "r1".to_string();
    let mut stream = client.generate_vllm(req).await.expect("generate");

    let mut completes = Vec::new();
    while let Some(item) = stream.next().await {
        match item.expect("stream item").response {
            Some(vllm::generate_response::Response::Complete(complete)) => {
                completes.push(complete);
            }
            Some(vllm::generate_response::Response::Chunk(_)) | None => {}
        }
    }
    completes.sort_by_key(|complete| complete.index);
    assert_eq!(completes.len(), 2, "one Complete per fanned-out sub");
    assert_eq!(completes[0].index, 0);
    assert_eq!(completes[0].output_ids, vec![10]);
    assert_eq!(completes[1].index, 1);
    assert_eq!(completes[1].output_ids, vec![11]);

    engine_task.await.unwrap();
}

/// Dropping the merged stream before completion aborts EVERY fanned-out
/// engine-side sub-request, not just one.
#[tokio::test]
async fn dropping_fanned_out_stream_aborts_all_subs() {
    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;
    let (mut engine_input, _engine_output) = engine.split();

    let stream = client
        .generate_vllm(tokenized_req(vllm::SamplingParams {
            n: 2,
            ..Default::default()
        }))
        .await
        .expect("generate");

    // Consume both Adds first so the drop-triggered aborts are the next
    // inbound messages.
    for _ in 0..2 {
        match engine_input.recv().await.unwrap() {
            EngineInbound::Add(_) => {}
            other => panic!("expected Add, got {other:?}"),
        }
    }

    drop(stream); // unfinished -> every sub auto-aborts

    let mut aborted = BTreeSet::new();
    while aborted.len() < 2 {
        match engine_input.recv().await.unwrap() {
            EngineInbound::Abort(rids) => aborted.extend(rids),
            other => panic!("expected Abort, got {other:?}"),
        }
    }
    assert_eq!(
        aborted,
        BTreeSet::from(["r1-0".to_string(), "r1-1".to_string()])
    );
}

fn sampling_request(sampling: vllm::SamplingParams) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: "s".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(sampling),
        ..Default::default()
    }
}

/// Proto "unset" zeros for `top_p`/`repetition_penalty` mean disabled, as
/// the Python servicer translates them; the engine rejects literal zeros.
#[test]
fn translate_normalizes_unset_top_p_and_repetition_penalty() {
    let request = translate_request(
        sampling_request(vllm::SamplingParams::default()),
        1024,
        ModelDtype::Float32,
        &EosTokenIds::default(),
    )
    .expect("defaults translate");
    let sampling = request.sampling_params.expect("sampling params");
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.repetition_penalty, 1.0);
    assert_eq!(sampling.temperature, 1.0);
    // Unset max_tokens defaults to the remaining context.
    assert_eq!(sampling.max_tokens, 1024 - 3);
}

/// A chat request's `min_tokens` survives the whole path to the engine: the
/// gateway's chat builder writes it to the proto, the translation copies it,
/// and the request decoded from the wire's bytes carries it.
#[test]
fn a_chat_requests_min_tokens_survive_the_wire() {
    use engine_zmq_client::codec::{decode_msgpack, encode_msgpack};
    use openai_protocol::chat::ChatCompletionRequest;
    use smg_grpc_client::VllmEngineClient;

    let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}],
        "min_tokens": 30, "max_tokens": 40
    }))
    .expect("a chat request");
    let proto = VllmEngineClient::build_generate_request_from_chat(
        "r1".to_string(),
        &chat,
        "hi".to_string(),
        vec![1, 2, 3],
        None,
        Default::default(),
    )
    .expect("the chat builder");
    let request = translate_request(proto, 1024, ModelDtype::Float32, &EosTokenIds::default())
        .expect("the translation");
    let back: EngineCoreRequest = decode_msgpack(&encode_msgpack(&request).unwrap()).unwrap();
    assert_eq!(
        back.sampling_params.expect("sampling params").min_tokens,
        30
    );
}

/// vLLM's parameter checks run before submit: a request the engine would
/// reject on its input thread (killing it) is an invalid-argument error.
#[test]
fn translate_rejects_sampling_the_engine_would_refuse() {
    let cases: Vec<(&str, vllm::SamplingParams)> = vec![
        (
            "temperature",
            vllm::SamplingParams {
                temperature: Some(-0.5),
                ..Default::default()
            },
        ),
        (
            "top_p",
            vllm::SamplingParams {
                top_p: 1.5,
                ..Default::default()
            },
        ),
        (
            "min_p",
            vllm::SamplingParams {
                min_p: 2.0,
                ..Default::default()
            },
        ),
        (
            "presence_penalty",
            vllm::SamplingParams {
                presence_penalty: 3.0,
                ..Default::default()
            },
        ),
        (
            "repetition_penalty",
            vllm::SamplingParams {
                repetition_penalty: -1.0,
                ..Default::default()
            },
        ),
        (
            "max_tokens",
            vllm::SamplingParams {
                max_tokens: Some(0),
                ..Default::default()
            },
        ),
        (
            "min_tokens",
            vllm::SamplingParams {
                max_tokens: Some(4),
                min_tokens: 8,
                ..Default::default()
            },
        ),
        (
            "logprobs",
            vllm::SamplingParams {
                logprobs: Some(-2),
                ..Default::default()
            },
        ),
        // vLLM's `_verify_greedy_sampling`: no distinct choices at temperature 0.
        (
            "n must be 1 when using greedy sampling, got 2.",
            vllm::SamplingParams {
                temperature: Some(0.0),
                n: 2,
                ..Default::default()
            },
        ),
    ];
    for (field, sampling) in cases {
        let error = translate_request(
            sampling_request(sampling),
            1024,
            ModelDtype::Float32,
            &EosTokenIds::default(),
        )
        .expect_err(field);
        assert!(error.contains(field), "{field}: {error}");
    }
}

/// An `Error` finish that names no cause on a constrained request is as
/// often a decode side's failed KV load (the request
/// carries `kv_transfer_params`) as a grammar rejection, and an `Abort` the
/// frontend did not ask for is a pause or a shutdown. Both keep the shape
/// they have on every request: the `Error` is the engine's own report (the
/// internal status the router retries, charges and probes), the `Abort` a
/// `Complete` with finish reason `abort`; neither is the constraint-failure
/// status, which only an engine's own attribution raises.
#[tokio::test]
async fn an_error_or_abort_finish_of_a_constrained_request_keeps_the_engines_own_shape() {
    use smg_grpc_client::is_constraint_failure;

    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;
    // (rid, the finish, constrained, a decode side carrying its KV handoff)
    let cases = [
        ("r1", EngineCoreFinishReason::Error, true, true),
        ("r2", EngineCoreFinishReason::Error, true, false),
        ("r3", EngineCoreFinishReason::Abort, true, false),
        ("r4", EngineCoreFinishReason::Error, false, false),
        ("r5", EngineCoreFinishReason::Abort, false, false),
    ];

    #[expect(
        clippy::disallowed_methods,
        reason = "engine task ends after responding"
    )]
    let engine_task = tokio::spawn(async move {
        let (mut input, mut output) = engine.split();
        for (rid, finish, _, _) in cases {
            let request = loop {
                match input.recv().await.unwrap() {
                    EngineInbound::Add(request) => break request,
                    // A dropped stream's abort of a request the engine
                    // already finished.
                    EngineInbound::Abort(_) => continue,
                    other => panic!("expected Add, got {other:?}"),
                }
            };
            assert_eq!(request.request_id, rid);
            output
                .send_outputs(&batch(rid, 10, None, Some(finish)))
                .await
                .unwrap();
        }
        // Keep the peer alive until the frontend has consumed the replies.
        (input, output)
    });

    for (rid, finish, constrained, decode_side) in cases {
        let req = vllm::GenerateRequest {
            request_id: rid.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(8),
                constraint: constrained.then(|| {
                    vllm::sampling_params::Constraint::JsonSchema(
                        r#"{"type":"object"}"#.to_string(),
                    )
                }),
                ..Default::default()
            }),
            kv_transfer_params_json: decode_side.then(|| {
                r#"{"do_remote_prefill":true,"remote_host":"prefill","remote_port":5600}"#
                    .to_string()
            }),
            stream: true,
            ..Default::default()
        };
        let mut stream = client.generate_vllm(req).await.expect("generate");
        let item = stream.next().await.expect("an item");
        match finish {
            EngineCoreFinishReason::Error => {
                let error = item.expect_err("an error");
                assert_eq!(error.code(), tonic::Code::Internal, "{rid}");
                assert_eq!(
                    error.message(),
                    "engine finished the request with an error (see engine logs)",
                    "{rid}: the engine's own report, word for word"
                );
                assert!(!is_constraint_failure(&error), "{rid}: {error}");
            }
            _ => {
                // The tick's token goes out as a chunk; the parked
                // `Complete` keeps the abort finish.
                assert!(
                    matches!(
                        item.expect("a chunk").response,
                        Some(vllm::generate_response::Response::Chunk(_))
                    ),
                    "{rid}"
                );
                let complete = stream.next().await.expect("an item").expect("a response");
                match complete.response {
                    Some(vllm::generate_response::Response::Complete(complete)) => {
                        assert_eq!(complete.finish_reason, "abort", "{rid}");
                    }
                    other => panic!("{rid}: expected a Complete, got {other:?}"),
                }
            }
        }
    }
    engine_task.await.unwrap();
}

/// A vLLM release from 0.33 on names the cause of an `Error` finish: its
/// `validation_error` is the engine's own validation refusing the request,
/// which ends it as the caller's error with the engine's own words, on a
/// constrained request and an unconstrained one alike, and never as a
/// constraint failure. Another cause keeps the engine's own report.
#[tokio::test]
async fn the_engines_validation_error_fails_the_request_as_the_callers_error() {
    use smg_grpc_client::is_constraint_failure;

    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;
    // (rid, the cause's code, constrained, the caller's error)
    let cases = [
        ("r1", "validation_error", true, true),
        ("r2", "engine_paused", true, false),
        ("r3", "validation_error", false, true),
    ];

    #[expect(
        clippy::disallowed_methods,
        reason = "engine task ends after responding"
    )]
    let engine_task = tokio::spawn(async move {
        let (mut input, mut output) = engine.split();
        for (rid, code, _, _) in cases {
            let request = loop {
                match input.recv().await.unwrap() {
                    EngineInbound::Add(request) => break request,
                    // A dropped stream's abort of a request the engine
                    // already finished.
                    EngineInbound::Abort(_) => continue,
                    other => panic!("expected Add, got {other:?}"),
                }
            };
            assert_eq!(request.request_id, rid);
            let mut reply = batch(rid, 10, None, Some(EngineCoreFinishReason::Error));
            let EngineCoreOutputs::RequestBatch(outputs) = &mut reply else {
                panic!("a request batch");
            };
            outputs.outputs[0].error = Some(Box::new(
                serde_json::from_value(serde_json::json!({
                    "code": code,
                    "message": "the schema does not compile",
                }))
                .unwrap(),
            ));
            output.send_outputs(&reply).await.unwrap();
        }
        // Keep the peer alive until the frontend has consumed the replies.
        (input, output)
    });

    for (rid, _, constrained, the_callers_error) in cases {
        let req = vllm::GenerateRequest {
            request_id: rid.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(8),
                constraint: constrained.then(|| {
                    vllm::sampling_params::Constraint::JsonSchema(
                        r#"{"type":"object"}"#.to_string(),
                    )
                }),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let mut stream = client.generate_vllm(req).await.expect("generate");
        let error = stream.next().await.expect("an item").expect_err("an error");
        assert!(!is_constraint_failure(&error), "{rid}: {error}");
        if the_callers_error {
            assert_eq!(error.code(), tonic::Code::InvalidArgument, "{rid}");
            assert_eq!(
                error.message(),
                "the schema does not compile",
                "{rid}: the engine's own words"
            );
        } else {
            assert_eq!(error.code(), tonic::Code::Internal, "{rid}");
            assert_eq!(
                error.message(),
                "engine finished the request with an error (see engine logs)",
                "{rid}: the engine's own report, word for word"
            );
        }
    }
    engine_task.await.unwrap();
}

/// Capacity needs engine timing and successful, non-preempted input work;
/// consuming a sample cannot make a later decode output calibrate it again.
#[tokio::test]
async fn prefill_samples_require_timing_and_skip_preemption_and_errors() {
    use engine_zmq_client::protocol::vllm::{
        output::{EngineCoreEvent, EngineCoreEventType},
        stats::PrefillStats,
    };
    let (client, _engine, _dir) = connected_pair(RuntimeType::Vllm).await;
    for (index, (scheduled, preempted, finish, expected)) in [
        (true, false, None, Some((2, 10.0, 12.0))),
        (false, false, None, None),
        (true, true, None, None),
        (true, false, Some(EngineCoreFinishReason::Abort), None),
        (true, false, Some(EngineCoreFinishReason::Error), None),
    ]
    .into_iter()
    .enumerate()
    {
        let request = vllm::GenerateRequest {
            request_id: format!("sample-{index}"),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    ..Default::default()
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(2),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let mut streams = client.generate_vllm_streams(request).await.unwrap();
        let stream = &mut streams[0];
        let mut events = vec![];
        if scheduled {
            events.push(EngineCoreEvent {
                r#type: EngineCoreEventType::Scheduled,
                timestamp: 10.0,
            });
        }
        if preempted {
            events.push(EngineCoreEvent {
                r#type: EngineCoreEventType::Preempted,
                timestamp: 11.0,
            });
        }
        let response = stream.map_output(EngineCoreOutput {
            events: Some(events),
            batch_timestamp: Some(12.0),
            finish_reason: finish,
            prefill_stats: Some(PrefillStats {
                num_prompt_tokens: 3,
                num_cached_tokens: 1,
                num_computed_tokens: 2,
                ..Default::default()
            }),
            new_token_ids: vec![10],
            ..Default::default()
        });
        assert_eq!(
            response.is_err(),
            finish == Some(EngineCoreFinishReason::Error)
        );
        assert_eq!(stream.take_prefill_sample(), expected);
        assert_eq!(stream.take_prefill_sample(), None);
        if finish.is_some() {
            continue;
        }
        stream
            .map_output(EngineCoreOutput {
                batch_timestamp: Some(13.0),
                new_token_ids: vec![11],
                ..Default::default()
            })
            .unwrap();
        assert_eq!(stream.take_prefill_sample(), None);
    }
}

/// Parser kwargs survive translation without changing the grammar-start override.
#[test]
fn thinking_mode_reaches_engine_reasoning_parser_with_a_constraint() {
    for mode in [None, Some("enabled"), Some("disabled"), Some("adaptive")] {
        for first_token in [false, true] {
            let mut req = tokenized_req(vllm::SamplingParams {
                constraint: Some(vllm::sampling_params::Constraint::JsonObject(true)),
                grammar_from_first_token: first_token,
                ..Default::default()
            });
            req.chat_template_kwargs_json =
                mode.map(|mode| serde_json::json!({"thinking_mode": mode}).to_string());
            let translated =
                translate_request(req, 4096, ModelDtype::BFloat16, &EosTokenIds::default())
                    .unwrap();
            assert_eq!(translated.reasoning_ended, first_token.then_some(true));
            assert_eq!(
                translated
                    .reasoning_parser_kwargs
                    .map(|kwargs| kwargs.chat_template_kwargs),
                mode.map(|mode| HashMap::from([(
                    "thinking_mode".to_string(),
                    serde_json::json!(mode)
                )]))
            );
        }
    }
}

/// Refuse malformed or non-object parser kwargs before submitting engine work.
#[test]
fn malformed_reasoning_template_kwargs_are_rejected() {
    for json in ["{", "[]", "null", "true"] {
        let mut req = tokenized_req(vllm::SamplingParams::default());
        req.chat_template_kwargs_json = Some(json.to_string());
        let error = translate_request(req, 4096, ModelDtype::BFloat16, &EosTokenIds::default())
            .unwrap_err();
        assert!(
            error.starts_with("invalid chat_template_kwargs_json:"),
            "{error}"
        );
    }
}

/// Only a tensor-less identity payload changes the request salt. A side with
/// pixels or a grid has its identity in `mm_features`.
#[test]
fn the_engine_keeps_the_request_salt_beside_the_media_identity() {
    let tensor = |shape: &[u32], dtype: &str| vllm::TensorData {
        shape: shape.to_vec(),
        dtype: dtype.to_string(),
        payload: Some(vllm::tensor_data::Payload::Inline(Bytes::from(vec![0; 24]))),
    };
    let no_hashes = vllm::MultimodalInputs::default();
    let identity = vllm::MultimodalInputs {
        mm_hashes: vec!["h1".to_string()],
        ..Default::default()
    };
    let grid = vllm::MultimodalInputs {
        mm_placeholders: vec![vllm::PlaceholderRange {
            offset: 1,
            length: 2,
        }],
        model_specific_tensors: HashMap::from([(
            "image_grid_thw".to_string(),
            tensor(&[1, 3], "int64"),
        )]),
        ..identity.clone()
    };
    let pixels = vllm::MultimodalInputs {
        pixel_values: Some(tensor(&[1, 6], "float32")),
        ..grid.clone()
    };
    for salt in [None, Some("tenant-a".to_string())] {
        let composed = engine_cache_salt(salt.clone(), &identity.mm_hashes).expect("a salt");
        assert_ne!(composed, salt);
        for (media, expected) in [
            (&no_hashes, &salt),
            (&identity, &composed),
            (&grid, &salt),
            (&pixels, &salt),
        ] {
            let mut req = tokenized_req(vllm::SamplingParams::default());
            req.cache_salt.clone_from(&salt);
            req.mm_inputs = Some(media.clone());
            req.kv_transfer_params_json = Some("{}".to_string());
            let request =
                translate_request(req, 4096, ModelDtype::BFloat16, &EosTokenIds::default())
                    .expect("translated");
            assert_eq!(&request.cache_salt, expected, "{salt:?} {media:?}");
        }
    }
}

/// The prompt count the usage reports is the request's own until the engine's
/// prefill stats report one: an engine whose first output carries none bills
/// the prompt the gateway sent, not zero; one that reports a count has the
/// last word, on the chunk and on the terminal `Complete` alike.
#[tokio::test]
async fn usage_prompt_count_is_the_requests_until_the_engine_reports_one() {
    use engine_zmq_client::protocol::vllm::stats::PrefillStats;
    fn prompt_tokens_of(response: &vllm::GenerateResponse) -> u32 {
        match &response.response {
            Some(vllm::generate_response::Response::Chunk(chunk)) => chunk.prompt_tokens,
            Some(vllm::generate_response::Response::Complete(complete)) => complete.prompt_tokens,
            None => panic!("expected a chunk or a complete, got an empty response"),
        }
    }
    let (client, _engine, _dir) = connected_pair(RuntimeType::Vllm).await;
    for (index, reported, expected) in [(0, None, 3), (1, Some(7), 7)] {
        let request = vllm::GenerateRequest {
            request_id: format!("usage-{index}"),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    ..Default::default()
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(2),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let mut streams = client.generate_vllm_streams(request).await.unwrap();
        let stream = &mut streams[0];
        let chunk = stream
            .map_output(EngineCoreOutput {
                new_token_ids: vec![10],
                prefill_stats: reported.map(|num_prompt_tokens| PrefillStats {
                    num_prompt_tokens,
                    num_computed_tokens: num_prompt_tokens,
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            prompt_tokens_of(&chunk),
            expected,
            "the first chunk with prefill stats {reported:?}"
        );
        let complete = stream
            .map_output(EngineCoreOutput {
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            prompt_tokens_of(&complete),
            expected,
            "the complete with prefill stats {reported:?}"
        );
    }
}

/// vLLM's `sanitize_message`, case by case: addresses, a traceback and paths go.
#[test]
fn a_validation_error_is_cleaned_as_vllm_cleans_it() {
    for (raw, cleaned) in [
        ("bad <Grammar object at 0x7f3a2bC0>", "bad <Grammar object>"),
        (
            "bad\n  File \"/srv/app/x.py\", line 3, in compile\n    raise ValueError()",
            "bad",
        ),
        (
            "cannot open /usr/lib/x86_64/libxgrammar.so now",
            "cannot open <path> now",
        ),
        (
            "/build/cpp/json_schema_converter.cc:4944: Invalid range",
            "<path>:4944: Invalid range",
        ),
        ("  plain words  ", "plain words"),
    ] {
        assert_eq!(sanitize_message(raw), cleaned, "{raw:?}");
    }
}

/// A failed compile is refused naming the grammar even when its reason is empty.
#[test]
fn a_failed_compile_with_no_reason_is_still_a_refused_constraint() {
    for raw in [
        "Invalid structured outputs: ",
        "Invalid structured outputs:   ",
        "Invalid structured outputs:",
    ] {
        let status = validation_error_status(raw);
        assert!(smg_grpc_client::is_constraint_refusal(&status), "{raw:?}");
        assert_eq!(
            status.message(),
            "Invalid structured outputs: the grammar failed to compile:",
            "{raw:?}"
        );
    }
}

/// Only a message that starts with the compile prefix is a refusal; one naming it mid-message is not.
#[test]
fn a_validation_error_naming_the_prefix_mid_message_is_no_refusal() {
    let status = validation_error_status("x: Invalid structured outputs: y");
    assert!(!smg_grpc_client::is_constraint_refusal(&status));
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(status.message(), "x: Invalid structured outputs: y");
}

/// A structural tag that is a JSON answer's schema alone reaches an engine
/// whose backend is pinned to another name than the tags are spelled for as
/// that schema, its keys in the order written; a call's tag by its
/// `structures` and `triggers`, the spelling that backend reads, reaches it
/// as it came.
#[tokio::test]
async fn an_answer_tag_reaches_a_pinned_other_backend_as_its_schema() {
    use engine_zmq_client::protocol::vllm::structured_outputs::StructuredOutputConstraint;
    use vllm::sampling_params::Constraint;

    use crate::test_support::{
        answer_tag, pinned_other_backend, structures_call_tag, ANSWER_SCHEMA,
    };

    let (client, engine, _dir) = connected_pair(RuntimeType::Vllm).await;
    client.set_structured_outputs_support(pinned_other_backend());
    let (mut input, _output) = engine.split();
    let mut streams = Vec::new();
    for (id, tag, schema) in [
        ("answer", answer_tag(), Some(ANSWER_SCHEMA)),
        ("call", structures_call_tag(), None),
    ] {
        let req = vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(8),
                constraint: Some(Constraint::StructuralTag(tag.clone())),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        streams.push(client.generate_vllm_streams(req).await.expect(id));
        let EngineInbound::Add(sent) = input.recv().await.unwrap() else {
            panic!("{id}: expected an add request");
        };
        let constraint = sent
            .sampling_params
            .and_then(|sp| sp.structured_outputs)
            .expect("structured outputs")
            .constraint;
        // The text, not the value: two JSON objects compare equal whatever
        // the order of their keys.
        match (constraint, schema) {
            (StructuredOutputConstraint::Json(sent), Some(schema)) => {
                assert_eq!(sent.to_string(), schema, "{id}");
            }
            (StructuredOutputConstraint::StructuralTag(sent), None) => assert_eq!(sent, tag),
            (other, _) => panic!("{id}: the engine got {other:?}"),
        }
    }
}

/// The refusal of 129 distinct stop ids: vLLM's words, then what the count
/// holds.
const TOO_MANY_STOP_IDS: &str = "Too many stop_token_ids: 129. The max number is 128. \
    The count includes the model's EOS token ids and single-token stop strings, which are \
    sent as stop_token_ids.";

/// vLLM's own count: 128 distinct stop ids pass, 129 are refused, and a
/// duplicate counts once.
#[test]
fn at_most_128_distinct_stop_ids_pass() {
    let ids = |n: u32| (0..n).collect::<Vec<u32>>();
    assert_eq!(refuse_too_many_stop_token_ids(&ids(128), 128), Ok(()));
    assert_eq!(
        refuse_too_many_stop_token_ids(&[ids(128), ids(128)].concat(), 128),
        Ok(())
    );
    assert_eq!(
        refuse_too_many_stop_token_ids(&ids(129), 128),
        Err(TOO_MANY_STOP_IDS.to_string())
    );
}

/// The cap holds on a connection unless every engine names a release no
/// later than 0.34.0.
#[test]
fn stop_ids_are_capped_unless_every_engine_predates_the_cap() {
    for (versions, capped) in [
        (&["0.31.0"][..], false),
        (&["0.34.0"], false),
        (&["0.34.0rc1"], false),
        (&["0.34.0.post1+cu129"], false),
        (&["0.34.1rc0"], true),
        (&["0.34.1rc1.dev12+gabc"], true),
        (&["0.34.2"], true),
        (&["0.35.0"], true),
        (&["0.35.0rc1"], true),
        (&["1.0.0"], true),
        (&["dev"], true),
        (&["0.34"], true),
        (&["0.34.0", "0.35.0"], true),
        (&["0.34.0", "dev"], true),
    ] {
        let ranks = (0..).zip(versions.iter().copied());
        let caps = StopIdCaps::declared(ranks.map(|(rank, version)| (Some(rank), version)));
        assert_eq!(caps.some_rank_held(), capped, "{versions:?}");
    }
}

/// A request is held to the cap of every rank it may be sent to: a pinned
/// one to its rank's, the servicer's own on a rank it launched, at most the
/// default on another; any other request to the strictest.
#[test]
fn a_request_is_held_to_the_cap_of_every_rank_it_may_be_sent_to() {
    let mixed = [(Some(0), "0.34.0"), (Some(1), "0.35.0")];
    let capped = [(Some(0), "0.35.0")];
    let two = [(Some(0), "0.35.0"), (Some(1), "0.35.0")];
    let remote_before_the_cap = [(Some(0), "0.35.0"), (Some(1), "0.34.0")];
    // (the ranks and their releases, the cap the servicer set and the ranks
    // it launched, the rank a request is pinned to, its cap)
    for (engines, set, pin, cap) in [
        (&mixed[..], None, None, Some(128)),
        (&mixed, None, Some(1), Some(128)),
        (&mixed, None, Some(0), None),
        (&mixed, Some((64, None)), Some(0), None),
        (
            &[(None, "0.34.0"), (Some(1), "0.35.0")],
            None,
            None,
            Some(128),
        ),
        (&[(Some(0), "0.34.0")], None, None, None),
        (&capped, Some((64, None)), Some(0), Some(64)),
        (&capped, Some((256, None)), None, Some(256)),
        (&capped, Some((64, Some(0))), None, Some(64)),
        (&capped, Some((256, Some(0))), Some(0), Some(128)),
        (&two, Some((256, Some(1))), Some(0), Some(256)),
        (&two, Some((256, Some(1))), Some(1), Some(128)),
        (&two, Some((256, Some(1))), None, Some(128)),
        (&two, Some((64, Some(1))), Some(1), Some(64)),
        (&two, Some((256, Some(2))), None, Some(256)),
        (
            &remote_before_the_cap,
            Some((256, Some(1))),
            None,
            Some(256),
        ),
        (
            &[(Some(0), "0.35.0"), (None, "0.35.0")],
            Some((256, Some(1))),
            None,
            Some(128),
        ),
    ] {
        let caps = StopIdCaps::declared(engines.iter().copied());
        if let Some((max, local_ranks)) = set {
            caps.set_max(max, local_ranks);
        }
        assert_eq!(caps.cap_for(pin), cap, "{engines:?} {set:?} {pin:?}");
    }
}

/// Only a vLLM connection is held to the cap: another engine's version names
/// no vLLM release.
#[tokio::test]
async fn only_a_vllm_connection_is_held_to_the_stop_id_cap() {
    for (runtime, ready, capped) in [
        (RuntimeType::Vllm, ready_of("dev"), true),
        (RuntimeType::Sglang, sglang_ready_response(), false),
    ] {
        let version = ready.vllm_version.clone();
        let (client, _engine, _dir) = connected_pair_declaring(runtime, ready).await;
        assert_eq!(client.stop_token_ids_capped(), capped, "{version}");
    }
}

fn ready_of(vllm_version: &str) -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        vllm_version: vllm_version.to_string(),
        ..default_ready_response()
    }
}

/// A request of the stop ids `ids` and the stop strings `stop`.
fn stop_ids_req(request_id: &str, ids: Vec<u32>, stop: &[&str]) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: request_id.to_string(),
        ..tokenized_req(vllm::SamplingParams {
            max_tokens: Some(8),
            stop_token_ids: ids,
            stop: stop.iter().map(|stop| stop.to_string()).collect(),
            ..Default::default()
        })
    }
}

/// The id of the next add-request the engine receives and how many distinct
/// stop ids it carries, an abort of a dropped stream passed over. Read off
/// the payload: from 0.34 on the prompt ids are an array the mock's typed
/// decoder does not read.
async fn received_stop_ids(engine: &mut MockEngine) -> (String, usize) {
    loop {
        let frames = engine.recv_request().await.unwrap();
        if EngineCoreRequestType::from_frame(&frames[0]) != Some(EngineCoreRequestType::Add) {
            continue;
        }
        let fields = decode_value(&frames[1]).unwrap();
        let ids = fields[3]["stop_token_ids"].as_array().unwrap();
        let distinct = ids.iter().map(|id| id.as_u64()).collect::<HashSet<_>>();
        return (fields[0].as_str().unwrap().to_string(), distinct.len());
    }
}

/// On a 0.35 engine the stop ids are counted as the engine counts them, on
/// what it is sent: the extra EOS ids the client holds and a single-token stop
/// string take a slot each. A request with 129 is the caller's error in
/// vLLM's words and is never sent, nor any choice of it; one with 128 is the
/// first the engine receives.
#[tokio::test]
async fn a_0_35_engine_is_sent_at_most_128_distinct_stop_ids() {
    let dir = tempfile::tempdir().unwrap();
    // The extra EOS ids (500, 501) join every request.
    let (client, mut engine) = connected_pair_declaring_in(
        dir.path(),
        RuntimeType::Vllm,
        ready_of("0.35.0"),
        EosTokenIds::new(Some(2), vec![500, 501]),
    )
    .await;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let caller_ids = |n: u32| (2000..2000 + n).collect::<Vec<u32>>();
    // (rid, the caller's ids, stop strings, choices, sent): the sent row
    // last, so an add a refused row let through is the one read.
    for (rid, ids, stop, n, sent) in [
        ("ids-129", caller_ids(127), &[][..], 1, false),
        ("string-129", caller_ids(126), &["."], 1, false),
        ("n2-129", caller_ids(127), &[], 2, false),
        ("ids-128", caller_ids(126), &[], 1, true),
    ] {
        // As a caller prepares a request for this client.
        let mut req = stop_ids_req(rid, ids, stop);
        req.sampling_params.as_mut().unwrap().n = n;
        take_vllm_string_stops(req.sampling_params.as_mut().unwrap(), Some(&tokenizer));
        let result = client.generate_vllm(req).await;
        if sent {
            let _stream = result.expect("sent");
            assert_eq!(received_stop_ids(&mut engine).await, (rid.to_string(), 128));
        } else {
            let error = result.err().expect("refused");
            assert_eq!(error.code(), tonic::Code::InvalidArgument, "{rid}");
            assert_eq!(error.message(), TOO_MANY_STOP_IDS, "{rid}");
        }
    }
}

/// A 0.35 engine whose cap the servicer set is held to that cap: a lowered
/// one refuses what vLLM's default would send, and a raised one sends what
/// the default would refuse. Where a rank was launched elsewhere, only a
/// lowered cap holds.
#[tokio::test]
async fn a_0_35_engine_is_held_to_the_cap_the_servicer_sets() {
    // (the cap set, the ranks the servicer launched, the count sent, the cap
    // that refuses it or `None` when it reaches the engine)
    for (max, local_ranks, count, refused_over) in [
        (64, None, 65, Some(64)),
        (256, None, 129, None),
        (64, Some(0), 65, Some(64)),
        (256, Some(0), 129, Some(128)),
    ] {
        let (client, mut engine, _dir) =
            connected_pair_declaring(RuntimeType::Vllm, ready_of("0.35.0")).await;
        client.set_max_stop_token_ids(max, local_ranks);
        let req = stop_ids_req("r", (2000..2000 + count).collect(), &[]);
        let result = client.generate_vllm(req).await;
        let row = format!("{max} {local_ranks:?}");
        match refused_over {
            None => {
                let _stream = result.expect("sent");
                assert_eq!(
                    received_stop_ids(&mut engine).await,
                    ("r".to_string(), count as usize),
                    "{row}"
                );
            }
            Some(held) => {
                let error = result.err().expect(&row);
                assert_eq!(error.code(), tonic::Code::InvalidArgument, "{row}");
                let refusal =
                    format!("Too many stop_token_ids: {count}. The max number is {held}.");
                assert!(
                    error.message().starts_with(&refusal),
                    "{row}: {}",
                    error.message()
                );
            }
        }
    }
}

/// On a release before the cap, a request of 129 distinct stop ids reaches
/// the engine as it always has.
#[tokio::test]
async fn an_engine_before_the_cap_is_sent_129_stop_ids() {
    for version in ["0.31.0", "0.34.0"] {
        let (client, mut engine, _dir) =
            connected_pair_declaring(RuntimeType::Vllm, ready_of(version)).await;
        let req = stop_ids_req("r", (2000..2129).collect(), &[]);
        let _stream = client.generate_vllm(req).await.expect("sent");
        assert_eq!(
            received_stop_ids(&mut engine).await,
            ("r".to_string(), 129),
            "{version}"
        );
    }
}

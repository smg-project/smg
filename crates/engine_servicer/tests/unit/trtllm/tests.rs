use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_msgpack, encode_msgpack},
    mock_engine::{
        connect_to_frontend, default_ready_response, MockEngineInput, MockEngineOutput,
        MOCK_DEADLINE,
    },
    protocol::{
        handshake::EngineCoreReadyResponse,
        sglang::output::{BatchTokenIDSlimOutput, MatchedStop},
        trtllm::request::{
            TrtllmGenerateReqInput, TrtllmRequestType, GENERATE_REQ_TAG, GENERATE_WIRE_FIELDS,
            SAMPLING_PARAMS_TAG, SAMPLING_WIRE_FIELDS,
        },
    },
    EngineId,
};
use futures::StreamExt;
use smg_grpc_client::{
    common_proto as common,
    trtllm_proto::{self as trt, trtllm_service_client::TrtllmServiceClient},
};
use tonic::{transport::Channel, Code};

use super::*;
use crate::{
    kv_events,
    testing::{handshake_address, servicer_config, Bounded},
};

fn model_info() -> TrtllmModelInfo {
    TrtllmModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        max_input_len: 4096,
        max_seq_len: 8192,
        vocab_size: 1024,
        eos_token_ids: vec![999],
        backend: "pytorch".to_string(),
        trtllm_version: "1.3.0".to_string(),
        tensor_parallel_size: 2,
        pipeline_parallel_size: 1,
        context_parallel_size: 1,
        data_parallel_size: 1,
        guided_decoding_backend: "xgrammar".to_string(),
        structural_tag_vocabulary: "older".to_string(),
        max_running_requests: 64,
        ..Default::default()
    }
}

fn config(dir: &std::path::Path, handshake: &str, model: TrtllmModelInfo) -> TrtllmServicerConfig {
    TrtllmServicerConfig {
        servicer: servicer_config(dir, handshake),
        model,
    }
}

fn declared_layouts() -> BTreeMap<String, Vec<String>> {
    let names = |fields: &[&str]| fields.iter().map(|f| f.to_string()).collect::<Vec<_>>();
    BTreeMap::from([
        (GENERATE_REQ_TAG.to_string(), names(&GENERATE_WIRE_FIELDS)),
        (
            SAMPLING_PARAMS_TAG.to_string(),
            names(&SAMPLING_WIRE_FIELDS),
        ),
    ])
}

fn ready_response() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        positional_layouts: declared_layouts(),
        ..default_ready_response()
    }
}

async fn wait_until(mut condition: impl FnMut() -> bool) {
    for _ in 0..400 {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("condition not met within 10s");
}

async fn grpc_channel(address: impl std::fmt::Display) -> Channel {
    Channel::from_shared(format!("http://{address}"))
        .expect("grpc address")
        .timeout(MOCK_DEADLINE)
        .connect()
        .await
        .expect("grpc client")
}

struct Harness {
    server: TrtllmServicerServer,
    engine_in: MockEngineInput,
    engine_out: MockEngineOutput,
    client: TrtllmServiceClient<Channel>,
    _dir: tempfile::TempDir,
}

async fn harness_with(model: TrtllmModelInfo, ready: EngineCoreReadyResponse) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let server = TrtllmServicerServer::start(config(dir.path(), &handshake, model))
        .expect("servicer starts");
    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready)
        .await
        .expect("mock shim handshake");
    wait_until(|| server.engine_ready()).await;
    let client = TrtllmServiceClient::new(grpc_channel(server.address()).await);
    let (engine_in, engine_out) = engine.split();
    Harness {
        server,
        engine_in,
        engine_out,
        client,
        _dir: dir,
    }
}

async fn harness(model: TrtllmModelInfo) -> Harness {
    harness_with(model, ready_response()).await
}

fn batch(
    rid: &str,
    tokens: Vec<u32>,
    completion_tokens: u32,
    finish: Option<&str>,
    matched: Option<MatchedStop>,
) -> BatchTokenIDSlimOutput {
    BatchTokenIDSlimOutput {
        rids: vec![rid.into()],
        output_ids: vec![tokens],
        finished_reasons: vec![finish.unwrap_or_default().to_string()],
        finished_messages: vec![None],
        finished_matched: vec![matched],
        prompt_tokens: vec![3],
        completion_tokens: vec![completion_tokens],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![Vec::new()],
        output_token_logprobs_idx: vec![Vec::new()],
        engine_index: 0,
        num_running: 1,
        num_waiting: 0,
        kv_used_tokens: 10,
        kv_total_tokens: 100,
        finished_status: vec![None],
        ..Default::default()
    }
}

async fn send(engine_out: &mut MockEngineOutput, batch: &BatchTokenIDSlimOutput) {
    engine_out
        .send_frames(vec![Bytes::from(encode_msgpack(batch).unwrap())])
        .await
        .unwrap();
}

async fn recv_add(engine: &mut MockEngineInput) -> (TrtllmGenerateReqInput, Vec<Bytes>) {
    let mut frames = engine.recv_frames().await.unwrap();
    assert_eq!(
        TrtllmRequestType::from_frame(frames[0].as_ref()),
        Some(TrtllmRequestType::Add)
    );
    let request = decode_msgpack(frames[1].as_ref()).unwrap();
    (request, frames.split_off(2))
}

async fn recv_abort(engine: &mut MockEngineInput) -> Vec<String> {
    let frames = engine.recv_frames().await.unwrap();
    assert_eq!(
        TrtllmRequestType::from_frame(frames[0].as_ref()),
        Some(TrtllmRequestType::Abort)
    );
    decode_msgpack(frames[1].as_ref()).unwrap()
}

fn generate_request(id: &str, streaming: bool) -> trt::GenerateRequest {
    trt::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(trt::TokenizedInput {
            original_text: String::new(),
            input_token_ids: vec![1, 2, 3],
            query_token_ids: vec![],
        }),
        sampling_config: Some(trt::SamplingConfig {
            beam_width: 1,
            num_return_sequences: 1,
            seed: Some(7),
            ..Default::default()
        }),
        output_config: Some(trt::OutputConfig {
            exclude_input_from_output: true,
            ..Default::default()
        }),
        max_tokens: 8,
        streaming,
        ..Default::default()
    }
}

fn chunk(response: trt::GenerateResponse) -> trt::GenerateStreamChunk {
    match response.response {
        Some(trt::generate_response::Response::Chunk(chunk)) => chunk,
        other => panic!("expected a chunk, got {other:?}"),
    }
}

fn complete(response: trt::GenerateResponse) -> trt::GenerateComplete {
    match response.response {
        Some(trt::generate_response::Response::Complete(complete)) => complete,
        other => panic!("expected a complete, got {other:?}"),
    }
}

async fn assert_engine_idle(engine_in: &mut MockEngineInput) {
    assert!(
        tokio::time::timeout(Duration::from_millis(200), engine_in.recv())
            .await
            .is_err(),
        "nothing should have reached the engine"
    );
}

#[tokio::test]
async fn streaming_generate_maps_steps_to_chunks_and_a_complete() {
    let mut h = harness(model_info()).await;
    let mut stream = h
        .client
        .generate(generate_request("r1", true))
        .await
        .expect("generate")
        .into_inner();

    assert_eq!(h.server.active_requests(), 1);
    h.server.set_serving(false);
    let status = h
        .client
        .generate(generate_request("late", true))
        .await
        .expect_err("draining");
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(h.server.active_requests(), 1);
    let (request, aux) = recv_add(&mut h.engine_in).await;
    assert_eq!(request.rid, "r1");
    assert_eq!(request.input_ids, vec![1, 2, 3]);
    assert_eq!(request.sampling.max_tokens, 8);
    assert_eq!(request.sampling.seed, Some(7));
    assert_eq!(request.sampling.temperature, Some(1.0));
    assert_eq!(request.sampling.top_p, Some(1.0));
    assert!(request.streaming);
    assert_eq!(request.image_frames, 0);
    assert!(aux.is_empty());

    send(&mut h.engine_out, &batch("r1", vec![10], 1, None, None)).await;
    send(
        &mut h.engine_out,
        &batch(
            "r1",
            vec![11],
            2,
            Some("stop"),
            Some(MatchedStop::TokenId(11)),
        ),
    )
    .await;

    let first = stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(first.request_id, "r1");
    let first = chunk(first);
    assert_eq!(first.token_ids, vec![10]);
    assert_eq!(first.sequence_index, 0);
    assert_eq!(first.prompt_tokens, 3);
    assert_eq!(
        chunk(stream.message().bounded().await.unwrap().unwrap()).token_ids,
        vec![11]
    );
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(done.output_token_ids, vec![10, 11]);
    assert_eq!(done.prompt_tokens, 3);
    assert_eq!(done.completion_tokens, 2);
    assert_eq!(done.sequence_index, 0);
    assert_eq!(
        done.matched_stop,
        Some(trt::generate_complete::MatchedStop::MatchedTokenId(11))
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn non_streaming_generate_delivers_only_the_complete() {
    let mut h = harness(model_info()).await;
    let mut stream = h
        .client
        .generate(generate_request("r2", false))
        .await
        .expect("generate")
        .into_inner();
    let (request, _) = recv_add(&mut h.engine_in).await;
    assert!(
        request.streaming,
        "the engine streams for both kinds of client"
    );
    send(&mut h.engine_out, &batch("r2", vec![10], 1, None, None)).await;
    send(
        &mut h.engine_out,
        &batch("r2", vec![11, 12], 3, Some("length"), None),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.output_token_ids, vec![10, 11, 12]);
    assert!(done.matched_stop.is_none());
    assert!(stream.message().bounded().await.unwrap().is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn images_ride_as_frames_behind_the_request() {
    let mut h = harness(model_info()).await;
    let mut req = generate_request("img", true);
    req.multimodal_input = Some(trt::MultimodalInput {
        image_data: vec![Bytes::from_static(b"first"), Bytes::from_static(b"second")],
    });
    let _stream = h.client.generate(req).await.expect("generate").into_inner();
    let (request, aux) = recv_add(&mut h.engine_in).await;
    assert_eq!(request.image_frames, 2);
    assert_eq!(
        aux,
        vec![Bytes::from_static(b"first"), Bytes::from_static(b"second")]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn abort_rpc_cancels_an_in_flight_stream() {
    let mut h = harness(model_info()).await;
    let mut stream = h
        .client
        .generate(generate_request("r4", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r4", vec![10], 1, None, None)).await;
    assert_eq!(
        chunk(stream.message().bounded().await.unwrap().unwrap()).token_ids,
        vec![10]
    );

    let response = h
        .client
        .abort(trt::AbortRequest {
            request_id: "r4".to_string(),
        })
        .await
        .expect("abort")
        .into_inner();
    assert!(response.success);
    assert_eq!(response.message, "Request r4 aborted");
    let aborted = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(aborted.finish_reason, "abort");
    assert_eq!(aborted.output_token_ids, vec![10]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r4".to_string()]);
    let unknown = h
        .client
        .abort(trt::AbortRequest {
            request_id: "never".to_string(),
        })
        .await
        .expect("abort of an unknown id")
        .into_inner();
    assert!(!unknown.success);
    assert_eq!(unknown.message, "Request never not found");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_abort_ends_each_choice_of_a_fan_out_with_its_own_index() {
    let mut h = harness(model_info()).await;
    let mut req = generate_request("r7", true);
    req.sampling_config.as_mut().unwrap().num_return_sequences = 2;
    let mut stream = h.client.generate(req).await.expect("generate").into_inner();
    recv_add(&mut h.engine_in).await;
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r7-1", vec![21], 1, None, None)).await;
    assert_eq!(
        chunk(stream.message().bounded().await.unwrap().unwrap()).token_ids,
        vec![21]
    );

    let response = h
        .client
        .abort(trt::AbortRequest {
            request_id: "r7".to_string(),
        })
        .await
        .expect("abort")
        .into_inner();
    assert!(response.success);
    let mut terminals = [
        complete(stream.message().bounded().await.unwrap().unwrap()),
        complete(stream.message().bounded().await.unwrap().unwrap()),
    ];
    terminals.sort_by_key(|done| done.sequence_index);
    let seen: Vec<_> = terminals
        .iter()
        .map(|done| {
            (
                done.sequence_index,
                done.finish_reason.clone(),
                done.output_token_ids.clone(),
            )
        })
        .collect();
    assert_eq!(
        seen,
        vec![
            (0, "abort".to_string(), vec![]),
            (1, "abort".to_string(), vec![21])
        ]
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    let mut aborted = recv_abort(&mut h.engine_in).await;
    while aborted.len() < 2 {
        aborted.extend(recv_abort(&mut h.engine_in).await);
    }
    aborted.sort();
    assert_eq!(aborted, vec!["r7-0".to_string(), "r7-1".to_string()]);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn duplicate_in_flight_request_ids_are_refused() {
    let mut h = harness(model_info()).await;
    let _stream = h
        .client
        .generate(generate_request("dup", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let status = h
        .client
        .generate(generate_request("dup", true))
        .await
        .expect_err("duplicate id");
    assert_eq!(status.code(), Code::AlreadyExists);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn choices_fan_out_under_the_parent_id() {
    let mut h = harness(model_info()).await;
    let mut req = generate_request("p", true);
    req.sampling_config.as_mut().unwrap().num_return_sequences = 2;
    let mut stream = h.client.generate(req).await.expect("generate").into_inner();
    let (first, _) = recv_add(&mut h.engine_in).await;
    let (second, _) = recv_add(&mut h.engine_in).await;
    let mut rids = vec![first.rid.clone(), second.rid.clone()];
    rids.sort();
    assert_eq!(rids, vec!["p-0".to_string(), "p-1".to_string()]);
    let mut seeds = vec![first.sampling.seed, second.sampling.seed];
    seeds.sort();
    assert_eq!(seeds, vec![Some(7), Some(8)]);

    send(
        &mut h.engine_out,
        &batch("p-1", vec![21], 1, Some("stop"), None),
    )
    .await;
    let response = stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(response.request_id, "p");
    let first_out = chunk(response);
    assert_eq!(first_out.sequence_index, 1);
    assert_eq!(first_out.token_ids, vec![21]);
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.sequence_index, 1);
    send(
        &mut h.engine_out,
        &batch("p-0", vec![20], 1, Some("stop"), None),
    )
    .await;
    assert_eq!(
        chunk(stream.message().bounded().await.unwrap().unwrap()).sequence_index,
        0
    );
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.sequence_index, 0);
    assert_eq!(done.output_token_ids, vec![20]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_shutdown_ends_an_open_stream_with_unavailable_not_an_abort_completion() {
    let mut h = harness(model_info()).await;
    let mut stream = h
        .client
        .generate(generate_request("r8", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r8", vec![10], 1, None, None)).await;
    assert_eq!(
        chunk(stream.message().bounded().await.unwrap().unwrap()).token_ids,
        vec![10]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
    let status = stream
        .message()
        .bounded()
        .await
        .expect_err("a shutdown ends the stream with a status, not a completion");
    assert_eq!(status.code(), Code::Unavailable);
    assert!(
        status.message().contains("shutting down"),
        "{}",
        status.message()
    );
    assert!(!h.server.running());
}

#[tokio::test]
async fn a_shutdown_keeps_the_completion_of_a_choice_the_engine_had_finished() {
    let mut h = harness(model_info()).await;
    let mut stream = h
        .client
        .generate(generate_request("r11", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("r11", vec![10], 1, Some("length"), None),
    )
    .await;
    assert_eq!(
        chunk(stream.message().bounded().await.unwrap().unwrap()).token_ids,
        vec![10]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
    let done = complete(
        stream
            .message()
            .bounded()
            .await
            .expect("the completion the engine had already produced, not a status")
            .expect("a completion, not the end of the stream"),
    );
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.output_token_ids, vec![10]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert!(!h.server.running());
}

/// Driven poll by poll with no transport, so the shutdown lands between the `Complete` and the
/// poll that ends the stream; without the choice dropping its engine stream as the `Complete`
/// goes out, this ends with a status.
#[tokio::test]
async fn a_shutdown_after_the_engines_completion_ends_the_stream_cleanly() {
    let mut h = harness(model_info()).await;
    let mut stream = generate::generate(&h.server.state, generate_request("r12", true), None)
        .await
        .expect("generate");
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("r12", vec![10], 1, Some("length"), None),
    )
    .await;
    assert_eq!(
        chunk(stream.next().bounded().await.unwrap().unwrap()).token_ids,
        vec![10]
    );
    let done = complete(stream.next().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.output_token_ids, vec![10]);
    h.server
        .state
        .shared
        .registry
        .cancel_all()
        .expect("cancel_all");
    assert!(
        stream.next().bounded().await.is_none(),
        "a clean end after the completion, not a status"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn string_stops_reach_the_engine_and_its_match_comes_back() {
    let mut h = harness(model_info()).await;
    let mut request = generate_request("r3", false);
    request.stop = vec!["###".to_string()];
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let (request, _) = recv_add(&mut h.engine_in).await;
    assert_eq!(request.sampling.stop, vec!["###".to_string()]);
    send(
        &mut h.engine_out,
        &batch(
            "r3",
            vec![10, 11],
            2,
            Some("stop"),
            Some(MatchedStop::Text("###".to_string())),
        ),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(
        done.matched_stop,
        Some(trt::generate_complete::MatchedStop::MatchedStopStr(
            "###".to_string()
        ))
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn health_reports_ok_while_serving_and_the_drain_after() {
    let mut h = harness(model_info()).await;
    let status = h
        .client
        .health_check(trt::HealthCheckRequest {})
        .await
        .unwrap()
        .into_inner()
        .status;
    assert_eq!(status, "OK");
    h.server.set_serving(false);
    let status = h
        .client
        .health_check(trt::HealthCheckRequest {})
        .await
        .unwrap()
        .into_inner()
        .status;
    assert_eq!(status, "Draining");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn info_rpcs_report_the_launcher_facts_and_the_handshake() {
    let mut h = harness(model_info()).await;
    let model = h
        .client
        .get_model_info(trt::GetModelInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(model.model_id, "served");
    assert_eq!(model.max_input_len, 4096);
    assert_eq!(model.max_seq_len, 8192);
    assert_eq!(model.vocab_size, 1024);
    let info = h
        .client
        .get_server_info(trt::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.version, "1.3.0");
    assert_eq!(info.backend, "pytorch");
    assert_eq!(info.tensor_parallel_size, 2);
    assert_eq!(info.pipeline_parallel_size, 1);
    assert_eq!(info.context_parallel_size, 1);
    assert_eq!(info.world_size, 2);
    assert_eq!(info.structural_tag_vocabulary, "older");
    assert_eq!(info.constrained_decoding_start, "first_token");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let bare = TrtllmModelInfo {
        max_input_len: 0,
        max_seq_len: 0,
        served_model_name: String::new(),
        tensor_parallel_size: 0,
        pipeline_parallel_size: 0,
        context_parallel_size: 0,
        trtllm_version: String::new(),
        backend: String::new(),
        structural_tag_vocabulary: String::new(),
        ..model_info()
    };
    let ready = EngineCoreReadyResponse {
        max_model_len: 2048,
        tensor_parallel_size: 4,
        pipeline_parallel_size: 2,
        world_size: 8,
        vllm_version: "trtllm-1.4.0".to_string(),
        ..ready_response()
    };
    let mut h = harness_with(bare, ready).await;
    let model = h
        .client
        .get_model_info(trt::GetModelInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(model.model_id, "org/model");
    assert_eq!(model.max_input_len, 2048);
    assert_eq!(model.max_seq_len, 2048);
    let info = h
        .client
        .get_server_info(trt::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.version, "1.4.0");
    assert_eq!(info.backend, "tensorrt-llm");
    assert_eq!(info.tensor_parallel_size, 4);
    assert_eq!(info.pipeline_parallel_size, 2);
    assert_eq!(info.world_size, 8);
    assert_eq!(info.structural_tag_vocabulary, "");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_unimplemented_rpcs_say_why() {
    let mut h = harness(model_info()).await;
    let embed = h
        .client
        .embed(trt::EmbedRequest::default())
        .await
        .expect_err("no embed");
    assert_eq!(embed.code(), Code::Unimplemented);
    assert!(embed.message().contains("Embed"), "{embed}");
    let events = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("no publisher");
    assert_eq!(events.code(), Code::Unimplemented);
    assert_eq!(events.message(), kv_events::TRTLLM_DISABLED_MESSAGE);
    assert!(
        events.message().contains("loads_only")
            && events.message().contains("no publisher endpoint")
            && !events.message().contains("not implemented"),
        "{events}"
    );
    let bundle = h
        .client
        .get_tokenizer(common::GetTokenizerRequest::default())
        .await
        .expect_err("no tokenizer dir");
    assert_eq!(bundle.code(), Code::FailedPrecondition);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_connected_ranks_record_is_zero_filled_before_its_first_load_tail() {
    let h = harness(model_info()).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let record = kv_events::LoadSource::load(&source, Some(0)).expect("rank 0's record");
    assert_eq!(
        (
            record.running_requests,
            record.waiting_requests,
            record.token_usage
        ),
        (0, 0, 0.0)
    );
    assert_eq!(
        kv_events::LoadSource::load(&source, None).map(|record| record.running_requests),
        Some(0)
    );
    assert!(kv_events::LoadSource::load(&source, Some(1)).is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_idle_shims_record_stays_zero_filled_once_a_sibling_reports() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.data_parallel_size = 2;
    let mut config = config(dir.path(), &handshake, model);
    config.servicer.engine_count = 2;
    let server = TrtllmServicerServer::start(config).expect("servicer starts");
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        kv_cache_size_tokens: Some(100),
        ..ready_response()
    };
    let (first, second) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready(0)),
        connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready(1)),
    );
    let (mut rank0_in, mut rank0_out) = first.expect("shim 0 handshake").split();
    let (mut rank1_in, mut rank1_out) = second.expect("shim 1 handshake").split();
    wait_until(|| server.engine_ready()).await;
    let mut client = TrtllmServiceClient::new(grpc_channel(server.address()).await);

    let mut stream = client
        .generate(generate_request("r0", true))
        .await
        .expect("generate")
        .into_inner();
    let served: u32 = tokio::select! {
        _ = recv_add(&mut rank0_in) => 0,
        _ = recv_add(&mut rank1_in) => 1,
    };
    let out = if served == 0 {
        &mut rank0_out
    } else {
        &mut rank1_out
    };
    send(
        out,
        &BatchTokenIDSlimOutput {
            engine_index: served,
            ..batch("r0", vec![10], 1, None, None)
        },
    )
    .await;
    stream.message().bounded().await.unwrap().unwrap();
    let source = kv_events::LoadFromState(Arc::downgrade(&server.state));
    let served_rank = i32::try_from(served).unwrap();
    wait_until(|| {
        kv_events::LoadSource::load(&source, Some(served_rank))
            .is_some_and(|record| record.running_requests == 1)
    })
    .await;
    let idle = kv_events::LoadSource::load(&source, Some(1 - served_rank))
        .expect("the idle shim's record");
    assert_eq!(
        (
            idle.running_requests,
            idle.waiting_requests,
            idle.token_usage
        ),
        (0, 0, 0.0),
        "{idle:?}"
    );
    assert!(kv_events::LoadSource::load(&source, Some(2)).is_none());

    let loads = client
        .get_loads(smg_grpc_client::trtllm_proto::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    assert_eq!(loads.dp_rank_count, 2, "{loads:?}");
    assert_eq!(
        loads
            .loads
            .iter()
            .map(|load| (load.dp_rank, load.num_running_reqs, load.num_total_reqs))
            .collect::<Vec<_>>(),
        vec![
            (0, i32::from(served == 0), i32::from(served == 0)),
            (1, i32::from(served == 1), i32::from(served == 1))
        ]
    );
    assert!(loads
        .loads
        .iter()
        .all(|load| load.prefill_throughput.is_none()));
    assert_eq!(
        loads
            .loads
            .iter()
            .map(|load| (
                load.dp_rank,
                load.num_used_tokens,
                load.max_total_num_tokens
            ))
            .collect::<Vec<_>>(),
        vec![
            (0, if served == 0 { 10 } else { 0 }, 100),
            (1, if served == 1 { 10 } else { 0 }, 100)
        ]
    );
    for load in &loads.loads {
        let pushed = kv_events::LoadSource::load(&source, Some(load.dp_rank))
            .expect("the rank's pushed record");
        assert_eq!(
            (pushed.num_used_tokens, pushed.max_total_num_tokens),
            (Some(load.num_used_tokens), Some(load.max_total_num_tokens)),
            "{pushed:?}"
        );
        let mut from_push = openai_protocol::worker::SchedulerLoadSnapshot::from(&pushed);
        from_push.dp_rank = load.dp_rank;
        assert_eq!(
            format!(
                "{:?}",
                openai_protocol::worker::SchedulerLoadSnapshot::from(*load)
            ),
            format!("{from_push:?}")
        );
    }
    let named = client
        .get_loads(smg_grpc_client::trtllm_proto::GetLoadsRequest {
            dp_rank: Some(served_rank),
            include: vec![],
        })
        .await
        .expect("get_loads of one rank")
        .into_inner();
    assert_eq!(
        (
            named.dp_rank_count,
            named.loads.len(),
            named.loads[0].dp_rank
        ),
        (1, 1, served_rank)
    );

    drop(stream);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_engine_abort_is_the_callers_error() {
    let mut h = harness(model_info()).await;
    let mut stream = h
        .client
        .generate(generate_request("bad", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let refused = BatchTokenIDSlimOutput {
        finished_messages: vec![Some(
            "embedding_bias length (3) must match vocab_size".into(),
        )],
        finished_status: vec![Some(400)],
        ..batch("bad", vec![], 0, Some("abort"), None)
    };
    send(&mut h.engine_out, &refused).await;
    let error = stream.message().bounded().await.unwrap_err();
    assert_eq!(error.code(), Code::InvalidArgument);
    assert!(error.message().contains("embedding_bias"), "{error}");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn beam_search_and_an_unenforceable_constraint_are_refused_before_the_engine() {
    let mut h = harness(model_info()).await;
    let mut req = generate_request("beam", true);
    req.sampling_config.as_mut().unwrap().beam_width = 4;
    let status = h.client.generate(req).await.expect_err("beam search");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(status.message().contains("beam search"), "{status}");
    assert_engine_idle(&mut h.engine_in).await;
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness(TrtllmModelInfo {
        guided_decoding_backend: "none".to_string(),
        ..model_info()
    })
    .await;
    let mut req = generate_request("guided", true);
    req.guided_decoding = Some(trt::GuidedDecodingParams {
        guide_type: trt::guided_decoding_params::GuideType::JsonSchema as i32,
        guide: "{}".to_string(),
    });
    let status = h
        .client
        .generate(req)
        .await
        .expect_err("no grammar backend");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

/// The capability read at the handshake: a shim whose struct layout moved
/// under this servicer fails the link by name, before any request.
#[tokio::test]
async fn a_shim_whose_layout_moved_fails_the_link_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let server = TrtllmServicerServer::start(config(dir.path(), &handshake, model_info()))
        .expect("servicer starts");
    let mut layouts = declared_layouts();
    layouts.get_mut(SAMPLING_PARAMS_TAG).unwrap().swap(1, 2);
    let ready = EngineCoreReadyResponse {
        positional_layouts: layouts,
        ..default_ready_response()
    };
    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready).await;
    drop(engine);
    let started = Instant::now();
    loop {
        if let Some(error) = server.last_error().unwrap() {
            assert!(
                error.contains("`TrtllmSamplingParams` field 1 is `temperature` on this side"),
                "{error}"
            );
            break;
        }
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the link should have failed"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(!server.engine_ready());
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[test]
fn structured_outputs_support_follows_the_launcher_facts() {
    use engine_zmq_adapter::{
        ConstraintKinds, StructuredOutputsBackendConfig, StructuredOutputsSupport,
    };
    let support = |backend: &str| {
        structured_outputs_support(&TrtllmModelInfo {
            guided_decoding_backend: backend.to_string(),
            ..model_info()
        })
    };
    assert_eq!(support("none"), StructuredOutputsSupport::DISABLED);
    assert_eq!(
        support("xgrammar"),
        StructuredOutputsBackendConfig::Pinned(StructuredOutputBackend::Xgrammar).into()
    );
    assert_eq!(
        support("llguidance"),
        StructuredOutputsSupport::new(
            StructuredOutputsBackendConfig::Pinned(StructuredOutputBackend::Guidance),
            ConstraintKinds {
                json_schema: true,
                json_object: true,
                regex: true,
                ebnf: true,
                choice: false,
                structural_tag: false,
            },
        )
    );
    assert_eq!(support(""), StructuredOutputsBackendConfig::Other.into());
    let _ = Arc::new(());
}

#[test]
fn constrained_decoding_start_follows_the_launcher_facts() {
    let start = |backend: &str| {
        constrained_decoding_start(&TrtllmModelInfo {
            guided_decoding_backend: backend.to_string(),
            ..model_info()
        })
    };
    assert_eq!(start("xgrammar"), "first_token");
    assert_eq!(start("llguidance"), "first_token");
    assert_eq!(start("none"), "");
    assert_eq!(start(""), "");
    assert_eq!(start("another"), "");
}

#[tokio::test]
async fn the_loads_and_the_record_carry_the_servicers_estimate_of_queued_work_rate_and_hit_rate() {
    let mut h = harness(model_info()).await;
    let mut stream = h
        .client
        .generate(generate_request("r1", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut started = batch("r1", vec![10, 11, 12, 13], 4, None, None);
    started.cached_tokens = vec![1];
    started.num_waiting = 1;
    send(&mut h.engine_out, &started).await;
    assert_eq!(
        chunk(stream.message().bounded().await.unwrap().unwrap()).token_ids,
        vec![10, 11, 12, 13]
    );
    let second = h
        .client
        .generate(generate_request("r2", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;

    let loads = h
        .client
        .get_loads(smg_grpc_client::trtllm_proto::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    assert_eq!(loads.loads.len(), 1, "one entry per rank: {loads:?}");
    let rank0 = &loads.loads[0];
    assert_eq!((rank0.num_running_reqs, rank0.num_waiting_reqs), (1, 1));
    assert!(
        (rank0.cache_hit_rate - 1.0 / 3.0).abs() < 1e-9,
        "the rank cached one token in three: {rank0:?}"
    );
    assert!(
        rank0.gen_throughput > 0.0,
        "the rank streamed the tokens: {rank0:?}"
    );
    assert_eq!(
        rank0.num_waiting_uncached_tokens, 2,
        "the waiting request's three prompt tokens at the rank's hit rate: {rank0:?}"
    );
    assert!((rank0.utilization - rank0.token_usage).abs() < f64::EPSILON);

    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let record = kv_events::LoadSource::load(&source, Some(0)).expect("rank 0's record");
    assert_eq!((record.running_requests, record.waiting_requests), (1, 1));
    assert_eq!(
        record.waiting_uncached_tokens,
        Some(2),
        "the waiting request's three prompt tokens at the rank's hit rate: {record:?}"
    );
    assert_eq!(
        record.cache_hit_rate,
        Some(rank0.cache_hit_rate),
        "the record and GetLoads read the one estimate: {record:?}"
    );
    assert!(record.gen_throughput > 0.0, "{record:?}");

    drop(second);
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn prefill_capacity_is_measured_on_the_servicers_clock_and_published() {
    let mut h = harness(model_info()).await;
    let loads = &h.server.state.shared.loads;
    for (id, cached) in [("c1", 0), ("c2", 1)] {
        let mut stream = h
            .client
            .generate(generate_request(id, true))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h.engine_in).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        let mut done = batch(id, vec![10], 1, Some("length"), None);
        done.cached_tokens = vec![cached];
        done.num_running = 0;
        send(&mut h.engine_out, &done).await;
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!((loads.prefill_samples(0), loads.pending()), (2, 0));
    let polled = h
        .client
        .get_loads(trt::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rank0 = &polled.loads[0];
    let rate = rank0
        .prefill_throughput
        .expect("two samples calibrate the rank");
    assert!(rate > 0.0 && rate <= 125.0, "{rate} tokens per second");
    assert!((rank0.cache_hit_rate - 1.0 / 6.0).abs() < 1e-9);
    assert_eq!(rank0.num_waiting_uncached_tokens, 0);
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let record = kv_events::LoadSource::load(&source, Some(0)).expect("rank 0's record");
    assert_eq!(record.prefill_throughput, Some(rate));
    assert_eq!(record.waiting_uncached_tokens, Some(0));
    assert_eq!(record.cache_hit_rate, Some(rank0.cache_hit_rate));

    let mut first = h
        .client
        .generate(generate_request("q1", true))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut second = h
        .client
        .generate(generate_request("q2", true))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    assert_eq!(loads.pending(), 2);
    // A sample must clear the estimator's 1 ms rule: the batches below
    // follow their submits by more than that.
    tokio::time::sleep(Duration::from_millis(5)).await;
    let mut step = batch("q1", vec![10], 1, None, None);
    step.num_waiting = 1;
    send(&mut h.engine_out, &step).await;
    chunk(first.message().bounded().await.unwrap().unwrap());
    assert_eq!(loads.prefill_samples(0), 3, "q1 sampled");
    let busy = h
        .client
        .get_loads(trt::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(busy.loads[0].num_waiting_uncached_tokens, 3);
    let mut step = batch("q2", vec![11], 1, None, None);
    step.num_running = 2;
    send(&mut h.engine_out, &step).await;
    chunk(second.message().bounded().await.unwrap().unwrap());
    assert_eq!(loads.prefill_samples(0), 4, "q2 sampled behind q1");
    // Every request finishes on the shim's word (a stream dropped mid-flight
    // would send the shim an abort frame).
    for (id, stream) in [("q1", &mut first), ("q2", &mut second)] {
        send(
            &mut h.engine_out,
            &batch(id, Vec::new(), 1, Some("length"), None),
        )
        .await;
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.pending(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_burst_of_overlapping_prefills_reads_the_capacity_of_the_whole_batch() {
    let mut h = harness(model_info()).await;
    // A second channel: one carries at most 200 open streams.
    let mut second = TrtllmServiceClient::new(grpc_channel(h.server.address()).await);
    let loads = &h.server.state.shared.loads;
    let batch_time = Duration::from_millis(50);
    let started = Instant::now();
    let ids: Vec<String> = (0..256).map(|index| format!("b{index}")).collect();
    let mut streams = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        let client = if index % 2 == 0 {
            &mut h.client
        } else {
            &mut second
        };
        streams.push(
            client
                .generate(generate_request(id, true))
                .await
                .unwrap()
                .into_inner(),
        );
        recv_add(&mut h.engine_in).await;
    }
    assert_eq!(loads.pending(), 256);
    tokio::time::sleep(batch_time).await;
    for id in &ids {
        let mut done = batch(id, vec![10], 1, Some("length"), None);
        done.num_running = 256;
        send(&mut h.engine_out, &done).await;
    }
    for stream in &mut streams {
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.pending(), 0);
    let wall = started.elapsed().as_secs_f64();
    let samples = loads.prefill_samples(0);
    let polled = h
        .client
        .get_loads(trt::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("the burst calibrates the rank");
    assert_eq!(
        samples, 256,
        "every request of the burst is a sample ({rate} tokens per second)"
    );
    let floor = 768.0 / wall;
    assert!(
        rate <= 15_360.0 && rate >= floor,
        "{rate} tokens per second from {samples} samples, expected within [{floor}, 15360]"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_relays_rank_record_is_the_get_loads_entry_of_the_rank() {
    let mut h = harness(model_info()).await;
    let idle = h
        .client
        .get_loads(trt::GetLoadsRequest {
            dp_rank: Some(0),
            include: Vec::new(),
        })
        .await
        .unwrap()
        .into_inner();
    let load = &idle.loads[0];
    let mut expected = common::EngineLoad::from(load);
    expected.waiting_uncached_tokens =
        Some(u32::try_from(load.num_waiting_uncached_tokens).unwrap_or(0));
    let state = &h.server.state;
    assert_eq!(state.rank_load(Some(0)), Some(expected));
    assert_eq!(state.rank_load(None), state.rank_load(Some(0)));
    assert!(state.rank_load(Some(1)).is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_leftover_handshake_endpoint_does_not_fail_the_link() {
    use std::os::unix::net::{UnixListener, UnixStream};
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let endpoint = handshake.trim_start_matches("ipc://").to_string();
    // A bound-then-dropped listener leaves its socket file behind, as a
    // process that died without cleanup does.
    drop(UnixListener::bind(&endpoint).unwrap());
    let config = config(dir.path(), &handshake, model_info());
    let server = TrtllmServicerServer::start(config).unwrap();

    // Only the link's own bind answers a connect: the leftover refuses it.
    wait_until(|| {
        assert_eq!(
            server.last_error().unwrap(),
            None,
            "the link failed on the leftover"
        );
        UnixStream::connect(&endpoint).is_ok()
    })
    .await;

    server.stop(Duration::from_secs(5)).unwrap();
    assert!(
        std::fs::metadata(&endpoint).is_err(),
        "the handshake endpoint file outlived stop"
    );
}

#[tokio::test]
async fn pushed_load_age_tracks_staleness_and_idle_stays_fresh() {
    let mut h = harness(model_info()).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let cold = kv_events::LoadSource::load(&source, Some(0)).expect("cold placeholder");
    assert_eq!(
        (cold.running_requests, cold.age_ms, cold.dp_rank_count),
        (0, 0, Some(0))
    );

    let mut stream = h
        .client
        .generate(generate_request("trt-age", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(60)).await;
    let cold_pending = kv_events::LoadSource::load(&source, Some(0)).expect("cold pending");
    assert_eq!(
        (cold_pending.age_ms, cold_pending.dp_rank_count),
        (0, Some(0))
    );
    assert!(cold_pending.waiting_uncached_tokens.unwrap_or(0) > 0);

    let before_busy = Instant::now();
    send(
        &mut h.engine_out,
        &batch("trt-age", vec![10], 1, None, None),
    )
    .await;
    stream.message().bounded().await.unwrap().unwrap();
    let fresh_busy = kv_events::LoadSource::load(&source, Some(0)).expect("fresh busy");
    assert_eq!(fresh_busy.running_requests, 1);
    let ceiling = u32::try_from(before_busy.elapsed().as_millis()).unwrap() + 5;
    assert!(
        fresh_busy.age_ms <= ceiling,
        "fresh batch must reset age: got {} > {ceiling}",
        fresh_busy.age_ms
    );

    tokio::time::sleep(Duration::from_millis(120)).await;
    let stale_busy = kv_events::LoadSource::load(&source, Some(0)).expect("stale busy");
    assert!(
        stale_busy.age_ms >= 100,
        "cached busy TRT-LLM snapshot must age between batches: {stale_busy:?}"
    );

    send(
        &mut h.engine_out,
        &batch("trt-age", vec![11], 2, Some("stop"), None),
    )
    .await;
    while stream.message().bounded().await.unwrap().is_some() {}
    tokio::time::sleep(Duration::from_millis(120)).await;
    let idle = kv_events::LoadSource::load(&source, Some(0)).expect("confirmed idle");
    assert_eq!(
        (idle.running_requests, idle.age_ms),
        (0, 0),
        "confirmed idle TRT-LLM rank must stay fresh: {idle:?}"
    );

    let _wave2 = h
        .client
        .generate(generate_request("trt-age-2", true))
        .await
        .expect("wave 2")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(120)).await;
    let post_idle = kv_events::LoadSource::load(&source, Some(0)).expect("wave 2 cached idle");
    assert_eq!(post_idle.running_requests, 0);
    assert!(
        post_idle.age_ms >= 100,
        "cached running=0 snapshot during wave 2 must report real age: {post_idle:?}"
    );

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn open_loads_only_stream_terminates_and_rank_load_clears_on_engine_death() {
    use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;

    use crate::testing::next_batch;

    let mut h = harness(model_info()).await;
    let mut gen = h
        .client
        .generate(generate_request("trt-dead", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("trt-dead", vec![10], 1, None, None),
    )
    .await;
    gen.message().bounded().await.unwrap().unwrap();

    let mut stream = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only subscribes")
        .into_inner();
    let initial = next_batch(&mut stream).await;
    assert_eq!(initial.load.as_ref().map(|l| l.running_requests), Some(1));

    h.engine_out
        .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
        .await
        .expect("send dead sentinel");
    wait_until(|| {
        !h.server
            .state
            .shared
            .engine()
            .expect("engine set")
            .is_alive()
    })
    .await;

    let next = tokio::time::timeout(Duration::from_secs(3), stream.message())
        .await
        .expect("trtllm loads_only resolves after terminal disconnect");
    match next {
        Err(status) => {
            assert_eq!(status.code(), Code::Unavailable);
            assert_eq!(status.message(), "engine is not alive");
        }
        other => panic!("trtllm loads_only must terminate with Unavailable, got {other:?}"),
    }
    assert!(h.server.state.rank_load_with_status(Some(0)).is_none());

    drop(gen);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn get_loads_returns_unavailable_when_engine_disconnects_mid_collection() {
    use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;

    let mut h = harness(model_info()).await;
    let mut gen = h
        .client
        .generate(generate_request("trt-mid-loads", true))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("trt-mid-loads", vec![10], 1, None, None),
    )
    .await;
    gen.message().bounded().await.unwrap().unwrap();

    let state = Arc::clone(&h.server.state);
    let err = crate::testing::get_loads_across_disconnect(
        move || info::loads(&state, None),
        || async {
            h.engine_out
                .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
                .await
                .expect("send dead sentinel");
            wait_until(|| {
                !h.server
                    .state
                    .shared
                    .engine()
                    .expect("engine set")
                    .is_alive()
            })
            .await;
        },
    )
    .await
    .expect_err("mid-GetLoads disconnect must return Unavailable instead of placeholders");
    assert_eq!(err.code(), Code::Unavailable);
    assert_eq!(err.message(), "engine is not alive");

    drop(gen);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

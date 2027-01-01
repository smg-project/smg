use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_msgpack, decode_value, encode_msgpack, OpaqueValue},
    mock_engine::{
        connect_to_frontend, default_ready_response, hello, MockEngine, MockEngineInput,
        MockEngineOutput,
    },
    protocol::{
        control::ControlReplySlim,
        handshake::EngineCoreReadyResponse,
        tokenspeed::{
            output::BatchTokenIDOutSlim,
            request::{TokenSpeedRequestType, TokenizedGenerateReqInput},
        },
    },
    EngineId,
};
use futures::StreamExt;
use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};
use prost_types::value::Kind;
use smg_grpc_client::{
    common_proto as common,
    tokenspeed_encoder_proto::{self as enc, token_speed_encoder_client::TokenSpeedEncoderClient},
    tokenspeed_proto::{self as ts, token_speed_scheduler_client::TokenSpeedSchedulerClient},
};
use tonic::{transport::Channel, Code};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};

use super::*;
use crate::{
    kv_events,
    testing::{
        assert_bucket_edges, assert_golden, captured_logs, grpc_channel, handshake_address,
        http_get, next_batch, reported_alive, servicer_config, Bounded,
    },
    ServicerError,
};

fn model_info() -> TokenSpeedModelInfo {
    TokenSpeedModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        tokenizer_path: "org/model".to_string(),
        model_type: "qwen3".to_string(),
        architectures: vec!["Qwen3ForCausalLM".to_string()],
        max_context_length: 4096,
        vocab_size: 1024,
        eos_token_ids: vec![999],
        pad_token_id: 0,
        bos_token_id: 1,
        default_sampling_params_json: "{\"temperature\":0.7}".to_string(),
        server_args_json:
            r#"{"model":"org/model","max_num_seqs":64,"dp_size":2,"pairing_protocol":"p1","engine_reasoning_parser":"kimi_k25","constrained_decoding_start":"first_token"}"#
                .to_string(),
        scheduler_info_json: r#"{"shm_namespace_id":"boot:1"}"#.to_string(),
        tokenspeed_version: "0.1.0.post20261003".to_string(),
        max_running_requests: 64,
        data_parallel_size: 1,
        ..Default::default()
    }
}

fn config(
    dir: &std::path::Path,
    handshake: &str,
    model: TokenSpeedModelInfo,
) -> TokenSpeedServicerConfig {
    TokenSpeedServicerConfig {
        servicer: servicer_config(dir, handshake),
        model,
    }
}

async fn assert_handshake_released(handshake: &str) {
    use std::os::unix::net::UnixListener;
    let path = handshake.trim_start_matches("ipc://");
    let deadline = Instant::now() + Duration::from_secs(5);
    while std::fs::metadata(path).is_ok() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    UnixListener::bind(path).expect("handshake endpoint released");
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

struct Harness {
    server: TokenSpeedServicerServer,
    engine_in: MockEngineInput,
    engine_out: MockEngineOutput,
    client: TokenSpeedSchedulerClient<Channel>,
    _dir: tempfile::TempDir,
}

async fn harness(model: TokenSpeedModelInfo, tokenizer: Option<Arc<dyn Tokenizer>>) -> Harness {
    harness_with_ready(model, tokenizer, default_ready_response()).await
}

fn control_wire_ready() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        positional_layouts: BTreeMap::from([(
            "ControlReplySlim".to_string(),
            ["call_id", "success", "message", "engine_index"]
                .iter()
                .map(ToString::to_string)
                .collect(),
        )]),
        ..default_ready_response()
    }
}

async fn harness_with_ready(
    model: TokenSpeedModelInfo,
    tokenizer: Option<Arc<dyn Tokenizer>>,
    ready: EngineCoreReadyResponse,
) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let config = config(dir.path(), &handshake, model);
    let server = match tokenizer {
        Some(tokenizer) => TokenSpeedServicerServer::start_with_tokenizer(config, tokenizer),
        None => TokenSpeedServicerServer::start(config),
    }
    .expect("servicer starts");
    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        EngineCoreReadyResponse {
            cache_trace_epochs: vec!["capture-epoch".to_string()],
            ..ready
        },
    )
    .await
    .expect("mock scheduler handshake");
    wait_until(|| server.engine_ready()).await;
    let client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let (engine_in, engine_out) = engine.split();
    Harness {
        server,
        engine_in,
        engine_out,
        client,
        _dir: dir,
    }
}

fn batch(
    rid: &str,
    tokens: Vec<u32>,
    completion_tokens: u32,
    finish: Option<&str>,
    load: Option<(u64, u64, u64, u64)>,
) -> BatchTokenIDOutSlim {
    let (num_running, num_waiting, kv_active_pages, kv_total_pages) = load.unwrap_or_default();
    BatchTokenIDOutSlim {
        rids: vec![rid.into()],
        output_ids: vec![tokens],
        finished_reasons: vec![finish.unwrap_or_default().to_string()],
        prompt_tokens: vec![3],
        completion_tokens: vec![completion_tokens],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![Vec::new()],
        output_token_logprobs_idx: vec![Vec::new()],
        engine_index: 0,
        num_running,
        num_waiting,
        kv_active_pages,
        kv_total_pages,
        ..Default::default()
    }
}

async fn send(engine_out: &mut MockEngineOutput, batch: &BatchTokenIDOutSlim) {
    engine_out
        .send_frames(vec![Bytes::from(encode_msgpack(batch).unwrap())])
        .await
        .unwrap();
}

async fn recv_add(engine: &mut MockEngineInput) -> TokenizedGenerateReqInput {
    let frames = engine.recv_frames().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Add)
    );
    decode_msgpack(frames[1].as_ref()).unwrap()
}

async fn recv_abort(engine: &mut MockEngineInput) -> Vec<String> {
    let frames = engine.recv_frames().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Abort)
    );
    decode_msgpack(frames[1].as_ref()).unwrap()
}

async fn assert_engine_idle(engine: &mut MockEngineInput) {
    assert!(
        tokio::time::timeout(Duration::from_millis(200), engine.recv_frames())
            .await
            .is_err(),
        "nothing should have reached the scheduler"
    );
}

async fn answer_probe(engine: &mut MockEngine) {
    let frames = engine.recv_request().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Add)
    );
    let probe: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).unwrap();
    assert!(probe.rid.starts_with("HEALTH_CHECK_"), "{}", probe.rid);
    let step = batch(&probe.rid, vec![7], 1, Some("length"), None);
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&step).unwrap())])
        .await
        .unwrap();
}

fn generate_request(id: &str, stream: bool, stops: Vec<String>) -> ts::GenerateRequest {
    ts::GenerateRequest {
        request_id: id.to_string(),
        tokenized: Some(ts::TokenizedInput {
            input_ids: vec![1, 2, 3],
            original_text: String::new(),
        }),
        sampling_params: Some(ts::SamplingParams {
            max_new_tokens: Some(8),
            stop: stops,
            ..Default::default()
        }),
        stream,
        ..Default::default()
    }
}

fn chunk_tokens(response: ts::GenerateResponse) -> Vec<u32> {
    match response.response {
        Some(ts::generate_response::Response::Chunk(chunk)) => chunk.token_ids,
        other => panic!("expected a chunk, got {other:?}"),
    }
}

fn complete(response: ts::GenerateResponse) -> ts::GenerateComplete {
    match response.response {
        Some(ts::generate_response::Response::Complete(complete)) => complete,
        other => panic!("expected a complete, got {other:?}"),
    }
}

async fn assert_scheduler_idle(engine_in: &mut MockEngineInput) {
    assert!(
        tokio::time::timeout(Duration::from_millis(200), engine_in.recv())
            .await
            .is_err(),
        "nothing should have reached the scheduler"
    );
}

#[tokio::test]
async fn a_slow_scheduler_stays_linked_while_the_launcher_reports_it_alive() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let silence = Duration::from_millis(300);
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_startup_timeout = silence;
    let server = Arc::new(TokenSpeedServicerServer::start(config).unwrap());
    let _alive = reported_alive(server.clone(), TokenSpeedServicerServer::note_engine_alive);
    let loading = hello(&handshake, EngineId::from_engine_index(0))
        .bounded()
        .await
        .expect("HELLO answered with INIT");
    tokio::time::sleep(4 * silence).await;
    assert_eq!(
        server.last_error().unwrap(),
        None,
        "the link gave up on a living scheduler"
    );
    assert!(!server.engine_ready());

    let engine = loading
        .ready(default_ready_response())
        .bounded()
        .await
        .expect("READY and registration accepted");
    wait_until(|| server.engine_ready()).await;
    let (mut engine_in, _engine_out) = engine.split();
    assert_scheduler_idle(&mut engine_in).await;
    server.stop(Duration::from_secs(5)).unwrap();
}

#[tokio::test]
async fn a_scheduler_that_falls_silent_after_hello_fails_the_link_at_the_bound() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let silence = Duration::from_millis(300);
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_startup_timeout = silence;
    let server = Arc::new(TokenSpeedServicerServer::start(config).unwrap());
    let alive = reported_alive(server.clone(), TokenSpeedServicerServer::note_engine_alive);
    let before_hello = Instant::now();
    let _loading = hello(&handshake, EngineId::from_engine_index(0))
        .bounded()
        .await
        .expect("HELLO answered with INIT");
    drop(alive);
    let deadline = Instant::now() + Duration::from_secs(10);
    let error = loop {
        if let Some(error) = server.last_error().unwrap() {
            break error;
        }
        assert!(Instant::now() < deadline, "no link failure reported");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(before_hello.elapsed() >= silence);
    assert!(
        error.contains("timed out while waiting for READY"),
        "{error}"
    );
    assert!(error.contains("without a sign of life"), "{error}");
    assert!(
        error.starts_with("TokenSpeed scheduler connection failed: "),
        "{error}"
    );
    assert!(!server.engine_ready());
    server.stop(Duration::from_secs(5)).unwrap();
}

#[tokio::test]
async fn the_startup_ceiling_bounds_a_start_the_launcher_keeps_reporting_alive() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let silence = Duration::from_millis(300);
    let ceiling = Duration::from_millis(900);
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_startup_timeout = silence;
    config.servicer.engine_startup_ceiling = Some(ceiling);
    let started = Instant::now();
    let server = Arc::new(TokenSpeedServicerServer::start(config).unwrap());
    let _alive = reported_alive(server.clone(), TokenSpeedServicerServer::note_engine_alive);
    let deadline = started + Duration::from_secs(10);
    let error = loop {
        if let Some(error) = server.last_error().unwrap() {
            break error;
        }
        assert!(Instant::now() < deadline, "no link failure reported");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(started.elapsed() >= ceiling);
    assert!(error.contains("reached its ceiling"), "{error}");
    assert!(!server.engine_ready());
    server.stop(Duration::from_secs(5)).unwrap();
}

#[test]
fn config_is_validated_before_binding() {
    let dir = tempfile::tempdir().unwrap();
    let good = config(dir.path(), "tcp://127.0.0.1:1", model_info());
    let with = |edit: fn(&mut ServicerConfig)| {
        let mut config = good.clone();
        edit(&mut config.servicer);
        config
    };
    for (name, bad) in [
        (
            "bind",
            with(|servicer| servicer.bind_address = "nope".into()),
        ),
        (
            "ipc",
            with(|servicer| servicer.ipc_base_url = "tcp://x".into()),
        ),
        (
            "handshake",
            with(|servicer| servicer.handshake_address = "udp://x".into()),
        ),
        ("engines", with(|servicer| servicer.engine_count = 0)),
        (
            "timeout",
            with(|servicer| servicer.engine_startup_timeout = Duration::ZERO),
        ),
        (
            "ceiling",
            with(|servicer| {
                servicer.engine_startup_ceiling = Some(Duration::ZERO);
            }),
        ),
        (
            "model",
            TokenSpeedServicerConfig {
                model: TokenSpeedModelInfo::default(),
                ..good.clone()
            },
        ),
        (
            "startup timeout",
            with(|servicer| servicer.engine_startup_timeout = Duration::ZERO),
        ),
    ] {
        assert!(
            matches!(
                TokenSpeedServicerServer::start(bad),
                Err(ServicerError::InvalidConfig(_))
            ),
            "{name}"
        );
    }
}

#[tokio::test]
async fn health_gates_on_the_engine_link_and_the_drain_flag() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let server = TokenSpeedServicerServer::start(config(dir.path(), &handshake, model_info()))
        .expect("servicer starts");
    let mut client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let mut health = HealthClient::new(grpc_channel(server.address()).await);

    let before = client
        .health_check(ts::HealthCheckRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(!before.healthy);
    assert_eq!(before.message, "Engine is starting");
    let status = health
        .check(HealthCheckRequest {
            service: String::new(),
        })
        .await
        .unwrap()
        .into_inner()
        .status;
    assert_eq!(status, ServingStatus::NotServing as i32);

    let mut engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .await
    .expect("mock scheduler handshake");
    wait_until(|| server.engine_ready()).await;
    let (after, ()) = tokio::join!(
        client.health_check(ts::HealthCheckRequest::default()),
        answer_probe(&mut engine)
    );
    let after = after.unwrap().into_inner();
    assert!(after.healthy);
    assert_eq!(after.message, "Health check passed");
    for service in ["", SERVICE_NAME] {
        let status = health
            .check(HealthCheckRequest {
                service: service.to_string(),
            })
            .await
            .unwrap()
            .into_inner()
            .status;
        assert_eq!(status, ServingStatus::Serving as i32, "{service:?}");
    }

    server.set_ready(false);
    let held = client
        .health_check(ts::HealthCheckRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(!held.healthy);
    assert_eq!(held.message, "Warming up");
    let refused = server
        .state
        .shared
        .registry
        .register("held-probe")
        .err()
        .expect("a request that is not the warm-up's is refused while readiness is held");
    assert_eq!(refused.code(), Code::Unavailable);
    assert_eq!(refused.message(), "servicer is warming up");
    let (admitted, _cancel) = server
        .state
        .shared
        .registry
        .register("smg-warmup-1")
        .expect("the warm-up's own request is admitted while readiness is held");
    drop(admitted);
    server.set_ready(true);
    let (admitted, _cancel) = server
        .state
        .shared
        .registry
        .register("held-probe")
        .expect("the release admits every request");
    drop(admitted);
    let (released, ()) = tokio::join!(
        client.health_check(ts::HealthCheckRequest::default()),
        answer_probe(&mut engine)
    );
    assert!(released.unwrap().into_inner().healthy);

    server.set_serving(false);
    let draining = client
        .health_check(ts::HealthCheckRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(!draining.healthy);
    assert_eq!(draining.message, "Draining");
    assert!(
        server.state.shared.registry.register("late").is_err(),
        "the drain closes admission"
    );
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn health_probes_the_scheduler_and_reads_any_step_as_alive() {
    let mut h = harness(model_info(), None).await;
    let state = &h.server.state;
    let (engine_in, engine_out) = (&mut h.engine_in, &mut h.engine_out);
    let started = Instant::now();
    let (frozen, probe) = tokio::join!(
        info::health_check_with(state, Duration::from_secs(1)),
        recv_add(engine_in)
    );
    assert!(!frozen.healthy);
    assert_eq!(frozen.message, "Health check timeout after 1s");
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert!(probe.rid.starts_with("HEALTH_CHECK_"), "{}", probe.rid);
    assert_eq!(probe.input_ids, vec![0]);
    assert_eq!(probe.sampling_params.max_new_tokens, Some(1));
    assert_eq!(probe.sampling_params.top_k, 1);
    assert_eq!(probe.sampling_params.seed, Some(0));
    assert!(!probe.stream);
    assert_eq!(recv_abort(engine_in).await, vec![probe.rid]);

    let (alive, ()) = tokio::join!(
        info::health_check_with(state, Duration::from_secs(5)),
        async {
            let second = recv_add(engine_in).await;
            assert!(second.rid.starts_with("HEALTH_CHECK_"), "{}", second.rid);
            send(engine_out, &batch("other", vec![9], 1, Some("stop"), None)).await;
        }
    );
    assert!(alive.healthy, "{}", alive.message);
    assert_eq!(alive.message, "Health check passed");
}

#[tokio::test]
async fn a_health_probe_is_counted_neither_as_a_request_nor_as_load() {
    let mut h = metrics_harness(model_info(), None).await;
    let state = &h.server.state;
    let (engine_in, engine_out) = (&mut h.engine_in, &mut h.engine_out);
    let (answer, ()) = tokio::join!(
        info::health_check_with(state, Duration::from_secs(5)),
        async {
            let probe = recv_add(engine_in).await;
            assert_eq!(
                state.shared.registry.active(),
                0,
                "a probe in flight is not an active request"
            );
            // Answered after more than the tracker's millisecond of
            // validity: a counted probe would leave a prefill sample.
            tokio::time::sleep(Duration::from_millis(5)).await;
            send(
                engine_out,
                &batch(&probe.rid, vec![7], 1, Some("length"), None),
            )
            .await;
        }
    );
    assert!(answer.healthy, "{}", answer.message);
    let loads = &state.shared.loads;
    assert_eq!((loads.pending(), loads.prefill_samples(0)), (0, 0));
    let estimate = loads.estimate(0, 0);
    assert_eq!(
        (estimate.cache_hit_rate, estimate.gen_throughput),
        (0.0, 0.0),
        "no hit-rate sample, no generation of the rank's"
    );
    let metrics = &state.shared.metrics;
    assert_eq!(
        (
            metrics.prompt_tokens_total(),
            metrics.generation_tokens_total()
        ),
        (0, 0)
    );
    let body = scrape(&h.server);
    for reason in ["stop", "length", "abort", "cut", "error"] {
        assert_eq!(
            sample(
                &body,
                "smg_servicer_requests_total",
                &format!("finish_reason=\"{reason}\""),
            ),
            0.0,
            "no request ended as {reason}"
        );
    }
}

#[tokio::test]
async fn a_disaggregated_role_answers_health_without_a_probe() {
    let mut h = harness(
        TokenSpeedModelInfo {
            server_args_json: r#"{"disaggregation_mode":"decode"}"#.to_string(),
            ..model_info()
        },
        None,
    )
    .await;
    let shallow = info::health_check_with(&h.server.state, Duration::from_secs(1)).await;
    assert!(shallow.healthy);
    assert_eq!(
        shallow.message,
        "Health check passed (disaggregation worker; shallow probe)"
    );
    assert_scheduler_idle(&mut h.engine_in).await;
}

#[tokio::test]
async fn a_request_that_is_not_the_warm_ups_is_refused_while_readiness_is_held() {
    let mut h = harness(model_info(), None).await;
    h.server.set_ready(false);
    let status = h
        .client
        .generate(generate_request("chatcmpl-1", true, Vec::new()))
        .await
        .expect_err("readiness held: not the warm-up's request");
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(status.message(), "servicer is warming up");
    assert_eq!(h.server.active_requests(), 0);

    let mut own = h
        .client
        .generate(generate_request("smg-warmup-1", true, Vec::new()))
        .await
        .expect("the warm-up's own request is admitted")
        .into_inner();
    let request = recv_add(&mut h.engine_in).await;
    assert_eq!(
        request.rid, "smg-warmup-1",
        "the engine's first admission is the warm-up's"
    );
    send(
        &mut h.engine_out,
        &batch("smg-warmup-1", vec![10], 1, Some("length"), None),
    )
    .await;
    while own.message().bounded().await.unwrap().is_some() {}

    h.server.set_ready(true);
    let mut late = h
        .client
        .generate(generate_request("chatcmpl-1", true, Vec::new()))
        .await
        .expect("the release admits every request")
        .into_inner();
    let request = recv_add(&mut h.engine_in).await;
    assert_eq!(request.rid, "chatcmpl-1");
    send(
        &mut h.engine_out,
        &batch("chatcmpl-1", vec![10], 1, Some("length"), None),
    )
    .await;
    while late.message().bounded().await.unwrap().is_some() {}
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn streaming_generate_maps_steps_to_chunks_and_a_complete() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();

    assert_eq!(h.server.active_requests(), 1);
    h.server.set_serving(false);
    let status = h
        .client
        .generate(generate_request("late", true, Vec::new()))
        .await
        .expect_err("draining");
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(h.server.active_requests(), 1);
    let request = recv_add(&mut h.engine_in).await;
    assert_eq!(request.rid, "r1");
    assert_eq!(request.input_ids, vec![1, 2, 3]);
    assert_eq!(request.sampling_params.max_new_tokens, Some(8));
    assert!(request.sampling_params.is_normalized);
    assert!(request.stream);

    send(&mut h.engine_out, &batch("r1", vec![10], 1, None, None)).await;
    send(
        &mut h.engine_out,
        &batch("r1", vec![11], 2, Some("length"), None),
    )
    .await;

    let first = stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(first.request_id, "r1");
    assert_eq!(chunk_tokens(first), vec![10]);
    let second = stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(chunk_tokens(second), vec![11]);
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.output_ids, vec![10, 11]);
    assert_eq!(done.prompt_tokens, 3);
    assert_eq!(done.completion_tokens, 2);
    assert_eq!(done.index, 0);
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn non_streaming_generate_delivers_only_the_complete() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r2", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r2", vec![10], 1, None, None)).await;
    send(
        &mut h.engine_out,
        &batch("r2", vec![11, 12], 3, Some("stop"), None),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(done.output_ids, vec![10, 11, 12]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_refusal_the_scheduler_attributes_ends_the_generate_with_its_status_and_words() {
    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES, FINISHED_STATUS_CODES,
    };
    const REFUSAL: &str =
        "Invalid request: the input (8191 tokens) exceeds the engine's maximum input length \
         (8190 tokens)";
    let refused = |rid: &str| BatchTokenIDOutSlim {
        finished_status_codes: vec![Some(400)],
        finished_messages: vec![Some(REFUSAL.to_string())],
        ..batch(rid, Vec::new(), 0, Some("abort"), None)
    };

    let mut declaring = default_ready_response();
    declaring.cache_trace_epochs = vec!["capture-epoch".to_string()];
    declaring.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.to_string(),
        BASE_COLUMN_NAMES
            .iter()
            .copied()
            .chain([FINISHED_STATUS_CODES, FINISHED_MESSAGES])
            .map(str::to_string)
            .collect(),
    );
    let mut h = harness_with_ready(model_info(), None, declaring).await;
    for stream in [false, true] {
        let rid = if stream { "edge-s" } else { "edge" };
        let mut responses = h
            .client
            .generate(generate_request(rid, stream, Vec::new()))
            .await
            .expect("generate")
            .into_inner();
        recv_add(&mut h.engine_in).await;
        send(&mut h.engine_out, &refused(rid)).await;
        let status = responses
            .message()
            .bounded()
            .await
            .expect_err("the scheduler's refusal");
        assert_eq!(status.code(), Code::InvalidArgument, "stream {stream}");
        assert_eq!(status.message(), REFUSAL, "stream {stream}");
    }
    let mut responses = h
        .client
        .generate(generate_request("next", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("next", vec![10], 1, Some("stop"), None),
    )
    .await;
    let done = complete(responses.message().bounded().await.unwrap().unwrap());
    assert_eq!(
        (done.finish_reason.as_str(), done.output_ids),
        ("stop", vec![10])
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness(model_info(), None).await;
    let mut responses = h
        .client
        .generate(generate_request("plain", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &refused("plain")).await;
    let status = responses
        .message()
        .bounded()
        .await
        .expect_err("an engine abort is never an empty success");
    assert_eq!(status.code(), Code::Internal);
    assert_eq!(
        status.message(),
        "the engine aborted the request (its reason stays in the engine's log on this wire)"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn string_stops_are_matched_by_the_servicer() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let mut stream = h
        .client
        .generate(generate_request(
            "r3",
            true,
            vec!["Hello world".to_string()],
        ))
        .await
        .expect("generate")
        .into_inner();

    let request = recv_add(&mut h.engine_in).await;
    assert!(request.sampling_params.stop_token_ids.is_none());
    assert!(request.sampling_params.stop_strs.is_empty());
    send(&mut h.engine_out, &batch("r3", vec![1], 1, None, None)).await;
    send(&mut h.engine_out, &batch("r3", vec![2], 2, None, None)).await;

    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![1]
    );
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![2]
    );
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(done.output_ids, vec![1, 2]);
    assert_eq!(
        done.matched_stop,
        Some(ts::generate_complete::MatchedStop::MatchedStopStr(
            "Hello world".to_string()
        ))
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r3".to_string()]);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn four_choices_share_one_build_of_their_string_stops() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let stops = vec!["token test".to_string()];
    let mut request = generate_request("r40", true, stops.clone());
    request.sampling_params.as_mut().unwrap().n = 4;
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    for _ in 0..4 {
        recv_add(&mut h.engine_in).await;
    }
    assert_eq!(crate::stop_match::rule_builds(&stops), 1);
}

#[tokio::test]
async fn a_matched_stop_ends_the_second_choice_with_its_own_index() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let mut request = generate_request("r8", true, vec!["Hello world".to_string()]);
    request.sampling_params.as_mut().unwrap().n = 2;
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r8-1", vec![1], 1, None, None)).await;
    send(&mut h.engine_out, &batch("r8-1", vec![2], 2, None, None)).await;
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![1]
    );
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![2]
    );
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(
        (
            done.index,
            done.finish_reason.as_str(),
            done.output_ids.clone()
        ),
        (1, "stop", vec![1, 2])
    );
    assert_eq!(
        done.matched_stop,
        Some(ts::generate_complete::MatchedStop::MatchedStopStr(
            "Hello world".to_string()
        ))
    );

    send(
        &mut h.engine_out,
        &batch("r8-0", vec![30], 1, Some("length"), None),
    )
    .await;
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![30]
    );
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(
        (
            done.index,
            done.finish_reason.as_str(),
            done.output_ids.clone()
        ),
        (0, "length", vec![30])
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r8-1".to_string()]);
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_single_token_stop_reaches_the_scheduler_as_a_stop_id() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let mut stream = h
        .client
        .generate(generate_request("r3b", false, vec!["world".to_string()]))
        .await
        .expect("generate")
        .into_inner();
    let request = recv_add(&mut h.engine_in).await;
    assert_eq!(request.sampling_params.stop_token_ids, Some(vec![2]));
    send(&mut h.engine_out, &batch("r3b", vec![7], 1, None, None)).await;
    send(
        &mut h.engine_out,
        &batch("r3b", vec![2], 2, Some("stop"), None),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(done.output_ids, vec![7, 2]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn string_stops_without_a_tokenizer_are_refused() {
    let mut h = harness(model_info(), None).await;
    let status = h
        .client
        .generate(generate_request(
            "r3c",
            true,
            vec!["Hello world".to_string()],
        ))
        .await
        .expect_err("string stops need a tokenizer");
    assert_eq!(status.code(), Code::FailedPrecondition);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn abort_of_an_unknown_or_finished_id_is_reported_not_found() {
    let mut h = harness(model_info(), None).await;
    let abort = |request_id: &str| ts::AbortRequest {
        request_id: request_id.to_string(),
        reason: String::new(),
    };
    let unknown = h.client.abort(abort("nobody")).await.unwrap().into_inner();
    assert!(!unknown.success, "{unknown:?}");
    assert_eq!(unknown.message, "Request nobody not found");

    let mut stream = h
        .client
        .generate(generate_request("r5", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("r5", vec![10], 1, Some("stop"), None),
    )
    .await;
    assert_eq!(
        complete(stream.message().bounded().await.unwrap().unwrap()).finish_reason,
        "stop"
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    // The entry leaves the map after the active count drops: read the map, which the abort reads.
    wait_until(|| h.server.state.shared.registry.len() == 0).await;
    let finished = h.client.abort(abort("r5")).await.unwrap().into_inner();
    assert!(!finished.success, "{finished:?}");
    assert_eq!(finished.message, "Request r5 not found");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn abort_rpc_cancels_an_in_flight_stream() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r4", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r4", vec![10], 1, None, None)).await;
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![10]
    );

    let response = h
        .client
        .abort(ts::AbortRequest {
            request_id: "r4".to_string(),
            reason: "test".to_string(),
        })
        .await
        .expect("abort")
        .into_inner();
    assert!(response.success);
    let aborted = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(aborted.finish_reason, "abort");
    assert_eq!(aborted.output_ids, vec![10]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r4".to_string()]);
    send(
        &mut h.engine_out,
        &batch("r4", Vec::new(), 1, Some("abort"), None),
    )
    .await;
    let mut next = h
        .client
        .generate(generate_request("r4-next", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("r4-next", vec![11], 1, Some("stop"), None),
    )
    .await;
    let done = complete(next.message().bounded().await.unwrap().unwrap());
    assert_eq!(
        (done.finish_reason.as_str(), done.output_ids),
        ("stop", vec![11])
    );
    h.client
        .abort(ts::AbortRequest {
            request_id: "never".to_string(),
            reason: String::new(),
        })
        .await
        .expect("abort of an unknown id");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_abort_ends_each_choice_of_a_fan_out_with_its_own_index() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("r7", true, Vec::new());
    request.sampling_params.as_mut().unwrap().n = 2;
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r7-1", vec![21], 1, None, None)).await;
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![21]
    );

    let response = h
        .client
        .abort(ts::AbortRequest {
            request_id: "r7".to_string(),
            reason: "test".to_string(),
        })
        .await
        .expect("abort")
        .into_inner();
    assert!(response.success);
    let mut terminals = [
        complete(stream.message().bounded().await.unwrap().unwrap()),
        complete(stream.message().bounded().await.unwrap().unwrap()),
    ];
    terminals.sort_by_key(|done| done.index);
    let seen: Vec<_> = terminals
        .iter()
        .map(|done| {
            (
                done.index,
                done.finish_reason.clone(),
                done.output_ids.clone(),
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
    let mut h = harness(model_info(), None).await;
    let _stream = h
        .client
        .generate(generate_request("dup", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let status = h
        .client
        .generate(generate_request("dup", true, Vec::new()))
        .await
        .expect_err("duplicate id");
    assert_eq!(status.code(), Code::AlreadyExists);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn choices_fan_out_under_the_parent_id() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("r6", true, Vec::new());
    request.sampling_params.as_mut().unwrap().n = 2;
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let first = recv_add(&mut h.engine_in).await;
    let second = recv_add(&mut h.engine_in).await;
    assert_eq!(first.rid, "r6-0");
    assert_eq!(second.rid, "r6-1");
    assert_eq!(first.sampling_params.n, 1);

    send(
        &mut h.engine_out,
        &batch("r6-1", vec![21], 1, Some("stop"), None),
    )
    .await;
    send(
        &mut h.engine_out,
        &batch("r6-0", vec![20], 1, Some("stop"), None),
    )
    .await;
    let mut seen = Vec::new();
    for _ in 0..4 {
        let response = stream.message().bounded().await.unwrap().unwrap();
        assert_eq!(response.request_id, "r6");
        match response.response.unwrap() {
            ts::generate_response::Response::Chunk(chunk) => {
                seen.push((chunk.index, chunk.token_ids, false));
            }
            ts::generate_response::Response::Complete(done) => {
                seen.push((done.index, done.output_ids, true));
            }
        }
    }
    seen.sort();
    assert_eq!(
        seen,
        vec![
            (0, vec![20], false),
            (0, vec![20], true),
            (1, vec![21], false),
            (1, vec![21], true),
        ]
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn logprobs_pass_through_and_the_unsupported_kinds_are_refused() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("lp", true, Vec::new());
    request.return_logprob = true;
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let wire = recv_add(&mut h.engine_in).await;
    assert!(wire.return_logprob);
    let mut step = batch("lp", vec![10], 1, Some("length"), None);
    step.output_token_logprobs_val = vec![vec![-0.5]];
    step.output_token_logprobs_idx = vec![vec![10]];
    send(&mut h.engine_out, &step).await;
    let chunk = match stream
        .message()
        .bounded()
        .await
        .unwrap()
        .unwrap()
        .response
        .unwrap()
    {
        ts::generate_response::Response::Chunk(chunk) => chunk,
        other @ ts::generate_response::Response::Complete(_) => {
            panic!("expected a chunk, got {other:?}")
        }
    };
    let logprobs = chunk.output_logprobs.expect("chunk logprobs");
    assert_eq!(logprobs.token_ids, vec![10]);
    assert!((logprobs.token_logprobs[0] + 0.5).abs() < 1e-6);
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.output_logprobs.unwrap().token_ids, vec![10]);

    let mut request = generate_request("lp2", true, Vec::new());
    request.top_logprobs_num = 2;
    let status = h.client.generate(request).await.expect_err("top logprobs");
    assert_eq!(status.code(), Code::InvalidArgument);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn requests_without_token_ids_are_refused() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("nt", true, Vec::new());
    request.tokenized = None;
    let status = h.client.generate(request).await.expect_err("no ids");
    assert_eq!(status.code(), Code::InvalidArgument);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_reports_the_engines_constrained_decoding_policy() {
    let mut h = harness(
        TokenSpeedModelInfo {
            constrained_decoding: "always".to_string(),
            ..model_info()
        },
        None,
    )
    .await;
    let info = h
        .client
        .get_server_info(ts::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.constrained_decoding, "always");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn info_rpcs_report_the_launcher_facts_and_the_handshake() {
    let ready = EngineCoreReadyResponse {
        peer_prefix_endpoint: Some("10.0.0.5:7100".to_string()),
        peer_prefix_identity: Some("0a1b".to_string()),
        ..default_ready_response()
    };
    let mut h = harness_with_ready(model_info(), None, ready).await;
    let model = h
        .client
        .get_model_info(ts::GetModelInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(model.model_path, "org/model");
    assert_eq!(model.served_model_name, "served");
    assert_eq!(model.max_context_length, 4096);
    assert_eq!(model.max_req_input_len, 4096);
    assert_eq!(model.vocab_size, 1024);
    assert_eq!(model.eos_token_ids, vec![999]);
    assert_eq!(model.architectures, vec!["Qwen3ForCausalLM".to_string()]);
    assert_eq!(model.default_sampling_params_json, "{\"temperature\":0.7}");

    let info = h
        .client
        .get_server_info(ts::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.constrained_decoding, "");
    let server_args = info.server_args.expect("server_args");
    assert_eq!(
        server_args.fields["dp_size"].kind,
        Some(Kind::NumberValue(2.0))
    );
    assert_eq!(
        server_args.fields["pairing_protocol"].kind,
        Some(Kind::StringValue("p1".to_string()))
    );
    assert_eq!(
        server_args.fields["engine_reasoning_parser"].kind,
        Some(Kind::StringValue("kimi_k25".to_string()))
    );
    assert_eq!(
        server_args.fields["constrained_decoding_start"].kind,
        Some(Kind::StringValue("first_token".to_string()))
    );
    let scheduler_info = info.scheduler_info.expect("scheduler_info");
    assert_eq!(
        scheduler_info.fields["cache_trace_epochs"].kind,
        Some(Kind::ListValue(prost_types::ListValue {
            values: vec![prost_types::Value {
                kind: Some(Kind::StringValue("capture-epoch".to_string()))
            }]
        }))
    );
    assert_eq!(
        scheduler_info.fields["peer_prefix_endpoints"].kind,
        Some(Kind::ListValue(prost_types::ListValue {
            values: vec![prost_types::Value {
                kind: Some(Kind::StringValue("10.0.0.5:7100".to_string()))
            }]
        }))
    );
    assert_eq!(
        scheduler_info.fields["peer_prefix_identity"].kind,
        Some(Kind::StringValue("0a1b".to_string()))
    );
    assert_eq!(
        scheduler_info.fields["shm_namespace_id"].kind,
        Some(Kind::StringValue("boot:1".to_string()))
    );
    assert_eq!(
        scheduler_info.fields["page_size"].kind,
        Some(Kind::NumberValue(16.0))
    );
    assert_eq!(info.tokenspeed_version, "0.1.0.post20261003");
    assert_eq!(info.active_requests, 0);
    assert!(info.start_time.is_some());

    let idle = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(idle.dp_rank_count, 1);
    assert_eq!(idle.loads[0].max_running_requests, 64);
    assert_eq!(idle.loads[0].num_running_reqs, 0);
    assert_eq!(idle.version, "tokenspeed");
    let own = h
        .client
        .get_loads(ts::GetLoadsRequest {
            dp_rank: Some(0),
            include: Vec::new(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(own.loads.len(), 1);
    assert_eq!(own.loads[0].dp_rank, 0);
    assert_eq!(own.loads[0].num_running_reqs, 0);
    let past = h
        .client
        .get_loads(ts::GetLoadsRequest {
            dp_rank: Some(1),
            include: Vec::new(),
        })
        .await
        .unwrap()
        .into_inner();
    assert!(past.loads.is_empty());

    let mut stream = h
        .client
        .generate(generate_request("ld", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("ld", vec![10], 1, None, Some((2, 1, 10, 100))),
    )
    .await;
    wait_until(|| {
        h.server
            .state
            .shared
            .engine
            .client
            .get()
            .is_some_and(|client| !client.get_loads().loads.is_empty())
    })
    .await;
    wait_until(|| h.server.state.shared.loads.estimate(0, 0).gen_throughput > 0.0).await;
    let loads = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.loads.len(), 1);
    let load = &loads.loads[0];
    assert_eq!((load.num_running_reqs, load.num_waiting_reqs), (2, 1));
    assert_eq!(load.num_total_reqs, 3);
    assert!((load.token_usage - 0.1).abs() < 1e-9);
    assert!(
        (load.utilization - 0.1).abs() < 1e-9,
        "the usage, as the vLLM and TensorRT-LLM answers report it: {load:?}"
    );
    let aggregate = loads.aggregate.expect("aggregate");
    assert_eq!(aggregate.total_reqs, 3);
    assert!(
        (aggregate.avg_utilization - 0.1).abs() < 1e-9,
        "the mean of the entries' utilization: {aggregate:?}"
    );
    assert!(
        aggregate.avg_throughput > 0.0
            && (aggregate.avg_throughput - load.gen_throughput).abs() < 1e-9,
        "the mean of the entries' throughput, one token streamed: {aggregate:?}"
    );

    // Once the rank's last request finished, its queue counts read idle (the scheduler samples its
    // snapshot before the finish is committed, so the client zeroes them); KV usage stays as
    // reported.
    send(
        &mut h.engine_out,
        &batch("ld", vec![11], 2, Some("length"), Some((2, 1, 10, 100))),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.output_ids, vec![10, 11]);
    let idle = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        (
            idle.loads[0].num_running_reqs,
            idle.loads[0].num_waiting_reqs
        ),
        (0, 0)
    );
    assert!((idle.loads[0].token_usage - 0.1).abs() < 1e-9);
    assert_eq!(
        idle.loads[0].active_token_usage,
        Some(0.0),
        "drained rank keeps reported KV usage while zeroing active KV usage"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

async fn recv_control(engine: &mut MockEngineInput) -> (i64, String, Vec<OpaqueValue>) {
    let frames = engine.recv_frames().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Control)
    );
    decode_msgpack(frames[1].as_ref()).unwrap()
}

async fn reply_control(
    engine_out: &mut MockEngineOutput,
    call_id: i64,
    success: bool,
    message: Option<&str>,
) {
    let reply = ControlReplySlim {
        call_id,
        success,
        message: message.map(str::to_string),
        engine_index: 0,
    };
    engine_out
        .send_frames(vec![Bytes::from(encode_msgpack(&reply).unwrap())])
        .await
        .unwrap();
}

#[tokio::test]
async fn control_rpcs_ride_the_control_wire_when_the_scheduler_declares_it() {
    let mut h = harness_with_ready(model_info(), None, control_wire_ready()).await;
    let (engine_in, engine_out) = (&mut h.engine_in, &mut h.engine_out);
    let (flushed, ()) = tokio::join!(
        h.client
            .flush_cache(common::FlushCacheRequest { timeout_s: 0.0 }),
        async {
            let (call_id, method, args) = recv_control(engine_in).await;
            assert_eq!(method, "flush_cache");
            assert_eq!(args, vec![OpaqueValue::F64(0.0)]);
            reply_control(engine_out, call_id, true, None).await;
        }
    );
    let flushed = flushed.unwrap().into_inner();
    assert!(flushed.success);
    assert_eq!(flushed.message, "Cache flushed successfully");

    let (started, ()) = tokio::join!(
        h.client.start_profile(common::StartProfileRequest {
            output_dir: Some("/tmp/traces".to_string()),
            num_steps: Some(3),
            ..Default::default()
        }),
        async {
            let (call_id, method, args) = recv_control(engine_in).await;
            assert_eq!(method, "start_profile");
            let options = args[0].as_map().unwrap();
            assert!(options
                .iter()
                .any(|(k, v)| k.as_str() == Some("num_steps") && *v == OpaqueValue::from(3i64)));
            reply_control(engine_out, call_id, true, None).await;
        }
    );
    assert!(started.unwrap().into_inner().success);

    let (stopped, ()) = tokio::join!(
        h.client.stop_profile(common::StopProfileRequest::default()),
        async {
            let (call_id, method, _args) = recv_control(engine_in).await;
            assert_eq!(method, "stop_profile");
            reply_control(engine_out, call_id, false, Some("no profiler running")).await;
        }
    );
    let stopped = stopped.unwrap().into_inner();
    assert!(!stopped.success);
    assert!(
        stopped.message.contains("no profiler running"),
        "{}",
        stopped.message
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn control_rpcs_report_what_the_wire_cannot_carry() {
    let mut h = harness(model_info(), None).await;
    let flush = h
        .client
        .flush_cache(common::FlushCacheRequest::default())
        .await
        .expect_err("no control wire");
    assert_eq!(flush.code(), Code::Unimplemented);
    assert!(
        flush.message().contains("declares no control reply"),
        "{}",
        flush.message()
    );
    let profile = h
        .client
        .start_profile(common::StartProfileRequest::default())
        .await
        .expect_err("no control wire");
    assert_eq!(profile.code(), Code::Unimplemented);
    let stopped = h
        .client
        .stop_profile(common::StopProfileRequest::default())
        .await
        .expect_err("no control wire");
    assert_eq!(stopped.code(), Code::Unimplemented);
    // "Nothing reaches it": the adapter's gate is the only thing between a control frame and a
    // scheduler that declared no reply, so the mock's input must stay silent after the three RPCs.
    assert!(
        tokio::time::timeout(Duration::from_millis(200), h.engine_in.recv_frames())
            .await
            .is_err(),
        "no control frame may reach a scheduler that declared no control reply"
    );
    let events = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("no publisher");
    assert_eq!(events.code(), Code::Unimplemented);
    assert_eq!(events.message(), TOKENSPEED_DISABLED_MESSAGE);
    let bundle = h
        .client
        .get_tokenizer(common::GetTokenizerRequest::default())
        .await
        .expect_err("no tokenizer dir");
    assert_eq!(bundle.code(), Code::FailedPrecondition);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_publisher_the_launcher_left_off_is_refused_in_the_launchers_words() {
    let left_off = "KV event publishing left off: org/model keeps recurrent state in 3 of its \
                    4 layers; pass --kv-events-config to turn the publisher on anyway";
    let mut model = model_info();
    let mut server_args: serde_json::Value =
        serde_json::from_str(&model.server_args_json).expect("the fixture's server args");
    server_args["kv_events_left_off"] = left_off.into();
    model.server_args_json = server_args.to_string();
    let mut h = harness(model, None).await;
    let events = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("no publisher");
    assert_eq!(events.code(), Code::Unimplemented);
    assert_eq!(events.message(), left_off);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[test]
fn the_kv_events_refusal_falls_back_to_the_standing_text() {
    let refusal = |server_args_json: &str| {
        kv_events_refusal(&TokenSpeedModelInfo {
            server_args_json: server_args_json.to_string(),
            ..model_info()
        })
    };
    assert_eq!(
        refusal(r#"{"kv_events_left_off":" left off: a reason "}"#),
        "left off: a reason"
    );
    assert_eq!(
        refusal(r#"{"model":"org/model"}"#),
        TOKENSPEED_DISABLED_MESSAGE
    );
    assert_eq!(
        refusal(r#"{"kv_events_left_off":""}"#),
        TOKENSPEED_DISABLED_MESSAGE
    );
    assert_eq!(
        refusal(r#"{"kv_events_left_off":"  "}"#),
        TOKENSPEED_DISABLED_MESSAGE
    );
    assert_eq!(
        refusal(r#"{"kv_events_left_off":7}"#),
        TOKENSPEED_DISABLED_MESSAGE
    );
    assert_eq!(refusal(""), TOKENSPEED_DISABLED_MESSAGE);
}

#[tokio::test]
async fn the_relay_subscribes_to_the_publisher_at_boot_before_any_gateway() {
    use crate::testing::{bound_publisher, relay_takes_the_first_two_batches};

    let (mut publisher, endpoint) = bound_publisher().await;
    let mut model = model_info();
    model.kv_events_endpoint = endpoint;
    model.kv_events_topic = "kv".to_string();
    let mut h = harness(model, None).await;
    let relay = h
        .server
        .state
        .shared
        .kv_relay()
        .expect("a relay for the publisher");
    relay_takes_the_first_two_batches(&mut publisher, &relay).await;

    // The first gateway gets both from the history: the engine's whole state.
    let mut stream = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect("subscribe")
        .into_inner();
    for expected in [0, 1] {
        let batch = next_batch(&mut stream).await;
        assert_eq!(batch.sequence_number, expected);
    }
    assert_eq!(relay.counts().served_from_history, 1);
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_publisher_already_counting_when_the_servicer_starts_is_replayed_from_its_start() {
    use crate::testing::{publisher_and_replay_socket, replayed_from_the_publishers_start};

    let (mut publisher, mut router, events_endpoint, replay_endpoint) =
        publisher_and_replay_socket().await;
    let mut model = model_info();
    model.kv_events_endpoint = events_endpoint;
    model.kv_events_replay_endpoint = replay_endpoint;
    model.kv_events_topic = "kv".to_string();
    let mut h = harness(model, None).await;
    let relay = h
        .server
        .state
        .shared
        .kv_relay()
        .expect("a relay for the publisher");
    replayed_from_the_publishers_start(&mut publisher, &mut router, &relay).await;

    // The window is the publisher's whole life: the first gateway gets it.
    let mut stream = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect("subscribe")
        .into_inner();
    for expected in 0..=3 {
        let batch = next_batch(&mut stream).await;
        assert_eq!(batch.sequence_number, expected);
    }
    assert_eq!(relay.counts().served_from_history, 1);
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_scheduler_that_never_dials_in_fails_the_link_at_the_startup_bound() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_startup_timeout = Duration::from_millis(300);
    let server = TokenSpeedServicerServer::start(config).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let error = loop {
        if let Some(error) = server.last_error().unwrap() {
            break error;
        }
        assert!(Instant::now() < deadline, "no link failure reported");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(error.contains("timed out"), "{error}");
    assert!(!server.engine_ready());
    assert!(
        server.running(),
        "the server keeps answering after the link failed"
    );

    server.stop(Duration::from_secs(5)).unwrap();
    assert_handshake_released(&handshake).await;
}

#[tokio::test]
async fn a_stop_during_the_handshake_wait_releases_the_handshake_endpoint() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let config = config(dir.path(), &handshake, model_info());
    let server = TokenSpeedServicerServer::start(config).unwrap();
    let endpoint = handshake.trim_start_matches("ipc://").to_string();
    wait_until(|| std::fs::metadata(&endpoint).is_ok()).await;
    assert!(
        server.last_error().unwrap().is_none(),
        "the link is still waiting for the engine"
    );

    server.stop(Duration::from_secs(5)).unwrap();
    assert!(
        std::fs::metadata(&endpoint).is_err(),
        "the handshake endpoint file outlived stop"
    );
    assert_handshake_released(&handshake).await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn a_leftover_handshake_endpoint_does_not_fail_the_link() {
    use std::os::unix::net::{UnixListener, UnixStream};
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let endpoint = handshake.trim_start_matches("ipc://").to_string();
    drop(UnixListener::bind(&endpoint).unwrap());
    let config = config(dir.path(), &handshake, model_info());
    let server = TokenSpeedServicerServer::start(config).unwrap();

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
async fn a_shutdown_ends_an_open_stream_with_unavailable_not_an_abort_completion() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r8", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r8", vec![10], 1, None, None)).await;
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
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
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r11", true, Vec::new()))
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
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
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
    assert_eq!(done.output_ids, vec![10]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert!(!h.server.running());
}

/// Driven poll by poll with no transport, so the shutdown lands between the `Complete` and the
/// poll that ends the stream; without the choice dropping its engine stream as the `Complete`
/// goes out, this ends with a status.
#[tokio::test]
async fn a_shutdown_after_the_engines_completion_ends_the_stream_cleanly() {
    let mut h = harness(model_info(), None).await;
    let mut stream = generate::generate(
        &h.server.state,
        generate_request("r12", true, Vec::new()),
        servicer::RequestOrigin::Client,
    )
    .await
    .expect("generate");
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("r12", vec![10], 1, Some("length"), None),
    )
    .await;
    assert_eq!(
        chunk_tokens(stream.next().bounded().await.unwrap().unwrap()),
        vec![10]
    );
    let done = complete(stream.next().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.output_ids, vec![10]);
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
async fn every_rank_of_a_data_parallel_publisher_reaches_the_gateway() {
    use zeromq::prelude::*;

    use crate::{kv_events::golden, testing::consecutive_publishers};

    let (base, mut publishers) = consecutive_publishers(2).await;
    let mut model = model_info();
    model.kv_events_endpoint = format!("tcp://*:{base}");
    model.kv_events_topic = "kv".to_string();
    model.data_parallel_size = 2;
    let mut h = harness(model, None).await;
    let relay = h
        .server
        .state
        .shared
        .kv_relay()
        .expect("a relay for the publishers");
    // Each SUB connect is asynchronous: publish sequence 0 on both ranks
    // until the relay has taken both (repeats are duplicates).
    let batch2 = golden::bytes(golden::BATCH2);
    for _ in 0..250 {
        for publisher in &mut publishers {
            publisher
                .send(golden::frame(b"kv", 0, &batch2))
                .await
                .expect("publish");
        }
        if relay.counts().relayed >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        relay.counts().relayed,
        2,
        "both ranks' sequence 0 reached the relay"
    );

    let mut stream = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect("subscribe")
        .into_inner();
    let mut seen = Vec::new();
    for _ in 0..2 {
        let batch = next_batch(&mut stream).await;
        seen.push((batch.dp_rank, batch.sequence_number));
    }
    seen.sort_unstable();
    assert_eq!(
        seen,
        vec![(Some(0), 0), (Some(1), 0)],
        "each rank under its own sequence, stamped with its socket's rank"
    );
    publishers[1]
        .send(golden::frame(b"kv", 1, &batch2))
        .await
        .expect("publish");
    let batch = next_batch(&mut stream).await;
    assert_eq!((batch.dp_rank, batch.sequence_number), (Some(1), 1));
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

fn disaggregated_request(id: &str, room: i64) -> ts::GenerateRequest {
    let mut request = generate_request(id, false, Vec::new());
    request.kv_bootstrap_info = Some(ts::KvBootstrapInfo {
        bootstrap_host: "10.0.0.7".to_string(),
        bootstrap_port: 8998,
        bootstrap_room: room,
    });
    request
}

#[tokio::test]
async fn a_disaggregated_requests_rendezvous_reaches_the_scheduler() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(disaggregated_request("pd-1", 41))
        .await
        .expect("generate")
        .into_inner();
    let add = recv_add(&mut h.engine_in).await;
    assert_eq!(add.rid, "pd-1");
    assert_eq!(add.bootstrap_host.as_deref(), Some("10.0.0.7"));
    assert_eq!(add.bootstrap_port, Some(8998));
    assert_eq!(add.bootstrap_room, Some(41));
    assert_eq!(add.input_ids, vec![1, 2, 3]);
    send(
        &mut h.engine_out,
        &batch("pd-1", vec![10], 1, Some("stop"), None),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(done.output_ids, vec![10]);
    assert!(stream.message().bounded().await.unwrap().is_none());

    let mut stream = h
        .client
        .generate(generate_request("plain", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    let add = recv_add(&mut h.engine_in).await;
    assert_eq!(
        (add.bootstrap_host, add.bootstrap_port, add.bootstrap_room),
        (None, None, None)
    );
    send(
        &mut h.engine_out,
        &batch("plain", vec![10], 1, Some("stop"), None),
    )
    .await;
    complete(stream.message().bounded().await.unwrap().unwrap());
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_peer_hint_reaches_the_scheduler() {
    let layout = "rid http_worker_ipc input_text input_ids sampling_params return_logprob \
                  logprob_start_len top_logprobs_num token_ids_logprob stream input_embeds \
                  session_params custom_logit_processor return_hidden_states created_time \
                  bootstrap_host bootstrap_port bootstrap_room input_multi_ids input_extra_infos \
                  input_ids_unpadded multimodal_inputs validation_error data_parallel_rank \
                  cache_session_id cache_group_id shared_prefix_tokens peer_holder \
                  peer_expected_tokens";
    let mut ready = default_ready_response();
    ready.positional_layouts.insert(
        "TokenizedGenerateReqInput".to_string(),
        layout.split_whitespace().map(str::to_string).collect(),
    );
    let mut h = harness_with_ready(model_info(), None, ready).await;
    let mut request = generate_request("hinted", false, Vec::new());
    request.peer_prefix_hint = Some(ts::PeerPrefixHint {
        holder: "10.0.0.2:7100/1".to_string(),
        expected_tokens: 4096,
    });
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let frames = h.engine_in.recv_frames().await.unwrap();
    let add = decode_value(frames[1].as_ref()).unwrap();
    assert_eq!(add[28].as_str(), Some("10.0.0.2:7100/1"));
    assert_eq!(add[29].as_u64(), Some(4096));
    send(
        &mut h.engine_out,
        &batch("hinted", vec![10], 1, Some("stop"), None),
    )
    .await;
    complete(stream.message().bounded().await.unwrap().unwrap());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_epd_prefill_items_rendezvous_reaches_the_scheduler() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("epd-1", false, Vec::new());
    request.tokenized.as_mut().unwrap().input_ids = vec![1, 2, 3, 4, 5];
    request.mm_inputs = Some(ts::MultimodalInputs {
        items: vec![ts::MultimodalItem {
            modality: common::Modality::Image as i32,
            content_hash: 7u64.to_le_bytes().to_vec(),
            encoder_input: None,
            model_specific_tensors: Default::default(),
            placeholders: vec![ts::PlaceholderRange {
                offset: 1,
                length: 3,
            }],
            placeholder_token_id: Some(9),
        }],
    });
    request.encode_bootstrap_info = Some(ts::EncodeBootstrapInfo {
        items: vec![ts::EncodeItemBootstrapInfo {
            item_index: 0,
            bootstrap_host: "10.0.0.9".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: 41,
        }],
    });
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let frames = h.engine_in.recv_frames().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Add)
    );
    let payload = decode_value(frames[1].as_ref()).unwrap();
    let array = payload.as_array().expect("a positional array");
    assert_eq!(
        array.len(),
        23,
        "the extended form, through multimodal_inputs"
    );
    assert!(
        array[16..=18].iter().all(rmpv::Value::is_nil),
        "no KV rendezvous on an EPD prefill: {:?}",
        &array[16..=18]
    );
    let items = array[22].as_array().expect("multimodal inputs")[0]
        .as_array()
        .expect("items");
    let item = items[0].as_array().expect("an item");
    assert_eq!(item.len(), 10);
    assert!(item[4].is_nil(), "no feature: {:?}", item[4]);
    let handshake = item[9].as_map().expect("the handshake map");
    let field = |name: &str| {
        handshake
            .iter()
            .find(|(key, _)| key.as_str() == Some(name))
            .map(|(_, value)| value.clone())
            .unwrap_or_else(|| panic!("{name} in the handshake"))
    };
    assert_eq!(field("bootstrap_host").as_str(), Some("10.0.0.9"));
    assert_eq!(field("bootstrap_port").as_i64(), Some(8998));
    assert_eq!(field("bootstrap_room").as_i64(), Some(41));
    send(
        &mut h.engine_out,
        &batch("epd-1", vec![10], 1, Some("stop"), None),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert!(stream.message().bounded().await.unwrap().is_none());

    let mut refused = generate_request("epd-2", false, Vec::new());
    refused.encode_bootstrap_info = Some(ts::EncodeBootstrapInfo { items: vec![] });
    let status = h.client.generate(refused).await.expect_err("no items");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status
            .message()
            .contains("encode_bootstrap_info present but mm_inputs is missing"),
        "{}",
        status.message()
    );
    assert_scheduler_idle(&mut h.engine_in).await;
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_qwen35_image_request_carries_the_position_table_the_engine_would_compute() {
    const IMAGE_TOKEN: u32 = 248056;
    let qwen35 = TokenSpeedModelInfo {
        model_type: "qwen3_5".to_string(),
        architectures: vec!["Qwen3_5ForConditionalGeneration".to_string()],
        mrope_positions: Some(true),
        spatial_merge_size: Some(2),
        image_token_id: Some(IMAGE_TOKEN),
        video_token_id: Some(248057),
        supports_vision: true,
        supports_multimodal: true,
        supported_modalities: vec![1],
        ..model_info()
    };
    let image_request = |id: &str| {
        let mut request = generate_request(id, false, Vec::new());
        let mut ids = vec![10, 248053];
        ids.extend([IMAGE_TOKEN; 6]);
        ids.push(11);
        request.tokenized.as_mut().unwrap().input_ids = ids;
        request.mm_inputs = Some(ts::MultimodalInputs {
            items: vec![ts::MultimodalItem {
                modality: common::Modality::Image as i32,
                content_hash: 7u64.to_le_bytes().to_vec(),
                encoder_input: Some(ts::TensorData {
                    shape: vec![6, 4],
                    dtype: "bfloat16".to_string(),
                    payload: Some(ts::tensor_data::Payload::Inline(vec![0u8; 48].into())),
                }),
                model_specific_tensors: [(
                    "image_grid_thw".to_string(),
                    ts::TensorData {
                        shape: vec![1, 3],
                        dtype: "int64".to_string(),
                        payload: Some(ts::tensor_data::Payload::Inline(
                            [1i64, 4, 6]
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect::<Vec<u8>>()
                                .into(),
                        )),
                    },
                )]
                .into(),
                placeholders: vec![ts::PlaceholderRange {
                    offset: 2,
                    length: 6,
                }],
                placeholder_token_id: Some(IMAGE_TOKEN),
            }],
        });
        request
    };

    let mut h = harness(qwen35.clone(), None).await;
    let mut stream = h
        .client
        .generate(image_request("mrope-1"))
        .await
        .expect("generate")
        .into_inner();
    let frames = h.engine_in.recv_frames().await.unwrap();
    let payload = decode_value(frames[1].as_ref()).unwrap();
    let array = payload.as_array().expect("a positional array");
    let mm = array[22].as_array().expect("multimodal inputs");
    assert_eq!(mm.len(), 7);
    let table = mm[3].as_array().expect("the position table tuple");
    assert_eq!(table[0].as_str(), Some("int64"));
    assert_eq!(
        table[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![3, 9]
    );
    let raw_view = |value: &rmpv::Value| -> Vec<u8> {
        match value {
            rmpv::Value::Ext(_, bytes) => bytes.clone(),
            other => panic!("expected the raw-view ext, got {other:?}"),
        }
    };
    let values: Vec<i64> = raw_view(&table[2])
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    assert_eq!(
        values,
        vec![
            0, 1, 2, 2, 2, 2, 2, 2, 5, // time
            0, 1, 2, 2, 2, 3, 3, 3, 5, // height
            0, 1, 2, 3, 4, 2, 3, 4, 5, // width
        ]
    );
    let delta = mm[4].as_array().expect("the delta tuple");
    assert_eq!(
        delta[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![1, 1]
    );
    assert_eq!(
        i64::from_le_bytes(raw_view(&delta[2]).as_chunks::<8>().0[0]),
        -3
    );
    assert_eq!(mm[5].as_i64(), Some(-3));
    assert!(mm[6].is_nil());
    send(
        &mut h.engine_out,
        &batch("mrope-1", vec![10], 1, Some("stop"), None),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_scheduler_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let without_facts = TokenSpeedModelInfo {
        spatial_merge_size: None,
        image_token_id: None,
        video_token_id: None,
        ..qwen35
    };
    let mut h = harness(without_facts, None).await;
    let status = h
        .client
        .generate(image_request("mrope-2"))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status.message().contains("did not provide"),
        "{}",
        status.message()
    );
    assert_scheduler_idle(&mut h.engine_in).await;
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_qwen3_omni_request_carries_the_position_table_the_engine_would_compute() {
    let omni = TokenSpeedModelInfo {
        model_type: "qwen3_omni_moe".to_string(),
        architectures: vec!["Qwen3OmniMoeForConditionalGeneration".to_string()],
        mrope_positions: Some(true),
        spatial_merge_size: Some(2),
        position_id_per_seconds: Some(13.0),
        seconds_per_chunk: Some(2.0),
        supports_vision: true,
        supports_multimodal: true,
        supported_modalities: vec![1, 2, 3],
        ..model_info()
    };
    let tensor = |dtype: &str, shape: Vec<u32>, bytes: Vec<u8>| ts::TensorData {
        shape,
        dtype: dtype.to_string(),
        payload: Some(ts::tensor_data::Payload::Inline(bytes.into())),
    };
    let grid = |rows: [i64; 3]| {
        tensor(
            "int64",
            vec![1, 3],
            rows.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    };
    let item = |modality: common::Modality,
                hash: u64,
                offset: u32,
                length: u32,
                tensors: Vec<(&str, ts::TensorData)>| ts::MultimodalItem {
        modality: modality as i32,
        content_hash: hash.to_le_bytes().to_vec(),
        encoder_input: Some(tensor(
            "bfloat16",
            vec![length, 4],
            vec![0u8; length as usize * 8],
        )),
        model_specific_tensors: tensors
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect(),
        placeholders: vec![ts::PlaceholderRange { offset, length }],
        placeholder_token_id: None,
    };
    let mixed_request = |id: &str| {
        let mut request = generate_request(id, false, Vec::new());
        request.tokenized.as_mut().unwrap().input_ids = (0..25).collect();
        request.mm_inputs = Some(ts::MultimodalInputs {
            items: vec![
                item(
                    common::Modality::Video,
                    3,
                    15,
                    8,
                    vec![
                        ("video_grid_thw", grid([2, 4, 4])),
                        (
                            "video_second_per_grid",
                            tensor("float32", vec![1], 1.0f32.to_le_bytes().to_vec()),
                        ),
                    ],
                ),
                item(common::Modality::Audio, 1, 2, 3, Vec::new()),
                item(
                    common::Modality::Image,
                    2,
                    8,
                    4,
                    vec![("image_grid_thw", grid([1, 4, 4]))],
                ),
            ],
        });
        request
    };

    let mut h = harness(omni.clone(), None).await;
    let mut stream = h
        .client
        .generate(mixed_request("omni-1"))
        .await
        .expect("generate")
        .into_inner();
    let frames = h.engine_in.recv_frames().await.unwrap();
    let payload = decode_value(frames[1].as_ref()).unwrap();
    let array = payload.as_array().expect("a positional array");
    let mm = array[22].as_array().expect("multimodal inputs");
    let raw_view = |value: &rmpv::Value| -> Vec<u8> {
        match value {
            rmpv::Value::Ext(_, bytes) => bytes.clone(),
            other => panic!("expected the raw-view ext, got {other:?}"),
        }
    };
    let table = mm[3].as_array().expect("the position table tuple");
    assert_eq!(
        table[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect::<Vec<_>>(),
        vec![3, 25]
    );
    let values: Vec<i64> = raw_view(&table[2])
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    let (time, rest) = values.split_at(25);
    let (height, width) = rest.split_at(25);
    for axis in [time, height, width] {
        assert_eq!(&axis[..8], &(0..8).collect::<Vec<i64>>()[..]);
        assert_eq!(&axis[12..15], &[10, 11, 12]);
        assert_eq!(&axis[23..], &[27, 28]);
    }
    assert_eq!(&time[8..12], &[8, 8, 8, 8]);
    assert_eq!(&height[8..12], &[8, 8, 9, 9]);
    assert_eq!(&width[8..12], &[8, 9, 8, 9]);
    assert_eq!(&time[15..23], &[13, 13, 13, 13, 26, 26, 26, 26]);
    assert_eq!(&height[15..23], &[13, 13, 14, 14, 13, 13, 14, 14]);
    assert_eq!(&width[15..23], &[13, 14, 13, 14, 13, 14, 13, 14]);
    let delta = mm[4].as_array().expect("the delta tuple");
    assert_eq!(
        i64::from_le_bytes(raw_view(&delta[2]).as_chunks::<8>().0[0]),
        4
    );
    assert_eq!(mm[5].as_i64(), Some(4));
    send(
        &mut h.engine_out,
        &batch("omni-1", vec![10], 1, Some("stop"), None),
    )
    .await;
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_scheduler_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let without_merge = TokenSpeedModelInfo {
        spatial_merge_size: None,
        ..omni
    };
    let mut h = harness(without_merge, None).await;
    let status = h
        .client
        .generate(mixed_request("omni-2"))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status
            .message()
            .contains("thinker_config.vision_config.spatial_merge_size"),
        "{}",
        status.message()
    );
    assert_scheduler_idle(&mut h.engine_in).await;
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_idle_rank_keeps_its_zero_entry_once_a_sibling_reports() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_count = 2;
    config.model.data_parallel_size = 2;
    let server = TokenSpeedServicerServer::start(config).expect("servicer starts");
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        ..default_ready_response()
    };
    let (rank0, rank1) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready(0)),
        connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready(1)),
    );
    let (mut rank0_in, mut rank0_out) = rank0.expect("rank 0 handshake").split();
    let _rank1 = rank1.expect("rank 1 handshake");
    wait_until(|| server.engine_ready()).await;
    let mut client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);

    let mut request = generate_request("r0", true, Vec::new());
    request.data_parallel_rank = Some(0);
    let mut stream = client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut rank0_in).await;
    send(
        &mut rank0_out,
        &batch("r0", vec![10], 1, None, Some((2, 1, 10, 100))),
    )
    .await;
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![10]
    );
    wait_until(|| {
        server
            .state
            .shared
            .engine
            .client
            .get()
            .is_some_and(|client| !client.get_loads().loads.is_empty())
    })
    .await;

    let loads = client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.dp_rank_count, 2);
    assert_eq!(
        loads
            .loads
            .iter()
            .map(|load| (load.dp_rank, load.num_running_reqs, load.num_waiting_reqs))
            .collect::<Vec<_>>(),
        vec![(0, 2, 1), (1, 0, 0)]
    );
    let idle = client
        .get_loads(ts::GetLoadsRequest {
            dp_rank: Some(1),
            include: Vec::new(),
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        idle.loads
            .iter()
            .map(|load| (load.dp_rank, load.num_running_reqs))
            .collect::<Vec<_>>(),
        vec![(1, 0)]
    );
    let source = kv_events::LoadFromState(Arc::downgrade(&server.state));
    let record = kv_events::LoadSource::load(&source, Some(1)).expect("the idle rank's record");
    assert_eq!((record.running_requests, record.waiting_requests), (0, 0));
    assert!(kv_events::LoadSource::load(&source, Some(2)).is_none());

    drop(stream);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_disaggregated_request_is_placed_on_the_rank_of_its_rooms_residue() {
    let logs = captured_logs();
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_count = 2;
    config.model.data_parallel_size = 2;
    let server = TokenSpeedServicerServer::start(config).expect("servicer starts");
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        ..default_ready_response()
    };
    let (first, second) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready(1)),
        connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready(0)),
    );
    let (mut rank1_in, mut rank1_out) = first.expect("identity 0 handshake").split();
    let (mut rank0_in, mut rank0_out) = second.expect("identity 1 handshake").split();
    wait_until(|| server.engine_ready()).await;
    let mut client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);

    let mut odd = client
        .generate(disaggregated_request("room-7", 7))
        .await
        .expect("generate")
        .into_inner();
    let add = recv_add(&mut rank1_in).await;
    assert_eq!((add.rid.as_str(), add.bootstrap_room), ("room-7", Some(7)));
    let mut even = client
        .generate(disaggregated_request("room-8", 8))
        .await
        .expect("generate")
        .into_inner();
    let add = recv_add(&mut rank0_in).await;
    assert_eq!((add.rid.as_str(), add.bootstrap_room), ("room-8", Some(8)));
    let mut pinned_request = generate_request("pin-1", false, Vec::new());
    pinned_request.data_parallel_rank = Some(1);
    let mut pinned = client
        .generate(pinned_request)
        .await
        .expect("generate")
        .into_inner();
    let add = recv_add(&mut rank1_in).await;
    assert_eq!((add.rid.as_str(), add.bootstrap_room), ("pin-1", None));

    let answer = |rid: &str, identity: u32| BatchTokenIDOutSlim {
        engine_index: identity,
        ..batch(rid, vec![10], 1, Some("stop"), None)
    };
    send(&mut rank1_out, &answer("room-7", 0)).await;
    send(&mut rank0_out, &answer("room-8", 1)).await;
    send(&mut rank1_out, &answer("pin-1", 0)).await;
    for stream in [&mut odd, &mut even, &mut pinned] {
        let done = complete(stream.message().bounded().await.unwrap().unwrap());
        assert_eq!(done.finish_reason, "stop");
        assert!(stream.message().bounded().await.unwrap().is_none());
    }

    let mut yielding = disaggregated_request("pinned-9", 9);
    yielding.data_parallel_rank = Some(0);
    let mut first_yield = client
        .generate(yielding)
        .await
        .expect("generate")
        .into_inner();
    let add = recv_add(&mut rank1_in).await;
    assert_eq!(
        (add.rid.as_str(), add.bootstrap_room),
        ("pinned-9", Some(9))
    );
    let mut yielding_again = disaggregated_request("pinned-11", 11);
    yielding_again.data_parallel_rank = Some(0);
    let mut second_yield = client
        .generate(yielding_again)
        .await
        .expect("generate")
        .into_inner();
    let add = recv_add(&mut rank1_in).await;
    assert_eq!(
        (add.rid.as_str(), add.bootstrap_room),
        ("pinned-11", Some(11))
    );
    send(&mut rank1_out, &answer("pinned-9", 0)).await;
    send(&mut rank1_out, &answer("pinned-11", 0)).await;
    for stream in [&mut first_yield, &mut second_yield] {
        let done = complete(stream.message().bounded().await.unwrap().unwrap());
        assert_eq!(done.finish_reason, "stop");
        assert!(stream.message().bounded().await.unwrap().is_none());
    }
    let lines = logs.lines_containing("pinned-9");
    assert_eq!(lines.len(), 1, "one warning line: {lines:?}");
    for field in [
        "WARN",
        "data_parallel_rank conflicts with the bootstrap_room residue",
        "data_parallel_rank=0",
        "bootstrap_room=9",
        "dp_size=2",
    ] {
        assert!(lines[0].contains(field), "{field} in {}", lines[0]);
    }
    assert!(
        logs.lines_containing("pinned-11").is_empty(),
        "the connection's second yield logs below WARN: {:?}",
        logs.lines_containing("pinned-11")
    );

    let mut outside = generate_request("pin-9", false, Vec::new());
    outside.data_parallel_rank = Some(9);
    let status = client.generate(outside).await.expect_err("out of range");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status
            .message()
            .contains("data_parallel_rank must be in [0, 2)"),
        "{}",
        status.message()
    );
    assert_scheduler_idle(&mut rank0_in).await;
    assert_scheduler_idle(&mut rank1_in).await;
    assert_eq!(server.active_requests(), 0);

    let mut queued_r1_req = generate_request("queued-r1", false, Vec::new());
    queued_r1_req.data_parallel_rank = Some(1);
    queued_r1_req
        .sampling_params
        .as_mut()
        .expect("sampling_params")
        .max_new_tokens = Some(100);
    let mut queued_r1_stream = client
        .generate(queued_r1_req)
        .await
        .expect("generate on rank 1")
        .into_inner();
    let _queued_add = recv_add(&mut rank1_in).await;
    send(
        &mut rank1_out,
        &BatchTokenIDOutSlim {
            engine_index: 0,
            ..batch("load-r1", vec![], 0, None, Some((1, 3, 20, 100)))
        },
    )
    .await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let r1_before_tp = loop {
        let r1 = client
            .get_loads(ts::GetLoadsRequest {
                dp_rank: Some(1),
                ..Default::default()
            })
            .await
            .expect("rank 1 GetLoads")
            .into_inner();
        if r1.dp_rank_count_verified {
            assert_eq!(r1.loads.len(), 1);
            assert_eq!(r1.loads[0].dp_rank, 1);
            assert!((r1.loads[0].token_usage - 0.2).abs() < 1e-9);
            assert!(
                r1.loads[0].num_waiting_uncached_tokens > 0,
                "queued prompt submitted to swapped rank 1 must be estimated on rank 1: {:?}",
                r1.loads[0]
            );
            break r1.loads[0].gen_throughput;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "swapped rank 1 load should verify: {r1:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    let r0 = client
        .get_loads(ts::GetLoadsRequest {
            dp_rank: Some(0),
            ..Default::default()
        })
        .await
        .expect("rank 0 GetLoads")
        .into_inner();
    assert!(
        !r0.dp_rank_count_verified,
        "unreported rank 0 must not be certified by engine index 0's snapshot"
    );
    assert_eq!(
        r0.loads[0].num_waiting_uncached_tokens, 0,
        "rank 0 must not inherit rank 1's queued prompt work"
    );
    assert!(r0.loads[0].is_placeholder);
    let r0_before_tp = r0.loads[0].gen_throughput;
    send(
        &mut rank1_out,
        &BatchTokenIDOutSlim {
            engine_index: 0,
            ..batch("queued-r1", vec![10; 100], 100, Some("stop"), None)
        },
    )
    .await;
    let done = complete(queued_r1_stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert!(queued_r1_stream
        .message()
        .bounded()
        .await
        .unwrap()
        .is_none());
    let r1_after = client
        .get_loads(ts::GetLoadsRequest {
            dp_rank: Some(1),
            ..Default::default()
        })
        .await
        .expect("rank 1 GetLoads after tokens")
        .into_inner();
    let r0_after = client
        .get_loads(ts::GetLoadsRequest {
            dp_rank: Some(0),
            ..Default::default()
        })
        .await
        .expect("rank 0 GetLoads after tokens")
        .into_inner();
    assert!(
        r1_after.loads[0].gen_throughput > r1_before_tp + 10.0,
        "engine 0 tokens must credit swapped handshake rank 1 (before={r1_before_tp}, after={})",
        r1_after.loads[0].gen_throughput
    );
    assert!(
        r0_after.loads[0].gen_throughput <= r0_before_tp + 1e-6,
        "engine 0 tokens must not credit handshake rank 0 (before={r0_before_tp}, after={})",
        r0_after.loads[0].gen_throughput
    );
    let all = client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .expect("all GetLoads")
        .into_inner();
    assert!(!all.dp_rank_count_verified);
    assert!(all.loads[0].is_placeholder && !all.loads[1].is_placeholder);
    let source = kv_events::LoadFromState(Arc::downgrade(&server.state));
    let rank1 = kv_events::LoadSource::load(&source, Some(1)).expect("rank 1 record");
    assert_eq!(rank1.dp_rank_count, Some(2));
    assert_eq!(rank1.dp_rank_mask, Some(0b11));
    let rank0 = kv_events::LoadSource::load(&source, Some(0)).expect("rank 0 placeholder");
    assert_eq!(rank0.dp_rank_count, Some(0));
    assert_eq!(rank0.dp_rank_mask, Some(0b11));

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[test]
fn structured_outputs_support_follows_the_launcher_args() {
    use engine_zmq_adapter::{
        StructuredOutputBackend,
        StructuredOutputsBackendConfig::{Other, Pinned},
        StructuredOutputsSupport,
    };
    let support = |server_args_json: &str| {
        structured_outputs_support(&TokenSpeedModelInfo {
            server_args_json: server_args_json.to_string(),
            ..model_info()
        })
    };
    assert_eq!(
        support(r#"{"grammar_backend":"xgrammar"}"#),
        Pinned(StructuredOutputBackend::Xgrammar).into()
    );
    assert_eq!(
        support(r#"{"grammar_backend":"none"}"#),
        StructuredOutputsSupport::DISABLED
    );
    assert_eq!(support(r#"{"model":"org/model"}"#), Other.into());
    assert_eq!(support(""), Other.into());
    assert_eq!(support(r#"{"grammar_backend":"other"}"#), Other.into());
}

#[tokio::test]
async fn a_constraint_the_grammar_backend_cannot_enforce_is_refused_before_the_scheduler() {
    use ts::sampling_params::Constraint;

    let with_backend = |server_args_json: &str| TokenSpeedModelInfo {
        server_args_json: server_args_json.to_string(),
        ..model_info()
    };
    let constrained = |id: &str, constraint: Constraint| {
        let mut request = generate_request(id, false, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint = Some(constraint);
        request
    };
    const SCHEMA: &str = r#"{"type":"object","properties":{"city":{"type":"string"}}}"#;
    const MULTIPLE_OF: &str = r#"{"type":"integer","multipleOf":3}"#;
    let schema = || Constraint::JsonSchema(SCHEMA.to_string());
    let regex = || Constraint::Regex("[0-9]+".to_string());

    {
        let mut h = harness(with_backend(r#"{"grammar_backend":"none"}"#), None).await;
        for (id, constraint) in [
            ("n1", schema()),
            ("n2", regex()),
            ("n3", Constraint::EbnfGrammar("root ::= \"a\"".to_string())),
            (
                "n4",
                Constraint::StructuralTag(r#"{"format":{}}"#.to_string()),
            ),
        ] {
            let status = h
                .client
                .generate(constrained(id, constraint))
                .await
                .expect_err("refused");
            assert_eq!(status.code(), Code::InvalidArgument, "{id}");
            assert!(
                status
                    .message()
                    .contains("grammar backend disabled (`none`)"),
                "{id}: {}",
                status.message()
            );
        }
        assert_scheduler_idle(&mut h.engine_in).await;
        let _stream = h
            .client
            .generate(generate_request("n5", false, Vec::new()))
            .await
            .expect("generate")
            .into_inner();
        assert_eq!(recv_add(&mut h.engine_in).await.rid, "n5");
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }

    {
        let mut h = harness(with_backend(r#"{"grammar_backend":"xgrammar"}"#), None).await;
        let _schema_stream = h
            .client
            .generate(constrained("x1", schema()))
            .await
            .expect("generate")
            .into_inner();
        let sent = recv_add(&mut h.engine_in).await;
        assert_eq!(sent.sampling_params.json_schema.as_deref(), Some(SCHEMA));
        let _regex_stream = h
            .client
            .generate(constrained("x2", regex()))
            .await
            .expect("generate")
            .into_inner();
        let sent = recv_add(&mut h.engine_in).await;
        assert_eq!(sent.sampling_params.regex.as_deref(), Some("[0-9]+"));
        let status = h
            .client
            .generate(constrained(
                "x3",
                Constraint::JsonSchema(MULTIPLE_OF.to_string()),
            ))
            .await
            .expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(
            status.message().contains("`multipleOf` at its root")
                && status.message().contains("not supported by xgrammar"),
            "{}",
            status.message()
        );
        assert_scheduler_idle(&mut h.engine_in).await;
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }

    {
        let mut h = harness(with_backend(r#"{"model":"org/model"}"#), None).await;
        let _stream = h
            .client
            .generate(constrained(
                "u1",
                Constraint::JsonSchema(MULTIPLE_OF.to_string()),
            ))
            .await
            .expect("generate")
            .into_inner();
        let sent = recv_add(&mut h.engine_in).await;
        assert_eq!(
            sent.sampling_params.json_schema.as_deref(),
            Some(MULTIPLE_OF)
        );
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn a_prompt_the_window_cannot_hold_is_refused_before_the_scheduler() {
    let mut h = harness(model_info(), None).await;
    for (input_ids, max_new_tokens) in [
        (vec![7; 1_049_692], Some(16_384)),
        (vec![7; 1_048_576], None),
        (Vec::new(), Some(8)),
    ] {
        let mut request = generate_request("window", true, Vec::new());
        request
            .tokenized
            .as_mut()
            .unwrap()
            .input_ids
            .clone_from(&input_ids);
        request.sampling_params.as_mut().unwrap().max_new_tokens = max_new_tokens;
        let status = h
            .client
            .generate(request)
            .await
            .expect_err("the prompt leaves no room for output");
        assert_eq!(status.code(), Code::InvalidArgument);
        if input_ids.is_empty() {
            assert!(status.message().contains("empty"), "{}", status.message());
        } else {
            assert!(
                status.message().contains(&input_ids.len().to_string()),
                "{}",
                status.message()
            );
            assert!(status.message().contains("1048576"), "{}", status.message());
        }
    }
    let mut request = generate_request("window", true, Vec::new());
    request.tokenized = None;
    let status = h
        .client
        .generate(request)
        .await
        .expect_err("no tokenized input");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_scheduler_idle(&mut h.engine_in).await;
    assert!(h.server.engine_ready());
    let _stream = h
        .client
        .generate(generate_request("window", true, Vec::new()))
        .await
        .expect("healthy request after refusal")
        .into_inner();
    let accepted = recv_add(&mut h.engine_in).await;
    assert_eq!(accepted.rid, "window");
    assert_eq!(accepted.input_ids, vec![1, 2, 3]);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_configured_silence_bound_and_prefill_allowance_reach_the_scheduler_link() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let window = Duration::from_millis(300);
    let allowance = Duration::from_secs(3);
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_silence_timeout = window;
    config.servicer.engine_prefill_tokens_per_sec = 1;
    let server = TokenSpeedServicerServer::start(config).unwrap();
    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .await
    .expect("mock scheduler handshake");
    wait_until(|| server.engine_ready()).await;
    let mut client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let (mut engine_in, _engine_out) = engine.split();
    let started = Instant::now();
    let mut stream = client
        .generate(generate_request("r-silent", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    assert_eq!(recv_add(&mut engine_in).await.input_ids, vec![1, 2, 3]);
    let status = stream
        .message()
        .bounded()
        .await
        .expect_err("a scheduler silent past the window and the allowance is dead");
    assert!(
        status
            .message()
            .contains("engine core reported fatal failure"),
        "{}",
        status.message()
    );
    let elapsed = started.elapsed();
    assert!(
        elapsed >= window + allowance && elapsed < Duration::from_secs(15),
        "given up on at the window plus the prompt's allowance, not before or much after: {elapsed:?}"
    );
    server.stop(Duration::from_secs(5)).unwrap();
}

async fn bounded_servicer(
    dir: &std::path::Path,
    model: TokenSpeedModelInfo,
    window: Duration,
    tokens_per_sec: u64,
) -> (
    TokenSpeedServicerServer,
    MockEngineInput,
    MockEngineOutput,
    TokenSpeedSchedulerClient<Channel>,
) {
    let handshake = handshake_address(dir);
    let mut config = config(dir, &handshake, model);
    config.servicer.engine_silence_timeout = window;
    config.servicer.engine_prefill_tokens_per_sec = tokens_per_sec;
    let server = TokenSpeedServicerServer::start(config).unwrap();
    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .await
    .expect("mock scheduler handshake");
    wait_until(|| server.engine_ready()).await;
    let client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let (engine_in, engine_out) = engine.split();
    (server, engine_in, engine_out, client)
}

fn long_prompt(id: &str) -> ts::GenerateRequest {
    let mut request = generate_request(id, true, Vec::new());
    request.tokenized = Some(ts::TokenizedInput {
        input_ids: vec![7; 4_000],
        original_text: String::new(),
    });
    request
}

#[tokio::test]
#[expect(
    clippy::print_stdout,
    reason = "the cell's measured verdict time is the proof the pull request quotes"
)]
async fn kv_events_published_through_a_long_prefill_keep_the_scheduler_alive_past_the_silence_bound(
) {
    use zeromq::{prelude::*, PubSocket};

    use crate::{kv_events::golden, testing::bound_port};

    let mut publisher = PubSocket::new();
    let port = bound_port(
        &publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string(),
    );
    let dir = tempfile::tempdir().unwrap();
    let window = Duration::from_secs(1);
    let allowance = Duration::from_millis(400);
    let first_output_at = Duration::from_secs(3);
    let mut model = model_info();
    model.kv_events_endpoint = format!("tcp://*:{port}");
    model.kv_events_topic = "kv".to_string();
    let (server, mut engine_in, mut engine_out, mut client) =
        bounded_servicer(dir.path(), model, window, 10_000).await;

    // The relay's subscription reaches the publisher a moment after the
    // connect: publish sequence 0 until a subscriber sees it.
    let mut events = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect("subscribe")
        .into_inner();
    let batch1 = golden::bytes(golden::BATCH1);
    let mut live = false;
    for _ in 0..200 {
        publisher
            .send(golden::frame(b"kv", 0, &batch1))
            .await
            .expect("publish");
        if let Ok(item) = tokio::time::timeout(Duration::from_millis(50), events.message()).await {
            item.expect("stream open").expect("a batch");
            live = true;
            break;
        }
    }
    assert!(live, "the relay's subscription went live");
    drop(events);

    let started = Instant::now();
    let mut stream = client
        .generate(long_prompt("r-prefill"))
        .await
        .expect("generate")
        .into_inner();
    assert_eq!(recv_add(&mut engine_in).await.input_ids.len(), 4_000);
    let scheduler = async {
        let batch2 = golden::bytes(golden::BATCH2);
        let mut published = 0u64;
        while started.elapsed() + Duration::from_millis(200) < first_output_at {
            tokio::time::sleep(Duration::from_millis(200)).await;
            published += 1;
            publisher
                .send(golden::frame(b"kv", published, &batch2))
                .await
                .expect("publish");
        }
        tokio::time::sleep(first_output_at.saturating_sub(started.elapsed())).await;
        let mut done = batch("r-prefill", vec![10], 1, Some("stop"), None);
        done.prompt_tokens = vec![4_000];
        send(&mut engine_out, &done).await;
        published
    };
    let ((first, elapsed), published) = tokio::join!(
        async {
            let first = stream.message().bounded().await;
            (first, started.elapsed())
        },
        scheduler
    );
    println!(
        "PROOF cell=long_prefill_with_kv_events window_ms={} allowance_ms={} prompt_tokens=4000 \
         first_output_at_ms={} kv_batches_by_then={published} outcome={} elapsed_ms={}",
        window.as_millis(),
        allowance.as_millis(),
        first_output_at.as_millis(),
        match &first {
            Ok(Some(_)) => "served".to_string(),
            Ok(None) => "ended".to_string(),
            Err(status) => format!("err({})", status.message()),
        },
        elapsed.as_millis(),
    );
    let first = first
        .expect("served: the publisher's live batches were the scheduler's progress")
        .expect("the first chunk");
    assert_eq!(chunk_tokens(first), vec![10]);
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert!(
        elapsed >= first_output_at && elapsed < Duration::from_secs(15),
        "served when the scheduler answered, not much after: {elapsed:?}"
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    server.stop(Duration::from_secs(5)).unwrap();
}

#[tokio::test]
#[expect(
    clippy::print_stdout,
    reason = "the cell's measured verdict time is the proof the pull request quotes"
)]
async fn a_long_prefill_with_the_publisher_quiet_is_given_up_on_at_the_window_past_the_allowance() {
    let dir = tempfile::tempdir().unwrap();
    let window = Duration::from_secs(1);
    let allowance = Duration::from_millis(400);
    let (server, mut engine_in, _engine_out, mut client) =
        bounded_servicer(dir.path(), model_info(), window, 10_000).await;
    let started = Instant::now();
    let mut stream = client
        .generate(long_prompt("r-quiet"))
        .await
        .expect("generate")
        .into_inner();
    assert_eq!(recv_add(&mut engine_in).await.input_ids.len(), 4_000);
    let status = stream
        .message()
        .bounded()
        .await
        .expect_err("a quiet scheduler silent past the window and the allowance is dead");
    let elapsed = started.elapsed();
    println!(
        "PROOF cell=long_prefill_quiet window_ms={} allowance_ms={} prompt_tokens=4000 \
         first_output_at_ms=never kv_batches_by_then=0 outcome=err({}) elapsed_ms={}",
        window.as_millis(),
        allowance.as_millis(),
        status.message(),
        elapsed.as_millis(),
    );
    assert!(
        status
            .message()
            .contains("engine core reported fatal failure"),
        "{}",
        status.message()
    );
    assert!(
        elapsed >= window + allowance && elapsed < Duration::from_secs(15),
        "given up on at the window plus the prompt's allowance, not before or much after: {elapsed:?}"
    );
    server.stop(Duration::from_secs(5)).unwrap();
}

async fn metrics_harness(
    model: TokenSpeedModelInfo,
    tokenizer: Option<Arc<dyn Tokenizer>>,
) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model);
    config.servicer.metrics_bind_address = Some("127.0.0.1:0".to_string());
    let server = match tokenizer {
        Some(tokenizer) => TokenSpeedServicerServer::start_with_tokenizer(config, tokenizer),
        None => TokenSpeedServicerServer::start(config),
    }
    .expect("servicer starts");
    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        EngineCoreReadyResponse {
            cache_trace_epochs: vec!["capture-epoch".to_string()],
            ..default_ready_response()
        },
    )
    .await
    .expect("mock scheduler handshake");
    wait_until(|| server.engine_ready()).await;
    let client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let (engine_in, engine_out) = engine.split();
    Harness {
        server,
        engine_in,
        engine_out,
        client,
        _dir: dir,
    }
}

fn scrape(server: &TokenSpeedServicerServer) -> String {
    let address = server
        .metrics_address()
        .expect("a metrics listener")
        .parse()
        .expect("a socket address");
    let (status, body) = http_get(address, "/metrics");
    assert_eq!(status, 200);
    body
}

fn sample(body: &str, name: &str, labels: &str) -> f64 {
    let prefix = format!("{name}{{");
    body.lines()
        .find(|line| {
            line.starts_with(&prefix) && labels.split(',').all(|label| line.contains(label))
        })
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("no sample {name}{{{labels}}} in:\n{body}"))
}

const GOLDEN_SCRAPE: &str = r#"
# HELP smg_servicer_e2e_request_latency_seconds Seconds from a request's arrival at the servicer to the end of its stream.
# HELP smg_servicer_generation_tokens_total Generated tokens streamed to callers.
# HELP smg_servicer_inter_token_latency_seconds Seconds between consecutive output chunks of a choice, per token when a chunk carries several (servicer clock; sampled above a pending-observation bound).
# HELP smg_servicer_metrics_dropped_total Observations the pressure sampler dropped, by family.
# HELP smg_servicer_metrics_scrape_seconds How long the last scrape took to render.
# HELP smg_servicer_metrics_scrapes_total Scrapes answered, by HTTP status code.
# HELP smg_servicer_prompt_tokens_cached_total Prompt tokens the engine served from its prefix cache.
# HELP smg_servicer_prompt_tokens_total Prompt tokens as the engine reported them at each request's first output.
# HELP smg_servicer_request_errors_total Requests that failed with a gRPC status, by code.
# HELP smg_servicer_request_generation_tokens Generated tokens per request.
# HELP smg_servicer_request_params_max_tokens The max_tokens parameter of requests that set it.
# HELP smg_servicer_request_params_n The n parameter of requests.
# HELP smg_servicer_request_prompt_tokens Prompt tokens per request.
# HELP smg_servicer_request_time_per_output_token_seconds Mean seconds per generated token after the first, per request (servicer clock).
# HELP smg_servicer_requests_active Admitted requests still preprocessing, streaming, or unwinding an abort.
# HELP smg_servicer_requests_refused_total Requests refused before they reached the engine, by reason.
# HELP smg_servicer_requests_total Requests whose stream ended, by how they ended; a fan-out (n > 1) is one request with the reason of its last choice to end, an abort winning.
# HELP smg_servicer_start_time_seconds When the servicer started, in seconds since the Unix epoch.
# HELP smg_servicer_state The servicer's lifecycle state, one-hot: starting, serving, warming_up (readiness held, admitting the warm-up's own requests only), draining (admission closed) or engine_down.
# HELP smg_servicer_string_stops_total Requests this servicer ended on a stop string it matched itself.
# HELP smg_servicer_time_to_first_token_seconds Seconds from a request's arrival at the servicer to its first output.
# TYPE smg_servicer_e2e_request_latency_seconds histogram
# TYPE smg_servicer_generation_tokens_total counter
# TYPE smg_servicer_inter_token_latency_seconds histogram
# TYPE smg_servicer_metrics_dropped_total counter
# TYPE smg_servicer_metrics_scrape_seconds gauge
# TYPE smg_servicer_metrics_scrapes_total counter
# TYPE smg_servicer_prompt_tokens_cached_total counter
# TYPE smg_servicer_prompt_tokens_total counter
# TYPE smg_servicer_request_errors_total counter
# TYPE smg_servicer_request_generation_tokens histogram
# TYPE smg_servicer_request_params_max_tokens histogram
# TYPE smg_servicer_request_params_n histogram
# TYPE smg_servicer_request_prompt_tokens histogram
# TYPE smg_servicer_request_time_per_output_token_seconds histogram
# TYPE smg_servicer_requests_active gauge
# TYPE smg_servicer_requests_refused_total counter
# TYPE smg_servicer_requests_total counter
# TYPE smg_servicer_start_time_seconds gauge
# TYPE smg_servicer_state gauge
# TYPE smg_servicer_string_stops_total counter
# TYPE smg_servicer_time_to_first_token_seconds histogram
smg_servicer_e2e_request_latency_seconds_count{model="served",wire="tokenspeed",rank="0"} 5
smg_servicer_e2e_request_latency_seconds_sum{model="served",wire="tokenspeed",rank="0"} <v>
smg_servicer_generation_tokens_total{model="served",wire="tokenspeed",rank="0"} 8
smg_servicer_inter_token_latency_seconds_count{model="served",wire="tokenspeed",rank="0"} 2
smg_servicer_inter_token_latency_seconds_sum{model="served",wire="tokenspeed",rank="0"} <v>
smg_servicer_metrics_dropped_total{model="served",wire="tokenspeed",family="inter_token_latency"} 0
smg_servicer_metrics_scrape_seconds{model="served",wire="tokenspeed"} <v>
smg_servicer_metrics_scrapes_total{model="served",wire="tokenspeed",code="200"} 0
smg_servicer_metrics_scrapes_total{model="served",wire="tokenspeed",code="500"} 0
smg_servicer_prompt_tokens_cached_total{model="served",wire="tokenspeed",rank="0"} 1
smg_servicer_prompt_tokens_total{model="served",wire="tokenspeed",rank="0"} 15
smg_servicer_request_errors_total{model="served",wire="tokenspeed",code="unavailable"} 1
smg_servicer_request_generation_tokens_count{model="served",wire="tokenspeed",rank="0"} 5
smg_servicer_request_generation_tokens_sum{model="served",wire="tokenspeed",rank="0"} 8
smg_servicer_request_params_max_tokens_count{model="served",wire="tokenspeed",rank="0"} 5
smg_servicer_request_params_max_tokens_sum{model="served",wire="tokenspeed",rank="0"} 40
smg_servicer_request_params_n_count{model="served",wire="tokenspeed",rank="0"} 5
smg_servicer_request_params_n_sum{model="served",wire="tokenspeed",rank="0"} 5
smg_servicer_request_prompt_tokens_count{model="served",wire="tokenspeed",rank="0"} 5
smg_servicer_request_prompt_tokens_sum{model="served",wire="tokenspeed",rank="0"} 15
smg_servicer_request_time_per_output_token_seconds_count{model="served",wire="tokenspeed",rank="0"} 2
smg_servicer_request_time_per_output_token_seconds_sum{model="served",wire="tokenspeed",rank="0"} <v>
smg_servicer_requests_active{model="served",wire="tokenspeed"} 0
smg_servicer_requests_refused_total{model="served",wire="tokenspeed",reason="draining"} 0
smg_servicer_requests_refused_total{model="served",wire="tokenspeed",reason="duplicate_id"} 1
smg_servicer_requests_refused_total{model="served",wire="tokenspeed",reason="invalid_argument"} 0
smg_servicer_requests_refused_total{model="served",wire="tokenspeed",reason="media"} 0
smg_servicer_requests_total{model="served",wire="tokenspeed",rank="0",finish_reason="abort"} 1
smg_servicer_requests_total{model="served",wire="tokenspeed",rank="0",finish_reason="cut"} 1
smg_servicer_requests_total{model="served",wire="tokenspeed",rank="0",finish_reason="error"} 0
smg_servicer_requests_total{model="served",wire="tokenspeed",rank="0",finish_reason="length"} 1
smg_servicer_requests_total{model="served",wire="tokenspeed",rank="0",finish_reason="stop"} 2
smg_servicer_start_time_seconds{model="served",wire="tokenspeed"} <v>
smg_servicer_state{model="served",wire="tokenspeed",state="draining"} 1
smg_servicer_state{model="served",wire="tokenspeed",state="engine_down"} 0
smg_servicer_state{model="served",wire="tokenspeed",state="serving"} 0
smg_servicer_state{model="served",wire="tokenspeed",state="starting"} 0
smg_servicer_state{model="served",wire="tokenspeed",state="warming_up"} 0
smg_servicer_string_stops_total{model="served",wire="tokenspeed",rank="0"} 0
smg_servicer_time_to_first_token_seconds_count{model="served",wire="tokenspeed",rank="0"} 5
smg_servicer_time_to_first_token_seconds_sum{model="served",wire="tokenspeed",rank="0"} <v>
"#;

#[tokio::test]
async fn the_scrape_pins_the_families_after_a_scripted_sequence() {
    let mut h = metrics_harness(model_info(), None).await;
    let mut s1 = h
        .client
        .generate(generate_request("s1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut first = batch("s1", vec![10], 1, None, None);
    first.cached_tokens = vec![1];
    send(&mut h.engine_out, &first).await;
    send(&mut h.engine_out, &batch("s1", vec![11], 2, None, None)).await;
    send(
        &mut h.engine_out,
        &batch("s1", vec![12], 3, Some("stop"), None),
    )
    .await;
    for _ in 0..3 {
        chunk_tokens(s1.message().bounded().await.unwrap().unwrap());
    }
    assert_eq!(
        complete(s1.message().bounded().await.unwrap().unwrap()).finish_reason,
        "stop"
    );
    assert!(s1.message().bounded().await.unwrap().is_none());
    let mut n1 = h
        .client
        .generate(generate_request("n1", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("n1", vec![20, 21], 2, Some("length"), None),
    )
    .await;
    assert_eq!(
        complete(n1.message().bounded().await.unwrap().unwrap()).finish_reason,
        "length"
    );
    assert!(n1.message().bounded().await.unwrap().is_none());
    let mut a1 = h
        .client
        .generate(generate_request("a1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("a1", vec![30], 1, None, None)).await;
    chunk_tokens(a1.message().bounded().await.unwrap().unwrap());
    h.client
        .abort(ts::AbortRequest {
            request_id: "a1".to_string(),
            reason: "client left".to_string(),
        })
        .await
        .expect("abort");
    assert_eq!(
        complete(a1.message().bounded().await.unwrap().unwrap()).finish_reason,
        "abort"
    );
    assert!(a1.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["a1".to_string()]);
    let mut d1 = h
        .client
        .generate(generate_request("d1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let duplicate = h
        .client
        .generate(generate_request("d1", true, Vec::new()))
        .await
        .expect_err("a live id is refused");
    assert_eq!(duplicate.code(), Code::AlreadyExists);
    send(
        &mut h.engine_out,
        &batch("d1", vec![40], 1, Some("stop"), None),
    )
    .await;
    chunk_tokens(d1.message().bounded().await.unwrap().unwrap());
    complete(d1.message().bounded().await.unwrap().unwrap());
    assert!(d1.message().bounded().await.unwrap().is_none());
    let mut c1 = h
        .client
        .generate(generate_request("c1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("c1", vec![50], 1, None, None)).await;
    chunk_tokens(c1.message().bounded().await.unwrap().unwrap());
    h.server.set_serving(false);
    h.server.state.shared.registry.cancel_all().unwrap();
    let cut = c1.message().bounded().await.expect_err("a cut is a status");
    assert_eq!(cut.code(), Code::Unavailable);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["c1".to_string()]);
    wait_until(|| h.server.active_requests() == 0).await;

    let body = scrape(&h.server);
    assert_bucket_edges(&body, 4096);
    assert_golden(&body, GOLDEN_SCRAPE);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_string_stop_counts_as_the_servicers_own_stop() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = metrics_harness(model_info(), Some(tokenizer)).await;
    let mut stream = h
        .client
        .generate(generate_request(
            "r3",
            true,
            vec!["Hello world".to_string()],
        ))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(&mut h.engine_out, &batch("r3", vec![1], 1, None, None)).await;
    send(&mut h.engine_out, &batch("r3", vec![2], 2, None, None)).await;
    chunk_tokens(stream.message().bounded().await.unwrap().unwrap());
    chunk_tokens(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(
        complete(stream.message().bounded().await.unwrap().unwrap()).finish_reason,
        "stop"
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r3".to_string()]);
    wait_until(|| h.server.active_requests() == 0).await;
    let body = scrape(&h.server);
    assert_eq!(
        sample(&body, "smg_servicer_string_stops_total", "rank=\"0\""),
        1.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_requests_total",
            "finish_reason=\"stop\""
        ),
        1.0
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_listener_binds_before_the_engine_connects_and_answers_starting() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.metrics_bind_address = Some("127.0.0.1:0".to_string());
    let server = TokenSpeedServicerServer::start(config).expect("servicer starts");
    let body = scrape(&server);
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"starting\""),
        1.0
    );
    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(0),
        default_ready_response(),
    )
    .await
    .expect("mock scheduler handshake");
    wait_until(|| server.engine_ready()).await;
    let body = scrape(&server);
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"serving\""),
        1.0
    );
    drop(engine);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_zero_filled_loads_count_the_connected_ranks() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_count = 2;
    config.model.data_parallel_size = 2;
    let server = TokenSpeedServicerServer::start(config).expect("servicer starts");
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        ..default_ready_response()
    };
    assert_eq!(ready(1).data_parallel_size, 1);
    let (rank0, rank1) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready(0)),
        connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready(1)),
    );
    let _rank0 = rank0.expect("rank 0 handshake");
    let _rank1 = rank1.expect("rank 1 handshake");
    wait_until(|| server.engine_ready()).await;
    let mut client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);

    let loads = client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.dp_rank_count, 2);
    assert_eq!(
        loads
            .loads
            .iter()
            .map(|load| load.dp_rank)
            .collect::<Vec<_>>(),
        vec![0, 1]
    );
}

fn encode_model_info() -> TokenSpeedModelInfo {
    TokenSpeedModelInfo {
        server_args_json: r#"{"model":"org/model","disaggregation_mode":"encode","encode_bootstrap_host":"10.0.0.9","disaggregation_bootstrap_port":8998}"#
            .to_string(),
        ..model_info()
    }
}

fn encode_ready() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        num_gpu_blocks: 0,
        request_types: vec!["encode".to_string()],
        ..default_ready_response()
    }
}

fn inline_tensor(dtype: &str, shape: Vec<u32>, bytes: Vec<u8>) -> ts::TensorData {
    ts::TensorData {
        dtype: dtype.to_string(),
        shape,
        payload: Some(ts::tensor_data::Payload::Inline(bytes.into())),
    }
}

fn encode_request(request_id: &str, room: i64) -> enc::EncodeRequest {
    enc::EncodeRequest {
        request_id: request_id.to_string(),
        mm_inputs: Some(ts::MultimodalInputs {
            items: vec![ts::MultimodalItem {
                modality: common::Modality::Image as i32,
                content_hash: 7u64.to_le_bytes().to_vec(),
                encoder_input: Some(inline_tensor("bfloat16", vec![3, 2], (0u8..12).collect())),
                model_specific_tensors: [(
                    "vit_grid".to_string(),
                    inline_tensor(
                        "uint32",
                        vec![1, 3],
                        vec![1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
                    ),
                )]
                .into_iter()
                .collect(),
                placeholders: vec![ts::PlaceholderRange {
                    offset: 1,
                    length: 3,
                }],
                placeholder_token_id: Some(9),
            }],
        }),
        items: vec![enc::EncodeItemAssignment {
            bootstrap_room: room,
        }],
    }
}

async fn link_error(server: &TokenSpeedServicerServer, rank: &str) -> String {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(error) = server.last_error().unwrap() {
            return error;
        }
        assert!(
            Instant::now() < deadline,
            "no link failure reported (the rank's connect: {rank})"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn an_encode_worker_reports_no_scheduler_load() {
    let mut generate = harness(model_info(), None).await;
    assert!(
        generate.server.state.rank_load(Some(0)).is_some(),
        "a generate worker's rank has a record"
    );
    let mut records = generate
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("subscribe: the records need no relay")
        .into_inner();
    let batch = tokio::time::timeout(Duration::from_secs(5), records.message())
        .await
        .expect("a generate worker's record in time")
        .expect("stream open")
        .expect("a batch");
    assert!(
        batch.load.as_ref().is_some_and(|load| load.load_only),
        "{batch:?}"
    );
    drop(records);
    generate
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");

    let mut h = harness_with_ready(encode_model_info(), None, encode_ready()).await;
    let loads = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    assert_eq!(
        (loads.dp_rank_count, loads.loads.len()),
        (0, 0),
        "{loads:?}"
    );
    let aggregate = loads.aggregate.expect("an aggregate");
    assert_eq!((aggregate.total_reqs, aggregate.avg_token_usage), (0, 0.0));
    assert!(
        h.server.state.rank_load(Some(0)).is_none() && h.server.state.rank_load(None).is_none(),
        "no record for the role"
    );
    let mut stream = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("subscribe: the records need no relay")
        .into_inner();
    assert!(
        tokio::time::timeout(Duration::from_secs(1), stream.message())
            .await
            .is_err(),
        "nothing is pushed for the role"
    );
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_encode_worker_takes_encode_requests_under_the_wires_encode_type() {
    let mut h = harness_with_ready(encode_model_info(), None, encode_ready()).await;
    let mut encoder = TokenSpeedEncoderClient::new(grpc_channel(h.server.address()).await);
    let response = encoder
        .encode(encode_request("e1", 41))
        .await
        .expect("encode acks")
        .into_inner();
    assert!(response.accepted);

    let frames = h.engine_in.recv_frames().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Encode)
    );
    assert_eq!(frames.len(), 2, "a small feature stays inline");
    let payload = decode_value(frames[1].as_ref()).unwrap();
    let array = payload.as_array().expect("a positional array");
    assert_eq!(array.len(), 8);
    assert_eq!(array[0].as_str(), Some("EncodeRequest"));
    assert!(
        array[1].is_nil() && array[2].is_nil(),
        "the base's unset fields"
    );
    assert_eq!(array[3].as_str(), Some("e1"));
    assert_eq!(array[4].as_str(), Some("10.0.0.9"));
    assert_eq!(array[5].as_i64(), Some(8998));
    assert_eq!(array[6].as_i64(), Some(41));
    let items = array[7].as_array().expect("items");
    let item = items[0].as_array().expect("an item");
    assert_eq!(item.len(), 10);
    assert_eq!(item[1].as_u64(), Some(7), "the content-hash fold");
    assert_eq!(
        item[3].as_array().map(Vec::len),
        Some(1),
        "the placeholder span as offsets"
    );
    assert!(!item[4].is_nil(), "the feature rides: {:?}", item[4]);
    assert!(item[9].is_nil(), "no encode handshake on the encode side");

    h.server.set_serving(true);
    let mut health = HealthClient::new(grpc_channel(h.server.address()).await);
    let status = health
        .check(HealthCheckRequest {
            service: ENCODER_SERVICE_NAME.to_string(),
        })
        .await
        .expect("health")
        .into_inner()
        .status();
    assert_eq!(status, ServingStatus::Serving);

    let error = h
        .client
        .generate(generate_request("g-1", false, Vec::new()))
        .await
        .expect_err("refused");
    assert_eq!(error.code(), Code::FailedPrecondition);
    assert_eq!(
        error.message(),
        "Generate is unavailable on TokenSpeed encode workers"
    );
    assert_scheduler_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).unwrap();
}

#[tokio::test]
async fn an_encode_worker_refuses_the_control_rpcs_before_the_wire() {
    let mut h = harness_with_ready(
        encode_model_info(),
        None,
        EngineCoreReadyResponse {
            positional_layouts: control_wire_ready().positional_layouts,
            ..encode_ready()
        },
    )
    .await;
    let flush = h
        .client
        .flush_cache(common::FlushCacheRequest::default())
        .await
        .expect_err("refused");
    let started = h
        .client
        .start_profile(common::StartProfileRequest::default())
        .await
        .expect_err("refused");
    let stopped = h
        .client
        .stop_profile(common::StopProfileRequest::default())
        .await
        .expect_err("refused");
    for (rpc, error) in [
        ("FlushCache", flush),
        ("StartProfile", started),
        ("StopProfile", stopped),
    ] {
        assert_eq!(error.code(), Code::Unimplemented, "{rpc}");
        assert_eq!(
            error.message(),
            format!("{rpc} is unavailable on TokenSpeed encode workers")
        );
    }
    assert_scheduler_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).unwrap();
}

#[tokio::test]
async fn an_encode_request_outside_the_rules_is_refused_in_the_servicers_words() {
    let mut h = harness_with_ready(encode_model_info(), None, encode_ready()).await;
    let mut encoder = TokenSpeedEncoderClient::new(grpc_channel(h.server.address()).await);
    let mut no_inputs = encode_request("e1", 1);
    no_inputs.mm_inputs = None;
    let mut two_items = encode_request("e2", 2);
    let item = two_items.mm_inputs.as_ref().unwrap().items[0].clone();
    two_items.mm_inputs.as_mut().unwrap().items.push(item);
    let mut no_feature = encode_request("e3", 3);
    no_feature.mm_inputs.as_mut().unwrap().items[0].encoder_input = None;
    for (request, words) in [
        (no_inputs, "EncodeRequest.mm_inputs is required"),
        (
            two_items,
            "EncodeRequest must contain exactly one mm item and one room assignment",
        ),
        (no_feature, "encode MultimodalItem carried no encoder_input"),
    ] {
        let error = encoder.encode(request).await.expect_err("refused");
        assert_eq!(error.code(), Code::InvalidArgument, "{words}");
        assert_eq!(error.message(), words);
    }
    assert_scheduler_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).unwrap();
}

async fn link_failure_for(model: TokenSpeedModelInfo, ready: EngineCoreReadyResponse) -> String {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let server = TokenSpeedServicerServer::start(config(dir.path(), &handshake, model)).unwrap();
    let connect = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready);
    tokio::pin!(connect);
    let (error, engine) = tokio::select! {
        error = link_error(&server, "still dialing") => (error, None),
        outcome = &mut connect => {
            let rank = outcome
                .as_ref()
                .map_or_else(|err| format!("{err:?}"), |_| "completed".to_string());
            (link_error(&server, &rank).await, Some(outcome))
        }
    };
    assert!(!server.engine_ready(), "{error}");
    server.stop(Duration::from_secs(5)).unwrap();
    drop(engine);
    error
}

#[tokio::test]
async fn an_encode_launch_on_an_engine_without_the_encode_request_fails_the_link_by_name() {
    let error = link_failure_for(encode_model_info(), default_ready_response()).await;
    assert!(
        error.contains("needs the engine's encode request"),
        "{error}"
    );
    assert!(error.contains("--servicer-impl python"), "{error}");
}

#[tokio::test]
async fn a_language_launch_dialled_by_an_encode_worker_fails_the_link_by_name() {
    let error = link_failure_for(model_info(), encode_ready()).await;
    assert!(error.contains("lists the encode request alone"), "{error}");
    assert!(error.contains("--disaggregation-mode encode"), "{error}");
}

#[test]
fn an_encode_launch_without_its_rendezvous_address_is_refused_before_the_start() {
    // "None" never reaches here: the launcher turns the helper's None into "".
    for host in [None, Some(""), Some("0.0.0.0"), Some("::")] {
        let dir = tempfile::tempdir().unwrap();
        let handshake = handshake_address(dir.path());
        let host_field = host.map_or(String::new(), |host| {
            format!(r#","encode_bootstrap_host":"{host}""#)
        });
        let model = TokenSpeedModelInfo {
            server_args_json: format!(
                r#"{{"disaggregation_mode":"encode","disaggregation_bootstrap_port":8998{host_field}}}"#
            ),
            ..model_info()
        };
        let Err(error) = TokenSpeedServicerServer::start(config(dir.path(), &handshake, model))
        else {
            panic!("an encode launch with the rendezvous address {host:?} started");
        };
        assert!(
            matches!(&error, ServicerError::InvalidConfig(message) if message.contains("encode_bootstrap_host")),
            "{host:?}: {error:?}"
        );
    }
}

#[tokio::test]
async fn prefill_capacity_is_measured_on_the_servicers_clock_and_published() {
    let mut h = harness(model_info(), None).await;
    let loads = &h.server.state.shared.loads;
    for (id, cached) in [("c1", 0), ("c2", 1)] {
        let mut stream = h
            .client
            .generate(generate_request(id, true, Vec::new()))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h.engine_in).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        let mut done = batch(id, vec![10], 1, Some("length"), Some((0, 0, 0, 100)));
        done.cached_tokens = vec![cached];
        send(&mut h.engine_out, &done).await;
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!((loads.prefill_samples(0), loads.pending()), (2, 0));
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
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
        .generate(generate_request("q1", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut second = h
        .client
        .generate(generate_request("q2", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    assert_eq!(loads.pending(), 2);
    // A sample must clear the estimator's 1 ms rule: the batches below
    // follow their submits by more than that.
    tokio::time::sleep(Duration::from_millis(5)).await;
    send(
        &mut h.engine_out,
        &batch("q1", vec![10], 1, None, Some((1, 1, 0, 100))),
    )
    .await;
    first.message().bounded().await.unwrap().unwrap();
    assert_eq!(loads.prefill_samples(0), 3, "q1 sampled");
    let busy = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(busy.loads[0].num_waiting_uncached_tokens, 3);
    send(
        &mut h.engine_out,
        &batch("q2", vec![11], 1, None, Some((2, 0, 0, 100))),
    )
    .await;
    second.message().bounded().await.unwrap().unwrap();
    assert_eq!(loads.prefill_samples(0), 4, "q2 sampled behind q1");
    for (id, stream) in [("q1", &mut first), ("q2", &mut second)] {
        send(
            &mut h.engine_out,
            &batch(id, Vec::new(), 1, Some("length"), Some((0, 0, 0, 100))),
        )
        .await;
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.pending(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_burst_of_overlapping_prefills_reads_the_capacity_of_the_whole_batch() {
    let mut h = harness(model_info(), None).await;
    // A second channel: one carries at most 200 open streams.
    let mut second = TokenSpeedSchedulerClient::new(grpc_channel(h.server.address()).await);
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
                .generate(generate_request(id, true, Vec::new()))
                .await
                .unwrap()
                .into_inner(),
        );
        recv_add(&mut h.engine_in).await;
    }
    assert_eq!(loads.pending(), 256);
    tokio::time::sleep(batch_time).await;
    for id in &ids {
        send(
            &mut h.engine_out,
            &batch(id, vec![10], 1, Some("length"), Some((256, 0, 0, 100))),
        )
        .await;
    }
    for stream in &mut streams {
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.pending(), 0);
    let wall = started.elapsed().as_secs_f64();
    let samples = loads.prefill_samples(0);
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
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
    let record_of = |load: &ts::SchedulerLoad| {
        let mut record = common::EngineLoad::from(load);
        record.waiting_uncached_tokens =
            Some(u32::try_from(load.num_waiting_uncached_tokens).unwrap_or(0));
        record
    };
    let own = ts::GetLoadsRequest {
        dp_rank: Some(0),
        include: Vec::new(),
    };
    let mut h = harness(model_info(), None).await;
    let idle = h.client.get_loads(own.clone()).await.unwrap().into_inner();
    assert_eq!(
        h.server.state.rank_load(Some(0)),
        Some(record_of(&idle.loads[0])),
        "before the first load tail"
    );

    let _stream = h
        .client
        .generate(generate_request("rl", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("rl", vec![10], 1, None, Some((2, 1, 10, 100))),
    )
    .await;
    wait_until(|| {
        h.server
            .state
            .shared
            .engine
            .client
            .get()
            .is_some_and(|client| !client.get_loads().loads.is_empty())
    })
    .await;
    wait_until(|| h.server.state.shared.loads.estimate(0, 0).gen_throughput > 0.0).await;
    let busy = h.client.get_loads(own).await.unwrap().into_inner();
    assert_eq!(
        (
            busy.loads[0].num_running_reqs,
            busy.loads[0].num_waiting_reqs
        ),
        (2, 1),
        "the tail reached the report: {busy:?}"
    );
    let state = &h.server.state;
    let busy_record = state.rank_load(Some(0)).expect("busy relay rank");
    assert!(
        busy_record.age_ms > 0,
        "busy TokenSpeed rank record must report sample age: {busy_record:?}"
    );
    let mut expected_busy = record_of(&busy.loads[0]);
    expected_busy.age_ms = busy_record.age_ms;
    assert_eq!(busy_record, expected_busy, "after the load tail");
    let mut unpinned = state.rank_load(None).expect("default rank");
    let mut pinned = state.rank_load(Some(0)).expect("rank 0");
    assert!(unpinned.age_ms <= pinned.age_ms);
    unpinned.age_ms = 0;
    pinned.age_ms = 0;
    assert_eq!(unpinned, pinned);
    assert!(state.rank_load(Some(1)).is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn engine_token_work_reaches_direct_loads_and_grpc_reports() {
    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES, FINISHED_STATUS_CODES,
        NUM_RESIDENT_TOKENS, NUM_WAITING_UNCACHED_TOKENS,
    };

    let mut ready = default_ready_response();
    ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
                NUM_RESIDENT_TOKENS,
                NUM_WAITING_UNCACHED_TOKENS,
            ])
            .map(str::to_string)
            .collect(),
    );
    let mut h = harness_with_ready(model_info(), None, ready).await;
    let mut running = h
        .client
        .generate(generate_request("running", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut waiting = h
        .client
        .generate(generate_request("waiting", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let adapter = h.server.state.shared.engine().unwrap();

    for (completion, (resident, pending, expected)) in [
        (Some(5_000_000_000), Some(1), 1),
        (Some(0), Some(0), 0),
        (None, None, 3),
        (None, Some(2), 2),
    ]
    .into_iter()
    .enumerate()
    {
        let mut step = batch(
            "running",
            vec![10],
            completion as u32 + 1,
            None,
            Some((1, 1, 10, 100)),
        );
        step.num_resident_tokens = resident;
        step.num_waiting_uncached_tokens = pending;
        send(&mut h.engine_out, &step).await;
        running.message().bounded().await.unwrap().unwrap();

        let direct = adapter.get_loads();
        assert_eq!(
            direct.loads[0].num_resident_tokens,
            resident.map(|tokens| tokens as i64)
        );
        assert_eq!(
            direct.loads[0].num_waiting_uncached_tokens,
            pending.unwrap_or(0) as i32
        );
        let polled = h
            .client
            .get_loads(ts::GetLoadsRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert_eq!(
            polled.loads[0].num_resident_tokens,
            resident.map(|tokens| tokens as i64)
        );
        assert_eq!(polled.loads[0].num_waiting_uncached_tokens, expected);
        let pushed = h.server.state.rank_load(Some(0)).unwrap();
        assert_eq!(pushed.num_resident_tokens, resident);
        assert_eq!(pushed.waiting_uncached_tokens, Some(expected as u32));
    }
    for (id, stream) in [("running", &mut running), ("waiting", &mut waiting)] {
        let mut done = batch(id, Vec::new(), 3, Some("length"), Some((1, 1, 10, 100)));
        done.num_resident_tokens = Some(5_000_000_000);
        done.num_waiting_uncached_tokens = Some(3);
        send(&mut h.engine_out, &done).await;
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    let idle = adapter.get_loads();
    assert_eq!(idle.loads[0].num_resident_tokens, Some(0));
    assert_eq!(idle.loads[0].num_waiting_uncached_tokens, 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn tokenspeed_load_mask_uses_logical_dp_ranks_not_zmq_engine_indices() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut cfg = config(dir.path(), &handshake, model_info());
    cfg.servicer.engine_count = 2;
    cfg.model.data_parallel_size = 2;
    let server = TokenSpeedServicerServer::start(cfg).expect("servicer starts");
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        ..default_ready_response()
    };
    let (_first, _second) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(4), ready(0)),
        connect_to_frontend(&handshake, EngineId::from_engine_index(3), ready(1)),
    );
    let _first = _first.expect("identity 4 handshake");
    let _second = _second.expect("identity 3 handshake");
    wait_until(|| server.engine_ready()).await;
    let engine = server.state.shared.engine().expect("connected client");
    assert_eq!(
        (engine.rank_of_engine(4), engine.rank_of_engine(3)),
        (Some(0), Some(1))
    );

    let mut client = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let mut stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only subscribes")
        .into_inner();
    let mut seen = Vec::new();
    for _ in 0..2 {
        let batch = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("batch in time")
            .expect("stream ok")
            .expect("batch item");
        let load = batch.load.expect("EngineLoad");
        assert_eq!(load.dp_rank_mask, Some(0b11));
        seen.push(batch.dp_rank.expect("dp_rank"));
    }
    seen.sort_unstable();
    assert_eq!(seen, [0, 1]);
    drop(stream);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn pushed_load_age_tracks_time_since_last_engine_batch() {
    let mut h = harness(model_info(), None).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let mut stream = h
        .client
        .generate(generate_request("ts-age", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;

    send(
        &mut h.engine_out,
        &batch("ts-age", vec![10], 1, None, Some((1, 0, 10, 100))),
    )
    .await;
    stream.message().bounded().await.unwrap().unwrap();
    tokio::time::sleep(Duration::from_millis(120)).await;
    let stale_busy = kv_events::LoadSource::load(&source, Some(0)).expect("stale busy");
    assert_eq!(stale_busy.running_requests, 1);
    assert!(
        stale_busy.age_ms >= 100,
        "TokenSpeed pushed load must age between engine batches: {stale_busy:?}"
    );

    let before_finish = Instant::now();
    send(
        &mut h.engine_out,
        &batch("ts-age", vec![11], 2, Some("stop"), Some((0, 0, 10, 100))),
    )
    .await;
    while stream.message().bounded().await.unwrap().is_some() {}
    let fresh_idle = kv_events::LoadSource::load(&source, Some(0)).expect("fresh idle");
    let ceiling = u32::try_from(before_finish.elapsed().as_millis()).unwrap() + 5;
    assert!(
        fresh_idle.age_ms <= ceiling,
        "fresh finish batch must reset age: got {} > {ceiling}",
        fresh_idle.age_ms
    );

    tokio::time::sleep(Duration::from_millis(120)).await;
    let stale_idle = kv_events::LoadSource::load(&source, Some(0)).expect("stale idle");
    assert!(
        stale_idle.age_ms >= 100,
        "TokenSpeed has idle heartbeats so idle snapshot ages from last receipt: {stale_idle:?}"
    );

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn pushed_load_preserves_prefill_work_while_get_loads_rebases() {
    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES, FINISHED_STATUS_CODES,
        NUM_RESIDENT_TOKENS, NUM_WAITING_UNCACHED_TOKENS,
    };

    let mut ready = default_ready_response();
    ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
                NUM_RESIDENT_TOKENS,
                NUM_WAITING_UNCACHED_TOKENS,
                "estimated_running_prefill_tokens",
                "estimated_prefill_token_rate",
            ])
            .map(str::to_string)
            .collect(),
    );
    let mut h = harness_with_ready(model_info(), None, ready).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let mut stream = h
        .client
        .generate(generate_request("ts-prefill", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;

    let mut step = batch("ts-prefill", vec![10], 1, None, Some((1, 0, 10, 100)));
    step.estimated_running_prefill_tokens = Some(10_000.0);
    step.estimated_prefill_token_rate = Some(10_000.0);
    send(&mut h.engine_out, &step).await;
    stream.message().bounded().await.unwrap().unwrap();

    tokio::time::sleep(Duration::from_millis(150)).await;
    let pushed = kv_events::LoadSource::load(&source, Some(0)).expect("pushed load");
    assert!(pushed.age_ms >= 100, "pushed load must age: {pushed:?}");
    assert_eq!(
        pushed.estimated_running_prefill_tokens,
        Some(10_000.0),
        "age-bearing pushed load must not pre-decay prefill work: {pushed:?}"
    );
    assert_eq!(pushed.estimated_prefill_token_rate, Some(10_000.0));

    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    let rebased = polled.loads[0]
        .estimated_running_prefill_tokens
        .expect("polled prefill work");
    assert!(
        rebased < 9_500.0,
        "undated GetLoads must still rebase prefill work to now: {rebased}"
    );

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn identical_positive_prefill_work_reemits_on_new_engine_sample() {
    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES, FINISHED_STATUS_CODES,
        NUM_RESIDENT_TOKENS, NUM_WAITING_UNCACHED_TOKENS,
    };

    let mut ready = default_ready_response();
    ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
                NUM_RESIDENT_TOKENS,
                NUM_WAITING_UNCACHED_TOKENS,
                "estimated_running_prefill_tokens",
                "estimated_prefill_token_rate",
            ])
            .map(str::to_string)
            .collect(),
    );
    let mut h = harness_with_ready(model_info(), None, ready).await;
    let mut loads_stream = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only stream")
        .into_inner();
    let initial = loads_stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(initial.dp_rank, Some(0));

    let prefill_batch = |work: f64| BatchTokenIDOutSlim {
        engine_index: 0,
        num_running: 1,
        num_waiting: 0,
        kv_active_pages: 10,
        kv_total_pages: 100,
        estimated_running_prefill_tokens: Some(work),
        estimated_prefill_token_rate: Some(2_000.0),
        ..Default::default()
    };

    send(&mut h.engine_out, &prefill_batch(1_000.0)).await;
    let first = loads_stream
        .message()
        .bounded()
        .await
        .unwrap()
        .unwrap()
        .load
        .expect("first positive work");
    assert_eq!(first.estimated_running_prefill_tokens, Some(1_000.0));

    h.server.state.shared.engine.load_signal.bump();
    assert!(
        tokio::time::timeout(Duration::from_millis(200), loads_stream.message())
            .await
            .is_err(),
        "unchanged sample instant must not re-emit before the heartbeat"
    );

    let before_refresh = Instant::now();
    send(&mut h.engine_out, &prefill_batch(1_000.0)).await;
    let refreshed = tokio::time::timeout(Duration::from_millis(600), loads_stream.message())
        .await
        .expect("fresh sample with identical positive prefill work must re-emit before heartbeat")
        .unwrap()
        .unwrap()
        .load
        .expect("refreshed load");
    assert_eq!(refreshed.estimated_running_prefill_tokens, Some(1_000.0));
    let refresh_ceiling = u32::try_from(before_refresh.elapsed().as_millis()).unwrap() + 10;
    assert!(
        refreshed.age_ms <= refresh_ceiling,
        "refreshed positive-work sample must carry fresh age_ms (bound {refresh_ceiling}): {refreshed:?}"
    );

    send(&mut h.engine_out, &prefill_batch(0.0)).await;
    let zero = loads_stream
        .message()
        .bounded()
        .await
        .unwrap()
        .unwrap()
        .load
        .expect("zero prefill work");
    assert_eq!(zero.estimated_running_prefill_tokens, Some(0.0));

    tokio::time::sleep(Duration::from_millis(100)).await;
    send(&mut h.engine_out, &prefill_batch(0.0)).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(250), loads_stream.message())
            .await
            .is_err(),
        "identical zero-work sample must stay deduplicated until heartbeat"
    );

    drop(loads_stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn pushed_load_uses_queued_tokens_from_same_sample() {
    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES, FINISHED_STATUS_CODES,
        NUM_RESIDENT_TOKENS, NUM_WAITING_UNCACHED_TOKENS,
    };

    let mut ready = default_ready_response();
    ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
                NUM_RESIDENT_TOKENS,
                NUM_WAITING_UNCACHED_TOKENS,
            ])
            .map(str::to_string)
            .collect(),
    );
    let mut h = harness_with_ready(model_info(), None, ready).await;
    let mut running = h
        .client
        .generate(generate_request("running", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let _waiting = h
        .client
        .generate(generate_request("waiting", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let client = h.server.state.shared.engine().unwrap();

    let mut step_zero = batch("running", vec![10], 1, None, Some((1, 1, 10, 100)));
    step_zero.num_waiting_uncached_tokens = Some(0);
    send(&mut h.engine_out, &step_zero).await;
    running.message().bounded().await.unwrap().unwrap();
    let sample_zero = crate::load_report::client_sample(client, 0).expect("sample_zero");

    let mut step_omitted = batch("running", vec![11], 2, None, Some((1, 1, 10, 100)));
    step_omitted.num_waiting_uncached_tokens = None;
    send(&mut h.engine_out, &step_omitted).await;
    running.message().bounded().await.unwrap().unwrap();
    let sample_omitted = crate::load_report::client_sample(client, 0).expect("sample_omitted");

    let mut step_newer = batch("running", vec![12], 3, None, Some((1, 1, 10, 100)));
    step_newer.num_waiting_uncached_tokens = Some(777);
    send(&mut h.engine_out, &step_newer).await;
    running.message().bounded().await.unwrap().unwrap();

    let max_running = h
        .server
        .state
        .shared
        .running_window(h.server.state.model.max_running_requests);
    let capacity = h.server.state.shared.kv_capacity_tokens_for_rank(0);
    assert_eq!(sample_zero.waiting_uncached_tokens, Some(0));
    let from_zero = info::reported_entry(
        &h.server.state,
        &sample_zero.snapshot,
        &crate::load_report::RankFigures::of(&sample_zero.snapshot, capacity),
        max_running,
        sample_zero.waiting_uncached_tokens,
    );
    assert_eq!(
        from_zero.num_waiting_uncached_tokens, 0,
        "explicit zero queue from older sample must not read newer cache value"
    );

    assert_eq!(sample_omitted.waiting_uncached_tokens, None);
    let from_omitted = info::reported_entry(
        &h.server.state,
        &sample_omitted.snapshot,
        &crate::load_report::RankFigures::of(&sample_omitted.snapshot, capacity),
        max_running,
        sample_omitted.waiting_uncached_tokens,
    );
    assert_eq!(
        from_omitted.num_waiting_uncached_tokens, 3,
        "omitted queue from older sample must use servicer estimate, not newer cache value"
    );

    let (from_live, _) = info::rank_load_with_status(&h.server.state, Some(0)).expect("from_live");
    assert_eq!(from_live.num_waiting_uncached_tokens, 777);

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn open_loads_only_stream_terminates_and_rank_load_clears_on_engine_death() {
    use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;

    let mut h = harness(model_info(), None).await;
    let _gen = h
        .client
        .generate(generate_request("ts-dead", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("ts-dead", vec![10], 1, None, Some((2, 1, 10, 100))),
    )
    .await;
    wait_until(|| {
        h.server
            .state
            .rank_load(Some(0))
            .is_some_and(|load| load.running_requests == 2)
    })
    .await;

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
    assert_eq!(initial.load.as_ref().map(|l| l.running_requests), Some(2));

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
        .expect("tokenspeed loads_only resolves after terminal disconnect");
    match next {
        Err(status) => {
            assert_eq!(status.code(), Code::Unavailable);
            assert_eq!(status.message(), "engine is not alive");
        }
        other => panic!("tokenspeed loads_only must terminate with Unavailable, got {other:?}"),
    }
    assert!(h.server.state.rank_load_with_status(Some(0)).is_none());

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn get_loads_returns_unavailable_when_engine_disconnects_mid_collection() {
    use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;

    let mut h = harness(model_info(), None).await;
    let _gen = h
        .client
        .generate(generate_request("ts-mid-loads", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send(
        &mut h.engine_out,
        &batch("ts-mid-loads", vec![10], 1, None, Some((2, 1, 10, 100))),
    )
    .await;
    wait_until(|| {
        h.server
            .state
            .rank_load(Some(0))
            .is_some_and(|load| load.running_requests == 2)
    })
    .await;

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

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn get_loads_never_mixes_counts_and_queued_tokens_across_concurrent_batches() {
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES, FINISHED_STATUS_CODES,
        NUM_RESIDENT_TOKENS, NUM_WAITING_UNCACHED_TOKENS,
    };

    let mut ready = default_ready_response();
    ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
                NUM_RESIDENT_TOKENS,
                NUM_WAITING_UNCACHED_TOKENS,
            ])
            .map(str::to_string)
            .collect(),
    );
    let mut h = harness_with_ready(model_info(), None, ready).await;
    let _running = h
        .client
        .generate(generate_request("running", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let _waiting = h
        .client
        .generate(generate_request("waiting", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;

    let states: [(u64, u64, Option<u64>, i32); 4] = [
        (1, 0, Some(0), 0),
        (2, 1, Some(777), 777),
        (3, 1, Some(0), 0),
        (4, 1, None, 3),
    ];
    let stats_batch = |running: u64, waiting: u64, uncached: Option<u64>| BatchTokenIDOutSlim {
        engine_index: 0,
        num_running: running,
        num_waiting: waiting,
        kv_active_pages: 10,
        kv_total_pages: 100,
        num_waiting_uncached_tokens: uncached,
        ..Default::default()
    };

    let client = h.server.state.shared.engine().unwrap();
    send(&mut h.engine_out, &stats_batch(1, 0, Some(0))).await;
    wait_until(|| client.engine_load(0).is_some()).await;

    let stop = Arc::new(AtomicBool::new(false));
    let seen_mask = Arc::new(AtomicU8::new(0));
    let poller_stop = Arc::clone(&stop);
    let poller_seen = Arc::clone(&seen_mask);
    let poller_state = Arc::clone(&h.server.state);
    let poller = std::thread::spawn(move || -> Result<(usize, u8), String> {
        let mut polls = 0usize;
        let mut seen = 0u8;
        while !poller_stop.load(Ordering::Relaxed) {
            let resp = info::loads(&poller_state, None).map_err(|e| e.to_string())?;
            let row = &resp.loads[0];
            let actual = (
                row.num_running_reqs,
                row.num_waiting_reqs,
                row.num_waiting_uncached_tokens,
            );
            let expected = match row.num_running_reqs {
                1 => (1, 0, 0),
                2 => (2, 1, 777),
                3 => (3, 1, 0),
                4 => (4, 1, 3),
                other => return Err(format!("unexpected num_running_reqs={other}: {row:?}")),
            };
            if actual != expected {
                poller_stop.store(true, Ordering::Relaxed);
                return Err(format!(
                    "GetLoads mixed fields across batches: got (running={}, waiting={}, uncached={}), expected {:?}",
                    actual.0, actual.1, actual.2, expected
                ));
            }
            let bit = 1u8 << (row.num_running_reqs - 1);
            seen |= bit;
            poller_seen.fetch_or(bit, Ordering::Release);
            polls += 1;
        }
        Ok((polls, seen))
    });

    let mut updates = client.load_updates();
    for (idx, &(running, waiting, uncached, _)) in states.iter().enumerate() {
        if poller.is_finished() || stop.load(Ordering::Relaxed) {
            break;
        }
        if idx > 0 {
            updates.borrow_and_update();
            send(&mut h.engine_out, &stats_batch(running, waiting, uncached)).await;
            updates.changed().await.expect("dispatcher applied batch");
        }
        let bit = 1u8 << idx;
        wait_until(|| {
            poller.is_finished()
                || stop.load(Ordering::Relaxed)
                || (seen_mask.load(Ordering::Acquire) & bit) != 0
        })
        .await;
    }
    for round in 0..2_000usize {
        if poller.is_finished() || stop.load(Ordering::Relaxed) {
            break;
        }
        let (running, waiting, uncached, _) = states[round % states.len()];
        updates.borrow_and_update();
        send(&mut h.engine_out, &stats_batch(running, waiting, uncached)).await;
        updates.changed().await.expect("dispatcher applied batch");
    }
    stop.store(true, Ordering::Relaxed);
    let outcome = poller.join().expect("poller thread joined");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let (polls, seen) = outcome.expect("GetLoads must read counts and queued tokens atomically");
    assert!(polls > 0, "poller must execute GetLoads");
    assert_eq!(seen, 0b1111, "poller must observe all four states");
}

#[tokio::test]
async fn get_loads_preserves_optional_queued_tokens_across_permuted_ranks() {
    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES, FINISHED_STATUS_CODES,
        NUM_RESIDENT_TOKENS, NUM_WAITING_UNCACHED_TOKENS,
    };

    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.data_parallel_size = 2;
    let mut cfg = config(dir.path(), &handshake, model);
    cfg.servicer.engine_count = 2;
    let server = TokenSpeedServicerServer::start(cfg).expect("servicer starts");

    let mut base_ready = default_ready_response();
    base_ready.data_parallel_size = 2;
    base_ready.positional_layouts.insert(
        BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
        BASE_COLUMN_NAMES
            .into_iter()
            .chain([
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
                NUM_RESIDENT_TOKENS,
                NUM_WAITING_UNCACHED_TOKENS,
            ])
            .map(str::to_string)
            .collect(),
    );
    let ready_for = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        ..base_ready.clone()
    };
    let (e0, e1) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_for(1)),
        connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready_for(0)),
    );
    let (mut in0, mut out0) = e0.expect("index 0").split();
    let (mut in1, mut out1) = e1.expect("index 1").split();
    wait_until(|| server.engine_ready()).await;

    let mut grpc = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let pinned = |id: &str, rank: i32| {
        let mut req = generate_request(id, true, Vec::new());
        req.data_parallel_rank = Some(rank);
        req
    };
    let _r0 = grpc.generate(pinned("r0", 0)).await.unwrap().into_inner();
    recv_add(&mut in1).await;
    let _r1 = grpc.generate(pinned("r1", 1)).await.unwrap().into_inner();
    recv_add(&mut in0).await;

    let adapter = server.state.shared.engine().unwrap();
    let report = |index: u32, waiting: u64, uncached: Option<u64>| BatchTokenIDOutSlim {
        engine_index: index,
        num_running: 1,
        num_waiting: waiting,
        kv_active_pages: 10,
        kv_total_pages: 100,
        num_waiting_uncached_tokens: uncached,
        ..Default::default()
    };
    let mut updates = adapter.load_updates();
    updates.borrow_and_update();
    send(&mut out0, &report(0, 1, Some(512))).await;
    updates.changed().await.unwrap();
    let partial = grpc
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(!partial.dp_rank_count_verified);
    assert!(partial.loads[0].is_placeholder);
    assert!(!partial.loads[1].is_placeholder);
    assert_eq!(
        partial
            .loads
            .iter()
            .map(|r| (r.dp_rank, r.num_waiting_reqs, r.num_waiting_uncached_tokens))
            .collect::<Vec<_>>(),
        vec![(0, 0, 3), (1, 1, 512)]
    );

    updates.borrow_and_update();
    send(&mut out1, &report(1, 1, Some(0))).await;
    updates.changed().await.unwrap();
    updates.borrow_and_update();
    send(&mut out0, &report(0, 1, None)).await;
    updates.changed().await.unwrap();

    let polled = grpc
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(polled.dp_rank_count_verified);
    assert_eq!(
        polled
            .loads
            .iter()
            .map(|r| (r.dp_rank, r.num_waiting_reqs, r.num_waiting_uncached_tokens))
            .collect::<Vec<_>>(),
        vec![(0, 1, 0), (1, 1, 3)]
    );

    updates.borrow_and_update();
    send(&mut out1, &report(1, 1, Some(777))).await;
    updates.changed().await.unwrap();
    updates.borrow_and_update();
    send(&mut out0, &report(0, 0, Some(0))).await;
    updates.changed().await.unwrap();

    let updated = grpc
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        updated
            .loads
            .iter()
            .map(|r| (r.dp_rank, r.num_waiting_reqs, r.num_waiting_uncached_tokens))
            .collect::<Vec<_>>(),
        vec![(0, 1, 777), (1, 0, 0)]
    );
    let pinned0 = grpc
        .get_loads(ts::GetLoadsRequest {
            dp_rank: Some(0),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(pinned0.loads.len(), 1);
    assert_eq!(pinned0.loads[0].num_waiting_uncached_tokens, 777);

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

fn request_timing_ready(disaggregation_mode: Option<&str>) -> EngineCoreReadyResponse {
    use engine_zmq_client::protocol::tokenspeed::output::{
        BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG,
    };
    let mut columns: Vec<String> = BASE_COLUMN_NAMES.iter().map(ToString::to_string).collect();
    columns.push("request_timing".to_string());
    EngineCoreReadyResponse {
        disaggregation_mode: disaggregation_mode.map(ToString::to_string),
        positional_layouts: BTreeMap::from([(BATCH_TOKEN_ID_OUT_SLIM_TAG.to_string(), columns)]),
        ..default_ready_response()
    }
}

fn wire_timing_entry(
    role: &str,
    accepted_ns: Option<&str>,
    kv_ready_ns: Option<&str>,
    finished_ns: Option<&str>,
) -> serde_json::Value {
    let stamp = |mono: Option<&str>| {
        serde_json::json!({
            "ts_unix_ns": "1700000000000000000",
            "ts_mono_ns": mono,
        })
    };
    serde_json::json!({
        "role": role,
        "dp_rank": 0,
        "tp_rank": 0,
        "clock": {
            "host_id": "worker-0",
            "process_instance_id": "proc-0",
            "clock_sync": "unknown",
            "clock_uncertainty_ns": null,
        },
        "events": {
            "accepted": accepted_ns.map(|ns| stamp(Some(ns))),
            "kv_ready": kv_ready_ns.map(|ns| stamp(Some(ns))),
            "finished": stamp(finished_ns),
        },
        "kv_output_tokens": 1,
        "e2e_latency_s": 0.2,
    })
}

type RawTimingRow<'a> = (&'a str, Vec<u32>, &'a str, u32, u32, u32);

fn encode_raw_timing_batch(rows: &[RawTimingRow<'_>], timings: serde_json::Value) -> Bytes {
    use engine_zmq_client::protocol::tokenspeed::output::BATCH_TOKEN_ID_OUT_SLIM_TAG;
    let rids: Vec<&str> = rows.iter().map(|r| r.0).collect();
    let output_ids: Vec<&Vec<u32>> = rows.iter().map(|r| &r.1).collect();
    let finished_reasons: Vec<&str> = rows.iter().map(|r| r.2).collect();
    let prompt_tokens: Vec<u32> = rows.iter().map(|r| r.3).collect();
    let completion_tokens: Vec<u32> = rows.iter().map(|r| r.4).collect();
    let cached_tokens: Vec<u32> = rows.iter().map(|r| r.5).collect();
    let empty_lp = vec![Vec::<f64>::new(); rows.len()];
    let empty_idx = vec![Vec::<u32>::new(); rows.len()];
    let frame = serde_json::json!([
        BATCH_TOKEN_ID_OUT_SLIM_TAG,
        rids,
        output_ids,
        finished_reasons,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        empty_lp,
        empty_idx,
        0,
        0,
        0,
        0,
        100,
        timings,
    ]);
    Bytes::from(rmp_serde::to_vec(&frame).unwrap())
}

async fn send_raw_timing_batch(
    engine_out: &mut MockEngineOutput,
    rows: &[RawTimingRow<'_>],
    timings: serde_json::Value,
) {
    engine_out
        .send_frames(vec![encode_raw_timing_batch(rows, timings)])
        .await
        .unwrap();
}

#[tokio::test]
async fn request_timing_samples_engine_prefill_duration_instead_of_servicer_wall_clock() {
    let mut h = harness_with_ready(model_info(), None, request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    for (id, accepted, kv_ready, finished) in [
        ("t1", "10000000000", "10020000000", "10300000000"),
        ("t2", "20000000000", "20020000000", "20300000000"),
    ] {
        let mut stream = h
            .client
            .generate(generate_request(id, true, Vec::new()))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h.engine_in).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        send_raw_timing_batch(
            &mut h.engine_out,
            &[(id, vec![10], "", 300, 1, 100)],
            serde_json::json!([]),
        )
        .await;
        stream.message().bounded().await.unwrap().unwrap();
        tokio::time::sleep(Duration::from_millis(40)).await;
        send_raw_timing_batch(
            &mut h.engine_out,
            &[(id, vec![11], "stop", 300, 2, 100)],
            serde_json::json!([wire_timing_entry(
                "plain",
                Some(accepted),
                Some(kv_ready),
                Some(finished),
            )]),
        )
        .await;
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.prefill_samples(0), 2);
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("engine timing calibrates the rank");
    assert!(
        (rate - 10_000.0).abs() < 1.0,
        "expected 200 tok / 20 ms = 10000 tok/s from engine request_timing, got {rate}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn request_timing_edge_cases_do_not_corrupt_prefill_throughput() {
    let mut h = harness_with_ready(model_info(), None, request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    let mut s_good = h
        .client
        .generate(generate_request("good", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut s_missing = h
        .client
        .generate(generate_request("missing", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[
            ("good", vec![10], "stop", 200, 1, 0),
            ("missing", vec![11], "stop", 200, 1, 0),
        ],
        serde_json::json!([
            wire_timing_entry(
                "plain",
                Some("1000000000"),
                Some("1050000000"),
                Some("1250000000")
            ),
            null,
        ]),
    )
    .await;
    while s_good.message().bounded().await.unwrap().is_some() {}
    while s_missing.message().bounded().await.unwrap().is_some() {}
    assert_eq!(loads.prefill_samples(0), 1);

    for (id, accepted, kv_ready) in [
        ("equal", "5000000000", "5000000000"),
        ("reversed", "6000000000", "5900000000"),
        ("bad_str", "not-a-number", "7000000000"),
        ("overflow", "999999999999999999999999999", "7000000000"),
    ] {
        let mut s = h
            .client
            .generate(generate_request(id, true, Vec::new()))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h.engine_in).await;
        send_raw_timing_batch(
            &mut h.engine_out,
            &[(id, vec![10], "stop", 200, 1, 0)],
            serde_json::json!([wire_timing_entry(
                "plain",
                Some(accepted),
                Some(kv_ready),
                Some("8000000000"),
            )]),
        )
        .await;
        while s.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.prefill_samples(0), 1);

    let mut s_multi = h
        .client
        .generate(generate_request("multi", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("multi", vec![10], "", 200, 1, 0)],
        serde_json::json!([wire_timing_entry(
            "plain",
            Some("9000000000"),
            Some("9050000000"),
            Some("9100000000"),
        )]),
    )
    .await;
    s_multi.message().bounded().await.unwrap().unwrap();
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("multi", vec![11], "stop", 200, 2, 0)],
        serde_json::json!([wire_timing_entry(
            "plain",
            Some("9000000000"),
            Some("9900000000"),
            Some("9950000000"),
        )]),
    )
    .await;
    while s_multi.message().bounded().await.unwrap().is_some() {}
    assert_eq!(loads.prefill_samples(0), 2);
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("two valid samples");
    assert!(
        (rate - 4_000.0).abs() < 1.0,
        "expected 4000 tok/s, got {rate}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn prefill_role_falls_back_when_kv_ready_absent_and_uses_engine_timing_when_present() {
    let mut h_absent =
        harness_with_ready(model_info(), None, request_timing_ready(Some("prefill"))).await;
    for id in ["p1", "p2"] {
        let mut s = h_absent
            .client
            .generate(generate_request(id, false, Vec::new()))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h_absent.engine_in).await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        send_raw_timing_batch(
            &mut h_absent.engine_out,
            &[(id, vec![10], "length", 100, 1, 0)],
            serde_json::json!([wire_timing_entry(
                "prefill",
                Some("1000000000"),
                None,
                Some("1020000000"),
            )]),
        )
        .await;
        while s.message().bounded().await.unwrap().is_some() {}
    }
    let fallback = h_absent
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = fallback.loads[0]
        .prefill_throughput
        .expect("prefill role with kv_ready=None must fall back to servicer wall clock");
    assert!(rate <= 5_000.0, "expected a wall-clock rate, got {rate}");
    h_absent
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");

    let mut h_present =
        harness_with_ready(model_info(), None, request_timing_ready(Some("prefill"))).await;
    let loads = &h_present.server.state.shared.loads;
    for (id, accepted, kv_ready, finished) in [
        ("k1", "10000000000", "10020000000", "10300000000"),
        ("k2", "20000000000", "20020000000", "20300000000"),
    ] {
        let mut s = h_present
            .client
            .generate(generate_request(id, false, Vec::new()))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h_present.engine_in).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        send_raw_timing_batch(
            &mut h_present.engine_out,
            &[(id, vec![10], "length", 200, 1, 0)],
            serde_json::json!([wire_timing_entry(
                "prefill",
                Some(accepted),
                Some(kv_ready),
                Some(finished),
            )]),
        )
        .await;
        while s.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.prefill_samples(0), 2);
    let polled = h_present
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0].prefill_throughput.expect("calibrated");
    assert!(
        (rate - 10_000.0).abs() < 1.0,
        "expected 10000 tok/s, got {rate}"
    );
    h_present
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
}

#[tokio::test]
async fn health_probe_request_timing_never_samples_prefill_throughput() {
    let mut h = harness_with_ready(model_info(), None, request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    let mut client = h.client.clone();
    let (probe, ()) = tokio::join!(
        client.health_check(ts::HealthCheckRequest::default()),
        async {
            let add = recv_add(&mut h.engine_in).await;
            send_raw_timing_batch(
                &mut h.engine_out,
                &[(&add.rid, vec![10], "length", 1, 1, 0)],
                serde_json::json!([wire_timing_entry(
                    "plain",
                    Some("1000000000"),
                    Some("1050000000"),
                    Some("1060000000"),
                )]),
            )
            .await;
        }
    );
    assert!(probe.unwrap().into_inner().healthy);
    assert_eq!(loads.prefill_samples(0), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn multichunk_prefill_role_with_terminal_request_timing_samples_once() {
    let mut h = harness_with_ready(model_info(), None, request_timing_ready(Some("prefill"))).await;
    let loads = &h.server.state.shared.loads;
    let mut stream = h
        .client
        .generate(generate_request("mc1", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("mc1", vec![10], "", 200, 1, 0)],
        serde_json::json!([]),
    )
    .await;
    stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(loads.prefill_samples(0), 1);
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("mc1", vec![11], "stop", 200, 2, 0)],
        serde_json::json!([wire_timing_entry(
            "prefill",
            Some("10000000000"),
            Some("10020000000"),
            Some("10050000000"),
        )]),
    )
    .await;
    while stream.message().bounded().await.unwrap().is_some() {}
    assert_eq!(loads.prefill_samples(0), 1);
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(polled.loads[0].prefill_throughput, None);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn prefill_role_mixed_engine_timing_and_fallback_share_one_clock_axis() {
    let mut h = harness_with_ready(model_info(), None, request_timing_ready(Some("prefill"))).await;
    let loads = &h.server.state.shared.loads;
    let mut s_engine = h
        .client
        .generate(generate_request("mix_eng", false, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut s_fallback = h
        .client
        .generate(generate_request("mix_fb", false, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[
            ("mix_eng", vec![10], "length", 200, 1, 0),
            ("mix_fb", vec![11], "length", 200, 1, 0),
        ],
        serde_json::json!([
            wire_timing_entry(
                "prefill",
                Some("10000000000"),
                Some("10500000000"),
                Some("10500000000"),
            ),
            wire_timing_entry("prefill", Some("10000000000"), None, Some("10500000000")),
        ]),
    )
    .await;
    while s_engine.message().bounded().await.unwrap().is_some() {}
    while s_fallback.message().bounded().await.unwrap().is_some() {}
    assert_eq!(loads.prefill_samples(0), 2);
    assert_eq!(
        loads.prefill_entries(0),
        1,
        "concurrent engine-timed and fallback prefills must overlap on one clock axis"
    );
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("mixed prefill throughput calibrated");
    assert!(
        rate > 750.0,
        "overlapping prefills must not double-count busy seconds, got {rate}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn expired_prefill_after_long_decode_is_not_published_as_fresh() {
    for role in [None, Some("prefill")] {
        let mut h = harness_with_ready(model_info(), None, request_timing_ready(role)).await;
        let loads = &h.server.state.shared.loads;
        for id in ["stale1", "stale2"] {
            let mut s = h
                .client
                .generate(generate_request(id, false, Vec::new()))
                .await
                .unwrap()
                .into_inner();
            recv_add(&mut h.engine_in).await;
            tokio::time::sleep(Duration::from_millis(10)).await;
            send_raw_timing_batch(
                &mut h.engine_out,
                &[(id, vec![10], "stop", 200, 1, 0)],
                serde_json::json!([wire_timing_entry(
                    role.unwrap_or("plain"),
                    Some("10000000000"),
                    Some("10020000000"),
                    Some("100020000000"),
                )]),
            )
            .await;
            while s.message().bounded().await.unwrap().is_some() {}
        }
        assert_eq!(
            loads.prefill_samples(0),
            0,
            "expired engine timing must not record a fallback sample for role {role:?}"
        );
        let polled = h
            .client
            .get_loads(ts::GetLoadsRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert_eq!(polled.loads[0].prefill_throughput, None);
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn string_stop_keeps_fallback_probe_armed_on_request_timing_connection() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness_with_ready(model_info(), Some(tokenizer), request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    let mut stream = h
        .client
        .generate(generate_request(
            "stop_fb",
            true,
            vec!["Hello world".to_string()],
        ))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("stop_fb", vec![1], "", 200, 1, 0)],
        serde_json::json!([]),
    )
    .await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("stop_fb", vec![2], "", 200, 2, 0)],
        serde_json::json!([]),
    )
    .await;
    while stream.message().bounded().await.unwrap().is_some() {}
    assert_eq!(
        recv_abort(&mut h.engine_in).await,
        vec!["stop_fb".to_string()]
    );
    assert_eq!(loads.prefill_samples(0), 1);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn batched_prefills_polled_apart_keep_engine_concurrency() {
    let mut h = harness_with_ready(model_info(), None, request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    let mut s1 = generate::generate(
        &h.server.state,
        generate_request("bat1", false, Vec::new()),
        servicer::RequestOrigin::Client,
    )
    .await
    .unwrap();
    recv_add(&mut h.engine_in).await;
    let mut s2 = generate::generate(
        &h.server.state,
        generate_request("bat2", false, Vec::new()),
        servicer::RequestOrigin::Client,
    )
    .await
    .unwrap();
    recv_add(&mut h.engine_in).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[
            ("bat1", vec![10], "stop", 200, 1, 0),
            ("bat2", vec![11], "stop", 200, 1, 0),
        ],
        serde_json::json!([
            wire_timing_entry(
                "plain",
                Some("10000000000"),
                Some("10020000000"),
                Some("10020000000"),
            ),
            wire_timing_entry(
                "plain",
                Some("10000000000"),
                Some("10020000000"),
                Some("10020000000"),
            ),
        ]),
    )
    .await;
    while s1.next().bounded().await.is_some() {}
    tokio::time::sleep(Duration::from_millis(35)).await;
    while s2.next().bounded().await.is_some() {}
    assert_eq!(loads.prefill_samples(0), 2);
    assert_eq!(
        loads.prefill_entries(0),
        1,
        "rows from one batch polled 35 ms apart must anchor to the common batch receipt"
    );
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("batched prefill throughput");
    assert!(
        (rate - 20_000.0).abs() < 1e-6,
        "expected 20000 tok/s from concurrent 20 ms prefills, got {rate}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn unmatched_string_stop_records_engine_timing_not_provisional_fallback() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness_with_ready(model_info(), Some(tokenizer), request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    for (idx, id) in ["unm1", "unm2"].into_iter().enumerate() {
        let mut stream = h
            .client
            .generate(generate_request(id, true, vec!["Hello world".to_string()]))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h.engine_in).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        send_raw_timing_batch(
            &mut h.engine_out,
            &[(id, vec![1], "", 200, 1, 0)],
            serde_json::json!([]),
        )
        .await;
        stream.message().bounded().await.unwrap().unwrap();
        assert_eq!(
            loads.prefill_samples(0),
            idx,
            "first chunk with configured string stop must stay provisional"
        );
        send_raw_timing_batch(
            &mut h.engine_out,
            &[(id, vec![3], "stop", 200, 2, 0)],
            serde_json::json!([wire_timing_entry(
                "plain",
                Some("10000000000"),
                Some("10020000000"),
                Some("10020000000"),
            )]),
        )
        .await;
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.prefill_samples(0), 2);
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("engine timing after unmatched string stop");
    assert!(
        (rate - 10_000.0).abs() < 1.0,
        "expected 10000 tok/s from 20 ms engine timing, got {rate}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn delayed_polling_of_mixed_batch_uses_batch_receipt_for_fallback_rows() {
    let mut h = harness_with_ready(model_info(), None, request_timing_ready(Some("prefill"))).await;
    let loads = &h.server.state.shared.loads;
    let before_submit = Instant::now();
    let mut s_engine = generate::generate(
        &h.server.state,
        generate_request("mix_d_eng", false, Vec::new()),
        servicer::RequestOrigin::Client,
    )
    .await
    .unwrap();
    recv_add(&mut h.engine_in).await;
    let mut s_chunk = generate::generate(
        &h.server.state,
        generate_request("mix_d_chunk", false, Vec::new()),
        servicer::RequestOrigin::Client,
    )
    .await
    .unwrap();
    recv_add(&mut h.engine_in).await;
    let mut s_complete = generate::generate(
        &h.server.state,
        generate_request("mix_d_done", false, Vec::new()),
        servicer::RequestOrigin::Client,
    )
    .await
    .unwrap();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[
            ("mix_d_eng", vec![10], "length", 200, 1, 0),
            ("mix_d_chunk", vec![11], "length", 200, 1, 0),
            ("mix_d_done", vec![], "length", 200, 0, 0),
        ],
        serde_json::json!([
            wire_timing_entry(
                "prefill",
                Some("10000000000"),
                Some("10500000000"),
                Some("10500000000"),
            ),
            wire_timing_entry("prefill", Some("10000000000"), None, Some("10500000000")),
            wire_timing_entry("prefill", Some("10000000000"), None, Some("10500000000")),
        ]),
    )
    .await;
    while s_engine.next().bounded().await.is_some() {}
    let receipt_window = before_submit.elapsed();
    tokio::time::sleep(Duration::from_millis(100)).await;
    while s_chunk.next().bounded().await.is_some() {}
    while s_complete.next().bounded().await.is_some() {}
    assert_eq!(loads.prefill_samples(0), 3);
    assert_eq!(loads.prefill_entries(0), 1);
    let polled = h
        .client
        .get_loads(ts::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("mixed batch delayed polling throughput");
    let max_busy = 0.5_f64.max(receipt_window.as_secs_f64());
    assert!(
        rate >= 600.0 / max_busy - 1e-3 && rate <= 600.0 / 0.5 + 1e-3,
        "delayed polling must not add poll delay to fallback busy time: rate={rate}, receipt_window={receipt_window:?}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn rejected_engine_timing_on_matching_string_stop_commits_provisional_fallback() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness_with_ready(model_info(), Some(tokenizer), request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    let mut stream = h
        .client
        .generate(generate_request(
            "stop_rej",
            true,
            vec!["Hello world".to_string()],
        ))
        .await
        .unwrap()
        .into_inner();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("stop_rej", vec![1], "", 200, 1, 0)],
        serde_json::json!([]),
    )
    .await;
    stream.message().bounded().await.unwrap().unwrap();
    assert_eq!(loads.prefill_samples(0), 0);
    send_raw_timing_batch(
        &mut h.engine_out,
        &[("stop_rej", vec![2], "", 200, 2, 0)],
        serde_json::json!([wire_timing_entry(
            "plain",
            Some("10000000000"),
            Some("10000200000"),
            Some("10000200000"),
        )]),
    )
    .await;
    while stream.message().bounded().await.unwrap().is_some() {}
    assert_eq!(
        recv_abort(&mut h.engine_in).await,
        vec!["stop_rej".to_string()]
    );
    assert_eq!(
        loads.prefill_samples(0),
        1,
        "rejected 200 us engine sample on matching stop chunk must commit provisional fallback"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn accepted_engine_timing_on_matching_string_stop_discards_provisional_fallback() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness_with_ready(model_info(), Some(tokenizer), request_timing_ready(None)).await;
    let loads = &h.server.state.shared.loads;
    for (idx, id) in ["stop_acc_1", "stop_acc_2"].into_iter().enumerate() {
        let mut stream = h
            .client
            .generate(generate_request(id, true, vec!["Hello world".to_string()]))
            .await
            .unwrap()
            .into_inner();
        recv_add(&mut h.engine_in).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        send_raw_timing_batch(
            &mut h.engine_out,
            &[(id, vec![1], "", 200, 1, 0)],
            serde_json::json!([]),
        )
        .await;
        stream.message().bounded().await.unwrap().unwrap();
        assert_eq!(loads.prefill_samples(0), idx);
        send_raw_timing_batch(
            &mut h.engine_out,
            &[(id, vec![2], "", 200, 2, 0)],
            serde_json::json!([wire_timing_entry(
                "plain",
                Some("10000000000"),
                Some("10020000000"),
                Some("10020000000"),
            )]),
        )
        .await;
        while stream.message().bounded().await.unwrap().is_some() {}
        assert_eq!(recv_abort(&mut h.engine_in).await, vec![id.to_string()]);
    }
    assert_eq!(loads.prefill_samples(0), 2);
    let rate = loads.estimate(0, 0).prefill_throughput.expect("rate");
    assert!(
        (rate - 10_000.0).abs() < 1.0,
        "accepted 20 ms engine timing must discard provisional fallback: got {rate}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

struct ProxiedPrefillServicer {
    _dir: tempfile::TempDir,
    server: TokenSpeedServicerServer,
    engine_in: zeromq::DealerSocket,
    engine_out: zeromq::PushSocket,
    budget: Arc<AtomicUsize>,
    resume: Arc<tokio::sync::Notify>,
    proxy_task: tokio::task::JoinHandle<()>,
}

async fn start_proxied_prefill_servicer() -> ProxiedPrefillServicer {
    use engine_zmq_client::protocol::handshake::{HandshakeInitMessage, ReadyMessage};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{UnixListener, UnixStream},
        sync::Notify,
    };
    use zeromq::{
        prelude::{Socket, SocketRecv, SocketSend},
        util::PeerIdentity,
        DealerSocket, PushSocket, SocketOptions, ZmqMessage,
    };

    let dir = tempfile::tempdir().unwrap();
    let handshake_addr = handshake_address(dir.path());
    let info = TokenSpeedModelInfo {
        supported_modalities: vec![1],
        ..model_info()
    };
    let server = TokenSpeedServicerServer::start(config(dir.path(), &handshake_addr, info))
        .expect("servicer starts");
    let wait_ipc = |addr: &str| {
        let path = addr.trim_start_matches("ipc://").to_string();
        async move {
            for _ in 0..250 {
                if std::fs::metadata(&path).is_ok() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            panic!("ipc endpoint did not appear: {path}");
        }
    };
    wait_ipc(&handshake_addr).await;

    let identity = PeerIdentity::try_from(EngineId::from_engine_index(0).to_frame().as_ref())
        .expect("engine identity");
    let mut hs_opts = SocketOptions::default();
    hs_opts.peer_identity(identity.clone());
    let mut hs = DealerSocket::with_options(hs_opts);
    hs.connect(&handshake_addr).bounded().await.unwrap();
    hs.send(ZmqMessage::from(
        encode_msgpack(&ReadyMessage {
            status: Some("HELLO".to_string()),
            local: Some(true),
            headless: Some(false),
            ..Default::default()
        })
        .unwrap(),
    ))
    .bounded()
    .await
    .unwrap();
    let init_frame = hs.recv().bounded().await.unwrap().into_vec();
    let init: HandshakeInitMessage = decode_msgpack(init_frame[0].as_ref()).unwrap();
    hs.send(ZmqMessage::from(
        encode_msgpack(&ReadyMessage {
            status: Some("READY".to_string()),
            local: Some(true),
            headless: Some(false),
            ..Default::default()
        })
        .unwrap(),
    ))
    .bounded()
    .await
    .unwrap();

    let input_addr = init.addresses.inputs[0].clone();
    let output_addr = init.addresses.outputs[0].clone();
    wait_ipc(&input_addr).await;
    wait_ipc(&output_addr).await;

    let proxy_path = dir.path().join("proxy-in.sock");
    let listener = UnixListener::bind(&proxy_path).unwrap();
    let budget = Arc::new(AtomicUsize::new(usize::MAX));
    let resume = Arc::new(Notify::new());
    let proxy_budget = Arc::clone(&budget);
    let proxy_resume = Arc::clone(&resume);
    let upstream_path = input_addr.trim_start_matches("ipc://").to_string();
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let proxy_task = tokio::spawn(async move {
        let (engine_stream, _) = listener.accept().bounded().await.unwrap();
        let servicer_stream = UnixStream::connect(&upstream_path).bounded().await.unwrap();
        let (mut eng_r, mut eng_w) = engine_stream.into_split();
        let (mut srv_r, mut srv_w) = servicer_stream.into_split();
        #[expect(clippy::disallowed_methods, reason = "aborted when proxy task ends")]
        let up = tokio::spawn(async move {
            let _ = tokio::io::copy(&mut eng_r, &mut srv_w).await;
        });
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let notified = proxy_resume.notified();
            let rem = proxy_budget.load(Ordering::Acquire);
            if rem == 0 {
                notified.await;
                continue;
            }
            let cap = buf.len().min(rem);
            let n = match srv_r.read(&mut buf[..cap]).await {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            let _ = proxy_budget.try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(if cur == usize::MAX {
                    cur
                } else {
                    cur.saturating_sub(n)
                })
            });
            if eng_w.write_all(&buf[..n]).await.is_err() {
                break;
            }
        }
        up.abort();
    });

    let mut in_opts = SocketOptions::default();
    in_opts.peer_identity(identity);
    let mut engine_in = DealerSocket::with_options(in_opts);
    engine_in
        .connect(&format!("ipc://{}", proxy_path.display()))
        .bounded()
        .await
        .unwrap();
    engine_in
        .send(ZmqMessage::from(
            encode_msgpack(&request_timing_ready(Some("prefill"))).unwrap(),
        ))
        .bounded()
        .await
        .unwrap();
    let mut engine_out = PushSocket::new();
    engine_out.connect(&output_addr).bounded().await.unwrap();
    wait_until(|| server.engine_ready()).await;

    ProxiedPrefillServicer {
        _dir: dir,
        server,
        engine_in,
        engine_out,
        budget,
        resume,
        proxy_task,
    }
}

fn inline_mm_inputs(payload_bytes: usize) -> ts::MultimodalInputs {
    ts::MultimodalInputs {
        items: vec![ts::MultimodalItem {
            modality: common::Modality::Image as i32,
            content_hash: 1u64.to_le_bytes().to_vec(),
            encoder_input: Some(ts::TensorData {
                shape: vec![1, (payload_bytes / 2) as u32],
                dtype: "bfloat16".to_string(),
                payload: Some(ts::tensor_data::Payload::Inline(
                    vec![0u8; payload_bytes].into(),
                )),
            }),
            model_specific_tensors: Default::default(),
            placeholders: vec![ts::PlaceholderRange {
                offset: 0,
                length: 1,
            }],
            placeholder_token_id: None,
        }],
    }
}

async fn recv_frame_with_task<T>(
    engine_in: &mut zeromq::DealerSocket,
    task: &mut Option<tokio::task::JoinHandle<Result<T, tonic::Status>>>,
    finished: &mut Option<T>,
    label: &str,
) -> Vec<Bytes> {
    use zeromq::prelude::SocketRecv;

    loop {
        if let Some(handle) = task.as_mut() {
            tokio::select! {
                frame = engine_in.recv().bounded() => return frame.unwrap().into_vec(),
                done = handle => {
                    *task = None;
                    match done {
                        Ok(Ok(stream)) => *finished = Some(stream),
                        Ok(Err(status)) => panic!("generate failed before {label}: {status}"),
                        Err(join) => panic!("generate panicked before {label}: {join}"),
                    }
                }
            }
        } else {
            return engine_in.recv().bounded().await.unwrap().into_vec();
        }
    }
}

#[tokio::test]
async fn fan_out_early_choice_response_keeps_fallback_sample_when_later_choice_blocks() {
    use zeromq::{
        prelude::{SocketRecv, SocketSend},
        ZmqMessage,
    };

    let mut p = start_proxied_prefill_servicer().await;
    let loads = &p.server.state.shared.loads;
    let mut s_sync = generate::generate(
        &p.server.state,
        generate_request("fan_sync", false, Vec::new()),
        servicer::RequestOrigin::HealthProbe,
    )
    .bounded()
    .await
    .unwrap();
    let sync_frames = p.engine_in.recv().bounded().await.unwrap().into_vec();
    let sync_add: TokenizedGenerateReqInput = decode_msgpack(sync_frames[1].as_ref()).unwrap();
    assert_eq!(sync_add.rid, "fan_sync");

    const PAYLOAD_BYTES: usize = 18 << 20;
    p.budget
        .store(PAYLOAD_BYTES + (64 << 10), Ordering::Release);

    let mut fan_req = generate_request("fan", false, Vec::new());
    fan_req.sampling_params.as_mut().unwrap().n = 4;
    fan_req.mm_inputs = Some(inline_mm_inputs(PAYLOAD_BYTES));
    let state = Arc::clone(&p.server.state);
    #[expect(clippy::disallowed_methods, reason = "awaited by the test")]
    let mut gen_task = Some(tokio::spawn(async move {
        generate::generate(&state, fan_req, servicer::RequestOrigin::Client).await
    }));
    let mut stream = None;

    let first_frames =
        recv_frame_with_task(&mut p.engine_in, &mut gen_task, &mut stream, "fan-0").await;
    let first_add: TokenizedGenerateReqInput = decode_msgpack(first_frames[1].as_ref()).unwrap();
    assert_eq!(first_add.rid, "fan-0");
    let first_wire_bytes: usize = first_frames.iter().map(|f| f.len()).sum();
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(
        gen_task
            .as_ref()
            .is_some_and(|handle| !handle.is_finished()),
        "fan-out finished early: first_wire_bytes={first_wire_bytes}, rem_budget={}",
        p.budget.load(Ordering::Acquire)
    );
    p.engine_out
        .send(ZmqMessage::from(encode_raw_timing_batch(
            &[
                ("fan-0", vec![10], "length", 200, 1, 0),
                ("fan_sync", vec![11], "length", 1, 1, 0),
            ],
            serde_json::json!([]),
        )))
        .bounded()
        .await
        .unwrap();
    while s_sync.next().bounded().await.is_some() {}
    assert!(
        gen_task
            .as_ref()
            .is_some_and(|handle| !handle.is_finished()),
        "choice 0 batch receipt must precede fan-out completion"
    );
    tokio::time::sleep(Duration::from_millis(10)).await;

    p.budget.store(usize::MAX, Ordering::Release);
    p.resume.notify_one();

    for expected_rid in ["fan-1", "fan-2", "fan-3"] {
        let frames =
            recv_frame_with_task(&mut p.engine_in, &mut gen_task, &mut stream, expected_rid).await;
        let add: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).unwrap();
        assert_eq!(add.rid, expected_rid);
    }

    let mut stream = match stream {
        Some(s) => s,
        None => gen_task.take().unwrap().bounded().await.unwrap().unwrap(),
    };
    tokio::time::sleep(Duration::from_millis(10)).await;
    p.engine_out
        .send(ZmqMessage::from(encode_raw_timing_batch(
            &[
                ("fan-1", vec![12], "length", 200, 1, 0),
                ("fan-2", vec![13], "length", 200, 1, 0),
                ("fan-3", vec![14], "length", 200, 1, 0),
            ],
            serde_json::json!([]),
        )))
        .bounded()
        .await
        .unwrap();
    while stream.next().bounded().await.is_some() {}
    assert_eq!(
        loads.prefill_samples(0),
        4,
        "early choice 0 response before fan-out finishes must retain its fallback sample"
    );
    p.proxy_task.abort();
    p.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn fallback_prefill_excludes_shared_input_writer_stall() {
    use zeromq::{
        prelude::{SocketRecv, SocketSend},
        ZmqMessage,
    };

    let mut p = start_proxied_prefill_servicer().await;
    let loads = &p.server.state.shared.loads;
    let mut s_sync = generate::generate(
        &p.server.state,
        generate_request("stall_sync", false, Vec::new()),
        servicer::RequestOrigin::HealthProbe,
    )
    .bounded()
    .await
    .unwrap();
    let sync_frames = p.engine_in.recv().bounded().await.unwrap().into_vec();
    let sync_add: TokenizedGenerateReqInput = decode_msgpack(sync_frames[1].as_ref()).unwrap();
    assert_eq!(sync_add.rid, "stall_sync");

    p.budget.store(0, Ordering::Release);
    let mut blocker_head = generate_request("stall_head", false, Vec::new());
    blocker_head.mm_inputs = Some(inline_mm_inputs(1 << 20));
    let mut s_head = generate::generate(
        &p.server.state,
        blocker_head,
        servicer::RequestOrigin::HealthProbe,
    )
    .bounded()
    .await
    .unwrap();
    let mut blocker_tail = generate_request("stall_tail", false, Vec::new());
    blocker_tail.mm_inputs = Some(inline_mm_inputs(33 << 20));
    let mut s_tail = generate::generate(
        &p.server.state,
        blocker_tail,
        servicer::RequestOrigin::HealthProbe,
    )
    .bounded()
    .await
    .unwrap();

    let state = Arc::clone(&p.server.state);
    let mut measured_req = generate_request("stall_measured", false, Vec::new());
    measured_req.sampling_params.as_mut().unwrap().n = 2;
    #[expect(clippy::disallowed_methods, reason = "awaited by the test")]
    let mut measured_task = Some(tokio::spawn(async move {
        generate::generate(&state, measured_req, servicer::RequestOrigin::Client).await
    }));
    let mut measured_stream = None;

    tokio::time::sleep(Duration::from_millis(200)).await;
    if measured_task
        .as_ref()
        .is_some_and(|handle| handle.is_finished())
    {
        let res = measured_task
            .take()
            .unwrap()
            .bounded()
            .await
            .unwrap()
            .map(|_| "Ok(stream)");
        panic!("measured request did not stall in reserve_input: res={res:?}");
    }

    let before_release = Instant::now();
    p.budget.store(usize::MAX, Ordering::Release);
    p.resume.notify_one();

    for expected_rid in [
        "stall_head",
        "stall_tail",
        "stall_measured-0",
        "stall_measured-1",
    ] {
        let frames = recv_frame_with_task(
            &mut p.engine_in,
            &mut measured_task,
            &mut measured_stream,
            expected_rid,
        )
        .await;
        let add: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).unwrap();
        assert_eq!(add.rid, expected_rid);
    }

    let mut s_measured = match measured_stream {
        Some(s) => s,
        None => measured_task
            .take()
            .unwrap()
            .bounded()
            .await
            .unwrap()
            .unwrap(),
    };
    tokio::time::sleep(Duration::from_millis(20)).await;
    p.engine_out
        .send(ZmqMessage::from(encode_raw_timing_batch(
            &[
                ("stall_measured-0", vec![10], "length", 200, 1, 0),
                ("stall_measured-1", vec![11], "length", 200, 1, 0),
                ("stall_head", vec![12], "length", 1, 1, 0),
                ("stall_tail", vec![13], "length", 1, 1, 0),
                ("stall_sync", vec![14], "length", 1, 1, 0),
            ],
            serde_json::json!([]),
        )))
        .bounded()
        .await
        .unwrap();
    while s_measured.next().bounded().await.is_some() {}
    let after_receipt = Instant::now();
    while s_head.next().bounded().await.is_some() {}
    while s_tail.next().bounded().await.is_some() {}
    while s_sync.next().bounded().await.is_some() {}

    assert_eq!(loads.prefill_samples(0), 2);
    let rate = loads
        .estimate(0, 0)
        .prefill_throughput
        .expect("fallback rate");
    let post_release_floor = 400.0 / after_receipt.duration_since(before_release).as_secs_f64();
    assert!(
        rate >= post_release_floor * 0.99,
        "shared input-writer stall must not deflate fallback prefill throughput: \
         got {rate}, expected >= {post_release_floor}"
    );
    p.proxy_task.abort();
    p.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_uses_peer_prefix_fallback_and_prefers_handshake_over_fallback() {
    let mut fallback_model = model_info();
    fallback_model.scheduler_info_json = r#"{"shm_namespace_id":"boot:1","peer_prefix_endpoints":["10.0.0.9:7100"],"peer_prefix_identity":"fallback-id"}"#.to_string();

    let mut omitted =
        harness_with_ready(fallback_model.clone(), None, default_ready_response()).await;
    let info = omitted
        .client
        .get_server_info(ts::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    let sched = info.scheduler_info.expect("scheduler_info");
    assert_eq!(
        sched.fields["peer_prefix_endpoints"].kind,
        Some(Kind::ListValue(prost_types::ListValue {
            values: vec![prost_types::Value {
                kind: Some(Kind::StringValue("10.0.0.9:7100".to_string()))
            }]
        }))
    );
    assert_eq!(
        sched.fields["peer_prefix_identity"].kind,
        Some(Kind::StringValue("fallback-id".to_string()))
    );
    omitted
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");

    let ready = EngineCoreReadyResponse {
        peer_prefix_endpoint: Some("10.0.0.5:7200".to_string()),
        peer_prefix_identity: Some("engine-id".to_string()),
        ..default_ready_response()
    };
    let mut authoritative = harness_with_ready(fallback_model, None, ready).await;
    let info = authoritative
        .client
        .get_server_info(ts::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    let sched = info.scheduler_info.expect("scheduler_info");
    assert_eq!(
        sched.fields["peer_prefix_endpoints"].kind,
        Some(Kind::ListValue(prost_types::ListValue {
            values: vec![prost_types::Value {
                kind: Some(Kind::StringValue("10.0.0.5:7200".to_string()))
            }]
        }))
    );
    assert_eq!(
        sched.fields["peer_prefix_identity"].kind,
        Some(Kind::StringValue("engine-id".to_string()))
    );
    authoritative
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
}

#[tokio::test]
async fn server_info_clears_peer_prefix_fallback_when_handshake_ranks_disagree() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.data_parallel_size = 2;
    model.scheduler_info_json = r#"{"shm_namespace_id":"boot:1","peer_prefix_endpoints":["10.0.0.9:7100","10.0.0.9:7100/1"],"peer_prefix_identity":"fallback-id"}"#.to_string();
    let mut cfg = config(dir.path(), &handshake, model);
    cfg.servicer.engine_count = 2;
    let server = TokenSpeedServicerServer::start(cfg).expect("servicer starts");

    let ready0 = EngineCoreReadyResponse {
        data_parallel_size: 2,
        data_parallel_rank: 0,
        peer_prefix_endpoint: Some("10.0.0.5:7100".to_string()),
        peer_prefix_identity: Some("id-a".to_string()),
        ..default_ready_response()
    };
    let ready1 = EngineCoreReadyResponse {
        data_parallel_size: 2,
        data_parallel_rank: 1,
        peer_prefix_endpoint: Some("10.0.0.5:7100/1".to_string()),
        peer_prefix_identity: Some("id-b".to_string()),
        ..default_ready_response()
    };
    let (e0, e1) = tokio::join!(
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready0),
        connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready1),
    );
    let _e0 = e0.expect("rank 0");
    let _e1 = e1.expect("rank 1");
    wait_until(|| server.engine_ready()).await;

    let mut grpc = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);
    let info = grpc
        .get_server_info(ts::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    let sched = info.scheduler_info.expect("scheduler_info");
    assert!(!sched.fields.contains_key("peer_prefix_endpoints"));
    assert!(!sched.fields.contains_key("peer_prefix_identity"));
    assert_eq!(
        sched.fields["shm_namespace_id"].kind,
        Some(Kind::StringValue("boot:1".to_string()))
    );

    server.stop(Duration::from_secs(5)).expect("clean stop");

    for partial in [
        EngineCoreReadyResponse {
            peer_prefix_endpoint: Some("10.0.0.5:7100".to_string()),
            peer_prefix_identity: None,
            ..default_ready_response()
        },
        EngineCoreReadyResponse {
            peer_prefix_endpoint: None,
            peer_prefix_identity: Some("engine-id".to_string()),
            ..default_ready_response()
        },
    ] {
        let mut fallback_model = model_info();
        fallback_model.scheduler_info_json = r#"{"shm_namespace_id":"boot:1","peer_prefix_endpoints":["10.0.0.9:7100"],"peer_prefix_identity":"fallback-id"}"#.to_string();
        let mut h = harness_with_ready(fallback_model, None, partial).await;
        let info = h
            .client
            .get_server_info(ts::GetServerInfoRequest {})
            .await
            .unwrap()
            .into_inner();
        let sched = info.scheduler_info.expect("scheduler_info");
        assert!(!sched.fields.contains_key("peer_prefix_endpoints"));
        assert!(!sched.fields.contains_key("peer_prefix_identity"));
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn server_info_withholds_peer_prefix_fallback_until_handshake_completes() {
    let cases = [
        (default_ready_response(), "10.0.0.9:7100", "fallback-id"),
        (
            EngineCoreReadyResponse {
                peer_prefix_endpoint: Some("10.0.0.5:7200".to_string()),
                peer_prefix_identity: Some("engine-id".to_string()),
                ..default_ready_response()
            },
            "10.0.0.5:7200",
            "engine-id",
        ),
    ];
    for (ready, expected_endpoint, expected_identity) in cases {
        let dir = tempfile::tempdir().unwrap();
        let handshake = handshake_address(dir.path());
        let mut model = model_info();
        model.scheduler_info_json = r#"{"shm_namespace_id":"boot:1","peer_prefix_endpoints":["10.0.0.9:7100"],"peer_prefix_identity":"fallback-id"}"#.to_string();
        let server =
            TokenSpeedServicerServer::start(config(dir.path(), &handshake, model)).unwrap();
        let mut grpc = TokenSpeedSchedulerClient::new(grpc_channel(server.address()).await);

        let before = grpc
            .get_server_info(ts::GetServerInfoRequest {})
            .await
            .unwrap()
            .into_inner()
            .scheduler_info
            .expect("scheduler_info");
        assert!(!before.fields.contains_key("peer_prefix_endpoints"));
        assert!(!before.fields.contains_key("peer_prefix_identity"));
        assert_eq!(
            before.fields["shm_namespace_id"].kind,
            Some(Kind::StringValue("boot:1".to_string()))
        );

        let _engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready)
            .await
            .expect("connect");
        wait_until(|| server.engine_ready()).await;

        let after = grpc
            .get_server_info(ts::GetServerInfoRequest {})
            .await
            .unwrap()
            .into_inner()
            .scheduler_info
            .expect("scheduler_info");
        assert_eq!(
            after.fields["peer_prefix_endpoints"].kind,
            Some(Kind::ListValue(prost_types::ListValue {
                values: vec![prost_types::Value {
                    kind: Some(Kind::StringValue(expected_endpoint.to_string()))
                }]
            }))
        );
        assert_eq!(
            after.fields["peer_prefix_identity"].kind,
            Some(Kind::StringValue(expected_identity.to_string()))
        );
        server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

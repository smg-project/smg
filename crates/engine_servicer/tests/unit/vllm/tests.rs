use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Cursor,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, PoisonError,
    },
    time::{Duration, Instant},
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_msgpack, tensor::WireTensor, OpaqueValue},
    mock_engine::{
        connect_to_frontend, default_ready_response, hello, EngineInbound, MockEngineInput,
        MockEngineOutput,
    },
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::{
            multimodal::MmKwargValue,
            output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
                RequestError, SpecDecodeMetrics, StopReason,
            },
            pooling::{PoolingOutput, PoolingParams},
            request::{EngineCoreRequest, MmFeaturesPayload},
            stats::{PrefillStats, SchedulerStats},
            structured_outputs::{StructuredOutputBackend, StructuredOutputConstraint},
        },
    },
    EngineId,
};
use futures::StreamExt;
use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};
use smg_grpc_client::{
    common_proto as common,
    tokenizer_bundle::{validate_bundle_sha256, with_extracted_bundle, StreamBundle},
    vllm_proto as vllm,
    vllm_proto::vllm_engine_client::VllmEngineClient,
    MediaItemHints, WorkerMediaFault,
};
use tonic::{transport::Channel, Code};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};
use zip::{CompressionMethod, ZipArchive};

use super::*;
use crate::{
    kv_events::{self, KvEventRelay},
    testing::{
        assert_bucket_edges, assert_golden, bound_port, captured_logs, grpc_channel,
        handshake_address, http_get, next_batch, reported_alive, servicer_config, Bounded,
    },
    tokenizer_bundle, ServicerError,
};

fn model_info() -> VllmModelInfo {
    VllmModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        tokenizer_path: "org/model".to_string(),
        is_generation: true,
        max_context_length: 4096,
        vocab_size: 1024,
        model_type: "qwen3".to_string(),
        architectures: vec!["Qwen3ForCausalLM".to_string()],
        pad_token_id: 0,
        bos_token_id: 1,
        default_sampling_params_json: "{\"temperature\":0.7}".to_string(),
        data_parallel_size: 1,
        ..Default::default()
    }
}

fn ec_model_info(role: &str) -> VllmModelInfo {
    VllmModelInfo {
        supports_ec_transfer: true,
        ec_connector: "ECMooncakeConnector".to_string(),
        ec_role: role.to_string(),
        ec_zmq_addrs: vec!["tcp://10.0.0.9:14579".to_string()],
        ..model_info()
    }
}

fn ec_cpu_model_info(role: &str) -> VllmModelInfo {
    VllmModelInfo {
        ec_connector: "ECCPUConnector".to_string(),
        ec_zmq_addrs: Vec::new(),
        ..ec_model_info(role)
    }
}

fn pixel_less_batch(hashes: &[&str]) -> vllm::MultimodalInputs {
    vllm::MultimodalInputs {
        mm_hashes: hashes.iter().map(|hash| hash.to_string()).collect(),
        mm_placeholders: vec![vllm::PlaceholderRange {
            offset: 1,
            length: 3,
        }],
        modality: common::Modality::Image as i32,
        ..Default::default()
    }
}

fn grid_only_batch(hashes: &[&str]) -> vllm::MultimodalInputs {
    let grid: Vec<u8> = [1i64, 2, 2, 1, 2, 2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    vllm::MultimodalInputs {
        mm_hashes: hashes.iter().map(|hash| hash.to_string()).collect(),
        mm_placeholders: vec![
            vllm::PlaceholderRange {
                offset: 1,
                length: 3,
            },
            vllm::PlaceholderRange {
                offset: 6,
                length: 3,
            },
        ],
        model_specific_tensors: [(
            "image_grid_thw".to_string(),
            vllm::TensorData {
                shape: vec![2, 3],
                dtype: "int64".to_string(),
                payload: Some(vllm::tensor_data::Payload::Inline(grid.into())),
            },
        )]
        .into(),
        batched_keys: vec!["image_grid_thw".to_string()],
        modality: common::Modality::Image as i32,
        ..Default::default()
    }
}

#[cfg(target_os = "linux")]
fn shm_pixel_batch(tag: &str) -> vllm::MultimodalInputs {
    let name = format!(
        "smg-servicer-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    );
    let payload: Vec<u8> = (0..8).flat_map(|v| (v as f32).to_le_bytes()).collect();
    fs::write(std::path::Path::new("/dev/shm").join(&name), &payload).expect("write shm file");
    vllm::MultimodalInputs {
        pixel_values: Some(vllm::TensorData {
            shape: vec![2, 4],
            dtype: "float32".to_string(),
            payload: Some(vllm::tensor_data::Payload::Shm(common::ShmHandle {
                name,
                offset: 0,
                nbytes: payload.len() as u64,
                owner_id: "smg:test".to_string(),
            })),
        }),
        mm_placeholders: vec![
            vllm::PlaceholderRange {
                offset: 1,
                length: 3,
            },
            vllm::PlaceholderRange {
                offset: 6,
                length: 3,
            },
        ],
        mm_hashes: vec!["h0".to_string(), "h1".to_string()],
        batched_keys: vec!["pixel_values".to_string()],
        modality: common::Modality::Image as i32,
        ..Default::default()
    }
}

#[cfg(target_os = "linux")]
fn inline_i64_tensor(shape: Vec<u32>, values: &[i64]) -> vllm::TensorData {
    vllm::TensorData {
        shape,
        dtype: "int64".to_string(),
        payload: Some(vllm::tensor_data::Payload::Inline(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
                .into(),
        )),
    }
}

#[cfg(target_os = "linux")]
fn shm_i64_tensor(tag: &str, shape: Vec<u32>, values: &[i64]) -> vllm::TensorData {
    let name = format!(
        "smg-servicer-test-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    );
    let payload: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(std::path::Path::new("/dev/shm").join(&name), &payload).expect("write shm file");
    vllm::TensorData {
        shape,
        dtype: "int64".to_string(),
        payload: Some(vllm::tensor_data::Payload::Shm(common::ShmHandle {
            name,
            offset: 0,
            nbytes: payload.len() as u64,
            owner_id: "smg:test".to_string(),
        })),
    }
}

fn config(dir: &std::path::Path, handshake: &str, model: VllmModelInfo) -> VllmServicerConfig {
    VllmServicerConfig {
        parallel_config: Default::default(),
        servicer: servicer_config(dir, handshake),
        model,
        media_processor: None,
    }
}

/// The handshake endpoint is free again: ZMQ unlinks the ipc socket file once
/// the bound socket is dropped, so a fresh listener can take the path.
async fn assert_handshake_released(handshake: &str) {
    use std::os::unix::net::UnixListener;
    let path = handshake.trim_start_matches("ipc://");
    let deadline = Instant::now() + Duration::from_secs(5);
    while fs::metadata(path).is_ok() && Instant::now() < deadline {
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
    server: VllmServicerServer,
    engine_in: MockEngineInput,
    engine_out: MockEngineOutput,
    client: VllmEngineClient<Channel>,
    _dir: tempfile::TempDir,
}

async fn harness(model: VllmModelInfo, tokenizer: Option<Arc<dyn Tokenizer>>) -> Harness {
    harness_with(model, tokenizer, None).await
}

async fn harness_with(
    model: VllmModelInfo,
    tokenizer: Option<Arc<dyn Tokenizer>>,
    media_processor: Option<Arc<dyn MediaProcessor>>,
) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model);
    config.media_processor = media_processor;
    started(dir, handshake, config, tokenizer).await
}

/// The handshake names a vLLM release before the cap on distinct stop ids, so no test reads the
/// `VLLM_MAX_STOP_TOKEN_IDS` of the shell that runs it.
fn ready_response() -> EngineCoreReadyResponse {
    EngineCoreReadyResponse {
        vllm_version: "0.33.0".to_string(),
        ..default_ready_response()
    }
}

async fn started(
    dir: tempfile::TempDir,
    handshake: String,
    config: VllmServicerConfig,
    tokenizer: Option<Arc<dyn Tokenizer>>,
) -> Harness {
    let server = match tokenizer {
        Some(tokenizer) => VllmServicerServer::start_with_tokenizer(config, tokenizer),
        None => VllmServicerServer::start(config),
    }
    .expect("servicer starts");
    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_response())
        .await
        .expect("mock engine handshake");
    wait_until(|| server.engine_ready()).await;
    let client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let (engine_in, engine_out) = engine.split();
    Harness {
        server,
        engine_in,
        engine_out,
        client,
        _dir: dir,
    }
}

async fn two_rank_harness(model: VllmModelInfo) -> (Harness, MockEngineInput, MockEngineOutput) {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model);
    config.servicer.engine_count = 2;
    let server = VllmServicerServer::start(config).expect("servicer starts");
    let rank = |index: u32| {
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(index),
            EngineCoreReadyResponse {
                data_parallel_rank: index,
                ..ready_response()
            },
        )
    };
    let (rank0, rank1) = tokio::join!(rank(0), rank(1));
    let rank0 = rank0.expect("rank 0 handshake");
    let rank1 = rank1.expect("rank 1 handshake");
    wait_until(|| server.engine_ready()).await;
    let client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let (engine_in, engine_out) = rank0.split();
    let (rank1_in, rank1_out) = rank1.split();
    (
        Harness {
            server,
            engine_in,
            engine_out,
            client,
            _dir: dir,
        },
        rank1_in,
        rank1_out,
    )
}

fn batch(
    request_id: &str,
    tokens: Vec<u32>,
    finish: Option<EngineCoreFinishReason>,
    stats: Option<SchedulerStats>,
) -> EngineCoreOutputs {
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: request_id.into(),
            new_token_ids: tokens,
            finish_reason: finish,
            ..Default::default()
        }],
        finished_requests: finish.map(|_| BTreeSet::from([request_id.to_string()])),
        scheduler_stats: stats,
        ..Default::default()
    })
}

fn generate_request(id: &str, stream: bool, stop: Vec<String>) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            },
        )),
        sampling_params: Some(vllm::SamplingParams {
            max_tokens: Some(8),
            stop,
            ..Default::default()
        }),
        stream,
        ..Default::default()
    }
}

#[test]
fn vllm_max_stop_token_ids_is_read_as_a_count() {
    for (capped, value, max) in [
        (true, None, Some(None)),
        (true, Some("64"), Some(Some(64))),
        (true, Some(" 256\n"), Some(Some(256))),
        (true, Some("1_000"), Some(Some(1000))),
        (true, Some("many"), None),
        (true, Some("-1"), None),
        (false, Some("-1"), Some(None)),
        (false, Some(""), Some(None)),
    ] {
        assert_eq!(
            max_stop_token_ids(capped, value).ok(),
            max,
            "{capped} {value:?}"
        );
    }
    assert_eq!(
        max_stop_token_ids(true, Some("-1")),
        Err(r#"VLLM_MAX_STOP_TOKEN_IDS="-1" is not a count of stop token ids"#.to_string())
    );
}

#[test]
fn only_the_ranks_launched_here_take_this_processs_stop_id_cap() {
    use EndpointLocality::{CrossHostTcp, LoopbackTcp, SameHost};
    for (locality, data_parallel_size_local, launched_here) in [
        (SameHost, None, None),
        (LoopbackTcp, None, None),
        (CrossHostTcp, None, Some(0)),
        (CrossHostTcp, Some(2), Some(2)),
        (SameHost, Some(2), Some(2)),
    ] {
        assert_eq!(
            ranks_launched_here(locality, data_parallel_size_local),
            launched_here,
            "{locality:?} {data_parallel_size_local:?}"
        );
    }
}

#[test]
fn the_request_line_spells_the_python_servicers_words() {
    let mut req = generate_request("r-1", true, Vec::new());
    assert_eq!(
        generate::request_line(&req),
        "Generate request r-1: input_type=tokenized, stream=True, preprocessed_mm=False, \
         media_refs=0, dp_rank=None"
    );
    req.stream = false;
    req.data_parallel_rank = Some(1);
    req.media_refs = Some(vllm::MediaRefs {
        items: vec![
            vllm::MediaRef {
                modality: common::Modality::Image as i32,
                url: "https://example.test/a.jpg".to_string(),
                ..Default::default()
            },
            vllm::MediaRef {
                modality: common::Modality::Video as i32,
                url: "https://example.test/b.mp4".to_string(),
                ..Default::default()
            },
        ],
    });
    assert_eq!(
        generate::request_line(&req),
        "Generate request r-1: input_type=tokenized, stream=False, preprocessed_mm=False, \
         media_refs=2, dp_rank=1"
    );
    req.media_refs = None;
    req.mm_inputs = Some(vllm::MultimodalInputs {
        mm_hashes: vec!["h1".to_string()],
        ..Default::default()
    });
    assert!(generate::request_line(&req).contains("preprocessed_mm=False, media_refs=0"));
    req.extra_mm_inputs = vec![vllm::MultimodalInputs {
        model_specific_tensors: [(
            "image_grid_thw".to_string(),
            vllm::TensorData {
                shape: vec![1, 3],
                dtype: "int64".to_string(),
                ..Default::default()
            },
        )]
        .into_iter()
        .collect(),
        ..Default::default()
    }];
    assert!(generate::request_line(&req).contains("preprocessed_mm=True, media_refs=0"));
    req.input = Some(vllm::generate_request::Input::Text("hello".to_string()));
    assert!(generate::request_line(&req).starts_with("Generate request r-1: input_type=text,"));
    req.input = None;
    assert!(generate::request_line(&req).starts_with("Generate request r-1: input_type=None,"));
}

#[test]
fn the_request_line_is_a_debug_event_under_its_own_target() {
    fn captured(level: tracing::Level) -> String {
        let buffer = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writer = Arc::clone(&buffer);
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(level)
            .with_ansi(false)
            .with_writer(move || LockedBuffer(Arc::clone(&writer)))
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            generate::log_request_line(&generate_request("r-dbg", true, Vec::new()));
        });
        let bytes = buffer.lock().unwrap_or_else(PoisonError::into_inner);
        String::from_utf8_lossy(&bytes).into_owned()
    }
    let at_debug = captured(tracing::Level::DEBUG);
    assert!(at_debug.contains("DEBUG"), "{at_debug}");
    assert!(
        at_debug.contains(generate::REQUEST_LINE_TARGET),
        "{at_debug}"
    );
    assert!(
        at_debug.contains(
            "Generate request r-dbg: input_type=tokenized, stream=True, preprocessed_mm=False, \
             media_refs=0, dp_rank=None"
        ),
        "{at_debug}"
    );
    assert_eq!(captured(tracing::Level::INFO), "");
}

struct LockedBuffer(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LockedBuffer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

async fn recv_add(engine: &mut MockEngineInput) -> Box<EngineCoreRequest> {
    match engine.recv().await.expect("inbound") {
        EngineInbound::Add(request) => request,
        other => panic!("expected Add, got {other:?}"),
    }
}

async fn recv_abort(engine: &mut MockEngineInput) -> Vec<String> {
    match engine.recv().await.expect("inbound") {
        EngineInbound::Abort(ids) => ids,
        other => panic!("expected Abort, got {other:?}"),
    }
}

async fn answer_supported_tasks(
    engine_in: &mut MockEngineInput,
    engine_out: &mut MockEngineOutput,
    tasks: &[&str],
) {
    let call = match engine_in.recv().await.expect("inbound") {
        EngineInbound::Utility(call) => call,
        other => panic!("expected the supported-tasks call, got {other:?}"),
    };
    assert_eq!(call.method, "get_supported_tasks");
    let tasks = tasks.iter().map(|task| OpaqueValue::from(*task)).collect();
    engine_out
        .send_utility_reply(0, call.call_id, Ok(OpaqueValue::Array(tasks)))
        .await
        .expect("reply");
}

async fn assert_engine_idle(engine_in: &mut MockEngineInput) {
    assert!(
        tokio::time::timeout(Duration::from_millis(200), engine_in.recv())
            .await
            .is_err(),
        "nothing should have reached the engine"
    );
}

fn chunk_tokens(response: vllm::GenerateResponse) -> Vec<u32> {
    match response.response {
        Some(vllm::generate_response::Response::Chunk(chunk)) => chunk.token_ids,
        other => panic!("expected chunk, got {other:?}"),
    }
}

fn complete(response: vllm::GenerateResponse) -> vllm::GenerateComplete {
    match response.response {
        Some(vllm::generate_response::Response::Complete(complete)) => complete,
        other => panic!("expected complete, got {other:?}"),
    }
}

#[test]
fn start_rejects_malformed_config() {
    let dir = tempfile::tempdir().unwrap();
    let good = config(dir.path(), "tcp://127.0.0.1:29999", model_info());
    let with = |edit: fn(&mut ServicerConfig)| {
        let mut config = good.clone();
        edit(&mut config.servicer);
        config
    };
    let bad_ipc = with(|servicer| servicer.ipc_base_url = "/tmp/not-ipc".to_string());
    let bad_handshake = with(|servicer| {
        servicer.handshake_address = "udp://127.0.0.1:1".to_string();
    });
    let no_engines = with(|servicer| servicer.engine_count = 0);
    let zero_timeout = with(|servicer| servicer.engine_startup_timeout = Duration::ZERO);
    let zero_ceiling = with(|servicer| {
        servicer.engine_startup_ceiling = Some(Duration::ZERO);
    });
    let no_model = VllmServicerConfig {
        model: VllmModelInfo::default(),
        ..good
    };
    for config in [
        bad_ipc,
        bad_handshake,
        no_engines,
        zero_timeout,
        zero_ceiling,
        no_model,
    ] {
        assert!(matches!(
            VllmServicerServer::start(config),
            Err(ServicerError::InvalidConfig(_))
        ));
    }
}

/// The gRPC listener is up before the engine is; health says so until the
/// handshake lands, and flips back to NOT_SERVING on drain.
#[tokio::test]
async fn health_gates_on_the_engine_link_and_the_drain_flag() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let server = VllmServicerServer::start(config(dir.path(), &handshake, model_info()))
        .expect("servicer starts");
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let mut health = HealthClient::new(grpc_channel(server.address()).await);

    let before = client
        .health_check(vllm::HealthCheckRequest::default())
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
    assert!(!server.engine_ready());

    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_response())
        .await
        .expect("mock engine handshake");
    wait_until(|| server.engine_ready()).await;
    assert!(server.state.trace.get().is_none());
    let (mut engine_in, mut engine_out) = engine.split();

    let (after, ()) = tokio::join!(
        client.health_check(vllm::HealthCheckRequest::default()),
        answer_probe(&mut engine_in, &mut engine_out),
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
    let unknown = health
        .check(HealthCheckRequest {
            service: "other.Service".to_string(),
        })
        .await
        .unwrap_err();
    assert_eq!(unknown.code(), Code::NotFound);

    server.set_ready(false);
    let held = client
        .health_check(vllm::HealthCheckRequest::default())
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
        client.health_check(vllm::HealthCheckRequest::default()),
        answer_probe(&mut engine_in, &mut engine_out),
    );
    assert!(released.unwrap().into_inner().healthy);

    server.set_serving(false);
    let draining = client
        .health_check(vllm::HealthCheckRequest::default())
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
    assert!(!server.running());
}

async fn answer_probe(engine_in: &mut MockEngineInput, engine_out: &mut MockEngineOutput) {
    let probe = recv_add(engine_in).await;
    assert!(probe.request_id.starts_with("HEALTH_CHECK_"), "{probe:?}");
    engine_out
        .send_outputs(&batch(
            &probe.request_id,
            vec![7],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .expect("probe output");
}

#[tokio::test]
async fn health_check_with_times_out_a_wedged_idle_engine_and_aborts_probe() {
    let mut h = harness(model_info(), None).await;
    let started = Instant::now();
    let (frozen, probe) = tokio::join!(
        info::health_check_with(&h.server.state, Duration::from_secs(1)),
        recv_add(&mut h.engine_in),
    );
    assert!(!frozen.healthy);
    assert_eq!(frozen.message, "Health check timeout after 1s");
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert!(probe.request_id.starts_with("HEALTH_CHECK_"));
    assert_eq!(
        recv_abort(&mut h.engine_in).bounded().await,
        vec![probe.request_id]
    );

    let (cancelled, cancelled_id) = tokio::join!(
        info::health_check_with(&h.server.state, Duration::from_secs(5)),
        async {
            let probe = recv_add(&mut h.engine_in).await;
            h.server.state.shared.registry.cancel_all().expect("cancel");
            probe.request_id
        },
    );
    assert!(!cancelled.healthy);
    assert_eq!(cancelled.message, "Health check probe failed");
    assert_eq!(
        recv_abort(&mut h.engine_in).bounded().await,
        vec![cancelled_id]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut emb = harness(pooling_model_info(), None).await;
    let (emb_frozen, emb_probe) = tokio::join!(
        info::health_check_with(&emb.server.state, Duration::from_secs(1)),
        async {
            answer_supported_tasks(&mut emb.engine_in, &mut emb.engine_out, &["embed"]).await;
            recv_add(&mut emb.engine_in).await
        },
    );
    assert!(!emb_frozen.healthy, "{}", emb_frozen.message);
    assert_eq!(emb_frozen.message, "Health check timeout after 1s");
    assert_eq!(
        recv_abort(&mut emb.engine_in).bounded().await,
        vec![emb_probe.request_id]
    );
    emb.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut err_emb = harness(pooling_model_info(), None).await;
    let (emb_failed, ()) = tokio::join!(
        info::health_check_with(&err_emb.server.state, Duration::from_secs(5)),
        async {
            let call = match err_emb.engine_in.recv().await.expect("inbound") {
                EngineInbound::Utility(call) => call,
                other => panic!("expected the supported-tasks call, got {other:?}"),
            };
            assert_eq!(call.method, "get_supported_tasks");
            err_emb
                .engine_out
                .send_utility_reply(0, call.call_id, Err("runner wedged".to_string()))
                .await
                .expect("utility error reply");
        },
    );
    assert!(!emb_failed.healthy, "{}", emb_failed.message);
    assert_eq!(emb_failed.message, "Health check probe failed");
    err_emb
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
}

#[tokio::test]
async fn health_check_reports_draining_if_drain_begins_mid_probe() {
    let mut h = harness(model_info(), None).await;
    let (client, server, engine_in, engine_out) = (
        &mut h.client,
        &h.server,
        &mut h.engine_in,
        &mut h.engine_out,
    );
    let (answer, ()) = tokio::join!(
        client.health_check(vllm::HealthCheckRequest::default()),
        async {
            let probe = recv_add(engine_in).await;
            server.set_serving(false);
            engine_out
                .send_outputs(&batch(
                    &probe.request_id,
                    vec![7],
                    Some(EngineCoreFinishReason::Length),
                    None,
                ))
                .await
                .expect("probe output");
        },
    );
    let answer = answer.expect("health check").into_inner();
    assert!(!answer.healthy, "{}", answer.message);
    assert_eq!(answer.message, "Draining");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn health_check_uses_state_health_probe_timeout() {
    if std::env::var(HEALTH_CHECK_TIMEOUT_ENV).as_deref() != Ok("1") {
        let this = std::env::current_exe().expect("this executable");
        let child = std::process::Command::new(this)
            .args([
                "--exact",
                "vllm::tests::health_check_uses_state_health_probe_timeout",
            ])
            .env(HEALTH_CHECK_TIMEOUT_ENV, "1")
            .output()
            .expect("the run with VLLM_HEALTH_CHECK_TIMEOUT=1");
        let said = String::from_utf8_lossy(&child.stdout);
        let stderr = String::from_utf8_lossy(&child.stderr);
        assert!(
            child.status.success() && said.contains("1 passed"),
            "stdout:\n{said}\nstderr:\n{stderr}"
        );
        return;
    }

    let mut h = harness(model_info(), None).await;
    assert_eq!(HEALTH_CHECK_TIMEOUT_ENV, "VLLM_HEALTH_CHECK_TIMEOUT");
    assert_eq!(h.server.state.health_probe_timeout, Duration::from_secs(1));
    let started = Instant::now();
    let (frozen, probe) = tokio::join!(
        tokio::time::timeout(
            Duration::from_secs(4),
            h.client.health_check(vllm::HealthCheckRequest::default()),
        ),
        recv_add(&mut h.engine_in),
    );
    let frozen = frozen
        .expect("HealthCheck RPC must honor VLLM_HEALTH_CHECK_TIMEOUT=1")
        .expect("health check rpc")
        .into_inner();
    assert!(!frozen.healthy, "{}", frozen.message);
    assert_eq!(frozen.message, "Health check timeout after 1s");
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!(
        recv_abort(&mut h.engine_in).bounded().await,
        vec![probe.request_id]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn wedged_non_pd_vllm_health_check_times_out_and_aborts_probe() {
    let mut h = harness(model_info(), None).await;
    let mut call = Box::pin(h.client.health_check(vllm::HealthCheckRequest::default()));
    let probe = tokio::select! {
        res = &mut call => panic!("wedged idle worker must not pass health check: {res:?}"),
        probe = tokio::time::timeout(Duration::from_secs(5), recv_add(&mut h.engine_in)) => {
            probe.expect("probe reached the engine")
        }
    };
    assert!(probe.request_id.starts_with("HEALTH_CHECK_"), "{probe:?}");
    assert_eq!(probe.prompt_token_ids, Some(vec![0]));
    let params = probe.sampling_params.as_ref().expect("sampling params");
    assert_eq!(params.max_tokens, 1);
    assert!(params.temperature.abs() < f32::EPSILON);
    drop(call);
    assert_eq!(
        recv_abort(&mut h.engine_in).bounded().await,
        vec![probe.request_id]
    );
    wait_until(|| h.server.state.shared.registry.len() == 0).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn healthy_idle_and_busy_vllm_health_check_passes_without_counting_load_or_metrics() {
    use engine_zmq_client::protocol::vllm::output::{EngineCoreEvent, EngineCoreEventType};

    let mut h = metrics_harness(model_info(), None).await;
    let state = Arc::clone(&h.server.state);
    let mut info_client = h.client.clone();
    let (client, engine_in, engine_out) = (&mut h.client, &mut h.engine_in, &mut h.engine_out);
    let (answer, probed) = tokio::join!(
        client.health_check(vllm::HealthCheckRequest::default()),
        tokio::time::timeout(Duration::from_secs(2), async {
            let probe = recv_add(engine_in).await;
            assert_eq!(
                state.shared.registry.active(),
                0,
                "a probe in flight is not an active request"
            );
            let server_info = info_client
                .get_server_info(vllm::GetServerInfoRequest::default())
                .await
                .expect("get_server_info while probe is pending")
                .into_inner();
            assert_eq!(
                server_info.active_requests, 0,
                "GetServerInfo must not count an in-flight health probe"
            );
            engine_out
                .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                    engine_index: 0,
                    timestamp: 10.5,
                    outputs: vec![EngineCoreOutput {
                        request_id: probe.request_id.clone().into(),
                        new_token_ids: vec![7],
                        finish_reason: Some(EngineCoreFinishReason::Length),
                        events: Some(vec![EngineCoreEvent {
                            r#type: EngineCoreEventType::Scheduled,
                            timestamp: 10.0,
                        }]),
                        prefill_stats: Some(PrefillStats {
                            num_prompt_tokens: 1,
                            num_cached_tokens: 0,
                            num_computed_tokens: 1,
                            ..Default::default()
                        }),
                        ..Default::default()
                    }],
                    finished_requests: Some(BTreeSet::from([probe.request_id])),
                    ..Default::default()
                }))
                .await
                .unwrap();
        }),
    );
    probed.expect("probe reached the engine");
    let answer = answer.expect("health check").into_inner();
    assert!(answer.healthy, "{}", answer.message);
    assert_eq!(answer.message, "Health check passed");

    let loads = &h.server.state.shared.loads;
    assert_eq!((loads.pending(), loads.prefill_samples(0)), (0, 0));
    let estimate = loads.estimate(0, 0);
    assert_eq!(
        (estimate.cache_hit_rate, estimate.gen_throughput),
        (0.0, 0.0)
    );
    let metrics = &h.server.state.shared.metrics;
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

    tokio::time::sleep(Duration::from_millis(5)).await;
    let (client, engine_in, engine_out) = (&mut h.client, &mut h.engine_in, &mut h.engine_out);
    let (busy, second_id) = tokio::join!(
        client.health_check(vllm::HealthCheckRequest::default()),
        tokio::time::timeout(Duration::from_secs(2), async {
            let second = recv_add(engine_in).await;
            assert!(second.request_id.starts_with("HEALTH_CHECK_"));
            engine_out
                .send_outputs(&batch(
                    "other",
                    vec![9],
                    Some(EngineCoreFinishReason::Stop),
                    None,
                ))
                .await
                .unwrap();
            second.request_id
        }),
    );
    let second_id = second_id.expect("second probe reached the engine");
    let busy = busy.expect("busy health check").into_inner();
    assert!(busy.healthy, "{}", busy.message);
    assert_eq!(busy.message, "Health check passed");
    assert_eq!(
        recv_abort(&mut h.engine_in).bounded().await,
        vec![second_id]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn embedding_vllm_health_check_probes_with_uncounted_embed_request() {
    let mut h = harness(pooling_model_info(), None).await;
    let state = Arc::clone(&h.server.state);
    let (client, engine_in, engine_out) = (&mut h.client, &mut h.engine_in, &mut h.engine_out);
    let (answer, probed) = tokio::join!(
        client.health_check(vllm::HealthCheckRequest::default()),
        tokio::time::timeout(Duration::from_secs(2), async {
            answer_supported_tasks(engine_in, engine_out, &["embed"]).await;
            let probe = recv_add(engine_in).await;
            assert_eq!(
                state.shared.registry.active(),
                0,
                "an embed probe in flight is not an active request"
            );
            assert!(probe.request_id.starts_with("HEALTH_CHECK_"));
            assert_eq!(probe.prompt_token_ids, Some(vec![0]));
            assert_eq!(probe.pooling_params, Some(PoolingParams::embed()));
            engine_out
                .send_outputs(&pooled_batch(&probe.request_id, vec![0.5]))
                .await
                .unwrap();
        }),
    );
    probed.expect("embed probe reached the engine");
    let answer = answer.expect("embed health check").into_inner();
    assert!(answer.healthy, "{}", answer.message);
    assert_eq!(answer.message, "Health check passed");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn disaggregated_vllm_roles_answer_health_without_a_probe() {
    for (kv_role, kv_connector, runs_mooncake, ec_role) in [
        ("kv_producer", "", false, ""),
        ("kv_consumer", "", false, ""),
        ("kv_both", "NixlConnector", false, ""),
        ("kv_both", "MooncakeConnector", true, ""),
        ("kv_both", "MoRIIOConnector", false, ""),
        ("kv_both", "MultiConnector", true, ""),
        ("", "", false, "ec_producer"),
    ] {
        let mut model = model_info();
        model.kv_role = kv_role.to_string();
        model.kv_connector = kv_connector.to_string();
        model.runs_mooncake = runs_mooncake;
        model.ec_role = ec_role.to_string();
        let mut h = harness(model, None).await;
        let shallow = tokio::select! {
            res = h.client.health_check(vllm::HealthCheckRequest::default()) => {
                res.expect("shallow health check").into_inner()
            }
            inbound = h.engine_in.recv() => {
                panic!(
                    "disaggregated worker ({kv_role:?}, {kv_connector:?}, \
                     runs_mooncake={runs_mooncake}, {ec_role:?}) must not receive a probe: \
                     {inbound:?}"
                );
            }
        };
        assert!(
            shallow.healthy,
            "{kv_role:?} {kv_connector:?} runs_mooncake={runs_mooncake} {ec_role:?}"
        );
        assert_eq!(
            shallow.message, "Health check passed (disaggregation worker; shallow probe)",
            "{kv_role:?} {kv_connector:?} runs_mooncake={runs_mooncake} {ec_role:?}"
        );
        assert_engine_idle(&mut h.engine_in).await;
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn kv_both_offload_connectors_run_active_health_probe() {
    for kv_connector in [
        "LMCacheConnectorV1",
        "OffloadingConnector",
        "MultiConnector",
    ] {
        let mut model = model_info();
        model.kv_role = "kv_both".to_string();
        model.kv_connector = kv_connector.to_string();
        let mut h = harness(model, None).await;
        let (client, engine_in, engine_out) = (&mut h.client, &mut h.engine_in, &mut h.engine_out);
        let (answer, probed) = tokio::join!(
            client.health_check(vllm::HealthCheckRequest::default()),
            tokio::time::timeout(Duration::from_secs(2), answer_probe(engine_in, engine_out)),
        );
        probed.expect("offload kv_both worker must send an active health probe");
        let answer = answer.expect("health check").into_inner();
        assert!(answer.healthy, "{kv_connector}: {}", answer.message);
        assert_eq!(answer.message, "Health check passed", "{kv_connector}");
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn streams_chunks_then_a_cumulative_complete() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();

    assert_eq!(h.server.active_requests(), 1);
    h.server.set_serving(false);
    let request = recv_add(&mut h.engine_in).await;
    assert_eq!(request.request_id, "r1");
    assert_eq!(request.prompt_token_ids, Some(vec![1, 2, 3]));
    assert_eq!(request.sampling_params.as_ref().unwrap().max_tokens, 8);
    let stats = SchedulerStats {
        num_running_reqs: 1,
        num_waiting_reqs: 2,
        kv_cache_usage: 0.25,
        ..Default::default()
    };
    h.engine_out
        .send_outputs(&batch("r1", vec![10], None, Some(stats)))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![10]
    );

    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.dp_rank_count, 1);
    assert_eq!(loads.loads.len(), 1);
    assert_eq!(loads.loads[0].num_running_reqs, 1);
    assert_eq!(loads.loads[0].num_waiting_reqs, 2);
    assert_eq!(loads.loads[0].num_total_reqs, 3);
    assert!((loads.loads[0].token_usage - 0.25).abs() < 1e-9);
    assert_eq!(
        loads.loads[0].max_running_requests,
        i32::try_from(ready_response().max_num_seqs).unwrap()
    );

    h.engine_out
        .send_outputs(&batch(
            "r1",
            vec![11],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![11]
    );
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.output_ids, vec![10, 11]);
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.completion_tokens, 2);
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(h.server.active_requests(), 0);
}

#[tokio::test]
async fn a_stream_interval_gathers_tokens_and_every_end_delivers_the_held_ones() {
    let model = VllmModelInfo {
        stream_interval: 3,
        ..model_info()
    };
    let mut h = metrics_harness(model, Some(Arc::new(MockTokenizer::new()))).await;
    let stop = vec!["Hello world".to_string()];
    for (finish_reason, stop, outputs, pieces) in [
        (
            "length",
            Vec::new(),
            vec![vec![10], vec![11], vec![12, 13], vec![14], vec![15]],
            vec![vec![10], vec![11, 12, 13], vec![14, 15]],
        ),
        ("stop", stop, vec![vec![1], vec![2]], vec![vec![1], vec![2]]),
        (
            "abort",
            Vec::new(),
            vec![vec![10], vec![11]],
            vec![vec![10], vec![11]],
        ),
    ] {
        let id = finish_reason;
        let request = generate_request(id, true, stop);
        let mut stream = h.client.generate(request).await.unwrap().into_inner();
        recv_add(&mut h.engine_in).await;
        let last = outputs.len() - 1;
        for (at, tokens) in outputs.into_iter().enumerate() {
            let finish = (id == "length" && at == last).then_some(EngineCoreFinishReason::Length);
            let output = batch(id, tokens, finish, None);
            h.engine_out.send_outputs(&output).await.unwrap();
        }
        if id == "abort" {
            // One sample per engine output after a request's first, the held one included.
            let samples = "smg_servicer_inter_token_latency_seconds_count";
            wait_until(|| sample(&scrape(&h.server), samples, "") == 6.0).await;
            let request_ids = vec![id.to_string()];
            let abort = vllm::AbortRequest { request_ids };
            h.client.abort(abort).await.expect("abort");
        }
        for piece in &pieces {
            let sent = stream.message().bounded().await.unwrap().unwrap();
            assert_eq!(chunk_tokens(sent), *piece, "{id}");
        }
        let done = complete(stream.message().bounded().await.unwrap().unwrap());
        assert_eq!(done.finish_reason, finish_reason);
        assert_eq!(done.output_ids, pieces.concat());
        assert!(stream.message().bounded().await.unwrap().is_none());
        if id != "length" {
            assert_eq!(recv_abort(&mut h.engine_in).await, vec![id.to_string()]);
        }
    }
}

#[tokio::test]
async fn non_streaming_yields_only_the_complete() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r2", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    h.engine_out
        .send_outputs(&batch("r2", vec![10], None, None))
        .await
        .unwrap();
    h.engine_out
        .send_outputs(&batch(
            "r2",
            vec![11],
            Some(EngineCoreFinishReason::Stop),
            None,
        ))
        .await
        .unwrap();
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.output_ids, vec![10, 11]);
    assert_eq!(done.finish_reason, "stop");
    assert!(stream.message().bounded().await.unwrap().is_none());
}

#[tokio::test]
async fn string_stops_are_matched_by_the_servicer() {
    use opentelemetry::KeyValue;

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let exporter = Trace::capture(&h.server.state.trace);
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
    let sampling = request.sampling_params.as_ref().unwrap();
    assert_eq!(sampling.eos_token_id, Some(999));
    assert!(sampling.all_stop_token_ids.contains(&999));
    h.engine_out
        .send_outputs(&batch("r3", vec![1], None, None))
        .await
        .unwrap();
    h.engine_out
        .send_outputs(&batch("r3", vec![2], None, None))
        .await
        .unwrap();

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
        Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
            "Hello world".to_string()
        ))
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r3".to_string()]);

    let mut spans = exporter.get_finished_spans().unwrap();
    spans.retain(|span| span.name == "llm_request");
    assert_eq!(spans.len(), 1);
    let attrs = &spans[0].attributes;
    assert!(attrs.contains(&KeyValue::new("gen_ai.request.id", "r3")));
    assert!(attrs.contains(&KeyValue::new("gen_ai.usage.completion_tokens", 2_i64)));
}

#[tokio::test]
async fn four_choices_share_one_build_of_their_string_stops() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let stops = vec!["test token".to_string()];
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
    h.engine_out
        .send_outputs(&batch("r8-1", vec![1], None, None))
        .await
        .unwrap();
    h.engine_out
        .send_outputs(&batch("r8-1", vec![2], None, None))
        .await
        .unwrap();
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
        Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
            "Hello world".to_string()
        ))
    );

    h.engine_out
        .send_outputs(&batch(
            "r8-0",
            vec![30],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .unwrap();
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
}

#[tokio::test]
async fn an_engine_finish_on_the_matching_tick_keeps_the_engine_complete() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    for (id, streaming) in [("r3c", true), ("r3d", false)] {
        let mut stream = h
            .client
            .generate(generate_request(id, streaming, vec!["world".to_string()]))
            .await
            .expect("generate")
            .into_inner();
        let request = recv_add(&mut h.engine_in).await;
        let sampling = request.sampling_params.as_ref().unwrap();
        assert!(
            sampling.stop_token_ids.contains(&2),
            "{:?}",
            sampling.stop_token_ids
        );
        h.engine_out
            .send_outputs(&batch(id, vec![1], None, None))
            .await
            .unwrap();
        let mut finish = batch(id, vec![2], Some(EngineCoreFinishReason::Stop), None);
        if let EngineCoreOutputs::RequestBatch(batch) = &mut finish {
            batch.outputs[0].stop_reason = Some(StopReason::TokenId(2));
        }
        h.engine_out.send_outputs(&finish).await.unwrap();

        if streaming {
            assert_eq!(
                chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
                vec![1]
            );
            assert_eq!(
                chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
                vec![2]
            );
        }
        let done = complete(stream.message().bounded().await.unwrap().unwrap());
        assert_eq!(done.output_ids, vec![1, 2], "streaming={streaming}");
        assert_eq!(done.finish_reason, "stop");
        assert_eq!(done.completion_tokens, 2);
        assert_eq!(
            done.matched_stop,
            Some(vllm::generate_complete::MatchedStop::MatchedTokenId(2))
        );
        assert!(stream.message().bounded().await.unwrap().is_none());
    }
}

#[tokio::test]
async fn a_grammar_the_engine_fails_to_compile_is_a_refused_constraint() {
    let mut h = harness(model_info(), None).await;
    let compile = "Invalid structured outputs: [22:43:56] json_schema_converter.cc:4944: Invalid \
                   range: minimum greater than maximum";
    let refused = "Invalid structured outputs: the grammar failed to compile: [22:43:56] \
                   json_schema_converter.cc:4944: Invalid range: minimum greater than maximum";
    let backend = "Structured output processing only supports one backend per engine. The engine \
                   is already using 'xgrammar'";
    let engine_error = "engine finished the request with an error (see engine logs)";
    for (id, code, message, retryable, expected) in [
        (
            "g1",
            "validation_error",
            compile,
            false,
            (Code::InvalidArgument, true, refused),
        ),
        (
            "g2",
            "validation_error",
            "Invalid structured outputs: /project/cpp/json_schema_converter.cc:4944: Invalid range",
            false,
            (
                Code::InvalidArgument,
                true,
                "Invalid structured outputs: the grammar failed to compile: <path>:4944: Invalid range",
            ),
        ),
        (
            "b1",
            "validation_error",
            backend,
            false,
            (Code::InvalidArgument, false, backend),
        ),
        (
            "p1",
            "engine_paused",
            "Generation is paused.",
            true,
            (Code::Internal, false, engine_error),
        ),
    ] {
        let mut stream = h
            .client
            .generate(generate_request(id, true, Vec::new()))
            .await
            .expect("generate")
            .into_inner();
        recv_add(&mut h.engine_in).await;
        h.engine_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                outputs: vec![EngineCoreOutput {
                    request_id: id.into(),
                    finish_reason: Some(EngineCoreFinishReason::Error),
                    error: Some(Box::new(
                        serde_json::from_value::<RequestError>(serde_json::json!({
                            "code": code,
                            "message": message,
                            "retryable": retryable,
                        }))
                        .unwrap(),
                    )),
                    ..Default::default()
                }],
                finished_requests: Some(BTreeSet::from([id.to_string()])),
                ..Default::default()
            }))
            .await
            .unwrap();
        let status = stream.message().bounded().await.expect_err(id);
        let (code, refused, message) = expected;
        assert_eq!(status.code(), code, "{id}: {status:?}");
        assert_eq!(
            smg_grpc_client::is_constraint_refusal(&status),
            refused,
            "{id}"
        );
        assert_eq!(status.message(), message, "{id}");
    }
    h.server.stop(Duration::from_secs(5)).unwrap();
}

#[tokio::test]
async fn string_stops_without_a_tokenizer_are_refused() {
    let mut h = harness(model_info(), None).await;
    let status = h
        .client
        .generate(generate_request(
            "r3b",
            true,
            vec!["Hello world".to_string()],
        ))
        .await
        .expect_err("no tokenizer");
    assert_eq!(status.code(), Code::FailedPrecondition);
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
    h.engine_out
        .send_outputs(&batch("r4", vec![10], None, None))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![10]
    );

    h.client
        .abort(vllm::AbortRequest {
            request_ids: vec!["r4".to_string()],
        })
        .await
        .expect("abort");
    let aborted = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(aborted.finish_reason, "abort");
    assert_eq!(aborted.output_ids, vec![10]);
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r4".to_string()]);
    h.client
        .abort(vllm::AbortRequest {
            request_ids: vec!["r4".to_string(), "never".to_string()],
        })
        .await
        .expect("abort of unknown ids");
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
    h.engine_out
        .send_outputs(&batch("r7-1", vec![21], None, None))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![21]
    );

    h.client
        .abort(vllm::AbortRequest {
            request_ids: vec!["r7".to_string()],
        })
        .await
        .expect("abort");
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
}

#[tokio::test]
async fn kv_transfer_params_pass_through_both_ways() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("pd1", false, Vec::new());
    request.kv_transfer_params_json = Some(r#"{"do_remote_decode":true}"#.to_string());
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    let extra = engine_request
        .sampling_params
        .as_ref()
        .and_then(|sp| sp.extra_args.as_ref())
        .expect("extra_args carry the connector params");
    assert_eq!(
        extra.get("kv_transfer_params"),
        Some(&serde_json::json!({"do_remote_decode": true}))
    );

    let mut outputs = batch("pd1", vec![7], Some(EngineCoreFinishReason::Length), None);
    if let EngineCoreOutputs::RequestBatch(batch) = &mut outputs {
        batch.outputs[0].kv_transfer_params = Some(Box::new(serde_json::json!({
            "do_remote_prefill": true,
            "remote_block_ids": [1, 2],
            "remote_engine_id": "eng-a",
            "remote_host": "10.0.0.1",
            "remote_port": 5600,
        })));
    }
    h.engine_out.send_outputs(&outputs).await.unwrap();
    let finished = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(finished.finish_reason, "length");
    let returned: serde_json::Value = serde_json::from_str(
        finished
            .kv_transfer_params_json
            .as_deref()
            .expect("json params"),
    )
    .unwrap();
    assert_eq!(returned["remote_engine_id"], "eng-a");
    assert_eq!(returned["remote_block_ids"], serde_json::json!([1, 2]));
    let legacy = finished.kv_transfer_params.expect("legacy mirror");
    assert_eq!(legacy.remote_host, "10.0.0.1");
    assert_eq!(legacy.remote_port, 5600);
    assert!(stream.message().bounded().await.unwrap().is_none());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn trace_context_metadata_reaches_the_engine_request() {
    use engine_zmq_client::protocol::vllm::output::{EngineCoreEvent, EngineCoreEventType};
    use opentelemetry::{trace::SpanId, Value};

    async fn finish(engine: &mut MockEngineOutput, id: &str) {
        let event = |r#type, timestamp| EngineCoreEvent { r#type, timestamp };
        let mut first = batch(id, vec![7], None, None).into_request_batch().unwrap();
        first.timestamp = 7.0;
        first.outputs[0].events = Some(vec![
            event(EngineCoreEventType::Queued, 1.0),
            event(EngineCoreEventType::Scheduled, 3.0),
        ]);
        engine.send_outputs(&first.into()).await.unwrap();

        let mut last = batch(id, vec![8], Some(EngineCoreFinishReason::Length), None)
            .into_request_batch()
            .unwrap();
        last.timestamp = 10.0;
        engine.send_outputs(&last.into()).await.unwrap();
    }

    const TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let mut h = harness(model_info(), None).await;
    let exporter = Trace::capture(&h.server.state.trace);
    let mut request = tonic::Request::new(generate_request("tr1", false, Vec::new()));
    request
        .metadata_mut()
        .insert("traceparent", TRACEPARENT.parse().unwrap());
    request
        .metadata_mut()
        .insert("tracestate", "vendor=a".parse().unwrap());
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    assert_eq!(
        engine_request.trace_headers,
        Some(BTreeMap::from([
            ("traceparent".to_string(), TRACEPARENT.to_string()),
            ("tracestate".to_string(), "vendor=a".to_string()),
        ]))
    );
    finish(&mut h.engine_out, "tr1").await;
    assert_eq!(
        complete(stream.message().bounded().await.unwrap().unwrap()).finish_reason,
        "length"
    );
    assert!(stream.message().bounded().await.unwrap().is_none());

    let mut stream = h
        .client
        .generate(generate_request("tr2", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.trace_headers, None);
    finish(&mut h.engine_out, "tr2").await;
    assert!(stream.message().bounded().await.unwrap().is_some());
    assert!(stream.message().bounded().await.unwrap().is_none());

    let spans = exporter.get_finished_spans().unwrap();
    assert_eq!(spans.len(), 2);
    let trace_id = spans[0].span_context.trace_id();
    let parent = spans[0].parent_span_id;
    let flags = spans[0].span_context.trace_flags();
    assert!(spans[0].parent_span_is_remote);
    assert_eq!(format!("00-{trace_id}-{parent}-{flags:02x}"), TRACEPARENT);
    assert_eq!(spans[1].parent_span_id, SpanId::INVALID);
    assert_ne!(spans[1].span_context.trace_id(), trace_id);
    for (span, id) in spans.iter().zip(["tr1", "tr2"]) {
        assert_eq!(span.name, "llm_request");
        let attrs = &span.attributes;
        let attr = |k: &str| &attrs.iter().find(|a| a.key.as_str() == k).expect(k).value;
        assert_eq!(attr("gen_ai.request.id").as_str(), id);
        assert_eq!(attr("gen_ai.usage.prompt_tokens"), &Value::I64(3));
        assert_eq!(attr("gen_ai.usage.completion_tokens"), &Value::I64(2));
        for (key, seconds) in [
            ("gen_ai.latency.time_in_queue", 2.0),
            ("gen_ai.latency.time_in_model_prefill", 4.0),
            ("gen_ai.latency.time_in_model_decode", 3.0),
            ("gen_ai.latency.time_in_model_inference", 7.0),
        ] {
            assert_eq!(attr(key), &Value::F64(seconds), "{key}");
        }
        let ttft = attr("gen_ai.latency.time_to_first_token");
        let e2e = attr("gen_ai.latency.e2e");
        assert!(matches!((ttft, e2e), (Value::F64(t), Value::F64(e)) if *t >= 0.0 && t <= e));
    }
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_refused_decode_side_notifies_the_engine() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("pd2", false, vec!["STOP".to_string()]);
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(status.code(), Code::FailedPrecondition);
    let notice = recv_add(&mut h.engine_in).await;
    assert_eq!(notice.request_id, "pd2");
    assert!(notice.abort_immediately);
    assert_eq!(notice.prompt_token_ids.as_deref(), Some(&[0][..]));
    let params = notice.sampling_params.expect("sampling params");
    assert_eq!(params.max_tokens, 1);
    assert_eq!(
        params.extra_args.expect("extra_args")["kv_transfer_params"]["remote_block_ids"],
        serde_json::json!([3])
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_duplicate_decode_side_sends_no_rejection_notice() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("pd3", true, Vec::new());
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[1]}"#.to_string());
    let stream = h
        .client
        .generate(request.clone())
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let status = h
        .client
        .generate(request.clone())
        .await
        .expect_err("duplicate id");
    assert_eq!(status.code(), Code::AlreadyExists);
    let salted = vllm::GenerateRequest {
        cache_salt: Some("mm:x".to_string()),
        ..request
    };
    let status = h.client.generate(salted).await.expect_err("duplicate id");
    assert_eq!(status.code(), Code::AlreadyExists);
    assert_engine_idle(&mut h.engine_in).await;
    drop(stream);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["pd3".to_string()]);
}

#[tokio::test]
#[cfg(target_os = "linux")]
async fn shm_media_serves_every_choice_of_a_fan_out() {
    let mut h = harness(model_info(), None).await;
    let name = format!(
        "smg-servicer-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    );
    let path = std::path::Path::new("/dev/shm").join(&name);
    let payload: Vec<u8> = (0..8).flat_map(|v| (v as f32).to_le_bytes()).collect();
    fs::write(&path, &payload).expect("write shm file");
    let mut request = generate_request("mm3", true, Vec::new());
    request.input = Some(vllm::generate_request::Input::Tokenized(
        vllm::TokenizedInput {
            original_text: String::new(),
            input_ids: vec![0; 9],
        },
    ));
    request.sampling_params.as_mut().unwrap().n = 2;
    request.mm_inputs = Some(vllm::MultimodalInputs {
        pixel_values: Some(vllm::TensorData {
            shape: vec![2, 4],
            dtype: "float32".to_string(),
            payload: Some(vllm::tensor_data::Payload::Shm(common::ShmHandle {
                name: name.clone(),
                offset: 0,
                nbytes: payload.len() as u64,
                owner_id: "smg:test".to_string(),
            })),
        }),
        mm_placeholders: vec![
            vllm::PlaceholderRange {
                offset: 1,
                length: 3,
            },
            vllm::PlaceholderRange {
                offset: 6,
                length: 3,
            },
        ],
        mm_hashes: vec!["h0".to_string(), "h1".to_string()],
        batched_keys: vec!["pixel_values".to_string()],
        modality: common::Modality::Image as i32,
        ..Default::default()
    });
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let mut ids = Vec::new();
    for _ in 0..2 {
        let engine_request = recv_add(&mut h.engine_in).await;
        let features = engine_request
            .mm_features
            .as_ref()
            .and_then(MmFeaturesPayload::typed)
            .expect("features on every choice");
        assert_eq!(features.len(), 2);
        assert_eq!(features[1].mm_position.offset, 6);
        ids.push(engine_request.request_id.clone());
    }
    ids.sort();
    assert_eq!(ids, vec!["mm3-0".to_string(), "mm3-1".to_string()]);
    assert!(!path.exists(), "the shm payload is read and unlinked once");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn media_refs_are_refused_and_extra_batches_translated() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("mm1", false, Vec::new());
    request.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status.message().contains("--mm-processor"),
        "{}",
        status.message()
    );
    assert_engine_idle(&mut h.engine_in).await;

    let mut request = generate_request("mm2", false, Vec::new());
    request.cache_salt = Some("tenant-a".to_string());
    request.mm_inputs = Some(vllm::MultimodalInputs {
        mm_hashes: vec!["h1".to_string(), "h2".to_string()],
        ..Default::default()
    });
    request.extra_mm_inputs = vec![vllm::MultimodalInputs::default()];
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    assert!(engine_request.mm_features.is_none());
    assert_eq!(
        engine_request.cache_salt.as_deref(),
        Some("mm:662beced721917156bf4b76f866d2c307d82dd3bcfa95262ec7104fa2ba0fa3f")
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_request_salt_reaches_the_engine_or_is_refused() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let salted = |id: &str, salt: &str| vllm::GenerateRequest {
        cache_salt: Some(salt.to_string()),
        ..generate_request(id, false, Vec::new())
    };

    let mut text = salted("text", "tenant-a");
    text.sampling_params.as_mut().expect("sampling params").n = 2;
    let _text = h.client.generate(text).await.expect("generate");
    for _ in 0..2 {
        let engine_request = recv_add(&mut h.engine_in).await;
        assert_eq!(engine_request.cache_salt.as_deref(), Some("tenant-a"));
    }

    let mut refs = salted("refs", "tenant-a");
    refs.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    let _refs = h.client.generate(refs).await.expect("generate");
    let frames = h.engine_in.recv_frames().await.expect("add frames");
    let engine_request: EngineCoreRequest = decode_msgpack(&frames[1]).expect("add payload");
    assert_eq!(engine_request.cache_salt.as_deref(), Some("tenant-a"));

    let mut bad = salted("bad", "mm:secret");
    bad.media_refs = Some(media_refs(&["https://example.com/y.png"]));
    let status = h.client.generate(bad).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(status.message().contains("cache_salt"), "{status}");
    assert!(!status.message().contains("secret"), "{status}");
    assert_eq!(processor.requests().len(), 1);
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn encoder_cache_transfer_parameters_are_refused_before_the_engine() {
    let mut h = harness(model_info(), None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest::default())
        .await
        .expect("server info")
        .into_inner();
    assert!(
        !info.supports_ec_transfer
            && info.ec_connector.is_empty()
            && info.ec_role.is_empty()
            && info.ec_zmq_addrs.is_empty(),
        "no encoder-cache capability is advertised: {info:?}"
    );
    for (id, params) in [
        (
            "ec-encode",
            r#"{"consumer_zmq":"tcp://10.0.0.2:5700","ec_items":[{"transfer_id":"t1"}]}"#,
        ),
        (
            "ec-prefill",
            r#"{"h1":{"peer_host":"10.0.0.1","peer_port":5600,"size_bytes":128}}"#,
        ),
        ("ec-encode-pull", "{}"),
    ] {
        let mut request = generate_request(id, false, Vec::new());
        request.ec_transfer_params_json = Some(params.to_string());
        let status = h.client.generate(request).await.expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument, "{id}");
        assert_eq!(
            status.message(),
            "ec_transfer_params_json sent but this worker runs no encoder-cache connector; \
             check this worker's supports_ec_transfer label",
            "{id}"
        );
    }
    assert_engine_idle(&mut h.engine_in).await;

    let mut request = generate_request("ec-empty", false, Vec::new());
    request.ec_transfer_params_json = Some(String::new());
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("an empty field is a plain request")
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "ec-empty");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn encoder_cache_transfer_parameters_pass_through_both_ways() {
    let mut h = harness(ec_model_info("ec_consumer"), None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest::default())
        .await
        .expect("server info")
        .into_inner();
    assert!(info.supports_ec_transfer, "{info:?}");
    assert_eq!(
        (info.ec_connector.as_str(), info.ec_role.as_str()),
        ("ECMooncakeConnector", "ec_consumer")
    );
    assert_eq!(info.ec_zmq_addrs, vec!["tcp://10.0.0.9:14579"]);
    for (id, params) in [
        (
            "ec-prefill",
            r#"{"h1":{"peer_host":"10.0.0.1","peer_port":5600,"size_bytes":128}}"#,
        ),
        ("ec-encode-pull", "{}"),
    ] {
        let mut request = generate_request(id, false, Vec::new());
        request.ec_transfer_params_json = Some(params.to_string());
        let mut stream = h
            .client
            .generate(request)
            .await
            .expect("admitted on an engine with a connector")
            .into_inner();
        let engine_request = recv_add(&mut h.engine_in).await;
        assert_eq!(engine_request.request_id, id);
        let extra = engine_request
            .sampling_params
            .as_ref()
            .and_then(|sp| sp.extra_args.as_ref())
            .expect("extra_args carry the connector params");
        let sent: serde_json::Value = serde_json::from_str(params).unwrap();
        assert_eq!(extra.get("ec_transfer_params"), Some(&sent), "{id}");
        assert!(extra.get("kv_transfer_params").is_none(), "{id}");

        let mut outputs = batch(id, vec![7], Some(EngineCoreFinishReason::Length), None);
        if let EngineCoreOutputs::RequestBatch(batch) = &mut outputs {
            batch.outputs[0].ec_transfer_params = Some(Box::new(serde_json::json!({
                "h1": {"peer_host": "10.0.0.2", "peer_port": 5700, "size_bytes": 128},
            })));
        }
        h.engine_out.send_outputs(&outputs).await.unwrap();
        let finished = complete(stream.message().bounded().await.unwrap().unwrap());
        assert_eq!(finished.finish_reason, "length", "{id}");
        let returned: serde_json::Value = serde_json::from_str(
            finished
                .ec_transfer_params_json
                .as_deref()
                .expect("json params"),
        )
        .unwrap();
        assert_eq!(returned["h1"]["peer_port"], 5700, "{id}");
        assert!(finished.kv_transfer_params_json.is_none(), "{id}");
        assert!(stream.message().bounded().await.unwrap().is_none());
    }
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn encoder_cache_consumer_needs_a_handle_for_every_pixel_less_item() {
    let mut h = harness(ec_cpu_model_info("ec_consumer"), None).await;
    let refused = [
        ("ec-c-empty", "{}"),
        (
            "ec-c-short",
            r#"{"h1":{"peer_host":"10.0.0.1","peer_port":5600}}"#,
        ),
        (
            "ec-c-no-port",
            r#"{"h1":{"peer_host":"10.0.0.1","peer_port":5600},"h2":{"peer_host":"10.0.0.1"}}"#,
        ),
    ];
    for (id, params) in refused {
        let mut request = generate_request(id, false, Vec::new());
        request.mm_inputs = Some(pixel_less_batch(&["h1", "h2"]));
        request.ec_transfer_params_json = Some(params.to_string());
        let status = h.client.generate(request).await.expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument, "{id}");
        assert!(
            status
                .message()
                .contains("not usable for every pixel-less media item"),
            "{id}: {}",
            status.message()
        );
    }
    assert_engine_idle(&mut h.engine_in).await;
    let mut request = generate_request("ec-c-ok", false, Vec::new());
    request.mm_inputs = Some(pixel_less_batch(&["h1", "h2"]));
    request.ec_transfer_params_json = Some(
        r#"{"h1":{"peer_host":"10.0.0.1","peer_port":5600},"h2":{"peer_host":"10.0.0.1","peer_port":5601}}"#
            .to_string(),
    );
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("covered handles go through")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    assert_eq!(engine_request.request_id, "ec-c-ok");
    assert!(
        engine_request.mm_features.is_none(),
        "a pixel-less request carries no features"
    );

    let mut request = generate_request("ec-c-grid", false, Vec::new());
    request.input = Some(vllm::generate_request::Input::Tokenized(
        vllm::TokenizedInput {
            original_text: String::new(),
            input_ids: vec![1; 9],
        },
    ));
    request.mm_inputs = Some(grid_only_batch(&["h1", "h2"]));
    request.ec_transfer_params_json = Some(
        r#"{"h1":{"peer_host":"10.0.0.1","peer_port":5600},"h2":{"peer_host":"10.0.0.1","peer_port":5601}}"#
            .to_string(),
    );
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("a grid-only batch on an encoder-cache request goes through")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    assert_eq!(engine_request.request_id, "ec-c-grid");
    assert!(
        engine_request.mm_features.is_some(),
        "the grid rides as the items' features"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness(ec_model_info("ec_consumer"), None).await;
    let mut request = generate_request("ec-m-short", false, Vec::new());
    request.mm_inputs = Some(pixel_less_batch(&["h1", "h1"]));
    request.ec_transfer_params_json =
        Some(r#"{"ec_items":[{"mm_hash":"h1","transfer_id":"t1"}]}"#.to_string());
    let status = h
        .client
        .generate(request)
        .await
        .expect_err("one id for two");
    assert_eq!(status.code(), Code::InvalidArgument);
    let mut request = generate_request("ec-m-ok", false, Vec::new());
    request.mm_inputs = Some(pixel_less_batch(&["h1", "h1"]));
    request.ec_transfer_params_json = Some(
        r#"{"ec_items":[{"mm_hash":"h1","transfer_id":"t1"},{"mm_hash":"h1","transfer_id":"t2"}]}"#
            .to_string(),
    );
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("one id per occurrence goes through")
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "ec-m-ok");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
#[cfg(target_os = "linux")]
async fn encoder_cache_producer_completion_carries_the_identity_and_the_cpu_handles() {
    let mut h = harness(ec_cpu_model_info("ec_producer"), None).await;
    let handles = |short: bool| {
        let mut handles = serde_json::json!({
            "h0": {"peer_host": "10.0.0.2", "peer_port": 5700, "size_bytes": 64},
            "h1": {"peer_host": "10.0.0.2", "peer_port": 5700, "size_bytes": 64},
        });
        if short {
            handles["h1"] = serde_json::json!({"size_bytes": 64});
        }
        handles
    };
    for (id, short) in [("ec-p-full", false), ("ec-p-short", true)] {
        let mut request = generate_request(id, false, Vec::new());
        request.input = Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![0; 9],
            },
        ));
        let mut mm = shm_pixel_batch(id);
        mm.model_specific_tensors.insert(
            "image_grid_thw".to_string(),
            inline_i64_tensor(vec![2, 3], &[1, 2, 2, 1, 2, 2]),
        );
        mm.model_specific_tensors.insert(
            "video_grid_thw".to_string(),
            shm_i64_tensor(&format!("{id}-grid"), vec![2, 3], &[1, 2, 2, 1, 2, 2]),
        );
        mm.model_specific_tensors.insert(
            "patches_per_image".to_string(),
            inline_i64_tensor(vec![2], &[4, 4]),
        );
        mm.batched_keys.extend(
            ["image_grid_thw", "video_grid_thw", "patches_per_image"]
                .iter()
                .map(|key| key.to_string()),
        );
        request.mm_inputs = Some(mm);
        request.ec_transfer_params_json = Some("{}".to_string());
        let mut stream = h
            .client
            .generate(request)
            .await
            .expect("an encoder's request is admitted")
            .into_inner();
        let engine_request = recv_add(&mut h.engine_in).await;
        assert_eq!(engine_request.request_id, id);
        assert!(
            engine_request.mm_features.is_some(),
            "the pixels reach the engine"
        );
        let mut outputs = batch(id, vec![7], Some(EngineCoreFinishReason::Length), None);
        if let EngineCoreOutputs::RequestBatch(batch) = &mut outputs {
            batch.outputs[0].ec_transfer_params = Some(Box::new(handles(short)));
        }
        h.engine_out.send_outputs(&outputs).await.unwrap();
        let item = stream.message().bounded().await;
        if short {
            let status = item.expect_err("a handle short of an address is refused");
            assert_eq!(status.code(), Code::Internal, "{id}");
            assert!(
                status
                    .message()
                    .contains("incomplete ECCPU transfer handle"),
                "{id}: {}",
                status.message()
            );
            continue;
        }
        let finished = complete(item.unwrap().expect("the encoder's completion"));
        let identity = finished.media_identity.expect("the encoder's identity");
        assert_eq!(identity.prompt_token_ids, vec![0; 9]);
        let batch = identity.mm_inputs.expect("the batch");
        assert_eq!(batch.mm_hashes, vec!["h0", "h1"]);
        assert!(
            batch.pixel_values.is_none(),
            "the identity carries no pixels"
        );
        assert_eq!(batch.mm_placeholders.len(), 2);
        let mut kept: Vec<&String> = batch.model_specific_tensors.keys().collect();
        kept.sort();
        assert_eq!(
            kept,
            ["image_grid_thw"],
            "the identity keeps the inline grid alone: not the grid in shared memory, not a \
             non-grid tensor"
        );
        assert_eq!(batch.batched_keys, vec!["image_grid_thw"]);
        assert!(batch.flat_keys.is_empty() && batch.keep_on_cpu_keys.is_empty());
        let returned: serde_json::Value =
            serde_json::from_str(finished.ec_transfer_params_json.as_deref().unwrap()).unwrap();
        assert_eq!(returned["h1"]["peer_port"], 5700);
        assert!(stream.message().bounded().await.unwrap().is_none());
    }
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn encoder_cache_producer_checks_handles_on_parked_complete_for_abort_and_shutdown() {
    let mut h = harness(ec_cpu_model_info("ec_producer"), None).await;
    let payload: Vec<u8> = (0..8).flat_map(|v| (v as f32).to_le_bytes()).collect();
    let encoder_request = |id: &str| {
        let mut request = generate_request(id, true, Vec::new());
        request.input = Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![0; 9],
            },
        ));
        request.mm_inputs = Some(vllm::MultimodalInputs {
            pixel_values: Some(vllm::TensorData {
                shape: vec![2, 4],
                dtype: "float32".to_string(),
                payload: Some(vllm::tensor_data::Payload::Inline(payload.clone().into())),
            }),
            mm_placeholders: vec![
                vllm::PlaceholderRange {
                    offset: 1,
                    length: 3,
                },
                vllm::PlaceholderRange {
                    offset: 6,
                    length: 3,
                },
            ],
            mm_hashes: vec!["h0".to_string(), "h1".to_string()],
            batched_keys: vec!["pixel_values".to_string()],
            modality: common::Modality::Image as i32,
            ..Default::default()
        });
        request.ec_transfer_params_json = Some("{}".to_string());
        request
    };
    let handles = |short: bool| {
        let mut handles = serde_json::json!({
            "h0": {"peer_host": "10.0.0.2", "peer_port": 5700, "size_bytes": 64},
            "h1": {"peer_host": "10.0.0.2", "peer_port": 5700, "size_bytes": 64},
        });
        if short {
            handles["h1"] = serde_json::json!({"size_bytes": 64});
        }
        handles
    };

    for (id, shutdown, params, expect_err) in [
        ("ec-abort-short", false, Some(handles(true)), true),
        ("ec-shutdown-short", true, Some(handles(true)), true),
        ("ec-abort-missing", false, None, true),
        ("ec-shutdown-missing", true, None, true),
        ("ec-abort-full", false, Some(handles(false)), false),
        ("ec-shutdown-full", true, Some(handles(false)), false),
    ] {
        let mut stream = generate::generate(&h.server.state, encoder_request(id), None)
            .await
            .expect("encoder request admitted");
        assert_eq!(recv_add(&mut h.engine_in).await.request_id, id);
        let mut outputs = batch(id, vec![7], Some(EngineCoreFinishReason::Length), None);
        if let EngineCoreOutputs::RequestBatch(batch) = &mut outputs {
            batch.outputs[0].ec_transfer_params = params.map(Box::new);
        }
        h.engine_out.send_outputs(&outputs).await.unwrap();
        assert_eq!(
            chunk_tokens(stream.next().bounded().await.unwrap().unwrap()),
            vec![7]
        );
        if shutdown {
            h.server.state.shared.registry.cancel_all().unwrap();
        } else {
            assert_eq!(
                h.server
                    .state
                    .shared
                    .registry
                    .abort(&[id.to_string()])
                    .unwrap(),
                1
            );
        }
        let terminal = stream
            .next()
            .bounded()
            .await
            .expect("terminal response or status");
        if expect_err {
            let status = terminal.expect_err("incomplete handle must fail");
            assert_eq!(status.code(), Code::Internal, "{id}");
            assert!(
                status
                    .message()
                    .contains("incomplete ECCPU transfer handle"),
                "{id}: {}",
                status.message()
            );
        } else {
            let finished = complete(terminal.expect("valid handles succeed"));
            assert_eq!(finished.finish_reason, "length", "{id}");
            assert!(finished.media_identity.is_some(), "{id}");
            let returned: serde_json::Value =
                serde_json::from_str(finished.ec_transfer_params_json.as_deref().unwrap()).unwrap();
            assert_eq!(returned["h1"]["peer_port"], 5700, "{id}");
        }
        assert!(stream.next().bounded().await.is_none(), "{id}");
    }

    let mut stream = generate::generate(&h.server.state, encoder_request("ec-abort-open"), None)
        .await
        .expect("open encoder request admitted");
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "ec-abort-open");
    h.engine_out
        .send_outputs(&batch("ec-abort-open", vec![7], None, None))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(stream.next().bounded().await.unwrap().unwrap()),
        vec![7]
    );
    assert_eq!(
        h.server
            .state
            .shared
            .registry
            .abort(&["ec-abort-open".to_string()])
            .unwrap(),
        1
    );
    let aborted = complete(
        stream
            .next()
            .bounded()
            .await
            .unwrap()
            .expect("open abort yields abort completion"),
    );
    assert_eq!(aborted.finish_reason, "abort");
    assert!(stream.next().bounded().await.is_none());
    assert_eq!(
        recv_abort(&mut h.engine_in).await,
        vec!["ec-abort-open".to_string()]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn string_stops_wait_for_min_tokens() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let mut request = generate_request("mt1", true, vec!["Hello world".to_string()]);
    request.sampling_params.as_mut().unwrap().min_tokens = 3;
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    for token in [1, 2, 1, 2] {
        h.engine_out
            .send_outputs(&batch("mt1", vec![token], None, None))
            .await
            .unwrap();
    }
    for expected in [1, 2, 1, 2] {
        assert_eq!(
            chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
            vec![expected]
        );
    }
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(done.output_ids, vec![1, 2, 1, 2]);
    assert_eq!(
        done.matched_stop,
        Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
            "Hello world".to_string()
        ))
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["mt1".to_string()]);
}

#[tokio::test]
async fn string_stops_may_span_the_min_tokens_boundary() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let mut h = harness(model_info(), Some(tokenizer)).await;
    let mut request = generate_request("mt2", true, vec!["world world".to_string()]);
    request.sampling_params.as_mut().unwrap().min_tokens = 2;
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    for _ in 0..3 {
        h.engine_out
            .send_outputs(&batch("mt2", vec![2], None, None))
            .await
            .unwrap();
    }
    for _ in 0..3 {
        assert_eq!(
            chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
            vec![2]
        );
    }
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.finish_reason, "stop");
    assert_eq!(done.output_ids, vec![2, 2, 2]);
    assert_eq!(
        done.matched_stop,
        Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
            "world world".to_string()
        ))
    );
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["mt2".to_string()]);
}

#[tokio::test]
async fn spec_decode_counts_reach_the_complete() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("sd1", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let mut outputs = batch(
        "sd1",
        vec![5, 6],
        Some(EngineCoreFinishReason::Length),
        None,
    );
    if let EngineCoreOutputs::RequestBatch(batch) = &mut outputs {
        batch.outputs[0].spec_decode_metrics = Some(Box::new(SpecDecodeMetrics {
            num_spec_tokens: 3,
            histogram: vec![1, 2, 0, 1],
            num_draft_tokens: 9,
            ..Default::default()
        }));
    }
    h.engine_out.send_outputs(&outputs).await.unwrap();
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.output_ids, vec![5, 6]);
    assert_eq!(done.spec_accepted_tokens, 5);
    assert_eq!(done.spec_draft_tokens, 9);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn structured_output_backend_follows_the_launcher_config() {
    use vllm::sampling_params::Constraint;

    for (configured, expected) in [
        ("", StructuredOutputBackend::Xgrammar),
        ("guidance", StructuredOutputBackend::Guidance),
    ] {
        let mut model = model_info();
        model.structured_outputs_backend = configured.to_string();
        let mut h = harness(model, None).await;
        let mut request = generate_request("so1", false, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint = Some(Constraint::JsonObject(true));
        let _stream = h
            .client
            .generate(request)
            .await
            .expect("generate")
            .into_inner();
        let engine_request = recv_add(&mut h.engine_in).await;
        let backend = engine_request
            .sampling_params
            .as_ref()
            .and_then(|sp| sp.structured_outputs.as_ref())
            .map(|so| so.backend)
            .expect("structured outputs");
        assert_eq!(backend, expected, "configured backend {configured:?}");
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }

    let mut h = harness(model_info(), None).await;
    let lark = "start: \"yes\" | \"no\"";
    let mut streams = Vec::new();
    for (id, constraint, expected_backend, expected_constraint) in [
        (
            "so2",
            Constraint::Grammar(lark.to_string()),
            StructuredOutputBackend::Xgrammar,
            StructuredOutputConstraint::Grammar(lark.to_string()),
        ),
        (
            "so4",
            Constraint::Choice(vllm::ChoiceConstraint {
                choices: vec!["a".to_string(), "b".to_string()],
            }),
            StructuredOutputBackend::Xgrammar,
            StructuredOutputConstraint::Grammar("root ::= \"a\" | \"b\"".to_string()),
        ),
    ] {
        let mut request = generate_request(id, true, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint = Some(constraint);
        streams.push(
            h.client
                .generate(request)
                .await
                .expect("generate")
                .into_inner(),
        );
        let engine_request = recv_add(&mut h.engine_in).await;
        let structured = engine_request
            .sampling_params
            .and_then(|sp| sp.structured_outputs)
            .expect("structured outputs");
        assert_eq!(structured.backend, expected_backend, "{id}");
        assert_eq!(structured.constraint, expected_constraint, "{id}");
    }
    let mut request = generate_request("so3", true, Vec::new());
    request.sampling_params.as_mut().unwrap().constraint = Some(Constraint::JsonSchema(
        r#"{"type":"integer","multipleOf":3}"#.to_string(),
    ));
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(smg_grpc_client::is_constraint_refusal(&status));
    assert!(
        status.message().contains("`multipleOf` at its root"),
        "{}",
        status.message()
    );
    let mut request = generate_request("so5", true, Vec::new());
    request.sampling_params.as_mut().unwrap().constraint = Some(Constraint::StructuralTag(
        serde_json::json!({"format": {"type": "triggered_tags", "triggers": ["<tool_call>"],
            "tags": [{"begin": "<tool_call>{\"name\": \"t\", \"arguments\": ",
                      "content": {"type": "json_schema", "json_schema": {"type": "object",
                          "properties": {"tags": {"type": "array", "items": {"type": "string"},
                                                  "uniqueItems": true}}}},
                      "end": "}</tool_call>"}],
            "at_least_one": true}})
        .to_string(),
    ));
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(smg_grpc_client::is_constraint_refusal(&status));
    assert!(
        status.message().contains(
            "`uniqueItems` at `/format/tags/0/content/json_schema/properties/tags` (inside the \
             tag that begins `<tool_call>{\"name\": \"t\", \"arguments\": `)"
        ),
        "{}",
        status.message()
    );
    let mut request = generate_request("so6", true, Vec::new());
    request.sampling_params.as_mut().unwrap().constraint = Some(Constraint::JsonObject(true));
    streams.push(
        h.client
            .generate(request)
            .await
            .expect("generate")
            .into_inner(),
    );
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "so6");
    drop(streams);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_structural_tag_guidance_cannot_read_is_refused_before_the_engine() {
    use vllm::sampling_params::Constraint;

    let mut model = model_info();
    model.structured_outputs_backend = "guidance".to_string();
    let mut h = harness(model, None).await;
    let mut request = generate_request("tag1", true, Vec::new());
    request.sampling_params.as_mut().unwrap().constraint = Some(Constraint::StructuralTag(
        serde_json::json!({"format": {"type": "triggered_tags", "triggers": ["<tool_call>"],
            "tags": [{"begin": "<tool_call>",
                      "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                      "end": "</tool_call>"}],
            "at_least_one": true}})
        .to_string(),
    ));
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(smg_grpc_client::is_constraint_refusal(&status));
    assert!(
        status.message().contains("`guidance (llguidance)`")
            && status
                .message()
                .contains("`structures` and `triggers` only"),
        "{}",
        status.message()
    );
    let by_structures = serde_json::json!({"type": "structural_tag",
        "structures": [{"begin": "<tool_call>", "schema": {"type": "object"},
                        "end": "</tool_call>"}],
        "triggers": ["<tool_call>"]})
    .to_string();
    let mut request = generate_request("tag2", true, Vec::new());
    request.sampling_params.as_mut().unwrap().constraint =
        Some(Constraint::StructuralTag(by_structures.clone()));
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    assert_eq!(engine_request.request_id, "tag2");
    let structured = engine_request
        .sampling_params
        .and_then(|sp| sp.structured_outputs)
        .expect("structured outputs");
    assert_eq!(structured.backend, StructuredOutputBackend::Guidance);
    assert_eq!(
        structured.constraint,
        StructuredOutputConstraint::StructuralTag(by_structures)
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_structural_tag_is_refused_under_a_backend_that_compiles_none() {
    use vllm::sampling_params::Constraint;

    for (configured, expected) in [
        ("outlines", StructuredOutputBackend::Outlines),
        (
            "lm-format-enforcer",
            StructuredOutputBackend::LmFormatEnforcer,
        ),
    ] {
        let mut model = model_info();
        model.structured_outputs_backend = configured.to_string();
        let mut h = harness(model, None).await;
        let mut request = generate_request("tag1", true, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint = Some(Constraint::StructuralTag(
            serde_json::json!({"format": {"type": "triggered_tags", "triggers": ["<tool_call>"],
                "tags": [{"begin": "<tool_call>",
                          "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                          "end": "</tool_call>"}],
                "at_least_one": true}})
            .to_string(),
        ));
        let status = h.client.generate(request).await.expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument, "{configured}");
        assert!(
            smg_grpc_client::is_constraint_refusal(&status),
            "{configured}"
        );
        assert!(
            status.message().contains(&format!("`{configured}`")),
            "{}",
            status.message()
        );
        let choices = vec!["a".to_string(), "b".to_string()];
        let mut request = generate_request("choice1", true, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint =
            Some(Constraint::Choice(vllm::ChoiceConstraint {
                choices: choices.clone(),
            }));
        let _stream = h
            .client
            .generate(request)
            .await
            .expect("generate")
            .into_inner();
        let engine_request = recv_add(&mut h.engine_in).await;
        assert_eq!(engine_request.request_id, "choice1", "{configured}");
        let structured = engine_request
            .sampling_params
            .and_then(|sp| sp.structured_outputs)
            .expect("structured outputs");
        assert_eq!(structured.backend, expected, "{configured}");
        assert_eq!(
            structured.constraint,
            StructuredOutputConstraint::Choice(choices),
            "{configured}"
        );
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn a_grammar_and_a_bare_json_object_go_by_what_the_backend_compiles() {
    use vllm::sampling_params::Constraint;

    for (configured, expected, compiles, compiles_an_object) in [
        (
            "outlines",
            StructuredOutputBackend::Outlines,
            "JSON schemas, regular expressions and choices",
            false,
        ),
        (
            "lm-format-enforcer",
            StructuredOutputBackend::LmFormatEnforcer,
            "JSON schemas, bare JSON objects, regular expressions and choices",
            true,
        ),
    ] {
        let mut model = model_info();
        model.structured_outputs_backend = configured.to_string();
        let mut h = harness(model, None).await;
        let refusal = format!(
            "`{configured}`, the structured-output backend this engine runs, compiles {compiles} \
             only"
        );
        let mut request = generate_request("grammar1", true, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint =
            Some(Constraint::Grammar("root ::= \"a\"".to_string()));
        let status = h.client.generate(request).await.expect_err("refused");
        assert!(
            smg_grpc_client::is_constraint_refusal(&status),
            "{configured}"
        );
        assert!(status.message().contains(&refusal), "{}", status.message());

        let mut streams = Vec::new();
        let mut request = generate_request("object1", true, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint = Some(Constraint::JsonObject(true));
        let answer = h.client.generate(request).await;
        if compiles_an_object {
            streams.push(answer.expect("generate").into_inner());
            let engine_request = recv_add(&mut h.engine_in).await;
            assert_eq!(engine_request.request_id, "object1", "{configured}");
            let structured = engine_request
                .sampling_params
                .and_then(|sp| sp.structured_outputs)
                .expect("structured outputs");
            assert_eq!(structured.backend, expected, "{configured}");
            assert_eq!(
                structured.constraint,
                StructuredOutputConstraint::JsonObject,
                "{configured}"
            );
        } else {
            let status = answer.expect_err("refused");
            assert!(
                smg_grpc_client::is_constraint_refusal(&status),
                "{configured}"
            );
            assert!(status.message().contains(&refusal), "{}", status.message());
        }
        let mut request = generate_request("regex1", true, Vec::new());
        request.sampling_params.as_mut().unwrap().constraint =
            Some(Constraint::Regex("[0-9]+".to_string()));
        streams.push(
            h.client
                .generate(request)
                .await
                .expect("generate")
                .into_inner(),
        );
        let engine_request = recv_add(&mut h.engine_in).await;
        assert_eq!(engine_request.request_id, "regex1", "{configured}");
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn duplicate_in_flight_request_ids_are_refused() {
    let mut h = harness(model_info(), None).await;
    let stream = h
        .client
        .generate(generate_request("r5", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let status = h
        .client
        .generate(generate_request("r5", true, Vec::new()))
        .await
        .expect_err("duplicate id");
    assert_eq!(status.code(), Code::AlreadyExists);
    drop(stream);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["r5".to_string()]);
}

#[tokio::test]
async fn info_rpcs_report_config_and_handshake_facts() {
    let mut model = model_info();
    model.kv_connector = "NixlConnector".to_string();
    model.kv_role = "kv_producer".to_string();
    model.kv_engine_id = "eng-a".to_string();
    model.kv_cache_dtype = "auto".to_string();
    model.model_dtype = "torch.bfloat16".to_string();
    model.shm_namespace_id = "boot:42".to_string();
    let mut h = harness(model, None).await;
    let info = h
        .client
        .get_model_info(vllm::GetModelInfoRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.model_path, "org/model");
    assert_eq!(info.served_model_name, "served");
    assert!(info.is_generation);
    assert_eq!(info.max_context_length, 4096);
    assert_eq!(info.max_req_input_len, 4096);
    assert_eq!(info.vocab_size, 1024);
    assert_eq!(info.model_type, "qwen3");
    assert_eq!(info.architectures, vec!["Qwen3ForCausalLM".to_string()]);
    assert_eq!(info.default_sampling_params_json, "{\"temperature\":0.7}");

    let server = h
        .client
        .get_server_info(vllm::GetServerInfoRequest::default())
        .await
        .unwrap()
        .into_inner();
    let ready = ready_response();
    assert_eq!(server.server_type, SERVER_TYPE);
    assert_eq!(server.data_parallel_size, 1);
    assert_eq!(server.block_size, i32::try_from(ready.block_size).unwrap());
    assert_eq!(server.model_dtype, "torch.bfloat16");
    assert_eq!(server.multimodal_encoder_dtype, "bfloat16");
    let labels = serde_json::to_value(&server).unwrap();
    assert_eq!(labels["multimodal_encoder_dtype"], "bfloat16");
    assert_eq!(server.active_requests, 0);
    assert_eq!(server.kv_connector, "NixlConnector");
    assert_eq!(server.kv_role, "kv_producer");
    assert_eq!(server.kv_engine_id, "eng-a");
    assert_eq!(server.kv_cache_dtype, "auto");
    assert_eq!(server.shm_namespace_id, "boot:42");
    assert_eq!(server.cache_partition_fields, "cache_salt");
    assert_eq!(labels["cache_partition_fields"], "cache_salt");
    assert_eq!(
        server.max_num_seqs,
        i32::try_from(ready.max_num_seqs).unwrap()
    );

    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.dp_rank_count, 1);
    assert_eq!(loads.loads.len(), 1);
    assert_eq!(loads.loads[0].num_running_reqs, 0);
    assert_eq!(
        loads.loads[0].max_running_requests,
        i32::try_from(ready.max_num_seqs).unwrap()
    );
    assert_eq!(loads.version, ready.vllm_version);

    let status = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .map(|_| ())
        .unwrap_err();
    assert_eq!(status.code(), Code::Unimplemented);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_filters_encoder_dtype_without_changing_model_dtype() {
    let handshake_dtype = ready_response().dtype.as_str().to_string();
    for (dtype, expected) in [
        ("torch.bfloat16", "bfloat16"),
        ("torch.float16", "float16"),
        ("torch.float32", "float32"),
        ("bfloat16", "bfloat16"),
        ("float16", "float16"),
        ("float32", "float32"),
        ("torch.float64", ""),
        ("float64", ""),
        ("torch.uint8", ""),
        ("unknown", ""),
        ("", handshake_dtype.as_str()),
    ] {
        let mut model = model_info();
        model.model_dtype = dtype.to_string();
        let mut h = harness(model, None).await;
        let info = h
            .client
            .get_server_info(vllm::GetServerInfoRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert_eq!(info.multimodal_encoder_dtype, expected, "dtype={dtype:?}");
        assert_eq!(
            info.model_dtype,
            if dtype.is_empty() {
                &handshake_dtype
            } else {
                dtype
            }
        );
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn the_launchers_stats_flag_classifies_the_wire_before_its_first_batch() {
    let mut model = model_info();
    model.log_stats = Some(true);
    let h = harness(model, None).await;
    assert_eq!(
        h.server.state.shared.engine.reports_steps(),
        Some(true),
        "step-reporting from the start, no batch seen"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
    let untold = harness(model_info(), None).await;
    assert_eq!(
        untold.server.state.shared.engine.reports_steps(),
        Some(false),
        "told nothing: classified by the first stats-only step batch"
    );
    untold
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
}

#[tokio::test]
async fn the_launchers_running_window_wins_over_the_handshakes() {
    let mut model = model_info();
    model.max_num_seqs = 64;
    let mut h = harness(model, None).await;
    let server = h
        .client
        .get_server_info(vllm::GetServerInfoRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(server.max_num_seqs, 64);
    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.loads[0].max_running_requests, 64);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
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
async fn deferred_waiting_is_excluded_from_runnable_waiting_load_per_rank() {
    let mut model = model_info();
    model.data_parallel_size = 2;
    let (mut h, _rank1_in, mut rank1_out) = two_rank_harness(model).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    h.server
        .state
        .shared
        .loads
        .submitted(1, &Arc::from("older-unstarted"), 4_000);
    h.server
        .state
        .shared
        .loads
        .submitted(1, &Arc::from("newer-unstarted"), 500);
    for (runnable, deferred, usage, expected_queued_tokens) in [
        (0_u64, 4_u64, 0.25_f64, 0_i32),
        (1, 4, 0.50, 500),
        (0, 0, 0.125, 0),
    ] {
        let expected_waiting = i32::try_from(runnable).unwrap();
        let expected_record_waiting = u32::try_from(runnable).unwrap();
        let expected_record_tokens = u32::try_from(expected_queued_tokens).unwrap();
        rank1_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 1,
                scheduler_stats: Some(SchedulerStats {
                    num_waiting_reqs: runnable,
                    num_skipped_waiting_reqs: deferred,
                    kv_cache_usage: usage,
                    ..Default::default()
                }),
                ..Default::default()
            }))
            .await
            .unwrap();
        wait_until(|| {
            h.server.state.shared.engine().is_ok_and(|client| {
                client
                    .get_loads()
                    .loads
                    .iter()
                    .any(|load| load.dp_rank == 1 && (load.token_usage - usage).abs() < 1e-9)
            })
        })
        .await;
        let loads = h
            .client
            .get_loads(vllm::GetLoadsRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert_eq!(loads.loads.len(), 2, "one entry per rank: {loads:?}");
        let by_rank = |rank: i32| {
            loads
                .loads
                .iter()
                .find(|load| load.dp_rank == rank)
                .unwrap_or_else(|| panic!("rank {rank}'s entry: {loads:?}"))
        };
        assert_eq!(by_rank(1).num_waiting_reqs, expected_waiting);
        assert_eq!(by_rank(1).num_total_reqs, expected_waiting);
        assert_eq!(
            by_rank(1).num_waiting_uncached_tokens,
            expected_queued_tokens
        );
        let record = kv_events::LoadSource::load(&source, Some(1)).unwrap();
        assert_eq!(record.waiting_requests, expected_record_waiting);
        assert_eq!(record.waiting_uncached_tokens, Some(expected_record_tokens));
        assert_eq!(by_rank(0).num_waiting_reqs, 0);
        assert_eq!(
            kv_events::LoadSource::load(&source, Some(0)).map(|record| record.waiting_requests),
            Some(0)
        );
    }
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn get_loads_answers_the_named_rank_alone() {
    let mut model = model_info();
    model.data_parallel_size = 2;
    let (mut h, _rank1_in, _rank1_out) = two_rank_harness(model).await;
    let ranks_of = |response: &vllm::GetLoadsResponse| {
        response
            .loads
            .iter()
            .map(|load| load.dp_rank)
            .collect::<Vec<_>>()
    };
    let every = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!((every.dp_rank_count, ranks_of(&every)), (2, vec![0, 1]));
    let one = h
        .client
        .get_loads(vllm::GetLoadsRequest {
            dp_rank: Some(1),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!((one.dp_rank_count, ranks_of(&one)), (1, vec![1]), "{one:?}");
    let unserved = h
        .client
        .get_loads(vllm::GetLoadsRequest {
            dp_rank: Some(7),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        (unserved.dp_rank_count, ranks_of(&unserved)),
        (0, Vec::new()),
        "{unserved:?}"
    );
}

#[tokio::test]
async fn a_second_rank_reports_its_own_hit_rate_and_throughput() {
    let mut model = model_info();
    model.data_parallel_size = 2;
    let (mut h, mut rank1_in, mut rank1_out) = two_rank_harness(model).await;

    let mut request = generate_request("r1", true, vec![]);
    request.data_parallel_rank = Some(1);
    let mut stream = h.client.generate(request).await.unwrap().into_inner();
    let added = recv_add(&mut rank1_in).await;
    assert_eq!(added.request_id, "r1");

    let step = |running: u64| SchedulerStats {
        num_running_reqs: running,
        ..Default::default()
    };
    rank1_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            outputs: vec![EngineCoreOutput {
                request_id: "r1".into(),
                new_token_ids: vec![10, 11, 12, 13],
                prefill_stats: Some(PrefillStats {
                    num_prompt_tokens: 3,
                    num_cached_tokens: 3,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            scheduler_stats: Some(step(1)),
            ..Default::default()
        }))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![10, 11, 12, 13]
    );
    wait_until(|| {
        h.server
            .state
            .shared
            .engine()
            .is_ok_and(|client| client.get_loads().loads.len() == 1)
    })
    .await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let idle = kv_events::LoadSource::load(&source, Some(0)).expect("rank 0's zero record");
    assert_eq!(
        (
            idle.running_requests,
            idle.cache_hit_rate,
            idle.gen_throughput
        ),
        (0, Some(0.0), 0.0),
        "{idle:?}"
    );
    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.dp_rank_count, 2, "{loads:?}");
    assert_eq!(
        loads
            .loads
            .iter()
            .map(|load| (load.dp_rank, load.num_running_reqs))
            .collect::<Vec<_>>(),
        vec![(0, 0), (1, 1)]
    );
    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(step(0)),
            ..Default::default()
        }))
        .await
        .unwrap();
    wait_until(|| {
        h.server
            .state
            .shared
            .engine()
            .is_ok_and(|client| client.get_loads().loads.len() == 2)
    })
    .await;

    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.dp_rank_count, 2);
    let by_rank = |rank: i32| {
        loads
            .loads
            .iter()
            .find(|load| load.dp_rank == rank)
            .unwrap_or_else(|| panic!("rank {rank} reports"))
    };
    let rank1 = by_rank(1);
    assert_eq!(rank1.num_running_reqs, 1);
    assert!(
        (rank1.cache_hit_rate - 1.0).abs() < f64::EPSILON,
        "rank 1 cached the whole prompt: {rank1:?}"
    );
    assert!(
        rank1.gen_throughput > 0.0,
        "rank 1 streamed the tokens: {rank1:?}"
    );
    let rank0 = by_rank(0);
    assert_eq!(
        (rank0.cache_hit_rate, rank0.gen_throughput),
        (0.0, 0.0),
        "rank 0 served nothing: {rank0:?}"
    );

    let record = kv_events::LoadSource::load(&source, Some(1)).expect("rank 1's record");
    assert_eq!(record.running_requests, 1);
    assert_eq!(record.cache_hit_rate, Some(1.0));
    assert!(record.gen_throughput > 0.0, "{record:?}");
    assert_eq!(record.waiting_uncached_tokens, Some(0));
    let record = kv_events::LoadSource::load(&source, Some(0)).expect("rank 0's record");
    assert_eq!(
        (record.cache_hit_rate, record.gen_throughput),
        (Some(0.0), 0.0),
        "{record:?}"
    );

    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_entries_before_the_first_snapshot_carry_the_servicers_own_figures() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    let added = recv_add(&mut h.engine_in).await;
    assert_eq!(added.request_id, "r1");

    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "r1".into(),
                new_token_ids: vec![10, 11, 12, 13],
                prefill_stats: Some(PrefillStats {
                    num_prompt_tokens: 3,
                    num_cached_tokens: 1,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            scheduler_stats: None,
            ..Default::default()
        }))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(stream.message().bounded().await.unwrap().unwrap()),
        vec![10, 11, 12, 13]
    );
    let second = h
        .client
        .generate(generate_request("r2", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    let added = recv_add(&mut h.engine_in).await;
    assert_eq!(added.request_id, "r2");

    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.dp_rank_count, 1, "{loads:?}");
    assert_eq!(loads.loads.len(), 1, "one entry per rank: {loads:?}");
    let rank0 = &loads.loads[0];
    assert_eq!(rank0.dp_rank, 0);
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
        "the pending request's three prompt tokens at the rank's hit rate: {rank0:?}"
    );
    assert_eq!(
        (rank0.num_running_reqs, rank0.num_waiting_reqs),
        (0, 0),
        "the engine's own counts stay the zero fill until its first snapshot: {rank0:?}"
    );

    drop(second);
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn prefill_capacity_reaches_grpc_and_push_per_rank() {
    use engine_zmq_client::protocol::vllm::output::{EngineCoreEvent, EngineCoreEventType};
    let mut model = model_info();
    model.data_parallel_size = 2;
    let (mut h, mut input, mut output) = two_rank_harness(model).await;
    for (id, start) in [("p1", 10.0), ("p2", 20.0)] {
        let mut request = generate_request(id, true, vec![]);
        request.data_parallel_rank = Some(1);
        let mut stream = h.client.generate(request).await.unwrap().into_inner();
        assert_eq!(recv_add(&mut input).await.request_id, id);
        output
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 1,
                timestamp: start + 0.5,
                outputs: vec![EngineCoreOutput {
                    request_id: id.into(),
                    new_token_ids: vec![10],
                    finish_reason: Some(EngineCoreFinishReason::Length),
                    events: Some(vec![
                        EngineCoreEvent {
                            r#type: EngineCoreEventType::Queued,
                            timestamp: start - 9.0,
                        },
                        EngineCoreEvent {
                            r#type: EngineCoreEventType::Scheduled,
                            timestamp: start,
                        },
                    ]),
                    prefill_stats: Some(PrefillStats {
                        num_prompt_tokens: 3,
                        num_cached_tokens: 1,
                        num_computed_tokens: 2,
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                scheduler_stats: Some(SchedulerStats::default()),
                ..Default::default()
            }))
            .await
            .unwrap();
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rank1 = loads.loads.iter().find(|load| load.dp_rank == 1).unwrap();
    assert_eq!(rank1.prefill_throughput, Some(4.0));
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let record = kv_events::LoadSource::load(&source, Some(1)).unwrap();
    assert_eq!(record.prefill_throughput, Some(4.0));
    assert_eq!(
        kv_events::LoadSource::load(&source, Some(0))
            .unwrap()
            .prefill_throughput,
        None
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn relayed_batches_carry_the_servicers_load_record() {
    use zeromq::prelude::*;

    use crate::testing::bound_publisher;

    let (mut publisher, endpoint) = bound_publisher().await;
    let mut model = model_info();
    model.kv_events_endpoint = endpoint;
    model.kv_events_topic = "kv".to_string();
    let mut h = harness(model, None).await;
    let mut stream = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect("subscribe")
        .into_inner();
    let batch1 = kv_events::golden::bytes(kv_events::golden::BATCH1);
    let mut first = None;
    for _ in 0..200 {
        publisher
            .send(kv_events::golden::frame(b"kv", 0, &batch1))
            .await
            .expect("publish");
        if let Ok(item) = tokio::time::timeout(Duration::from_millis(50), stream.message()).await {
            first = Some(item.expect("stream open").expect("a batch"));
            break;
        }
    }
    let first = first.expect("the subscription went live");
    let record = first.load.expect("the batch carries the load record");
    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("loads")
        .into_inner();
    let rank0 = &loads.loads[0];
    assert_eq!(
        (
            record.running_requests,
            record.waiting_requests,
            record.max_running_requests
        ),
        (
            u32::try_from(rank0.num_running_reqs).unwrap(),
            u32::try_from(rank0.num_waiting_reqs).unwrap(),
            u32::try_from(rank0.max_running_requests).unwrap()
        )
    );
    assert_eq!(
        record.waiting_uncached_tokens,
        Some(u32::try_from(rank0.num_waiting_uncached_tokens).unwrap()),
        "the vLLM servicer estimates the queued token-work"
    );
    assert!((record.token_usage - rank0.token_usage).abs() < f64::EPSILON);
    assert!(record.sample >= 1 && !record.load_only);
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

fn write_tokenizer_dir(dir: &std::path::Path) -> Vec<(&'static str, Vec<u8>)> {
    let mut seed = 0x9E37_79B9_u32;
    let noise: Vec<u8> = (0..2 * tokenizer_bundle::CHUNK_SIZE)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        })
        .collect();
    let files = vec![
        ("tokenizer.json", noise),
        (
            "tokenizer_config.json",
            br#"{"model_max_length": 4096}"#.to_vec(),
        ),
        (
            "special_tokens_map.json",
            br#"{"eos_token": "<|im_end|>"}"#.to_vec(),
        ),
        ("chat_template.jinja", b"{{ messages }}".to_vec()),
        ("model.safetensors", vec![0; 64]),
        ("README.md", b"excluded".to_vec()),
    ];
    for (name, content) in &files {
        fs::write(dir.join(name), content).unwrap();
    }
    fs::create_dir(dir.join("original")).unwrap();
    fs::write(dir.join("original/tokenizer.model"), b"nested, excluded").unwrap();
    files
}

#[tokio::test]
async fn get_tokenizer_streams_a_bundle_the_router_loader_accepts() {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer_dir = dir.path().join("tokenizer");
    fs::create_dir(&tokenizer_dir).unwrap();
    let files = write_tokenizer_dir(&tokenizer_dir);
    let mut config = config(dir.path(), &handshake_address(dir.path()), model_info());
    config.servicer.tokenizer_dir = Some(tokenizer_dir.to_string_lossy().into_owned());
    let server = VllmServicerServer::start(config).expect("servicer starts");
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);

    let mut stream = client
        .get_tokenizer(common::GetTokenizerRequest::default())
        .await
        .expect("get_tokenizer")
        .into_inner();
    let mut chunks = Vec::new();
    while let Some(chunk) = stream.message().bounded().await.unwrap() {
        chunks.push(chunk);
    }
    let (last, full) = chunks.split_last().expect("at least one chunk");
    assert!(!full.is_empty(), "the bundle should span several chunks");
    for chunk in full {
        assert_eq!(chunk.data.len(), tokenizer_bundle::CHUNK_SIZE);
        assert!(chunk.sha256.is_empty());
    }
    assert!(!last.data.is_empty() && last.data.len() <= tokenizer_bundle::CHUNK_SIZE);
    assert_eq!(last.sha256.len(), 64);

    let compressed_data: Vec<u8> = chunks
        .iter()
        .flat_map(|chunk| chunk.data.iter().copied())
        .collect();
    let bundle = StreamBundle::from_bytes(&compressed_data, last.sha256.clone()).unwrap();
    validate_bundle_sha256(&bundle).expect("fingerprint matches");
    let mut archive = ZipArchive::new(Cursor::new(compressed_data.as_slice())).unwrap();
    let names: Vec<String> = (0..archive.len())
        .map(|index| {
            let entry = archive.by_index(index).unwrap();
            assert!(entry.is_file());
            assert_eq!(entry.compression(), CompressionMethod::Deflated);
            entry.name().unwrap().into_owned()
        })
        .collect();
    assert_eq!(
        names,
        [
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ]
    );
    let extracted = with_extracted_bundle(&bundle, |extracted| {
        Ok(files
            .iter()
            .map(|(name, _)| fs::read(extracted.join(name)).ok())
            .collect::<Vec<_>>())
    })
    .expect("extracts");
    for ((name, content), got) in files.iter().zip(extracted) {
        let expected = names.iter().any(|n| n == name).then(|| content.clone());
        assert_eq!(got, expected, "{name}");
    }
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn get_tokenizer_without_a_tokenizer_dir_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let server = VllmServicerServer::start(config(
        dir.path(),
        &handshake_address(dir.path()),
        model_info(),
    ))
    .expect("servicer starts");
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let status = client
        .get_tokenizer(common::GetTokenizerRequest::default())
        .await
        .map(|_| ())
        .unwrap_err();
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert_eq!(
        status.message(),
        "Tokenizer path is not configured on this server."
    );
    server.stop(Duration::from_secs(5)).expect("clean stop");

    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing");
    let mut config = config(dir.path(), &handshake_address(dir.path()), model_info());
    config.servicer.tokenizer_dir = Some(missing.to_string_lossy().into_owned());
    let server = VllmServicerServer::start(config).expect("servicer starts");
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let status = client
        .get_tokenizer(common::GetTokenizerRequest::default())
        .await
        .map(|_| ())
        .unwrap_err();
    assert_eq!(status.code(), Code::Internal);
    assert_eq!(
        status.message(),
        format!("No tokenizer files found in {}", missing.display())
    );
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn loads_only_streams_each_ranks_record_without_a_relay() {
    let (mut h, _rank1_in, mut rank1_out) = two_rank_harness(model_info()).await;
    let mut stream = tokio::time::timeout(
        Duration::from_secs(5),
        h.client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only: true,
                ..Default::default()
            }),
    )
    .await
    .expect("the call resolves")
    .expect("subscribe: no relay is needed for the records")
    .into_inner();
    let mut ranks = Vec::new();
    for _ in 0..2 {
        let batch = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("a record in time")
            .expect("stream open")
            .expect("a batch");
        assert_eq!(batch.sequence_number, 0);
        assert!(batch.events.is_empty());
        let load = batch.load.as_ref().expect("a record");
        assert!(load.load_only);
        assert_eq!(load.running_requests, 0);
        assert_eq!(
            load.max_total_num_tokens,
            Some(h.server.state.shared.kv_capacity_tokens())
        );
        ranks.push(batch.dp_rank.expect("a rank"));
    }
    ranks.sort_unstable();
    assert_eq!(ranks, vec![0, 1], "one record per rank at the first tick");
    rank1_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            scheduler_stats: Some(SchedulerStats {
                num_waiting_reqs: 2,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .unwrap();
    // A heartbeat of rank 0 may precede rank 1's moved record on a slow box.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let batch = tokio::time::timeout_at(deadline, stream.message())
            .await
            .expect("rank 1's record in time")
            .expect("stream open")
            .expect("a batch");
        let load = batch.load.as_ref().expect("a record");
        assert!(load.load_only && batch.events.is_empty(), "{batch:?}");
        if batch.dp_rank == Some(1) && load.waiting_requests == 2 {
            assert_eq!(load.running_requests, 0);
            break;
        }
    }
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn loads_only_streams_records_when_the_kv_relay_has_latched_failed() {
    let mut model = model_info();
    model.kv_events_endpoint = "bogus://nowhere".to_string();
    model.kv_events_topic = "kv".to_string();
    let mut h = harness(model, None).await;

    let status = match tokio::time::timeout(
        Duration::from_secs(5),
        h.client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only: false,
                ..Default::default()
            }),
    )
    .await
    .expect("events call resolves")
    {
        Err(status) => status,
        Ok(response) => {
            let mut stream = response.into_inner();
            tokio::time::timeout(Duration::from_secs(5), stream.message())
                .await
                .expect("stream ends when relay dial fails")
                .expect_err("failed relay terminates open events stream")
        }
    };
    assert_eq!(status.code(), Code::FailedPrecondition);
    assert!(status.message().contains("is down"), "{status}");

    let latched = tokio::time::timeout(
        Duration::from_secs(5),
        h.client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only: false,
                ..Default::default()
            }),
    )
    .await
    .expect("latched events call resolves")
    .map(|_| ())
    .expect_err("latched relay immediately refuses events subscription");
    assert_eq!(latched.code(), Code::FailedPrecondition);
    assert!(latched.message().contains("is down"), "{latched}");

    let mut stream = tokio::time::timeout(
        Duration::from_secs(5),
        h.client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                loads_only: true,
                ..Default::default()
            }),
    )
    .await
    .expect("loads_only call resolves")
    .expect("loads_only still serves when relay is latched failed")
    .into_inner();
    let batch = tokio::time::timeout(Duration::from_secs(5), stream.message())
        .await
        .expect("load record arrives")
        .expect("stream stays open")
        .expect("a batch");
    assert!(batch.events.is_empty());
    assert!(batch.load.as_ref().is_some_and(|load| load.load_only));
    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_relays_rank_record_is_the_get_loads_entry_of_the_rank() {
    let (mut h, _rank1_in, mut rank1_out) = two_rank_harness(model_info()).await;
    rank1_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 3,
                num_waiting_reqs: 2,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let answer = loop {
        let answer = h
            .client
            .get_loads(vllm::GetLoadsRequest::default())
            .await
            .expect("GetLoads answers")
            .into_inner();
        if answer
            .loads
            .iter()
            .any(|load| load.dp_rank == 1 && load.num_waiting_reqs == 2)
        {
            break answer;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "rank 1's figures in time: {answer:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert!(
        !answer.dp_rank_count_verified,
        "unpinned GetLoads stays unverified while rank 0 is still an unreported placeholder"
    );
    assert_eq!(answer.dp_rank_count, 2);
    let ranks: Vec<i32> = answer.loads.iter().map(|load| load.dp_rank).collect();
    assert_eq!(ranks, [0, 1], "rank 0 is listed before its first step");
    assert!(answer.loads[0].is_placeholder);
    assert!(!answer.loads[1].is_placeholder);
    let pinned_reported = h
        .client
        .get_loads(vllm::GetLoadsRequest {
            dp_rank: Some(1),
            ..Default::default()
        })
        .await
        .expect("rank 1 GetLoads")
        .into_inner();
    assert!(pinned_reported.dp_rank_count_verified);
    let pinned_unreported = h
        .client
        .get_loads(vllm::GetLoadsRequest {
            dp_rank: Some(0),
            ..Default::default()
        })
        .await
        .expect("rank 0 GetLoads")
        .into_inner();
    assert!(!pinned_unreported.dp_rank_count_verified);

    let state = &h.server.state;
    let source = kv_events::LoadFromState(Arc::downgrade(state));
    let rank0 = kv_events::LoadSource::load(&source, Some(0)).expect("rank 0 placeholder");
    assert_eq!(
        rank0.dp_rank_count,
        Some(0),
        "unreported placeholder marks dp_rank_count = 0 on the push path"
    );
    assert_eq!(rank0.dp_rank_mask, Some(0b11));
    let rank1 = kv_events::LoadSource::load(&source, Some(1)).expect("rank 1 reported");
    assert_eq!(rank1.dp_rank_count, Some(2));
    assert_eq!(rank1.dp_rank_mask, Some(0b11));
    for load in &answer.loads {
        let mut expected = common::EngineLoad::from(load);
        expected.waiting_uncached_tokens =
            Some(u32::try_from(load.num_waiting_uncached_tokens).unwrap_or(0));
        let actual = state
            .rank_load(Some(load.dp_rank))
            .expect("relay rank record");
        if load.is_placeholder {
            assert_eq!(actual.age_ms, 0, "rank {}", load.dp_rank);
        } else {
            assert!(
                actual.age_ms > 0,
                "rank {} must report sample age",
                load.dp_rank
            );
            expected.age_ms = actual.age_ms;
        }
        assert_eq!(actual, expected, "rank {}", load.dp_rank);
    }
    assert_eq!(state.rank_load(None), state.rank_load(Some(0)));
    assert!(state.rank_load(Some(2)).is_none());

    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let verified = h
            .client
            .get_loads(vllm::GetLoadsRequest::default())
            .await
            .expect("GetLoads answers")
            .into_inner();
        if verified.dp_rank_count_verified {
            assert_eq!(verified.dp_rank_count, 2);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "all ranks reported in time: {verified:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        kv_events::LoadSource::load(&source, Some(0))
            .expect("rank 0 reported")
            .dp_rank_count,
        Some(2)
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn subscribe_kv_events_relays_a_publisher_or_is_unimplemented() {
    use zeromq::{prelude::*, PubSocket, SocketEvent};

    let mut h = harness(model_info(), None).await;
    let status = h
        .client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .map(|_| ())
        .unwrap_err();
    assert_eq!(status.code(), Code::Unimplemented);
    assert_eq!(status.message(), kv_events::VLLM_DISABLED_MESSAGE);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut publisher = PubSocket::new();
    let mut monitor = publisher.monitor();
    let port = bound_port(
        &publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string(),
    );
    let mut model = model_info();
    // A bind wildcard, as vLLM's config spells it; the relay resolves it.
    model.kv_events_endpoint = format!("tcp://*:{port}");
    model.kv_events_topic = "kv".to_string();
    let mut h = harness(model, None).await;
    let mut stream = tokio::time::timeout(
        Duration::from_secs(5),
        h.client
            .subscribe_kv_events(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: false,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: 0,
            }),
    )
    .await
    .expect("the call resolves before any event is published")
    .expect("subscribe")
    .into_inner();

    // The subscription reaches the publisher a moment after the connect;
    // probe with sequence 0 until a batch comes through.
    let batch1 = kv_events::golden::bytes(kv_events::golden::BATCH1);
    let mut first = None;
    for _ in 0..200 {
        publisher
            .send(kv_events::golden::frame(b"kv", 0, &batch1))
            .await
            .expect("publish");
        if let Ok(item) = tokio::time::timeout(Duration::from_millis(50), stream.message()).await {
            first = Some(item.expect("stream open").expect("a batch"));
            break;
        }
    }
    let first = first.expect("the subscription went live");
    assert_eq!(first.sequence_number, 0);
    assert_eq!(first.events.len(), 4);
    publisher
        .send(kv_events::golden::frame(
            b"kv",
            1,
            &kv_events::golden::bytes(kv_events::golden::BATCH2),
        ))
        .await
        .expect("publish");
    let second = loop {
        let batch = next_batch(&mut stream).await;
        if batch.sequence_number != 0 {
            break batch;
        }
    };
    assert_eq!(second.sequence_number, 1);
    assert_eq!(second.dp_rank, Some(0));
    let stored = match &second.events[0].data {
        Some(common::kv_cache_event::Data::Stored(stored)) => stored,
        other => panic!("expected a stored event, got {other:?}"),
    };
    assert_eq!(stored.parent_block_hash, Some(41));
    assert_eq!(stored.blocks[0].block_hash, 42);
    assert_eq!(stored.blocks[0].token_ids, vec![100, 101]);

    drop(stream);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
    let disconnected = tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(event) = monitor.next().bounded().await {
            if matches!(event, SocketEvent::Disconnected(_)) {
                return true;
            }
        }
        false
    })
    .await
    .expect("the publisher notices the stopped servicer in time");
    assert!(disconnected);
}

mod flush_cache {
    use std::time::Instant;

    use engine_zmq_client::{codec::OpaqueValue, protocol::vllm::request::UtilityCall};

    use super::*;

    const RESET_CALL: &str = "reset_prefix_cache";

    async fn recv_utility(engine: &mut MockEngineInput) -> UtilityCall {
        match engine.recv().await.expect("inbound") {
            EngineInbound::Utility(call) => call,
            other => panic!("expected Utility, got {other:?}"),
        }
    }

    fn request(timeout_s: f32) -> common::FlushCacheRequest {
        common::FlushCacheRequest { timeout_s }
    }

    async fn answer_resets(
        engine_in: &mut MockEngineInput,
        engine_out: &mut MockEngineOutput,
        answer: bool,
    ) -> usize {
        let mut answered = 0;
        while let Ok(Ok(EngineInbound::Utility(call))) =
            tokio::time::timeout(Duration::from_secs(1), engine_in.recv()).await
        {
            engine_out
                .send_utility_reply(0, call.call_id, Ok(OpaqueValue::from(answer)))
                .await
                .expect("reply");
            answered += 1;
        }
        answered
    }

    #[tokio::test]
    async fn starts_and_stops_the_profiler_through_utility_calls() {
        let mut h = harness(model_info(), None).await;
        for (start, expected_args, op_name) in [
            (true, vec![OpaqueValue::from(true)], "Start profiling"),
            (false, vec![OpaqueValue::from(false)], "Stop profiling"),
        ] {
            let answer = async {
                let call = recv_utility(&mut h.engine_in).await;
                h.engine_out
                    .send_utility_reply(0, call.call_id, Ok(OpaqueValue::Nil))
                    .await
                    .unwrap();
                call
            };
            let (response, call) = if start {
                let (response, call) = tokio::join!(
                    h.client
                        .start_profile(common::StartProfileRequest::default()),
                    answer
                );
                (response, call)
            } else {
                let (response, call) =
                    tokio::join!(h.client.stop_profile(common::StopProfileRequest {}), answer);
                (response, call)
            };
            assert_eq!(call.method, "profile");
            assert_eq!(call.args, expected_args);
            assert_eq!(call.client_index, 0);
            let response = response.expect(op_name).into_inner();
            assert!(response.success, "{op_name}");
            assert_eq!(response.message, format!("{op_name} succeeded"));
        }
        let status = h
            .client
            .start_profile(common::StartProfileRequest {
                output_dir: Some("/traces".to_string()),
                num_steps: Some(3),
                ..Default::default()
            })
            .await
            .expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(
            status.message().contains("output_dir, num_steps"),
            "{}",
            status.message()
        );
        assert_engine_idle(&mut h.engine_in).await;
        let (response, ()) = tokio::join!(
            h.client
                .start_profile(common::StartProfileRequest::default()),
            async {
                let call = recv_utility(&mut h.engine_in).await;
                h.engine_out
                    .send_utility_reply(
                        0,
                        call.call_id,
                        Err("Profiler is not enabled.".to_string()),
                    )
                    .await
                    .unwrap();
            }
        );
        let status = response.expect_err("failed");
        assert_eq!(status.code(), Code::Internal);
        assert!(
            status.message().contains("Profiler is not enabled"),
            "{}",
            status.message()
        );
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }

    #[tokio::test]
    async fn resets_the_prefix_cache_through_a_utility_call() {
        let mut h = harness(model_info(), None).await;
        let (response, call) = tokio::join!(h.client.flush_cache(request(0.0)), async {
            let call = recv_utility(&mut h.engine_in).await;
            h.engine_out
                .send_utility_reply(0, call.call_id, Ok(OpaqueValue::from(true)))
                .await
                .unwrap();
            call
        });
        assert_eq!(call.method, RESET_CALL);
        assert_eq!(
            call.args,
            vec![OpaqueValue::from(false), OpaqueValue::from(false)]
        );
        assert_eq!(call.client_index, 0);
        let response = response.expect("flush").into_inner();
        assert!(response.success);
        assert_eq!(
            response.message,
            "Local KV prefix cache flushed successfully"
        );
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }

    #[tokio::test]
    async fn an_immediate_attempt_reports_a_refusal() {
        let mut h = harness(model_info(), None).await;
        let (response, ()) = tokio::join!(h.client.flush_cache(request(0.0)), async {
            let call = recv_utility(&mut h.engine_in).await;
            h.engine_out
                .send_utility_reply(0, call.call_id, Ok(OpaqueValue::from(false)))
                .await
                .unwrap();
        });
        let response = response.expect("a refusal is not an error").into_inner();
        assert!(!response.success);
        assert_eq!(
            response.message,
            "KV prefix cache reset refused; requests may be in flight"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(300), h.engine_in.recv())
                .await
                .is_err(),
            "no retry after an immediate attempt"
        );
    }

    #[tokio::test]
    async fn retries_until_the_deadline_then_times_out() {
        let mut h = harness(model_info(), None).await;
        let started = Instant::now();
        let (status, attempts) = tokio::join!(
            h.client.flush_cache(request(0.45)),
            answer_resets(&mut h.engine_in, &mut h.engine_out, false)
        );
        let status = status.expect_err("deadline");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        assert_eq!(
            status.message(),
            "Flush cache timed out; the engine may still complete an issued reset"
        );
        assert!(attempts >= 2, "{attempts}");
        assert!(started.elapsed() >= Duration::from_millis(450));

        let started = Instant::now();
        let status = h
            .client
            .flush_cache(request(0.2))
            .await
            .expect_err("deadline");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        assert!(started.elapsed() >= Duration::from_millis(200));
        assert_eq!(recv_utility(&mut h.engine_in).await.method, RESET_CALL);
    }

    #[tokio::test]
    async fn an_engine_failure_is_internal() {
        let mut h = harness(model_info(), None).await;
        let failure = "Call to reset_prefix_cache method failed: boom";
        let (status, ()) = tokio::join!(h.client.flush_cache(request(0.0)), async {
            let call = recv_utility(&mut h.engine_in).await;
            h.engine_out
                .send_utility_reply(0, call.call_id, Err(failure.to_string()))
                .await
                .unwrap();
        });
        let status = status.expect_err("engine failure");
        assert_eq!(status.code(), Code::Internal);
        assert!(
            status.message().starts_with("Flush cache failed: "),
            "{status:?}"
        );
        assert!(status.message().ends_with(failure), "{status:?}");
    }

    #[tokio::test]
    async fn rejects_an_invalid_timeout() {
        let mut h = harness(model_info(), None).await;
        for timeout_s in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let status = h
                .client
                .flush_cache(request(timeout_s))
                .await
                .expect_err("invalid timeout_s");
            assert_eq!(status.code(), Code::InvalidArgument, "{timeout_s}");
            assert_eq!(
                status.message(),
                "timeout_s must be finite and non-negative"
            );
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(300), h.engine_in.recv())
                .await
                .is_err()
        );
    }
}

// ---- Embed ----

fn embed_request(id: &str, input_ids: Vec<u32>) -> vllm::EmbedRequest {
    vllm::EmbedRequest {
        request_id: id.to_string(),
        tokenized: Some(vllm::TokenizedInput {
            original_text: String::new(),
            input_ids,
        }),
    }
}

fn pooling_model_info() -> VllmModelInfo {
    VllmModelInfo {
        is_generation: false,
        model_type: "bert".to_string(),
        architectures: vec!["BertModel".to_string()],
        ..model_info()
    }
}

fn pooled_batch(request_id: &str, values: Vec<f32>) -> EngineCoreOutputs {
    EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        outputs: vec![EngineCoreOutput {
            request_id: request_id.into(),
            pooling_output: Some(Box::new(PoolingOutput::new(
                WireTensor::from_f32(vec![values.len()], values).unwrap(),
            ))),
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        finished_requests: Some(BTreeSet::from([request_id.to_string()])),
        ..Default::default()
    })
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex digit"))
        .collect()
}

/// Written by vLLM 0.30.1rc1's own `MsgpackEncoder` for `emb-1`, so not to be regenerated here.
const VLLM_EMBED_OUTPUT_INLINE: &str = "980091dc0012a5656d622d3190c0c093a7666c6f617433329103c70c030000803e0000c0bf0000404000c0c0c0c0c0c0c000c0c0c0c0c0cb415e4c4313f62b42c091a5656d622d31c0c0";
/// `emb-2`'s 96 floats pass vLLM's 256-byte inline threshold, so they ride as aux frame 1.
const VLLM_EMBED_OUTPUT_AUX_FRAME0: &str = "980091dc0012a5656d622d3290c0c093a7666c6f6174333291600100c0c0c0c0c0c0c000c0c0c0c0c0cb415e4c4313f6c03dc091a5656d622d32c0c0";

#[tokio::test]
async fn embed_answers_from_the_engines_pooling_output() {
    let mut h = harness(pooling_model_info(), None).await;
    let (response, request) = tokio::join!(
        h.client
            .embed(embed_request("emb-1", vec![101, 592, 88, 102])),
        async {
            answer_supported_tasks(&mut h.engine_in, &mut h.engine_out, &["embed"]).await;
            let request = recv_add(&mut h.engine_in).await;
            h.engine_out
                .send_frames(vec![Bytes::from(unhex(VLLM_EMBED_OUTPUT_INLINE))])
                .await
                .unwrap();
            request
        }
    );
    assert_eq!(request.request_id, "emb-1");
    assert_eq!(request.prompt_token_ids, Some(vec![101, 592, 88, 102]));
    assert!(request.sampling_params.is_none());
    assert_eq!(request.pooling_params, Some(PoolingParams::embed()));
    let response = response.expect("embed").into_inner();
    assert_eq!(response.embedding, vec![0.25, -1.5, 3.0]);
    assert_eq!(response.prompt_tokens, 4);
    assert_eq!(response.embedding_dim, 3);

    let values: Vec<f32> = (0..96).map(|i| i as f32 / 8.0).collect();
    let aux = Bytes::from(
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    let (response, ()) = tokio::join!(
        h.client.embed(embed_request("emb-2", vec![101, 102])),
        async {
            recv_add(&mut h.engine_in).await;
            h.engine_out
                .send_frames(vec![Bytes::from(unhex(VLLM_EMBED_OUTPUT_AUX_FRAME0)), aux])
                .await
                .unwrap();
        }
    );
    let response = response.expect("embed").into_inner();
    assert_eq!(response.embedding, values);
    assert_eq!(response.embedding_dim, 96);
    assert_eq!(response.prompt_tokens, 2);
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.active_requests, 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn embed_without_tokenized_input_is_invalid() {
    let mut h = harness(pooling_model_info(), None).await;
    for request in [
        vllm::EmbedRequest {
            request_id: "emb-3".to_string(),
            tokenized: None,
        },
        embed_request("emb-4", Vec::new()),
        embed_request("", vec![1, 2]),
    ] {
        let status = h.client.embed(request).await.expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument, "{}", status.message());
    }
    let (response, request) =
        tokio::join!(h.client.embed(embed_request("emb-5", vec![1])), async {
            answer_supported_tasks(&mut h.engine_in, &mut h.engine_out, &["embed"]).await;
            let request = recv_add(&mut h.engine_in).await;
            h.engine_out
                .send_outputs(&pooled_batch("emb-5", vec![1.0, 2.0]))
                .await
                .unwrap();
            request
        });
    assert_eq!(request.request_id, "emb-5");
    assert_eq!(
        response.expect("embed").into_inner().embedding,
        vec![1.0, 2.0]
    );
}

#[tokio::test]
async fn abort_rpc_cancels_an_in_flight_embed() {
    let mut h = harness(pooling_model_info(), None).await;
    let mut aborter = h.client.clone();
    let (response, aborted) = tokio::join!(
        h.client.embed(embed_request("emb-6", vec![1, 2, 3])),
        async {
            answer_supported_tasks(&mut h.engine_in, &mut h.engine_out, &["embed"]).await;
            recv_add(&mut h.engine_in).await;
            aborter
                .abort(vllm::AbortRequest {
                    request_ids: vec!["emb-6".to_string()],
                })
                .await
                .expect("abort");
            recv_abort(&mut h.engine_in).await
        }
    );
    assert_eq!(response.expect_err("aborted").code(), Code::Aborted);
    assert_eq!(aborted, vec!["emb-6".to_string()]);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn embed_and_generate_are_refused_on_the_wrong_runner() {
    let mut h = harness(model_info(), None).await;
    let status = h
        .client
        .embed(embed_request("emb-7", vec![1]))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(status.message(), "This model does not support pooling");
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness(pooling_model_info(), None).await;
    let status = h
        .client
        .generate(generate_request("g1", false, Vec::new()))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(status.message(), "This model does not support generation");
    let (status, ()) = tokio::join!(
        h.client.embed(embed_request("emb-8", vec![1])),
        answer_supported_tasks(&mut h.engine_in, &mut h.engine_out, &["classify", "render"]),
    );
    let status = status.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "Unsupported task: 'embed' Supported tasks: [\"classify\"]"
    );
    let status = h
        .client
        .embed(embed_request("emb-9", vec![1]))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn embed_params_carry_the_pooler_config() {
    let mut model = pooling_model_info();
    model.pooler_use_activation = Some(false);
    model.pooler_dimensions = Some(3);
    let mut h = harness(model, None).await;
    let (response, request) =
        tokio::join!(h.client.embed(embed_request("emb-10", vec![1, 2])), async {
            answer_supported_tasks(&mut h.engine_in, &mut h.engine_out, &["embed"]).await;
            let request = recv_add(&mut h.engine_in).await;
            h.engine_out
                .send_outputs(&pooled_batch("emb-10", vec![1.0, 2.0, 3.0]))
                .await
                .unwrap();
            request
        });
    let params = request.pooling_params.expect("pooling params");
    assert_eq!(params.use_activation, Some(false));
    assert_eq!(params.dimensions, Some(3));
    assert_eq!(
        response.expect("embed").into_inner().embedding,
        vec![1.0, 2.0, 3.0]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

fn media_refs(urls: &[&str]) -> vllm::MediaRefs {
    vllm::MediaRefs {
        items: urls
            .iter()
            .map(|url| vllm::MediaRef {
                modality: common::Modality::Image as i32,
                url: url.to_string(),
                ..Default::default()
            })
            .collect(),
    }
}

fn encoded_features() -> Bytes {
    let features = serde_json::json!([{
        "data": {"pixel_values": {
            "data": ["bfloat16", [4], 1],
            "field": ["batched", {"keep_on_cpu": false}],
        }},
        "modality": "image",
        "identifier": "h0",
        "mm_position": {"offset": 1, "length": 3, "is_embed": null},
        "mm_hash": "h0",
    }]);
    Bytes::from(rmp_serde::to_vec_named(&features).unwrap())
}

fn processed_media() -> ProcessedMedia {
    ProcessedMedia {
        prompt_token_ids: vec![7, 8, 9, 10],
        features: MediaFeatures::Encoded {
            mm_features: Some(encoded_features()),
            aux_frames: vec![Bytes::from_static(&[1, 2, 3, 4, 5, 6, 7, 8])],
            cache_salt: Some("salt".to_string()),
        },
        media_identity: None,
    }
}

struct MockMediaProcessor {
    outcome: Mutex<Result<ProcessedMedia, MediaError>>,
    requests: Mutex<Vec<MediaRequest>>,
    started: Mutex<Vec<Instant>>,
    delay: Duration,
    probe_ok: AtomicBool,
    max_inflight: usize,
    modalities: &'static [&'static str],
    applies_item_hints: bool,
    applies_item_detail: bool,
}

impl MockMediaProcessor {
    fn answering(outcome: Result<ProcessedMedia, MediaError>) -> Arc<Self> {
        Self::slow(outcome, Duration::ZERO, 4)
    }

    fn taking_audio(outcome: Result<ProcessedMedia, MediaError>) -> Arc<Self> {
        Self::build(outcome, Duration::ZERO, 4, ALL_MODALITIES)
    }

    fn applying_hints(outcome: Result<ProcessedMedia, MediaError>) -> Arc<Self> {
        let mut processor = Self::unshared(outcome, Duration::ZERO, 4, PIXEL_MODALITIES);
        processor.applies_item_hints = true;
        processor.applies_item_detail = true;
        Arc::new(processor)
    }

    fn applying_sizing_hints_only(outcome: Result<ProcessedMedia, MediaError>) -> Arc<Self> {
        let mut processor = Self::unshared(outcome, Duration::ZERO, 4, PIXEL_MODALITIES);
        processor.applies_item_hints = true;
        Arc::new(processor)
    }

    fn taking_audio_and_detail(outcome: Result<ProcessedMedia, MediaError>) -> Arc<Self> {
        let mut processor = Self::unshared(outcome, Duration::ZERO, 4, ALL_MODALITIES);
        processor.applies_item_detail = true;
        Arc::new(processor)
    }

    fn slow(
        outcome: Result<ProcessedMedia, MediaError>,
        delay: Duration,
        max_inflight: usize,
    ) -> Arc<Self> {
        Self::build(outcome, delay, max_inflight, PIXEL_MODALITIES)
    }

    fn build(
        outcome: Result<ProcessedMedia, MediaError>,
        delay: Duration,
        max_inflight: usize,
        modalities: &'static [&'static str],
    ) -> Arc<Self> {
        Arc::new(Self::unshared(outcome, delay, max_inflight, modalities))
    }

    fn unshared(
        outcome: Result<ProcessedMedia, MediaError>,
        delay: Duration,
        max_inflight: usize,
        modalities: &'static [&'static str],
    ) -> Self {
        Self {
            outcome: Mutex::new(outcome),
            requests: Mutex::new(Vec::new()),
            started: Mutex::new(Vec::new()),
            delay,
            probe_ok: AtomicBool::new(true),
            max_inflight,
            modalities,
            applies_item_hints: false,
            applies_item_detail: false,
        }
    }

    fn requests(&self) -> Vec<MediaRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn started(&self) -> Vec<Instant> {
        self.started.lock().unwrap().clone()
    }
}

impl MediaProcessor for MockMediaProcessor {
    fn name(&self) -> &str {
        "mock"
    }

    fn schemes(&self) -> String {
        "http,https,data".to_string()
    }

    fn source(&self) -> &str {
        "flag"
    }

    fn max_inflight(&self) -> usize {
        self.max_inflight
    }

    fn modalities(&self) -> &'static [&'static str] {
        self.modalities
    }

    fn applies_item_hints(&self) -> bool {
        self.applies_item_hints
    }

    fn applies_item_detail(&self) -> bool {
        self.applies_item_detail
    }

    fn probe(&self) -> BoxFuture<bool> {
        let ok = self.probe_ok.load(Ordering::Acquire);
        Box::pin(async move { ok })
    }

    fn process(&self, request: MediaRequest) -> BoxFuture<Result<ProcessedMedia, MediaError>> {
        self.requests.lock().unwrap().push(request);
        self.started.lock().unwrap().push(Instant::now());
        let outcome = self.outcome.lock().unwrap().clone();
        let delay = self.delay;
        Box::pin(async move {
            tokio::time::sleep(delay).await;
            outcome
        })
    }
}

#[tokio::test]
async fn media_processed_as_router_batches_is_translated_for_the_engine() {
    let batch = vllm::MultimodalInputs {
        pixel_values: Some(vllm::TensorData {
            shape: vec![1, 4],
            dtype: "uint8".to_string(),
            payload: Some(vllm::tensor_data::Payload::Inline(vec![9, 8, 7, 6].into())),
        }),
        mm_placeholders: vec![vllm::PlaceholderRange {
            offset: 1,
            length: 2,
        }],
        mm_hashes: vec!["h0".to_string()],
        batched_keys: vec!["pixel_values".to_string()],
        modality: common::Modality::Image as i32,
        ..Default::default()
    };
    let processor = MockMediaProcessor::answering(Ok(ProcessedMedia {
        prompt_token_ids: vec![7, 8, 8, 10],
        features: MediaFeatures::Batches(vec![batch]),
        media_identity: None,
    }));
    let mut h = harness_with(model_info(), None, Some(processor)).await;
    let mut request = media_request("mr22");
    request.stream = false;
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    assert_eq!(engine_request.prompt_token_ids, Some(vec![7, 8, 8, 10]));
    let Some(MmFeaturesPayload::Typed(features)) = engine_request.mm_features else {
        panic!(
            "expected typed features, got {:?}",
            engine_request.mm_features
        );
    };
    assert_eq!(features.len(), 1);
    assert_eq!(features[0].mm_hash.as_deref(), Some("h0"));
    assert_eq!(features[0].mm_position.offset, 1);
    assert_eq!(features[0].mm_position.length, 2);
    let item = features[0].data.as_ref().expect("item kwargs");
    let tensor = match item["pixel_values"].data.as_ref().expect("pixel data") {
        MmKwargValue::Tensor(tensor) => tensor,
        other => panic!("expected a tensor, got {other:?}"),
    };
    assert_eq!(tensor.dtype, "uint8");
    assert_eq!(tensor.shape, vec![4]);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn media_refs_are_processed_worker_side_and_relayed_as_encoded() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let mut request = generate_request("mr1", true, Vec::new());
    request.input = Some(vllm::generate_request::Input::Tokenized(
        vllm::TokenizedInput {
            original_text: "describe".to_string(),
            input_ids: vec![1, 2, 3],
        },
    ));
    request.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();

    let frames = h.engine_in.recv_frames().await.expect("add frames");
    assert_eq!(frames.len(), 3, "type, payload, one aux frame");
    let engine_request: EngineCoreRequest = decode_msgpack(&frames[1]).expect("add payload");
    assert_eq!(engine_request.request_id, "mr1");
    assert_eq!(engine_request.prompt_token_ids, Some(vec![7, 8, 9, 10]));
    assert_eq!(engine_request.cache_salt.as_deref(), Some("salt"));
    assert!(engine_request.mm_features.is_some());
    let primary = encoded_features();
    assert!(
        frames[1]
            .windows(primary.len())
            .any(|window| window == primary),
        "the encoder's bytes are relayed verbatim"
    );
    assert_eq!(frames[2], Bytes::from_static(&[1, 2, 3, 4, 5, 6, 7, 8]));

    let seen = processor.requests();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].request_id, "mr1");
    assert_eq!(seen[0].prompt_token_ids, vec![1, 2, 3]);
    assert_eq!(seen[0].prompt_text.as_deref(), Some("describe"));
    assert_eq!(
        seen[0].items,
        vec![MediaRefItem {
            modality: "image".to_string(),
            url: "https://example.com/x.png".to_string(),
            hints: MediaItemHints::default(),
        }]
    );
    assert!(!seen[0].want_identity);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn audio_refs_reach_a_processor_that_takes_them() {
    let processor = MockMediaProcessor::taking_audio(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let mut request = generate_request("mr6", true, Vec::new());
    request.input = Some(vllm::generate_request::Input::Tokenized(
        vllm::TokenizedInput {
            original_text: "transcribe".to_string(),
            input_ids: vec![1, 2, 3],
        },
    ));
    request.media_refs = Some(vllm::MediaRefs {
        items: vec![vllm::MediaRef {
            modality: common::Modality::Audio as i32,
            url: "https://example.com/x.wav".to_string(),
            ..Default::default()
        }],
    });
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();

    let frames = h.engine_in.recv_frames().await.expect("add frames");
    let engine_request: EngineCoreRequest = decode_msgpack(&frames[1]).expect("add payload");
    assert_eq!(engine_request.request_id, "mr6");
    assert_eq!(engine_request.prompt_token_ids, Some(vec![7, 8, 9, 10]));
    assert!(engine_request.mm_features.is_some());

    let seen = processor.requests();
    assert_eq!(seen.len(), 1);
    assert_eq!(
        seen[0].items,
        vec![MediaRefItem {
            modality: "audio".to_string(),
            url: "https://example.com/x.wav".to_string(),
            hints: MediaItemHints::default(),
        }]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn malformed_media_refs_are_refused_before_processing() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let mut twice = generate_request("mr2", false, Vec::new());
    twice.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    twice.mm_inputs = Some(vllm::MultimodalInputs {
        mm_hashes: vec!["h1".to_string()],
        ..Default::default()
    });
    let mut text = generate_request("mr3", false, Vec::new());
    text.input = Some(vllm::generate_request::Input::Text("hi".to_string()));
    text.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    let mut audio = generate_request("mr4", false, Vec::new());
    audio.media_refs = Some(vllm::MediaRefs {
        items: vec![vllm::MediaRef {
            modality: common::Modality::Audio as i32,
            url: "https://example.com/x.wav".to_string(),
            ..Default::default()
        }],
    });
    let mut empty = generate_request("mr5", false, Vec::new());
    empty.media_refs = Some(media_refs(&[""]));
    for (request, needle) in [
        (twice, "cannot be combined"),
        (text, "requires tokenized input"),
        (audio, "takes image and video references, not audio"),
        (empty, "empty url"),
    ] {
        let status = h.client.generate(request).await.expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument, "{}", status.message());
        assert!(status.message().contains(needle), "{}", status.message());
    }
    assert!(processor.requests().is_empty());
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn media_processor_errors_map_to_statuses() {
    for (outcome, code, fault, media_code) in [
        (
            MediaError::Invalid("media_refs[0]: unsupported image".to_string()),
            Code::InvalidArgument,
            None,
            None,
        ),
        (
            MediaError::Unavailable("sidecar_timeout: no result".to_string()),
            Code::Unavailable,
            None,
            None,
        ),
        (
            MediaError::Internal("boom".to_string()),
            Code::Internal,
            None,
            None,
        ),
        (
            MediaError::Media {
                fault: WorkerMediaFault::Client,
                code: "media_fetch_failed",
                message: "HTTP error while fetching media: HTTP status client error (404 Not \
                          Found) for url (https://media.example/missing.png)"
                    .to_string(),
            },
            Code::InvalidArgument,
            Some(WorkerMediaFault::Client),
            Some("media_fetch_failed"),
        ),
        (
            MediaError::Media {
                fault: WorkerMediaFault::Transient,
                code: "media_fetch_failed",
                message: "media fetch timed out after 10s".to_string(),
            },
            Code::Unavailable,
            Some(WorkerMediaFault::Transient),
            Some("media_fetch_failed"),
        ),
        (
            MediaError::Media {
                fault: WorkerMediaFault::Client,
                code: "media_too_large",
                message: "decoded video RGB payload would be 2208384000 bytes, exceeding \
                          SMG_VIDEO_MAX_DECODED_BYTES=1073741824"
                    .to_string(),
            },
            Code::InvalidArgument,
            Some(WorkerMediaFault::Client),
            Some("media_too_large"),
        ),
    ] {
        let processor = MockMediaProcessor::answering(Err(outcome.clone()));
        let mut h = harness_with(model_info(), None, Some(processor)).await;
        let mut request = generate_request("mr6", false, Vec::new());
        request.media_refs = Some(media_refs(&["https://example.com/x.png"]));
        request.kv_transfer_params_json =
            Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
        let status = h.client.generate(request).await.expect_err("refused");
        assert_eq!(status.code(), code, "{outcome:?}");
        assert_eq!(WorkerMediaFault::from_status(&status), fault, "{outcome:?}");
        assert_eq!(
            smg_grpc_client::media_code(&status),
            media_code,
            "{outcome:?}"
        );
        let notice = recv_add(&mut h.engine_in).await;
        assert_eq!(notice.request_id, "mr6");
        assert!(notice.abort_immediately);
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn media_processing_is_capped_and_sheds_beyond_the_cap() {
    let processor = MockMediaProcessor::slow(Ok(processed_media()), Duration::from_millis(1500), 1);
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let request = |id: &str| {
        let mut request = generate_request(id, true, Vec::new());
        request.media_refs = Some(media_refs(&["https://example.com/x.png"]));
        request
    };
    let mut first_client = h.client.clone();
    let mut second_client = h.client.clone();
    let (first, second, third) = tokio::join!(
        first_client.generate(request("mr7")),
        async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            second_client.generate(request("mr8")).await
        },
        async {
            tokio::time::sleep(Duration::from_millis(600)).await;
            h.client.generate(request("mr9")).await
        },
    );
    let status = third.expect_err("shed");
    assert_eq!(status.code(), Code::Unavailable);
    assert!(
        status.message().contains("saturated"),
        "{}",
        status.message()
    );
    let _first = first.expect("first admitted");
    let _second = second.expect("second admitted");
    let mut ids: Vec<String> = Vec::new();
    for _ in 0..2 {
        ids.push(recv_add(&mut h.engine_in).await.request_id);
    }
    ids.sort();
    assert_eq!(ids, vec!["mr7".to_string(), "mr8".to_string()]);
    assert_eq!(processor.requests().len(), 2);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_pd_prefill_side_returns_the_media_identity() {
    let identity = vllm::MediaIdentity {
        prompt_token_ids: vec![7, 8, 9, 10],
        mm_inputs: Some(vllm::MultimodalInputs {
            mm_hashes: vec!["h0".to_string()],
            modality: common::Modality::Image as i32,
            ..Default::default()
        }),
        extra_mm_inputs: Vec::new(),
    };
    let mut processed = processed_media();
    processed.media_identity = Some(identity.clone());
    let processor = MockMediaProcessor::answering(Ok(processed));
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let mut request = generate_request("mr10", true, Vec::new());
    request.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    request.kv_transfer_params_json = Some(r#"{"do_remote_decode":true}"#.to_string());
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let engine_request = recv_add(&mut h.engine_in).await;
    assert_eq!(engine_request.prompt_token_ids, Some(vec![7, 8, 9, 10]));
    assert!(processor.requests()[0].want_identity);
    h.engine_out
        .send_outputs(&batch(
            "mr10",
            vec![5],
            Some(EngineCoreFinishReason::Stop),
            None,
        ))
        .await
        .unwrap();
    let _chunk = stream.message().bounded().await.unwrap().unwrap();
    let done = complete(stream.message().bounded().await.unwrap().unwrap());
    assert_eq!(done.media_identity, Some(identity));
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_advertises_device_side_normalization() {
    let mut model = model_info();
    model.mm_device_do_normalize = true;
    let mut h = harness_with(model, None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(info.mm_device_do_normalize);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_advertises_the_engines_item_limits() {
    let mut model = model_info();
    model.mm_item_limits = "image=8,video=2".to_string();
    let mut h = harness_with(model, None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_item_limits, "image=8,video=2");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness_with(model_info(), None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_item_limits, "");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_advertises_the_engines_encoder_budget() {
    let mut model = model_info();
    model.mm_encoder_budget = 192_000;
    let mut h = harness_with(model, None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_encoder_budget, 192_000);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness_with(model_info(), None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_encoder_budget, 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

/// Where the engine starts a request's grammar on a thinking prompt is a fact
/// of its config the launcher read: advertised with the reasoning parser's
/// name so the Router shapes a forced tool call's grammar as the engine's own
/// server would; a launcher that reported neither advertises neither.
#[tokio::test]
async fn server_info_advertises_where_the_engine_starts_a_grammar() {
    let mut model = model_info();
    model.engine_reasoning_parser = "glm45".to_string();
    model.constrained_decoding_start = "after_reasoning".to_string();
    let mut h = harness_with(model, None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.engine_reasoning_parser, "glm45");
    assert_eq!(info.constrained_decoding_start, "after_reasoning");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness_with(model_info(), None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.engine_reasoning_parser, "");
    assert_eq!(info.constrained_decoding_start, "");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_advertises_the_structural_tag_vocabulary() {
    let mut model = model_info();
    model.structural_tag_vocabulary = "older".to_string();
    let mut h = harness_with(model, None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.structural_tag_vocabulary, "older");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h = harness_with(model_info(), None, None).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.structural_tag_vocabulary, "");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_advertises_a_serving_media_processor() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut vision = model_info();
    vision.supports_vision = true;
    let mut h = harness_with(vision.clone(), None, Some(processor.clone())).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_processor, "mock");
    assert_eq!(info.mm_media_ref_schemes, "http,https,data");
    assert_eq!(info.mm_processor_source, "flag");
    processor.probe_ok.store(false, Ordering::Release);
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_processor, "");
    assert_eq!(info.mm_media_ref_schemes, "");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor)).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_processor, "");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_advertises_item_hints_only_for_a_processor_that_applies_them() {
    let mut vision = model_info();
    vision.supports_vision = true;

    let applying = MockMediaProcessor::applying_hints(Ok(processed_media()));
    let mut h = harness_with(vision.clone(), None, Some(applying.clone())).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(info.mm_item_hints);
    assert!(info.mm_item_detail);
    applying.probe_ok.store(false, Ordering::Release);
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert!(
        !info.mm_item_hints,
        "a processor that is not serving advertises nothing"
    );
    assert!(
        !info.mm_item_detail,
        "a processor that is not serving advertises nothing"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let bridge = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(vision, None, Some(bridge)).await;
    let info = h
        .client
        .get_server_info(vllm::GetServerInfoRequest {})
        .await
        .unwrap()
        .into_inner();
    assert_eq!(info.mm_processor, "mock");
    assert!(!info.mm_item_hints);
    assert!(!info.mm_item_detail);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn hinted_refs_reach_a_processor_that_applies_hints() {
    let processor = MockMediaProcessor::applying_hints(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let image_hints = MediaItemHints {
        max_long_side_pixel: Some(504),
        fps: None,
        detail: Some("low".to_string()),
    };
    let video_hints = MediaItemHints {
        max_long_side_pixel: Some(1008),
        fps: Some(2.0),
        detail: Some("HIGH".to_string()),
    };
    let high_detail_hints = MediaItemHints {
        max_long_side_pixel: None,
        fps: None,
        detail: Some("HIGH".to_string()),
    };
    let default_detail_hints = MediaItemHints {
        max_long_side_pixel: None,
        fps: None,
        detail: Some("DEFAULT".to_string()),
    };
    let reference = |modality: common::Modality, url: &str, hints| {
        let mut reference = vllm::MediaRef {
            modality: modality as i32,
            url: url.to_string(),
            ..Default::default()
        };
        reference.set_item_hints(hints);
        reference
    };
    let mut request = generate_request("mr30", true, Vec::new());
    request.media_refs = Some(vllm::MediaRefs {
        items: vec![
            reference(
                common::Modality::Image,
                "https://example.com/x.png",
                image_hints.clone(),
            ),
            reference(
                common::Modality::Video,
                "https://example.com/x.mp4",
                video_hints,
            ),
            reference(
                common::Modality::Image,
                "https://example.com/h.png",
                high_detail_hints,
            ),
            reference(
                common::Modality::Image,
                "https://example.com/y.png",
                default_detail_hints,
            ),
        ],
    });
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let _ = recv_add(&mut h.engine_in).await;
    let seen = processor.requests();
    assert_eq!(seen.len(), 1);
    assert_eq!(
        seen[0].items,
        vec![
            MediaRefItem {
                modality: "image".to_string(),
                url: "https://example.com/x.png".to_string(),
                hints: image_hints,
            },
            MediaRefItem {
                modality: "video".to_string(),
                url: "https://example.com/x.mp4".to_string(),
                hints: MediaItemHints {
                    max_long_side_pixel: Some(1008),
                    fps: Some(2.0),
                    detail: Some("high".to_string()),
                },
            },
            MediaRefItem {
                modality: "image".to_string(),
                url: "https://example.com/h.png".to_string(),
                hints: MediaItemHints {
                    max_long_side_pixel: None,
                    fps: None,
                    detail: Some("high".to_string()),
                },
            },
            MediaRefItem {
                modality: "image".to_string(),
                url: "https://example.com/y.png".to_string(),
                hints: MediaItemHints {
                    max_long_side_pixel: None,
                    fps: None,
                    detail: Some("auto".to_string()),
                },
            },
        ]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_processor_that_applies_no_hints_refuses_a_hinted_reference() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    for (max_long_side_pixel, fps) in [(Some(504), None), (None, Some(2.0))] {
        let mut request = generate_request("mr31", false, Vec::new());
        request.media_refs = Some(vllm::MediaRefs {
            items: vec![vllm::MediaRef {
                modality: common::Modality::Video as i32,
                url: "https://example.com/x.mp4".to_string(),
                max_long_side_pixel,
                fps,
                detail: None,
            }],
        });
        let status = h.client.generate(request).await.expect_err("refused");
        assert_eq!(status.code(), Code::InvalidArgument, "{}", status.message());
        assert!(
            status
                .message()
                .contains("does not apply per-item hints (max_long_side_pixel, fps)")
                && status.message().contains("--mm-processor smg"),
            "{}",
            status.message()
        );
    }
    assert!(processor.requests().is_empty());
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn detail_refs_require_capability_valid_values_and_visual_modality() {
    let sizing_only = MockMediaProcessor::applying_sizing_hints_only(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(sizing_only.clone())).await;
    let mut req = generate_request("mr32", false, Vec::new());
    req.media_refs = Some(vllm::MediaRefs {
        items: vec![vllm::MediaRef {
            modality: common::Modality::Image as i32,
            url: "https://example.com/x.png".to_string(),
            detail: Some("low".to_string()),
            ..Default::default()
        }],
    });
    let status = h.client.generate(req).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status.message().contains("does not apply per-item detail")
            && status.message().contains("--mm-processor smg"),
        "{}",
        status.message()
    );
    assert!(sizing_only.requests().is_empty());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let capable = MockMediaProcessor::applying_hints(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(capable.clone())).await;
    for invalid in ["", "ultra", "medium"] {
        let mut req = generate_request("mr33", false, Vec::new());
        req.media_refs = Some(vllm::MediaRefs {
            items: vec![vllm::MediaRef {
                modality: common::Modality::Image as i32,
                url: "https://example.com/x.png".to_string(),
                detail: Some(invalid.to_string()),
                ..Default::default()
            }],
        });
        let status = h.client.generate(req).await.expect_err("invalid detail");
        assert_eq!(status.code(), Code::InvalidArgument, "{invalid:?}");
        assert!(
            status.message().contains("unsupported detail option"),
            "{}",
            status.message()
        );
    }
    assert!(capable.requests().is_empty());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let audio_proc = MockMediaProcessor::taking_audio_and_detail(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(audio_proc.clone())).await;
    let mut req = generate_request("mr34", false, Vec::new());
    req.media_refs = Some(vllm::MediaRefs {
        items: vec![vllm::MediaRef {
            modality: common::Modality::Audio as i32,
            url: "https://example.com/x.wav".to_string(),
            detail: Some("low".to_string()),
            ..Default::default()
        }],
    });
    let status = h
        .client
        .generate(req)
        .await
        .expect_err("audio detail refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(
        status
            .message()
            .contains("detail is supported for image and video references only, not audio"),
        "{}",
        status.message()
    );
    assert!(audio_proc.requests().is_empty());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

fn media_request(id: &str) -> vllm::GenerateRequest {
    let mut request = generate_request(id, true, Vec::new());
    request.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    request
}

#[tokio::test]
async fn a_cancelled_wait_frees_its_place_in_the_queue() {
    let processor = MockMediaProcessor::slow(Ok(processed_media()), Duration::from_millis(1500), 1);
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let mut first_client = h.client.clone();
    let mut second_client = h.client.clone();
    let (first, (), third) = tokio::join!(
        first_client.generate(media_request("mr14")),
        async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            let _ = tokio::time::timeout(
                Duration::from_millis(100),
                second_client.generate(media_request("mr15")),
            )
            .await;
        },
        async {
            tokio::time::sleep(Duration::from_millis(700)).await;
            h.client.generate(media_request("mr16")).await
        },
    );
    let _first = first.expect("first admitted");
    let _third = third.expect("admitted once the cancelled waiter left the queue");
    let mut ids = Vec::new();
    for _ in 0..2 {
        ids.push(recv_add(&mut h.engine_in).await.request_id);
    }
    ids.sort();
    assert_eq!(ids, vec!["mr14".to_string(), "mr16".to_string()]);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_abandoned_request_keeps_its_slot_until_the_processor_finishes() {
    let processor = MockMediaProcessor::slow(Ok(processed_media()), Duration::from_millis(1200), 1);
    let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
    let mut first_client = h.client.clone();
    let ((), second) = tokio::join!(
        async {
            let _ = tokio::time::timeout(
                Duration::from_millis(200),
                first_client.generate(media_request("mr17")),
            )
            .await;
        },
        async {
            tokio::time::sleep(Duration::from_millis(400)).await;
            h.client.generate(media_request("mr18")).await
        },
    );
    let _second = second.expect("admitted");
    let started = processor.started();
    assert_eq!(started.len(), 2);
    assert!(
        started[1].duration_since(started[0]) >= Duration::from_millis(1100),
        "the second request waited for the abandoned slot: {:?}",
        started[1].duration_since(started[0])
    );
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "mr18");
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_cancelled_decode_side_still_notifies_the_engine() {
    let processor = MockMediaProcessor::slow(Ok(processed_media()), Duration::from_millis(1500), 4);
    let mut h = harness_with(model_info(), None, Some(processor)).await;
    let mut request = media_request("mr19");
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
    let _ = tokio::time::timeout(Duration::from_millis(200), h.client.generate(request)).await;
    let notice = recv_add(&mut h.engine_in).await;
    assert_eq!(notice.request_id, "mr19");
    assert!(notice.abort_immediately);
    assert_eq!(
        notice
            .sampling_params
            .expect("sampling params")
            .extra_args
            .expect("extra_args")["kv_transfer_params"]["remote_block_ids"],
        serde_json::json!([3])
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn greedy_sampling_with_several_choices_is_refused_before_the_fan_out() {
    let mut h = harness(model_info(), None).await;
    let mut request = generate_request("g2", false, Vec::new());
    if let Some(params) = request.sampling_params.as_mut() {
        params.n = 2;
        params.temperature = Some(0.0);
    }
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(
        status.message(),
        "n must be 1 when using greedy sampling, got 2."
    );
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_decode_side_refused_after_its_media_still_notifies_the_engine() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor)).await;
    let mut request = media_request("mr20");
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
    if let Some(params) = request.sampling_params.as_mut() {
        params.top_p = 2.0;
    }
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    let notice = recv_add(&mut h.engine_in).await;
    assert_eq!(notice.request_id, "mr20");
    assert!(notice.abort_immediately);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["mr20".to_string()]);
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_caller_leaving_an_admitted_decode_side_sends_no_notice() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = harness_with(model_info(), None, Some(processor)).await;
    let mut request = media_request("mr21");
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
    let stream = h
        .client
        .generate(request)
        .await
        .expect("admitted")
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "mr21");
    drop(stream);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["mr21".to_string()]);
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_engine_that_never_dials_in_fails_the_link_at_the_startup_bound() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_startup_timeout = Duration::from_millis(300);
    let server = VllmServicerServer::start(config).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let error = loop {
        if let Some(error) = server.last_error().unwrap() {
            break error;
        }
        assert!(Instant::now() < deadline, "no link failure reported");
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(error.contains("timed out"), "{error}");
    assert!(
        error.starts_with("vLLM engine connection failed: "),
        "{error}"
    );
    assert!(!server.engine_ready());
    assert!(
        server.running(),
        "the server keeps answering after the link failed"
    );

    server.stop(Duration::from_secs(5)).unwrap();
    assert_handshake_released(&handshake).await;
}

#[tokio::test]
async fn stop_exports_the_last_span() {
    use opentelemetry_otlp::OTEL_EXPORTER_OTLP_TRACES_PROTOCOL;
    use opentelemetry_proto::tonic::{
        collector::trace::v1::{
            trace_service_server::{TraceService, TraceServiceServer},
            ExportTraceServiceRequest, ExportTraceServiceResponse,
        },
        common::v1::any_value::Value,
    };
    use tokio::{net::TcpListener, sync::mpsc};
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::{Request, Response, Status};

    struct Collector(mpsc::UnboundedSender<ExportTraceServiceRequest>);

    #[tonic::async_trait]
    impl TraceService for Collector {
        async fn export(
            &self,
            request: Request<ExportTraceServiceRequest>,
        ) -> Result<Response<ExportTraceServiceResponse>, Status> {
            self.0.send(request.into_inner()).unwrap();
            Ok(Response::new(ExportTraceServiceResponse::default()))
        }
    }

    // The collector speaks gRPC only: unless the shell pins gRPC, a process of its own does.
    if std::env::var(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL).as_deref() != Ok("grpc") {
        let this = std::env::current_exe().expect("this executable");
        let child = std::process::Command::new(this)
            .args(["--exact", "vllm::tests::stop_exports_the_last_span"])
            .env(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL, "grpc")
            .output()
            .expect("the run over gRPC");
        let said = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && said.contains("1 passed"),
            "{said}"
        );
        return;
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut model = model_info();
    model.otlp_traces_endpoint = Some(listener.local_addr().unwrap().to_string());
    let (exported, mut exports) = mpsc::unbounded_channel();
    #[expect(clippy::disallowed_methods, reason = "aborted at the end of the test")]
    let collector = tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(TraceServiceServer::new(Collector(exported)))
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let mut h = harness(model, None).await;
    let mut stream = h
        .client
        .generate(generate_request("last", false, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let done = batch("last", vec![7], Some(EngineCoreFinishReason::Length), None);
    h.engine_out.send_outputs(&done).await.unwrap();
    assert!(stream.message().bounded().await.unwrap().is_some());

    let stop = tokio::task::spawn_blocking(move || h.server.stop(Duration::from_secs(20)));
    stop.bounded().await.unwrap().expect("clean stop");
    let export = exports.try_recv().expect("an export before stop returned");
    let span = &export.resource_spans[0].scope_spans[0].spans[0];
    assert_eq!(span.name, "llm_request");
    let mut attributes = span.attributes.iter();
    let id = attributes.find(|a| a.key == "gen_ai.request.id");
    let id = id.and_then(|a| a.value.clone()?.value);
    assert_eq!(id, Some(Value::StringValue("last".into())));
    collector.abort();
}

#[tokio::test]
async fn trace_init_failure_does_not_block_engine_connection() {
    let mut model = model_info();
    model.otlp_traces_endpoint = Some("invalid://collector".into());
    let h = harness(model, None).await;
    assert!(h.server.state.trace.get().is_none());
}

#[tokio::test]
async fn a_stop_during_the_handshake_wait_releases_the_handshake_endpoint() {
    use opentelemetry::trace::{Span, Tracer};
    use opentelemetry_otlp::OTEL_EXPORTER_OTLP_TRACES_PROTOCOL;

    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    let collector = match std::env::var(OTEL_EXPORTER_OTLP_TRACES_PROTOCOL).as_deref() {
        Ok("http/protobuf") => "http://127.0.0.1:1/v1/traces",
        _ => "grpc://127.0.0.1:1",
    };
    config.model.otlp_traces_endpoint = Some(collector.into());
    let server = VllmServicerServer::start(config).unwrap();
    let endpoint = handshake.trim_start_matches("ipc://").to_string();
    wait_until(|| fs::metadata(&endpoint).is_ok()).await;
    assert!(
        server.last_error().unwrap().is_none(),
        "the link is still waiting for the engine"
    );

    let tracer = &server.state.trace.get().unwrap().tracer;
    assert!(tracer.start("before").span_context().is_valid());
    server.stop(Duration::from_secs(5)).unwrap();
    assert!(!tracer.start("after").span_context().is_valid());
    assert!(
        fs::metadata(&endpoint).is_err(),
        "the handshake endpoint file outlived stop"
    );
    assert_handshake_released(&handshake).await;
}

#[tokio::test]
async fn a_stop_leaves_no_public_or_live_socket_and_the_next_start_keeps_its_own() {
    use std::os::unix::net::UnixStream;

    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    for connected in [false, true].repeat(10) {
        let server =
            VllmServicerServer::start(config(dir.path(), &handshake, model_info())).unwrap();
        let endpoint = handshake.trim_start_matches("ipc://");
        wait_until(|| fs::metadata(endpoint).is_ok()).await;
        let mut engine = None;
        if connected {
            let id = EngineId::from_engine_index(0);
            let dialed = connect_to_frontend(&handshake, id, ready_response()).await;
            engine = Some(dialed.expect("mock engine handshake"));
            wait_until(|| server.engine_ready()).await;
        }

        server.stop(Duration::from_secs(5)).unwrap();
        let left: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .map(|file| file.unwrap().file_name().into_string().unwrap())
            .collect();
        let public: Vec<_> = left.iter().filter(|n| !n.starts_with(".smg-")).collect();
        assert!(
            public.is_empty(),
            "connected: {connected}, public left: {public:?}"
        );
        for side in &left {
            assert!(
                UnixStream::connect(dir.path().join(side)).is_err(),
                "connected: {connected}, live side left: {side}"
            );
        }
        drop(engine);
    }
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
    let server = VllmServicerServer::start(config).unwrap();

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
        fs::metadata(&endpoint).is_err(),
        "the handshake endpoint file outlived stop"
    );
}

#[tokio::test]
async fn a_slow_engine_stays_linked_while_the_launcher_reports_it_alive() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let silence = Duration::from_millis(300);
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_startup_timeout = silence;
    let server = Arc::new(VllmServicerServer::start(config).unwrap());
    let _alive = reported_alive(server.clone(), VllmServicerServer::note_engine_alive);
    let loading = hello(&handshake, EngineId::from_engine_index(0))
        .bounded()
        .await
        .expect("HELLO answered with INIT");
    tokio::time::sleep(4 * silence).await;
    assert_eq!(
        server.last_error().unwrap(),
        None,
        "the link gave up on a living engine"
    );
    assert!(!server.engine_ready());

    let engine = loading
        .ready(ready_response())
        .bounded()
        .await
        .expect("READY and registration accepted");
    wait_until(|| server.engine_ready()).await;
    let (mut engine_in, _engine_out) = engine.split();
    assert_engine_idle(&mut engine_in).await;
    server.stop(Duration::from_secs(5)).unwrap();
}

#[tokio::test]
async fn an_engine_that_falls_silent_after_hello_fails_the_link_at_the_bound() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let silence = Duration::from_millis(300);
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_startup_timeout = silence;
    let server = Arc::new(VllmServicerServer::start(config).unwrap());
    let alive = reported_alive(server.clone(), VllmServicerServer::note_engine_alive);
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
    // Read before the start, which the ceiling counts from.
    let started = Instant::now();
    let server = Arc::new(VllmServicerServer::start(config).unwrap());
    // The engine does not dial in: a dial-in would race the ceiling at this host's pace.
    let _alive = reported_alive(server.clone(), VllmServicerServer::note_engine_alive);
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

#[tokio::test]
async fn concurrent_streams_keep_their_own_chunk_sequences() {
    const STREAMS: usize = 48;
    const STEPS: u32 = 6;
    fn token(stream: usize, step: u32) -> u32 {
        1000 + u32::try_from(stream).unwrap() * 16 + step
    }
    let mut h = harness(model_info(), None).await;
    let mut streams = Vec::with_capacity(STREAMS);
    let mut ids = BTreeSet::new();
    for i in 0..STREAMS {
        let mut request = generate_request(&format!("c{i}"), true, Vec::new());
        request.sampling_params.as_mut().unwrap().max_tokens = Some(STEPS);
        streams.push(
            h.client
                .generate(request)
                .await
                .expect("generate")
                .into_inner(),
        );
        // Drain each ADD before opening the next stream: a socket buffer need not hold all 48
        // requests (in particular on macOS).
        ids.insert(recv_add(&mut h.engine_in).await.request_id);
    }
    assert_eq!(ids.len(), STREAMS);
    for step in 0..STEPS {
        let last = step + 1 == STEPS;
        let outputs = (0..STREAMS)
            .map(|i| EngineCoreOutput {
                request_id: format!("c{i}").into(),
                new_token_ids: vec![token(i, step)],
                finish_reason: last.then_some(EngineCoreFinishReason::Length),
                ..Default::default()
            })
            .collect();
        h.engine_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                outputs,
                finished_requests: last.then(|| ids.clone()),
                ..Default::default()
            }))
            .await
            .unwrap();
    }
    for (i, stream) in streams.iter_mut().enumerate() {
        let expected: Vec<u32> = (0..STEPS).map(|step| token(i, step)).collect();
        let mut got = Vec::new();
        loop {
            let message = stream
                .message()
                .bounded()
                .await
                .unwrap()
                .expect("a stream ends with its Complete");
            match message.response {
                Some(vllm::generate_response::Response::Chunk(chunk)) => {
                    got.extend(chunk.token_ids);
                }
                Some(vllm::generate_response::Response::Complete(done)) => {
                    assert_eq!(done.output_ids, expected, "stream {i}");
                    assert_eq!(done.finish_reason, "length", "stream {i}");
                    assert_eq!(done.completion_tokens, STEPS, "stream {i}");
                    break;
                }
                other => panic!("stream {i}: unexpected response {other:?}"),
            }
        }
        assert_eq!(
            got, expected,
            "stream {i}: the chunks are its tokens, in order"
        );
        assert!(stream.message().bounded().await.unwrap().is_none());
    }
}

#[tokio::test]
async fn a_shutdown_ends_an_open_stream_with_unavailable_not_an_abort_completion() {
    let mut h = harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("r9", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    h.engine_out
        .send_outputs(&batch("r9", vec![10], None, None))
        .await
        .unwrap();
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
    h.engine_out
        .send_outputs(&batch(
            "r11",
            vec![10],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .unwrap();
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
        None,
    )
    .await
    .expect("generate");
    recv_add(&mut h.engine_in).await;
    h.engine_out
        .send_outputs(&batch(
            "r12",
            vec![10],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .unwrap();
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
async fn expanded_context_rejection_preserves_pd_cleanup() {
    for remote_prefill in [false, true] {
        let mut media = processed_media();
        media.prompt_token_ids = vec![7; 1_049_692];
        let processor = MockMediaProcessor::answering(Ok(media));
        let mut h = harness_with(model_info(), None, Some(processor.clone())).await;
        let mut request = media_request("oversized");
        request.sampling_params.as_mut().unwrap().max_tokens = Some(16_384);
        if remote_prefill {
            request.kv_transfer_params_json =
                Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
        }
        let status = h
            .client
            .generate(request)
            .await
            .expect_err("expanded input refused");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains("1049692"));
        assert!(status.message().contains("1048576"));
        if remote_prefill {
            let notice = recv_add(&mut h.engine_in).await;
            assert_eq!(notice.request_id, "oversized");
            assert!(notice.abort_immediately);
            assert_eq!(notice.prompt_token_ids.as_deref(), Some(&[0][..]));
            assert_eq!(
                recv_abort(&mut h.engine_in).await,
                vec!["oversized".to_string()]
            );
        }
        assert_engine_idle(&mut h.engine_in).await;
        assert!(h.server.engine_ready());
        *processor.outcome.lock().unwrap() = Ok(processed_media());
        let _stream = h
            .client
            .generate(media_request("oversized"))
            .await
            .expect("healthy request after refusal")
            .into_inner();
        let accepted = recv_add(&mut h.engine_in).await;
        assert!(!accepted.abort_immediately);
        assert_eq!(accepted.prompt_token_ids, Some(vec![7, 8, 9, 10]));
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn drain_refuses_new_decode_requests_but_keeps_the_rejection_notice() {
    let mut h = harness(model_info(), None).await;
    h.server.set_serving(false);
    assert_eq!(h.server.active_requests(), 0);
    let mut request = generate_request("draining", true, Vec::new());
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
    let status = h.client.generate(request).await.expect_err("draining");
    assert_eq!(status.code(), Code::Unavailable);
    let notice = recv_add(&mut h.engine_in).await;
    assert_eq!(notice.request_id, "draining");
    assert!(notice.abort_immediately);
    assert_eq!(h.server.active_requests(), 0);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

fn decode_side_on(connector: &str) -> VllmModelInfo {
    let mut model = model_info();
    model.kv_connector = connector.to_string();
    model.kv_role = "kv_consumer".to_string();
    model.kv_engine_id = "decode-engine".to_string();
    model.pd_local_tail = 1;
    model.runs_mooncake = connector == "MooncakeConnector";
    model
}

fn wrapper_projected_decode_side(runs_mooncake: bool) -> VllmModelInfo {
    let mut model = decode_side_on("MultiConnector");
    model.kv_engine_id = "eng-d".to_string();
    model.runs_mooncake = runs_mooncake;
    model
}

fn refused_decode_request(id: &str) -> vllm::GenerateRequest {
    let mut request = generate_request(id, true, Vec::new());
    request.sampling_params.as_mut().unwrap().temperature = Some(-1.0);
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
    request
}

#[tokio::test]
async fn a_nixl_decode_side_refused_before_the_engine_still_sends_the_notice() {
    let mut h = harness(decode_side_on("NixlConnector"), None).await;
    let status = h
        .client
        .generate(refused_decode_request("pd-nixl"))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    let notice = recv_add(&mut h.engine_in).await;
    assert_eq!(notice.request_id, "pd-nixl");
    assert!(notice.abort_immediately);
    assert_eq!(notice.prompt_token_ids.as_deref(), Some(&[0][..]));
    assert_eq!(
        recv_abort(&mut h.engine_in).await,
        vec!["pd-nixl".to_string()]
    );
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_mooncake_decode_side_withholds_the_notice_with_one_warning_line() {
    let logs = captured_logs();
    let mut h = harness(decode_side_on("MooncakeConnector"), None).await;
    let status = h
        .client
        .generate(refused_decode_request("pd-mooncake"))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_engine_idle(&mut h.engine_in).await;
    let lines = logs.lines_containing("pd-mooncake");
    assert_eq!(lines.len(), 1, "one warning line: {lines:?}");
    assert!(lines[0].contains("WARN"), "{}", lines[0]);
    assert!(
        lines[0].contains("KV-transfer rejection notice withheld on the Mooncake connector"),
        "{}",
        lines[0]
    );
    let _stream = h
        .client
        .generate(generate_request("pd-mooncake", true, Vec::new()))
        .await
        .expect("the refused id is free again")
        .into_inner();
    let accepted = recv_add(&mut h.engine_in).await;
    assert_eq!(accepted.request_id, "pd-mooncake");
    assert!(!accepted.abort_immediately);
    assert_eq!(logs.lines_containing("pd-mooncake").len(), 1);
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_wrapper_projected_decode_side_that_runs_mooncake_withholds_the_notice() {
    let logs = captured_logs();
    let mut h = harness(wrapper_projected_decode_side(true), None).await;
    let status = h
        .client
        .generate(refused_decode_request("pd-wrapper-mooncake"))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_engine_idle(&mut h.engine_in).await;
    let lines = logs.lines_containing("pd-wrapper-mooncake");
    assert_eq!(lines.len(), 1, "one warning line: {lines:?}");
    assert!(lines[0].contains("WARN"), "{}", lines[0]);
    assert!(
        lines[0].contains("KV-transfer rejection notice withheld on the Mooncake connector"),
        "{}",
        lines[0]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_wrapper_projected_decode_side_without_a_mooncake_child_still_sends_the_notice() {
    let mut h = harness(wrapper_projected_decode_side(false), None).await;
    let status = h
        .client
        .generate(refused_decode_request("pd-wrapper-nixl"))
        .await
        .expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument);
    let notice = recv_add(&mut h.engine_in).await;
    assert_eq!(notice.request_id, "pd-wrapper-nixl");
    assert!(notice.abort_immediately);
    assert_eq!(
        recv_abort(&mut h.engine_in).await,
        vec!["pd-wrapper-nixl".to_string()]
    );
    assert_engine_idle(&mut h.engine_in).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_cancelled_mooncake_decode_side_withholds_the_notice() {
    let logs = captured_logs();
    let processor = MockMediaProcessor::slow(Ok(processed_media()), Duration::from_millis(1500), 4);
    let mut h = harness_with(decode_side_on("MooncakeConnector"), None, Some(processor)).await;
    let mut request = media_request("mr-mooncake");
    request.kv_transfer_params_json =
        Some(r#"{"do_remote_prefill":true,"remote_block_ids":[3]}"#.to_string());
    let _ = tokio::time::timeout(Duration::from_millis(200), h.client.generate(request)).await;
    wait_until(|| !logs.lines_containing("mr-mooncake").is_empty()).await;
    assert_engine_idle(&mut h.engine_in).await;
    let lines = logs.lines_containing("mr-mooncake");
    assert_eq!(lines.len(), 1, "one warning line: {lines:?}");
    assert!(
        lines[0].contains("withheld on the Mooncake connector"),
        "{}",
        lines[0]
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_configured_silence_bound_and_prefill_allowance_reach_the_engine_link() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let window = Duration::from_millis(300);
    let allowance = Duration::from_secs(3);
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.engine_silence_timeout = window;
    config.servicer.engine_prefill_tokens_per_sec = 1;
    let server = VllmServicerServer::start(config).unwrap();
    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_response())
        .await
        .expect("mock engine handshake");
    wait_until(|| server.engine_ready()).await;
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let (mut engine_in, _engine_out) = engine.split();
    let started = Instant::now();
    let mut stream = client
        .generate(generate_request("r-silent", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    assert_eq!(
        recv_add(&mut engine_in).await.prompt_token_ids,
        Some(vec![1, 2, 3])
    );
    let status = stream
        .message()
        .bounded()
        .await
        .expect_err("an engine silent past the window and the allowance is dead");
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

async fn metrics_harness(model: VllmModelInfo, tokenizer: Option<Arc<dyn Tokenizer>>) -> Harness {
    metrics_harness_with(model, tokenizer, None).await
}

async fn metrics_harness_with(
    model: VllmModelInfo,
    tokenizer: Option<Arc<dyn Tokenizer>>,
    media_processor: Option<Arc<dyn MediaProcessor>>,
) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model);
    config.servicer.metrics_bind_address = Some("127.0.0.1:0".to_string());
    config.media_processor = media_processor;
    started(dir, handshake, config, tokenizer).await
}

fn scrape(server: &VllmServicerServer) -> String {
    let address = server
        .metrics_address()
        .expect("a metrics listener")
        .parse()
        .expect("a socket address");
    let (status, body) = http_get(address, "/metrics");
    assert_eq!(status, 200);
    body
}

#[tokio::test]
async fn media_processing_records_its_families() {
    let processor = MockMediaProcessor::answering(Ok(processed_media()));
    let mut h = metrics_harness_with(model_info(), None, Some(processor.clone())).await;
    let mut request = generate_request("mm-m1", true, Vec::new());
    request.input = Some(vllm::generate_request::Input::Tokenized(
        vllm::TokenizedInput {
            original_text: "describe".to_string(),
            input_ids: vec![1, 2, 3],
        },
    ));
    request.media_refs = Some(media_refs(&[
        "https://example.com/x.png",
        "https://example.com/y.png",
    ]));
    let _stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let _frames = h.engine_in.recv_frames().await.expect("add frames");
    let mut audio = generate_request("mm-m2", false, Vec::new());
    audio.media_refs = Some(vllm::MediaRefs {
        items: vec![vllm::MediaRef {
            modality: common::Modality::Audio as i32,
            url: "https://example.com/x.wav".to_string(),
            ..Default::default()
        }],
    });
    let status = h.client.generate(audio).await.expect_err("refused");
    assert_eq!(status.code(), Code::InvalidArgument, "{}", status.message());

    let body = scrape(&h.server);
    let items = "smg_servicer_media_items_per_request";
    assert_eq!(
        sample(&body, &format!("{items}_count"), "modality=\"image\""),
        1.0
    );
    assert_eq!(
        sample(&body, &format!("{items}_sum"), "modality=\"image\""),
        2.0
    );
    assert_eq!(
        sample(&body, &format!("{items}_count"), "modality=\"audio\""),
        1.0
    );
    let stages = "smg_servicer_media_processing_seconds_count";
    assert_eq!(sample(&body, stages, "stage=\"wait\""), 1.0);
    assert_eq!(sample(&body, stages, "stage=\"process\""), 1.0);
    let outcomes = "smg_servicer_media_requests_total";
    assert_eq!(sample(&body, outcomes, "outcome=\"ok\""), 1.0);
    assert_eq!(sample(&body, outcomes, "outcome=\"refused\""), 1.0);
    assert!(
        body.contains("# TYPE smg_servicer_media_processing_seconds histogram"),
        "{body}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_spent_media_budget_is_refused_not_failed() {
    let processor = MockMediaProcessor::answering(Err(MediaError::ResourceExhausted(
        "media CPU budget exhausted".to_string(),
    )));
    let mut h = metrics_harness_with(model_info(), None, Some(processor)).await;
    let mut request = generate_request("mm-m3", false, Vec::new());
    request.media_refs = Some(media_refs(&["https://example.com/x.png"]));
    let status = h.client.generate(request).await.expect_err("refused");
    assert_eq!(
        status.code(),
        Code::ResourceExhausted,
        "{}",
        status.message()
    );

    let body = scrape(&h.server);
    let outcomes = "smg_servicer_media_requests_total";
    assert_eq!(sample(&body, outcomes, "outcome=\"refused\""), 1.0);
    assert_eq!(sample(&body, outcomes, "outcome=\"internal\""), 0.0);
    assert_eq!(
        sample(
            &body,
            "smg_servicer_request_errors_total",
            "code=\"resource_exhausted\""
        ),
        1.0
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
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

fn batch_with_prefill(
    request_id: &str,
    tokens: Vec<u32>,
    finish: Option<EngineCoreFinishReason>,
    prompt_tokens: u32,
    cached_tokens: u32,
) -> EngineCoreOutputs {
    let mut outputs = batch(request_id, tokens, finish, None);
    if let EngineCoreOutputs::RequestBatch(batch) = &mut outputs {
        batch.outputs[0].prefill_stats = Some(PrefillStats {
            num_prompt_tokens: prompt_tokens,
            num_cached_tokens: cached_tokens,
            ..Default::default()
        });
    }
    outputs
}

const GOLDEN_SCRAPE: &str = r#"
# HELP smg_servicer_e2e_request_latency_seconds Seconds from a request's arrival at the servicer to the end of its stream.
# HELP smg_servicer_generation_tokens_total Generated tokens streamed to callers.
# HELP smg_servicer_inter_token_latency_seconds Seconds between consecutive output chunks of a choice, per token when a chunk carries several (servicer clock; sampled above a pending-observation bound).
# HELP smg_servicer_kv_transfer_bytes_total KV transfer bytes moved.
# HELP smg_servicer_kv_transfer_duration_seconds Seconds per completed KV connector transfer.
# HELP smg_servicer_kv_transfer_expired_total KV-expired requests.
# HELP smg_servicer_kv_transfer_failures_total Failed KV transfers.
# HELP smg_servicer_metrics_dropped_total Observations dropped above a pending bound, by family.
# HELP smg_servicer_metrics_scrape_seconds How long the last scrape took to render.
# HELP smg_servicer_metrics_scrapes_total Scrapes answered, by HTTP status code.
# HELP smg_servicer_preemptions_total Engine request preemptions.
# HELP smg_servicer_prompt_tokens_cached_by_source_total Prompt tokens found cached at admission, by the cache tier that supplied them, as vLLM's vllm:prompt_tokens_cached_by_source: device, host, disk, p2p or external_unspecified (no tier named, one this servicer does not know, or a vLLM before 0.32).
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
# TYPE smg_servicer_kv_transfer_bytes_total counter
# TYPE smg_servicer_kv_transfer_duration_seconds histogram
# TYPE smg_servicer_kv_transfer_expired_total counter
# TYPE smg_servicer_kv_transfer_failures_total counter
# TYPE smg_servicer_metrics_dropped_total counter
# TYPE smg_servicer_metrics_scrape_seconds gauge
# TYPE smg_servicer_metrics_scrapes_total counter
# TYPE smg_servicer_preemptions_total counter
# TYPE smg_servicer_prompt_tokens_cached_by_source_total counter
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
smg_servicer_e2e_request_latency_seconds_count{model="served",wire="vllm",rank="0"} 5
smg_servicer_e2e_request_latency_seconds_sum{model="served",wire="vllm",rank="0"} <v>
smg_servicer_generation_tokens_total{model="served",wire="vllm",rank="0"} 8
smg_servicer_inter_token_latency_seconds_count{model="served",wire="vllm",rank="0"} 2
smg_servicer_inter_token_latency_seconds_sum{model="served",wire="vllm",rank="0"} <v>
smg_servicer_kv_transfer_bytes_total{model="served",wire="vllm",rank="0"} 0
smg_servicer_kv_transfer_duration_seconds_count{model="served",wire="vllm",rank="0"} 0
smg_servicer_kv_transfer_duration_seconds_sum{model="served",wire="vllm",rank="0"} <v>
smg_servicer_kv_transfer_expired_total{model="served",wire="vllm",rank="0"} 0
smg_servicer_kv_transfer_failures_total{model="served",wire="vllm",rank="0"} 0
smg_servicer_metrics_dropped_total{model="served",wire="vllm",family="inter_token_latency"} 0
smg_servicer_metrics_dropped_total{model="served",wire="vllm",family="kv_transfer_duration"} 0
smg_servicer_metrics_scrape_seconds{model="served",wire="vllm"} <v>
smg_servicer_metrics_scrapes_total{model="served",wire="vllm",code="200"} 0
smg_servicer_metrics_scrapes_total{model="served",wire="vllm",code="500"} 0
smg_servicer_preemptions_total{model="served",wire="vllm",rank="0"} 0
smg_servicer_prompt_tokens_cached_by_source_total{model="served",wire="vllm",rank="0",source="device"} 0
smg_servicer_prompt_tokens_cached_by_source_total{model="served",wire="vllm",rank="0",source="host"} 0
smg_servicer_prompt_tokens_cached_by_source_total{model="served",wire="vllm",rank="0",source="p2p"} 0
smg_servicer_prompt_tokens_cached_by_source_total{model="served",wire="vllm",rank="0",source="disk"} 0
smg_servicer_prompt_tokens_cached_by_source_total{model="served",wire="vllm",rank="0",source="external_unspecified"} 0
smg_servicer_prompt_tokens_cached_total{model="served",wire="vllm",rank="0"} 1
smg_servicer_prompt_tokens_total{model="served",wire="vllm",rank="0"} 15
smg_servicer_request_errors_total{model="served",wire="vllm",code="unavailable"} 1
smg_servicer_request_generation_tokens_count{model="served",wire="vllm",rank="0"} 5
smg_servicer_request_generation_tokens_sum{model="served",wire="vllm",rank="0"} 8
smg_servicer_request_params_max_tokens_count{model="served",wire="vllm",rank="0"} 5
smg_servicer_request_params_max_tokens_sum{model="served",wire="vllm",rank="0"} 40
smg_servicer_request_params_n_count{model="served",wire="vllm",rank="0"} 5
smg_servicer_request_params_n_sum{model="served",wire="vllm",rank="0"} 5
smg_servicer_request_prompt_tokens_count{model="served",wire="vllm",rank="0"} 5
smg_servicer_request_prompt_tokens_sum{model="served",wire="vllm",rank="0"} 15
smg_servicer_request_time_per_output_token_seconds_count{model="served",wire="vllm",rank="0"} 2
smg_servicer_request_time_per_output_token_seconds_sum{model="served",wire="vllm",rank="0"} <v>
smg_servicer_requests_active{model="served",wire="vllm"} 0
smg_servicer_requests_refused_total{model="served",wire="vllm",reason="draining"} 0
smg_servicer_requests_refused_total{model="served",wire="vllm",reason="duplicate_id"} 1
smg_servicer_requests_refused_total{model="served",wire="vllm",reason="invalid_argument"} 0
smg_servicer_requests_refused_total{model="served",wire="vllm",reason="media"} 0
smg_servicer_requests_total{model="served",wire="vllm",rank="0",finish_reason="abort"} 1
smg_servicer_requests_total{model="served",wire="vllm",rank="0",finish_reason="cut"} 1
smg_servicer_requests_total{model="served",wire="vllm",rank="0",finish_reason="error"} 0
smg_servicer_requests_total{model="served",wire="vllm",rank="0",finish_reason="length"} 1
smg_servicer_requests_total{model="served",wire="vllm",rank="0",finish_reason="stop"} 2
smg_servicer_start_time_seconds{model="served",wire="vllm"} <v>
smg_servicer_state{model="served",wire="vllm",state="draining"} 1
smg_servicer_state{model="served",wire="vllm",state="engine_down"} 0
smg_servicer_state{model="served",wire="vllm",state="serving"} 0
smg_servicer_state{model="served",wire="vllm",state="starting"} 0
smg_servicer_state{model="served",wire="vllm",state="warming_up"} 0
smg_servicer_string_stops_total{model="served",wire="vllm",rank="0"} 0
smg_servicer_time_to_first_token_seconds_count{model="served",wire="vllm",rank="0"} 5
smg_servicer_time_to_first_token_seconds_sum{model="served",wire="vllm",rank="0"} <v>
# HELP smg_servicer_media_items_per_request Media references a request carried, by modality, counted before they are checked (a refused request counts).
# HELP smg_servicer_media_processing_seconds Seconds a request's worker-side media spent in a stage: waiting for a processing slot, or being processed.
# HELP smg_servicer_media_requests_total Requests with worker-side media, by outcome: ok, refused before processing, or the processor's verdict (client, transient, invalid, unavailable, internal).
# TYPE smg_servicer_media_items_per_request histogram
# TYPE smg_servicer_media_processing_seconds histogram
# TYPE smg_servicer_media_requests_total counter
smg_servicer_media_items_per_request_count{model="served",wire="vllm",modality="audio"} 0
smg_servicer_media_items_per_request_count{model="served",wire="vllm",modality="image"} 0
smg_servicer_media_items_per_request_count{model="served",wire="vllm",modality="video"} 0
smg_servicer_media_items_per_request_sum{model="served",wire="vllm",modality="audio"} 0
smg_servicer_media_items_per_request_sum{model="served",wire="vllm",modality="image"} 0
smg_servicer_media_items_per_request_sum{model="served",wire="vllm",modality="video"} 0
smg_servicer_media_processing_seconds_count{model="served",wire="vllm",stage="process"} 0
smg_servicer_media_processing_seconds_count{model="served",wire="vllm",stage="wait"} 0
smg_servicer_media_processing_seconds_sum{model="served",wire="vllm",stage="process"} <v>
smg_servicer_media_processing_seconds_sum{model="served",wire="vllm",stage="wait"} <v>
smg_servicer_media_requests_total{model="served",wire="vllm",outcome="client"} 0
smg_servicer_media_requests_total{model="served",wire="vllm",outcome="internal"} 0
smg_servicer_media_requests_total{model="served",wire="vllm",outcome="invalid"} 0
smg_servicer_media_requests_total{model="served",wire="vllm",outcome="ok"} 0
smg_servicer_media_requests_total{model="served",wire="vllm",outcome="refused"} 0
smg_servicer_media_requests_total{model="served",wire="vllm",outcome="transient"} 0
smg_servicer_media_requests_total{model="served",wire="vllm",outcome="unavailable"} 0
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
    h.engine_out
        .send_outputs(&batch_with_prefill("s1", vec![10], None, 3, 1))
        .await
        .unwrap();
    h.engine_out
        .send_outputs(&batch("s1", vec![11], None, None))
        .await
        .unwrap();
    h.engine_out
        .send_outputs(&batch(
            "s1",
            vec![12],
            Some(EngineCoreFinishReason::Stop),
            None,
        ))
        .await
        .unwrap();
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
    h.engine_out
        .send_outputs(&batch_with_prefill(
            "n1",
            vec![20, 21],
            Some(EngineCoreFinishReason::Length),
            3,
            0,
        ))
        .await
        .unwrap();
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
    h.engine_out
        .send_outputs(&batch("a1", vec![30], None, None))
        .await
        .unwrap();
    chunk_tokens(a1.message().bounded().await.unwrap().unwrap());
    h.client
        .abort(vllm::AbortRequest {
            request_ids: vec!["a1".to_string()],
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
    h.engine_out
        .send_outputs(&batch(
            "d1",
            vec![40],
            Some(EngineCoreFinishReason::Stop),
            None,
        ))
        .await
        .unwrap();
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
    h.engine_out
        .send_outputs(&batch("c1", vec![50], None, None))
        .await
        .unwrap();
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

/// vLLM 0.35.0's bytes for a stats-only step with a connector: `CONNECTOR_TIERS` of
/// `engine_zmq_client`'s `protocol::cache_hits` tests.
const VLLM_CONNECTOR_TIERS_STEP: &str = "990090de0014b06e756d5f72756e6e696e675f7265717303b06e756d5f77616974696e675f7265717300b86e756d5f736b69707065645f77616974696e675f7265717300b26e756d5f707265656d707465645f7265717300ba6e756d5f6b765f66657463685f726571735f62795f737461676580ac737465705f636f756e74657200ac63757272656e745f7761766500ae6b765f63616368655f7573616765cb3fd0000000000000b1697465726174696f6e5f7265636f72647390af7175657565645f776f726b6c6f6164c0b27072656669785f63616368655f737461747388a57265736574c2a8726571756573747301a771756572696573cd0200a468697473cd0100b2707265656d707465645f726571756573747300b1707265656d707465645f7175657269657300ae707265656d707465645f6869747300ae686974735f62795f736f7572636580bc636f6e6e6563746f725f7072656669785f63616368655f737461747388a57265736574c2a8726571756573747303a771756572696573cd0160a468697473cce0b2707265656d707465645f726571756573747301b1707265656d707465645f7175657269657340ae707265656d707465645f6869747340ae686974735f62795f736f7572636584a4686f7374cc80a46469736b20a370327030b465787465726e616c5f756e73706563696669656410b86b765f63616368655f6576696374696f6e5f6576656e747390b3737065635f6465636f64696e675f7374617473c0b26b765f636f6e6e6563746f725f7374617473c0b265635f636f6e6e6563746f725f7374617473c0b577616974696e675f6c6f72615f616461707465727380b572756e6e696e675f6c6f72615f616461707465727380af6375646167726170685f7374617473c0aa706572665f7374617473c0cb3ff8000000000000c0c0c0c0c0";

#[tokio::test]
async fn the_scrape_counts_cached_prompt_tokens_by_source() {
    let mut h = metrics_harness(model_info(), None).await;
    for _ in 0..2 {
        h.engine_out
            .send_frames(vec![Bytes::from(unhex(VLLM_CONNECTOR_TIERS_STEP))])
            .await
            .unwrap();
    }
    let family = "smg_servicer_prompt_tokens_cached_by_source_total";
    wait_until(|| sample(&scrape(&h.server), family, "source=\"device\"") == 512.0).await;
    for body in [scrape(&h.server), scrape(&h.server)] {
        for (source, tokens) in [
            ("device", 512.0),
            ("host", 256.0),
            ("p2p", 96.0),
            ("disk", 64.0),
            ("external_unspecified", 32.0),
        ] {
            assert_eq!(
                sample(&body, family, &format!("rank=\"0\",source=\"{source}\"")),
                tokens,
                "{source}"
            );
        }
    }
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn without_the_engines_statistics_there_is_no_cached_by_source_family() {
    let mut model = model_info();
    model.log_stats = Some(false);
    let h = metrics_harness(model, None).await;
    let body = scrape(&h.server);
    assert!(body.contains("smg_servicer_prompt_tokens_cached_total"));
    assert!(!body.contains("smg_servicer_prompt_tokens_cached_by_source_total"));
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn without_a_metrics_endpoint_the_cached_prompt_tokens_are_not_kept() {
    let mut h = harness(model_info(), None).await;
    h.engine_out
        .send_frames(vec![Bytes::from(unhex(VLLM_CONNECTOR_TIERS_STEP))])
        .await
        .unwrap();
    let client = h.server.state.shared.engine().expect("connected");
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 3)
    })
    .await;
    assert!(client.take_cache_hits().is_empty());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

fn wire_step_with_cudagraph_and_kv(
    outputs: Vec<EngineCoreOutput>,
    running: u64,
    runtime_mode: Option<&str>,
    kv_connector_stats: Option<rmpv::Value>,
) -> Vec<Bytes> {
    use engine_zmq_client::codec::encode_msgpack;
    use rmpv::Value;

    let base = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: running,
            num_waiting_reqs: 0,
            num_skipped_waiting_reqs: 0,
            kv_cache_usage: 0.25,
        }),
        ..Default::default()
    });
    let encoded = encode_msgpack(&base).expect("encode base step");
    let mut envelope = rmpv::decode::read_value(&mut encoded.as_slice()).expect("decode value");
    let Value::Array(fields) = &mut envelope else {
        panic!("batch envelope is an array");
    };
    let Value::Map(stats) = &mut fields[2] else {
        panic!("scheduler_stats is a map");
    };
    if let Some(mode) = runtime_mode {
        stats.push((
            Value::from("cudagraph_stats"),
            Value::Map(vec![
                (Value::from("num_unpadded_tokens"), Value::from(16u64)),
                (Value::from("num_padded_tokens"), Value::from(16u64)),
                (Value::from("num_paddings"), Value::from(0u64)),
                (Value::from("runtime_mode"), Value::from(mode)),
            ]),
        ));
    }
    if let Some(kv) = kv_connector_stats {
        stats.push((Value::from("kv_connector_stats"), kv));
    }
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &envelope).expect("re-encode step");
    vec![Bytes::from(bytes)]
}

#[tokio::test]
async fn the_scrape_and_loads_expose_preemptions_eager_steps_and_kv_transfers() {
    use engine_zmq_client::protocol::vllm::output::{EngineCoreEvent, EngineCoreEventType};
    use rmpv::Value;

    let mut h = metrics_harness(model_info(), None).await;
    let client = h.server.state.shared.engine().expect("connected");

    // Step 1: graphed step ("FULL"), 2 preemptions across outputs, KV transfer batch.
    let kv_report = Value::Map(vec![
        (
            Value::from("transfer_duration"),
            Value::Array(vec![Value::from(0.01f64), Value::from(0.03f64)]),
        ),
        (
            Value::from("bytes_transferred"),
            Value::Array(vec![Value::from(1024u64), Value::from(3072u64)]),
        ),
        (
            Value::from("num_failed_transfers"),
            Value::Array(vec![Value::from(1u64)]),
        ),
        (
            Value::from("num_kv_expired_reqs"),
            Value::Array(vec![Value::from(1u64), Value::from(1u64)]),
        ),
    ]);
    let step1 = wire_step_with_cudagraph_and_kv(
        vec![
            EngineCoreOutput {
                request_id: "p1".into(),
                new_token_ids: vec![1],
                events: Some(vec![
                    EngineCoreEvent {
                        r#type: EngineCoreEventType::Queued,
                        timestamp: 1.0,
                    },
                    EngineCoreEvent {
                        r#type: EngineCoreEventType::Preempted,
                        timestamp: 2.0,
                    },
                ]),
                ..Default::default()
            },
            EngineCoreOutput {
                request_id: "p2".into(),
                new_token_ids: vec![2],
                events: Some(vec![EngineCoreEvent {
                    r#type: EngineCoreEventType::Preempted,
                    timestamp: 2.5,
                }]),
                ..Default::default()
            },
        ],
        2,
        Some("FULL"),
        Some(kv_report),
    );
    h.engine_out.send_frames(step1).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 2)
    })
    .await;

    // Step 2: eager fallback step ("NONE"), 1 preemption, no KV transfer.
    let step2 = wire_step_with_cudagraph_and_kv(
        vec![EngineCoreOutput {
            request_id: "p3".into(),
            new_token_ids: vec![3],
            events: Some(vec![EngineCoreEvent {
                r#type: EngineCoreEventType::Preempted,
                timestamp: 3.0,
            }]),
            ..Default::default()
        }],
        3,
        Some("NONE"),
        None,
    );
    h.engine_out.send_frames(step2).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 3)
    })
    .await;

    // Repeated scrapes stay monotonic without double-counting or stealing take_kv_transfer().
    for body in [scrape(&h.server), scrape(&h.server)] {
        assert_eq!(
            sample(&body, "smg_servicer_preemptions_total", "rank=\"0\""),
            3.0
        );
        assert_eq!(
            sample(&body, "smg_servicer_eager_steps_total", "rank=\"0\""),
            1.0
        );
        assert_eq!(
            sample(
                &body,
                "smg_servicer_kv_transfer_duration_seconds_count",
                "rank=\"0\""
            ),
            2.0
        );
        let dur_sum = sample(
            &body,
            "smg_servicer_kv_transfer_duration_seconds_sum",
            "rank=\"0\"",
        );
        assert!((dur_sum - 0.04).abs() < 1e-9, "dur_sum={dur_sum}");
        assert_eq!(
            sample(&body, "smg_servicer_kv_transfer_bytes_total", "rank=\"0\""),
            4096.0
        );
        assert_eq!(
            sample(
                &body,
                "smg_servicer_kv_transfer_failures_total",
                "rank=\"0\""
            ),
            1.0
        );
        assert_eq!(
            sample(
                &body,
                "smg_servicer_kv_transfer_expired_total",
                "rank=\"0\""
            ),
            2.0
        );
    }

    // log_engine_stats's take_kv_transfer() still holds the raw transfer samples.
    let taken = client.take_kv_transfer();
    assert_eq!(taken.len(), 1);
    assert_eq!(
        taken[0].1.samples("transfer_duration"),
        Some(&[0.01, 0.03][..])
    );

    // Both GetLoads and pushed EngineLoad.values carry identical (name, unit, value) signals.
    let polled = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    let pushed = h
        .server
        .state
        .rank_load(Some(0))
        .expect("pushed EngineLoad");
    fn fields(values: &[common::NamedValue]) -> Vec<(&str, &str, f64, bool)> {
        values
            .iter()
            .map(|e| {
                (
                    e.name.as_str(),
                    e.unit.as_str(),
                    e.value,
                    e.age_ms.is_some(),
                )
            })
            .collect()
    }
    assert_eq!(fields(&polled.loads[0].values), fields(&pushed.values));
    let named: BTreeMap<&str, (&str, f64)> = pushed
        .values
        .iter()
        .map(|entry| (entry.name.as_str(), (entry.unit.as_str(), entry.value)))
        .collect();
    assert_eq!(named.get("preemptions_total"), Some(&("requests", 3.0)));
    assert_eq!(named.get("eager_steps_total"), Some(&("steps", 1.0)));
    assert_eq!(named.get("eager_step"), Some(&("flag", 1.0)));
    assert_eq!(
        named.get("kv_transfer_bytes_total"),
        Some(&("bytes", 4096.0))
    );
    assert_eq!(
        named.get("kv_transfer_failures_total"),
        Some(&("transfers", 1.0))
    );
    assert_eq!(
        named.get("kv_transfer_expired_total"),
        Some(&("requests", 2.0))
    );
    let (unit, latency_ms) = *named
        .get("kv_transfer_latency_ms")
        .expect("kv_transfer_latency_ms");
    assert_eq!(unit, "ms");
    assert!((latency_ms - 20.0).abs() < 1e-9, "latency_ms={latency_ms}");

    // Step 3: back to CUDA graph ("PIECEWISE"): eager_step flips to 0.0 while total stays 1.0.
    let step3 = wire_step_with_cudagraph_and_kv(Vec::new(), 1, Some("PIECEWISE"), None);
    h.engine_out.send_frames(step3).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 1)
    })
    .await;
    let pushed_after = h
        .server
        .state
        .rank_load(Some(0))
        .expect("pushed after step 3");
    let named_after: BTreeMap<&str, f64> = pushed_after
        .values
        .iter()
        .map(|entry| (entry.name.as_str(), entry.value))
        .collect();
    assert_eq!(named_after.get("eager_step"), Some(&0.0));
    assert_eq!(named_after.get("eager_steps_total"), Some(&1.0));
    assert_eq!(named_after.get("preemptions_total"), Some(&3.0));

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn without_the_engines_statistics_step_telemetry_is_absent_from_scrape_and_loads() {
    let mut model = model_info();
    model.log_stats = Some(false);
    let mut h = metrics_harness(model, None).await;
    let client = h.server.state.shared.engine().expect("connected");
    let step = wire_step_with_cudagraph_and_kv(Vec::new(), 1, Some("NONE"), None);
    h.engine_out.send_frames(step).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 1)
    })
    .await;
    assert!(client.take_step_metrics().is_empty());
    let body = scrape(&h.server);
    for family in [
        "smg_servicer_preemptions_total",
        "smg_servicer_eager_steps_total",
        "smg_servicer_kv_transfer_duration_seconds",
        "smg_servicer_kv_transfer_bytes_total",
        "smg_servicer_kv_transfer_failures_total",
        "smg_servicer_kv_transfer_expired_total",
        "family=\"kv_transfer_duration\"",
    ] {
        assert!(!body.contains(family), "{family} must be absent");
    }
    let polled = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    assert!(polled.loads[0].values.is_empty());
    assert!(h.server.state.rank_load(Some(0)).unwrap().values.is_empty());
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn without_a_metrics_endpoint_step_metrics_are_not_buffered_while_load_values_emit() {
    let mut h = harness(model_info(), None).await;
    let client = h.server.state.shared.engine().expect("connected");
    let step = wire_step_with_cudagraph_and_kv(Vec::new(), 2, Some("NONE"), None);
    h.engine_out.send_frames(step).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 2)
    })
    .await;
    assert!(client.take_step_metrics().is_empty());
    let pushed = h.server.state.rank_load(Some(0)).expect("pushed");
    let named: BTreeMap<&str, f64> = pushed
        .values
        .iter()
        .map(|entry| (entry.name.as_str(), entry.value))
        .collect();
    assert_eq!(named.get("preemptions_total"), Some(&0.0));
    assert_eq!(named.get("eager_steps_total"), Some(&1.0));
    assert_eq!(named.get("eager_step"), Some(&1.0));
    assert!(!named.contains_key("kv_transfer_latency_ms"));
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn step_telemetry_last_seen_values_report_growing_age_ms_on_both_load_paths() {
    use rmpv::Value;

    let mut h = harness(model_info(), None).await;
    let client = h.server.state.shared.engine().expect("connected");
    let kv_report = Value::Map(vec![
        (
            Value::from("transfer_duration"),
            Value::Array(vec![Value::from(0.02f64)]),
        ),
        (
            Value::from("bytes_transferred"),
            Value::Array(vec![Value::from(1024u64)]),
        ),
    ]);
    let step1 = wire_step_with_cudagraph_and_kv(Vec::new(), 1, Some("NONE"), Some(kv_report));
    h.engine_out.send_frames(step1).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 1)
    })
    .await;

    tokio::time::sleep(Duration::from_millis(80)).await;
    let step2 = wire_step_with_cudagraph_and_kv(Vec::new(), 2, None, None);
    h.engine_out.send_frames(step2).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 2)
    })
    .await;

    let age_of = |values: &[common::NamedValue], name: &str| {
        values
            .iter()
            .find(|v| v.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .age_ms
    };
    let polled = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    let pushed = h.server.state.rank_load(Some(0)).expect("pushed");
    for values in [&polled.loads[0].values, &pushed.values] {
        for counter in [
            "preemptions_total",
            "eager_steps_total",
            "kv_transfer_bytes_total",
            "kv_transfer_failures_total",
            "kv_transfer_expired_total",
        ] {
            assert_eq!(age_of(values, counter), None, "{counter} has no age_ms");
        }
        let eager_age = age_of(values, "eager_step").expect("eager_step age_ms");
        let kv_age = age_of(values, "kv_transfer_latency_ms").expect("kv_transfer_latency_ms age");
        assert!(eager_age >= 70, "eager_age={eager_age}");
        assert!(kv_age >= 70, "kv_age={kv_age}");
    }
    let polled_eager_first = age_of(&polled.loads[0].values, "eager_step").expect("eager_step age");
    let polled_kv_first =
        age_of(&polled.loads[0].values, "kv_transfer_latency_ms").expect("kv age");
    tokio::time::sleep(Duration::from_millis(40)).await;
    let polled_later = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads later")
        .into_inner();
    let polled_eager_later =
        age_of(&polled_later.loads[0].values, "eager_step").expect("later eager_step age");
    let polled_kv_later =
        age_of(&polled_later.loads[0].values, "kv_transfer_latency_ms").expect("later kv age");
    assert!(
        polled_eager_later > polled_eager_first,
        "GetLoads eager_step age must grow without a new batch: {polled_eager_first} -> {polled_eager_later}"
    );
    assert!(
        polled_kv_later > polled_kv_first,
        "GetLoads kv_transfer_latency_ms age must grow without a new batch: {polled_kv_first} -> {polled_kv_later}"
    );

    let idle_step = wire_step_with_cudagraph_and_kv(Vec::new(), 0, None, None);
    h.engine_out.send_frames(idle_step).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 0 && load.active_token_usage == Some(0.0))
    })
    .await;
    let pushed_idle_first = h
        .server
        .state
        .rank_load(Some(0))
        .expect("pushed idle first");
    assert_eq!(
        pushed_idle_first.age_ms, 0,
        "confirmed idle rank reads zero age"
    );
    let idle_eager_first =
        age_of(&pushed_idle_first.values, "eager_step").expect("idle eager_step age");
    let idle_kv_first =
        age_of(&pushed_idle_first.values, "kv_transfer_latency_ms").expect("idle kv age");
    tokio::time::sleep(Duration::from_millis(80)).await;
    let pushed_idle = h.server.state.rank_load(Some(0)).expect("pushed idle");
    assert_eq!(pushed_idle.age_ms, 0, "confirmed idle rank reads zero age");
    let idle_eager_later = age_of(&pushed_idle.values, "eager_step").expect("idle eager_step age");
    let idle_kv_later = age_of(&pushed_idle.values, "kv_transfer_latency_ms").expect("idle kv age");
    assert!(
        idle_eager_later > idle_eager_first,
        "confirmed-idle eager_step age must grow: {idle_eager_first} -> {idle_eager_later}"
    );
    assert!(
        idle_kv_later > idle_kv_first,
        "confirmed-idle kv_transfer_latency_ms age must grow: {idle_kv_first} -> {idle_kv_later}"
    );
    assert!(
        idle_eager_later >= 180,
        "idle heartbeat must not reset eager_step age: {idle_eager_later}"
    );
    assert!(
        idle_kv_later >= 180,
        "idle heartbeat must not reset kv_transfer_latency_ms age: {idle_kv_later}"
    );

    let fail_only = Value::Map(vec![(
        Value::from("num_failed_transfers"),
        Value::Array(vec![Value::from(1u64)]),
    )]);
    let step4 = wire_step_with_cudagraph_and_kv(Vec::new(), 1, Some("FULL"), Some(fail_only));
    h.engine_out.send_frames(step4).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 1)
    })
    .await;
    tokio::time::sleep(Duration::from_millis(10)).await;
    let pushed_refreshed = h.server.state.rank_load(Some(0)).expect("refreshed");
    let eager_reset = age_of(&pushed_refreshed.values, "eager_step").expect("reset eager_step");
    let kv_kept = age_of(&pushed_refreshed.values, "kv_transfer_latency_ms").expect("kept kv age");
    assert_eq!(
        eager_reset, 0,
        "a busy rank's value age starts at its sample instant"
    );
    assert!(
        kv_kept >= 140,
        "fail-only kv stats must keep old latency age: {kv_kept}"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn configured_kv_connector_emits_no_kv_transfer_load_values_before_first_report() {
    use rmpv::Value;

    let mut model = model_info();
    model.kv_connector = "NixlConnector".into();
    let mut h = harness(model, None).await;
    let client = h.server.state.shared.engine().expect("connected");
    let step1 = wire_step_with_cudagraph_and_kv(Vec::new(), 1, None, None);
    h.engine_out.send_frames(step1).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 1)
    })
    .await;

    let polled = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    let pushed = h.server.state.rank_load(Some(0)).expect("pushed");
    for values in [&polled.loads[0].values, &pushed.values] {
        for name in [
            "kv_transfer_latency_ms",
            "kv_transfer_bytes_total",
            "kv_transfer_failures_total",
            "kv_transfer_expired_total",
        ] {
            assert!(
                !values.iter().any(|v| v.name == name),
                "{name} must stay absent before the engine reports kv_connector_stats"
            );
        }
    }

    let fail_only = Value::Map(vec![(
        Value::from("num_failed_transfers"),
        Value::Array(vec![Value::from(1u64)]),
    )]);
    let step2 = wire_step_with_cudagraph_and_kv(Vec::new(), 2, None, Some(fail_only));
    h.engine_out.send_frames(step2).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 2)
    })
    .await;
    let after = h.server.state.rank_load(Some(0)).expect("pushed after");
    let named: BTreeMap<&str, f64> = after
        .values
        .iter()
        .map(|entry| (entry.name.as_str(), entry.value))
        .collect();
    assert_eq!(named.get("kv_transfer_bytes_total"), Some(&0.0));
    assert_eq!(named.get("kv_transfer_failures_total"), Some(&1.0));
    assert_eq!(named.get("kv_transfer_expired_total"), Some(&0.0));
    assert!(!named.contains_key("kv_transfer_latency_ms"));
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn kv_transfer_duration_overflow_increments_metrics_dropped_total() {
    use rmpv::Value;

    let mut h = metrics_harness(model_info(), None).await;
    let client = h.server.state.shared.engine().expect("connected");
    for running in [1u64, 2u64] {
        let kv_report = Value::Map(vec![
            (
                Value::from("transfer_duration"),
                Value::Array(vec![Value::from(0.001f64); 5_000]),
            ),
            (
                Value::from("bytes_transferred"),
                Value::Array(vec![Value::from(1u64); 5_000]),
            ),
        ]);
        let step = wire_step_with_cudagraph_and_kv(Vec::new(), running, None, Some(kv_report));
        h.engine_out.send_frames(step).await.unwrap();
        wait_until(|| {
            client
                .get_loads()
                .loads
                .iter()
                .any(|load| load.num_running_reqs == running as i32)
        })
        .await;
    }

    let body = scrape(&h.server);
    assert_eq!(
        sample(
            &body,
            "smg_servicer_kv_transfer_duration_seconds_count",
            "rank=\"0\""
        ),
        8_192.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_metrics_dropped_total",
            "family=\"kv_transfer_duration\""
        ),
        1_808.0
    );
    assert_eq!(
        sample(&body, "smg_servicer_kv_transfer_bytes_total", "rank=\"0\""),
        10_000.0
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn eager_steps_prometheus_family_is_absent_until_cudagraph_stats_arrives() {
    use rmpv::Value;

    let mut h = metrics_harness(model_info(), None).await;
    let client = h.server.state.shared.engine().expect("connected");
    let kv_only = Value::Map(vec![(
        Value::from("num_failed_transfers"),
        Value::Array(vec![Value::from(1u64)]),
    )]);
    let step1 = wire_step_with_cudagraph_and_kv(Vec::new(), 1, None, Some(kv_only));
    h.engine_out.send_frames(step1).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 1)
    })
    .await;
    let before = scrape(&h.server);
    assert_eq!(
        sample(
            &before,
            "smg_servicer_kv_transfer_failures_total",
            "rank=\"0\""
        ),
        1.0
    );
    assert!(
        !before.contains("smg_servicer_eager_steps_total"),
        "eager_steps_total must stay absent before cudagraph_stats arrives"
    );

    let step2 = wire_step_with_cudagraph_and_kv(Vec::new(), 2, Some("FULL"), None);
    h.engine_out.send_frames(step2).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 2)
    })
    .await;
    let graphed = scrape(&h.server);
    assert_eq!(
        sample(&graphed, "smg_servicer_eager_steps_total", "rank=\"0\""),
        0.0
    );

    let step3 = wire_step_with_cudagraph_and_kv(Vec::new(), 3, Some("NONE"), None);
    h.engine_out.send_frames(step3).await.unwrap();
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 3)
    })
    .await;
    let eager = scrape(&h.server);
    assert_eq!(
        sample(&eager, "smg_servicer_eager_steps_total", "rank=\"0\""),
        1.0
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

/// A stop string this servicer matches is its own stop: counted as one,
/// and the request ends as `stop`.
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
    h.engine_out
        .send_outputs(&batch("r3", vec![1], None, None))
        .await
        .unwrap();
    h.engine_out
        .send_outputs(&batch("r3", vec![2], None, None))
        .await
        .unwrap();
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
    assert_eq!(
        sample(
            &body,
            "smg_servicer_requests_total",
            "finish_reason=\"abort\""
        ),
        0.0
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn a_fan_out_counts_one_request_and_one_ttft() {
    let mut h = metrics_harness(model_info(), None).await;
    let mut request = generate_request("f1", false, Vec::new());
    if let Some(params) = request.sampling_params.as_mut() {
        params.n = 2;
    }
    let mut stream = h
        .client
        .generate(request)
        .await
        .expect("generate")
        .into_inner();
    let first = recv_add(&mut h.engine_in).await.request_id.clone();
    let second = recv_add(&mut h.engine_in).await.request_id.clone();
    for (id, token) in [(first, 10), (second, 11)] {
        h.engine_out
            .send_outputs(&batch_with_prefill(
                &id,
                vec![token],
                Some(EngineCoreFinishReason::Stop),
                3,
                0,
            ))
            .await
            .unwrap();
    }
    complete(stream.message().bounded().await.unwrap().unwrap());
    complete(stream.message().bounded().await.unwrap().unwrap());
    assert!(stream.message().bounded().await.unwrap().is_none());
    wait_until(|| h.server.active_requests() == 0).await;
    let body = scrape(&h.server);
    assert_eq!(
        sample(
            &body,
            "smg_servicer_requests_total",
            "finish_reason=\"stop\""
        ),
        1.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_time_to_first_token_seconds_count",
            "rank=\"0\""
        ),
        1.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_e2e_request_latency_seconds_count",
            "rank=\"0\""
        ),
        1.0
    );
    assert_eq!(
        sample(&body, "smg_servicer_generation_tokens_total", "rank=\"0\""),
        2.0
    );
    assert_eq!(
        sample(&body, "smg_servicer_prompt_tokens_total", "rank=\"0\""),
        3.0,
        "the prompt counts once per request"
    );
    assert_eq!(
        sample(&body, "smg_servicer_request_params_n_sum", "rank=\"0\""),
        2.0
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn an_aborted_choice_records_e2e_but_no_tpot_when_one_token() {
    let mut h = metrics_harness(model_info(), None).await;
    let mut stream = h
        .client
        .generate(generate_request("a2", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    h.engine_out
        .send_outputs(&batch("a2", vec![10], None, None))
        .await
        .unwrap();
    chunk_tokens(stream.message().bounded().await.unwrap().unwrap());
    h.client
        .abort(vllm::AbortRequest {
            request_ids: vec!["a2".to_string()],
        })
        .await
        .expect("abort");
    complete(stream.message().bounded().await.unwrap().unwrap());
    assert!(stream.message().bounded().await.unwrap().is_none());
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["a2".to_string()]);
    wait_until(|| h.server.active_requests() == 0).await;
    let body = scrape(&h.server);
    assert_eq!(
        sample(
            &body,
            "smg_servicer_requests_total",
            "finish_reason=\"abort\""
        ),
        1.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_e2e_request_latency_seconds_count",
            "rank=\"0\""
        ),
        1.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_request_time_per_output_token_seconds_count",
            "rank=\"0\""
        ),
        0.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_request_generation_tokens_sum",
            "rank=\"0\""
        ),
        1.0
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn the_active_gauge_falls_when_the_stream_drops() {
    let mut h = metrics_harness(model_info(), None).await;
    let stream = h
        .client
        .generate(generate_request("g1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    let body = scrape(&h.server);
    assert_eq!(
        sample(&body, "smg_servicer_requests_active", "wire=\"vllm\""),
        1.0
    );
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"serving\""),
        1.0
    );
    drop(stream);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["g1".to_string()]);
    wait_until(|| h.server.active_requests() == 0).await;
    let body = scrape(&h.server);
    assert_eq!(
        sample(&body, "smg_servicer_requests_active", "wire=\"vllm\""),
        0.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_requests_total",
            "finish_reason=\"abort\""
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
    let server = VllmServicerServer::start(config).expect("servicer starts");
    let body = scrape(&server);
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"starting\""),
        1.0
    );
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"serving\""),
        0.0
    );
    assert!(sample(&body, "smg_servicer_start_time_seconds", "wire=\"vllm\"") > 1.0e9);
    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_response())
        .await
        .expect("mock engine handshake");
    wait_until(|| server.engine_ready()).await;
    let body = scrape(&server);
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"serving\""),
        1.0
    );
    server.set_ready(false);
    let body = scrape(&server);
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"warming_up\""),
        1.0
    );
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"draining\""),
        0.0
    );
    server.set_ready(true);
    assert_eq!(
        sample(&scrape(&server), "smg_servicer_state", "state=\"serving\""),
        1.0
    );
    server.set_serving(false);
    let body = scrape(&server);
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"draining\""),
        1.0
    );
    assert_eq!(
        sample(&body, "smg_servicer_state", "state=\"serving\""),
        0.0
    );
    drop(engine);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[test]
fn a_busy_metrics_port_is_a_startup_error() {
    let busy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut config = config(dir.path(), &handshake, model_info());
    config.servicer.metrics_bind_address = Some(busy.local_addr().unwrap().to_string());
    let text = match VllmServicerServer::start(config) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("a busy port is refused"),
    };
    assert!(text.contains("metrics listener"), "{text}");
    assert!(text.contains("failed to bind"), "{text}");
}

#[tokio::test]
async fn stop_closes_the_listener_inside_the_budget_with_a_scraper_connected() {
    use std::io::{Read, Write};

    let h = metrics_harness(model_info(), None).await;
    let address: std::net::SocketAddr = h.server.metrics_address().unwrap().parse().unwrap();
    let mut held = std::net::TcpStream::connect(address).unwrap();
    write!(held, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n").unwrap();
    let mut first = [0u8; 12];
    held.read_exact(&mut first).unwrap();
    assert!(first.starts_with(b"HTTP/1.1 200"));
    let started = Instant::now();
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    held.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut rest = Vec::new();
    let _ = held.read_to_end(&mut rest);
    assert!(
        std::net::TcpStream::connect(address).is_err(),
        "the metrics port is closed with the servicer"
    );
}

#[tokio::test]
async fn a_process_hosting_two_servicers_keeps_two_registries() {
    let first = metrics_harness(model_info(), None).await;
    let second = metrics_harness(
        VllmModelInfo {
            served_model_name: "other".to_string(),
            ..model_info()
        },
        None,
    )
    .await;
    let first_body = scrape(&first.server);
    let second_body = scrape(&second.server);
    assert!(first_body.contains("model=\"served\""));
    assert!(!first_body.contains("model=\"other\""));
    assert!(second_body.contains("model=\"other\""));
    assert!(!second_body.contains("model=\"served\""));
    first
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
    second
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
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
        request.request_id, "smg-warmup-1",
        "the engine's first admission is the warm-up's"
    );
    h.engine_out
        .send_outputs(&batch(
            "smg-warmup-1",
            vec![10],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .unwrap();
    while own.message().bounded().await.unwrap().is_some() {}

    h.server.set_ready(true);
    let mut late = h
        .client
        .generate(generate_request("chatcmpl-1", true, Vec::new()))
        .await
        .expect("the release admits every request")
        .into_inner();
    let request = recv_add(&mut h.engine_in).await;
    assert_eq!(request.request_id, "chatcmpl-1");
    h.engine_out
        .send_outputs(&batch(
            "chatcmpl-1",
            vec![10],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .unwrap();
    while late.message().bounded().await.unwrap().is_some() {}
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn server_info_and_the_zero_filled_loads_count_the_connected_ranks() {
    let mut model = model_info();
    model.data_parallel_size = 2;
    let (mut h, _rank1_in, _rank1_out) = two_rank_harness(model).await;
    assert_eq!(ready_response().data_parallel_size, 1);

    let server = h
        .client
        .get_server_info(vllm::GetServerInfoRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(server.data_parallel_size, 2);

    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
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

#[tokio::test]
async fn a_burst_of_overlapping_prefills_reads_the_capacity_of_the_whole_batch() {
    use engine_zmq_client::protocol::vllm::output::{EngineCoreEvent, EngineCoreEventType};
    let mut h = harness(model_info(), None).await;
    for index in 0..256 {
        let id = format!("b{index}");
        let mut stream = h
            .client
            .generate(generate_request(&id, true, vec![]))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(recv_add(&mut h.engine_in).await.request_id, id);
        h.engine_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                timestamp: 10.5,
                outputs: vec![EngineCoreOutput {
                    request_id: id.clone().into(),
                    new_token_ids: vec![10],
                    finish_reason: Some(EngineCoreFinishReason::Length),
                    events: Some(vec![EngineCoreEvent {
                        r#type: EngineCoreEventType::Scheduled,
                        timestamp: 10.0,
                    }]),
                    prefill_stats: Some(PrefillStats {
                        num_prompt_tokens: 3,
                        num_cached_tokens: 1,
                        num_computed_tokens: 2,
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                scheduler_stats: Some(SchedulerStats::default()),
                ..Default::default()
            }))
            .await
            .unwrap();
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.loads[0].prefill_throughput, Some(1_024.0));
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn tcp_multi_rank_servicer_routes_pins_and_discovers_per_rank_kv_events() {
    use engine_zmq_client::{codec::OpaqueValue, protocol::handshake::KvEventsConfig};
    use zeromq::{
        prelude::{Socket, SocketSend},
        PubSocket, ZmqMessage,
    };

    // Two independent PUB sockets on non-adjacent ephemeral ports, standing in
    // for two DP ranks running on separate hosts. Bind them before reserving
    // the handshake port so neither can reuse a just-released ephemeral port.
    let mut pub0 = PubSocket::new();
    let pub0_ep = pub0.bind("tcp://127.0.0.1:0").await.unwrap().to_string();
    let mut pub1 = PubSocket::new();
    let pub1_ep = pub1.bind("tcp://127.0.0.1:0").await.unwrap().to_string();

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("free tcp port");
    let handshake_port = listener.local_addr().unwrap().port();
    let tcp_addr = format!("tcp://127.0.0.1:{handshake_port}");

    let mut model = model_info();
    model.data_parallel_size = 2;
    let mut servicer_cfg = ServicerConfig::new("127.0.0.1:0", &tcp_addr, &tcp_addr);
    servicer_cfg.engine_count = 2;
    servicer_cfg.engine_startup_timeout = Duration::from_secs(10);
    servicer_cfg.engine_startup_ceiling = None;

    let parallel_config: BTreeMap<String, OpaqueValue> = BTreeMap::from([
        ("data_parallel_master_ip".into(), "127.0.0.1".into()),
        ("data_parallel_master_port".into(), 31005.into()),
        (
            "_data_parallel_master_port_list".into(),
            [31001, 31002, 31003, 31004].into_iter().collect(),
        ),
        ("_coord_store_port".into(), 0.into()),
        ("data_parallel_size".into(), 2.into()),
    ]);
    drop(listener);
    let server = VllmServicerServer::start(VllmServicerConfig {
        parallel_config: parallel_config.clone(),
        servicer: servicer_cfg,
        model,
        media_processor: None,
    })
    .expect("tcp servicer starts");

    let kv_cfg = |endpoint: &str, topic: &str| KvEventsConfig {
        enable_kv_cache_events: true,
        publisher: "zmq".to_string(),
        endpoint: endpoint.to_string(),
        replay_endpoint: None,
        buffer_steps: 1000,
        hwm: 1000,
        max_queue_size: 1000,
        topic: topic.to_string(),
    };
    let dial = |rank: u32, ep: &str, topic: &str| {
        connect_to_frontend(
            &tcp_addr,
            EngineId::from_engine_index(rank),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: rank,
                kv_events_config: Some(kv_cfg(ep, topic)),
                ..ready_response()
            },
        )
    };
    let (rank0, rank1) = tokio::join!(dial(0, &pub0_ep, ""), dial(1, &pub1_ep, "kv"));
    let rank0 = rank0.expect("rank 0 handshake");
    let rank1 = rank1.expect("rank 1 handshake");
    assert_eq!(rank0.init.parallel_config, parallel_config);
    assert_eq!(rank1.init.parallel_config, parallel_config);
    let (mut rank0_in, mut rank0_out) = rank0.split();
    let (mut rank1_in, mut rank1_out) = rank1.split();
    wait_until(|| server.engine_ready()).await;
    wait_until(|| server.kv_relay_subscribed()).await;

    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);

    let mut req0 = generate_request("tcp-r0", true, Vec::new());
    req0.data_parallel_rank = Some(0);
    let mut stream0 = client.generate(req0).await.unwrap().into_inner();
    let mut rank0_saw_add = false;
    let mut rank0_saw_wave = false;
    for _ in 0..2 {
        match rank0_in.recv().bounded().await.unwrap() {
            EngineInbound::Add(req) => {
                assert_eq!(req.request_id, "tcp-r0");
                rank0_saw_add = true;
            }
            EngineInbound::StartDpWave { wave: 1, .. } => {
                rank0_saw_wave = true;
            }
            other => panic!("unexpected inbound on rank 0: {other:?}"),
        }
    }
    assert!(
        rank0_saw_add && rank0_saw_wave,
        "rank 0 receives Add and StartDpWave"
    );
    assert!(
        matches!(
            rank1_in.recv().bounded().await.unwrap(),
            EngineInbound::StartDpWave { wave: 1, .. }
        ),
        "rank 1 receives StartDpWave for lockstep DP/EP coordination"
    );
    rank0_out
        .send_outputs(&batch(
            "tcp-r0",
            vec![10],
            Some(EngineCoreFinishReason::Length),
            None,
        ))
        .await
        .unwrap();
    while stream0.message().bounded().await.unwrap().is_some() {}

    let mut req1 = generate_request("tcp-r1", true, Vec::new());
    req1.data_parallel_rank = Some(1);
    let mut stream1 = client.generate(req1).await.unwrap().into_inner();
    let req1_inbound = match rank1_in.recv().bounded().await.unwrap() {
        EngineInbound::StartDpWave { .. } => recv_add(&mut rank1_in).bounded().await,
        EngineInbound::Add(req) => req,
        other => panic!("expected Add or StartDpWave on rank 1, got {other:?}"),
    };
    assert_eq!(req1_inbound.request_id, "tcp-r1");
    rank1_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            outputs: vec![EngineCoreOutput {
                request_id: "tcp-r1".into(),
                new_token_ids: vec![11],
                finish_reason: Some(EngineCoreFinishReason::Length),
                ..Default::default()
            }],
            ..Default::default()
        }))
        .await
        .unwrap();
    while stream1.message().bounded().await.unwrap().is_some() {}

    let mut kv_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            start_sequence_number: 0,
            ..Default::default()
        })
        .await
        .expect("kv events discovered from handshake")
        .into_inner();

    let payload = |rank: i32, hash: i64| {
        let batch = serde_json::json!([1.0, [{
            "type": "BlockStored",
            "block_hashes": [hash],
            "parent_block_hash": null,
            "token_ids": [1, 2],
            "block_size": 2,
            "lora_id": null,
            "medium": "GPU",
        }], rank]);
        rmp_serde::to_vec_named(&batch).expect("encodes")
    };
    async fn send_kv(sock: &mut PubSocket, topic: &[u8], seq: u64, body: Vec<u8>) {
        let mut msg = ZmqMessage::from(Bytes::copy_from_slice(topic));
        msg.push_back(Bytes::from(seq.to_be_bytes().to_vec()));
        msg.push_back(Bytes::from(body));
        sock.send(msg).await.expect("publish kv batch");
    }
    let stored_hashes = |batch: &common::KvEventBatch| -> Vec<i64> {
        batch
            .events
            .iter()
            .filter_map(|event| match event.data.as_ref() {
                Some(common::kv_cache_event::Data::Stored(stored)) => Some(stored),
                _ => None,
            })
            .flat_map(|stored| stored.blocks.iter().map(|block| block.block_hash))
            .collect()
    };

    // ZMQ PUB/SUB subscription propagation is asynchronous after connect, so
    // re-publish sequence 0 for each unacknowledged rank until observed.
    let mut seen_hashes = BTreeMap::new();
    for _ in 0..250 {
        if !seen_hashes.contains_key(&Some(0)) {
            send_kv(&mut pub0, b"", 0, payload(0, 100)).await;
        }
        if !seen_hashes.contains_key(&Some(1)) {
            send_kv(&mut pub1, b"kv", 0, payload(1, 200)).await;
        }
        while let Ok(item) =
            tokio::time::timeout(Duration::from_millis(20), kv_stream.message()).await
        {
            let next = item.expect("kv stream ok").expect("kv batch");
            let hashes = stored_hashes(&next);
            if !hashes.is_empty() {
                seen_hashes.entry(next.dp_rank).or_insert(hashes);
            }
            if seen_hashes.len() == 2 {
                break;
            }
        }
        if seen_hashes.len() == 2 {
            break;
        }
    }
    assert_eq!(
        seen_hashes,
        BTreeMap::from([(Some(0), vec![100]), (Some(1), vec![200])])
    );

    // With rank 1's "kv" subscription provably active, publish an off-topic
    // frame followed by an on-topic frame: the relay must drop "other" (999)
    // and deliver "kv" (201).
    send_kv(&mut pub1, b"other", 1, payload(1, 999)).await;
    send_kv(&mut pub1, b"kv", 1, payload(1, 201)).await;
    let rank1_followup = loop {
        let next = kv_stream
            .message()
            .bounded()
            .await
            .expect("kv stream ok")
            .expect("kv batch");
        if next.dp_rank == Some(1) {
            let hashes = stored_hashes(&next);
            if !hashes.is_empty() {
                break hashes;
            }
        }
    };
    assert_eq!(
        rank1_followup,
        vec![201],
        "rank 1 must exclude off-topic frame (999) and deliver on-topic frame (201)"
    );

    drop(kv_stream);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn tcp_multi_rank_servicer_refuses_wildcard_kv_events_without_installing_relay() {
    use engine_zmq_client::protocol::handshake::KvEventsConfig;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("free tcp port");
    let handshake_port = listener.local_addr().unwrap().port();
    drop(listener);
    let tcp_addr = format!("tcp://127.0.0.1:{handshake_port}");

    let mut model = model_info();
    model.data_parallel_size = 2;
    model.kv_events_endpoint = "tcp://*:5557".to_string();
    let mut servicer_cfg = ServicerConfig::new("127.0.0.1:0", &tcp_addr, &tcp_addr);
    servicer_cfg.engine_count = 2;
    servicer_cfg.engine_startup_timeout = Duration::from_secs(10);
    servicer_cfg.engine_startup_ceiling = None;

    let server = VllmServicerServer::start(VllmServicerConfig {
        parallel_config: Default::default(),
        servicer: servicer_cfg,
        model,
        media_processor: None,
    })
    .expect("tcp servicer starts");

    let kv_cfg = |endpoint: &str| KvEventsConfig {
        enable_kv_cache_events: true,
        publisher: "zmq".to_string(),
        endpoint: endpoint.to_string(),
        replay_endpoint: None,
        buffer_steps: 1000,
        hwm: 1000,
        max_queue_size: 1000,
        topic: String::new(),
    };
    let dial = |rank: u32, ep: &str| {
        connect_to_frontend(
            &tcp_addr,
            EngineId::from_engine_index(rank),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: rank,
                kv_events_config: Some(kv_cfg(ep)),
                ..ready_response()
            },
        )
    };
    let (rank0, rank1) = tokio::join!(dial(0, "tcp://127.0.0.1:41001"), dial(1, "tcp://*:5557"));
    let _rank0 = rank0.expect("rank 0 handshake");
    let _rank1 = rank1.expect("rank 1 handshake");
    wait_until(|| server.engine_ready()).await;

    assert!(
        server.state.shared.kv_relay().is_none(),
        "wildcard kv_events_config on multi-rank tcp:// must not install a relay"
    );
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let err = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("SubscribeKvEvents must be UNIMPLEMENTED when relay is refused");
    assert_eq!(err.code(), Code::Unimplemented);

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn tcp_servicer_refuses_ephemeral_port_zero_fallback_when_handshake_omits_kv_events() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("free tcp port");
    let handshake_port = listener.local_addr().unwrap().port();
    drop(listener);
    let tcp_addr = format!("tcp://127.0.0.1:{handshake_port}");

    let mut model = model_info();
    model.data_parallel_size = 1;
    model.kv_events_endpoint = "tcp://*:0".to_string();
    let mut servicer_cfg = ServicerConfig::new("127.0.0.1:0", &tcp_addr, &tcp_addr);
    servicer_cfg.engine_count = 1;
    servicer_cfg.engine_startup_timeout = Duration::from_secs(10);
    servicer_cfg.engine_startup_ceiling = None;

    let server = VllmServicerServer::start(VllmServicerConfig {
        parallel_config: Default::default(),
        servicer: servicer_cfg,
        model,
        media_processor: None,
    })
    .expect("tcp servicer starts");

    assert!(
        !server.kv_relay_subscribed(),
        "pending TCP KV relay must not report subscribed before handshake"
    );
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let early = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("early SubscribeKvEvents before TCP handshake must be UNAVAILABLE");
    assert_eq!(early.code(), Code::Unavailable);
    let early_loads = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect_err("early loads_only before TCP handshake must be UNAVAILABLE");
    assert_eq!(early_loads.code(), Code::Unavailable);

    let _engine = connect_to_frontend(
        &tcp_addr,
        EngineId::from_engine_index(0),
        EngineCoreReadyResponse {
            data_parallel_size: 1,
            data_parallel_rank: 0,
            kv_events_config: None,
            ..ready_response()
        },
    )
    .await
    .expect("engine handshake");
    wait_until(|| server.engine_ready()).await;

    assert!(
        server.state.shared.kv_relay().is_none(),
        "ephemeral tcp://*:0 boot endpoint must not install a fallback relay on port 0"
    );
    assert!(
        server.kv_relay_subscribed(),
        "disabled TCP KV relay after handshake reports subscribed (nothing to wait for)"
    );
    let err = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("SubscribeKvEvents must be UNIMPLEMENTED when fallback is refused");
    assert_eq!(err.code(), Code::Unimplemented);

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn same_host_ipc_servicer_keeps_boot_kv_relay_untouched_and_drops_replaced_relay() {
    use engine_zmq_client::protocol::handshake::KvEventsConfig;

    let dir = tempfile::TempDir::new().expect("temp dir");
    let ipc_base = format!("ipc://{}/wire", dir.path().display());
    let handshake = format!("ipc://{}/handshake.sock", dir.path().display());

    let mut model = model_info();
    model.data_parallel_size = 2;
    model.kv_events_endpoint = "tcp://127.0.0.1:45557".to_string();
    model.kv_events_topic = "boot-topic".to_string();
    let mut servicer_cfg = ServicerConfig::new("127.0.0.1:0", &ipc_base, &handshake);
    servicer_cfg.engine_count = 2;
    servicer_cfg.engine_startup_timeout = Duration::from_secs(10);
    servicer_cfg.engine_startup_ceiling = None;

    let server = VllmServicerServer::start(VllmServicerConfig {
        parallel_config: Default::default(),
        servicer: servicer_cfg,
        model,
        media_processor: None,
    })
    .expect("servicer starts");

    let boot_relay = server.state.shared.kv_relay().expect("boot relay");
    let boot_weak = Arc::downgrade(&boot_relay);
    assert_eq!(boot_relay.sources().len(), 2);
    assert_eq!(boot_relay.sources()[0].endpoint, "tcp://127.0.0.1:45557");
    assert_eq!(boot_relay.sources()[1].endpoint, "tcp://127.0.0.1:45558");
    drop(boot_relay);

    let dial = |rank: u32| {
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(rank),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: rank,
                kv_events_config: Some(KvEventsConfig {
                    enable_kv_cache_events: true,
                    publisher: "zmq".to_string(),
                    endpoint: "tcp://*:45557".to_string(),
                    replay_endpoint: None,
                    buffer_steps: 1000,
                    hwm: 1000,
                    max_queue_size: 1000,
                    topic: "handshake-topic".to_string(),
                }),
                ..ready_response()
            },
        )
    };
    let (r0, r1) = tokio::join!(dial(0), dial(1));
    let _r0 = r0.expect("rank 0 handshake");
    let _r1 = r1.expect("rank 1 handshake");
    wait_until(|| server.engine_ready()).await;

    let after = server
        .state
        .shared
        .kv_relay()
        .expect("boot relay preserved");
    assert!(
        Arc::ptr_eq(&after, &boot_weak.upgrade().expect("boot relay alive")),
        "same-host ipc:// handshake must not replace the boot KvEventRelay"
    );
    drop(after);

    let replacement = KvEventRelay::for_publisher("tcp://127.0.0.1:45560", None, "replaced", 1)
        .expect("replacement relay");
    server.state.shared.install_kv_relay(replacement);
    assert!(
        boot_weak.upgrade().is_none(),
        "replaced boot KvEventRelay must be dropped so its tasks abort"
    );

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn tcp_servicer_subscribe_kv_events_surfaces_connection_failure_when_handshake_fails() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("free tcp port");
    let handshake_port = listener.local_addr().unwrap().port();
    drop(listener);
    let tcp_addr = format!("tcp://127.0.0.1:{handshake_port}");

    let mut model = model_info();
    model.data_parallel_size = 1;
    let mut servicer_cfg = ServicerConfig::new("127.0.0.1:0", &tcp_addr, &tcp_addr);
    servicer_cfg.engine_count = 1;
    servicer_cfg.engine_startup_timeout = Duration::from_millis(300);
    servicer_cfg.engine_startup_ceiling = None;

    let server = VllmServicerServer::start(VllmServicerConfig {
        parallel_config: Default::default(),
        servicer: servicer_cfg,
        model,
        media_processor: None,
    })
    .expect("tcp servicer starts");

    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let deadline = Instant::now() + Duration::from_secs(10);
    while server.last_error().unwrap().is_none() {
        assert!(Instant::now() < deadline, "expected handshake timeout");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let err = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest::default())
        .await
        .expect_err("SubscribeKvEvents after failed handshake must fail with UNAVAILABLE");
    assert_eq!(err.code(), Code::Unavailable);
    assert!(
        err.message().contains("engine connection failed:"),
        "expected connection failure reason, got: {}",
        err.message()
    );
    assert!(
        err.message().contains("timed out"),
        "expected timeout detail, got: {}",
        err.message()
    );

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn loads_only_subscription_for_lone_nonzero_rank_streams_and_masks_that_rank() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut cfg = config(dir.path(), &handshake, model_info());
    cfg.servicer.engine_count = 1;
    cfg.model.data_parallel_size = 1;
    let server = VllmServicerServer::start(cfg).expect("servicer starts");
    let engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(1),
        EngineCoreReadyResponse {
            data_parallel_rank: 1,
            ..ready_response()
        },
    )
    .await
    .expect("rank 1 handshake");
    let (_engine_in, mut engine_out) = engine.split();
    wait_until(|| server.engine_ready()).await;

    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let polled_before = client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("polled before snapshot")
        .into_inner();
    let polled_ranks_before: Vec<i32> = polled_before.loads.iter().map(|l| l.dp_rank).collect();
    assert_eq!(polled_ranks_before, [1]);
    assert_eq!(polled_before.dp_rank_count, 1);
    assert!(!polled_before.dp_rank_count_verified);

    let mut stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only subscribes")
        .into_inner();
    let placeholder = tokio::time::timeout(Duration::from_secs(5), stream.message())
        .await
        .expect("placeholder in time")
        .expect("stream ok")
        .expect("placeholder batch");
    assert_eq!(placeholder.dp_rank, Some(1));
    let load = placeholder.load.expect("placeholder EngineLoad");
    assert_eq!(load.dp_rank_count, Some(0));
    assert_eq!(load.dp_rank_mask, Some(0b10));

    engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 3,
                num_waiting_reqs: 1,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let batch = tokio::time::timeout_at(deadline, stream.message())
            .await
            .expect("reported rank 1 in time")
            .expect("stream ok")
            .expect("reported batch");
        assert_eq!(batch.dp_rank, Some(1));
        let load = batch.load.expect("reported EngineLoad");
        assert_eq!(load.dp_rank_mask, Some(0b10));
        if load.dp_rank_count == Some(1) && load.running_requests == 3 {
            break;
        }
    }
    let polled_after = client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("polled after snapshot")
        .into_inner();
    let polled_ranks_after: Vec<i32> = polled_after.loads.iter().map(|l| l.dp_rank).collect();
    assert_eq!(polled_ranks_after, [1]);
    assert_eq!(polled_after.dp_rank_count, 1);
    assert!(polled_after.dp_rank_count_verified);
    drop(stream);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn same_host_kv_subscription_emits_heartbeats_for_lone_nonzero_rank() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut model = model_info();
    model.data_parallel_size = 1;
    model.kv_events_endpoint = format!("ipc://{}/kv.sock", dir.path().display());
    let mut cfg = config(dir.path(), &handshake, model);
    cfg.servicer.engine_count = 1;
    let server = VllmServicerServer::start(cfg).expect("servicer starts");
    let _engine = connect_to_frontend(
        &handshake,
        EngineId::from_engine_index(1),
        EngineCoreReadyResponse {
            data_parallel_rank: 1,
            ..ready_response()
        },
    )
    .await
    .expect("rank 1 handshake");
    wait_until(|| server.engine_ready()).await;

    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let mut stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            load_records_before_first_batch: true,
            ..Default::default()
        })
        .await
        .expect("kv stream subscribes")
        .into_inner();
    let batch = tokio::time::timeout(Duration::from_secs(3), stream.message())
        .await
        .expect("heartbeat arrives for lone nonzero rank")
        .expect("stream ok")
        .expect("batch item");
    assert_eq!(batch.dp_rank, Some(1));
    let load = batch.load.expect("EngineLoad");
    assert_eq!(load.dp_rank_mask, Some(0b10));
    drop(stream);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn lone_opaque_vllm_rank_keeps_queued_tokens_on_pending_unpinned_request() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut cfg = config(dir.path(), &handshake, model_info());
    cfg.servicer.engine_count = 1;
    cfg.model.data_parallel_size = 1;
    let server = VllmServicerServer::start(cfg).expect("servicer starts");
    let engine = connect_to_frontend(
        &handshake,
        EngineId::from(b"opaque-r1"),
        EngineCoreReadyResponse {
            data_parallel_rank: 1,
            kv_cache_size_tokens: Some(64_000),
            ..ready_response()
        },
    )
    .await
    .expect("opaque rank 1 handshake");
    let (mut engine_in, _engine_out) = engine.split();
    wait_until(|| server.engine_ready()).await;

    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let stream = client
        .generate(generate_request("r1", true, Vec::new()))
        .await
        .expect("generate")
        .into_inner();
    let added = recv_add(&mut engine_in).await;
    assert_eq!(added.request_id, "r1");

    let loads = client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    assert_eq!(loads.loads.len(), 1);
    assert_eq!(loads.loads[0].dp_rank, 1);
    assert_eq!(loads.loads[0].num_waiting_uncached_tokens, 3);
    assert_eq!(loads.loads[0].max_total_num_tokens, 64_000);

    let mut load_stream = client
        .subscribe_kv_events(common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        })
        .await
        .expect("loads_only subscribes")
        .into_inner();
    let pushed = tokio::time::timeout(Duration::from_secs(5), load_stream.message())
        .await
        .expect("placeholder in time")
        .expect("stream ok")
        .expect("placeholder batch");
    assert_eq!(pushed.dp_rank, Some(1));
    let pushed_load = pushed.load.expect("EngineLoad");
    assert_eq!(pushed_load.max_total_num_tokens, Some(64_000));
    assert_eq!(pushed_load.dp_rank_mask, Some(0b10));
    drop(load_stream);
    drop(stream);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn mixed_indexed_and_opaque_vllm_ranks_credit_each_peers_queued_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut cfg = config(dir.path(), &handshake, model_info());
    cfg.servicer.engine_count = 2;
    cfg.model.data_parallel_size = 2;
    let server = VllmServicerServer::start(cfg).expect("servicer starts");
    let (eng1, eng2) = tokio::join!(
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(1),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: 1,
                kv_cache_size_tokens: Some(32_000),
                ..ready_response()
            },
        ),
        connect_to_frontend(
            &handshake,
            EngineId::from(b"opaque-r2"),
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                data_parallel_rank: 2,
                kv_cache_size_tokens: Some(64_000),
                ..ready_response()
            },
        ),
    );
    let (mut eng1_in, _eng1_out) = eng1.expect("indexed rank 1").split();
    let (mut eng2_in, mut eng2_out) = eng2.expect("opaque rank 2").split();
    wait_until(|| server.engine_ready()).await;

    async fn next_add(rx: &mut MockEngineInput) -> String {
        loop {
            match rx.recv().bounded().await.unwrap() {
                EngineInbound::Add(req) => return req.request_id,
                EngineInbound::StartDpWave { .. } => continue,
                other => panic!("expected Add, got {other:?}"),
            }
        }
    }

    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let mut pinned = generate_request("r1", true, Vec::new());
    pinned.data_parallel_rank = Some(1);
    let s1 = client
        .generate(pinned)
        .await
        .expect("pinned rank 1")
        .into_inner();
    assert_eq!(next_add(&mut eng1_in).await, "r1");

    let mut unpinned = generate_request("r2", true, Vec::new());
    if let Some(vllm::generate_request::Input::Tokenized(tokenized)) = unpinned.input.as_mut() {
        tokenized.input_ids.push(42);
    }
    let mut s2 = client
        .generate(unpinned)
        .await
        .expect("unpinned opaque rank 2")
        .into_inner();
    assert_eq!(next_add(&mut eng2_in).await, "r2");

    let loads = client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads")
        .into_inner();
    let by_rank: Vec<(i32, i32)> = loads
        .loads
        .iter()
        .map(|l| (l.dp_rank, l.num_waiting_uncached_tokens))
        .collect();
    assert_eq!(by_rank, vec![(1, 3), (2, 4)]);

    // Stream tokens with prefill_stats on r2 to verify per-choice ChoiceLoad credits rank 2.
    eng2_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "r2".into(),
                new_token_ids: vec![10, 11],
                prefill_stats: Some(PrefillStats {
                    num_prompt_tokens: 4,
                    num_cached_tokens: 2,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            scheduler_stats: None,
            ..Default::default()
        }))
        .await
        .unwrap();
    assert_eq!(
        chunk_tokens(s2.message().bounded().await.unwrap().unwrap()),
        vec![10, 11]
    );
    let after = client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .expect("get_loads after choice output")
        .into_inner();
    let r1 = after.loads.iter().find(|l| l.dp_rank == 1).unwrap();
    let r2 = after.loads.iter().find(|l| l.dp_rank == 2).unwrap();
    assert_eq!(r1.max_total_num_tokens, 32_000);
    assert_eq!(r2.max_total_num_tokens, 64_000);
    assert_eq!(r1.cache_hit_rate, 0.0);
    assert_eq!(r1.gen_throughput, 0.0);
    assert!((r2.cache_hit_rate - 0.5).abs() < 1e-9, "{r2:?}");
    assert!(r2.gen_throughput > 0.0, "{r2:?}");
    drop(s1);
    drop(s2);
    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn pushed_load_age_tracks_staleness_and_idle_stays_fresh() {
    let mut h = harness(model_info(), None).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let cold = kv_events::LoadSource::load(&source, Some(0)).expect("cold placeholder");
    assert_eq!(
        (cold.running_requests, cold.age_ms, cold.dp_rank_count),
        (0, 0, Some(0))
    );

    let mut wave1 = h
        .client
        .generate(generate_request("w1", true, Vec::new()))
        .await
        .expect("wave 1")
        .into_inner();
    recv_add(&mut h.engine_in).await;
    tokio::time::sleep(Duration::from_millis(60)).await;
    let cold_pending = kv_events::LoadSource::load(&source, Some(0)).expect("cold pending");
    assert_eq!(
        (cold_pending.age_ms, cold_pending.dp_rank_count),
        (0, Some(0))
    );
    assert!(cold_pending.waiting_uncached_tokens.unwrap_or(0) > 0);

    h.engine_out
        .send_outputs(&batch(
            "w1",
            vec![10],
            None,
            Some(SchedulerStats {
                num_running_reqs: 1,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.25,
                ..Default::default()
            }),
        ))
        .await
        .unwrap();
    chunk_tokens(wave1.message().bounded().await.unwrap().unwrap());
    tokio::time::sleep(Duration::from_millis(120)).await;
    let busy_stale = kv_events::LoadSource::load(&source, Some(0)).expect("stale busy");
    assert_eq!(busy_stale.running_requests, 1);
    assert!(
        busy_stale.age_ms >= 100,
        "cached busy vLLM snapshot must age between batches: {busy_stale:?}"
    );

    let before_refresh = Instant::now();
    h.engine_out
        .send_outputs(&batch(
            "w1",
            vec![11],
            None,
            Some(SchedulerStats {
                num_running_reqs: 1,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.25,
                ..Default::default()
            }),
        ))
        .await
        .unwrap();
    chunk_tokens(wave1.message().bounded().await.unwrap().unwrap());
    let refreshed = kv_events::LoadSource::load(&source, Some(0)).expect("refreshed busy");
    let refresh_ceiling = u32::try_from(before_refresh.elapsed().as_millis()).unwrap() + 5;
    assert!(
        refreshed.age_ms <= refresh_ceiling,
        "fresh batch must reset age: got {} > {refresh_ceiling}",
        refreshed.age_ms
    );

    h.engine_out
        .send_outputs(&batch(
            "w1",
            vec![12],
            Some(EngineCoreFinishReason::Stop),
            Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.25,
                ..Default::default()
            }),
        ))
        .await
        .unwrap();
    while wave1.message().bounded().await.unwrap().is_some() {}
    tokio::time::sleep(Duration::from_millis(120)).await;
    let idle = kv_events::LoadSource::load(&source, Some(0)).expect("confirmed idle");
    assert_eq!(
        (idle.running_requests, idle.age_ms),
        (0, 0),
        "confirmed idle vLLM rank must stay fresh: {idle:?}"
    );

    let _wave2 = h
        .client
        .generate(generate_request("w2", true, Vec::new()))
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
async fn unindexed_engine_pushed_placeholder_stays_untouched_from_main() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let server = VllmServicerServer::start(config(dir.path(), &handshake, model_info()))
        .expect("servicer starts");
    let engine = connect_to_frontend(&handshake, EngineId::from(b"unindexed"), ready_response())
        .await
        .expect("unindexed mock engine handshake");
    wait_until(|| server.engine_ready()).await;
    let mut client = VllmEngineClient::new(grpc_channel(server.address()).await);
    let (mut engine_in, _engine_out) = engine.split();
    let source = kv_events::LoadFromState(Arc::downgrade(&server.state));

    let _pending = client
        .generate(generate_request("u1", true, Vec::new()))
        .await
        .expect("generate on unindexed engine")
        .into_inner();
    recv_add(&mut engine_in).await;

    tokio::time::sleep(Duration::from_millis(120)).await;
    let pushed = kv_events::LoadSource::load(&source, Some(0)).expect("unindexed placeholder");
    assert_eq!(pushed.age_ms, 0);
    assert_eq!(pushed.dp_rank_count, Some(0));
    assert_eq!(pushed.waiting_uncached_tokens, Some(3));

    server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn open_loads_only_stream_terminates_and_rank_load_clears_on_engine_death() {
    use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;

    let mut h = harness(model_info(), None).await;
    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 2,
                num_waiting_reqs: 1,
                kv_cache_usage: 0.4,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .expect("send stats");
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
        .expect("vllm loads_only resolves after terminal disconnect");
    match next {
        Err(status) => {
            assert_eq!(status.code(), Code::Unavailable);
            assert_eq!(status.message(), "engine is not alive");
        }
        other => panic!("vllm loads_only must terminate with Unavailable, got {other:?}"),
    }
    assert!(h.server.state.rank_load_with_status(Some(0)).is_none());

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn get_loads_returns_unavailable_when_engine_disconnects_mid_collection() {
    use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;

    let mut h = harness(model_info(), None).await;
    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 2,
                num_waiting_reqs: 1,
                kv_cache_usage: 0.4,
                ..Default::default()
            }),
            ..Default::default()
        }))
        .await
        .expect("send stats");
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
async fn vllm_get_loads_and_pushed_record_populate_active_token_usage() {
    let (mut h, _rank1_in, mut rank1_out) = two_rank_harness(model_info()).await;

    for (running, waiting, kv, expected_active) in [
        (2_u64, 1_u64, 0.25_f64, Some(0.25)),
        (0, 1, 0.35, Some(0.35)),
        (1, 0, 0.0, Some(0.0)),
        (3, 0, 1.0, Some(1.0)),
        (4, 0, f64::NAN, None),
        (5, 0, 1.25, None),
        (6, 0, -0.1, None),
    ] {
        rank1_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 1,
                scheduler_stats: Some(SchedulerStats {
                    num_running_reqs: running,
                    num_waiting_reqs: waiting,
                    kv_cache_usage: kv,
                    ..Default::default()
                }),
                ..Default::default()
            }))
            .await
            .expect("send rank 1 stats");

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let answer = loop {
            let answer = h
                .client
                .get_loads(vllm::GetLoadsRequest::default())
                .await
                .expect("GetLoads answers")
                .into_inner();
            let rank1 = answer.loads.iter().find(|load| load.dp_rank == 1);
            if rank1.is_some_and(|load| {
                let kv_matches = (kv.is_nan() && load.token_usage.is_nan())
                    || (load.token_usage - kv).abs() < 1e-9;
                load.num_running_reqs == running as i32
                    && load.num_waiting_reqs == waiting as i32
                    && kv_matches
            }) {
                break answer;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "rank 1 stats (running={running}, kv={kv}) did not land: {answer:?}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        };

        let rank0 = answer.loads.iter().find(|load| load.dp_rank == 0).unwrap();
        assert!(rank0.is_placeholder);
        assert_eq!(rank0.active_token_usage, None);
        let pushed_rank0 = h.server.state.rank_load(Some(0)).expect("rank 0 record");
        assert_eq!(pushed_rank0.active_token_usage, None);

        let rank1 = answer.loads.iter().find(|load| load.dp_rank == 1).unwrap();
        assert!(!rank1.is_placeholder);
        assert_eq!(
            rank1.active_token_usage, expected_active,
            "GetLoads active_token_usage for running={running}, kv={kv}"
        );
        let pushed_rank1 = h.server.state.rank_load(Some(1)).expect("rank 1 record");
        assert_eq!(
            pushed_rank1.active_token_usage, expected_active,
            "pushed EngineLoad active_token_usage for running={running}, kv={kv}"
        );
    }

    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn prefill_throughput_falls_back_to_servicer_probe_when_scheduled_event_is_absent() {
    use engine_zmq_client::protocol::vllm::output::{EngineCoreEvent, EngineCoreEventType};

    let mut off_model = model_info();
    off_model.log_stats = Some(false);
    let mut h = harness(off_model, None).await;
    let loads = &h.server.state.shared.loads;
    for id in ["f1", "f2"] {
        let mut stream = h
            .client
            .generate(generate_request(id, true, Vec::new()))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(recv_add(&mut h.engine_in).await.request_id, id);
        tokio::time::sleep(Duration::from_millis(10)).await;
        h.engine_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                timestamp: 10.5,
                outputs: vec![EngineCoreOutput {
                    request_id: id.into(),
                    new_token_ids: vec![10],
                    finish_reason: Some(EngineCoreFinishReason::Length),
                    prefill_stats: Some(PrefillStats {
                        num_prompt_tokens: 3,
                        num_cached_tokens: 1,
                        num_computed_tokens: 2,
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                scheduler_stats: Some(SchedulerStats::default()),
                ..Default::default()
            }))
            .await
            .unwrap();
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(loads.prefill_samples(0), 2);
    let polled = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    let rate = polled.loads[0]
        .prefill_throughput
        .expect("fallback probe calibrates prefill_throughput when log_stats is Some(false)");
    assert!(rate > 0.0 && rate <= 500.0, "{rate} tokens per second");
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    assert_eq!(
        kv_events::LoadSource::load(&source, Some(0))
            .unwrap()
            .prefill_throughput,
        Some(rate)
    );

    let mut preempted = h
        .client
        .generate(generate_request("f-preempt", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "f-preempt");
    tokio::time::sleep(Duration::from_millis(10)).await;
    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            timestamp: 12.0,
            outputs: vec![EngineCoreOutput {
                request_id: "f-preempt".into(),
                new_token_ids: vec![10],
                finish_reason: Some(EngineCoreFinishReason::Length),
                events: Some(vec![EngineCoreEvent {
                    r#type: EngineCoreEventType::Preempted,
                    timestamp: 11.0,
                }]),
                prefill_stats: Some(PrefillStats {
                    num_prompt_tokens: 3,
                    num_cached_tokens: 0,
                    num_computed_tokens: 3,
                    ..Default::default()
                }),
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats::default()),
            ..Default::default()
        }))
        .await
        .unwrap();
    while preempted.message().bounded().await.unwrap().is_some() {}
    assert_eq!(
        loads.prefill_samples(0),
        2,
        "preempted request must not fall back to the servicer probe"
    );

    let mut aborted = h
        .client
        .generate(generate_request("f-abort", true, Vec::new()))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "f-abort");
    tokio::time::sleep(Duration::from_millis(10)).await;
    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            timestamp: 13.0,
            outputs: vec![EngineCoreOutput {
                request_id: "f-abort".into(),
                finish_reason: Some(EngineCoreFinishReason::Abort),
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats::default()),
            ..Default::default()
        }))
        .await
        .unwrap();
    while aborted.message().bounded().await.unwrap().is_some() {}
    assert_eq!(
        loads.prefill_samples(0),
        2,
        "aborted request must not fall back to the servicer probe"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut default_h = harness(model_info(), None).await;
    for id in ["d1", "d2"] {
        let mut stream = default_h
            .client
            .generate(generate_request(id, true, Vec::new()))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(recv_add(&mut default_h.engine_in).await.request_id, id);
        tokio::time::sleep(Duration::from_millis(10)).await;
        default_h
            .engine_out
            .send_outputs(&batch(
                id,
                vec![10],
                Some(EngineCoreFinishReason::Length),
                Some(SchedulerStats::default()),
            ))
            .await
            .unwrap();
        while stream.message().bounded().await.unwrap().is_some() {}
    }
    assert_eq!(default_h.server.state.shared.loads.prefill_samples(0), 0);
    let default_loads = default_h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(default_loads.loads[0].prefill_throughput, None);
    default_h
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
}

#[tokio::test]
async fn fallback_prefill_probe_arms_before_submitted_queued_lock_wait() {
    use std::sync::mpsc;

    let mut off_model = model_info();
    off_model.log_stats = Some(false);
    let mut h = harness(off_model, None).await;
    let loads = &h.server.state.shared.loads;

    for (i, id) in ["lock-1", "lock-2"].into_iter().enumerate() {
        let (locked_tx, locked_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let state = Arc::clone(&h.server.state);
        let holder = std::thread::spawn(move || {
            let _guard = state.shared.loads.lock_for_test();
            locked_tx.send(()).unwrap();
            let _ = release_rx.recv();
        });
        locked_rx.recv().unwrap();

        let entered_rx = loads.before_submitted_lock_for_test();
        let req_fut = h.client.generate(generate_request(id, true, Vec::new()));
        let release_fut = async {
            entered_rx
                .bounded()
                .await
                .expect("submitted_queued reached lock");
            tokio::time::sleep(Duration::from_millis(60)).await;
            let released_at = loads.now_secs();
            release_tx.send(()).unwrap();
            released_at
        };
        let (response, released_at) = tokio::join!(req_fut, release_fut);
        holder.join().unwrap();

        let mut stream = response.unwrap().into_inner();
        assert_eq!(recv_add(&mut h.engine_in).await.request_id, id);
        h.engine_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                timestamp: 10.5,
                outputs: vec![EngineCoreOutput {
                    request_id: id.into(),
                    new_token_ids: vec![10],
                    finish_reason: Some(EngineCoreFinishReason::Length),
                    prefill_stats: Some(PrefillStats {
                        num_prompt_tokens: 3,
                        num_cached_tokens: 0,
                        num_computed_tokens: 3,
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                scheduler_stats: None,
                ..Default::default()
            }))
            .await
            .unwrap();
        while stream.message().bounded().await.unwrap().is_some() {}
        wait_until(|| h.server.active_requests() == 0 && loads.pending() == 0).await;

        let intervals = loads.prefill_intervals(0);
        assert_eq!(
            intervals.len(),
            i + 1,
            "{id}: expected a distinct prefill interval for each sequential probe"
        );
        let (start, end) = intervals[i];
        assert!(
            start < released_at && end > released_at,
            "{id}: probe [{start:.6}, {end:.6}] must span lock release at {released_at:.6}"
        );
    }

    assert_eq!(
        loads.prefill_samples(0),
        2,
        "tracker lock wait must not shorten the fallback prefill interval"
    );
    let rate = loads
        .estimate(0, 0)
        .prefill_throughput
        .expect("fallback probe calibrates prefill_throughput across lock wait");
    assert!(rate > 0.0 && rate <= 100.0, "{rate} tokens per second");
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test(start_paused = true)]
async fn log_stats_false_returns_immediately_from_log_engine_stats() {
    let dir = tempfile::tempdir().unwrap();
    let handshake = handshake_address(dir.path());
    let mut off_model = model_info();
    off_model.log_stats = Some(false);
    let (off_state, _, _) =
        VllmServicerServer::build_parts(config(dir.path(), &handshake, off_model), None, None)
            .expect("build off state");
    tokio::time::timeout(Duration::from_secs(1), info::log_engine_stats(off_state))
        .await
        .expect("log_engine_stats returns immediately when log_stats is Some(false)");

    let mut on_model = model_info();
    on_model.log_stats = Some(true);
    let (on_state, _, _) =
        VllmServicerServer::build_parts(config(dir.path(), &handshake, on_model), None, None)
            .expect("build on state");
    assert!(
        tokio::time::timeout(Duration::from_secs(1), info::log_engine_stats(on_state))
            .await
            .is_err(),
        "log_engine_stats keeps ticking when log_stats is Some(true)"
    );
}

#[tokio::test]
async fn log_stats_false_skips_kv_transfer_accumulation() {
    use engine_zmq_client::protocol::kv_transfer::KvTransferStats;

    let mut model = model_info();
    model.log_stats = Some(false);
    let mut h = harness(model, None).await;
    h.engine_out
        .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                ..Default::default()
            }),
            kv_transfer: Some(Box::new(
                KvTransferStats::default().with_samples("transfer_duration", vec![0.5]),
            )),
            ..Default::default()
        }))
        .await
        .unwrap();
    let client = h.server.state.shared.engine().expect("connected");
    wait_until(|| {
        client
            .get_loads()
            .loads
            .iter()
            .any(|load| load.num_running_reqs == 1)
    })
    .await;
    assert!(
        client.take_kv_transfer().is_empty(),
        "kv transfer samples must not accumulate when periodic stats logging is off"
    );
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn log_stats_false_pd_decode_still_bounds_queued_tokens() {
    let mut model = decode_side_on("NixlConnector");
    model.pd_local_tail = 3;
    model.log_stats = Some(false);
    let mut h = harness(model, None).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
    let dec = h
        .client
        .generate(vllm::GenerateRequest {
            request_id: "pd-dec-log-stats-off".to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![5; 600],
                },
            )),
            kv_transfer_params_json: Some(r#"{"do_remote_prefill":true}"#.to_string()),
            sampling_params: Some(vllm::SamplingParams {
                n: 1,
                max_tokens: Some(4),
                temperature: Some(0.0),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        })
        .await
        .expect("pd decode with log_stats=false")
        .into_inner();
    assert_eq!(
        recv_add(&mut h.engine_in).await.request_id,
        "pd-dec-log-stats-off"
    );
    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.loads[0].num_waiting_uncached_tokens, 3);
    let pushed = kv_events::LoadSource::load(&source, Some(0)).expect("pushed load");
    assert_eq!(pushed.waiting_uncached_tokens, Some(3));
    assert_eq!(pushed.prefill_pending_tokens, Some(3));
    drop(dec);
    assert_eq!(
        recv_abort(&mut h.engine_in).await,
        vec!["pd-dec-log-stats-off"]
    );
    wait_until(|| h.server.active_requests() == 0).await;
    h.server.stop(Duration::from_secs(5)).expect("clean stop");
}

#[tokio::test]
async fn pd_decode_local_tail_is_not_double_discounted_by_remote_prefill_hit_rate() {
    let pd_req = |id: &str| vllm::GenerateRequest {
        request_id: id.to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![5; 600],
            },
        )),
        kv_transfer_params_json: Some(r#"{"do_remote_prefill":true}"#.to_string()),
        sampling_params: Some(vllm::SamplingParams {
            n: 1,
            max_tokens: Some(4),
            temperature: Some(0.0),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };

    for log_stats in [Some(false), None] {
        let mut model = decode_side_on("NixlConnector");
        model.pd_local_tail = 3;
        model.log_stats = log_stats;
        let mut h = harness(model, None).await;
        let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));
        let empty_stats = || (log_stats != Some(false)).then(SchedulerStats::default);

        let mut first = h
            .client
            .generate(pd_req("pd-dec-1"))
            .await
            .expect("first pd decode")
            .into_inner();
        assert_eq!(recv_add(&mut h.engine_in).await.request_id, "pd-dec-1");
        h.engine_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                timestamp: 10.0,
                outputs: vec![EngineCoreOutput {
                    request_id: "pd-dec-1".into(),
                    new_token_ids: Vec::new(),
                    ..Default::default()
                }],
                scheduler_stats: empty_stats(),
                ..Default::default()
            }))
            .await
            .unwrap();
        h.engine_out
            .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                timestamp: 10.1,
                outputs: vec![EngineCoreOutput {
                    request_id: "pd-dec-1".into(),
                    new_token_ids: vec![10],
                    finish_reason: Some(EngineCoreFinishReason::Stop),
                    prefill_stats: Some(PrefillStats {
                        num_prompt_tokens: 600,
                        num_cached_tokens: 590,
                        num_computed_tokens: 10,
                        ..Default::default()
                    }),
                    ..Default::default()
                }],
                scheduler_stats: empty_stats(),
                ..Default::default()
            }))
            .await
            .unwrap();
        while first.message().bounded().await.unwrap().is_some() {}
        wait_until(|| h.server.active_requests() == 0).await;

        let second = h
            .client
            .generate(pd_req("pd-dec-2"))
            .await
            .expect("second pd decode")
            .into_inner();
        assert_eq!(recv_add(&mut h.engine_in).await.request_id, "pd-dec-2");
        if log_stats != Some(false) {
            h.engine_out
                .send_outputs(&EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                    engine_index: 0,
                    timestamp: 10.2,
                    scheduler_stats: Some(SchedulerStats {
                        num_waiting_reqs: 1,
                        ..Default::default()
                    }),
                    ..Default::default()
                }))
                .await
                .unwrap();
            let client = h.server.state.shared.engine().expect("connected");
            wait_until(|| {
                client
                    .get_loads()
                    .loads
                    .iter()
                    .any(|load| load.num_waiting_reqs == 1)
            })
            .await;
        }
        let loads = h
            .client
            .get_loads(vllm::GetLoadsRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert!(
            (loads.loads[0].cache_hit_rate - 590.0 / 600.0).abs() < 1e-9,
            "log_stats={log_stats:?}: {:?}",
            loads.loads[0]
        );
        assert_eq!(
            loads.loads[0].num_waiting_uncached_tokens, 3,
            "log_stats={log_stats:?}"
        );
        let pushed = kv_events::LoadSource::load(&source, Some(0)).expect("pushed load");
        assert_eq!(
            pushed.waiting_uncached_tokens,
            Some(3),
            "log_stats={log_stats:?}"
        );
        assert_eq!(
            pushed.prefill_pending_tokens,
            Some(3),
            "log_stats={log_stats:?}"
        );

        drop(second);
        assert_eq!(recv_abort(&mut h.engine_in).await, vec!["pd-dec-2"]);
        wait_until(|| h.server.active_requests() == 0).await;
        h.server.stop(Duration::from_secs(5)).expect("clean stop");
    }
}

#[tokio::test]
async fn pd_decode_and_fan_out_bound_queued_and_pending_tokens_while_metrics_keep_true_prompt() {
    let mut model = decode_side_on("NixlConnector");
    model.pd_local_tail = 3;
    let mut h = metrics_harness_with(model, None, None).await;
    let source = kv_events::LoadFromState(Arc::downgrade(&h.server.state));

    let long_req =
        |id: &str, len: usize, n: u32, kv_json: Option<&str>, prompt_logprobs: Option<i32>| {
            vllm::GenerateRequest {
                request_id: id.to_string(),
                input: Some(vllm::generate_request::Input::Tokenized(
                    vllm::TokenizedInput {
                        original_text: String::new(),
                        input_ids: vec![5; len],
                    },
                )),
                kv_transfer_params_json: kv_json.map(str::to_string),
                sampling_params: Some(vllm::SamplingParams {
                    n,
                    max_tokens: Some(4),
                    temperature: Some(if n > 1 { 0.8 } else { 0.0 }),
                    prompt_logprobs,
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            }
        };

    const DECODE: Option<&str> = Some(r#"{"do_remote_prefill":true}"#);
    let mut dec = h
        .client
        .generate(long_req("pd-dec-1", 600, 1, DECODE, None))
        .await
        .expect("pd decode")
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "pd-dec-1");

    let loads = h
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.loads[0].num_waiting_uncached_tokens, 3);
    let pushed = kv_events::LoadSource::load(&source, Some(0)).expect("pushed load");
    assert_eq!(pushed.waiting_uncached_tokens, Some(3));
    assert_eq!(pushed.prefill_pending_tokens, Some(3));

    h.engine_out
        .send_outputs(&batch(
            "pd-dec-1",
            vec![10],
            Some(EngineCoreFinishReason::Stop),
            Some(SchedulerStats::default()),
        ))
        .await
        .unwrap();
    while dec.message().bounded().await.unwrap().is_some() {}
    wait_until(|| h.server.active_requests() == 0).await;

    let body = scrape(&h.server);
    assert_eq!(
        sample(&body, "smg_servicer_prompt_tokens_total", "rank=\"0\""),
        600.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_request_prompt_tokens_sum",
            "rank=\"0\""
        ),
        600.0
    );

    let cancel_before_output = h
        .client
        .generate(long_req("pd-dec-cancel", 600, 1, DECODE, None))
        .await
        .expect("pd decode cancelled before output")
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "pd-dec-cancel");
    assert_eq!(
        h.server.state.shared.loads.estimate(0, 1).queued_token_work,
        3
    );
    drop(cancel_before_output);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["pd-dec-cancel"]);
    wait_until(|| h.server.active_requests() == 0).await;
    let body = scrape(&h.server);
    assert_eq!(
        sample(&body, "smg_servicer_prompt_tokens_total", "rank=\"0\""),
        600.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_request_prompt_tokens_count",
            "rank=\"0\""
        ),
        2.0
    );
    assert_eq!(
        sample(
            &body,
            "smg_servicer_request_prompt_tokens_sum",
            "rank=\"0\""
        ),
        1200.0
    );

    let scored = h
        .client
        .generate(long_req("pd-scored", 600, 1, DECODE, Some(0)))
        .await
        .expect("scored pd decode")
        .into_inner();
    assert_eq!(recv_add(&mut h.engine_in).await.request_id, "pd-scored");
    assert_eq!(
        h.server.state.shared.loads.estimate(0, 1).queued_token_work,
        600
    );
    let pushed = kv_events::LoadSource::load(&source, Some(0)).expect("pushed scored");
    assert_eq!(pushed.prefill_pending_tokens, Some(600));
    drop(scored);
    assert_eq!(recv_abort(&mut h.engine_in).await, vec!["pd-scored"]);
    wait_until(|| {
        kv_events::LoadSource::load(&source, Some(0))
            .is_some_and(|l| l.prefill_pending_tokens == Some(0))
    })
    .await;

    let fan = h
        .client
        .generate(long_req("fan-1", 500, 3, None, None))
        .await
        .expect("fan-out")
        .into_inner();
    for i in 0..3 {
        assert_eq!(
            recv_add(&mut h.engine_in).await.request_id,
            format!("fan-1-{i}")
        );
    }
    assert_eq!(
        h.server.state.shared.loads.estimate(0, 1).queued_token_work,
        500
    );
    let pushed = kv_events::LoadSource::load(&source, Some(0)).expect("pushed fan-out");
    assert_eq!(pushed.prefill_pending_tokens, Some(500));
    drop(fan);
    wait_until(|| {
        kv_events::LoadSource::load(&source, Some(0))
            .is_some_and(|l| l.prefill_pending_tokens == Some(0))
    })
    .await;

    h.server.stop(Duration::from_secs(5)).expect("clean stop");

    let mut h_plain = harness(model_info(), None).await;
    let source_plain = kv_events::LoadFromState(Arc::downgrade(&h_plain.server.state));
    let dec_plain = h_plain
        .client
        .generate(long_req("pd-dec-no-conn", 600, 1, DECODE, None))
        .await
        .expect("pd decode on engine without kv connector")
        .into_inner();
    assert_eq!(
        recv_add(&mut h_plain.engine_in).await.request_id,
        "pd-dec-no-conn"
    );
    let loads = h_plain
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.loads[0].num_waiting_uncached_tokens, 600);
    let pushed = kv_events::LoadSource::load(&source_plain, Some(0)).expect("pushed no-conn");
    assert_eq!(pushed.prefill_pending_tokens, Some(600));
    drop(dec_plain);
    h_plain
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");

    let mut unknown_tail = decode_side_on("NixlConnector");
    unknown_tail.pd_local_tail = 0;
    let mut h_default = harness(unknown_tail, None).await;
    let source_default = kv_events::LoadFromState(Arc::downgrade(&h_default.server.state));
    let dec_default = h_default
        .client
        .generate(long_req("pd-dec-default", 600, 1, DECODE, None))
        .await
        .expect("pd decode default tail")
        .into_inner();
    assert_eq!(
        recv_add(&mut h_default.engine_in).await.request_id,
        "pd-dec-default"
    );
    let loads = h_default
        .client
        .get_loads(vllm::GetLoadsRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(loads.loads[0].num_waiting_uncached_tokens, 1);
    let pushed = kv_events::LoadSource::load(&source_default, Some(0)).expect("pushed default");
    assert_eq!(pushed.prefill_pending_tokens, Some(1));
    drop(dec_default);
    h_default
        .server
        .stop(Duration::from_secs(5))
        .expect("clean stop");
}

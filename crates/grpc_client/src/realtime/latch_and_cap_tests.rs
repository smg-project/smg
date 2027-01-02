use std::{net::SocketAddr, pin::Pin, sync::Arc};

use futures::Stream;
use tokio::{net::TcpListener, sync::oneshot};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{transport::Server, Code, Request, Response, Status, Streaming};

use super::{capabilities_to_worker, proto, OpenOutcome, RealtimeClient, PROTOCOL_VERSION};

type SessionStream = Pin<Box<dyn Stream<Item = Result<proto::ServerFrame, Status>> + Send>>;

fn valid_audio_format() -> proto::AudioFormat {
    proto::AudioFormat {
        encoding: proto::AudioEncoding::PcmS16le as i32,
        sample_rate_hz: 16_000,
        channels: 1,
    }
}

fn valid_limits() -> proto::SessionLimits {
    proto::SessionLimits {
        max_frame_bytes: 64 * 1024,
        max_audio_chunk_bytes: 16 * 1024,
        max_buffered_bytes: 1024 * 1024,
        max_buffered_audio_ms: 10_000,
        max_utterance_duration_ms: 0,
        setup_timeout_ms: 5_000,
        idle_timeout_ms: 30_000,
        max_context_tokens: 0,
    }
}

fn valid_capabilities_response() -> proto::GetCapabilitiesResponse {
    let fmt = valid_audio_format();
    proto::GetCapabilitiesResponse {
        supported: true,
        protocol_version: PROTOCOL_VERSION,
        min_protocol_version: 1,
        max_protocol_version: 1,
        unsupported_reason: String::new(),
        backend_kind: proto::RealtimeBackendKind::NativeGrpc as i32,
        engine: "sglang".to_string(),
        model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
        model_revision: "rev1".to_string(),
        operations: vec![proto::RealtimeOperation::Transcription as i32],
        supported_input_formats: vec![fmt],
        native_input_format: Some(fmt),
        supported_turn_detection: vec![proto::TurnDetectionMode::Manual as i32],
        max_sessions: 8,
        data_parallel_size: 2,
        available_dp_ranks: vec![0, 1],
        limits: Some(valid_limits()),
        ready: true,
        emits_provisional_partials: true,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: true,
        segment_duration_ms: Some(2_000),
    }
}

fn valid_open_session() -> proto::OpenSession {
    proto::OpenSession {
        session_id: "sess-latch-1".to_string(),
        protocol_version: PROTOCOL_VERSION,
        model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
        operation: proto::RealtimeOperation::Transcription as i32,
        input_format: Some(valid_audio_format()),
        turn_detection: proto::TurnDetectionMode::Manual as i32,
        dp_rank: Some(0),
        language: None,
        prompt: None,
        include_provisional_partials: false,
    }
}

fn open_ack_frame() -> proto::ServerFrame {
    proto::ServerFrame {
        seq: 1,
        payload: Some(proto::server_frame::Payload::OpenAck(proto::OpenAck {
            session_id: "sess-latch-1".to_string(),
            protocol_version: PROTOCOL_VERSION,
            model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
            model_revision: "rev1".to_string(),
            engine: "sglang".to_string(),
            dp_rank: 0,
            accepted_input_format: Some(valid_audio_format()),
            initial_generation: 1,
            limits: Some(valid_limits()),
            active_sessions: 1,
            max_sessions: 4,
        })),
    }
}

#[derive(Clone)]
struct ScriptedRealtimeService {
    caps: proto::GetCapabilitiesResponse,
    frames: Arc<Vec<Result<proto::ServerFrame, Status>>>,
}

#[tonic::async_trait]
impl proto::realtime_service_server::RealtimeService for ScriptedRealtimeService {
    type SessionStream = SessionStream;

    async fn get_capabilities(
        &self,
        _request: Request<proto::GetCapabilitiesRequest>,
    ) -> Result<Response<proto::GetCapabilitiesResponse>, Status> {
        Ok(Response::new(self.caps.clone()))
    }

    async fn session(
        &self,
        request: Request<Streaming<proto::ClientFrame>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let mut inbound = request.into_inner();
        let _ = inbound.message().await;
        let frames = self.frames.as_ref().clone();
        let outbound = futures::stream::iter(frames);
        Ok(Response::new(Box::pin(outbound)))
    }
}

async fn spawn_service(
    service: ScriptedRealtimeService,
) -> (SocketAddr, oneshot::Sender<()>, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let incoming = TcpListenerStream::new(listener);
    #[expect(
        clippy::disallowed_methods,
        reason = "test server task is awaited before test exits"
    )]
    let handle = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(proto::realtime_service_server::RealtimeServiceServer::new(
                service,
            ))
            .serve_with_incoming_shutdown(incoming, async move {
                let _ = shutdown_rx.await;
            })
            .await;
    });
    (addr, shutdown_tx, handle)
}

#[tokio::test]
async fn stream_error_latches_across_subsequent_next_frame_and_next_active_frame_calls() {
    let service = ScriptedRealtimeService {
        caps: valid_capabilities_response(),
        frames: Arc::new(vec![
            Ok(open_ack_frame()),
            Err(Status::unavailable("engine lost")),
        ]),
    };
    let (addr, shutdown_tx, handle) = spawn_service(service).await;
    let client = RealtimeClient::connect(&format!("grpc://{addr}"))
        .await
        .expect("connect");

    let OpenOutcome::Opened { mut session, .. } = client
        .open_session(valid_open_session(), 8)
        .await
        .expect("open session")
    else {
        panic!("expected OpenOutcome::Opened");
    };

    let first = session
        .receiver
        .next_frame()
        .await
        .expect_err("first poll must surface stream error");
    assert_eq!(first.code(), Code::Unavailable);
    assert_eq!(first.message(), "engine lost");

    let second = session
        .receiver
        .next_frame()
        .await
        .expect_err("re-polling after stream error must not yield Ok(None)");
    assert_eq!(second.code(), Code::Unavailable);
    assert_eq!(second.message(), "engine lost");

    let active = session
        .receiver
        .next_active_frame(1)
        .await
        .expect_err("next_active_frame after stream error must also return latched error");
    assert_eq!(active.code(), Code::Unavailable);
    assert_eq!(active.message(), "engine lost");

    let _ = shutdown_tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn clean_eof_and_mid_stream_error_preserve_distinct_terminal_states() {
    let eof_service = ScriptedRealtimeService {
        caps: valid_capabilities_response(),
        frames: Arc::new(vec![Ok(open_ack_frame())]),
    };
    let (addr, shutdown_tx, handle) = spawn_service(eof_service).await;
    let client = RealtimeClient::connect(&format!("grpc://{addr}"))
        .await
        .expect("connect");
    let OpenOutcome::Opened { mut session, .. } = client
        .open_session(valid_open_session(), 8)
        .await
        .expect("open session")
    else {
        panic!("expected OpenOutcome::Opened");
    };
    assert!(session
        .receiver
        .next_frame()
        .await
        .expect("eof 1")
        .is_none());
    assert!(session
        .receiver
        .next_frame()
        .await
        .expect("eof 2")
        .is_none());
    let _ = shutdown_tx.send(());
    let _ = handle.await;

    let mid_err_service = ScriptedRealtimeService {
        caps: valid_capabilities_response(),
        frames: Arc::new(vec![
            Ok(open_ack_frame()),
            Ok(proto::ServerFrame {
                seq: 2,
                payload: Some(proto::server_frame::Payload::Committed(
                    proto::UtteranceCommitted {
                        utterance_generation: 1,
                        item_id: "item-1".to_string(),
                        audio_duration_ms: 40,
                        total_samples: 640,
                    },
                )),
            }),
            Err(Status::internal("mid-stream fault")),
        ]),
    };
    let (addr, shutdown_tx, handle) = spawn_service(mid_err_service).await;
    let client = RealtimeClient::connect(&format!("grpc://{addr}"))
        .await
        .expect("connect");
    let OpenOutcome::Opened { mut session, .. } = client
        .open_session(valid_open_session(), 8)
        .await
        .expect("open session")
    else {
        panic!("expected OpenOutcome::Opened");
    };

    let frame = session
        .receiver
        .next_frame()
        .await
        .expect("committed frame")
        .expect("some frame");
    assert_eq!(frame.seq, 2);

    let err1 = session
        .receiver
        .next_frame()
        .await
        .expect_err("mid-stream err 1");
    assert_eq!(err1.code(), Code::Internal);
    assert_eq!(err1.message(), "mid-stream fault");

    let err2 = session
        .receiver
        .next_frame()
        .await
        .expect_err("mid-stream err 2 must stay latched");
    assert_eq!(err2.code(), Code::Internal);
    assert_eq!(err2.message(), "mid-stream fault");

    let _ = shutdown_tx.send(());
    let _ = handle.await;
}

#[test]
fn capabilities_to_worker_caps_list_and_text_sizes_at_exact_boundaries() {
    let base = valid_capabilities_response();
    let fmt = valid_audio_format();

    // Large amplification attack (10_000 repeated operations) must be rejected before allocation.
    let mut amp = base.clone();
    amp.operations = vec![proto::RealtimeOperation::Transcription as i32; 10_000];
    assert!(capabilities_to_worker(&amp).is_err());

    // Exact boundary 64 ok, 65 err for operations.
    let mut ops_ok = base.clone();
    ops_ok.operations = vec![proto::RealtimeOperation::Transcription as i32; 64];
    assert!(capabilities_to_worker(&ops_ok).is_ok());
    let mut ops_err = ops_ok;
    ops_err
        .operations
        .push(proto::RealtimeOperation::Transcription as i32);
    assert!(capabilities_to_worker(&ops_err).is_err());

    // Exact boundary 64 ok, 65 err for supported_input_formats.
    let mut fmts_ok = base.clone();
    fmts_ok.supported_input_formats = vec![fmt; 64];
    assert!(capabilities_to_worker(&fmts_ok).is_ok());
    let mut fmts_err = fmts_ok;
    fmts_err.supported_input_formats.push(fmt);
    assert!(capabilities_to_worker(&fmts_err).is_err());

    // Exact boundary 64 ok, 65 err for supported_turn_detection.
    let mut td_ok = base.clone();
    td_ok.supported_turn_detection = vec![proto::TurnDetectionMode::Manual as i32; 64];
    assert!(capabilities_to_worker(&td_ok).is_ok());
    let mut td_err = td_ok;
    td_err
        .supported_turn_detection
        .push(proto::TurnDetectionMode::Manual as i32);
    assert!(capabilities_to_worker(&td_err).is_err());

    // Exact boundary 1024 ok, 1025 err for available_dp_ranks.
    let mut dp_ok = base.clone();
    dp_ok.data_parallel_size = 1024;
    dp_ok.available_dp_ranks = (0..1024).collect();
    assert!(capabilities_to_worker(&dp_ok).is_ok());
    let mut dp_err = dp_ok;
    dp_err.available_dp_ranks.push(0);
    assert!(capabilities_to_worker(&dp_err).is_err());

    // Exact boundary 1024 ok, 1025 err for engine, model_id, and model_revision.
    let mut eng_ok = base.clone();
    eng_ok.engine = "e".repeat(1024);
    assert!(capabilities_to_worker(&eng_ok).is_ok());
    let mut eng_err = eng_ok;
    eng_err.engine.push('e');
    assert!(capabilities_to_worker(&eng_err).is_err());

    let mut model_ok = base.clone();
    model_ok.model_id = "m".repeat(1024);
    assert!(capabilities_to_worker(&model_ok).is_ok());
    let mut model_err = model_ok;
    model_err.model_id.push('m');
    assert!(capabilities_to_worker(&model_err).is_err());

    let mut rev_ok = base.clone();
    rev_ok.model_revision = "r".repeat(1024);
    assert!(capabilities_to_worker(&rev_ok).is_ok());
    let mut rev_err = rev_ok;
    rev_err.model_revision.push('r');
    assert!(capabilities_to_worker(&rev_err).is_err());

    // Unsupported responses remain Ok(None) regardless of field sizes.
    let mut unsupported = base;
    unsupported.supported = false;
    unsupported.operations = vec![proto::RealtimeOperation::Transcription as i32; 10_000];
    assert_eq!(capabilities_to_worker(&unsupported), Ok(None));
}

#[tokio::test]
async fn probe_capabilities_rejects_oversized_response_with_internal_status() {
    let mut oversized = valid_capabilities_response();
    oversized.operations = vec![proto::RealtimeOperation::Transcription as i32; 10_000];
    let service = ScriptedRealtimeService {
        caps: oversized,
        frames: Arc::new(vec![]),
    };
    let (addr, shutdown_tx, handle) = spawn_service(service).await;
    let client = RealtimeClient::connect(&format!("grpc://{addr}"))
        .await
        .expect("connect");

    let err = client
        .probe_capabilities()
        .await
        .expect_err("oversized capabilities must fail probe");
    assert_eq!(err.code(), Code::Internal);
    assert!(err.message().contains("operations exceeds maximum"));

    let _ = shutdown_tx.send(());
    let _ = handle.await;
}

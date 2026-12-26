//! Contract tests for `smg.grpc.realtime.v1.RealtimeService`, `RealtimeClient`, `MockRealtimeService`,
//! `engine-servicer` explicit unsupported behavior, and `MockEngine` ZMQ submission capture.

#![expect(
    clippy::disallowed_methods,
    clippy::expect_used,
    reason = "integration tests spawn loopback mock tasks and fail fast on helper setup"
)]

use std::{collections::BTreeMap, net::SocketAddr, sync::Arc, time::Duration};

use bytes::Bytes;
use engine_servicer::{
    ServicerConfig, SglangModelInfo, SglangServicerConfig, SglangServicerServer,
    TokenSpeedModelInfo, TokenSpeedServicerConfig, TokenSpeedServicerServer, TrtllmModelInfo,
    TrtllmServicerConfig, TrtllmServicerServer, VllmModelInfo, VllmServicerConfig,
    VllmServicerServer,
};
use engine_zmq_client::{
    codec::tensor::WireNdArray,
    connect_handshake,
    mock_engine::{
        connect_to_frontend, default_ready_response, CapturedEngineEvent, CapturingMockEngine,
        SubmissionCapture,
    },
    protocol::{
        sglang::{
            multimodal::{
                SglangWireMmInputs, SglangWireMmItem, SglangWireModality, SglangWireTensor,
            },
            request::TokenizedGenerateReqInput,
        },
        vllm::{
            multimodal::{
                MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, PlaceholderRange,
            },
            output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
            },
            request::EngineCoreRequest,
        },
    },
    EngineCoreClient, EngineId,
};
use futures::StreamExt;
use mock_worker::{
    config::{Config, SchedulerWire},
    grpc::serve_with_realtime_until,
    realtime::{MockRealtimeService, ScriptedPartial, UtteranceScript},
};
use smg_grpc_client::{
    realtime::{
        RealtimeAudioEncoding, RealtimeAudioFormat, DEFAULT_OUTBOUND_CAPACITY, PROTOCOL_VERSION,
    },
    realtime_proto::{
        client_frame, server_frame, AudioAppend, AudioEncoding, AudioFormat, ClientFrame,
        CloseReason, ErrorCode, OpenSession, PartialKind, RealtimeOperation, TurnDetectionMode,
    },
    RealtimeClient, RealtimeOpenOutcome,
};
use tokio::{
    net::TcpListener,
    sync::{oneshot, Notify},
    time::{sleep, timeout},
};
use tonic::Code;

const MODEL: &str = "Qwen/Qwen3-ASR-1.7B";
const BOUND: Duration = Duration::from_secs(10);

fn pcm16k_proto() -> AudioFormat {
    AudioFormat {
        encoding: AudioEncoding::PcmS16le as i32,
        sample_rate_hz: 16_000,
        channels: 1,
    }
}

fn open_req(session_id: &str, include_provisional: bool) -> OpenSession {
    OpenSession {
        session_id: session_id.to_string(),
        protocol_version: PROTOCOL_VERSION,
        model_id: MODEL.to_string(),
        operation: RealtimeOperation::Transcription as i32,
        input_format: Some(pcm16k_proto()),
        turn_detection: TurnDetectionMode::Manual as i32,
        dp_rank: Some(0),
        language: None,
        prompt: None,
        include_provisional_partials: include_provisional,
    }
}

async fn spawn_mock_worker(
    wire: SchedulerWire,
    realtime: Option<MockRealtimeService>,
) -> (SocketAddr, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let cfg = Config {
        grpc_wire: wire,
        model_id: MODEL.to_string(),
        ..Config::default()
    };
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(serve_with_realtime_until(
        Arc::new(cfg),
        listener,
        realtime,
        async move {
            let _ = rx.await;
        },
    ));
    (addr, tx)
}

async fn connect_rt(addr: SocketAddr) -> RealtimeClient {
    timeout(BOUND, RealtimeClient::connect(&format!("grpc://{addr}")))
        .await
        .expect("connect timeout")
        .expect("connect ok")
}

#[tokio::test]
async fn two_utterances_on_one_stream_preserve_ordering_and_ids() {
    let caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    let mock = MockRealtimeService::supported(caps)
        .push_script(UtteranceScript {
            partials: vec![
                ScriptedPartial {
                    kind: PartialKind::StableDelta,
                    text: "hello ".to_string(),
                    engine_request_id: "eng-u1".to_string(),
                    submission_ordinal: 1,
                    audio_end_ms: 20,
                    token_count: 1,
                },
                ScriptedPartial {
                    kind: PartialKind::ProvisionalDelta,
                    text: "world".to_string(),
                    engine_request_id: "eng-u1".to_string(),
                    submission_ordinal: 1,
                    audio_end_ms: 40,
                    token_count: 1,
                },
            ],
            final_text: "hello world".to_string(),
            engine_request_id: "eng-u1".to_string(),
            submission_ordinal: 1,
            detected_language: Some("en".to_string()),
            ..Default::default()
        })
        .push_script(UtteranceScript {
            partials: vec![ScriptedPartial {
                kind: PartialKind::StableDelta,
                text: "second".to_string(),
                engine_request_id: "eng-u2".to_string(),
                submission_ordinal: 1,
                audio_end_ms: 20,
                token_count: 1,
            }],
            final_text: "second turn".to_string(),
            engine_request_id: "eng-u2".to_string(),
            submission_ordinal: 1,
            ..Default::default()
        });

    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock.clone())).await;
    let client = connect_rt(addr).await;

    let probed = client
        .probe_capabilities()
        .await
        .expect("probe")
        .expect("supported");
    assert_eq!(probed.engine, "vllm");
    assert_eq!(probed.max_sessions, 2);
    assert!(!probed.emits_pre_commit_partials);
    assert_eq!(
        probed.native_input_format,
        RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: 16_000,
            channels: 1,
        }
    );

    let RealtimeOpenOutcome::Opened { ack, mut session } = client
        .open_session(open_req("sess-1", false), DEFAULT_OUTBOUND_CAPACITY)
        .await
        .expect("open")
    else {
        panic!("expected OpenAck");
    };
    assert_eq!(ack.session_id, "sess-1");
    assert_eq!(ack.initial_generation, 1);
    assert_eq!(ack.dp_rank, 0);
    assert_eq!(ack.active_sessions, 1);

    // Utterance 1 (20 ms = 320 samples = 640 bytes; 2 chunks = 40 ms).
    let chunk = Bytes::from(vec![0u8; 640]);
    session.sender.append(1, chunk.clone(), 0).await.unwrap();
    session.sender.append(1, chunk.clone(), 320).await.unwrap();
    session.sender.commit(1, "item-1", 640).await.unwrap();

    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Committed(c)) if c.item_id == "item-1" && c.audio_duration_ms == 40)
    );
    // Provisional partial must be suppressed because include_provisional_partials = false.
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Partial(p)) if p.partial_seq == 1 && p.text == "hello " && p.engine_request_id == "eng-u1")
    );
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Final(fin)) if fin.item_id == "item-1" && fin.text == "hello world" && fin.detected_language.as_deref() == Some("en"))
    );

    // Utterance 2 on the same stream.
    session.sender.append(2, chunk, 0).await.unwrap();
    session.sender.commit(2, "item-2", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap(); // Committed
    let _ = session.receiver.next_frame().await.unwrap().unwrap(); // Partial
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Final(fin)) if fin.utterance_generation == 2 && fin.text == "second turn")
    );

    session
        .sender
        .close(CloseReason::ClientRequested, "done")
        .await
        .unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Closed(c)) if c.last_completed_generation == Some(2))
    );
    assert!(session.receiver.next_frame().await.unwrap().is_none());
}

#[tokio::test]
async fn duplicate_open_and_frame_before_open_are_rejected() {
    let mock = MockRealtimeService::supported(MockRealtimeService::default_capabilities(
        "sglang", MODEL, 2,
    ));
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Sglang, Some(mock)).await;
    let client = connect_rt(addr).await;

    // Frame before open.
    let (tx, mut rx) = client.open_raw_session(8).await.unwrap();
    tx.send(ClientFrame {
        seq: 1,
        payload: Some(client_frame::Payload::Append(AudioAppend {
            utterance_generation: 1,
            pcm: Bytes::from_static(&[0, 0]),
            sample_offset: 0,
        })),
    })
    .await
    .unwrap();
    let err = timeout(BOUND, rx.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(err.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::NotOpen as i32 && e.fatal)
    );
    let closed = timeout(BOUND, rx.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(
        closed.payload,
        Some(server_frame::Payload::Closed(_))
    ));

    // Duplicate open.
    let (tx, mut rx) = client.open_raw_session(8).await.unwrap();
    tx.send(ClientFrame {
        seq: 1,
        payload: Some(client_frame::Payload::Open(open_req("dup", false))),
    })
    .await
    .unwrap();
    let _ack = timeout(BOUND, rx.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    tx.send(ClientFrame {
        seq: 2,
        payload: Some(client_frame::Payload::Open(open_req("dup", false))),
    })
    .await
    .unwrap();
    let err = timeout(BOUND, rx.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(err.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::DuplicateOpen as i32 && e.fatal)
    );
}

#[tokio::test]
async fn empty_commit_is_non_fatal_and_malformed_audio_is_fatal() {
    let mut caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    caps.limits.max_audio_chunk_bytes = 640;
    let mock = MockRealtimeService::supported(caps);
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock)).await;
    let client = connect_rt(addr).await;

    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("empty", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session.sender.commit(1, "e", 0).await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::EmptyCommit as i32 && !e.fatal)
    );

    // Session stays usable after empty commit; odd byte length is malformed PCM16.
    session
        .sender
        .append(1, Bytes::from_static(&[1, 2, 3]), 0)
        .await
        .unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::InvalidAudioData as i32 && e.fatal)
    );

    // Oversized chunk triggers FrameTooLarge.
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("big", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 642]), 0)
        .await
        .unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::FrameTooLarge as i32 && e.fatal)
    );

    // Sample offset mismatch triggers InvalidAudioData.
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("gap", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from_static(&[0, 0, 0, 0]), 2)
        .await
        .unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::InvalidAudioData as i32 && e.fatal)
    );
}

#[tokio::test]
async fn late_events_after_clear_are_fenced_by_generation() {
    let gate = Arc::new(Notify::new());
    let mock = MockRealtimeService::supported(MockRealtimeService::default_capabilities(
        "sglang", MODEL, 1,
    ))
    .with_script_for_generation(
        1,
        UtteranceScript {
            release_gate: Some(Arc::clone(&gate)),
            inject_stale_on_clear: true,
            final_text: "must-not-appear".to_string(),
            ..Default::default()
        },
    )
    .with_script_for_generation(
        2,
        UtteranceScript {
            final_text: "fresh".to_string(),
            ..Default::default()
        },
    );
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Sglang, Some(mock)).await;
    let client = connect_rt(addr).await;

    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("clear", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    session.sender.commit(1, "item-1", 320).await.unwrap();
    let _committed = session.receiver.next_frame().await.unwrap().unwrap();

    // Clear gen 1 while waiting on gate; mock injects a stale gen-1 partial before Cleared.
    session.sender.clear(1).await.unwrap();
    let f = timeout(BOUND, session.receiver.next_active_frame(2))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(f.payload, Some(server_frame::Payload::Cleared(c)) if c.next_generation == 2));

    // Gen 2 completes cleanly.
    session
        .sender
        .append(2, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    session.sender.commit(2, "item-2", 320).await.unwrap();
    let _ = session
        .receiver
        .next_active_frame(2)
        .await
        .unwrap()
        .unwrap(); // Committed
    let f = session
        .receiver
        .next_active_frame(2)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(f.payload, Some(server_frame::Payload::Final(fin)) if fin.text == "fresh"));
}

#[tokio::test]
async fn slow_reader_still_flushes_cancel_and_close_over_channel() {
    let gate = Arc::new(Notify::new());
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 1))
            .with_outbound_capacity(1)
            .with_script_for_generation(
                1,
                UtteranceScript {
                    release_gate: Some(Arc::clone(&gate)),
                    ..Default::default()
                },
            );
    let notify = mock.frame_notify().unwrap();
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock.clone())).await;
    let client = connect_rt(addr).await;

    let RealtimeOpenOutcome::Opened { session, .. } = client
        .open_session(open_req("slow", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    let (mut sender, mut receiver) = session.split();

    // Do NOT poll `receiver` while sending append, commit, and close; verify server receives them.
    sender
        .append(1, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    sender.commit(1, "item-1", 320).await.unwrap();
    sender
        .close(CloseReason::ClientRequested, "closing while paused")
        .await
        .unwrap();

    timeout(BOUND, async {
        while mock.recorded_frames().len() < 4 {
            notify.notified().await;
        }
    })
    .await
    .expect("detached channel writer must flush frames without polling receiver");

    // Slow reader now drains cleanly and sees Closed.
    let mut saw_closed = false;
    while let Some(frame) = timeout(BOUND, receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
    {
        if matches!(frame.payload, Some(server_frame::Payload::Closed(_))) {
            saw_closed = true;
        }
    }
    assert!(saw_closed);
}

#[tokio::test]
async fn half_close_drains_commit_and_discards_uncommitted_audio() {
    let gate = Arc::new(Notify::new());
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 2))
            .with_script_for_generation(
                1,
                UtteranceScript {
                    release_gate: Some(Arc::clone(&gate)),
                    final_text: "drained".to_string(),
                    ..Default::default()
                },
            );
    let notify = mock.frame_notify().unwrap();
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock.clone())).await;
    let client = connect_rt(addr).await;

    // 1. Half-close with a committed utterance in flight -> finishes Final then Closed.
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("hc-1", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    session.sender.commit(1, "item-1", 320).await.unwrap();
    let _committed = session.receiver.next_frame().await.unwrap().unwrap();
    session.sender.half_close();
    // Give half-close EOF a moment, then release gate.
    sleep(Duration::from_millis(50)).await;
    gate.notify_one();

    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(f.payload, Some(server_frame::Payload::Final(fin)) if fin.text == "drained"));
    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientHalfClose as i32)
    );

    // 2. Half-close with uncommitted audio only -> discards audio (no Final), emits Closed.
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("hc-2", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    let before = mock.recorded_frames().len();
    timeout(BOUND, async {
        while mock.recorded_frames().len() <= before && before < 5 {
            notify.notified().await;
        }
    })
    .await
    .ok();
    session.sender.half_close();
    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ClientHalfClose as i32)
    );
}

#[tokio::test]
async fn cancellation_releases_slot_and_capacity_exhaustion_is_retryable() {
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 1));
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock.clone())).await;
    let client = connect_rt(addr).await;

    let RealtimeOpenOutcome::Opened { session, .. } = client
        .open_session(open_req("slot-1", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    assert_eq!(mock.active_sessions(), 1);

    let RealtimeOpenOutcome::Rejected(err) = client
        .open_session(open_req("slot-2", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected rejection");
    };
    assert_eq!(err.code, ErrorCode::CapacityExhausted as i32);
    assert!(err.fatal);
    assert!(err.retryable);
    assert!(err.retry_after_ms.is_some());

    // Drop the active session (cancellation) -> slot returns to 0 and next open succeeds.
    drop(session);
    timeout(BOUND, async {
        while mock.active_sessions() != 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("slot released after drop");

    let RealtimeOpenOutcome::Opened { ack, .. } = client
        .open_session(open_req("slot-3", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open after release");
    };
    assert_eq!(ack.active_sessions, 1);
}

#[tokio::test]
async fn old_worker_and_explicit_unsupported_worker_are_ineligible() {
    // Old worker (no RealtimeService mounted).
    let (old_addr, _stop_old) = spawn_mock_worker(SchedulerWire::Vllm, None).await;
    let old_client = connect_rt(old_addr).await;
    assert_eq!(
        old_client.get_capabilities().await.unwrap_err().code(),
        Code::Unimplemented
    );
    assert!(old_client.probe_capabilities().await.unwrap().is_none());

    // Explicit unsupported worker.
    let (unsup_addr, _stop_unsup) = spawn_mock_worker(
        SchedulerWire::Sglang,
        Some(MockRealtimeService::unsupported("sglang", "disabled")),
    )
    .await;
    let unsup_client = connect_rt(unsup_addr).await;
    let raw = unsup_client.get_capabilities().await.unwrap();
    assert!(!raw.supported);
    assert_eq!(raw.unsupported_reason, "disabled");
    assert!(unsup_client.probe_capabilities().await.unwrap().is_none());
    let err = unsup_client
        .open_raw_session(4)
        .await
        .expect_err("session must be unimplemented");
    assert_eq!(err.code(), Code::Unimplemented);
}

#[tokio::test]
async fn all_four_rust_servicers_report_explicit_unsupported_and_reject_session() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make_cfg = |name: &str| {
        let base = format!("ipc://{}", dir.path().join(name).display());
        let hs = format!("ipc://{}", dir.path().join(format!("{name}.hs")).display());
        ServicerConfig::new("127.0.0.1:0", base, hs)
    };

    let vllm = VllmServicerServer::start(VllmServicerConfig {
        servicer: make_cfg("vllm"),
        model: VllmModelInfo {
            model_path: MODEL.to_string(),
            ..VllmModelInfo::default()
        },
        parallel_config: BTreeMap::new(),
        media_processor: None,
    })
    .expect("start vllm");
    let sglang = SglangServicerServer::start(SglangServicerConfig {
        servicer: make_cfg("sglang"),
        model: SglangModelInfo {
            model_path: MODEL.to_string(),
            ..SglangModelInfo::default()
        },
        encode_dispatcher: None,
        media_processor: None,
    })
    .expect("start sglang");
    let trtllm = TrtllmServicerServer::start(TrtllmServicerConfig {
        servicer: make_cfg("trtllm"),
        model: TrtllmModelInfo {
            model_path: MODEL.to_string(),
            ..TrtllmModelInfo::default()
        },
    })
    .expect("start trtllm");
    let tokenspeed = TokenSpeedServicerServer::start(TokenSpeedServicerConfig {
        servicer: make_cfg("tokenspeed"),
        model: TokenSpeedModelInfo {
            model_path: MODEL.to_string(),
            ..TokenSpeedModelInfo::default()
        },
    })
    .expect("start tokenspeed");

    for (engine, addr) in [
        ("vllm", vllm.address()),
        ("sglang", sglang.address()),
        ("trtllm", trtllm.address()),
        ("tokenspeed", tokenspeed.address()),
    ] {
        let client = RealtimeClient::connect(&format!("grpc://{addr}"))
            .await
            .expect("connect");
        let resp = client.get_capabilities().await.expect("caps");
        assert!(!resp.supported, "{engine} must not advertise support");
        assert_eq!(resp.engine, engine);
        assert!(!resp.unsupported_reason.is_empty());
        assert!(client.probe_capabilities().await.unwrap().is_none());
        let status = client.open_raw_session(4).await.unwrap_err();
        assert_eq!(status.code(), Code::Unimplemented, "{engine} session");
    }

    let _ = vllm.stop(Duration::from_secs(2));
    let _ = sglang.stop(Duration::from_secs(2));
    let _ = trtllm.stop(Duration::from_secs(2));
    let _ = tokenspeed.stop(Duration::from_secs(2));
}

#[tokio::test]
async fn mock_zmq_capture_records_vllm_submission_and_replays_scripted_outputs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = format!("ipc://{}", dir.path().join("hs.sock").display());
    let input = format!("ipc://{}", dir.path().join("in.sock").display());
    let output = format!("ipc://{}", dir.path().join("out.sock").display());

    let hs_clone = hs.clone();
    let engine_task = tokio::spawn(async move {
        let mut ready = default_ready_response();
        ready.data_parallel_rank = 0;
        connect_to_frontend(&hs_clone, EngineId::from_engine_index(0), ready)
            .await
            .expect("mock engine connect")
    });

    let transport = connect_handshake(&hs, 1, &input, &output, BOUND)
        .await
        .expect("handshake");
    let mock_engine = engine_task.await.expect("join");
    let (mock_in, mock_out) = mock_engine.split();

    let capture = Arc::new(SubmissionCapture::new());
    let mut capturing = CapturingMockEngine::new(0, mock_in, mock_out, Arc::clone(&capture));
    capturing
        .replay
        .push_submission_outputs(vec![EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "utt-1".into(),
                new_token_ids: vec![42, 43],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..EngineCoreOutput::default()
            }],
            ..RequestBatchOutputs::default()
        })]);
    capturing
        .replay
        .push_submission_outputs(vec![EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "utt-1".into(),
                new_token_ids: vec![],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..EngineCoreOutput::default()
            }],
            ..RequestBatchOutputs::default()
        })]);
    capturing
        .replay
        .push_submission_outputs(vec![EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "ord-1".into(),
                new_token_ids: vec![7],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..EngineCoreOutput::default()
            }],
            ..RequestBatchOutputs::default()
        })]);

    let (done_tx, done_rx) = oneshot::channel::<()>();
    let step = tokio::spawn(async move {
        let first = capturing.step_vllm().await.expect("step 1");
        let second = capturing.step_vllm().await.expect("step 2");
        let third = capturing.step_vllm().await.expect("step 3");
        let _ = done_rx.await;
        (first, second, third, capturing)
    });

    let client = EngineCoreClient::new(transport);
    let mut data = BTreeMap::new();
    // Insert auxiliary tensors sorting lexicographically before `input_features`.
    data.insert(
        "audio_feature_lengths".to_string(),
        MmFieldElem {
            data: Some(MmKwargValue::Tensor(WireNdArray::from_raw_bytes(
                "int64",
                vec![1],
                Bytes::from(100i64.to_le_bytes().to_vec()),
            ))),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
        },
    );
    data.insert(
        "feature_attention_mask".to_string(),
        MmFieldElem {
            data: Some(MmKwargValue::Tensor(WireNdArray::from_raw_bytes(
                "int64",
                vec![1, 100],
                Bytes::from(vec![0u8; 100 * 8]),
            ))),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
        },
    );
    data.insert(
        "input_features".to_string(),
        MmFieldElem {
            data: Some(MmKwargValue::Tensor(WireNdArray::from_raw_bytes(
                "float32",
                vec![1, 128, 100],
                Bytes::from(vec![0u8; 128 * 100 * 4]),
            ))),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
        },
    );
    let req = EngineCoreRequest {
        request_id: "utt-1".to_string(),
        external_req_id: Some("logical-utt-1".to_string()),
        prompt_token_ids: Some(vec![10, 99, 99, 99, 11]),
        mm_features: Some(
            vec![MmFeatureSpec {
                data: Some(data),
                modality: "audio".to_string(),
                identifier: "audio-0".to_string(),
                mm_position: PlaceholderRange {
                    offset: 1,
                    length: 3,
                    is_embed: None,
                },
                mm_hash: Some("deadbeef".to_string()),
            }]
            .into(),
        ),
        resumable: true,
        data_parallel_rank: Some(0),
        ..EngineCoreRequest::default()
    };

    let mut stream = client.submit(req).await.expect("submit");
    let first = timeout(BOUND, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(first.new_token_ids, vec![42, 43]);

    // Step 2: live vLLM 0.35.0 final marker (resumable=false, prompt_token_ids=[0] on same ID).
    let final_req = EngineCoreRequest {
        request_id: "utt-1".to_string(),
        prompt_token_ids: Some(vec![0]),
        resumable: false,
        ..EngineCoreRequest::default()
    };
    let mut final_stream = client.submit(final_req).await.expect("submit final");
    let _ = timeout(BOUND, final_stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    // Step 3: ordinary non-resumable request records is_final = None.
    let ord_req = EngineCoreRequest {
        request_id: "ord-1".to_string(),
        prompt_token_ids: Some(vec![1, 2]),
        resumable: false,
        ..EngineCoreRequest::default()
    };
    let mut ord_stream = client.submit(ord_req).await.expect("submit ord");
    let ord_out = timeout(BOUND, ord_stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(ord_out.new_token_ids, vec![7]);

    let _ = done_tx.send(());
    let _ = step.await.unwrap();

    let events = capture.snapshot();
    assert_eq!(events.len(), 3);
    let CapturedEngineEvent::Submit(sub) = &events[0] else {
        panic!("expected submit");
    };
    assert_eq!(sub.submission_ordinal, 1);
    assert_eq!(sub.engine, "vllm");
    assert_eq!(sub.dp_rank, 0);
    assert_eq!(sub.logical_request_id, "logical-utt-1");
    assert_eq!(sub.wire_request_id, "utt-1");
    assert_eq!(sub.input_ids, vec![10, 99, 99, 99, 11]);
    assert!(sub.resumable);
    assert_eq!(sub.is_final, Some(false));
    assert_eq!(sub.audio_spans.len(), 1);
    assert_eq!(sub.audio_spans[0].offset, 1);
    assert_eq!(sub.audio_spans[0].length, 3);
    assert_eq!(sub.audio_spans[0].identifier.as_deref(), Some("deadbeef"));
    assert_eq!(
        sub.audio_spans[0].feature_shape.as_deref(),
        Some(&[1, 128, 100][..])
    );
    assert_eq!(sub.audio_spans[0].feature_dtype.as_deref(), Some("float32"));
    assert!(!capture.to_jsonl().unwrap().is_empty());

    let CapturedEngineEvent::Submit(final_sub) = &events[1] else {
        panic!("expected final submit");
    };
    assert_eq!(final_sub.submission_ordinal, 2);
    assert_eq!(final_sub.logical_request_id, "logical-utt-1");
    assert_eq!(final_sub.wire_request_id, "utt-1");
    assert_eq!(final_sub.input_ids, vec![0]);
    assert_eq!(final_sub.is_final, Some(true));
    assert!(!final_sub.resumable);

    let CapturedEngineEvent::Submit(ord_sub) = &events[2] else {
        panic!("expected ordinary submit");
    };
    assert_eq!(ord_sub.submission_ordinal, 3);
    assert_eq!(ord_sub.is_final, None);

    let sglang_req = TokenizedGenerateReqInput {
        rid: "rt:sess:w0001:".to_string(),
        input_ids: vec![1, 2, 3, 4, 151_676, 151_676, 151_676],
        routed_dp_rank: Some(0),
        stream: true,
        mm_inputs: Some(SglangWireMmInputs {
            mm_items: vec![SglangWireMmItem {
                modality: SglangWireModality::Audio,
                hash: Some(0x1234),
                offsets: Some(vec![(4, 6)]),
                feature: Some(
                    SglangWireTensor::new(
                        "float32",
                        vec![1, 128, 100],
                        Bytes::from(vec![0u8; 128 * 100 * 4]),
                    )
                    .unwrap(),
                ),
                model_specific_data: BTreeMap::new(),
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let sg_sub = capture.record_sglang_add(0, &sglang_req, Some("utt-sg-1"));
    assert_eq!(sg_sub.submission_ordinal, 4);
    assert_eq!(sg_sub.engine, "sglang");
    assert_eq!(sg_sub.logical_request_id, "utt-sg-1");
    assert_eq!(sg_sub.wire_request_id, "rt:sess:w0001:");
    assert_eq!(sg_sub.audio_spans.len(), 1);
    assert_eq!(sg_sub.audio_spans[0].offset, 4);
    assert_eq!(sg_sub.audio_spans[0].length, 3);
}

#[tokio::test]
async fn mock_zmq_capture_decodes_vllm_0_35_token_array_layout() {
    let dir = tempfile::tempdir().expect("tempdir");
    let hs = format!("ipc://{}", dir.path().join("hs.sock").display());
    let input = format!("ipc://{}", dir.path().join("in.sock").display());
    let output = format!("ipc://{}", dir.path().join("out.sock").display());

    let hs_clone = hs.clone();
    let engine_task = tokio::spawn(async move {
        let mut ready = default_ready_response();
        ready.vllm_version = "0.35.0".to_string();
        connect_to_frontend(&hs_clone, EngineId::from_engine_index(0), ready)
            .await
            .expect("mock engine connect")
    });

    let transport = connect_handshake(&hs, 1, &input, &output, BOUND)
        .await
        .expect("handshake");
    let (mock_in, mock_out) = engine_task.await.expect("join").split();
    let capture = Arc::new(SubmissionCapture::new());
    let mut capturing = CapturingMockEngine::new(0, mock_in, mock_out, Arc::clone(&capture));
    capturing
        .replay
        .push_submission_outputs(vec![EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "v35-1".into(),
                new_token_ids: vec![9],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..EngineCoreOutput::default()
            }],
            ..RequestBatchOutputs::default()
        })]);

    let (done_tx, done_rx) = oneshot::channel::<()>();
    let step = tokio::spawn(async move {
        capturing.step_vllm().await.expect("step vllm 0.35");
        let _ = done_rx.await;
    });

    let client = EngineCoreClient::new(transport);
    let req = EngineCoreRequest {
        request_id: "v35-1".to_string(),
        external_req_id: Some("logical-v35".to_string()),
        prompt_token_ids: Some(vec![101, 202, 151_676]),
        resumable: true,
        ..EngineCoreRequest::default()
    };
    let mut stream = client.submit(req).await.expect("submit");
    let out = timeout(BOUND, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(out.new_token_ids, vec![9]);
    let _ = done_tx.send(());
    step.await.unwrap();

    let events = capture.snapshot();
    assert_eq!(events.len(), 1);
    let CapturedEngineEvent::Submit(sub) = &events[0] else {
        panic!("expected submit");
    };
    assert_eq!(sub.input_ids, vec![101, 202, 151_676]);
    assert_eq!(sub.logical_request_id, "logical-v35");
}

#[test]
fn submission_capture_keeps_ordinals_ordered_under_concurrency_and_across_clear() {
    let capture = Arc::new(SubmissionCapture::new());
    let mut handles = Vec::new();
    for rank in 0..8u32 {
        let capture = Arc::clone(&capture);
        handles.push(std::thread::spawn(move || {
            for idx in 0..50u32 {
                capture.record_abort("vllm", rank, vec![format!("r-{rank}-{idx}")]);
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    let snapshot = capture.snapshot();
    assert_eq!(snapshot.len(), 400);
    for (idx, event) in snapshot.iter().enumerate() {
        let CapturedEngineEvent::Abort(ctrl) = event else {
            panic!("expected abort");
        };
        assert_eq!(ctrl.submission_ordinal, (idx as u64) + 1);
    }
    capture.clear();
    assert!(capture.snapshot().is_empty());
    let next = capture.record_abort("vllm", 0, vec!["after-clear".to_string()]);
    assert_eq!(next.submission_ordinal, 401);
}

#[tokio::test]
async fn server_shutdown_closes_open_realtime_session_and_unblocks_server() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let cfg = Config {
        grpc_wire: SchedulerWire::Vllm,
        model_id: MODEL.to_string(),
        ..Config::default()
    };
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 1));
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let server = tokio::spawn(serve_with_realtime_until(
        Arc::new(cfg),
        listener,
        Some(mock),
        async move {
            let _ = stop_rx.await;
        },
    ));

    let client = connect_rt(addr).await;
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("shutdown", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };

    stop_tx.send(()).unwrap();
    let frame = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(frame.payload, Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::ServerShutdown as i32)
    );
    assert!(timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .is_none());
    drop(session);
    drop(client);
    timeout(BOUND, server)
        .await
        .expect("server must finish shutting down")
        .unwrap();
}

#[tokio::test]
async fn cancelling_half_closed_gated_session_releases_slot_immediately() {
    let gate = Arc::new(Notify::new());
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 1))
            .with_script_for_generation(
                1,
                UtteranceScript {
                    release_gate: Some(Arc::clone(&gate)),
                    ..Default::default()
                },
            );
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock.clone())).await;
    let client = connect_rt(addr).await;

    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("hc-cancel", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    session.sender.commit(1, "item-1", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap();
    session.sender.half_close();
    sleep(Duration::from_millis(30)).await;
    // Cancel without releasing `gate`; slot must still drop back to 0.
    drop(session.receiver);
    timeout(BOUND, async {
        while mock.active_sessions() != 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("slot released without firing gate");
}

#[tokio::test]
async fn max_frame_bytes_enforced_for_open_append_and_gated_frames() {
    let gate = Arc::new(Notify::new());
    let mut caps = MockRealtimeService::default_capabilities("vllm", MODEL, 2);
    caps.limits.max_frame_bytes = 640;
    caps.limits.max_audio_chunk_bytes = 640;
    let mock = MockRealtimeService::supported(caps).with_script_for_generation(
        1,
        UtteranceScript {
            release_gate: Some(Arc::clone(&gate)),
            ..Default::default()
        },
    );
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock)).await;
    let client = connect_rt(addr).await;

    // Oversized Open prompt exceeds max_frame_bytes.
    let mut big_open = open_req("big-prompt", false);
    big_open.prompt = Some("x".repeat(700));
    let RealtimeOpenOutcome::Rejected(err) = client.open_session(big_open, 8).await.unwrap() else {
        panic!("expected rejection");
    };
    assert_eq!(err.code, ErrorCode::FrameTooLarge as i32);

    // 640-byte PCM append has encoded ClientFrame > 640 bytes.
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("exact-pcm", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::FrameTooLarge as i32 && e.fatal)
    );

    // Oversized control frame while a commit waits on its gate.
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("gated-big", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 320]), 0)
        .await
        .unwrap();
    session.sender.commit(1, "item-1", 160).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap();
    session.sender.cancel(1, "y".repeat(700)).await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::FrameTooLarge as i32 && e.fatal)
    );
}

#[tokio::test]
async fn cancel_validates_generation_and_next_gen_append_works_while_gated() {
    let gate = Arc::new(Notify::new());
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 2))
            .with_script_for_generation(
                1,
                UtteranceScript {
                    release_gate: Some(Arc::clone(&gate)),
                    final_text: "first".to_string(),
                    ..Default::default()
                },
            )
            .with_script_for_generation(
                2,
                UtteranceScript {
                    final_text: "second".to_string(),
                    ..Default::default()
                },
            );
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock)).await;
    let client = connect_rt(addr).await;

    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("cancel-gen", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    let chunk = Bytes::from(vec![0u8; 640]);
    session.sender.append(1, chunk.clone(), 0).await.unwrap();
    session.sender.commit(1, "i1", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap(); // Committed(1)

    // Stale Cancel(0) must not drop the pending gen-1 commit.
    session.sender.cancel(0, "stale").await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::StaleGeneration as i32 && !e.fatal)
    );

    // Append gen 2 while gen 1 is still gated.
    session.sender.append(2, chunk.clone(), 0).await.unwrap();
    // Future Cancel(5) must not jump active_gen or discard gen 2's buffer.
    session.sender.cancel(5, "future").await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::StaleGeneration as i32 && !e.fatal)
    );

    gate.notify_one();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(matches!(f.payload, Some(server_frame::Payload::Final(fin)) if fin.text == "first"));

    // Delayed Cancel(1) after gen 1 finished must not clear gen 2's buffered audio.
    session.sender.cancel(1, "late").await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::StaleGeneration as i32 && !e.fatal)
    );
    session.sender.commit(2, "i2", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap(); // Committed(2)
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(matches!(f.payload, Some(server_frame::Payload::Final(fin)) if fin.text == "second"));

    // Late Append for old gen while another commit is gated is StaleGeneration (not ProtocolViolation).
    let RealtimeOpenOutcome::Opened {
        session: mut gated, ..
    } = client
        .open_session(open_req("gated-late", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    gated.sender.append(1, chunk.clone(), 0).await.unwrap();
    gated.sender.commit(1, "g1", 320).await.unwrap();
    let _ = gated.receiver.next_frame().await.unwrap().unwrap();
    gated.sender.append(1, chunk, 0).await.unwrap();
    let f = gated.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::StaleGeneration as i32 && e.fatal)
    );
}

#[tokio::test]
async fn generation_overflow_returns_protocol_violation_instead_of_panicking() {
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 3));
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock)).await;
    let client = connect_rt(addr).await;

    // Clear(u64::MAX).
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("ovf-clear", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session.sender.clear(u64::MAX).await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::ProtocolViolation as i32 && e.fatal)
    );

    // Clear(u64::MAX - 1) then Cancel(u64::MAX).
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("ovf-cancel", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session.sender.clear(u64::MAX - 1).await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Cleared(c)) if c.next_generation == u64::MAX)
    );
    session.sender.cancel(u64::MAX, "ovf").await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::ProtocolViolation as i32 && e.fatal)
    );

    // Clear(u64::MAX - 1) then Append + Commit(u64::MAX).
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("ovf-commit", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session.sender.clear(u64::MAX - 1).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap();
    session
        .sender
        .append(u64::MAX, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    session.sender.commit(u64::MAX, "ovf", 320).await.unwrap();
    let f = session.receiver.next_frame().await.unwrap().unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Error(e)) if e.code == ErrorCode::ProtocolViolation as i32 && e.fatal)
    );
}

#[tokio::test]
async fn setup_and_idle_timeouts_fire_and_release_slot_except_during_active_commit() {
    let gate = Arc::new(Notify::new());
    let mut caps = MockRealtimeService::default_capabilities("vllm", MODEL, 1);
    caps.limits.setup_timeout_ms = 60;
    caps.limits.idle_timeout_ms = 60;
    let mock = MockRealtimeService::supported(caps).with_script_for_generation(
        1,
        UtteranceScript {
            release_gate: Some(Arc::clone(&gate)),
            final_text: "survived".to_string(),
            ..Default::default()
        },
    );
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock.clone())).await;
    let client = connect_rt(addr).await;

    // Raw stream without Open hits SetupTimeout.
    let (_tx, mut rx) = client.open_raw_session(4).await.unwrap();
    let f = timeout(BOUND, rx.message())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::SetupTimeout as i32)
    );

    // Opened stream with active gated commit does NOT idle-timeout past 60 ms.
    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("idle", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    session
        .sender
        .append(1, Bytes::from(vec![0u8; 640]), 0)
        .await
        .unwrap();
    session.sender.commit(1, "i1", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap();
    sleep(Duration::from_millis(120)).await;
    gate.notify_one();
    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(f.payload, Some(server_frame::Payload::Final(fin)) if fin.text == "survived"));

    // Once idle with no active commit, IdleTimeout fires and releases the slot.
    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Closed(c)) if c.reason == CloseReason::IdleTimeout as i32)
    );
    timeout(BOUND, async {
        while mock.active_sessions() != 0 {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("slot released after idle timeout");
}

#[tokio::test]
async fn inbound_decode_error_is_forwarded_and_not_ready_is_retryable() {
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 2))
            .with_ready(false);
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock.clone())).await;
    let client = connect_rt(addr).await;

    let raw_caps = client.get_capabilities().await.unwrap();
    assert!(raw_caps.supported);
    assert!(!raw_caps.ready);
    // probe_capabilities omits volatile ready and still returns static capabilities.
    assert!(client.probe_capabilities().await.unwrap().is_some());

    let RealtimeOpenOutcome::Rejected(err) = client
        .open_session(open_req("unready", false), 4)
        .await
        .unwrap()
    else {
        panic!("expected retryable NotReady");
    };
    assert_eq!(err.code, ErrorCode::NotReady as i32);
    assert!(err.retryable);

    mock.set_ready(true);
    // Send a 5 MiB frame (exceeds tonic's default 4 MiB server decode limit).
    let (tx, mut rx) = client.open_raw_session(4).await.unwrap();
    let mut huge = open_req("huge", false);
    huge.prompt = Some("z".repeat(5 * 1024 * 1024));
    let _ = tx
        .send(ClientFrame {
            seq: 1,
            payload: Some(client_frame::Payload::Open(huge)),
        })
        .await;
    let err = timeout(BOUND, rx.message())
        .await
        .unwrap()
        .expect_err("inbound decode failure must not become clean EOF");
    assert_eq!(err.code(), Code::OutOfRange, "{err:?}");
}

#[tokio::test]
async fn client_rejects_default_open_ack_and_sticks_failed_after_seq_violation() {
    use smg_grpc_client::realtime_proto::{
        realtime_service_server::{RealtimeService, RealtimeServiceServer},
        GetCapabilitiesRequest, GetCapabilitiesResponse, OpenAck, ServerFrame, SessionLimits,
        TranscriptPartial,
    };
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    #[derive(Clone, Copy)]
    enum Mode {
        DefaultAck,
        DuplicateSeq,
        GapSeq,
    }

    struct FaultyService(Mode);

    #[tonic::async_trait]
    impl RealtimeService for FaultyService {
        type SessionStream = ReceiverStream<Result<ServerFrame, tonic::Status>>;

        async fn get_capabilities(
            &self,
            _req: tonic::Request<GetCapabilitiesRequest>,
        ) -> Result<tonic::Response<GetCapabilitiesResponse>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn session(
            &self,
            _req: tonic::Request<tonic::Streaming<ClientFrame>>,
        ) -> Result<tonic::Response<Self::SessionStream>, tonic::Status> {
            let (tx, rx) = mpsc::channel(8);
            let valid_ack = OpenAck {
                session_id: "s1".to_string(),
                protocol_version: PROTOCOL_VERSION,
                model_id: MODEL.to_string(),
                model_revision: String::new(),
                engine: "vllm".to_string(),
                dp_rank: 0,
                accepted_input_format: Some(pcm16k_proto()),
                initial_generation: 1,
                limits: Some(SessionLimits {
                    max_frame_bytes: 64 * 1024,
                    max_audio_chunk_bytes: 16 * 1024,
                    max_buffered_bytes: 1024 * 1024,
                    max_buffered_audio_ms: 10_000,
                    max_utterance_duration_ms: 0,
                    setup_timeout_ms: 5_000,
                    idle_timeout_ms: 30_000,
                    max_context_tokens: 0,
                }),
                active_sessions: 1,
                max_sessions: 1,
            };
            let frames = match self.0 {
                Mode::DefaultAck => vec![ServerFrame {
                    seq: 1,
                    payload: Some(server_frame::Payload::OpenAck(OpenAck::default())),
                }],
                Mode::DuplicateSeq => vec![
                    ServerFrame {
                        seq: 1,
                        payload: Some(server_frame::Payload::OpenAck(valid_ack)),
                    },
                    ServerFrame {
                        seq: 2,
                        payload: Some(server_frame::Payload::Partial(TranscriptPartial::default())),
                    },
                    ServerFrame {
                        seq: 2,
                        payload: Some(server_frame::Payload::Partial(TranscriptPartial::default())),
                    },
                    ServerFrame {
                        seq: 3,
                        payload: Some(server_frame::Payload::Partial(TranscriptPartial::default())),
                    },
                ],
                Mode::GapSeq => vec![
                    ServerFrame {
                        seq: 1,
                        payload: Some(server_frame::Payload::OpenAck(valid_ack)),
                    },
                    ServerFrame {
                        seq: 3,
                        payload: Some(server_frame::Payload::Partial(TranscriptPartial::default())),
                    },
                    ServerFrame {
                        seq: 4,
                        payload: Some(server_frame::Payload::Partial(TranscriptPartial::default())),
                    },
                ],
            };
            for frame in frames {
                let _ = tx.send(Ok(frame)).await;
            }
            Ok(tonic::Response::new(ReceiverStream::new(rx)))
        }
    }

    async fn start(mode: Mode) -> RealtimeClient {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
        tokio::spawn(async move {
            let _ = tonic::transport::Server::builder()
                .add_service(RealtimeServiceServer::new(FaultyService(mode)))
                .serve_with_incoming(incoming)
                .await;
        });
        connect_rt(addr).await
    }

    let err = start(Mode::DefaultAck)
        .await
        .open_session(open_req("s1", false), 4)
        .await
        .expect_err("default OpenAck must be rejected");
    assert_eq!(err.code(), Code::Internal, "{err:?}");

    for (mode, expected_msg) in [
        (Mode::DuplicateSeq, "expected 3, got 2"),
        (Mode::GapSeq, "expected 2, got 3"),
    ] {
        let RealtimeOpenOutcome::Opened { mut session, .. } = start(mode)
            .await
            .open_session(open_req("s1", false), 4)
            .await
            .unwrap()
        else {
            panic!("expected open");
        };
        if matches!(mode, Mode::DuplicateSeq) {
            assert!(session.receiver.next_frame().await.unwrap().is_some());
        }
        let first_err = session.receiver.next_frame().await.unwrap_err();
        assert_eq!(first_err.code(), Code::DataLoss);
        assert!(first_err.message().contains(expected_msg), "{first_err:?}");
        // Subsequent reads stay failed with the exact first violation rather than advancing.
        let second_err = session.receiver.next_frame().await.unwrap_err();
        assert_eq!(second_err.code(), Code::DataLoss);
        assert_eq!(second_err.message(), first_err.message());
    }
}

#[tokio::test]
async fn clear_older_pending_generation_reports_active_next_generation_and_keeps_newer_commit() {
    let gate1 = Arc::new(Notify::new());
    let gate2 = Arc::new(Notify::new());
    let mock =
        MockRealtimeService::supported(MockRealtimeService::default_capabilities("vllm", MODEL, 1))
            .with_script_for_generation(
                1,
                UtteranceScript {
                    release_gate: Some(Arc::clone(&gate1)),
                    final_text: "dropped".to_string(),
                    ..Default::default()
                },
            )
            .with_script_for_generation(
                2,
                UtteranceScript {
                    release_gate: Some(Arc::clone(&gate2)),
                    final_text: "kept".to_string(),
                    ..Default::default()
                },
            )
            .with_script_for_generation(
                3,
                UtteranceScript {
                    final_text: "third".to_string(),
                    ..Default::default()
                },
            );
    let (addr, _stop) = spawn_mock_worker(SchedulerWire::Vllm, Some(mock)).await;
    let client = connect_rt(addr).await;

    let RealtimeOpenOutcome::Opened { mut session, .. } = client
        .open_session(open_req("clear-older", false), 8)
        .await
        .unwrap()
    else {
        panic!("expected open");
    };
    let chunk = Bytes::from(vec![0u8; 640]);
    session.sender.append(1, chunk.clone(), 0).await.unwrap();
    session.sender.commit(1, "i1", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap(); // Committed(1)

    session.sender.append(2, chunk.clone(), 0).await.unwrap();
    session.sender.commit(2, "i2", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap(); // Committed(2); active_gen == 3

    session.sender.clear(1).await.unwrap();
    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(f.payload, Some(server_frame::Payload::Cleared(c)) if c.utterance_generation == 1 && c.next_generation == 3 && c.discarded_samples == 320),
        "expected Cleared(gen=1, next=3, discarded=320), got {f:?}"
    );

    gate1.notify_one();
    gate2.notify_one();
    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(&f.payload, Some(server_frame::Payload::Final(fin)) if fin.utterance_generation == 2 && fin.text == "kept"),
        "expected Final(gen=2), got {f:?}"
    );

    session.sender.append(3, chunk, 0).await.unwrap();
    session.sender.commit(3, "i3", 320).await.unwrap();
    let _ = session.receiver.next_frame().await.unwrap().unwrap(); // Committed(3)
    let f = timeout(BOUND, session.receiver.next_frame())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        matches!(&f.payload, Some(server_frame::Payload::Final(fin)) if fin.utterance_generation == 3 && fin.text == "third"),
        "expected Final(gen=3), got {f:?}"
    );
}

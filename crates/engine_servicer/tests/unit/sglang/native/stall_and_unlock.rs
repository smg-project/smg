use std::{
    sync::{mpsc as sync_mpsc, Arc},
    thread,
    time::Duration,
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_msgpack, encode_msgpack},
    mock_engine::{connect_to_frontend, sglang_ready_response, MockEngineInput, MockEngineOutput},
    protocol::{
        handshake::ManagedSglangHandshake,
        sglang::{
            output::BatchTokenIDSlimOutput,
            request::{SglangRequestType, TokenizedGenerateReqInput},
        },
    },
    EngineId,
};
use futures::StreamExt;
use prost::Message;
use smg_grpc_client::{
    sglang_managed::{proto, Limits, LAYOUT, VERSION},
    sglang_proto as sg,
};
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::timeout,
};
use tonic::Code;

use super::*;
use crate::{
    requests::RequestRegistry,
    sglang::{SglangModelInfo, SglangServicerConfig, SglangServicerServer},
    testing::{handshake_address, servicer_config, Bounded},
};

const WAIT: Duration = Duration::from_secs(5);

fn managed_config(role: &str, metadata_endpoint: Option<String>) -> ManagedConfig {
    ManagedConfig {
        capabilities: proto::Capabilities {
            role: role.into(),
            model_revision: "weights".into(),
            processor_contract: "qwen3".into(),
            embedding_dtype: "bfloat16".into(),
            kv_backend: "mooncake".into(),
            embedding_backend: "mooncake".into(),
            topology_contract: "tp1".into(),
            bootstrap_host: "127.0.0.1".into(),
            bootstrap_port: 8998,
            tp_size: 1,
            ..Default::default()
        },
        metadata_endpoint,
        disable_routing_labels: false,
        max_records: 16,
        max_duration_ms: 60_000,
    }
}

fn binding_for(prefill_rid: &str, decode_rid: &str) -> proto::InputBinding {
    proto::InputBinding {
        prefill_rid: prefill_rid.into(),
        decode_rid: decode_rid.into(),
        bootstrap: Some(proto::Bootstrap {
            host: "127.0.0.1".into(),
            port: 8998,
            room: 17,
        }),
        layout_contract: LAYOUT.into(),
        processor_contract: "qwen3".into(),
        model_revision: "weights".into(),
    }
}

fn manifest_for(
    binding: proto::InputBinding,
    pad_values: Vec<i64>,
    routing_label: Option<&str>,
) -> proto::PreparedDecodeInput {
    proto::PreparedDecodeInput {
        version: VERSION,
        binding: Some(binding),
        unpadded_ids: vec![1, 151_655, 2],
        padded_ids: vec![1, 1_000_001, 2],
        images: vec![proto::ImageMetadata {
            occurrence: 0,
            full_identity: vec![7; 32],
            pad_values,
            offsets: vec![proto::Offset { start: 1, end: 1 }],
            native_format: 1,
            grid_thw: vec![1, 1, 1],
            routing_label: routing_label.map(str::to_owned),
            native_hash: 1,
            ..Default::default()
        }],
        mrope_positions: Some(proto::IntegerArray {
            shape: vec![3, 3],
            values: vec![0; 9],
        }),
        mrope_delta: Some(proto::IntegerArray {
            shape: vec![1],
            values: vec![0],
        }),
        image_token_id: 151_655,
        ..Default::default()
    }
}

fn model_info() -> SglangModelInfo {
    SglangModelInfo {
        model_path: "org/model".to_string(),
        served_model_name: "served".to_string(),
        tokenizer_path: "org/model".to_string(),
        is_generation: true,
        model_type: "qwen3".to_string(),
        architectures: vec!["Qwen3ForCausalLM".to_string()],
        max_context_length: 4096,
        vocab_size: 1024,
        eos_token_ids: vec![999],
        pad_token_id: 0,
        bos_token_id: 1,
        default_sampling_params_json: "{\"temperature\":0.7}".to_string(),
        server_args_json: r#"{"model_path":"org/model","tp_size":1,"dp_size":1,"context_length":4096,"pairing_protocol":"p1"}"#.to_string(),
        scheduler_info_json: r#"{"is_generation":true}"#.to_string(),
        sglang_version: "0.5.20".to_string(),
        max_running_requests: 64,
        data_parallel_size: 1,
        ..Default::default()
    }
}

fn prepared_prefill_request(
    rid: &str,
    binding: proto::InputBinding,
    image_count: u32,
) -> sg::GenerateRequest {
    let control = proto::PrefillStart {
        version: VERSION,
        binding: Some(binding),
        timeout_ms: 30_000,
        encoder_receive_endpoint: if image_count > 0 {
            "http://127.0.0.1:5000".into()
        } else {
            String::new()
        },
        image_count,
        ..Default::default()
    };
    sg::GenerateRequest {
        request_id: rid.to_string(),
        tokenized: Some(sg::TokenizedInput {
            original_text: "image prompt".to_string(),
            input_ids: vec![1, 2, 3],
        }),
        sampling_params: Some(sg::SamplingParams {
            n: 1,
            ..Default::default()
        }),
        stream: true,
        prepared_control: control.encode_to_vec(),
        ..Default::default()
    }
}

fn slim_batch(
    rid: &str,
    tokens: Vec<u32>,
    completion_tokens: u32,
    finish: Option<&str>,
) -> BatchTokenIDSlimOutput {
    BatchTokenIDSlimOutput {
        rids: vec![rid.into()],
        output_ids: vec![tokens],
        finished_reasons: vec![finish.unwrap_or_default().to_string()],
        finished_messages: vec![None],
        finished_matched: vec![None],
        prompt_tokens: vec![3],
        completion_tokens: vec![completion_tokens],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![Vec::new()],
        output_token_logprobs_idx: vec![Vec::new()],
        engine_index: 0,
        ..Default::default()
    }
}

async fn send_batch(engine_out: &mut MockEngineOutput, b: &BatchTokenIDSlimOutput) {
    engine_out
        .send_frames(vec![Bytes::from(encode_msgpack(b).expect("encode"))])
        .await
        .expect("send batch");
}

async fn recv_add_rid(engine_in: &mut MockEngineInput) -> String {
    let frames = engine_in.recv_frames().bounded().await.expect("add frames");
    assert_eq!(
        SglangRequestType::from_frame(frames[0].as_ref()),
        Some(SglangRequestType::Add)
    );
    let req: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).expect("decode add");
    req.rid
}

async fn recv_abort_rids(engine_in: &mut MockEngineInput) -> Vec<String> {
    let frames = engine_in
        .recv_frames()
        .bounded()
        .await
        .expect("abort frames");
    assert_eq!(
        SglangRequestType::from_frame(frames[0].as_ref()),
        Some(SglangRequestType::Abort)
    );
    decode_msgpack(frames[1].as_ref()).expect("decode abort")
}

async fn wait_until(mut cond: impl FnMut() -> bool) {
    timeout(Duration::from_secs(10), async {
        while !cond() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("condition not met within 10s");
}

async fn start_prefill_harness() -> (
    SglangServicerServer,
    MockEngineInput,
    MockEngineOutput,
    tempfile::TempDir,
) {
    let dir = tempfile::tempdir().expect("tempdir");
    let handshake = handshake_address(dir.path());
    let endpoint = format!("ipc://{}", dir.path().join("layout.ipc").display());
    let managed = managed_config("prefill", Some(endpoint));
    let mut ready = sglang_ready_response();
    ready.sglang_managed = Some(ManagedSglangHandshake {
        version: 1,
        role: "prefill".into(),
        layout: LAYOUT.into(),
        layouts: Vec::new(),
        envelope: Some("b64".into()),
    });
    let server = SglangServicerServer::start_managed(
        SglangServicerConfig {
            servicer: servicer_config(dir.path(), &handshake),
            model: model_info(),
            encode_dispatcher: None,
            media_processor: None,
        },
        managed,
    )
    .expect("start managed server");
    let (engine_in, engine_out) =
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready)
            .await
            .expect("connect mock engine")
            .split();
    wait_until(|| server.engine_ready()).await;
    (server, engine_in, engine_out, dir)
}

fn insert_entry(
    runtime: &ManagedNativeRuntime,
    registry: &Arc<RequestRegistry>,
    rid: &str,
    binding: proto::InputBinding,
) -> (
    watch::Sender<bool>,
    watch::Receiver<bool>,
    mpsc::Receiver<Vec<u8>>,
    oneshot::Receiver<CancelReason>,
) {
    let (registration, abort) = registry.register(rid).expect("register");
    let (cancel, cancelled) = watch::channel(false);
    let (layout, layouts) = mpsc::channel(1);
    let (output, _rx) = mpsc::channel(8);
    runtime.entries.lock().expect("entries").insert(
        rid.to_string(),
        Entry {
            cancel: cancel.clone(),
            layout,
            binding: Arc::new(binding),
            output_observer: output.downgrade(),
            _registration: registration,
        },
    );
    (cancel, cancelled, layouts, abort)
}

#[tokio::test]
async fn prefill_output_buffer_overflow_before_layout_returns_resource_exhausted() {
    let (server, mut engine_in, mut engine_out, _dir) = start_prefill_harness().await;
    let runtime = server.state.prepared.get().expect("prepared runtime");

    // Boundary: exactly 8 responses before layout buffer cleanly and flush once layout arrives.
    let ok_rid = "prefill-8-buffered-ok";
    let ok_binding = binding_for(ok_rid, "decode-ok");
    let mut ok_stream = generate(
        &server.state,
        prepared_prefill_request(ok_rid, ok_binding.clone(), 1),
        None,
    )
    .expect("submit ok");
    assert_eq!(recv_add_rid(&mut engine_in).await, ok_rid);
    for i in 1..=8u32 {
        send_batch(&mut engine_out, &slim_batch(ok_rid, vec![100 + i], i, None)).await;
    }
    let ok_layout = manifest_for(ok_binding, vec![1_000_001], None).encode_to_vec();
    runtime
        .publish_layout(ok_rid, &ok_layout)
        .expect("publish ok layout");
    send_batch(
        &mut engine_out,
        &slim_batch(ok_rid, vec![109], 9, Some("stop")),
    )
    .await;

    let first = timeout(WAIT, ok_stream.next())
        .await
        .expect("layout frame")
        .expect("open")
        .expect("ok");
    assert_eq!(first.prepared_input, ok_layout);
    let mut chunk_tokens = Vec::new();
    let mut complete_tokens = Vec::new();
    while let Some(item) = timeout(WAIT, ok_stream.next()).await.expect("ok chunk") {
        let resp = item.expect("no error on 8 buffered responses");
        match resp.response {
            Some(sg::generate_response::Response::Chunk(c)) => chunk_tokens.extend(c.token_ids),
            Some(sg::generate_response::Response::Complete(c)) => {
                complete_tokens.extend(c.output_ids);
            }
            None => {}
        }
    }
    assert_eq!(
        chunk_tokens,
        vec![101, 102, 103, 104, 105, 106, 107, 108, 109]
    );
    assert_eq!(
        complete_tokens,
        vec![101, 102, 103, 104, 105, 106, 107, 108, 109]
    );
    wait_until(|| server.state.shared.registry.active() == 0).await;

    // Overflow: 9 responses before any layout must surface ResourceExhausted("managed output
    // stalled") even when the engine closes its stream cleanly after AbortReq.
    let stall_rid = "prefill-9-overflow-stall";
    let stall_binding = binding_for(stall_rid, "decode-stall");
    let mut stall_stream = generate(
        &server.state,
        prepared_prefill_request(stall_rid, stall_binding, 1),
        None,
    )
    .expect("submit stall");
    assert_eq!(recv_add_rid(&mut engine_in).await, stall_rid);

    for i in 1..=9u32 {
        send_batch(
            &mut engine_out,
            &slim_batch(stall_rid, vec![200 + i], i, None),
        )
        .await;
    }
    assert_eq!(recv_abort_rids(&mut engine_in).await, vec![stall_rid]);
    // Engine finishes with a clean stop (clean stream EOF, no engine error frame).
    send_batch(
        &mut engine_out,
        &slim_batch(stall_rid, vec![210], 10, Some("stop")),
    )
    .await;

    let item = timeout(WAIT, stall_stream.next())
        .await
        .expect("terminal status within deadline")
        .expect("must not end in silent clean EOF");
    let status = item.expect_err("expected ResourceExhausted status");
    assert_eq!(status.code(), Code::ResourceExhausted);
    assert_eq!(status.message(), "managed output stalled");
    assert!(timeout(WAIT, stall_stream.next())
        .await
        .expect("stream close")
        .is_none());

    wait_until(|| server.state.shared.registry.active() == 0).await;
    server.stop(WAIT).expect("stop");
}

#[test]
fn publish_layout_error_precedence_and_cancellation_isolation() {
    let mut config = managed_config("prefill", Some("ipc:///tmp/unused.ipc".into()));
    config.disable_routing_labels = true;
    let limits = Limits {
        manifest_bytes: 512,
        ..Limits::default()
    };
    let runtime = ManagedNativeRuntime::new(Arc::new(|| None), &config, limits).expect("runtime");
    let registry = Arc::new(RequestRegistry::default());

    // 1. Oversized bytes fail before registry lookup.
    let err = runtime
        .publish_layout("missing-rid", &vec![0u8; 513])
        .unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    assert_eq!(err.message(), "native layout exceeds byte limit");

    // 2. Unregistered rid -> NotFound.
    let err = runtime.publish_layout("missing-rid", b"abc").unwrap_err();
    assert_eq!(err.code(), Code::NotFound);

    // 3 & 4. Cancelled entry -> Cancelled beats both DataLoss (malformed) and InvalidArgument
    // (mismatched binding).
    let cancelled_binding = binding_for("rid-cancelled", "d-cancelled");
    let (cancel_tx, _cancel_rx_c, _layouts_c, _abort_c) =
        insert_entry(&runtime, &registry, "rid-cancelled", cancelled_binding);
    cancel_tx.send(true).expect("send cancel");
    let err = runtime
        .publish_layout("rid-cancelled", b"\xff\xff\xff")
        .unwrap_err();
    assert_eq!(err.code(), Code::Cancelled);
    let wrong_bytes = manifest_for(binding_for("other", "other"), vec![1], None).encode_to_vec();
    let err = runtime
        .publish_layout("rid-cancelled", &wrong_bytes)
        .unwrap_err();
    assert_eq!(err.code(), Code::Cancelled);

    // 5 & 6. Malformed bytes (DataLoss) and mismatched binding (InvalidArgument) do NOT cancel
    // an active entry.
    let active_binding = binding_for("rid-active", "d-active");
    let (active_cancel, _active_rx, mut active_layouts, _abort_a) =
        insert_entry(&runtime, &registry, "rid-active", active_binding.clone());
    let err = runtime
        .publish_layout("rid-active", b"\xff\xff\xff")
        .unwrap_err();
    assert_eq!(err.code(), Code::DataLoss);
    assert!(!*active_cancel.borrow());

    let err = runtime
        .publish_layout("rid-active", &wrong_bytes)
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert_eq!(err.message(), "managed manifest binding mismatch");
    assert!(!*active_cancel.borrow());

    // 7. Routing label refused by validate_layout -> FailedPrecondition AND cancels entry.
    let label_binding = binding_for("rid-label", "d-label");
    let (label_cancel, _label_rx, _label_layouts, _abort_l) =
        insert_entry(&runtime, &registry, "rid-label", label_binding.clone());
    let label_bytes = manifest_for(label_binding, vec![1_000_001], Some("lbl")).encode_to_vec();
    let err = runtime
        .publish_layout("rid-label", &label_bytes)
        .unwrap_err();
    assert_eq!(err.code(), Code::FailedPrecondition);
    assert!(*label_cancel.borrow());

    // 8. Invalid manifest (empty pad_values) -> InvalidArgument AND cancels entry.
    let invalid_binding = binding_for("rid-invalid", "d-invalid");
    let (invalid_cancel, _invalid_rx, _invalid_layouts, _abort_i) =
        insert_entry(&runtime, &registry, "rid-invalid", invalid_binding.clone());
    let invalid_bytes = manifest_for(invalid_binding, Vec::new(), None).encode_to_vec();
    let err = runtime
        .publish_layout("rid-invalid", &invalid_bytes)
        .unwrap_err();
    assert_eq!(err.code(), Code::InvalidArgument);
    assert!(*invalid_cancel.borrow());

    // 9. Valid layout delivers bytes; 2nd layout while channel is full -> ResourceExhausted AND
    // cancels entry.
    let valid_bytes = manifest_for(active_binding, vec![1_000_001], None).encode_to_vec();
    runtime
        .publish_layout("rid-active", &valid_bytes)
        .expect("first valid layout");
    let err = runtime
        .publish_layout("rid-active", &valid_bytes)
        .unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    assert_eq!(err.message(), "native layout channel full or closed");
    assert!(*active_cancel.borrow());
    assert_eq!(active_layouts.try_recv().expect("buffered"), valid_bytes);

    // 10. Closed layout channel without prior cancel -> ResourceExhausted AND cancels entry.
    let closed_binding = binding_for("rid-closed", "d-closed");
    let (closed_cancel, _closed_rx, closed_layouts, _abort_cl) =
        insert_entry(&runtime, &registry, "rid-closed", closed_binding.clone());
    drop(closed_layouts);
    let closed_bytes = manifest_for(closed_binding, vec![1_000_001], None).encode_to_vec();
    let err = runtime
        .publish_layout("rid-closed", &closed_bytes)
        .unwrap_err();
    assert_eq!(err.code(), Code::ResourceExhausted);
    assert!(*closed_cancel.borrow());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn publish_layout_releases_entries_lock_before_decode_and_allows_concurrent_submit() {
    let (server, mut engine_in, mut engine_out, _dir) = start_prefill_harness().await;
    let runtime = Arc::clone(server.state.prepared.get().expect("prepared runtime"));

    let rid1 = "prefill-unlock-1";
    let binding1 = binding_for(rid1, "decode-unlock-1");
    let mut stream1 = generate(
        &server.state,
        prepared_prefill_request(rid1, binding1.clone(), 1),
        None,
    )
    .expect("submit 1");
    assert_eq!(recv_add_rid(&mut engine_in).await, rid1);

    let layout_bytes = manifest_for(binding1, vec![1_000_001], None).encode_to_vec();
    let (entered_tx, entered_rx) = sync_mpsc::channel();
    let (resume_tx, resume_rx) = sync_mpsc::channel();

    let rt_pub = Arc::clone(&runtime);
    let bytes_pub = layout_bytes.clone();
    let publisher = thread::spawn(move || {
        BEFORE_LAYOUT_DECODE_FOR_TEST.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let _ = entered_tx.send(());
                resume_rx
                    .recv_timeout(WAIT)
                    .expect("concurrent submit must proceed while publish_layout decodes");
            }));
        });
        rt_pub.publish_layout(rid1, &bytes_pub)
    });

    entered_rx
        .recv_timeout(WAIT)
        .expect("publish_layout reached decode hook");

    // While `publish_layout` is paused before protobuf decode, a concurrent `submit` must acquire
    // `entries` without blocking.
    let rid2 = "prefill-unlock-2";
    let binding2 = binding_for(rid2, "decode-unlock-2");
    let mut stream2 = generate(
        &server.state,
        prepared_prefill_request(rid2, binding2, 0),
        None,
    )
    .expect("concurrent submit succeeded while publish_layout held no entries lock");

    resume_tx.send(()).expect("resume publisher");
    publisher
        .join()
        .expect("publisher joined")
        .expect("publish_layout ok");

    assert_eq!(recv_add_rid(&mut engine_in).await, rid2);
    let got_layout = timeout(WAIT, stream1.next())
        .await
        .expect("layout arrived")
        .expect("open")
        .expect("ok");
    assert_eq!(got_layout.prepared_input, layout_bytes);

    send_batch(
        &mut engine_out,
        &slim_batch(rid1, vec![11], 1, Some("stop")),
    )
    .await;
    send_batch(
        &mut engine_out,
        &slim_batch(rid2, vec![22], 1, Some("stop")),
    )
    .await;
    while timeout(WAIT, stream1.next())
        .await
        .expect("drain 1")
        .is_some()
    {}
    while timeout(WAIT, stream2.next())
        .await
        .expect("drain 2")
        .is_some()
    {}

    wait_until(|| server.state.shared.registry.active() == 0).await;
    server.stop(WAIT).expect("stop");
}

#[test]
fn publish_layout_returns_cancelled_when_entry_cancelled_after_unlock() {
    let config = managed_config("prefill", Some("ipc:///tmp/unused.ipc".into()));
    let runtime = Arc::new(
        ManagedNativeRuntime::new(Arc::new(|| None), &config, Limits::default()).expect("rt"),
    );
    let registry = Arc::new(RequestRegistry::default());
    let binding = binding_for("rid-race-cancel", "d-race-cancel");
    let (cancel_tx, _cancel_rx, mut layouts, _abort) =
        insert_entry(&runtime, &registry, "rid-race-cancel", binding.clone());
    let layout_bytes = manifest_for(binding, vec![1_000_001], None).encode_to_vec();

    let (entered_tx, entered_rx) = sync_mpsc::channel();
    let (resume_tx, resume_rx) = sync_mpsc::channel();
    let rt_pub = Arc::clone(&runtime);
    let publisher = thread::spawn(move || {
        BEFORE_LAYOUT_DECODE_FOR_TEST.with(|slot| {
            *slot.borrow_mut() = Some(Box::new(move || {
                let _ = entered_tx.send(());
                resume_rx.recv_timeout(WAIT).expect("resume after cancel");
            }));
        });
        rt_pub.publish_layout("rid-race-cancel", &layout_bytes)
    });

    entered_rx
        .recv_timeout(WAIT)
        .expect("publish_layout reached decode hook");
    cancel_tx.send(true).expect("send cancel");
    resume_tx.send(()).expect("resume");

    let err = publisher
        .join()
        .expect("publisher joined")
        .expect_err("must report Cancelled when cancelled between unlock and try_send");
    assert_eq!(err.code(), Code::Cancelled);
    assert!(
        layouts.try_recv().is_err(),
        "cancelled layout must not be queued into channel"
    );
}

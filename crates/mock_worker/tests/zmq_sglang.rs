use std::{
    collections::{HashMap, HashSet},
    future::Future,
    sync::Arc,
    time::Duration,
};

use bytes::Bytes;
use engine_zmq_adapter::{EosTokenIds, ZmqEngineClient};
use engine_zmq_client::{
    codec::{dtype::ModelDtype, encode_msgpack, OpaqueValue},
    connect_handshake,
    protocol::{
        sglang::{
            output::{SglangOutput, BATCH_TOKEN_ID_SLIM_OUTPUT_TAG},
            request::{
                EncoderDispatchErrorReq, RequestMeta, SglangRequest, SglangRequestType,
                TokenizedEmbeddingReqInput, TokenizedGenerateReqInput,
                ENCODER_DISPATCH_ERROR_REQ_TAG, TOKENIZED_EMBEDDING_REQ_INPUT_TAG,
                TOKENIZED_GENERATE_REQ_INPUT_TAG,
            },
            sampling::SamplingParams as SglangSamplingParams,
            SglangLayout, SglangProtocol,
        },
        EngineBatch, EngineProtocol,
    },
    transport::{send_message, ConnectedTransport, EngineCount},
    EngineId, Error, SglangClient, ENGINE_CORE_DEAD_SENTINEL,
};
use futures::StreamExt;
use mock_worker::{
    config::{Config, Role, ZmqWire},
    engine::EngineParams,
    kv_zmq, zmq,
};
use smg_grpc_client::{sglang_proto as sg, vllm_proto::generate_response::Response as VllmResp};
use tempfile::TempDir;
use tokio::{sync::oneshot, task::JoinHandle, time::timeout};
use zeromq::{SocketRecv, SocketSend, ZmqMessage};

const TIMEOUT: Duration = Duration::from_secs(15);

#[expect(
    clippy::disallowed_methods,
    reason = "test spawns one rank per case and awaits it before returning"
)]
fn spawn_rank(fut: impl Future<Output = ()> + Send + 'static) -> JoinHandle<()> {
    tokio::spawn(fut)
}

fn ipc_endpoints(dir: &TempDir) -> (String, String, String) {
    let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
    (ep("hs.sock"), ep("in.sock"), ep("out.sock"))
}

fn sg_config(start_index: u32, output_tokens: u32, gen_delay: Duration) -> Arc<Config> {
    Arc::new(Config {
        zmq_wire: ZmqWire::Sglang,
        zmq_count: 1,
        zmq_start_index: start_index,
        context_length: 4096,
        output_tokens,
        gen_delay,
        model_id: "mock-sglang".into(),
        engine: EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * 128,
            ..EngineParams::default()
        },
        ..Config::default()
    })
}

fn sg_request(
    rid: &str,
    input_ids: Vec<u32>,
    max_new_tokens: Option<u32>,
) -> TokenizedGenerateReqInput {
    TokenizedGenerateReqInput {
        rid: rid.into(),
        input_ids,
        sampling_params: SglangSamplingParams {
            max_new_tokens,
            ..SglangSamplingParams::default()
        },
        stream: true,
        ..TokenizedGenerateReqInput::default()
    }
}

fn sg_mm_request(
    rid: &str,
    input_ids: Vec<u32>,
    max_new_tokens: Option<u32>,
) -> TokenizedGenerateReqInput {
    let mut req = sg_request(rid, input_ids, max_new_tokens);
    req.need_wait_for_mm_inputs = Some(true);
    req
}

#[tokio::test]
async fn sglang_handshake_layouts_pass_client_check_and_single_request_streams_with_no_load() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 310u32;
    let mut cfg = (*sg_config(index, 3, Duration::ZERO)).clone();
    cfg.engine.output_prefix = vec![777, 888];
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        Arc::new(cfg),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    assert_eq!(transport.engines.len(), 1);
    let engine = &transport.engines[0];
    assert_eq!(&*engine.engine_id, &310u16.to_le_bytes());
    assert_eq!(engine.engine_id.engine_index(), Some(index));
    let ready = &engine.ready_response;
    assert_eq!(ready.vllm_version, "sglang-0.5.21");
    assert_eq!(ready.dtype, ModelDtype::BFloat16);
    assert_eq!(ready.block_size, 16);
    assert_eq!(ready.max_model_len, 4096);
    assert_eq!(ready.num_gpu_blocks, 128);
    assert_eq!(ready.kv_cache_size_tokens, Some(16 * 128));
    assert_eq!(ready.data_parallel_rank, 0);
    assert_eq!(ready.data_parallel_size, 1);
    assert!(ready.tensor_aux_frames);
    assert_eq!(ready.positional_layouts.len(), 6);
    assert_eq!(
        ready.positional_layouts[TOKENIZED_GENERATE_REQ_INPUT_TAG].len(),
        48
    );
    assert_eq!(
        ready.positional_layouts[TOKENIZED_EMBEDDING_REQ_INPUT_TAG].len(),
        16
    );
    assert_eq!(
        ready.positional_layouts[ENCODER_DISPATCH_ERROR_REQ_TAG].len(),
        4
    );
    SglangProtocol::check_layouts(ready).expect("v0.5.21 layouts must pass SglangProtocol check");

    let client = SglangClient::new(transport);
    let mut stream = client
        .submit(SglangRequest::Generate(sg_request(
            "r1",
            vec![1, 2, 3, 4, 5],
            None,
        )))
        .await
        .expect("submit");
    let mut rows = Vec::new();
    let mut completions = Vec::new();
    let mut finish = None;
    timeout(TIMEOUT, async {
        while let Some(item) = stream.next().await {
            let out = item.expect("output ok");
            assert_eq!(out.request_id.as_str(), "r1");
            assert_eq!(out.prompt_tokens, 5);
            assert_eq!(out.cached_tokens, 0);
            rows.push((out.output_ids.clone(), out.finish_reason.clone()));
            completions.push(out.completion_tokens);
            if let Some(reason) = out.finish_reason {
                finish = Some(reason);
                break;
            }
        }
    })
    .await
    .expect("stream timeout");
    // No separate empty terminal row: final token carries "stop" when max_new_tokens is None.
    assert_eq!(
        rows,
        vec![
            (vec![777], None),
            (vec![888], None),
            (vec![102], Some("stop".to_string())),
        ]
    );
    assert_eq!(completions, vec![1, 2, 3]);
    assert_eq!(finish.as_deref(), Some("stop"));
    assert_eq!(client.engine_load(index), None);

    // Explicit max_new_tokens ends with "length" on the final token's own row.
    let mut lim_stream = client
        .submit(SglangRequest::Generate(sg_request(
            "r1-limit",
            vec![1, 2, 3],
            Some(2),
        )))
        .await
        .expect("submit limit");
    let mut lim_rows = Vec::new();
    timeout(TIMEOUT, async {
        while let Some(item) = lim_stream.next().await {
            let out = item.expect("limit output ok");
            let done = out.finish_reason.is_some();
            lim_rows.push((out.output_ids, out.completion_tokens, out.finish_reason));
            if done {
                break;
            }
        }
    })
    .await
    .expect("limit timeout");
    assert_eq!(
        lim_rows,
        vec![
            (vec![777], 1, None),
            (vec![888], 2, Some("length".to_string())),
        ]
    );

    // n != 1, empty input_ids, and embeddings each terminate with "abort" and HTTP status 400.
    let mut bad_n = sg_request("r-bad-n", vec![1, 2], Some(2));
    bad_n.sampling_params.n = 2;
    let mut bad_n_stream = client
        .submit(SglangRequest::Generate(bad_n))
        .await
        .expect("submit n=2");
    let bad_n_out = timeout(TIMEOUT, bad_n_stream.next())
        .await
        .expect("n=2 timeout")
        .expect("n=2 item")
        .expect("n=2 ok");
    assert!(bad_n_out.output_ids.is_empty());
    assert_eq!(bad_n_out.prompt_tokens, 0);
    assert_eq!(bad_n_out.completion_tokens, 0);
    assert_eq!(bad_n_out.finish_reason.as_deref(), Some("abort"));
    assert_eq!(bad_n_out.finish_status, Some(400));

    let mut empty_stream = client
        .submit(SglangRequest::Generate(sg_request(
            "r-empty",
            Vec::new(),
            Some(2),
        )))
        .await
        .expect("submit empty");
    let empty_out = timeout(TIMEOUT, empty_stream.next())
        .await
        .expect("empty timeout")
        .expect("empty item")
        .expect("empty ok");
    assert!(empty_out.output_ids.is_empty());
    assert_eq!(empty_out.prompt_tokens, 0);
    assert_eq!(empty_out.completion_tokens, 0);
    assert_eq!(empty_out.finish_reason.as_deref(), Some("abort"));
    assert_eq!(empty_out.finish_status, Some(400));

    let mut embed_stream = client
        .submit(SglangRequest::Embed(TokenizedEmbeddingReqInput {
            rid: "r-embed".into(),
            input_ids: vec![1, 2, 3],
            ..TokenizedEmbeddingReqInput::default()
        }))
        .await
        .expect("submit embed");
    let embed_out = timeout(TIMEOUT, embed_stream.next())
        .await
        .expect("embed timeout")
        .expect("embed item")
        .expect("embed ok");
    assert!(embed_out.output_ids.is_empty());
    assert_eq!(embed_out.prompt_tokens, 0);
    assert_eq!(embed_out.completion_tokens, 0);
    assert_eq!(embed_out.finish_reason.as_deref(), Some("abort"));
    assert_eq!(embed_out.finish_status, Some(400));
    assert!(
        embed_out
            .finish_message
            .as_deref()
            .is_some_and(|m| m.contains("embeddings")),
        "expected embeddings rejection message, got {:?}",
        embed_out.finish_message
    );

    let counts = zmq::rank_output_counts(&format!("zmq:{index}")).expect("counts registered");
    assert_eq!(counts.read(), (8, 8));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");

    // Verify raw 24-slot BatchTokenIDSlimOutput tag, engine_index, and zero load tail.
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let rank2 = spawn_rank(zmq::serve_until(
        sg_config(index, 1, Duration::ZERO),
        hs2.clone(),
        index,
        async move {
            let _ = stop2_rx.await;
        },
    ));
    let mut raw_t = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("raw hs")
        .expect("raw hs ok");
    let eid = raw_t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&raw_t.engines[0].ready_response);
    let (payload, aux) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("raw-check", vec![1], Some(0))),
        &layout,
    )
    .expect("encode");
    send_message(
        &mut raw_t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(payload),
        aux,
    )
    .await
    .expect("send");
    let msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("raw recv")
        .expect("raw recv ok")
        .into_vec();
    assert_eq!(msg.len(), 1);
    let raw: rmpv::Value = rmp_serde::from_slice(&msg[0]).expect("raw msgpack");
    let arr = raw.as_array().expect("positional array");
    assert_eq!(arr.len(), 24);
    assert_eq!(arr[0].as_str(), Some(BATCH_TOKEN_ID_SLIM_OUTPUT_TAG));
    let decoded = SglangProtocol::decode_batch(&msg, &layout).expect("decode");
    assert_eq!(decoded.engine_index, index);
    assert_eq!(decoded.load, None);
    assert_eq!(decoded.outputs.len(), 1);
    assert!(decoded.outputs[0].output_ids.is_empty());
    assert_eq!(decoded.outputs[0].completion_tokens, 0);
    assert_eq!(decoded.outputs[0].finish_reason.as_deref(), Some("length"));

    let _ = stop2_tx.send(());
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 stop")
        .expect("rank2 join");
}

#[tokio::test]
async fn sglang_two_concurrent_requests_interleave_and_finish_independently() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 311u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(index, 4, Duration::from_millis(10)),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let client = SglangClient::new(transport);
    let sa = client
        .submit(SglangRequest::Generate(sg_request(
            "req-a",
            vec![1, 2, 3],
            Some(4),
        )))
        .await
        .expect("submit a");
    let sb = client
        .submit(SglangRequest::Generate(sg_request(
            "req-b",
            vec![10, 20, 30, 40, 50, 60, 70],
            Some(3),
        )))
        .await
        .expect("submit b");

    let drain = |mut s: engine_zmq_client::SglangStream, want_id: &'static str, want_pt: u32| async move {
        let mut ids = Vec::new();
        let mut counts = Vec::new();
        let mut finish = None;
        while let Some(item) = s.next().await {
            let out = item.expect("output ok");
            assert_eq!(out.request_id.as_str(), want_id);
            assert_eq!(out.prompt_tokens, want_pt);
            ids.extend(out.output_ids);
            counts.push(out.completion_tokens);
            if let Some(reason) = out.finish_reason {
                finish = Some(reason);
                break;
            }
        }
        (ids, counts, finish)
    };

    let ((ids_a, counts_a, fin_a), (ids_b, counts_b, fin_b)) = timeout(TIMEOUT, async {
        tokio::join!(drain(sa, "req-a", 3), drain(sb, "req-b", 7))
    })
    .await
    .expect("concurrent timeout");

    assert_eq!(ids_a, vec![100, 101, 102, 103]);
    assert_eq!(counts_a, vec![1, 2, 3, 4]);
    assert_eq!(fin_a.as_deref(), Some("length"));
    assert_eq!(ids_b, vec![100, 101, 102]);
    assert_eq!(counts_b, vec![1, 2, 3]);
    assert_eq!(fin_b.as_deref(), Some("length"));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_abort_matches_by_prefix_and_emits_terminal_abort_without_status() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 312u32;
    let asked = 50_000u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(index, asked, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&transport.engines[0].ready_response);

    for rid in ["r-1", "r-10", "r-2"] {
        let (p, a) = SglangProtocol::encode_add(
            &SglangRequest::Generate(sg_request(rid, vec![1, 2], Some(asked))),
            &layout,
        )
        .expect("encode add");
        send_message(
            &mut transport.input_send,
            &engine_id,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send add");
    }

    // Event barrier: wait until all three requests have emitted at least one token.
    let (mut saw_1, mut saw_10, mut saw_2) = (false, false, false);
    timeout(TIMEOUT, async {
        while !(saw_1 && saw_10 && saw_2) {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = SglangProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                match item.request_id.as_str() {
                    "r-1" => saw_1 = true,
                    "r-10" => saw_10 = true,
                    "r-2" => saw_2 = true,
                    _ => {}
                }
            }
        }
    })
    .await
    .expect("initial admission timeout");

    let abort_payload = SglangProtocol::encode_abort("r-1").expect("encode abort");
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::abort_frame(),
        Bytes::from(abort_payload),
        Vec::new(),
    )
    .await
    .expect("send abort r-1");

    let (mut abort_1, mut abort_10) = (false, false);
    let (mut after_1, mut after_10) = (0u32, 0u32);
    let mut r2_tokens_after_both_aborts = 0u32;
    timeout(TIMEOUT, async {
        while !(abort_1 && abort_10 && r2_tokens_after_both_aborts > 64) {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = SglangProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                match item.request_id.as_str() {
                    "r-1" => {
                        if abort_1 {
                            after_1 += 1;
                        } else if item.finish_reason.as_deref() == Some("abort") {
                            assert!(item.output_ids.is_empty());
                            assert_eq!(item.prompt_tokens, 0);
                            assert_eq!(item.completion_tokens, 0);
                            assert_eq!(item.finish_status, None);
                            assert_eq!(item.finish_message.as_deref(), Some("Aborted"));
                            abort_1 = true;
                        }
                    }
                    "r-10" => {
                        if abort_10 {
                            after_10 += 1;
                        } else if item.finish_reason.as_deref() == Some("abort") {
                            assert!(item.output_ids.is_empty());
                            assert_eq!(item.prompt_tokens, 0);
                            assert_eq!(item.completion_tokens, 0);
                            assert_eq!(item.finish_status, None);
                            assert_eq!(item.finish_message.as_deref(), Some("Aborted"));
                            abort_10 = true;
                        }
                    }
                    "r-2" => {
                        assert_eq!(
                            item.finish_reason, None,
                            "r-2 does not match prefix r-1 and must not abort"
                        );
                        if abort_1 && abort_10 {
                            r2_tokens_after_both_aborts += item.output_ids.len() as u32;
                        }
                    }
                    other => panic!("unexpected rid {other}"),
                }
            }
        }
    })
    .await
    .expect("prefix abort timeout");

    assert_eq!(after_1, 0, "no stale outputs may follow r-1 abort");
    assert_eq!(after_10, 0, "no stale outputs may follow r-10 abort");

    let abort_r2 = SglangProtocol::encode_abort("r-2").expect("encode abort r-2");
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::abort_frame(),
        Bytes::from(abort_r2),
        Vec::new(),
    )
    .await
    .expect("send abort r-2");
    timeout(TIMEOUT, async {
        loop {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = SglangProtocol::decode_batch(&msg, &layout).expect("decode");
            if batch.outputs.iter().any(|o| {
                o.request_id.as_str() == "r-2"
                    && o.finish_reason.as_deref() == Some("abort")
                    && o.finish_status.is_none()
                    && o.prompt_tokens == 0
                    && o.completion_tokens == 0
            }) {
                return;
            }
        }
    })
    .await
    .expect("r-2 abort timeout");

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_adapter_handles_client_abort_row_without_harm_and_streams_cleanly() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 313u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(index, 3, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let runtime = "sglang".parse().expect("RuntimeType::Sglang");
    let client = timeout(
        TIMEOUT,
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            1,
            "mock-sglang".into(),
            EosTokenIds::default(),
            runtime,
            TIMEOUT,
        ),
    )
    .await
    .expect("adapter connect timeout")
    .expect("adapter connect ok");
    assert_eq!(client.runtime().as_str(), "sglang");

    let make_req = |id: &str, max_new: u32| sg::GenerateRequest {
        request_id: id.into(),
        tokenized: Some(sg::TokenizedInput {
            input_ids: vec![10, 20, 30, 40],
            original_text: String::new(),
        }),
        sampling_params: Some(sg::SamplingParams {
            max_new_tokens: Some(max_new),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };

    let mut stream = client
        .generate_sglang(make_req("adapter-1", 3))
        .await
        .expect("generate_sglang");
    let mut chunks = Vec::new();
    let mut complete = None;
    timeout(TIMEOUT, async {
        while let Some(item) = stream.next().await {
            match item.expect("adapter item").response.expect("variant") {
                VllmResp::Chunk(c) => chunks.push((c.token_ids, c.completion_tokens)),
                VllmResp::Complete(c) => {
                    complete = Some(c);
                    break;
                }
            }
        }
    })
    .await
    .expect("adapter stream timeout");
    assert_eq!(chunks, vec![(vec![100], 1), (vec![101], 2), (vec![102], 3)]);
    let complete = complete.expect("complete");
    assert_eq!(complete.output_ids, vec![100, 101, 102]);
    assert_eq!(complete.finish_reason, "length");
    assert_eq!(complete.prompt_tokens, 4);
    assert_eq!(complete.completion_tokens, 3);
    assert_eq!(complete.cached_tokens, 0);
    assert_eq!(client.engine_load(index), None);

    // Abort a live stream via client drop: rank sends a terminal "abort" row for the already-aborted
    // id, which the connector must drop without harming a subsequent request on the same link.
    let mut aborted = client
        .generate_sglang(make_req("adapter-abort", 50_000))
        .await
        .expect("submit slow");
    let first = timeout(TIMEOUT, aborted.next())
        .await
        .expect("first slow chunk")
        .expect("item")
        .expect("ok");
    assert!(matches!(first.response, Some(VllmResp::Chunk(_))));
    drop(aborted);

    let mut survivor = client
        .generate_sglang(make_req("adapter-survivor", 2))
        .await
        .expect("submit survivor");
    let mut survivor_complete = None;
    timeout(TIMEOUT, async {
        while let Some(item) = survivor.next().await {
            if let VllmResp::Complete(c) = item.expect("survivor item").response.expect("variant") {
                survivor_complete = Some(c);
                break;
            }
        }
    })
    .await
    .expect("survivor timeout");
    let survivor_complete = survivor_complete.expect("survivor complete");
    assert_eq!(survivor_complete.output_ids, vec![100, 101]);
    assert_eq!(survivor_complete.finish_reason, "length");

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_control_calls_answer_flush_cache_idle_busy_and_refuse_profiler_and_unknown() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 314u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(index, 50_000, Duration::from_secs(60)),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let runtime = "sglang".parse().expect("RuntimeType::Sglang");
    let client = timeout(
        TIMEOUT,
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            1,
            "mock-sglang".into(),
            EosTokenIds::default(),
            runtime,
            TIMEOUT,
        ),
    )
    .await
    .expect("connect")
    .expect("connect ok");

    // Idle flush_cache succeeds; profiler calls answer success = false.
    let (ok, _) = client
        .flush_cache_control(0.0, TIMEOUT)
        .await
        .expect("idle flush_cache");
    assert!(ok, "idle flush_cache must succeed");

    let (prof_ok, prof_msg) = client
        .profile_control(None, TIMEOUT)
        .await
        .expect("stop_profile");
    assert!(!prof_ok, "profiler call must answer success = false");
    assert!(
        prof_msg.contains("not served"),
        "expected unserved message, got {prof_msg:?}"
    );
    // Control replies are utility answers, not request batches (matching vLLM's OutputCounts).
    let counts = zmq::rank_output_counts(&format!("zmq:{index}")).expect("counts registered");
    assert_eq!(counts.read(), (0, 0));

    // Admit a slow request and fence admission with an idle-independent n=2 rejection before flushing.
    let slow_req = sg::GenerateRequest {
        request_id: "busy-hold".into(),
        tokenized: Some(sg::TokenizedInput {
            input_ids: vec![1, 2],
            original_text: String::new(),
        }),
        sampling_params: Some(sg::SamplingParams {
            max_new_tokens: Some(5),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };
    let busy = client.generate_sglang(slow_req).await.expect("submit busy");
    // A 0-token request finishes without sleeping, proving `busy-hold` was already read and live.
    let sync_req = sg::GenerateRequest {
        request_id: "sync-live".into(),
        tokenized: Some(sg::TokenizedInput {
            input_ids: vec![3],
            original_text: String::new(),
        }),
        sampling_params: Some(sg::SamplingParams {
            max_new_tokens: Some(0),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };
    let mut sync = client.generate_sglang(sync_req).await.expect("submit sync");
    let _ = timeout(TIMEOUT, sync.next())
        .await
        .expect("sync")
        .expect("sync item")
        .expect("sync ok");

    let (busy_ok, busy_msg) = client
        .flush_cache_control(0.0, TIMEOUT)
        .await
        .expect("busy flush_cache");
    assert!(!busy_ok, "busy flush_cache must fail");
    assert!(
        busy_msg.contains("Cache not flushed because there are pending requests"),
        "got {busy_msg:?}"
    );
    drop(busy);

    timeout(TIMEOUT, async {
        loop {
            if let Ok((true, _)) = client
                .flush_cache_control(0.0, Duration::from_secs(2))
                .await
            {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("flush_cache must succeed again once dropped request is aborted");
    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");

    // Raw socket check: unknown control method answers ControlReplySlim(success = false), control
    // replies are not counted in batch_messages, and a rejected Add cancels a live request of the
    // same id so flush_cache immediately succeeds.
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let idx2 = 315u32;
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let rank2 = spawn_rank(zmq::serve_until(
        sg_config(idx2, 5, Duration::from_secs(60)),
        hs2.clone(),
        idx2,
        async move {
            let _ = stop2_rx.await;
        },
    ));
    let mut raw_t = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("hs2")
        .expect("hs2 ok");
    let eid2 = raw_t.engines[0].engine_id.clone();
    let layout2 = SglangProtocol::read_layout(&raw_t.engines[0].ready_response);
    let (frame, payload) = SglangProtocol::encode_utility(42, "no_such_method", &[])
        .expect("encode utility")
        .expect("sglang encodes control");
    send_message(
        &mut raw_t.input_send,
        &eid2,
        frame,
        Bytes::from(payload),
        Vec::new(),
    )
    .await
    .expect("send control");
    let msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("control reply timeout")
        .expect("control reply ok")
        .into_vec();
    let batch = SglangProtocol::decode_batch(&msg, &layout2).expect("decode control reply");
    assert_eq!(batch.engine_index, idx2);
    let utility = batch.utility.expect("utility reply");
    assert_eq!(utility.call_id, 42);
    let map = utility.outcome.expect("outcome map");
    let entries = map.as_map().expect("map entries");
    assert_eq!(
        entries[0],
        (OpaqueValue::from("success"), OpaqueValue::Boolean(false))
    );
    let msg_val = entries
        .iter()
        .find(|(k, _)| *k == OpaqueValue::from("message"))
        .and_then(|(_, v)| v.as_str())
        .expect("error message");
    assert!(msg_val.contains("unknown control method"), "{msg_val}");
    let counts2 = zmq::rank_output_counts(&format!("zmq:{idx2}")).expect("counts2 registered");
    assert_eq!(counts2.read(), (0, 0));

    // Admit live slow request "dup-rej", fence with 0-token "sync-rej", confirm flush_cache fails,
    // then send a rejected Add (n=2) with id "dup-rej" and confirm flush_cache now succeeds.
    for req in [
        sg_request("dup-rej", vec![1, 2, 3], Some(5)),
        sg_request("sync-rej", vec![9], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout2).expect("encode");
        send_message(
            &mut raw_t.input_send,
            &eid2,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let sync_msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("sync-rej recv")
        .expect("sync-rej ok")
        .into_vec();
    let sync_b = SglangProtocol::decode_batch(&sync_msg, &layout2).expect("decode sync-rej");
    assert_eq!(sync_b.outputs[0].request_id.as_str(), "sync-rej");

    let (fc_frame, fc_busy_payload) = SglangProtocol::encode_utility(43, "flush_cache", &[])
        .expect("encode flush busy")
        .expect("control");
    send_message(
        &mut raw_t.input_send,
        &eid2,
        fc_frame,
        Bytes::from(fc_busy_payload),
        Vec::new(),
    )
    .await
    .expect("send flush busy");
    let fc_busy_msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("flush busy recv")
        .expect("flush busy ok")
        .into_vec();
    let fc_busy = SglangProtocol::decode_batch(&fc_busy_msg, &layout2)
        .expect("decode flush busy")
        .utility
        .expect("utility");
    assert_eq!(fc_busy.call_id, 43);
    assert_eq!(
        fc_busy.outcome.expect("map").as_map().expect("entries")[0],
        (OpaqueValue::from("success"), OpaqueValue::Boolean(false))
    );

    let mut bad_dup = sg_request("dup-rej", vec![1, 2], Some(2));
    bad_dup.sampling_params.n = 2;
    let (bad_p, bad_a) = SglangProtocol::encode_add(&SglangRequest::Generate(bad_dup), &layout2)
        .expect("encode bad dup");
    send_message(
        &mut raw_t.input_send,
        &eid2,
        SglangProtocol::add_frame(),
        Bytes::from(bad_p),
        bad_a,
    )
    .await
    .expect("send bad dup");
    let bad_msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("bad dup recv")
        .expect("bad dup ok")
        .into_vec();
    let bad_b = SglangProtocol::decode_batch(&bad_msg, &layout2).expect("decode bad dup");
    assert_eq!(bad_b.outputs[0].request_id.as_str(), "dup-rej");
    assert_eq!(bad_b.outputs[0].finish_reason.as_deref(), Some("abort"));
    assert_eq!(bad_b.outputs[0].finish_status, Some(400));
    assert_eq!(bad_b.outputs[0].prompt_tokens, 0);
    assert_eq!(bad_b.outputs[0].completion_tokens, 0);

    let (fc_frame2, fc_idle_payload) = SglangProtocol::encode_utility(44, "flush_cache", &[])
        .expect("encode flush idle")
        .expect("control");
    send_message(
        &mut raw_t.input_send,
        &eid2,
        fc_frame2,
        Bytes::from(fc_idle_payload),
        Vec::new(),
    )
    .await
    .expect("send flush idle");
    let fc_idle_msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("flush idle recv")
        .expect("flush idle ok")
        .into_vec();
    let fc_idle = SglangProtocol::decode_batch(&fc_idle_msg, &layout2)
        .expect("decode flush idle")
        .utility
        .expect("utility");
    assert_eq!(fc_idle.call_id, 44);
    assert_eq!(
        fc_idle.outcome.expect("map").as_map().expect("entries")[0],
        (OpaqueValue::from("success"), OpaqueValue::Boolean(true))
    );
    // Only the two request batches ("sync-rej" + "dup-rej" abort) were counted, not the 3 control replies.
    assert_eq!(counts2.read(), (2, 2));

    let _ = stop2_tx.send(());
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 stop")
        .expect("rank2 join");
}

#[tokio::test]
async fn sglang_engine_dead_sends_exact_sentinel_and_fails_inflight() {
    // 1. SglangClient observes Error::EngineCoreDead on an in-flight stream.
    let dir1 = TempDir::new().expect("tempdir1");
    let (hs1, inp1, out1) = ipc_endpoints(&dir1);
    let idx1 = 316u32;
    let rank1 = spawn_rank(zmq::serve(
        sg_config(idx1, 5, Duration::from_secs(60)),
        hs1.clone(),
        idx1,
    ));
    let t1 = timeout(TIMEOUT, connect_handshake(&hs1, 1, &inp1, &out1, TIMEOUT))
        .await
        .expect("hs1")
        .expect("hs1 ok");
    let client = SglangClient::new(t1);
    let mut inflight = client
        .submit(SglangRequest::Generate(sg_request(
            "inflight",
            vec![1, 2],
            Some(5),
        )))
        .await
        .expect("submit inflight");
    let mut sync = client
        .submit(SglangRequest::Generate(sg_request(
            "sync",
            vec![3],
            Some(0),
        )))
        .await
        .expect("submit sync");
    let done = timeout(TIMEOUT, sync.next())
        .await
        .expect("sync")
        .expect("sync item")
        .expect("sync ok");
    assert_eq!(done.finish_reason.as_deref(), Some("length"));

    assert!(zmq::send_engine_dead(&format!("zmq:{idx1}")));
    let err = timeout(TIMEOUT, inflight.next())
        .await
        .expect("dead timeout")
        .expect("dead item")
        .expect_err("must fail with EngineCoreDead");
    let root = match &err {
        Error::Shared(inner) => inner.as_ref(),
        other => other,
    };
    assert!(matches!(root, Error::EngineCoreDead), "got {err:?}");
    timeout(TIMEOUT, rank1)
        .await
        .expect("rank1 exit")
        .expect("rank1 join");

    // 2. Raw socket observes the exact single-frame ENGINE_CORE_DEAD_SENTINEL.
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let idx2 = 317u32;
    let rank2 = spawn_rank(zmq::serve(
        sg_config(idx2, 5, Duration::from_secs(60)),
        hs2.clone(),
        idx2,
    ));
    let mut raw_t = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("hs2")
        .expect("hs2 ok");
    let eid2 = raw_t.engines[0].engine_id.clone();
    let layout2 = SglangProtocol::read_layout(&raw_t.engines[0].ready_response);
    for req in [
        sg_request("slow", vec![1, 2], Some(5)),
        sg_request("sync", vec![3], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout2).expect("encode");
        send_message(
            &mut raw_t.input_send,
            &eid2,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let sync_msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("sync recv")
        .expect("sync ok")
        .into_vec();
    assert_eq!(
        SglangProtocol::decode_batch(&sync_msg, &layout2)
            .expect("decode")
            .outputs[0]
            .request_id
            .as_str(),
        "sync"
    );

    assert!(zmq::send_engine_dead(&format!("zmq:{idx2}")));
    let dead_msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("dead recv")
        .expect("dead ok")
        .into_vec();
    assert_eq!(dead_msg.len(), 1);
    assert_eq!(dead_msg[0].as_ref(), ENGINE_CORE_DEAD_SENTINEL);
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 exit")
        .expect("rank2 join");
}

#[tokio::test]
async fn sglang_clean_shutdown_drains_inflight_and_aborts_late_add() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 318u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let (taken_tx, taken_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(index, 1, Duration::from_secs(3)),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
            let _ = taken_tx.send(());
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let client = SglangClient::new(transport);

    let mut inflight = client
        .submit(SglangRequest::Generate(sg_request(
            "inflight",
            vec![1, 2, 3],
            Some(1),
        )))
        .await
        .expect("submit inflight");
    let mut sync = client
        .submit(SglangRequest::Generate(sg_request(
            "sync",
            vec![4],
            Some(0),
        )))
        .await
        .expect("submit sync");
    let sync_done = timeout(TIMEOUT, sync.next())
        .await
        .expect("sync")
        .expect("sync item")
        .expect("sync ok");
    assert_eq!(sync_done.finish_reason.as_deref(), Some("length"));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, taken_rx)
        .await
        .expect("shutdown taken timeout")
        .expect("shutdown taken");

    let mut late = client
        .submit(SglangRequest::Generate(sg_request(
            "late",
            vec![5, 6],
            Some(2),
        )))
        .await
        .expect("submit late");
    let late_out = timeout(TIMEOUT, late.next())
        .await
        .expect("late")
        .expect("late item")
        .expect("late ok");
    assert!(late_out.output_ids.is_empty());
    assert_eq!(late_out.prompt_tokens, 0);
    assert_eq!(late_out.completion_tokens, 0);
    assert_eq!(late_out.finish_reason.as_deref(), Some("abort"));
    assert_eq!(late_out.finish_status, None);

    let mut tokens = Vec::new();
    let mut finish = None;
    timeout(TIMEOUT, async {
        while let Some(item) = inflight.next().await {
            let out = item.expect("inflight output ok");
            tokens.extend(out.output_ids);
            if let Some(reason) = out.finish_reason {
                finish = Some(reason);
                break;
            }
        }
    })
    .await
    .expect("drain timeout");
    assert_eq!(tokens, vec![100]);
    assert_eq!(finish.as_deref(), Some("length"));

    timeout(TIMEOUT, rank)
        .await
        .expect("rank exit")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_duplicate_live_rid_supersedes_old_request_and_drops_stale_outputs() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 319u32;
    let asked = 20_000u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(index, asked, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&transport.engines[0].ready_response);

    let (p1, a1) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("dup", vec![1, 2], Some(asked))),
        &layout,
    )
    .expect("encode dup1");
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::add_frame(),
        Bytes::from(p1),
        a1,
    )
    .await
    .expect("send dup1");
    let first_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("first dup")
        .expect("first dup ok")
        .into_vec();
    let first = SglangProtocol::decode_batch(&first_msg, &layout).expect("decode dup1");
    assert_eq!(first.outputs[0].prompt_tokens, 2);

    let (p2, a2) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("dup", vec![10, 20, 30, 40, 50], Some(2))),
        &layout,
    )
    .expect("encode dup2");
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::add_frame(),
        Bytes::from(p2),
        a2,
    )
    .await
    .expect("send dup2");
    let mut fence = sg_request("fence", vec![1], Some(1));
    fence.sampling_params.n = 2;
    let (pf, af) =
        SglangProtocol::encode_add(&SglangRequest::Generate(fence), &layout).expect("encode fence");
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::add_frame(),
        Bytes::from(pf),
        af,
    )
    .await
    .expect("send fence");

    let (mut saw_fence, mut new_done, mut past_marker) = (false, false, false);
    let mut stale_after_marker = 0u32;
    let mut old_finish = None;
    let mut new_tokens = Vec::new();
    timeout(TIMEOUT, async {
        while !(saw_fence && new_done) {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = SglangProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                if item.request_id.as_str() == "fence" {
                    saw_fence = true;
                    past_marker = true;
                    continue;
                }
                assert_eq!(item.request_id.as_str(), "dup");
                if item.prompt_tokens == 2 {
                    if past_marker {
                        stale_after_marker += 1;
                    }
                    if item.finish_reason.is_some() {
                        old_finish = item.finish_reason;
                    }
                } else {
                    assert_eq!(item.prompt_tokens, 5);
                    past_marker = true;
                    new_tokens.extend(item.output_ids);
                    if item.finish_reason.as_deref() == Some("length") {
                        new_done = true;
                    }
                }
            }
        }
    })
    .await
    .expect("replacement dup timeout");

    assert!(saw_fence);
    assert!(new_done);
    assert_eq!(stale_after_marker, 0);
    assert_eq!(old_finish, None);
    assert_eq!(new_tokens, vec![100, 101]);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");

    // Verify the superseded forwarder task itself is aborted, not merely filtered on output:
    // graceful shutdown drains within 10s rather than waiting out the old request's 60s delay.
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let idx2 = 328u32;
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let rank2 = spawn_rank(zmq::serve_until(
        sg_config(idx2, 5, Duration::from_secs(60)),
        hs2.clone(),
        idx2,
        async move {
            let _ = stop2_rx.await;
        },
    ));
    let mut t2 = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("hs2")
        .expect("hs2 ok");
    let eid2 = t2.engines[0].engine_id.clone();
    let layout2 = SglangProtocol::read_layout(&t2.engines[0].ready_response);
    for req in [
        sg_request("dup-slow", vec![1, 2], Some(2)),
        sg_request("sync-dup", vec![3], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout2).expect("encode");
        send_message(
            &mut t2.input_send,
            &eid2,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let sync_msg = timeout(TIMEOUT, t2.output_socket.recv())
        .await
        .expect("sync-dup recv")
        .expect("sync-dup ok")
        .into_vec();
    let sync_b = SglangProtocol::decode_batch(&sync_msg, &layout2).expect("decode sync-dup");
    assert_eq!(sync_b.outputs[0].request_id.as_str(), "sync-dup");

    let (rep_p, rep_a) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("dup-slow", vec![10, 20, 30, 40, 50], Some(0))),
        &layout2,
    )
    .expect("encode replacement");
    send_message(
        &mut t2.input_send,
        &eid2,
        SglangProtocol::add_frame(),
        Bytes::from(rep_p),
        rep_a,
    )
    .await
    .expect("send replacement");
    let rep_msg = timeout(TIMEOUT, t2.output_socket.recv())
        .await
        .expect("replacement recv")
        .expect("replacement ok")
        .into_vec();
    let rep_b = SglangProtocol::decode_batch(&rep_msg, &layout2).expect("decode replacement");
    assert_eq!(rep_b.outputs[0].request_id.as_str(), "dup-slow");
    assert_eq!(rep_b.outputs[0].prompt_tokens, 5);
    assert_eq!(rep_b.outputs[0].completion_tokens, 0);
    assert_eq!(rep_b.outputs[0].finish_reason.as_deref(), Some("length"));

    let _ = stop2_tx.send(());
    timeout(Duration::from_secs(10), rank2)
        .await
        .expect("superseded slow forwarder must be aborted before shutdown drain")
        .expect("rank2 join");
}

#[tokio::test]
async fn sglang_malformed_inputs_and_trailing_aux_frames_handled_cleanly() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 320u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(index, 1, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&transport.engines[0].ready_response);

    async fn serve_one(
        transport: &mut ConnectedTransport,
        engine_id: &EngineId,
        layout: &SglangLayout,
        index: u32,
        rid: &'static str,
        prompt: Vec<u32>,
        extra_aux: Vec<Bytes>,
    ) {
        let prompt_len = prompt.len() as u32;
        let (p, mut a) = SglangProtocol::encode_add(
            &SglangRequest::Generate(sg_request(rid, prompt, Some(1))),
            layout,
        )
        .expect("encode add");
        a.extend(extra_aux);
        send_message(
            &mut transport.input_send,
            engine_id,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send add");
        let mut tokens = Vec::new();
        let mut finish = None;
        timeout(TIMEOUT, async {
            while finish.is_none() {
                let msg = transport
                    .output_socket
                    .recv()
                    .await
                    .expect("recv")
                    .into_vec();
                let batch = SglangProtocol::decode_batch(&msg, layout).expect("decode");
                assert_eq!(batch.engine_index, index);
                for item in batch.outputs {
                    assert_eq!(item.request_id.as_str(), rid);
                    assert_eq!(item.prompt_tokens, prompt_len);
                    tokens.extend(item.output_ids);
                    if item.finish_reason.is_some() {
                        finish = item.finish_reason;
                    }
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("rank stopped or hung on {rid}"));
        assert_eq!(tokens, vec![100]);
        assert_eq!(finish.as_deref(), Some("length"));
    }

    // 1. Short message dropped.
    let short = ZmqMessage::try_from(vec![engine_id.to_frame(), SglangProtocol::add_frame()])
        .expect("short");
    transport.input_send.send(short).await.expect("send short");
    serve_one(
        &mut transport,
        &engine_id,
        &layout,
        index,
        "after-short",
        vec![1, 2],
        Vec::new(),
    )
    .await;

    // 2. Unidentifiable malformed Add dropped.
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::add_frame(),
        Bytes::from_static(&[0xc1]),
        Vec::new(),
    )
    .await
    .expect("send bad add");
    serve_one(
        &mut transport,
        &engine_id,
        &layout,
        index,
        "after-bad-add",
        vec![3, 4],
        Vec::new(),
    )
    .await;

    // 3. Malformed Add whose rid is readable at slot 1 gets terminal "abort" with status 400.
    let bad_with_rid = encode_msgpack(&("WrongTag", "bad-rid", 123u32)).expect("encode bad rid");
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::add_frame(),
        Bytes::from(bad_with_rid),
        Vec::new(),
    )
    .await
    .expect("send bad rid");
    let rej_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("bad rid recv")
        .expect("bad rid ok")
        .into_vec();
    let rej_batch = SglangProtocol::decode_batch(&rej_msg, &layout).expect("decode bad rid");
    assert_eq!(rej_batch.outputs[0].request_id.as_str(), "bad-rid");
    assert!(rej_batch.outputs[0].output_ids.is_empty());
    assert_eq!(rej_batch.outputs[0].prompt_tokens, 0);
    assert_eq!(rej_batch.outputs[0].completion_tokens, 0);
    assert_eq!(rej_batch.outputs[0].finish_reason.as_deref(), Some("abort"));
    assert_eq!(rej_batch.outputs[0].finish_status, Some(400));

    // 4. EncoderDispatchErrorReq dropped silently without answer.
    let notice = encode_msgpack(&EncoderDispatchErrorReq {
        rid: "enc-1".into(),
        error_msg: "encoder failed".into(),
        error_code: 500,
    })
    .expect("encode notice");
    send_message(
        &mut transport.input_send,
        &engine_id,
        SglangProtocol::add_frame(),
        Bytes::from(notice),
        Vec::new(),
    )
    .await
    .expect("send notice");

    // 5. Malformed Abort, malformed Control, and unknown request type frame dropped.
    for (frame, body) in [
        (SglangProtocol::abort_frame(), Bytes::from_static(&[0xc1])),
        (
            SglangRequestType::Control.to_frame(),
            Bytes::from_static(&[0xc1]),
        ),
        (Bytes::from_static(b"\x09"), Bytes::from_static(&[0x90])),
    ] {
        send_message(
            &mut transport.input_send,
            &engine_id,
            frame,
            body,
            Vec::new(),
        )
        .await
        .expect("send bad frame");
    }

    // 6. Valid Add carrying aux tensor bytes + trailing RequestMeta frame succeeds cleanly.
    let meta = Bytes::from(encode_msgpack(&RequestMeta::default()).expect("encode meta"));
    serve_one(
        &mut transport,
        &engine_id,
        &layout,
        index,
        "after-aux-and-bad",
        vec![6, 7],
        vec![Bytes::from_static(b"aux-tensor-bytes"), meta],
    )
    .await;

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_rank_refuses_unserved_configs_before_dialing() {
    const REFUSAL_BOUND: Duration = Duration::from_secs(5);
    let dir = TempDir::new().expect("tempdir");

    let check_refused =
        |label: &'static str,
         cfg: Config,
         index: u32,
         kv: Option<(kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher)>| {
            let unbound = format!(
                "ipc://{}",
                dir.path().join(format!("{label}.sock")).display()
            );
            async move {
                let rank = zmq::serve_until_with_kv(
                    Arc::new(cfg),
                    unbound,
                    index,
                    kv,
                    std::future::pending::<()>(),
                );
                timeout(REFUSAL_BOUND, rank)
                    .await
                    .unwrap_or_else(|_| panic!("case {label}: rank did not refuse before dialing"));
            }
        };

    let cfg_idx = (*sg_config(0, 1, Duration::ZERO)).clone();
    check_refused("index-overflow", cfg_idx, u32::from(u16::MAX) + 1, None).await;

    let mut cfg_ctx = (*sg_config(321, 1, Duration::ZERO)).clone();
    cfg_ctx.context_length = 0;
    check_refused("context-length-zero", cfg_ctx, 321, None).await;

    let mut cfg_blk = (*sg_config(322, 1, Duration::ZERO)).clone();
    cfg_blk.engine.block_size = 0;
    cfg_blk.engine.kv_capacity_tokens = 0;
    check_refused("block-size-zero", cfg_blk, 322, None).await;

    let cfg_kv = (*sg_config(323, 1, Duration::ZERO)).clone();
    let bound = kv_zmq::bind_ephemeral(false).await.expect("bind kv");
    check_refused(
        "prebound-kv",
        cfg_kv,
        323,
        Some((kv_zmq::KvZmqConfig::default(), bound)),
    )
    .await;

    let mut cfg_real_run = (*sg_config(324, 1, Duration::ZERO)).clone();
    cfg_real_run.realistic = true;
    cfg_real_run.engine.max_running = 0;
    check_refused("realistic-max-running-zero", cfg_real_run, 324, None).await;

    let mut cfg_real_batched = (*sg_config(324, 1, Duration::ZERO)).clone();
    cfg_real_batched.realistic = true;
    cfg_real_batched.engine.max_batched_tokens = 0;
    check_refused("realistic-max-batched-zero", cfg_real_batched, 324, None).await;

    let mut cfg_lock = (*sg_config(325, 1, Duration::ZERO)).clone();
    cfg_lock.zmq_lockstep = true;
    check_refused("lockstep", cfg_lock, 325, None).await;

    let mut cfg_step = (*sg_config(326, 1, Duration::ZERO)).clone();
    cfg_step.zmq_step_ms = 5;
    check_refused("step-ms", cfg_step, 326, None).await;

    let mut cfg_add_delay = (*sg_config(326, 1, Duration::ZERO)).clone();
    cfg_add_delay.realistic = true;
    cfg_add_delay.zmq_add_delay_ms = 10;
    check_refused("realistic-add-delay", cfg_add_delay, 326, None).await;

    let mut cfg_script = (*sg_config(326, 1, Duration::ZERO)).clone();
    cfg_script.realistic = true;
    cfg_script.replay.script = Some(dir.path().join("answers.jsonl"));
    check_refused("realistic-script", cfg_script, 326, None).await;

    let mut cfg_role = (*sg_config(327, 1, Duration::ZERO)).clone();
    cfg_role.role = Some(Role::Prefill);
    check_refused("role-prefill", cfg_role, 327, None).await;

    let mut cfg_real_role = (*sg_config(328, 1, Duration::ZERO)).clone();
    cfg_real_role.realistic = true;
    cfg_real_role.role = Some(Role::Decode);
    check_refused("realistic-role-decode", cfg_real_role, 328, None).await;

    let mut cfg_real_encode = (*sg_config(328, 1, Duration::ZERO)).clone();
    cfg_real_encode.realistic = true;
    cfg_real_encode.role = Some(Role::Encode);
    check_refused("realistic-role-encode", cfg_real_encode, 328, None).await;

    let mut cfg_real_kv = (*sg_config(328, 1, Duration::ZERO)).clone();
    cfg_real_kv.realistic = true;
    cfg_real_kv.kv_events_zmq_base_port = Some(5557);
    check_refused("realistic-kv-events", cfg_real_kv, 328, None).await;
}

#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on missing utility reply fields is intentional"
)]
fn utility_outcome(batch: EngineBatch<SglangOutput>) -> (i64, bool, Option<String>) {
    let utility = batch.utility.expect("utility reply");
    let map = utility.outcome.expect("outcome map");
    let entries = map.as_map().expect("map entries");
    let ok = entries
        .iter()
        .find(|(k, _)| *k == OpaqueValue::from("success"))
        .and_then(|(_, v)| v.as_bool())
        .expect("success bool");
    let msg = entries
        .iter()
        .find(|(k, _)| *k == OpaqueValue::from("message"))
        .and_then(|(_, v)| v.as_str())
        .map(str::to_string);
    (utility.call_id, ok, msg)
}

#[tokio::test]
async fn sglang_encoder_dispatch_error_aborts_live_request_and_ignores_inactive() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 329u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(idx, 5, Duration::from_secs(60)),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let eid = t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

    // 1. Unknown rid is ignored silently (next output is the following 0-token probe).
    let unknown = encode_msgpack(&EncoderDispatchErrorReq {
        rid: "enc-unknown".into(),
        error_msg: "no such req".into(),
        error_code: 502,
    })
    .expect("encode unknown");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(unknown),
        Vec::new(),
    )
    .await
    .expect("send unknown");
    let (p0, a0) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("probe-unknown", vec![1], Some(0))),
        &layout,
    )
    .expect("encode probe0");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(p0),
        a0,
    )
    .await
    .expect("send probe0");
    let m0 = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("probe0 recv")
        .expect("probe0 ok")
        .into_vec();
    let b0 = SglangProtocol::decode_batch(&m0, &layout).expect("decode probe0");
    assert!(b0.utility.is_none());
    assert_eq!(b0.outputs.len(), 1);
    assert_eq!(b0.outputs[0].request_id.as_str(), "probe-unknown");
    assert_eq!(b0.outputs[0].finish_reason.as_deref(), Some("length"));

    // 2. Live waiting-for-mm rid is cancelled and answered with one terminal abort row carrying
    //    notice msg, code, and the live request's original prompt_tokens (with completion_tokens = 0).
    for req in [
        sg_mm_request("enc-live", vec![10, 20, 30, 40], Some(5)),
        sg_request("sync-live", vec![1], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("encode");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let ms = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("sync recv")
        .expect("sync ok")
        .into_vec();
    let bs = SglangProtocol::decode_batch(&ms, &layout).expect("decode sync");
    assert!(bs.utility.is_none());
    assert_eq!(bs.outputs.len(), 1);
    assert_eq!(bs.outputs[0].request_id.as_str(), "sync-live");
    assert_eq!(bs.outputs[0].finish_reason.as_deref(), Some("length"));

    let live_err = encode_msgpack(&EncoderDispatchErrorReq {
        rid: "enc-live".into(),
        error_msg: "encoder upstream timed out".into(),
        error_code: 502,
    })
    .expect("encode live err");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(live_err),
        Vec::new(),
    )
    .await
    .expect("send live err");
    let ml = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("live err recv")
        .expect("live err ok")
        .into_vec();
    let bl = SglangProtocol::decode_batch(&ml, &layout).expect("decode live err");
    assert!(bl.utility.is_none());
    assert_eq!(bl.outputs.len(), 1);
    assert_eq!(bl.outputs[0].request_id.as_str(), "enc-live");
    assert!(bl.outputs[0].output_ids.is_empty());
    assert_eq!(bl.outputs[0].finish_reason.as_deref(), Some("abort"));
    assert_eq!(
        bl.outputs[0].finish_message.as_deref(),
        Some("encoder upstream timed out")
    );
    assert_eq!(bl.outputs[0].finish_status, Some(502));
    assert_eq!(bl.outputs[0].prompt_tokens, 4);
    assert_eq!(bl.outputs[0].completion_tokens, 0);

    // Confirm enc-live was removed from live state: flush_cache(0.0) succeeds.
    let (fcf, fcp) = SglangProtocol::encode_utility(1, "flush_cache", &[OpaqueValue::F64(0.0)])
        .expect("encode flush")
        .expect("control");
    send_message(&mut t.input_send, &eid, fcf, Bytes::from(fcp), Vec::new())
        .await
        .expect("send flush");
    let mf = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("flush recv")
        .expect("flush ok")
        .into_vec();
    let (cid, ok, _) = utility_outcome(SglangProtocol::decode_batch(&mf, &layout).expect("decode"));
    assert_eq!((cid, ok), (1, true));

    // 3. Empty error_msg falls back to "Aborted" (matching schedule_batch.py::FINISH_ABORT).
    for req in [
        sg_mm_request("enc-empty-msg", vec![7, 8], Some(5)),
        sg_request("sync-empty", vec![1], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("encode");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let ms2 = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("sync2")
        .expect("sync2 ok")
        .into_vec();
    let bs2 = SglangProtocol::decode_batch(&ms2, &layout).expect("decode sync2");
    assert!(bs2.utility.is_none());
    assert_eq!(bs2.outputs.len(), 1);
    assert_eq!(bs2.outputs[0].request_id.as_str(), "sync-empty");
    assert_eq!(bs2.outputs[0].finish_reason.as_deref(), Some("length"));
    let empty_msg_err = encode_msgpack(&EncoderDispatchErrorReq {
        rid: "enc-empty-msg".into(),
        error_msg: String::new(),
        error_code: 500,
    })
    .expect("encode empty msg");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(empty_msg_err),
        Vec::new(),
    )
    .await
    .expect("send empty msg");
    let me = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("empty msg recv")
        .expect("empty msg ok")
        .into_vec();
    let be = SglangProtocol::decode_batch(&me, &layout).expect("decode empty msg");
    assert!(be.utility.is_none());
    assert_eq!(be.outputs.len(), 1);
    assert_eq!(be.outputs[0].request_id.as_str(), "enc-empty-msg");
    assert!(be.outputs[0].output_ids.is_empty());
    assert_eq!(be.outputs[0].finish_reason.as_deref(), Some("abort"));
    assert_eq!(be.outputs[0].finish_message.as_deref(), Some("Aborted"));
    assert_eq!(be.outputs[0].finish_status, Some(500));
    assert_eq!(be.outputs[0].prompt_tokens, 2);
    assert_eq!(be.outputs[0].completion_tokens, 0);

    // 4. Notice arriving after a request has already finished is ignored without a row.
    let (pd, ad) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_mm_request("enc-done", vec![1, 2], Some(0))),
        &layout,
    )
    .expect("encode done");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(pd),
        ad,
    )
    .await
    .expect("send done");
    let md = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("done recv")
        .expect("done ok")
        .into_vec();
    let bd = SglangProtocol::decode_batch(&md, &layout).expect("decode done");
    assert!(bd.utility.is_none());
    assert_eq!(bd.outputs.len(), 1);
    assert_eq!(bd.outputs[0].request_id.as_str(), "enc-done");
    assert_eq!(bd.outputs[0].finish_reason.as_deref(), Some("length"));

    let late_err = encode_msgpack(&EncoderDispatchErrorReq {
        rid: "enc-done".into(),
        error_msg: "too late".into(),
        error_code: 502,
    })
    .expect("encode late err");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(late_err),
        Vec::new(),
    )
    .await
    .expect("send late err");
    let (p2, a2) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("probe-after-done", vec![9], Some(0))),
        &layout,
    )
    .expect("encode probe2");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(p2),
        a2,
    )
    .await
    .expect("send probe2");
    let m2 = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("probe2 recv")
        .expect("probe2 ok")
        .into_vec();
    let b2 = SglangProtocol::decode_batch(&m2, &layout).expect("decode probe2");
    assert!(b2.utility.is_none());
    assert_eq!(b2.outputs.len(), 1);
    assert_eq!(b2.outputs[0].request_id.as_str(), "probe-after-done");
    assert_eq!(b2.outputs[0].finish_reason.as_deref(), Some("length"));

    stop_tx
        .send(())
        .expect("rank must still be running before shutdown");
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_flush_cache_honors_positive_timeout_concurrency_abort_shutdown_and_dead() {
    // A. Wait-for-idle success + concurrent second flush refusal (order-based, freeze-safe).
    {
        let dir = TempDir::new().expect("tempdir a");
        let (hs, inp, out) = ipc_endpoints(&dir);
        let idx = 330u32;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let rank = spawn_rank(zmq::serve_until(
            sg_config(idx, 2, Duration::from_millis(120)),
            hs.clone(),
            idx,
            async move {
                let _ = stop_rx.await;
            },
        ));
        let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
            .await
            .expect("hs a")
            .expect("hs a ok");
        let eid = t.engines[0].engine_id.clone();
        let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

        for req in [
            sg_request("r-wait", vec![1, 2], Some(2)),
            sg_request("sync-a", vec![3], Some(0)),
        ] {
            let (p, a) =
                SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
            send_message(
                &mut t.input_send,
                &eid,
                SglangProtocol::add_frame(),
                Bytes::from(p),
                a,
            )
            .await
            .expect("send");
        }
        let ms = timeout(TIMEOUT, t.output_socket.recv())
            .await
            .expect("sync-a")
            .expect("sync-a ok")
            .into_vec();
        assert_eq!(
            SglangProtocol::decode_batch(&ms, &layout)
                .expect("dec sync-a")
                .outputs[0]
                .request_id
                .as_str(),
            "sync-a"
        );

        let (f1, p1) = SglangProtocol::encode_utility(10, "flush_cache", &[OpaqueValue::F64(30.0)])
            .expect("enc f1")
            .expect("ctrl");
        let (f2, p2) = SglangProtocol::encode_utility(11, "flush_cache", &[OpaqueValue::F64(0.0)])
            .expect("enc f2")
            .expect("ctrl");
        send_message(&mut t.input_send, &eid, f1, Bytes::from(p1), Vec::new())
            .await
            .expect("send f1");
        send_message(&mut t.input_send, &eid, f2, Bytes::from(p2), Vec::new())
            .await
            .expect("send f2");

        let mut saw_second_refusal_before_finish = false;
        let mut r_wait_finished = false;
        let mut first_flush_ok = false;
        timeout(TIMEOUT, async {
            while !first_flush_ok {
                let msg = t.output_socket.recv().await.expect("recv a").into_vec();
                let batch = SglangProtocol::decode_batch(&msg, &layout).expect("dec a");
                if batch.utility.is_some() {
                    let (cid, ok, text) = utility_outcome(batch);
                    if cid == 11 {
                        assert!(!ok);
                        assert_eq!(
                            text.as_deref(),
                            Some("Another flush_cache is already in progress.")
                        );
                        if !r_wait_finished {
                            saw_second_refusal_before_finish = true;
                        }
                    } else {
                        assert_eq!(cid, 10);
                        assert!(r_wait_finished, "flush 10 must wait for r-wait to finish");
                        assert!(ok);
                        assert_eq!(text, None);
                        first_flush_ok = true;
                    }
                } else if batch.outputs[0].request_id.as_str() == "r-wait"
                    && batch.outputs[0].finish_reason.as_deref() == Some("length")
                {
                    r_wait_finished = true;
                }
            }
        })
        .await
        .expect("case A timeout");
        assert!(saw_second_refusal_before_finish);

        let _ = stop_tx.send(());
        timeout(TIMEOUT, rank)
            .await
            .expect("rank a stop")
            .expect("rank a join");
    }

    // B & C. Deadline timeout on stuck request, invalid timeout_s, and abort waking a waiting flush.
    {
        let dir = TempDir::new().expect("tempdir bc");
        let (hs, inp, out) = ipc_endpoints(&dir);
        let idx = 331u32;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let rank = spawn_rank(zmq::serve_until(
            sg_config(idx, 5, Duration::from_secs(60)),
            hs.clone(),
            idx,
            async move {
                let _ = stop_rx.await;
            },
        ));
        let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
            .await
            .expect("hs bc")
            .expect("hs bc ok");
        let eid = t.engines[0].engine_id.clone();
        let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

        for req in [
            sg_request("r-stuck", vec![1, 2], Some(5)),
            sg_request("sync-bc", vec![3], Some(0)),
        ] {
            let (p, a) =
                SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
            send_message(
                &mut t.input_send,
                &eid,
                SglangProtocol::add_frame(),
                Bytes::from(p),
                a,
            )
            .await
            .expect("send");
        }
        let _ = timeout(TIMEOUT, t.output_socket.recv())
            .await
            .expect("sync-bc")
            .expect("sync-bc ok");

        // Short positive timeout against a 60s stuck request expires with SGLang's timeout message.
        let (ft, pt) = SglangProtocol::encode_utility(20, "flush_cache", &[OpaqueValue::F64(0.05)])
            .expect("enc ft")
            .expect("ctrl");
        send_message(&mut t.input_send, &eid, ft, Bytes::from(pt), Vec::new())
            .await
            .expect("send ft");
        let mt = timeout(TIMEOUT, t.output_socket.recv())
            .await
            .expect("ft recv")
            .expect("ft ok")
            .into_vec();
        let (cid, ok, text) =
            utility_outcome(SglangProtocol::decode_batch(&mt, &layout).expect("dec"));
        assert_eq!(cid, 20);
        assert!(!ok);
        assert_eq!(text.as_deref(), Some("Timed out waiting for idle state."));

        // Invalid non-numeric timeout_s fails fast.
        let (fb, pb) =
            SglangProtocol::encode_utility(21, "flush_cache", &[OpaqueValue::from("not-a-number")])
                .expect("enc fb")
                .expect("ctrl");
        send_message(&mut t.input_send, &eid, fb, Bytes::from(pb), Vec::new())
            .await
            .expect("send fb");
        let mb = timeout(TIMEOUT, t.output_socket.recv())
            .await
            .expect("fb recv")
            .expect("fb ok")
            .into_vec();
        let (cid, ok, text) =
            utility_outcome(SglangProtocol::decode_batch(&mb, &layout).expect("dec"));
        assert_eq!(cid, 21);
        assert!(!ok);
        assert!(text.as_deref().is_some_and(|m| m.contains("timeout_s")));

        // C. Waiting flush wakes and succeeds as soon as Abort clears the stuck request.
        let (fa, pa) = SglangProtocol::encode_utility(22, "flush_cache", &[OpaqueValue::F64(30.0)])
            .expect("enc fa")
            .expect("ctrl");
        send_message(&mut t.input_send, &eid, fa, Bytes::from(pa), Vec::new())
            .await
            .expect("send fa");
        let abort_p = SglangProtocol::encode_abort("r-stuck").expect("enc abort");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::abort_frame(),
            Bytes::from(abort_p),
            Vec::new(),
        )
        .await
        .expect("send abort");

        let (mut saw_abort, mut saw_flush_ok) = (false, false);
        timeout(TIMEOUT, async {
            while !(saw_abort && saw_flush_ok) {
                let m = t.output_socket.recv().await.expect("recv c").into_vec();
                let b = SglangProtocol::decode_batch(&m, &layout).expect("dec c");
                if b.utility.is_some() {
                    let (cid, ok, text) = utility_outcome(b);
                    assert_eq!((cid, ok, text), (22, true, None));
                    saw_flush_ok = true;
                } else if b.outputs[0].request_id.as_str() == "r-stuck"
                    && b.outputs[0].finish_reason.as_deref() == Some("abort")
                {
                    saw_abort = true;
                }
            }
        })
        .await
        .expect("case C timeout");

        let _ = stop_tx.send(());
        timeout(TIMEOUT, rank)
            .await
            .expect("rank bc stop")
            .expect("rank bc join");
    }

    // D. Clean shutdown while a flush waits: in-flight drains, waiting flush succeeds before exit.
    {
        let dir = TempDir::new().expect("tempdir d");
        let (hs, inp, out) = ipc_endpoints(&dir);
        let idx = 332u32;
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let rank = spawn_rank(zmq::serve_until(
            sg_config(idx, 2, Duration::from_millis(120)),
            hs.clone(),
            idx,
            async move {
                let _ = stop_rx.await;
            },
        ));
        let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
            .await
            .expect("hs d")
            .expect("hs d ok");
        let eid = t.engines[0].engine_id.clone();
        let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

        for req in [
            sg_request("r-shut", vec![1, 2], Some(2)),
            sg_request("sync-d", vec![3], Some(0)),
        ] {
            let (p, a) =
                SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
            send_message(
                &mut t.input_send,
                &eid,
                SglangProtocol::add_frame(),
                Bytes::from(p),
                a,
            )
            .await
            .expect("send");
        }
        let _ = timeout(TIMEOUT, t.output_socket.recv())
            .await
            .expect("sync-d")
            .expect("sync-d ok");

        let (f1, p1) = SglangProtocol::encode_utility(30, "flush_cache", &[OpaqueValue::F64(30.0)])
            .expect("enc f1")
            .expect("ctrl");
        let (f2, p2) = SglangProtocol::encode_utility(31, "flush_cache", &[OpaqueValue::F64(0.0)])
            .expect("enc f2")
            .expect("ctrl");
        send_message(&mut t.input_send, &eid, f1, Bytes::from(p1), Vec::new())
            .await
            .expect("send f1");
        send_message(&mut t.input_send, &eid, f2, Bytes::from(p2), Vec::new())
            .await
            .expect("send f2");

        // Wait for call 31 refusal so call 30 is guaranteed parked before shutdown triggers.
        let mut saw_31 = false;
        let mut saw_shut_finish = false;
        let mut saw_30_ok = false;
        let mut stop_tx = Some(stop_tx);
        timeout(TIMEOUT, async {
            while !(saw_shut_finish && saw_30_ok) {
                let m = t.output_socket.recv().await.expect("recv d").into_vec();
                let b = SglangProtocol::decode_batch(&m, &layout).expect("dec d");
                if b.utility.is_some() {
                    let (cid, ok, text) = utility_outcome(b);
                    if cid == 31 {
                        assert!(!ok);
                        saw_31 = true;
                        if let Some(tx) = stop_tx.take() {
                            let _ = tx.send(());
                        }
                    } else {
                        assert_eq!((cid, ok, text), (30, true, None));
                        saw_30_ok = true;
                    }
                } else if b.outputs[0].request_id.as_str() == "r-shut"
                    && b.outputs[0].finish_reason.as_deref() == Some("length")
                {
                    saw_shut_finish = true;
                }
            }
        })
        .await
        .expect("case D timeout");
        assert!(saw_31);
        timeout(TIMEOUT, rank)
            .await
            .expect("rank d exit")
            .expect("rank d join");
    }

    // E. Engine-dead while a flush waits: drops pending flush, emits ENGINE_CORE_DEAD, fails caller.
    {
        let dir = TempDir::new().expect("tempdir e");
        let (hs, inp, out) = ipc_endpoints(&dir);
        let idx = 333u32;
        let rank = spawn_rank(zmq::serve(
            sg_config(idx, 5, Duration::from_secs(60)),
            hs.clone(),
            idx,
        ));
        let runtime = "sglang".parse().expect("RuntimeType::Sglang");
        let client = Arc::new(
            timeout(
                TIMEOUT,
                ZmqEngineClient::connect(
                    &hs,
                    &inp,
                    &out,
                    1,
                    "mock-sglang".into(),
                    EosTokenIds::default(),
                    runtime,
                    TIMEOUT,
                ),
            )
            .await
            .expect("conn e")
            .expect("conn e ok"),
        );
        let _stuck = client
            .generate_sglang(sg::GenerateRequest {
                request_id: "r-dead-flush".into(),
                tokenized: Some(sg::TokenizedInput {
                    input_ids: vec![1, 2],
                    original_text: String::new(),
                }),
                sampling_params: Some(sg::SamplingParams {
                    max_new_tokens: Some(5),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            })
            .await
            .expect("submit stuck");
        let mut sync = client
            .generate_sglang(sg::GenerateRequest {
                request_id: "sync-e".into(),
                tokenized: Some(sg::TokenizedInput {
                    input_ids: vec![3],
                    original_text: String::new(),
                }),
                sampling_params: Some(sg::SamplingParams {
                    max_new_tokens: Some(0),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            })
            .await
            .expect("submit sync-e");
        let _ = timeout(TIMEOUT, sync.next())
            .await
            .expect("sync-e")
            .expect("sync-e item")
            .expect("sync-e ok");

        let c_wait = Arc::clone(&client);
        let waiting = spawn_rank(async move {
            let err = c_wait
                .flush_cache_control(30.0, TIMEOUT)
                .await
                .expect_err("waiting flush_cache must fail when engine-dead fires");
            assert_eq!(
                err.code(),
                tonic::Code::Unavailable,
                "expected Unavailable on engine-dead, got: {err}"
            );
            assert!(
                engine_zmq_adapter::is_engine_lost_status(&err),
                "expected engine-lost status on engine-dead, got: {err}"
            );
        });
        // Poll with 0-timeout flush until the 30s flush is observed as in progress.
        timeout(TIMEOUT, async {
            loop {
                if let Ok((false, msg)) = client
                    .flush_cache_control(0.0, Duration::from_secs(2))
                    .await
                {
                    if msg.contains("Another flush_cache is already in progress") {
                        return;
                    }
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("waiting flush must park before engine-dead");

        assert!(zmq::send_engine_dead(&format!("zmq:{idx}")));
        timeout(TIMEOUT, waiting)
            .await
            .expect("waiting flush join")
            .expect("waiting flush ok");
        timeout(TIMEOUT, rank)
            .await
            .expect("rank e exit")
            .expect("rank e join");
    }
}

#[tokio::test]
async fn sglang_shutdown_drains_all_queued_rows_above_coop_budget() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 334u32;
    const REQUESTS: usize = 4;
    const TOKENS_PER_REQ: u32 = 2_500;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    // 4 fast forwarders x 2,500 tokens = 10,000 rows (>> 128 coop budget) with only 4 tasks:
    // stop_tx fires early while thousands of rows remain, and when the 4th forwarder pushes its
    // last row and exits, ~60 rows still sit in the 64-slot `out_rx`.
    let rank = spawn_rank(zmq::serve_until(
        sg_config(idx, TOKENS_PER_REQ, Duration::ZERO),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let eid = t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

    for i in 0..REQUESTS {
        let (p, a) = SglangProtocol::encode_add(
            &SglangRequest::Generate(sg_request(
                &format!("drain-{i}"),
                vec![1, 2],
                Some(TOKENS_PER_REQ),
            )),
            &layout,
        )
        .expect("encode drain req");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send drain req");
    }

    let mut started = HashSet::new();
    let mut counts = HashMap::<String, u32>::new();
    let mut finished = HashSet::new();
    let mut stop_tx = Some(stop_tx);
    timeout(TIMEOUT, async {
        while finished.len() < REQUESTS {
            let msg = t.output_socket.recv().await.expect("recv").into_vec();
            let batch = SglangProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                let rid = item.request_id.as_str().to_string();
                started.insert(rid.clone());
                if started.len() == REQUESTS {
                    if let Some(tx) = stop_tx.take() {
                        let _ = tx.send(());
                    }
                }
                let count = counts.entry(rid.clone()).or_insert(0);
                *count += item.output_ids.len() as u32;
                assert_eq!(item.completion_tokens, *count);
                if let Some(reason) = item.finish_reason.as_deref() {
                    assert_eq!(reason, "length");
                    assert_eq!(*count, TOKENS_PER_REQ);
                    assert!(finished.insert(rid), "duplicate finish");
                }
            }
        }
    })
    .await
    .expect("every queued row above coop budget must drain on clean shutdown");
    assert!(stop_tx.is_none(), "shutdown must have fired while draining");
    assert_eq!(finished.len(), REQUESTS);

    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_sustained_input_does_not_starve_running_outputs_or_abort() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 335u32;
    const HALF_BURST: i64 = 256;
    const TOTAL_BURST: i64 = HALF_BURST * 2;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(idx, 10_000, Duration::ZERO),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let eid = t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

    let (rp, ra) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("runner", vec![1, 2], Some(10_000))),
        &layout,
    )
    .expect("encode runner");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(rp),
        ra,
    )
    .await
    .expect("send runner");
    // Wait for first token so `runner` is actively filling `out_rx`.
    let first = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("first token")
        .expect("first ok")
        .into_vec();
    let first_b = SglangProtocol::decode_batch(&first, &layout).expect("decode first");
    assert_eq!(first_b.outputs[0].request_id.as_str(), "runner");

    // Push a sustained back-to-back burst of control calls with Abort(runner) in the middle.
    for call_id in 1..=HALF_BURST {
        let (f, p) = SglangProtocol::encode_utility(call_id, "no_such_method", &[])
            .expect("enc ctrl")
            .expect("ctrl");
        send_message(&mut t.input_send, &eid, f, Bytes::from(p), Vec::new())
            .await
            .expect("send ctrl");
    }
    let abort_p = SglangProtocol::encode_abort("runner").expect("enc abort");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::abort_frame(),
        Bytes::from(abort_p),
        Vec::new(),
    )
    .await
    .expect("send abort");
    for call_id in (HALF_BURST + 1)..=TOTAL_BURST {
        let (f, p) = SglangProtocol::encode_utility(call_id, "no_such_method", &[])
            .expect("enc ctrl")
            .expect("ctrl");
        send_message(&mut t.input_send, &eid, f, Bytes::from(p), Vec::new())
            .await
            .expect("send ctrl");
    }

    let mut saw_first_ctrl = false;
    let mut saw_last_ctrl = false;
    let mut saw_abort = false;
    let mut runner_tokens_during_burst = 0u64;
    let mut max_ctrl_before_abort = 0i64;
    timeout(TIMEOUT, async {
        while !(saw_last_ctrl && saw_abort) {
            let msg = t.output_socket.recv().await.expect("recv").into_vec();
            let batch = SglangProtocol::decode_batch(&msg, &layout).expect("decode");
            if batch.utility.is_some() {
                let (cid, _, _) = utility_outcome(batch);
                if cid == 1 {
                    saw_first_ctrl = true;
                }
                if cid == TOTAL_BURST {
                    saw_last_ctrl = true;
                }
                if !saw_abort {
                    max_ctrl_before_abort = max_ctrl_before_abort.max(cid);
                }
            } else {
                for item in batch.outputs {
                    assert_eq!(item.request_id.as_str(), "runner");
                    if item.finish_reason.as_deref() == Some("abort") {
                        saw_abort = true;
                    } else if saw_first_ctrl && !saw_abort {
                        runner_tokens_during_burst += 1;
                    }
                }
            }
        }
    })
    .await
    .expect("burst drain timeout");

    assert!(
        runner_tokens_during_burst > 0,
        "running request outputs were starved during sustained input"
    );
    assert!(
        max_ctrl_before_abort < TOTAL_BURST,
        "runner abort was not served before input burst ended (max_ctrl_before_abort={max_ctrl_before_abort})"
    );

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_two_rank_declared_handshake_reports_dp_metadata_and_both_serve() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let start_idx = 336u32;
    let mut cfg = (*sg_config(start_idx, 2, Duration::ZERO)).clone();
    cfg.zmq_count = 2;
    cfg.zmq_start_index = start_idx;
    let cfg = Arc::new(cfg);

    let (stop0_tx, stop0_rx) = oneshot::channel::<()>();
    let (stop1_tx, stop1_rx) = oneshot::channel::<()>();
    let rank0 = spawn_rank(zmq::serve_until(
        Arc::clone(&cfg),
        hs.clone(),
        start_idx,
        async move {
            let _ = stop0_rx.await;
        },
    ));
    let rank1 = spawn_rank(zmq::serve_until(
        Arc::clone(&cfg),
        hs.clone(),
        start_idx + 1,
        async move {
            let _ = stop1_rx.await;
        },
    ));

    let mut t = timeout(
        TIMEOUT,
        connect_handshake(&hs, EngineCount::Declared, &inp, &out, TIMEOUT),
    )
    .await
    .expect("declared hs timeout")
    .expect("declared hs ok");
    assert_eq!(
        t.engines.len(),
        2,
        "EngineCount::Declared must connect both ranks declared in HELLO"
    );

    let mut dp_ranks = Vec::new();
    let mut indices = Vec::new();
    for eng in &t.engines {
        let ready = &eng.ready_response;
        assert_eq!(ready.data_parallel_size, 2);
        assert_eq!(ready.world_size, 2);
        SglangProtocol::check_layouts(ready).expect("layout check");
        dp_ranks.push(ready.data_parallel_rank);
        indices.push(eng.engine_id.engine_index().expect("engine_index"));
    }
    dp_ranks.sort_unstable();
    indices.sort_unstable();
    assert_eq!(dp_ranks, vec![0, 1]);
    assert_eq!(indices, vec![start_idx, start_idx + 1]);

    // Submit one request to each rank and confirm both serve with their own engine_index.
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);
    let mut expected_by_rid = HashMap::new();
    for eng in &t.engines {
        let idx = eng.engine_id.engine_index().expect("idx");
        let rid = format!("dp-req-{idx}");
        expected_by_rid.insert(rid.clone(), idx);
        let (p, a) = SglangProtocol::encode_add(
            &SglangRequest::Generate(sg_request(&rid, vec![1, 2, 3], Some(1))),
            &layout,
        )
        .expect("encode dp req");
        send_message(
            &mut t.input_send,
            &eng.engine_id,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send dp req");
    }

    let mut served = HashSet::new();
    timeout(TIMEOUT, async {
        while served.len() < 2 {
            let msg = t.output_socket.recv().await.expect("recv dp").into_vec();
            let batch = SglangProtocol::decode_batch(&msg, &layout).expect("decode dp");
            let item = &batch.outputs[0];
            let rid = item.request_id.as_str();
            assert_eq!(batch.engine_index, expected_by_rid[rid]);
            assert_eq!(item.output_ids, vec![100]);
            assert_eq!(item.finish_reason.as_deref(), Some("length"));
            served.insert(batch.engine_index);
        }
    })
    .await
    .expect("both ranks must serve");
    assert_eq!(served, HashSet::from([start_idx, start_idx + 1]));

    let _ = stop0_tx.send(());
    let _ = stop1_tx.send(());
    timeout(TIMEOUT, rank0)
        .await
        .expect("rank0 stop")
        .expect("rank0 join");
    timeout(TIMEOUT, rank1)
        .await
        .expect("rank1 stop")
        .expect("rank1 join");
}

#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on unexpected ZMQ or protocol failures is intentional"
)]
async fn assert_waiting_flush_completes_when_cleared(
    idx: u32,
    rid: &str,
    prompt_ids: Vec<u32>,
    waiting_for_mm_inputs: bool,
    expected_abort_prompt_tokens: u32,
    expected_abort_status: Option<u16>,
    clear_payload: impl FnOnce(&SglangLayout) -> (Bytes, Vec<Bytes>),
) {
    const FLUSH_DEADLINE: Duration = Duration::from_secs(15);
    const RECV_TIMEOUT: Duration = Duration::from_secs(20);

    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_config(idx, 5, Duration::from_secs(60)),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let eid = t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

    let live_req = if waiting_for_mm_inputs {
        sg_mm_request(rid, prompt_ids, Some(5))
    } else {
        sg_request(rid, prompt_ids, Some(5))
    };
    for req in [live_req, sg_request("sync-live", vec![1], Some(0))] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let sync_msg = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("sync recv")
        .expect("sync ok")
        .into_vec();
    let sync_b = SglangProtocol::decode_batch(&sync_msg, &layout).expect("sync dec");
    assert_eq!(sync_b.outputs[0].request_id.as_str(), "sync-live");

    // Record the deadline before sending the waiting flush so any deadline-driven reply arrives
    // at or after `flush_deadline`, then fence with a 0-timeout flush to prove it is parked.
    let flush_deadline = tokio::time::Instant::now() + FLUSH_DEADLINE;
    let (f1, p1) = SglangProtocol::encode_utility(
        100,
        "flush_cache",
        &[OpaqueValue::F64(FLUSH_DEADLINE.as_secs_f64())],
    )
    .expect("enc f1")
    .expect("ctrl f1");
    let (f2, p2) = SglangProtocol::encode_utility(101, "flush_cache", &[OpaqueValue::F64(0.0)])
        .expect("enc f2")
        .expect("ctrl f2");
    send_message(&mut t.input_send, &eid, f1, Bytes::from(p1), Vec::new())
        .await
        .expect("send f1");
    send_message(&mut t.input_send, &eid, f2, Bytes::from(p2), Vec::new())
        .await
        .expect("send f2");
    let busy_msg = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("f2 recv")
        .expect("f2 ok")
        .into_vec();
    let (cid, ok, text) =
        utility_outcome(SglangProtocol::decode_batch(&busy_msg, &layout).expect("dec f2"));
    assert_eq!(
        (cid, ok, text.as_deref()),
        (
            101,
            false,
            Some("Another flush_cache is already in progress.")
        )
    );

    let (payload, aux) = clear_payload(&layout);
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        payload,
        aux,
    )
    .await
    .expect("send clear event");

    let mut saw_abort = false;
    let mut flush_reply_at = None;
    timeout(RECV_TIMEOUT, async {
        while !(saw_abort && flush_reply_at.is_some()) {
            let msg = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&msg, &layout).expect("dec");
            if b.utility.is_some() {
                let (cid, ok, text) = utility_outcome(b);
                assert_eq!((cid, ok, text), (100, true, None));
                flush_reply_at = Some(tokio::time::Instant::now());
            } else {
                let out = &b.outputs[0];
                assert_eq!(out.request_id.as_str(), rid);
                assert!(out.output_ids.is_empty());
                assert_eq!(out.prompt_tokens, expected_abort_prompt_tokens);
                assert_eq!(out.completion_tokens, 0);
                assert_eq!(out.finish_reason.as_deref(), Some("abort"));
                assert_eq!(out.finish_status, expected_abort_status);
                saw_abort = true;
            }
        }
    })
    .await
    .expect("waiting flush_cache and terminal abort must both arrive");

    let reply_at = flush_reply_at.expect("flush reply recorded");
    assert!(
        reply_at < flush_deadline,
        "waiting flush_cache must be answered when the rank empties, before its {}s deadline",
        FLUSH_DEADLINE.as_secs()
    );

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_waiting_flush_cache_completes_on_encoder_dispatch_error() {
    assert_waiting_flush_completes_when_cleared(
        338,
        "r-wait-dispatch-err",
        vec![1, 2, 3, 4],
        true,
        4,
        Some(503),
        |_| {
            let body = encode_msgpack(&EncoderDispatchErrorReq {
                rid: "r-wait-dispatch-err".into(),
                error_msg: "encoder unavailable".into(),
                error_code: 503,
            })
            .expect("encode dispatch error");
            (Bytes::from(body), Vec::new())
        },
    )
    .await;
}

#[tokio::test]
async fn sglang_waiting_flush_cache_completes_on_refused_add_for_live_id() {
    assert_waiting_flush_completes_when_cleared(
        339,
        "r-wait-refused-add",
        vec![1, 2, 3],
        false,
        0,
        Some(400),
        |layout| {
            let mut req = sg_request("r-wait-refused-add", vec![9, 10], Some(2));
            req.sampling_params.n = 2;
            let (body, aux) = SglangProtocol::encode_add(&SglangRequest::Generate(req), layout)
                .expect("encode refused add");
            (Bytes::from(body), aux)
        },
    )
    .await;
}

#[tokio::test]
async fn sglang_waiting_flush_cache_completes_on_rejected_unparsed_add_for_live_id() {
    assert_waiting_flush_completes_when_cleared(
        340,
        "r-wait-reject",
        vec![1, 2, 3],
        false,
        0,
        Some(400),
        |layout| {
            let (body, aux) = SglangProtocol::encode_add(
                &SglangRequest::Embed(TokenizedEmbeddingReqInput {
                    rid: "r-wait-reject".into(),
                    input_ids: vec![9, 10],
                    ..TokenizedEmbeddingReqInput::default()
                }),
                layout,
            )
            .expect("encode embed reject");
            (Bytes::from(body), aux)
        },
    )
    .await;
}

#[tokio::test]
async fn sglang_encoder_dispatch_error_ignores_text_only_and_reused_rid() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 341u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    // 5 tokens x 40ms leaves >= 3 tokens remaining even if two 900ms process freezes hit before
    // the notice arrives, while still completing quickly.
    let rank = spawn_rank(zmq::serve_until(
        sg_config(idx, 5, Duration::from_millis(40)),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let eid = t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

    // 1. Live text-only requests (need_wait_for_mm_inputs None and Some(false)) ignore the notice
    //    and finish normally.
    let mut text_false = sg_request("text-false", vec![5, 6], Some(5));
    text_false.need_wait_for_mm_inputs = Some(false);
    for req in [
        sg_request("text-none", vec![1, 2, 3], Some(5)),
        text_false,
        sg_request("sync-text", vec![9], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let mut counts = HashMap::<String, u32>::new();
    let mut finished = HashSet::<String>::new();
    let mut saw_sync = false;
    timeout(TIMEOUT, async {
        while !saw_sync {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            let o = &b.outputs[0];
            if o.request_id.as_str() == "sync-text" {
                saw_sync = true;
            } else {
                assert_ne!(o.finish_reason.as_deref(), Some("abort"));
                *counts.entry(o.request_id.as_str().to_string()).or_default() +=
                    o.output_ids.len() as u32;
                if o.finish_reason.is_some() {
                    finished.insert(o.request_id.as_str().to_string());
                }
            }
        }
    })
    .await
    .expect("sync-text timeout");

    for rid in ["text-none", "text-false"] {
        let notice = encode_msgpack(&EncoderDispatchErrorReq {
            rid: rid.into(),
            error_msg: "stale encode error".into(),
            error_code: 502,
        })
        .expect("enc notice");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(notice),
            Vec::new(),
        )
        .await
        .expect("send notice");
    }
    let (ff, fp) = SglangProtocol::encode_utility(70, "flush_cache", &[OpaqueValue::F64(0.0)])
        .expect("enc flush")
        .expect("ctrl");
    send_message(&mut t.input_send, &eid, ff, Bytes::from(fp), Vec::new())
        .await
        .expect("send flush");

    let mut saw_busy_flush = false;
    timeout(TIMEOUT, async {
        while !(saw_busy_flush && finished.len() == 2) {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            if b.utility.is_some() {
                let (cid, ok, _) = utility_outcome(b);
                assert_eq!((cid, ok), (70, false), "text-only requests must stay live");
                saw_busy_flush = true;
            } else {
                let o = &b.outputs[0];
                let rid = o.request_id.as_str().to_string();
                assert_ne!(
                    o.finish_reason.as_deref(),
                    Some("abort"),
                    "{rid} must not be aborted by EncoderDispatchErrorReq"
                );
                *counts.entry(rid.clone()).or_default() += o.output_ids.len() as u32;
                if let Some(reason) = o.finish_reason.as_deref() {
                    assert_eq!(reason, "length");
                    assert_eq!(counts[&rid], 5);
                    finished.insert(rid);
                }
            }
        }
    })
    .await
    .expect("text-only completion timeout");
    assert_eq!(
        finished,
        HashSet::from(["text-none".to_string(), "text-false".to_string()])
    );

    // 2. Cancelled MM request whose rid is reused by a text-only request: a delayed notice for
    //    that rid must not touch the replacement text-only request.
    for req in [
        sg_mm_request("reuse-rid", vec![10, 20], Some(5)),
        sg_request("sync-mm", vec![1], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    timeout(TIMEOUT, async {
        loop {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            if b.outputs[0].request_id.as_str() == "sync-mm" {
                break;
            }
        }
    })
    .await
    .expect("sync-mm timeout");

    let abort_p = SglangProtocol::encode_abort("reuse-rid").expect("enc abort");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::abort_frame(),
        Bytes::from(abort_p),
        Vec::new(),
    )
    .await
    .expect("send abort");
    timeout(TIMEOUT, async {
        loop {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            let o = &b.outputs[0];
            if o.request_id.as_str() == "reuse-rid" && o.finish_reason.as_deref() == Some("abort") {
                break;
            }
        }
    })
    .await
    .expect("abort reuse-rid timeout");

    for req in [
        sg_request("reuse-rid", vec![1, 2, 3], Some(5)),
        sg_request("sync-reuse", vec![1], Some(0)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let mut reuse_tokens = 0u32;
    let mut reuse_done = false;
    let mut saw_sync_reuse = false;
    timeout(TIMEOUT, async {
        while !saw_sync_reuse {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            let o = &b.outputs[0];
            if o.request_id.as_str() == "sync-reuse" {
                saw_sync_reuse = true;
            } else if o.request_id.as_str() == "reuse-rid" {
                assert_ne!(o.finish_reason.as_deref(), Some("abort"));
                reuse_tokens += o.output_ids.len() as u32;
                if o.finish_reason.is_some() {
                    reuse_done = true;
                }
            }
        }
    })
    .await
    .expect("sync-reuse timeout");

    let delayed_notice = encode_msgpack(&EncoderDispatchErrorReq {
        rid: "reuse-rid".into(),
        error_msg: "delayed encoder failure".into(),
        error_code: 503,
    })
    .expect("enc delayed");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(delayed_notice),
        Vec::new(),
    )
    .await
    .expect("send delayed");
    let (ff2, fp2) = SglangProtocol::encode_utility(71, "flush_cache", &[OpaqueValue::F64(0.0)])
        .expect("enc flush2")
        .expect("ctrl2");
    send_message(&mut t.input_send, &eid, ff2, Bytes::from(fp2), Vec::new())
        .await
        .expect("send flush2");

    let mut saw_busy_flush2 = false;
    timeout(TIMEOUT, async {
        while !(saw_busy_flush2 && reuse_done) {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            if b.utility.is_some() {
                let (cid, ok, _) = utility_outcome(b);
                assert_eq!(
                    (cid, ok),
                    (71, false),
                    "replacement text-only request must stay live after delayed notice"
                );
                saw_busy_flush2 = true;
            } else {
                let o = &b.outputs[0];
                assert_eq!(o.request_id.as_str(), "reuse-rid");
                assert_ne!(
                    o.finish_reason.as_deref(),
                    Some("abort"),
                    "replacement text-only request must not be aborted by delayed notice"
                );
                reuse_tokens += o.output_ids.len() as u32;
                if let Some(reason) = o.finish_reason.as_deref() {
                    assert_eq!(reason, "length");
                    reuse_done = true;
                }
            }
        }
    })
    .await
    .expect("replacement completion timeout");
    assert_eq!(reuse_tokens, 5);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

fn sg_realistic_config(
    start_index: u32,
    max_running: usize,
    kv_blocks: u64,
    decode_base_ms: f64,
    request_overhead_ms: f64,
) -> Arc<Config> {
    let mut cfg = (*sg_config(start_index, 2, Duration::ZERO)).clone();
    cfg.realistic = true;
    cfg.engine.block_size = 16;
    cfg.engine.kv_capacity_tokens = 16 * kv_blocks;
    cfg.engine.max_running = max_running;
    cfg.engine.max_batched_tokens = 256;
    cfg.engine.prefix_cache = true;
    cfg.engine.timing = mock_worker::engine::TimingModel::Linear {
        prefill_tps: 100_000.0,
        decode_base_ms,
        decode_per_req_ms: 0.0,
    };
    cfg.engine.request_overhead_ms = request_overhead_ms;
    Arc::new(cfg)
}

#[tokio::test]
async fn sglang_realistic_load_tail_prefix_cache_flush_cache_and_fault_route_refusal() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 360u32;
    let name = format!("zmq:{idx}");
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        sg_realistic_config(idx, 2, 64, 60.0, 0.0),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    assert_eq!(
        transport.engines[0].ready_response.kv_cache_size_tokens,
        Some(1024)
    );
    let eid = transport.engines[0].engine_id.clone();
    let client = SglangClient::new(transport);

    // Realistic SGLang ranks are oracle-only (not in fleet_engines, so /admin/fault/zmq:<idx>/* stays 404).
    assert!(
        mock_worker::engine::fleet_engines()
            .iter()
            .all(|e| e.name() != name),
        "realistic sglang rank must stay out of fleet_engines"
    );

    let shared_prompt: Vec<u32> = (1..=20).collect();

    // 1. First request (omitted max_new_tokens -> "stop" via output_tokens=2) warms 16-token block
    //    and reports exact token-unit KV load (2 active blocks = 32 / 1024).
    let mut s1 = client
        .submit(SglangRequest::Generate(sg_request(
            "real-warm",
            shared_prompt.clone(),
            None,
        )))
        .await
        .expect("submit warm");
    let mut outs1 = Vec::new();
    timeout(TIMEOUT, async {
        while let Some(item) = s1.next().await {
            outs1.push(item.expect("warm item"));
        }
    })
    .await
    .expect("warm completes");
    assert_eq!(outs1.len(), 2);
    assert_eq!(outs1[0].cached_tokens, 0);
    assert_eq!(outs1[0].finish_reason, None);
    assert_eq!(outs1[1].finish_reason.as_deref(), Some("stop"));
    assert_eq!(outs1[1].completion_tokens, 2);

    let load1 = client
        .engine_load(idx)
        .expect("realistic sglang reports decoded EngineLoad");
    assert_eq!((load1.num_running, load1.num_waiting), (0, 0));
    assert!((load1.kv_cache_usage - 32.0 / 1024.0).abs() < 1e-12);
    assert_eq!(load1.active_kv_usage, Some(0.0));

    // 2. Second request hits the cached 16-token prefix block.
    let mut s2 = client
        .submit(SglangRequest::Generate(sg_request(
            "real-hit",
            shared_prompt.clone(),
            Some(1),
        )))
        .await
        .expect("submit hit");
    let out2 = timeout(TIMEOUT, s2.next())
        .await
        .expect("hit timeout")
        .expect("hit item")
        .expect("hit ok");
    assert_eq!(out2.cached_tokens, 16);
    assert_eq!(out2.finish_reason.as_deref(), Some("length"));
    assert!(timeout(TIMEOUT, s2.next()).await.expect("eof").is_none());

    // 3. Idle flush_cache(0.0) clears the engine's prefix cache.
    let flush = client
        .call_utility(&eid, "flush_cache", vec![OpaqueValue::F64(0.0)], TIMEOUT)
        .await
        .expect("flush ok");
    let ok = flush
        .as_map()
        .expect("flush map")
        .iter()
        .find(|(k, _)| *k == OpaqueValue::from("success"))
        .and_then(|(_, v)| v.as_bool());
    assert_eq!(ok, Some(true));

    // 4. Third request with the same prompt now sees cached_tokens == 0.
    let mut s3 = client
        .submit(SglangRequest::Generate(sg_request(
            "real-cold",
            shared_prompt,
            Some(1),
        )))
        .await
        .expect("submit cold");
    let out3 = timeout(TIMEOUT, s3.next())
        .await
        .expect("cold timeout")
        .expect("cold item")
        .expect("cold ok");
    assert_eq!(out3.cached_tokens, 0);
    assert_eq!(out3.finish_reason.as_deref(), Some("length"));
    assert!(timeout(TIMEOUT, s3.next()).await.expect("eof3").is_none());

    stop_tx
        .send(())
        .expect("rank must still be running before shutdown");
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_realistic_request_overhead_delivers_per_pass_load() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 361u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    // decode_base_ms = 60ms (> 50ms refresh window), request_overhead_ms = 120ms.
    let rank = spawn_rank(zmq::serve_until(
        sg_realistic_config(idx, 1, 64, 60.0, 120.0),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let eid = t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

    let start = tokio::time::Instant::now();
    let (p, a) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("oh-a", (1..=14).collect(), Some(2))),
        &layout,
    )
    .expect("enc");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(p),
        a,
    )
    .await
    .expect("send");

    let m0 = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("p1 recv")
        .expect("p1 ok")
        .into_vec();
    let elapsed_first = start.elapsed();
    let m1 = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("p2 recv")
        .expect("p2 ok")
        .into_vec();
    assert!(
        elapsed_first >= Duration::from_millis(100),
        "request_overhead_ms=120 must delay first batch (got {elapsed_first:?})"
    );
    let b0 = SglangProtocol::decode_batch(&m0, &layout).expect("dec p1");
    let b1 = SglangProtocol::decode_batch(&m1, &layout).expect("dec p2");
    assert_eq!(b0.outputs.len(), 1);
    assert_eq!(b0.outputs[0].request_id.as_str(), "oh-a");
    assert_eq!(b0.outputs[0].finish_reason, None);
    let l0 = b0.load.expect("load p1");
    assert_eq!((l0.num_running, l0.num_waiting), (1, 0));
    assert!((l0.kv_cache_usage - 16.0 / 1024.0).abs() < 1e-12);

    assert_eq!(b1.outputs.len(), 1);
    assert_eq!(b1.outputs[0].request_id.as_str(), "oh-a");
    assert_eq!(b1.outputs[0].finish_reason.as_deref(), Some("length"));
    assert_eq!(b1.outputs[0].completion_tokens, 2);
    let l1 = b1.load.expect("load p2");
    assert_eq!((l1.num_running, l1.num_waiting), (1, 0));
    assert!((l1.kv_cache_usage - 16.0 / 1024.0).abs() < 1e-12);

    stop_tx
        .send(())
        .expect("rank must still be running before shutdown");
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn sglang_realistic_prefix_abort_dispatch_error_wakes_flush_and_embeddings_refused() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 362u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    // Slow decode (250ms) so prefix Abort and EncoderDispatchErrorReq hit live requests reliably.
    let rank = spawn_rank(zmq::serve_until(
        sg_realistic_config(idx, 1, 64, 250.0, 0.0),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut t = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs")
        .expect("hs ok");
    let eid = t.engines[0].engine_id.clone();
    let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

    // 1. Embeddings remain refused on realistic --zmq-wire sglang with status 400 and load tail.
    #[expect(
        clippy::field_reassign_with_default,
        reason = "avoid external crate struct literal in new test"
    )]
    let embed = {
        let mut req = TokenizedEmbeddingReqInput::default();
        req.rid = "emb-real".into();
        req.input_ids = vec![1, 2, 3];
        req
    };
    let (pe, ae) =
        SglangProtocol::encode_add(&SglangRequest::Embed(embed), &layout).expect("enc embed");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(pe),
        ae,
    )
    .await
    .expect("send embed");
    let me = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("embed recv")
        .expect("embed ok")
        .into_vec();
    let be = SglangProtocol::decode_batch(&me, &layout).expect("dec embed");
    assert!(be.utility.is_none());
    assert_eq!(be.outputs.len(), 1);
    assert_eq!(be.outputs[0].request_id.as_str(), "emb-real");
    assert_eq!(be.outputs[0].finish_reason.as_deref(), Some("abort"));
    assert_eq!(be.outputs[0].finish_status, Some(400));
    assert_eq!(
        be.outputs[0].finish_message.as_deref(),
        Some("embeddings are not served yet on --zmq-wire sglang")
    );
    let le = be.load.expect("realistic rejection carries load tail");
    assert_eq!((le.num_running, le.num_waiting), (0, 0));

    // 1b. Profiler control methods stay refused with exact realistic wording.
    for (call_id, method) in [(12i64, "start_profile"), (13i64, "stop_profile")] {
        let (pf, pp) = SglangProtocol::encode_utility(call_id, method, &[])
            .expect("enc prof")
            .expect("ctrl prof");
        send_message(&mut t.input_send, &eid, pf, Bytes::from(pp), Vec::new())
            .await
            .expect("send prof");
        let mp = timeout(TIMEOUT, t.output_socket.recv())
            .await
            .expect("prof recv")
            .expect("prof ok")
            .into_vec();
        let bp = SglangProtocol::decode_batch(&mp, &layout).expect("dec prof");
        assert!(bp.outputs.is_empty());
        assert!(bp.load.is_none());
        let (cid, ok, msg) = utility_outcome(bp);
        assert_eq!(
            (cid, ok, msg.as_deref()),
            (
                call_id,
                false,
                Some(format!("{method} is not served on --zmq-wire sglang").as_str())
            )
        );
    }

    // 2. Warm a 16-token prefix block, then submit a long MM request + waiting flush_cache(5.0).
    let shared_prompt: Vec<u32> = (1..=20).collect();
    let (pw, aw) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("warm-mm", shared_prompt.clone(), Some(1))),
        &layout,
    )
    .expect("enc warm");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(pw),
        aw,
    )
    .await
    .expect("send warm");
    let mw = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("warm recv")
        .expect("warm ok")
        .into_vec();
    let bw = SglangProtocol::decode_batch(&mw, &layout).expect("dec warm");
    assert_eq!(bw.outputs[0].request_id.as_str(), "warm-mm");
    assert_eq!(bw.outputs[0].cached_tokens, 0);

    let (pm, am) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_mm_request("mm-live", vec![50, 51, 52], Some(40))),
        &layout,
    )
    .expect("enc mm");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(pm),
        am,
    )
    .await
    .expect("send mm");
    // Wait for first token so mm-live is running in Engine, then park flush_cache(5.0).
    let mf1 = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("mm first tok")
        .expect("mm ok")
        .into_vec();
    let bf1 = SglangProtocol::decode_batch(&mf1, &layout).expect("dec mm1");
    assert_eq!(bf1.outputs[0].request_id.as_str(), "mm-live");
    assert_eq!(bf1.outputs[0].finish_reason, None);

    let (ff, fp) = SglangProtocol::encode_utility(11, "flush_cache", &[OpaqueValue::F64(5.0)])
        .expect("enc flush")
        .expect("ctrl flush");
    send_message(&mut t.input_send, &eid, ff, Bytes::from(fp), Vec::new())
        .await
        .expect("send flush");

    // EncoderDispatchErrorReq cancels mm-live in Engine, emits terminal abort with load tail,
    // and wakes the waiting flush_cache which resets Engine's prefix cache.
    let err_bytes = encode_msgpack(&(
        ENCODER_DISPATCH_ERROR_REQ_TAG,
        "mm-live",
        Option::<String>::None,
        "encoder timeout",
        502u16,
    ))
    .expect("enc dispatch err");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(err_bytes),
        Vec::new(),
    )
    .await
    .expect("send dispatch err");

    let mut saw_abort = false;
    let mut saw_flush = false;
    timeout(TIMEOUT, async {
        while !(saw_abort && saw_flush) {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            if b.utility.is_some() {
                assert!(b.outputs.is_empty());
                let (cid, ok, _) = utility_outcome(b);
                assert_eq!((cid, ok), (11, true));
                assert!(!saw_flush, "duplicate flush reply");
                saw_flush = true;
            } else {
                assert_eq!(b.outputs.len(), 1);
                let o = &b.outputs[0];
                match (o.request_id.as_str(), o.finish_reason.as_deref()) {
                    ("mm-live", None) => {}
                    ("mm-live", Some("abort")) => {
                        assert!(!saw_abort, "duplicate abort for mm-live");
                        assert_eq!(o.finish_status, Some(502));
                        assert_eq!(o.finish_message.as_deref(), Some("encoder timeout"));
                        assert_eq!(o.prompt_tokens, 3);
                        assert_eq!(o.completion_tokens, 0);
                        assert!(o.output_ids.is_empty());
                        assert!(b.load.is_some());
                        saw_abort = true;
                    }
                    (rid, reason) => panic!("unexpected row (rid={rid}, reason={reason:?})"),
                }
            }
        }
    })
    .await
    .expect("dispatch error aborts mm-live and wakes flush_cache");

    // Confirm flush_cache cleared Engine's prefix cache: shared_prompt now reports cached_tokens == 0.
    let (pc, ac) = SglangProtocol::encode_add(
        &SglangRequest::Generate(sg_request("after-flush", shared_prompt, Some(1))),
        &layout,
    )
    .expect("enc cold");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::add_frame(),
        Bytes::from(pc),
        ac,
    )
    .await
    .expect("send cold");
    let mc = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("cold recv")
        .expect("cold ok")
        .into_vec();
    let bc = SglangProtocol::decode_batch(&mc, &layout).expect("dec cold");
    assert_eq!(bc.outputs[0].request_id.as_str(), "after-flush");
    assert_eq!(bc.outputs[0].cached_tokens, 0);

    // 3. Prefix 0x01 Abort cancels a running request in Engine so a queued waiter runs immediately.
    for req in [
        sg_request("pfx-1", vec![60, 61, 62], Some(40)),
        sg_request("waiter-after-abort", vec![70, 71, 72], Some(1)),
    ] {
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
        send_message(
            &mut t.input_send,
            &eid,
            SglangProtocol::add_frame(),
            Bytes::from(p),
            a,
        )
        .await
        .expect("send");
    }
    let mp1 = timeout(TIMEOUT, t.output_socket.recv())
        .await
        .expect("pfx-1 tok")
        .expect("pfx-1 ok")
        .into_vec();
    assert_eq!(
        SglangProtocol::decode_batch(&mp1, &layout)
            .expect("dec pfx1")
            .outputs[0]
            .request_id
            .as_str(),
        "pfx-1"
    );
    let abort_p = SglangProtocol::encode_abort("pfx-").expect("enc abort");
    send_message(
        &mut t.input_send,
        &eid,
        SglangProtocol::abort_frame(),
        Bytes::from(abort_p),
        Vec::new(),
    )
    .await
    .expect("send abort");

    let mut saw_pfx_abort = false;
    let mut saw_waiter_done = false;
    timeout(TIMEOUT, async {
        while !(saw_pfx_abort && saw_waiter_done) {
            let m = t.output_socket.recv().await.expect("recv").into_vec();
            let b = SglangProtocol::decode_batch(&m, &layout).expect("dec");
            assert!(b.utility.is_none());
            for o in &b.outputs {
                match (o.request_id.as_str(), o.finish_reason.as_deref()) {
                    ("pfx-1", None) => {}
                    ("pfx-1", Some("abort")) => {
                        assert!(!saw_pfx_abort, "duplicate abort for pfx-1");
                        assert_eq!(o.finish_status, None);
                        assert!(o.output_ids.is_empty());
                        assert!(b.load.is_some());
                        saw_pfx_abort = true;
                    }
                    ("waiter-after-abort", Some("length")) => {
                        assert!(!saw_waiter_done, "duplicate finish for waiter-after-abort");
                        saw_waiter_done = true;
                    }
                    (rid, reason) => panic!("unexpected row (rid={rid}, reason={reason:?})"),
                }
            }
        }
    })
    .await
    .expect("prefix abort frees slot for queued waiter");

    stop_tx
        .send(())
        .expect("rank must still be running before shutdown");
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

use std::{future::Future, sync::Arc, time::Duration};

use bytes::Bytes;
use engine_zmq_adapter::{EosTokenIds, ZmqEngineClient};
use engine_zmq_client::{
    codec::{dtype::ModelDtype, encode_msgpack, OpaqueValue},
    connect_handshake,
    protocol::{
        sglang::{
            output::BATCH_TOKEN_ID_SLIM_OUTPUT_TAG,
            request::{
                EncoderDispatchErrorReq, RequestMeta, SglangRequest, SglangRequestType,
                TokenizedEmbeddingReqInput, TokenizedGenerateReqInput,
                ENCODER_DISPATCH_ERROR_REQ_TAG, TOKENIZED_EMBEDDING_REQ_INPUT_TAG,
                TOKENIZED_GENERATE_REQ_INPUT_TAG,
            },
            sampling::SamplingParams as SglangSamplingParams,
            SglangLayout, SglangProtocol,
        },
        EngineProtocol,
    },
    transport::{send_message, ConnectedTransport},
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
    assert_eq!(bad_n_out.prompt_tokens, 2);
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
        while !(abort_1 && abort_10 && r2_tokens_after_both_aborts > 0) {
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
    assert_eq!(bad_b.outputs[0].prompt_tokens, 2);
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
    assert_eq!(late_out.prompt_tokens, 2);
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

    let mut cfg_real = (*sg_config(324, 1, Duration::ZERO)).clone();
    cfg_real.realistic = true;
    check_refused("realistic", cfg_real, 324, None).await;

    let mut cfg_lock = (*sg_config(325, 1, Duration::ZERO)).clone();
    cfg_lock.zmq_lockstep = true;
    check_refused("lockstep", cfg_lock, 325, None).await;

    let mut cfg_step = (*sg_config(326, 1, Duration::ZERO)).clone();
    cfg_step.zmq_step_ms = 5;
    check_refused("step-ms", cfg_step, 326, None).await;

    let mut cfg_role = (*sg_config(327, 1, Duration::ZERO)).clone();
    cfg_role.role = Some(Role::Prefill);
    check_refused("role-prefill", cfg_role, 327, None).await;
}

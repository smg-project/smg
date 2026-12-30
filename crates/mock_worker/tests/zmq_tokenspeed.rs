use std::{future::Future, sync::Arc, time::Duration};

use bytes::Bytes;
use engine_zmq_adapter::{to_tokenspeed_response, EosTokenIds, ZmqEngineClient};
use engine_zmq_client::{
    codec::dtype::ModelDtype,
    connect_handshake,
    protocol::{
        tokenspeed::{
            output::{SlimOutputLayout, BATCH_TOKEN_ID_OUT_SLIM_TAG},
            request::{TokenSpeedRequestType, TokenizedGenerateReqInput},
            sampling::SamplingParams as TokenSpeedSamplingParams,
            TokenSpeedProtocol,
        },
        vllm::{
            output::EngineCoreFinishReason, request::EngineCoreRequest,
            sampling::EngineCoreSamplingParams,
        },
        EngineProtocol,
    },
    transport::{send_message, ConnectedTransport},
    EngineCoreClient, EngineId, Error, TokenSpeedClient, ENGINE_CORE_DEAD_SENTINEL,
};
use futures::StreamExt;
use mock_worker::{
    config::{Config, ZmqWire},
    engine::EngineParams,
    kv_zmq, zmq,
};
use smg_grpc_client::tokenspeed_proto::{self as ts, generate_response::Response as TsResp};
use tempfile::TempDir;
use tokio::{sync::oneshot, task::JoinHandle, time::timeout};
use zeromq::{RouterSocket, Socket, SocketRecv, SocketSend, ZmqMessage};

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

fn ts_config(start_index: u32, output_tokens: u32, gen_delay: Duration) -> Arc<Config> {
    Arc::new(Config {
        zmq_wire: ZmqWire::TokenSpeed,
        zmq_count: 1,
        zmq_start_index: start_index,
        context_length: 4096,
        output_tokens,
        gen_delay,
        model_id: "mock-ts".into(),
        engine: EngineParams {
            block_size: 64,
            kv_capacity_tokens: 64 * 128,
            ..EngineParams::default()
        },
        ..Config::default()
    })
}

fn ts_request(
    rid: &str,
    input_ids: Vec<u32>,
    max_new_tokens: Option<u32>,
) -> TokenizedGenerateReqInput {
    let mut sampling_params = TokenSpeedSamplingParams {
        max_new_tokens,
        ..TokenSpeedSamplingParams::default()
    };
    sampling_params.normalize();
    TokenizedGenerateReqInput {
        rid: rid.into(),
        input_ids,
        sampling_params,
        stream: true,
        ..TokenizedGenerateReqInput::default()
    }
}

#[tokio::test]
async fn tokenspeed_single_request_streams_tokens_cumulative_counts_and_no_load() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 258u32; // 0x0102 -> LE bytes [0x02, 0x01]
    let mut cfg = (*ts_config(index, 3, Duration::ZERO)).clone();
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
    assert_eq!(&*engine.engine_id, &258u16.to_le_bytes());
    assert_eq!(engine.engine_id.engine_index(), Some(index));
    let ready = &engine.ready_response;
    assert_eq!(ready.vllm_version, "tokenspeed-0.1.1");
    assert_eq!(ready.dtype, ModelDtype::BFloat16);
    assert_eq!(ready.block_size, 64);
    assert_eq!(ready.max_model_len, 4096);
    assert_eq!(ready.num_gpu_blocks, 128);
    assert_eq!(ready.kv_cache_size_tokens, Some(64 * 128));
    assert_eq!(ready.data_parallel_rank, 0);
    assert_eq!(ready.data_parallel_size, 1);
    assert!(ready.positional_layouts.is_empty());
    assert!(ready.request_types.is_empty());

    let client = TokenSpeedClient::new(transport);
    let mut stream = client
        .submit(ts_request("r1", vec![1, 2, 3, 4, 5], None))
        .await
        .expect("submit");
    let mut tokens = Vec::new();
    let mut completions = Vec::new();
    let mut finish = None;
    timeout(TIMEOUT, async {
        while let Some(item) = stream.next().await {
            let out = item.expect("output ok");
            assert_eq!(out.request_id.as_str(), "r1");
            assert_eq!(out.prompt_tokens, 5);
            assert_eq!(out.cached_tokens, 0);
            assert!(out.output_logprobs_val.is_empty());
            assert!(out.output_logprobs_idx.is_empty());
            tokens.extend(out.output_ids);
            completions.push(out.completion_tokens);
            if let Some(reason) = out.finish_reason {
                finish = Some(reason);
                break;
            }
        }
    })
    .await
    .expect("stream timeout");
    assert_eq!(tokens, vec![777, 888, 102]);
    assert_eq!(completions, vec![1, 2, 3, 3]);
    assert_eq!(finish.as_deref(), Some("stop"));
    assert_eq!(client.engine_load(index), None);

    // n != 1 terminates with "abort" matching TokenSpeed v0.1.1 _finalize_generate_request.
    let mut bad_n = ts_request("r-bad-n", vec![1, 2], Some(2));
    bad_n.sampling_params.n = 2;
    let mut bad_stream = client.submit(bad_n).await.expect("submit n=2");
    let terminal = timeout(TIMEOUT, bad_stream.next())
        .await
        .expect("n=2 timeout")
        .expect("n=2 item")
        .expect("n=2 ok");
    assert!(terminal.output_ids.is_empty());
    assert_eq!(terminal.finish_reason.as_deref(), Some("abort"));

    let counts = zmq::rank_output_counts(&format!("zmq:{index}")).expect("counts registered");
    assert_eq!(counts.read(), (5, 5));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop timeout")
        .expect("rank join");

    // Verify batch-level engine_index == 258 on a raw decode (TokenSpeedOutput omits it).
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let rank2 = spawn_rank(zmq::serve_until(
        ts_config(index, 1, Duration::ZERO),
        hs2.clone(),
        index,
        async move {
            let _ = stop2_rx.await;
        },
    ));
    let mut raw_t = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("raw handshake timeout")
        .expect("raw handshake ok");
    let engine_id = raw_t.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();
    let (payload, aux) =
        TokenSpeedProtocol::encode_add(&ts_request("idx-check", vec![1], Some(0)), &layout)
            .expect("encode add");
    send_message(
        &mut raw_t.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(payload),
        aux,
    )
    .await
    .expect("send idx-check");
    let msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("idx-check recv timeout")
        .expect("idx-check recv ok")
        .into_vec();
    let decoded = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode idx-check");
    assert_eq!(decoded.engine_index, index);
    let _ = stop2_tx.send(());
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 stop")
        .expect("rank2 join");
}

#[tokio::test]
async fn tokenspeed_two_concurrent_requests_interleave_and_finish_independently() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 259u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 4, Duration::from_millis(10)),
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
    let client = TokenSpeedClient::new(transport);

    let sa = client
        .submit(ts_request("req-a", vec![1, 2, 3], Some(4)))
        .await
        .expect("submit a");
    let sb = client
        .submit(ts_request(
            "req-b",
            vec![10, 20, 30, 40, 50, 60, 70],
            Some(3),
        ))
        .await
        .expect("submit b");

    let drain = |mut s: engine_zmq_client::TokenSpeedStream,
                 want_id: &'static str,
                 want_pt: u32| async move {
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
    assert_eq!(counts_a, vec![1, 2, 3, 4, 4]);
    assert_eq!(fin_a.as_deref(), Some("stop"));
    assert_eq!(ids_b, vec![100, 101, 102]);
    assert_eq!(counts_b, vec![1, 2, 3, 3]);
    assert_eq!(fin_b.as_deref(), Some("stop"));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_abort_ends_request_silently_with_no_further_output() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 260u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 5, Duration::from_secs(60)),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let send_add = |req: &TokenizedGenerateReqInput| {
        let (payload, aux) = TokenSpeedProtocol::encode_add(req, &layout).expect("encode add");
        (TokenSpeedProtocol::add_frame(), Bytes::from(payload), aux)
    };
    let (ty, payload, aux) = send_add(&ts_request("slow", vec![1, 2], Some(5)));
    send_message(&mut transport.input_send, &engine_id, ty, payload, aux)
        .await
        .expect("send slow");
    // A zero-token probe finishes without sleeping, proving `slow` was read and admitted.
    let (ty, payload, aux) = send_add(&ts_request("sync-1", vec![9], Some(0)));
    send_message(&mut transport.input_send, &engine_id, ty, payload, aux)
        .await
        .expect("send sync-1");

    let msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("sync-1 recv timeout")
        .expect("sync-1 recv ok")
        .into_vec();
    assert_eq!(msg.len(), 1);
    let raw: rmpv::Value = rmp_serde::from_slice(&msg[0]).expect("raw msgpack");
    let arr = raw.as_array().expect("positional array");
    assert_eq!(
        arr.len(),
        14,
        "base BatchTokenIDOutSlim must carry 14 slots"
    );
    assert_eq!(arr[0].as_str(), Some(BATCH_TOKEN_ID_OUT_SLIM_TAG));
    let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode sync-1");
    assert_eq!(batch.engine_index, index);
    assert_eq!(batch.outputs.len(), 1);
    assert_eq!(batch.outputs[0].request_id.as_str(), "sync-1");
    assert_eq!(batch.outputs[0].finish_reason.as_deref(), Some("stop"));
    assert_eq!(batch.load, None);

    // Send an unsupported 0x02 Control frame too: v0.1.1 drops it without closing the rank.
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedRequestType::Control.to_frame(),
        Bytes::from_static(&[0x90]),
        Vec::new(),
    )
    .await
    .expect("send control");

    let abort_payload = TokenSpeedProtocol::encode_abort("slow").expect("encode abort");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::abort_frame(),
        Bytes::from(abort_payload),
        Vec::new(),
    )
    .await
    .expect("send abort");

    let (ty, payload, aux) = send_add(&ts_request("sync-2", vec![9], Some(0)));
    send_message(&mut transport.input_send, &engine_id, ty, payload, aux)
        .await
        .expect("send sync-2");

    let msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("sync-2 recv timeout")
        .expect("sync-2 recv ok")
        .into_vec();
    let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode sync-2");
    assert_eq!(batch.outputs.len(), 1);
    assert_eq!(
        batch.outputs[0].request_id.as_str(),
        "sync-2",
        "aborted request must emit no output before sync-2"
    );
    assert_eq!(batch.outputs[0].finish_reason.as_deref(), Some("stop"));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_engine_dead_sends_sentinel_and_fails_inflight() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 261u32;
    let rank = spawn_rank(zmq::serve(
        ts_config(index, 5, Duration::from_secs(60)),
        hs.clone(),
        index,
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let client = TokenSpeedClient::new(transport);

    let mut inflight = client
        .submit(ts_request("inflight", vec![1, 2], Some(5)))
        .await
        .expect("submit inflight");
    let mut sync = client
        .submit(ts_request("sync", vec![3], Some(0)))
        .await
        .expect("submit sync");
    let done = timeout(TIMEOUT, sync.next())
        .await
        .expect("sync timeout")
        .expect("sync item")
        .expect("sync ok");
    assert_eq!(done.finish_reason.as_deref(), Some("stop"));

    assert!(zmq::send_engine_dead(&format!("zmq:{index}")));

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

    timeout(TIMEOUT, rank)
        .await
        .expect("rank exit")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_clean_shutdown_drains_inflight_request() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 262u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 3, Duration::from_millis(100)),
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
    let client = TokenSpeedClient::new(transport);

    let mut stream = client
        .submit(ts_request("drain-me", vec![1, 2, 3], Some(3)))
        .await
        .expect("submit");
    let first = timeout(TIMEOUT, stream.next())
        .await
        .expect("first token timeout")
        .expect("first item")
        .expect("first ok");
    assert_eq!(first.output_ids, vec![100]);
    assert_eq!(first.completion_tokens, 1);

    let _ = stop_tx.send(());

    let mut tokens = first.output_ids;
    let mut finish = None;
    timeout(TIMEOUT, async {
        while let Some(item) = stream.next().await {
            let out = item.expect("drained output ok");
            tokens.extend(out.output_ids);
            if let Some(reason) = out.finish_reason {
                finish = Some(reason);
                break;
            }
        }
    })
    .await
    .expect("drain timeout");
    assert_eq!(tokens, vec![100, 101, 102]);
    assert_eq!(finish.as_deref(), Some("stop"));

    timeout(TIMEOUT, rank)
        .await
        .expect("rank exit")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_adapter_generates_chunks_complete_and_no_load() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 263u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 3, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let runtime = "tokenspeed".parse().expect("RuntimeType::TokenSpeed");
    let client = timeout(
        TIMEOUT,
        ZmqEngineClient::connect(
            &hs,
            &inp,
            &out,
            1,
            "mock-ts".into(),
            EosTokenIds::default(),
            runtime,
            TIMEOUT,
        ),
    )
    .await
    .expect("adapter connect timeout")
    .expect("adapter connect ok");
    assert_eq!(client.runtime().as_str(), "tokenspeed");

    let req = ts::GenerateRequest {
        request_id: "adapter-1".into(),
        tokenized: Some(ts::TokenizedInput {
            input_ids: vec![10, 20, 30, 40],
            original_text: String::new(),
        }),
        sampling_params: Some(ts::SamplingParams {
            max_new_tokens: Some(3),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };
    let mut stream = client
        .generate_tokenspeed(req)
        .await
        .expect("generate_tokenspeed");
    let mut chunk_counts = Vec::new();
    let mut complete = None;
    timeout(TIMEOUT, async {
        while let Some(item) = stream.next().await {
            let resp = to_tokenspeed_response("adapter-1", item.expect("adapter item"));
            match resp.response.expect("response variant") {
                TsResp::Chunk(c) => {
                    assert_eq!(c.prompt_tokens, 4);
                    assert_eq!(c.cached_tokens, 0);
                    chunk_counts.push((c.token_ids, c.completion_tokens));
                }
                TsResp::Complete(c) => {
                    complete = Some(c);
                    break;
                }
            }
        }
    })
    .await
    .expect("adapter stream timeout");

    assert_eq!(
        chunk_counts,
        vec![(vec![100], 1), (vec![101], 2), (vec![102], 3)]
    );
    let complete = complete.expect("complete frame");
    assert_eq!(complete.output_ids, vec![100, 101, 102]);
    assert_eq!(complete.finish_reason, "stop");
    assert_eq!(complete.prompt_tokens, 4);
    assert_eq!(complete.completion_tokens, 3);
    assert_eq!(complete.cached_tokens, 0);
    assert_eq!(client.engine_load(index), None);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn default_zmq_wire_still_answers_vllm_client() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 264u32;
    let cfg = Arc::new(Config {
        context_length: 4096,
        output_tokens: 2,
        ..Config::default()
    });
    assert_eq!(cfg.zmq_wire, ZmqWire::Vllm);
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(cfg, hs.clone(), index, async move {
        let _ = stop_rx.await;
    }));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("vllm handshake timeout")
        .expect("vllm handshake ok");
    let client = EngineCoreClient::new(transport);
    let req = EngineCoreRequest {
        request_id: "vllm-default".into(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        sampling_params: Some(EngineCoreSamplingParams {
            max_tokens: 2,
            ..EngineCoreSamplingParams::default()
        }),
        ..EngineCoreRequest::default()
    };
    let mut stream = client.submit(req).await.expect("vllm submit");
    let mut tokens = Vec::new();
    let mut finish = None;
    timeout(TIMEOUT, async {
        while let Some(item) = stream.next().await {
            let out = item.expect("vllm output");
            tokens.extend(out.new_token_ids);
            if let Some(reason) = out.finish_reason {
                finish = Some(reason);
                break;
            }
        }
    })
    .await
    .expect("vllm stream timeout");
    assert_eq!(tokens, vec![100, 101]);
    assert_eq!(finish, Some(EngineCoreFinishReason::Stop));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_abort_drops_already_queued_outputs() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 265u32;
    let asked = 20_000u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, asked, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (payload, aux) =
        TokenSpeedProtocol::encode_add(&ts_request("flood", vec![1, 2], Some(asked)), &layout)
            .expect("encode flood");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(payload),
        aux,
    )
    .await
    .expect("send flood");

    let first_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("first flood frame timeout")
        .expect("first flood frame ok")
        .into_vec();
    let first = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode first");
    assert_eq!(first.engine_index, index);
    assert_eq!(first.outputs[0].request_id.as_str(), "flood");
    assert_eq!(first.outputs[0].finish_reason, None);
    let mut flood_tokens = first.outputs[0].output_ids.len() as u32;
    let mut flood_finish = None;

    let abort_payload = TokenSpeedProtocol::encode_abort("flood").expect("encode abort");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::abort_frame(),
        Bytes::from(abort_payload),
        Vec::new(),
    )
    .await
    .expect("send abort");
    // A rejected n=2 Add writes directly to output ahead of out_rx, fencing the abort point.
    let mut fence = ts_request("fence", vec![1], Some(1));
    fence.sampling_params.n = 2;
    let (fence_payload, fence_aux) =
        TokenSpeedProtocol::encode_add(&fence, &layout).expect("encode fence");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(fence_payload),
        fence_aux,
    )
    .await
    .expect("send fence");
    let (after_payload, after_aux) =
        TokenSpeedProtocol::encode_add(&ts_request("after", vec![9], Some(0)), &layout)
            .expect("encode after");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(after_payload),
        after_aux,
    )
    .await
    .expect("send after");

    let mut saw_fence = false;
    let mut flood_after_fence = 0u32;
    timeout(TIMEOUT, async {
        loop {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv ok")
                .into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode batch");
            for item in batch.outputs {
                match item.request_id.as_str() {
                    "flood" => {
                        flood_tokens += item.output_ids.len() as u32;
                        if saw_fence {
                            flood_after_fence += 1;
                        }
                        if item.finish_reason.is_some() {
                            flood_finish = item.finish_reason;
                        }
                    }
                    "fence" => saw_fence = true,
                    "after" if item.finish_reason.as_deref() == Some("stop") => return,
                    _ => {}
                }
            }
        }
    })
    .await
    .expect("after finish timeout");

    assert!(saw_fence, "fence must arrive ahead of after");
    assert_eq!(
        flood_after_fence, 0,
        "abort must drop queued outputs in out_rx after fence"
    );
    assert_eq!(flood_finish, None, "aborted request must never finish");
    assert!(
        flood_tokens < asked,
        "abort must stop generation: delivered {flood_tokens} of {asked}"
    );

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_late_add_after_shutdown_returns_abort_while_inflight_drains() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 266u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let (taken_tx, taken_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 1, Duration::from_secs(3)),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
            let _ = taken_tx.send(());
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let client = TokenSpeedClient::new(transport);

    let mut inflight = client
        .submit(ts_request("inflight", vec![1, 2, 3], Some(1)))
        .await
        .expect("submit inflight");
    let mut sync = client
        .submit(ts_request("sync", vec![4], Some(0)))
        .await
        .expect("submit sync");
    let sync_done = timeout(TIMEOUT, sync.next())
        .await
        .expect("sync timeout")
        .expect("sync item")
        .expect("sync ok");
    assert_eq!(sync_done.finish_reason.as_deref(), Some("stop"));

    let _ = stop_tx.send(());
    timeout(TIMEOUT, taken_rx)
        .await
        .expect("shutdown taken timeout")
        .expect("shutdown taken");

    let mut late = client
        .submit(ts_request("late", vec![5, 6], Some(2)))
        .await
        .expect("submit late");
    let late_out = timeout(TIMEOUT, late.next())
        .await
        .expect("late timeout")
        .expect("late item")
        .expect("late ok");
    assert!(
        late_out.output_ids.is_empty(),
        "late add must emit no tokens"
    );
    assert_eq!(late_out.finish_reason.as_deref(), Some("abort"));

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
    .expect("inflight drain timeout");
    assert_eq!(tokens, vec![100]);
    assert_eq!(finish.as_deref(), Some("stop"));

    timeout(TIMEOUT, rank)
        .await
        .expect("rank exit")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_engine_dead_emits_exact_raw_sentinel_frame() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 267u32;
    let rank = spawn_rank(zmq::serve(
        ts_config(index, 5, Duration::from_secs(60)),
        hs.clone(),
        index,
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    for req in [
        ts_request("slow", vec![1, 2], Some(5)),
        ts_request("sync", vec![3], Some(0)),
    ] {
        let (payload, aux) = TokenSpeedProtocol::encode_add(&req, &layout).expect("encode add");
        send_message(
            &mut transport.input_send,
            &engine_id,
            TokenSpeedProtocol::add_frame(),
            Bytes::from(payload),
            aux,
        )
        .await
        .expect("send add");
    }
    let sync_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("sync recv timeout")
        .expect("sync recv ok")
        .into_vec();
    let sync_batch = TokenSpeedProtocol::decode_batch(&sync_msg, &layout).expect("decode sync");
    assert_eq!(sync_batch.outputs[0].request_id.as_str(), "sync");

    assert!(zmq::send_engine_dead(&format!("zmq:{index}")));

    let dead_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("dead frame recv timeout")
        .expect("dead frame recv ok")
        .into_vec();
    assert_eq!(dead_msg.len(), 1, "dead sentinel must be a single frame");
    assert_eq!(dead_msg[0].as_ref(), ENGINE_CORE_DEAD_SENTINEL);

    timeout(TIMEOUT, rank)
        .await
        .expect("rank exit")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_duplicate_live_rid_supersedes_old_request_and_drops_stale_outputs() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 268u32;
    let asked = 20_000u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, asked, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (p1, a1) =
        TokenSpeedProtocol::encode_add(&ts_request("dup", vec![1, 2], Some(asked)), &layout)
            .expect("encode dup1");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(p1),
        a1,
    )
    .await
    .expect("send dup1");

    let first_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("first dup frame timeout")
        .expect("first dup frame ok")
        .into_vec();
    let first = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode first dup");
    assert_eq!(first.outputs[0].prompt_tokens, 2);
    assert_eq!(first.outputs[0].finish_reason, None);
    let mut old_tokens = first.outputs[0].output_ids.len() as u32;
    let mut old_finish = None;

    let (p2, a2) = TokenSpeedProtocol::encode_add(
        &ts_request("dup", vec![10, 20, 30, 40, 50], Some(2)),
        &layout,
    )
    .expect("encode dup2");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(p2),
        a2,
    )
    .await
    .expect("send dup2");
    let mut fence = ts_request("fence", vec![1], Some(1));
    fence.sampling_params.n = 2;
    let (pf, af) = TokenSpeedProtocol::encode_add(&fence, &layout).expect("encode fence");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pf),
        af,
    )
    .await
    .expect("send fence");

    let mut saw_fence = false;
    let mut new_done = false;
    let mut past_marker = false;
    let mut stale_after_marker = 0u32;
    let mut new_tokens = Vec::new();
    let mut new_completions = Vec::new();
    timeout(TIMEOUT, async {
        while !(saw_fence && new_done) {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv dup")
                .into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode dup");
            for item in batch.outputs {
                if item.request_id.as_str() == "fence" {
                    saw_fence = true;
                    past_marker = true;
                    continue;
                }
                assert_eq!(item.request_id.as_str(), "dup");
                if item.prompt_tokens == 2 {
                    old_tokens += item.output_ids.len() as u32;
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
                    new_completions.push(item.completion_tokens);
                    if item.finish_reason.as_deref() == Some("stop") {
                        new_done = true;
                    }
                }
            }
        }
    })
    .await
    .expect("new dup finish timeout");

    assert!(saw_fence, "fence must arrive");
    assert!(new_done, "replacement request must complete");
    assert_eq!(
        stale_after_marker, 0,
        "stale queued batches must be dropped"
    );
    assert_eq!(old_finish, None, "superseded request must never finish");
    assert!(old_tokens < asked, "superseded request must stop early");
    assert_eq!(new_tokens, vec![100, 101]);
    assert_eq!(new_completions, vec![1, 2, 2]);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_rejected_duplicate_add_invalidates_prior_live_request() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 269u32;
    let asked = 20_000u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, asked, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (p1, a1) =
        TokenSpeedProtocol::encode_add(&ts_request("dup", vec![1, 2], Some(asked)), &layout)
            .expect("encode dup1");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(p1),
        a1,
    )
    .await
    .expect("send dup1");

    let first_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("first frame timeout")
        .expect("first frame ok")
        .into_vec();
    let first = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode first");
    assert_eq!(first.outputs[0].request_id.as_str(), "dup");

    let mut bad_dup = ts_request("dup", vec![1, 2, 3], Some(2));
    bad_dup.sampling_params.n = 2;
    let (p2, a2) = TokenSpeedProtocol::encode_add(&bad_dup, &layout).expect("encode bad dup");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(p2),
        a2,
    )
    .await
    .expect("send bad dup");

    let (pa, aa) = TokenSpeedProtocol::encode_add(&ts_request("after", vec![9], Some(0)), &layout)
        .expect("encode after");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pa),
        aa,
    )
    .await
    .expect("send after");

    let mut saw_abort = false;
    let mut after_abort_frames = 0u32;
    timeout(TIMEOUT, async {
        loop {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv ok")
                .into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode batch");
            for item in batch.outputs {
                if item.request_id.as_str() == "dup" {
                    if saw_abort {
                        after_abort_frames += 1;
                    } else if item.finish_reason.as_deref() == Some("abort") {
                        saw_abort = true;
                    }
                } else if item.request_id.as_str() == "after"
                    && item.finish_reason.as_deref() == Some("stop")
                {
                    return;
                }
            }
        }
    })
    .await
    .expect("after timeout");

    assert!(saw_abort, "rejected duplicate Add must emit abort");
    assert_eq!(
        after_abort_frames, 0,
        "no stale frames may follow terminal abort for the same rid"
    );

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_abort_interrupts_huge_zero_delay_request() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 270u32;
    let huge = u32::MAX;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 1, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (p1, a1) =
        TokenSpeedProtocol::encode_add(&ts_request("huge", vec![1], Some(huge)), &layout)
            .expect("encode huge");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(p1),
        a1,
    )
    .await
    .expect("send huge");

    let first_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("first huge timeout")
        .expect("first huge ok")
        .into_vec();
    let first = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode first huge");
    assert_eq!(first.outputs[0].request_id.as_str(), "huge");

    let abort_payload = TokenSpeedProtocol::encode_abort("huge").expect("encode abort");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::abort_frame(),
        Bytes::from(abort_payload),
        Vec::new(),
    )
    .await
    .expect("send abort");
    let (pa, aa) = TokenSpeedProtocol::encode_add(&ts_request("done", vec![2], Some(0)), &layout)
        .expect("encode done");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pa),
        aa,
    )
    .await
    .expect("send done");

    let mut huge_finish = None;
    timeout(TIMEOUT, async {
        loop {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                if item.request_id.as_str() == "huge" && item.finish_reason.is_some() {
                    huge_finish = item.finish_reason;
                } else if item.request_id.as_str() == "done"
                    && item.finish_reason.as_deref() == Some("stop")
                {
                    return;
                }
            }
        }
    })
    .await
    .expect("done timeout");
    assert_eq!(huge_finish, None);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test(flavor = "current_thread")]
async fn tokenspeed_shutdown_not_starved_by_backlogged_outputs() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 271u32;
    let hold_tokens = 50_000u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let (taken_tx, taken_rx) = oneshot::channel::<u64>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 1, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
            let at_taken =
                zmq::rank_output_counts(&format!("zmq:{index}")).map_or(0, |c| c.read().0);
            let _ = taken_tx.send(at_taken);
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (ph, ah) =
        TokenSpeedProtocol::encode_add(&ts_request("hold", vec![1], Some(hold_tokens)), &layout)
            .expect("encode hold");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(ph),
        ah,
    )
    .await
    .expect("send hold");
    let first_msg = timeout(TIMEOUT, transport.output_socket.recv())
        .await
        .expect("first hold timeout")
        .expect("first hold ok")
        .into_vec();
    let first = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode hold");
    assert_eq!(first.outputs[0].request_id.as_str(), "hold");

    let counts = zmq::rank_output_counts(&format!("zmq:{index}")).expect("counts");
    let pushed_before = counts.read().0;
    assert!(
        pushed_before < u64::from(hold_tokens),
        "backlog already drained before shutdown ({pushed_before})"
    );
    let _ = stop_tx.send(());
    let pushed_at_taken = timeout(TIMEOUT, taken_rx)
        .await
        .expect("shutdown taken timeout")
        .expect("shutdown taken");
    let delta = pushed_at_taken.saturating_sub(pushed_before);
    assert!(
        delta <= 1,
        "shutdown was starved behind queued outputs (pushed {delta} batches before taking shutdown; before={pushed_before}, after={pushed_at_taken})"
    );

    let (pl, al) = TokenSpeedProtocol::encode_add(&ts_request("late", vec![2], Some(2)), &layout)
        .expect("encode late");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pl),
        al,
    )
    .await
    .expect("send late");

    let mut hold_done = false;
    let mut late_finish = None;
    timeout(TIMEOUT, async {
        while !hold_done || late_finish.is_none() {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                match item.request_id.as_str() {
                    "hold" if item.finish_reason.as_deref() == Some("stop") => hold_done = true,
                    "late" => {
                        assert!(item.output_ids.is_empty());
                        late_finish = item.finish_reason;
                    }
                    _ => {}
                }
            }
        }
    })
    .await
    .expect("drain timeout");
    assert_eq!(late_finish.as_deref(), Some("abort"));

    timeout(TIMEOUT, rank)
        .await
        .expect("rank exit")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_malformed_inputs_are_dropped_and_rank_keeps_serving() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let index = 272u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_config(index, 1, Duration::ZERO),
        hs.clone(),
        index,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    async fn serve_one(
        transport: &mut ConnectedTransport,
        engine_id: &EngineId,
        layout: &SlimOutputLayout,
        index: u32,
        rid: &'static str,
        prompt: Vec<u32>,
    ) {
        let prompt_len = prompt.len() as u32;
        let (p, a) = TokenSpeedProtocol::encode_add(&ts_request(rid, prompt, Some(1)), layout)
            .expect("encode add");
        send_message(
            &mut transport.input_send,
            engine_id,
            TokenSpeedProtocol::add_frame(),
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
                let batch = TokenSpeedProtocol::decode_batch(&msg, layout).expect("decode");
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
        assert_eq!(finish.as_deref(), Some("stop"));
    }

    let short = ZmqMessage::try_from(vec![engine_id.to_frame(), TokenSpeedProtocol::add_frame()])
        .expect("short message");
    transport.input_send.send(short).await.expect("send short");
    serve_one(
        &mut transport,
        &engine_id,
        &layout,
        index,
        "after-short",
        vec![1, 2],
    )
    .await;

    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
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
        vec![3, 4, 5],
    )
    .await;

    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::abort_frame(),
        Bytes::from_static(&[0xc1]),
        Vec::new(),
    )
    .await
    .expect("send bad abort");
    serve_one(
        &mut transport,
        &engine_id,
        &layout,
        index,
        "after-bad-abort",
        vec![6],
    )
    .await;

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_rank_refuses_unserved_configs_before_dialing() {
    let dir = TempDir::new().expect("tempdir");

    let check_refused =
        |label: &'static str,
         cfg: Config,
         index: u32,
         kv: Option<(kv_zmq::KvZmqConfig, kv_zmq::BoundPublisher)>| {
            let hs = format!(
                "ipc://{}",
                dir.path().join(format!("{label}.sock")).display()
            );
            async move {
                let mut hs_sock = RouterSocket::new();
                hs_sock.bind(&hs).await.expect("bind handshake router");
                let rank = zmq::serve_until_with_kv(
                    Arc::new(cfg),
                    hs,
                    index,
                    kv,
                    std::future::pending::<()>(),
                );
                timeout(TIMEOUT, async {
                    tokio::select! {
                        () = rank => {}
                        msg = hs_sock.recv() => {
                            panic!("case {label}: rank dialed handshake socket: {msg:?}");
                        }
                    }
                })
                .await
                .unwrap_or_else(|_| panic!("case {label}: rank did not return before dialing"));
            }
        };

    let cfg_idx = (*ts_config(0, 1, Duration::ZERO)).clone();
    check_refused("index-overflow", cfg_idx, u32::from(u16::MAX) + 1, None).await;

    let mut cfg_ctx = (*ts_config(273, 1, Duration::ZERO)).clone();
    cfg_ctx.context_length = 0;
    check_refused("context-length-zero", cfg_ctx, 273, None).await;

    let mut cfg_blk = (*ts_config(274, 1, Duration::ZERO)).clone();
    cfg_blk.engine.block_size = 0;
    cfg_blk.engine.kv_capacity_tokens = 0;
    check_refused("block-size-zero", cfg_blk, 274, None).await;

    let cfg_kv = (*ts_config(275, 1, Duration::ZERO)).clone();
    let bound = kv_zmq::bind_ephemeral(false).await.expect("bind kv");
    check_refused(
        "prebound-kv",
        cfg_kv,
        275,
        Some((kv_zmq::KvZmqConfig::default(), bound)),
    )
    .await;

    let mut cfg_step = (*ts_config(276, 1, Duration::ZERO)).clone();
    cfg_step.zmq_step_ms = 5;
    check_refused("unserved-setting", cfg_step, 276, None).await;
}

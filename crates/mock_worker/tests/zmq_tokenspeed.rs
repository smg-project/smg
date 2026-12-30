mod common;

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
    admin,
    config::{Config, ZmqWire},
    engine::EngineParams,
    kv_zmq, zmq,
};
use reqwest::StatusCode;
use smg_grpc_client::tokenspeed_proto::{self as ts, generate_response::Response as TsResp};
use tempfile::TempDir;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle, time::timeout};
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
    // Each dial round waits 30 s (`MOCK_DEADLINE`, 3 rounds = 90 s), so an unbound IPC endpoint
    // with a 5 s bound proves refusal runs before `wait_for_endpoint` while staying freeze-safe.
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

    let cfg_max_run = (*ts_realistic_config(292, 0, 64)).clone();
    check_refused("realistic-max-running-zero", cfg_max_run, 292, None).await;

    let mut cfg_max_batch = (*ts_realistic_config(293, 4, 64)).clone();
    cfg_max_batch.engine.max_batched_tokens = 0;
    check_refused("realistic-max-batched-zero", cfg_max_batch, 293, None).await;

    let mut cfg_overhead = (*ts_realistic_config(294, 4, 64)).clone();
    cfg_overhead.engine.request_overhead_ms = 5.0;
    check_refused("realistic-overhead-positive", cfg_overhead, 294, None).await;
}

fn ts_realistic_config(start_index: u32, max_running: usize, kv_pages: u64) -> Arc<Config> {
    Arc::new(Config {
        realistic: true,
        zmq_wire: ZmqWire::TokenSpeed,
        zmq_count: 1,
        zmq_start_index: start_index,
        context_length: 4096,
        output_tokens: 4,
        model_id: "mock-ts-realistic".into(),
        engine: EngineParams {
            block_size: 16,
            kv_capacity_tokens: 16 * kv_pages,
            max_running,
            pass_time_scale: 0.05,
            ..EngineParams::default()
        },
        ..Config::default()
    })
}

#[tokio::test]
async fn tokenspeed_realistic_pre_dispatch_load_on_final_batch_and_client_idle() {
    // Part A: raw decode pins TokenSpeed's pre-dispatch view on a lone request's final batch.
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let raw_idx = 280u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_realistic_config(raw_idx, 4, 64),
        hs.clone(),
        raw_idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("raw handshake timeout")
        .expect("raw handshake ok");
    let ready_blocks = transport.engines[0].ready_response.num_gpu_blocks;
    assert_eq!(ready_blocks, 64);
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();
    let prompt: Vec<u32> = (1..=32).collect();
    let (payload, aux) =
        TokenSpeedProtocol::encode_add(&ts_request("lone", prompt, Some(3)), &layout)
            .expect("encode lone");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(payload),
        aux,
    )
    .await
    .expect("send lone");

    let mut tokens: Vec<u32> = Vec::new();
    let mut completions = Vec::new();
    let mut final_load = None;
    let mut finish = None;
    timeout(TIMEOUT, async {
        while finish.is_none() {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            assert_eq!(msg.len(), 1);
            let raw: rmpv::Value = rmp_serde::from_slice(&msg[0]).expect("raw msgpack");
            let arr = raw.as_array().expect("positional array");
            assert_eq!(arr.len(), 14);
            assert_eq!(arr[0].as_str(), Some(BATCH_TOKEN_ID_OUT_SLIM_TAG));
            assert_eq!(
                arr[13].as_u64(),
                Some(ready_blocks),
                "batch kv_total_pages must equal handshake num_gpu_blocks"
            );

            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode batch");
            assert_eq!(batch.engine_index, raw_idx);
            let load = batch.load.expect("realistic batch must carry load");
            assert_eq!(load.num_running, 1);
            assert_eq!(load.num_waiting, 0);
            assert!(load.kv_cache_usage > 0.0);
            assert_eq!(batch.outputs.len(), 1);
            let item = &batch.outputs[0];
            assert_eq!(item.request_id.as_str(), "lone");
            assert_eq!(item.prompt_tokens, 32);
            assert_eq!(item.cached_tokens, 0);
            tokens.extend(&item.output_ids);
            completions.push(item.completion_tokens);
            if let Some(reason) = item.finish_reason.clone() {
                final_load = Some(load);
                finish = Some(reason);
            }
        }
    })
    .await
    .expect("raw lone timeout");

    assert_eq!(tokens.len(), 3);
    assert_eq!(completions, vec![1, 2, 3, 3]);
    assert_eq!(finish.as_deref(), Some("length"));
    let final_load = final_load.expect("final batch load");
    assert_eq!(final_load.num_running, 1);
    assert_eq!(final_load.num_waiting, 0);
    assert!((final_load.kv_cache_usage - 3.0 / 64.0).abs() < 1e-9);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("raw rank stop")
        .expect("raw rank join");

    // Part B: client reconciles to idle, repeated prefix hits cache, admin fault/fleet 404.
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let idx = 281u32;
    let cfg = ts_realistic_config(idx, 4, 64);
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let rank2 = spawn_rank(zmq::serve_until(
        Arc::clone(&cfg),
        hs2.clone(),
        idx,
        async move {
            let _ = stop2_rx.await;
        },
    ));
    let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind admin");
    let admin_addr = admin_listener.local_addr().expect("admin addr");
    let (admin_stop_tx, admin_stop_rx) = oneshot::channel::<()>();
    let admin_task = spawn_rank(admin::serve_with_listener_until(
        Arc::clone(&cfg),
        admin_listener,
        async move {
            let _ = admin_stop_rx.await;
        },
    ));

    let transport2 = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("client handshake timeout")
        .expect("client handshake ok");
    let client = TokenSpeedClient::new(transport2);

    let shared_prefix: Vec<u32> = (10..42).collect();
    let run_one = |rid: &'static str, prompt: Vec<u32>, max_new: u32| {
        let client = &client;
        async move {
            let mut stream = client
                .submit(ts_request(rid, prompt, Some(max_new)))
                .await
                .expect("submit");
            let mut tokens = Vec::new();
            let mut cached = Vec::new();
            let mut finish = None;
            timeout(TIMEOUT, async {
                while let Some(item) = stream.next().await {
                    let out = item.expect("output ok");
                    tokens.extend(out.output_ids);
                    cached.push(out.cached_tokens);
                    if let Some(reason) = out.finish_reason {
                        finish = Some(reason);
                        break;
                    }
                }
            })
            .await
            .expect("stream timeout");
            (tokens, cached, finish)
        }
    };

    let (t1, c1, f1) = run_one("cold", shared_prefix.clone(), 3).await;
    assert_eq!(t1.len(), 3);
    assert_eq!(c1, vec![0, 0, 0, 0]);
    assert_eq!(f1.as_deref(), Some("length"));
    let load1 = client
        .engine_load(idx)
        .expect("client must record load after finish");
    assert_eq!(load1.num_running, 0);
    assert_eq!(load1.num_waiting, 0);
    assert!(load1.kv_cache_usage > 0.0);

    let (t2, c2, f2) = run_one("warm", shared_prefix, 2).await;
    assert_eq!(t2.len(), 2);
    assert_eq!(c2, vec![16, 16, 16]);
    assert_eq!(f2.as_deref(), Some("length"));
    let load2 = client
        .engine_load(idx)
        .expect("client load after warm finish");
    assert_eq!(load2.num_running, 0);
    assert_eq!(load2.num_waiting, 0);

    let (t0, c0, f0) = run_one("zero", (100..116).collect(), 0).await;
    assert!(t0.is_empty());
    assert_eq!(c0, vec![0]);
    assert_eq!(f0.as_deref(), Some("length"));
    let load0 = client.engine_load(idx).expect("client load after zero");
    assert_eq!(load0.num_running, 0);
    assert_eq!(load0.num_waiting, 0);

    // Unregistered engine: admin fault/fleet routes must not accept hooks this wire does not serve.
    let http = common::http_client();
    let base = format!("http://{admin_addr}");
    assert_eq!(
        http.get(format!("{base}/admin/fault/zmq:{idx}"))
            .send()
            .await
            .expect("fault get")
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        http.post(format!("{base}/admin/fault/zmq:{idx}/fail"))
            .send()
            .await
            .expect("fault fail")
            .status(),
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        http.post(format!("{base}/admin/fault/zmq:{idx}/pause"))
            .send()
            .await
            .expect("fault pause")
            .status(),
        StatusCode::NOT_FOUND
    );
    let fleet: serde_json::Value = http
        .get(format!("{base}/admin/fleet"))
        .send()
        .await
        .expect("fleet get")
        .json()
        .await
        .expect("fleet json");
    let workers = fleet["workers"].as_array().expect("workers array");
    assert!(
        workers.iter().all(|w| w["worker"] != format!("zmq:{idx}")),
        "unregistered tokenspeed rank must not appear in /admin/fleet: {fleet}"
    );
    let zmq_stats: serde_json::Value = http
        .get(format!("{base}/admin/zmq/zmq:{idx}"))
        .send()
        .await
        .expect("zmq stats get")
        .json()
        .await
        .expect("zmq stats json");
    assert_eq!(zmq_stats["batch_messages"], 8);
    assert_eq!(zmq_stats["outputs"], 8);

    let _ = admin_stop_tx.send(());
    timeout(TIMEOUT, admin_task)
        .await
        .expect("admin stop")
        .expect("admin join");
    let _ = stop2_tx.send(());
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 stop")
        .expect("rank2 join");
}

#[tokio::test]
async fn tokenspeed_realistic_abort_is_silent_and_frees_max_running_slot() {
    // Part A: through TokenSpeedClient, aborting the blocker frees the sole slot for the waiter.
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 282u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx, 1, 64),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let client = TokenSpeedClient::new(transport);

    let mut blocker = client
        .submit(ts_request("blocker", vec![1, 2, 3, 4], Some(200_000)))
        .await
        .expect("submit blocker");
    let first = timeout(TIMEOUT, blocker.next())
        .await
        .expect("blocker first token timeout")
        .expect("blocker item")
        .expect("blocker ok");
    assert_eq!(first.output_ids.len(), 1);

    let mut waiter = client
        .submit(ts_request("waiter", vec![5, 6, 7, 8], Some(2)))
        .await
        .expect("submit waiter");
    timeout(TIMEOUT, async {
        while !client
            .engine_load(idx)
            .is_some_and(|l| l.num_running == 1 && l.num_waiting == 1)
        {
            blocker
                .next()
                .await
                .expect("blocker still streaming while waiter queues")
                .expect("blocker token ok");
        }
    })
    .await
    .expect("waiter queued load timeout");

    client
        .abort(&engine_id, "blocker")
        .await
        .expect("abort blocker");
    drop(blocker);

    let mut waiter_tokens = Vec::new();
    let mut waiter_finish = None;
    timeout(TIMEOUT, async {
        while let Some(item) = waiter.next().await {
            let out = item.expect("waiter ok");
            waiter_tokens.extend(out.output_ids);
            if let Some(reason) = out.finish_reason {
                waiter_finish = Some(reason);
                break;
            }
        }
    })
    .await
    .expect("waiter finish timeout");
    assert_eq!(waiter_tokens.len(), 2);
    assert_eq!(waiter_finish.as_deref(), Some("length"));
    let idle = client.engine_load(idx).expect("idle load after waiter");
    assert_eq!(idle.num_running, 0);
    assert_eq!(idle.num_waiting, 0);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");

    // Part B: raw wire proves zero frames for the aborted id after the abort fence.
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let raw_idx = 283u32;
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let rank2 = spawn_rank(zmq::serve_until(
        ts_realistic_config(raw_idx, 1, 64),
        hs2.clone(),
        raw_idx,
        async move {
            let _ = stop2_rx.await;
        },
    ));

    let mut raw_t = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("raw handshake timeout")
        .expect("raw handshake ok");
    let raw_id = raw_t.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (pb, ab) = TokenSpeedProtocol::encode_add(
        &ts_request("blocker", vec![1, 2, 3, 4], Some(200_000)),
        &layout,
    )
    .expect("encode blocker");
    send_message(
        &mut raw_t.input_send,
        &raw_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pb),
        ab,
    )
    .await
    .expect("send blocker");
    let first_msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("raw blocker first timeout")
        .expect("raw blocker first ok")
        .into_vec();
    let first_b = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode first");
    assert_eq!(first_b.outputs[0].request_id.as_str(), "blocker");

    let (pw, aw) =
        TokenSpeedProtocol::encode_add(&ts_request("waiter", vec![5, 6, 7, 8], Some(2)), &layout)
            .expect("encode waiter");
    send_message(
        &mut raw_t.input_send,
        &raw_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pw),
        aw,
    )
    .await
    .expect("send waiter");
    timeout(TIMEOUT, async {
        loop {
            let msg = raw_t.output_socket.recv().await.expect("recv").into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode");
            if batch.load.is_some_and(|l| l.num_waiting == 1) {
                return;
            }
        }
    })
    .await
    .expect("raw waiter queued timeout");

    let abort_payload = TokenSpeedProtocol::encode_abort("blocker").expect("encode abort");
    send_message(
        &mut raw_t.input_send,
        &raw_id,
        TokenSpeedProtocol::abort_frame(),
        Bytes::from(abort_payload),
        Vec::new(),
    )
    .await
    .expect("send abort");
    let mut fence = ts_request("fence", vec![1], Some(1));
    fence.sampling_params.n = 2;
    let (pf, af) = TokenSpeedProtocol::encode_add(&fence, &layout).expect("encode fence");
    send_message(
        &mut raw_t.input_send,
        &raw_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pf),
        af,
    )
    .await
    .expect("send fence");

    let mut saw_fence = false;
    let mut blocker_after_fence = 0u32;
    let mut blocker_finish = None;
    let mut waiter_toks = Vec::new();
    let mut waiter_final_load = None;
    timeout(TIMEOUT, async {
        while !(saw_fence && waiter_final_load.is_some()) {
            let msg = raw_t.output_socket.recv().await.expect("recv").into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                match item.request_id.as_str() {
                    "blocker" => {
                        if saw_fence {
                            blocker_after_fence += 1;
                        }
                        if item.finish_reason.is_some() {
                            blocker_finish = item.finish_reason;
                        }
                    }
                    "fence" => {
                        assert!(
                            batch.load.is_some(),
                            "realistic rejected add keeps load tail"
                        );
                        saw_fence = true;
                    }
                    "waiter" => {
                        waiter_toks.extend(item.output_ids);
                        if item.finish_reason.as_deref() == Some("length") {
                            waiter_final_load = batch.load;
                        }
                    }
                    _ => {}
                }
            }
        }
    })
    .await
    .expect("raw waiter finish timeout");

    assert!(saw_fence, "abort fence must arrive");
    assert_eq!(
        blocker_after_fence, 0,
        "aborted request must emit no batch after abort"
    );
    assert_eq!(blocker_finish, None);
    assert_eq!(waiter_toks.len(), 2);
    let wload = waiter_final_load.expect("waiter final load");
    assert_eq!(wload.num_running, 1);
    assert_eq!(wload.num_waiting, 0);

    let _ = stop2_tx.send(());
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 stop")
        .expect("rank2 join");
}

#[tokio::test]
async fn tokenspeed_realistic_adapter_prefix_cache_and_load() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 284u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx, 4, 64),
        hs.clone(),
        idx,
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
            "mock-ts-realistic".into(),
            EosTokenIds::default(),
            runtime,
            TIMEOUT,
        ),
    )
    .await
    .expect("adapter connect timeout")
    .expect("adapter connect ok");

    let run = |id: &'static str, max_new: u32| {
        let client = &client;
        async move {
            let req = ts::GenerateRequest {
                request_id: id.into(),
                tokenized: Some(ts::TokenizedInput {
                    input_ids: (1..=32).collect(),
                    original_text: String::new(),
                }),
                sampling_params: Some(ts::SamplingParams {
                    max_new_tokens: Some(max_new),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            };
            let mut stream = client
                .generate_tokenspeed(req)
                .await
                .expect("generate_tokenspeed");
            let mut chunks = 0u32;
            let mut complete = None;
            timeout(TIMEOUT, async {
                while let Some(item) = stream.next().await {
                    let resp = to_tokenspeed_response(id, item.expect("adapter item"));
                    match resp.response.expect("variant") {
                        TsResp::Chunk(_) => chunks += 1,
                        TsResp::Complete(c) => {
                            complete = Some(c);
                            break;
                        }
                    }
                }
            })
            .await
            .expect("adapter stream timeout");
            (chunks, complete.expect("complete"))
        }
    };

    let (chunks1, comp1) = run("ad-cold", 3).await;
    assert_eq!(chunks1, 3);
    assert_eq!(comp1.finish_reason, "length");
    assert_eq!(comp1.prompt_tokens, 32);
    assert_eq!(comp1.completion_tokens, 3);
    assert_eq!(comp1.cached_tokens, 0);
    let load1 = client.engine_load(idx).expect("adapter load1");
    assert_eq!(load1.num_running, 0);
    assert_eq!(load1.num_waiting, 0);
    assert!(load1.kv_cache_usage > 0.0);

    let (chunks2, comp2) = run("ad-warm", 2).await;
    assert_eq!(chunks2, 2);
    assert_eq!(comp2.finish_reason, "length");
    assert_eq!(comp2.completion_tokens, 2);
    assert_eq!(comp2.cached_tokens, 16);
    let load2 = client.engine_load(idx).expect("adapter load2");
    assert_eq!(load2.num_running, 0);
    assert_eq!(load2.num_waiting, 0);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_realistic_drain_late_add_and_engine_dead() {
    // 1. Clean shutdown drains an in-flight realistic request to "length".
    let dir1 = TempDir::new().expect("tempdir1");
    let (hs1, inp1, out1) = ipc_endpoints(&dir1);
    let idx1 = 285u32;
    let (stop1_tx, stop1_rx) = oneshot::channel::<()>();
    let rank1 = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx1, 4, 64),
        hs1.clone(),
        idx1,
        async move {
            let _ = stop1_rx.await;
        },
    ));
    let t1 = timeout(TIMEOUT, connect_handshake(&hs1, 1, &inp1, &out1, TIMEOUT))
        .await
        .expect("hs1")
        .expect("hs1 ok");
    let c1 = TokenSpeedClient::new(t1);
    let mut s1 = c1
        .submit(ts_request("drain-real", vec![1, 2, 3, 4], Some(10)))
        .await
        .expect("submit drain");
    let first = timeout(TIMEOUT, s1.next())
        .await
        .expect("first timeout")
        .expect("first item")
        .expect("first ok");
    let _ = stop1_tx.send(());
    let mut count = first.output_ids.len();
    let mut finish = first.finish_reason;
    timeout(TIMEOUT, async {
        while finish.is_none() {
            let out = s1.next().await.expect("drained item").expect("drained ok");
            count += out.output_ids.len();
            finish = out.finish_reason;
        }
    })
    .await
    .expect("drain timeout");
    assert_eq!(count, 10);
    assert_eq!(finish.as_deref(), Some("length"));
    timeout(TIMEOUT, rank1)
        .await
        .expect("rank1 stop")
        .expect("rank1 join");

    // 2. engine-dead sends sentinel and fails an in-flight realistic request with EngineCoreDead.
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let idx2 = 286u32;
    let rank2 = spawn_rank(zmq::serve(
        ts_realistic_config(idx2, 4, 64),
        hs2.clone(),
        idx2,
    ));
    let t2 = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("hs2")
        .expect("hs2 ok");
    let c2 = TokenSpeedClient::new(t2);
    let mut s2 = c2
        .submit(ts_request("inflight-dead", vec![1, 2, 3, 4], Some(200_000)))
        .await
        .expect("submit dead");
    let _ = timeout(TIMEOUT, s2.next())
        .await
        .expect("dead first")
        .expect("dead first item")
        .expect("dead first ok");
    assert!(zmq::send_engine_dead(&format!("zmq:{idx2}")));
    let err = timeout(TIMEOUT, async {
        loop {
            match s2.next().await.expect("stream item") {
                Ok(_) => {}
                Err(e) => return e,
            }
        }
    })
    .await
    .expect("dead err timeout");
    let root = match &err {
        Error::Shared(inner) => inner.as_ref(),
        other => other,
    };
    assert!(matches!(root, Error::EngineCoreDead), "got {err:?}");
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 exit")
        .expect("rank2 join");

    // 3. Late Add after shutdown returns "abort" while an active realistic request holds the rank.
    let dir3 = TempDir::new().expect("tempdir3");
    let (hs3, inp3, out3) = ipc_endpoints(&dir3);
    let idx3 = 287u32;
    let (stop3_tx, stop3_rx) = oneshot::channel::<()>();
    let (taken_tx, taken_rx) = oneshot::channel::<()>();
    let rank3 = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx3, 1, 64),
        hs3.clone(),
        idx3,
        async move {
            let _ = stop3_rx.await;
            let _ = taken_tx.send(());
        },
    ));
    let t3 = timeout(TIMEOUT, connect_handshake(&hs3, 1, &inp3, &out3, TIMEOUT))
        .await
        .expect("hs3")
        .expect("hs3 ok");
    let eid3 = t3.engines[0].engine_id.clone();
    let c3 = TokenSpeedClient::new(t3);
    let mut hold = c3
        .submit(ts_request("hold", vec![1, 2], Some(200_000)))
        .await
        .expect("submit hold");
    let _ = timeout(TIMEOUT, hold.next())
        .await
        .expect("hold first")
        .expect("hold item")
        .expect("hold ok");
    let _ = stop3_tx.send(());
    timeout(TIMEOUT, taken_rx)
        .await
        .expect("taken timeout")
        .expect("taken ok");
    let mut late = c3
        .submit(ts_request("late", vec![3, 4], Some(2)))
        .await
        .expect("submit late");
    let late_out = timeout(TIMEOUT, late.next())
        .await
        .expect("late timeout")
        .expect("late item")
        .expect("late ok");
    assert!(late_out.output_ids.is_empty());
    assert_eq!(late_out.finish_reason.as_deref(), Some("abort"));
    c3.abort(&eid3, "hold").await.expect("abort hold");
    drop(hold);
    timeout(TIMEOUT, rank3)
        .await
        .expect("rank3 exit")
        .expect("rank3 join");
}

#[tokio::test]
async fn tokenspeed_realistic_zero_kv_capacity_reports_no_load() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 288u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx, 4, 0),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs timeout")
        .expect("hs ok");
    assert_eq!(transport.engines[0].ready_response.num_gpu_blocks, 0);
    let client = TokenSpeedClient::new(transport);
    let mut stream = client
        .submit(ts_request("no-kv", vec![1, 2, 3], Some(2)))
        .await
        .expect("submit");
    let mut tokens = Vec::new();
    let mut finish = None;
    timeout(TIMEOUT, async {
        while let Some(item) = stream.next().await {
            let out = item.expect("output ok");
            tokens.extend(out.output_ids);
            if let Some(reason) = out.finish_reason {
                finish = Some(reason);
                break;
            }
        }
    })
    .await
    .expect("no-kv timeout");
    assert_eq!(tokens.len(), 2);
    assert_eq!(finish.as_deref(), Some("length"));
    assert_eq!(client.engine_load(idx), None);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");

    // Raw check pins handshake num_gpu_blocks == 0 and batch kv_total_pages == 0 (all four zeros).
    let dir2 = TempDir::new().expect("tempdir2");
    let (hs2, inp2, out2) = ipc_endpoints(&dir2);
    let (stop2_tx, stop2_rx) = oneshot::channel::<()>();
    let rank2 = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx, 4, 0),
        hs2.clone(),
        idx,
        async move {
            let _ = stop2_rx.await;
        },
    ));
    let mut raw_t = timeout(TIMEOUT, connect_handshake(&hs2, 1, &inp2, &out2, TIMEOUT))
        .await
        .expect("raw hs timeout")
        .expect("raw hs ok");
    let ready_blocks = raw_t.engines[0].ready_response.num_gpu_blocks;
    assert_eq!(ready_blocks, 0);
    let eid = raw_t.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();
    let (p, a) =
        TokenSpeedProtocol::encode_add(&ts_request("no-kv-raw", vec![1], Some(0)), &layout)
            .expect("encode no-kv-raw");
    send_message(
        &mut raw_t.input_send,
        &eid,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(p),
        a,
    )
    .await
    .expect("send no-kv-raw");
    let msg = timeout(TIMEOUT, raw_t.output_socket.recv())
        .await
        .expect("raw recv timeout")
        .expect("raw recv ok")
        .into_vec();
    let raw: rmpv::Value = rmp_serde::from_slice(&msg[0]).expect("raw msgpack");
    let arr = raw.as_array().expect("positional array");
    assert_eq!(arr[10].as_u64(), Some(0));
    assert_eq!(arr[11].as_u64(), Some(0));
    assert_eq!(arr[12].as_u64(), Some(0));
    assert_eq!(arr[13].as_u64(), Some(ready_blocks));
    let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode no-kv-raw");
    assert_eq!(batch.load, None);

    let _ = stop2_tx.send(());
    timeout(TIMEOUT, rank2)
        .await
        .expect("rank2 stop")
        .expect("rank2 join");
}

#[tokio::test]
async fn tokenspeed_realistic_duplicate_live_rid_frees_old_slot() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 289u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx, 1, 64),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs timeout")
        .expect("hs ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (p1, a1) =
        TokenSpeedProtocol::encode_add(&ts_request("dup", vec![1, 2], Some(200_000)), &layout)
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
        .expect("first dup")
        .expect("first dup ok")
        .into_vec();
    let first = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode dup1");
    assert_eq!(first.outputs[0].prompt_tokens, 2);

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

    let mut new_tokens = Vec::new();
    let mut new_done = false;
    timeout(TIMEOUT, async {
        while !new_done {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in batch.outputs {
                assert_eq!(item.request_id.as_str(), "dup");
                if item.prompt_tokens == 5 {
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
    assert_eq!(new_tokens.len(), 2);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_realistic_abort_waiting_request_clears_queue_while_running_completes() {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 290u32;
    let mut cfg = (*ts_realistic_config(idx, 1, 64)).clone();
    cfg.engine.pass_time_scale = 0.1;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        Arc::new(cfg),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs timeout")
        .expect("hs ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let client = TokenSpeedClient::new(transport);

    let target_tokens = 600u32;
    let mut run_a = client
        .submit(ts_request("run-a", vec![1, 2, 3, 4], Some(target_tokens)))
        .await
        .expect("submit run-a");
    let first = timeout(TIMEOUT, run_a.next())
        .await
        .expect("run-a first timeout")
        .expect("run-a first item")
        .expect("run-a first ok");
    let mut a_tokens = first.output_ids.len() as u32;
    let mut a_finish = first.finish_reason;

    let wait_b = client
        .submit(ts_request("wait-b", vec![5, 6, 7, 8], Some(2)))
        .await
        .expect("submit wait-b");
    timeout(TIMEOUT, async {
        while !client
            .engine_load(idx)
            .is_some_and(|l| l.num_running == 1 && l.num_waiting == 1)
        {
            let out = run_a
                .next()
                .await
                .expect("run-a still streaming while wait-b queues")
                .expect("run-a ok");
            a_tokens += out.output_ids.len() as u32;
            assert!(
                out.finish_reason.is_none(),
                "run-a finished before wait-b appeared in num_waiting"
            );
        }
    })
    .await
    .expect("wait-b queued timeout");

    client
        .abort(&engine_id, "wait-b")
        .await
        .expect("abort wait-b");
    drop(wait_b);

    let mut saw_cleared_while_running = false;
    timeout(TIMEOUT, async {
        while a_finish.is_none() {
            let out = run_a.next().await.expect("run-a item").expect("run-a ok");
            a_tokens += out.output_ids.len() as u32;
            if out.finish_reason.is_none()
                && client
                    .engine_load(idx)
                    .is_some_and(|l| l.num_running == 1 && l.num_waiting == 0)
            {
                saw_cleared_while_running = true;
            }
            a_finish = out.finish_reason;
        }
    })
    .await
    .expect("run-a finish timeout");

    assert!(
        saw_cleared_while_running,
        "a later non-terminal row of run-a must state num_waiting == 0 while run-a is running"
    );
    assert_eq!(a_tokens, target_tokens);
    assert_eq!(a_finish.as_deref(), Some("length"));
    let idle = client.engine_load(idx).expect("idle load after run-a");
    assert_eq!(idle.num_running, 0);
    assert_eq!(idle.num_waiting, 0);

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_realistic_overlapping_finish_reports_pre_dispatch_running_on_last_token_and_done(
) {
    let dir = TempDir::new().expect("tempdir");
    let (hs, inp, out) = ipc_endpoints(&dir);
    let idx = 291u32;
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    let rank = spawn_rank(zmq::serve_until(
        ts_realistic_config(idx, 2, 512),
        hs.clone(),
        idx,
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut transport = timeout(TIMEOUT, connect_handshake(&hs, 1, &inp, &out, TIMEOUT))
        .await
        .expect("hs timeout")
        .expect("hs ok");
    let engine_id = transport.engines[0].engine_id.clone();
    let layout = SlimOutputLayout::default();

    let (pb, ab) = TokenSpeedProtocol::encode_add(
        &ts_request("long-b", (1..=64).collect(), Some(200_000)),
        &layout,
    )
    .expect("encode long-b");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pb),
        ab,
    )
    .await
    .expect("send long-b");
    timeout(TIMEOUT, async {
        loop {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode");
            if batch
                .outputs
                .iter()
                .any(|o| o.request_id.as_str() == "long-b")
            {
                return;
            }
        }
    })
    .await
    .expect("long-b start timeout");

    let (pa, aa) = TokenSpeedProtocol::encode_add(
        &ts_request("short-a", (200..216).collect(), Some(3)),
        &layout,
    )
    .expect("encode short-a");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::add_frame(),
        Bytes::from(pa),
        aa,
    )
    .await
    .expect("send short-a");

    let mut non_final_active_pages = None;
    let mut last_token_load = None;
    let mut final_load = None;
    timeout(TIMEOUT, async {
        while final_load.is_none() {
            let msg = transport
                .output_socket
                .recv()
                .await
                .expect("recv")
                .into_vec();
            let raw: rmpv::Value = rmp_serde::from_slice(&msg[0]).expect("raw msgpack");
            let arr = raw.as_array().expect("positional array");
            let kv_active_pages = arr[12].as_u64().expect("kv_active_pages");
            assert_eq!(arr[13].as_u64(), Some(512));
            let batch = TokenSpeedProtocol::decode_batch(&msg, &layout).expect("decode");
            for item in &batch.outputs {
                if item.request_id.as_str() == "short-a" {
                    if item.finish_reason.as_deref() == Some("length") {
                        final_load = batch.load;
                    } else if item.completion_tokens == 1 {
                        non_final_active_pages = Some(kv_active_pages);
                    } else if item.completion_tokens == 3 {
                        last_token_load = batch.load;
                    }
                }
            }
        }
    })
    .await
    .expect("short-a finish timeout");

    let short_a_own_pages = (16u64 + 1).div_ceil(16);
    let non_final_active_pages = non_final_active_pages.expect("short-a non-final active pages");
    assert!(
        non_final_active_pages > short_a_own_pages && non_final_active_pages >= 5,
        "non-final row while long-b runs must count peer pages from snapshot num_used_tokens \
         (got {non_final_active_pages}, short-a alone holds {short_a_own_pages})"
    );
    let last_token_load = last_token_load.expect("short-a last token row load");
    let final_load = final_load.expect("short-a final row load");
    assert_eq!(
        last_token_load.num_running, 2,
        "last token row must use Finishing view (peer + finishing req)"
    );
    assert_eq!(
        final_load.num_running, 2,
        "terminal row must use Finishing view (peer + finishing req)"
    );

    let abort_payload = TokenSpeedProtocol::encode_abort("long-b").expect("encode abort");
    send_message(
        &mut transport.input_send,
        &engine_id,
        TokenSpeedProtocol::abort_frame(),
        Bytes::from(abort_payload),
        Vec::new(),
    )
    .await
    .expect("send abort long-b");

    let _ = stop_tx.send(());
    timeout(TIMEOUT, rank)
        .await
        .expect("rank stop")
        .expect("rank join");
}

#[tokio::test]
async fn tokenspeed_realistic_cross_rank_oracle_retirement_and_admin_reset() {
    let dir0 = TempDir::new().expect("tempdir0");
    let dir1 = TempDir::new().expect("tempdir1");
    let (hs0, inp0, out0) = ipc_endpoints(&dir0);
    let (hs1, inp1, out1) = ipc_endpoints(&dir1);
    let (idx0, idx1) = (295u32, 296u32);
    let mut cfg0 = (*ts_realistic_config(idx0, 4, 64)).clone();
    cfg0.engine.global_l3_blocks = 0;
    let mut cfg1 = (*ts_realistic_config(idx1, 4, 64)).clone();
    cfg1.engine.global_l3_blocks = 0;
    let cfg0 = Arc::new(cfg0);
    let cfg1 = Arc::new(cfg1);

    let (stop0_tx, stop0_rx) = oneshot::channel::<()>();
    let (stop1_tx, stop1_rx) = oneshot::channel::<()>();
    let rank0 = spawn_rank(zmq::serve_until(
        Arc::clone(&cfg0),
        hs0.clone(),
        idx0,
        async move {
            let _ = stop0_rx.await;
        },
    ));
    let rank1 = spawn_rank(zmq::serve_until(
        Arc::clone(&cfg1),
        hs1.clone(),
        idx1,
        async move {
            let _ = stop1_rx.await;
        },
    ));

    let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind admin");
    let admin_addr = admin_listener.local_addr().expect("admin addr");
    let (admin_stop_tx, admin_stop_rx) = oneshot::channel::<()>();
    let admin_task = spawn_rank(admin::serve_with_listener_until(
        Arc::clone(&cfg0),
        admin_listener,
        async move {
            let _ = admin_stop_rx.await;
        },
    ));

    let t0 = timeout(TIMEOUT, connect_handshake(&hs0, 1, &inp0, &out0, TIMEOUT))
        .await
        .expect("hs0")
        .expect("hs0 ok");
    let t1 = timeout(TIMEOUT, connect_handshake(&hs1, 1, &inp1, &out1, TIMEOUT))
        .await
        .expect("hs1")
        .expect("hs1 ok");
    let c0 = TokenSpeedClient::new(t0);
    let c1 = TokenSpeedClient::new(t1);
    let http = common::http_client();
    let base = format!("http://{admin_addr}");

    async fn run_prompt(client: &TokenSpeedClient, rid: &str, prompt: Vec<u32>) -> u32 {
        let mut s = client
            .submit(ts_request(rid, prompt, Some(1)))
            .await
            .expect("submit");
        let mut cached = 0u32;
        timeout(TIMEOUT, async {
            while let Some(item) = s.next().await {
                let out = item.expect("output ok");
                cached = out.cached_tokens;
                if out.finish_reason.is_some() {
                    break;
                }
            }
        })
        .await
        .expect("prompt timeout");
        cached
    }

    async fn find_record(
        http: &reqwest::Client,
        base: &str,
        worker: &str,
        rid: &str,
    ) -> serde_json::Value {
        let body: serde_json::Value = http
            .get(format!("{base}/admin/requests?limit=500000"))
            .send()
            .await
            .expect("requests get")
            .json()
            .await
            .expect("requests json");
        body["records"]
            .as_array()
            .expect("records array")
            .iter()
            .find(|r| r["worker"] == worker && r["request_id"] == rid)
            .cloned()
            .unwrap_or_else(|| panic!("missing record for {worker}/{rid}"))
    }

    // 1. Live cross-rank oracle: 17-token prompt warmed on rank 0 gives oracle_tokens == 16 on rank 1.
    let p_oracle: Vec<u32> = (90_001..=90_017).collect();
    assert_eq!(run_prompt(&c0, "ts-oracle-warm", p_oracle.clone()).await, 0);
    assert_eq!(run_prompt(&c1, "ts-oracle-cold", p_oracle).await, 0);
    let rec = find_record(&http, &base, &format!("zmq:{idx1}"), "ts-oracle-cold").await;
    assert_eq!(rec["cached_tokens"], 0);
    assert_eq!(rec["oracle_tokens"], 16);

    // 2. Fleet-wide POST /admin/reset clears prefix caches, while /admin/fleet & per-worker routes stay excluded.
    let p_reset: Vec<u32> = (91_001..=91_017).collect();
    assert_eq!(run_prompt(&c1, "ts-reset-cold", p_reset.clone()).await, 0);
    assert_eq!(run_prompt(&c1, "ts-reset-warm", p_reset.clone()).await, 16);
    for (method, path) in [
        ("GET", format!("/admin/cache/zmq:{idx1}")),
        ("POST", format!("/admin/reset/zmq:{idx1}")),
        ("GET", format!("/admin/load/zmq:{idx1}")),
        ("GET", format!("/admin/script/zmq:{idx1}")),
    ] {
        let req = match method {
            "POST" => http.post(format!("{base}{path}")),
            _ => http.get(format!("{base}{path}")),
        };
        assert_eq!(
            req.send().await.expect("admin req").status(),
            StatusCode::NOT_FOUND,
            "{method} {path} must answer 404"
        );
    }
    assert_eq!(
        http.post(format!("{base}/admin/truth/zmq:{idx1}"))
            .json(&serde_json::json!({ "token_ids": [1, 2] }))
            .send()
            .await
            .expect("truth worker")
            .status(),
        StatusCode::NOT_FOUND
    );
    let fleet: serde_json::Value = http
        .get(format!("{base}/admin/fleet"))
        .send()
        .await
        .expect("fleet get")
        .json()
        .await
        .expect("fleet json");
    assert!(fleet["workers"]
        .as_array()
        .expect("workers")
        .iter()
        .all(|w| w["worker"] != format!("zmq:{idx0}") && w["worker"] != format!("zmq:{idx1}")));

    assert_eq!(
        http.post(format!("{base}/admin/reset"))
            .send()
            .await
            .expect("reset all")
            .status(),
        StatusCode::OK
    );
    assert_eq!(run_prompt(&c1, "ts-reset-after", p_reset).await, 0);

    // 3. After rank 0 drains and retires, it no longer contributes to the arrival-time oracle.
    let p_retire: Vec<u32> = (92_001..=92_017).collect();
    assert_eq!(run_prompt(&c0, "ts-retire-warm", p_retire.clone()).await, 0);
    let _ = stop0_tx.send(());
    timeout(TIMEOUT, rank0)
        .await
        .expect("rank0 stop")
        .expect("rank0 join");
    assert_eq!(run_prompt(&c1, "ts-retire-cold", p_retire).await, 0);
    let rec_after = find_record(&http, &base, &format!("zmq:{idx1}"), "ts-retire-cold").await;
    assert_eq!(rec_after["cached_tokens"], 0);
    assert_eq!(rec_after["oracle_tokens"], 0);

    let _ = admin_stop_tx.send(());
    timeout(TIMEOUT, admin_task)
        .await
        .expect("admin stop")
        .expect("admin join");
    let _ = stop1_tx.send(());
    timeout(TIMEOUT, rank1)
        .await
        .expect("rank1 stop")
        .expect("rank1 join");
}

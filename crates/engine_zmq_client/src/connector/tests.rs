use std::time::Duration;

use futures::{channel::mpsc::channel as monitor_channel, FutureExt, SinkExt, StreamExt};
use zeromq::{util::PeerIdentity, Endpoint, SocketEvent};

use super::*;
use crate::{
    codec::{decode_msgpack, encode_msgpack, tensor::lies_within},
    mock_engine::{
        connect_to_frontend, default_ready_response, hello, redial_input, EngineInbound,
        IpcNamespace, MockEngine,
    },
    protocol::{
        cache_hits::{CacheHitSource, CacheHits},
        handshake::EngineCoreReadyResponse,
        kv_transfer::KvTransferStats,
        vllm::{
            output::{
                DpControlMessage, DpControlOutput, EngineCoreFinishReason, EngineCoreOutput,
                EngineCoreOutputs, RequestBatchOutputs,
            },
            request::{EngineCoreRequest, UtilityCall},
            sampling::EngineCoreSamplingParams,
            stats::SchedulerStats,
        },
    },
    transport::{connect_handshake, ENGINE_CORE_DEAD_SENTINEL},
};

#[path = "flush_aborts_tests.rs"]
mod flush_aborts_tests;

const TIMEOUT: Duration = Duration::from_secs(10);

async fn connect() -> (EngineCoreClient, MockEngine, IpcNamespace) {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    (
        EngineCoreClient::new(transport.unwrap()),
        engine.unwrap(),
        ns,
    )
}

#[tokio::test]
async fn an_engine_whose_declared_layout_moved_a_field_is_refused_by_name() {
    use crate::{
        check_engine_layouts,
        protocol::{sglang::SglangProtocol, vllm::VllmProtocol},
    };
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let mut moved = default_ready_response();
    moved.vllm_version = "sglang-0.5.21".to_string();
    moved.positional_layouts.insert(
        "SamplingParams".to_string(),
        ["max_new_tokens", "stop", "watermark"]
            .map(str::to_string)
            .to_vec(),
    );
    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), moved),
    );
    let transport = transport.unwrap();
    let _engine = engine.unwrap();
    assert!(check_engine_layouts::<VllmProtocol>(&transport).is_ok());
    let error = check_engine_layouts::<SglangProtocol>(&transport)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "wire layout mismatch: engine EngineId(0000): `SamplingParams` field 2 is \
             `stop_token_ids` on this side and `watermark` on the engine's"
        ),
        "{error}"
    );
}

async fn connect_ranks(
    engine_count: usize,
    lockstep: bool,
) -> (EngineCoreClient, Vec<MockEngine>, IpcNamespace) {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_size: if lockstep { engine_count as u64 } else { 1 },
        data_parallel_rank: rank,
        ..default_ready_response()
    };
    let engines = (0..engine_count as u32).map(|rank| {
        connect_to_frontend(&handshake, EngineId::from_engine_index(rank), ready(rank))
    });
    let (transport, engines) = tokio::join!(
        connect_handshake(&handshake, engine_count, &input, &output, TIMEOUT),
        futures::future::join_all(engines),
    );
    let engines = engines.into_iter().map(Result::unwrap).collect();
    (EngineCoreClient::new(transport.unwrap()), engines, ns)
}

fn request_for(request_id: &str, rank: u32) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: request_id.to_string(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        data_parallel_rank: Some(rank),
        ..EngineCoreRequest::default()
    }
}

async fn unpinned_request_lands_on(
    client: &EngineCoreClient,
    engine: &mut MockEngine,
    request_id: &str,
) -> EngineCoreStream {
    let next = client
        .submit(EngineCoreRequest {
            request_id: request_id.into(),
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..EngineCoreRequest::default()
        })
        .await
        .unwrap();
    match tokio::time::timeout(TIMEOUT, engine.recv())
        .await
        .expect("the unpinned request should reach this engine")
        .unwrap()
    {
        EngineInbound::Add(request) => assert_eq!(request.request_id, request_id),
        other => panic!("expected the unpinned request's Add, got {other:?}"),
    }
    next
}

fn wave_control(engine_index: u32, control: DpControlMessage) -> Vec<Bytes> {
    let outputs = EngineCoreOutputs::DpControl(DpControlOutput {
        engine_index,
        timestamp: 0.0,
        control,
    });
    vec![Bytes::from(encode_msgpack(&outputs).unwrap())]
}

fn batch(engine_index: u32, output: EngineCoreOutput) -> Vec<Bytes> {
    let finished = output.finish_reason.map(|_| {
        let mut set = std::collections::BTreeSet::new();
        set.insert(String::from(&output.request_id));
        set
    });
    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index,
        outputs: vec![output],
        finished_requests: finished,
        ..RequestBatchOutputs::default()
    });
    vec![Bytes::from(encode_msgpack(&outputs).unwrap())]
}

#[tokio::test]
async fn submit_streams_tokens_until_finish() {
    let (client, mut engine, _ns) = connect().await;

    let request = EngineCoreRequest {
        request_id: "req-1".to_string(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        ..EngineCoreRequest::default()
    };
    let mut stream = client.submit(request).await.unwrap();

    let frames = engine.recv_request().await.unwrap();
    assert_eq!(frames[0].as_ref(), b"\x00");
    let received: EngineCoreRequest = decode_msgpack(frames[1].as_ref()).unwrap();
    assert_eq!(received.request_id, "req-1");

    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![10],
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![11],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();

    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.new_token_ids, vec![10]);
    assert!(!first.finished());
    let second = stream.next().await.unwrap().unwrap();
    assert_eq!(second.new_token_ids, vec![11]);
    assert!(second.finished());
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn last_output_at_follows_the_engines_batches_and_not_the_dispatches() {
    let (client, mut engine, _ns) = connect().await;
    assert_eq!(client.last_output_at(), None, "nothing received yet");
    let mut stream = client.submit(request_for("req-1", 0)).await.unwrap();
    engine.recv_request().await.unwrap();
    assert_eq!(client.last_output_at(), None, "a dispatch is not an output");
    assert!(
        client.output_silence().is_some(),
        "though the silence of the request it dispatched counts from it"
    );

    let stats_only = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&stats_only).unwrap())])
        .await
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    let first = loop {
        if let Some(at) = client.last_output_at() {
            break at;
        }
        assert!(Instant::now() < deadline, "stats never arrived");
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert!(first <= Instant::now(), "stamped when it was routed");

    tokio::time::sleep(Duration::from_millis(20)).await;
    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![11],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    assert!(stream.next().await.unwrap().unwrap().finished());
    let second = client
        .last_output_at()
        .expect("the terminal batch is an output too");
    assert!(
        second >= first + Duration::from_millis(15),
        "moved forward by the next batch: {first:?} then {second:?}"
    );
    assert_eq!(client.output_silence(), None, "nothing in flight again");
}

#[tokio::test]
async fn control_only_frames_do_not_advance_last_scheduler_output_at() {
    let (client, mut engine, _ns) = connect().await;
    let engine_id = engines_id(&client, 0);
    assert_eq!(
        client.last_scheduler_output_at(),
        None,
        "nothing received yet"
    );

    let (ok_reply, ()) = tokio::join!(
        client.call_utility(&engine_id, "get_supported_tasks", Vec::new(), TIMEOUT),
        async {
            let EngineInbound::Utility(call) = engine.recv().await.unwrap() else {
                panic!("expected a utility call");
            };
            engine
                .send_utility_reply(
                    0,
                    call.call_id,
                    Ok(OpaqueValue::Array(vec![OpaqueValue::from("embed")])),
                )
                .await
                .unwrap();
        }
    );
    assert!(ok_reply.is_ok());
    assert!(
        client.last_output_at().is_some(),
        "last_output_at still tracks any decoded frame"
    );
    assert_eq!(
        client.last_scheduler_output_at(),
        None,
        "a utility reply is not a scheduler output"
    );

    let (err_reply, ()) = tokio::join!(
        client.call_utility(&engine_id, "get_supported_tasks", Vec::new(), TIMEOUT),
        async {
            let EngineInbound::Utility(call) = engine.recv().await.unwrap() else {
                panic!("expected a utility call");
            };
            engine
                .send_utility_reply(0, call.call_id, Err("runner wedged".to_string()))
                .await
                .unwrap();
        }
    );
    assert!(err_reply.is_err());
    assert_eq!(
        client.last_scheduler_output_at(),
        None,
        "a failed utility reply is not a scheduler output"
    );

    engine
        .send_output(wave_control(0, DpControlMessage::WaveComplete(1)))
        .await
        .unwrap();
    // Follow the wave notice with a utility round-trip to flush the dispatcher's output queue.
    let (flushed, ()) = tokio::join!(
        client.call_utility(&engine_id, "is_sleeping", Vec::new(), TIMEOUT),
        async {
            let EngineInbound::Utility(call) = engine.recv().await.unwrap() else {
                panic!("expected a utility call");
            };
            engine
                .send_utility_reply(0, call.call_id, Ok(OpaqueValue::from(false)))
                .await
                .unwrap();
        }
    );
    assert!(flushed.is_ok());
    assert_eq!(
        client.last_scheduler_output_at(),
        None,
        "a DP wave control notice is not a scheduler output"
    );

    let stats_only = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&stats_only).unwrap())])
        .await
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while client.last_scheduler_output_at().is_none() {
        assert!(Instant::now() < deadline, "scheduler step never arrived");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn an_outputs_less_batch_without_a_load_tail_is_an_output_and_no_step_report() {
    use crate::protocol::sglang::{output::BatchTokenIDSlimOutput, SglangProtocol};
    let (client, mut engine, _ns) = connect_wire::<SglangProtocol>().await;
    assert_eq!(client.last_output_at(), None, "nothing received yet");
    let signal = BatchTokenIDSlimOutput::default();
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&signal).unwrap())])
        .await
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while client.last_output_at().is_none() {
        assert!(Instant::now() < deadline, "the signal never arrived");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!client.reports_steps(), "no load tail: no step report");

    let step = BatchTokenIDSlimOutput {
        num_running: 1,
        kv_total_tokens: 100,
        ..BatchTokenIDSlimOutput::default()
    };
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&step).unwrap())])
        .await
        .unwrap();
    while !client.reports_steps() {
        assert!(Instant::now() < deadline, "the step never arrived");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn output_silence_counts_from_the_dispatch_and_ends_with_the_requests() {
    let (client, mut engine, _ns) = connect().await;
    assert_eq!(client.output_silence(), None, "nothing in flight");
    let mut stream = client.submit(request_for("req-1", 0)).await.unwrap();
    engine.recv_request().await.unwrap();
    let at_dispatch = client.output_silence().expect("a request is in flight");
    assert!(at_dispatch < Duration::from_millis(500), "{at_dispatch:?}");
    assert!(
        !client.reports_steps(),
        "no step without a token seen yet: a token-batch wire until shown otherwise"
    );
    assert_eq!(
        client.prefill_pending_tokens(),
        3,
        "the request's three prompt tokens are the engine's prefill in hand"
    );
    tokio::time::sleep(Duration::from_millis(80)).await;
    let grown = client.output_silence().expect("still in flight");
    assert!(
        grown >= Duration::from_millis(70),
        "grows while the engine is silent: {grown:?}"
    );

    let stats_only = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&stats_only).unwrap())])
        .await
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while client.engine_load(0).is_none() {
        assert!(Instant::now() < deadline, "stats never arrived");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let after_stats = client.output_silence().expect("still in flight");
    assert!(
        after_stats < grown,
        "reset by the step: {after_stats:?} after {grown:?}"
    );
    assert!(
        client.reports_steps(),
        "a stats-only step shows the wire reports every step"
    );
    assert_eq!(
        client.prefill_pending_tokens(),
        3,
        "a step without an output for the request leaves its prompt pending"
    );

    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![11],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    let last = stream.next().await.unwrap().unwrap();
    assert!(last.finished());
    assert!(stream.next().await.is_none());
    assert_eq!(client.output_silence(), None, "nothing in flight again");
    assert_eq!(
        client.prefill_pending_tokens(),
        0,
        "its first output settled the prompt"
    );
}

#[tokio::test]
async fn dropping_the_client_errors_live_streams() {
    let (client, mut engine, _ns) = connect().await;
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "orphan".into(),
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..EngineCoreRequest::default()
        })
        .await
        .unwrap();
    engine.recv_request().await.unwrap();

    drop(client);

    let error = stream
        .next()
        .await
        .expect("a terminal error item")
        .expect_err("truncation is not a clean end of stream");
    assert!(
        matches!(&error, Error::RequestStreamClosed { request_id } if request_id == "orphan"),
        "unexpected error: {error}"
    );
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn scheduler_stats_surface_as_load_signal() {
    let (client, mut engine, _ns) = connect().await;
    let mut updates = client.load_updates();
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "r".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    engine.recv_request().await.unwrap();

    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "r".into(),
            new_token_ids: vec![7],
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 3,
            num_waiting_reqs: 5,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
        .await
        .unwrap();

    let chunk = stream.next().await.expect("mid-stream chunk").unwrap();
    updates.changed().await.unwrap();
    assert!(!chunk.finished());
    let load = client.engine_load(0).expect("load recorded");
    assert_eq!(load.num_running, 3);
    assert_eq!(load.num_waiting, 5);
    let (observed, received_at) = client.engine_load_observation(0).unwrap();
    assert_eq!(observed, load);
    assert_eq!(client.engine_load_observation(0).unwrap().1, received_at);
    assert!(!updates.has_changed().unwrap());

    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "r".into(),
            new_token_ids: vec![8],
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 4,
            num_waiting_reqs: 6,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
        .await
        .unwrap();
    stream.next().await.unwrap().unwrap();
    updates.changed().await.unwrap();
    let (updated, updated_at) = client.engine_load_observation(0).unwrap();
    assert_eq!(updated.num_running, 4);
    assert_eq!(updated.num_waiting, 6);
    assert!(updated_at > received_at);
}

/// A load report, a transfer sample and cache hits are kept under the index
/// of an engine the client holds, never under an index no engine holds.
#[tokio::test]
async fn a_report_under_an_index_no_engine_holds_is_not_kept() {
    let (client, mut engine, _ns) = connect().await;
    client.keep_kv_transfer();
    client.keep_cache_hits();
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "r".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    engine.recv_request().await.unwrap();

    let report = |engine_index: u32, running: u64| RequestBatchOutputs {
        engine_index,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: running,
            ..Default::default()
        }),
        kv_transfer: Some(Box::new(
            KvTransferStats::default().with_samples("transfer_duration", vec![0.1]),
        )),
        cache_hits: Some(Box::new(
            CacheHits::default().with(CacheHitSource::Device, running),
        )),
        ..Default::default()
    };
    // The client holds the engine of index 0 alone. The chunk of request
    // "r" follows the report on the same socket, so once the stream yields
    // it the report before it was read.
    let stray = EngineCoreOutputs::RequestBatch(report(1, 9));
    let chunk = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        outputs: vec![EngineCoreOutput {
            request_id: "r".into(),
            new_token_ids: vec![7],
            ..Default::default()
        }],
        ..report(0, 3)
    });
    for outputs in [stray, chunk] {
        engine
            .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
            .await
            .unwrap();
    }
    let chunk = stream.next().await.expect("mid-stream chunk").unwrap();
    assert!(!chunk.finished());

    assert_eq!(client.engine_load(0).map(|load| load.num_running), Some(3));
    assert!(
        client.engine_load(1).is_none(),
        "a report under index 1 kept"
    );
    let taken: Vec<u32> = client
        .take_kv_transfer()
        .into_iter()
        .map(|(engine_index, _)| engine_index)
        .collect();
    assert_eq!(taken, [0]);
    assert_eq!(
        client.take_cache_hits(),
        [(0, CacheHits::default().with(CacheHitSource::Device, 3))]
    );
    assert!(client.step_telemetry(1).is_none());
    let metrics = client.take_step_metrics();
    assert_eq!(metrics.len(), 1);
    assert_eq!(metrics[0].0, 0);
    assert_eq!(metrics[0].1.durations, vec![0.1]);
    assert_eq!(metrics[0].1.dropped_durations, 0);
}

#[tokio::test]
async fn step_telemetry_and_metrics_track_preemptions_eager_steps_and_kv_transfers_per_rank() {
    use crate::protocol::vllm::output::{EngineCoreEvent, EngineCoreEventType};

    let (client, mut engine, _ns) = connect().await;
    let signal = LoadSignal::default();
    client.signal_loads(signal.clone());

    async fn send(engine: &mut MockEngine, batch: RequestBatchOutputs) {
        let bytes = Bytes::from(encode_msgpack(&EngineCoreOutputs::RequestBatch(batch)).unwrap());
        engine.send_output(vec![bytes]).await.unwrap();
    }

    let seen = signal.version();
    send(
        &mut engine,
        RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "r1".into(),
                events: Some(vec![
                    EngineCoreEvent {
                        r#type: EngineCoreEventType::Preempted,
                        timestamp: 1.0,
                    },
                    EngineCoreEvent {
                        r#type: EngineCoreEventType::Preempted,
                        timestamp: 2.0,
                    },
                ]),
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                ..Default::default()
            }),
            eager_step: Some(true),
            kv_transfer: Some(Box::new(
                KvTransferStats::default()
                    .with_samples("transfer_duration", vec![0.02])
                    .with_samples("bytes_transferred", vec![2048.0])
                    .with_samples("num_failed_transfers", vec![1.0]),
            )),
            ..Default::default()
        },
    )
    .await;
    tokio::time::timeout(TIMEOUT, signal.changed(seen))
        .await
        .expect("step 1 routed");
    assert!(client.take_step_metrics().is_empty());
    let snap1 = client.step_telemetry(0).expect("telemetry recorded");
    assert_eq!(
        (
            snap1.preemptions,
            snap1.eager_steps,
            snap1.kv_transfer_bytes,
            snap1.kv_transfer_failures,
            snap1.kv_transfer_expired
        ),
        (2, 1, 2048, 1, 0)
    );
    assert_eq!(snap1.last_step_eager.map(|(e, _)| e), Some(true));
    let (lat1, obs1) = snap1.last_kv_transfer_latency_ms.unwrap();
    assert!((lat1 - 20.0).abs() < 1e-9);

    client.keep_cache_hits();
    client.keep_kv_transfer();
    let seen = signal.version();
    send(
        &mut engine,
        RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "r2".into(),
                events: Some(vec![EngineCoreEvent {
                    r#type: EngineCoreEventType::Preempted,
                    timestamp: 3.0,
                }]),
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 2,
                ..Default::default()
            }),
            eager_step: Some(false),
            kv_transfer: Some(Box::new(
                KvTransferStats::default()
                    .with_samples("transfer_duration", vec![0.04])
                    .with_samples("bytes_transferred", vec![1024.0])
                    .with_samples("num_kv_expired_reqs", vec![1.0]),
            )),
            ..Default::default()
        },
    )
    .await;
    tokio::time::timeout(TIMEOUT, signal.changed(seen))
        .await
        .expect("step 2 routed");

    let drained = client.take_step_metrics();
    assert_eq!(drained.len(), 1);
    assert_eq!(drained[0].0, 0);
    let dt = &drained[0].1.telemetry;
    assert_eq!(
        (
            dt.preemptions,
            dt.eager_steps,
            dt.kv_transfer_bytes,
            dt.kv_transfer_failures,
            dt.kv_transfer_expired
        ),
        (1, 0, 1024, 0, 1)
    );
    assert_eq!(drained[0].1.durations, vec![0.04]);
    assert_eq!(drained[0].1.dropped_durations, 0);
    assert!(client.take_step_metrics().is_empty());

    let snap2 = client.step_telemetry(0).expect("cumulative intact");
    assert_eq!(
        (
            snap2.preemptions,
            snap2.eager_steps,
            snap2.kv_transfer_bytes,
            snap2.kv_transfer_failures,
            snap2.kv_transfer_expired
        ),
        (3, 1, 3072, 1, 1)
    );
    assert_eq!(snap2.last_step_eager.map(|(e, _)| e), Some(false));
    let (lat2, obs2) = snap2.last_kv_transfer_latency_ms.unwrap();
    assert!((lat2 - 40.0).abs() < 1e-9);
    assert!(obs2 >= obs1);
    assert_eq!(client.take_kv_transfer().len(), 1);
}

/// A load reader that handed the client a signal is told of every write it
/// reads: the dispatch, a stats-only step report (no output any request
/// stream would see) and the release of a dropped request.
#[tokio::test]
async fn a_load_signal_is_told_of_dispatches_step_reports_and_releases() {
    let (client, mut engine, _ns) = connect().await;
    let signal = LoadSignal::default();
    client.signal_loads(signal.clone());
    let told = |seen: u64| {
        let signal = signal.clone();
        async move {
            tokio::time::timeout(Duration::from_secs(5), signal.changed(seen))
                .await
                .expect("the signal is told");
        }
    };

    let seen = signal.version();
    let stream = client
        .submit(EngineCoreRequest {
            request_id: "r".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(signal.version() > seen, "the dispatch is told");
    engine.recv_request().await.unwrap();

    let seen = signal.version();
    let step = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            num_waiting_reqs: 2,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&step).unwrap())])
        .await
        .unwrap();
    told(seen).await;
    assert_eq!(client.engine_load(0).expect("load recorded").num_waiting, 2);

    let seen = signal.version();
    drop(stream);
    told(seen).await;
}

#[tokio::test]
async fn a_load_signal_hears_of_a_submit_before_its_admission() {
    let (client, _engine, _ns) = connect().await;
    let signal = LoadSignal::default();
    client.signal_loads(signal.clone());
    client.set_send_timeout(SEND_WINDOW);
    saturate_input(&client).await;
    let seen = signal.version();
    let submit = client.submit(request_for("req-blocked", 0));
    tokio::pin!(submit);
    tokio::select! {
        biased;
        result = &mut submit => panic!(
            "the submit returned before the signal was told: {:?}",
            result.err()
        ),
        () = signal.changed(seen) => {}
    }
    assert!(
        client.output_silence().is_some(),
        "the silence count runs from the registration"
    );
    let error = submit.await.err().expect("the input is still full");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_load_signal_hears_of_a_lost_engine_with_its_stream_unread() {
    let (client, mut engine, _ns) = connect().await;
    let signal = LoadSignal::default();
    client.signal_loads(signal.clone());
    let _unread = client.submit(request_for("req-lost", 0)).await.unwrap();
    assert!(matches!(
        engine.recv().await.unwrap(),
        EngineInbound::Add(_)
    ));
    assert!(client.output_silence().is_some());
    assert!(client.prefill_pending_tokens() > 0);
    let seen = signal.version();
    drop(engine);
    tokio::time::timeout(TIMEOUT, signal.changed(seen))
        .await
        .expect("the loss is told");
    assert_eq!(client.output_silence(), None, "nothing is in flight now");
    assert_eq!(client.prefill_pending_tokens(), 0);
}

#[tokio::test]
async fn unpinned_requests_prefer_the_least_loaded_engine() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;

    let mut stream = client.submit(request_for("warm", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "warm".into(),
            new_token_ids: vec![7],
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 3,
            num_waiting_reqs: 5,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
        .await
        .unwrap();
    let chunk = stream.next().await.expect("warm chunk").unwrap();
    assert!(!chunk.finished());
    assert!(client.engine_load(0).is_some(), "warm-up load recorded");

    let _stream = unpinned_request_lands_on(&client, &mut engines[1], "cold").await;
}

#[tokio::test]
async fn a_cold_burst_spreads_across_engines() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;
    let unpinned = |id: &str| EngineCoreRequest {
        request_id: id.into(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        ..EngineCoreRequest::default()
    };
    let _first = client.submit(unpinned("burst-0")).await.unwrap();
    let _second = client.submit(unpinned("burst-1")).await.unwrap();

    for engine in &mut engines {
        let inbound = tokio::time::timeout(TIMEOUT, engine.recv())
            .await
            .expect("each engine should receive exactly one of the burst")
            .unwrap();
        match inbound {
            EngineInbound::Add(request) => {
                assert!(request.request_id.starts_with("burst-"));
            }
            other => panic!("expected Add, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn failed_submit_releases_its_reservation() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;
    let unpinned = |id: &str| EngineCoreRequest {
        request_id: id.into(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        ..EngineCoreRequest::default()
    };
    let _held = client.submit(unpinned("dup")).await.unwrap();
    engines[0].recv().await.unwrap();
    assert!(client.submit(unpinned("dup")).await.is_err());

    let _next = unpinned_request_lands_on(&client, &mut engines[1], "after").await;
}

#[tokio::test]
async fn retiring_one_request_twice_frees_only_its_own_slot() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;
    let pinned = |id: &str| EngineCoreRequest {
        request_id: id.into(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        data_parallel_rank: Some(0),
        ..EngineCoreRequest::default()
    };
    let doomed = client.submit(pinned("doomed")).await.unwrap();
    let _held = client.submit(pinned("held")).await.unwrap();
    engines[0].recv().await.unwrap();
    engines[0].recv().await.unwrap();

    assert!(matches!(
        client
            .abort(&EngineId::from_engine_index(99), "doomed")
            .await,
        Err(Error::Transport(_))
    ));
    client
        .abort(&engines_id(&client, 1), "doomed")
        .await
        .unwrap();
    assert!(client.inner.routing.lock().has_inflight("doomed"));
    assert_eq!(
        client.inner.registry.lock().attempt_of("doomed"),
        doomed.attempt
    );

    client
        .abort(&engines_id(&client, 0), "doomed")
        .await
        .unwrap();
    drop(doomed);
    assert!(
        matches!(engines[0].recv().await.unwrap(), EngineInbound::Abort(ids) if ids == ["doomed"])
    );

    let _next = unpinned_request_lands_on(&client, &mut engines[1], "next").await;
}

const PLAIN: KvRetention = KvRetention {
    on_finish: false,
    on_abort: false,
};

fn pd_prefill_request(id: &str, rank: u32) -> EngineCoreRequest {
    pd_request(id, rank, false)
}

fn pd_request(id: &str, rank: u32, receive: bool) -> EngineCoreRequest {
    let mut req = request_for(id, rank);
    let mut sp = req
        .sampling_params
        .take()
        .unwrap_or_else(EngineCoreSamplingParams::for_test);
    sp.extra_args = Some(HashMap::from([(
        "kv_transfer_params".to_string(),
        serde_json::json!({ "do_remote_decode": !receive, "do_remote_prefill": receive }),
    )]));
    req.sampling_params = Some(sp);
    req
}

async fn send_finish_with_kv(
    engine: &mut MockEngine,
    id: impl Into<FrameStr>,
    token: u32,
    num_running_reqs: u64,
    kv_cache_usage: f64,
) {
    let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        outputs: vec![EngineCoreOutput {
            request_id: id.into(),
            new_token_ids: vec![token],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs,
            kv_cache_usage,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&batch).unwrap())])
        .await
        .unwrap();
}

async fn send_idle_kv(
    engine: &mut MockEngine,
    client: &EngineCoreClient,
    kv_cache_usage: f64,
) -> EngineLoad {
    send_batch_and_wait_kv(
        engine,
        client,
        RequestBatchOutputs {
            scheduler_stats: Some(SchedulerStats {
                kv_cache_usage,
                ..Default::default()
            }),
            ..Default::default()
        },
        kv_cache_usage,
    )
    .await
}

async fn send_batch_and_wait_kv(
    engine: &mut MockEngine,
    client: &EngineCoreClient,
    batch: RequestBatchOutputs,
    expected_kv: f64,
) -> EngineLoad {
    let index = batch.engine_index;
    let payload = EngineCoreOutputs::RequestBatch(batch);
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&payload).unwrap())])
        .await
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    loop {
        if let Some(load) = client.engine_load(index) {
            if (load.kv_cache_usage - expected_kv).abs() < 1e-9 {
                return load;
            }
        }
        assert!(
            Instant::now() < deadline,
            "batch with kv_cache_usage={expected_kv} should be processed: {:?}",
            client.engine_load(index)
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn observe_request(client: &EngineCoreClient, id: &str, generated: bool) {
    Dispatcher {
        inner: client.inner.clone(),
        consecutive_decode_errors: 0,
        non_finite_kv: (None, 0),
    }
    .route_batch(
        EngineBatch {
            outputs: vec![EngineCoreOutput {
                request_id: id.into(),
                new_token_ids: if generated { vec![1] } else { Vec::new() },
                ..Default::default()
            }],
            ..Default::default()
        },
        Instant::now(),
    );
}

const STARTED: Option<RequestProgress> = Some(RequestProgress {
    started: true,
    generated: false,
});

fn cancel_through(rank: &mut RankAccounting, retention: KvRetention, last: usize) {
    for i in 0..=last {
        let id = format!("overflow-{i}");
        rank.reserve(&id, retention);
        let entry = rank.inflight.remove(&id).unwrap();
        let now = Instant::now();
        let rec = rank.record_abort(&id, entry, RequestProgress::default(), now);
        rank.mark_abort_queued(&id, rec, now);
        rank.mark_abort_admitted(&id, rec, now);
    }
    assert!(rank.pending_id(&format!("overflow-{last}")));
}

#[tokio::test]
async fn idle_requires_a_matching_finish_or_an_empty_snapshot() {
    let (client, _engine, _ns) = connect().await;
    let mut dispatcher = Dispatcher {
        inner: client.inner.clone(),
        consecutive_decode_errors: 0,
        non_finite_kv: (None, 0),
    };
    let mut report = |running, id: Option<&str>, kv| {
        dispatcher.route_batch(
            EngineBatch {
                load: Some(EngineLoad {
                    num_running: running,
                    kv_cache_usage: kv,
                    ..Default::default()
                }),
                finished_request_ids: id.into_iter().map(FrameStr::from).collect(),
                ..Default::default()
            },
            Instant::now(),
        );
        client.engine_load(0).unwrap()
    };
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));
    let busy = report(1, Some("unknown"), 0.5);
    assert_eq!((busy.num_running, busy.active_kv_usage), (1, None));
    assert_eq!(report(0, Some("unknown"), 0.5).active_kv_usage, Some(0.0));

    let _stream = client.submit(pd_request("recv", 0, true)).await.unwrap();
    let engine = engines_id(&client, 0);
    client.abort(&engine, "recv").await.unwrap();
    assert_eq!(report(0, None, 0.0).active_kv_usage, None);
    assert!(client.inner.routing.lock().ranks[&0]
        .pending_aborts
        .contains_key("recv"));
    observe_request(&client, "recv", false);
    assert_eq!(report(0, None, 0.5).active_kv_usage, None);

    assert!(client.inner.routing.lock().ranks[&0].pending_id("recv"));

    let _decode = client
        .submit(pd_request("progress", 0, true))
        .await
        .unwrap();
    observe_request(&client, "progress", true);
    client.abort(&engine, "progress").await.unwrap();
    assert!(!client.inner.routing.lock().ranks[&0].pending_aborts["progress"].receiving);
    assert_eq!(report(1, None, 0.0).active_kv_usage, None);
    assert_eq!(report(0, Some("progress"), 0.5).active_kv_usage, Some(0.0));

    assert!(!client.inner.routing.lock().ranks[&0].pending_id("recv"));

    let _early = client.submit(request_for("early", 0)).await.unwrap();
    client.abort(&engine, "early").await.unwrap();
    let _later = client.submit(request_for("later", 0)).await.unwrap();
    observe_request(&client, "later", true);
    client.abort(&engine, "later").await.unwrap();
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));

    let prefill = KvRetention {
        on_finish: true,
        ..PLAIN
    };
    let saturate = |last| {
        cancel_through(
            client.inner.routing.lock().ranks.get_mut(&0).unwrap(),
            prefill,
            last,
        );
    };
    saturate(MAX_PENDING_ABORTS_PER_RANK);
    for i in 0..MAX_PENDING_ABORTS_PER_RANK {
        report(0, Some(&format!("overflow-{i}")), 0.0);
    }
    assert_eq!(report(0, None, 0.0).active_kv_usage, None);
    let overflow = format!("overflow-{MAX_PENDING_ABORTS_PER_RANK}");
    assert!(client.inner.routing.lock().ranks[&0].pending_id(&overflow));
    let finish = |id: &str, normal| {
        client.inner.release_finished(
            BatchAccounting {
                engine_index: 0,
                held: true,
                raw_counts: None,
                raw_zero_kv: false,
                received_at: Instant::now(),
            },
            &client.inner.registry.lock(),
            [(id, normal, false)],
            [],
        );
    };
    finish(&overflow, true);
    let _next = client.submit(request_for("next", 0)).await.unwrap();
    assert_eq!(report(0, Some("next"), 0.5).active_kv_usage, None);
    assert!(client.inner.routing.lock().ranks[&0].is_pending_aborts_empty());
    assert!(client.inner.routing.lock().ranks[&0].pending_id(&overflow));
    assert_eq!(report(0, None, 0.0).active_kv_usage, Some(0.0));

    assert!(!client.inner.routing.lock().ranks[&0].pending_id(&overflow));

    saturate(256);
    finish("overflow-256", false);
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));
    saturate(256);
    observe_request(&client, "overflow-256", false);
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));
    saturate(MAX_PENDING_ABORTS_PER_RANK);
    finish(&overflow, false);
    let _after = client.submit(request_for("after", 0)).await.unwrap();
    assert_eq!(report(0, Some("after"), 0.5).active_kv_usage, Some(0.0));

    let _plain = client.submit(request_for("plain", 0)).await.unwrap();
    client.abort(&engine, "plain").await.unwrap();
    client
        .inner
        .routing
        .lock()
        .ranks
        .get_mut(&0)
        .unwrap()
        .overflow_prefills
        .insert("plain");
    finish("plain", true);
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));

    saturate(MAX_PENDING_ABORTS_PER_RANK - 1);
    let _late = client.submit(pd_prefill_request("late", 0)).await.unwrap();
    observe_request(&client, "late", false);
    client.abort(&engine, "late").await.unwrap();
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));
    finish("late", true);
    assert_eq!(report(0, None, 0.5).active_kv_usage, None);

    let mut notice = pd_request("notice", 0, true);
    notice.abort_immediately = true;
    assert!(!VllmProtocol::retains_kv_on_abort(&notice));
    client.inner.fail_in_flight(Arc::new(Error::EngineCoreDead));
    dispatcher.route_batch(
        EngineBatch {
            load: Some(EngineLoad {
                num_running: 0,
                kv_cache_usage: 0.5,
                ..Default::default()
            }),
            ..Default::default()
        },
        Instant::now(),
    );
    assert_eq!(client.engine_load(0), None);
    let routing = client.inner.routing.lock();
    assert!(routing.ranks.is_empty());
    assert!(routing.load.is_empty());
}

#[tokio::test]
async fn an_emptied_rank_sheds_its_stale_queue_counts() {
    // An idle rank's last report may still read busy, so once a rank's in-flight set empties its
    // stored queue counts must be zeroed.
    let (client, mut engines, _ns) = connect_ranks(2, false).await;

    let mut stream = client.submit(request_for("last", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "last".into(),
            new_token_ids: vec![7],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 3,
            num_waiting_reqs: 5,
            kv_cache_usage: 0.65,
            ..Default::default()
        }),
        finished_requests: Some(std::collections::BTreeSet::from(["last".to_string()])),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
        .await
        .unwrap();
    while stream.next().await.is_some() {}
    let load = client.engine_load(0).expect("snapshot stored");
    assert_eq!((load.num_running, load.num_waiting), (0, 0));
    assert_eq!(
        (load.kv_cache_usage, load.active_kv_usage),
        (0.65, Some(0.0)),
        "confirmed completion preserves resident KV usage while zeroing active KV usage"
    );

    let after_stats = send_idle_kv(&mut engines[0], &client, 0.61).await;
    assert_eq!(
        after_stats.active_kv_usage,
        Some(0.0),
        "stats-only batch must preserve confirmed idle active KV"
    );

    let _held = client.submit(request_for("held", 1)).await.unwrap();
    engines[1].recv().await.unwrap();
    let _next = unpinned_request_lands_on(&client, &mut engines[0], "next").await;
}

#[tokio::test]
async fn a_local_abort_awaits_engine_reconciliation_before_zeroing_active_kv() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let mut req = client.submit(request_for("aborted", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let mid = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "aborted".into(),
            new_token_ids: vec![8],
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            kv_cache_usage: 0.45,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&mid).unwrap())])
        .await
        .unwrap();
    assert!(!req.next().await.expect("mid chunk").unwrap().finished());
    drop(req);
    engines[0].recv().await.unwrap();
    let aborted = client.engine_load(0).expect("snapshot after local abort");
    assert_eq!((aborted.num_running, aborted.num_waiting), (0, 0));
    assert_eq!(
        (aborted.kv_cache_usage, aborted.active_kv_usage),
        (0.45, Some(0.45)),
        "a local drop awaits engine cancellation and does not claim zero active KV"
    );

    let unacked = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "aborted".into(),
                new_token_ids: vec![9],
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                kv_cache_usage: 0.55,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.55,
    )
    .await;
    assert_eq!(
        unacked.active_kv_usage,
        Some(0.55),
        "a nonterminal batch without finished ids must not zero active KV"
    );

    // On vLLM v1, scheduler stats are post-commit: a finishing follow-up reporting
    // `num_running_reqs: 1` means the aborted request may still be active, so it must NOT reconcile
    // pending_aborts.
    let mut still_busy = client
        .submit(request_for("after-abort-busy", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "after-abort-busy", 12, 1, 0.49).await;
    while still_busy.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("post-commit nonzero running count")
            .active_kv_usage,
        Some(0.49),
        "vLLM post-commit running=1 must not reconcile an unacked local abort"
    );

    let mut concurrent = client
        .submit(request_for("concurrent-done", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    let mixed = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![
            EngineCoreOutput {
                request_id: "aborted".into(),
                new_token_ids: vec![13],
                ..Default::default()
            },
            EngineCoreOutput {
                request_id: "concurrent-done".into(),
                new_token_ids: vec![14],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.47,
            ..Default::default()
        }),
        finished_requests: None,
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&mixed).unwrap())])
        .await
        .unwrap();
    while concurrent.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("nonterminal output for aborted id")
            .active_kv_usage,
        Some(0.47),
        "a nonterminal output for a pending abort must block idle reconciliation"
    );

    let reconciled = send_idle_kv(&mut engines[0], &client, 0.48).await;
    assert_eq!(
        (reconciled.kv_cache_usage, reconciled.active_kv_usage),
        (0.48, Some(0.0)),
        "an explicit (0, 0) idle snapshot with no live aborted outputs clears pending_aborts"
    );
}

#[tokio::test]
async fn a_disaggregated_prefill_pins_kv_only_on_normal_completion() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;

    let mut err_pd = client
        .submit(pd_prefill_request("pd-error", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    let err_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "pd-error".into(),
            kv_transfer_params: Some(Box::new(serde_json::json!({}))),
            finish_reason: Some(EngineCoreFinishReason::Error),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            kv_cache_usage: 0.46,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&err_done).unwrap())])
        .await
        .unwrap();
    while err_pd.next().await.is_some() {}
    let after_err = client
        .engine_load(0)
        .expect("snapshot after rejected pd prefill");
    assert_eq!(
        (after_err.kv_cache_usage, after_err.active_kv_usage),
        (0.46, Some(0.0)),
        "error-finished prefill with no KV handoff must not pin cached KV as active"
    );

    let aborted_pd = client
        .submit(pd_prefill_request("pd-aborted", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    drop(aborted_pd);
    engines[0].recv().await.unwrap();
    let after_abort_ack = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                kv_cache_usage: 0.44,
                ..Default::default()
            }),
            finished_requests: Some(std::collections::BTreeSet::from(["pd-aborted".to_string()])),
            ..Default::default()
        },
        0.44,
    )
    .await;
    assert_eq!(
        after_abort_ack.active_kv_usage,
        Some(0.0),
        "out-of-band abort ack without terminal output must not pin prefill KV"
    );

    let pd_stream = client
        .submit(pd_prefill_request("pd-prefill", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    drop(pd_stream);
    engines[0].recv().await.unwrap();
    let mut other_stream = client.submit(request_for("other-req", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let _ = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "pd-prefill".into(),
                new_token_ids: vec![9],
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                kv_cache_usage: 0.69,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.69,
    )
    .await;
    let pd_and_other_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![
            EngineCoreOutput {
                request_id: "pd-prefill".into(),
                new_token_ids: vec![10],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                kv_transfer_params: None,
                ..Default::default()
            },
            EngineCoreOutput {
                request_id: "other-req".into(),
                new_token_ids: vec![11],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                kv_transfer_params: None,
                ..Default::default()
            },
        ],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 2,
            kv_cache_usage: 0.72,
            ..Default::default()
        }),
        finished_requests: Some(std::collections::BTreeSet::from([
            "pd-prefill".to_string(),
            "other-req".to_string(),
        ])),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(
            encode_msgpack(&pd_and_other_done).unwrap(),
        )])
        .await
        .unwrap();
    while other_stream.next().await.is_some() {}
    let pinned = client.engine_load(0).expect("snapshot after pd prefill");
    assert_eq!((pinned.num_running, pinned.num_waiting), (0, 0));
    assert_eq!(
        (pinned.kv_cache_usage, pinned.active_kv_usage),
        (0.72, Some(0.72)),
        "transfer-backed prefill preserves measured KV occupancy even after racing cancel and concurrent reservation"
    );

    let unpinned = send_idle_kv(&mut engines[0], &client, 0.0).await;
    assert_eq!(
        (unpinned.kv_cache_usage, unpinned.active_kv_usage),
        (0.0, Some(0.0)),
        "zero KV occupancy clears kv_pinned_by_transfer and restores idle active KV"
    );
    {
        let routing = client.inner.routing.lock();
        let rank = &routing.ranks[&0];
        assert!(
            !rank.kv_pinned_by_transfer && rank.idle == Idle::Confirmed,
            "zero KV occupancy clears kv_pinned_by_transfer and restores idle"
        );
    }

    for (id, dropped) in [("pd-live", false), ("pd-dropped", true)] {
        let stream = client.submit(pd_prefill_request(id, 0)).await.unwrap();
        // No await between the drop and the routing, so the queued abort cannot run first.
        let mut live = (!dropped).then_some(stream);
        Dispatcher {
            inner: client.inner.clone(),
            consecutive_decode_errors: 0,
            non_finite_kv: (None, 0),
        }
        .route_batch(
            EngineBatch {
                outputs: vec![EngineCoreOutput {
                    request_id: id.into(),
                    finish_reason: Some(EngineCoreFinishReason::Stop),
                    ..Default::default()
                }],
                load: Some(EngineLoad {
                    kv_cache_usage: 0.5,
                    ..Default::default()
                }),
                ..Default::default()
            },
            Instant::now(),
        );
        assert_eq!(client.engine_load(0).unwrap().active_kv_usage, None);
        assert_eq!(
            client.inner.routing.lock().ranks[&0].pending_id(id),
            dropped
        );
        if let Some(stream) = &mut live {
            assert!(stream.next().await.unwrap().is_ok());
        }
    }
}

#[tokio::test]
async fn older_completion_preserves_cancelled_prefill_marker_and_id_reuse_does_not_pin() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;

    let mut b = client.submit(request_for("older-b", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let a = client.submit(pd_prefill_request("pd-a", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(a);
    engines[0].recv().await.unwrap();

    let engine_id = engines_id(&client, 0);
    let _ = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 1,
                kv_cache_usage: 0.0,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.0,
    )
    .await;
    client.inner.select_engine(Some(0), "pd-a", PLAIN).unwrap();
    send_finish_with_kv(&mut engines[0], "older-b", 1, 0, 0.0).await;
    while b.next().await.is_some() {}
    client.inner.release_one(&engine_id, "pd-a", None);
    assert!(
        client.inner.routing.lock().ranks[&0].idle == Idle::Unknown,
        "an older (0, 0) completion must not reconcile a newer abort or defer idle confirmation"
    );
    assert_eq!(
        client
            .engine_load(0)
            .expect("older (0, 0) snapshot stored")
            .active_kv_usage,
        Some(0.0),
    );
    client.inner.select_engine(Some(0), "pd-a", PLAIN).unwrap();

    let a_done = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "pd-a".into(),
                new_token_ids: vec![2],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                kv_transfer_params: None,
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.62,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.62,
    )
    .await;
    assert_eq!(
        a_done.active_kv_usage,
        Some(0.62),
        "an older completion must not erase a cancelled prefill's transfer marker"
    );
    assert!(client
        .inner
        .routing
        .lock()
        .ranks
        .get(&0)
        .is_some_and(|r| r.inflight.contains_key("pd-a")));
    client.inner.release_one(&engine_id, "pd-a", None);

    assert_eq!(client.engine_load(0).unwrap().active_kv_usage, Some(0.62));

    let _ = send_idle_kv(&mut engines[0], &client, 0.0).await;
    let cancelled = client
        .submit(pd_prefill_request("reused-id", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    observe_request(&client, "reused-id", true);
    drop(cancelled);
    engines[0].recv().await.unwrap();
    let _ = send_idle_kv(&mut engines[0], &client, 0.35).await;
    let mut reused = client.submit(request_for("reused-id", 0)).await.unwrap();
    let EngineInbound::Add(retry) = engines[0].recv().await.unwrap() else {
        panic!("expected retry")
    };
    assert_ne!(retry.request_id, "reused-id");
    send_finish_with_kv(&mut engines[0], retry.request_id, 5, 0, 0.36).await;
    while reused.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("reused ordinary request")
            .active_kv_usage,
        Some(0.0),
        "reusing an aborted prefill's ID for an ordinary request must not pin KV"
    );

    let cancelled2 = client
        .submit(pd_prefill_request("pd-clear", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    drop(cancelled2);
    engines[0].recv().await.unwrap();
    let mut newer = client
        .submit(request_for("newer-after-pd", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "newer-after-pd", 8, 0, 0.34).await;
    while newer.next().await.is_some() {}
    assert!(
        client
            .inner
            .routing
            .lock()
            .ranks
            .get(&0)
            .is_some_and(|r| r.transfer_backed_aborts.is_empty()),
        "a causally newer completion must clear transfer_backed_aborts"
    );
    assert_eq!(
        client.engine_load(0).expect("cleared").active_kv_usage,
        Some(0.0)
    );
}

#[tokio::test]
async fn failed_reservation_preserves_confirmed_idle_and_stranger_index_does_not_grow_ranks() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let engine_id = engines_id(&client, 0);

    let mut a = client.submit(request_for("req-a", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.inner.select_engine(Some(0), "req-b", PLAIN).unwrap();
    send_finish_with_kv(&mut engines[0], "req-a", 7, 0, 0.55).await;
    while a.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("unhanded reservation pending")
            .active_kv_usage,
        Some(0.55),
        "idle confirmation must stay deferred while an unhanded reservation is still in flight"
    );
    client.inner.release_one(&engine_id, "req-b", None);
    assert_eq!(
        client
            .engine_load(0)
            .expect("idle after failed reservation rollback")
            .active_kv_usage,
        Some(0.0),
        "rolling back an unhanded reservation after earlier work finished must still report zero active KV"
    );

    let stranger = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 99,
        outputs: vec![EngineCoreOutput {
            request_id: "stranger".into(),
            finish_reason: Some(EngineCoreFinishReason::Stop),
            kv_transfer_params: Some(Box::new(serde_json::json!({}))),
            ..Default::default()
        }],
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&stranger).unwrap())])
        .await
        .unwrap();
    let _ = send_idle_kv(&mut engines[0], &client, 0.54).await;
    assert!(
        !client.inner.routing.lock().ranks.contains_key(&99),
        "unconnected engine indices must not grow routing.ranks"
    );

    for i in 0..MAX_PENDING_ABORTS_PER_RANK {
        let id = format!("ovf-{i}");
        let (_, seq) = client.inner.select_engine(Some(0), &id, PLAIN).unwrap();
        client.inner.mark_admitted(&engine_id, &id, seq, 0);
        let rec = client.inner.release_one(&engine_id, &id, STARTED);
        assert!(matches!(rec, AbortRecorded::Tracked(_)));
        let now = Instant::now();
        client.inner.mark_abort_queued(&engine_id, &id, rec, now);
        client.inner.mark_abort_admitted(&engine_id, &id, rec, now);
    }
    let (_, seq_a) = client.inner.select_engine(Some(0), "ovf-a", PLAIN).unwrap();
    client.inner.mark_admitted(&engine_id, "ovf-a", seq_a, 0);
    let rec_a = client.inner.release_one(&engine_id, "ovf-a", STARTED);
    assert!(matches!(rec_a, AbortRecorded::Overflow { .. }));
    let (_, seq_b) = client.inner.select_engine(Some(0), "ovf-b", PLAIN).unwrap();
    client.inner.mark_admitted(&engine_id, "ovf-b", seq_b, 0);
    let rec_b = client.inner.release_one(&engine_id, "ovf-b", STARTED);
    assert!(matches!(rec_b, AbortRecorded::Overflow { .. }));

    client.abort(&engine_id, "already-done").await.unwrap();
    let _ = engines[0].recv_request().await.unwrap();
    let still_unqueued = send_idle_kv(&mut engines[0], &client, 0.53).await;
    assert_eq!(
        still_unqueued.active_kv_usage,
        Some(0.53),
        "unrelated late abort must not stamp pending_aborts_overflow"
    );

    let now = Instant::now();
    client
        .inner
        .mark_abort_queued(&engine_id, "ovf-a", rec_a, now);
    client
        .inner
        .mark_abort_admitted(&engine_id, "ovf-a", rec_a, now);
    let one_still_unqueued = send_idle_kv(&mut engines[0], &client, 0.525).await;
    assert_eq!(
        one_still_unqueued.active_kv_usage,
        Some(0.525),
        "first of two concurrent overflow aborts must not stamp overflow while second is unqueued"
    );

    let now = Instant::now();
    client
        .inner
        .mark_abort_queued(&engine_id, "ovf-b", rec_b, now);
    client
        .inner
        .mark_abort_admitted(&engine_id, "ovf-b", rec_b, now);
    let after_ovf = send_idle_kv(&mut engines[0], &client, 0.52).await;
    assert_eq!(
        after_ovf.active_kv_usage,
        Some(0.0),
        "explicit (0, 0) idle snapshot clears overflowed pending_aborts once all are queued"
    );

    let stalled = client
        .submit(request_for("abort-timeout", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    observe_request(&client, "abort-timeout", true);
    {
        let abort_fut = client.abort(&engine_id, "abort-timeout");
        tokio::pin!(abort_fut);
        assert!(
            abort_fut.as_mut().now_or_never().is_none(),
            "explicit abort must suspend at await_writes on first poll"
        );
    }
    assert!(
        client
            .inner
            .routing
            .lock()
            .ranks
            .get(&0)
            .and_then(|r| r.pending_aborts.get("abort-timeout"))
            .is_some_and(|p| p.abort_seq < u64::MAX),
        "abort_seq must be finite right after FIFO enqueue even when abort is cancelled mid-await"
    );
    let _ = engines[0].recv_request().await.unwrap();
    drop(stalled);
    let after_timeout_abort = send_idle_kv(&mut engines[0], &client, 0.44).await;
    assert_eq!(
        after_timeout_abort.active_kv_usage,
        Some(0.0),
        "timed-out explicit abort still stamps abort_seq on FIFO enqueue and reconciles on (0, 0)"
    );

    let engine = &mut engines[0];
    let mut submit_fut = Box::pin(client.submit(request_for("fast-race", 0)));
    assert!(
        submit_fut.as_mut().now_or_never().is_none(),
        "submit must park in await_writes on first poll"
    );
    match tokio::time::timeout(TIMEOUT, engine.recv())
        .await
        .expect("fast-race Add")
        .unwrap()
    {
        EngineInbound::Add(req) => assert_eq!(req.request_id, "fast-race"),
        other => panic!("expected Add for fast-race, got {other:?}"),
    }
    send_finish_with_kv(engine, "fast-race", 42, 0, 0.41).await;
    tokio::time::timeout(TIMEOUT, async {
        loop {
            if client
                .inner
                .routing
                .lock()
                .ranks
                .get(&0)
                .is_some_and(|r| r.inflight.is_empty())
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("fast terminal output must retire inflight while submit is still parked");

    assert_eq!(
        client
            .engine_load(0)
            .expect("idle after fast race")
            .active_kv_usage,
        Some(0.0),
        "fast completion racing await_writes must report zero active KV"
    );
    let retry = client.submit(request_for("fast-race", 0)).await.unwrap();
    let EngineInbound::Add(add) = engine.recv().await.unwrap() else {
        panic!("expected Add")
    };
    assert_eq!(add.request_id, "fast-race");
    drop(submit_fut);
    assert_eq!(
        client.inner.registry.lock().attempt_of(&add.request_id),
        retry.attempt
    );
    drop(retry);
    assert!(
        matches!(engine.recv().await.unwrap(), EngineInbound::Abort(ids) if ids == [add.request_id])
    );
}

#[tokio::test]
async fn tokenspeed_pre_commit_reconciliation_and_sglang_cache_window() {
    use crate::protocol::{
        sglang::{
            request::{SglangRequest, TokenizedGenerateReqInput as SglangGenerateReq},
            sampling::SamplingParams as SglangSamplingParams,
            SglangProtocol,
        },
        tokenspeed::{
            output::BatchTokenIDOutSlim,
            request::TokenizedGenerateReqInput as TokenSpeedGenerateReq,
            sampling::SamplingParams as TokenSpeedSamplingParams, TokenSpeedProtocol,
        },
    };

    let (ts_client, mut ts_engine, _ts_ns) = connect_wire::<TokenSpeedProtocol>().await;
    let ts_req = |rid: &str| TokenSpeedGenerateReq {
        rid: rid.to_string(),
        input_ids: vec![1, 2, 3],
        sampling_params: TokenSpeedSamplingParams {
            max_new_tokens: Some(4),
            ..TokenSpeedSamplingParams::default()
        },
        stream: true,
        ..TokenSpeedGenerateReq::default()
    };
    let ts_done = |rid: &str, used: u64| BatchTokenIDOutSlim {
        rids: vec![rid.into()],
        output_ids: vec![vec![9]],
        finished_reasons: vec!["stop".into()],
        prompt_tokens: vec![3],
        completion_tokens: vec![1],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        engine_index: 0,
        num_running: 1,
        num_waiting: 0,
        kv_active_pages: used,
        kv_total_pages: 100,
        ..Default::default()
    };

    let mut before = ts_client.submit(ts_req("ts-before")).await.unwrap();
    ts_engine.recv_request().await.unwrap();
    let aborted = ts_client.submit(ts_req("ts-aborted")).await.unwrap();
    ts_engine.recv_request().await.unwrap();
    drop(aborted);
    ts_engine.recv().await.unwrap();

    ts_engine
        .send_output(vec![Bytes::from(
            encode_msgpack(&ts_done("ts-before", 50)).unwrap(),
        )])
        .await
        .unwrap();
    while before.next().await.is_some() {}
    assert_eq!(
        ts_client.engine_load(0).expect("ts before").active_kv_usage,
        None,
        "pre-commit (1, 0) from a pre-abort request must not reconcile a newer abort"
    );

    let mut after = ts_client.submit(ts_req("ts-after")).await.unwrap();
    ts_engine.recv_request().await.unwrap();
    ts_engine
        .send_output(vec![Bytes::from(
            encode_msgpack(&ts_done("ts-after", 48)).unwrap(),
        )])
        .await
        .unwrap();
    while after.next().await.is_some() {}
    assert_eq!(
        ts_client.engine_load(0).expect("ts after").active_kv_usage,
        Some(0.0),
        "pre-commit (1, 0) from a post-abort request reconciles pending_aborts on TokenSpeed"
    );

    let (sg_client, mut sg_engine, _sg_ns) = connect_wire::<SglangProtocol>().await;
    let sg_req = SglangRequest::Generate(SglangGenerateReq {
        rid: "sg-aborted".to_string(),
        need_wait_for_mm_inputs: Some(true),
        input_ids: vec![1, 2, 3],
        sampling_params: SglangSamplingParams {
            max_new_tokens: Some(4),
            ..SglangSamplingParams::default()
        },
        stream: true,
        ..SglangGenerateReq::default()
    });
    cancel_through(
        sg_client.inner.routing.lock().ranks.entry(1).or_default(),
        PLAIN,
        MAX_PENDING_ABORTS_PER_RANK,
    );
    let original = {
        let mut routing = sg_client.inner.routing.lock();
        let rank = routing.ranks.get_mut(&1).unwrap();
        std::mem::replace(&mut rank.overflow_ids.words, vec![u64::MAX; 1024])
    };
    assert!(matches!(
        sg_client.submit(sg_req.clone()).await,
        Err(Error::CancellationCapacity)
    ));
    sg_client
        .inner
        .routing
        .lock()
        .ranks
        .get_mut(&1)
        .unwrap()
        .overflow_ids
        .words = original;
    let sg_aborted = sg_client.submit(sg_req.clone()).await.unwrap();
    sg_engine.recv_request().await.unwrap();
    drop(sg_aborted);
    sg_engine.recv().await.unwrap();

    assert!(matches!(
        sg_client.submit(sg_req).await,
        Err(Error::CancellationPending { .. })
    ));

    let base = Instant::now();
    {
        let mut routing = sg_client.inner.routing.lock();
        routing.load.insert(
            0,
            ReceivedLoad {
                load: EngineLoad {
                    kv_cache_usage: 0.55,
                    ..Default::default()
                },
                received_at: base.into_std(),
                kv_measured_at: Some(base.into_std()),
                kv_fresh: true,
            },
        );
        let pending = routing
            .ranks
            .get_mut(&0)
            .unwrap()
            .pending_aborts
            .get_mut("sg-aborted")
            .unwrap();
        pending.observed = true;
        pending.aborted_at = base;
        pending.admitted_at = Some(base);
    }
    sg_client.inner.release_finished(
        BatchAccounting {
            engine_index: 0,
            held: true,
            raw_counts: Some((0, 0)),
            raw_zero_kv: false,
            received_at: base + Duration::from_millis(59),
        },
        &sg_client.inner.registry.lock(),
        std::iter::empty(),
        std::iter::empty(),
    );
    assert_eq!(
        sg_client
            .engine_load(0)
            .expect("inside cache window")
            .active_kv_usage,
        None,
        "cached (0, 0) tail at 59 ms (within SGLang's 60 ms window) must not reconcile"
    );
    sg_client.inner.release_finished(
        BatchAccounting {
            engine_index: 0,
            held: true,
            raw_counts: Some((0, 0)),
            raw_zero_kv: false,
            received_at: base + Duration::from_millis(61),
        },
        &sg_client.inner.registry.lock(),
        std::iter::empty(),
        std::iter::empty(),
    );
    assert_eq!(
        sg_client
            .engine_load(0)
            .expect("past cache window")
            .active_kv_usage,
        Some(0.0),
        "(0, 0) tail at 61 ms (past SGLang's 60 ms window) reconciles pending_aborts"
    );
}

#[test]
fn a_closed_registry_preserves_the_original_shutdown_message() {
    let mut registry = RequestRegistry::<EngineCoreOutput>::default();
    registry.fail_all(Arc::new(Error::ClientClosed {
        message: "output ended".into(),
    }));
    registry.fail_all(Arc::new(Error::EngineCoreDead));
    assert!(matches!(registry.register_utility(1),
        Err(Error::ClientClosed { message }) if message == "output ended"));
}

#[tokio::test]
async fn explicit_abort_during_encoding_prevents_enqueue() {
    use futures::FutureExt;

    let (client, _engines, _ns) = connect_ranks(2, false).await;
    let id = "encoding";
    let original = client.submit(request_for(id, 1)).await.unwrap();
    let first = engines_id(&client, 1);
    client.abort(&first, id).await.unwrap();
    drop(original);
    let result = client
        .submit_encoded(
            request_for(id, 0),
            Vec::new(),
            SHARED,
            &mut || panic!("cancelled Add was queued"),
            |req, layout, engine| {
                client.abort(&first, id).now_or_never().unwrap()?;
                assert!(client.inner.routing.lock().has_inflight(&req.request_id));
                assert!(client
                    .inner
                    .registry
                    .lock()
                    .requests
                    .contains_key(&req.request_id));
                client
                    .abort(&engine.engine_id, id)
                    .now_or_never()
                    .unwrap()?;
                VllmProtocol::encode_add(req, layout)
            },
        )
        .await;
    assert!(matches!(result, Err(Error::RequestStreamClosed { .. })));
    {
        let routing = client.inner.routing.lock();
        assert!(routing.ranks[&0].inflight.is_empty());
        assert!(routing.ranks[&0].is_pending_aborts_empty());
    }

    let result = client
        .submit_encoded(
            request_for("shutdown", 0),
            Vec::new(),
            (true, |_| None),
            &mut || panic!("queued after shutdown"),
            |req, layout, _| {
                client.inner.fail_in_flight(Arc::new(Error::EngineCoreDead));
                VllmProtocol::encode_add(req, layout)
            },
        )
        .await;
    assert!(
        matches!(result, Err(Error::ClientClosed { message }) if message == Error::EngineCoreDead.to_string())
    );
}

#[tokio::test]
async fn unsent_retry_fencing_out_of_order_completion_and_abort_admission() {
    use futures::FutureExt;

    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let engine_id = client.engines()[0].engine_id.clone();

    let orig = client.submit(request_for("retry-fence", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.abort(&engine_id, "retry-fence").await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(orig);
    let (mut retry_rx, retry_attempt) = {
        let mut reg = client.inner.registry.lock();
        let rx = reg.register("retry-fence".to_string(), 1, false).unwrap();
        let attempt = reg.attempt_of("retry-fence");
        (rx, attempt)
    };
    let (_, retry_seq) = client
        .inner
        .select_engine(Some(0), "retry-fence", PLAIN)
        .unwrap();
    let received_at = Instant::now() - Duration::from_millis(1);
    client
        .inner
        .mark_admitted(&engine_id, "retry-fence", retry_seq, retry_attempt);
    let mut dispatcher = Dispatcher {
        inner: client.inner.clone(),
        consecutive_decode_errors: 0,
        non_finite_kv: (None, 0),
    };
    let old_output = |finish_reason| EngineCoreOutput {
        request_id: "retry-fence".into(),
        new_token_ids: vec![7],
        finish_reason,
        ..Default::default()
    };
    dispatcher.route_batch(
        EngineBatch {
            outputs: vec![
                old_output(None),
                old_output(Some(EngineCoreFinishReason::Stop)),
            ],
            finished_request_ids: vec!["retry-fence".into()],
            ..Default::default()
        },
        received_at,
    );
    assert!(client.inner.routing.lock().has_inflight("retry-fence"));
    assert!(
        matches!(retry_rx.try_recv(), Err(mpsc::error::TryRecvError::Empty)),
        "late output for cancelled submission must not deliver to or close a later retry"
    );
    assert!(
        client
            .inner
            .registry
            .lock()
            .requests
            .contains_key("retry-fence"),
        "retry must keep its registry entry"
    );
    send_finish_with_kv(&mut engines[0], "retry-fence", 88, 0, 0.32).await;
    let (delivered, _, _) = tokio::time::timeout(TIMEOUT, retry_rx.recv())
        .await
        .expect("retry output")
        .expect("retry stream open")
        .expect("ok output");
    assert_eq!(delivered.new_token_ids, vec![88]);
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "handed retry retires cleanly"
    );

    let cancelled_prefill = client
        .submit(pd_prefill_request("reuse-plain", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    client.abort(&engine_id, "reuse-plain").await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(cancelled_prefill);
    let (mut plain_rx, plain_attempt) = {
        let mut reg = client.inner.registry.lock();
        let rx = reg.register("reuse-plain".to_string(), 1, false).unwrap();
        let attempt = reg.attempt_of("reuse-plain");
        (rx, attempt)
    };
    let (_, plain_seq) = client
        .inner
        .select_engine(Some(0), "reuse-plain", PLAIN)
        .unwrap();
    let mut reconciler = client.submit(request_for("reconciler", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "reconciler", 1, 0, 0.35).await;
    while reconciler.next().await.is_some() {}
    client
        .inner
        .mark_admitted(&engine_id, "reuse-plain", plain_seq, plain_attempt);
    send_finish_with_kv(&mut engines[0], "reuse-plain", 2, 0, 0.36).await;
    let _ = tokio::time::timeout(TIMEOUT, plain_rx.recv())
        .await
        .unwrap();
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "ordinary retry must not inherit a reconciled transfer-backed abort flag"
    );

    let mut req_b = client.submit(request_for("ooo-b", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let req_a = client.submit(request_for("ooo-a", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.abort(&engine_id, "ooo-a").await.unwrap();
    match tokio::time::timeout(TIMEOUT, engines[0].recv())
        .await
        .expect("ooo-a explicit abort")
        .unwrap()
    {
        EngineInbound::Abort(ids) => assert_eq!(ids, vec!["ooo-a".to_string()]),
        other => panic!("expected explicit Abort for ooo-a, got {other:?}"),
    }
    drop(req_a);
    let mut req_c = client.submit(request_for("ooo-c", 0)).await.unwrap();
    match tokio::time::timeout(TIMEOUT, engines[0].recv())
        .await
        .expect("ooo-c Add")
        .unwrap()
    {
        EngineInbound::Add(req) => assert_eq!(req.request_id, "ooo-c"),
        other => panic!("expected Add for ooo-c, got {other:?}"),
    }
    send_finish_with_kv(&mut engines[0], "ooo-c", 3, 1, 0.40).await;
    while req_c.next().await.is_some() {}
    send_finish_with_kv(&mut engines[0], "ooo-b", 4, 0, 0.39).await;
    while req_b.next().await.is_some() {}
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "earlier post-abort completion C must reconcile A once older B drains"
    );

    let blocked_req = client
        .submit(request_for("writer-blocked", 0))
        .await
        .unwrap();
    match tokio::time::timeout(TIMEOUT, engines[0].recv())
        .await
        .expect("writer-blocked Add")
        .unwrap()
    {
        EngineInbound::Add(req) => assert_eq!(req.request_id, "writer-blocked"),
        other => panic!("expected Add for writer-blocked, got {other:?}"),
    }
    observe_request(&client, "writer-blocked", true);
    let gate = Arc::new(tokio::sync::Barrier::new(2));
    crate::transport::SEND_GATE.set(Some(gate.clone()));
    let abort_fut = client.abort(&engine_id, "writer-blocked");
    tokio::pin!(abort_fut);
    assert!(abort_fut.as_mut().now_or_never().is_none());
    tokio::time::timeout(TIMEOUT, gate.wait()).await.unwrap();
    let pre_admit = send_idle_kv(&mut engines[0], &client, 0.45).await;
    assert_eq!(
        pre_admit.active_kv_usage,
        Some(0.45),
        "stats-only (0, 0) must not reconcile an abort still blocked in the writer"
    );
    gate.wait().await;
    abort_fut.await.unwrap();
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.45),
        "a snapshot received inside send_message predates admission"
    );
    match tokio::time::timeout(TIMEOUT, engines[0].recv())
        .await
        .expect("writer-blocked Abort")
        .unwrap()
    {
        EngineInbound::Abort(ids) => assert_eq!(ids, vec!["writer-blocked".to_string()]),
        other => panic!("expected Abort for writer-blocked, got {other:?}"),
    }
    drop(blocked_req);
    let post_admit = send_idle_kv(&mut engines[0], &client, 0.46).await;
    assert_eq!(
        post_admit.active_kv_usage,
        Some(0.0),
        "stats-only (0, 0) after writer admission reconciles the cancelled abort"
    );
}

#[tokio::test]
async fn dropped_stream_retry_abort_generation_writer_seq_and_overflow_isolation() {
    use futures::FutureExt;

    {
        let mut registry = RequestRegistry::<<VllmProtocol as EngineProtocol>::Output>::default();
        let rx = registry
            .register("drop-race".to_string(), 1, false)
            .unwrap();
        let attempt = registry.attempt_of("drop-race");
        registry.mark_queued("drop-race", attempt, Instant::now());
        drop(rx);
        let frames = batch(
            0,
            EngineCoreOutput {
                request_id: "drop-race".into(),
                new_token_ids: vec![1],
                ..Default::default()
            },
        );
        let output = VllmProtocol::decode_batch(&frames, &Default::default())
            .unwrap()
            .outputs
            .into_iter()
            .next()
            .unwrap();
        registry.route(output, Instant::now());
        assert!(
            matches!(
                registry.register("drop-race".to_string(), 1, false),
                Err(Error::DuplicateRequestId { .. })
            ),
            "nonterminal send failure must keep registration reserved until forward_abort runs"
        );
    }

    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let engine_id = client.engines()[0].engine_id.clone();

    let first_x = client.submit(pd_prefill_request("dup-x", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.abort(&engine_id, "dup-x").await.unwrap();
    engines[0].recv_request().await.unwrap();
    let old_gen = client.inner.routing.lock().ranks[&0].pending_aborts["dup-x"].abort_gen;
    client
        .inner
        .routing
        .lock()
        .ranks
        .get_mut(&0)
        .unwrap()
        .overflow_ids
        .words = vec![u64::MAX; 1024];
    let retry = client.submit(request_for("dup-x", 0)).await.unwrap();
    client
        .inner
        .routing
        .lock()
        .ranks
        .get_mut(&0)
        .unwrap()
        .overflow_ids
        .words
        .clear();
    let EngineInbound::Add(req) = engines[0].recv().await.unwrap() else {
        panic!("expected retry")
    };
    let wire = req.request_id;
    assert_ne!(wire, "dup-x");
    assert_eq!(retry.request_id(), "dup-x");
    client.abort(&engine_id, "dup-x").await.unwrap();
    assert!(
        matches!(engines[0].recv().await.unwrap(), EngineInbound::Abort(ids) if ids == [wire.as_str()])
    );
    let mut dispatcher = Dispatcher {
        inner: client.inner.clone(),
        consecutive_decode_errors: 0,
        non_finite_kv: (None, 0),
    };
    let mut finish = |id: &str, reason| {
        dispatcher.route_batch(
            EngineBatch {
                outputs: vec![EngineCoreOutput {
                    request_id: id.into(),
                    finish_reason: Some(reason),
                    ..Default::default()
                }],
                load: Some(EngineLoad {
                    kv_cache_usage: 0.6,
                    ..Default::default()
                }),
                ..Default::default()
            },
            Instant::now(),
        );
        client.engine_load(0).unwrap().active_kv_usage
    };
    assert_eq!(finish("dup-x", EngineCoreFinishReason::Error), None);
    assert_eq!(finish(&wire, EngineCoreFinishReason::Stop), Some(0.0));
    drop((first_x, retry));

    let (_, seq_new) = client.inner.select_engine(Some(0), "dup-x", PLAIN).unwrap();
    client.inner.mark_admitted(&engine_id, "dup-x", seq_new, 0);
    let rec_new = client.inner.release_one(&engine_id, "dup-x", STARTED);
    client
        .inner
        .mark_abort_queued(&engine_id, "dup-x", rec_new, Instant::now());
    client.inner.mark_abort_admitted(
        &engine_id,
        "dup-x",
        AbortRecorded::Tracked(old_gen),
        Instant::now(),
    );
    assert!(
        client.inner.routing.lock().ranks[&0].pending_aborts["dup-x"]
            .admitted_at
            .is_none()
    );
    let admitted_at = Instant::now();
    let racing_idle = send_idle_kv(&mut engines[0], &client, 0.22).await;
    assert_eq!(racing_idle.active_kv_usage, Some(0.22));
    client.inner.release_finished(
        BatchAccounting {
            engine_index: 0,
            held: true,
            raw_counts: None,
            raw_zero_kv: false,
            received_at: Instant::now(),
        },
        &client.inner.registry.lock(),
        std::iter::empty(),
        std::iter::empty(),
    );
    client
        .inner
        .mark_abort_admitted(&engine_id, "dup-x", rec_new, admitted_at);
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "mark_abort_admitted must reconcile a racing (0, 0) report preserved across control-only batches"
    );

    let mut req_b = client.submit(request_for("seq-b", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let req_x1 = client.submit(request_for("seq-x", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();

    client.set_input_queue_limit(1, 1);
    let hold_writer = client.inner.reserve_input(1).await;
    {
        let abort_x = client.abort(&engine_id, "seq-x");
        tokio::pin!(abort_x);
        assert!(abort_x.as_mut().now_or_never().is_none());
    }
    drop(req_x1);
    {
        let submit_a = client.submit(pd_prefill_request("seq-a", 0));
        tokio::pin!(submit_a);
        assert!(submit_a.as_mut().now_or_never().is_none());
    }
    let retry_x2 = client.submit(request_for("seq-x", 0));
    tokio::pin!(retry_x2);
    assert!(retry_x2.as_mut().now_or_never().is_none());

    let retry_id = client.inner.registry.lock().retry_ids["seq-x"].clone();
    send_finish_with_kv(&mut engines[0], "seq-x", 5, 1, 0.30).await;
    send_finish_with_kv(&mut engines[0], "seq-b", 6, 0, 0.29).await;
    while req_b.next().await.is_some() {}
    {
        let routing = client.inner.routing.lock();
        let rank = routing.ranks.get(&0).unwrap();
        assert!(
            rank.pending_aborts.contains_key("seq-a"),
            "delayed finish of cancelled X must not advance sequence past abandoned A"
        );
        assert!(
            rank.transfer_backed_aborts.contains_key("seq-a"),
            "delayed finish of cancelled X must not erase A's transfer-backed marker"
        );
        assert!(
            rank.inflight.contains_key(&retry_id),
            "delayed finish of cancelled X must leave unadmitted retry X queued"
        );
    }
    assert_eq!(client.engine_load(0).unwrap().active_kv_usage, Some(0.29));

    drop(hold_writer);
    let mut x2_stream = tokio::time::timeout(TIMEOUT, retry_x2)
        .await
        .expect("retry X2 admitted")
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        loop {
            if let EngineInbound::Add(req) = engines[0].recv().await.unwrap() {
                if req.request_id == retry_id {
                    break;
                }
            }
        }
    })
    .await
    .unwrap();
    send_finish_with_kv(&mut engines[0], retry_id, 9, 0, 0.28).await;
    while x2_stream.next().await.is_some() {}
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "actual completion of post-abort retry X2 reconciles A"
    );

    let prefill_z = client.submit(pd_prefill_request("ovf-z", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    observe_request(&client, "ovf-z", true);
    client.abort(&engine_id, "ovf-z").await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(prefill_z);
    let reconciled_z = send_idle_kv(&mut engines[0], &client, 0.33).await;
    assert_eq!(reconciled_z.active_kv_usage, Some(0.0));
    let mut plain_z = client.submit(request_for("ovf-z", 0)).await.unwrap();
    let EngineInbound::Add(retry) = engines[0].recv().await.unwrap() else {
        panic!("expected retry")
    };
    assert_ne!(retry.request_id, "ovf-z");
    for i in 0..=MAX_PENDING_ABORTS_PER_RANK {
        let id = format!("unrelated-{i}");
        let (_, seq) = client.inner.select_engine(Some(0), &id, PLAIN).unwrap();
        client.inner.mark_admitted(&engine_id, &id, seq, 0);
        let rec = client.inner.release_one(&engine_id, &id, STARTED);
        let now = Instant::now();
        client.inner.mark_abort_queued(&engine_id, &id, rec, now);
        client.inner.mark_abort_admitted(&engine_id, &id, rec, now);
    }
    send_finish_with_kv(&mut engines[0], retry.request_id, 11, 0, 0.32).await;
    while plain_z.next().await.is_some() {}
    assert!(
        !client
            .inner
            .routing
            .lock()
            .ranks
            .get(&0)
            .unwrap()
            .kv_pinned_by_transfer,
        "unrelated abort overflow must not resurrect a reconciled transfer marker"
    );

    let cleared_ovf = send_idle_kv(&mut engines[0], &client, 0.31).await;
    assert_eq!(cleared_ovf.active_kv_usage, Some(0.0));

    let req_old_a = client.submit(request_for("lb-a", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.abort(&engine_id, "lb-a").await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(req_old_a);

    let req_lb_x1 = client.submit(request_for("lb-x", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.abort(&engine_id, "lb-x").await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(req_lb_x1);

    let mut req_lb_x2 = client.submit(request_for("lb-x", 0)).await.unwrap();
    let EngineInbound::Add(retry) = engines[0].recv().await.unwrap() else {
        panic!("expected retry")
    };
    assert_ne!(retry.request_id, "lb-x");
    engines[0]
        .send_output(finished_output("lb-x"))
        .await
        .unwrap();
    send_finish_with_kv(&mut engines[0], retry.request_id, 12, 0, 0.30).await;
    let output = req_lb_x2.next().await.unwrap().unwrap();
    assert_eq!(output.request_id(), "lb-x");
    assert_eq!(output.new_token_ids, [12]);
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "the retry completion reconciles the earlier cancellation"
    );

    let (_, stale_seq) = client
        .inner
        .select_engine(Some(0), "stale-add", PLAIN)
        .unwrap();
    client.inner.release_one(&engine_id, "stale-add", None);
    let (_retry_rx, retry_attempt) = {
        let mut reg = client.inner.registry.lock();
        let rx = reg.register("stale-add".to_string(), 1, false).unwrap();
        let attempt = reg.attempt_of("stale-add");
        (rx, attempt)
    };
    let (_, retry_seq) = client
        .inner
        .select_engine(Some(0), "stale-add", PLAIN)
        .unwrap();
    client.inner.mark_admitted(
        &engine_id,
        "stale-add",
        stale_seq,
        retry_attempt.saturating_sub(1),
    );
    assert!(
        !client
            .inner
            .registry
            .lock()
            .is_queued_for_engine("stale-add", Instant::now()),
        "stale attempt must not flip queued_for_engine on newer retry"
    );
    assert!(
        client.inner.routing.lock().ranks[&0].inflight["stale-add"]
            .admitted_at
            .is_none(),
        "stale seq must not flip handed on newer retry"
    );
    client
        .inner
        .mark_admitted(&engine_id, "stale-add", retry_seq, retry_attempt);
    assert!(client
        .inner
        .registry
        .lock()
        .is_queued_for_engine("stale-add", Instant::now()));
    assert!(client.inner.routing.lock().ranks[&0].inflight["stale-add"]
        .admitted_at
        .is_some());
    client.inner.release_one(&engine_id, "stale-add", None);
    client.inner.registry.lock().retire("stale-add");
}

#[tokio::test]
async fn clear_confirmed_idle_ignores_a_request_that_already_finished() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let engine_id = engines_id(&client, 0);

    let mut fast = client.submit(request_for("fast", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "fast", 7, 1, 0.65).await;
    while fast.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("idle snapshot")
            .active_kv_usage,
        Some(0.0)
    );

    client.inner.mark_admitted(&engine_id, "fast", 1, 1);
    assert_eq!(
        client.engine_load(0).expect("still idle").active_kv_usage,
        Some(0.0),
        "a fast completion racing mark_admitted must preserve active_kv_usage = Some(0.0)"
    );

    let (_, live_seq) = client.inner.select_engine(Some(0), "live", PLAIN).unwrap();
    client.inner.mark_admitted(&engine_id, "live", live_seq, 0);
    assert_eq!(
        client.engine_load(0).expect("cleared idle").active_kv_usage,
        None,
        "an in-flight request handed to the engine clears the confirmed-idle override"
    );
    client.inner.release_one(&engine_id, "live", None);
}

#[tokio::test]
async fn leaving_confirmed_idle_does_not_resurrect_stale_active_kv_usage() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let engine_id = engines_id(&client, 0);

    let mut fast = client.submit(request_for("fast", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "fast", 7, 1, 0.65).await;
    while fast.next().await.is_some() {}
    let idle = client.engine_load(0).expect("confirmed idle snapshot");
    assert_eq!(
        (idle.kv_cache_usage, idle.active_kv_usage),
        (0.65, Some(0.0))
    );

    let mut live = client.submit(request_for("live", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let after_admit = client.engine_load(0).expect("load after mark_admitted");
    assert_eq!(
        (after_admit.kv_cache_usage, after_admit.active_kv_usage),
        (0.65, None),
        "mark_admitted leaving Idle::Confirmed must not resurrect stale pre-idle active KV"
    );

    let post_step = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                kv_cache_usage: 0.22,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.22,
    )
    .await;
    assert_eq!(post_step.active_kv_usage, Some(0.22));

    send_finish_with_kv(&mut engines[0], "live", 8, 1, 0.65).await;
    while live.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("re-confirmed idle")
            .active_kv_usage,
        Some(0.0)
    );

    {
        let registry = client.inner.registry.lock();
        client.inner.release_finished(
            BatchAccounting {
                engine_index: 0,
                held: true,
                raw_counts: None,
                raw_zero_kv: false,
                received_at: Instant::now(),
            },
            &registry,
            [("handoff-oob", true, true)],
            std::iter::empty(),
        );
    }
    let after_handoff = client
        .engine_load(0)
        .expect("load after stats-less handoff");
    assert_eq!(
        (after_handoff.kv_cache_usage, after_handoff.active_kv_usage),
        (0.65, None),
        "stats-less handoff leaving Idle::Confirmed must not resurrect stale active KV"
    );

    let _ = send_idle_kv(&mut engines[0], &client, 0.0).await;
    let mid_idle = send_idle_kv(&mut engines[0], &client, 0.65).await;
    assert_eq!(mid_idle.active_kv_usage, Some(0.0));

    client
        .inner
        .select_engine(Some(0), "queued-abort", PLAIN)
        .unwrap();
    client
        .inner
        .select_engine(Some(0), "queued-peer", PLAIN)
        .unwrap();
    assert_eq!(
        client
            .engine_load(0)
            .expect("still confirmed idle")
            .active_kv_usage,
        Some(0.0)
    );
    client
        .inner
        .release_one(&engine_id, "queued-abort", Some(RequestProgress::default()));
    let after_abort = client.engine_load(0).expect("load after pre-admit abort");
    assert_eq!(
        (after_abort.kv_cache_usage, after_abort.active_kv_usage),
        (0.65, None),
        "release_one abort leaving Idle::Confirmed must not resurrect stale active KV"
    );
    client.inner.release_one(&engine_id, "queued-peer", None);
}

#[tokio::test]
async fn an_out_of_band_finish_without_a_terminal_output_ends_the_request() {
    let (client, mut engine, _ns) = connect().await;
    let mut stream = client.submit(request_for("req-1", 0)).await.unwrap();
    engine.recv_request().await.unwrap();

    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: Vec::new(),
        finished_requests: Some(std::collections::BTreeSet::from(["req-1".to_string()])),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
        .await
        .unwrap();

    let end = tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .expect("the out-of-band finish should end the stream");
    assert!(
        matches!(end, Some(Err(Error::RequestStreamClosed { .. }))),
        "an out-of-band finish without an output closes the stream as an error: {end:?}"
    );
    assert!(stream.next().await.is_none());
    assert!(
        !client.inner.routing.lock().has_inflight("req-1"),
        "the out-of-band finish should free the request's slot"
    );
}

#[tokio::test]
async fn a_terminal_output_alone_frees_its_slot_and_no_other() {
    let (client, mut engine, _ns) = connect().await;
    let mut done = client.submit(request_for("done", 0)).await.unwrap();
    let _held = client.submit(request_for("held", 0)).await.unwrap();
    engine.recv_request().await.unwrap();
    engine.recv_request().await.unwrap();

    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "done".into(),
            new_token_ids: vec![7],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        finished_requests: None,
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
        .await
        .unwrap();

    let last = tokio::time::timeout(TIMEOUT, done.next())
        .await
        .expect("the terminal output should arrive")
        .unwrap()
        .unwrap();
    assert!(last.finished());
    assert!(
        done.next().await.is_none(),
        "the terminal output ends the stream"
    );
    let routing = client.inner.routing.lock();
    assert!(
        !routing.has_inflight("done"),
        "the terminal output should free the request's slot"
    );
    assert!(
        routing.has_inflight("held"),
        "a request the step did not finish keeps its slot"
    );
}

#[tokio::test]
async fn a_finish_named_twice_or_for_a_stranger_retires_at_most_once() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;
    let mut twice = client.submit(request_for("twice", 0)).await.unwrap();
    let _held = client.submit(request_for("held", 0)).await.unwrap();
    engines[0].recv().await.unwrap();
    engines[0].recv().await.unwrap();

    let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "twice".into(),
            new_token_ids: vec![7],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        finished_requests: Some(std::collections::BTreeSet::from([
            "twice".to_string(),
            "stranger".to_string(),
        ])),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
        .await
        .unwrap();
    while tokio::time::timeout(TIMEOUT, twice.next())
        .await
        .expect("the stream should end")
        .is_some()
    {}

    let _next = unpinned_request_lands_on(&client, &mut engines[1], "next").await;
    let routing = client.inner.routing.lock();
    assert!(!routing.has_inflight("twice"));
    assert!(routing.has_inflight("held"));
}

#[tokio::test]
async fn selection_and_release_race_without_deadlocking() {
    // Selection and release took two mutexes in opposite orders, so a submit racing the release of
    // a rank's last request deadlocked (parking_lot has no timeout or poisoning); this stress test
    // trips its deadline on that version.
    const THREADS: usize = 8;
    const ITERATIONS: usize = 2_000;

    let (client, _engines, _ns) = connect_ranks(4, false).await;
    let inner = client.inner.clone();
    let completed = Arc::new(AtomicUsize::new(0));

    // Plain threads, not tasks: a regression must not be able to wedge the runtime this test is
    // waiting on.
    let workers: Vec<_> = (0..THREADS)
        .map(|thread| {
            let inner = inner.clone();
            let completed = completed.clone();
            std::thread::spawn(move || {
                for iteration in 0..ITERATIONS {
                    let request_id = format!("race-{thread}-{iteration}");
                    let (position, _) = inner.select_engine(None, &request_id, PLAIN).unwrap();
                    inner.release_one(&inner.engines[position].engine_id, &request_id, None);
                }
                completed.fetch_add(1, Ordering::Release);
            })
        })
        .collect();

    let deadline = Instant::now() + TIMEOUT;
    while completed.load(Ordering::Acquire) < THREADS {
        assert!(
            Instant::now() < deadline,
            "selection racing release deadlocked"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    for worker in workers {
        worker.join().unwrap();
    }

    let routing = inner.routing.lock();
    assert!(routing.all_inflight_empty());
}

fn engines_id(client: &EngineCoreClient, engine_index: u32) -> EngineId {
    client
        .engines()
        .iter()
        .find(|engine| engine.engine_id.engine_index() == Some(engine_index))
        .expect("connected rank")
        .engine_id
        .clone()
}

#[tokio::test]
async fn dropping_stream_sends_abort() {
    let (client, mut engine, _ns) = connect().await;
    let stream = client
        .submit(EngineCoreRequest {
            request_id: "req-abort".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    let add = engine.recv_request().await.unwrap();
    assert_eq!(add[0].as_ref(), b"\x00");

    drop(stream); // not finished -> auto-abort

    let abort = engine.recv_request().await.unwrap();
    assert_eq!(abort[0].as_ref(), b"\x01"); // Abort
    let ids: Vec<String> = decode_msgpack(abort[1].as_ref()).unwrap();
    assert_eq!(ids, vec!["req-abort".to_string()]);
}

#[tokio::test]
async fn engine_dead_fails_inflight_requests() {
    let (client, mut engine, _ns) = connect().await;
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "r".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    engine.recv_request().await.unwrap();

    engine
        .send_output(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
        .await
        .unwrap();

    let result = stream.next().await.expect("an error item");
    assert!(matches!(result, Err(Error::Shared(_))));
}

#[tokio::test]
async fn persistent_decode_errors_fail_inflight_requests() {
    let (client, mut engine, _ns) = connect().await;
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "r".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    engine.recv_request().await.unwrap();

    let mut retired = Box::pin(client.submit(request_for("parked", 0)));
    assert!(retired.as_mut().now_or_never().is_none());
    engine.recv_request().await.unwrap();
    engine.send_output(finished_output("parked")).await.unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while client.inner.routing.lock().has_inflight("parked") {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let mut parked = Box::pin(client.submit(request_for("parked", 0)));
    assert!(parked.as_mut().now_or_never().is_none());
    engine.recv_request().await.unwrap();

    for _ in 0..MAX_CONSECUTIVE_DECODE_ERRORS {
        engine
            .send_output(vec![Bytes::from_static(b"\xc1")])
            .await
            .unwrap();
    }

    let result = stream.next().await.expect("an error item");
    assert!(matches!(result, Err(Error::Shared(_))), "{result:?}");
    drop(retired);
    client
        .abort(&engines_id(&client, 0), "probe")
        .await
        .unwrap();
    assert!(matches!(engine.recv().await.unwrap(), EngineInbound::Abort(ids) if ids == ["probe"]));
    drop(parked);
    assert!(
        matches!(tokio::time::timeout(TIMEOUT, engine.recv()).await.unwrap().unwrap(),
        EngineInbound::Abort(ids) if ids == ["parked"])
    );
}

#[tokio::test]
async fn persistent_decode_errors_leave_the_last_message_out_of_the_request_error() {
    let (client, mut engine, _ns) = connect().await;
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "r".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    engine.recv_request().await.unwrap();

    for _ in 0..MAX_CONSECUTIVE_DECODE_ERRORS {
        engine
            .send_output(vec![Bytes::from_static(b"\xaaframe-text")])
            .await
            .unwrap();
    }

    let error = match stream.next().await.expect("an error item") {
        Err(error @ Error::Shared(_)) => error,
        other => panic!("expected the shared terminal error, got {other:?}"),
    };
    let text = error.to_string();
    assert!(
        !text.contains("frame-text"),
        "the request error holds the message: {text}"
    );
    assert!(
        text.contains("consecutive output messages undecodable"),
        "{text}"
    );
}

#[tokio::test]
async fn tokenspeed_client_submits_and_streams() {
    use crate::protocol::tokenspeed::{
        output::BatchTokenIDOutSlim,
        request::{TokenSpeedRequestType, TokenizedGenerateReqInput},
        sampling::SamplingParams,
    };

    let (client, mut engine, _ns) = connect_wire::<TokenSpeedProtocol>().await;

    let request = TokenizedGenerateReqInput {
        rid: "ts-1".to_string(),
        input_ids: vec![1, 2, 3],
        sampling_params: SamplingParams {
            max_new_tokens: Some(4),
            ..SamplingParams::default()
        },
        stream: true,
        ..TokenizedGenerateReqInput::default()
    };
    let mut stream = client.submit(request).await.unwrap();

    let frames = engine.recv_request().await.unwrap();
    assert_eq!(
        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
        Some(TokenSpeedRequestType::Add)
    );
    let received: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).unwrap();
    assert_eq!(received.rid, "ts-1");
    assert_eq!(received.input_ids, vec![1, 2, 3]);

    let chunk = BatchTokenIDOutSlim {
        rids: vec!["ts-1".into()],
        output_ids: vec![vec![10]],
        finished_reasons: vec![String::new()],
        prompt_tokens: vec![3],
        completion_tokens: vec![1],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        ..Default::default()
    };
    let done = BatchTokenIDOutSlim {
        rids: vec!["ts-1".into()],
        output_ids: vec![vec![11]],
        finished_reasons: vec!["stop".into()],
        prompt_tokens: vec![3],
        completion_tokens: vec![2],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        ..Default::default()
    };
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&chunk).unwrap())])
        .await
        .unwrap();
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&done).unwrap())])
        .await
        .unwrap();

    let first = stream.next().await.unwrap().unwrap();
    assert_eq!(first.output_ids, vec![10]);
    assert!(!first.finished());
    let second = stream.next().await.unwrap().unwrap();
    assert_eq!(second.output_ids, vec![11]);
    assert_eq!(second.finish_reason.as_deref(), Some("stop"));
    assert!(second.finished());
    assert!(stream.next().await.is_none());
}

/// A launcher that knows the engine's scheduler statistics are on tells
/// the client so: the wire counts as step-reporting from the start, before
/// any batch, and the first request's silence counts from its dispatch;
/// a client told nothing waits for a stats-only step batch to say so.
#[tokio::test]
async fn a_client_told_its_engine_reports_steps_is_step_reporting_before_any_batch() {
    let (client, mut engine, _ns) = connect().await;
    assert!(
        !client.reports_steps(),
        "told nothing and shown nothing: a token-batch wire until shown otherwise"
    );
    client.note_reports_steps();
    assert!(
        client.reports_steps(),
        "the launcher's word holds before any batch"
    );
    let _stream = client.submit(request_for("req-1", 0)).await.unwrap();
    engine.recv_request().await.unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    let silence = client.output_silence().expect("a request is in flight");
    assert!(
        silence >= Duration::from_millis(70) && client.reports_steps(),
        "the first request's silence is the scheduler's own from its dispatch: {silence:?}"
    );
    assert_eq!(client.prefill_pending_tokens(), 3);
}

#[tokio::test]
async fn a_request_reported_at_intervals_counts_no_silence() {
    use crate::protocol::tokenspeed::{
        output::BatchTokenIDOutSlim, request::TokenizedGenerateReqInput, sampling::SamplingParams,
    };
    let (client, mut engine, _ns) = connect_wire::<TokenSpeedProtocol>().await;
    let request =
        |rid: &str, input_ids: Vec<u32>, stream: bool, stream_interval| TokenizedGenerateReqInput {
            rid: rid.to_string(),
            input_ids,
            sampling_params: SamplingParams {
                max_new_tokens: Some(4),
                stream_interval,
                ..SamplingParams::default()
            },
            stream,
            ..TokenizedGenerateReqInput::default()
        };
    let done = |rid: &str, prompt_tokens: u32| BatchTokenIDOutSlim {
        rids: vec![rid.into()],
        output_ids: vec![vec![11]],
        finished_reasons: vec!["stop".into()],
        prompt_tokens: vec![prompt_tokens],
        completion_tokens: vec![1],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        ..Default::default()
    };

    let mut unstreamed = client
        .submit(request("ts-end", vec![1, 2, 3], false, None))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(client.output_silence(), None, "reported at its end only");
    assert_eq!(
        client.prefill_pending_tokens(),
        3,
        "its prompt is pending prefill all the same"
    );
    let mut spaced = client
        .submit(request("ts-spaced", vec![4, 5], true, Some(8)))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    assert_eq!(client.output_silence(), None, "streamed at an interval");
    assert_eq!(client.prefill_pending_tokens(), 5);
    let mut streamed = client
        .submit(request("ts-step", vec![6], true, None))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    let at_dispatch = client
        .output_silence()
        .expect("a request reported every step is in flight");
    assert!(
        at_dispatch < Duration::from_millis(150),
        "counted from its own dispatch: {at_dispatch:?}"
    );
    assert_eq!(client.prefill_pending_tokens(), 6);
    engine
        .send_output(vec![Bytes::from(
            encode_msgpack(&done("ts-step", 1)).unwrap(),
        )])
        .await
        .unwrap();
    assert!(streamed.next().await.unwrap().unwrap().finished());
    assert!(streamed.next().await.is_none());
    assert_eq!(
        client.output_silence(),
        None,
        "the requests left are reported at intervals"
    );
    assert_eq!(
        client.prefill_pending_tokens(),
        5,
        "the ended request's prompt settled; the others' stand"
    );
    for (rid, stream, prompt_tokens) in [
        ("ts-end", &mut unstreamed, 3),
        ("ts-spaced", &mut spaced, 2),
    ] {
        engine
            .send_output(vec![Bytes::from(
                encode_msgpack(&done(rid, prompt_tokens)).unwrap(),
            )])
            .await
            .unwrap();
        assert!(stream.next().await.unwrap().unwrap().finished());
        assert!(stream.next().await.is_none());
    }
    assert_eq!(client.prefill_pending_tokens(), 0);
    assert_eq!(client.output_silence(), None);
}

#[tokio::test]
async fn an_sglang_request_reported_at_intervals_counts_no_silence() {
    use crate::protocol::sglang::{
        output::{BatchEmbeddingSlimOutput, BatchTokenIDSlimOutput},
        request::{SglangRequest, TokenizedEmbeddingReqInput, TokenizedGenerateReqInput},
        sampling::SamplingParams,
    };
    let (client, mut engine, _ns) = connect_wire::<SglangProtocol>().await;
    let generate = |rid: &str, input_ids: Vec<u32>, stream: bool, stream_interval| {
        SglangRequest::Generate(TokenizedGenerateReqInput {
            rid: rid.to_string(),
            input_ids,
            sampling_params: SamplingParams {
                max_new_tokens: Some(4),
                stream_interval,
                ..SamplingParams::default()
            },
            stream,
            ..TokenizedGenerateReqInput::default()
        })
    };
    let done = |rid: &str, prompt_tokens: u32| BatchTokenIDSlimOutput {
        rids: vec![rid.into()],
        output_ids: vec![vec![11]],
        finished_reasons: vec!["stop".into()],
        finished_messages: vec![None],
        finished_matched: vec![None],
        prompt_tokens: vec![prompt_tokens],
        completion_tokens: vec![1],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        finished_status: vec![None],
        ..Default::default()
    };

    let mut unstreamed = client
        .submit(generate("sg-end", vec![1, 2, 3], false, None))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(client.output_silence(), None, "reported at its end only");
    assert_eq!(client.prefill_pending_tokens(), 3);
    let mut spaced = client
        .submit(generate("sg-spaced", vec![4, 5], true, Some(8)))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    assert_eq!(client.output_silence(), None, "streamed at an interval");
    assert_eq!(client.prefill_pending_tokens(), 5);
    let mut embed = client
        .submit(SglangRequest::Embed(TokenizedEmbeddingReqInput {
            rid: "sg-embed".to_string(),
            input_ids: vec![6, 7],
            ..TokenizedEmbeddingReqInput::default()
        }))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    let at_dispatch = client
        .output_silence()
        .expect("an embedding in flight is owed its output");
    assert!(
        at_dispatch < Duration::from_millis(150),
        "counted from its own dispatch: {at_dispatch:?}"
    );
    assert_eq!(client.prefill_pending_tokens(), 7);
    let result = BatchEmbeddingSlimOutput {
        rids: vec!["sg-embed".into()],
        embeddings: vec![vec![0.5]],
        prompt_tokens: vec![2],
        cached_tokens: vec![0],
        finished_reasons: vec!["stop".into()],
        finished_messages: vec![None],
        finished_status: vec![None],
        ..Default::default()
    };
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&result).unwrap())])
        .await
        .unwrap();
    assert!(embed.next().await.unwrap().unwrap().finished());
    assert!(embed.next().await.is_none());
    assert_eq!(
        client.output_silence(),
        None,
        "the generations left are reported at intervals"
    );
    assert_eq!(client.prefill_pending_tokens(), 5);
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mut streamed = client
        .submit(generate("sg-step", vec![8], true, None))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    let at_dispatch = client
        .output_silence()
        .expect("a streaming generation at an interval of one is owed every step");
    assert!(
        at_dispatch < Duration::from_millis(150),
        "counted from its own dispatch: {at_dispatch:?}"
    );
    assert_eq!(client.prefill_pending_tokens(), 6);
    engine
        .send_output(vec![Bytes::from(
            encode_msgpack(&done("sg-step", 1)).unwrap(),
        )])
        .await
        .unwrap();
    assert!(streamed.next().await.unwrap().unwrap().finished());
    assert!(streamed.next().await.is_none());
    assert_eq!(client.output_silence(), None);
    assert_eq!(client.prefill_pending_tokens(), 5);
    for (rid, stream, prompt_tokens) in [
        ("sg-end", &mut unstreamed, 3),
        ("sg-spaced", &mut spaced, 2),
    ] {
        engine
            .send_output(vec![Bytes::from(
                encode_msgpack(&done(rid, prompt_tokens)).unwrap(),
            )])
            .await
            .unwrap();
        assert!(stream.next().await.unwrap().unwrap().finished());
        assert!(stream.next().await.is_none());
    }
    assert_eq!(client.prefill_pending_tokens(), 0);
    assert_eq!(client.output_silence(), None);
}

#[tokio::test]
async fn first_submit_wakes_the_paused_lockstep_group() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    let _stream = client.submit(request_for("req-1", 1)).await.unwrap();

    match engines[1].recv().await.unwrap() {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "req-1"),
        other => panic!("rank 1 expected the Add, got {other:?}"),
    }
    assert_eq!(next_wake(&mut engines[0]).await, 1);
    assert_eq!(next_wake(&mut engines[1]).await, 1);
}

/// Every submit to a lockstep group wakes it with a FRESH wave number: ranks bump their own
/// `current_wave` as they park and an engine drops any wave below its own, so a reused number is
/// silently discarded.
#[tokio::test]
async fn every_wake_names_a_wave_the_ranks_will_accept() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    let _first = client.submit(request_for("req-1", 1)).await.unwrap();
    let first = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, first);

    // The group drains the wave and parks, moving on to `first + 1`, but the client has not heard
    // yet; its next wake must still outrank the engines' self-increment.
    let _second = client.submit(request_for("req-2", 0)).await.unwrap();
    let second = next_wake(&mut engines[0]).await;
    assert!(
        second > first,
        "wake {second} does not outrank the parked ranks at {}",
        first + 1
    );
    assert_eq!(next_wake(&mut engines[1]).await, second);

    let ahead = second + 5;
    engines[0]
        .send_output(wave_control(0, DpControlMessage::WaveComplete(ahead)))
        .await
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while *client.inner.wave.as_ref().unwrap().lock() <= ahead {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the reported wave never reached the clock");

    let _third = client.submit(request_for("req-3", 1)).await.unwrap();
    let third = next_wake(&mut engines[0]).await;
    assert!(
        third > ahead,
        "wake {third} does not clear the rank already on {ahead}"
    );
}

async fn next_wake(engine: &mut MockEngine) -> u64 {
    loop {
        match engine.recv().await.unwrap() {
            EngineInbound::StartDpWave {
                wave,
                exclude_engine_index,
            } => {
                assert_eq!(exclude_engine_index, None);
                return wave;
            }
            EngineInbound::Add(_) => continue,
            other => panic!("expected a wake or an Add, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn independent_ranks_are_never_woken() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;

    let _first = client.submit(request_for("req-1", 1)).await.unwrap();
    let _second = client.submit(request_for("req-2", 0)).await.unwrap();

    match engines[0].recv().await.unwrap() {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "req-2"),
        other => panic!("independent rank expected only its Add, got {other:?}"),
    }
}

#[tokio::test]
async fn a_ranks_start_wave_request_wakes_the_whole_group() {
    let (_client, mut engines, _ns) = connect_ranks(2, true).await;

    // The rank is ahead of the client's clock (it self-incremented on its
    // way out of the last wave), which is exactly the stale-wake trap.
    let requested = 7;
    engines[0]
        .send_output(wave_control(0, DpControlMessage::StartWave(requested)))
        .await
        .unwrap();

    assert!(next_wake(&mut engines[0]).await >= requested);
    assert!(next_wake(&mut engines[1]).await >= requested);
}

#[tokio::test]
async fn wave_complete_updates_the_clock_without_waking() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    engines[0]
        .send_output(wave_control(0, DpControlMessage::WaveComplete(3)))
        .await
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while *client.inner.wave.as_ref().unwrap().lock() <= 3 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the drained wave never reached the clock");

    let _stream = client.submit(request_for("req-1", 1)).await.unwrap();
    assert!(next_wake(&mut engines[0]).await > 3);
}

#[tokio::test]
async fn a_wave_drained_while_a_handed_prompt_is_unanswered_wakes_the_group_again() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    let (mut stream, first) = submitted_to_the_group(&client, &mut engines, "req-1", 0).await;

    let again = drained_then_woken_again(&mut engines, first, "its drain").await;

    answered_prompt_leaves_the_group_parked(&client, &mut engines, &mut stream, "req-1", 0, again)
        .await;

    let (_second, second) = submitted_to_the_group(&client, &mut engines, "req-2", 1).await;
    drained_then_woken_again(&mut engines, second, "the second prompt's drain").await;
}

#[tokio::test]
async fn a_holder_whose_add_is_still_unread_after_the_rewoken_wave_is_woken_again() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    let (mut stream, first) = submitted_to_the_group(&client, &mut engines, "req-1", 0).await;

    let again = drained_then_woken_again(&mut engines, first, "the first park's drain").await;
    let once_more = drained_then_woken_again(&mut engines, again, "the second park's drain").await;

    answered_prompt_leaves_the_group_parked(
        &client,
        &mut engines,
        &mut stream,
        "req-1",
        0,
        once_more,
    )
    .await;
}

#[tokio::test]
async fn a_split_park_with_a_prompt_unanswered_rewakes_the_group() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    let _stream = client.submit(request_for("req-1", 1)).await.unwrap();
    let wake = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wake);

    engines[0]
        .send_output(wave_control(0, DpControlMessage::WaveComplete(wake)))
        .await
        .unwrap();

    let rewake = tokio::time::timeout(TIMEOUT, next_wake(&mut engines[0]))
        .await
        .expect("a park with a request in flight did not re-wake the group");
    assert!(
        rewake > wake + 1,
        "re-wake {rewake} is not accepted by the rank parked on {}",
        wake + 1
    );
    assert_eq!(next_wake(&mut engines[1]).await, rewake);
}

#[tokio::test]
async fn a_rewake_fires_once_per_park_and_not_below_the_submits_wave() {
    async fn assert_quiet(engines: &mut [MockEngine], why: &str) {
        for engine in engines {
            let quiet = tokio::time::timeout(Duration::from_millis(200), engine.recv()).await;
            assert!(quiet.is_err(), "{why}: {quiet:?}");
        }
    }
    async fn complete(engines: &mut [MockEngine], rank: u32, wave: u64) {
        engines[rank as usize]
            .send_output(wave_control(rank, DpControlMessage::WaveComplete(wave)))
            .await
            .unwrap();
    }
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    let _stream = client.submit(request_for("req-1", 1)).await.unwrap();
    let wake = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wake);
    complete(&mut engines, 0, wake).await;
    let rewake = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, rewake);
    complete(&mut engines, 1, wake - 1).await;
    complete(&mut engines, 1, wake).await;
    assert_quiet(&mut engines, "a second report of the same park re-woke").await;

    let _second = client.submit(request_for("req-2", 0)).await.unwrap();
    let wake2 = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wake2);
    complete(&mut engines, 0, wake2 - 1).await;
    complete(&mut engines, 1, wake2 - 1).await;
    assert_quiet(&mut engines, "a report below the submit's wave re-woke").await;
}

#[tokio::test]
async fn a_park_with_nothing_in_flight_stays_parked() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    let mut stream = client.submit(request_for("req-1", 0)).await.unwrap();
    let wake = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wake);
    engines[0]
        .send_output(finished_output("req-1"))
        .await
        .unwrap();
    assert!(stream.next().await.unwrap().unwrap().finished());

    engines[0]
        .send_output(wave_control(0, DpControlMessage::WaveComplete(wake)))
        .await
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while *client.inner.wave.as_ref().unwrap().lock() <= wake {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the completion never reached the clock");

    for engine in &mut engines {
        let quiet = tokio::time::timeout(Duration::from_millis(200), engine.recv()).await;
        assert!(quiet.is_err(), "an idle park re-woke the group: {quiet:?}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_wakes_reach_every_rank_in_numbering_order() {
    const SUBMITS: usize = 64;
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    let client = Arc::new(client);

    let submits: Vec<_> = (0..SUBMITS)
        .map(|i| {
            let client = Arc::clone(&client);
            #[expect(
                clippy::disallowed_methods,
                reason = "each submit is joined below, before the test ends"
            )]
            tokio::spawn(async move {
                let rank = u32::try_from(i % 2).unwrap();
                client
                    .submit(request_for(&format!("req-{i}"), rank))
                    .await
                    .unwrap()
            })
        })
        .collect();
    for wave in 1..=8 {
        for rank in 0..2u32 {
            engines[rank as usize]
                .send_output(wave_control(rank, DpControlMessage::WaveComplete(wave)))
                .await
                .unwrap();
        }
    }
    let _streams = futures::future::join_all(submits).await;

    for (rank, engine) in engines.iter_mut().enumerate() {
        let mut waves = Vec::new();
        while let Ok(wave) =
            tokio::time::timeout(Duration::from_millis(300), next_wake(engine)).await
        {
            waves.push(wave);
        }
        assert!(
            waves.len() >= SUBMITS,
            "rank {rank} read {} wakes",
            waves.len()
        );
        assert!(
            waves.windows(2).all(|pair| pair[0] < pair[1]),
            "rank {rank} read wakes out of numbering order: {waves:?}"
        );
    }
}

async fn submitted_to_the_group(
    client: &EngineCoreClient,
    engines: &mut [MockEngine],
    request_id: &str,
    rank: u32,
) -> (EngineCoreStream, u64) {
    let stream = client.submit(request_for(request_id, rank)).await.unwrap();
    match engines[rank as usize].recv().await.unwrap() {
        EngineInbound::Add(request) => assert_eq!(request.request_id, request_id),
        other => panic!("rank {rank} expected the Add, got {other:?}"),
    }
    let wave = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wave);
    (stream, wave)
}

async fn drained_then_woken_again(engines: &mut [MockEngine], parked: u64, drain: &str) -> u64 {
    for rank in 0..2u32 {
        engines[rank as usize]
            .send_output(wave_control(rank, DpControlMessage::WaveComplete(parked)))
            .await
            .unwrap();
    }
    let again = tokio::time::timeout(TIMEOUT, next_wake(&mut engines[0]))
        .await
        .unwrap_or_else(|_| panic!("the group was not woken again after {drain}"));
    assert!(
        again > parked,
        "wake {again} after {drain} does not outrank the parked ranks at {}",
        parked + 1
    );
    assert_eq!(
        tokio::time::timeout(TIMEOUT, next_wake(&mut engines[1]))
            .await
            .unwrap_or_else(|_| panic!("rank 1 was not woken again after {drain}")),
        again,
        "the ranks of one park share one wake"
    );
    again
}

async fn answered_prompt_leaves_the_group_parked(
    client: &EngineCoreClient,
    engines: &mut [MockEngine],
    stream: &mut EngineCoreStream,
    request_id: &str,
    rank: u32,
    parked: u64,
) {
    let other = (1 - rank) as usize;
    engines[rank as usize]
        .send_output(batch(
            rank,
            EngineCoreOutput {
                request_id: request_id.into(),
                new_token_ids: vec![10],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    assert!(tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .unwrap()
        .unwrap()
        .is_ok());
    assert!(stream.next().await.is_none());
    engines[rank as usize]
        .send_output(wave_control(rank, DpControlMessage::WaveComplete(parked)))
        .await
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while *client.inner.wave.as_ref().unwrap().lock() <= parked {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the drained wave never reached the clock");
    assert!(
        tokio::time::timeout(Duration::from_millis(100), engines[other].recv())
            .await
            .is_err(),
        "a drained wave with nothing pending woke the group"
    );
}

#[tokio::test]
async fn a_prompt_the_holder_never_schedules_is_rewoken_a_few_times_and_then_given_up_on() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);

    let wakes = Arc::new(AtomicUsize::new(0));
    let mut responders = Vec::new();
    for rank in (0..2u32).rev() {
        let mut engine = engines.remove(rank as usize);
        let wakes = wakes.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "a responder ends with its engine's socket and is aborted at the end of the test"
        )]
        let responder = tokio::spawn(async move {
            while let Ok(inbound) = engine.recv().await {
                if let EngineInbound::StartDpWave { wave, .. } = inbound {
                    wakes.fetch_add(1, Ordering::SeqCst);
                    engine
                        .send_output(wave_control(rank, DpControlMessage::WaveComplete(wave)))
                        .await
                        .unwrap();
                }
            }
        });
        responders.push(responder);
    }

    let started = std::time::Instant::now();
    let mut stream = client.submit(request_for("req-1", 0)).await.unwrap();
    let error = tokio::time::timeout(window * 3, stream.next())
        .await
        .expect("the group cycled waves past three windows: the re-wake is unbounded")
        .expect("the stream ends with an error, not cleanly")
        .expect_err("a prompt the holder never schedules cannot be answered");
    assert!(
        matches!(&error, Error::Shared(shared) if matches!(**shared, Error::EngineCoreDead)),
        "{error:?}"
    );
    assert!(started.elapsed() >= window, "given up on before the window");
    assert!(!client.is_alive());
    assert_eq!(
        wakes.load(Ordering::SeqCst),
        2 * (1 + usize::from(DRAIN_REWAKES_PER_PROMPT)),
        "wakes per rank = the submit's and one per re-wake round"
    );
    for responder in responders {
        responder.abort();
    }
}

#[tokio::test]
async fn wave_notifications_from_independent_ranks_are_ignored() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;

    engines[0]
        .send_output(wave_control(0, DpControlMessage::StartWave(2)))
        .await
        .unwrap();

    let _stream = client.submit(request_for("req-1", 0)).await.unwrap();
    match engines[0].recv().await.unwrap() {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "req-1"),
        other => panic!("independent rank expected only its Add, got {other:?}"),
    }
    assert!(
        client.inner.wave.is_none(),
        "no clock for independent ranks"
    );
}

#[tokio::test]
async fn call_utility_resolves_the_reply_by_call_id() {
    let (client, mut engine, _ns) = connect().await;
    let engine_id = engines_id(&client, 0);
    let args = vec![OpaqueValue::from(false), OpaqueValue::from(false)];
    let (result, call) = tokio::join!(
        client.call_utility(&engine_id, "reset_prefix_cache", args.clone(), TIMEOUT),
        async {
            let frames = engine.recv_request().await.unwrap();
            assert_eq!(frames[0].as_ref(), b"\x03");
            let call: UtilityCall = decode_msgpack(frames[1].as_ref()).unwrap();
            engine
                .send_utility_reply(0, call.call_id, Ok(OpaqueValue::from(true)))
                .await
                .unwrap();
            call
        }
    );
    assert_eq!(result.unwrap(), OpaqueValue::from(true));
    assert_eq!(call.client_index, 0);
    assert_eq!(call.method, "reset_prefix_cache");
    assert_eq!(call.args, args);
    assert!(client.inner.registry.lock().utility_calls.is_empty());

    let (result, next) = tokio::join!(
        client.call_utility(&engine_id, "is_sleeping", Vec::new(), TIMEOUT),
        async {
            let EngineInbound::Utility(next) = engine.recv().await.unwrap() else {
                panic!("expected a utility call");
            };
            engine
                .send_utility_reply(0, next.call_id, Ok(OpaqueValue::from(false)))
                .await
                .unwrap();
            next
        }
    );
    assert_ne!(next.call_id, call.call_id);
    assert_eq!(result.unwrap(), OpaqueValue::from(false));
}

#[tokio::test]
async fn call_utility_surfaces_the_engine_failure_message() {
    let (client, mut engine, _ns) = connect().await;
    let engine_id = engines_id(&client, 0);
    let failure = "Call to reset_prefix_cache method failed: boom";
    let (result, ()) = tokio::join!(
        client.call_utility(&engine_id, "reset_prefix_cache", Vec::new(), TIMEOUT),
        async {
            let EngineInbound::Utility(call) = engine.recv().await.unwrap() else {
                panic!("expected a utility call");
            };
            engine
                .send_utility_reply(0, call.call_id, Err(failure.to_string()))
                .await
                .unwrap();
        }
    );
    assert!(
        matches!(result, Err(Error::UtilityCallFailed { ref message }) if message == failure),
        "{result:?}"
    );
}

#[tokio::test]
async fn call_utility_times_out_and_drops_a_late_reply() {
    let (client, mut engine, _ns) = connect().await;
    let engine_id = engines_id(&client, 0);
    let result = client
        .call_utility(
            &engine_id,
            "reset_prefix_cache",
            Vec::new(),
            Duration::from_millis(200),
        )
        .await;
    assert!(
        matches!(result, Err(Error::UtilityTimeout { .. })),
        "{result:?}"
    );
    assert!(client.inner.registry.lock().utility_calls.is_empty());

    let EngineInbound::Utility(stale) = engine.recv().await.unwrap() else {
        panic!("expected a utility call");
    };
    engine
        .send_utility_reply(0, stale.call_id, Ok(OpaqueValue::from(true)))
        .await
        .unwrap();

    let (result, ()) = tokio::join!(
        client.call_utility(&engine_id, "reset_prefix_cache", Vec::new(), TIMEOUT),
        async {
            let EngineInbound::Utility(call) = engine.recv().await.unwrap() else {
                panic!("expected a utility call");
            };
            assert_ne!(call.call_id, stale.call_id);
            engine
                .send_utility_reply(0, call.call_id, Ok(OpaqueValue::from(false)))
                .await
                .unwrap();
        }
    );
    assert_eq!(result.unwrap(), OpaqueValue::from(false));
}

#[tokio::test]
async fn engine_dead_fails_pending_utility_calls() {
    let (client, mut engine, _ns) = connect().await;
    let engine_id = engines_id(&client, 0);
    let (result, ()) = tokio::join!(
        client.call_utility(&engine_id, "reset_prefix_cache", Vec::new(), TIMEOUT),
        async {
            engine.recv().await.unwrap();
            engine
                .send_output(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
                .await
                .unwrap();
        }
    );
    assert!(matches!(result, Err(Error::Shared(_))), "{result:?}");
    assert!(!client.is_alive());
}
const SEND_WINDOW: Duration = Duration::from_millis(300);

fn large_request(request_id: &str) -> (EngineCoreRequest, Vec<Bytes>) {
    use crate::{
        codec::tensor::WireTensor,
        protocol::vllm::multimodal::{
            MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, PlaceholderRange,
        },
    };

    let mut request = request_for(request_id, 0);
    request.mm_features = Some(
        vec![MmFeatureSpec {
            data: Some(std::collections::BTreeMap::from([(
                "pixels".into(),
                MmFieldElem {
                    data: Some(MmKwargValue::Tensor(WireTensor::from_raw(
                        "uint8",
                        vec![64 << 20],
                        vec![0; 64 << 20],
                    ))),
                    field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
                },
            )])),
            modality: "image".into(),
            identifier: "large-image".into(),
            mm_position: PlaceholderRange {
                offset: 0,
                length: 1,
                is_embed: None,
            },
            mm_hash: None,
        }]
        .into(),
    );
    (request, Vec::new())
}

/// Queue large frames until our ownership budget stalls the writer, without
/// depending on the upstream's private channel capacity. No engine reads.
async fn saturate_input(client: &EngineCoreClient) {
    for _ in 0..3 {
        let (request, aux) = large_request("queue-saturation");
        client
            .inner
            .queue_frame(
                &EngineId::from_engine_index(0),
                VllmProtocol::add_frame(),
                encode_msgpack(&request).unwrap(),
                aux,
                None,
                None,
            )
            .unwrap();
    }
    tokio::time::timeout(TIMEOUT, async {
        loop {
            if client
                .inner
                .writing_since
                .lock()
                .is_some_and(|since| since.elapsed() >= Duration::from_millis(50))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("transport-owned payload budget becomes full");
}

/// One large request fits under it, so a submit queued behind the stall is admitted however late it
/// starts; two do not, so the writer stalls on the second saturation frame.
const QUEUED_SUBMIT_BYTES: usize = 96 << 20;

async fn saturate_input_for_a_queued_submit(client: &EngineCoreClient) {
    client.set_input_queue_limit(usize::MAX, QUEUED_SUBMIT_BYTES);
    saturate_input(client).await;
}

fn finished_output(request_id: &str) -> Vec<Bytes> {
    batch(
        0,
        EngineCoreOutput {
            request_id: request_id.into(),
            new_token_ids: vec![7],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        },
    )
}

async fn drain_until_aborted(
    engine: &mut MockEngine,
    request_id: &str,
) -> Vec<(&'static str, String)> {
    let mut seen = Vec::new();
    loop {
        match engine.recv().await.unwrap() {
            EngineInbound::Add(request) if request.request_id == "queue-saturation" => {}
            EngineInbound::Add(request) => seen.push(("add", request.request_id)),
            EngineInbound::Abort(ids) => {
                let done = ids.iter().any(|id| id == request_id);
                seen.extend(ids.into_iter().map(|id| ("abort", id)));
                if done {
                    return seen;
                }
            }
            other => panic!("unexpected inbound {other:?}"),
        }
    }
}

#[tokio::test]
async fn an_admitted_large_frame_does_not_block_another_rank() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;
    let (request, aux) = large_request("stalled");
    let _stalled = client.submit_with_aux(request, aux).await.unwrap();
    let mut healthy = client.submit(request_for("healthy", 1)).await.unwrap();
    let inbound = tokio::time::timeout(TIMEOUT, engines[1].recv())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(inbound, EngineInbound::Add(request) if request.request_id == "healthy"));
    engines[1]
        .send_output(batch(
            1,
            EngineCoreOutput {
                request_id: "healthy".into(),
                new_token_ids: vec![7],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    assert!(tokio::time::timeout(TIMEOUT, healthy.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .finished());
    assert!(client.is_alive());
    assert!(
        matches!(engines[0].recv().await.unwrap(), EngineInbound::Add(request) if request.request_id == "stalled")
    );
}

#[tokio::test]
async fn idle_disconnect_fails_a_flushed_small_request() {
    let (client, mut engine, _ns) = connect().await;
    let mut stream = client
        .submit(request_for("idle-disconnect", 0))
        .await
        .unwrap();
    assert!(matches!(
        engine.recv().await.unwrap(),
        EngineInbound::Add(_)
    ));
    drop(engine);
    assert!(tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .unwrap()
        .unwrap()
        .is_err());
    assert!(!client.is_alive());
}

#[tokio::test]
async fn input_budget_tracks_frame_owners_and_cancelled_reservations() {
    let (client, _engine, _ns) = connect().await;
    client.set_input_queue_limit(2, 1024);
    let credit = client.inner.reserve_input(1024).await;
    let frame = credit.wrap(Bytes::from(vec![0; 1024]));
    let cloned = frame.clone();
    drop(credit);
    drop(frame);
    assert_eq!(client.inner.input_budget.used.lock().bytes, 1024);
    assert!(
        tokio::time::timeout(Duration::from_millis(20), client.inner.reserve_input(1))
            .await
            .is_err()
    );
    assert_eq!(client.inner.input_budget.used.lock().frames, 1);
    drop(cloned);
    let credit = tokio::time::timeout(TIMEOUT, client.inner.reserve_input(2048))
        .await
        .unwrap();
    assert_eq!(client.inner.input_budget.used.lock().bytes, 2048);
    assert!(
        tokio::time::timeout(Duration::from_millis(20), client.inner.reserve_input(1))
            .await
            .is_err()
    );
    drop(credit);
    let first = client.inner.reserve_input(1).await;
    let second = client.inner.reserve_input(1).await;
    assert!(
        tokio::time::timeout(Duration::from_millis(20), client.inner.reserve_input(1))
            .await
            .is_err()
    );
    drop((first, second));
    assert_eq!(client.inner.input_budget.used.lock().frames, 0);
    assert_eq!(client.inner.input_budget.used.lock().bytes, 0);
}

#[tokio::test]
async fn a_stalled_peer_cannot_bypass_the_transport_byte_budget() {
    let (client, engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    let (request, aux) = large_request("codec-blocker");
    let mut streams = vec![client.submit_with_aux(request, aux).await.unwrap()];
    let mut blocked = false;
    for index in 0..32 {
        let result = client
            .submit_with_aux(
                request_for(&format!("queued-{index}"), 0),
                vec![Bytes::from(vec![0; 2 << 20])],
            )
            .await;
        match result {
            Ok(stream) => streams.push(stream),
            Err(Error::EngineInputBlocked { .. }) => {
                blocked = true;
                break;
            }
            Err(error) => panic!("unexpected error: {error}"),
        }
    }
    assert!(
        blocked,
        "the byte budget must apply before 32 payloads are admitted"
    );
    assert!(client.is_alive());
    let bytes = client.inner.input_budget.used.lock().bytes;
    assert!(bytes > 0 && bytes <= ENGINE_INPUT_QUEUE_BYTES);
    assert!(streams.len() <= 17, "at most 32 MiB plus the codec blocker");
    drop(streams);
    assert_eq!(client.inner.input_budget.used.lock().bytes, bytes);
    drop(engine);
}

#[tokio::test]
async fn cancelled_request_keeps_transport_owned_payload_credit() {
    let (client, engine, _ns) = connect().await;
    let (request, aux) = large_request("first");
    let first = client.submit_with_aux(request, aux).await.unwrap();
    let (request, aux) = large_request("second");
    let second = client.submit_with_aux(request, aux).await.unwrap();
    let budget = client.inner.input_budget.clone();
    assert!(budget.used.lock().bytes >= 64 << 20);
    drop((first, second));
    assert!(budget.used.lock().bytes >= 64 << 20);
    drop(client);
    drop(engine);
    tokio::time::timeout(TIMEOUT, async {
        while budget.used.lock().frames != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("peer close releases upstream payload owners");
}

#[tokio::test]
async fn disconnected_peer_fails_already_accepted_requests() {
    let (client, engine, _ns) = connect().await;
    let (request, aux) = large_request("disconnected");
    let mut stream = client.submit_with_aux(request, aux).await.unwrap();
    drop(engine);
    assert!(tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .unwrap()
        .unwrap()
        .is_err());
    assert!(!client.is_alive());
}

async fn round_trip(client: &EngineCoreClient, engine: &mut MockEngine, request_id: &str) {
    let mut stream = client.submit(request_for(request_id, 0)).await.unwrap();
    assert!(matches!(
        engine.recv().await.unwrap(),
        EngineInbound::Add(_)
    ));
    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: request_id.into(),
                new_token_ids: vec![1],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    let output = tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(output.finished());
}

/// The input monitor is opened when the frontend binds its input socket,
/// before the handshake, and holds every peer event since; the client built
/// from the handshake reads it from the start. A disconnect queued there
/// before the handshake admitted the link is of a connection the handshake
/// did not admit: the data socket of a previous engine generation, which
/// dialed this frontend's new bind by itself and closed when that
/// generation was replaced, under the identity the next generation
/// registers with. Replayed on the monitor stream in the socket's order (the
/// previous connection's accept and end, then the admitted connection's
/// accept): queued before the client is built, it leaves the link up and
/// serving; after, a disconnect of another identity leaves it up too, and
/// one of the link's own engine ends it.
#[tokio::test]
async fn a_disconnect_queued_before_the_link_was_admitted_does_not_end_it() {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    let mut transport = transport.unwrap();
    let mut engine = engine.unwrap();

    // The monitor stream, replayed in the order the socket reports a
    // previous generation's connection and the admitted one: its accept, its
    // end, then the accept of the connection that carried the registration,
    // all queued when the client is built.
    let own = PeerIdentity::try_from(EngineId::from_engine_index(0)).unwrap();
    let (mut events, replay) = monitor_channel(8);
    for event in [
        SocketEvent::Accepted(Endpoint::Ipc(None), own.clone()),
        SocketEvent::Disconnected(own.clone()),
        SocketEvent::Accepted(Endpoint::Ipc(None), own.clone()),
    ] {
        events.try_send(event).unwrap();
    }
    transport.input_events = replay;
    let client = EngineCoreClient::new(transport);

    round_trip(&client, &mut engine, "after-a-disconnect-queued-before").await;
    assert!(client.is_alive());

    // After the admission: a peer that is not an engine of this link.
    let other = PeerIdentity::try_from(EngineId::from_engine_index(7)).unwrap();
    events.send(SocketEvent::Disconnected(other)).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    round_trip(&client, &mut engine, "after-another-peers-disconnect").await;
    assert!(client.is_alive());

    // After the admission: this link's engine.
    events.send(SocketEvent::Disconnected(own)).await.unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while client.is_alive() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the link ends on its own engine's disconnect");
    assert!(matches!(
        client.submit(request_for("after-the-end", 0)).await,
        Err(Error::ClientClosed { .. })
    ));
}

/// The same on the sockets, as a frontend restart under a live engine plays
/// it: the engine's input socket dials the frontend's new bind by itself (no
/// handshake and no registration: an engine says both once), the engine is
/// then replaced, and the next generation handshakes under the same
/// identity. Its READY turns the frontend to its input socket, where the
/// old connection's end is read before the new generation registers there;
/// the link admitted then stays up.
#[tokio::test]
async fn a_previous_generations_disconnect_does_not_end_the_next_link() {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let engine_id = EngineId::from_engine_index(0);

    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        connect_to_frontend(&handshake, engine_id.clone(), default_ready_response()),
    );
    let client = EngineCoreClient::new(transport.unwrap());
    let mut engine = engine.unwrap();
    round_trip(&client, &mut engine, "generation-one").await;

    // The frontend restarts: its sockets go with the client, and it binds
    // again once the dropped listeners' socket files are gone (they go on
    // the listeners' own tasks).
    drop(client);
    tokio::time::timeout(TIMEOUT, async {
        while [&handshake, &input, &output].into_iter().any(|endpoint| {
            endpoint
                .strip_prefix("ipc://")
                .is_some_and(|path| std::path::Path::new(path).exists())
        }) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the dropped listeners' socket files go");
    let (transport, next) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        async {
            // The surviving engine's input socket dials the new bind by
            // itself; then the engine is replaced and its sockets close.
            let reconnected = redial_input(&input, engine_id.clone()).await?;
            tokio::time::sleep(Duration::from_millis(50)).await;
            drop(reconnected);
            drop(engine);
            // The next generation handshakes, and registers once the
            // frontend has turned to its input socket.
            let ready = hello(&handshake, engine_id.clone())
                .await?
                .announce_ready()
                .await?;
            tokio::time::sleep(Duration::from_millis(300)).await;
            ready.register(default_ready_response()).await
        },
    );
    let client = EngineCoreClient::new(transport.unwrap());
    let mut next = next.unwrap();
    round_trip(&client, &mut next, "generation-two").await;
    assert!(client.is_alive());
}

/// A link of several engines admits them together, and an engine that
/// registered first can go away while the handshake still waits for the
/// others: its disconnect is queued on the monitor before the client is
/// built, after its own accept, and no second event for it ever comes (the
/// socket has forgotten the peer). Replayed: the first engine's accept, its
/// disconnect, then the second engine's accept; the link ends at its
/// admission (`is_alive()` false, submits refused), as the monitor arm ends
/// it on a loss after.
#[tokio::test]
async fn an_engine_lost_while_the_handshake_waited_for_the_others_ends_the_link() {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let (transport, first, second) = tokio::join!(
        connect_handshake(&handshake, 2, &input, &output, TIMEOUT),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(1),
            default_ready_response()
        ),
    );
    let mut transport = transport.unwrap();
    let (_first, _second) = (first.unwrap(), second.unwrap());

    let lost = PeerIdentity::try_from(EngineId::from_engine_index(0)).unwrap();
    let other = PeerIdentity::try_from(EngineId::from_engine_index(1)).unwrap();
    let (mut events, replay) = monitor_channel(8);
    for event in [
        SocketEvent::Accepted(Endpoint::Ipc(None), lost.clone()),
        SocketEvent::Disconnected(lost),
        SocketEvent::Accepted(Endpoint::Ipc(None), other),
    ] {
        events.try_send(event).unwrap();
    }
    transport.input_events = replay;
    let client = EngineCoreClient::new(transport);

    tokio::time::timeout(TIMEOUT, async {
        while client.is_alive() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the link ends at its admission on a registered engine's loss");
    assert!(matches!(
        client.submit(request_for("after-the-end", 0)).await,
        Err(Error::ClientClosed { .. })
    ));
}

/// Local admission completes before receipt; output silence still detects
/// stalls. The client is given up on a whole silence window after the ask at
/// the soonest, not at the input-death window, a quarter as long. The case
/// reads when the give-up came and takes no sample of the client in
/// between: the silence count starts inside the submit, and on a starved
/// host the submit returns too late for a sample timed from its return.
#[tokio::test]
async fn accepted_large_frame_uses_output_silence_not_input_timeout() {
    let (client, _engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW / 3);
    client.set_input_death_timeout(SEND_WINDOW / 2);
    client.set_silence_death_timeout(SEND_WINDOW * 2);
    let (request, aux) = large_request("queued");
    let asked = std::time::Instant::now();
    let mut stream = client.submit_with_aux(request, aux).await.unwrap();
    let error = tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .unwrap()
        .unwrap()
        .expect_err("the stalled request ends with an error");
    let given_up_after = asked.elapsed();
    assert!(
        matches!(&error, Error::Shared(shared) if matches!(**shared, Error::EngineCoreDead)),
        "{error:?}"
    );
    assert!(
        given_up_after >= SEND_WINDOW * 2,
        "queue admission finished despite the stalled receiver, and the client was \
         given up on after {given_up_after:?}: sooner than a silence window"
    );
    assert!(
        !client.is_alive(),
        "unanswered queued requests still trigger output silence"
    );
}

#[tokio::test]
async fn a_small_request_to_a_frozen_engine_waits_and_is_served_on_resume() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    let mut stream = client.submit(request_for("req-small", 0)).await.unwrap();
    tokio::time::sleep(SEND_WINDOW).await;
    assert!(
        client.is_alive(),
        "the frame fit the socket buffer: nothing failed"
    );

    let inbound = engine.recv().await.unwrap();
    assert!(
        matches!(inbound, EngineInbound::Add(ref request) if request.request_id == "req-small"),
        "{inbound:?}"
    );
    engine
        .send_output(finished_output("req-small"))
        .await
        .unwrap();
    assert!(stream.next().await.unwrap().unwrap().finished());
    assert!(stream.next().await.is_none());
    assert!(client.is_alive());
}

/// A frame waiting behind a full zeromq peer queue
/// fails its own request once the send window passes, and nothing else:
/// the client stays up, the request already in flight keeps its stream,
/// a request behind the blocked one fails within the window too instead
/// of hanging, and every queued frame still reaches the engine when it
/// reads again, each abandoned add-request followed by its abort.
#[tokio::test]
async fn a_full_peer_queue_times_out_requests_without_closing_the_client() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    let mut in_flight = client.submit(request_for("req-small", 0)).await.unwrap();

    saturate_input(&client).await;
    let (request, aux) = (request_for("req-large", 0), Vec::new());
    let started = std::time::Instant::now();
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("the engine is not reading a frame this large");
    let waited = started.elapsed();
    assert!(
        matches!(error, Error::EngineInputBlocked { timeout } if timeout == SEND_WINDOW),
        "{error:?}"
    );
    assert!(
        waited >= SEND_WINDOW && waited < TIMEOUT,
        "waited {waited:?}"
    );
    assert!(client.is_alive(), "one request failed, not the client");

    let error = client
        .submit(request_for("req-behind", 0))
        .await
        .err()
        .expect("the input is still blocked");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    assert!(client.is_alive());

    let seen = drain_until_aborted(&mut engine, "req-behind").await;
    let position = |kind: &str, id: &str| {
        seen.iter()
            .position(|(k, i)| *k == kind && i == id)
            .unwrap_or_else(|| panic!("no {kind} of {id} in {seen:?}"))
    };
    assert_eq!(position("add", "req-small"), 0, "{seen:?}");
    assert!(
        position("add", "req-large") < position("abort", "req-large"),
        "{seen:?}"
    );
    assert!(
        position("add", "req-behind") < position("abort", "req-behind"),
        "{seen:?}"
    );

    engine
        .send_output(finished_output("req-small"))
        .await
        .unwrap();
    assert!(in_flight.next().await.unwrap().unwrap().finished());
    assert!(client.is_alive());
}

#[tokio::test]
async fn a_request_after_the_engine_resumes_is_served() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    saturate_input_for_a_queued_submit(&client).await;
    let (request, aux) = large_request("req-large");
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("the engine is not reading a frame this large");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );

    let seen = drain_until_aborted(&mut engine, "req-large").await;
    assert_eq!(
        seen.iter().filter(|(kind, _)| *kind == "add").count(),
        1,
        "{seen:?}"
    );

    let mut stream = client.submit(request_for("req-next", 0)).await.unwrap();
    let inbound = engine.recv().await.unwrap();
    assert!(
        matches!(inbound, EngineInbound::Add(ref request) if request.request_id == "req-next"),
        "{inbound:?}"
    );
    engine
        .send_output(finished_output("req-next"))
        .await
        .unwrap();
    assert!(stream.next().await.unwrap().unwrap().finished());
    assert!(client.is_alive());
}

#[tokio::test]
async fn output_is_routed_while_aborts_wait_on_a_blocked_input() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    let mut in_flight = client.submit(request_for("req-small", 0)).await.unwrap();
    saturate_input_for_a_queued_submit(&client).await;
    let (request, aux) = large_request("req-large");
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("the engine is not reading a frame this large");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    tokio::time::sleep(SEND_WINDOW / 10).await;
    engine
        .send_output(finished_output("req-small"))
        .await
        .unwrap();
    let output = tokio::time::timeout(SEND_WINDOW / 2, in_flight.next())
        .await
        .expect("output routed while the abort waits on the blocked input")
        .unwrap()
        .unwrap();
    assert!(output.finished());
    assert!(client.is_alive());
}

#[tokio::test]
async fn an_input_blocked_for_the_death_window_ends_the_client() {
    let (client, _engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_death_timeout(SEND_WINDOW * 3);
    let mut in_flight = client.submit(request_for("req-small", 0)).await.unwrap();
    saturate_input_for_a_queued_submit(&client).await;
    let (request, aux) = large_request("req-large");
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("the engine is not reading a frame this large");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    assert!(client.is_alive(), "one send window is a pause, not a death");
    let error = tokio::time::timeout(TIMEOUT, in_flight.next())
        .await
        .expect("the engine is given up on within the death window")
        .expect("a terminal error item")
        .expect_err("the in-flight request fails with the engine");
    assert!(
        matches!(&error, Error::Shared(shared) if matches!(**shared, Error::EngineCoreDead)),
        "{error:?}"
    );
    assert!(!client.is_alive());
    let error = client
        .submit(request_for("req-after", 0))
        .await
        .err()
        .expect("the client is closed");
    assert!(matches!(error, Error::ClientClosed { .. }), "{error:?}");
}

#[tokio::test]
async fn an_accepted_large_frame_can_arrive_after_client_drop() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    let (request, aux) = large_request("req-large");
    let mut stream = client.submit_with_aux(request, aux).await.unwrap();
    assert!(client.is_alive());
    drop(client);
    assert!(stream.next().await.unwrap().is_err());
    let inbound = tokio::time::timeout(TIMEOUT, engine.recv())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(inbound, EngineInbound::Add(request) if request.request_id == "req-large"));
}

#[tokio::test]
async fn an_abandoned_submit_aborts_its_request_and_frees_its_id() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    saturate_input_for_a_queued_submit(&client).await;
    let (request, aux) = large_request("req-large");
    let abandoned =
        tokio::time::timeout(SEND_WINDOW / 3, client.submit_with_aux(request, aux)).await;
    assert!(
        abandoned.is_err(),
        "the engine is not reading a frame this large"
    );
    assert!(
        !client.inner.routing.lock().has_inflight("req-large"),
        "the abandoned request still holds its in-flight slot"
    );
    let seen = tokio::time::timeout(TIMEOUT, drain_until_aborted(&mut engine, "req-large"))
        .await
        .expect("the abort of the abandoned add follows it");
    assert_eq!(
        seen,
        vec![
            ("add", "req-large".to_string()),
            ("abort", "req-large".to_string())
        ]
    );
    let mut stream = client.submit(request_for("req-large", 0)).await.unwrap();
    let EngineInbound::Add(retry) = engine.recv().await.unwrap() else {
        panic!("expected retry")
    };
    assert_ne!(retry.request_id, "req-large");
    engine
        .send_output(finished_output(&retry.request_id))
        .await
        .unwrap();
    let output = stream.next().await.unwrap().unwrap();
    assert!(output.finished());
    assert_eq!(output.request_id(), "req-large");
    assert!(client.is_alive());
}

#[tokio::test]
async fn a_blocked_input_refuses_add_requests_past_the_frame_bound() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_queue_limit(3, ENGINE_INPUT_QUEUE_BYTES);
    saturate_input(&client).await;
    let (request, aux) = (request_for("req-large", 0), Vec::new());
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("the engine is not reading a frame this large");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    let (behind_1, behind_2, refused) = tokio::join!(
        client.submit(request_for("req-behind-1", 0)),
        client.submit(request_for("req-behind-2", 0)),
        async {
            tokio::time::sleep(SEND_WINDOW / 3).await;
            // One poll: admission refuses before the submit first waits.
            client.submit(request_for("req-refused", 0)).now_or_never()
        },
    );
    for behind in [behind_1, behind_2] {
        let error = behind
            .err()
            .expect("the frame waits behind the blocked one");
        assert!(
            matches!(error, Error::EngineInputBlocked { .. }),
            "{error:?}"
        );
    }
    let error = refused
        .expect("refused at once, not after a window")
        .err()
        .expect("the queue is at its bound");
    assert!(
        matches!(error, Error::EngineInputFull { frames: 3, .. }),
        "{error:?}"
    );
    assert!(client.is_alive());
    let seen = drain_until_aborted(&mut engine, "req-behind-2").await;
    let adds: Vec<&str> = seen
        .iter()
        .filter(|(kind, _)| *kind == "add")
        .map(|(_, id)| id.as_str())
        .collect();
    assert_eq!(
        adds,
        ["req-large", "req-behind-1", "req-behind-2"],
        "{seen:?}"
    );
    let position = |kind: &str, id: &str| {
        seen.iter()
            .position(|(k, i)| *k == kind && i == id)
            .unwrap_or_else(|| panic!("no {kind} of {id} in {seen:?}"))
    };
    for id in ["req-large", "req-behind-1", "req-behind-2"] {
        assert!(position("add", id) < position("abort", id), "{seen:?}");
    }
    assert!(
        !seen.iter().any(|(_, id)| id == "req-refused"),
        "a refused request never reaches the engine: {seen:?}"
    );
    let mut stream = client.submit(request_for("req-refused", 0)).await.unwrap();
    let inbound = engine.recv().await.unwrap();
    assert!(
        matches!(inbound, EngineInbound::Add(ref request) if request.request_id == "req-refused"),
        "{inbound:?}"
    );
    engine
        .send_output(finished_output("req-refused"))
        .await
        .unwrap();
    assert!(stream.next().await.unwrap().unwrap().finished());
}

#[tokio::test]
async fn a_blocked_input_refuses_typed_frames_past_the_byte_bound() {
    let (client, engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_queue_limit(usize::MAX, 1 << 20);
    saturate_input(&client).await;
    tokio::time::sleep(SEND_WINDOW).await;
    let engine_id = client.engines()[0].engine_id.clone();
    let error = client
        .send_typed(
            &engine_id,
            Bytes::from_static(b"\x03"),
            vec![0u8; 8],
            vec![Bytes::from(vec![0u8; 2 << 20])],
        )
        .now_or_never()
        .expect("refused at once")
        .expect_err("the waiting payload would pass the bound");
    assert!(matches!(error, Error::EngineInputFull { .. }), "{error:?}");
    assert!(client.is_alive());
    drop(engine);
}

#[tokio::test]
async fn a_blocked_input_refuses_add_requests_past_the_byte_bound() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_queue_limit(usize::MAX, 1 << 20);
    saturate_input(&client).await;
    let (request, aux) = (request_for("req-large", 0), Vec::new());
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("the engine is not reading a frame this large");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    let started = std::time::Instant::now();
    let error = client
        .submit(request_for("req-small", 0))
        .await
        .err()
        .expect("the small frame waits behind the blocked one");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    assert!(
        started.elapsed() >= SEND_WINDOW,
        "a frame within the bound waits its window"
    );
    let error = client
        .submit_with_aux(
            request_for("req-big", 0),
            vec![Bytes::from(vec![0u8; 2 << 20])],
        )
        .now_or_never()
        .expect("refused at once")
        .err()
        .expect("the waiting payload would pass the bound");
    assert!(matches!(error, Error::EngineInputFull { .. }), "{error:?}");
    assert!(client.is_alive());
    let seen = drain_until_aborted(&mut engine, "req-small").await;
    let adds: Vec<&str> = seen
        .iter()
        .filter(|(kind, _)| *kind == "add")
        .map(|(_, id)| id.as_str())
        .collect();
    assert_eq!(adds, ["req-large", "req-small"], "{seen:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_input_that_keeps_accepting_still_refuses_past_the_byte_bound() {
    const PADDING: usize = 6;
    const WINDOW: Duration = Duration::from_millis(600);
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(WINDOW);
    client.set_input_queue_limit(usize::MAX, 1 << 20);
    for _ in 0..PADDING {
        let (request, aux) = large_request("slow-padding");
        client
            .inner
            .queue_frame(
                &EngineId::from_engine_index(0),
                VllmProtocol::add_frame(),
                encode_msgpack(&request).unwrap(),
                aux,
                None,
                None,
            )
            .unwrap();
    }
    #[expect(clippy::disallowed_methods, reason = "the reader is awaited below")]
    let reader = tokio::spawn(async move {
        for _ in 0..=PADDING {
            engine.recv().await.unwrap();
            tokio::time::sleep(WINDOW / 2).await;
        }
        engine
    });
    let behind = client.submit_with_aux(
        request_for("req-behind", 0),
        vec![Bytes::from(vec![0u8; 512 << 10])],
    );
    let (behind, big) = tokio::join!(behind, async {
        let deadline = std::time::Instant::now() + 10 * WINDOW;
        loop {
            let oldest = client.inner.waiting_since.lock().front().copied();
            if oldest.is_some_and(|since| since.elapsed() >= WINDOW) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the add behind never waited a window: {oldest:?}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let writing = *client.inner.writing_since.lock();
        assert!(
            writing.is_none_or(|since| since.elapsed() < WINDOW),
            "a single write stalled a window, which the old check already refuses on"
        );
        let started = std::time::Instant::now();
        let result = client
            .submit_with_aux(
                request_for("req-big", 0),
                vec![Bytes::from(vec![0u8; 768 << 10])],
            )
            .await;
        (result, started.elapsed())
    });
    let error = behind.err().expect("the add waits behind the padding");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    let (big, waited) = big;
    let error = big.err().expect("the waiting payload would pass the bound");
    assert!(matches!(error, Error::EngineInputFull { .. }), "{error:?}");
    assert!(
        waited < WINDOW / 2,
        "refused at once, not after a window: {waited:?}"
    );
    assert!(
        client.inner.refused.load(Ordering::Acquire) >= 1,
        "the refusal opened an episode"
    );
    let deadline = std::time::Instant::now() + 20 * WINDOW;
    loop {
        // `refused` first: read after `waiting_since`, a write between them would fail the assert.
        let refused = client.inner.refused.load(Ordering::Acquire);
        let oldest = client.inner.waiting_since.lock().front().copied();
        let Some(since) = oldest else {
            break;
        };
        assert!(
            refused > 0 || since.elapsed() < WINDOW,
            "a write ended the episode while the add behind still waited a window"
        );
        assert!(
            std::time::Instant::now() < deadline,
            "the add behind never left the queue"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(client.is_alive());
    drop(reader.await.unwrap());
    let deadline = std::time::Instant::now() + 10 * WINDOW;
    while client.inner.refused.load(Ordering::Acquire) != 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the episode never ended after the input drained"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_typed_frame_after_the_writer_died_reports_the_client_closed() {
    let (client, engine, _ns) = connect().await;
    client.set_send_timeout(Duration::from_millis(10));
    client.set_input_queue_limit(1, 1);
    client.set_input_death_timeout(Duration::from_millis(20));
    let credit = client.inner.reserve_input(1).await;
    let id = EngineId::from_engine_index(0);
    for _ in 0..2 {
        client
            .inner
            .queue_frame(
                &id,
                Bytes::from_static(b"x"),
                vec![0; 4],
                vec![],
                None,
                Some(4),
            )
            .unwrap();
    }
    tokio::time::timeout(TIMEOUT, async {
        while !client.inner.input_tx.is_closed() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the writer dies at its death window");
    tokio::time::sleep(Duration::from_millis(20)).await;
    let error = client
        .send_typed(&id, Bytes::from_static(b"x"), vec![0; 4], vec![])
        .await
        .expect_err("the writer is gone");
    assert!(matches!(error, Error::ClientClosed { .. }), "{error:?}");
    drop((credit, engine));
}

#[tokio::test]
async fn a_request_registered_just_before_the_watchdog_tick_is_served() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);
    tokio::time::sleep(window - Duration::from_millis(100)).await;
    let mut stream = client.submit(request_for("req-late", 0)).await.unwrap();
    engine.recv().await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    engine
        .send_output(finished_output("req-late"))
        .await
        .unwrap();
    let output = stream
        .next()
        .await
        .expect("an item")
        .expect("served, not failed by the watchdog");
    assert!(output.finished());
    assert!(client.is_alive());
}

#[tokio::test]
async fn a_wake_requested_while_a_frame_is_blocked_parks_no_output_and_skips_no_rank() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    client.set_send_timeout(SEND_WINDOW);
    let mut in_flight = client.submit(request_for("req-1", 1)).await.unwrap();
    match engines[1].recv().await.unwrap() {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "req-1"),
        other => panic!("rank 1 expected the Add, got {other:?}"),
    }
    assert_eq!(next_wake(&mut engines[1]).await, 1);
    saturate_input_for_a_queued_submit(&client).await;
    let (request, aux) = large_request("req-large");
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("rank 0 is not reading a frame this large");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    let requested = 7;
    engines[1]
        .send_output(wave_control(1, DpControlMessage::StartWave(requested)))
        .await
        .unwrap();
    engines[1]
        .send_output(batch(
            1,
            EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![7],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    let output = tokio::time::timeout(SEND_WINDOW / 2, in_flight.next())
        .await
        .expect("output routed while the wake waits on the blocked input")
        .unwrap()
        .unwrap();
    assert!(output.finished());
    let woken = tokio::time::timeout(TIMEOUT, async {
        loop {
            match engines[0].recv().await.unwrap() {
                EngineInbound::StartDpWave { wave, .. } if wave >= requested => return wave,
                EngineInbound::StartDpWave { .. }
                | EngineInbound::Add(_)
                | EngineInbound::Abort(_) => continue,
                EngineInbound::Utility(call) => panic!("unexpected utility call {call:?}"),
            }
        }
    })
    .await
    .expect("rank 0 is woken for the requested wave once it reads again");
    assert!(woken >= requested);
    let woken = tokio::time::timeout(TIMEOUT, next_wake(&mut engines[1]))
        .await
        .expect("rank 1 is woken for the requested wave");
    assert!(woken >= requested);
    assert!(client.is_alive());
}

#[tokio::test]
async fn a_core_that_reads_every_request_and_answers_none_is_given_up_on() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);
    let mut warm = client.submit(request_for("req-warm", 0)).await.unwrap();
    engine.recv().await.unwrap();
    engine
        .send_output(finished_output("req-warm"))
        .await
        .unwrap();
    assert!(warm.next().await.unwrap().unwrap().finished());
    let (busy, gap) = (Duration::from_millis(250), Duration::from_millis(70));
    let started = std::time::Instant::now();
    let mut given_up = None;
    for n in 0..12 {
        let request_id = format!("req-{n}");
        let mut stream = match client.submit(request_for(&request_id, 0)).await {
            Ok(stream) => stream,
            Err(error) => {
                given_up = Some(error);
                break;
            }
        };
        match engine.recv().await.unwrap() {
            EngineInbound::Add(request) => assert_eq!(request.request_id, request_id),
            other => panic!("expected the Add, got {other:?}"),
        }
        match tokio::time::timeout(busy, stream.next()).await {
            Err(_abandoned) => drop(stream),
            Ok(Some(Err(error))) => {
                given_up = Some(error);
                break;
            }
            Ok(other) => panic!("the engine answers nothing: {other:?}"),
        }
        match engine.recv().await.unwrap() {
            EngineInbound::Abort(ids) => assert_eq!(ids, [request_id]),
            other => panic!("expected the Abort, got {other:?}"),
        }
        tokio::time::sleep(gap).await;
    }
    let error = given_up.expect("the engine is given up on within a few abandoned requests");
    assert!(
        matches!(&error, Error::Shared(shared) if matches!(**shared, Error::EngineCoreDead))
            || matches!(error, Error::ClientClosed { .. }),
        "{error:?}"
    );
    assert!(!client.is_alive());
    assert!(
        started.elapsed() >= window,
        "given up on no sooner than a window of unanswered work"
    );
}

#[tokio::test]
async fn a_request_past_the_byte_bound_on_its_own_is_refused_with_its_size_named() {
    let (client, _engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_queue_limit(usize::MAX, 1 << 20);
    saturate_input(&client).await;
    tokio::time::sleep(SEND_WINDOW).await;
    let error = client
        .submit_with_aux(
            request_for("req-big", 0),
            vec![Bytes::from(vec![0u8; 2 << 20])],
        )
        .now_or_never()
        .expect("refused at once")
        .err()
        .expect("the request alone passes the bound");
    match &error {
        Error::EngineInputFull {
            frames: 0,
            bytes: 0,
            request_bytes,
            limit_frames: usize::MAX,
            limit_bytes,
        } => {
            assert!(*request_bytes >= 2 << 20, "{request_bytes}");
            assert_eq!(*limit_bytes, 1 << 20);
        }
        other => panic!("{other:?}"),
    }
    let text = error.to_string();
    assert!(
        text.contains("this request's") && text.contains("would pass the bound"),
        "{text}"
    );
    assert!(client.is_alive());
}

#[tokio::test]
async fn a_tick_in_a_gap_between_requests_does_not_push_the_give_up_back() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);
    let mut warm = client.submit(request_for("req-warm", 0)).await.unwrap();
    engine.recv().await.unwrap();
    engine
        .send_output(finished_output("req-warm"))
        .await
        .unwrap();
    assert!(warm.next().await.unwrap().unwrap().finished());
    let (busy, gap) = (Duration::from_millis(250), Duration::from_millis(150));
    let started = std::time::Instant::now();
    let mut given_up = None;
    let mut submitted = 0;
    for n in 0..12 {
        let request_id = format!("req-{n}");
        let mut stream = match client.submit(request_for(&request_id, 0)).await {
            Ok(stream) => stream,
            Err(error) => {
                given_up = Some(error);
                break;
            }
        };
        submitted += 1;
        match engine.recv().await.unwrap() {
            EngineInbound::Add(request) => assert_eq!(request.request_id, request_id),
            other => panic!("expected the Add, got {other:?}"),
        }
        match tokio::time::timeout(busy, stream.next()).await {
            Err(_abandoned) => drop(stream),
            Ok(Some(Err(error))) => {
                given_up = Some(error);
                break;
            }
            Ok(other) => panic!("the engine answers nothing: {other:?}"),
        }
        match engine.recv().await.unwrap() {
            EngineInbound::Abort(ids) => assert_eq!(ids, [request_id]),
            other => panic!("expected the Abort, got {other:?}"),
        }
        tokio::time::sleep(gap).await;
    }
    let elapsed = started.elapsed();
    let error = given_up.expect("the engine is given up on within a few abandoned requests");
    assert!(
        matches!(&error, Error::Shared(shared) if matches!(**shared, Error::EngineCoreDead))
            || matches!(error, Error::ClientClosed { .. }),
        "{error:?}"
    );
    assert!(!client.is_alive());
    assert!(
        elapsed >= window,
        "given up on no sooner than a window of unanswered work"
    );
    assert_eq!(
        submitted, 3,
        "given up on during the request in which the work reached the window \
         (after {elapsed:?}), not at a tick a whole window after the gap"
    );
}

use crate::protocol::tokenspeed::request::TokenizedGenerateReqInput as TaggedWireRequest;

async fn connect_tagged() -> (TokenSpeedClient, MockEngine, IpcNamespace) {
    connect_wire::<TokenSpeedProtocol>().await
}

#[tokio::test]
async fn partial_load_keys_still_release_finished_generation_requests() {
    use crate::protocol::tokenspeed::output::BatchTokenIDOutSlim;

    let ns = IpcNamespace::new().unwrap();
    let (hs, inp, out) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let ready = |rank: u32| EngineCoreReadyResponse {
        data_parallel_rank: rank,
        ..default_ready_response()
    };
    let (transport, e0, e1) = tokio::join!(
        connect_handshake(&hs, 2, &inp, &out, TIMEOUT),
        connect_to_frontend(&hs, EngineId::from_engine_index(0), ready(0)),
        connect_to_frontend(&hs, EngineId::from_engine_index(1), ready(1)),
    );
    let client = TokenSpeedClient::with_load_keys(transport.unwrap(), HashSet::from([0]));
    let _e0 = e0.unwrap();
    let mut e1 = e1.unwrap();

    let mut stream = client
        .submit(TaggedWireRequest {
            rid: "req-1".to_string(),
            input_ids: vec![1, 2],
            data_parallel_rank: Some(1),
            ..TaggedWireRequest::default()
        })
        .await
        .unwrap();
    let (kind, rids) = recv_tagged(&mut e1).await;
    assert_eq!((kind, rids), ("add", vec!["req-1".to_string()]));
    assert!(client.inner.routing.lock().has_inflight("req-1"));

    let done = BatchTokenIDOutSlim {
        rids: vec!["req-1".into()],
        output_ids: vec![vec![42]],
        finished_reasons: vec!["stop".to_string()],
        prompt_tokens: vec![2],
        completion_tokens: vec![1],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        engine_index: 1,
        num_running: 3,
        kv_total_pages: 1,
        ..Default::default()
    };
    e1.send_output(vec![Bytes::from(encode_msgpack(&done).unwrap())])
        .await
        .unwrap();
    let output = tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .expect("terminal output arrives")
        .expect("stream yields output")
        .expect("terminal output succeeds");
    assert!(output.finished());
    assert_eq!(output.output_ids, vec![42]);
    assert!(
        tokio::time::timeout(TIMEOUT, stream.receiver.recv())
            .await
            .expect("registry drops the request's sender")
            .is_none(),
        "the registry must retire the request after its terminal output"
    );
    assert!(
        !client.inner.routing.lock().has_inflight("req-1"),
        "omitting index 1 from load keys must not leak its completed generation requests"
    );
    assert!(client.engine_load(1).is_none());
}

fn large_tagged_request(request_id: &str) -> TaggedWireRequest {
    use crate::{
        codec::tensor::WireTensor,
        protocol::tokenspeed::multimodal::{
            mm_pad_value, TokenSpeedWireMmInputs, TokenSpeedWireMmItem, TokenSpeedWireModality,
        },
    };

    let pad = mm_pad_value(TokenSpeedWireModality::Image, 1);
    TaggedWireRequest {
        rid: request_id.to_string(),
        input_ids: vec![1, pad, 2],
        input_ids_unpadded: Some(vec![1, 9, 2]),
        multimodal_inputs: Some(TokenSpeedWireMmInputs {
            mm_items: vec![TokenSpeedWireMmItem {
                modality: TokenSpeedWireModality::Image,
                hash: 1,
                pad_value: pad,
                offsets: vec![(1, 1)],
                feature: Some(WireTensor::from_raw(
                    "uint8",
                    vec![64 << 20],
                    vec![0; 64 << 20],
                )),
                model_specific_data: std::collections::BTreeMap::new(),
                encode_handshake: None,
            }],
            im_token_id: Some(9),
            video_token_id: None,
            ..Default::default()
        }),
        ..TaggedWireRequest::default()
    }
}

async fn recv_tagged(engine: &mut MockEngine) -> (&'static str, Vec<String>) {
    let frames = engine.recv_request().await.unwrap();
    match frames[0].as_ref() {
        b"\x00" => {
            let request: TaggedWireRequest = decode_msgpack(&frames[1]).unwrap();
            ("add", vec![request.rid])
        }
        b"\x01" => ("abort", decode_msgpack(&frames[1]).unwrap()),
        other => panic!("unexpected request type frame {other:?}"),
    }
}

#[tokio::test]
async fn a_large_typed_tensor_reaches_the_engine_as_its_own_frame_on_the_tagged_wire() {
    let (client, mut engine, _ns) = connect_tagged().await;
    let _stream = client.submit(large_tagged_request("framed")).await.unwrap();
    let frames = tokio::time::timeout(TIMEOUT, engine.recv_request())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        frames.iter().map(Bytes::len).skip(2).collect::<Vec<_>>(),
        vec![64 << 20],
        "type, payload, one tensor frame: {} frames",
        frames.len()
    );
    assert_eq!(frames[0].as_ref(), b"\x00");
    assert!(
        frames[1].len() < 1024,
        "payload of {} bytes",
        frames[1].len()
    );
    let decoded: TaggedWireRequest = decode_msgpack(&frames[1]).unwrap();
    assert_eq!(decoded.rid, "framed");
}

#[tokio::test]
async fn cancelled_typed_tensor_requests_keep_their_credit_on_the_tagged_wire() {
    let (client, engine, _ns) = connect_tagged().await;
    let first = client.submit(large_tagged_request("first")).await.unwrap();
    let second = client.submit(large_tagged_request("second")).await.unwrap();
    let budget = client.inner.input_budget.clone();
    assert!(budget.used.lock().bytes >= 64 << 20);
    drop((first, second));
    assert!(budget.used.lock().bytes >= 64 << 20);
    drop(client);
    drop(engine);
    tokio::time::timeout(TIMEOUT, async {
        while budget.used.lock().frames != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("peer close releases upstream payload owners");
}

#[tokio::test]
async fn a_peer_disconnect_fails_accepted_typed_tensor_requests_on_the_tagged_wire() {
    let (client, engine, _ns) = connect_tagged().await;
    let mut stream = client
        .submit(large_tagged_request("disconnected"))
        .await
        .unwrap();
    drop(engine);
    assert!(tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .unwrap()
        .unwrap()
        .is_err());
    assert!(!client.is_alive());
}

#[tokio::test]
async fn an_abandoned_typed_tensor_submit_aborts_its_request_on_the_tagged_wire() {
    let (client, mut engine, _ns) = connect_tagged().await;
    client.set_send_timeout(SEND_WINDOW);
    // The large submit must be queued behind the stalled writer however
    // late it starts: see `QUEUED_SUBMIT_BYTES`.
    client.set_input_queue_limit(usize::MAX, QUEUED_SUBMIT_BYTES);
    for _ in 0..3 {
        let (payload, aux) = TokenSpeedProtocol::encode_add(
            &large_tagged_request("queue-saturation"),
            &Default::default(),
        )
        .unwrap();
        client
            .inner
            .queue_frame(
                &EngineId::from_engine_index(0),
                TokenSpeedProtocol::add_frame(),
                payload,
                aux,
                None,
                None,
            )
            .unwrap();
    }
    tokio::time::timeout(TIMEOUT, async {
        loop {
            if client
                .inner
                .writing_since
                .lock()
                .is_some_and(|since| since.elapsed() >= Duration::from_millis(50))
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("transport-owned payload budget becomes full");
    let abandoned = tokio::time::timeout(
        SEND_WINDOW / 3,
        client.submit(large_tagged_request("req-large")),
    )
    .await;
    assert!(
        abandoned.is_err(),
        "the engine is not reading frames this large"
    );
    let seen = tokio::time::timeout(TIMEOUT, async {
        let mut seen = Vec::new();
        loop {
            let (kind, ids) = recv_tagged(&mut engine).await;
            let done = kind == "abort" && ids.iter().any(|id| id == "req-large");
            seen.extend(
                ids.into_iter()
                    .filter(|id| id != "queue-saturation")
                    .map(|id| (kind, id)),
            );
            if done {
                return seen;
            }
        }
    })
    .await
    .expect("the abort of the abandoned add follows it");
    assert_eq!(
        seen,
        vec![
            ("add", "req-large".to_string()),
            ("abort", "req-large".to_string())
        ]
    );
}

async fn connect_wire<P: EngineProtocol>() -> (Client<P>, MockEngine, IpcNamespace) {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let (transport, engine) = tokio::join!(
        connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
        connect_to_frontend(
            &handshake,
            EngineId::from_engine_index(0),
            default_ready_response()
        ),
    );
    (Client::new(transport.unwrap()), engine.unwrap(), ns)
}

fn long_request(request_id: &str, prompt_tokens: usize) -> EngineCoreRequest {
    EngineCoreRequest {
        prompt_token_ids: Some(vec![1; prompt_tokens]),
        ..request_for(request_id, 0)
    }
}

fn is_engine_dead(error: &Error) -> bool {
    matches!(error, Error::Shared(shared) if matches!(**shared, Error::EngineCoreDead))
}

async fn a_pending_prompt_extends_the_bound_and_nothing_pending_does_not<P: EngineProtocol>(
    request: impl Fn(&str, usize) -> P::Request,
    done: impl Fn(&str, u32) -> Vec<Bytes>,
) {
    let (client, mut engine, _ns) = connect_wire::<P>().await;
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    client.set_prefill_tokens_per_sec(10_000);
    let mut stream = client.submit(request("req-long", 20_000)).await.unwrap();
    engine.recv_request().await.unwrap();
    tokio::time::sleep(3 * window).await;
    assert!(
        client.is_alive(),
        "the pending prompt's allowance covers the silence"
    );
    engine.send_output(done("req-long", 20_000)).await.unwrap();
    let output = stream
        .next()
        .await
        .expect("an item")
        .expect("served, not failed by the watchdog");
    assert!(output.finished());
    assert!(stream.next().await.is_none());
    let started = std::time::Instant::now();
    let mut stream = client.submit(request("req-short", 3)).await.unwrap();
    engine.recv_request().await.unwrap();
    let error = match stream.next().await {
        Some(Err(error)) => error,
        Some(Ok(_)) => panic!("a silent engine with nothing pending is dead, not serving"),
        None => panic!("the stream ended without the engine's death"),
    };
    assert!(is_engine_dead(&error), "{error:?}");
    let elapsed = started.elapsed();
    assert!(elapsed >= window && elapsed < 3 * window, "{elapsed:?}");
    assert!(!client.is_alive());
}

#[tokio::test]
async fn a_pending_prompt_extends_the_bound_on_the_vllm_wire() {
    a_pending_prompt_extends_the_bound_and_nothing_pending_does_not::<VllmProtocol>(
        long_request,
        |request_id, _| finished_output(request_id),
    )
    .await;
}

fn tokenspeed_request(
    rid: &str,
    prompt_tokens: usize,
) -> <TokenSpeedProtocol as EngineProtocol>::Request {
    use crate::protocol::tokenspeed::{
        request::TokenizedGenerateReqInput, sampling::SamplingParams,
    };
    TokenizedGenerateReqInput {
        rid: rid.to_string(),
        input_ids: vec![1; prompt_tokens],
        sampling_params: SamplingParams {
            max_new_tokens: Some(4),
            ..SamplingParams::default()
        },
        stream: true,
        ..TokenizedGenerateReqInput::default()
    }
}

fn tokenspeed_done(rid: &str, prompt_tokens: u32) -> Vec<Bytes> {
    use crate::protocol::tokenspeed::output::BatchTokenIDOutSlim;
    let done = BatchTokenIDOutSlim {
        rids: vec![rid.into()],
        output_ids: vec![vec![11]],
        finished_reasons: vec!["stop".into()],
        prompt_tokens: vec![prompt_tokens],
        completion_tokens: vec![1],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![vec![]],
        output_token_logprobs_idx: vec![vec![]],
        ..Default::default()
    };
    vec![Bytes::from(encode_msgpack(&done).unwrap())]
}

#[tokio::test]
async fn a_pending_prompt_extends_the_bound_on_the_tokenspeed_wire() {
    a_pending_prompt_extends_the_bound_and_nothing_pending_does_not::<TokenSpeedProtocol>(
        tokenspeed_request,
        tokenspeed_done,
    )
    .await;
}

#[tokio::test]
async fn a_pending_prompt_extends_the_bound_on_the_sglang_wire() {
    use crate::protocol::sglang::{
        output::BatchTokenIDSlimOutput,
        request::{SglangRequest, TokenizedGenerateReqInput},
        sampling::SamplingParams,
    };
    a_pending_prompt_extends_the_bound_and_nothing_pending_does_not::<SglangProtocol>(
        |rid, prompt_tokens| {
            SglangRequest::Generate(TokenizedGenerateReqInput {
                rid: rid.to_string(),
                input_ids: vec![1; prompt_tokens],
                sampling_params: SamplingParams {
                    max_new_tokens: Some(4),
                    ..SamplingParams::default()
                },
                stream: true,
                ..TokenizedGenerateReqInput::default()
            })
        },
        |rid, prompt_tokens| {
            let done = BatchTokenIDSlimOutput {
                rids: vec![rid.into()],
                output_ids: vec![vec![11]],
                finished_reasons: vec!["stop".into()],
                finished_messages: vec![None],
                finished_matched: vec![None],
                prompt_tokens: vec![prompt_tokens],
                completion_tokens: vec![1],
                cached_tokens: vec![0],
                output_token_logprobs_val: vec![vec![]],
                output_token_logprobs_idx: vec![vec![]],
                finished_status: vec![None],
                ..Default::default()
            };
            vec![Bytes::from(encode_msgpack(&done).unwrap())]
        },
    )
    .await;
}

#[tokio::test]
async fn a_sign_of_progress_noted_outside_the_wire_ends_the_silence_like_an_output() {
    let (client, mut engine, _ns) = connect_wire::<TokenSpeedProtocol>().await;
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    client.set_prefill_tokens_per_sec(10_000);
    let allowance = window;
    let mut stream = client
        .submit(tokenspeed_request("req-long", 4_000))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    for _ in 0..10 {
        tokio::time::sleep(window / 2).await;
        client.note_progress();
        assert_eq!(
            client.last_output_at(),
            None,
            "a note is not an output on the wire: the health probe's stamp stays put"
        );
        let silence = client.output_silence().expect("a request is in flight");
        assert!(
            silence < window / 4,
            "the note restarted the silence: {silence:?}"
        );
    }
    assert!(
        client.is_alive(),
        "served through five windows of silence on the wire"
    );
    engine
        .send_output(tokenspeed_done("req-long", 4_000))
        .await
        .unwrap();
    let output = stream
        .next()
        .await
        .expect("an item")
        .expect("served, not failed by the watchdog");
    assert!(output.finished());
    assert!(stream.next().await.is_none());
    let mut stream = client
        .submit(tokenspeed_request("req-stalled", 4_000))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    for _ in 0..3 {
        tokio::time::sleep(window / 2).await;
        client.note_progress();
    }
    let last_note = std::time::Instant::now();
    let error = match stream.next().await {
        Some(Err(error)) => error,
        Some(Ok(_)) => {
            panic!("an engine silent past the window and its allowance is dead, not serving")
        }
        None => panic!("the stream ended without the engine's death"),
    };
    assert!(is_engine_dead(&error), "{error:?}");
    let since_last_note = last_note.elapsed();
    assert!(
        since_last_note >= window + allowance && since_last_note < 2 * window + allowance,
        "given up on at the window past the allowance, from the last note: {since_last_note:?}"
    );
    assert!(!client.is_alive());
}

#[tokio::test]
async fn with_no_prefill_allowance_a_long_prompt_is_given_up_on_at_the_window() {
    let (client, mut engine, _ns) = connect().await;
    let mut updates = client.load_updates();
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    client.set_prefill_tokens_per_sec(0);
    let started = std::time::Instant::now();
    let mut stream = client
        .submit(long_request("req-long", 20_000))
        .await
        .unwrap();
    engine.recv().await.unwrap();
    let error = stream
        .next()
        .await
        .expect("an item")
        .expect_err("nothing allowed for the prompt: dead at the window");
    assert!(is_engine_dead(&error), "{error:?}");
    let elapsed = started.elapsed();
    assert!(elapsed >= window && elapsed < 3 * window, "{elapsed:?}");
    assert!(!client.is_alive());
    tokio::time::timeout(TIMEOUT, updates.changed())
        .await
        .expect("watchdog wakes load subscribers")
        .expect("client still owns the sender");
}

#[tokio::test]
async fn a_long_prompt_withdrawn_mid_prefill_leaves_no_silence_to_answer_for() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    client.set_prefill_tokens_per_sec(10_000);
    let stream = client
        .submit(long_request("req-long", 20_000))
        .await
        .unwrap();
    engine.recv().await.unwrap();
    tokio::time::sleep(2 * window).await;
    drop(stream);
    match engine.recv().await.unwrap() {
        EngineInbound::Abort(ids) => assert_eq!(ids, ["req-long"]),
        other => panic!("expected the abort, got {other:?}"),
    }
    let mut stream = client.submit(request_for("req-next", 0)).await.unwrap();
    engine.recv().await.unwrap();
    tokio::time::sleep(window / 2).await;
    assert!(
        client.is_alive(),
        "given up on for the silence the withdrawn prompt's prefill explained"
    );
    engine
        .send_output(finished_output("req-next"))
        .await
        .unwrap();
    assert!(stream
        .next()
        .await
        .expect("an item")
        .expect("served")
        .finished());
}

#[tokio::test]
async fn prompts_withdrawn_before_their_allowance_passes_explain_the_silence_until_it_does() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_secs(1);
    client.set_silence_death_timeout(window);
    client.set_prefill_tokens_per_sec(10_000);
    let stream = client.submit(request_for("req-short", 0)).await.unwrap();
    engine.recv().await.unwrap();
    tokio::time::sleep(Duration::from_millis(700)).await;
    drop(stream);
    match engine.recv().await.unwrap() {
        EngineInbound::Abort(ids) => assert_eq!(ids, ["req-short"]),
        other => panic!("expected the abort, got {other:?}"),
    }
    let handed = std::time::Instant::now();
    let allowance = Duration::from_secs(2);
    let first = client
        .submit(long_request("req-long-1", 10_000))
        .await
        .unwrap();
    engine.recv().await.unwrap();
    let second = client
        .submit(long_request("req-long-2", 10_000))
        .await
        .unwrap();
    engine.recv().await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(first);
    drop(second);
    for _ in 0..2 {
        match engine.recv().await.unwrap() {
            EngineInbound::Abort(ids) => assert!(ids[0].starts_with("req-long-"), "{ids:?}"),
            other => panic!("expected an abort, got {other:?}"),
        }
    }
    let mut stream = client.submit(request_for("req-next", 0)).await.unwrap();
    engine.recv().await.unwrap();
    let error = stream
        .next()
        .await
        .expect("an item")
        .expect_err("a silent engine once the allowance in hand has passed");
    assert!(is_engine_dead(&error), "{error:?}");
    let elapsed = handed.elapsed();
    assert!(
        elapsed >= allowance,
        "not before the withdrawn prompts' allowance passed: {elapsed:?}"
    );
    assert!(
        elapsed < allowance + window,
        "the unanswered work before the prompts stood: {elapsed:?}"
    );
    assert!(!client.is_alive());
}

#[tokio::test]
async fn an_add_the_engine_never_received_queues_no_allowance_on_the_wire() {
    let (client, mut engine, _ns) = connect().await;
    client.set_prefill_tokens_per_sec(10_000);
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_queue_limit(1, usize::MAX);
    let mut stream = client.submit(request_for("req-short", 0)).await.unwrap();
    engine.recv().await.unwrap();
    let work_end = || client.inner.registry.lock().work_end;
    let in_hand = work_end();
    let error = client
        .submit(EngineCoreRequest {
            prompt_token_ids: Some(vec![1; 50_000]),
            ..request_for("req-nowhere", 7)
        })
        .await
        .err()
        .expect("no engine for rank 7");
    assert!(
        matches!(error, Error::InvalidDataParallelRank { rank: 7, .. }),
        "{error:?}"
    );
    assert_eq!(
        work_end(),
        in_hand,
        "no allowance for a prompt that has no engine"
    );
    saturate_input(&client).await;
    let (request, aux) = (request_for("req-blocked", 0), Vec::new());
    let error = client
        .submit_with_aux(request, aux)
        .await
        .err()
        .expect("the transport's payload budget is full");
    assert!(
        matches!(error, Error::EngineInputBlocked { .. }),
        "{error:?}"
    );
    tokio::time::sleep(SEND_WINDOW / 10).await;
    let in_hand = work_end();
    let error = client
        .submit(long_request("req-refused", 50_000))
        .await
        .err()
        .expect("the input is blocked and its queue at the bound");
    assert!(matches!(error, Error::EngineInputFull { .. }), "{error:?}");
    assert_eq!(
        work_end(),
        in_hand,
        "no allowance for a prompt refused at the bound"
    );
    assert_eq!(
        client.prefill_pending_tokens(),
        3,
        "only the prompt the engine read is in hand"
    );
    // Set only now, so the window counts from the one output below and not from the setup.
    let window = Duration::from_secs(2);
    client.set_silence_death_timeout(window);
    let answered = std::time::Instant::now();
    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: "req-short".into(),
                new_token_ids: vec![10],
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    assert!(matches!(stream.next().await, Some(Ok(_))), "the one output");
    let error = match stream.next().await {
        Some(Err(error)) => error,
        Some(Ok(_)) => panic!("the engine answers once"),
        None => panic!("the stream ended without the engine's death"),
    };
    assert!(is_engine_dead(&error), "{error:?}");
    let elapsed = answered.elapsed();
    assert!(
        elapsed >= window && elapsed < window + Duration::from_secs(2),
        "a window after the engine's last output: {elapsed:?}"
    );
    assert!(!client.is_alive());
}

#[test]
fn a_routed_output_keeps_its_request_id_and_frees_the_step_frame() {
    let mut registry = RequestRegistry::<<VllmProtocol as EngineProtocol>::Output>::default();
    let mut receiver = registry
        .register("req-1".to_string(), 1, true)
        .expect("register");
    let attempt = registry.attempt_of("req-1");
    registry.mark_queued("req-1", attempt, Instant::now());
    let mut frames = batch(
        0,
        EngineCoreOutput {
            request_id: "req-1".into(),
            new_token_ids: vec![10],
            ..Default::default()
        },
    );
    let decoded = VllmProtocol::decode_batch(&frames, &Default::default()).expect("decode");
    let output = decoded.outputs.into_iter().next().expect("one output");
    assert!(
        lies_within(&frames[0], output.request_id().as_bytes()),
        "decoded within the frame, the id is a view of it"
    );
    registry.route(output, Instant::now());
    let (routed, _, _) = receiver.try_recv().expect("routed").expect("an output");
    assert_eq!(routed.request_id(), "req-1");
    assert!(
        !lies_within(&frames[0], routed.request_id().as_bytes()),
        "the routed id is the request's own"
    );
    let frame = frames.pop().expect("the frame");
    assert!(
        frame.try_into_mut().is_ok(),
        "nothing else holds the step frame"
    );
}

#[test]
fn an_add_the_engine_never_received_queues_no_allowance() {
    let mut registry = RequestRegistry::<<VllmProtocol as EngineProtocol>::Output>::default();
    let before = Instant::now();
    let _first = registry.register("req-1".to_string(), 1_000_000, true);
    let _second = registry.register("req-2".to_string(), 1_000_000, true);
    assert_eq!(registry.prefill_pending_tokens(), 0, "nothing handed yet");
    assert_eq!(
        registry.work_end.saturating_duration_since(before),
        Duration::ZERO
    );
    registry.retire("req-2");
    assert_eq!(registry.prefill_pending_tokens(), 0);
    assert_eq!(
        registry.work_end.saturating_duration_since(before),
        Duration::ZERO
    );
    registry.handed("req-1", registry.attempt_of("req-1"), None);
    assert_eq!(registry.prefill_pending_tokens(), 1_000_000);
    let in_hand = registry.work_end.saturating_duration_since(before);
    assert!(
        in_hand >= Duration::from_secs(500) && in_hand < Duration::from_secs(501),
        "a million tokens of prefill in hand: {in_hand:?}"
    );
    registry.handed("req-1", registry.attempt_of("req-1"), None);
    registry.handed("req-2", registry.attempt_of("req-2"), None);
    assert_eq!(registry.prefill_pending_tokens(), 1_000_000);
    assert_eq!(registry.work_end.saturating_duration_since(before), in_hand);
    registry.retire("req-1");
    assert_eq!(registry.prefill_pending_tokens(), 0);
    assert_eq!(registry.work_end.saturating_duration_since(before), in_hand);
}

#[test]
fn the_default_prefill_allowance_is_500_s_per_million_tokens() {
    let mut registry = RequestRegistry::<<VllmProtocol as EngineProtocol>::Output>::default();
    assert_eq!(
        registry.prefill_allowance(1_000_000),
        Duration::from_secs(500)
    );
    assert_eq!(registry.prefill_allowance(0), Duration::ZERO);
    let before = Instant::now();
    let _first = registry.register("req-1".to_string(), 1_000_000, true);
    let _second = registry.register("req-2".to_string(), 1_000_000, true);
    registry.handed("req-1", registry.attempt_of("req-1"), None);
    registry.handed("req-2", registry.attempt_of("req-2"), None);
    let in_hand = registry.work_end.saturating_duration_since(before);
    assert!(
        in_hand >= Duration::from_secs(1_000) && in_hand < Duration::from_secs(1_001),
        "two million tokens of prefill in hand: {in_hand:?}"
    );
    registry.prefill_tokens_per_sec = 0;
    assert_eq!(registry.prefill_allowance(1_000_000), Duration::ZERO);
}

#[test]
fn a_disagreeing_rank_in_the_middle_of_the_group_fails_the_agreement() {
    use crate::protocol::sglang::{SglangLayout, SglangProtocol};

    let engine = |tensor_aux_frames: bool| {
        SglangProtocol::read_layout(&EngineCoreReadyResponse {
            tensor_aux_frames,
            ..default_ready_response()
        })
    };
    let agreeing = [engine(true), engine(true), engine(true)];
    assert_eq!(
        connection_layout::<SglangProtocol>(&agreeing),
        SglangLayout {
            tensor_aux_frames: true,
            ..SglangLayout::default()
        }
    );
    let middle_rank_behind = [engine(true), engine(false), engine(true)];
    assert_eq!(
        connection_layout::<SglangProtocol>(&middle_rank_behind),
        SglangLayout::default()
    );
    assert_eq!(
        connection_layout::<SglangProtocol>(&[]),
        SglangLayout::default()
    );
}

#[test]
fn tokenspeed_timing_only_layout_difference_preserves_agreed_columns() {
    use std::collections::BTreeMap;

    use crate::protocol::tokenspeed::{
        output::{
            SlimOutputLayout, BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, FINISHED_MESSAGES,
            FINISHED_STATUS_CODES, INPUT_TOKEN_LOGPROBS_IDX, INPUT_TOKEN_LOGPROBS_VAL,
            OUTPUT_TOP_LOGPROBS_IDX, OUTPUT_TOP_LOGPROBS_VAL, REQUEST_TIMING,
        },
        TokenSpeedProtocol,
    };

    let layout_for = |extra: &[&str]| {
        let cols: Vec<String> = BASE_COLUMN_NAMES
            .iter()
            .chain(extra.iter())
            .map(|s| (*s).to_owned())
            .collect();
        TokenSpeedProtocol::read_layout(&EngineCoreReadyResponse {
            positional_layouts: BTreeMap::from([(BATCH_TOKEN_ID_OUT_SLIM_TAG.to_owned(), cols)]),
            ..default_ready_response()
        })
    };
    let shared_extra = [
        FINISHED_STATUS_CODES,
        FINISHED_MESSAGES,
        INPUT_TOKEN_LOGPROBS_VAL,
        INPUT_TOKEN_LOGPROBS_IDX,
        OUTPUT_TOP_LOGPROBS_VAL,
        OUTPUT_TOP_LOGPROBS_IDX,
    ];
    let with_timing_extra = [
        FINISHED_STATUS_CODES,
        FINISHED_MESSAGES,
        INPUT_TOKEN_LOGPROBS_VAL,
        INPUT_TOKEN_LOGPROBS_IDX,
        OUTPUT_TOP_LOGPROBS_VAL,
        OUTPUT_TOP_LOGPROBS_IDX,
        REQUEST_TIMING,
    ];
    let negotiated = connection_layout::<TokenSpeedProtocol>(&[
        layout_for(&with_timing_extra),
        layout_for(&shared_extra),
    ]);
    assert_eq!(
        negotiated,
        SlimOutputLayout {
            finish_status: Some(13),
            finish_message: Some(14),
            input_logprobs_val: Some(15),
            input_logprobs_idx: Some(16),
            output_top_logprobs_val: Some(17),
            output_top_logprobs_idx: Some(18),
            request_timing: None,
            ..SlimOutputLayout::default()
        }
    );

    let shifted = connection_layout::<TokenSpeedProtocol>(&[
        layout_for(&[REQUEST_TIMING, FINISHED_STATUS_CODES]),
        layout_for(&[FINISHED_STATUS_CODES]),
    ]);
    assert_eq!(shifted, SlimOutputLayout::default());
}

#[test]
fn tokenspeed_unpaired_logprob_column_mismatch_drops_whole_pair() {
    use std::collections::BTreeMap;

    use crate::protocol::tokenspeed::{
        output::{
            SlimOutputLayout, BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG,
            INPUT_TOKEN_LOGPROBS_IDX, INPUT_TOKEN_LOGPROBS_VAL, INPUT_TOP_LOGPROBS_IDX,
            INPUT_TOP_LOGPROBS_VAL, OUTPUT_TOP_LOGPROBS_IDX, OUTPUT_TOP_LOGPROBS_VAL,
        },
        TokenSpeedProtocol,
    };

    let layout_for = |extra: &[&str]| {
        let cols: Vec<String> = BASE_COLUMN_NAMES
            .iter()
            .chain(extra.iter())
            .map(|s| (*s).to_owned())
            .collect();
        TokenSpeedProtocol::read_layout(&EngineCoreReadyResponse {
            positional_layouts: BTreeMap::from([(BATCH_TOKEN_ID_OUT_SLIM_TAG.to_owned(), cols)]),
            ..default_ready_response()
        })
    };
    let rank0 = layout_for(&[
        INPUT_TOKEN_LOGPROBS_VAL,
        INPUT_TOKEN_LOGPROBS_IDX,
        INPUT_TOP_LOGPROBS_VAL,
        INPUT_TOP_LOGPROBS_IDX,
        OUTPUT_TOP_LOGPROBS_VAL,
        OUTPUT_TOP_LOGPROBS_IDX,
    ]);
    let rank1 = layout_for(&[
        INPUT_TOKEN_LOGPROBS_VAL,
        "extra_col",
        INPUT_TOKEN_LOGPROBS_IDX,
        INPUT_TOP_LOGPROBS_VAL,
        OUTPUT_TOP_LOGPROBS_VAL,
        INPUT_TOP_LOGPROBS_IDX,
        OUTPUT_TOP_LOGPROBS_IDX,
    ]);
    let negotiated = connection_layout::<TokenSpeedProtocol>(&[rank0, rank1]);
    assert_eq!(
        negotiated,
        SlimOutputLayout::default(),
        "agreed logprob value column without matching id column must drop the whole pair"
    );

    let top_rank0 = layout_for(&[OUTPUT_TOP_LOGPROBS_VAL, OUTPUT_TOP_LOGPROBS_IDX]);
    let top_rank1 = layout_for(&[
        OUTPUT_TOP_LOGPROBS_VAL,
        "extra_col",
        OUTPUT_TOP_LOGPROBS_IDX,
    ]);
    assert_eq!(
        connection_layout::<TokenSpeedProtocol>(&[top_rank0, top_rank1]),
        SlimOutputLayout::default()
    );

    let prompt_top_rank0 = layout_for(&[INPUT_TOP_LOGPROBS_VAL, INPUT_TOP_LOGPROBS_IDX]);
    let prompt_top_rank1 =
        layout_for(&[INPUT_TOP_LOGPROBS_VAL, "extra_col", INPUT_TOP_LOGPROBS_IDX]);
    assert_eq!(
        connection_layout::<TokenSpeedProtocol>(&[prompt_top_rank0, prompt_top_rank1]),
        SlimOutputLayout::default()
    );
}

#[test]
fn tokenspeed_identical_unpaired_logprob_layouts_drop_unpaired_columns() {
    use std::collections::BTreeMap;

    use crate::protocol::tokenspeed::{
        output::{
            decode_slim_batch, SlimOutputLayout, BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG,
            INPUT_TOKEN_LOGPROBS_IDX, INPUT_TOKEN_LOGPROBS_VAL, INPUT_TOP_LOGPROBS_VAL,
            OUTPUT_TOP_LOGPROBS_IDX, OUTPUT_TOP_LOGPROBS_VAL, REQUEST_TIMING,
        },
        TokenSpeedProtocol,
    };

    let layout_for = |extra: &[&str]| {
        let cols: Vec<String> = BASE_COLUMN_NAMES
            .iter()
            .chain(extra.iter())
            .map(|s| (*s).to_owned())
            .collect();
        TokenSpeedProtocol::read_layout(&EngineCoreReadyResponse {
            positional_layouts: BTreeMap::from([(BATCH_TOKEN_ID_OUT_SLIM_TAG.to_owned(), cols)]),
            ..default_ready_response()
        })
    };

    let single = layout_for(&[INPUT_TOKEN_LOGPROBS_VAL, REQUEST_TIMING]);
    let negotiated = connection_layout::<TokenSpeedProtocol>(&[single]);
    assert_eq!(
        negotiated,
        SlimOutputLayout {
            request_timing: Some(14),
            ..SlimOutputLayout::default()
        },
        "single engine declaring unpaired input_token_logprobs_val must drop it"
    );

    let frame = serde_json::json!([
        BATCH_TOKEN_ID_OUT_SLIM_TAG,
        ["r1"],
        [[7]],
        ["stop"],
        [4],
        [1],
        [0],
        [[0.0]],
        [[7]],
        0,
        0,
        0,
        0,
        4,
        [[-0.25, -0.5]],
        [null],
    ]);
    let bytes = rmp_serde::to_vec(&frame).unwrap();
    let outputs = decode_slim_batch(&bytes, &negotiated)
        .unwrap()
        .into_outputs()
        .unwrap();
    assert!(outputs[0].input_logprobs_val.is_empty());

    let identical_vals = layout_for(&[
        INPUT_TOKEN_LOGPROBS_VAL,
        INPUT_TOP_LOGPROBS_VAL,
        OUTPUT_TOP_LOGPROBS_VAL,
        REQUEST_TIMING,
    ]);
    assert_eq!(
        connection_layout::<TokenSpeedProtocol>(&[identical_vals.clone(), identical_vals]),
        SlimOutputLayout {
            request_timing: Some(16),
            ..SlimOutputLayout::default()
        }
    );

    let idx_only = layout_for(&[INPUT_TOKEN_LOGPROBS_IDX, OUTPUT_TOP_LOGPROBS_IDX]);
    assert_eq!(
        connection_layout::<TokenSpeedProtocol>(&[idx_only]),
        SlimOutputLayout::default()
    );
}

#[tokio::test]
async fn output_window_admitted_at_excludes_input_credit_wait() {
    let (client, mut engine, _ns) = connect().await;
    client.set_input_queue_limit(1, usize::MAX);
    let held = client.inner.reserve_input(1).await;

    let before_submit = Instant::now();
    let submit = client.submit(request_for("stalled-admit", 0));
    tokio::pin!(submit);
    assert!(submit.as_mut().now_or_never().is_none());
    tokio::select! {
        res = &mut submit => panic!(
            "submit must stall while input credit is held: {:?}",
            res.map(|_| "Ok(stream)")
        ),
        () = tokio::time::sleep(Duration::from_millis(80)) => {}
    }
    let before_release = Instant::now();
    drop(held);

    let mut stream = tokio::time::timeout(TIMEOUT, submit)
        .await
        .expect("submit completes after credit release")
        .unwrap();
    tokio::time::timeout(TIMEOUT, engine.recv())
        .await
        .expect("engine receives stalled-admit")
        .unwrap();

    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: "stalled-admit".into(),
                new_token_ids: vec![10],
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .expect("chunk output")
        .unwrap()
        .unwrap();
    let (admitted_chunk, received_chunk) = stream.output_window().expect("chunk window");
    assert!(
        admitted_chunk >= before_release,
        "admitted_at must come after reserve_input releases credit"
    );
    assert!(admitted_chunk <= received_chunk);
    assert!(admitted_chunk.duration_since(before_submit) >= Duration::from_millis(75));

    engine
        .send_output(batch(
            0,
            EngineCoreOutput {
                request_id: "stalled-admit".into(),
                new_token_ids: vec![11],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            },
        ))
        .await
        .unwrap();
    tokio::time::timeout(TIMEOUT, stream.next())
        .await
        .expect("terminal output")
        .unwrap()
        .unwrap();
    let (admitted_done, received_done) = stream.output_window().expect("terminal window");
    assert_eq!(admitted_done, admitted_chunk);
    assert!(received_done >= received_chunk);
}

#[tokio::test]
async fn each_rank_of_a_group_is_sent_the_add_request_its_own_release_reads() {
    use crate::protocol::vllm::{VllmLayout, VllmProtocol};

    let ranks = [
        ("0.33.2", VllmLayout::TokenList),
        ("0.34.0", VllmLayout::TokenArray),
    ];
    let (client, mut engines, _ns) =
        connect_declaring::<VllmProtocol>(ranks.map(|(version, _)| EngineCoreReadyResponse {
            vllm_version: version.to_string(),
            ..default_ready_response()
        }))
        .await;

    let mut streams = Vec::new();
    for ((rank, (version, layout)), engine) in (0u32..).zip(ranks).zip(&mut engines) {
        let request = request_for(version, rank);
        let (expected, _) = VllmProtocol::encode_add(&request, &layout).unwrap();
        streams.push(client.submit(request).await.unwrap());
        let frames = tokio::time::timeout(TIMEOUT, engine.recv_request())
            .await
            .expect("the add-request should reach its rank")
            .unwrap();
        assert_eq!(
            frames[1][..],
            expected[..],
            "the add-request sent to the rank on {version}"
        );
    }
}

#[tokio::test]
async fn each_scheduler_of_a_group_is_sent_a_large_tensor_as_it_declared() {
    use crate::{
        codec::tensor::TENSOR_AUX_MIN_BYTES,
        protocol::sglang::{
            multimodal::{
                SglangWireMmInputs, SglangWireMmItem, SglangWireModality, SglangWireTensor,
            },
            request::{SglangRequest, TokenizedGenerateReqInput},
            SglangLayout, SglangProtocol,
        },
    };

    let declared = [false, true];
    let (client, mut engines, _ns) =
        connect_declaring::<SglangProtocol>(declared.map(|tensor_aux_frames| {
            EngineCoreReadyResponse {
                tensor_aux_frames,
                ..default_ready_response()
            }
        }))
        .await;

    let mut streams = Vec::new();
    for ((rank, tensor_aux_frames), engine) in (0u32..).zip(declared).zip(&mut engines) {
        let feature = Bytes::from(vec![9u8; TENSOR_AUX_MIN_BYTES]);
        let request = SglangRequest::Generate(TokenizedGenerateReqInput {
            rid: format!("to-{rank}"),
            input_ids: vec![1, 7, 2],
            routed_dp_rank: Some(rank),
            mm_inputs: Some(SglangWireMmInputs {
                mm_items: vec![SglangWireMmItem {
                    modality: SglangWireModality::Image,
                    hash: None,
                    offsets: Some(vec![(1, 1)]),
                    feature: Some(
                        SglangWireTensor::new("uint8", vec![feature.len() as u64], feature)
                            .unwrap(),
                    ),
                    model_specific_data: std::collections::BTreeMap::new(),
                }],
                im_token_id: Some(7),
                video_token_id: None,
            }),
            ..TokenizedGenerateReqInput::default()
        });
        let layout = SglangLayout {
            tensor_aux_frames,
            ..SglangLayout::default()
        };
        let (payload, aux) = SglangProtocol::encode_add(&request, &layout).unwrap();
        assert_eq!(aux.is_empty(), !tensor_aux_frames);
        streams.push(client.submit(request).await.unwrap());
        let frames = tokio::time::timeout(TIMEOUT, engine.recv_request())
            .await
            .expect("the add-request should reach its scheduler")
            .unwrap();
        assert_eq!(
            frames.len() - 2,
            aux.len(),
            "the auxiliary frames sent to the scheduler that declared {tensor_aux_frames}"
        );
        assert!(
            frames[1][..] == payload[..] && frames[2..] == aux[..],
            "the add-request sent to the scheduler that declared {tensor_aux_frames}"
        );
    }
}

async fn connect_declaring<P: EngineProtocol>(
    ready: [EngineCoreReadyResponse; 2],
) -> (Client<P>, Vec<MockEngine>, IpcNamespace) {
    let ns = IpcNamespace::new().unwrap();
    let (handshake, input, output) = (
        ns.handshake_endpoint(),
        ns.input_endpoint(),
        ns.output_endpoint(),
    );
    let count = ready.len();
    let engines = (0u32..).zip(ready).map(|(rank, ready)| {
        let ready = EngineCoreReadyResponse {
            data_parallel_rank: rank,
            ..ready
        };
        connect_to_frontend(&handshake, EngineId::from_engine_index(rank), ready)
    });
    let (transport, engines) = tokio::join!(
        connect_handshake(&handshake, count, &input, &output, TIMEOUT),
        futures::future::join_all(engines),
    );
    let engines = engines.into_iter().map(Result::unwrap).collect();
    (Client::new(transport.unwrap()), engines, ns)
}

#[tokio::test]
async fn kv_transfer_samples_fold_for_a_taker_until_taken() {
    let (client, mut engine, _ns) = connect().await;
    let report = |durations: Vec<f64>| {
        EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats::default()),
            kv_transfer: Some(Box::new(
                KvTransferStats::default().with_samples("transfer_duration", durations),
            )),
            ..Default::default()
        })
    };
    let marker = |running: u64| {
        EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: running,
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    async fn routed(client: &EngineCoreClient, running: u64) {
        let deadline = Instant::now() + TIMEOUT;
        while client.engine_load(0).map(|load| load.num_running) != Some(running) {
            assert!(
                Instant::now() < deadline,
                "the marker {running} never arrived"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    for outputs in [report(vec![0.7]), marker(5)] {
        engine
            .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
            .await
            .unwrap();
    }
    routed(&client, 5).await;
    assert!(
        client.take_kv_transfer().is_empty(),
        "without a taker nothing is kept"
    );
    client.keep_kv_transfer();
    for outputs in [report(vec![0.1]), report(vec![0.3]), marker(7)] {
        engine
            .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
            .await
            .unwrap();
    }
    routed(&client, 7).await;
    let taken = client.take_kv_transfer();
    assert_eq!(taken.len(), 1, "{taken:?}");
    let (engine_index, stats) = &taken[0];
    assert_eq!(*engine_index, 0);
    assert_eq!(stats.samples("transfer_duration"), Some(&[0.1, 0.3][..]));
    assert!(client.take_kv_transfer().is_empty(), "taken once");
}

#[tokio::test]
async fn cache_hits_sum_for_a_taker_until_taken() {
    let (client, mut engine, _ns) = connect().await;
    let step = |running: u64, hits: Option<CacheHits>| {
        EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: running,
                ..Default::default()
            }),
            cache_hits: hits.map(Box::new),
            ..Default::default()
        })
    };
    async fn routed(client: &EngineCoreClient, running: u64) {
        let deadline = Instant::now() + TIMEOUT;
        while client.engine_load(0).map(|load| load.num_running) != Some(running) {
            assert!(
                Instant::now() < deadline,
                "the step with {running} running never arrived"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }
    let admitted = CacheHits::default()
        .with(CacheHitSource::Device, 64)
        .with(CacheHitSource::Host, 32);
    // Nobody asked: the hits are not kept.
    engine
        .send_output(vec![Bytes::from(
            encode_msgpack(&step(5, Some(admitted))).unwrap(),
        )])
        .await
        .unwrap();
    routed(&client, 5).await;
    assert!(
        client.take_cache_hits().is_empty(),
        "without a taker nothing is kept"
    );
    // A taker asked: the hits sum until taken, once.
    client.keep_cache_hits();
    let disk = CacheHits::default().with(CacheHitSource::Disk, 16);
    for outputs in [step(6, Some(admitted)), step(7, None), step(8, Some(disk))] {
        engine
            .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
            .await
            .unwrap();
    }
    routed(&client, 8).await;
    let taken = client.take_cache_hits();
    assert_eq!(
        taken,
        vec![(
            0,
            CacheHits::default()
                .with(CacheHitSource::Device, 64)
                .with(CacheHitSource::Host, 32)
                .with(CacheHitSource::Disk, 16)
        )]
    );
    assert!(client.take_cache_hits().is_empty(), "taken once");
}

/// Reservation is atomic at the boundary, and overflow cannot wrap usage.
#[test]
fn retained_input_rejects_exhaustion_and_overflow() {
    let total = Arc::new(AtomicUsize::new(0));
    let first = RetainedInput::reserve(&total, 7, 10).unwrap();
    assert!(matches!(
        RetainedInput::reserve(&total, 4, 10),
        Err(Error::EngineInputBytesFull {
            retained_bytes: 7,
            request_bytes: 4,
            limit_bytes: 10
        })
    ));
    let control = RetainedInput::reserve(&total, 4, usize::MAX).unwrap();
    assert_eq!(total.load(Ordering::Relaxed), 11);
    drop((first, control));
    let full = RetainedInput::reserve(&total, usize::MAX, usize::MAX).unwrap();
    assert!(RetainedInput::reserve(&total, 1, usize::MAX).is_err());
    assert_eq!(total.load(Ordering::Relaxed), usize::MAX);
    drop(full);
    assert_eq!(total.load(Ordering::Relaxed), 0);
}

#[test]
fn retained_input_concurrent_reservations_are_bounded() {
    let total = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(std::sync::Barrier::new(16));
    std::thread::scope(|scope| {
        for _ in 0..16 {
            let total = total.clone();
            let barrier = barrier.clone();
            scope.spawn(move || {
                let reservation = RetainedInput::reserve(&total, 1, 4);
                barrier.wait();
                assert_eq!(total.load(Ordering::Relaxed), 4);
                barrier.wait();
                drop(reservation);
            });
        }
    });
    assert_eq!(total.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn retained_input_covers_active_queued_cancelled_and_closed_frames() {
    let (client, _engine, _ns) = connect().await;
    client.set_input_queue_limit(1, 1);
    client.set_input_byte_limit(10);
    let transport_credit = client.inner.reserve_input(1).await;
    let id = EngineId::from_engine_index(0);
    let first = client
        .inner
        .queue_write(
            &id,
            Bytes::from_static(b"x"),
            vec![0; 3],
            vec![Bytes::from_static(b"aux")],
            Some(6),
        )
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while client.inner.writing_since.lock().is_none() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(client.inner.waiting_adds.load(Ordering::Relaxed), 0);
    assert_eq!(client.inner.retained_input_bytes.load(Ordering::Relaxed), 6);
    let second = client
        .inner
        .queue_write(&id, Bytes::from_static(b"x"), vec![0; 4], vec![], Some(4))
        .unwrap();
    drop((first, second));
    assert!(matches!(
        client
            .send_typed(&id, Bytes::from_static(b"x"), vec![0], vec![])
            .await,
        Err(Error::EngineInputBytesFull {
            retained_bytes: 10,
            ..
        })
    ));
    client
        .inner
        .queue_frame(&id, Bytes::from_static(b"x"), vec![0], vec![], None, None)
        .unwrap();
    let total = client.inner.retained_input_bytes.clone();
    assert_eq!(total.load(Ordering::Relaxed), 11);
    drop(client);
    tokio::time::timeout(TIMEOUT, async {
        while total.load(Ordering::Relaxed) != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    drop(transport_credit);
}

#[tokio::test]
async fn retained_input_releases_on_send_and_enqueue_failure() {
    let (client, _engine, _ns) = connect().await;
    let missing = EngineId::from_engine_index(99);
    assert!(client
        .send_typed(&missing, Bytes::from_static(b"x"), vec![0; 4], vec![])
        .await
        .is_err());
    assert_eq!(client.inner.retained_input_bytes.load(Ordering::Relaxed), 0);
    let inner = client.inner.clone();
    drop(client);
    tokio::time::timeout(TIMEOUT, async {
        while !inner.input_tx.is_closed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    inner.admit_add(4).unwrap();
    assert!(matches!(
        inner.queue_frame(
            &missing,
            Bytes::from_static(b"x"),
            vec![0; 4],
            vec![],
            None,
            Some(4)
        ),
        Err(Error::ClientClosed { .. })
    ));
    assert_eq!(inner.retained_input_bytes.load(Ordering::Relaxed), 0);
    assert_eq!(inner.waiting_adds.load(Ordering::Relaxed), 0);
    assert_eq!(inner.waiting_add_bytes.load(Ordering::Relaxed), 0);
    let client = EngineCoreClient {
        inner: Arc::clone(&inner),
        tasks: Vec::new(),
    };
    assert!(matches!(
        client
            .submit_inner(request_for("owned-closed", 0), Vec::new(), true)
            .await,
        Err(Error::ClientClosed { .. })
    ));
    assert_eq!(inner.retained_input_bytes.load(Ordering::Relaxed), 0);
    assert_eq!(inner.waiting_adds.load(Ordering::Relaxed), 0);
    assert_eq!(inner.waiting_add_bytes.load(Ordering::Relaxed), 0);
    assert!(inner.routing.lock().all_inflight_empty());
    assert!(inner.registry.lock().requests.is_empty());
}

#[tokio::test]
async fn retained_input_releases_after_successful_send() {
    let (client, mut engine, _ns) = connect().await;
    let stream = client
        .submit(request_for("retained-success", 0))
        .await
        .unwrap();
    assert_eq!(client.inner.retained_input_bytes.load(Ordering::Relaxed), 0);
    let _ = tokio::time::timeout(TIMEOUT, engine.recv()).await.unwrap();
    drop(stream);
}

#[tokio::test]
async fn retained_input_releases_on_timeout_and_peer_disconnect() {
    for disconnect in [false, true] {
        let (client, engine, _ns) = connect().await;
        client.set_input_queue_limit(1, 1);
        if !disconnect {
            client.set_input_death_timeout(Duration::from_millis(20));
        }
        let credit = client.inner.reserve_input(1).await;
        let id = EngineId::from_engine_index(0);
        for _ in 0..2 {
            client
                .inner
                .queue_frame(
                    &id,
                    Bytes::from_static(b"x"),
                    vec![0; 4],
                    vec![],
                    None,
                    Some(4),
                )
                .unwrap();
        }
        assert_eq!(client.inner.retained_input_bytes.load(Ordering::Relaxed), 8);
        let engine = if disconnect {
            drop(engine);
            None
        } else {
            Some(engine)
        };
        tokio::time::timeout(TIMEOUT, async {
            while client.inner.retained_input_bytes.load(Ordering::Relaxed) != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(!client.is_alive());
        drop((credit, engine));
    }
}

#[tokio::test]
async fn engine_load_sample_tracks_idle_break_rollback_and_pending_abort() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let engine_id = engines_id(&client, 0);

    assert!(client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .is_none());
    let _ = client.inner.select_engine(Some(0), "cold", PLAIN).unwrap();
    assert!(client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .is_none());
    client.inner.release_one(&engine_id, "cold", None);

    let mut first = client.submit(request_for("first", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "first", 7, 1, 0.4).await;
    while first.next().await.is_some() {}

    tokio::time::sleep(Duration::from_millis(120)).await;
    let idle = client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .unwrap();
    assert_eq!(idle.age, Duration::ZERO);
    let hb = client
        .engine_load_sample(0, IdleAging::FromLastBatch)
        .unwrap();
    assert!(hb.measured_at >= idle.measured_at);
    assert!(hb.age >= Duration::from_millis(100), "{:?}", hb.age);

    let _ = client
        .inner
        .select_engine(Some(0), "rolled-back", PLAIN)
        .unwrap();
    tokio::time::sleep(Duration::from_millis(60)).await;
    client.inner.release_one(&engine_id, "rolled-back", None);
    assert_eq!(
        client
            .engine_load_sample(0, IdleAging::ZeroWhileIdle)
            .unwrap()
            .age,
        Duration::ZERO
    );

    let before_break = std::time::Instant::now();
    let (_, second_seq) = client
        .inner
        .select_engine(Some(0), "second", PLAIN)
        .unwrap();
    client
        .inner
        .mark_admitted(&engine_id, "second", second_seq, 0);
    tokio::time::sleep(Duration::from_millis(40)).await;
    let after_break = client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .unwrap();
    let bound = before_break.elapsed() + Duration::from_millis(5);
    assert!(
        after_break.age >= Duration::from_millis(30) && after_break.age <= bound,
        "expected age near 40ms from idle_until (bound {bound:?}), got {:?}",
        after_break.age
    );

    client.inner.release_one(
        &engine_id,
        "second",
        Some(RequestProgress {
            started: true,
            generated: false,
        }),
    );
    tokio::time::sleep(Duration::from_millis(40)).await;
    let after_abort = client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .unwrap();
    assert!(
        after_abort.age >= after_break.age + Duration::from_millis(30),
        "pending abort must keep aging: before={:?} after={:?}",
        after_break.age,
        after_abort.age
    );
}

#[tokio::test]
async fn engine_load_sample_idle_until_uses_tokio_clock() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let mut first = client.submit(request_for("first", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "first", 7, 1, 0.4).await;
    while first.next().await.is_some() {}

    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(5)).await;
    assert_eq!(
        client
            .engine_load_sample(0, IdleAging::ZeroWhileIdle)
            .unwrap()
            .age,
        Duration::ZERO
    );

    let _ = client
        .inner
        .select_engine(Some(0), "second", PLAIN)
        .unwrap();
    assert_eq!(
        client
            .engine_load_sample(0, IdleAging::ZeroWhileIdle)
            .unwrap()
            .age,
        Duration::ZERO
    );

    tokio::time::advance(Duration::from_millis(75)).await;
    assert_eq!(
        client
            .engine_load_sample(0, IdleAging::ZeroWhileIdle)
            .unwrap()
            .age,
        Duration::from_millis(75)
    );
}

#[tokio::test]
async fn terminal_disconnect_clears_cached_loads() {
    use crate::ENGINE_CORE_DEAD_SENTINEL;

    let (client, mut engine, _ns) = connect().await;
    let stats = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 3,
            num_waiting_reqs: 1,
            kv_cache_usage: 0.5,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&stats).unwrap())])
        .await
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while client.engine_load(0).is_none() {
        assert!(Instant::now() < deadline, "load snapshot recorded");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .is_some());

    engine
        .send_output(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
        .await
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while client.is_alive() {
        assert!(Instant::now() < deadline, "client closes");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    assert!(client.engine_load(0).is_none());
    assert!(client.engine_load_observation(0).is_none());
    assert!(client.engine_load_observations().is_empty());
    assert!(client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .is_none());
}

#[tokio::test]
async fn engine_load_observations_reads_all_ranks_under_one_routing_lock() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let (client, mut engines, _ns) = connect_ranks(3, false).await;
    let mut first = client.submit(request_for("first", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    send_finish_with_kv(&mut engines[0], "first", 7, 1, 0.4).await;
    while first.next().await.is_some() {}

    {
        let mut routing = client.inner.routing.lock();
        let now = std::time::Instant::now();
        routing.load.insert(
            0,
            ReceivedLoad {
                load: EngineLoad {
                    num_running: 0,
                    num_waiting: 0,
                    kv_cache_usage: 0.4,
                    active_kv_usage: Some(0.4),
                    num_waiting_uncached_tokens: Some(0),
                    ..Default::default()
                },
                received_at: now,
                kv_measured_at: Some(now),
                kv_fresh: true,
            },
        );
        routing.load.insert(
            1,
            ReceivedLoad {
                load: EngineLoad {
                    num_running: 2,
                    num_waiting: 1,
                    kv_cache_usage: 0.5,
                    active_kv_usage: Some(0.5),
                    num_waiting_uncached_tokens: None,
                    ..Default::default()
                },
                received_at: now,
                kv_measured_at: Some(now),
                kv_fresh: true,
            },
        );
    }

    let obs = client.engine_load_observations();
    assert_eq!(obs.len(), 2, "cold rank 2 must be omitted");
    assert_eq!(obs[0].0, 0);
    assert_eq!(obs[0].1.active_kv_usage, Some(0.0));
    assert_eq!(obs[0].1.num_waiting_uncached_tokens, Some(0));
    assert_eq!(obs[1].0, 1);
    assert_eq!(obs[1].1.active_kv_usage, Some(0.5));
    assert_eq!(obs[1].1.num_waiting_uncached_tokens, None);

    let stop = Arc::new(AtomicBool::new(false));
    let saw_mid = Arc::new(AtomicBool::new(false));
    let writer_stop = Arc::clone(&stop);
    let writer_saw = Arc::clone(&saw_mid);
    let inner = Arc::clone(&client.inner);
    let writer = std::thread::spawn(move || {
        let mut synced = false;
        for gen in 1..=2_000u64 {
            if writer_stop.load(Ordering::Relaxed) {
                break;
            }
            let queued = match gen % 3 {
                0 => Some(0),
                1 => Some(gen * 10),
                _ => None,
            };
            let load = EngineLoad {
                num_running: gen,
                num_waiting: gen % 2,
                num_waiting_uncached_tokens: queued,
                ..Default::default()
            };
            {
                let mut routing = inner.routing.lock();
                let now = std::time::Instant::now();
                routing.load.insert(
                    0,
                    ReceivedLoad {
                        load,
                        received_at: now,
                        kv_measured_at: Some(now),
                        kv_fresh: true,
                    },
                );
                routing.load.insert(
                    1,
                    ReceivedLoad {
                        load,
                        received_at: now,
                        kv_measured_at: Some(now),
                        kv_fresh: true,
                    },
                );
            }
            if gen == 1_000 {
                let deadline = std::time::Instant::now() + Duration::from_secs(5);
                while !writer_saw.load(Ordering::Acquire)
                    && !writer_stop.load(Ordering::Relaxed)
                    && std::time::Instant::now() < deadline
                {
                    std::thread::yield_now();
                }
                synced = writer_saw.load(Ordering::Acquire);
            }
        }
        writer_stop.store(true, Ordering::Relaxed);
        synced
    });

    let mut validated = 0usize;
    while !stop.load(Ordering::Relaxed) {
        let rows = client.engine_load_observations();
        assert_eq!(rows.len(), 2);
        let r0 = rows[0].1;
        let r1 = rows[1].1;
        if r0.num_running > 0 {
            assert_eq!(
                r0.num_running, r1.num_running,
                "both ranks must come from the same routing lock acquisition"
            );
            let expected_queued = match r0.num_running % 3 {
                0 => Some(0),
                1 => Some(r0.num_running * 10),
                _ => None,
            };
            assert_eq!(r0.num_waiting, r0.num_running % 2);
            assert_eq!(r0.num_waiting_uncached_tokens, expected_queued);
            assert_eq!(r1.num_waiting_uncached_tokens, expected_queued);
            validated += 1;
            if r0.num_running >= 1_000 {
                saw_mid.store(true, Ordering::Release);
            }
        }
    }
    assert!(
        writer.join().expect("writer thread joined"),
        "reader must validate the intermediate writer generation before writer finishes"
    );
    assert!(validated > 0);
}

#[tokio::test]
async fn deferred_waiting_excluded_from_exposed_waiting_but_blocks_false_idle_and_guides_dp() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;

    let initial_idle = send_idle_kv(&mut engines[0], &client, 0.25).await;
    assert_eq!(initial_idle.active_kv_usage, Some(0.0));

    let load = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                num_skipped_waiting_reqs: 2,
                kv_cache_usage: 0.625,
            }),
            ..Default::default()
        },
        0.625,
    )
    .await;
    assert_eq!(load.num_waiting, 0);
    assert_eq!(load.num_skipped_waiting, 2);
    assert!(
        client.inner.routing.lock().ranks[&0].idle == Idle::Unknown,
        "deferred waiting requests must clear confirmed idle"
    );
    assert_eq!(
        load.active_kv_usage,
        Some(0.625),
        "deferred waiting requests must clear confirmed idle and preserve measured active KV"
    );

    // Rank 0 scores 2 + 2*6*(0.625 - 0.5) = 3.5; rank 1 scores 3.0, so score (not scan order) picks rank 1.
    send_batch_and_wait_kv(
        &mut engines[1],
        &client,
        RequestBatchOutputs {
            engine_index: 1,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 3,
                num_waiting_reqs: 0,
                num_skipped_waiting_reqs: 0,
                kv_cache_usage: 0.625,
            }),
            ..Default::default()
        },
        0.625,
    )
    .await;
    let mut stream = unpinned_request_lands_on(&client, &mut engines[1], "unpinned").await;

    let finish_outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 1,
        outputs: vec![EngineCoreOutput {
            request_id: "unpinned".into(),
            new_token_ids: vec![7],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
            num_skipped_waiting_reqs: 4,
            kv_cache_usage: 0.42,
        }),
        finished_requests: Some(std::collections::BTreeSet::from(["unpinned".to_string()])),
        ..Default::default()
    });
    engines[1]
        .send_output(vec![Bytes::from(encode_msgpack(&finish_outputs).unwrap())])
        .await
        .unwrap();
    while stream.next().await.is_some() {}
    let finished = client.engine_load(1).expect("rank 1 load stored");
    assert_eq!(
        (
            finished.num_running,
            finished.num_waiting,
            finished.num_skipped_waiting,
        ),
        (0, 0, 0)
    );
    assert_eq!(finished.active_kv_usage, Some(0.0));

    let drained = send_idle_kv(&mut engines[0], &client, 0.31).await;
    assert_eq!(drained.num_waiting, 0);
    assert_eq!(drained.num_skipped_waiting, 0);
    assert_eq!(drained.active_kv_usage, Some(0.0));
}

#[tokio::test]
async fn pd_decode_requests_keep_prefill_pending_and_wedge_timeout_bounded() {
    let (client, mut engine, _ns) = connect().await;
    client.set_prefill_tokens_per_sec(2_000);

    let mut streams = Vec::new();
    for i in 0..16u32 {
        let mut req = pd_request(&format!("pd-dec-{i}"), 0, true);
        req.prompt_token_ids = Some(vec![1; 2_000]);
        let stream = client.submit(req).await.unwrap();
        engine.recv().await.unwrap();
        streams.push(stream);
    }
    assert_eq!(client.prefill_pending_tokens(), 16);

    // Arm the short silence window only after the setup loop so host CPU stalls during setup
    // cannot expire the watchdog early; an empty stats tick re-arms it from `prefill_pending`.
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    let started = std::time::Instant::now();
    let tick = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        scheduler_stats: Some(SchedulerStats::default()),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&tick).unwrap())])
        .await
        .unwrap();

    let error = streams[0]
        .next()
        .await
        .expect("an item")
        .expect_err("wedged decode engine must die near window without 16 s prompt inflation");
    assert!(is_engine_dead(&error), "{error:?}");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(3),
        "decode wedge timeout inflated by remote prompt tokens: {elapsed:?}"
    );
    assert!(!client.is_alive());
}

#[tokio::test]
async fn submit_with_prefill_tokens_overrides_pending_and_clears_on_output_and_cancel() {
    let (client, mut engine, _ns) = connect().await;
    let at_send = &mut || ();
    let mut s0 = client
        .submit_with_prefill_tokens(
            long_request("fan-0", 400),
            Vec::new(),
            |id| {
                assert_eq!(id.engine_index(), Some(0));
                Some(400)
            },
            at_send,
        )
        .await
        .unwrap();
    engine.recv().await.unwrap();
    let mut s1 = client
        .submit_with_prefill_tokens(long_request("fan-1", 400), Vec::new(), |_| Some(0), at_send)
        .await
        .unwrap();
    engine.recv().await.unwrap();
    assert_eq!(client.prefill_pending_tokens(), 400);

    engine.send_output(finished_output("fan-1")).await.unwrap();
    assert!(s1.next().await.unwrap().unwrap().finished());
    assert_eq!(client.prefill_pending_tokens(), 400);

    engine.send_output(finished_output("fan-0")).await.unwrap();
    assert!(s0.next().await.unwrap().unwrap().finished());
    assert_eq!(client.prefill_pending_tokens(), 0);

    let s2 = client
        .submit_with_prefill_tokens(
            long_request("tail-0", 500),
            Vec::new(),
            |_| Some(3),
            at_send,
        )
        .await
        .unwrap();
    engine.recv().await.unwrap();
    assert_eq!(client.prefill_pending_tokens(), 3);
    drop(s2);
    client.flush_aborts().await;
    assert!(matches!(
        engine.recv().await.unwrap(),
        EngineInbound::Abort(ids) if ids == ["tail-0"]
    ));
    assert_eq!(client.prefill_pending_tokens(), 0);
}

#[tokio::test(start_paused = true)]
async fn handed_preserves_unexplained_silence_across_zero_and_small_allowances() {
    let mut registry = RequestRegistry::<<VllmProtocol as EngineProtocol>::Output> {
        silence_window: Duration::from_secs(10),
        prefill_tokens_per_sec: 2_000,
        ..RequestRegistry::default()
    };

    let _r0 = registry.register("pd-0".to_string(), 1, true).unwrap();
    let initial_work_end = registry.work_end;
    registry.handed("pd-0", registry.attempt_of("pd-0"), None);
    assert_eq!(registry.work_end, initial_work_end);

    tokio::time::advance(Duration::from_secs(5)).await;
    assert_eq!(
        registry.unexplained_for(Instant::now()),
        Duration::from_secs(5)
    );

    let _sib = registry.register("sib-0".to_string(), 0, true).unwrap();
    registry.handed("sib-0", registry.attempt_of("sib-0"), None);
    let _r1 = registry.register("pd-1".to_string(), 1, true).unwrap();
    registry.handed("pd-1", registry.attempt_of("pd-1"), None);
    assert_eq!(registry.work_end, initial_work_end);
    assert_eq!(
        registry.unexplained_for(Instant::now()),
        Duration::from_secs(5)
    );

    tokio::time::advance(Duration::from_secs(3)).await;
    let _tail = registry.register("pd-tail".to_string(), 4, true).unwrap();
    registry.handed("pd-tail", registry.attempt_of("pd-tail"), None);
    let at_tail = Instant::now();
    assert_eq!(registry.unexplained_for(at_tail), Duration::from_secs(8));
    assert_eq!(registry.work_end, at_tail + Duration::from_millis(2));

    tokio::time::advance(Duration::from_secs(2) + Duration::from_millis(2)).await;
    assert_eq!(
        registry.unexplained_for(Instant::now()),
        Duration::from_secs(10)
    );
}

#[tokio::test]
async fn steady_zero_and_tail_arrivals_do_not_postpone_silence_death() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    client.set_prefill_tokens_per_sec(2_000);

    let mut pd0 = pd_request("pd-0", 0, true);
    pd0.prompt_token_ids = Some(vec![1; 2_000]);
    let mut first = client.submit(pd0).await.unwrap();
    engine.recv().await.unwrap();

    let started = std::time::Instant::now();
    let mut held = Vec::new();
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    tick.tick().await;
    let mut seq = 0u32;
    let error = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            tokio::select! {
                biased;
                item = first.next() => {
                    break item.expect("an item").expect_err("wedged engine must die");
                }
                _ = tick.tick() => {
                    seq += 1;
                    let at_send = &mut || ();
                    let res = match seq % 4 {
                        0 => client
                            .submit_with_prefill_tokens(
                                long_request(&format!("sib-{seq}"), 500),
                                Vec::new(),
                                |_| Some(0),
                                at_send,
                            )
                            .await,
                        1 => {
                            let mut notice = pd_request(&format!("notice-{seq}"), 0, true);
                            notice.abort_immediately = true;
                            client.submit(notice).await
                        }
                        2 => {
                            let mut dec = pd_request(&format!("dec-{seq}"), 0, true);
                            dec.prompt_token_ids = Some(vec![1; 2_000]);
                            client.submit(dec).await
                        }
                        _ => client
                            .submit_with_prefill_tokens(
                                long_request(&format!("tail-{seq}"), 500),
                                Vec::new(),
                                |_| Some(4),
                                at_send,
                            )
                            .await,
                    };
                    if let Ok(stream) = res {
                        let _ = engine.recv().await;
                        held.push(stream);
                    }
                }
            }
        }
    })
    .await
    .expect("steady zero/tail arrivals postponed silence death past 3 s");
    assert!(is_engine_dead(&error), "{error:?}");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "wedged engine took too long under steady arrivals: {elapsed:?}"
    );
    assert!(!client.is_alive());
}

#[tokio::test]
async fn sanitized_kv_ratios_do_not_prematurely_release_transfer_leases() {
    async fn send_stats(engine: &mut MockEngine, sig: &LoadSignal, kv: f64) {
        let ver = sig.version();
        let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: kv,
                ..Default::default()
            }),
            ..Default::default()
        });
        engine
            .send_output(vec![Bytes::from(encode_msgpack(&batch).unwrap())])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), sig.changed(ver))
            .await
            .expect("stats batch processed");
    }

    async fn pin_dropped(
        client: &Client<VllmProtocol>,
        engine: &mut MockEngine,
        sig: &LoadSignal,
        id: &str,
        kv: f64,
    ) {
        let stream = client.submit(pd_prefill_request(id, 0)).await.unwrap();
        engine.recv_request().await.unwrap();
        drop(stream);
        let _ = engine.recv().await.unwrap();
        let ver = sig.version();
        let finish = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: id.into(),
                new_token_ids: vec![1],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: kv,
                ..Default::default()
            }),
            finished_requests: Some(std::collections::BTreeSet::from([id.to_string()])),
            ..Default::default()
        });
        engine
            .send_output(vec![Bytes::from(encode_msgpack(&finish).unwrap())])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), sig.changed(ver))
            .await
            .expect("finish batch processed");
    }

    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let sig = LoadSignal::default();
    client.signal_loads(sig.clone());

    pin_dropped(&client, &mut engines[0], &sig, "pd-neg", 0.5).await;
    {
        let routing = client.inner.routing.lock();
        let rank = &routing.ranks[&0];
        assert!(rank.kv_pinned_by_transfer);
        assert!(rank.pending_id("pd-neg"));
    }

    send_stats(&mut engines[0], &sig, -0.1).await;
    {
        let routing = client.inner.routing.lock();
        let rank = &routing.ranks[&0];
        assert!(
            rank.kv_pinned_by_transfer && rank.pending_id("pd-neg"),
            "negative KV ratio clamped to 0.0 must not release transfer leases"
        );
    }

    send_stats(&mut engines[0], &sig, 0.0).await;
    {
        let routing = client.inner.routing.lock();
        let rank = &routing.ranks[&0];
        assert!(
            !rank.kv_pinned_by_transfer && !rank.pending_id("pd-neg"),
            "exact raw 0.0 KV ratio must release transfer leases"
        );
    }

    pin_dropped(&client, &mut engines[0], &sig, "pd-nan", f64::NAN).await;
    {
        let routing = client.inner.routing.lock();
        let rank = &routing.ranks[&0];
        assert!(
            rank.kv_pinned_by_transfer && rank.pending_id("pd-nan"),
            "NaN inheriting prior 0.0 on finish must not release transfer leases"
        );
    }

    send_stats(&mut engines[0], &sig, f64::NAN).await;
    {
        let routing = client.inner.routing.lock();
        let rank = &routing.ranks[&0];
        assert!(
            rank.kv_pinned_by_transfer && rank.pending_id("pd-nan"),
            "NaN inheriting prior 0.0 on follow-up stats must not release transfer leases"
        );
    }

    send_stats(&mut engines[0], &sig, 0.0).await;
    {
        let routing = client.inner.routing.lock();
        let rank = &routing.ranks[&0];
        assert!(!rank.kv_pinned_by_transfer && !rank.pending_id("pd-nan"));
    }
}

#[tokio::test]
async fn cold_non_finite_kv_preserves_queue_counts_for_rank_selection() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;
    let sig = LoadSignal::default();
    client.signal_loads(sig.clone());

    let ver0 = sig.version();
    let busy_nan = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 100,
            kv_cache_usage: f64::NAN,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&busy_nan).unwrap())])
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(5), sig.changed(ver0))
        .await
        .expect("rank 0 cold NaN batch processed");

    send_batch_and_wait_kv(
        &mut engines[1],
        &client,
        RequestBatchOutputs {
            engine_index: 1,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 1,
                kv_cache_usage: 0.1,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.1,
    )
    .await;

    let load0 = client
        .engine_load(0)
        .expect("cold non-finite KV report must preserve queue counts");
    assert_eq!(load0.num_waiting, 100);
    assert_eq!(load0.kv_cache_usage, 0.0);
    assert_eq!(load0.active_kv_usage, None);
    let sample0 = client
        .engine_load_sample(0, IdleAging::ZeroWhileIdle)
        .expect("cold sample");
    assert!(sample0.kv_measured_at.is_none());
    assert!(!sample0.kv_fresh);

    let r1 = engines_id(&client, 1);
    for id in ["pick-0", "pick-1"] {
        let (pos, _) = client.inner.select_engine(None, id, PLAIN).unwrap();
        assert_eq!(
            pos, 1,
            "rank 0 with 100 waiting requests must not look idle during rank selection"
        );
        client.inner.release_one(&r1, id, None);
    }
}

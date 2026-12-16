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

const TIMEOUT: Duration = Duration::from_secs(10);

/// The returned [`IpcNamespace`] owns the socket tempdir; hold it for the
/// test duration so the ipc files outlive the client and are cleaned up.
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

/// An engine whose declared layout of a positional struct puts a field
/// inside the prefix this client fills is refused at connect, by name; a
/// wire whose requests are named-field maps has nothing to check.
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

/// Connect `engine_count` mock ranks behind one transport. `lockstep`
/// controls the data-parallel size they report at handshake, which is how
/// the client tells a group that pauses as a unit (vLLM MoE DP) from ranks
/// that step independently.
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

/// An add-request pinned to one rank.
fn request_for(request_id: &str, rank: u32) -> EngineCoreRequest {
    EngineCoreRequest {
        request_id: request_id.to_string(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        data_parallel_rank: Some(rank),
        ..EngineCoreRequest::default()
    }
}

/// The unpinned add-request `request_id` submitted through `client` and read
/// as its Add on `engine`, the rank the client's routing must choose for it;
/// the request's stream comes back so the test keeps it in flight as long as
/// it needs to.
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

    // Engine receives the Add and streams two chunks then a terminal output.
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
    // Terminal output ends the stream.
    assert!(stream.next().await.is_none());
}

/// The engine's last output as the servicers' deep health probe reads it:
/// `None` before the first batch, set by any batch (a stats-only step
/// included), moved forward by the next, and never by a dispatch, which
/// only restarts the silence counted for a request reported every step.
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

/// On a wire whose outputs-less batches carry a load tail (a stats-only
/// step report), one without a tail is the engine's bare liveness signal: an
/// output, stamped as one, and no step report.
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

    // The same batch with a load tail is a stats-only step report.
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

/// The silence the servicer reports for a frozen engine: nothing while
/// idle, counted from the dispatch, reset by any output batch (a
/// stats-only step included), gone with the last in-flight request.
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

    // A stats-only step is output: the engine is alive, if quiet.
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

    // The terminal output ends the request: nothing in flight, no silence.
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

/// A stream that outlives its client is truncated, not complete: it must
/// report the truncation rather than end like a finished generation.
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
    let mut stream = client
        .submit(EngineCoreRequest {
            request_id: "r".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    engine.recv_request().await.unwrap();

    // Stats ride a mid-stream chunk: the request is still in flight, so
    // the snapshot is current and must be stored verbatim. (A terminal
    // batch's snapshot predates its own finish; once the rank empties,
    // the queue counts are zeroed — covered separately.)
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
    assert!(!chunk.finished());
    let load = client.engine_load(0).expect("load recorded");
    assert_eq!(load.num_running, 3);
    assert_eq!(load.num_waiting, 5);
}

/// A load report and a transfer sample are kept under the index of an
/// engine the client holds, never under an index no engine holds.
#[tokio::test]
async fn a_report_under_an_index_no_engine_holds_is_not_kept() {
    let (client, mut engine, _ns) = connect().await;
    client.keep_kv_transfer();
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

/// A submit that waits for a full input still tells a load reader at once:
/// its registration started the engine's silence count, which the reader
/// must see before the send window passes, not after.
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

/// An engine lost with a request in flight is told to a load reader at
/// once, though nobody reads the failed request's stream: the silence count
/// and the prefill backlog end with the registry.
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

    // Make engine 0 report load via a pinned warm-up request that stays
    // in flight (a finished-and-emptied rank has its queue counts zeroed,
    // because a terminal batch's snapshot predates its own finish);
    // engine 1 never reports and therefore scores zero.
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

    // An unpinned request must now land on the idle engine 1, not
    // engines.first().
    let _stream = unpinned_request_lands_on(&client, &mut engines[1], "cold").await;
}

#[tokio::test]
async fn a_cold_burst_spreads_across_engines() {
    // No engine has reported load yet: the in-flight floor plus the
    // rotating scan start must spread a burst instead of dogpiling the
    // first engine (which is what a pure snapshot-min would do).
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
    // A rejected submit (duplicate request id) must release the in-flight
    // reservation selection took, or the failed attempt permanently
    // penalizes that engine's score.
    let (client, mut engines, _ns) = connect_ranks(2, false).await;
    let unpinned = |id: &str| EngineCoreRequest {
        request_id: id.into(),
        prompt_token_ids: Some(vec![1, 2, 3]),
        ..EngineCoreRequest::default()
    };
    let _held = client.submit(unpinned("dup")).await.unwrap();
    engines[0].recv().await.unwrap();
    // Second submit with the same id fails at registration; its
    // reservation must roll back, leaving the counts (1, 0).
    assert!(client.submit(unpinned("dup")).await.is_err());

    // With counts (1, 0) the next request must land on engine 1. If the
    // failed attempt leaked its reservation the counts would read (1, 1)
    // and rotation could send this to engine 0.
    let _next = unpinned_request_lands_on(&client, &mut engines[1], "after").await;
}

#[tokio::test]
async fn retiring_one_request_twice_frees_only_its_own_slot() {
    // A request has several racing ways to finish: the explicit abort API,
    // the dropped stream's auto-abort, and the engine's own finished
    // report. Counting each one would retire slots the request never held
    // and leave the rank looking emptier than it is; slots are keyed by
    // request id so only the first retirement lands.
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

    // Drop races the explicit abort. Only the first retirement sends a frame.
    client
        .abort(&engines_id(&client, 0), "doomed")
        .await
        .unwrap();
    drop(doomed);
    assert!(
        matches!(engines[0].recv().await.unwrap(), EngineInbound::Abort(ids) if ids == ["doomed"])
    );

    // Engine 0 still holds "held". An unpinned request must therefore go
    // to the idle engine 1 — it would go to 0 if the second retirement had
    // freed "held"'s slot too.
    let _next = unpinned_request_lands_on(&client, &mut engines[1], "next").await;
}

const PLAIN: KvRetention = KvRetention {
    on_finish: false,
    on_abort: false,
};

/// Build a vLLM request that sends KV after a successful prefill.
fn pd_prefill_request(id: &str, rank: u32) -> EngineCoreRequest {
    pd_request(id, rank, false)
}

/// Set the vLLM transfer flags for a sender or receiver.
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

/// A fresh connection can prove idle, but an unknown finish cannot overrule a busy rank.
#[tokio::test]
async fn idle_requires_a_matching_finish_or_an_empty_snapshot() {
    let (client, _engine, _ns) = connect().await;
    let mut dispatcher = Dispatcher {
        inner: client.inner.clone(),
        consecutive_decode_errors: 0,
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

    // A remote KV receive can still own blocks after cancellation drains the queues.
    let _stream = client.submit(pd_request("recv", 0, true)).await.unwrap();
    let engine = engines_id(&client, 0);
    client.abort(&engine, "recv").await.unwrap();
    // An empty snapshot buffered before Add is not evidence of cancellation.
    assert_eq!(report(0, None, 0.0).active_kv_usage, None);
    assert!(client.inner.routing.lock().ranks[&0]
        .pending_aborts
        .contains_key("recv"));
    observe_request(&client, "recv", false);
    assert_eq!(report(0, None, 0.5).active_kv_usage, None);

    assert!(client.inner.routing.lock().ranks[&0].pending_id("recv"));

    // Once decoding starts, cancellation cannot leave a receive in flight.
    let _decode = client
        .submit(pd_request("progress", 0, true))
        .await
        .unwrap();
    observe_request(&client, "progress", true);
    client.abort(&engine, "progress").await.unwrap();
    assert!(!client.inner.routing.lock().ranks[&0].pending_aborts["progress"].receiving);
    // An unrelated cancellation must not hide the release of the earlier pin.
    assert_eq!(report(1, None, 0.0).active_kv_usage, None);
    assert_eq!(report(0, Some("progress"), 0.5).active_kv_usage, Some(0.0));

    assert!(!client.inner.routing.lock().ranks[&0].pending_id("recv"));

    // Progress from a later Add orders the snapshot after the earlier abort.
    let _early = client.submit(request_for("early", 0)).await.unwrap();
    client.abort(&engine, "early").await.unwrap();
    let _later = client.submit(request_for("later", 0)).await.unwrap();
    observe_request(&client, "later", true);
    client.abort(&engine, "later").await.unwrap();
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));

    // Draining all named keys must not release the 513th cancellation.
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

    // Exact key 257 supplies ordering evidence for the first 256. Keep
    // occupancy positive so the test cannot clear an erroneous pin.
    saturate(256);
    finish("overflow-256", false);
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));
    saturate(256);
    observe_request(&client, "overflow-256", false);
    assert_eq!(report(0, None, 0.5).active_kv_usage, Some(0.0));
    // Neither a failed saturated prefill nor a filter collision on an
    // ordinary cancellation establishes a transfer lease.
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

    // A stats-only drain clears queue overflow but must preserve the
    // prefill marker for a delayed normal terminal.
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
    assert_eq!(report(0, None, 0.5).active_kv_usage, None);
    assert!(client.inner.routing.lock().ranks.is_empty());
}

#[tokio::test]
async fn an_emptied_rank_sheds_its_stale_queue_counts() {
    // Engines report load only on output batches, and a terminal batch's
    // snapshot is sampled before its own finish commits — so the last
    // thing an idle rank ever says is "still busy". The client routed
    // every request: once a rank's in-flight set empties, its stored
    // queue counts must be zeroed or the rank is shunned forever.
    let (client, mut engines, _ns) = connect_ranks(2, false).await;

    // Rank 0 runs one request to completion; its terminal batch carries
    // the stale pre-commit snapshot (3 running, 5 waiting).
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

    // A stats-only batch arriving while the rank is confirmed idle must
    // preserve active_kv_usage == Some(0.0) instead of reverting to resident KV.
    let after_stats = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.61,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.61,
    )
    .await;
    assert_eq!(
        after_stats.active_kv_usage,
        Some(0.0),
        "stats-only batch must preserve confirmed idle active KV"
    );

    // Rank 1 holds one live request. The next unpinned request must go to
    // the genuinely idle rank 0 — trusting the stale snapshot would send
    // it behind rank 1's real work.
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
        (0.45, None),
        "a local drop awaits engine cancellation and does not claim zero active KV"
    );

    // A nonterminal batch arriving before the engine processes the abort must
    // not falsely confirm zero active KV.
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
        unacked.active_kv_usage, None,
        "a nonterminal batch without finished ids must not zero active KV"
    );

    // On vLLM v1, scheduler stats are post-commit: a finishing follow-up
    // reporting `num_running_reqs: 1` means the aborted request may still be
    // active, so it must NOT reconcile pending_aborts.
    let mut still_busy = client
        .submit(request_for("after-abort-busy", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    let busy_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "after-abort-busy".into(),
            new_token_ids: vec![12],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.49,
            ..Default::default()
        }),
        finished_requests: None,
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&busy_done).unwrap())])
        .await
        .unwrap();
    while still_busy.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("post-commit nonzero running count")
            .active_kv_usage,
        None,
        "vLLM post-commit running=1 must not reconcile an unacked local abort"
    );

    // A batch that carries a nonterminal output for the locally aborted id
    // alongside another request's finish and `(0, 0)` counts must still block
    // reconciliation.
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
        None,
        "a nonterminal output for a pending abort must block idle reconciliation"
    );

    // An explicit post-commit `(0, 0)` stats-only batch reconciles pending
    // aborts on vLLM DP=1 and zeroes active KV while preserving cached KV.
    let reconciled = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.48,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.48,
    )
    .await;
    assert_eq!(
        (reconciled.kv_cache_usage, reconciled.active_kv_usage),
        (0.48, Some(0.0)),
        "an explicit (0, 0) idle snapshot with no live aborted outputs clears pending_aborts"
    );
}

#[tokio::test]
async fn a_disaggregated_prefill_pins_kv_only_on_normal_completion() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;

    // A rejected transfer-backed prefill (finish_reason = Error, no KV handoff)
    // must NOT pin the rank when cached prefix pages remain resident.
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

    // An aborted transfer-backed prefill acknowledged out of band (no terminal
    // output) freed its blocks immediately and must NOT pin the rank.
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

    // Disaggregated prefill requests (`do_remote_decode: true`, including
    // Mooncake where terminal output carries no `kv_transfer_params`) hold
    // blocks pinned past terminal output even if the client dropped locally
    // right before the engine completed prefill — and a concurrently reserved
    // request in `inflight` must not discard the cancelled prefill's marker.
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
        (0.72, None),
        "transfer-backed prefill preserves measured KV occupancy even after racing cancel and concurrent reservation"
    );

    // Once the engine reports zero KV occupancy after transfer completes, the
    // pin clears and idle active KV returns `Some(0.0)`.
    let unpinned = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.0,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.0,
    )
    .await;
    assert_eq!(
        (unpinned.kv_cache_usage, unpinned.active_kv_usage),
        (0.0, Some(0.0)),
        "zero KV occupancy clears kv_pinned_by_transfer and restores idle active KV"
    );

    // No await between drop and routing: the queued abort cannot win this race.
    for (id, dropped) in [("pd-live", false), ("pd-dropped", true)] {
        let stream = client.submit(pd_prefill_request(id, 0)).await.unwrap();
        let mut live = (!dropped).then_some(stream);
        Dispatcher {
            inner: client.inner.clone(),
            consecutive_decode_errors: 0,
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

    // Submit ordinary request B before transfer-backed prefill A; locally abort A,
    // then deliver B's completion before A finishes. B was selected before A's
    // abort was queued, so B's completion must NOT erase A's transfer marker.
    let mut b = client.submit(request_for("older-b", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let a = client.submit(pd_prefill_request("pd-a", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(a);
    engines[0].recv().await.unwrap();

    // A zero-KV waiting snapshot AND an older completion carrying `(0, 0)` with
    // `kv=0.0` (even while an unhanded reservation is pending) must neither
    // erase A's transfer marker nor falsely confirm idle on reservation rollback.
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
    // Reusing the unreconciled aborted prefill's ID for an ordinary unhanded
    // reservation must not let A's racing Mooncake completion lose its pin.
    client.inner.select_engine(Some(0), "pd-a", PLAIN).unwrap();
    let b_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "older-b".into(),
            new_token_ids: vec![1],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.0,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&b_done).unwrap())])
        .await
        .unwrap();
    while b.next().await.is_some() {}
    // Roll back the unhanded ordinary retry before checking A's completion:
    // the older `(0, 0)` batch must not have deferred idle confirmation.
    client.inner.release_one(&engine_id, "pd-a", None);
    assert_eq!(
        client
            .engine_load(0)
            .expect("older (0, 0) must not confirm idle on rollback")
            .active_kv_usage,
        None,
        "an older (0, 0) completion must not reconcile a newer abort or defer idle confirmation"
    );
    // Reserve the unreconciled ID again (unhanded) right before A's late
    // Mooncake completion arrives: A's completion must still pin KV and leave
    // the unhanded retry intact.
    client.inner.select_engine(Some(0), "pd-a", PLAIN).unwrap();

    // Now A's racing normal Mooncake completion (without kv_transfer_params)
    // arrives: its marker must still be present and pin KV occupancy.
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
        a_done.active_kv_usage, None,
        "an older completion must not erase a cancelled prefill's transfer marker"
    );
    // The unhanded retry must still sit in `inflight` untouched; roll it back.
    assert!(client
        .inner
        .routing
        .lock()
        .ranks
        .get(&0)
        .is_some_and(|r| r.inflight.contains_key("pd-a")));
    client.inner.release_one(&engine_id, "pd-a", None);

    assert_eq!(client.engine_load(0).unwrap().active_kv_usage, None);

    // Clear the pin via zero occupancy, then test ID reuse after a `(0, 0)`
    // idle report leaves a stale transfer_backed_aborts entry behind.
    let _ = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.0,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.0,
    )
    .await;
    let cancelled = client
        .submit(pd_prefill_request("reused-id", 0))
        .await
        .unwrap();
    engines[0].recv_request().await.unwrap();
    observe_request(&client, "reused-id", true);
    drop(cancelled);
    engines[0].recv().await.unwrap();
    let _ = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.35,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.35,
    )
    .await;
    // Submit an ordinary (non-transfer) request reusing the same request ID.
    let mut reused = client.submit(request_for("reused-id", 0)).await.unwrap();
    let EngineInbound::Add(retry) = engines[0].recv().await.unwrap() else {
        panic!("expected retry")
    };
    assert_ne!(retry.request_id, "reused-id");
    let reused_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: retry.request_id.into(),
            new_token_ids: vec![5],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.36,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&reused_done).unwrap())])
        .await
        .unwrap();
    while reused.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("reused ordinary request")
            .active_kv_usage,
        Some(0.0),
        "reusing an aborted prefill's ID for an ordinary request must not pin KV"
    );

    // Positive check: a request selected strictly after a transfer-backed abort
    // finishes and clears `transfer_backed_aborts`.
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
    let newer_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "newer-after-pd".into(),
            new_token_ids: vec![8],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.34,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&newer_done).unwrap())])
        .await
        .unwrap();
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

    // Reserve B (unhanded) while A is running; A finishes, then B rolls back
    // pre-enqueue (`take_back(false)` -> `release_one(..., None)`).
    let mut a = client.submit(request_for("req-a", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.inner.select_engine(Some(0), "req-b", PLAIN).unwrap();
    let a_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "req-a".into(),
            new_token_ids: vec![7],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.55,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&a_done).unwrap())])
        .await
        .unwrap();
    while a.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("unhanded reservation pending")
            .active_kv_usage,
        None,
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

    // A transfer-bearing batch naming an unconnected engine index must not
    // insert an unbounded entry into `routing.ranks`.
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
    let _ = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.54,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.54,
    )
    .await;
    assert!(
        !client.inner.routing.lock().ranks.contains_key(&99),
        "unconnected engine indices must not grow routing.ranks"
    );

    // Overflowing `MAX_PENDING_ABORTS_PER_RANK` conservatively suppresses
    // `confirmed_idle` until every overflow abort has been queued and an
    // explicit `(0, 0)` snapshot reconciles it.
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
    // Two concurrent overflow aborts recorded before either is queued.
    let (_, seq_a) = client.inner.select_engine(Some(0), "ovf-a", PLAIN).unwrap();
    client.inner.mark_admitted(&engine_id, "ovf-a", seq_a, 0);
    let rec_a = client.inner.release_one(&engine_id, "ovf-a", STARTED);
    assert!(matches!(rec_a, AbortRecorded::Overflow { .. }));
    let (_, seq_b) = client.inner.select_engine(Some(0), "ovf-b", PLAIN).unwrap();
    client.inner.mark_admitted(&engine_id, "ovf-b", seq_b, 0);
    let rec_b = client.inner.release_one(&engine_id, "ovf-b", STARTED);
    assert!(matches!(rec_b, AbortRecorded::Overflow { .. }));

    // An unrelated abort for an already-finished request must not stamp a
    // finite `abort_seq` onto `pending_aborts_overflow`.
    client.abort(&engine_id, "already-done").await.unwrap();
    let _ = engines[0].recv_request().await.unwrap();
    let still_unqueued = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.53,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.53,
    )
    .await;
    assert_eq!(
        still_unqueued.active_kv_usage, None,
        "unrelated late abort must not stamp pending_aborts_overflow"
    );

    // Queuing and admitting only the first of the two overflow aborts must keep
    // overflow blocked until the second overflow abort is also queued and admitted.
    let now = Instant::now();
    client
        .inner
        .mark_abort_queued(&engine_id, "ovf-a", rec_a, now);
    client
        .inner
        .mark_abort_admitted(&engine_id, "ovf-a", rec_a, now);
    let one_still_unqueued = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.525,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.525,
    )
    .await;
    assert_eq!(
        one_still_unqueued.active_kv_usage, None,
        "first of two concurrent overflow aborts must not stamp overflow while second is unqueued"
    );

    // Once all overflow aborts are queued and admitted by the writer, an
    // explicit `(0, 0)` snapshot clears them.
    let now = Instant::now();
    client
        .inner
        .mark_abort_queued(&engine_id, "ovf-b", rec_b, now);
    client
        .inner
        .mark_abort_admitted(&engine_id, "ovf-b", rec_b, now);
    let after_ovf = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.52,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.52,
    )
    .await;
    assert_eq!(
        after_ovf.active_kv_usage,
        Some(0.0),
        "explicit (0, 0) idle snapshot clears overflowed pending_aborts once all are queued"
    );

    // A cancelled explicit `abort` (dropped before `await_writes` completes)
    // still stamps a finite `abort_seq` on FIFO enqueue so a later `(0, 0)`
    // snapshot reconciles it.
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
    let after_timeout_abort = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.44,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.44,
    )
    .await;
    assert_eq!(
        after_timeout_abort.active_kv_usage,
        Some(0.0),
        "timed-out explicit abort still stamps abort_seq on FIFO enqueue and reconciles on (0, 0)"
    );

    // Fast completion racing `submit`'s `await_writes`: keep `submit` pinned
    // and unpolled after its first `Pending` (parked in `await_writes`) while
    // the engine reads `fast-race`'s Add and sends its terminal output. Because
    // the writer runs `mark_admitted` right before `send_message`,
    // `release_finished` retires `inflight` while `submit` is still parked.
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
    let fast_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "fast-race".into(),
            new_token_ids: vec![42],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.41,
            ..Default::default()
        }),
        ..Default::default()
    });
    engine
        .send_output(vec![Bytes::from(encode_msgpack(&fast_done).unwrap())])
        .await
        .unwrap();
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

    // Part 1: TokenSpeed (`stats_count_finishing() == true`) reconciles a
    // pending abort on pre-commit `(1, 0)` ONLY when the finishing request was
    // selected strictly after the abort was queued.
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

    // Pre-abort request finishing with pre-commit `(1, 0)` must NOT reconcile.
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

    // Post-abort request finishing with pre-commit `(1, 0)` MUST reconcile.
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

    // Part 2: SGLang (`load_stats_cache_window() == 60 ms`) blocks `(0, 0)`
    // reconciliation inside the cache window and reconciles once past it.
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
    // A filter-only hit means backpressure, not an exact duplicate.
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

    // Deterministically verify SGLang's exact 60 ms cache window: 59 ms after
    // admission must NOT reconcile (so a regression to Duration::ZERO fails),
    // while 61 ms after admission reconciles cleanly.
    let base = Instant::now();
    {
        let mut routing = sg_client.inner.routing.lock();
        routing.load.insert(
            0,
            EngineLoad {
                kv_cache_usage: 0.55,
                ..Default::default()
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
            false,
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

    // A managed submit whose registry dies during encoding never handed
    // ownership to the writer. Preserve the reason as a pre-queue refusal.
    let result = client
        .submit_encoded(
            request_for("shutdown", 0),
            Vec::new(),
            true,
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

    // 1. A batch received before a retry reached the writer must not retire
    // its registration or routing slot even if dispatch runs after admission.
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
    // The dispatcher processes this batch after admission, but it arrived before it.
    let mut dispatcher = Dispatcher {
        inner: client.inner.clone(),
        consecutive_decode_errors: 0,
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
    // The retry's own terminal output now delivers cleanly.
    let retry_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "retry-fence".into(),
            new_token_ids: vec![88],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.32,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&retry_done).unwrap())])
        .await
        .unwrap();
    let delivered = tokio::time::timeout(TIMEOUT, retry_rx.recv())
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

    // 2. Ordinary retry (`retains_kv = false`) whose prior cancelled transfer
    // prefill reconciles while the retry encodes must not pin KV on completion.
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
    // Newer request completes with `(0, 0)` while `reuse-plain` is still encoding.
    let mut reconciler = client.submit(request_for("reconciler", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let reconcile_batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "reconciler".into(),
            new_token_ids: vec![1],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.35,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&reconcile_batch).unwrap())])
        .await
        .unwrap();
    while reconciler.next().await.is_some() {}
    // Now hand and finish the ordinary retry: KV must NOT be pinned.
    client
        .inner
        .mark_admitted(&engine_id, "reuse-plain", plain_seq, plain_attempt);
    let plain_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "reuse-plain".into(),
            new_token_ids: vec![2],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.36,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&plain_done).unwrap())])
        .await
        .unwrap();
    let _ = tokio::time::timeout(TIMEOUT, plain_rx.recv())
        .await
        .unwrap();
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "ordinary retry must not inherit a reconciled transfer-backed abort flag"
    );

    // 3. Out-of-order completion: older B runs while A is cancelled, post-abort
    // C finishes before B, then B finishes with `(0, 0)`. `highest_finished_seq`
    // retains C's sequence so B's final batch still reconciles A.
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
    let c_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "ooo-c".into(),
            new_token_ids: vec![3],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.40,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&c_done).unwrap())])
        .await
        .unwrap();
    while req_c.next().await.is_some() {}
    let b_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "ooo-b".into(),
            new_token_ids: vec![4],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.39,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&b_done).unwrap())])
        .await
        .unwrap();
    while req_b.next().await.is_some() {}
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "earlier post-abort completion C must reconcile A once older B drains"
    );

    // 4. An explicit abort still blocked in the input writer (not yet admitted
    // to zeromq) must NOT be reconciled by a stats-only `(0, 0)` snapshot; once
    // the writer admits it, a subsequent `(0, 0)` snapshot reconciles cleanly.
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
    let pre_admit = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.45,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.45,
    )
    .await;
    assert_eq!(
        pre_admit.active_kv_usage, None,
        "stats-only (0, 0) must not reconcile an abort still blocked in the writer"
    );
    gate.wait().await;
    abort_fut.await.unwrap();
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        None,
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
    let post_admit = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.46,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.46,
    )
    .await;
    assert_eq!(
        post_admit.active_kv_usage,
        Some(0.0),
        "stats-only (0, 0) after writer admission reconciles the cancelled abort"
    );
}

#[tokio::test]
async fn dropped_stream_retry_abort_generation_writer_seq_and_overflow_isolation() {
    use futures::FutureExt;

    // 1. Failed nonterminal delivery on a dropped stream must keep the
    // registration alive so a same-ID retry cannot register in the gap and
    // suppress `forward_abort` on the original rank.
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

    // 2. A delayed error for a cancelled prefill must not cost the ordinary
    // retry its cancellation record or make the retry pin KV on success.
    let first_x = client.submit(pd_prefill_request("dup-x", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    client.abort(&engine_id, "dup-x").await.unwrap();
    engines[0].recv_request().await.unwrap();
    let old_gen = client.inner.routing.lock().ranks[&0].pending_aborts["dup-x"].abort_gen;
    // Simulate a saturated filter. It must never reject a newly generated wire id.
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
    // A stale writer acknowledgement for the first Add must not admit this one.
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
    // Matching ack from the writer reconciles immediately against a racing
    // `(0, 0)` snapshot even if a control-only batch (no load/outputs, e.g.
    // utility reply or wave notice) arrives before `mark_abort_admitted`.
    let admitted_at = Instant::now();
    let racing_idle = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.22,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.22,
    )
    .await;
    assert_eq!(racing_idle.active_kv_usage, None);
    client.inner.release_finished(
        BatchAccounting {
            engine_index: 0,
            held: true,
            raw_counts: None,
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

    // 3. Delayed finish of cancelled X while writer is blocked, prefill A is
    // abandoned, and retry X is queued behind the writer must NOT advance
    // `highest_finished_seq` or let B's `(0, 0)` finish erase A's abort/marker.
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
        // Dropping `submit_a` runs `SubmitGuard::drop` -> abandons prefill A.
    }
    let retry_x2 = client.submit(request_for("seq-x", 0));
    tokio::pin!(retry_x2);
    assert!(retry_x2.as_mut().now_or_never().is_none());

    let retry_id = client.inner.registry.lock().retry_ids["seq-x"].clone();
    // Original X finishes before the blocked writer admits A or retry X2.
    let x1_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "seq-x".into(),
            new_token_ids: vec![5],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.30,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&x1_done).unwrap())])
        .await
        .unwrap();
    let b_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "seq-b".into(),
            new_token_ids: vec![6],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.29,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&b_done).unwrap())])
        .await
        .unwrap();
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
    assert_eq!(client.engine_load(0).unwrap().active_kv_usage, None);

    // Unblock writer and let retry X2 complete cleanly.
    drop(hold_writer);
    let mut x2_stream = tokio::time::timeout(TIMEOUT, retry_x2)
        .await
        .expect("retry X2 admitted")
        .unwrap();
    // Drain frames until retry X2's Add is observed.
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
    let x2_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: retry_id.into(),
            new_token_ids: vec![9],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.28,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&x2_done).unwrap())])
        .await
        .unwrap();
    while x2_stream.next().await.is_some() {}
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "actual completion of post-abort retry X2 reconciles A"
    );

    // 4. Unrelated abort overflow must NOT resurrect a reconciled transfer
    // marker for an ordinary reuse of the same ID.
    let prefill_z = client.submit(pd_prefill_request("ovf-z", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    observe_request(&client, "ovf-z", true);
    client.abort(&engine_id, "ovf-z").await.unwrap();
    engines[0].recv_request().await.unwrap();
    drop(prefill_z);
    let reconciled_z = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.33,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.33,
    )
    .await;
    assert_eq!(reconciled_z.active_kv_usage, Some(0.0));
    // Submit ordinary `ovf-z`, then overflow `pending_aborts` with unrelated ids.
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
    let plain_z_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: retry.request_id.into(),
            new_token_ids: vec![11],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.32,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&plain_z_done).unwrap())])
        .await
        .unwrap();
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

    // Clear overflow via stats-only `(0, 0)` before testing retry
    // completion and stale `(seq, attempt)` admission rejection.
    let cleared_ovf = send_batch_and_wait_kv(
        &mut engines[0],
        &client,
        RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 0,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.31,
                ..Default::default()
            }),
            ..Default::default()
        },
        0.31,
    )
    .await;
    assert_eq!(cleared_ovf.active_kv_usage, Some(0.0));

    // 5. A retry completes after a delayed terminal for its predecessor.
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
    let lb_x2_done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: retry.request_id.into(),
            new_token_ids: vec![12],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 0,
            num_waiting_reqs: 0,
            kv_cache_usage: 0.30,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&lb_x2_done).unwrap())])
        .await
        .unwrap();
    let output = req_lb_x2.next().await.unwrap().unwrap();
    assert_eq!(output.request_id(), "lb-x");
    assert_eq!(output.new_token_ids, [12]);
    assert_eq!(
        client.engine_load(0).unwrap().active_kv_usage,
        Some(0.0),
        "the retry completion reconciles the earlier cancellation"
    );

    // 6. Stale `(seq, attempt)` from a rolled-back Add must not mark a newer
    // same-ID retry admitted in either `registry` or `routing`.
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
    client.inner.registry.lock().remove_all(["stale-add"]);
}

#[tokio::test]
async fn clear_confirmed_idle_ignores_a_request_that_already_finished() {
    let (client, mut engines, _ns) = connect_ranks(1, false).await;
    let engine_id = engines_id(&client, 0);

    let mut fast = client.submit(request_for("fast", 0)).await.unwrap();
    engines[0].recv_request().await.unwrap();
    let done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
        engine_index: 0,
        outputs: vec![EngineCoreOutput {
            request_id: "fast".into(),
            new_token_ids: vec![7],
            finish_reason: Some(EngineCoreFinishReason::Stop),
            ..Default::default()
        }],
        scheduler_stats: Some(SchedulerStats {
            num_running_reqs: 1,
            kv_cache_usage: 0.65,
            ..Default::default()
        }),
        ..Default::default()
    });
    engines[0]
        .send_output(vec![Bytes::from(encode_msgpack(&done).unwrap())])
        .await
        .unwrap();
    while fast.next().await.is_some() {}
    assert_eq!(
        client
            .engine_load(0)
            .expect("idle snapshot")
            .active_kv_usage,
        Some(0.0)
    );

    // Simulating `submit`'s writer admission running after the dispatcher
    // already retired `"fast"` must not strip the idle KV override.
    client.inner.mark_admitted(&engine_id, "fast", 1, 1);
    assert_eq!(
        client.engine_load(0).expect("still idle").active_kv_usage,
        Some(0.0),
        "a fast completion racing mark_admitted must preserve active_kv_usage = Some(0.0)"
    );

    // A request that is genuinely still in flight does clear confirmed idle.
    let (_, live_seq) = client.inner.select_engine(Some(0), "live", PLAIN).unwrap();
    client.inner.mark_admitted(&engine_id, "live", live_seq, 0);
    assert_eq!(
        client.engine_load(0).expect("cleared idle").active_kv_usage,
        None,
        "an in-flight request handed to the engine clears the confirmed-idle override"
    );
    client.inner.release_one(&engine_id, "live", None);
}

/// The step's finished set is the union of the out-of-band finished list
/// and the terminal outputs. A finish the engine reports out of band alone,
/// with no output for the request in the step, ends the request's stream
/// as the closed-stream error (no output said how it ended) and frees its
/// slot on the rank.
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

/// A terminal output names its request's finish by itself: with no
/// out-of-band list in the step, the stream ends and the slot is freed all
/// the same, and a request the step did not finish keeps its slot.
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

/// A finish named twice in one step, by a terminal output and by the
/// out-of-band list, retires once; a finish for an id the client never
/// submitted touches nothing.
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

    // Engine 0 still holds "held": an unpinned request goes to the idle
    // engine 1. It would go to 0 if the second retirement, or the
    // stranger's, had freed a slot the step never finished.
    let _next = unpinned_request_lands_on(&client, &mut engines[1], "next").await;
    let routing = client.inner.routing.lock();
    assert!(!routing.has_inflight("twice"));
    assert!(routing.has_inflight("held"));
}

#[tokio::test]
async fn selection_and_release_race_without_deadlocking() {
    // Selection reads the reported load and the in-flight sets together;
    // release retires an id and, when that empties the rank, zeroes its
    // queue counts. While those maps had a mutex each, the two paths took
    // them in opposite orders, so a submit racing the release of a rank's
    // last request wedged both threads forever (parking_lot: no timeout,
    // no poisoning). Under one lock the inversion is unexpressible; this
    // stress test trips its deadline against the two-mutex version.
    const THREADS: usize = 8;
    const ITERATIONS: usize = 2_000;

    let (client, _engines, _ns) = connect_ranks(4, false).await;
    let inner = client.inner.clone();
    let completed = Arc::new(AtomicUsize::new(0));

    // Plain threads, not tasks: the racing methods are synchronous, and a
    // regression must not be able to wedge the runtime this test is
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

    // Every reservation was released, so no rank carries a phantom floor.
    let routing = inner.routing.lock();
    assert!(routing.all_inflight_empty());
}

/// The `EngineId` of one connected rank, by index.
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
    // Consume the Add frame.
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

    // One bad message is tolerated; a run of them is a schema mismatch the
    // client cannot recover from, so the request fails instead of hanging.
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

/// The generic connector drives the TokenSpeed protocol over the same shared
/// transport: it frames a tagged `TokenizedGenerateReqInput` and streams
/// `BatchTokenIDOutSlim` batches back until a finish reason is seen.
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

    // Engine sees the Add frame + the positional-array payload.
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
    // Terminal output ends the stream.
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

/// The silence the servicer reports is counted over the requests the
/// engine reports every step. A request it reports at intervals (one that
/// does not stream, one streamed every so many tokens) is quiet while
/// healthy: it counts no silence however long it runs, though its prompt
/// counts as pending prefill; a streaming request beside it counts from
/// its own dispatch, and takes the silence with it when it ends.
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

    // A request that does not stream is reported at its end: it is owed
    // nothing in between, so it counts no silence, however long it runs.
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
    // So is one streamed every eight tokens.
    let mut spaced = client
        .submit(request("ts-spaced", vec![4, 5], true, Some(8)))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    assert_eq!(client.output_silence(), None, "streamed at an interval");
    assert_eq!(client.prefill_pending_tokens(), 5);
    // A streaming request is reported every step: the silence counts
    // from its dispatch, not from the quiet requests' earlier ones.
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
    // Its end takes the silence with it, though the other two go on.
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
    // The other two end: nothing pending, nothing in flight.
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

/// The same on the SGLang wire, embeddings included: a generation that
/// does not stream, or streams every so many tokens, counts no silence;
/// an embedding (one forward, one output) and a streaming generation at
/// an interval of one count from their own dispatch and take the silence
/// with them when they end.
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

    // A generation that does not stream is reported at its end: no
    // silence, however long it runs; its prompt is pending all the same.
    let mut unstreamed = client
        .submit(generate("sg-end", vec![1, 2, 3], false, None))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(client.output_silence(), None, "reported at its end only");
    assert_eq!(client.prefill_pending_tokens(), 3);
    // So is one streamed every eight tokens.
    let mut spaced = client
        .submit(generate("sg-spaced", vec![4, 5], true, Some(8)))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    assert_eq!(client.output_silence(), None, "streamed at an interval");
    assert_eq!(client.prefill_pending_tokens(), 5);
    // An embedding is owed its one output: it counts from its dispatch.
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
    // Its result ends it, and the silence with it.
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
    // A streaming generation at the default interval is reported every
    // step: it counts from its own dispatch, not from the embedding's.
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
    // The quiet two end: nothing pending, nothing in flight.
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

/// A lockstep group is paused when the client connects, so the first submit
/// must wake every rank — including the one taking the request, so the
/// whole group shares one wave number.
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

/// Every submit to a lockstep group wakes it with a FRESH wave number,
/// even submits that race the group's drain.
///
/// This is the load-bearing property. The ranks bump their own
/// `current_wave` as they park, and an engine drops any wave below its
/// own, so a wake that reuses the last number the client saw is silently
/// discarded — the holder's peers stay parked, never join its all-reduce,
/// and vLLM kills the engine on its own RPC timeout. The client's clock is
/// therefore monotonic and independent of when the `wave_complete`
/// notifications arrive.
#[tokio::test]
async fn every_wake_names_a_wave_the_ranks_will_accept() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    let _first = client.submit(request_for("req-1", 1)).await.unwrap();
    let first = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, first);

    // The group drains the wave and parks, moving on to `first + 1` — but
    // the client has not heard about it yet. Its next wake must still
    // outrank the engines' self-increment.
    let _second = client.submit(request_for("req-2", 0)).await.unwrap();
    let second = next_wake(&mut engines[0]).await;
    assert!(
        second > first,
        "wake {second} does not outrank the parked ranks at {}",
        first + 1
    );
    assert_eq!(next_wake(&mut engines[1]).await, second);

    // A rank can also report a wave AHEAD of the client's clock — it kept
    // its `current_wave` across a gateway restart, say. Folding that in is
    // the other half of the same invariant: the next wake must clear the
    // highest wave any rank is known to hold.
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

/// Read one engine's inbound queue up to its next wake, returning the wave
/// it names.
async fn next_wake(engine: &mut MockEngine) -> u64 {
    loop {
        match engine.recv().await.unwrap() {
            EngineInbound::StartDpWave {
                wave,
                exclude_engine_index,
            } => {
                // No rank is excluded: the whole group shares one wave.
                assert_eq!(exclude_engine_index, None);
                return wave;
            }
            EngineInbound::Add(_) => continue,
            other => panic!("expected a wake or an Add, got {other:?}"),
        }
    }
}

/// Independent ranks (dense DP) never pause as a group, so they are never
/// woken — each rank only ever sees its own requests.
#[tokio::test]
async fn independent_ranks_are_never_woken() {
    let (client, mut engines, _ns) = connect_ranks(2, false).await;

    let _first = client.submit(request_for("req-1", 1)).await.unwrap();
    let _second = client.submit(request_for("req-2", 0)).await.unwrap();

    // Rank 0's first message is its own Add, not a wake for rank 1's.
    match engines[0].recv().await.unwrap() {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "req-2"),
        other => panic!("independent rank expected only its Add, got {other:?}"),
    }
}

/// A rank that took a request for an already-drained wave asks the client
/// to start the next one (vLLM `start_wave`). Without a DP coordinator
/// nobody else answers that request, so the client must broadcast the wake
/// itself — to EVERY rank, at a wave the asking rank will still accept.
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

/// A drain notification is bookkeeping, not a wake: `wave_complete` folds
/// into the clock but must NOT restart the group while no prompt the group
/// was handed is unanswered, or the ranks would never stay parked and an
/// idle group would spin. (With such a prompt pending it is the drain
/// racing a submit, and the group is woken once more: the next test.)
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

    // The next submit is the first thing that may wake the group, and it
    // must clear the wave the ranks parked on.
    let _stream = client.submit(request_for("req-1", 1)).await.unwrap();
    assert!(next_wake(&mut engines[0]).await > 3);
}

/// The drain can race a submit. The holder's peers read the submit's wake
/// while they are still stepping (a no-op) and the group agrees to park
/// before the holder's loop has read the add: an engine's input thread
/// decodes and preprocesses a request before it reaches the loop, a wake it
/// hands over at once. The holder then reads the add alone and blocks in the
/// group's collective, and without a DP coordinator nobody wakes its peers
/// again. So a drained wave reported while a prompt the group was handed has
/// no output yet wakes the group once more, at a fresh wave, once for the
/// park however many ranks report it; answered, the prompt leaves a drained
/// wave the bookkeeping it is.
#[tokio::test]
async fn a_wave_drained_while_a_handed_prompt_is_unanswered_wakes_the_group_again() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    let (mut stream, first) = submitted_to_the_group(&client, &mut engines, "req-1", 0).await;

    // Both ranks report the wave drained: they parked before the holder's
    // loop read the add, the prompt still unanswered.
    let again = drained_then_woken_again(&mut engines, first, "its drain").await;

    // The holder answers and finishes the prompt: the next drain is
    // bookkeeping again, and the group stays parked.
    answered_prompt_leaves_the_group_parked(&client, &mut engines, &mut stream, "req-1", 0, again)
        .await;

    // A later prompt is owed its own re-wake: the bound is per prompt, not
    // per group.
    let (_second, second) = submitted_to_the_group(&client, &mut engines, "req-2", 1).await;
    drained_then_woken_again(&mut engines, second, "the second prompt's drain").await;
}

/// The holder's add can be late through more than one wave: its input
/// thread is still preprocessing the add while the re-woken group runs its
/// dummy steps (a large add, or the thread starved by those steps), so the
/// group reaches its next finish-sync with the add unread, parks a second
/// time and reports a second drain. The re-wake is owed again then, a few
/// times per prompt, so the add is served when the holder's loop reads it at
/// last; answered, the prompt leaves a drained wave the bookkeeping it is.
#[tokio::test]
async fn a_holder_whose_add_is_still_unread_after_the_rewoken_wave_is_woken_again() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    let (mut stream, first) = submitted_to_the_group(&client, &mut engines, "req-1", 0).await;

    // Two parks in a row with the add unread through both: each drain pair
    // is answered by one wake on every rank, above the wave the ranks
    // parked on. The second park is the one a single re-wake per prompt
    // left to the silence watchdog.
    let again = drained_then_woken_again(&mut engines, first, "the first park's drain").await;
    let once_more = drained_then_woken_again(&mut engines, again, "the second park's drain").await;

    // The holder's loop reads the add at last and answers it: the next
    // drain is bookkeeping again, and the group stays parked.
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

/// The lost-wake split: a submit's wake reaches rank 0 while
/// the old wave is still running, so rank 0 only adopts the number, parks
/// with its peers and self-increments past it; rank 1 reads the same wake
/// after parking and starts the new wave alone, holding the request in an
/// all-reduce rank 0 never joins. The parked ranks' completion reports are
/// the client's only signal (without a DP coordinator every rank reports its
/// own; rank 0's names the wave it adopted), so that one report, while the
/// prompt is unanswered, must re-wake the group above rank 0's wave.
///
/// Unlike `a_wave_drained_while_a_handed_prompt_is_unanswered_wakes_the_group_again`,
/// only one rank reports the park here: a single rank's report is enough.
#[tokio::test]
async fn a_split_park_with_a_prompt_unanswered_rewakes_the_group() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;

    let _stream = client.submit(request_for("req-1", 1)).await.unwrap();
    let wake = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wake);

    // Rank 0 consumed `wake` mid-wave, then parked: it reports completing
    // `wake` and now sits on `wake + 1`.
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

/// Every parked rank reports its own completion, so one park yields one
/// re-wake, not one per rank; and a report below the last submit's wave (the
/// late reader's, or a group's that parked before the wake went out) does
/// not re-wake: that wake itself starts the rank. Otherwise a short request
/// could meet the idle wave's park and split the group with nothing in
/// flight. What this adds to the tests above is the second half: reports
/// below the submit's wave.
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

    // Split park: rank 0 adopted `wake` before parking, rank 1 did not.
    let _stream = client.submit(request_for("req-1", 1)).await.unwrap();
    let wake = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wake);
    complete(&mut engines, 0, wake).await;
    let rewake = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, rewake);
    complete(&mut engines, 1, wake - 1).await;
    complete(&mut engines, 1, wake).await;
    assert_quiet(&mut engines, "a second report of the same park re-woke").await;

    // A new submit's wake: reports of the wave before it (the group parked
    // before the wake went out) do not re-wake, with both prompts pending.
    let _second = client.submit(request_for("req-2", 0)).await.unwrap();
    let wake2 = next_wake(&mut engines[0]).await;
    assert_eq!(next_wake(&mut engines[1]).await, wake2);
    complete(&mut engines, 0, wake2 - 1).await;
    complete(&mut engines, 1, wake2 - 1).await;
    assert_quiet(&mut engines, "a report below the submit's wave re-woke").await;
}

/// A park after every request finished is the normal idle transition: it
/// must not start a new wave (the ranks would otherwise spin dummy waves
/// forever, each completion triggering the next). Unlike
/// `answered_prompt_leaves_the_group_parked`, the group never split: one
/// rank's report of the wave the submit woke it to.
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

/// Wakes are numbered and queued under the clock's lock, so however many
/// wake the group at once (submits on several threads, and the dispatcher's
/// re-wakes for the parks the ranks report meanwhile), every rank reads them
/// in numbering order: a rank that read a lower number after a higher one
/// would ignore it and could be left parked.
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
    // Parks reported while the submits race: with prompts unanswered they
    // re-wake the group from the dispatcher's task.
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

/// Submit `request_id` pinned to `rank` on a two-rank lockstep group: the
/// rank reads its add and every rank the wake, whose wave is returned with
/// the request's stream.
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

/// Both ranks report the wave they `parked` on drained while the handed
/// prompt is still unanswered: the group is woken again, once for the park,
/// above that wave on every rank. Returns the wave of the wake; `drain`
/// names the report in the failure messages.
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

/// The holder, `rank`, answers and finishes `request_id`: the next drain, of
/// the wave the group `parked` on, is bookkeeping again and the group stays
/// parked. Nothing else may have reached the other rank meanwhile: the
/// reports of one park were one wake.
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

/// The re-wake is bounded, a few times per handed prompt, so the silence
/// watchdog stays the last resort: a prompt the holder never schedules (an
/// add the engine dropped while every rank stays healthy and answers each
/// wake with a drain) buys `DRAIN_REWAKES_PER_PROMPT` extra rounds, after
/// which the group stays parked and the client declares the engine dead at
/// the window, as it did before the re-wake existed. Unbounded, every drain
/// would wake the group again and every report of the round would reset the
/// watchdog, for good.
#[tokio::test]
async fn a_prompt_the_holder_never_schedules_is_rewoken_a_few_times_and_then_given_up_on() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);

    // Each rank answers every wake with a drain report at that wave and
    // never schedules the add: the engine that dropped it.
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
    // The submit's wake and the capped re-wakes, on each of the two ranks.
    assert_eq!(
        wakes.load(Ordering::SeqCst),
        2 * (1 + usize::from(DRAIN_REWAKES_PER_PROMPT)),
        "wakes per rank = the submit's and one per re-wake round"
    );
    for responder in responders {
        responder.abort();
    }
}

/// Independent ranks keep no wave clock, so a stray wave notification (a
/// mislabeled engine, say) must be ignored rather than panic or start
/// waking ranks that never park.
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

/// The utility RPC: the call is framed as vLLM's client frames it, goes to
/// the named rank, and its reply resolves the caller by call id.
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

    // Calls are told apart by id: the next one gets a fresh id and its own
    // reply.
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

/// The engine's failure message is the call's error.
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

/// An unanswered call times out and leaves nothing behind; the reply that
/// arrives late is dropped without disturbing later calls.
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

/// A pending call fails with the requests when the engine dies.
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
/// The window a caller waits for the engine to accept a frame in the
/// frozen-core cases below: short, so they run in milliseconds.
const SEND_WINDOW: Duration = Duration::from_millis(300);

/// A 64 MiB typed tensor exercises encoding and exceeds socket buffers.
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

/// The byte bound of a case whose large submit must be queued behind the
/// stalled writer. One large request fits under it, so the submit is
/// admitted however long after the stall it starts; two do not, so the
/// transport's budget (the same bound) is still full after the first
/// saturation frame and the writer stalls on the second, as it does under
/// the default bound.
const QUEUED_SUBMIT_BYTES: usize = 96 << 20;

/// [`saturate_input`] for a case whose large submit must be queued behind
/// the stalled writer and then time out. Under the default byte bound a
/// request this large is refused at once when its submit starts a whole
/// send window after the stall: that is the bound's own rule, with its own
/// cases, and such a case would depend on how soon the host lets it go from
/// the stall to its submit.
async fn saturate_input_for_a_queued_submit(client: &EngineCoreClient) {
    client.set_input_queue_limit(usize::MAX, QUEUED_SUBMIT_BYTES);
    saturate_input(client).await;
}

/// A finished one-token output for `request_id` on rank 0.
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

/// Read the engine's input until the abort of `request_id` arrives;
/// everything received, in order, as (kind, request id).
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

/// An admitted large frame on a stalled rank does not block another peer.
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
    // Rank 0 has not read anything before rank 1 completed.
    assert!(
        matches!(engines[0].recv().await.unwrap(), EngineInbound::Add(request) if request.request_id == "stalled")
    );
}

/// Idle read-side EOF fails even a small request whose send already flushed.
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

/// The budget counts clones until the last owner drops, and cancelled
/// reservations neither take credit nor lose the next release notification.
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

/// A non-reading engine cannot accumulate the upstream's 100k-message
/// backlog: ordinary payloads exhaust our byte budget and callers time out.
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

/// Cancelling an admitted request cannot release credits for bytes still
/// queued behind a stalled transport; peer close eventually releases them.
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

/// A transport disconnect fails requests already accepted by the local queue.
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

/// One request through `client`, served by `engine`: the add reaches the
/// engine and the engine's terminal output reaches the stream.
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

    // Generation one serves on the first link.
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

/// A small request to an engine that is not reading its input (a frozen
/// core) fits the socket buffer and simply waits: the engine serves it
/// when it reads again, and the client never closed.
#[tokio::test]
async fn a_small_request_to_a_frozen_engine_waits_and_is_served_on_resume() {
    let (client, mut engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    // The engine reads nothing until told to below.
    let mut stream = client.submit(request_for("req-small", 0)).await.unwrap();
    tokio::time::sleep(SEND_WINDOW).await;
    assert!(
        client.is_alive(),
        "the frame fit the socket buffer: nothing failed"
    );

    // The engine resumes: the frame is there and the request is served.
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

/// Once the engine reads again, the client (never closed) serves the next
/// request as before.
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

    // The engine resumes and drains what was queued: the add and its abort.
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

/// While a frame the engine is not reading blocks the input, the aborts
/// queued behind it (a timed-out submit's, a dropped stream's) never park
/// the dispatcher: the output the engine still produces for the requests
/// it holds is routed at once.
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
    // The abort of the abandoned request is with the dispatcher by now,
    // queued behind the frame the engine is not reading.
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

/// An engine that reads nothing for the input death window is dead, not
/// pausing: the requests it holds fail, the client closes, and a request
/// after that is refused instead of queued for nobody.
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

/// Accepted frames remain owned by the upstream writer after client drop.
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

/// A submit its caller stops polling while the frame waits for the engine
/// (the request's handler was cancelled) still aborts the request on the
/// engine, which reads the add later, and gives its registration back:
/// the same id can be submitted again.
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
    // The engine reads again: the queued add, then its abort.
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
    // Its registration is gone too: the id is free, and the request is
    // served.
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

/// Once the engine has left a frame unaccepted for a send window, the
/// add-requests waiting behind it are bounded: the ones within the bound
/// wait their window as before, the next is refused at once without
/// joining the queue, and when the engine reads again the queue drains in
/// order, each abandoned add followed by its abort, the refused request
/// nowhere in it.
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
    // req-large already waits behind saturation padding. Two more fit; a
    // third, submitted while they wait, is refused on the spot.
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
    // The engine reads again.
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
    // The refused request gave its id back: it can be submitted now.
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

/// A typed frame (an encode worker's request, the largest payload) is admitted
/// against the same bound as an add frame: past it, refused at once.
#[tokio::test]
async fn a_blocked_input_refuses_typed_frames_past_the_byte_bound() {
    let (client, engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_queue_limit(usize::MAX, 1 << 20);
    saturate_input(&client).await;
    // The writer has been stuck for its window: the input counts as blocked.
    tokio::time::sleep(SEND_WINDOW).await;
    let engine_id = client.engines()[0].engine_id.clone();
    // One poll: admission refuses before the call first waits.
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

/// The bound in bytes: behind a blocked frame a small add-request within
/// it still waits its window (and reaches the engine on resume), while
/// one that would take the waiting payload past it is refused at once.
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
    // One poll: admission refuses before the submit first waits.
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

/// An input that accepts every frame inside its window, but slower than the
/// adds come, refuses past the byte bound: the oldest waiting add has waited
/// a whole window although no single write did.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_input_that_keeps_accepting_still_refuses_past_the_byte_bound() {
    const PADDING: usize = 6;
    // A window of its own, wide enough that no 64 MiB write nears it on a
    // loaded host.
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
    // Each frame is read within half a window of the last: no write stalls a
    // whole window, while the padding keeps the add behind waiting for several
    // windows.
    #[expect(clippy::disallowed_methods, reason = "the reader is awaited below")]
    let reader = tokio::spawn(async move {
        for _ in 0..=PADDING {
            engine.recv().await.unwrap();
            tokio::time::sleep(WINDOW / 2).await;
        }
        engine
    });
    // Neither add passes the bound alone; together they do.
    let behind = client.submit_with_aux(
        request_for("req-behind", 0),
        vec![Bytes::from(vec![0u8; 512 << 10])],
    );
    let (behind, big) = tokio::join!(behind, async {
        // Until the add behind has waited a whole window in the queue, while
        // the write in progress has not: only the new check is tripped.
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
    // The padding writes that complete while the add behind still waits a
    // window do not end the episode. Read in this order, an ended episode
    // with that add still waiting is never seen unless a write ended it.
    let deadline = std::time::Instant::now() + 20 * WINDOW;
    loop {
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
    // Drained, with no add waiting: the writer ends the episode.
    let deadline = std::time::Instant::now() + 10 * WINDOW;
    while client.inner.refused.load(Ordering::Acquire) != 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "the episode never ended after the input drained"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Once the input writer died at the death window, the counted frames it
/// never took are no queue of a blocked engine: a typed frame is refused
/// with the client closed, not with the input full.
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
    // The frame it never took has waited past the send window.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let error = client
        .send_typed(&id, Bytes::from_static(b"x"), vec![0; 4], vec![])
        .await
        .expect_err("the writer is gone");
    assert!(matches!(error, Error::ClientClosed { .. }), "{error:?}");
    drop((credit, engine));
}

/// The silence watchdog counts from the moment work became in flight when
/// no output came since: a request registered just before its tick, whose
/// first output takes longer than the tick's remainder, is served, not
/// failed as the engine's death.
#[tokio::test]
async fn a_request_registered_just_before_the_watchdog_tick_is_served() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);
    // Idle through most of the first window, then submit.
    tokio::time::sleep(window - Duration::from_millis(100)).await;
    let mut stream = client.submit(request_for("req-late", 0)).await.unwrap();
    engine.recv().await.unwrap();
    // Past the tick, within the window counted from the registration.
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

/// A wake a rank asks for while a frame is blocked ahead in the input
/// queue (a lockstep group, one rank not reading) neither parks the
/// dispatcher nor skips a rank: the output of the rank that reads is
/// routed at once, and when the engine reads again every rank gets the
/// wake, the one whose frame was blocked included.
#[tokio::test]
async fn a_wake_requested_while_a_frame_is_blocked_parks_no_output_and_skips_no_rank() {
    let (client, mut engines, _ns) = connect_ranks(2, true).await;
    client.set_send_timeout(SEND_WINDOW);
    // Rank 1 holds a request and reads its input; rank 0 reads nothing.
    let mut in_flight = client.submit(request_for("req-1", 1)).await.unwrap();
    match engines[1].recv().await.unwrap() {
        EngineInbound::Add(request) => assert_eq!(request.request_id, "req-1"),
        other => panic!("rank 1 expected the Add, got {other:?}"),
    }
    assert_eq!(next_wake(&mut engines[1]).await, 1);
    // A frame rank 0 does not read blocks the input queue.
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
    // Rank 1 took a request for a drained wave and asks for the next one.
    let requested = 7;
    engines[1]
        .send_output(wave_control(1, DpControlMessage::StartWave(requested)))
        .await
        .unwrap();
    // The wake waits on the blocked input; the dispatcher does not.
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
    // Rank 0 reads again: its queue drains, the requested wake in it.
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
    // And rank 1, whose frame was behind the blocked one, has its wake too:
    // the broadcast was queued whole, not cut at the window.
    let woken = tokio::time::timeout(TIMEOUT, next_wake(&mut engines[1]))
        .await
        .expect("rank 1 is woken for the requested wave");
    assert!(woken >= requested);
    assert!(client.is_alive());
}

/// A core that reads every request and answers none (its input thread
/// alive, its step hung) is given up on once it has had requests in
/// flight for a whole window in total, even when every request is
/// abandoned before the window: the busy periods add up until an output,
/// or a whole window idle, starts the count over.
#[tokio::test]
async fn a_core_that_reads_every_request_and_answers_none_is_given_up_on() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);
    // One answered request arms the watchdog with that window.
    let mut warm = client.submit(request_for("req-warm", 0)).await.unwrap();
    engine.recv().await.unwrap();
    engine
        .send_output(finished_output("req-warm"))
        .await
        .unwrap();
    assert!(warm.next().await.unwrap().unwrap().finished());
    // From here the engine reads its input, adds and aborts alike, and
    // answers nothing. Requests abandoned after less than half a window
    // each, with a short gap between them: no busy period lasts a window,
    // together they do.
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
        // The abandoned request's abort, read like everything else.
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

/// A request larger than the byte bound on its own is refused while the
/// input is blocked, with nothing waiting (the bound is what may be
/// parked), and the error names the request's own size against the bound.
#[tokio::test]
async fn a_request_past_the_byte_bound_on_its_own_is_refused_with_its_size_named() {
    let (client, _engine, _ns) = connect().await;
    client.set_send_timeout(SEND_WINDOW);
    client.set_input_queue_limit(usize::MAX, 1 << 20);
    saturate_input(&client).await;
    tokio::time::sleep(SEND_WINDOW).await;
    // One poll: admission refuses before the submit first waits.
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

/// The watchdog's tick landing in a gap between two abandoned requests
/// does not push the give-up back a whole window: the engine is given up
/// on during the request in which its unanswered work reaches the window,
/// not at a later tick that happens to land while one is in flight.
#[tokio::test]
async fn a_tick_in_a_gap_between_requests_does_not_push_the_give_up_back() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_millis(600);
    client.set_silence_death_timeout(window);
    // One answered request arms the watchdog with that window.
    let mut warm = client.submit(request_for("req-warm", 0)).await.unwrap();
    engine.recv().await.unwrap();
    engine
        .send_output(finished_output("req-warm"))
        .await
        .unwrap();
    assert!(warm.next().await.unwrap().unwrap().finished());
    // Requests of 250 ms with 150 ms gaps: the first tick (600 ms) lands
    // in the second request and re-arms for the 150 ms left (750 ms),
    // which is the gap before the third; the work reaches the window
    // 100 ms into the third request.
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

// ---- The other wire that carries typed tensors: the same regression
// cases with a large typed tensor on a client of the tagged-array
// protocol, whose engine resolves auxiliary frames the same way.

use crate::protocol::tokenspeed::request::TokenizedGenerateReqInput as TaggedWireRequest;

/// A client of that protocol over the same mock engine.
async fn connect_tagged() -> (TokenSpeedClient, MockEngine, IpcNamespace) {
    connect_wire::<TokenSpeedProtocol>().await
}

/// A request of that wire with a 64 MiB typed feature tensor.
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

/// What the engine read on that wire: an add's request id, or an abort's
/// ids.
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

/// A typed tensor of the auxiliary size reaches the engine as its own
/// frame after the payload, which stays small and still decodes.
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

/// Cancelled typed-tensor requests keep their transport credit until the
/// peer closes, as on the first wire.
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

/// A transport disconnect fails typed-tensor requests the local queue
/// already accepted.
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

/// A typed-tensor submit its caller abandons while the frames wait for
/// the engine still aborts the request there, the abort behind the add.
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

/// A client of `P` over one mock engine, for the scenarios every wire runs.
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

/// An add-request of `prompt_tokens` prompt tokens, pinned to rank 0.
fn long_request(request_id: &str, prompt_tokens: usize) -> EngineCoreRequest {
    EngineCoreRequest {
        prompt_token_ids: Some(vec![1; prompt_tokens]),
        ..request_for(request_id, 0)
    }
}

/// The engine's death as a stream reports it.
fn is_engine_dead(error: &Error) -> bool {
    matches!(error, Error::Shared(shared) if matches!(**shared, Error::EngineCoreDead))
}

/// On any wire: the prompt tokens pending prefill extend the silence
/// bound at the allowed rate, so an engine that answers a long prompt
/// after more than a window of silence is served, not given up on; with
/// nothing pending, a silent engine is given up on at the window as
/// before. `request(id, prompt_tokens)` builds the wire's add-request,
/// `done(id, prompt_tokens)` its finished output.
async fn a_pending_prompt_extends_the_bound_and_nothing_pending_does_not<P: EngineProtocol>(
    request: impl Fn(&str, usize) -> P::Request,
    done: impl Fn(&str, u32) -> Vec<Bytes>,
) {
    let (client, mut engine, _ns) = connect_wire::<P>().await;
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    // 20k prompt tokens at 10k tokens/s: two seconds on top of the window.
    client.set_prefill_tokens_per_sec(10_000);
    let mut stream = client.submit(request("req-long", 20_000)).await.unwrap();
    engine.recv_request().await.unwrap();
    // Three windows of silence: a prefill in progress, not a dead engine.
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
    // Nothing pending prefill to speak of: a silent engine is given up on
    // at the window.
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

/// A streaming add-request of `prompt_tokens` prompt tokens on the
/// TokenSpeed wire, reported every step.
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

/// The TokenSpeed wire's finished output for `rid`: one token, `stop`.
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

/// A sign of the engine's progress noted outside its output wire ends its
/// silence as an output does: a prompt whose prefill runs past the window
/// and its
/// allowance is served while the notes keep coming and the silence the
/// servicer reports restarts at each; once the notes stop, the engine is
/// given up on at the window past its allowance, counted from the last
/// note.
#[tokio::test]
async fn a_sign_of_progress_noted_outside_the_wire_ends_the_silence_like_an_output() {
    let (client, mut engine, _ns) = connect_wire::<TokenSpeedProtocol>().await;
    let window = Duration::from_millis(400);
    client.set_silence_death_timeout(window);
    // 4k prompt tokens at 10k tokens/s: an allowance of one window, so a
    // silent engine would be given up on two windows after the dispatch.
    client.set_prefill_tokens_per_sec(10_000);
    let allowance = window;
    let mut stream = client
        .submit(tokenspeed_request("req-long", 4_000))
        .await
        .unwrap();
    engine.recv_request().await.unwrap();
    // Five windows of silence on the wire with a note every half window:
    // a prefill in progress, not a dead engine.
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
    // The notes stop on the next prompt: the engine is given up on at the
    // window past the prompt's allowance, counted from the last note.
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

/// With no prefill allowance (zero tokens per second) the bound is the
/// window alone, whatever prompt is pending: the verdict as it was before
/// the allowance.
#[tokio::test]
async fn with_no_prefill_allowance_a_long_prompt_is_given_up_on_at_the_window() {
    let (client, mut engine, _ns) = connect().await;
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
}

/// A long prompt withdrawn mid-prefill (its client gave up on it) leaves
/// its allowance in hand until it passes: the engine may be mid-way
/// through it, so the next request is not given up on at its dispatch
/// for the silence the prompt explains.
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
    // Two windows of silence the prompt explains; then the client gives up.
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

/// Prompts withdrawn before their allowance passes keep explaining the
/// silence until it does (the engine may be mid-way through them), and
/// explain nothing before them: the unanswered work of a short request
/// the engine read and never answered stands, so once the prompts'
/// allowance has passed the next request is given up on for what that
/// evidence left of the window, not a whole window later.
#[tokio::test]
async fn prompts_withdrawn_before_their_allowance_passes_explain_the_silence_until_it_does() {
    let (client, mut engine, _ns) = connect().await;
    let window = Duration::from_secs(1);
    client.set_silence_death_timeout(window);
    client.set_prefill_tokens_per_sec(10_000);
    // Evidence first: a short request the engine reads and never answers,
    // abandoned after 700 ms.
    let stream = client.submit(request_for("req-short", 0)).await.unwrap();
    engine.recv().await.unwrap();
    tokio::time::sleep(Duration::from_millis(700)).await;
    drop(stream);
    match engine.recv().await.unwrap() {
        EngineInbound::Abort(ids) => assert_eq!(ids, ["req-short"]),
        other => panic!("expected the abort, got {other:?}"),
    }
    // Two 10k-token prompts, a second of allowance each and two seconds
    // in hand together, withdrawn together after 300 ms.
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
    // The next request is not given up on at the window: the prompts'
    // allowance still explains the silence. Once it has passed, the
    // 700 ms of evidence stand, and the verdict comes 300 ms later, not
    // a whole window later.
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

/// A prompt queues its allowance when the engine accepts its frame, not
/// at registration: an add that fails before that (no engine for its
/// rank) or is refused at a blocked input's bound never reached the
/// engine, so it explains no silence, and the request the engine did
/// read is answered for at the window, not the refused prompts'
/// allowance later. The window is set once the refused adds are in and
/// counts from the engine's one output after them: a starved host
/// cannot spend it on the setup. That output works the end of the work
/// in hand out again from the prompts still pending, so that deadline
/// is read around each refused add, where a queued allowance moves it.
#[tokio::test]
async fn an_add_the_engine_never_received_queues_no_allowance_on_the_wire() {
    let (client, mut engine, _ns) = connect().await;
    client.set_prefill_tokens_per_sec(10_000);
    client.set_send_timeout(SEND_WINDOW);
    // One add may wait behind a blocked input: the first submit after the
    // stall is admitted however late the host lets it start, and the prompt
    // after it finds the queue at its bound.
    client.set_input_queue_limit(1, usize::MAX);
    // The engine reads one short request.
    let mut stream = client.submit(request_for("req-short", 0)).await.unwrap();
    engine.recv().await.unwrap();
    // The end of the engine's prefill work in hand: the deadline a queued
    // allowance moves.
    let work_end = || client.inner.registry.lock().work_end;
    // A 50k-token prompt (five seconds of allowance) for a rank that does
    // not exist fails before any frame is built.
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
    // The engine stops reading: once the transport's payload budget is
    // full, the next frame waits behind it for a send window and fails,
    // and the 50k-token prompt after it is refused at the bound on the
    // spot: its error kind says so, a frame that waited answers as
    // blocked.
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
    // The engine answers the request it read once, then nothing. The
    // output re-arms the watchdog under the window set here, so the
    // verdict comes a window after it.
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

/// A decoded output's id is a view of its step frame; the routed output
/// carries its request's own id instead, so a stream that reads slowly
/// holds its outputs' bytes and not every step frame they came in.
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
    let routed = receiver.try_recv().expect("routed").expect("an output");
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

/// The registry's side of it: a registered prompt is neither pending nor
/// in the bound until it is handed over; one retired before that leaves
/// both where they were; a hand-over of a prompt already handed or gone
/// queues nothing.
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
    // req-2's add fails before the hand-over: nothing to take out.
    registry.retire("req-2");
    assert_eq!(registry.prefill_pending_tokens(), 0);
    assert_eq!(
        registry.work_end.saturating_duration_since(before),
        Duration::ZERO
    );
    registry.handed("req-1", registry.attempt_of("req-1"));
    assert_eq!(registry.prefill_pending_tokens(), 1_000_000);
    let in_hand = registry.work_end.saturating_duration_since(before);
    assert!(
        in_hand >= Duration::from_secs(500) && in_hand < Duration::from_secs(501),
        "a million tokens of prefill in hand: {in_hand:?}"
    );
    // Handed before, or gone: nothing more.
    registry.handed("req-1", registry.attempt_of("req-1"));
    registry.handed("req-2", registry.attempt_of("req-2"));
    assert_eq!(registry.prefill_pending_tokens(), 1_000_000);
    assert_eq!(registry.work_end.saturating_duration_since(before), in_hand);
    // Withdrawn before its first output: pending no more, the allowance
    // stays in hand.
    registry.retire("req-1");
    assert_eq!(registry.prefill_pending_tokens(), 0);
    assert_eq!(registry.work_end.saturating_duration_since(before), in_hand);
}

/// The default allowance: 500 s per million prompt tokens, none at a
/// rate of zero; prompts handed over queue their allowance behind the
/// work in hand.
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
    registry.handed("req-1", registry.attempt_of("req-1"));
    registry.handed("req-2", registry.attempt_of("req-2"));
    let in_hand = registry.work_end.saturating_duration_since(before);
    assert!(
        in_hand >= Duration::from_secs(1_000) && in_hand < Duration::from_secs(1_001),
        "two million tokens of prefill in hand: {in_hand:?}"
    );
    registry.prefill_tokens_per_sec = 0;
    assert_eq!(registry.prefill_allowance(1_000_000), Duration::ZERO);
}

/// The connection's layout is the one every rank declared; a rank that
/// disagrees anywhere in the group, the middle included, fails the agreement
/// and the connection falls back to the default layout; no engines read as
/// the default.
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
            tensor_aux_frames: true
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

/// An add-request is framed for the rank it goes to: in a group whose ranks
/// report releases on both sides of 0.34, the older rank is sent the list of
/// token ids and the newer one the array, whatever its peer reads.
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

/// The same on the SGLang wire: of two schedulers behind one transport that
/// disagree on auxiliary tensor frames, the one that declared them is sent a
/// large tensor as a frame behind the payload, and its peer is sent it inline.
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
        let layout = SglangLayout { tensor_aux_frames };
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

/// One mock rank for each ready response behind one transport: a group whose
/// ranks declare at the handshake what the caller gives each.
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

/// A connector's transfer samples are kept for a taker only, fold per rank
/// until the taker drains them, and a take leaves nothing behind.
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
    // A later load report on the same socket proves the batches before it
    // were routed.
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
    // Nobody asked: the report is not kept.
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
    // A taker asked: the reports fold until taken, once.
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

/// Concurrent producers must not overshoot the limit before the writer runs.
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

/// Active writes and queued aux frames retain credit even after callers cancel;
/// control messages still enqueue, and closing the client releases all of them.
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

/// A failed socket send and enqueueing to a closed writer both return credit.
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
    // The owned submission uses the same failure boundary, retaining neither
    // a native registration nor a routing slot when enqueue was impossible.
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

/// Successful local admission releases the writer allowance independently of
/// any references still held by the transport.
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

/// Both the input-death timeout and a peer disconnect destroy active and
/// queued frames without requiring the caller to drop the client.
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

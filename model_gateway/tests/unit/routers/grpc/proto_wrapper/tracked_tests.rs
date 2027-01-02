use std::sync::Arc;

use smg_worker::{identity::basic::Worker, runtime::StallReason};

use super::{
    sglang, tokenspeed, vllm, DispatchBooking, FanoutStream, FirstItem, PrefillTicket,
    ProtoGenerateResponse, ProtoStream,
};
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

#[test]
fn the_cache_hit_a_first_response_reports_is_read_from_a_chunk_or_a_complete() {
    let chunk = ProtoGenerateResponse::Vllm(Box::new(vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Chunk(
            vllm::GenerateStreamChunk {
                cached_tokens: 1_900,
                ..Default::default()
            },
        )),
    }));
    assert_eq!(chunk.cached_tokens(), 1_900);
    let complete = ProtoGenerateResponse::Sglang(Box::new(sglang::GenerateResponse {
        response: Some(sglang::generate_response::Response::Complete(
            sglang::GenerateComplete {
                cached_tokens: 64,
                ..Default::default()
            },
        )),
        ..Default::default()
    }));
    assert_eq!(complete.cached_tokens(), 64);
    let empty = ProtoGenerateResponse::Vllm(Box::default());
    assert_eq!(empty.cached_tokens(), 0);
}

#[test]
fn a_tracked_stream_is_one_of_its_workers_pile_for_its_life() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w1:8000").build());
    let stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new())).tracked(
        Arc::clone(&worker),
        0,
        true,
    );
    assert_eq!(
        worker.runtime_state().unwrap().tracked_load(),
        1,
        "counted at dispatch"
    );
    let stream = stream.defer_abort_until_first_item();
    assert_eq!(
        worker.runtime_state().unwrap().tracked_load(),
        1,
        "and across the stream's rewraps"
    );
    drop(stream);
    assert_eq!(
        worker.runtime_state().unwrap().tracked_load(),
        0,
        "released with the stream"
    );
}

#[tokio::test]
async fn a_tracked_stream_inside_a_tracked_stream_ends_and_releases_both_piles() {
    // The in-place poll of `next` covers one tracked layer over a transport stream; a second layer
    // takes the recursive path.
    let outer: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w1:8000").build());
    let inner: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w2:8000").build());
    let mut stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked(Arc::clone(&inner), 0, true)
        .tracked(Arc::clone(&outer), 0, true);
    assert_eq!(
        (
            inner.runtime_state().unwrap().tracked_load(),
            outer.runtime_state().unwrap().tracked_load()
        ),
        (1, 1)
    );
    assert!(
        stream.next().await.is_none(),
        "an empty fanout ends at once"
    );
    drop(stream);
    assert_eq!(
        (
            inner.runtime_state().unwrap().tracked_load(),
            outer.runtime_state().unwrap().tracked_load()
        ),
        (0, 0)
    );
}

fn one_chunk_tracked(worker: &Arc<dyn Worker>) -> ProtoStream {
    let chunk = ProtoGenerateResponse::Vllm(Box::new(vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Chunk(
            vllm::GenerateStreamChunk::default(),
        )),
    }));
    tracked_over(worker, Ok(chunk))
}

fn tracked_over(
    worker: &Arc<dyn Worker>,
    item: Result<ProtoGenerateResponse, tonic::Status>,
) -> ProtoStream {
    let engine: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
    let mut child =
        ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(Arc::clone(&engine), 0, false);
    if let ProtoStream::Tracked(tracked) = &mut child {
        tracked.replay = Some(Some(item));
    }
    ProtoStream::Fanout(FanoutStream::new(vec![child]))
        .cool_on_disconnect(Arc::clone(worker))
        .tracked(Arc::clone(worker), 0, true)
}

#[tokio::test]
async fn a_tracked_streams_response_clears_the_workers_veto() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://w1:30000").build());
    let mut stream = one_chunk_tracked(&worker);
    assert!(worker.set_stall(Some(StallReason::Wedged)));
    assert!(stream.next().await.is_some_and(|item| item.is_ok()));
    assert!(
        worker.stall_reason().is_none(),
        "the response clears the veto"
    );
}

/// The case swaps the worker's state under a live stream, which the door's doc forbids, to pin
/// where the output goes.
#[tokio::test]
async fn a_streams_output_is_noted_on_the_state_the_stream_captured() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://w1:30000").build());
    let other: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://w1:30000").build());
    let captured = worker.runtime_state().unwrap();
    let mut stream = one_chunk_tracked(&worker);

    assert!(worker.inherit_shared_state_from(other.as_ref()));
    let swapped_in = worker.runtime_state().unwrap();
    assert!(
        !Arc::ptr_eq(&captured, &swapped_in),
        "the state was swapped"
    );

    assert!(stream.next().await.is_some_and(|item| item.is_ok()));
    assert!(
        captured.output_silence().is_some(),
        "the output is open on the state the stream captured"
    );
    assert!(
        swapped_in.output_silence().is_none(),
        "and not on the state swapped in"
    );

    drop(stream);
    assert!(
        captured.output_silence().is_none() && swapped_in.output_silence().is_none(),
        "given back where it was opened: none is left open on either state"
    );
}

#[tokio::test]
async fn a_tracked_streams_response_clears_a_failure_noted_through_another_handle() {
    let basic = BasicWorkerBuilder::new("grpc://w1:30000").build();
    let other: Arc<dyn Worker> = Arc::new(basic.clone());
    let worker: Arc<dyn Worker> = Arc::new(basic);
    let mut stream = one_chunk_tracked(&worker);
    worker.runtime_state().unwrap().note_token_progress();
    other.runtime_state().unwrap().note_transport_failure();
    assert!(
        worker.runtime_state().unwrap().transport_failure_pending(),
        "the handles share the runtime"
    );
    assert!(stream.next().await.is_some_and(|item| item.is_ok()));
    assert!(
        !worker.runtime_state().unwrap().transport_failure_pending(),
        "the response clears it"
    );
    assert!(!other.runtime_state().unwrap().transport_failure_pending());
}

#[tokio::test]
async fn a_connection_lost_under_a_stream_takes_its_worker_out_once_as_it_is_read() {
    use std::time::Duration;

    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerType},
        test_support::no_health_check,
    };

    use super::ENGINE_ERROR_MESSAGE;
    use crate::routers::grpc::testing::{call_ended, PeerEnd};

    let lost = call_ended(PeerEnd::Dies).await;
    let reset = call_ended(PeerEnd::ResetsTheStream).await;
    let report = tonic::Status::internal(ENGINE_ERROR_MESSAGE);
    let regular = WorkerType::Regular;
    tokio::time::pause();
    for (status, side, out) in [
        (&lost, regular, true),
        (&reset, regular, false),
        (&report, regular, false),
        (&lost, WorkerType::Prefill, true),
        (&lost, WorkerType::Decode, true),
        (&lost, WorkerType::Encode, true),
        (&reset, WorkerType::Prefill, false),
        (&reset, WorkerType::Decode, false),
    ] {
        for ahead in [false, true] {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://w1:30000")
                    .connection_mode(ConnectionMode::Grpc)
                    .worker_type(side)
                    .health_config(no_health_check())
                    .build(),
            );
            let case = format!("{side:?} ahead {ahead}: {status:?}");
            let mut stream = tracked_over(&worker, Err(status.clone()));
            if ahead {
                assert_eq!(stream.first_response().await, FirstItem::Failure);
            } else {
                assert!(stream.next().await.is_some_and(|item| item.is_err()));
            }
            assert_eq!(worker.is_available(), !out, "{case}");
            tokio::time::advance(Duration::from_millis(2_500)).await;
            tokio::task::yield_now().await;
            assert_eq!(stream.next().await.is_some(), ahead, "{case}");
            assert!(worker.is_available(), "{case}: held, then read again");
        }
    }
}

#[tokio::test]
async fn a_delayed_replay_through_double_tracked_or_fanout_prefill_does_not_restart_cooldown() {
    use std::time::Duration;

    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerType},
        test_support::no_health_check,
    };

    use crate::routers::grpc::testing::{call_ended, PeerEnd};

    let lost = call_ended(PeerEnd::Dies).await;
    tokio::time::pause();

    for fanout in [false, true] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://prefill:30000")
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(WorkerType::Prefill)
                .health_config(no_health_check())
                .build(),
        );
        // Inner wire stream cools once; inner `Tracked` holds the error in `replay`.
        let mut inner = tracked_over(&worker, Err(lost.clone()));
        assert_eq!(inner.first_response().await, FirstItem::Failure);
        assert!(
            !worker.is_available(),
            "fanout={fanout}: cooled on first read"
        );

        // Wrap again as `attribute_pd_sides` does (directly or over a `Fanout` of tracked children).
        let mut outer = if fanout {
            ProtoStream::Fanout(FanoutStream::new(vec![inner])).tracked(
                Arc::clone(&worker),
                0,
                false,
            )
        } else {
            inner.tracked(Arc::clone(&worker), 0, false)
        };

        // Cooldown expires while replay is delayed (e.g. slow fan-out sibling).
        tokio::time::advance(Duration::from_millis(2_500)).await;
        tokio::task::yield_now().await;
        assert!(worker.is_available(), "fanout={fanout}: cooldown ended");

        // Outer layer replays the cached error; cooldown must NOT restart.
        assert!(outer.next().await.is_some_and(|r| r.is_err()));
        assert!(
            worker.is_available(),
            "fanout={fanout}: delayed replay must not restart cooldown"
        );
    }
}

#[tokio::test]
async fn first_item_ahead_disconnect_cools_even_if_dropped_and_does_not_recool_on_replay() {
    use std::time::Duration;

    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerType},
        test_support::no_health_check,
    };

    use crate::routers::grpc::testing::{call_ended, PeerEnd};

    let lost = call_ended(PeerEnd::Dies).await;
    tokio::time::pause();

    let make_cooled = |side: WorkerType| -> (Arc<dyn Worker>, ProtoStream) {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://side:30000")
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(side)
                .health_config(no_health_check())
                .build(),
        );
        let engine: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
        let mut leaf = ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(engine, 0, false);
        if let ProtoStream::Tracked(t) = &mut leaf {
            t.replay = Some(Some(Err(lost.clone())));
        }
        let stream = ProtoStream::Fanout(FanoutStream::new(vec![leaf]))
            .cool_on_disconnect(Arc::clone(&worker));
        (worker, stream)
    };

    // Untracked read-ahead followed by drop (decode handoff discarded on prefill timeout, or
    // prefill read-ahead failure before tracking).
    for side in [WorkerType::Prefill, WorkerType::Decode] {
        let (worker, mut stream) = make_cooled(side);
        assert!(
            stream.has_no_layer(),
            "{side:?}: Cooled preserves fast path"
        );
        assert!(stream.first_item_ahead().await.is_some_and(|r| r.is_err()));
        drop(stream);
        assert!(!worker.is_available(), "{side:?}: cooled during ahead read");
    }

    // Untracked read-ahead, then wrapped in Tracked and replayed after 2.5 s -> no second cooldown.
    let (worker, mut stream) = make_cooled(WorkerType::Decode);
    assert!(stream.first_item_ahead().await.is_some_and(|r| r.is_err()));
    assert!(!worker.is_available());
    let mut tracked = stream.tracked_decode_side(Arc::clone(&worker), None);
    tokio::time::advance(Duration::from_millis(2_500)).await;
    tokio::task::yield_now().await;
    assert!(worker.is_available());
    assert!(tracked.next().await.is_some_and(|r| r.is_err()));
    assert!(
        worker.is_available(),
        "replaying an ahead error through Tracked must not start a second cooldown"
    );

    // Healthy items before a mid-stream disconnect leave the one-shot worker intact until the error.
    let worker_mid: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://mid:30000")
            .connection_mode(ConnectionMode::Grpc)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build(),
    );
    let ok_leaf = {
        let e: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e1:30000").build());
        let mut s = ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(e, 0, false);
        if let ProtoStream::Tracked(t) = &mut s {
            t.replay = Some(Some(Ok(ProtoGenerateResponse::Sglang(Box::default()))));
        }
        s
    };
    let err_leaf = {
        let e: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e2:30000").build());
        let mut s = ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(e, 0, false);
        if let ProtoStream::Tracked(t) = &mut s {
            t.replay = Some(Some(Err(lost.clone())));
        }
        s
    };
    let mut mid = ProtoStream::Fanout(FanoutStream::new(vec![ok_leaf, err_leaf]))
        .cool_on_disconnect(Arc::clone(&worker_mid))
        .tracked(Arc::clone(&worker_mid), 0, true);
    assert!(mid.next().await.is_some_and(|r| r.is_ok()));
    assert!(worker_mid.is_available(), "healthy frame keeps worker in");
    assert!(mid.next().await.is_some_and(|r| r.is_err()));
    assert!(
        !worker_mid.is_available(),
        "mid-stream disconnect after healthy frame still cools worker"
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn a_cooled_stream_polls_ready_frames_without_extra_allocations() {
    use futures::FutureExt as _;
    use smg_worker::identity::basic::{ConnectionMode, WorkerType};

    use crate::routers::grpc::{
        proto_wrapper::{PrefillCachedTokens, ProtoGenerateComplete},
        regular::streaming::tests::eof::{chunk, scripted_stream},
        testing::bytes_allocated_during,
    };

    for pair in [false, true] {
        let measure = |cooled: bool| async move {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://alloc:30000")
                    .connection_mode(ConnectionMode::Grpc)
                    .worker_type(if pair {
                        WorkerType::Decode
                    } else {
                        WorkerType::Regular
                    })
                    .build(),
            );
            let frames = (0..32).map(|_| chunk(0, "a")).collect();
            let (raw, server) = scripted_stream(frames, "0").await;
            let raw = if cooled {
                raw.cool_on_disconnect(Arc::clone(&worker))
            } else {
                raw
            };
            let mut stream = if pair {
                let mut prefill = PrefillCachedTokens::default();
                prefill.note(&ProtoGenerateComplete::Vllm(Box::new(
                    vllm::GenerateComplete {
                        cached_tokens: 7,
                        ..Default::default()
                    },
                )));
                let stream = raw.tracked_decode_side(worker, None).decode_side(prefill);
                assert!(
                    matches!(stream, ProtoStream::DecodeSide(_)),
                    "pair case must wrap in DecodeSide"
                );
                stream
            } else {
                raw.tracked(worker, 0, true)
            };
            let mut seen = 0usize;
            let bytes = bytes_allocated_during(|| {
                while let Some(item) = stream.next().now_or_never().expect("ready frame") {
                    let resp = item.expect("ready ok");
                    if pair {
                        assert_eq!(resp.cached_tokens(), 7);
                    }
                    seen += 1;
                }
            });
            stream.mark_completed();
            server.abort();
            assert_eq!(seen, 32);
            bytes
        };
        let _ = measure(false).await;
        let _ = measure(true).await;
        let plain = measure(false).await;
        let cooled = measure(true).await;
        assert_eq!(
            cooled, plain,
            "pair={pair}: cooled polling must allocate no extra bytes per frame"
        );
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn a_reported_stream_polls_ready_frames_without_extra_allocations() {
    use futures::FutureExt as _;
    use smg_worker::identity::basic::{ConnectionMode, WorkerType};

    use crate::routers::{
        common::{
            placement::{tests::heard_request, RequestEnd},
            sse::sse_channel,
        },
        grpc::{
            proto_wrapper::{PrefillCachedTokens, ProtoGenerateComplete},
            regular::streaming::tests::eof::{chunk, scripted_stream},
            testing::bytes_allocated_during,
        },
    };

    #[derive(Clone, Copy, Debug)]
    enum Shape {
        Leaf,
        CooledLeaf,
        TrackedCooled,
        WatchedTrackedCooled,
        DecodeWatchedTrackedCooled,
        DecodeTrackedCooled,
        DoubleTrackedCooled,
        AheadTrackedCooled,
    }

    const FRAMES: usize = 128;
    let prefill_hit = || {
        let mut prefill = PrefillCachedTokens::default();
        prefill.note(&ProtoGenerateComplete::Vllm(Box::new(
            vllm::GenerateComplete {
                cached_tokens: 7,
                ..Default::default()
            },
        )));
        prefill
    };

    let measure = |shape: Shape, reported: bool| async move {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://alloc:30000")
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(match shape {
                    Shape::DecodeWatchedTrackedCooled | Shape::DecodeTrackedCooled => {
                        WorkerType::Decode
                    }
                    _ => WorkerType::Regular,
                })
                .build(),
        );
        let frames = (0..FRAMES).map(|_| chunk(0, "a")).collect();
        let (mut raw, server) = scripted_stream(frames, "0").await;
        if !matches!(shape, Shape::Leaf) {
            raw = raw.cool_on_disconnect(Arc::clone(&worker));
        }
        if matches!(shape, Shape::AheadTrackedCooled) {
            assert!(raw.first_item_ahead().await.is_some_and(Result::is_ok));
        }
        let (client, _rx) = sse_channel();
        let mut stream = match shape {
            Shape::Leaf | Shape::CooledLeaf => {
                if reported {
                    raw.put_report_layer(RequestEnd::default(), None);
                }
                raw
            }
            Shape::TrackedCooled | Shape::AheadTrackedCooled => {
                let mut s = raw.tracked(Arc::clone(&worker), 0, true);
                if reported {
                    s.put_report_layer(RequestEnd::default(), None);
                }
                s
            }
            Shape::WatchedTrackedCooled => {
                let mut s = raw.tracked(Arc::clone(&worker), 0, true);
                if reported {
                    s.put_report_layer(RequestEnd::default(), None);
                }
                s.until_client_gone(&client, "req-alloc")
            }
            Shape::DecodeWatchedTrackedCooled => {
                let mut s = raw.tracked_decode_side(Arc::clone(&worker), None);
                if reported {
                    s.put_report_layer(RequestEnd::default(), None);
                }
                s.until_client_gone(&client, "req-alloc")
                    .decode_side(prefill_hit())
            }
            Shape::DecodeTrackedCooled => {
                let mut s = raw
                    .tracked_decode_side(Arc::clone(&worker), None)
                    .decode_side(prefill_hit());
                if reported {
                    s.put_report_layer(RequestEnd::default(), None);
                }
                s
            }
            Shape::DoubleTrackedCooled => {
                // The baseline stays single-tracked: an unreported Tracked(Tracked(..)) boxes
                // every frame in `next_unwatched`; here Reported plus the second Tracked add 0 B.
                let s = raw.tracked(Arc::clone(&worker), 0, false);
                if reported {
                    let mut s = s.tracked(Arc::clone(&worker), 0, false);
                    s.put_report_layer(RequestEnd::default(), None);
                    s
                } else {
                    s
                }
            }
        };
        let restamped = matches!(
            shape,
            Shape::DecodeWatchedTrackedCooled | Shape::DecodeTrackedCooled
        );
        let mut seen = 0usize;
        let bytes = bytes_allocated_during(|| {
            while let Some(item) = stream.next().now_or_never().expect("ready frame") {
                let resp = item.expect("ready ok");
                if restamped {
                    assert_eq!(resp.cached_tokens(), 7);
                }
                seen += 1;
            }
        });
        stream.mark_completed();
        server.abort();
        assert_eq!(seen, FRAMES);
        bytes
    };

    for shape in [
        Shape::Leaf,
        Shape::CooledLeaf,
        Shape::TrackedCooled,
        Shape::WatchedTrackedCooled,
        Shape::DecodeWatchedTrackedCooled,
        Shape::DecodeTrackedCooled,
        Shape::DoubleTrackedCooled,
        Shape::AheadTrackedCooled,
    ] {
        let _ = measure(shape, false).await;
        let _ = measure(shape, true).await;
        let plain = measure(shape, false).await;
        let reported = measure(shape, true).await;
        assert_eq!(
            reported, plain,
            "{shape:?}: reported and plain arms allocated different bytes across {FRAMES} frames"
        );
    }

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://alloc:30000")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let (client, _rx) = sse_channel();
    let plain_chunks = {
        let (raw, server) =
            scripted_stream((0..FRAMES).map(|_| chunk(0, "a")).collect(), "0").await;
        let mut stream = raw
            .cool_on_disconnect(Arc::clone(&worker))
            .tracked(Arc::clone(&worker), 0, true)
            .until_client_gone(&client, "req-plain");
        let bytes = bytes_allocated_during(|| {
            for _ in 0..FRAMES {
                let item = stream.next().now_or_never().expect("ready frame");
                assert!(item.expect("chunk").is_ok());
            }
        });
        stream.mark_completed();
        server.abort();
        bytes
    };
    let (heard, guard, end) = heard_request();
    let (raw, server) = scripted_stream((0..FRAMES).map(|_| chunk(0, "a")).collect(), "0").await;
    let mut stream =
        raw.cool_on_disconnect(Arc::clone(&worker))
            .tracked(Arc::clone(&worker), 0, true);
    stream.report_through(end);
    let mut stream = stream.until_client_gone(&client, "req-reported");
    let reported_chunks = bytes_allocated_during(|| {
        for _ in 0..FRAMES {
            let item = stream.next().now_or_never().expect("ready frame");
            assert!(item.expect("chunk").is_ok());
        }
    });
    assert_eq!(
        reported_chunks, plain_chunks,
        "live RequestEnd and plain arms allocated different bytes across {FRAMES} chunk frames"
    );
    assert!(stream.next().await.is_none());
    stream.mark_completed();
    server.abort();
    drop((stream, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        [
            "issued",
            "dispatched Single",
            "completed Ok 200 in 0 out 128"
        ]
    );
}

#[tokio::test]
async fn a_reported_cooled_tracked_stream_preserves_reporting_errors_cooldown_and_drop() {
    use std::{
        future::{poll_fn, Future},
        pin::pin,
        task::Poll,
        time::Duration,
    };

    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerType},
        test_support::no_health_check,
    };
    use tokio::sync::oneshot;

    use super::ENGINE_ERROR_MESSAGE;
    use crate::routers::{
        common::{placement::tests::heard_request, sse::sse_channel},
        grpc::{
            regular::streaming::tests::eof::{chunk, complete, gated_stream, scripted_stream},
            testing::{call_ended, PeerEnd},
        },
    };

    let make_worker = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://rep:30000")
                .connection_mode(ConnectionMode::Grpc)
                .worker_type(WorkerType::Regular)
                .health_config(no_health_check())
                .build(),
        )
    };
    let replay_leaf = |item: Result<ProtoGenerateResponse, tonic::Status>| -> ProtoStream {
        let engine: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
        let mut s = ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(engine, 0, false);
        if let ProtoStream::Tracked(t) = &mut s {
            t.replay = Some(Some(item));
        }
        s
    };

    let lost = call_ended(PeerEnd::Dies).await;

    let worker = make_worker();
    let (heard, guard, end) = heard_request();
    let ok_leaf = replay_leaf(Ok(ProtoGenerateResponse::Vllm(Box::new(chunk(0, "ab")))));
    let err_leaf = replay_leaf(Err(lost.clone()));
    let mut stream = ProtoStream::Fanout(FanoutStream::new(vec![ok_leaf, err_leaf]))
        .cool_on_disconnect(Arc::clone(&worker))
        .tracked(Arc::clone(&worker), 0, true);
    stream.report_through(end);
    assert!(stream.next().await.is_some_and(|r| r.is_ok()));
    assert!(worker.is_available());
    assert!(worker.runtime_state().unwrap().output_silence().is_some());
    assert!(stream.next().await.is_some_and(|r| r.is_err()));
    assert!(!worker.is_available(), "disconnect cools worker once");
    assert!(worker.runtime_state().unwrap().output_silence().is_none());
    drop((stream, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        [
            "issued",
            "dispatched Single",
            "completed ConnectFailed 502 in 0 out 2"
        ]
    );

    let worker = make_worker();
    let (heard, guard, end) = heard_request();
    let error_complete = vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(
            vllm::GenerateComplete {
                index: 0,
                finish_reason: "error".to_owned(),
                prompt_tokens: 12,
                completion_tokens: 5,
                ..Default::default()
            },
        )),
    };
    let (raw, server) = scripted_stream(vec![chunk(0, "ab"), error_complete], "0").await;
    let mut stream =
        raw.cool_on_disconnect(Arc::clone(&worker))
            .tracked(Arc::clone(&worker), 0, true);
    stream.report_through(end);
    assert!(stream.next().await.is_some_and(|r| r.is_ok()));
    let Err(err) = stream.next().await.expect("engine error") else {
        panic!("expected engine error");
    };
    assert_eq!(err.code(), tonic::Code::Internal);
    assert_eq!(err.message(), ENGINE_ERROR_MESSAGE);
    assert!(worker.is_available(), "engine error must not cool worker");
    stream.mark_completed();
    server.abort();
    drop((stream, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        [
            "issued",
            "dispatched Single",
            "completed ServerError 500 in 12 out 5"
        ]
    );

    let inner_worker = make_worker();
    let outer_worker = make_worker();
    let (heard, guard, end) = heard_request();
    let (raw, server) = scripted_stream(vec![chunk(0, "ab"), chunk(0, "cde")], "0").await;
    let inner_tracked = raw.cool_on_disconnect(Arc::clone(&inner_worker)).tracked(
        Arc::clone(&inner_worker),
        1_000,
        false,
    );
    assert!(inner_worker.runtime_state().unwrap().prefill_backlog() > Duration::ZERO);
    assert!(inner_worker
        .runtime_state()
        .unwrap()
        .output_silence()
        .is_none());
    let mut double_tracked = inner_tracked.tracked(Arc::clone(&outer_worker), 0, false);
    double_tracked.report_through(end);
    assert!(double_tracked.next().await.is_some_and(|r| r.is_ok()));
    assert_eq!(
        inner_worker.runtime_state().unwrap().prefill_backlog(),
        Duration::ZERO,
        "inner Tracked settles prefill through next_unreported"
    );
    assert!(inner_worker
        .runtime_state()
        .unwrap()
        .output_silence()
        .is_some());
    assert!(double_tracked.next().await.is_some_and(|r| r.is_ok()));
    assert!(double_tracked.next().await.is_none());
    assert!(inner_worker
        .runtime_state()
        .unwrap()
        .output_silence()
        .is_none());
    double_tracked.mark_completed();
    server.abort();
    drop((double_tracked, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed Ok 200 in 0 out 5"]
    );

    let worker = make_worker();
    let (heard, guard, end) = heard_request();
    let (raw, server) = scripted_stream(vec![chunk(0, "ab"), chunk(0, "c")], "0").await;
    let mut cooled = raw.cool_on_disconnect(Arc::clone(&worker));
    assert!(cooled.first_item_ahead().await.is_some_and(Result::is_ok));
    let mut ahead_reported = cooled.tracked(Arc::clone(&worker), 0, true);
    ahead_reported.report_through(end);
    assert!(ahead_reported.next().await.is_some_and(|r| r.is_ok()));
    assert!(ahead_reported.next().await.is_some_and(|r| r.is_ok()));
    assert!(ahead_reported.next().await.is_none());
    ahead_reported.mark_completed();
    server.abort();
    drop((ahead_reported, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed Ok 200 in 0 out 3"]
    );

    let worker = make_worker();
    let (heard, guard, end) = heard_request();
    let (_gate_tx, gate_rx) = oneshot::channel();
    let (raw, server) = gated_stream(
        vec![chunk(0, "ab"), chunk(0, "c")],
        gate_rx,
        vec![complete(0, "stop")],
        "0",
    )
    .await;
    let (client, rx) = sse_channel();
    let mut watched =
        raw.cool_on_disconnect(Arc::clone(&worker))
            .tracked(Arc::clone(&worker), 0, true);
    watched.report_through(end);
    let mut watched = watched.until_client_gone(&client, "req-drop");
    assert!(watched.next().await.is_some_and(|r| r.is_ok()));
    assert!(watched.next().await.is_some_and(|r| r.is_ok()));
    let item = {
        let mut parked = pin!(watched.next());
        assert!(
            poll_fn(|cx| Poll::Ready(parked.as_mut().poll(cx)))
                .await
                .is_pending(),
            "read is parked on gated stream"
        );
        drop(rx);
        tokio::time::timeout(Duration::from_secs(5), parked)
            .await
            .expect("client departure ends parked read")
    };
    assert!(item.is_none());
    assert!(watched.client_left());
    assert_eq!(worker.runtime_state().unwrap().tracked_load(), 0);
    server.abort();
    drop((watched, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        [
            "issued",
            "dispatched Single",
            "completed Cancelled in 0 out 3"
        ]
    );

    // Arbitrary recursive nesting falls back to boxing cleanly.
    let (heard_inner, guard_inner, end_inner) = heard_request();
    let (heard_outer, guard_outer, end_outer) = heard_request();
    let (mut nested, server) = scripted_stream(vec![chunk(0, "ab")], "0").await;
    nested.report_through(end_inner);
    nested.report_through(end_outer);
    assert!(nested.next().await.is_some_and(|r| r.is_ok()));
    assert!(nested.next().await.is_none());
    nested.mark_completed();
    server.abort();
    drop((nested, guard_inner, guard_outer));
    assert_eq!(
        *heard_inner.lock().expect("inner heard"),
        ["issued", "dispatched Single", "completed Ok 200 in 0 out 2"]
    );
    assert_eq!(
        *heard_outer.lock().expect("outer heard"),
        ["issued", "dispatched Single", "completed Ok 200 in 0 out 2"]
    );

    let worker = make_worker();
    let (heard, guard, end) = heard_request();
    let mut cooled_over_reported =
        ProtoStream::Fanout(FanoutStream::new(vec![replay_leaf(Err(lost.clone()))]));
    cooled_over_reported.report_through(end);
    let mut cooled_over_reported = cooled_over_reported.cool_on_disconnect(Arc::clone(&worker));
    assert!(cooled_over_reported
        .next()
        .await
        .is_some_and(|r| r.is_err()));
    assert!(!worker.is_available());
    drop((cooled_over_reported, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed ConnectFailed 502"]
    );

    let worker = make_worker();
    let (heard, guard, end) = heard_request();
    let mut double_cooled = ProtoStream::Fanout(FanoutStream::new(vec![replay_leaf(Err(lost))]))
        .cool_on_disconnect(Arc::clone(&worker))
        .cool_on_disconnect(Arc::clone(&worker));
    double_cooled.report_through(end);
    assert!(double_cooled.next().await.is_some_and(|r| r.is_err()));
    assert!(!worker.is_available());
    drop((double_cooled, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed ConnectFailed 502"]
    );
}

#[test]
fn a_non_streaming_generation_joins_no_pile_but_keeps_its_prefill_and_its_progress() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w1:8000").build());
    let stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new())).tracked(
        Arc::clone(&worker),
        64,
        false,
    );
    assert_eq!(
        worker.runtime_state().unwrap().tracked_load(),
        0,
        "nothing to see progress on until it answers"
    );
    match &stream {
        ProtoStream::Tracked(tracked) => {
            assert!(tracked.progress.is_none(), "no pile slot");
            assert!(
                tracked.prefill.as_ref().is_some_and(|ticket| !ticket.timed),
                "pending prefill like any other, untimed: its first response is its whole answer"
            );
        }
        _ => panic!("a tracked stream"),
    }
    let stream = stream.defer_abort_until_first_item();
    assert_eq!(worker.runtime_state().unwrap().tracked_load(), 0);
    drop(stream);
    assert_eq!(worker.runtime_state().unwrap().tracked_load(), 0);
}

#[tokio::test]
async fn a_decode_side_that_ends_with_nothing_on_it_earns_no_breaker_success() {
    use smg_worker::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:30000")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .build(),
    );
    worker.record_outcome(504);
    let mut stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_decode_side(Arc::clone(&worker), None);
    match &stream {
        ProtoStream::Tracked(tracked) => {
            assert!(tracked.samples_success, "the success waits for a response");
            assert!(tracked.progress.is_none(), "no pile slot");
            assert!(tracked.prefill.is_none(), "no prompt booked");
        }
        _ => panic!("a tracked stream"),
    }
    assert!(
        stream.next().await.is_none(),
        "an empty fanout ends at once"
    );
    drop(stream);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    worker.record_outcome(504);
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Open,
        "two failures with no success earned between them"
    );
}

#[tokio::test]
async fn a_single_dispatch_earns_its_breaker_success_at_its_first_response() {
    use smg_worker::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};
    let engine: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
    let mut answering =
        ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(engine, 0, false);
    if let ProtoStream::Tracked(tracked) = &mut answering {
        tracked.replay = Some(Some(Ok(ProtoGenerateResponse::Vllm(Box::default()))));
    }
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w1:30000")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .build(),
    );
    let booking = DispatchBooking::book(&worker, 16, true);
    let mut stream = answering.tracked_single_booked(Arc::clone(&worker), booking);
    worker.record_outcome(504);
    assert!(stream.next().await.is_some_and(|item| item.is_ok()));
    worker.record_outcome(504);
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "a success, at the first response, between the two failures"
    );
}

#[test]
fn a_prefill_side_booked_at_dispatch_is_pending_before_its_stream_exists() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p1:8000").build());
    assert!(
        PrefillTicket::book(&worker, 0).is_none(),
        "an empty prompt books nothing"
    );
    let ticket = PrefillTicket::book(&worker, 4_096);
    assert_eq!(
        worker.runtime_state().unwrap().prefill_backlog(),
        std::time::Duration::from_millis(409),
        "pending from the dispatch, before the call has answered"
    );
    let stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_prefill_side_booked(Arc::clone(&worker), ticket);
    assert_eq!(
        worker.runtime_state().unwrap().prefill_backlog(),
        std::time::Duration::from_millis(409),
        "handed to the stream: booked once, not again"
    );
    assert_eq!(
        worker.runtime_state().unwrap().tracked_load(),
        0,
        "a side is never part of a pile"
    );
    match &stream {
        ProtoStream::Tracked(tracked) => {
            assert!(tracked.prefill.as_ref().is_some_and(|ticket| ticket.timed));
        }
        _ => panic!("a tracked stream"),
    }
    drop(stream);
    assert_eq!(
        worker.runtime_state().unwrap().prefill_backlog(),
        std::time::Duration::ZERO,
        "released with the stream"
    );
}

#[test]
fn a_side_booked_at_dispatch_whose_call_fails_releases_its_prompt() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p1:8000").build());
    let ticket = PrefillTicket::book(&worker, 1_000);
    assert_eq!(
        worker.runtime_state().unwrap().prefill_backlog(),
        std::time::Duration::from_millis(100)
    );
    drop(ticket);
    assert_eq!(
        worker.runtime_state().unwrap().prefill_backlog(),
        std::time::Duration::ZERO,
        "a call that fails or is retired gives the prompt back untimed"
    );
}

#[test]
fn a_prefill_side_books_its_prompt_timed_and_joins_no_pile() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p1:8000").build());
    let stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_prefill_side_booked(Arc::clone(&worker), PrefillTicket::book(&worker, 4_096));
    assert_eq!(
        worker.runtime_state().unwrap().tracked_load(),
        0,
        "a side is never part of a pile"
    );
    assert_eq!(
        worker.runtime_state().unwrap().prefill_backlog(),
        std::time::Duration::from_millis(409),
        "its prompt is pending prefill on the prefill worker (cold prior)"
    );
    match &stream {
        ProtoStream::Tracked(tracked) => {
            assert!(tracked.progress.is_none());
            assert!(tracked.prefill.as_ref().is_some_and(|ticket| ticket.timed));
        }
        _ => panic!("a tracked stream"),
    }
    drop(stream);
    assert_eq!(
        worker.runtime_state().unwrap().prefill_backlog(),
        std::time::Duration::ZERO,
        "released with the stream"
    );
}

/// 0 is the state's unset stamp, so a ticket notes its start and first response no lower than one.
#[test]
fn a_prefill_ticket_notes_its_start_and_its_answer_no_lower_than_stamp_one() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p1:8000").build());
    let state = worker.runtime_state().unwrap();
    let mut ticket = PrefillTicket::book_at(&worker, 2_001, 0).unwrap();
    ticket.first_response_at(0, true, 0);
    assert_eq!(
        state.prefill_answered_ago_at(1),
        Some(std::time::Duration::ZERO),
        "answered at one: an answer at 0 reads as none"
    );
    let mut next = PrefillTicket::book_at(&worker, 2_001, 1).unwrap();
    next.first_response_at(0, true, 2_001);
    assert_eq!(
        state.prefill_rate_tps(),
        2_001,
        "4,002 tokens over 2,000 ms: a start at 0 makes the span 2,001 ms"
    );
}

#[test]
fn behind_encode_ticket_deduplicates_encoders_warms_on_answer_and_skips_allocs_once_warm() {
    let prefill: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p1:8000").build());
    let e1: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://e1:8001").build());
    let e2: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://e2:8002").build());

    // Duplicate e1 and self-reference prefill are deduplicated to one cold encoder entry.
    let mut ticket =
        PrefillTicket::book_behind_encode_at(&prefill, [&e1, &e1, &prefill], 35, 1_000).unwrap();
    assert!(ticket.behind_encode, "cold prefill tracked");
    assert_eq!(ticket.cold_encoders.len(), 1, "e1 deduplicated once");
    assert_eq!(
        e1.engine_activity()
            .unwrap()
            .encoded_cold_start_unanswered_total_at(4_000),
        Some(std::time::Duration::from_secs(3)),
        "open cold-start run on e1"
    );

    ticket.first_response_at(0, true, 5_000);
    assert!(
        prefill
            .engine_activity()
            .unwrap()
            .encoded_cold_start_answered(),
        "first response warmed prefill"
    );
    assert!(
        e1.engine_activity().unwrap().encoded_cold_start_answered(),
        "first response warmed e1"
    );

    // Warm prefill + warm e1 book no cold-start tracking and allocate no encoder Vec.
    let warm = PrefillTicket::book_behind_encode_at(&prefill, [&e1], 35, 6_000).unwrap();
    assert!(!warm.behind_encode, "warm prefill skips cold tracking");
    assert_eq!(
        warm.cold_encoders.capacity(),
        0,
        "warm path allocates no encoder Vec"
    );
    drop(warm);

    // Warm prefill + cold e2 tracks only e2 and banks unanswered time on drop.
    let cold_e2 = PrefillTicket::book_behind_encode_at(&prefill, [&e1, &e2], 35, 10_000).unwrap();
    assert!(!cold_e2.behind_encode, "prefill already warm");
    assert_eq!(cold_e2.cold_encoders.len(), 1, "only cold e2 tracked");
    drop(cold_e2);
    let e2_act = e2.engine_activity().unwrap();
    assert!(
        !e2_act.encoded_cold_start_answered(),
        "a dropped ticket is no answer"
    );
    assert_eq!(
        e2_act.encoded_cold_start_unanswered_total_at(50_000),
        e2_act.encoded_cold_start_unanswered_total_at(90_000),
        "the drop closed e2's run: no open time accrues after it"
    );
}

#[tokio::test]
async fn aborted_prefill_complete_does_not_warm_encoded_clocks() {
    let prefill: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p1:8000").build());
    let encoder: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://e1:8001").build());

    let abort_item = Ok(ProtoGenerateResponse::Vllm(Box::new(
        vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(
                vllm::GenerateComplete {
                    finish_reason: "abort".to_string(),
                    ..Default::default()
                },
            )),
        },
    )));
    let ticket = PrefillTicket::book_behind_encode_at(&prefill, [&encoder], 35, 1_000);
    let mut stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_prefill_side_booked(Arc::clone(&prefill), ticket);
    if let ProtoStream::Tracked(tracked) = &mut stream {
        tracked.book(Some(&abort_item));
    }
    let p_act = prefill.engine_activity().unwrap();
    let e_act = encoder.engine_activity().unwrap();
    assert!(
        !p_act.encoded_cold_start_answered(),
        "aborted Complete must not warm prefill encoded clock"
    );
    assert!(
        prefill.prefill_answered_ago().is_none(),
        "aborted Complete must not count as a successful plain prefill answer"
    );
    assert_eq!(
        p_act.prefill_rate_tps(),
        0,
        "aborted Complete must not credit unprocessed tokens to prefill rate"
    );
    assert!(
        !e_act.encoded_cold_start_answered(),
        "aborted Complete must not warm encoder encoded clock"
    );
    assert_eq!(
        e_act.encoded_cold_start_unanswered_total_at(50_000),
        e_act.encoded_cold_start_unanswered_total_at(90_000),
        "aborted Complete closed the open run without leaking it"
    );

    let ok_item = Ok(ProtoGenerateResponse::Vllm(Box::new(
        vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(
                vllm::GenerateComplete {
                    finish_reason: "stop".to_string(),
                    ..Default::default()
                },
            )),
        },
    )));
    let ticket = PrefillTicket::book_behind_encode_at(&prefill, [&encoder], 35, 95_000);
    let mut stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_prefill_side_booked(Arc::clone(&prefill), ticket);
    if let ProtoStream::Tracked(tracked) = &mut stream {
        tracked.book(Some(&ok_item));
    }
    assert!(p_act.encoded_cold_start_answered());
    assert!(e_act.encoded_cold_start_answered());
}

#[tokio::test]
async fn late_sglang_control_frame_leaves_prefill_ticket_open_for_real_output() {
    let prefill: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p-ctrl:8000").build());
    let encoder: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://e-ctrl:8001").build());

    let control_item = || {
        Ok(ProtoGenerateResponse::Sglang(Box::new(
            sglang::GenerateResponse {
                response: None,
                ..Default::default()
            },
        )))
    };
    let output_item = Ok(ProtoGenerateResponse::Sglang(Box::new(
        sglang::GenerateResponse {
            response: Some(sglang::generate_response::Response::Complete(
                sglang::GenerateComplete {
                    finish_reason: "stop".to_string(),
                    ..Default::default()
                },
            )),
            ..Default::default()
        },
    )));

    // Read-ahead control frame must not settle or release the ticket.
    let ahead_control = ProtoStream::Ahead(crate::sync_barrier::SyncBox::new(super::AheadStream {
        inner: ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new())),
        first: Some(control_item()),
        read_at: std::time::Instant::now(),
    }));
    assert!(
        ahead_control.ahead_response().is_none(),
        "control-only frame must be skipped by ahead_response()"
    );

    // TrackedStream::book skips the control frame and settles on the subsequent real output.
    let ticket = PrefillTicket::book_behind_encode_at(&prefill, [&encoder], 10_000, 1_000);
    let mut stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_prefill_side_booked(Arc::clone(&prefill), ticket);
    let control = control_item();
    if let ProtoStream::Tracked(tracked) = &mut stream {
        tracked.book(Some(&control));
        assert!(
            tracked.prefill.is_some(),
            "control frame must leave the prefill ticket open"
        );
    }
    let p_act = prefill.engine_activity().unwrap();
    let e_act = encoder.engine_activity().unwrap();
    assert!(prefill.prefill_answered_ago().is_none());
    assert!(!p_act.encoded_cold_start_answered());
    assert!(!e_act.encoded_cold_start_answered());
    assert!(p_act.prefill_backlog() > std::time::Duration::ZERO);

    if let ProtoStream::Tracked(tracked) = &mut stream {
        tracked.book(Some(&output_item));
        assert!(tracked.prefill.is_none(), "real output settles the ticket");
    }
    assert!(prefill.prefill_answered_ago().is_some());
    assert!(p_act.encoded_cold_start_answered());
    assert!(e_act.encoded_cold_start_answered());
    assert_eq!(p_act.prefill_backlog(), std::time::Duration::ZERO);
}

#[test]
fn in_flight_behind_encode_ticket_does_not_warm_replacement_engine() {
    use smg_worker::worker::{ConnectionMode, RuntimeType, WorkerSpec};

    let build = |url: &str, engine: &str| -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = ConnectionMode::Grpc;
        spec.runtime_type = RuntimeType::Sglang;
        spec.dp_base_url = Some(engine.to_string());
        Arc::new(BasicWorkerBuilder::from_spec(spec).build())
    };
    let old_p = build("grpc://p1:30000", "grpc://eng-p-old:30000");
    let new_p = build("grpc://p1:30000", "grpc://eng-p-new:30000");
    let old_e = build("grpc://e1:30020", "grpc://eng-e-old:30020");
    let new_e = build("grpc://e1:30020", "grpc://eng-e-new:30020");

    let mut ticket = PrefillTicket::book_behind_encode_at(&old_p, [&old_e], 35, 1_000).unwrap();
    let cancelled_old = PrefillTicket::book_at(&old_p, 10_000, 1_000).unwrap();
    assert!(new_p.inherit_shared_state_from(old_p.as_ref()));
    assert!(new_e.inherit_shared_state_from(old_e.as_ref()));

    // Booking on the replacement and cancelling an old-generation ticket must not subtract
    // the replacement's pending tokens.
    let active_new = PrefillTicket::book_at(&new_p, 10_000, 2_000).unwrap();
    let expected_backlog = new_p.engine_activity().unwrap().prefill_backlog();
    assert!(expected_backlog > std::time::Duration::ZERO);
    drop(cancelled_old);
    assert_eq!(
        new_p.engine_activity().unwrap().prefill_backlog(),
        expected_backlog,
        "dropping a predecessor-generation ticket must not disturb replacement pending tokens"
    );
    drop(active_new);

    ticket.first_response_at(0, true, 5_000);
    assert!(old_p
        .engine_activity()
        .unwrap()
        .encoded_cold_start_answered());
    assert!(old_e
        .engine_activity()
        .unwrap()
        .encoded_cold_start_answered());
    assert!(
        !new_p
            .engine_activity()
            .unwrap()
            .encoded_cold_start_answered(),
        "old ticket must not warm a different-engine prefill replacement"
    );
    assert!(
        !new_e
            .engine_activity()
            .unwrap()
            .encoded_cold_start_answered(),
        "old ticket must not warm a different-engine encoder replacement"
    );
}

#[tokio::test]
async fn the_first_response_pulled_ahead_is_replayed_to_the_reader_once() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://p1:8000").build());
    let mut stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_prefill_side_booked(Arc::clone(&worker), PrefillTicket::book(&worker, 16));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    assert_eq!(
        stream.first_response_within(deadline).await.ok(),
        Some(FirstItem::End),
        "what was pulled ahead is named: the end, not a response"
    );
    assert_eq!(
        stream.first_response_within(deadline).await.ok(),
        Some(FirstItem::End),
        "a second wait does not pull past the held item"
    );
    assert!(stream.next().await.is_none(), "the held end is replayed");
    assert!(stream.next().await.is_none(), "and the stream stays ended");
}

#[tokio::test]
async fn a_first_item_pulled_ahead_is_replayed_once_and_booked_by_its_reader() {
    use smg_worker::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};
    type Item = Result<ProtoGenerateResponse, tonic::Status>;
    let chunk = |cached_tokens| -> Item {
        let chunk = vllm::GenerateStreamChunk {
            cached_tokens,
            ..Default::default()
        };
        let response = Some(vllm::generate_response::Response::Chunk(chunk));
        Ok(ProtoGenerateResponse::Vllm(Box::new(
            vllm::GenerateResponse { response },
        )))
    };
    let which = |item: Option<&Item>| Some(item?.as_ref().ok()?.cached_tokens());
    let engine: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
    let empty = ProtoStream::Fanout(FanoutStream::new(Vec::new()));
    let child = [2, 1].into_iter().fold(empty, |inner, id| {
        let mut layer = inner.tracked(Arc::clone(&engine), 0, false);
        if let ProtoStream::Tracked(tracked) = &mut layer {
            tracked.replay = Some(Some(chunk(id)));
        }
        layer
    });
    let mut stream = ProtoStream::Fanout(FanoutStream::new(vec![child]));
    assert_eq!(which(stream.first_item_ahead().await), Some(1), "pulled");
    assert_eq!(
        which(stream.first_item_ahead().await),
        Some(1),
        "held, not read again"
    );
    assert!(stream.worker().is_none());
    let stream = stream.defer_abort_until_first_item();
    assert!(stream.holds_item_ahead(), "rewrapped with what it holds");
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:30000")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .build(),
    );
    worker.record_outcome(504);
    let mut stream = stream.tracked_decode_side(Arc::clone(&worker), None);
    assert!(worker.output_silence().is_none(), "nothing booked unread");
    assert_eq!(which(stream.next().await.as_ref()), Some(1), "replayed");
    assert!(worker.output_silence().is_some(), "booked at the replay");
    assert_eq!(which(stream.next().await.as_ref()), Some(2), "then on");
    assert!(stream.next().await.is_none(), "to the stream's end");
    worker.record_outcome(504);
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "a success, booked at the replay, between the two failures"
    );
}

#[tokio::test]
async fn a_decode_side_restamps_every_response_of_the_stream_it_wraps() {
    type Item = Result<ProtoGenerateResponse, tonic::Status>;
    let chunk = |cached_tokens| -> Item {
        let chunk = vllm::GenerateStreamChunk {
            cached_tokens,
            ..Default::default()
        };
        let response = Some(vllm::generate_response::Response::Chunk(chunk));
        Ok(ProtoGenerateResponse::Vllm(Box::new(
            vllm::GenerateResponse { response },
        )))
    };
    let which = |item: Option<&Item>| Some(item?.as_ref().ok()?.cached_tokens());
    let prefill = |cached_tokens| {
        let mut prefill = super::PrefillCachedTokens::default();
        prefill.note(&super::ProtoGenerateComplete::Vllm(Box::new(
            vllm::GenerateComplete {
                cached_tokens,
                ..Default::default()
            },
        )));
        prefill
    };
    let engine: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
    let two_chunks = || {
        let empty = ProtoStream::Fanout(FanoutStream::new(Vec::new()));
        [2, 1].into_iter().fold(empty, |inner, id| {
            let mut layer = inner.tracked(Arc::clone(&engine), 0, false);
            if let ProtoStream::Tracked(tracked) = &mut layer {
                tracked.replay = Some(Some(chunk(id)));
            }
            layer
        })
    };
    let mut stream = two_chunks().decode_side(prefill(7));
    assert!(matches!(stream, ProtoStream::DecodeSide(_)), "wrapped");
    assert_eq!(which(stream.next().await.as_ref()), Some(7), "the held");
    assert_eq!(which(stream.next().await.as_ref()), Some(7), "the next");
    assert!(stream.next().await.is_none(), "to the stream's end");
    let mut stream = two_chunks().decode_side(prefill(7)).decode_side(prefill(9));
    assert_eq!(which(stream.next().await.as_ref()), Some(9), "the outer");
    assert_eq!(which(stream.next().await.as_ref()), Some(9), "the outer");
    assert!(stream.next().await.is_none(), "to the stream's end");
}

#[test]
fn output_is_a_chunk_or_a_complete_the_engine_neither_aborted_nor_failed() {
    use sglang::generate_response::Response as Sg;
    use tokenspeed::generate_response::Response as Ts;
    let ts = |response: Ts| {
        let response = Some(response);
        let response = tokenspeed::GenerateResponse {
            response,
            ..Default::default()
        };
        ProtoGenerateResponse::TokenSpeed(Box::new(response)).is_output()
    };
    let sg = |response: Sg| {
        let response = Some(response);
        let response = sglang::GenerateResponse {
            response,
            ..Default::default()
        };
        ProtoGenerateResponse::Sglang(Box::new(response)).is_output()
    };
    assert!(ts(Ts::Chunk(Default::default())) && sg(Sg::Chunk(Default::default())));
    for (reasons, output) in [(["stop", "length"], true), (["abort", "error"], false)] {
        for reason in reasons {
            let finish_reason = reason.to_string();
            let complete = sglang::GenerateComplete {
                finish_reason,
                ..Default::default()
            };
            assert_eq!(sg(Sg::Complete(complete)), output, "{reason}");
            let finish_reason = reason.to_string();
            let complete = tokenspeed::GenerateComplete {
                finish_reason,
                ..Default::default()
            };
            assert_eq!(ts(Ts::Complete(complete)), output, "{reason}");
        }
    }
    let empty = ProtoGenerateResponse::TokenSpeed(Box::default());
    assert!(!empty.is_output(), "an empty response");
}

#[test]
fn a_dispatch_booking_holds_the_prompt_and_the_pile_until_its_stream_takes_over() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w1:8000").build());
    let books = |worker: &Arc<dyn Worker>| {
        (
            worker.runtime_state().unwrap().prefill_backlog(),
            worker.runtime_state().unwrap().tracked_load(),
        )
    };
    // 4,096 prompt tokens at the cold prior read as 409 ms of backlog.
    let pending = std::time::Duration::from_millis(409);
    let none = (std::time::Duration::ZERO, 0);
    let booking = DispatchBooking::book(&worker, 4_096, true);
    assert_eq!(
        books(&worker),
        (pending, 1),
        "booked at the dispatch, before the call has answered"
    );
    assert!(booking.prefill.as_ref().is_some_and(|ticket| ticket.timed));
    let stream = ProtoStream::Fanout(FanoutStream::<ProtoStream>::new(Vec::new()))
        .tracked_booked(Arc::clone(&worker), booking);
    assert_eq!(
        books(&worker),
        (pending, 1),
        "handed to the stream: booked once, not again"
    );
    drop(stream);
    assert_eq!(books(&worker), none, "released with the stream");
    let booking = DispatchBooking::book(&worker, 4_096, false);
    assert_eq!(books(&worker), (pending, 0));
    assert!(booking.prefill.as_ref().is_some_and(|ticket| !ticket.timed));
    assert!(booking.progress.is_none());
    drop(booking);
    assert_eq!(books(&worker), none);
}

#[tokio::test]
async fn tracked_stream_decoded_recovery_resets_adopted_replacement_breaker_and_ignores_unadopted()
{
    use std::time::Duration;

    use bytes::Bytes;
    use prost::Message as _;
    use smg_grpc_client::h2;
    use smg_worker::{
        health::{
            circuit_breaker::{CircuitBreakerConfig, CircuitState},
            liveness,
        },
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerStatus},
    };
    use tokio::sync::oneshot;

    use crate::routers::grpc::backend_client::get_backend_client;

    async fn start_delayed_sglang_peer() -> (
        String,
        oneshot::Sender<()>,
        oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let url = format!("grpc://{}", listener.local_addr().expect("addr"));
        let (send_tx, send_rx) = oneshot::channel::<()>();
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "test-only delayed generate peer")]
        let task = tokio::spawn(async move {
            let (io, _) = listener.accept().await.expect("accept");
            let mut conn = h2::server::handshake(io).await.expect("h2");
            let mut send_rx = Some(send_rx);
            let mut stream_send: Option<h2::SendStream<Bytes>> = None;
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    () = async {
                        if let Some(rx) = send_rx.as_mut() {
                            let _ = rx.await;
                        }
                    }, if send_rx.is_some() && stream_send.is_some() => {
                        send_rx = None;
                        if let Some(mut send) = stream_send.take() {
                            let msg = sglang::GenerateResponse {
                                request_id: "late-token".into(),
                                response: Some(sglang::generate_response::Response::Chunk(
                                    sglang::GenerateStreamChunk {
                                        token_ids: vec![7],
                                        ..Default::default()
                                    },
                                )),
                                ..Default::default()
                            };
                            let payload = msg.encode_to_vec();
                            let mut framed = Vec::with_capacity(5 + payload.len());
                            framed.push(0);
                            framed.extend_from_slice(&(payload.len() as u32).to_be_bytes());
                            framed.extend_from_slice(&payload);
                            send.send_data(Bytes::from(framed), false).expect("chunk");
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            send.send_trailers(trailers).expect("trailers");
                        }
                    }
                    next = conn.accept() => {
                        let Some(Ok((_req, mut respond))) = next else { break };
                        let head = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .body(())
                            .expect("response");
                        stream_send = Some(respond.send_response(head, false).expect("headers"));
                    }
                }
            }
        });
        (url, send_tx, stop_tx, task)
    }

    let (url, send_tx, stop_tx, peer) = start_delayed_sglang_peer().await;
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
    );
    old_worker.set_status(WorkerStatus::Ready);
    let backend = get_backend_client(old_worker.as_ref())
        .await
        .expect("connect")
        .expect("grpc conn");
    let mut client = backend.as_ref().clone();
    let raw = client
        .generate(super::ProtoGenerateRequest::Sglang(Box::new(
            sglang::GenerateRequest {
                request_id: "late-token".into(),
                ..Default::default()
            },
        )))
        .await
        .expect("generate headers");
    let mut tracked = raw.tracked(Arc::clone(&old_worker), 0, true);

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .build(),
    );
    assert!(replacement.inherit_shared_state_from(old_worker.as_ref()));
    old_worker.abort_background_tasks();

    let runtime = replacement.runtime_state().expect("shared runtime");
    let wait = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime.contact_age());
    tokio::time::sleep(wait).await;

    liveness::on_contact_failed(&replacement, "load poll");
    old_worker.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    replacement.record_circuit_breaker_outcome(false);
    assert_eq!(replacement.stall_reason(), Some(StallReason::Unreachable));
    assert!(runtime.transport_failure_pending());
    assert_eq!(old_worker.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(replacement.circuit_breaker_state(), CircuitState::Open);

    let _ = send_tx.send(());
    let first = tracked
        .next()
        .await
        .expect("decoded item")
        .expect("ok chunk");
    assert!(first.is_output());
    tracked.mark_completed();

    assert_eq!(replacement.stall_reason(), None);
    assert!(!runtime.transport_failure_pending());
    assert_eq!(
        replacement.circuit_breaker_state(),
        CircuitState::Closed,
        "decoded recovery on adopted channel must reset live replacement breaker"
    );
    assert_eq!(
        old_worker.circuit_breaker_state(),
        CircuitState::Open,
        "retired worker breaker must not be the one reset instead of replacement"
    );
    assert!(replacement.is_available());

    let _ = stop_tx.send(());
    let _ = peer.await;

    let (url2, send_tx2, stop_tx2, peer2) = start_delayed_sglang_peer().await;
    let old2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url2)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
    );
    let backend2 = get_backend_client(old2.as_ref())
        .await
        .expect("connect")
        .expect("grpc conn");
    let mut client2 = backend2.as_ref().clone();
    let raw2 = client2
        .generate(super::ProtoGenerateRequest::Sglang(Box::new(
            sglang::GenerateRequest {
                request_id: "late-token".into(),
                ..Default::default()
            },
        )))
        .await
        .expect("generate headers");
    let mut tracked2 = raw2.tracked(Arc::clone(&old2), 0, true);

    let unadopted: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url2)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .api_key("rotated-key")
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            })
            .build(),
    );
    assert!(unadopted.inherit_shared_state_from(old2.as_ref()));
    old2.abort_background_tasks();

    let runtime2 = unadopted.runtime_state().expect("shared runtime");
    let wait2 = (liveness::budgets().stall + Duration::from_millis(50))
        .saturating_sub(runtime2.contact_age());
    tokio::time::sleep(wait2).await;

    liveness::on_contact_failed(&unadopted, "load poll");
    unadopted.record_circuit_breaker_outcome(false);
    unadopted.record_circuit_breaker_outcome(false);
    assert_eq!(unadopted.stall_reason(), Some(StallReason::Unreachable));
    assert_eq!(unadopted.circuit_breaker_state(), CircuitState::Open);

    let _ = send_tx2.send(());
    let first2 = tracked2
        .next()
        .await
        .expect("decoded item")
        .expect("ok chunk");
    assert!(first2.is_output());
    tracked2.mark_completed();

    assert_eq!(
        unadopted.stall_reason(),
        Some(StallReason::Unreachable),
        "late token on retired unadopted channel must not clear replacement Unreachable"
    );
    assert!(runtime2.transport_failure_pending());
    assert_eq!(unadopted.circuit_breaker_state(), CircuitState::Open);

    let _ = stop_tx2.send(());
    let _ = peer2.await;
}

#[tokio::test]
async fn tracked_stream_tickets_follow_engine_identity_across_replacement() {
    use smg_worker::worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerSpec};

    let build = |url: &str, engine: &str, key: &str| {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = ConnectionMode::Grpc;
        spec.runtime_type = RuntimeType::Sglang;
        spec.dp_base_url = Some(engine.to_string());
        spec.api_key = Some(key.to_string());
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ) as Arc<dyn Worker>
    };

    // Different engine identity: old stream's progress/output tickets and drops never touch replacement.
    let old_addr = build("grpc://w-tickets-move:30000", "grpc://eng-a:30000", "k1");
    let mut old_stream = one_chunk_tracked(&old_addr);
    let moved = build("grpc://w-tickets-move:30000", "grpc://eng-b:30000", "k1");
    assert!(moved.inherit_shared_state_from(old_addr.as_ref()));
    old_addr.abort_background_tasks();
    let rt_moved = moved.runtime_state().unwrap();
    assert_eq!(rt_moved.tracked_load(), 0);
    assert!(moved.output_silence().is_none());

    assert!(old_stream.next().await.is_some_and(|item| item.is_ok()));
    assert!(
        moved.output_silence().is_none(),
        "retired different-engine output ticket must not trigger output_silence on replacement"
    );
    assert!(old_addr.output_silence().is_some());

    let mut moved_stream = one_chunk_tracked(&moved);
    assert!(moved_stream.next().await.is_some_and(|item| item.is_ok()));
    assert_eq!(rt_moved.tracked_load(), 1);
    assert!(moved.output_silence().is_some());

    drop(old_stream);
    assert_eq!(
        rt_moved.tracked_load(),
        1,
        "dropping old different-engine ProgressTicket must not decrement replacement tracked_load"
    );
    assert!(
        moved.output_silence().is_some(),
        "dropping old different-engine OutputTicket must not clear replacement output_silence"
    );
    assert!(old_addr.output_silence().is_none());

    drop(moved_stream);
    assert_eq!(rt_moved.tracked_load(), 0);
    assert!(moved.output_silence().is_none());

    // Same engine identity (API-key rotation): preserves progress and output tickets across replacement.
    let old_key = build("grpc://w-tickets-same:30000", "grpc://eng-a:30000", "k1");
    let mut same_stream = one_chunk_tracked(&old_key);
    let rotated = build("grpc://w-tickets-same:30000", "grpc://eng-a:30000", "k2");
    assert!(rotated.inherit_shared_state_from(old_key.as_ref()));
    old_key.abort_background_tasks();
    let rt_key = rotated.runtime_state().unwrap();
    assert_eq!(rt_key.tracked_load(), 1);

    assert!(same_stream.next().await.is_some_and(|item| item.is_ok()));
    assert!(
        rotated.output_silence().is_some(),
        "same-engine replacement must preserve predecessor output ticket"
    );
    drop(same_stream);
    assert_eq!(rt_key.tracked_load(), 0);
    assert!(rotated.output_silence().is_none());
}

#[tokio::test]
async fn tracked_stream_stamps_captured_activity_across_removal_and_replacement() {
    use std::time::Duration;

    use smg_worker::worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerSpec};

    let build = |url: &str, engine: &str| {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = ConnectionMode::Grpc;
        spec.runtime_type = RuntimeType::Sglang;
        spec.dp_base_url = Some(engine.to_string());
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ) as Arc<dyn Worker>
    };

    let two_chunks_tracked = |worker: &Arc<dyn Worker>| {
        let engine: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e2:30000").build());
        let children: Vec<_> = (0..2)
            .map(|_| {
                let chunk = ProtoGenerateResponse::Vllm(Box::new(vllm::GenerateResponse {
                    response: Some(vllm::generate_response::Response::Chunk(
                        vllm::GenerateStreamChunk::default(),
                    )),
                }));
                let mut child = ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(
                    Arc::clone(&engine),
                    0,
                    false,
                );
                if let ProtoStream::Tracked(tracked) = &mut child {
                    tracked.replay = Some(Some(Ok(chunk)));
                }
                child
            })
            .collect();
        ProtoStream::Fanout(FanoutStream::new(children)).tracked(Arc::clone(worker), 0, true)
    };

    // Removed guard owner: draining TrackedStream keeps its captured activity's output_silence fresh.
    let initial = build("grpc://w-tracked-removed:30000", "grpc://eng-a:30000");
    let worker = build("grpc://w-tracked-removed:30000", "grpc://eng-a:30000");
    assert!(worker.inherit_shared_state_from(initial.as_ref()));
    initial.abort_background_tasks();
    let mut stream = two_chunks_tracked(&worker);
    assert!(stream.next().await.is_some_and(|item| item.is_ok()));
    worker.abort_background_tasks();
    tokio::time::sleep(Duration::from_millis(60)).await;
    let before = worker.output_silence().unwrap();
    assert!(before >= Duration::from_millis(50));
    assert!(stream.next().await.is_some_and(|item| item.is_ok()));
    let after = worker.output_silence().unwrap();
    assert!(
        after < before,
        "draining TrackedStream on removed worker must stamp captured activity ({after:?} vs {before:?})"
    );
    drop(stream);

    // Incompatible replacement: old TrackedStream stamps only its captured activity, never replacement's.
    let old = build("grpc://w-tracked-incompat:30000", "grpc://eng-a:30000");
    let mut old_stream = two_chunks_tracked(&old);
    assert!(old_stream.next().await.is_some_and(|item| item.is_ok()));

    let moved = build("grpc://w-tracked-incompat:30000", "grpc://eng-b:30000");
    assert!(moved.inherit_shared_state_from(old.as_ref()));
    old.abort_background_tasks();
    let rt_moved = moved.runtime_state().unwrap();

    tokio::time::sleep(Duration::from_millis(60)).await;
    let moved_before = rt_moved.progress_reference_ms();
    let old_before = old.output_silence().unwrap();
    assert!(old_before >= Duration::from_millis(50));

    assert!(old_stream.next().await.is_some_and(|item| item.is_ok()));
    let old_after = old.output_silence().unwrap();
    assert!(
        old_after < old_before,
        "old TrackedStream must keep stamping its own captured activity ({old_after:?} vs {old_before:?})"
    );
    assert_eq!(
        rt_moved.progress_reference_ms(),
        moved_before,
        "old TrackedStream must never stamp replacement's activity"
    );
    drop(old_stream);
}

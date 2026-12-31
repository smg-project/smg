use std::{
    future::Future,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_grpc_client::vllm_proto as vllm;
use smg_worker::identity::basic::Worker;
use tokio::sync::oneshot;

use super::{ClientGone, PrefillCachedTokens, ProtoGenerateComplete, ProtoStream};
use crate::routers::{
    common::sse::{sse_channel, SseReceiver},
    grpc::{
        backend_client::BasicWorkerBuilder,
        regular::streaming::tests::eof::{
            chunk, complete, gated_stream, scripted_stream, staged_stream,
        },
    },
};

/// `first` is ready immediately. Send on the gate to release `rest` or drop the receiver to leave.
async fn watched(
    first: Vec<vllm::GenerateResponse>,
    rest: Vec<vllm::GenerateResponse>,
) -> (ProtoStream, oneshot::Sender<()>, SseReceiver) {
    let (gate_tx, gate_rx) = oneshot::channel();
    let (stream, _server) = gated_stream(first, gate_rx, rest, "0").await;
    let (client, rx) = sse_channel();
    (
        stream.until_client_gone(&client, "req-watched"),
        gate_tx,
        rx,
    )
}

#[tokio::test]
async fn a_client_that_leaves_while_the_stream_is_parked_ends_it_at_once() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://w1:8000").build());
    let (_gate_tx, gate_rx) = oneshot::channel();
    let (stream, _server) =
        gated_stream(vec![chunk(0, "a")], gate_rx, vec![complete(0, "stop")], "0").await;
    let (client, rx) = sse_channel();
    let mut stream = stream
        .tracked(Arc::clone(&worker), 0, true)
        .until_client_gone(&client, "req-watched");
    assert!(stream.worker().is_some(), "tracked under the watch");
    assert_eq!(worker.runtime_state().unwrap().tracked_load(), 1);
    assert!(
        matches!(stream.next().await, Some(Ok(_))),
        "the first response is read"
    );
    assert!(!stream.client_left());
    let (item, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(stream.next(), async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            drop(rx);
        })
    })
    .await
    .expect("the gate never opens; the client's leaving ends the wait");
    assert!(item.is_none(), "the client's leaving is the end");
    assert!(stream.client_left(), "the end was the client's leaving");
    assert!(
        stream.next().await.is_none(),
        "nothing after the client left"
    );
    assert!(
        stream.worker().is_none(),
        "the inner stream went with the client"
    );
    assert_eq!(
        worker.runtime_state().unwrap().tracked_load(),
        0,
        "its load released with it"
    );
}

/// Dual dispatch wraps the watch after draining prefill, so the reader asks the outer layer.
#[tokio::test]
async fn a_client_that_leaves_is_seen_through_the_decode_side_wrapper() {
    let (stream, _gate, rx) = watched(vec![chunk(0, "a")], vec![complete(0, "stop")]).await;
    let mut prefill = PrefillCachedTokens::default();
    prefill.note(&ProtoGenerateComplete::Vllm(Box::new(
        vllm::GenerateComplete {
            prompt_tokens: 4,
            cached_tokens: 2,
            ..Default::default()
        },
    )));
    let mut stream = stream.decode_side(prefill);
    assert!(matches!(stream, ProtoStream::DecodeSide(_)), "wrapped");
    assert!(
        matches!(stream.next().await, Some(Ok(_))),
        "the first response is read through the wrapper"
    );
    assert!(!stream.client_left());
    let (item, ()) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(stream.next(), async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            drop(rx);
        })
    })
    .await
    .expect("the gate never opens; the client's leaving ends the wait");
    assert!(item.is_none(), "the client's leaving is the end");
    assert!(
        stream.client_left(),
        "the end was the client's leaving, seen through the wrapper"
    );
}

#[tokio::test]
async fn a_decode_side_restamps_over_a_watch_and_under_one() {
    let prefill = || {
        let mut prefill = PrefillCachedTokens::default();
        prefill.note(&ProtoGenerateComplete::Vllm(Box::new(
            vllm::GenerateComplete {
                prompt_tokens: 4,
                cached_tokens: 2,
                ..Default::default()
            },
        )));
        prefill
    };
    let (stream, gate, _rx) = watched(vec![chunk(0, "a")], vec![complete(0, "stop")]).await;
    let mut over = stream.decode_side(prefill());
    let (under_gate, gate_rx) = oneshot::channel();
    let (stream, _server) =
        gated_stream(vec![chunk(0, "a")], gate_rx, vec![complete(0, "stop")], "0").await;
    let (client, _under_rx) = sse_channel();
    let mut under = stream
        .decode_side(prefill())
        .until_client_gone(&client, "req-watched");
    gate.send(()).expect("the stream holds its gate");
    under_gate.send(()).expect("the stream holds its gate");
    for stream in [&mut over, &mut under] {
        for _ in 0..2 {
            let response = stream.next().await.expect("a response");
            let response = response.expect("no error");
            assert_eq!(response.cached_tokens(), 2, "the prefill's hit");
        }
        assert!(stream.next().await.is_none(), "the engine's end");
    }
}

#[tokio::test]
#[expect(clippy::disallowed_methods, reason = "test infrastructure")]
async fn the_wait_for_the_client_is_polled_while_parked_only_and_kept_across_parks() {
    let (first_gate, first_gate_rx) = oneshot::channel();
    let (_second_gate, second_gate_rx) = oneshot::channel();
    let (stream, _server) = staged_stream(
        vec![
            (None, vec![chunk(0, "a"), chunk(0, "b"), chunk(0, "c")]),
            (Some(first_gate_rx), vec![chunk(0, "d"), chunk(0, "e")]),
            (Some(second_gate_rx), vec![complete(0, "stop")]),
        ],
        "0",
    )
    .await;
    let (client, rx) = sse_channel();
    // Counts polls of the wait `ClientGone::of` builds; keep the two the same.
    let polls = Arc::new(AtomicUsize::new(0));
    let client_gone = {
        let polls = Arc::clone(&polls);
        let sender = client.clone();
        let mut closed = Box::pin(async move { sender.closed().await });
        Box::pin(std::future::poll_fn(move |cx| {
            polls.fetch_add(1, Ordering::SeqCst);
            closed.as_mut().poll(cx)
        }))
    };
    let client_gone = ClientGone {
        client,
        wait: client_gone,
        waker: None,
    };
    let mut stream = stream.watched("req-watched", client_gone);
    for _ in 0..3 {
        assert!(matches!(stream.next().await, Some(Ok(_))));
    }
    assert_eq!(
        polls.load(Ordering::SeqCst),
        0,
        "a ready response costs no poll of the wait"
    );
    // As on a connection, the reader has its own task. The timer prompts a second poll per park.
    let reader = tokio::spawn({
        let polls = Arc::clone(&polls);
        async move {
            let gap = Duration::from_millis(20);
            let (item, ()) = tokio::join!(stream.next(), tokio::time::sleep(gap));
            assert!(matches!(item, Some(Ok(_))), "the gap is waited out");
            let parked = polls.load(Ordering::SeqCst);
            assert!(
                matches!(stream.next().await, Some(Ok(_))),
                "the response behind the gate is ready"
            );
            let (item, ()) = tokio::join!(stream.next(), tokio::time::sleep(gap));
            assert!(item.is_none(), "the client's leaving is the end");
            (parked, stream)
        }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let _ = first_gate.send(());
    tokio::time::sleep(Duration::from_millis(100)).await;
    drop(rx);
    let (parked, mut stream) = tokio::time::timeout(Duration::from_secs(5), reader)
        .await
        .expect("the second gate never opens; the client's leaving ends the wait")
        .expect("the reader's task ends");
    assert_eq!(parked, 1, "the parked reader polled the wait once");
    assert!(stream.client_left(), "the end was the client's leaving");
    assert_eq!(
        polls.load(Ordering::SeqCst),
        parked,
        "the first park's registration ended the later one"
    );
    assert!(
        stream.next().await.is_none(),
        "nothing after the client left"
    );
    // After a task change, client departure must wake the new reader.
    let (mut handed, _gate, rx) = watched(vec![], vec![complete(0, "stop")]).await;
    assert!(futures::poll!(std::pin::pin!(handed.next())).is_pending());
    let reader = tokio::spawn(async move { handed.next().await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    drop(rx);
    let item = tokio::time::timeout(Duration::from_secs(5), reader)
        .await
        .expect("the gate never opens; the client's leaving wakes the reader's task")
        .expect("the reader's task ends");
    assert!(item.is_none(), "the client's leaving is the end there too");
}

/// Check for departure before polling the engine, even when its first response is ready.
#[tokio::test]
async fn a_client_that_left_before_the_first_poll_reads_nothing() {
    let (mut stream, _gate, rx) = watched(vec![chunk(0, "a")], vec![]).await;
    drop(rx);
    assert!(stream.next().await.is_none());
    assert!(stream.next().await.is_none());
}

#[test]
fn a_readers_stop_tells_the_end_under_each_layer_of_its_stream() {
    use super::{AheadStream, FanoutStream};
    use crate::routers::common::placement::{tests::heard_request, RequestEnd};

    let (client, _body) = sse_channel();
    let stamp = || {
        let mut prefill = PrefillCachedTokens::default();
        prefill.note(&ProtoGenerateComplete::Vllm(Box::new(
            vllm::GenerateComplete {
                cached_tokens: 2,
                ..Default::default()
            },
        )));
        prefill
    };
    let layered = |end: RequestEnd| {
        let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()));
        stream.report_through(end);
        stream
    };
    let tracked = |end: RequestEnd| {
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
        let mut stream =
            ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(worker, 0, false);
        stream.report_through(end);
        stream
    };
    let watched = |end: RequestEnd| tracked(end).until_client_gone(&client, "req-stopped");
    let shapes: [(&str, &dyn Fn(RequestEnd) -> ProtoStream); 6] = [
        ("the layer alone", &layered),
        ("under an item pulled ahead", &|end| {
            ProtoStream::Ahead(Box::new(AheadStream {
                inner: layered(end),
                first: None,
                read_at: Instant::now(),
            }))
        }),
        ("under the tracked layer", &tracked),
        ("under the watch", &watched),
        ("under a decode side's stamp", &|end| {
            watched(end).decode_side(stamp())
        }),
        ("under a stamp that is watched", &|end| {
            tracked(end)
                .decode_side(stamp())
                .until_client_gone(&client, "req-stopped")
        }),
    ];
    for (shape, stream) in shapes {
        stream(RequestEnd::default()).abort_past_stop(|| panic!("{shape}: no layer tells"));
        let (heard, guard, end) = heard_request();
        stream(end).abort_past_stop(|| (7, 3, 0));
        drop(guard);
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Single", "completed Ok 200 in 7 out 3"],
            "{shape}"
        );
    }
}

#[tokio::test]
async fn the_layer_goes_under_the_tracked_layer() {
    use super::{FanoutStream, FirstItem};
    use crate::routers::common::placement::tests::heard_request;

    let (heard, guard, end) = heard_request();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://e:30000").build());
    let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new())).tracked(worker, 0, false);
    stream.report_through(end);
    assert!(stream.worker().is_some(), "the stream names its worker");
    assert_eq!(stream.first_response().await, FirstItem::End);
    assert!(stream.next().await.is_none(), "the end was held back");

    drop((stream, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed Ok 200"]
    );
}

#[tokio::test]
async fn the_layer_goes_under_a_decode_sides_stamp_too() {
    use super::FanoutStream;
    use crate::routers::common::placement::tests::heard_request;

    let mut prefill = PrefillCachedTokens::default();
    prefill.note(&ProtoGenerateComplete::Vllm(Box::new(
        vllm::GenerateComplete {
            cached_tokens: 2,
            ..Default::default()
        },
    )));
    let (heard, guard, end) = heard_request();
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
    let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
        .tracked_decode_side(worker, None)
        .decode_side(prefill);
    stream.report_through(end);
    let ProtoStream::DecodeSide(side) = &stream else {
        panic!("the stamp stays the outermost layer");
    };
    let ProtoStream::Tracked(tracked) = &side.inner else {
        panic!("the tracked layer stays under the stamp");
    };
    assert!(
        matches!(tracked.inner, ProtoStream::Reported(_)),
        "the layer lies under the tracked layer"
    );
    assert!(stream.next().await.is_none());

    drop((stream, guard));
    assert_eq!(
        *heard.lock().expect("the stage heard"),
        ["issued", "dispatched Single", "completed Ok 200"]
    );
}

#[tokio::test]
async fn the_layer_meets_a_first_item_the_tracked_layer_read_ahead_of_it() {
    use super::FirstItem;
    use crate::routers::common::placement::tests::heard_request;

    for (status, first, end_heard) in [
        ("13", FirstItem::Failure, "completed ServerError 500"),
        ("0", FirstItem::End, "completed Ok 200"),
    ] {
        let (heard, guard, end) = heard_request();
        let (stream, _server) = scripted_stream(Vec::new(), status).await;
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://d:30000").build());
        let mut stream = stream.tracked_decode_side(worker, None);
        assert_eq!(stream.first_response().await, first, "{status}");

        stream.report_through(end);
        let read = stream.next().await;
        assert_eq!(read.is_some(), status == "13", "{status}");
        drop((stream, guard));
        assert_eq!(
            *heard.lock().expect("the stage heard"),
            ["issued", "dispatched Single", end_heard],
            "{status}"
        );
    }
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "the layer is put before the stream is watched")]
fn the_layer_is_not_put_over_a_watch() {
    use super::FanoutStream;
    use crate::routers::common::placement::RequestEnd;

    let (client, _body) = sse_channel();
    let mut stream = ProtoStream::Fanout(FanoutStream::new(Vec::new()))
        .until_client_gone(&client, "req-watched");
    stream.put_report_layer(RequestEnd::default(), None);
}

#[tokio::test]
async fn a_client_that_stays_reads_the_stream_as_it_is() {
    let (mut stream, gate, _rx) = watched(
        vec![chunk(0, "a")],
        vec![chunk(0, "b"), complete(0, "stop")],
    )
    .await;
    assert!(matches!(stream.next().await, Some(Ok(_))));
    let (second, ()) = tokio::join!(stream.next(), async {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let _ = gate.send(());
    });
    assert!(
        matches!(second, Some(Ok(_))),
        "the gap inside the stream is waited out"
    );
    assert!(matches!(stream.next().await, Some(Ok(_))));
    assert!(stream.next().await.is_none(), "the end is the end");
}

#[test]
fn hold_keeps_guard_alive_through_every_layered_variant_until_end_or_abort_cleanup() {
    use std::{
        fmt,
        sync::{atomic::AtomicBool, Mutex},
    };

    use smg_grpc_client::{
        common_proto as common,
        vllm_engine::VllmEngineClient,
        vllm_proto::vllm_engine_server::{VllmEngine, VllmEngineServer},
        RequestDeadline,
    };
    use tokio::sync::{mpsc, watch, Notify};
    use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
    use tonic::{Request as TonicRequest, Response as TonicResponse, Status};
    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, SubscriberExt as _};

    use crate::routers::common::{placement::RequestEnd, sse::SseSender};

    struct AbortLogged {
        done: Arc<Notify>,
    }

    struct MsgMatches(bool);
    impl Visit for MsgMatches {
        fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
            if field.name() == "message"
                && format!("{value:?}").contains("Failed to send abort on drop for request ")
            {
                self.0 = true;
            }
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for AbortLogged {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
            let mut visit = MsgMatches(false);
            event.record(&mut visit);
            if visit.0 {
                self.done.notify_one();
            }
        }
    }

    #[derive(Clone)]
    struct GatedAbortEngine {
        entered: Arc<Notify>,
        abort_release: Arc<Mutex<watch::Receiver<bool>>>,
        eof_release: Arc<Mutex<watch::Receiver<bool>>>,
    }

    #[tonic::async_trait]
    impl VllmEngine for GatedAbortEngine {
        type GenerateStream = ReceiverStream<Result<vllm::GenerateResponse, Status>>;
        type GetTokenizerStream = ReceiverStream<Result<common::GetTokenizerChunk, Status>>;
        type SubscribeKvEventsStream = ReceiverStream<Result<common::KvEventBatch, Status>>;

        async fn generate(
            &self,
            request: TonicRequest<vllm::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            let hold = request.into_inner().request_id.starts_with("req-abort-");
            let (tx, rx) = mpsc::channel(4);
            let _ = tx.send(Ok(chunk(0, "a"))).await;
            if hold {
                let mut wait = self.eof_release.lock().expect("eof rx").clone();
                #[expect(clippy::disallowed_methods, reason = "test stream ends on release")]
                tokio::spawn(async move {
                    let _ = wait.wait_for(|&released| released).await;
                    drop(tx);
                });
            }
            Ok(TonicResponse::new(ReceiverStream::new(rx)))
        }
        async fn embed(
            &self,
            _: TonicRequest<vllm::EmbedRequest>,
        ) -> Result<TonicResponse<vllm::EmbedResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn health_check(
            &self,
            _: TonicRequest<vllm::HealthCheckRequest>,
        ) -> Result<TonicResponse<vllm::HealthCheckResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn abort(
            &self,
            _: TonicRequest<vllm::AbortRequest>,
        ) -> Result<TonicResponse<vllm::AbortResponse>, Status> {
            let mut wait = self.abort_release.lock().expect("abort rx").clone();
            self.entered.notify_one();
            let _ = wait.wait_for(|&released| released).await;
            // Return an error status so abort_within emits its client-side warn event strictly
            // after client.abort_for_drop(...).await has completed on the client.
            Err(Status::cancelled("test abort complete"))
        }
        async fn get_model_info(
            &self,
            _: TonicRequest<vllm::GetModelInfoRequest>,
        ) -> Result<TonicResponse<vllm::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn get_server_info(
            &self,
            _: TonicRequest<vllm::GetServerInfoRequest>,
        ) -> Result<TonicResponse<vllm::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn get_loads(
            &self,
            _: TonicRequest<vllm::GetLoadsRequest>,
        ) -> Result<TonicResponse<vllm::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    struct DropFlag(Arc<AtomicBool>, Arc<Notify>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
            self.1.notify_one();
        }
    }

    let client_abort_done = Arc::new(Notify::new());
    let sub = tracing_subscriber::registry().with(AbortLogged {
        done: Arc::clone(&client_abort_done),
    });
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");

    tracing::subscriber::with_default(sub, || {
        rt.block_on(async {
            let entered = Arc::new(Notify::new());
            let (_init_ab_tx, init_ab_rx) = watch::channel(false);
            let (_init_eof_tx, init_eof_rx) = watch::channel(false);
            let abort_slot = Arc::new(Mutex::new(init_ab_rx));
            let eof_slot = Arc::new(Mutex::new(init_eof_rx));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            let stub = GatedAbortEngine {
                entered: Arc::clone(&entered),
                abort_release: Arc::clone(&abort_slot),
                eof_release: Arc::clone(&eof_slot),
            };
            #[expect(clippy::disallowed_methods, reason = "test server aborted at end")]
            let server = tokio::spawn(async move {
                let _ = tonic::transport::Server::builder()
                    .add_service(VllmEngineServer::new(stub))
                    .serve_with_incoming(TcpListenerStream::new(listener))
                    .await;
            });
            let client = VllmEngineClient::connect(&format!("http://{addr}"))
                .await
                .expect("connect");
            let worker: Arc<dyn Worker> =
                Arc::new(BasicWorkerBuilder::new("http://w1:8000").build());

            let wrap = |kind: &str, base: ProtoStream, sse: &SseSender| match kind {
                "tracked" => {
                    let s = base.tracked(Arc::clone(&worker), 0, true);
                    assert!(matches!(s, ProtoStream::Tracked(_)));
                    s
                }
                "decode_side" => {
                    let mut prefill = PrefillCachedTokens::default();
                    prefill.note(&ProtoGenerateComplete::Vllm(Box::new(
                        vllm::GenerateComplete {
                            cached_tokens: 2,
                            ..Default::default()
                        },
                    )));
                    let s = base.decode_side(prefill);
                    assert!(matches!(s, ProtoStream::DecodeSide(_)));
                    s
                }
                "watched" => {
                    let s = base.until_client_gone(sse, "req-hold");
                    assert!(matches!(s, ProtoStream::Watched(_)));
                    s
                }
                "reported" => {
                    let mut s = base;
                    s.put_report_layer(RequestEnd::default(), None);
                    assert!(matches!(s, ProtoStream::Reported(_)));
                    s
                }
                "cooled" => {
                    let s = base.cool_on_disconnect(Arc::clone(&worker));
                    assert!(matches!(s, ProtoStream::Cooled(_)));
                    s
                }
                other => panic!("unexpected variant {other}"),
            };

            for kind in [
                "tracked",
                "decode_side",
                "ahead",
                "watched",
                "reported",
                "cooled",
            ] {
                // Completed stream keeps held alive until mark_completed() + drop.
                let (sse, _rx) = sse_channel();
                let req = vllm::GenerateRequest {
                    request_id: format!("req-ok-{kind}"),
                    ..Default::default()
                };
                let mut base = ProtoStream::Vllm(client.generate(req).await.expect("generate ok"));
                let mut stream = if kind == "ahead" {
                    assert!(base.first_item_ahead().await.is_some());
                    assert!(matches!(base, ProtoStream::Ahead(_)));
                    base
                } else {
                    wrap(kind, base, &sse)
                };
                let (dropped, done) = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
                stream.hold(Box::new(DropFlag(Arc::clone(&dropped), Arc::clone(&done))));
                assert!(
                    !dropped.load(Ordering::SeqCst),
                    "{kind}: hold must not drop guard immediately"
                );
                assert!(matches!(stream.next().await, Some(Ok(_))), "{kind}: chunk");
                assert!(stream.next().await.is_none(), "{kind}: eof");
                stream.mark_completed();
                assert!(
                    !dropped.load(Ordering::SeqCst),
                    "{kind}: guard must stay alive until stream drops"
                );
                drop(stream);
                assert!(
                    dropped.load(Ordering::SeqCst),
                    "{kind}: guard must drop once completed stream drops"
                );

                // Aborted stream keeps held alive through client-side abort completion AND drain.
                let (ab_tx, ab_rx) = watch::channel(false);
                let (eof_tx, eof_rx) = watch::channel(false);
                *abort_slot.lock().expect("abort rx") = ab_rx;
                *eof_slot.lock().expect("eof rx") = eof_rx;
                let (sse, _rx) = sse_channel();
                let req = vllm::GenerateRequest {
                    request_id: format!("req-abort-{kind}"),
                    ..Default::default()
                };
                let mut base =
                    ProtoStream::Vllm(client.generate(req).await.expect("generate abort"));
                let mut stream = if kind == "ahead" {
                    assert!(base.first_item_ahead().await.is_some());
                    assert!(matches!(base, ProtoStream::Ahead(_)));
                    base
                } else {
                    wrap(kind, base, &sse)
                };
                let (dropped, done) = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
                stream.hold(Box::new(DropFlag(Arc::clone(&dropped), Arc::clone(&done))));
                assert!(
                    !dropped.load(Ordering::SeqCst),
                    "{kind}: hold must not drop guard immediately before abort"
                );
                drop(stream);
                tokio::time::timeout(Duration::from_secs(5), entered.notified())
                    .await
                    .unwrap_or_else(|_| panic!("{kind}: abort RPC started"));
                assert!(
                    !dropped.load(Ordering::SeqCst),
                    "{kind}: guard must survive while detached abort RPC is running"
                );
                let _ = ab_tx.send(true);
                tokio::time::timeout(Duration::from_secs(5), client_abort_done.notified())
                    .await
                    .unwrap_or_else(|_| panic!("{kind}: client-side abort RPC finished"));
                tokio::task::yield_now().await;
                assert!(
                    !dropped.load(Ordering::SeqCst),
                    "{kind}: guard must survive after client-side abort RPC finishes until drain ends"
                );
                let _ = eof_tx.send(true);
                tokio::time::timeout(Duration::from_secs(5), done.notified())
                    .await
                    .unwrap_or_else(|_| panic!("{kind}: guard dropped after drain finished"));
                assert!(dropped.load(Ordering::SeqCst), "{kind}: released");
            }

            // Deadline expiry in poll_next triggers release() while the stream is still alive,
            // moving the guard into the cleanup task through client-side abort completion and drain.
            let (ab_tx, ab_rx) = watch::channel(false);
            let (eof_tx, eof_rx) = watch::channel(false);
            *abort_slot.lock().expect("abort rx") = ab_rx;
            *eof_slot.lock().expect("eof rx") = eof_rx;
            let req = vllm::GenerateRequest {
                request_id: "req-abort-deadline".to_owned(),
                ..Default::default()
            };
            let mut stream =
                ProtoStream::Vllm(client.generate(req).await.expect("generate deadline"));
            let (dropped, done) = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
            stream.hold(Box::new(DropFlag(Arc::clone(&dropped), Arc::clone(&done))));
            stream.apply_deadline(RequestDeadline::after(Duration::from_millis(1)));
            tokio::time::sleep(Duration::from_millis(10)).await;
            let item = stream.next().await;
            assert!(
                matches!(item, Some(Err(ref s)) if s.code() == tonic::Code::DeadlineExceeded),
                "expired deadline in poll_next must yield DeadlineExceeded"
            );
            tokio::time::timeout(Duration::from_secs(5), entered.notified())
                .await
                .expect("deadline-triggered abort RPC started while stream still alive");
            assert!(
                !dropped.load(Ordering::SeqCst),
                "guard must move into deadline cleanup task while stream is alive"
            );
            drop(stream);
            let _ = ab_tx.send(true);
            tokio::time::timeout(Duration::from_secs(5), client_abort_done.notified())
                .await
                .expect("deadline client-side abort RPC finished");
            tokio::task::yield_now().await;
            assert!(
                !dropped.load(Ordering::SeqCst),
                "guard must survive past stream drop and client-side abort RPC until drain closes"
            );
            let _ = eof_tx.send(true);
            tokio::time::timeout(Duration::from_secs(5), done.notified())
                .await
                .expect("guard dropped after deadline cleanup drain finished");
            assert!(dropped.load(Ordering::SeqCst));

            server.abort();
        });
    });
}

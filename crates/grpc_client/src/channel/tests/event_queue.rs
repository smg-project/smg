use std::{
    net::SocketAddr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Mutex,
    },
    time::Duration,
};

use smg_worker::worker::{EngineDial, TransportState};
use tokio::sync::{oneshot, Notify};

use super::{
    super::{connection::test_hosts::HostOverride, TransportNotice, INSTANCE_ID_METADATA_KEY},
    *,
};

type LiveCell = Arc<Mutex<Option<(Channel, Arc<End>)>>>;

async fn start_instance_peer(
    instance_id: &'static str,
    hold_first_health: Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>,
) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let gate = Arc::new(Mutex::new(hold_first_health));
    #[expect(clippy::disallowed_methods, reason = "test-only instance peer")]
    let task = tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let gate = Arc::clone(&gate);
            #[expect(clippy::disallowed_methods, reason = "test-only peer conn")]
            tokio::spawn(async move {
                let Ok(mut conn) = h2::server::handshake(stream).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = conn.accept().await {
                    let is_health = req.uri().path() == "/grpc.health.v1.Health/Check";
                    let gate = Arc::clone(&gate);
                    #[expect(clippy::disallowed_methods, reason = "test-only stream")]
                    tokio::spawn(async move {
                        if is_health {
                            let held = gate.lock().expect("gate").take();
                            if let Some((entered_tx, release_rx)) = held {
                                let _ = entered_tx.send(());
                                let _ = release_rx.await;
                            }
                        }
                        let mut reply = http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc");
                        if is_health {
                            reply = reply.header(INSTANCE_ID_METADATA_KEY, instance_id);
                        }
                        let Ok(mut send) =
                            respond.send_response(reply.body(()).expect("reply"), false)
                        else {
                            return;
                        };
                        let _ = send.send_data(Bytes::from_static(&[0; 5]), false);
                        let mut trailers = http::HeaderMap::new();
                        trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                        let _ = send.send_trailers(trailers);
                    });
                }
            });
        }
    });
    (addr, task)
}

#[test]
fn reentrant_transport_hook_does_not_deadlock_on_nested_notify() {
    let (done_tx, done_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current-thread runtime");
        rt.block_on(async {
            let cell: Arc<Mutex<Option<Channel>>> = Arc::new(Mutex::new(None));
            let depth = Arc::new(AtomicUsize::new(0));
            let deepest = Arc::new(AtomicUsize::new(0));
            let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
            let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
                let cell = Arc::clone(&cell);
                let depth = Arc::clone(&depth);
                let deepest = Arc::clone(&deepest);
                let events = Arc::clone(&events);
                move |state| {
                    let nested = depth.fetch_add(1, Ordering::AcqRel) + 1;
                    deepest.fetch_max(nested, Ordering::AcqRel);
                    let mut log = events.lock().expect("events");
                    let first = log.is_empty();
                    log.push(state);
                    drop(log);
                    if first && state == TransportState::Failed {
                        if let Some(ch) = cell.lock().expect("cell").clone() {
                            ch.shared.notify(TransportNotice::DialFailed);
                        }
                    }
                    depth.fetch_sub(1, Ordering::AcqRel);
                }
            })));
            let refused = testing::refused_endpoint();
            let mut ch = Channel::unconnected_with(&refused.url, DEFAULT_CONNECT_TIMEOUT, &dial)
                .expect("channel");
            *cell.lock().expect("cell") = Some(ch.clone());
            let _ = call(&mut ch, request("/health", tonic::body::Body::empty())).await;
            assert_eq!(
                *events.lock().expect("events"),
                [TransportState::Failed, TransportState::Failed]
            );
            assert_eq!(
                deepest.load(Ordering::Acquire),
                1,
                "nested notification waits for the outer hook to return"
            );
            *cell.lock().expect("cell") = None;

            // Reentrant hook queueing two distinct events delivers them strictly in FIFO order.
            let peer = OkPeer::start("127.0.0.1:0").await;
            let live_cell: LiveCell = Arc::new(Mutex::new(None));
            let live_depth = Arc::new(AtomicUsize::new(0));
            let live_deepest = Arc::new(AtomicUsize::new(0));
            let live_events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
            let live_dial = EngineDial::default().with_transport_hook(Some(Arc::new({
                let live_cell = Arc::clone(&live_cell);
                let live_depth = Arc::clone(&live_depth);
                let live_deepest = Arc::clone(&live_deepest);
                let live_events = Arc::clone(&live_events);
                move |state| {
                    let nested = live_depth.fetch_add(1, Ordering::AcqRel) + 1;
                    live_deepest.fetch_max(nested, Ordering::AcqRel);
                    let mut log = live_events.lock().expect("events");
                    let first = log.is_empty();
                    log.push(state);
                    drop(log);
                    if first {
                        if let Some((ch, end)) = live_cell.lock().expect("cell").clone() {
                            ch.shared.notify(TransportNotice::ConnectionConfirmed {
                                end: &end,
                                epoch: 2,
                            });
                            ch.shared.notify(TransportNotice::ConnectionFailed(&end));
                        }
                    }
                    live_depth.fetch_sub(1, Ordering::AcqRel);
                }
            })));
            let live_ch =
                super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &live_dial)
                    .await
                    .expect("connect");
            let live_end = Arc::clone(&live_ch.shared.live().expect("live").end);
            *live_cell.lock().expect("cell") = Some((live_ch.clone(), live_end));
            live_ch.shared.notify(TransportNotice::DialFailed);
            assert_eq!(
                *live_events.lock().expect("events"),
                [
                    TransportState::Failed,
                    TransportState::Connected,
                    TransportState::Failed,
                ],
                "reentrant notifications must drain in FIFO decision order"
            );
            assert_eq!(live_deepest.load(Ordering::Acquire), 1);
            *live_cell.lock().expect("cell") = None;
            drop(live_ch);
            peer.stop().await;
        });
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("reentrant transport hook must not deadlock");
    worker.join().expect("worker finished");
}

#[tokio::test]
async fn fresh_rpc_reconfirms_connected_after_failed_dial_while_stale_rpc_cannot() {
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let peer = OkPeer::start("127.0.0.1:0").await;
    let mut ch = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("initial connect");
    let end = Arc::clone(&ch.shared.live().expect("live connection").end);
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 0);

    // RPC 1 starts in epoch 0; hold its response body unread across a failed dial.
    let stale_resp = call(&mut ch, request("/s/m1", tonic::body::Body::empty()))
        .await
        .expect("rpc 1 head");
    assert!(events.lock().expect("events").is_empty());

    ch.shared.notify(TransportNotice::DialFailed);
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 2);

    drain_recv_body(stale_resp.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed],
        "stale RPC started before Failed must not confirm Connected"
    );
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 2);

    let fresh_resp = call(&mut ch, request("/s/m2", tonic::body::Body::empty()))
        .await
        .expect("rpc 2 head");
    drain_recv_body(fresh_resp.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed, TransportState::Connected],
        "fresh RPC after Failed must re-confirm Connected"
    );
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 3);

    // A second RPC in the confirmed odd epoch must not emit a duplicate Connected.
    let repeat_resp = call(&mut ch, request("/s/m3", tonic::body::Body::empty()))
        .await
        .expect("rpc 3 head");
    assert!(repeat_resp.body().confirm.is_none());
    drain_recv_body(repeat_resp.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Failed, TransportState::Connected]
    );
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 3);

    // Another failed dial advances 3 -> 4 (even), allowing confirmation again (4 -> 5).
    ch.shared.notify(TransportNotice::DialFailed);
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 4);
    let again_resp = call(&mut ch, request("/s/m4", tonic::body::Body::empty()))
        .await
        .expect("rpc 4 head");
    drain_recv_body(again_resp.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [
            TransportState::Failed,
            TransportState::Connected,
            TransportState::Failed,
            TransportState::Connected,
        ]
    );
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 5);

    drop(ch);
    peer.stop().await;
}

#[tokio::test]
async fn refused_redial_then_recovered_redial_confirms_connected_on_new_connection() {
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let event_notify = Arc::new(Notify::new());
    let notify_hook = Arc::clone(&event_notify);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
        notify_hook.notify_waiters();
    })));
    let peer1 = OkPeer::start("127.0.0.1:0").await;
    let peer2 = OkPeer::start("127.0.0.1:0").await;
    let parse_addr = |u: &str| -> SocketAddr {
        u.split_once("://")
            .expect("url scheme")
            .1
            .parse()
            .expect("socket addr")
    };
    let addr1 = parse_addr(&peer1.url);
    let addr2 = parse_addr(&peer2.url);
    let refused = testing::refused_endpoint();
    let refused_addr = parse_addr(&refused.url);
    let host = "recover-redial-event-queue.invalid";
    let override_host = HostOverride::bind(host, vec![addr1]);
    let url = format!("http://{host}:{}", addr1.port());

    let mut ch = super::super::connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("initial connect");
    let resp1 = call(&mut ch, request("/s/m1", tonic::body::Body::empty()))
        .await
        .expect("rpc 1");
    drain_recv_body(resp1.into_body()).await;
    assert_eq!(*events.lock().expect("events"), [TransportState::Connected]);

    // Stop peer 1 and point DNS to a refused port -> driver reports Failed, redial fails.
    override_host.set(vec![refused_addr]);
    let failed_seen = event_notify.notified();
    tokio::pin!(failed_seen);
    failed_seen.as_mut().enable();
    peer1.stop().await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while events.lock().expect("events").len() < 2 {
            failed_seen.as_mut().await;
            failed_seen.set(event_notify.notified());
            failed_seen.as_mut().enable();
        }
    })
    .await
    .expect("driver exit reports Failed");
    assert_eq!(
        *events.lock().expect("events"),
        [TransportState::Connected, TransportState::Failed]
    );
    assert!(
        call(&mut ch, request("/s/m2", tonic::body::Body::empty()))
            .await
            .is_err(),
        "redial to refused port fails"
    );

    // Point DNS to peer 2 -> redial succeeds and confirms Connected on the fresh End.
    override_host.set(vec![addr2]);
    let resp3 = call(&mut ch, request("/s/m3", tonic::body::Body::empty()))
        .await
        .expect("rpc 3 redials peer 2");
    drain_recv_body(resp3.into_body()).await;
    assert_eq!(
        *events.lock().expect("events"),
        [
            TransportState::Connected,
            TransportState::Failed,
            TransportState::Failed,
            TransportState::Connected,
        ]
    );

    drop(ch);
    peer2.stop().await;
}

#[test]
fn confirm_epoch_transitions_keep_even_unconfirmed_and_odd_confirmed() {
    let end = End::default();
    assert_eq!(end.unconfirmed_epoch(), Some(0));
    assert!(end.is_at_epoch(0));
    assert!(!end.is_at_epoch(2));

    // Even -> next even (0 -> 2).
    end.advance_unconfirmed_epoch();
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 2);
    assert_eq!(end.unconfirmed_epoch(), Some(2));
    assert!(!end.try_confirm(0));
    assert!(end.try_confirm(2));
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 3);
    assert_eq!(end.unconfirmed_epoch(), None);
    assert!(!end.try_confirm(2));
    assert!(!end.try_confirm(3));

    // Odd -> next even (3 -> 4), and even -> next even (4 -> 6).
    end.advance_unconfirmed_epoch();
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 4);
    assert_eq!(end.unconfirmed_epoch(), Some(4));
    end.advance_unconfirmed_epoch();
    assert_eq!(end.confirm_gen.load(Ordering::Acquire), 6);
    assert_eq!(end.unconfirmed_epoch(), Some(6));

    // Confirmed 1 -> next even 2.
    let end2 = End::default();
    assert!(end2.try_confirm(0));
    assert_eq!(end2.confirm_gen.load(Ordering::Acquire), 1);
    end2.advance_unconfirmed_epoch();
    assert_eq!(end2.confirm_gen.load(Ordering::Acquire), 2);

    // Concurrent RMW advances never lose an increment.
    let shared_end = Arc::new(End::default());
    let mut handles = Vec::new();
    for _ in 0..4 {
        let e = Arc::clone(&shared_end);
        handles.push(std::thread::spawn(move || {
            for _ in 0..250 {
                e.advance_unconfirmed_epoch();
            }
        }));
    }
    for handle in handles {
        handle.join().expect("thread joined");
    }
    assert_eq!(shared_end.confirm_gen.load(Ordering::Acquire), 2000);
}

#[tokio::test]
async fn exchange_drops_confirm_token_when_epoch_advanced_before_headers() {
    let (accepted_tx, accepted_rx) = oneshot::channel::<()>();
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let (close_tx, close_rx) = oneshot::channel::<()>();
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    #[expect(clippy::disallowed_methods, reason = "test-only gated response peer")]
    let server = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        if let Some(Ok((_req, mut respond))) = h2.accept().await {
            let _ = accepted_tx.send(());
            let _ = release_rx.await;
            let reply = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("reply");
            let mut send = respond.send_response(reply, false).expect("headers");
            send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                .expect("data");
            let mut trailers = http::HeaderMap::new();
            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
            send.send_trailers(trailers).expect("trailers");
            tokio::select! {
                _ = close_rx => {}
                _ = h2.accept() => {}
            }
            h2.graceful_shutdown();
            let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
        }
    });

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let ch = super::super::connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("connect");

    let mut ch_call = ch.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only in-flight RPC")]
    let rpc = tokio::spawn(async move {
        call(&mut ch_call, request("/s/m", tonic::body::Body::empty())).await
    });
    accepted_rx.await.expect("request arrived at peer");

    // Advance epoch before response headers are sent.
    ch.shared.notify(TransportNotice::DialFailed);
    let _ = release_tx.send(());

    let resp = rpc.await.expect("join").expect("response head");
    assert!(
        resp.body().confirm.is_none(),
        "exchange must discard confirm token whose epoch was superseded before headers"
    );
    drain_recv_body(resp.into_body()).await;
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);

    let _ = close_tx.send(());
    drop(ch);
    let _ = server.await;
}

#[test]
fn panic_inside_transport_hook_drains_queued_events_before_resuming_panic() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
            let events = Arc::clone(&events);
            let release_rx = Arc::clone(&release_rx);
            move |state| {
                let mut log = events.lock().expect("events");
                let index = log.len();
                log.push(state);
                drop(log);
                if index == 0 {
                    let _ = entered_tx.send(());
                    let _ = release_rx
                        .lock()
                        .expect("release")
                        .recv_timeout(Duration::from_secs(5));
                }
                assert!(index != 0, "simulated hook panic");
            }
        })));
        let peer = OkPeer::start("127.0.0.1:0").await;
        let ch = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
            .await
            .expect("connect");
        let end = Arc::clone(&ch.shared.live().expect("live").end);

        // Thread 1 enters hook(Failed) and will panic once released.
        let shared_t1 = Arc::clone(&ch.shared);
        let t1 = std::thread::spawn(move || {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                shared_t1.notify(TransportNotice::DialFailed);
            }))
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("t1 entered hook");

        // While t1 is inside the hook, t2 queues Connected (epoch 2) and t3 queues
        // ConnectionFailed (setting failed_reported = true so no duplicate can re-trigger drain).
        let shared_t2 = Arc::clone(&ch.shared);
        let end_t2 = Arc::clone(&end);
        let t2 = std::thread::spawn(move || {
            shared_t2.notify(TransportNotice::ConnectionConfirmed {
                end: &end_t2,
                epoch: 2,
            });
        });
        t2.join().expect("t2 joined");

        let shared_t3 = Arc::clone(&ch.shared);
        let end_t3 = Arc::clone(&end);
        let t3 = std::thread::spawn(move || {
            shared_t3.notify(TransportNotice::ConnectionFailed(&end_t3));
        });
        t3.join().expect("t3 joined");

        drop(release_tx);
        let panicked = t1.join().expect("t1 joined");
        assert!(panicked.is_err(), "original hook panic must be resumed");
        assert_eq!(
            *events.lock().expect("events"),
            [
                TransportState::Failed,
                TransportState::Connected,
                TransportState::Failed,
            ],
            "queued notifications must drain in FIFO order before resuming the panic, without needing a later trigger"
        );

        // Subsequent notifications still work after the panic.
        ch.shared.notify(TransportNotice::DialFailed);
        assert_eq!(events.lock().expect("events").len(), 4);

        drop(ch);
        peer.stop().await;
    });
}

#[test]
fn concurrent_notifications_deliver_in_fifo_order_without_blocking_other_threads() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let depth = Arc::new(AtomicUsize::new(0));
        let deepest = Arc::new(AtomicUsize::new(0));
        let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
            let depth = Arc::clone(&depth);
            let deepest = Arc::clone(&deepest);
            let events = Arc::clone(&events);
            let release_rx = Arc::clone(&release_rx);
            move |state| {
                let nested = depth.fetch_add(1, Ordering::AcqRel) + 1;
                deepest.fetch_max(nested, Ordering::AcqRel);
                let mut log = events.lock().expect("events");
                let first = log.is_empty();
                log.push(state);
                drop(log);
                if first {
                    let _ = entered_tx.send(());
                    let _ = release_rx
                        .lock()
                        .expect("release")
                        .recv_timeout(Duration::from_secs(5));
                }
                depth.fetch_sub(1, Ordering::AcqRel);
            }
        })));
        let peer = OkPeer::start("127.0.0.1:0").await;
        let ch = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
            .await
            .expect("connect");
        let end = Arc::clone(&ch.shared.live().expect("live").end);

        let shared_t1 = Arc::clone(&ch.shared);
        let t1 = std::thread::spawn(move || {
            shared_t1.notify(TransportNotice::DialFailed);
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("t1 entered hook");

        // While t1 holds the hook, t2 queues Connected (epoch 2 -> 3) and then t3 queues Failed
        // on the same connection; both must return without blocking on t1, and t1 must deliver
        // [Connected, Failed] in FIFO order rather than LIFO [Failed, Connected].
        let (t2_done_tx, t2_done_rx) = mpsc::channel::<()>();
        let shared_t2 = Arc::clone(&ch.shared);
        let end_t2 = Arc::clone(&end);
        let t2 = std::thread::spawn(move || {
            shared_t2.notify(TransportNotice::ConnectionConfirmed {
                end: &end_t2,
                epoch: 2,
            });
            let _ = t2_done_tx.send(());
        });
        t2_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("t2 must queue Connected and return without waiting on t1's hook");
        t2.join().expect("t2 joined");

        let (t3_done_tx, t3_done_rx) = mpsc::channel::<()>();
        let shared_t3 = Arc::clone(&ch.shared);
        let end_t3 = Arc::clone(&end);
        let t3 = std::thread::spawn(move || {
            shared_t3.notify(TransportNotice::ConnectionFailed(&end_t3));
            let _ = t3_done_tx.send(());
        });
        t3_done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("t3 must queue Failed and return without waiting on t1's hook");
        t3.join().expect("t3 joined");

        drop(release_tx);
        t1.join().expect("t1 joined");

        assert_eq!(
            *events.lock().expect("events"),
            [
                TransportState::Failed,
                TransportState::Connected,
                TransportState::Failed,
            ],
            "queued concurrent notifications must drain in FIFO decision order"
        );
        assert_eq!(deepest.load(Ordering::Acquire), 1);

        drop(ch);
        peer.stop().await;
    });
}

#[test]
fn queued_failed_dial_superseded_by_newer_live_connection_is_dropped() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let peer = OkPeer::start("127.0.0.1:0").await;

        // Case A: L1 is live, hook is held on L1's ConnectionFailed, a failed redial queues
        // Failed stamped with L1, then L2 replaces live before the drain turn releases ->
        // the superseded Failed is dropped and never marks L2 failed.
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
            let events = Arc::clone(&events);
            let release_rx = Arc::clone(&release_rx);
            move |state| {
                let mut log = events.lock().expect("events");
                let first = log.is_empty();
                log.push(state);
                drop(log);
                if first {
                    let _ = entered_tx.send(());
                    let _ = release_rx
                        .lock()
                        .expect("release")
                        .recv_timeout(Duration::from_secs(5));
                }
            }
        })));
        let ch = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
            .await
            .expect("connect L1");
        let l1_end = Arc::clone(&ch.shared.live().expect("L1").end);

        let shared_t1 = Arc::clone(&ch.shared);
        let l1_for_t1 = Arc::clone(&l1_end);
        let t1 = std::thread::spawn(move || {
            shared_t1.notify(TransportNotice::ConnectionFailed(&l1_for_t1));
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("t1 entered hook");

        // Queue a failed redial stamped against L1 while t1 holds the hook.
        ch.shared.notify(TransportNotice::DialFailed);
        // Publish a fresh live connection L2 before t1 drains the queued DialFailed.
        ch.shared.dial().await.expect("dial L2");
        let l2_end = Arc::clone(&ch.shared.live().expect("L2").end);
        assert!(!Arc::ptr_eq(&l1_end, &l2_end));

        drop(release_tx);
        t1.join().expect("t1 joined");
        assert_eq!(
            *events.lock().expect("events"),
            [TransportState::Failed],
            "queued DialFailed stamped for L1 must be dropped once L2 is live"
        );
        drop(ch);

        // Case B: no live connection yet (`for_live == None`); while the hook is held on the first
        // DialFailed, a second DialFailed is queued, then a healthy connection becomes live ->
        // the queued second DialFailed is dropped.
        let (entered2_tx, entered2_rx) = mpsc::channel::<()>();
        let (release2_tx, release2_rx) = mpsc::channel::<()>();
        let release2_rx = Arc::new(Mutex::new(release2_rx));
        let events2 = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let dial2 = EngineDial::default().with_transport_hook(Some(Arc::new({
            let events = Arc::clone(&events2);
            let release_rx = Arc::clone(&release2_rx);
            move |state| {
                let mut log = events.lock().expect("events");
                let first = log.is_empty();
                log.push(state);
                drop(log);
                if first {
                    let _ = entered2_tx.send(());
                    let _ = release_rx
                        .lock()
                        .expect("release")
                        .recv_timeout(Duration::from_secs(5));
                }
            }
        })));
        let ch2 = Channel::unconnected_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial2)
            .expect("unconnected channel");
        let shared2_t1 = Arc::clone(&ch2.shared);
        let t2 = std::thread::spawn(move || {
            shared2_t1.notify(TransportNotice::DialFailed);
        });
        entered2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("t2 entered hook");

        ch2.shared.notify(TransportNotice::DialFailed);
        ch2.shared.dial().await.expect("connect healthy live");

        drop(release2_tx);
        t2.join().expect("t2 joined");
        assert_eq!(
            *events2.lock().expect("events"),
            [TransportState::Failed],
            "queued DialFailed with for_live=None must be dropped once a live connection exists"
        );
        drop(ch2);
        peer.stop().await;
    });
}

#[tokio::test]
async fn notify_ignores_duplicate_stale_closed_and_failed_connection_notices() {
    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let peer = OkPeer::start("127.0.0.1:0").await;
    let ch = super::super::connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("connect");
    let live_end = Arc::clone(&ch.shared.live().expect("live").end);
    let foreign_end = Arc::new(End::default());

    // Foreign End notices are ignored.
    ch.shared
        .notify(TransportNotice::ConnectionFailed(&foreign_end));
    ch.shared.notify(TransportNotice::ConnectionConfirmed {
        end: &foreign_end,
        epoch: 0,
    });
    assert!(events.lock().expect("events").is_empty());

    // Closed live End (before failed_reported is set) cannot confirm Connected.
    live_end.closed.store(true, Ordering::Release);
    ch.shared.notify(TransportNotice::ConnectionConfirmed {
        end: &live_end,
        epoch: 0,
    });
    assert!(events.lock().expect("events").is_empty());
    live_end.closed.store(false, Ordering::Release);

    // Live ConnectionFailed fires once; duplicate is ignored, and Connected is blocked even while
    // closed is false.
    ch.shared
        .notify(TransportNotice::ConnectionFailed(&live_end));
    ch.shared
        .notify(TransportNotice::ConnectionFailed(&live_end));
    ch.shared.notify(TransportNotice::ConnectionConfirmed {
        end: &live_end,
        epoch: 0,
    });
    assert_eq!(*events.lock().expect("events"), [TransportState::Failed]);

    drop(ch);
    peer.stop().await;
}

#[test]
fn probe_instance_id_does_not_block_on_held_transport_hook_or_touch_confirm_epoch() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("rt");
    rt.block_on(async {
        let (addr, peer_task) = start_instance_peer("inst-alpha", None).await;
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
        let dial = EngineDial::default().with_transport_hook(Some(Arc::new({
            let events = Arc::clone(&events);
            let release_rx = Arc::clone(&release_rx);
            move |state| {
                let mut log = events.lock().expect("events");
                let first = log.is_empty();
                log.push(state);
                drop(log);
                if first {
                    let _ = entered_tx.send(());
                    let _ = release_rx
                        .lock()
                        .expect("release")
                        .recv_timeout(Duration::from_secs(5));
                }
            }
        })));
        let url = format!("http://{addr}");
        let mut ch = super::super::connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
            .await
            .expect("connect");
        let end = Arc::clone(&ch.shared.live().expect("live").end);

        // Hold the transport hook turn on a separate thread (moves confirm_gen 0 -> 2).
        let shared_t1 = Arc::clone(&ch.shared);
        let t1 = std::thread::spawn(move || {
            shared_t1.notify(TransportNotice::DialFailed);
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("hook turn held");

        // Probe must succeed immediately without touching notify_lock, events, or confirm_gen.
        let probed = tokio::time::timeout(Duration::from_secs(2), ch.probe_instance_id())
            .await
            .expect("probe must not block on held transport hook")
            .expect("probe succeeds");
        assert_eq!(probed.as_deref(), Some("inst-alpha"));
        assert_eq!(
            end.confirm_gen.load(Ordering::Acquire),
            2,
            "probe must not advance or confirm End::confirm_gen"
        );

        drop(release_tx);
        t1.join().expect("t1 joined");
        assert_eq!(
            *events.lock().expect("events"),
            [TransportState::Failed],
            "probe must not emit Connected or Failed on the parent channel's hook"
        );

        // A business RPC still confirms Connected (2 -> 3).
        let resp = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
            .await
            .expect("rpc");
        drain_recv_body(resp.into_body()).await;
        assert_eq!(end.confirm_gen.load(Ordering::Acquire), 3);
        assert_eq!(
            *events.lock().expect("events"),
            [TransportState::Failed, TransportState::Connected]
        );

        drop(ch);
        peer_task.abort();
    });
}

#[tokio::test]
async fn probe_instance_id_stays_pinned_across_reconnect_and_new_probe_sees_new_instance() {
    let (probe_entered_tx, probe_entered_rx) = oneshot::channel::<()>();
    let (probe_release_tx, probe_release_rx) = oneshot::channel::<()>();
    let (addr1, task1) =
        start_instance_peer("inst-one", Some((probe_entered_tx, probe_release_rx))).await;
    let (addr2, task2) = start_instance_peer("inst-two", None).await;
    let host = "probe-reconnect-epoch.invalid";
    let override_host = HostOverride::bind(host, vec![addr1]);
    let url = format!("http://{host}:{}", addr1.port());

    let events = Arc::new(Mutex::new(Vec::<TransportState>::new()));
    let seen = Arc::clone(&events);
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        seen.lock().expect("events").push(state);
    })));
    let mut ch = super::super::connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("connect peer 1");

    // Start an in-flight probe on conn 1, held on peer 1.
    let ch_for_probe = ch.clone();
    #[expect(clippy::disallowed_methods, reason = "test-only in-flight probe")]
    let in_flight = tokio::spawn(async move { ch_for_probe.probe_instance_id().await });
    probe_entered_rx.await.expect("probe reached peer 1");

    // Reconnect the channel to peer 2 while the first probe is still in flight on conn 1.
    override_host.set(vec![addr2]);
    ch.shared.dial().await.expect("reconnect peer 2");
    let conn2_end = Arc::clone(&ch.shared.live().expect("conn 2").end);
    assert_eq!(conn2_end.confirm_gen.load(Ordering::Acquire), 0);

    // Release peer 1: the in-flight probe stayed pinned to conn 1 and reads inst-one.
    let _ = probe_release_tx.send(());
    assert_eq!(
        in_flight
            .await
            .expect("join")
            .expect("probe 1 ok")
            .as_deref(),
        Some("inst-one")
    );

    // A fresh probe after reconnect reads inst-two on conn 2 and leaves conn 2 unconfirmed.
    assert_eq!(
        ch.probe_instance_id().await.expect("probe 2 ok").as_deref(),
        Some("inst-two")
    );
    assert_eq!(conn2_end.confirm_gen.load(Ordering::Acquire), 0);
    assert!(events.lock().expect("events").is_empty());

    // A business RPC on conn 2 confirms Connected (0 -> 1).
    let resp = call(&mut ch, request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("business rpc on conn 2");
    drain_recv_body(resp.into_body()).await;
    assert_eq!(conn2_end.confirm_gen.load(Ordering::Acquire), 1);
    assert_eq!(*events.lock().expect("events"), [TransportState::Connected]);

    drop(ch);
    task1.abort();
    task2.abort();
}

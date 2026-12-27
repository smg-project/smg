use std::{
    collections::VecDeque,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use smg_worker::worker::{EngineDial, GrpcSendPolicy};
use tokio::{net::TcpListener, sync::Notify};
use tonic::{
    body::Body,
    codegen::{http, Bytes},
    Code,
};

use super::{call, request, Channel, DEFAULT_CONNECT_TIMEOUT};
use crate::{
    channel::{
        connect_channel, connect_channel_with,
        connection::{self, test_hosts::HostOverride},
        is_transport_failure, policy_refusal, INSTANCE_ID_METADATA_KEY, MAX_PROBE_BODY_BYTES,
    },
    RequestDeadline,
};

#[derive(Clone)]
enum HealthReply {
    Ok(Option<&'static str>),
    HeaderStatus(u16, Option<&'static str>, Option<&'static str>),
    BodyAndTrailers {
        http_status: u16,
        body_len: usize,
        trailer_grpc_status: Option<&'static str>,
        instance_id: Option<&'static str>,
    },
    Hang,
    HangAfterHeaders,
}

async fn send_health_reply(
    mut respond: h2::server::SendResponse<Bytes>,
    reply: HealthReply,
    hold: Arc<Notify>,
) {
    match reply {
        HealthReply::Ok(id) => {
            let mut builder = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc");
            if let Some(id) = id {
                builder = builder.header(INSTANCE_ID_METADATA_KEY, id);
            }
            let Ok(mut send) = respond.send_response(builder.body(()).expect("head"), false) else {
                return;
            };
            let _ = send.send_data(Bytes::from_static(&[0; 5]), false);
            let mut trailers = http::HeaderMap::new();
            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
            let _ = send.send_trailers(trailers);
        }
        HealthReply::HeaderStatus(status, grpc_status, id) => {
            let mut builder = http::Response::builder().status(status);
            if let Some(code) = grpc_status {
                builder = builder
                    .header("content-type", "application/grpc")
                    .header("grpc-status", code);
            }
            if let Some(id) = id {
                builder = builder.header(INSTANCE_ID_METADATA_KEY, id);
            }
            let _ = respond.send_response(builder.body(()).expect("head"), true);
        }
        HealthReply::BodyAndTrailers {
            http_status,
            body_len,
            trailer_grpc_status,
            instance_id,
        } => {
            let mut builder = http::Response::builder().status(http_status);
            if let Some(id) = instance_id {
                builder = builder.header(INSTANCE_ID_METADATA_KEY, id);
            }
            let Ok(mut send) = respond.send_response(builder.body(()).expect("head"), false) else {
                return;
            };
            let mut remaining = body_len;
            while remaining > 0 {
                let take = remaining.min(16 * 1024);
                remaining -= take;
                let eos = remaining == 0 && trailer_grpc_status.is_none();
                send.reserve_capacity(take);
                if send.send_data(Bytes::from(vec![b'x'; take]), eos).is_err() {
                    return;
                }
            }
            if let Some(code) = trailer_grpc_status {
                let mut trailers = http::HeaderMap::new();
                trailers.insert("grpc-status", http::HeaderValue::from_static(code));
                let _ = send.send_trailers(trailers);
            }
        }
        HealthReply::Hang => {
            hold.notified().await;
            drop(respond);
        }
        HealthReply::HangAfterHeaders => {
            let reply = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("head");
            let Ok(send) = respond.send_response(reply, false) else {
                return;
            };
            hold.notified().await;
            drop(send);
        }
    }
}

struct IdPeer {
    addr: SocketAddr,
    conns: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
    closed: Arc<AtomicBool>,
    close: Arc<Notify>,
}

impl IdPeer {
    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.close.notify_waiters();
    }
}

async fn wait_closed(closed: &AtomicBool, close: &Notify) {
    let notified = close.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    if !closed.load(Ordering::Acquire) {
        notified.await;
    }
}

async fn spawn_id_peer(id: &'static str) -> IdPeer {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let conns = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let closed = Arc::new(AtomicBool::new(false));
    let close = Arc::new(Notify::new());
    let (conns_s, calls_s, closed_s, close_s) = (
        Arc::clone(&conns),
        Arc::clone(&calls),
        Arc::clone(&closed),
        Arc::clone(&close),
    );
    #[expect(clippy::disallowed_methods, reason = "test peer listener")]
    tokio::spawn(async move {
        loop {
            let accept = tokio::select! {
                res = listener.accept() => res,
                () = wait_closed(&closed_s, &close_s) => break,
            };
            let Ok((io, _)) = accept else {
                break;
            };
            conns_s.fetch_add(1, Ordering::SeqCst);
            let (calls_s, closed_c, close_c) = (
                Arc::clone(&calls_s),
                Arc::clone(&closed_s),
                Arc::clone(&close_s),
            );
            #[expect(clippy::disallowed_methods, reason = "test peer connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                loop {
                    let next = tokio::select! {
                        next = h2.accept() => next,
                        () = wait_closed(&closed_c, &close_c) => break,
                    };
                    let Some(Ok((req, mut respond))) = next else {
                        break;
                    };
                    let is_health = req.uri().path() == "/grpc.health.v1.Health/Check";
                    if !is_health {
                        calls_s.fetch_add(1, Ordering::SeqCst);
                    }
                    let reply = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(INSTANCE_ID_METADATA_KEY, id)
                        .header("grpc-status", "0")
                        .body(())
                        .expect("head");
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });
    IdPeer {
        addr,
        conns,
        calls,
        closed,
        close,
    }
}

#[tokio::test]
async fn probe_instance_id_reads_metadata_over_live_connection_and_reports_peer_addr() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let hold = Arc::new(Notify::new());
    let replies = Arc::new(Mutex::new(VecDeque::from(vec![
        HealthReply::Ok(Some("inst-trailer")),
        HealthReply::HeaderStatus(200, Some("0"), Some("inst-header")),
    ])));
    let (replies_s, hold_s) = (Arc::clone(&replies), Arc::clone(&hold));
    #[expect(clippy::disallowed_methods, reason = "test probe server")]
    let srv = tokio::spawn(async move {
        while let Ok((io, _)) = listener.accept().await {
            let (replies_s, hold_s) = (Arc::clone(&replies_s), Arc::clone(&hold_s));
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((_req, respond))) = h2.accept().await {
                    let reply = replies_s
                        .lock()
                        .expect("lock")
                        .pop_front()
                        .unwrap_or(HealthReply::Ok(None));
                    let hold_s = Arc::clone(&hold_s);
                    #[expect(clippy::disallowed_methods, reason = "test stream")]
                    tokio::spawn(async move {
                        send_health_reply(respond, reply, hold_s).await;
                    });
                }
            });
        }
    });

    let unconnected =
        Channel::unconnected(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT).expect("channel");
    assert_eq!(
        unconnected.peer_addr(),
        None,
        "unconnected channel has no peer_addr"
    );

    let ch = connect_channel(&format!("grpc://{addr}"))
        .await
        .expect("channel");
    assert_eq!(ch.peer_addr(), Some(addr));

    let first = ch.probe_instance_id().await.expect("trailer probe");
    assert_eq!(first.as_deref(), Some("inst-trailer"));

    let second = ch.probe_instance_id().await.expect("header probe");
    assert_eq!(second.as_deref(), Some("inst-header"));

    // Closed live connection reports no peer_addr.
    let end = ch.shared.live().expect("live").end;
    end.closed.store(true, Ordering::Release);
    assert_eq!(ch.peer_addr(), None);

    #[cfg(feature = "test-util")]
    {
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        #[expect(clippy::disallowed_methods, reason = "test in-memory peer")]
        let mem_peer = tokio::spawn(async move {
            let Ok(mut h2) = h2::server::handshake(server_io).await else {
                return;
            };
            while let Some(Ok((_req, mut respond))) = h2.accept().await {
                let reply = http::Response::builder()
                    .status(200)
                    .header("content-type", "application/grpc")
                    .header(INSTANCE_ID_METADATA_KEY, "in-memory-inst")
                    .header("grpc-status", "0")
                    .body(())
                    .expect("head");
                let _ = respond.send_response(reply, true);
            }
        });
        let mem_ch = Channel::connect_io(client_io).await.expect("connect_io");
        assert_eq!(mem_ch.peer_addr(), None);
        assert_eq!(
            mem_ch
                .probe_instance_id()
                .await
                .expect("in-memory probe")
                .as_deref(),
            Some("in-memory-inst")
        );
        mem_peer.abort();
    }
    srv.abort();
}

#[tokio::test]
async fn probe_instance_id_sends_te_trailers_content_type_and_authorization() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(clippy::disallowed_methods, reason = "test strict header server")]
    let srv = tokio::spawn(async move {
        while let Ok((io, _)) = listener.accept().await {
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
                    let h = req.headers();
                    let ok = req.uri().path() == "/grpc.health.v1.Health/Check"
                        && h.get("te").and_then(|v| v.to_str().ok()) == Some("trailers")
                        && h.get("content-type").and_then(|v| v.to_str().ok())
                            == Some("application/grpc")
                        && h.contains_key("user-agent")
                        && h.get("authorization").and_then(|v| v.to_str().ok())
                            == Some("Bearer secret-key");
                    let reply = if ok {
                        http::Response::builder()
                            .status(200)
                            .header("content-type", "application/grpc")
                            .header(INSTANCE_ID_METADATA_KEY, "strict-inst")
                            .header("grpc-status", "0")
                            .body(())
                            .expect("head")
                    } else {
                        http::Response::builder()
                            .status(400)
                            .body(())
                            .expect("bad request")
                    };
                    let _ = respond.send_response(reply, true);
                }
            });
        }
    });

    let dial = EngineDial::for_key(Some("secret-key"));
    let ch = connect_channel_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
        .await
        .expect("channel");
    let id = ch.probe_instance_id().await.expect("strict probe");
    assert_eq!(id.as_deref(), Some("strict-inst"));
    srv.abort();
}

#[tokio::test]
async fn probe_instance_id_returns_none_for_idless_unsupported_and_bare_404_403() {
    let cases: [(&str, HealthReply); 11] = [
        ("idless-ok", HealthReply::Ok(None)),
        ("empty-id-ok", HealthReply::Ok(Some(""))),
        (
            "unimplemented",
            HealthReply::HeaderStatus(200, Some("12"), None),
        ),
        ("not-found", HealthReply::HeaderStatus(200, Some("5"), None)),
        (
            "permission-denied",
            HealthReply::HeaderStatus(200, Some("7"), None),
        ),
        (
            "bare-404-empty",
            HealthReply::HeaderStatus(404, None, Some("ignored")),
        ),
        (
            "bare-403-empty",
            HealthReply::HeaderStatus(403, None, Some("ignored")),
        ),
        (
            "bare-404-body",
            HealthReply::BodyAndTrailers {
                http_status: 404,
                body_len: 128,
                trailer_grpc_status: None,
                instance_id: None,
            },
        ),
        (
            "bare-403-body",
            HealthReply::BodyAndTrailers {
                http_status: 403,
                body_len: 128,
                trailer_grpc_status: None,
                instance_id: None,
            },
        ),
        (
            "bare-404-body-at-limit",
            HealthReply::BodyAndTrailers {
                http_status: 404,
                body_len: MAX_PROBE_BODY_BYTES,
                trailer_grpc_status: None,
                instance_id: None,
            },
        ),
        (
            "bare-403-body-at-limit",
            HealthReply::BodyAndTrailers {
                http_status: 403,
                body_len: MAX_PROBE_BODY_BYTES,
                trailer_grpc_status: None,
                instance_id: None,
            },
        ),
    ];

    for (label, reply) in cases {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_s = Arc::clone(&hits);
        let hold = Arc::new(Notify::new());
        let hold_s = Arc::clone(&hold);
        #[expect(clippy::disallowed_methods, reason = "test fallback server")]
        let srv = tokio::spawn(async move {
            while let Ok((io, _)) = listener.accept().await {
                let (hits_s, reply, hold_s) =
                    (Arc::clone(&hits_s), reply.clone(), Arc::clone(&hold_s));
                #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
                tokio::spawn(async move {
                    let Ok(mut h2) = h2::server::handshake(io).await else {
                        return;
                    };
                    while let Some(Ok((_req, respond))) = h2.accept().await {
                        hits_s.fetch_add(1, Ordering::SeqCst);
                        let (reply, hold_s) = (reply.clone(), Arc::clone(&hold_s));
                        #[expect(clippy::disallowed_methods, reason = "test stream")]
                        tokio::spawn(async move {
                            send_health_reply(respond, reply, hold_s).await;
                        });
                    }
                });
            }
        });

        let ch = connect_channel(&format!("grpc://{addr}"))
            .await
            .expect("channel");
        let res = ch.probe_instance_id().await.expect(label);
        assert_eq!(res, None, "{label}: expected Ok(None)");
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "{label}: probe must hit server"
        );
        srv.abort();
    }
}

#[tokio::test]
async fn probe_instance_id_rejects_transient_faults_explicit_grpc_on_404_and_oversized_body() {
    let cases: [(&str, HealthReply, Code); 10] = [
        (
            "http-503",
            HealthReply::HeaderStatus(503, None, None),
            Code::Unavailable,
        ),
        (
            "grpc-unavailable",
            HealthReply::HeaderStatus(200, Some("14"), None),
            Code::Unavailable,
        ),
        (
            "grpc-failed-precondition",
            HealthReply::HeaderStatus(200, Some("9"), None),
            Code::Unavailable,
        ),
        (
            "grpc-deadline",
            HealthReply::HeaderStatus(200, Some("4"), None),
            Code::Unavailable,
        ),
        (
            "grpc-exhausted",
            HealthReply::HeaderStatus(200, Some("8"), None),
            Code::Unavailable,
        ),
        (
            "404-header-14",
            HealthReply::HeaderStatus(404, Some("14"), None),
            Code::Unavailable,
        ),
        (
            "404-trailer-14",
            HealthReply::BodyAndTrailers {
                http_status: 404,
                body_len: 16,
                trailer_grpc_status: Some("14"),
                instance_id: None,
            },
            Code::Unavailable,
        ),
        (
            "404-oversized-body",
            HealthReply::BodyAndTrailers {
                http_status: 404,
                body_len: MAX_PROBE_BODY_BYTES + 1,
                trailer_grpc_status: None,
                instance_id: None,
            },
            Code::Unavailable,
        ),
        (
            "403-oversized-body",
            HealthReply::BodyAndTrailers {
                http_status: 403,
                body_len: MAX_PROBE_BODY_BYTES + 1,
                trailer_grpc_status: None,
                instance_id: None,
            },
            Code::Unavailable,
        ),
        (
            "200-oversized-body",
            HealthReply::BodyAndTrailers {
                http_status: 200,
                body_len: MAX_PROBE_BODY_BYTES + 1,
                trailer_grpc_status: Some("0"),
                instance_id: Some("ignored"),
            },
            Code::Unavailable,
        ),
    ];

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let scripted = Arc::new(Mutex::new(
        cases
            .iter()
            .map(|(_, r, _)| r.clone())
            .collect::<VecDeque<_>>(),
    ));
    let hold = Arc::new(Notify::new());
    let (scripted_s, hold_s) = (Arc::clone(&scripted), Arc::clone(&hold));
    #[expect(clippy::disallowed_methods, reason = "test fault server")]
    let srv = tokio::spawn(async move {
        while let Ok((io, _)) = listener.accept().await {
            let (scripted_s, hold_s) = (Arc::clone(&scripted_s), Arc::clone(&hold_s));
            #[expect(clippy::disallowed_methods, reason = "test h2 connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((_req, respond))) = h2.accept().await {
                    let reply = scripted_s
                        .lock()
                        .expect("lock")
                        .pop_front()
                        .unwrap_or(HealthReply::HeaderStatus(503, None, None));
                    let hold_s = Arc::clone(&hold_s);
                    #[expect(clippy::disallowed_methods, reason = "test stream")]
                    tokio::spawn(async move {
                        send_health_reply(respond, reply, hold_s).await;
                    });
                }
            });
        }
    });

    let ch = connect_channel(&format!("grpc://{addr}"))
        .await
        .expect("channel");
    let rows = cases.len();
    for (row, (label, _reply, expected_code)) in cases.into_iter().enumerate() {
        let err = ch
            .probe_instance_id()
            .await
            .expect_err(&format!("{label}: must fail"));
        assert_eq!(err.code(), expected_code, "{label}: {err}");
        assert!(!is_transport_failure(&err), "{label}: {err:?}");
        assert_eq!(
            scripted.lock().expect("lock").len(),
            rows - row - 1,
            "{label}: the probe must reach the server"
        );
    }
    assert!(
        scripted.lock().expect("lock").is_empty(),
        "every row must reach the server"
    );
    hold.notify_waiters();
    srv.abort();
}

struct TogglePolicy(Arc<AtomicBool>);

impl GrpcSendPolicy for TogglePolicy {
    fn check(&self) -> Result<(), &'static str> {
        if self.0.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err("plaintext policy revoked")
        }
    }
}

#[tokio::test]
async fn probe_instance_id_fails_on_policy_refusal() {
    let peer = spawn_id_peer("peer-a").await;
    let allowed = Arc::new(AtomicBool::new(true));
    let dial = EngineDial::default().with_policy_guard(Some(TogglePolicy(Arc::clone(&allowed))));
    let ch = connect_channel_with(
        &format!("grpc://{}", peer.addr),
        DEFAULT_CONNECT_TIMEOUT,
        &dial,
    )
    .await
    .expect("connected channel");

    allowed.store(false, Ordering::Release);
    let err = ch
        .probe_instance_id()
        .await
        .expect_err("revoked policy must fail probe");
    assert_eq!(policy_refusal(&err), Some("plaintext policy revoked"));

    allowed.store(true, Ordering::Release);
    assert_eq!(
        ch.probe_instance_id().await.expect("allowed").as_deref(),
        Some("peer-a")
    );
    peer.close();
}

#[tokio::test]
async fn probe_instance_id_on_unconnected_channel_fails_without_dialing() {
    let peer = spawn_id_peer("peer-a").await;
    let ch = Channel::unconnected(&format!("grpc://{}", peer.addr), DEFAULT_CONNECT_TIMEOUT)
        .expect("channel");

    let err = ch
        .probe_instance_id()
        .await
        .expect_err("unconnected channel must fail at once");
    assert_eq!(err.code(), Code::Unavailable, "{err}");
    assert!(err.message().contains("no live connection"), "{err}");
    assert_eq!(peer.conns.load(Ordering::SeqCst), 0);
    assert_eq!(ch.shared.dials.load(Ordering::Acquire), 0);

    // Must not wait on or touch the shared dial lock.
    let _dial_guard = ch.shared.dial.lock().await;
    let err = tokio::time::timeout(Duration::from_secs(5), ch.probe_instance_id())
        .await
        .expect("probe must not wait on shared dial lock")
        .expect_err("still no live connection");
    assert_eq!(err.code(), Code::Unavailable, "{err}");
    assert_eq!(peer.conns.load(Ordering::SeqCst), 0);
    peer.close();
}

#[tokio::test]
async fn probe_instance_id_on_closed_connection_fails_without_redialing() {
    let peer_a = spawn_id_peer("peer-a").await;
    let peer_b = spawn_id_peer("peer-b").await;
    let dns = HostOverride::bind("probe-no-redial.test", vec![peer_a.addr]);

    let mut ch = Channel::unconnected("grpc://probe-no-redial.test:80", DEFAULT_CONNECT_TIMEOUT)
        .expect("channel");
    call(&mut ch, request("/s/Ping", Body::empty()))
        .await
        .expect("initial call connects to A");
    assert_eq!(peer_a.conns.load(Ordering::SeqCst), 1);
    assert_eq!(
        ch.probe_instance_id().await.expect("live probe").as_deref(),
        Some("peer-a")
    );
    let conn_a = ch.shared.live().expect("live A");
    let dials_before = ch.shared.dials.load(Ordering::Acquire);

    dns.set(vec![peer_b.addr]);
    peer_a.close();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !conn_a.end.closed.load(Ordering::Acquire) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        conn_a.end.closed.load(Ordering::Acquire),
        "dropping peer A must close the live connection"
    );

    let err = ch
        .probe_instance_id()
        .await
        .expect_err("closed connection must fail without redialing");
    assert!(
        is_transport_failure(&err),
        "a closed connection answers with its own failure: {err:?}"
    );
    assert_eq!(peer_a.conns.load(Ordering::SeqCst), 1);
    assert_eq!(peer_b.conns.load(Ordering::SeqCst), 0);
    assert_eq!(ch.shared.dials.load(Ordering::Acquire), dials_before);

    let _dial_guard = ch.shared.dial.lock().await;
    let err = tokio::time::timeout(Duration::from_secs(5), ch.probe_instance_id())
        .await
        .expect("probe must not wait on shared dial lock")
        .expect_err("still closed");
    assert!(is_transport_failure(&err), "{err:?}");
    assert_eq!(peer_b.conns.load(Ordering::SeqCst), 0);
    peer_b.close();
}

#[tokio::test]
async fn pinned_channel_sends_without_redialing_and_fails_immediately_when_closed() {
    let peer_a = spawn_id_peer("peer-a").await;
    let peer_b = spawn_id_peer("peer-b").await;
    let dns = HostOverride::bind("pinned-only.test", vec![peer_a.addr]);

    let allowed = Arc::new(AtomicBool::new(true));
    let dial = EngineDial::default().with_policy_guard(Some(TogglePolicy(Arc::clone(&allowed))));
    let mut primary =
        Channel::unconnected_with("grpc://pinned-only.test:80", DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
    call(&mut primary, request("/s/Ping", Body::empty()))
        .await
        .expect("primary connects to A");
    let conn_a = primary.shared.live().expect("live A");

    let mut pinned = Channel {
        shared: primary.shared.new_pinned(conn_a.clone()),
        policy: primary.policy.clone(),
    };
    let live_pinned_addr = pinned.peer_addr();
    assert_eq!(
        pinned
            .probe_instance_id()
            .await
            .expect("pinned probe")
            .as_deref(),
        Some("peer-a")
    );
    call(&mut pinned, request("/s/Ping", Body::empty()))
        .await
        .expect("healthy pinned call succeeds");
    assert_eq!(peer_a.calls.load(Ordering::SeqCst), 2);
    assert_eq!(peer_a.conns.load(Ordering::SeqCst), 1);

    // Policy check still runs on pinned channel.
    allowed.store(false, Ordering::Release);
    let policy_err = call(&mut pinned, request("/s/Ping", Body::empty()))
        .await
        .expect_err("policy enforced on pinned channel");
    assert_eq!(
        policy_refusal(&tonic::Status::from_error(policy_err)),
        Some("plaintext policy revoked")
    );
    allowed.store(true, Ordering::Release);

    // Move DNS to B and drop peer A -> must fail with the typed transport error without dialing B.
    dns.set(vec![peer_b.addr]);
    peer_a.close();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !conn_a.end.closed.load(Ordering::Acquire) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        conn_a.end.closed.load(Ordering::Acquire),
        "dropping peer A must close the pinned connection"
    );
    let closed_err = call(&mut pinned, request("/s/Ping", Body::empty()))
        .await
        .expect_err("closed pinned channel must never redial");
    let closed_status = tonic::Status::from_error(closed_err);
    assert!(
        is_transport_failure(&closed_status),
        "closed pinned connection must preserve transport cause: {closed_status:?}"
    );
    let closed_probe = pinned
        .probe_instance_id()
        .await
        .expect_err("closed pinned probe must fail without redialing");
    assert!(
        is_transport_failure(&closed_probe),
        "closed pinned probe must preserve transport cause: {closed_probe:?}"
    );
    assert_eq!(live_pinned_addr, Some(peer_a.addr));
    assert_eq!(pinned.peer_addr(), None);
    assert_eq!(peer_b.conns.load(Ordering::SeqCst), 0);
    assert_eq!(peer_b.calls.load(Ordering::SeqCst), 0);
    peer_b.close();
}

#[tokio::test]
async fn connect_with_pin_bypasses_dns_cutover_and_records_peer_addr() {
    let peer_a = spawn_id_peer("peer-a").await;
    let peer_b = spawn_id_peer("peer-b").await;
    let dns = HostOverride::bind("pin-dial.test", vec![peer_a.addr]);

    let origin: http::Uri = "http://pin-dial.test:80".parse().expect("uri");
    let template =
        Channel::unconnected("grpc://pin-dial.test:80", DEFAULT_CONNECT_TIMEOUT).expect("template");
    let first = connection::connect(
        &origin,
        RequestDeadline::after(DEFAULT_CONNECT_TIMEOUT),
        None,
        None,
        None,
    )
    .await
    .expect("first connect");
    assert_eq!(first.end.peer_addr.get().copied(), Some(peer_a.addr));
    let first_ch = Channel {
        shared: template.shared.new_pinned(first),
        policy: None,
    };
    assert_eq!(first_ch.peer_addr(), Some(peer_a.addr));
    assert_eq!(
        first_ch
            .probe_instance_id()
            .await
            .expect("first probe")
            .as_deref(),
        Some("peer-a")
    );
    assert_eq!(peer_a.conns.load(Ordering::SeqCst), 1);

    // Move DNS to B, then dial pinned to A -> must land on A, never B.
    dns.set(vec![peer_b.addr]);
    let pinned = connection::connect(
        &origin,
        RequestDeadline::after(DEFAULT_CONNECT_TIMEOUT),
        None,
        Some(peer_a.addr),
        None,
    )
    .await
    .expect("pinned connect");
    assert_eq!(pinned.end.peer_addr.get().copied(), Some(peer_a.addr));
    let pinned_ch = Channel {
        shared: template.shared.new_pinned(pinned),
        policy: None,
    };
    assert_eq!(pinned_ch.peer_addr(), Some(peer_a.addr));
    assert_eq!(
        pinned_ch
            .probe_instance_id()
            .await
            .expect("pinned probe")
            .as_deref(),
        Some("peer-a")
    );
    assert_eq!(peer_a.conns.load(Ordering::SeqCst), 2);
    assert_eq!(peer_b.conns.load(Ordering::SeqCst), 0);
    peer_a.close();
    peer_b.close();
}

#[tokio::test]
async fn probe_instance_id_preserves_transport_failure_cause_after_response_headers() {
    for (label, reset_stream) in [("reset-after-headers", true), ("eof-after-headers", false)] {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        #[expect(clippy::disallowed_methods, reason = "test post-header fault server")]
        let srv = tokio::spawn(async move {
            let Ok((io, _)) = listener.accept().await else {
                return;
            };
            let Ok(mut h2) = h2::server::handshake(io).await else {
                return;
            };
            let Some(mut ping) = h2.ping_pong() else {
                return;
            };
            let Some(Ok((_req, mut respond))) = h2.accept().await else {
                return;
            };
            let reply = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("head");
            let Ok(mut send) = respond.send_response(reply, false) else {
                return;
            };
            let _ = send.send_data(Bytes::from_static(&[0; 5]), false);
            let _ = ping.send_ping(h2::Ping::opaque());
            let pong = std::future::poll_fn(|cx| ping.poll_pong(cx));
            tokio::pin!(pong);
            tokio::select! {
                _ = &mut pong => {}
                () = async { while h2.accept().await.is_some() {} } => return,
            }
            tokio::task::yield_now().await;
            if reset_stream {
                send.send_reset(h2::Reason::INTERNAL_ERROR);
                while h2.accept().await.is_some() {}
            } else {
                drop(send);
                drop(h2);
            }
        });

        let ch = connect_channel(&format!("grpc://{addr}"))
            .await
            .expect("channel");
        let err = ch
            .probe_instance_id()
            .await
            .expect_err(&format!("{label}: must fail"));
        assert!(
            is_transport_failure(&err),
            "{label}: transport failure after headers must keep its h2 source: {err:?}"
        );
        if reset_stream {
            assert_eq!(err.code(), Code::Internal, "{label}: {err:?}");
        }
        srv.abort();
    }
}

#[tokio::test(start_paused = true)]
async fn probe_instance_id_times_out_after_connect_timeout_when_answer_stalls() {
    for (label, stall_reply) in [
        ("stalled-head", HealthReply::Hang),
        ("stalled-body", HealthReply::HangAfterHeaders),
    ] {
        let hold = Arc::new(Notify::new());
        let received = Arc::new(AtomicBool::new(false));
        let (client_io, server_io) = tokio::io::duplex(64 * 1024);
        let (hold_s, received_s) = (Arc::clone(&hold), Arc::clone(&received));
        #[expect(clippy::disallowed_methods, reason = "test in-memory stalled peer")]
        let peer = tokio::spawn(async move {
            let Ok(mut h2) = h2::server::handshake(server_io).await else {
                return;
            };
            if let Some(Ok((_req, respond))) = h2.accept().await {
                received_s.store(true, Ordering::Release);
                let hold_stream = Arc::clone(&hold_s);
                #[expect(clippy::disallowed_methods, reason = "test stalled stream")]
                tokio::spawn(async move {
                    send_health_reply(respond, stall_reply, hold_stream).await;
                });
                tokio::select! {
                    () = async { while h2.accept().await.is_some() {} } => {}
                    () = hold_s.notified() => {}
                }
            }
        });

        let timeout = Duration::from_secs(3);
        assert_ne!(timeout, DEFAULT_CONNECT_TIMEOUT);
        let ch = Channel::unconnected("grpc://in-memory.invalid:80", timeout).expect("channel");
        let conn = connection::connect_io(
            client_io,
            "in-memory.invalid:80".to_owned(),
            RequestDeadline::after(DEFAULT_CONNECT_TIMEOUT),
            false,
            None,
        )
        .await
        .expect("connect_io");
        *ch.shared.live.lock().expect("live") = Some(conn);

        let started = tokio::time::Instant::now();
        let err = ch
            .probe_instance_id()
            .await
            .expect_err(&format!("{label}: stalled answer must time out"));
        assert_eq!(err.code(), Code::DeadlineExceeded, "{label}: {err}");
        assert!(!is_transport_failure(&err), "{label}: {err:?}");
        assert!(
            received.load(Ordering::Acquire),
            "{label}: probe must reach peer before timing out"
        );
        assert_eq!(
            started.elapsed(),
            timeout,
            "{label}: probe must time out at the channel's connect timeout"
        );
        hold.notify_waiters();
        peer.abort();
    }
}

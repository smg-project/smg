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
        connection::{self, test_hosts::HostOverride},
        dial_failure_without_peer, policy_refusal, INSTANCE_ID_METADATA_KEY,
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
    }
}

async fn spawn_id_peer(id: &'static str) -> (SocketAddr, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let conns = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let (conns_s, calls_s) = (Arc::clone(&conns), Arc::clone(&calls));
    #[expect(clippy::disallowed_methods, reason = "test peer listener")]
    tokio::spawn(async move {
        while let Ok((io, _)) = listener.accept().await {
            conns_s.fetch_add(1, Ordering::SeqCst);
            let calls_s = Arc::clone(&calls_s);
            #[expect(clippy::disallowed_methods, reason = "test peer connection")]
            tokio::spawn(async move {
                let Ok(mut h2) = h2::server::handshake(io).await else {
                    return;
                };
                while let Some(Ok((req, mut respond))) = h2.accept().await {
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
    (addr, conns, calls)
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

    let ch =
        Channel::unconnected(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT).expect("channel");
    assert_eq!(ch.peer_addr(), None, "unconnected channel has no peer_addr");

    let first = ch.probe_instance_id().await.expect("trailer probe");
    assert_eq!(first.as_deref(), Some("inst-trailer"));
    assert_eq!(ch.peer_addr(), Some(addr));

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
    let ch = Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
        .expect("channel");
    let id = ch.probe_instance_id().await.expect("strict probe");
    assert_eq!(id.as_deref(), Some("strict-inst"));
    srv.abort();
}

#[tokio::test]
async fn probe_instance_id_returns_none_for_idless_unsupported_and_bare_404_403() {
    let cases: [(&str, HealthReply); 9] = [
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

        let ch = Channel::unconnected(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT)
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
                body_len: 70 * 1024,
                trailer_grpc_status: Some("14"),
                instance_id: None,
            },
            Code::Unavailable,
        ),
        (
            "403-oversized-body",
            HealthReply::BodyAndTrailers {
                http_status: 403,
                body_len: 70 * 1024,
                trailer_grpc_status: Some("14"),
                instance_id: None,
            },
            Code::Unavailable,
        ),
        ("timeout", HealthReply::Hang, Code::DeadlineExceeded),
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

    // A probe is bounded by its channel's connect timeout: only the case that hangs gets a short one.
    let url = format!("grpc://{addr}");
    let patient = Channel::unconnected(&url, DEFAULT_CONNECT_TIMEOUT).expect("channel");
    let short = Channel::unconnected(&url, Duration::from_millis(300)).expect("channel");
    for (label, reply, expected_code) in cases {
        let ch = if matches!(reply, HealthReply::Hang) {
            &short
        } else {
            &patient
        };
        let err = ch
            .probe_instance_id()
            .await
            .expect_err(&format!("{label}: must fail"));
        assert_eq!(err.code(), expected_code, "{label}: {err}");
    }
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
async fn probe_instance_id_fails_on_primary_dial_failure_and_policy_refusal() {
    let refused = super::testing::refused_endpoint();
    let ch = Channel::unconnected(&refused.url, DEFAULT_CONNECT_TIMEOUT).expect("channel");
    let err = ch
        .probe_instance_id()
        .await
        .expect_err("refused dial must fail");
    assert_eq!(err.code(), Code::Unavailable);
    assert!(dial_failure_without_peer(&err).is_some());

    let (addr, _conns, _calls) = spawn_id_peer("peer-a").await;
    let allowed = Arc::new(AtomicBool::new(false));
    let dial = EngineDial::default().with_policy_guard(Some(TogglePolicy(Arc::clone(&allowed))));
    let ch = Channel::unconnected_with(&format!("grpc://{addr}"), DEFAULT_CONNECT_TIMEOUT, &dial)
        .expect("channel");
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
}

#[tokio::test]
async fn pinned_channel_sends_without_redialing_and_fails_immediately_when_closed() {
    let (addr_a, conns_a, calls_a) = spawn_id_peer("peer-a").await;
    let (addr_b, conns_b, calls_b) = spawn_id_peer("peer-b").await;
    let dns = HostOverride::bind("pinned-only.test", vec![addr_a]);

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
    assert_eq!(calls_a.load(Ordering::SeqCst), 2);
    assert_eq!(conns_a.load(Ordering::SeqCst), 1);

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

    // Move DNS to B and mark pinned connection closed -> must fail immediately without dialing B.
    dns.set(vec![addr_b]);
    conn_a.end.closed.store(true, Ordering::Release);
    let closed_err = call(&mut pinned, request("/s/Ping", Body::empty()))
        .await
        .expect_err("closed pinned channel must never redial");
    assert_eq!(
        tonic::Status::from_error(closed_err).code(),
        Code::Unavailable
    );
    assert_eq!(conns_b.load(Ordering::SeqCst), 0);
    assert_eq!(calls_b.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn connect_with_pin_bypasses_dns_cutover_and_records_peer_addr() {
    let (addr_a, conns_a, _calls_a) = spawn_id_peer("peer-a").await;
    let (addr_b, conns_b, _calls_b) = spawn_id_peer("peer-b").await;
    let dns = HostOverride::bind("pin-dial.test", vec![addr_a]);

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
    assert_eq!(first.end.peer_addr.get().copied(), Some(addr_a));
    let first_ch = Channel {
        shared: template.shared.new_pinned(first),
        policy: None,
    };
    assert_eq!(
        first_ch
            .probe_instance_id()
            .await
            .expect("first probe")
            .as_deref(),
        Some("peer-a")
    );
    assert_eq!(conns_a.load(Ordering::SeqCst), 1);

    // Move DNS to B, then dial pinned to A -> must land on A, never B.
    dns.set(vec![addr_b]);
    let pinned = connection::connect(
        &origin,
        RequestDeadline::after(DEFAULT_CONNECT_TIMEOUT),
        None,
        Some(addr_a),
        None,
    )
    .await
    .expect("pinned connect");
    assert_eq!(pinned.end.peer_addr.get().copied(), Some(addr_a));
    let pinned_ch = Channel {
        shared: template.shared.new_pinned(pinned),
        policy: None,
    };
    assert_eq!(
        pinned_ch
            .probe_instance_id()
            .await
            .expect("pinned probe")
            .as_deref(),
        Some("peer-a")
    );
    assert_eq!(conns_a.load(Ordering::SeqCst), 2);
    assert_eq!(conns_b.load(Ordering::SeqCst), 0);
}

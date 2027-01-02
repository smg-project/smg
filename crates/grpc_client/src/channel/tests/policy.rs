use std::collections::{HashMap, HashSet};

use smg_worker::{
    connection::{
        backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        http_client::STALE_POOL_TLS_POLICY,
    },
    inference_pool::InferencePoolKey,
};
use tonic::body::Body;

use super::*;
use crate::channel::SendReceipt;

#[tokio::test]
async fn nixl_push_a_small_request_queued_at_the_stream_limit_is_not_sent() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let (client, server) = tokio::io::duplex(64 * 1024);
        let mut peer = h2::server::Builder::new();
        peer.max_concurrent_streams(1);
        let (mut channel, conn) = tokio::join!(
            channel_over(client, STREAM_WINDOW, CONNECTION_WINDOW),
            peer.handshake::<_, Bytes>(server)
        );
        let mut conn = conn.expect("h2");
        let mut first = channel.call(request("/service/Hold", Body::empty()));
        let (_request, mut slot) = tokio::select! {
            _ = &mut first => panic!("no response yet"),
            incoming = conn.accept() => incoming.unwrap().unwrap(),
        };
        let answer = http::Response::builder().status(200).body(()).unwrap();
        let mut held = slot.send_response(answer, false).unwrap();
        let _open = tokio::select! {
            response = &mut first => response.expect("peer settings received"),
            _ = conn.accept() => panic!("unexpected RPC"),
        };
        let small = || Body::new(OneFrame(Some(Bytes::from_static(b"short"))));
        let cancelled = SendReceipt::default();
        {
            let rpc = channel.call(request("/service/Cancelled", small()));
            let mut call = std::pin::pin!(cancelled.track(rpc));
            assert!(futures::poll!(&mut call).is_pending());
            assert!(!cancelled.sent());
        }
        let next = SendReceipt::default();
        let rpc = channel.call(request("/service/Next", small()));
        let mut call = std::pin::pin!(next.track(rpc));
        assert!(futures::poll!(&mut call).is_pending());
        assert!(!next.sent());
        held.send_data(Bytes::new(), true).unwrap();
        let mut abandoned = None;
        let (sent, _respond) = loop {
            let (req, respond) = tokio::select! {
                _ = &mut call => panic!("no response yet"),
                incoming = conn.accept() => incoming.unwrap().unwrap(),
            };
            if req.uri().path() != "/service/Cancelled" {
                break (req, respond);
            }
            // h2 may flush queued HEADERS before the reset. No request DATA may follow.
            assert!(abandoned.replace((req.into_body(), respond)).is_none());
        };
        assert_eq!(sent.uri().path(), "/service/Next");
        if let Some((mut body, _)) = abandoned {
            let reset = body.data().await.unwrap().expect_err("cancelled upload");
            assert_eq!(reset.reason(), Some(h2::Reason::CANCEL));
        }
        let mut upload = sent.into_body();
        tokio::select! {
            _ = &mut call => panic!("no response yet"),
            _ = conn.accept() => panic!("unexpected RPC"),
            chunk = upload.data() => assert_eq!(chunk.unwrap().unwrap(), "short"),
        }
        assert!(next.sent());
        assert!(!cancelled.sent());
    })
    .await
    .expect("stream slot released");
}

#[tokio::test]
async fn nixl_push_cancellation_does_not_finish_a_flow_controlled_upload() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (mut channel, conn) = tokio::join!(
            channel_over(client, STREAM_WINDOW, CONNECTION_WINDOW),
            h2::server::handshake(server)
        );
        let mut conn = conn.expect("h2");
        let receipt = SendReceipt::default();
        let body = Body::new(OneFrame(Some(Bytes::from(vec![0; 256 * 1024]))));
        let mut pending = Box::pin(receipt.track(channel.call(request("/service/Generate", body))));
        let (req, mut respond) = tokio::select! {
            _ = &mut pending => panic!("no response headers"),
            incoming = conn.accept() => incoming.unwrap().unwrap(),
        };
        let mut upload = req.into_body();
        // Withhold window credit after receiving the first DATA frame.
        tokio::select! {
            _ = &mut pending => panic!("no response headers"),
            _ = conn.accept() => panic!("unexpected RPC"),
            chunk = upload.data() => assert!(!chunk.unwrap().unwrap().is_empty()),
        }
        drop(pending);
        assert!(!receipt.sent());
        tokio::select! {
            _ = conn.accept() => panic!("unexpected RPC"),
            reset = poll_fn(|cx| respond.poll_reset(cx)) => {
                assert_eq!(reset.unwrap(), h2::Reason::CANCEL);
            }
        }
    })
    .await
    .expect("a partially submitted call must reset promptly");
}

#[tokio::test]
async fn nixl_push_early_headers_leave_the_incomplete_upload_with_the_dispatch() {
    use http_body_util::BodyExt as _;

    #[derive(Clone, Copy)]
    enum Outcome {
        Cancel,
        Reject,
        Resume,
        PrematureData,
    }

    for outcome in [
        Outcome::Cancel,
        Outcome::Reject,
        Outcome::Resume,
        Outcome::PrematureData,
    ] {
        tokio::time::timeout(Duration::from_secs(10), async {
            let (client, server) = tokio::io::duplex(64 * 1024);
            let (mut channel, conn) = tokio::join!(
                channel_over(client, STREAM_WINDOW, CONNECTION_WINDOW),
                h2::server::handshake(server)
            );
            let mut conn = conn.expect("h2");
            let receipt = SendReceipt::default();
            let body = Body::new(OneFrame(Some(Bytes::from(vec![0; 256 * 1024]))));
            let rpc = channel.call(request("/service/Generate", body));
            let mut pending = Box::pin(receipt.track(rpc));
            let (mut req, mut respond) = tokio::select! {
                _ = &mut pending => panic!("no response yet"),
                incoming = conn.accept() => incoming.unwrap().unwrap(),
            };
            tokio::select! {
                _ = &mut pending => panic!("no response yet"),
                _ = conn.accept() => panic!("unexpected RPC"),
                chunk = req.body_mut().data() => assert!(!chunk.unwrap().unwrap().is_empty()),
            }
            let mut reply = respond
                .send_response(http::Response::new(()), false)
                .unwrap();
            // Flush headers without returning upload credit. A ping confirms the peer saw them.
            assert!(futures::poll!(Box::pin(conn.accept())).is_pending());
            let mut ping = conn.ping_pong().unwrap();
            tokio::select! {
                biased;
                _ = &mut pending => panic!("headers released a partial upload"),
                _ = conn.accept() => panic!("unexpected RPC"),
                result = ping.ping(h2::Ping::opaque()) => { result.unwrap(); }
            }
            assert!(futures::poll!(&mut pending).is_pending());
            assert!(!receipt.sent());
            match outcome {
                Outcome::Reject => {
                    let mut trailers = http::HeaderMap::new();
                    trailers.insert("grpc-status", "8".parse().unwrap());
                    reply.send_trailers(trailers).unwrap();
                    let mut response = tokio::select! {
                        _ = conn.accept() => panic!("unexpected RPC"),
                        result = pending => result.unwrap(),
                    };
                    let frame = response.body_mut().frame().await.unwrap().unwrap();
                    assert_eq!(frame.into_trailers().unwrap()["grpc-status"], "8");
                }
                Outcome::Resume => loop {
                    tokio::select! {
                        biased;
                        result = &mut pending => {
                            assert!(result.is_ok());
                            assert!(receipt.sent());
                            return;
                        }
                        _ = conn.accept() => panic!("unexpected RPC"),
                        chunk = req.body_mut().data() => {
                            let len = chunk.unwrap().unwrap().len();
                            req.body_mut().flow_control().release_capacity(len).unwrap();
                        }
                    }
                },
                Outcome::PrematureData => {
                    reply
                        .send_data(Bytes::from_static(b"early"), false)
                        .unwrap();
                    tokio::select! {
                        _ = conn.accept() => panic!("unexpected RPC"),
                        result = pending => {
                            let status = tonic::Status::from_error(result.unwrap_err());
                            assert_eq!(status.code(), tonic::Code::DataLoss);
                        }
                    }
                }
                Outcome::Cancel => {
                    drop(pending);
                    tokio::select! {
                        _ = conn.accept() => panic!("unexpected RPC"),
                        reset = poll_fn(|cx| reply.poll_reset(cx)) => {
                            assert_eq!(reset.unwrap(), h2::Reason::CANCEL);
                        }
                    }
                }
            }
            assert!(!receipt.sent());
        })
        .await
        .expect("early headers must allow cancellation and terminal errors");
    }
}

async fn refuse_then_reset<F: Future>(
    mut conn: h2::server::Connection<DuplexStream, Bytes>,
    pending: F,
) -> F::Output {
    tokio::pin!(pending);
    let (_req, mut respond) = tokio::select! {
        _ = &mut pending => panic!("no response yet"),
        incoming = conn.accept() => incoming.unwrap().unwrap(),
    };
    let mut ping = conn.ping_pong().unwrap();
    let headers = http::Response::builder().status(503).body(()).unwrap();
    let mut reply = respond.send_response(headers, false).unwrap();
    reply.send_data(Bytes::from_static(b"busy"), true).unwrap();
    // Let h2 queue the complete response and then the reset before polling the RPC again.
    for reset in [false, true] {
        if reset {
            reply.send_reset(h2::Reason::NO_ERROR);
        }
        assert!(futures::poll!(Box::pin(conn.accept())).is_pending());
        tokio::select! {
            _ = conn.accept() => panic!("unexpected RPC"),
            result = ping.ping(h2::Ping::opaque()) => result.unwrap(),
        };
    }
    pending.await
}

#[tokio::test]
async fn nixl_push_a_framed_decode_maps_a_reset_proxy_refusal_to_unavailable() {
    use futures::StreamExt;

    use crate::{vllm_proto as vllm, VllmEngineClient};

    tokio::time::timeout(Duration::from_secs(10), async {
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (channel, conn) = tokio::join!(
            channel_over(client, STREAM_WINDOW, CONNECTION_WINDOW),
            h2::server::handshake(server)
        );
        let engine = VllmEngineClient::from_channel(channel, Arc::new(NoopTraceInjector));
        let receipt = SendReceipt::default();
        let request = vllm::GenerateRequest {
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    input_ids: vec![8192; 65536],
                    ..Default::default()
                },
            )),
            ..Default::default()
        };
        let call = receipt.track(engine.generate_framed(request));
        let status = match refuse_then_reset(conn.expect("h2"), call).await {
            Err(status) => status,
            Ok(mut stream) => stream
                .next()
                .await
                .expect("refusal")
                .expect_err("no generation"),
        };
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
        assert!(!receipt.sent());
    })
    .await
    .expect("the proxy response must end the call");
}

#[tokio::test]
async fn nixl_push_a_reset_after_a_complete_http_refusal_preserves_the_response() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (mut channel, conn) = tokio::join!(
            channel_over(client, STREAM_WINDOW, CONNECTION_WINDOW),
            h2::server::handshake(server)
        );
        let conn = conn.expect("h2");
        let receipt = SendReceipt::default();
        let frames = futures::stream::pending::<Result<Frame<Bytes>, tonic::Status>>();
        let body = Body::new(http_body_util::StreamBody::new(frames));
        let pending = receipt.track(channel.call(request("/service/Generate", body)));
        let response = refuse_then_reset(conn, pending)
            .await
            .expect("the refusal arrived before the reset");
        assert_eq!(response.status(), 503);
        assert_eq!(read_to_end(response.into_body()).await.0, 4);
        assert!(!receipt.sent());
    })
    .await
    .expect("a completed refusal must reach the caller");
}

#[tokio::test]
async fn nixl_push_early_http_refusal_ends_the_upload_without_a_send_receipt() {
    for tracked in [false, true] {
        check_refused_upload(tracked).await;
    }
}

async fn check_refused_upload(tracked: bool) {
    use http_body_util::BodyExt as _;

    tokio::time::timeout(Duration::from_secs(10), async {
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (mut channel, conn) = tokio::join!(
            channel_over(client, STREAM_WINDOW, CONNECTION_WINDOW),
            h2::server::handshake(server)
        );
        let mut conn = conn.expect("h2");
        let receipt = SendReceipt::default();
        let size = 256 * 1024;
        let body = Body::new(OneFrame(Some(Bytes::from(vec![0; size]))));
        let call = channel.call(request("/service/Generate", body));
        let mut pending = Box::pin(async {
            if tracked {
                receipt.track(call).await
            } else {
                call.await
            }
        });
        let (mut req, mut respond) = tokio::select! {
            _ = &mut pending => panic!("no response yet"),
            incoming = conn.accept() => incoming.unwrap().unwrap(),
        };
        let headers = http::Response::builder().status(503).body(()).unwrap();
        let mut reply = respond.send_response(headers, false).unwrap();
        let response = tokio::select! {
            result = pending => result.unwrap(),
            _ = conn.accept() => panic!("unexpected RPC"),
        };
        assert_eq!(response.status(), 503);
        // The peer drains the request without giving it any more credit before responding.
        let mut received = 0;
        loop {
            tokio::select! {
                _ = conn.accept() => panic!("unexpected RPC"),
                chunk = req.body_mut().data() => match chunk {
                    Some(data) => received += data.unwrap().len(),
                    None => break,
                },
            }
        }
        assert!(received < size);
        assert!(!receipt.sent());
        reply.send_data(Bytes::new(), true).unwrap();
        tokio::select! {
            _ = conn.accept() => panic!("unexpected RPC"),
            result = response.into_body().collect() => { result.unwrap(); }
        }
    })
    .await
    .expect("the refusing peer must see the request end");
}

#[tokio::test]
async fn nixl_push_send_receipt_tracks_only_the_submitted_rpc() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let mut channel =
        Channel::unconnected_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &EngineDial::default())
            .expect("channel");
    let queued = SendReceipt::default();
    {
        let held = channel.shared.dial.lock().await;
        let call = channel
            .clone()
            .call(request("/service/Generate", Body::empty()));
        let mut pending = std::pin::pin!(queued.track(call));
        assert!(futures::poll!(&mut pending).is_pending());
        assert!(!queued.sent());
        drop(held);
    }
    let sent = SendReceipt::default();
    sent.track(channel.call(request("/service/Generate", Body::empty())))
        .await
        .expect("submitted call");
    assert!(sent.sent());
    assert!(!queued.sent());
    assert_eq!(peer.requests.load(Ordering::SeqCst), 1);
    peer.stop().await;
}

#[tokio::test]
async fn a_call_waiting_for_a_connection_rechecks_plaintext_before_sending() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let pool = InferencePoolKey::new("ml", "workers").expect("a pool");
    let url = peer.url.replacen("http://", "grpc://", 1);
    for key in [Some("worker-key"), None] {
        let registry = Arc::new(PoolBackendTlsRegistry::new());
        registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
        let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&registry), pool.clone());
        let dial = EngineDial::for_key(key).with_policy_guard(Some(guard));
        let channel = Channel::unconnected_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("a plaintext channel");
        let held = channel.shared.dial.lock().await;
        let mut send = channel
            .clone()
            .call(request("/service/Abort", Body::empty()));
        assert!(futures::poll!(&mut send).is_pending());
        registry.replace(HashMap::new());
        drop(held);
        let error = send.await.expect_err("sent after revocation");
        let status = tonic::Status::from_error(error);
        assert_eq!(status.code(), tonic::Code::Unavailable);
        assert_eq!(status.message(), STALE_POOL_TLS_POLICY);
        assert_eq!(peer.requests.load(Ordering::SeqCst), 0);
    }
    peer.stop().await;
}

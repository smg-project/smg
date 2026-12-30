use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::body::to_bytes;
use bytes::Bytes;
use openai_protocol::{
    chat::ChatCompletionRequest,
    transcription::{AudioFile, TranscriptionRequest},
};
use parking_lot::Mutex;
use serde_json::json;
use smg_worker::{
    connection::client_factory::http_client_builder,
    health::{
        circuit_breaker::{CircuitBreakerConfig, CircuitState},
        liveness::on_request_transport_failure,
    },
    identity::basic::{ConnectionMode, RequestCompletionSink, Worker, WorkerType},
    runtime::{StallReason, WorkerReadinessObserver},
    test_support::{no_health_check, RefusedAddress},
    worker::WorkerStatus,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    sync::oneshot,
};

use super::{
    counted_at_send::{answering_worker, send, Path},
    tests::{
        fragile_worker, half_open_worker, spawn_close_after_headers_stub, streamed_request,
        streaming_router,
    },
    *,
};
use crate::{
    config::types::{PolicyConfig, RetryConfig},
    routers::{grpc::backend_client::BasicWorkerBuilder, http::stream_failure::connection_failure},
    tenant::TenantKey,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReleaseView {
    breaker: CircuitState,
    available: bool,
    stall: Option<StallReason>,
}

/// Captures the worker's routing view at the instant its request gives its place back.
#[derive(Debug, Default)]
struct AtRelease(Mutex<Vec<ReleaseView>>);

impl RequestCompletionSink for AtRelease {
    fn request_completed(&self, worker: &dyn Worker) {
        assert_eq!(worker.load(), 0, "the place is back");
        self.0.lock().push(ReleaseView {
            breaker: worker.circuit_breaker_state(),
            available: worker.is_available(),
            stall: worker.stall_reason(),
        });
    }
}

fn default_http_worker(url: &str, client: Option<reqwest::Client>) -> BasicWorker {
    let mut b = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 10,
            ..Default::default()
        });
    if let Some(client) = client {
        b = b.http_client(Arc::new(client));
    }
    b.build()
}

async fn view_at_release(worker: BasicWorker, path: Path) -> (StatusCode, Vec<ReleaseView>) {
    let seen = Arc::new(AtRelease::default());
    worker.set_completion_sink(Some(Arc::clone(&seen) as Arc<dyn RequestCompletionSink>));
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
    router.retry_config = RetryConfig {
        max_retries: 1,
        ..Default::default()
    };
    let status = send(&router, path, "audio/wav").await;
    let seen = std::mem::take(&mut *seen.0.lock());
    (status, seen)
}

async fn send_streamed_and_drain(router: &Router, path: Path) -> StatusCode {
    let response = match path {
        Path::Typed => {
            let tenant = TenantRequestMeta::new(TenantKey::new("tenant"));
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .expect("a streaming chat request");
            router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await
        }
        Path::Streamed => {
            let request = streamed_request(&[b"{\"text\":\"hi\",\"stream\":true}"]);
            router
                .route_streaming_request(request, "/generate", false)
                .await
                .expect("streamed path accepts request")
        }
        Path::Transcription => {
            let body = TranscriptionRequest {
                model: "m".to_owned(),
                stream: Some(true),
                ..Default::default()
            };
            let audio = AudioFile {
                bytes: Bytes::from_static(b"RIFF-clip"),
                file_name: "clip.wav".to_owned(),
                content_type: Some("audio/wav".to_owned()),
            };
            router
                .route_multipart_transcription(
                    None,
                    None,
                    &body,
                    audio,
                    "/v1/audio/transcriptions",
                    UNKNOWN_MODEL_ID,
                )
                .await
        }
    };
    let status = response.status();
    let _ = to_bytes(response.into_body(), 1024 * 1024).await;
    status
}

#[expect(
    clippy::disallowed_methods,
    reason = "test-only TCP stub; ends with the test runtime"
)]
async fn spawn_raw_stub(reply: &'static [u8], hold_open: bool) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                if !reply.is_empty() {
                    let _ = sock.write_all(reply).await;
                }
                if hold_open {
                    std::future::pending::<()>().await;
                }
                let _ = sock.shutdown().await;
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn a_failed_request_opens_the_breaker_before_its_place_comes_back() {
    let refused = RefusedAddress::reserve();
    let dead = format!("http://{}", refused.addr());
    let cut = spawn_close_after_headers_stub().await;
    for path in [Path::Typed, Path::Streamed, Path::Transcription] {
        for url in [&dead, &cut] {
            let (_, seen) = view_at_release(fragile_worker(url), path).await;
            assert_eq!(seen.len(), 1, "{path:?} {url}");
            assert_eq!(seen[0].breaker, CircuitState::Open, "{path:?} {url}");
        }
    }
}

#[tokio::test]
async fn an_answer_ends_a_breakers_trial_before_its_place_comes_back() {
    let url = answering_worker().await;
    for path in [Path::Typed, Path::Streamed, Path::Transcription] {
        let (status, seen) = view_at_release(half_open_worker(&url), path).await;
        assert_eq!(status, StatusCode::OK, "{path:?}");
        assert_eq!(seen.len(), 1, "{path:?}");
        assert_eq!(seen[0].breaker, CircuitState::Closed, "{path:?}");
        assert!(seen[0].available, "{path:?}");
    }
}

#[tokio::test]
async fn a_failed_request_cools_the_http_worker_before_its_place_comes_back() {
    let refused = RefusedAddress::reserve();
    let dead = format!("http://{}", refused.addr());
    let closed_before_head = spawn_raw_stub(b"", false).await;
    let cut_length = spawn_close_after_headers_stub().await;
    let cut_chunked = spawn_raw_stub(
        b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ntransfer-encoding: chunked\r\n\r\n10\r\n{\"a\":",
        false,
    )
    .await;
    for path in [Path::Typed, Path::Streamed, Path::Transcription] {
        for (kind, url) in [
            ("refused", &dead),
            ("closed before head", &closed_before_head),
            ("length cut", &cut_length),
            ("chunked cut", &cut_chunked),
        ] {
            let (_, seen) = view_at_release(default_http_worker(url, None), path).await;
            assert_eq!(seen.len(), 1, "{path:?} {kind}");
            assert_eq!(seen[0].breaker, CircuitState::Closed, "{path:?} {kind}");
            assert!(!seen[0].available, "{path:?} {kind}");
            assert_eq!(
                seen[0].stall,
                Some(StallReason::Unreachable),
                "{path:?} {kind}"
            );
        }
    }
}

#[tokio::test]
async fn a_cut_streamed_body_cools_the_http_worker_before_its_place_comes_back() {
    let cut_sse = spawn_raw_stub(
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n18\r\ndata: {\"ok\":true}\n\n",
        false,
    )
    .await;
    for path in [Path::Typed, Path::Streamed, Path::Transcription] {
        let worker = default_http_worker(&cut_sse, None);
        let seen = Arc::new(AtRelease::default());
        worker.set_completion_sink(Some(Arc::clone(&seen) as Arc<dyn RequestCompletionSink>));
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
        let status = send_streamed_and_drain(&router, path).await;
        assert_eq!(status, StatusCode::OK, "{path:?}");
        let seen = std::mem::take(&mut *seen.0.lock());
        assert_eq!(seen.len(), 1, "{path:?}");
        assert_eq!(seen[0].breaker, CircuitState::Closed, "{path:?}");
        assert!(!seen[0].available, "{path:?}");
        assert_eq!(seen[0].stall, Some(StallReason::Unreachable), "{path:?}");
    }
}

#[tokio::test]
async fn http_status_timeout_and_refusal_do_not_cool_the_worker() {
    let status_500 = spawn_raw_stub(
        b"HTTP/1.1 500 Internal Server Error\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}",
        false,
    )
    .await;
    let slow = spawn_raw_stub(b"", true).await;
    let garbage = spawn_raw_stub(b"NOT_HTTP\r\n\r\n", false).await;
    let fast_timeout = http_client_builder()
        .timeout(Duration::from_millis(50))
        .build()
        .expect("timeout client");
    for path in [Path::Typed, Path::Streamed, Path::Transcription] {
        for (kind, url, client) in [
            ("500 status", &status_500, None),
            ("request timeout", &slow, Some(fast_timeout.clone())),
            ("malformed http", &garbage, None),
        ] {
            let (_, seen) = view_at_release(default_http_worker(url, client), path).await;
            assert_eq!(seen.len(), 1, "{path:?} {kind}");
            assert!(seen[0].available, "{path:?} {kind}");
            assert_eq!(seen[0].stall, None, "{path:?} {kind}");
        }
    }

    // Local refusal on streamed body size limit leaves the worker in rotation.
    let worker = default_http_worker(&status_500, None);
    let seen = Arc::new(AtRelease::default());
    worker.set_completion_sink(Some(Arc::clone(&seen) as Arc<dyn RequestCompletionSink>));
    let router = streaming_router(PolicyConfig::RoundRobin, 4, vec![worker]);
    let req = streamed_request(&[b"{\"text\":\"too large\"}"]);
    let resp = router
        .route_streaming_request(req, "/generate", false)
        .await
        .expect("streamed path returns 413");
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let seen = std::mem::take(&mut *seen.0.lock());
    assert_eq!(seen.len(), 1);
    assert!(seen[0].available);
    assert_eq!(seen[0].stall, None);
}

#[derive(Debug)]
struct PanicOnce(AtomicBool);

impl WorkerReadinessObserver for PanicOnce {
    fn on_readiness_changed(&self) {
        assert!(!self.0.swap(false, Ordering::AcqRel), "observer failed");
    }
}

#[tokio::test(start_paused = true)]
async fn an_http_workers_cooldown_ends_on_time_across_replacement_removal_and_panic() {
    let cooldown = Duration::from_millis(2_500);
    let build = |url: &str| -> Arc<dyn Worker> {
        let w = default_http_worker(url, None);
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    // Start under a panicking observer, replace with a new HTTP handle, and confirm expiry.
    let old = build("http://http-worker:8000");
    let rt = old.runtime_state().expect("runtime");
    let _obs = rt.register_readiness_observer(Arc::new(PanicOnce(AtomicBool::new(true))));
    assert!(catch_unwind(AssertUnwindSafe(|| {
        on_request_transport_failure(&old, "connect failed");
    }))
    .is_err());
    assert!(!old.is_available());
    let new = build("http://http-worker:8000");
    assert!(new.inherit_shared_state_from(old.as_ref()));
    old.abort_background_tasks();
    assert!(!new.is_available());
    tokio::time::advance(cooldown).await;
    tokio::task::yield_now().await;
    assert!(new.is_available());
    assert_eq!(new.stall_reason(), None);

    // Removal: timer clears the runtime fact silently and drops the handle.
    let gone = build("http://http-removed:8000");
    let gone_rt = gone.runtime_state().expect("runtime");
    on_request_transport_failure(&gone, "connection lost");
    let published = gone_rt.published_state();
    gone.abort_background_tasks();
    let weak = Arc::downgrade(&gone);
    drop(gone);
    tokio::time::advance(cooldown).await;
    tokio::task::yield_now().await;
    assert_eq!(gone_rt.stall_reason(), None);
    assert_eq!(gone_rt.published_state(), published);
    assert!(weak.upgrade().is_none());
}

#[expect(
    clippy::disallowed_methods,
    reason = "test-only h2 peer; ends with the test"
)]
async fn spawn_h2_stub(reset_stream: bool) -> (String, oneshot::Sender<()>) {
    use smg_grpc_client::h2;

    let (cut_tx, cut_rx) = oneshot::channel();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("h2 connection");
        let mut peer = h2::server::handshake(socket).await.expect("h2 handshake");
        let (_req, mut respond) = peer.accept().await.expect("call").expect("request");
        if reset_stream {
            respond.send_reset(h2::Reason::INTERNAL_ERROR);
            let _ = std::future::poll_fn(|cx| peer.poll_closed(cx)).await;
        } else {
            let mut body = respond
                .send_response(http::Response::new(()), false)
                .expect("h2 headers");
            let _ = body.send_data(Bytes::from_static(b"part"), false);
            tokio::select! {
                _ = std::future::poll_fn(|cx| peer.poll_closed(cx)) => {}
                _ = cut_rx => {}
            }
            drop((body, peer));
        }
    });
    (format!("http://{addr}"), cut_tx)
}

#[tokio::test]
async fn only_a_lost_or_refused_http_connection_is_a_connection_failure() {
    let client = http_client_builder().build().expect("http client");
    let timeout_client = http_client_builder()
        .timeout(Duration::from_millis(50))
        .build()
        .expect("timeout client");
    let h2_client = http_client_builder()
        .http2_prior_knowledge()
        .build()
        .expect("h2 client");

    let refused = RefusedAddress::reserve();
    let refused_err = client
        .get(format!("http://{}", refused.addr()))
        .send()
        .await
        .expect_err("refused");
    assert_eq!(connection_failure(&refused_err), Some("connect failed"));

    let closed_url = spawn_raw_stub(b"", false).await;
    let closed_err = client
        .get(&closed_url)
        .send()
        .await
        .expect_err("closed before head");
    assert_eq!(connection_failure(&closed_err), Some("connection lost"));

    let cut_url = spawn_close_after_headers_stub().await;
    let cut_err = client
        .get(&cut_url)
        .send()
        .await
        .expect("head")
        .bytes()
        .await
        .expect_err("length cut");
    assert_eq!(connection_failure(&cut_err), Some("connection lost"));

    let bad_chunk_url = spawn_raw_stub(
        b"HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\n\r\nZZZ\r\n",
        false,
    )
    .await;
    let bad_chunk_err = client
        .get(&bad_chunk_url)
        .send()
        .await
        .expect("head")
        .bytes()
        .await
        .expect_err("invalid chunk");
    assert_eq!(connection_failure(&bad_chunk_err), None);

    let parse_url = spawn_raw_stub(b"NOT_HTTP\r\n\r\n", false).await;
    let parse_err = client
        .get(&parse_url)
        .send()
        .await
        .expect_err("malformed head");
    assert_eq!(connection_failure(&parse_err), None);

    let slow_url = spawn_raw_stub(b"", true).await;
    let timeout_err = timeout_client
        .get(&slow_url)
        .send()
        .await
        .expect_err("request timeout");
    assert_eq!(connection_failure(&timeout_err), None);

    let (h2_cut_url, cut_tx) = spawn_h2_stub(false).await;
    let h2_resp = h2_client.get(&h2_cut_url).send().await.expect("h2 head");
    let _ = cut_tx.send(());
    let h2_cut_err = h2_resp.bytes().await.expect_err("h2 body cut");
    assert_eq!(connection_failure(&h2_cut_err), Some("connection lost"));

    let (h2_reset_url, _reset_tx) = spawn_h2_stub(true).await;
    let h2_reset_err = h2_client
        .get(&h2_reset_url)
        .send()
        .await
        .expect_err("h2 reset");
    assert_eq!(connection_failure(&h2_reset_err), None);
}

#[tokio::test]
async fn a_dead_http_worker_leaves_a_two_worker_pool_so_following_requests_hit_the_survivor() {
    let refused = RefusedAddress::reserve();
    let dead_url = format!("http://{}", refused.addr());
    let live_url = answering_worker().await;
    let mut router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            default_http_worker(&dead_url, None),
            default_http_worker(&live_url, None),
        ],
    );
    router.retry_config = RetryConfig {
        max_retries: 1,
        ..Default::default()
    };

    let mut statuses = Vec::new();
    for _ in 0..6 {
        statuses.push(send(&router, Path::Typed, "audio/wav").await);
    }
    let failures = statuses.iter().filter(|&&s| s != StatusCode::OK).count();
    assert_eq!(
        failures, 1,
        "only the first hit on dead worker fails: {statuses:?}"
    );
}

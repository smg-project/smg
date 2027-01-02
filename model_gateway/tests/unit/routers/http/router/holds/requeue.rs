use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use axum::http::header::{CONTENT_TYPE, RETRY_AFTER};
use futures_util::stream;
use http_body_util::BodyExt;
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::{
    model_card::ModelCard,
    transcription::{AudioFile, TranscriptionRequest},
};
use serde_json::{json, Value};
use smg_grand_central::document::PolicySpec;
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    test_support::no_health_check,
};
use tokio::sync::Notify;

use super::{asking, engine_rows, streaming_router_with_registry, until, *};
use crate::{
    middleware::{AuthenticatedTenantId, HEADER_X_SMG_PREEMPTED},
    rate_limit::{RateLimitBackend, RateLimitManager, ReserveOutcome, ReserveRequest},
    routers::http::token_estimate::UsageSettlement,
};

#[derive(Default)]
struct CountingRateLimitBackend {
    reserve_calls: AtomicUsize,
    settle_calls: AtomicUsize,
    close_calls: AtomicUsize,
    abandon_calls: AtomicUsize,
}

#[async_trait]
impl RateLimitBackend for CountingRateLimitBackend {
    async fn reserve(&self, _request: ReserveRequest<'_>) -> ReserveOutcome {
        self.reserve_calls.fetch_add(1, Ordering::SeqCst);
        ReserveOutcome::Admitted
    }

    async fn settle_success(&self, _request_charge_id: uuid::Uuid, _usage: UsageSettlement) {
        self.settle_calls.fetch_add(1, Ordering::SeqCst);
    }

    async fn close_reserved_only(&self, _request_charge_id: uuid::Uuid) {
        self.close_calls.fetch_add(1, Ordering::SeqCst);
    }

    async fn abandon(&self, _request_charge_id: uuid::Uuid) {
        self.abandon_calls.fetch_add(1, Ordering::SeqCst);
    }
}

struct DropSignal {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl DropSignal {
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for DropSignal {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::SeqCst);
        }
    }
}

#[derive(Clone)]
struct CallGate {
    call: usize,
    send_first_sse: bool,
    arrived: Arc<Notify>,
    release: Arc<Notify>,
    cancelled: Option<Arc<AtomicBool>>,
}

const CHAT_JSON: &str = r#"{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2}}"#;
const SSE_FIRST: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n";
const SSE_USAGE: &str =
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n";
const SSE_DONE: &str = "data: [DONE]\n\n";

fn preempt_spec(timeout_ms: u64, preemptible: &str) -> PolicySpec {
    serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": timeout_ms, "preemptible": preemptible },
                        { "size": 4, "timeout_ms": timeout_ms, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("valid preemption spec")
}

fn interactive_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-priority", HeaderValue::from_static("interactive"));
    headers
}

fn caller_meta(name: &str) -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new(name))
        .with_extension(AuthenticatedTenantId::new(Arc::from(name)))
}

fn worker_with_breaker(url: &str, failure_threshold: u32) -> BasicWorker {
    BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold,
            ..CircuitBreakerConfig::DEFAULT
        })
        .models(vec![ModelCard::new("m")])
        .build()
}

fn build_requeue_router(
    url: &str,
    spec: &PolicySpec,
    failure_threshold: u32,
    rl: Option<Arc<CountingRateLimitBackend>>,
) -> (Arc<Router>, Arc<dyn Worker>) {
    let worker = worker_with_breaker(url, failure_threshold);
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![worker]);
    router.retry_config.max_retries = 1;
    router.max_buffered_request_bytes = 1024;
    router.tenant_token_metrics_enabled = true;
    if let Some(backend) = rl {
        router.rate_limit_manager = Some(Arc::new(RateLimitManager::new(
            backend as Arc<dyn RateLimitBackend>,
        )));
    }
    let engine = engine_under(&router.worker_registry, spec);
    router.policy_registry.set_engine(engine);
    router
        .policy_registry
        .single_pool_holds()
        .set_enabled(true, false);
    let registered = router
        .worker_registry
        .get_by_url(url)
        .expect("registered worker");
    (Arc::new(router), registered)
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test"
)]
async fn spawn_gated_worker(gates: Vec<CallGate>) -> (String, Arc<AtomicUsize>) {
    let seen = Arc::new(AtomicUsize::new(0));
    let gates = Arc::new(gates);
    let seen_chat = Arc::clone(&seen);
    let gates_chat = Arc::clone(&gates);
    let chat = move |body: Bytes| {
        let seen = Arc::clone(&seen_chat);
        let gates = Arc::clone(&gates_chat);
        async move {
            let idx = seen.fetch_add(1, Ordering::SeqCst);
            let asked: Value = serde_json::from_slice(&body).expect("chat json");
            let is_stream = asked["stream"] == json!(true);
            let gate = gates.iter().find(|g| g.call == idx).cloned();
            if is_stream {
                let tail = stream::once(async move {
                    if let Some(g) = gate {
                        let mut signal = g.cancelled.map(DropSignal::new);
                        if !g.send_first_sse {
                            g.arrived.notify_one();
                        }
                        g.release.notified().await;
                        if let Some(s) = signal.as_mut() {
                            s.disarm();
                        }
                        if g.send_first_sse {
                            return format!("{SSE_USAGE}{SSE_DONE}");
                        }
                    }
                    format!("{SSE_FIRST}{SSE_USAGE}{SSE_DONE}")
                });
                let send_first = gates
                    .iter()
                    .find(|g| g.call == idx)
                    .is_some_and(|g| g.send_first_sse);
                let head_notify = gates
                    .iter()
                    .find(|g| g.call == idx && g.send_first_sse)
                    .map(|g| Arc::clone(&g.arrived));
                let frames: Box<dyn Stream<Item = Result<String, Infallible>> + Send + Unpin> =
                    if send_first {
                        let first = stream::once(async move {
                            if let Some(n) = head_notify {
                                n.notify_one();
                            }
                            SSE_FIRST.to_owned()
                        });
                        Box::new(Box::pin(first.chain(tail).map(Ok::<_, Infallible>)))
                    } else {
                        Box::new(Box::pin(tail.map(Ok::<_, Infallible>)))
                    };
                (
                    [(CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(frames),
                )
                    .into_response()
            } else {
                if let Some(g) = gate {
                    let mut signal = g.cancelled.map(DropSignal::new);
                    g.arrived.notify_one();
                    g.release.notified().await;
                    if let Some(s) = signal.as_mut() {
                        s.disarm();
                    }
                }
                ([(CONTENT_TYPE, "application/json")], CHAT_JSON).into_response()
            }
        }
    };
    let seen_tx = Arc::clone(&seen);
    let gates_tx = Arc::clone(&gates);
    let transcribe = move |req: Request<Body>| {
        let seen = Arc::clone(&seen_tx);
        let gates = Arc::clone(&gates_tx);
        async move {
            let body = to_bytes(req.into_body(), 1024 * 1024)
                .await
                .expect("multipart body");
            let is_stream = String::from_utf8_lossy(&body).contains("name=\"stream\"\r\n\r\ntrue");
            let idx = seen.fetch_add(1, Ordering::SeqCst);
            let gate = gates.iter().find(|g| g.call == idx).cloned();
            if is_stream {
                let tail = stream::once(async move {
                    if let Some(g) = gate {
                        let mut signal = g.cancelled.map(DropSignal::new);
                        g.arrived.notify_one();
                        g.release.notified().await;
                        if let Some(s) = signal.as_mut() {
                            s.disarm();
                        }
                    }
                    "data: {\"text\":\"hello\"}\n\ndata: [DONE]\n\n"
                });
                (
                    [(CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(tail.map(Ok::<_, Infallible>)),
                )
                    .into_response()
            } else {
                if let Some(g) = gate {
                    let mut signal = g.cancelled.map(DropSignal::new);
                    g.arrived.notify_one();
                    g.release.notified().await;
                    if let Some(s) = signal.as_mut() {
                        s.disarm();
                    }
                }
                ([(CONTENT_TYPE, "application/json")], r#"{"text":"hello"}"#).into_response()
            }
        }
    };
    let app = axum::Router::new()
        .route("/v1/chat/completions", axum::routing::post(chat))
        .route("/v1/audio/transcriptions", axum::routing::post(transcribe));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback port");
    let addr = listener.local_addr().expect("local addr");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });
    (format!("http://{addr}"), seen)
}

#[tokio::test]
async fn before_first_byte_preempted_http_victim_requeues_and_completes_200_without_charging_breaker(
) {
    let spec = preempt_spec(30_000, "before_first_byte");
    for streaming in [false, true] {
        let arrived = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let cancelled = Arc::new(AtomicBool::new(false));
        let (url, seen) = spawn_gated_worker(vec![CallGate {
            call: 0,
            send_first_sse: false,
            arrived: Arc::clone(&arrived),
            release: Arc::clone(&release),
            cancelled: Some(Arc::clone(&cancelled)),
        }])
        .await;
        let rl = Arc::new(CountingRateLimitBackend::default());
        let (router, worker) = build_requeue_router(&url, &spec, 1, Some(Arc::clone(&rl)));
        tokio::task::yield_now().await;

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let low_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim request driven by this test"
        )]
        let low = tokio::spawn(async move {
            let tenant = caller_meta("low");
            let work = placement::watched(
                &low_router.policy_registry,
                low_router.route_chat(None, &tenant, Arc::new(asking("hello", streaming)), "m"),
            );
            let mut work = std::pin::pin!(work);
            std::future::poll_fn(|cx| {
                ::metrics::with_local_recorder(&recorder, || work.as_mut().poll(cx))
            })
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("victim reaches HTTP worker");

        let high_headers = interactive_headers();
        let high_tenant = caller_meta("high");
        let high_answer = tokio::time::timeout(
            Duration::from_secs(5),
            placement::watched(
                &router.policy_registry,
                router.route_chat(
                    Some(&high_headers),
                    &high_tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            ),
        )
        .await
        .expect("high completes after preempting HTTP victim");
        assert_eq!(
            high_answer.status(),
            StatusCode::OK,
            "streaming={streaming}"
        );

        let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("requeued HTTP victim completes")
            .expect("low task");
        assert_eq!(
            low_answer.status(),
            StatusCode::OK,
            "HTTP victim must requeue and complete 200 (streaming={streaming})"
        );
        if streaming {
            assert_eq!(
                rl.abandon_calls.load(Ordering::SeqCst),
                0,
                "streaming reservation must stay open until body ends"
            );
        }
        let body = low_answer
            .into_body()
            .collect()
            .await
            .expect("victim body")
            .to_bytes();
        let text = String::from_utf8_lossy(&body);
        if streaming {
            assert!(text.contains("data: [DONE]"), "{text}");
        } else {
            assert!(text.contains("\"choices\""), "{text}");
        }

        until("evicted upstream HTTP call cancelled", || {
            cancelled.load(Ordering::SeqCst)
        })
        .await;
        assert_eq!(
            seen.load(Ordering::SeqCst),
            3,
            "victim1 + high + victim2 (streaming={streaming})"
        );
        assert_eq!(
            engine_rows(&router, "smg_policy_admission_preempted_total{"),
            1
        );
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        assert_eq!(
            rl.reserve_calls.load(Ordering::SeqCst),
            2,
            "one reservation for low (reused across requeue) + one for high"
        );
        if streaming {
            until("streaming reservation released on body completion", || {
                rl.abandon_calls.load(Ordering::SeqCst) == 1
            })
            .await;
            assert_eq!(rl.close_calls.load(Ordering::SeqCst), 0);
        } else {
            assert_eq!(rl.settle_calls.load(Ordering::SeqCst), 2);
            assert_eq!(rl.close_calls.load(Ordering::SeqCst), 0);
            assert_eq!(rl.abandon_calls.load(Ordering::SeqCst), 0);
        }

        let rendered = handle.render();
        assert!(
            !rendered
                .lines()
                .any(|line| line.starts_with("smg_worker_errors_total{")),
            "preemption must not charge HTTP worker errors (streaming={streaming}):\n{rendered}"
        );
        assert!(
            !rendered.lines().any(|line| {
                line.starts_with("smg_tenant_token_usage_outcomes_total{")
                    && line.contains(r#"outcome="interrupted""#)
            }),
            "evicted attempt must not record interrupted tenant usage (streaming={streaming}):\n{rendered}"
        );
        assert_eq!(
            router.policy_registry.single_pool_holds().tracked(),
            (0, 0),
            "requeued HTTP victim must release SinglePoolHold on completion (streaming={streaming})"
        );
        release.notify_waiters();
    }
}

#[tokio::test]
async fn before_first_byte_preempted_http_transcription_requeues_and_completes_200() {
    let spec = preempt_spec(30_000, "before_first_byte");
    for streaming in [false, true] {
        let arrived = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let (url, seen) = spawn_gated_worker(vec![CallGate {
            call: 0,
            send_first_sse: false,
            arrived: Arc::clone(&arrived),
            release: Arc::clone(&release),
            cancelled: None,
        }])
        .await;
        let (router, worker) = build_requeue_router(&url, &spec, 1, None);
        tokio::task::yield_now().await;

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let low_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent transcription victim driven by this test"
        )]
        let low = tokio::spawn(async move {
            let tenant = caller_meta("low-tx");
            let req = TranscriptionRequest {
                model: "m".to_owned(),
                stream: Some(streaming),
                ..Default::default()
            };
            let audio = AudioFile {
                bytes: Bytes::from_static(b"RIFF-clip"),
                file_name: "clip.wav".to_owned(),
                content_type: Some("audio/wav".to_owned()),
            };
            let work = placement::watched(
                &low_router.policy_registry,
                low_router.route_audio_transcriptions(None, &tenant, &req, audio, "m"),
            );
            let mut work = std::pin::pin!(work);
            std::future::poll_fn(|cx| {
                ::metrics::with_local_recorder(&recorder, || work.as_mut().poll(cx))
            })
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("transcription victim reaches HTTP worker");

        let high_headers = interactive_headers();
        let high_tenant = caller_meta("high-tx");
        let high_answer = tokio::time::timeout(
            Duration::from_secs(5),
            placement::watched(
                &router.policy_registry,
                router.route_chat(
                    Some(&high_headers),
                    &high_tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            ),
        )
        .await
        .expect("high completes after preempting transcription victim");
        assert_eq!(
            high_answer.status(),
            StatusCode::OK,
            "streaming={streaming}"
        );

        let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("requeued transcription completes")
            .expect("low task");
        assert_eq!(
            low_answer.status(),
            StatusCode::OK,
            "buffered HTTP transcription must requeue and complete 200 (streaming={streaming})"
        );
        let body = low_answer
            .into_body()
            .collect()
            .await
            .expect("transcription body")
            .to_bytes();
        assert!(
            String::from_utf8_lossy(&body).contains("hello"),
            "streaming={streaming}"
        );
        assert_eq!(seen.load(Ordering::SeqCst), 3, "streaming={streaming}");
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        assert!(
            !handle
                .render()
                .lines()
                .any(|line| line.starts_with("smg_worker_errors_total{")),
            "transcription preemption must not charge worker errors"
        );
        release.notify_waiters();
    }
}

#[tokio::test]
async fn post_first_byte_http_stream_is_never_preempted_or_requeued() {
    for mode in ["before_first_byte", "always"] {
        let spec = preempt_spec(30_000, mode);
        let sent_first = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let (url, seen) = spawn_gated_worker(vec![CallGate {
            call: 0,
            send_first_sse: true,
            arrived: Arc::clone(&sent_first),
            release: Arc::clone(&release),
            cancelled: None,
        }])
        .await;
        let (router, _) = build_requeue_router(&url, &spec, 5, None);
        tokio::task::yield_now().await;

        let low_tenant = caller_meta("low");
        let low_answer = tokio::time::timeout(
            Duration::from_secs(5),
            placement::watched(
                &router.policy_registry,
                router.route_chat(None, &low_tenant, Arc::new(asking("hello", true)), "m"),
            ),
        )
        .await
        .expect("first SSE chunk commits HTTP response");
        assert_eq!(low_answer.status(), StatusCode::OK, "mode={mode}");

        let high_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent high-priority arrival driven by this test"
        )]
        let high = tokio::spawn(async move {
            let headers = interactive_headers();
            let tenant = caller_meta("high");
            placement::watched(
                &high_router.policy_registry,
                high_router.route_chat(
                    Some(&headers),
                    &tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            )
            .await
        });

        until("high waits in queue behind committed stream", || {
            engine_rows(&router, "smg_policy_admission_held{") == 1
        })
        .await;
        assert_eq!(
            engine_rows(&router, "smg_policy_admission_preempted_total{"),
            0,
            "committed stream must never be evicted (mode={mode})"
        );

        release.notify_one();
        let body = low_answer
            .into_body()
            .collect()
            .await
            .expect("low stream body")
            .to_bytes();
        assert!(String::from_utf8_lossy(&body).contains("data: [DONE]"));

        let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
            .await
            .expect("high completes after stream ends")
            .expect("high task");
        assert_eq!(high_answer.status(), StatusCode::OK, "mode={mode}");
        assert_eq!(seen.load(Ordering::SeqCst), 2, "mode={mode}");
        assert_eq!(
            engine_rows(&router, "smg_policy_admission_preempted_total{"),
            0,
            "mode={mode}"
        );
    }
}

#[tokio::test]
async fn requeued_http_victim_client_disconnect_releases_ticket_and_rate_limit() {
    let spec = preempt_spec(30_000, "before_first_byte");
    for streaming in [false, true] {
        let low_arrived = Arc::new(Notify::new());
        let low_release = Arc::new(Notify::new());
        let high_arrived = Arc::new(Notify::new());
        let high_release = Arc::new(Notify::new());
        let (url, seen) = spawn_gated_worker(vec![
            CallGate {
                call: 0,
                send_first_sse: false,
                arrived: Arc::clone(&low_arrived),
                release: Arc::clone(&low_release),
                cancelled: None,
            },
            CallGate {
                call: 1,
                send_first_sse: false,
                arrived: Arc::clone(&high_arrived),
                release: Arc::clone(&high_release),
                cancelled: None,
            },
        ])
        .await;
        let rl = Arc::new(CountingRateLimitBackend::default());
        let (router, _) = build_requeue_router(&url, &spec, 5, Some(Arc::clone(&rl)));
        tokio::task::yield_now().await;

        let low_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim task aborted to simulate disconnect"
        )]
        let low = tokio::spawn(async move {
            let tenant = caller_meta("low");
            placement::watched(
                &low_router.policy_registry,
                low_router.route_chat(None, &tenant, Arc::new(asking("hello", streaming)), "m"),
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), low_arrived.notified())
            .await
            .expect("victim reaches worker");

        let high_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent preemptor holding slot while victim waits"
        )]
        let high = tokio::spawn(async move {
            let headers = interactive_headers();
            let tenant = caller_meta("high");
            placement::watched(
                &high_router.policy_registry,
                high_router.route_chat(
                    Some(&headers),
                    &tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), high_arrived.notified())
            .await
            .expect("high takes freed slot");
        until("victim waits on put-back ticket", || {
            engine_rows(&router, "smg_policy_admission_held{") == 1
        })
        .await;
        assert_eq!(
            router.policy_registry.single_pool_holds().tracked(),
            (1, 1),
            "requeued HTTP victim must arm SinglePoolHold while waiting (streaming={streaming})"
        );
        assert!(router
            .policy_registry
            .single_pool_holds()
            .has_other("m", RoutingPool::GrpcPipelineRegular));
        assert_eq!(rl.abandon_calls.load(Ordering::SeqCst), 0);
        assert_eq!(rl.close_calls.load(Ordering::SeqCst), 0);

        low.abort();
        assert!(low.await.expect_err("aborted victim").is_cancelled());

        until("put-back ticket released on client disconnect", || {
            engine_rows(&router, "smg_policy_admission_held{") == 0
        })
        .await;
        assert_eq!(
            router.policy_registry.single_pool_holds().tracked(),
            (0, 0),
            "disconnect must release SinglePoolHold (streaming={streaming})"
        );
        until("tenant reservation abandoned on disconnect", || {
            rl.abandon_calls.load(Ordering::SeqCst) == 1
        })
        .await;

        high_release.notify_one();
        let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
            .await
            .expect("high completes")
            .expect("high task");
        assert_eq!(
            high_answer.status(),
            StatusCode::OK,
            "streaming={streaming}"
        );
        assert_eq!(seen.load(Ordering::SeqCst), 2, "streaming={streaming}");
        low_release.notify_waiters();
    }
}

#[tokio::test]
async fn requeued_http_victim_expires_with_429_when_queue_timeout_elapses() {
    let spec = preempt_spec(250, "before_first_byte");
    for streaming in [false, true] {
        let low_arrived = Arc::new(Notify::new());
        let low_release = Arc::new(Notify::new());
        let high_arrived = Arc::new(Notify::new());
        let high_release = Arc::new(Notify::new());
        let (url, seen) = spawn_gated_worker(vec![
            CallGate {
                call: 0,
                send_first_sse: false,
                arrived: Arc::clone(&low_arrived),
                release: Arc::clone(&low_release),
                cancelled: None,
            },
            CallGate {
                call: 1,
                send_first_sse: false,
                arrived: Arc::clone(&high_arrived),
                release: Arc::clone(&high_release),
                cancelled: None,
            },
        ])
        .await;
        let rl = Arc::new(CountingRateLimitBackend::default());
        let (router, worker) = build_requeue_router(&url, &spec, 1, Some(Arc::clone(&rl)));
        tokio::task::yield_now().await;

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let low_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim task waiting on expiring put-back ticket"
        )]
        let low = tokio::spawn(async move {
            let tenant = caller_meta("low");
            let work = placement::watched(
                &low_router.policy_registry,
                low_router.route_chat(None, &tenant, Arc::new(asking("hello", streaming)), "m"),
            );
            let mut work = std::pin::pin!(work);
            std::future::poll_fn(|cx| {
                ::metrics::with_local_recorder(&recorder, || work.as_mut().poll(cx))
            })
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), low_arrived.notified())
            .await
            .expect("victim reaches worker");

        let high_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent preemptor holding slot until victim times out"
        )]
        let high = tokio::spawn(async move {
            let headers = interactive_headers();
            let tenant = caller_meta("high");
            placement::watched(
                &high_router.policy_registry,
                high_router.route_chat(
                    Some(&headers),
                    &tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), high_arrived.notified())
            .await
            .expect("high takes freed slot");

        let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("requeued victim expires")
            .expect("low task");
        assert_eq!(
            low_answer.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "streaming={streaming}"
        );
        assert_eq!(
            extract_error_code_from_response(&low_answer),
            placement::HOLD_TIMEOUT_CODE,
            "streaming={streaming}"
        );
        assert!(
            low_answer.headers().contains_key(RETRY_AFTER),
            "429 hold timeout must carry Retry-After"
        );
        assert_eq!(rl.close_calls.load(Ordering::SeqCst), 1);
        assert_eq!(rl.abandon_calls.load(Ordering::SeqCst), 0);
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        assert!(
            !handle
                .render()
                .lines()
                .any(|line| line.starts_with("smg_worker_errors_total{")),
            "timeout after eviction must not charge worker errors"
        );

        high_release.notify_one();
        let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
            .await
            .expect("high completes")
            .expect("high task");
        assert_eq!(
            high_answer.status(),
            StatusCode::OK,
            "streaming={streaming}"
        );
        assert_eq!(seen.load(Ordering::SeqCst), 2, "streaming={streaming}");
        low_release.notify_waiters();
    }
}

#[tokio::test]
async fn requeued_http_victim_is_not_evicted_a_second_time() {
    let spec = preempt_spec(30_000, "before_first_byte");
    let first_arrived = Arc::new(Notify::new());
    let first_release = Arc::new(Notify::new());
    let second_arrived = Arc::new(Notify::new());
    let second_release = Arc::new(Notify::new());
    let (url, seen) = spawn_gated_worker(vec![
        CallGate {
            call: 0,
            send_first_sse: false,
            arrived: Arc::clone(&first_arrived),
            release: Arc::clone(&first_release),
            cancelled: None,
        },
        CallGate {
            call: 2,
            send_first_sse: false,
            arrived: Arc::clone(&second_arrived),
            release: Arc::clone(&second_release),
            cancelled: None,
        },
    ])
    .await;
    let (router, _) = build_requeue_router(&url, &spec, 5, None);
    tokio::task::yield_now().await;

    let low_router = Arc::clone(&router);
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent victim task driven by this test"
    )]
    let low = tokio::spawn(async move {
        let tenant = caller_meta("low");
        placement::watched(
            &low_router.policy_registry,
            low_router.route_chat(None, &tenant, Arc::new(asking("hello", false)), "m"),
        )
        .await
    });

    tokio::time::timeout(Duration::from_secs(5), first_arrived.notified())
        .await
        .expect("victim attempt 1 reaches worker");

    let high1_headers = interactive_headers();
    let high1_tenant = caller_meta("high1");
    let high1_answer = tokio::time::timeout(
        Duration::from_secs(5),
        placement::watched(
            &router.policy_registry,
            router.route_chat(
                Some(&high1_headers),
                &high1_tenant,
                Arc::new(asking("urgent-1", false)),
                "m",
            ),
        ),
    )
    .await
    .expect("high1 completes after evicting victim");
    assert_eq!(high1_answer.status(), StatusCode::OK);

    tokio::time::timeout(Duration::from_secs(5), second_arrived.notified())
        .await
        .expect("requeued victim attempt 2 reaches worker");

    let high2_router = Arc::clone(&router);
    #[expect(
        clippy::disallowed_methods,
        reason = "second high-priority arrival testing single-requeue bound"
    )]
    let high2 = tokio::spawn(async move {
        let headers = interactive_headers();
        let tenant = caller_meta("high2");
        placement::watched(
            &high2_router.policy_registry,
            high2_router.route_chat(
                Some(&headers),
                &tenant,
                Arc::new(asking("urgent-2", false)),
                "m",
            ),
        )
        .await
    });

    until("high2 waits behind non-preemptible requeued victim", || {
        engine_rows(&router, "smg_policy_admission_held{") == 1
    })
    .await;
    assert_eq!(
        engine_rows(&router, "smg_policy_admission_preempted_total{"),
        1,
        "requeued victim must never be evicted a second time"
    );

    second_release.notify_one();
    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("victim attempt 2 completes")
        .expect("low task");
    assert_eq!(low_answer.status(), StatusCode::OK);

    let high2_answer = tokio::time::timeout(Duration::from_secs(5), high2)
        .await
        .expect("high2 completes after victim")
        .expect("high2 task");
    assert_eq!(high2_answer.status(), StatusCode::OK);
    assert_eq!(seen.load(Ordering::SeqCst), 4);
    assert_eq!(
        engine_rows(&router, "smg_policy_admission_preempted_total{"),
        1
    );
    first_release.notify_waiters();
}

#[tokio::test]
async fn client_rid_http_victim_returns_503_instead_of_requeueing_while_omitted_rid_requeues() {
    let spec = preempt_spec(30_000, "before_first_byte");
    for explicit_rid in [Some("client-fixed-rid"), None] {
        let arrived = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let (url, seen) = spawn_gated_worker(vec![CallGate {
            call: 0,
            send_first_sse: false,
            arrived: Arc::clone(&arrived),
            release: Arc::clone(&release),
            cancelled: None,
        }])
        .await;
        let (router, _) = build_requeue_router(&url, &spec, 5, None);
        tokio::task::yield_now().await;

        let low_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim request driven by this test"
        )]
        let low = tokio::spawn(async move {
            let tenant = caller_meta("low");
            let mut req = asking("hello", false);
            req.rid = explicit_rid.map(str::to_owned);
            placement::watched(
                &low_router.policy_registry,
                low_router.route_chat(None, &tenant, Arc::new(req), "m"),
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("victim reaches HTTP worker");

        let high_headers = interactive_headers();
        let high_tenant = caller_meta("high");
        let high_answer = tokio::time::timeout(
            Duration::from_secs(5),
            placement::watched(
                &router.policy_registry,
                router.route_chat(
                    Some(&high_headers),
                    &high_tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            ),
        )
        .await
        .expect("high completes after preempting victim");
        assert_eq!(high_answer.status(), StatusCode::OK);

        let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("victim resolves")
            .expect("low task");
        if explicit_rid.is_some() {
            assert_eq!(
                low_answer.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "explicit client rid must return 503 instead of re-queueing"
            );
            assert_eq!(
                extract_error_code_from_response(&low_answer),
                placement::PREEMPTED_CODE
            );
            assert_eq!(
                low_answer.headers().get(HEADER_X_SMG_PREEMPTED),
                Some(&HeaderValue::from_static("true"))
            );
            assert_eq!(
                low_answer.headers().get(RETRY_AFTER),
                Some(&HeaderValue::from_static("1"))
            );
            assert_eq!(seen.load(Ordering::SeqCst), 2, "victim1 + high only");
        } else {
            assert_eq!(
                low_answer.status(),
                StatusCode::OK,
                "omitted rid must requeue and complete 200"
            );
            assert_eq!(seen.load(Ordering::SeqCst), 3, "victim1 + high + victim2");
        }
        release.notify_waiters();
    }
}

#[tokio::test]
async fn background_responses_request_is_not_preempted_or_resubmitted() {
    let spec = preempt_spec(30_000, "before_first_byte");
    let arrived = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let responses_seen = Arc::new(AtomicUsize::new(0));
    let chat_seen = Arc::new(AtomicUsize::new(0));

    let resp_arrived = Arc::clone(&arrived);
    let resp_release = Arc::clone(&release);
    let resp_count = Arc::clone(&responses_seen);
    let responses = move || {
        let arrived = Arc::clone(&resp_arrived);
        let release = Arc::clone(&resp_release);
        let count = Arc::clone(&resp_count);
        async move {
            let idx = count.fetch_add(1, Ordering::SeqCst);
            if idx == 0 {
                arrived.notify_one();
                release.notified().await;
            }
            (
                [(CONTENT_TYPE, "application/json")],
                r#"{"id":"resp_bg_1","status":"queued"}"#,
            )
                .into_response()
        }
    };
    let chat_count = Arc::clone(&chat_seen);
    let chat = move || {
        let count = Arc::clone(&chat_count);
        async move {
            count.fetch_add(1, Ordering::SeqCst);
            ([(CONTENT_TYPE, "application/json")], CHAT_JSON).into_response()
        }
    };
    let app = axum::Router::new()
        .route("/v1/responses", axum::routing::post(responses))
        .route("/v1/chat/completions", axum::routing::post(chat));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback port");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });

    let (router, _) = build_requeue_router(&url, &spec, 5, None);
    tokio::task::yield_now().await;

    let low_router = Arc::clone(&router);
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent background responses request driven by this test"
    )]
    let low = tokio::spawn(async move {
        let tenant = caller_meta("low");
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "m",
            "input": "hello",
            "background": true,
        }))
        .expect("background responses request");
        placement::watched(
            &low_router.policy_registry,
            low_router.route_responses(None, &tenant, req, "m"),
        )
        .await
    });

    tokio::time::timeout(Duration::from_secs(5), arrived.notified())
        .await
        .expect("background responses request reaches worker");

    let high_router = Arc::clone(&router);
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent high-priority arrival testing background preemption protection"
    )]
    let high = tokio::spawn(async move {
        let headers = interactive_headers();
        let tenant = caller_meta("high");
        placement::watched(
            &high_router.policy_registry,
            high_router.route_chat(
                Some(&headers),
                &tenant,
                Arc::new(asking("urgent", false)),
                "m",
            ),
        )
        .await
    });

    until("high either waits in hold or preempts", || {
        engine_rows(&router, "smg_policy_admission_held{") == 1
            || engine_rows(&router, "smg_policy_admission_preempted_total{") == 1
    })
    .await;
    assert_eq!(
        engine_rows(&router, "smg_policy_admission_preempted_total{"),
        0,
        "background Responses request must never be preempted"
    );
    assert_eq!(
        engine_rows(&router, "smg_policy_admission_held{"),
        1,
        "high-priority request must wait behind background Responses request"
    );

    release.notify_one();
    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("background responses finishes")
        .expect("low task");
    assert_eq!(low_answer.status(), StatusCode::OK);
    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high finishes after background responses")
        .expect("high task");
    assert_eq!(high_answer.status(), StatusCode::OK);
    assert_eq!(
        responses_seen.load(Ordering::SeqCst),
        1,
        "background Responses job must be submitted only once"
    );
    assert_eq!(chat_seen.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn streaming_failed_head_with_stalled_body_fails_over_and_settles_500_without_waiting_for_frame(
) {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy", "not-tried"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 30_000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("valid preemption spec");

    for fail_status in [
        StatusCode::SERVICE_UNAVAILABLE,
        StatusCode::INTERNAL_SERVER_ERROR,
    ] {
        let call_idx = Arc::new(AtomicUsize::new(0));
        let w1_seen = Arc::new(AtomicUsize::new(0));
        let w2_seen = Arc::new(AtomicUsize::new(0));

        let make_worker_app = |seen: Arc<AtomicUsize>| {
            let call_idx = Arc::clone(&call_idx);
            axum::Router::new().route(
                "/v1/chat/completions",
                axum::routing::post(move || {
                    let call_idx = Arc::clone(&call_idx);
                    let seen = Arc::clone(&seen);
                    async move {
                        seen.fetch_add(1, Ordering::SeqCst);
                        if call_idx.fetch_add(1, Ordering::SeqCst) == 0 {
                            (
                                fail_status,
                                [(CONTENT_TYPE, "application/json")],
                                Body::from_stream(stream::pending::<Result<Bytes, Infallible>>()),
                            )
                                .into_response()
                        } else {
                            let body = format!("{SSE_FIRST}{SSE_USAGE}{SSE_DONE}");
                            (
                                [(CONTENT_TYPE, "text/event-stream")],
                                Body::from_stream(stream::once(async move {
                                    Ok::<_, Infallible>(body)
                                })),
                            )
                                .into_response()
                        }
                    }
                }),
            )
        };
        let w1_app = make_worker_app(Arc::clone(&w1_seen));
        let w2_app = make_worker_app(Arc::clone(&w2_seen));
        let w1_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("w1 port");
        let w2_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("w2 port");
        let w1_url = format!("http://{}", w1_listener.local_addr().expect("w1 addr"));
        let w2_url = format!("http://{}", w2_listener.local_addr().expect("w2 addr"));
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub servers live for the duration of the test"
        )]
        {
            tokio::spawn(async move {
                axum::serve(w1_listener, w1_app).await.expect("w1 stub");
            });
            tokio::spawn(async move {
                axum::serve(w2_listener, w2_app).await.expect("w2 stub");
            });
        }

        let mut router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![
                worker_with_breaker(&w1_url, 5),
                worker_with_breaker(&w2_url, 5),
            ],
        );
        router.retry_config.max_retries = 2;
        router.retry_config.initial_backoff_ms = 1;
        router.retry_config.max_backoff_ms = 1;
        router.max_buffered_request_bytes = 1024;
        let engine = engine_under(&router.worker_registry, &spec);
        router.policy_registry.set_engine(engine);
        router
            .policy_registry
            .single_pool_holds()
            .set_enabled(true, false);
        tokio::task::yield_now().await;

        let tenant = caller_meta("low");
        let answer = tokio::time::timeout(
            Duration::from_secs(2),
            placement::watched(
                &router.policy_registry,
                router.route_chat(None, &tenant, Arc::new(asking("hello", true)), "m"),
            ),
        )
        .await
        .unwrap_or_else(|_| {
            panic!("streaming {fail_status} with stalled body must fail over without waiting for first frame")
        });
        assert_eq!(answer.status(), StatusCode::OK, "status={fail_status}");
        assert_eq!(w1_seen.load(Ordering::SeqCst), 1, "status={fail_status}");
        assert_eq!(w2_seen.load(Ordering::SeqCst), 1, "status={fail_status}");
    }

    // Single worker returning 500 with a stalled body must settle non-retryable immediately
    // rather than parking in PendingFirstFrame where eviction would replay it on the same worker.
    let single_seen = Arc::new(AtomicUsize::new(0));
    let single_count = Arc::clone(&single_seen);
    let single_app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let count = Arc::clone(&single_count);
            async move {
                count.fetch_add(1, Ordering::SeqCst);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    [(CONTENT_TYPE, "application/json")],
                    Body::from_stream(stream::pending::<Result<Bytes, Infallible>>()),
                )
                    .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("single port");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test"
    )]
    tokio::spawn(async move {
        axum::serve(listener, single_app)
            .await
            .expect("single stub");
    });
    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![worker_with_breaker(&url, 5)],
    );
    router.retry_config.max_retries = 2;
    router.retry_config.initial_backoff_ms = 1;
    router.retry_config.max_backoff_ms = 1;
    router.max_buffered_request_bytes = 1024;
    let engine = engine_under(&router.worker_registry, &spec);
    router.policy_registry.set_engine(engine);
    router
        .policy_registry
        .single_pool_holds()
        .set_enabled(true, false);
    tokio::task::yield_now().await;

    let tenant = caller_meta("low");
    let answer = tokio::time::timeout(
        Duration::from_secs(2),
        placement::watched(
            &router.policy_registry,
            router.route_chat(None, &tenant, Arc::new(asking("hello", true)), "m"),
        ),
    )
    .await
    .expect("single-worker streaming 500 must settle without waiting for body frame");
    assert_eq!(answer.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(single_seen.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn forwarded_rid_in_transcription_systemone_and_decisions_returns_503_without_requeue() {
    #[derive(Clone, Copy, Debug)]
    enum RidKind {
        Transcription,
        SystemOne,
        Decisions,
    }

    let spec = preempt_spec(30_000, "before_first_byte");
    for kind in [
        RidKind::Transcription,
        RidKind::SystemOne,
        RidKind::Decisions,
    ] {
        let arrived = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let seen = Arc::new(AtomicUsize::new(0));
        let forwarded_rid = Arc::new(AtomicBool::new(false));

        let make_handler = |needle: &'static str| {
            let arrived = Arc::clone(&arrived);
            let release = Arc::clone(&release);
            let seen = Arc::clone(&seen);
            let forwarded_rid = Arc::clone(&forwarded_rid);
            move |req: Request<Body>| {
                let arrived = Arc::clone(&arrived);
                let release = Arc::clone(&release);
                let seen = Arc::clone(&seen);
                let forwarded_rid = Arc::clone(&forwarded_rid);
                async move {
                    let body = to_bytes(req.into_body(), 1024 * 1024)
                        .await
                        .expect("request body");
                    if String::from_utf8_lossy(&body).contains(needle) {
                        forwarded_rid.store(true, Ordering::SeqCst);
                    }
                    let idx = seen.fetch_add(1, Ordering::SeqCst);
                    if idx == 0 {
                        arrived.notify_one();
                        release.notified().await;
                    }
                    ([(CONTENT_TYPE, "application/json")], r#"{"ok":true}"#).into_response()
                }
            }
        };
        let chat_seen = Arc::clone(&seen);
        let chat = move || {
            let seen = Arc::clone(&chat_seen);
            async move {
                seen.fetch_add(1, Ordering::SeqCst);
                ([(CONTENT_TYPE, "application/json")], CHAT_JSON).into_response()
            }
        };
        let app = axum::Router::new()
            .route(
                "/v1/audio/transcriptions",
                axum::routing::post(make_handler("tx-rid")),
            )
            .route(
                "/v1/systemone",
                axum::routing::post(make_handler("sys-rid")),
            )
            .route(
                "/v1/decisions",
                axum::routing::post(make_handler("dec-rid")),
            )
            .route("/v1/chat/completions", axum::routing::post(chat));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback port");
        let url = format!("http://{}", listener.local_addr().expect("local addr"));
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serves");
        });

        let worker = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .models(vec![ModelCard::new("m")])
            .build();
        let mut router =
            streaming_router_with_registry(Arc::new(engine_registry()), 1024 * 1024, vec![worker]);
        router.retry_config.max_retries = 1;
        router.max_buffered_request_bytes = 1024;
        let engine = engine_under(&router.worker_registry, &spec);
        router.policy_registry.set_engine(engine);
        router
            .policy_registry
            .single_pool_holds()
            .set_enabled(true, false);
        let router = Arc::new(router);
        tokio::task::yield_now().await;

        let low_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim request driven by this test"
        )]
        let low = tokio::spawn(async move {
            let tenant = caller_meta("low");
            match kind {
                RidKind::Transcription => {
                    let body = TranscriptionRequest {
                        model: "m".to_string(),
                        other: vec![("rid".to_string(), "tx-rid".to_string())],
                        ..Default::default()
                    };
                    let audio = AudioFile {
                        bytes: Bytes::from_static(b"RIFFdata"),
                        file_name: "a.wav".to_string(),
                        content_type: Some("audio/wav".to_string()),
                    };
                    placement::watched(
                        &low_router.policy_registry,
                        low_router.route_audio_transcriptions(None, &tenant, &body, audio, "m"),
                    )
                    .await
                }
                RidKind::SystemOne => {
                    let body: SystemOneRequest = serde_json::from_value(json!({
                        "model": "m",
                        "state": "The sky is blue.",
                        "questions": { "q1": { "type": "noul", "instructions": "Is it blue?" } },
                        "rid": "sys-rid",
                    }))
                    .expect("systemone request");
                    placement::watched(
                        &low_router.policy_registry,
                        low_router.route_systemone(None, &tenant, body, "m"),
                    )
                    .await
                }
                RidKind::Decisions => {
                    let body: DecisionsRequest = serde_json::from_value(json!({
                        "model": "m",
                        "input": "The sky is blue.",
                        "questions": [{ "type": "predicate", "instructions": "Is the sky blue?" }],
                        "rid": "dec-rid",
                    }))
                    .expect("decisions request");
                    placement::watched(
                        &low_router.policy_registry,
                        low_router.route_decisions(None, &tenant, body, "m"),
                    )
                    .await
                }
            }
        });

        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .unwrap_or_else(|_| panic!("{kind:?} victim reaches worker"));

        let high_headers = interactive_headers();
        let high_tenant = caller_meta("high");
        let high_answer = tokio::time::timeout(
            Duration::from_secs(5),
            placement::watched(
                &router.policy_registry,
                router.route_chat(
                    Some(&high_headers),
                    &high_tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            ),
        )
        .await
        .expect("high completes after preempting victim");
        assert_eq!(high_answer.status(), StatusCode::OK, "kind={kind:?}");

        let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("victim resolves")
            .expect("low task");
        assert_eq!(
            low_answer.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{kind:?} with forwarded rid must return 503 instead of re-queueing"
        );
        assert_eq!(
            extract_error_code_from_response(&low_answer),
            placement::PREEMPTED_CODE,
            "kind={kind:?}"
        );
        assert_eq!(
            low_answer.headers().get(HEADER_X_SMG_PREEMPTED),
            Some(&HeaderValue::from_static("true")),
            "kind={kind:?}"
        );
        assert_eq!(
            low_answer.headers().get(RETRY_AFTER),
            Some(&HeaderValue::from_static("1")),
            "kind={kind:?}"
        );
        assert!(
            forwarded_rid.load(Ordering::SeqCst),
            "{kind:?} must have forwarded rid to worker"
        );
        assert_eq!(
            seen.load(Ordering::SeqCst),
            2,
            "{kind:?}: victim1 + high only (no re-dispatch)"
        );
        release.notify_waiters();
    }
}

#[tokio::test]
async fn requeued_http_victim_sends_shadow_copy_only_once() {
    use smg_grand_central::{
        engine::{InProcess, WorkerData},
        stages::StageRegistry,
    };

    use crate::{
        config::RouterConfig,
        routers::common::copies::{tests::free, Copies},
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "labels": ["lane=live", "lane=trial"] },
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 30_000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{
            "labels": ["lane=live"],
            "profile": "p",
            "admission": "gate",
            "shadow": { "labels": ["lane=trial"], "percent": 100 }
        }]
    }))
    .expect("valid shadow preemption spec");

    let arrived = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (live_url, live_seen) = spawn_gated_worker(vec![CallGate {
        call: 0,
        send_first_sse: false,
        arrived: Arc::clone(&arrived),
        release: Arc::clone(&release),
        cancelled: None,
    }])
    .await;

    let trial_victim_seen = Arc::new(AtomicUsize::new(0));
    let trial_total_seen = Arc::new(AtomicUsize::new(0));
    let tv = Arc::clone(&trial_victim_seen);
    let tt = Arc::clone(&trial_total_seen);
    let trial_app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |body: Bytes| {
            let tv = Arc::clone(&tv);
            let tt = Arc::clone(&tt);
            async move {
                tt.fetch_add(1, Ordering::SeqCst);
                if String::from_utf8_lossy(&body).contains("hello") {
                    tv.fetch_add(1, Ordering::SeqCst);
                }
                ([(CONTENT_TYPE, "application/json")], CHAT_JSON).into_response()
            }
        }),
    );
    let trial_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("trial port");
    let trial_url = format!(
        "http://{}",
        trial_listener.local_addr().expect("trial local addr")
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test"
    )]
    tokio::spawn(async move {
        axum::serve(trial_listener, trial_app)
            .await
            .expect("trial stub");
    });

    let live_worker = BasicWorkerBuilder::new(&live_url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .label("lane", "live")
        .build();
    let trial_worker = BasicWorkerBuilder::new(&trial_url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .models(vec![ModelCard::new("m")])
        .label("lane", "trial")
        .build();

    let mut router = streaming_router_with_registry(
        Arc::new(engine_registry()),
        1024 * 1024,
        vec![live_worker, trial_worker],
    );
    router.retry_config.max_retries = 1;
    router.max_buffered_request_bytes = 1024;
    let config = RouterConfig::default();
    let live_stages = config.stage_table(None);
    let copy_stages = config.stage_table(None);
    let spec_of = move |document: &PolicySpec, stages: &StageRegistry| {
        config
            .hosted_policy(document, stages)
            .expect("document validates")
    };
    let members = Arc::clone(&router.worker_registry);
    let data = WorkerData::of(members, None, None);
    let (engine, task) = InProcess::start(spec_of(&spec, &live_stages), data);
    #[expect(
        clippy::disallowed_methods,
        reason = "test engine task ends with the test runtime"
    )]
    tokio::spawn(task);
    router.policy_registry.set_engine(engine);
    router
        .policy_registry
        .single_pool_holds()
        .set_enabled(true, false);
    let copied = spec.for_copies().expect("shadow spec has copies");
    let copies_workers = Arc::clone(&router.worker_registry);
    let copy_specs = Box::new(move |own: &PolicySpec| Ok(spec_of(own, &copy_stages)));
    let copies = Copies::of(copied, copy_specs, copies_workers, None, None);
    let copies: &'static Copies = router
        .policy_registry
        .copies
        .get_or_init(|| Box::leak(Box::new(copies)));
    let router = Arc::new(router);
    tokio::task::yield_now().await;

    let low_router = Arc::clone(&router);
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent victim request driven by this test"
    )]
    let low = tokio::spawn(async move {
        let tenant = caller_meta("low");
        placement::watched(
            &low_router.policy_registry,
            low_router.route_chat(None, &tenant, Arc::new(asking("hello", false)), "m"),
        )
        .await
    });

    tokio::time::timeout(Duration::from_secs(5), arrived.notified())
        .await
        .expect("victim reaches live worker");
    until("first victim shadow copy finishes before eviction", || {
        trial_victim_seen.load(Ordering::SeqCst) == 1 && free(copies).0 == 1024
    })
    .await;

    let high_headers = interactive_headers();
    let high_tenant = caller_meta("high");
    let high_answer = tokio::time::timeout(
        Duration::from_secs(5),
        placement::watched(
            &router.policy_registry,
            router.route_chat(
                Some(&high_headers),
                &high_tenant,
                Arc::new(asking("urgent", false)),
                "m",
            ),
        ),
    )
    .await
    .expect("high completes after preempting victim");
    assert_eq!(high_answer.status(), StatusCode::OK);

    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("requeued victim completes")
        .expect("low task");
    assert_eq!(low_answer.status(), StatusCode::OK);
    assert_eq!(live_seen.load(Ordering::SeqCst), 3, "low1 + high + low2");

    until("all shadow copies complete", || {
        trial_total_seen.load(Ordering::SeqCst) >= 2 && free(copies).0 == 1024
    })
    .await;
    assert_eq!(
        trial_victim_seen.load(Ordering::SeqCst),
        1,
        "requeued victim must send only one shadow copy"
    );
    release.notify_waiters();
}

#[test]
fn transcription_relay_finishing_before_watcher_polls_discards_breaker_credit_on_eviction_and_publishes_on_commit(
) {
    use std::task::{Context, Poll, Waker};

    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        sync::oneshot,
    };

    use crate::server::http_client_builder;

    let spec = preempt_spec(30_000, "before_first_byte");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    for evict_victim in [true, false] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        ::metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("stub port");
                let url = format!("http://{}", listener.local_addr().expect("local addr"));
                let body_release = Arc::new(Notify::new());
                let (eof_tx, eof_rx) = oneshot::channel::<()>();
                let srv_release = Arc::clone(&body_release);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "short-lived loopback HTTP server for test request"
                )]
                tokio::spawn(async move {
                    let (mut sock, _) = listener.accept().await.expect("accept");
                    let mut buf = [0u8; 512];
                    let _ = sock.read(&mut buf).await;
                    let head = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
                    sock.write_all(head).await.expect("write head");
                    srv_release.notified().await;
                    sock.write_all(b"data: {\"text\":\"hi\"}\n\n")
                        .await
                        .expect("write body");
                    sock.shutdown().await.expect("shutdown write");
                    while matches!(sock.read(&mut buf).await, Ok(n) if n > 0) {}
                    let _ = eof_tx.send(());
                });

                let registry = Arc::new(WorkerRegistry::new());
                let slot_worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("http://127.0.0.1:25")
                        .health_config(no_health_check())
                        .models(vec![ModelCard::new("m")])
                        .build(),
                );
                registry.register(Arc::clone(&slot_worker)).expect("register");
                let relay_worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(&url)
                        .health_config(no_health_check())
                        .models(vec![ModelCard::new("m")])
                        .circuit_breaker_config(CircuitBreakerConfig {
                            failure_threshold: 2,
                            ..CircuitBreakerConfig::DEFAULT
                        })
                        .build(),
                );
                relay_worker.record_circuit_breaker_outcome(false);
                assert_eq!(relay_worker.circuit_breaker_state(), CircuitState::Closed);

                let policies = engine_registry();
                policies.set_engine(engine_under(&registry, &spec));
                tokio::task::yield_now().await;

                let client = http_client_builder()
                    .pool_max_idle_per_host(0)
                    .build()
                    .expect("http client");
                let res = client.get(&url).send().await.expect("head response");

                let relay_worker_inner = Arc::clone(&relay_worker);
                let policies_inner = policies.clone();
                let registry_inner = Arc::clone(&registry);
                let _ = placement::watched(&policies, async move {
                    let outcome =
                        Router::begin_route_for(&registry_inner, "/v1/audio/transcriptions", "m", true);
                    let hold = placement::RequestHold::default();
                    let placed = placement::select_single(
                        &registry_inner,
                        &policies_inner,
                        "m",
                        RoutingPool::HttpRegular,
                        None,
                        PlacementInputs {
                            hold: Some(&hold),
                            ..PlacementInputs::default()
                        },
                        || placement::Stated::nothing().of_caller(0, 0),
                    )
                    .expect("victim placed");
                    let wait = placement::take_preemptible();
                    let guard = placed.guard_keeping_end(None);
                    let end = placement::RequestEnd::of(&guard);
                    let response = relay_transcription_stream(
                        res,
                        StatusCode::OK,
                        &relay_worker_inner,
                        end,
                        (guard, None),
                        outcome,
                        Charges::default(),
                        Instant::now(),
                    );
                    let work = std::pin::pin!(async move { Ok(Some(response)) });
                    let mut watched_attempt = std::pin::pin!(placement::watch_attempt(
                        &policies_inner,
                        "m",
                        RoutingPool::HttpRegular,
                        wait,
                        work,
                    ));
                    let mut noop = Context::from_waker(Waker::noop());
                    assert!(
                        watched_attempt.as_mut().poll(&mut noop).is_pending(),
                        "watcher must park in PendingFirstFrame before any frame arrives"
                    );

                    let _high_turn = if evict_victim {
                        let high_hold = placement::RequestHold::default();
                        let _ = placement::select_single(
                            &registry_inner,
                            &policies_inner,
                            "m",
                            RoutingPool::HttpRegular,
                            None,
                            PlacementInputs {
                                hold: Some(&high_hold),
                                ..PlacementInputs::default()
                            },
                            || placement::Stated::nothing().of_caller(0, 100),
                        );
                        placement::turn(high_hold, &policies_inner)
                    } else {
                        None
                    };

                    body_release.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), eof_rx)
                        .await
                        .expect("transcription relay reads EOF")
                        .expect("eof channel");
                    for _ in 0..8 {
                        tokio::task::yield_now().await;
                    }

                    let polled = watched_attempt.as_mut().poll(&mut noop);
                    if evict_victim {
                        let Poll::Ready(Err(turning)) = polled else {
                            panic!("eviction must win when PendingFirstFrame polls after notification");
                        };
                        drop((turning, placed));
                    } else {
                        let Poll::Ready(Ok(Ok(Some(committed)))) = polled else {
                            panic!("watcher must commit when not evicted");
                        };
                        drop((committed, placed));
                    }
                    Response::new(Body::empty())
                })
                .await;

                until("transcription relay drops worker reference", || {
                    Arc::strong_count(&relay_worker) == 1
                })
                .await;

                relay_worker.record_circuit_breaker_outcome(false);
                if evict_victim {
                    assert_eq!(
                        relay_worker.circuit_breaker_state(),
                        CircuitState::Open,
                        "evicted transcription relay must not reset worker failure streak"
                    );
                    assert!(
                        !handle
                            .render()
                            .contains("smg_router_request_duration_seconds_count{"),
                        "evicted transcription relay must suppress router duration"
                    );
                } else {
                    assert_eq!(
                        relay_worker.circuit_breaker_state(),
                        CircuitState::Closed,
                        "committed transcription relay must record 200 breaker credit"
                    );
                    assert!(
                        handle
                            .render()
                            .contains("smg_router_request_duration_seconds_count{"),
                        "committed transcription relay must publish router duration"
                    );
                }
            });
        });
    }
}

#[tokio::test]
async fn stalled_streaming_400_stays_preemptible_on_chat_and_transcription() {
    #[derive(Clone, Copy, Debug)]
    enum RouteKind {
        Chat,
        Transcription,
    }

    let spec = preempt_spec(30_000, "before_first_byte");
    for kind in [RouteKind::Chat, RouteKind::Transcription] {
        let head_sent = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let seen = Arc::new(AtomicUsize::new(0));

        let make_stalled_400 = || {
            let head_sent = Arc::clone(&head_sent);
            let release = Arc::clone(&release);
            let seen = Arc::clone(&seen);
            move || {
                let head_sent = Arc::clone(&head_sent);
                let release = Arc::clone(&release);
                let seen = Arc::clone(&seen);
                async move {
                    let idx = seen.fetch_add(1, Ordering::SeqCst);
                    if idx == 0 {
                        let body = stream::once(async move {
                            head_sent.notify_one();
                            release.notified().await;
                            Ok::<_, Infallible>(Bytes::from_static(b"{\"error\":\"late\"}"))
                        });
                        (
                            StatusCode::BAD_REQUEST,
                            [(CONTENT_TYPE, "application/json")],
                            Body::from_stream(body),
                        )
                            .into_response()
                    } else if idx == 1 {
                        ([(CONTENT_TYPE, "application/json")], CHAT_JSON).into_response()
                    } else {
                        (
                            StatusCode::BAD_REQUEST,
                            [(CONTENT_TYPE, "application/json")],
                            r#"{"error":"bad"}"#,
                        )
                            .into_response()
                    }
                }
            }
        };

        let app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                axum::routing::post(make_stalled_400()),
            )
            .route(
                "/v1/audio/transcriptions",
                axum::routing::post(make_stalled_400()),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback port");
        let url = format!("http://{}", listener.local_addr().expect("local addr"));
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serves");
        });

        let mut router = streaming_router_with_registry(
            Arc::new(engine_registry()),
            1024 * 1024,
            vec![worker_with_breaker(&url, 5)],
        );
        router.retry_config.max_retries = 1;
        router.max_buffered_request_bytes = 1024;
        let engine = engine_under(&router.worker_registry, &spec);
        router.policy_registry.set_engine(engine);
        router
            .policy_registry
            .single_pool_holds()
            .set_enabled(true, false);
        let router = Arc::new(router);
        tokio::task::yield_now().await;

        let low_router = Arc::clone(&router);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim request driven by this test"
        )]
        let low = tokio::spawn(async move {
            let tenant = caller_meta("low");
            let resp = match kind {
                RouteKind::Chat => {
                    placement::watched(
                        &low_router.policy_registry,
                        low_router.route_chat(None, &tenant, Arc::new(asking("hello", true)), "m"),
                    )
                    .await
                }
                RouteKind::Transcription => {
                    let body = TranscriptionRequest {
                        model: "m".to_string(),
                        stream: Some(true),
                        ..Default::default()
                    };
                    let audio = AudioFile {
                        bytes: Bytes::from_static(b"audio"),
                        file_name: "a.wav".to_string(),
                        content_type: Some("audio/wav".to_string()),
                    };
                    placement::watched(
                        &low_router.policy_registry,
                        low_router.route_multipart_transcription(
                            None,
                            Some(&tenant),
                            &body,
                            audio,
                            "/v1/audio/transcriptions",
                            "m",
                        ),
                    )
                    .await
                }
            };
            let status = resp.status();
            let bytes = resp
                .into_body()
                .collect()
                .await
                .expect("collect response body")
                .to_bytes();
            (status, bytes)
        });

        tokio::time::timeout(Duration::from_secs(5), head_sent.notified())
            .await
            .expect("victim receives stalled 400 head");
        tokio::time::sleep(Duration::from_millis(50)).await;

        let high_headers = interactive_headers();
        let high_tenant = caller_meta("high");
        let high_answer = tokio::time::timeout(
            Duration::from_secs(2),
            placement::watched(
                &router.policy_registry,
                router.route_chat(
                    Some(&high_headers),
                    &high_tenant,
                    Arc::new(asking("urgent", false)),
                    "m",
                ),
            ),
        )
        .await
        .unwrap_or_else(|_| {
            panic!("{kind:?}: stalled streaming 400 must stay preemptible so high-priority work is not blocked")
        });
        assert_eq!(high_answer.status(), StatusCode::OK, "{kind:?}");

        let (low_status, low_body) = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("requeued victim finishes")
            .expect("low task");
        assert_eq!(low_status, StatusCode::BAD_REQUEST, "{kind:?}");
        assert_eq!(&low_body[..], br#"{"error":"bad"}"#, "{kind:?}");
        assert_eq!(
            seen.load(Ordering::SeqCst),
            3,
            "{kind:?}: low1 + high + low2"
        );
        release.notify_waiters();
    }
}

#[test]
fn empty_502_transcription_charges_breaker_before_exposing_eof() {
    use axum::http;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    let spec = preempt_spec(30_000, "before_first_byte");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let registry = Arc::new(WorkerRegistry::new());
            let relay_worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://127.0.0.1:26")
                    .health_config(no_health_check())
                    .models(vec![ModelCard::new("m")])
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        ..CircuitBreakerConfig::DEFAULT
                    })
                    .build(),
            );
            registry
                .register(Arc::clone(&relay_worker))
                .expect("register worker");

            let policies = engine_registry();
            policies.set_engine(engine_under(&registry, &spec));
            tokio::task::yield_now().await;

            let relay_worker_inner = Arc::clone(&relay_worker);
            let policies_inner = policies.clone();
            let registry_inner = Arc::clone(&registry);
            let handle_inner = handle.clone();
            let response = placement::watched(&policies, async move {
                let outcome =
                    Router::begin_route_for(&registry_inner, "/v1/audio/transcriptions", "m", true);
                let hold = placement::RequestHold::default();
                let placed = placement::select_single(
                    &registry_inner,
                    &policies_inner,
                    "m",
                    RoutingPool::HttpRegular,
                    None,
                    PlacementInputs {
                        hold: Some(&hold),
                        ..PlacementInputs::default()
                    },
                    || placement::Stated::nothing().of_caller(0, 0),
                )
                .expect("placed");
                // Keep the preemption wait on the outer watcher, matching a client-supplied rid.
                let wait = take_requeue_wait(false).expect("not preempted");
                assert!(wait.is_none());

                let guard = placed.guard_keeping_end(None);
                let end = placement::RequestEnd::of(&guard);
                let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(1);
                let upstream = reqwest::Response::from(
                    http::Response::builder()
                        .status(StatusCode::BAD_GATEWAY)
                        .body(reqwest::Body::wrap_stream(ReceiverStream::new(rx)))
                        .expect("502 response"),
                );
                let mut response = relay_transcription_stream(
                    upstream,
                    StatusCode::BAD_GATEWAY,
                    &relay_worker_inner,
                    end,
                    (guard, None),
                    outcome,
                    Charges::default(),
                    Instant::now(),
                );
                drop(tx);

                // Observe EOF while the outer watcher has not yet committed or run deferred hooks.
                assert!(
                    response.body_mut().frame().await.is_none(),
                    "empty 502 body must reach EOF"
                );
                assert_eq!(
                    relay_worker_inner.circuit_breaker_state(),
                    CircuitState::Open,
                    "empty 502 must trip worker breaker before exposing EOF and releasing its load guard"
                );
                assert!(
                    handle_inner
                        .render()
                        .lines()
                        .any(|line| line.starts_with("smg_worker_errors_total{")
                            && line.ends_with(" 1")),
                    "empty 502 must record worker error alongside the breaker charge:\n{}",
                    handle_inner.render()
                );

                response
            })
            .await;

            assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
            let page = handle.render();
            let err_rows: Vec<&str> = page
                .lines()
                .filter(|line| line.starts_with("smg_worker_errors_total{"))
                .collect();
            assert_eq!(err_rows.len(), 1, "{err_rows:?}\n{page}");
            assert!(err_rows[0].ends_with(" 1"), "{err_rows:?}\n{page}");
            assert_eq!(relay_worker.circuit_breaker_state(), CircuitState::Open);
        });
    });
}

#[test]
fn evicted_transcription_reset_records_worker_error_alongside_breaker_charge() {
    use std::{
        io::{Error, ErrorKind},
        task::{Context, Poll, Waker},
    };

    use axum::http;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    let spec = preempt_spec(30_000, "before_first_byte");

    for evict_victim in [true, false] {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("current_thread runtime");
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        ::metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let registry = Arc::new(WorkerRegistry::new());
                let slot_worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("http://127.0.0.1:27")
                        .health_config(no_health_check())
                        .models(vec![ModelCard::new("m")])
                        .build(),
                );
                registry
                    .register(Arc::clone(&slot_worker))
                    .expect("register slot worker");
                let relay_worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("http://127.0.0.1:28")
                        .health_config(no_health_check())
                        .models(vec![ModelCard::new("m")])
                        .circuit_breaker_config(CircuitBreakerConfig {
                            failure_threshold: 1,
                            ..CircuitBreakerConfig::DEFAULT
                        })
                        .build(),
                );

                let policies = engine_registry();
                policies.set_engine(engine_under(&registry, &spec));
                tokio::task::yield_now().await;

                let (tx, rx) = mpsc::channel::<Result<Bytes, Error>>(1);
                let upstream = reqwest::Response::from(
                    http::Response::builder()
                        .status(StatusCode::OK)
                        .body(reqwest::Body::wrap_stream(ReceiverStream::new(rx)))
                        .expect("200 response"),
                );

                let relay_worker_inner = Arc::clone(&relay_worker);
                let policies_inner = policies.clone();
                let registry_inner = Arc::clone(&registry);
                let _ = placement::watched(&policies, async move {
                    let outcome = Router::begin_route_for(
                        &registry_inner,
                        "/v1/audio/transcriptions",
                        "m",
                        true,
                    );
                    let hold = placement::RequestHold::default();
                    let placed = placement::select_single(
                        &registry_inner,
                        &policies_inner,
                        "m",
                        RoutingPool::HttpRegular,
                        None,
                        PlacementInputs {
                            hold: Some(&hold),
                            ..PlacementInputs::default()
                        },
                        || placement::Stated::nothing().of_caller(0, 0),
                    )
                    .expect("victim placed");
                    let wait = placement::take_preemptible();
                    let guard = placed.guard_keeping_end(None);
                    let end = placement::RequestEnd::of(&guard);
                    let response = relay_transcription_stream(
                        upstream,
                        StatusCode::OK,
                        &relay_worker_inner,
                        end,
                        (guard, None),
                        outcome,
                        Charges::default(),
                        Instant::now(),
                    );
                    let work = std::pin::pin!(async move { Ok(Some(response)) });
                    let mut watched_attempt = std::pin::pin!(placement::watch_attempt(
                        &policies_inner,
                        "m",
                        RoutingPool::HttpRegular,
                        wait,
                        work,
                    ));
                    let mut noop = Context::from_waker(Waker::noop());
                    assert!(watched_attempt.as_mut().poll(&mut noop).is_pending());

                    let _high_turn = if evict_victim {
                        let high_hold = placement::RequestHold::default();
                        let _ = placement::select_single(
                            &registry_inner,
                            &policies_inner,
                            "m",
                            RoutingPool::HttpRegular,
                            None,
                            PlacementInputs {
                                hold: Some(&high_hold),
                                ..PlacementInputs::default()
                            },
                            || placement::Stated::nothing().of_caller(0, 100),
                        );
                        placement::turn(high_hold, &policies_inner)
                    } else {
                        None
                    };

                    tx.send(Err(Error::new(ErrorKind::ConnectionReset, "upstream reset")))
                        .await
                        .expect("send reset");
                    drop(tx);
                    until("relay trips breaker on reset", || {
                        relay_worker_inner.circuit_breaker_state() == CircuitState::Open
                    })
                    .await;
                    for _ in 0..8 {
                        tokio::task::yield_now().await;
                    }

                    let polled = watched_attempt.as_mut().poll(&mut noop);
                    if evict_victim {
                        let Poll::Ready(Err(turning)) = polled else {
                            panic!("eviction must win when PendingFirstFrame polls after reset");
                        };
                        drop((turning, placed));
                    } else {
                        let Poll::Ready(Ok(Ok(Some(mut committed)))) = polled else {
                            panic!("watcher must commit reset error frame when not evicted");
                        };
                        let first_frame = committed.body_mut().frame().await;
                        assert!(
                            matches!(first_frame, Some(Err(_))),
                            "committed reset response must propagate an error frame, got {first_frame:?}"
                        );
                        drop((committed, placed));
                    }
                    Response::new(Body::empty())
                })
                .await;

                until("transcription relay drops worker reference", || {
                    Arc::strong_count(&relay_worker) == 1
                })
                .await;

                assert_eq!(relay_worker.circuit_breaker_state(), CircuitState::Open);
                let page = handle.render();
                let err_rows: Vec<&str> = page
                    .lines()
                    .filter(|line| line.starts_with("smg_worker_errors_total{"))
                    .collect();
                assert_eq!(
                    err_rows.len(),
                    1,
                    "evict_victim={evict_victim}: reset must record smg_worker_errors_total alongside breaker charge:\n{page}"
                );
                assert!(
                    err_rows[0].ends_with(" 1"),
                    "evict_victim={evict_victim}: reset must record smg_worker_errors_total exactly once:\n{page}"
                );
            });
        });
    }
}

#[tokio::test]
async fn deferred_transcription_commit_holds_live_guard_until_watcher_settles() {
    use std::{
        io::Error,
        pin::Pin,
        task::{Context, Poll, Waker},
    };

    use axum::http;
    use futures_util::Stream;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    use crate::{config::RouterConfig, routers::common::copies::Copies};

    struct RelayBody {
        inner: ReceiverStream<Result<Bytes, Error>>,
        done: Arc<AtomicBool>,
    }
    impl Stream for RelayBody {
        type Item = Result<Bytes, Error>;
        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Pin::new(&mut self.inner).poll_next(cx)
        }
    }
    impl Drop for RelayBody {
        fn drop(&mut self) {
            self.done.store(true, Ordering::Release);
        }
    }

    let shadow_spec = |generation: u64, live: &str, trial: &str| -> PolicySpec {
        serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": generation,
            "view": { "labels": ["lane=a", "lane=b"] },
            "tenants": { "*": { "max_priority": 100 } },
            "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "gate": {
                    "load_limits": {
                        "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 1 },
                        "queues": [
                            { "priority": 0, "size": 4, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
                            { "size": 4, "timeout_ms": 30_000, "can_preempt": true }
                        ]
                    }
                }
            },
            "bindings": [{
                "labels": [format!("lane={live}")],
                "profile": "p",
                "admission": "gate",
                "shadow": { "labels": [format!("lane={trial}")], "percent": 100 }
            }]
        }))
        .expect("valid shadow preemption spec")
    };

    for evict_victim in [false, true] {
        let spec1 = shadow_spec(1, "a", "b");
        let spec2 = shadow_spec(2, "b", "a");
        let registry = Arc::new(WorkerRegistry::new());
        let slot_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:29")
                .health_config(no_health_check())
                .models(vec![ModelCard::new("m")])
                .label("lane", "a")
                .build(),
        );
        let trial_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:30")
                .health_config(no_health_check())
                .models(vec![ModelCard::new("m")])
                .label("lane", "b")
                .build(),
        );
        registry
            .register(Arc::clone(&slot_worker))
            .expect("register slot worker");
        registry
            .register(Arc::clone(&trial_worker))
            .expect("register trial worker");

        let relay_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:31")
                .health_config(no_health_check())
                .models(vec![ModelCard::new("m")])
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        relay_worker.record_outcome(500);
        assert_eq!(relay_worker.circuit_breaker_state(), CircuitState::Closed);

        let policies = engine_registry();
        policies.set_engine(engine_under(&registry, &spec1));
        let config = RouterConfig::default();
        let copy_stages = config.stage_table(None);
        let copy_specs = Box::new(move |own: &PolicySpec| {
            Ok(config
                .hosted_policy(own, &copy_stages)
                .expect("copy spec validates"))
        });
        let copied1 = spec1.for_copies().expect("spec1 has shadow");
        let copies = Copies::of(copied1, copy_specs, Arc::clone(&registry), None, None);
        let copies: &'static Copies = policies.copies.get_or_init(|| Box::leak(Box::new(copies)));
        tokio::task::yield_now().await;

        let (tx, rx) = mpsc::channel::<Result<Bytes, Error>>(1);
        let relay_done = Arc::new(AtomicBool::new(false));
        let upstream = reqwest::Response::from(
            http::Response::builder()
                .status(StatusCode::OK)
                .body(reqwest::Body::wrap_stream(RelayBody {
                    inner: ReceiverStream::new(rx),
                    done: Arc::clone(&relay_done),
                }))
                .expect("200 response"),
        );

        let relay_worker_inner = Arc::clone(&relay_worker);
        let policies_inner = policies.clone();
        let registry_inner = Arc::clone(&registry);
        let _ = placement::watched(&policies, async move {
            let outcome =
                Router::begin_route_for(&registry_inner, "/v1/audio/transcriptions", "m", true);
            let live_guard = copies.enter_live();
            let hold = placement::RequestHold::default();
            let placed = placement::select_single(
                &registry_inner,
                &policies_inner,
                "m",
                RoutingPool::HttpRegular,
                None,
                PlacementInputs {
                    hold: Some(&hold),
                    ..PlacementInputs::default()
                },
                || placement::Stated::nothing().of_caller(0, 0),
            )
            .expect("victim placed");
            let wait = placement::take_preemptible();
            let guard = placed.guard_keeping_end(None);
            let end = placement::RequestEnd::of(&guard);
            let response = relay_transcription_stream(
                upstream,
                StatusCode::OK,
                &relay_worker_inner,
                end,
                (guard, Some(live_guard)),
                outcome,
                Charges::default(),
                Instant::now(),
            );
            let work = std::pin::pin!(async move { Ok(Some(response)) });
            let mut watched_attempt = std::pin::pin!(placement::watch_attempt(
                &policies_inner,
                "m",
                RoutingPool::HttpRegular,
                wait,
                work,
            ));
            let mut noop = Context::from_waker(Waker::noop());
            assert!(watched_attempt.as_mut().poll(&mut noop).is_pending());

            let _high_turn = if evict_victim {
                let high_hold = placement::RequestHold::default();
                let _ = placement::select_single(
                    &registry_inner,
                    &policies_inner,
                    "m",
                    RoutingPool::HttpRegular,
                    None,
                    PlacementInputs {
                        hold: Some(&high_hold),
                        ..PlacementInputs::default()
                    },
                    || placement::Stated::nothing().of_caller(0, 100),
                );
                placement::turn(high_hold, &policies_inner)
            } else {
                None
            };

            tx.send(Ok(Bytes::from_static(b"ok")))
                .await
                .expect("send body");
            drop(tx);
            until("transcription relay finishes stream", || {
                relay_done.load(Ordering::Acquire)
            })
            .await;
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                Arc::strong_count(&relay_worker_inner),
                3,
                "deferred 200 callback must remain parked until watcher settles"
            );

            copies
                .swap(spec2.for_copies(), || Ok(()))
                .await
                .expect("shadow swap succeeds while callback is deferred");
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            assert!(
                !copies.is_active(),
                "evict_victim={evict_victim}: shadow copies must stay paused while deferred transcription callback is pending"
            );

            let polled = watched_attempt.as_mut().poll(&mut noop);
            if evict_victim {
                let Poll::Ready(Err(turning)) = polled else {
                    panic!("eviction must win when watcher polls after high-priority arrival");
                };
                drop((turning, placed));
            } else {
                let Poll::Ready(Ok(Ok(Some(committed)))) = polled else {
                    panic!("watcher must commit transcription stream when not evicted");
                };
                drop((committed, placed));
            }

            until(
                "shadow copies resume after watcher settles deferred transcription callback",
                || copies.is_active(),
            )
            .await;
            Response::new(Body::empty())
        })
        .await;

        until("transcription relay drops worker reference", || {
            Arc::strong_count(&relay_worker) == 1
        })
        .await;

        relay_worker.record_outcome(500);
        let expected = if evict_victim {
            CircuitState::Open
        } else {
            CircuitState::Closed
        };
        assert_eq!(
            relay_worker.circuit_breaker_state(),
            expected,
            "evict_victim={evict_victim}: deferred 200 must reset streak on commit and never on eviction"
        );
    }
}

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::routing::post;
use http_body_util::BodyExt;
use smg_worker::worker::WorkerStatus;

use super::{
    tests::{plain_worker, streaming_router},
    *,
};
use crate::{
    config::PolicyConfig,
    middleware::request_id::OWN_REQUEST_ID,
    observability::logging::test_support::test_subscriber,
    routers::common::{
        placement::tests::{hearing_session_engine, on_issue},
        test_support::fast_retry_config,
    },
    tenant::TenantKey,
};

const WORKER_REQUESTS: &str = "smg_worker_requests_total{";
const BREAKER: &str = "smg_worker_cb_outcomes_total{";
const WORKER_ERRORS: &str = "smg_worker_errors_total{";
const UPSTREAM: &str = "smg_router_upstream_responses_total{";
const ROUTER_ERRORS: &str = "smg_router_request_errors_total{";
const DURATIONS: &str = "smg_router_request_duration_seconds_count{";
const RETRIES: &str = "smg_worker_retries_total{";
const EXHAUSTED: &str = "smg_worker_retries_exhausted_total{";
const RESENDS: &str = "smg_router_upstream_send_retries_total{";
const AUDIO: &str = "/v1/audio/transcriptions";

fn assert_one(rows: &[String], family: &str, label: &str) {
    let matching = holds::rows_of(rows, family);
    assert_eq!(matching.len(), 1, "{family}: {rows:?}");
    assert!(
        matching[0].contains(label) && matching[0].ends_with(" 1"),
        "{matching:?}"
    );
}

#[derive(Clone, Default)]
struct SentEvents(Arc<AtomicUsize>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for SentEvents {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let meta = event.metadata();
        if meta.target() == events::get_module_path() && meta.fields().field("url").is_some() {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the worker serves for the length of the test"
)]
async fn counting_worker(route: &str, status: StatusCode) -> (String, Arc<AtomicUsize>) {
    let arrivals = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&arrivals);
    let app = axum::Router::new().route(
        route,
        post(move |request: Request| {
            // Count the head even if the gateway aborts the upload.
            seen.fetch_add(1, Ordering::SeqCst);
            async move {
                request
                    .into_body()
                    .collect()
                    .await
                    .map_err(|_| StatusCode::BAD_REQUEST)?;
                let payload = if status == StatusCode::SERVICE_UNAVAILABLE {
                    r#"{"error":{"code":"worker_draining"}}"#
                } else {
                    "{}"
                };
                Ok::<_, StatusCode>((status, [(CONTENT_TYPE, "application/json")], payload))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the bound address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve test worker");
    });
    (format!("http://{address}"), arrivals)
}

async fn assert_no_stale_dispatch(stream_request: bool) {
    let (url, arrivals) = counting_worker("/generate", StatusCode::OK).await;
    let candidate = plain_worker(&url);
    candidate.set_status(WorkerStatus::Ready);
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![candidate]);
    let id = router.worker_registry.get_id_by_url(&url).unwrap();
    let selection = router
        .select_worker_for_model(
            placement::OwnPlacer(router.policy_registry.engine()),
            None,
            UNKNOWN_MODEL_ID,
            PlacementInputs::default(),
            None,
            placement::Stated::nothing,
        )
        .unwrap();
    let selected = selection.target().worker();
    let revision = selected.revision();
    let send = || async {
        let admitted = match selection.admit() {
            Ok(admitted) => admitted,
            Err(fenced) => return fenced.into_response(),
        };
        let mut guard = Some(WorkerLoadGuard::with_key(Arc::clone(selected), None));
        let start = (&mut guard, CountAtSend::default());
        let body = Bytes::from_static(br#"{"text":"hello"}"#);
        if stream_request {
            router
                .send_streamed_request(
                    &HeaderMap::new(),
                    Body::from(body),
                    "/generate",
                    None,
                    admitted,
                    UNKNOWN_MODEL_ID,
                    start,
                    None,
                )
                .await
        } else {
            admitted
                .bind(&router, "/generate", None, None)
                .unwrap()
                .send_serialized_request(
                    &router,
                    transport::Rendered::Private(body.to_vec()),
                    StreamRelayMode {
                        is_stream: false,
                        chat_wire: None,
                        usage: None,
                        samples: None,
                        keeps_frame: false,
                        hides_first_token: false,
                    },
                    selection.relay_source(UNKNOWN_MODEL_ID, "/generate"),
                    start,
                )
                .await
        }
    };

    let bound = Duration::from_secs(5);
    let before = tokio::time::timeout(bound, send()).await.unwrap();
    assert_eq!(before.status(), StatusCode::OK);
    assert_eq!(arrivals.load(Ordering::SeqCst), 1);

    assert_eq!(
        router
            .worker_registry
            .transition_status_if_revision(&id, revision, WorkerStatus::Draining),
        Some((WorkerStatus::Ready, WorkerStatus::Draining))
    );
    let after = tokio::time::timeout(bound, send()).await.unwrap();
    assert_eq!(
        arrivals.load(Ordering::SeqCst),
        1,
        "a previously selected worker received a new request after entering Draining (gateway status {})",
        after.status()
    );
    tokio::time::timeout(bound, assert_refused(after))
        .await
        .expect("timely drain refusal");
}

async fn assert_refused(answer: Response) {
    assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(extract_error_code_from_response(&answer), "worker_draining");
    let bytes = to_bytes(answer.into_body(), 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["error"]["code"], "worker_draining");
    assert_eq!(
        value["error"]["message"],
        "Selected worker registration is no longer accepting requests"
    );
}

#[tokio::test]
async fn drain_fences_preselected_buffered_http_dispatch() {
    assert_no_stale_dispatch(false).await;
}

async fn observe_picks<T>(
    action: impl FnMut() + Send + 'static,
    work: impl Future<Output = T>,
) -> (T, Vec<String>, usize) {
    let sent = SentEvents::default();
    let _subscriber = test_subscriber(sent.clone());
    let work = on_issue(action, work);
    let (result, mut rows) =
        tokio::time::timeout(Duration::from_secs(10), holds::with_rows("smg_", work))
            .await
            .unwrap();
    // Re-registration creates a zero-valued request counter even if nothing was sent.
    rows.retain(|row| !(row.starts_with(WORKER_REQUESTS) && row.ends_with(" 0")));
    (result, rows, sent.0.load(Ordering::SeqCst))
}

fn assert_terminal_fence(response: &Response, rows: &[String], endpoint: &str, retried: bool) {
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(!is_retryable_response(response));
    assert_eq!(
        extract_error_code_from_response(response),
        "worker_draining"
    );
    assert!(!response.headers().contains_key("x-talk"));
    assert!(!response
        .headers()
        .contains_key(&header_utils::HEADER_ROUTED_WORKER_ID));
    assert_one(rows, ROUTER_ERRORS, endpoint);
    if retried {
        assert_one(rows, RETRIES, endpoint);
    } else {
        assert!(holds::rows_of(rows, RETRIES).is_empty());
    }
    for family in [
        WORKER_REQUESTS,
        BREAKER,
        WORKER_ERRORS,
        UPSTREAM,
        DURATIONS,
        EXHAUSTED,
        RESENDS,
    ] {
        assert!(
            holds::rows_of(rows, family).is_empty(),
            "{family}: {rows:?}"
        );
    }
}

// Removal alone demotes the worker and can fail the engine's final eligibility check.
// Rejoin the same object: the pick stays eligible but its captured registration is fenced.
pub(super) fn rejoin(registry: &WorkerRegistry, url: &str) {
    let worker = registry.remove_by_url(url).unwrap();
    worker.set_status(WorkerStatus::Ready);
    registry.register(worker).unwrap();
}

#[tokio::test]
async fn cancel_fences_a_queued_regular_before_first_poll() {
    use smg_worker::http_dispatch::HttpDrainState::Drained;

    tokio::time::timeout(Duration::from_secs(10), async {
        let mut workers = Vec::new();
        let mut peers = Vec::new();
        for _ in 0..33 {
            let (url, hits) =
                tests::fixed_status_upstream(&["/v1/responses/{id}/cancel"], StatusCode::NOT_FOUND)
                    .await;
            workers.push(plain_worker(&url));
            peers.push((url, hits));
        }
        let router = streaming_router(PolicyConfig::RoundRobin, 1024, workers);
        let registry = &router.worker_registry;
        let targets = cancellation_targets(&registry.global_generation(), None).unwrap();
        assert_eq!(targets.len(), 33);
        let CancelTarget::Regular(queued) = &targets[32] else {
            panic!("expected a regular worker");
        };
        let worker = Arc::clone(queued.target());
        let gate = Arc::clone(selection::gate(queued));
        drop(targets);

        // No loopback task can reply during this first poll. The last target
        // is captured, but cannot reserve or initialize its client yet.
        let tenant = TenantRequestMeta::new(TenantKey::new("tenant"));
        let mut cancel = std::pin::pin!(router.cancel_response(None, &tenant, "one"));
        assert!(futures_util::poll!(&mut cancel).is_pending());
        rejoin(registry, worker.url());
        assert_eq!(gate.state(), Drained);
        assert!(worker.http_client_handle_if_initialized().is_none());
        assert_eq!(cancel.await.status(), StatusCode::NOT_FOUND);
        assert!(worker.http_client_handle_if_initialized().is_none());
        for (url, hits) in &peers {
            assert_eq!(
                hits.load(Ordering::SeqCst),
                usize::from(url != worker.url()),
                "{url}"
            );
        }

        let fresh = router.cancel_response(None, &tenant, "two").await;
        assert_eq!(fresh.status(), StatusCode::NOT_FOUND);
        for (url, hits) in peers {
            assert_eq!(
                hits.load(Ordering::SeqCst),
                1 + usize::from(url != worker.url()),
                "{url}"
            );
        }
    })
    .await
    .expect("both fan-outs finish");
}

fn fence_first(
    registry: Arc<WorkerRegistry>,
    url: String,
    alternate: Option<BasicWorker>,
) -> impl FnMut() {
    let mut first = Some((url, alternate));
    move || {
        if let Some((url, alternate)) = first.take() {
            rejoin(&registry, &url);
            if let Some(other) = alternate {
                registry.register(Arc::new(other)).unwrap();
            }
        }
    }
}

fn raw_request(polls: &Arc<AtomicUsize>) -> Request {
    let seen = Arc::clone(polls);
    let mut req = tests::streamed_request(&[b"{}"]).map(|_| {
        Body::from_stream(stream::once(async move {
            seen.fetch_add(1, Ordering::SeqCst);
            Ok::<_, Infallible>(Bytes::from_static(b"{}"))
        }))
    });
    req.headers_mut()
        .insert(&OWN_REQUEST_ID, HeaderValue::from_static("req-raw"));
    req.extensions_mut()
        .insert(TenantRequestMeta::new(TenantKey::new("test-tenant")));
    req
}

#[tokio::test]
async fn raw_route_reselects_before_reading_the_upload_or_refuses_it_unread() {
    for alternate in [false, true] {
        let (other, hits) = counting_worker("/generate", StatusCode::OK).await;
        let (url, arrivals) = counting_worker("/generate", StatusCode::OK).await;
        let mut router = streaming_router(
            PolicyConfig::RoundRobin,
            1024,
            vec![holds::worker_of(&url, "m")],
        );
        let (policies, heard) = hearing_session_engine();
        router.policy_registry = Arc::new(policies);
        let registry = Arc::clone(&router.worker_registry);
        let worker = registry.get_by_url(&url).unwrap();
        let polls = Arc::new(AtomicUsize::new(0));
        let (response, rows, sent) = observe_picks(
            fence_first(
                registry,
                url,
                alternate.then(|| holds::worker_of(&other, "m")),
            ),
            router.route_streaming_request(raw_request(&polls), "/generate", false),
        )
        .await;
        let response =
            response.unwrap_or_else(|_| panic!("unexpected buffering: {heard:?}, {rows:?}"));
        if alternate {
            assert_eq!(response.status(), StatusCode::OK, "{heard:?}, {rows:?}");
            assert!(holds::rows_of(&rows, RETRIES).is_empty());
        } else {
            assert_terminal_fence(&response, &rows, "generate", false);
            assert_eq!(*heard.lock().unwrap(), ["issued", "released Abandoned"]);
        }
        assert_eq!(polls.load(Ordering::SeqCst), usize::from(alternate));
        assert_eq!(hits.load(Ordering::SeqCst), usize::from(alternate));
        assert_eq!(sent, usize::from(alternate));
        assert_eq!(arrivals.load(Ordering::SeqCst), 0);
        assert_eq!(worker.load(), 0);
    }
}

const CLIP: &[u8] = b"RIFF-clip";

async fn transcribe(router: &Router) -> Response {
    let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let mut headers = HeaderMap::new();
    headers.insert(&OWN_REQUEST_ID, HeaderValue::from_static("req-audio"));
    let body = TranscriptionRequest {
        model: "m".into(),
        ..Default::default()
    };
    let audio = AudioFile {
        bytes: Bytes::from_static(CLIP),
        file_name: "clip.wav".into(),
        content_type: Some("audio/wav".into()),
    };
    router
        .route_audio_transcriptions(Some(&headers), &caller, &body, audio, "m")
        .await
}

#[tokio::test]
async fn multipart_fence_only_counts_a_terminal_router_error_or_the_real_retry() {
    let budget = CLIP.len() as u64;
    // Last attempt, over-budget one-shot, and a move to B (including an identical wire 503).
    for (tries, limit, retry) in [
        (1, budget, None),
        (2, budget - 1, None),
        (1, budget, Some(StatusCode::OK)),
        (2, budget - 1, Some(StatusCode::OK)),
        (2, budget, Some(StatusCode::OK)),
        (2, budget, Some(StatusCode::SERVICE_UNAVAILABLE)),
    ] {
        let (a, arrivals) = counting_worker(AUDIO, StatusCode::OK).await;
        let mut router = streaming_router(
            PolicyConfig::RoundRobin,
            1024,
            vec![holds::worker_of(&a, "m")],
        );
        router.retry_config = fast_retry_config(tries);
        router.max_buffered_request_bytes = limit;
        let (policies, heard) = hearing_session_engine();
        router.policy_registry = Arc::new(policies);
        let registry = Arc::clone(&router.worker_registry);
        let worker = registry.get_by_url(&a).unwrap();
        let next = match retry {
            Some(status) => Some(counting_worker(AUDIO, status).await),
            None => None,
        };
        let replacement = next.as_ref().map(|(url, _)| holds::worker_of(url, "m"));
        let (answer, rows, sent) =
            observe_picks(fence_first(registry, a, replacement), transcribe(&router)).await;
        assert_eq!(arrivals.load(Ordering::SeqCst), 0);
        assert_eq!(worker.load(), 0);
        assert_eq!(sent, usize::from(retry.is_some()), "{heard:?}, {rows:?}");
        let Some((b, hits)) = next else {
            assert_eq!(
                *heard.lock().unwrap(),
                ["issued", "released Abandoned"],
                "{rows:?}"
            );
            assert_terminal_fence(&answer, &rows, "transcriptions", false);
            continue;
        };
        let status = retry.unwrap();
        assert_eq!(answer.status(), status);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(answer.headers()[&header_utils::HEADER_ROUTED_WORKER_ID], b);
        assert!(answer.headers().contains_key("x-talk"));
        if tries > 1 && limit >= budget {
            assert_one(&rows, RETRIES, "regular");
        } else {
            assert!(holds::rows_of(&rows, RETRIES).is_empty());
        }
        assert_one(&rows, WORKER_REQUESTS, &b);
        assert_one(&rows, BREAKER, &b);
        assert_one(&rows, UPSTREAM, status.as_str());
        let completed = if status.is_success() {
            assert_one(&rows, DURATIONS, "transcriptions");
            assert!(holds::rows_of(&rows, EXHAUSTED).is_empty());
            assert!(holds::rows_of(&rows, ROUTER_ERRORS).is_empty());
            assert!(holds::rows_of(&rows, WORKER_ERRORS).is_empty());
            "completed Ok 200"
        } else {
            assert_one(&rows, ROUTER_ERRORS, "transcriptions");
            assert_one(&rows, EXHAUSTED, "regular");
            assert_one(&rows, WORKER_ERRORS, "regular");
            assert!(holds::rows_of(&rows, DURATIONS).is_empty());
            let payload = answer.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(payload, r#"{"error":{"code":"worker_draining"}}"#);
            "completed ServerError 503"
        };
        assert_eq!(
            *heard.lock().unwrap(),
            [
                "issued",
                "released Abandoned",
                "issued",
                "dispatched Single",
                completed
            ]
        );
    }
}

#[path = "worker_drain/rewrites.rs"]
mod rewrites;

#[path = "worker_drain/typed_edge.rs"]
mod typed_edge;

#[tokio::test]
async fn drain_fences_preselected_streamed_http_dispatch() {
    assert_no_stale_dispatch(true).await;
}

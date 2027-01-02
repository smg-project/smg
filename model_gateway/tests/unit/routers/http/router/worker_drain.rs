use std::sync::atomic::{AtomicUsize, Ordering};

use axum::routing::post;
use http_body_util::BodyExt;
use smg_worker::{test_support::fence_http, worker::WorkerStatus};

use super::{
    tests::{plain_worker, streaming_router, streaming_router_with_registry},
    *,
};
use crate::{
    config::PolicyConfig,
    middleware::request_id::OWN_REQUEST_ID,
    observability::logging::test_support::test_subscriber,
    routers::common::{
        placement::tests::{hearing_session_engine, Heard},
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
const GENERATE: &str = "/generate";
const LIMIT: Duration = Duration::from_secs(10);
const CLIP: &[u8] = b"RIFF-clip";

fn test_tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("test-tenant"))
}

fn session_router(worker: BasicWorker, limit: usize) -> (Router, Heard) {
    let (policies, heard) = hearing_session_engine();
    let router = streaming_router_with_registry(Arc::new(policies), limit, vec![worker]);
    (router, heard)
}

fn assert_one(rows: &[String], family: &str, label: &str) {
    let matching = holds::rows_of(rows, family);
    assert_eq!(matching.len(), 1, "{family}: {rows:?}");
    assert!(
        matching[0].contains(label) && matching[0].ends_with(" 1"),
        "{matching:?}"
    );
}

fn assert_absent(rows: &[String], families: &[&str]) {
    for &family in families {
        assert!(
            holds::rows_of(rows, family).is_empty(),
            "{family}: {rows:?}"
        );
    }
}

fn assert_counted(rows: &[String], family: &str, label: &str, counted: bool) {
    if counted {
        assert_one(rows, family, label);
    } else {
        assert_absent(rows, &[family]);
    }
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

async fn dispatch_rows<T>(work: impl Future<Output = T>) -> (T, Vec<String>) {
    let (result, mut rows) = tokio::time::timeout(LIMIT, holds::with_rows("smg_", work))
        .await
        .unwrap();
    // Re-registration creates a zero-valued request counter even if nothing was sent.
    rows.retain(|row| !(row.starts_with(WORKER_REQUESTS) && row.ends_with(" 0")));
    (result, rows)
}

fn assert_terminal_fence(response: &Response, rows: &[String], endpoint: &str) {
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
    assert_absent(
        rows,
        &[
            RETRIES,
            WORKER_REQUESTS,
            BREAKER,
            WORKER_ERRORS,
            UPSTREAM,
            DURATIONS,
            EXHAUSTED,
            RESENDS,
        ],
    );
}

// Removal alone demotes the worker and can fail the engine's final eligibility check.
// Rejoin the same object: the pick stays eligible but its captured registration is fenced.
pub(super) fn rejoin(registry: &WorkerRegistry, url: &str) {
    fence_http(registry, url);
    let worker = registry.remove_by_url(url).unwrap();
    worker.set_status(WorkerStatus::Ready);
    registry.register(worker).unwrap();
}

#[tokio::test]
async fn cancel_fences_a_queued_regular_before_first_poll() {
    use smg_worker::dispatch::DrainState::Drained;

    tokio::time::timeout(LIMIT, async {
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
    req.extensions_mut().insert(test_tenant());
    req
}

fn audio_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(&OWN_REQUEST_ID, HeaderValue::from_static("req-audio"));
    headers
}

async fn transcribe(router: &Router, headers: &HeaderMap, model: &str) -> Response {
    let body = TranscriptionRequest {
        model: model.into(),
        ..Default::default()
    };
    let audio = AudioFile {
        bytes: Bytes::from_static(CLIP),
        file_name: "clip.wav".into(),
        content_type: Some("audio/wav".into()),
    };
    router
        .route_audio_transcriptions(Some(headers), &test_tenant(), &body, audio, model)
        .await
}

#[path = "worker_drain/rewrites.rs"]
mod rewrites;

#[path = "worker_drain/typed_edge.rs"]
mod typed_edge;

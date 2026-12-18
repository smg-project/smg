//! Shared worker selection for all routers.
//!
//! Single public API: [`WorkerSelector::select_worker`].

use std::{
    sync::{Arc, Weak},
    time::Duration,
};

use axum::{http::HeaderValue, response::Response};
use futures_util::future::join_all;
use openai_protocol::{models::ListModelsResponse, worker::ProviderType};
use parking_lot::Mutex;
use smg_external_router::ExternalRouterSpec;
use smg_worker::{
    health::overload::STAGE_SELECTION,
    identity::{
        basic::{try_http_client, RuntimeType, Worker},
        endpoint::Endpoint,
    },
};
use tokio::sync::OnceCell;

use crate::routers::{
    common::{
        header_utils::{apply_provider_headers, extract_auth_header},
        overload,
        snapshot::{WorkerRegistry, WorkerRegistryExt},
    },
    error,
};

/// Holds references to shared infrastructure needed for worker selection.
///
/// Created once per router (or per-request where lifetimes differ) and
/// reused across calls.
pub struct WorkerSelector<'a> {
    registry: &'a WorkerRegistry,
}

pub use smg_external_router::worker::SelectWorkerRequest;

const MODEL_REFRESH_TIMEOUT: Duration = Duration::from_secs(5);

/// Share a prewarm refresh for the same set of worker handles. Callers hold
/// it for the duration of the refresh, so results do not outlive requests and
/// a waiting caller can take over when the initiator disconnects.
#[derive(Default)]
pub(crate) struct OpenAiInventoryRefresh(Mutex<Weak<InventoryRead>>);

struct InventoryRead {
    workers: Vec<Arc<dyn Worker>>,
    complete: OnceCell<bool>,
}

impl OpenAiInventoryRefresh {
    fn current(&self, workers: Vec<Arc<dyn Worker>>) -> Arc<InventoryRead> {
        let mut slot = self.0.lock();
        if let Some(refresh) = slot.upgrade() {
            if same_workers(&refresh.workers, &workers) {
                return refresh;
            }
        }
        let refresh = Arc::new(InventoryRead {
            workers,
            complete: OnceCell::new(),
        });
        *slot = Arc::downgrade(&refresh);
        refresh
    }
}

/// The callers sort by handle, so a rebuild or a replacement at the same
/// URL cannot make a result ambiguous about which workers it covers.
fn same_workers(left: &[Arc<dyn Worker>], right: &[Arc<dyn Worker>]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(a, b)| Arc::ptr_eq(a, b))
}

impl<'a> WorkerSelector<'a> {
    pub fn new(registry: &'a WorkerRegistry) -> Self {
        Self { registry }
    }

    /// Check the inventory before prewarm. An OpenAI-compatible worker can
    /// route requests before its model cards are known to the gateway.
    pub(crate) async fn discover_openai_model(
        &self,
        model_id: &str,
        inventory: &OpenAiInventoryRefresh,
    ) -> Result<(), Response> {
        let router = smg_external_router::known::OPENAI;
        let workers_now = || {
            let mut workers = self.external_model_workers(Some(&router));
            workers.sort_unstable_by_key(|worker| Arc::as_ptr(worker).cast::<()>());
            workers
        };
        // A lazy refresh sets model cards without changing the model index.
        let has_model = |workers: &[Arc<dyn Worker>]| {
            self.registry.contains_model(model_id)
                || workers
                    .iter()
                    .any(|worker| worker.any_model(&mut |card| card.matches(model_id)))
        };
        if self.registry.contains_model(model_id) {
            return Ok(());
        }
        let mut workers = workers_now();
        if has_model(&workers) {
            return Ok(());
        }

        let unavailable = || {
            error::service_unavailable(
                "model_inventory_unavailable",
                "Model discovery was incomplete. Retry the request.",
            )
        };
        let result = tokio::time::timeout(MODEL_REFRESH_TIMEOUT, async {
            // Allow one retry on membership/health changes within the same
            // deadline. Further churn leaves the answer inconclusive.
            for _ in 0..2 {
                let refresh = inventory.current(workers);
                let complete = *refresh
                    .complete
                    .get_or_init(|| self.refresh_external_models(&refresh.workers, None))
                    .await;
                workers = workers_now();
                if has_model(&workers) {
                    return Ok(());
                }
                if same_workers(&refresh.workers, &workers) {
                    return Err(if complete {
                        error::model_not_found(model_id)
                    } else {
                        unavailable()
                    });
                }
            }
            Err(unavailable())
        })
        .await;

        match result {
            Ok(result) => result,
            // Workers can publish their cards before all reads finish.
            Err(_) if has_model(&workers_now()) => Ok(()),
            Err(_) => Err(unavailable()),
        }
    }

    fn matches_worker_filters(worker: &Arc<dyn Worker>, req: &SelectWorkerRequest<'_>) -> bool {
        req.worker_type
            .is_none_or(|worker_type| *worker.worker_type() == worker_type)
            && req
                .connection_mode
                .is_none_or(|mode| *worker.connection_mode() == mode)
            && req
                .runtime_type
                .is_none_or(|runtime| worker.metadata().spec.runtime_type == runtime)
    }

    /// Select the best worker for a model with refresh-on-miss.
    ///
    /// 1. Filter available workers by the request criteria.
    /// 2. Pick the least-loaded worker that supports the model.
    /// 3. On miss, refresh external model lists by calling `/v1/models`
    ///    on all external workers (vendor-aware parsing), then retry.
    /// 4. Return an error distinguishing "model not found" from "all
    ///    workers circuit-broken".
    pub async fn select_worker(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn Worker>, Response> {
        if let Some(worker) = self.find_best_worker(req) {
            return Ok(worker);
        }

        // Shed before the refresh, not after. Refresh-on-miss is the expensive
        // branch — a second registry walk plus a `/v1/models` fan-out under a
        // 5 s timeout — and a fleet whose every worker is vetoed will not be
        // un-vetoed by re-reading model lists. Without this, saturation turns
        // each of these requests into three registry walks and up to 5 s of
        // network wait to reach a 503 that carries neither the shed error code
        // nor the shed counter.
        if let Some(verdict) = self.all_overloaded_verdict(req) {
            return verdict;
        }

        tracing::debug!(
            model = req.model_id,
            "No worker found, refreshing external worker models"
        );

        let auth = extract_auth_header(req.router.as_ref().and(req.headers), None);
        let external_workers = self.external_model_workers(req.router.as_ref());
        self.refresh_external_models(&external_workers, auth.as_ref())
            .await;

        self.find_best_worker(req).ok_or_else(|| {
            if self.any_worker_supports_model(req) {
                error::service_unavailable(
                    "service_unavailable",
                    format!(
                        "All workers for model '{}' are temporarily unavailable",
                        req.model_id
                    ),
                )
            } else {
                error::model_not_found(req.model_id)
            }
        })
    }

    /// The pool selection walks. `require_available` adds the `is_available()`
    /// veto; the shed path takes the same pool without it, so the shed verdict
    /// always describes exactly what selection saw.
    fn candidate_pool(
        &self,
        req: &SelectWorkerRequest<'_>,
        require_available: bool,
    ) -> Vec<Arc<dyn Worker>> {
        let workers: Vec<_> = self
            .registry
            .get_routing_workers()
            .iter()
            .filter(|worker| Self::matches_worker_filters(worker, req))
            .filter(|worker| !require_available || worker.is_available())
            .cloned()
            .collect();
        let candidates = match &req.router {
            Some(router) => filter_by_router(workers, router, req.model_id),
            None => workers,
        };
        candidates
            .into_iter()
            .filter(|w| w.supports_model(req.model_id))
            .filter(|w| !req.require_realtime_capable || w.is_realtime_capable())
            .collect()
    }

    fn find_best_worker(&self, req: &SelectWorkerRequest<'_>) -> Option<Arc<dyn Worker>> {
        self.candidate_pool(req, true)
            .into_iter()
            .min_by_key(|w| w.load())
    }

    /// The verdict on a pool whose every worker is vetoed, judged on the miss
    /// path only: a shed when the pool is all-overloaded under
    /// `--worker-overload-shed`, else the least-loaded routable worker (an
    /// overloaded one never under shedding; a liveness veto steers either
    /// way). `None` when the pool is not all-vetoed (or nothing in it is
    /// routable), so the usual miss handling continues.
    fn all_overloaded_verdict(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Option<Result<Arc<dyn Worker>, Response>> {
        let candidates = self.candidate_pool(req, false);
        let shedding = self.registry.overload_shed_enabled();
        if let Some(shed) = overload::shed_if_all_overloaded(&candidates, req.model_id, shedding) {
            return Some(Err(shed));
        }
        overload::fallback_if_all_vetoed(&candidates, req.model_id, STAGE_SELECTION, shedding)
            .map(Ok)
    }

    /// Check if any healthy worker supports the model (regardless of circuit breaker).
    /// Used to distinguish "model not found" from "all workers circuit-broken".
    fn any_worker_supports_model(&self, req: &SelectWorkerRequest<'_>) -> bool {
        let workers: Vec<_> = self
            .registry
            .get_routing_workers()
            .iter()
            .filter(|worker| Self::matches_worker_filters(worker, req))
            .filter(|worker| worker.is_healthy())
            .cloned()
            .collect();
        let candidates = match &req.router {
            Some(router) => filter_by_router(workers, router, req.model_id),
            None => workers,
        };
        candidates.iter().any(|w| {
            w.supports_model(req.model_id)
                && (!req.require_realtime_capable || w.is_realtime_capable())
        })
    }

    /// Only include workers the router takes, so a caller's key stays
    /// within its provider.
    fn external_model_workers(&self, router: Option<&ExternalRouterSpec>) -> Vec<Arc<dyn Worker>> {
        self.registry
            .get_routing_workers()
            .iter()
            .filter(|worker| {
                worker.metadata().spec.runtime_type == RuntimeType::External
                    && worker.is_healthy()
                    && router.is_none_or(|router| router.takes(worker.default_provider()))
            })
            .cloned()
            .collect()
    }

    /// Each worker uses its own configured key when the caller sends none.
    /// Returns whether every worker in the supplied scope gave its inventory.
    async fn refresh_external_models(
        &self,
        external_workers: &[Arc<dyn Worker>],
        auth_header: Option<&HeaderValue>,
    ) -> bool {
        if external_workers.is_empty() {
            return true;
        }

        tracing::debug!(
            "Refreshing models for {} external workers",
            external_workers.len()
        );

        let futures: Vec<_> = external_workers
            .iter()
            .map(|w| refresh_worker_models(self.registry, w, auth_header))
            .collect();

        // Timeout prevents a slow/unresponsive worker from blocking all
        // requests that trigger refresh-on-miss.
        tokio::time::timeout(MODEL_REFRESH_TIMEOUT, join_all(futures))
            .await
            .is_ok_and(|results| results.iter().all(Result::is_ok))
    }
}

/// Keep workers supporting `model_id`, scoped to `router` in multi-provider setups.
fn filter_by_router(
    mut workers: Vec<Arc<dyn Worker>>,
    router: &ExternalRouterSpec,
    model_id: &str,
) -> Vec<Arc<dyn Worker>> {
    let mut first_provider: Option<Option<ProviderType>> = None;
    let has_multiple_providers = workers.iter().any(|w| {
        let provider = w.default_provider().cloned();
        match first_provider {
            None => {
                first_provider = Some(provider);
                false
            }
            Some(ref first) => *first != provider,
        }
    });
    workers.retain(|w| w.supports_model(model_id));

    let first = first_provider.as_ref().and_then(Option::as_ref);
    let differs = |w: &Arc<dyn Worker>| w.provider_for_model(model_id) != first;
    if has_multiple_providers || workers.iter().any(differs) {
        workers
            .into_iter()
            .filter(|w| router.takes(w.provider_for_model(model_id)))
            .collect()
    } else {
        workers
    }
}

/// Refresh a single worker's model list by calling its `/v1/models` endpoint.
///
/// Auth headers are adapted per-vendor via [`apply_provider_headers`] (e.g.
/// Anthropic uses `x-api-key`, OpenAI uses `Authorization: Bearer`). The
/// response is parsed via [`ListModelsResponse::parse_upstream`].
async fn refresh_worker_models(
    registry: &WorkerRegistry,
    worker: &Arc<dyn Worker>,
    auth_header: Option<&HeaderValue>,
) -> Result<(), ()> {
    let Ok(client) = try_http_client(worker.as_ref()) else {
        return Err(());
    };
    let url = worker.endpoint_url("/v1/models");
    let mut backend_req = client.get(&url);

    // Use caller's auth if provided, otherwise fall back to worker's configured API key.
    // This matches how auth is handled in request routing (e.g. openai/router.rs).
    let worker_auth = auth_header.cloned().or_else(|| {
        worker
            .api_key()
            .and_then(|k| HeaderValue::from_str(&format!("Bearer {k}")).ok())
    });
    if let Some(ref auth) = worker_auth {
        backend_req = apply_provider_headers(backend_req, &url, Some(auth));
    }

    match backend_req.send().await {
        Ok(response) if response.status().is_success() => {
            match response.json::<serde_json::Value>().await {
                Ok(json) => {
                    let data = json
                        .get("data")
                        .and_then(serde_json::Value::as_array)
                        .ok_or(())?;
                    let provider = ProviderType::from_url(&url);
                    let model_cards = ListModelsResponse::parse_upstream(&json, provider);

                    let complete = data.len() == model_cards.len();
                    if !model_cards.is_empty() {
                        tracing::info!(
                            "Model refresh: found {} models from {}",
                            model_cards.len(),
                            Endpoint::redacted_str(&url)
                        );
                        registry.refresh_models(worker, model_cards);
                    }
                    if complete {
                        Ok(())
                    } else {
                        Err(())
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to parse models response from {}: {}",
                        Endpoint::redacted_str(&url),
                        e.without_url()
                    );
                    Err(())
                }
            }
        }
        Ok(response) => {
            tracing::debug!(
                "Model refresh returned non-success status {} from {}",
                response.status(),
                Endpoint::redacted_str(&url)
            );
            Err(())
        }
        Err(e) => {
            tracing::warn!(
                "Failed to fetch models from backend {}: {}",
                Endpoint::redacted_str(&url),
                e.without_url()
            );
            Err(())
        }
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::worker::WorkerSpec;
    use smg_external_router::known;
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};

    use super::*;
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    // Wildcard model support (no `.models()`), so `supports_model` is always true;
    // this isolates the realtime-capability gate.
    fn worker(url: &str, realtime: bool) -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check());
        if realtime {
            b = b.label("realtime", "true");
        }
        Arc::new(b.build())
    }

    /// A worker of `provider` serving exactly `model`, as a spec would declare it.
    fn provider_worker(url: &str, provider: &str, model: &str) -> Arc<dyn Worker> {
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": url,
            "runtime_type": "external",
            "provider": provider,
            "models": [{"id": model}],
        }))
        .expect("worker spec");
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build(),
        )
    }

    #[tokio::test]
    async fn a_router_takes_every_provider_it_serves() {
        // Mixed providers, so the selector filters by router: the
        // OpenAI-compatible router must still reach the xAI worker it is
        // dispatched for, and the Anthropic router must not.
        let registry = WorkerRegistry::new();
        registry.register_or_replace(provider_worker(
            "http://127.0.0.1:18090",
            "openai",
            "gpt-4o",
        ));
        registry.register_or_replace(provider_worker("http://127.0.0.1:18091", "xai", "grok-3"));

        let picked = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "grok-3",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("the OpenAI-compatible router serves xAI workers");
        assert_eq!(picked.url(), "http://127.0.0.1:18091");

        let refused = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await;
        assert!(
            refused.is_err(),
            "an OpenAI worker is not an Anthropic candidate"
        );
    }

    #[tokio::test]
    async fn requires_realtime_selects_only_labeled() {
        let registry = WorkerRegistry::new();
        registry.register_or_replace(worker("http://127.0.0.1:18080", false));
        registry.register_or_replace(worker("http://127.0.0.1:18081", true));

        let picked = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "m",
                require_realtime_capable: true,
                ..Default::default()
            })
            .await
            .expect("a realtime-capable worker should be selected");
        assert_eq!(picked.url(), "http://127.0.0.1:18081");
    }

    #[tokio::test]
    async fn requires_realtime_errors_when_none_capable() {
        let registry = WorkerRegistry::new();
        registry.register_or_replace(worker("http://127.0.0.1:18080", false));

        let res = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "m",
                require_realtime_capable: true,
                ..Default::default()
            })
            .await;
        assert!(
            res.is_err(),
            "no realtime-capable worker => selection fails"
        );
    }

    #[tokio::test]
    async fn without_realtime_flag_any_worker_eligible() {
        let registry = WorkerRegistry::new();
        registry.register_or_replace(worker("http://127.0.0.1:18080", false));

        let res = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "m",
                ..Default::default()
            })
            .await;
        assert!(res.is_ok(), "gate off => a plain worker is eligible");
    }

    #[test]
    fn default_request_does_not_require_realtime() {
        assert!(!SelectWorkerRequest::default().require_realtime_capable);
    }

    /// Every candidate over the thresholds: by default the least-loaded one
    /// serves; under `--worker-overload-shed` the request is refused.
    #[tokio::test]
    async fn all_overloaded_steers_to_the_least_loaded_unless_shedding() {
        let registry = WorkerRegistry::new();
        let busy = worker("http://127.0.0.1:18180", false);
        let quiet = worker("http://127.0.0.1:18181", false);
        for _ in 0..4 {
            busy.increment_load();
        }
        quiet.increment_load();
        registry.register_or_replace(Arc::clone(&busy));
        registry.register_or_replace(Arc::clone(&quiet));
        registry.set_worker_overloaded(&busy, true);
        registry.set_worker_overloaded(&quiet, true);

        let picked = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "m",
                ..Default::default()
            })
            .await
            .expect("steered to the least-loaded worker");
        assert_eq!(picked.url(), "http://127.0.0.1:18181");

        registry.set_overload_shed(true);
        let refused = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "m",
                ..Default::default()
            })
            .await
            .expect_err("shedding refuses the all-overloaded pool");
        assert_eq!(
            error::extract_error_code_from_response(&refused),
            "worker_overload_protection_shed"
        );
    }

    /// One of the five production joins, on a worker registered with a
    /// trailing slash: the model refresh asks the engine for `/v1/models`,
    /// not `//v1/models`, and the registered form stays the registry's key.
    #[tokio::test]
    async fn the_model_refresh_joins_to_a_slashed_registration_with_one_slash() {
        use std::sync::Mutex;

        use axum::{
            http::{header::CONTENT_TYPE, Uri},
            Router,
        };

        let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        let app = Router::new().fallback(move |uri: Uri| {
            let recorder = Arc::clone(&recorder);
            async move {
                recorder.lock().unwrap().push(uri.path().to_owned());
                (
                    [(CONTENT_TYPE, "application/json")],
                    r#"{"object":"list","data":[{"id":"m1","object":"model"}]}"#,
                )
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let slashed = worker(&format!("http://{addr}/"), false);
        let registry = WorkerRegistry::new();
        registry.register(Arc::clone(&slashed)).unwrap();
        let published = || registry.get_routing_snapshot(openai_protocol::UNKNOWN_MODEL_ID);
        let before = published();
        assert!(
            refresh_worker_models(&registry, &slashed, None)
                .await
                .is_ok(),
            "the refresh reads the stub's one model"
        );
        // The cards go through the registry: a snapshot is published for
        // them, and none when the same cards come again.
        let after = published();
        assert!(!Arc::ptr_eq(&before, &after));
        refresh_worker_models(&registry, &slashed, None)
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&after, &published()));
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            ["/v1/models", "/v1/models"]
        );
        assert_eq!(slashed.url(), format!("http://{addr}/"));
    }

    #[tokio::test]
    async fn cold_prewarm_shares_one_inventory_read_and_distinguishes_uncertain_misses() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use axum::{http::StatusCode, routing::get, Json, Router};

        let calls = Arc::new(AtomicUsize::new(0));
        let partial = Arc::new(AtomicBool::new(true));
        let app = Router::new().route(
            "/v1/models",
            get({
                let calls = calls.clone();
                let partial = partial.clone();
                move || {
                    let calls = calls.clone();
                    let partial = partial.clone();
                    async move {
                        calls.fetch_add(1, Ordering::Relaxed);
                        if partial.load(Ordering::Relaxed) {
                            Json(
                                serde_json::json!({"data":[{"id":"confirmed"},{"malformed":true}]}),
                            )
                        } else {
                            Json(serde_json::json!({"data":[]}))
                        }
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "owned synthetic inventory server"
        )]
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let registry = WorkerRegistry::new();
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": format!("http://{address}"),
            "runtime_type": "external",
            "provider": "openai",
        }))
        .unwrap();
        registry
            .register(Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            ))
            .unwrap();
        let inventory = OpenAiInventoryRefresh::default();
        let selector = WorkerSelector::new(&registry);
        let (found, uncertain) = tokio::join!(
            selector.discover_openai_model("confirmed", &inventory),
            selector.discover_openai_model("missing-fixture-model", &inventory),
        );
        assert!(found.is_ok());
        assert_eq!(
            uncertain.unwrap_err().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(selector
            .discover_openai_model("confirmed", &inventory)
            .await
            .is_ok());
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        partial.store(false, Ordering::Relaxed);
        let confirmed_miss = selector
            .discover_openai_model("missing-fixture-model", &inventory)
            .await
            .unwrap_err();
        assert_eq!(confirmed_miss.status(), StatusCode::NOT_FOUND);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        server.abort();
    }

    #[tokio::test]
    async fn prewarm_refreshes_workers_registered_during_a_read_before_confirming_a_miss() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{http::StatusCode, routing::get, Json, Router};
        use tokio::sync::Notify;

        let active = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let new_reads = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/original/v1/models",
                get({
                    let active = active.clone();
                    let release = release.clone();
                    move || {
                        let active = active.clone();
                        let release = release.clone();
                        async move {
                            active.notify_one();
                            release.notified().await;
                            Json(serde_json::json!({"data":[]}))
                        }
                    }
                }),
            )
            .route(
                "/recent/v1/models",
                get({
                    let new_reads = new_reads.clone();
                    move || {
                        let new_reads = new_reads.clone();
                        async move {
                            new_reads.fetch_add(1, Ordering::Relaxed);
                            Json(serde_json::json!({"data":[{"id":"recent-fixture-model"}]}))
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        #[expect(
            clippy::disallowed_methods,
            reason = "owned synthetic inventory server"
        )]
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let registry = WorkerRegistry::new();
        let register = |prefix| {
            registry
                .register(provider_worker(
                    &format!("http://{address}/{prefix}"),
                    "openai",
                    &format!("declared-{prefix}"),
                ))
                .unwrap();
        };
        register("original");
        let inventory = OpenAiInventoryRefresh::default();
        let selector = WorkerSelector::new(&registry);
        let missing = "missing-fixture-model";
        let (request, ()) = tokio::time::timeout(Duration::from_secs(4), async {
            tokio::join!(selector.discover_openai_model(missing, &inventory), async {
                active.notified().await;
                register("recent");
                release.notify_one();
                // The second snapshot also refreshes the original worker.
                active.notified().await;
                release.notify_one();
            },)
        })
        .await
        .unwrap();
        assert_eq!(request.unwrap_err().status(), StatusCode::NOT_FOUND);
        assert_eq!(new_reads.load(Ordering::Relaxed), 1);
        assert!(selector
            .discover_openai_model("recent-fixture-model", &inventory)
            .await
            .is_ok());
        server.abort();
    }

    /// A worker registered with a query whose model list is no JSON: the
    /// refresh's line names the worker masked and does not repeat the query.
    /// The HTTP client's text of a failed body read ends with the request
    /// URL too.
    #[tokio::test]
    async fn an_unparsed_model_refresh_goes_without_the_clients_url_in_its_line() {
        use axum::{
            http::{StatusCode, Uri},
            routing::get,
            Router,
        };

        use crate::observability::logging::test_support::every_line;

        let logs = every_line();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let app = Router::new().route(
            "/v1/models",
            get(|uri: Uri| async move {
                match uri.query() {
                    Some("token=s3cret") => Ok("not json"),
                    _ => Err(StatusCode::BAD_REQUEST),
                }
            }),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only server answering no JSON; handle is aborted at test end"
        )]
        let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });
        let queried = worker(&format!("http://127.0.0.1:{port}?token=s3cret"), false);

        let refreshed = refresh_worker_models(&WorkerRegistry::new(), &queried, None).await;
        server.abort();

        assert!(refreshed.is_err());
        assert!(logs.contain(&format!(
            "Failed to parse models response from http://127.0.0.1:{port}/v1/models: "
        )));
        assert!(!logs.contain("s3cret"));
    }

    fn recorded_credentials(headers: &http::HeaderMap) -> Vec<String> {
        ["authorization", "x-api-key", "x-goog-api-key"]
            .into_iter()
            .filter_map(|name| {
                headers
                    .get(name)
                    .and_then(|value| value.to_str().ok())
                    .map(|value| format!("{name}={value}"))
            })
            .collect()
    }

    fn external_spec_worker(
        url: &str,
        provider: &str,
        model: &str,
        api_key: Option<&str>,
    ) -> Arc<dyn Worker> {
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": url,
            "runtime_type": "external",
            "provider": provider,
            "models": [{"id": model}],
            "api_key": api_key,
        }))
        .expect("worker spec");
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build(),
        )
    }

    #[tokio::test]
    async fn a_miss_without_router_scope_never_forwards_caller_credentials_to_external_workers() {
        use std::sync::Mutex;

        use axum::{
            http::{header::AUTHORIZATION, HeaderMap, StatusCode},
            routing::get,
            Json, Router,
        };

        let openai_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let anthropic_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let gemini_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let record = |seen: Arc<Mutex<Vec<Vec<String>>>>| {
            get(move |headers: HeaderMap| {
                let seen = Arc::clone(&seen);
                async move {
                    seen.lock()
                        .expect("seen lock")
                        .push(recorded_credentials(&headers));
                    Json(serde_json::json!({"data": []}))
                }
            })
        };
        let app = Router::new()
            .route("/openai/v1/models", record(Arc::clone(&openai_seen)))
            .route("/anthropic/v1/models", record(Arc::clone(&anthropic_seen)))
            .route(
                "/googleapis.com/v1/models",
                record(Arc::clone(&gemini_seen)),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "owned loopback stub aborted at test end"
        )]
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });

        let registry = WorkerRegistry::new();
        registry
            .register(external_spec_worker(
                &format!("http://{addr}/openai"),
                "openai",
                "gpt-4o",
                None,
            ))
            .expect("register openai");
        registry
            .register(external_spec_worker(
                &format!("http://{addr}/anthropic"),
                "anthropic",
                "claude-3",
                Some("worker-anthropic-key"),
            ))
            .expect("register anthropic");
        registry
            .register(external_spec_worker(
                &format!("http://{addr}/googleapis.com"),
                "gemini",
                "gemini-2",
                None,
            ))
            .expect("register gemini");

        let mut headers = HeaderMap::new();
        headers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer caller-secret"),
        );
        let err = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                headers: Some(&headers),
                router: None,
                ..Default::default()
            })
            .await
            .expect_err("unknown model must miss");
        server.abort();

        assert_eq!(err.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            *openai_seen.lock().expect("openai lock"),
            vec![Vec::<String>::new()]
        );
        assert_eq!(
            *anthropic_seen.lock().expect("anthropic lock"),
            vec![vec!["x-api-key=worker-anthropic-key".to_owned()]]
        );
        assert_eq!(
            *gemini_seen.lock().expect("gemini lock"),
            vec![Vec::<String>::new()]
        );
    }

    #[tokio::test]
    async fn a_scoped_miss_preserves_byok_passthrough_within_its_router_alone() {
        use std::sync::Mutex;

        use axum::{
            http::{header::AUTHORIZATION, HeaderMap, StatusCode},
            routing::get,
            Json, Router,
        };

        let openai_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let anthropic_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let gemini_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let app = Router::new()
            .route(
                "/openai/v1/models",
                get({
                    let seen = Arc::clone(&openai_seen);
                    move |headers: HeaderMap| {
                        let seen = Arc::clone(&seen);
                        async move {
                            let creds = recorded_credentials(&headers);
                            let authorized = creds
                                .iter()
                                .any(|c| c == "authorization=Bearer caller-openai-key");
                            seen.lock().expect("openai lock").push(creds);
                            if authorized {
                                Ok(Json(
                                    serde_json::json!({"data": [{"id": "byok-openai-model"}]}),
                                ))
                            } else {
                                Err(StatusCode::UNAUTHORIZED)
                            }
                        }
                    }
                }),
            )
            .route(
                "/anthropic/v1/models",
                get({
                    let seen = Arc::clone(&anthropic_seen);
                    move |headers: HeaderMap| {
                        let seen = Arc::clone(&seen);
                        async move {
                            let creds = recorded_credentials(&headers);
                            let authorized =
                                creds.iter().any(|c| c == "x-api-key=caller-anthropic-key");
                            seen.lock().expect("anthropic lock").push(creds);
                            if authorized {
                                Ok(Json(
                                    serde_json::json!({"data": [{"id": "byok-claude-model"}]}),
                                ))
                            } else {
                                Err(StatusCode::UNAUTHORIZED)
                            }
                        }
                    }
                }),
            )
            .route(
                "/googleapis.com/v1/models",
                get({
                    let seen = Arc::clone(&gemini_seen);
                    move |headers: HeaderMap| {
                        let seen = Arc::clone(&seen);
                        async move {
                            let creds = recorded_credentials(&headers);
                            let authorized = creds
                                .iter()
                                .any(|c| c == "x-goog-api-key=caller-gemini-key");
                            seen.lock().expect("gemini lock").push(creds);
                            if authorized {
                                Ok(Json(
                                    serde_json::json!({"data": [{"id": "byok-gemini-model"}]}),
                                ))
                            } else {
                                Err(StatusCode::UNAUTHORIZED)
                            }
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "owned loopback stub aborted at test end"
        )]
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.expect("serve");
        });

        let registry = WorkerRegistry::new();
        let openai_url = format!("http://{addr}/openai");
        let anthropic_url = format!("http://{addr}/anthropic");
        let gemini_url = format!("http://{addr}/googleapis.com");
        registry
            .register(external_spec_worker(
                &openai_url,
                "openai",
                "declared-openai",
                None,
            ))
            .expect("register openai");
        registry
            .register(external_spec_worker(
                &anthropic_url,
                "anthropic",
                "declared-claude",
                None,
            ))
            .expect("register anthropic");
        registry
            .register(external_spec_worker(
                &gemini_url,
                "gemini",
                "declared-gemini",
                None,
            ))
            .expect("register gemini");

        let mut openai_headers = HeaderMap::new();
        openai_headers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer caller-openai-key"),
        );
        let picked_openai = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "byok-openai-model",
                headers: Some(&openai_headers),
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("OpenAI BYOK refresh discovers model");
        assert_eq!(picked_openai.url(), openai_url);
        assert_eq!(
            *openai_seen.lock().expect("openai lock"),
            vec![vec!["authorization=Bearer caller-openai-key".to_owned()]]
        );
        assert!(anthropic_seen.lock().expect("anthropic lock").is_empty());
        assert!(gemini_seen.lock().expect("gemini lock").is_empty());

        let mut anthropic_headers = HeaderMap::new();
        anthropic_headers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer caller-anthropic-key"),
        );
        let picked_anthropic = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "byok-claude-model",
                headers: Some(&anthropic_headers),
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic BYOK refresh discovers model");
        assert_eq!(picked_anthropic.url(), anthropic_url);
        assert_eq!(
            *anthropic_seen.lock().expect("anthropic lock"),
            vec![vec!["x-api-key=caller-anthropic-key".to_owned()]]
        );
        assert_eq!(openai_seen.lock().expect("openai lock").len(), 1);
        assert!(gemini_seen.lock().expect("gemini lock").is_empty());

        let mut gemini_headers = HeaderMap::new();
        gemini_headers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer caller-gemini-key"),
        );
        let picked_gemini = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "byok-gemini-model",
                headers: Some(&gemini_headers),
                router: Some(known::GEMINI),
                ..Default::default()
            })
            .await
            .expect("Gemini BYOK refresh discovers model");
        server.abort();

        assert_eq!(picked_gemini.url(), gemini_url);
        assert_eq!(
            *gemini_seen.lock().expect("gemini lock"),
            vec![vec!["x-goog-api-key=caller-gemini-key".to_owned()]]
        );
        assert_eq!(openai_seen.lock().expect("openai lock").len(), 1);
        assert_eq!(anthropic_seen.lock().expect("anthropic lock").len(), 1);
    }

    #[tokio::test]
    async fn filter_by_router_uses_effective_per_model_provider_for_selection_and_availability() {
        use axum::http::StatusCode;
        use smg_worker::{
            health::circuit_breaker::CircuitBreakerConfig, test_support::RefusedAddress,
        };

        let refused = RefusedAddress::reserve();
        let build = |spec: serde_json::Value| -> Arc<dyn Worker> {
            let spec: WorkerSpec = serde_json::from_value(spec).expect("worker spec");
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 1,
                        ..Default::default()
                    })
                    .health_config(no_health_check())
                    .build(),
            )
        };

        // 1. Generic-URL proxy with an Anthropic card alongside an OpenAI worker.
        let generic_ant_url = format!("{}/litellm", refused.http_url());
        let openai_url = format!("{}/openai", refused.http_url());
        let registry = WorkerRegistry::new();
        registry
            .register(build(serde_json::json!({
                "url": generic_ant_url,
                "runtime_type": "external",
                "models": [{"id": "proxied-ant", "provider": "anthropic"}],
            })))
            .unwrap();
        registry
            .register(build(serde_json::json!({
                "url": openai_url,
                "runtime_type": "external",
                "provider": "openai",
                "models": [{"id": "gpt-4o"}],
            })))
            .unwrap();

        let selector = WorkerSelector::new(&registry);
        let picked = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "proxied-ant",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic router selects generic proxy via its card provider");
        assert_eq!(picked.url(), generic_ant_url);

        let wrong_router = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "proxied-ant",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("OpenAI router rejects an Anthropic-tagged card");
        assert_eq!(wrong_router.status(), StatusCode::NOT_FOUND);

        // 2. Per-card OpenAI override on an Anthropic-default worker: selection and 503 availability.
        let override_ant_url = format!("{}/anthropic", refused.http_url());
        let override_worker = build(serde_json::json!({
            "url": override_ant_url,
            "runtime_type": "external",
            "provider": "anthropic",
            "models": [
                {"id": "claude-3"},
                {"id": "override-gpt", "provider": "openai"},
            ],
        }));
        registry.register(Arc::clone(&override_worker)).unwrap();

        let picked_override = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "override-gpt",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("OpenAI router selects per-card override on Anthropic worker");
        assert_eq!(picked_override.url(), override_ant_url);

        let override_wrong_router = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "override-gpt",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("Anthropic router rejects per-card OpenAI override");
        assert_eq!(override_wrong_router.status(), StatusCode::NOT_FOUND);

        override_worker.record_outcome(500);
        let unavailable = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "override-gpt",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("tripped breaker reports unavailable, not missing");
        assert_eq!(unavailable.status(), StatusCode::SERVICE_UNAVAILABLE);

        // 3. Two generic-URL proxies (both default_provider None) with overlapping model ID.
        let overlap_registry = WorkerRegistry::new();
        let proxy_ant_url = format!("{}/proxy-ant", refused.http_url());
        let proxy_openai_url = format!("{}/proxy-openai", refused.http_url());
        let proxy_ant = build(serde_json::json!({
            "url": proxy_ant_url,
            "runtime_type": "external",
            "models": [{"id": "shared-id", "provider": "anthropic"}],
        }));
        let proxy_openai = build(serde_json::json!({
            "url": proxy_openai_url,
            "runtime_type": "external",
            "models": [{"id": "shared-id", "provider": "openai"}],
        }));
        for _ in 0..4 {
            proxy_ant.increment_load();
        }
        overlap_registry.register(proxy_ant).unwrap();
        overlap_registry.register(proxy_openai).unwrap();

        let overlap_selector = WorkerSelector::new(&overlap_registry);
        let picked_ant = overlap_selector
            .select_worker(&SelectWorkerRequest {
                model_id: "shared-id",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic router picks anthropic-card proxy over lower-load openai proxy");
        assert_eq!(picked_ant.url(), proxy_ant_url);

        let picked_openai = overlap_selector
            .select_worker(&SelectWorkerRequest {
                model_id: "shared-id",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("OpenAI router picks openai-card proxy");
        assert_eq!(picked_openai.url(), proxy_openai_url);
    }
}

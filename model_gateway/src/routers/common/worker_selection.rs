//! Shared worker selection for all routers.
//!
//! Single public API: [`WorkerSelector::select_worker`].

use std::{
    future::Future,
    sync::{Arc, Weak},
    time::Duration,
};

use axum::{http::HeaderMap, response::Response};
use futures_util::future::join_all;
use openai_protocol::{
    messages::ListModelsQuery, models::ListModelsResponse, worker::ProviderType,
};
use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use smg_external_router::ExternalRouterSpec;
use smg_worker::{
    health::overload::STAGE_SELECTION,
    identity::{
        basic::{try_http_client, RuntimeType, Worker},
        endpoint::Endpoint,
    },
};
use tokio::{
    sync::OnceCell,
    time::{sleep_until, timeout_at, Instant},
};

use crate::routers::{
    common::{
        header_utils::ApiProvider,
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
        let deadline = Instant::now() + MODEL_REFRESH_TIMEOUT;
        let result = timeout_at(deadline, async {
            // Allow one retry on membership/health changes within the same
            // deadline. Further churn leaves the answer inconclusive.
            for _ in 0..2 {
                let refresh = inventory.current(workers);
                let complete = *refresh
                    .complete
                    .get_or_init(|| self.refresh_external_models(&refresh.workers, None, deadline))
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

        let external_workers = self.external_model_workers(req.router.as_ref());
        let deadline = Instant::now() + MODEL_REFRESH_TIMEOUT;
        let _ = self
            .refresh_external_models(&external_workers, req.headers, deadline)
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
            Some(router) => filter_by_router(workers, router),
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
            Some(router) => filter_by_router(workers, router),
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

    /// Each worker uses its own URL's auth header, falling back to its
    /// configured key. Each read ends by `deadline` and keeps what it read.
    /// Returns whether every worker in the supplied scope gave a complete inventory.
    async fn refresh_external_models(
        &self,
        external_workers: &[Arc<dyn Worker>],
        headers: Option<&HeaderMap>,
        deadline: Instant,
    ) -> bool {
        if external_workers.is_empty() {
            return true;
        }

        tracing::debug!(
            "Refreshing models for {} external workers",
            external_workers.len()
        );

        join_all(external_workers.iter().map(|worker| {
            refresh_worker_models(self.registry, worker, headers, sleep_until(deadline))
        }))
        .await
        .into_iter()
        .all(|complete| complete)
    }
}

/// In multi-provider setups, keep only the workers `router` takes. In
/// single-provider (or no-provider) setups, return all workers unchanged.
fn filter_by_router(
    workers: Vec<Arc<dyn Worker>>,
    router: &ExternalRouterSpec,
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

    if has_multiple_providers {
        workers
            .into_iter()
            .filter(|w| router.takes(w.default_provider()))
            .collect()
    } else {
        workers
    }
}

/// Refresh a single worker's model list from its `/v1/models` pages.
///
/// The caller's key is extracted and sent per the worker URL's provider, else
/// the worker's own key is sent. Pages with `has_more` are followed from
/// `last_id`; complete reads replace cards via [`WorkerRegistry::refresh_models`],
/// while incomplete or deadline-bounded reads add cards via
/// [`WorkerRegistry::add_models`] so held cards and wildcards survive.
async fn refresh_worker_models(
    registry: &WorkerRegistry,
    worker: &Arc<dyn Worker>,
    headers: Option<&HeaderMap>,
    until: impl Future<Output = ()>,
) -> bool {
    let mut until = std::pin::pin!(until);
    let Ok(client) = try_http_client(worker.as_ref()) else {
        return false;
    };
    let url = worker.endpoint_url("/v1/models");
    let api_provider = ApiProvider::from_url(&url);
    let auth = api_provider.extract_auth_header(headers, worker.api_key());
    let provider = ProviderType::from_url(&url);
    let mut model_cards = Vec::new();
    let mut found = FxHashSet::default();
    let mut parsed_every_card = true;
    let mut after_id: Option<String> = None;
    let mut cursors = FxHashSet::default();

    let read_every_page = loop {
        let asked = match &after_id {
            Some(after_id) => {
                let next = ListModelsQuery {
                    after_id: Some(after_id.clone()),
                    ..Default::default()
                };
                worker.endpoint_url(&format!("/v1/models?{}", next.to_query_string()))
            }
            None => url.clone(),
        };
        let page_req = api_provider.apply_headers(client.get(&asked), auth.as_ref());
        let page = tokio::select! {
            biased;
            () = until.as_mut() => {
                tracing::debug!(
                    "Model refresh of {} reached its deadline",
                    Endpoint::redacted_str(&url)
                );
                break false;
            }
            page = read_models_page(page_req, &url) => page,
        };
        let Ok(page) = page else {
            break false;
        };
        let Some(data) = page.get("data").and_then(serde_json::Value::as_array) else {
            tracing::debug!(
                "Model refresh found no model list in a page from {}",
                Endpoint::redacted_str(&url)
            );
            break false;
        };
        let page_cards = ListModelsResponse::parse_upstream(&page, provider.clone());
        parsed_every_card &= data.len() == page_cards.len();
        model_cards.extend(
            page_cards
                .into_iter()
                .filter(|card| found.insert(card.id.clone())),
        );
        match page.get("has_more") {
            Some(serde_json::Value::Bool(false)) => break true,
            None if after_id.is_none() => break true,
            Some(serde_json::Value::Bool(true)) => {}
            _ => {
                tracing::warn!(
                    "Model refresh received invalid has_more marker from {}",
                    Endpoint::redacted_str(&url)
                );
                break false;
            }
        }
        match page.get("last_id").and_then(serde_json::Value::as_str) {
            Some(last_id) if !last_id.is_empty() && cursors.insert(last_id.to_owned()) => {
                after_id = Some(last_id.to_owned());
            }
            _ => {
                tracing::warn!(
                    "Model refresh found no new page cursor from {}",
                    Endpoint::redacted_str(&url)
                );
                break false;
            }
        }
    };

    let complete = read_every_page && parsed_every_card;
    if model_cards.is_empty() {
        return complete;
    }
    tracing::info!(
        complete,
        "Model refresh: found {} models from {}",
        model_cards.len(),
        Endpoint::redacted_str(&url)
    );
    if complete {
        registry.refresh_models(worker, model_cards);
    } else {
        registry.add_models(worker, model_cards);
    }
    complete
}

async fn read_models_page(
    page_req: reqwest::RequestBuilder,
    url: &str,
) -> Result<serde_json::Value, ()> {
    match page_req.send().await {
        Ok(response) if response.status().is_success() => {
            response.json::<serde_json::Value>().await.map_err(|e| {
                tracing::warn!(
                    "Failed to parse models response from {}: {}",
                    Endpoint::redacted_str(url),
                    e.without_url()
                );
            })
        }
        Ok(response) => {
            tracing::debug!(
                "Model refresh returned non-success status {} from {}",
                response.status(),
                Endpoint::redacted_str(url)
            );
            Err(())
        }
        Err(e) => {
            tracing::warn!(
                "Failed to fetch models from backend {}: {}",
                Endpoint::redacted_str(url),
                e.without_url()
            );
            Err(())
        }
    }
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;
    use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
    use smg_external_router::known;
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};
    use tokio::sync::Barrier;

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
            refresh_worker_models(&registry, &slashed, None, std::future::pending()).await,
            "the refresh reads the stub's one model"
        );
        // The cards go through the registry: a snapshot is published for
        // them, and none when the same cards come again.
        let after = published();
        assert!(!Arc::ptr_eq(&before, &after));
        assert!(refresh_worker_models(&registry, &slashed, None, std::future::pending()).await);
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
            "models": [{"id": "declared"}],
        }))
        .unwrap();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build(),
        );
        registry.register(Arc::clone(&worker)).unwrap();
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
        assert!(worker.supports_model("declared"));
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

        let refreshed = refresh_worker_models(
            &WorkerRegistry::new(),
            &queried,
            None,
            std::future::pending(),
        )
        .await;
        server.abort();

        assert!(!refreshed);
        assert!(logs.contain(&format!(
            "Failed to parse models response from http://127.0.0.1:{port}/v1/models: "
        )));
        assert!(!logs.contain("s3cret"));
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum SecondPage {
        Read,
        Fails,
        Stalls,
        FailsWhenReleased,
    }

    #[expect(clippy::disallowed_methods, reason = "test stub server")]
    async fn two_page_provider(
        second_page: SecondPage,
    ) -> (String, Arc<Barrier>, Arc<Mutex<Vec<Option<String>>>>) {
        use axum::{
            http::{StatusCode, Uri},
            response::IntoResponse,
        };

        let second_asked = Arc::new(Barrier::new(2));
        let second_asked_by_app = Arc::clone(&second_asked);
        let seen_queries = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let seen_queries_by_app = Arc::clone(&seen_queries);
        let app = axum::Router::new().route(
            "/anthropic/v1/models",
            axum::routing::get(move |uri: Uri| {
                let second_asked = Arc::clone(&second_asked_by_app);
                let seen_queries = Arc::clone(&seen_queries_by_app);
                async move {
                    seen_queries.lock().push(uri.query().map(str::to_owned));
                    let second = uri
                        .query()
                        .is_some_and(|query| query.split('&').any(|p| p == "after_id=claude-a"));
                    match second_page {
                        SecondPage::Fails if second => {
                            return StatusCode::SERVICE_UNAVAILABLE.into_response();
                        }
                        SecondPage::Stalls if second => {
                            second_asked.wait().await;
                            std::future::pending::<()>().await;
                        }
                        SecondPage::FailsWhenReleased if second => {
                            second_asked.wait().await;
                            second_asked.wait().await;
                            return StatusCode::SERVICE_UNAVAILABLE.into_response();
                        }
                        _ => {}
                    }
                    let (id, has_more) = if second {
                        ("claude-b", false)
                    } else {
                        ("claude-a", true)
                    };
                    axum::Json(serde_json::json!({
                        "data": [{"id": id}],
                        "has_more": has_more,
                        "first_id": id,
                        "last_id": id,
                    }))
                    .into_response()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("address");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (
            format!("http://{addr}/anthropic"),
            second_asked,
            seen_queries,
        )
    }

    #[tokio::test]
    async fn a_miss_reads_every_page_and_keeps_worker_query_and_cards() {
        for (query, second_page, asked, expected_cards, expected_queries) in [
            (
                "",
                SecondPage::Read,
                "claude-b",
                ["claude-a", "claude-b"],
                [vec![], vec!["after_id=claude-a"]],
            ),
            (
                "?region=west",
                SecondPage::Read,
                "claude-b",
                ["claude-a", "claude-b"],
                [
                    vec!["region=west"],
                    vec!["after_id=claude-a", "region=west"],
                ],
            ),
            (
                "",
                SecondPage::Fails,
                "claude-a",
                ["claude-a", "claude-old"],
                [vec![], vec!["after_id=claude-a"]],
            ),
        ] {
            let (url, _, seen_queries) = two_page_provider(second_page).await;
            let registry = WorkerRegistry::new();
            let worker = provider_worker(&format!("{url}{query}"), "anthropic", "claude-old");
            registry.register_or_replace(Arc::clone(&worker));

            let picked = WorkerSelector::new(&registry)
                .select_worker(&SelectWorkerRequest {
                    model_id: asked,
                    router: Some(known::ANTHROPIC),
                    ..Default::default()
                })
                .await;
            let mut held: Vec<String> = worker.models().into_iter().map(|card| card.id).collect();
            held.sort();
            let recorded: Vec<Vec<String>> = seen_queries
                .lock()
                .iter()
                .map(|raw| {
                    let mut parts: Vec<String> = raw
                        .as_deref()
                        .into_iter()
                        .flat_map(|q| q.split('&'))
                        .map(str::to_owned)
                        .collect();
                    parts.sort();
                    parts
                })
                .collect();
            let wanted_queries: Vec<Vec<String>> = expected_queries
                .into_iter()
                .map(|parts| parts.into_iter().map(str::to_owned).collect())
                .collect();
            assert_eq!(
                (picked.is_ok(), held, recorded),
                (
                    true,
                    expected_cards.map(str::to_owned).to_vec(),
                    wanted_queries
                ),
                "query {query:?}, second_page {second_page:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_partial_refresh_keeps_a_wildcard_worker_serving_any_model() {
        use axum::http::StatusCode;

        let (url, _, _) = two_page_provider(SecondPage::Fails).await;
        let registry = WorkerRegistry::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
        );
        registry.register_or_replace(Arc::clone(&worker));
        let selector = WorkerSelector::new(&registry);

        let page_one = selector
            .discover_openai_model("claude-a", &OpenAiInventoryRefresh::default())
            .await;
        let unread = selector
            .discover_openai_model("claude-b", &OpenAiInventoryRefresh::default())
            .await;
        assert_eq!(
            (
                page_one.map_err(|response| response.status()),
                unread.map_err(|response| response.status()),
            ),
            (
                Err(StatusCode::SERVICE_UNAVAILABLE),
                Err(StatusCode::SERVICE_UNAVAILABLE),
            )
        );
        assert!(worker.models().is_empty(), "wildcard keeps no cards");
        assert!(worker.supports_model("claude-b"), "wildcard survives");
        for model_id in ["claude-a", "claude-b"] {
            assert!(
                selector
                    .select_worker(&SelectWorkerRequest {
                        model_id,
                        router: Some(known::OPENAI),
                        ..Default::default()
                    })
                    .await
                    .is_ok(),
                "wildcard still serves {model_id}"
            );
        }
    }

    #[tokio::test]
    async fn a_miss_sends_each_worker_urls_own_auth_header() {
        use axum::{http::Uri, routing::get, Json, Router};

        let anthropic_seen = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let gemini_seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let openai_seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let app = Router::new()
            .route(
                "/anthropic/v1/models",
                get({
                    let seen = Arc::clone(&anthropic_seen);
                    move |uri: Uri, headers: HeaderMap| {
                        let seen = Arc::clone(&seen);
                        async move {
                            let key = headers
                                .get("x-api-key")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or_default()
                                .to_owned();
                            let ver = headers
                                .get("anthropic-version")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or_default()
                                .to_owned();
                            seen.lock().push((key, ver));
                            let second = uri
                                .query()
                                .is_some_and(|q| q.split('&').any(|p| p == "after_id=claude-a"));
                            let (id, has_more) = if second {
                                ("claude-b", false)
                            } else {
                                ("claude-a", true)
                            };
                            Json(serde_json::json!({
                                "data": [{"id": id}],
                                "has_more": has_more,
                                "last_id": id,
                            }))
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
                            let key = headers
                                .get("x-goog-api-key")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or_default()
                                .to_owned();
                            seen.lock().push(key);
                            Json(serde_json::json!({"data": [{"id": "gemini-b"}]}))
                        }
                    }
                }),
            )
            .route(
                "/openai.com/v1/models",
                get({
                    let seen = Arc::clone(&openai_seen);
                    move |headers: HeaderMap| {
                        let seen = Arc::clone(&seen);
                        async move {
                            let key = headers
                                .get("authorization")
                                .and_then(|v| v.to_str().ok())
                                .unwrap_or_default()
                                .to_owned();
                            seen.lock().push(key);
                            Json(serde_json::json!({"data": [{"id": "gpt-b"}]}))
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("address");
        #[expect(clippy::disallowed_methods, reason = "test stub server")]
        let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

        let registry = WorkerRegistry::new();
        for (path, provider, model) in [
            ("anthropic", "anthropic", "claude-old"),
            ("googleapis.com", "gemini", "gemini-old"),
            ("openai.com", "openai", "gpt-old"),
        ] {
            let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
                "url": format!("http://{addr}/{path}"),
                "runtime_type": "external",
                "provider": provider,
                "api_key": "worker-key",
                "models": [{"id": model}],
            }))
            .expect("worker spec");
            registry.register_or_replace(Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            ));
        }

        let mut headers = HeaderMap::new();
        headers.insert("x-api-key", HeaderValue::from_static("caller-anthropic"));
        headers.insert("x-goog-api-key", HeaderValue::from_static("caller-gemini"));
        headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer caller-openai"),
        );

        let picked = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-b",
                headers: Some(&headers),
                ..Default::default()
            })
            .await;

        assert_eq!(*gemini_seen.lock(), ["caller-gemini"]);
        assert_eq!(*openai_seen.lock(), ["Bearer caller-openai"]);
        assert_eq!(
            *anthropic_seen.lock(),
            [
                ("caller-anthropic".to_owned(), "2023-06-01".to_owned()),
                ("caller-anthropic".to_owned(), "2023-06-01".to_owned()),
            ]
        );
        assert!(picked.is_ok(), "second page claude-b is found");

        // Without Authorization, provider-specific caller headers still beat worker.api_key().
        anthropic_seen.lock().clear();
        gemini_seen.lock().clear();
        let mut provider_only = HeaderMap::new();
        provider_only.insert("x-api-key", HeaderValue::from_static("only-anthropic"));
        provider_only.insert("x-goog-api-key", HeaderValue::from_static("only-gemini"));

        let _ = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-claude",
                headers: Some(&provider_only),
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await;
        let _ = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-gemini",
                headers: Some(&provider_only),
                router: Some(known::GEMINI),
                ..Default::default()
            })
            .await;
        assert_eq!(
            *anthropic_seen.lock(),
            [
                ("only-anthropic".to_owned(), "2023-06-01".to_owned()),
                ("only-anthropic".to_owned(), "2023-06-01".to_owned()),
            ]
        );
        assert_eq!(*gemini_seen.lock(), ["only-gemini"]);

        // Without caller headers, each worker falls back to its own configured key.
        anthropic_seen.lock().clear();
        gemini_seen.lock().clear();
        openai_seen.lock().clear();
        let _ = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-any",
                ..Default::default()
            })
            .await;
        server.abort();

        assert_eq!(
            *anthropic_seen.lock(),
            [
                ("worker-key".to_owned(), "2023-06-01".to_owned()),
                ("worker-key".to_owned(), "2023-06-01".to_owned()),
            ]
        );
        assert_eq!(*gemini_seen.lock(), ["worker-key"]);
        assert_eq!(*openai_seen.lock(), ["Bearer worker-key"]);
    }

    #[tokio::test]
    async fn a_refresh_stops_at_its_deadline() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use SecondPage::{Fails, Read, Stalls};

        // Case 1: stalled first page stops when the deadline fires and leaves held cards intact.
        let first_asked = Arc::new(Barrier::new(2));
        let first_asked_app = Arc::clone(&first_asked);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_app = Arc::clone(&hits);
        let stall_app = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(move || {
                let first_asked = Arc::clone(&first_asked_app);
                let hits = Arc::clone(&hits_app);
                async move {
                    hits.fetch_add(1, Ordering::Relaxed);
                    first_asked.wait().await;
                    std::future::pending::<&'static str>().await
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("address");
        #[expect(clippy::disallowed_methods, reason = "test stub server")]
        let server =
            tokio::spawn(async move { axum::serve(listener, stall_app).await.expect("serve") });

        let registry = WorkerRegistry::new();
        let worker = provider_worker(&format!("http://{addr}"), "openai", "gpt-old");
        registry.register_or_replace(Arc::clone(&worker));

        let complete = tokio::time::timeout(
            Duration::from_secs(4),
            refresh_worker_models(&registry, &worker, None, async {
                first_asked.wait().await;
            }),
        )
        .await
        .expect("refresh must stop once its deadline resolves");
        assert!(!complete);
        assert_eq!(worker.models(), vec![ModelCard::new("gpt-old")]);

        // An already-elapsed deadline stops before sending any request.
        let before_hits = hits.load(Ordering::Relaxed);
        let past = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);
        let expired = WorkerSelector::new(&registry)
            .refresh_external_models(std::slice::from_ref(&worker), None, past)
            .await;
        server.abort();
        assert!(!expired);
        assert_eq!(hits.load(Ordering::Relaxed), before_hits);

        // Case 2: complete vs failed vs stalled page 2 across carded, aliased, and wildcard workers.
        let aliased = || ModelCard::new("claude-a").with_alias("x");
        let old = || ModelCard::new("claude-old");
        let none = Vec::<&str>::new;
        for (second_page, holds, wanted) in [
            (
                Read,
                vec![aliased()],
                vec![("claude-a", none()), ("claude-b", none())],
            ),
            (Fails, vec![aliased()], vec![("claude-a", vec!["x"])]),
            (Stalls, vec![aliased()], vec![("claude-a", vec!["x"])]),
            (
                Fails,
                vec![old()],
                vec![("claude-old", none()), ("claude-a", none())],
            ),
            (
                Stalls,
                vec![old()],
                vec![("claude-old", none()), ("claude-a", none())],
            ),
            (Fails, vec![], vec![]),
            (Stalls, vec![], vec![]),
        ] {
            let (url, second_asked, _) = two_page_provider(second_page).await;
            let registry = WorkerRegistry::new();
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&url)
                    .runtime_type(RuntimeType::External)
                    .models(holds.clone())
                    .health_config(no_health_check())
                    .build(),
            );
            registry.register_or_replace(Arc::clone(&worker));
            let until = async {
                if second_page == Stalls {
                    second_asked.wait().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };

            let complete = tokio::time::timeout(
                Duration::from_secs(4),
                refresh_worker_models(&registry, &worker, None, until),
            )
            .await
            .expect("refresh completes within timeout");
            assert_eq!(worker.supports_model("claude-z"), holds.is_empty());
            let cards = worker.models();
            let summary: Vec<(&str, Vec<&str>)> = cards
                .iter()
                .map(|card| {
                    (
                        card.id.as_str(),
                        card.aliases.iter().map(String::as_str).collect(),
                    )
                })
                .collect();
            assert_eq!(
                (complete, summary),
                (second_page == Read, wanted),
                "holds {holds:?}, second_page {second_page:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_refresh_stops_on_missing_or_repeated_cursor() {
        use axum::{http::Uri, routing::get, Json, Router};

        for (case, repeat_cursor) in [("missing_last_id", false), ("repeated_last_id", true)] {
            let app = Router::new().route(
                "/anthropic/v1/models",
                get(move |uri: Uri| async move {
                    let second = uri
                        .query()
                        .is_some_and(|q| q.split('&').any(|p| p == "after_id=claude-a"));
                    if repeat_cursor {
                        let id = if second { "claude-b" } else { "claude-a" };
                        Json(serde_json::json!({
                            "data": [{"id": id}],
                            "has_more": true,
                            "last_id": "claude-a",
                        }))
                    } else {
                        Json(serde_json::json!({
                            "data": [{"id": "claude-a"}],
                            "has_more": true,
                        }))
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("address");
            #[expect(clippy::disallowed_methods, reason = "test stub server")]
            let server =
                tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

            let registry = WorkerRegistry::new();
            let worker = provider_worker(
                &format!("http://{addr}/anthropic"),
                "anthropic",
                "claude-old",
            );
            registry.register_or_replace(Arc::clone(&worker));

            let complete = tokio::time::timeout(
                Duration::from_secs(4),
                refresh_worker_models(&registry, &worker, None, std::future::pending()),
            )
            .await
            .expect("bad cursor must terminate");
            server.abort();

            assert!(!complete, "{case}");
            let mut held: Vec<String> = worker.models().into_iter().map(|card| card.id).collect();
            held.sort();
            let expected = if repeat_cursor {
                vec![
                    "claude-a".to_owned(),
                    "claude-b".to_owned(),
                    "claude-old".to_owned(),
                ]
            } else {
                vec!["claude-a".to_owned(), "claude-old".to_owned()]
            };
            assert_eq!(held, expected, "{case}");
        }
    }

    #[tokio::test]
    async fn prewarm_rechecks_removed_wildcard_worker_and_returns_not_found() {
        use axum::http::StatusCode;

        let (url, second_asked, _) = two_page_provider(SecondPage::FailsWhenReleased).await;
        let registry = WorkerRegistry::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
        );
        registry.register_or_replace(Arc::clone(&worker));
        let selector = WorkerSelector::new(&registry);
        let inventory = OpenAiInventoryRefresh::default();
        let (found, ()) = tokio::time::timeout(Duration::from_secs(6), async {
            tokio::join!(
                selector.discover_openai_model("claude-a", &inventory),
                async {
                    second_asked.wait().await;
                    assert!(registry.remove_by_url(worker.url()).is_some());
                    second_asked.wait().await;
                }
            )
        })
        .await
        .expect("discovery completes within timeout");
        assert_eq!(
            found.map_err(|response| response.status()),
            Err(StatusCode::NOT_FOUND)
        );
    }

    #[tokio::test]
    async fn a_malformed_entry_on_any_page_adds_cards_without_erasing_or_narrowing() {
        use axum::{http::Uri, routing::get, Json, Router};

        let app = Router::new()
            .route(
                "/paged/v1/models",
                get(|uri: Uri| async move {
                    let second = uri
                        .query()
                        .is_some_and(|q| q.split('&').any(|p| p == "after_id=cursor-1"));
                    if second {
                        Json(serde_json::json!({
                            "data": [{"id": "claude-b"}],
                            "has_more": false,
                            "last_id": "claude-b",
                        }))
                    } else {
                        Json(serde_json::json!({
                            "data": [{"malformed": true}],
                            "has_more": true,
                            "last_id": "cursor-1",
                        }))
                    }
                }),
            )
            .route(
                "/single/v1/models",
                get(|| async {
                    Json(serde_json::json!({
                        "data": [{"id": "claude-a"}, {"malformed": true}],
                    }))
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("address");
        #[expect(clippy::disallowed_methods, reason = "test stub server")]
        let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

        let registry = WorkerRegistry::new();
        let carded = provider_worker(&format!("http://{addr}/paged"), "anthropic", "claude-old");
        registry.register_or_replace(Arc::clone(&carded));
        let complete =
            refresh_worker_models(&registry, &carded, None, std::future::pending()).await;
        let mut held: Vec<String> = carded.models().into_iter().map(|card| card.id).collect();
        held.sort();
        assert_eq!(
            (complete, held),
            (false, vec!["claude-b".to_owned(), "claude-old".to_owned()]),
            "malformed first page must not erase held cards"
        );

        let wildcard: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}/single"))
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
        );
        registry.register_or_replace(Arc::clone(&wildcard));
        let complete =
            refresh_worker_models(&registry, &wildcard, None, std::future::pending()).await;
        server.abort();
        assert!(!complete);
        assert!(
            wildcard.models().is_empty(),
            "malformed entry must not narrow a wildcard worker"
        );
        assert!(wildcard.supports_model("unlisted"));
    }

    #[tokio::test]
    async fn a_non_boolean_has_more_marker_is_treated_as_incomplete() {
        use axum::{
            http::{StatusCode, Uri},
            routing::get,
            Json, Router,
        };

        for (case, payload) in [
            (
                "string_true",
                serde_json::json!({"data": [{"id": "gpt-a"}], "has_more": "true", "last_id": "gpt-a"}),
            ),
            (
                "integer_one",
                serde_json::json!({"data": [{"id": "gpt-a"}], "has_more": 1, "last_id": "gpt-a"}),
            ),
            (
                "null",
                serde_json::json!({"data": [{"id": "gpt-a"}], "has_more": null}),
            ),
            ("missing_on_page_2", serde_json::Value::Null),
        ] {
            let app = Router::new().route(
                "/v1/models",
                get({
                    let payload = payload.clone();
                    move |uri: Uri| {
                        let payload = payload.clone();
                        async move {
                            if case != "missing_on_page_2" {
                                return Json(payload);
                            }
                            let second = uri
                                .query()
                                .is_some_and(|q| q.split('&').any(|p| p == "after_id=gpt-a"));
                            if second {
                                Json(serde_json::json!({"data": [{"id": "gpt-b"}]}))
                            } else {
                                Json(serde_json::json!({
                                    "data": [{"id": "gpt-a"}],
                                    "has_more": true,
                                    "last_id": "gpt-a",
                                }))
                            }
                        }
                    }
                }),
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("address");
            #[expect(clippy::disallowed_methods, reason = "test stub server")]
            let server =
                tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

            let registry = WorkerRegistry::new();
            let worker = provider_worker(&format!("http://{addr}"), "openai", "gpt-old");
            registry.register_or_replace(Arc::clone(&worker));

            let missed = WorkerSelector::new(&registry)
                .discover_openai_model("gpt-missing", &OpenAiInventoryRefresh::default())
                .await;
            server.abort();

            let mut held: Vec<String> = worker.models().into_iter().map(|card| card.id).collect();
            held.sort();
            let expected = if case == "missing_on_page_2" {
                vec!["gpt-a".to_owned(), "gpt-b".to_owned(), "gpt-old".to_owned()]
            } else {
                vec!["gpt-a".to_owned(), "gpt-old".to_owned()]
            };
            assert_eq!(
                (missed.map_err(|response| response.status()), held),
                (Err(StatusCode::SERVICE_UNAVAILABLE), expected),
                "{case}"
            );
        }
    }
}

use std::{
    sync::{Arc, Weak},
    time::Duration,
};

use axum::{http::HeaderValue, response::Response};
use futures_util::future::join_all;
use openai_protocol::{model_card::ModelCard, models::ListModelsResponse};
use parking_lot::Mutex;
use smg_external_router::ExternalRouterSpec;
use smg_worker::{
    health::overload::STAGE_SELECTION,
    identity::{
        basic::{try_http_client, RuntimeType, Worker},
        endpoint::Endpoint,
    },
    registry::{
        ExternalReadinessScope, Generation, ModelProviderGroup, RoutingPool, RoutingSnapshot,
    },
};
use tokio::sync::OnceCell;

use crate::routers::{
    common::{
        header_utils::{apply_provider_headers, extract_auth_header},
        overload, placement,
        snapshot::{WorkerRegistry, WorkerRegistryExt},
    },
    error, provider_support,
};

/// Selects a worker for a request from the worker registry, refreshing external model lists on a
/// miss.
pub struct WorkerSelector<'a> {
    registry: &'a WorkerRegistry,
}

pub use smg_external_router::worker::SelectWorkerRequest;

const MODEL_REFRESH_TIMEOUT: Duration = Duration::from_secs(5);

/// Callers hold the shared prewarm refresh for its duration, so results do not outlive requests and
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

/// The 503 for a miss behind an incomplete model refresh: the model may exist.
fn model_inventory_unavailable() -> Response {
    error::service_unavailable(
        "model_inventory_unavailable",
        "Model discovery was incomplete. Retry the request.",
    )
}

/// `router.takes`, not `filter_by_router`, even in a one-provider fleet: the caller's key
/// reaches every worker returned and must not reach another provider.
fn router_takes(router: Option<&ExternalRouterSpec>, worker: &Arc<dyn Worker>) -> bool {
    router.is_none_or(|router| router.takes(worker.default_provider()))
}

fn external_scope_workers<'a>(
    routing: &'a RoutingSnapshot,
    router: Option<ExternalRouterSpec>,
    model_id: &str,
) -> (impl Iterator<Item = &'a Arc<dyn Worker>> + 'a, bool) {
    let overrides = routing
        .model_provider_group(model_id)
        .map_or(&[][..], ModelProviderGroup::overrides);
    let takes_override = move |w: &Arc<dyn Worker>, prov: &_| {
        w.metadata().spec.runtime_type == RuntimeType::External
            && router.is_some_and(|r| !r.takes(w.default_provider()) && r.takes(Some(prov)))
    };
    let has_override = overrides.iter().any(|(w, p)| takes_override(w, p));
    let by_default = routing
        .external_provider_groups()
        .iter()
        .filter(move |(prov, _)| router.is_none_or(|r| r.takes(prov.as_ref())))
        .flat_map(|(_, workers)| workers.iter());
    let by_override = overrides
        .iter()
        .filter_map(move |(w, p)| takes_override(w, p).then_some(w));
    (by_default.chain(by_override), has_override)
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
                        model_inventory_unavailable()
                    });
                }
            }
            Err(model_inventory_unavailable())
        })
        .await;

        match result {
            Ok(result) => result,
            // Workers can publish their cards before all reads finish.
            Err(_) if has_model(&workers_now()) => Ok(()),
            Err(_) => Err(model_inventory_unavailable()),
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
    /// 4. Return an error distinguishing "model not found", "all workers
    ///    circuit-broken" and a miss behind an incomplete refresh.
    pub async fn select_worker(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn Worker>, Response> {
        if let Some(worker) = self.find_best_worker(req) {
            return Ok(worker);
        }

        // Shed before the refresh, not after: an all-vetoed fleet is not un-vetoed by re-reading
        // model lists, and the refresh costs up to 5 s to reach a 503 without the shed code.
        if let Some(verdict) = self.all_overloaded_verdict(req) {
            return verdict;
        }

        tracing::debug!(
            model = req.model_id,
            "No worker found, refreshing external worker models"
        );

        let auth = extract_auth_header(req.router.as_ref().and(req.headers), None);
        // Only eligible workers leave a miss unconfirmed; card refreshes keep members and readiness.
        let router = req.router.as_ref();
        let scope = ExternalReadinessScope::new(
            req.worker_type,
            req.connection_mode,
            req.require_realtime_capable,
            |p| router.is_none_or(|r| r.takes(p)),
            router.is_none_or(ExternalRouterSpec::may_take_custom_provider),
        );
        let readiness_before = self.registry.external_readiness_generation(scope);
        let fleet = self.registry.global_generation();
        let eligible = |w: &Arc<dyn Worker>| {
            Self::matches_worker_filters(w, req)
                && (!req.require_realtime_capable || w.is_realtime_capable())
        };
        let (mut could_serve, mut others) = (Vec::new(), Vec::new());
        let (scope_before, has_override_before) =
            external_scope_workers(fleet.routing(), req.router, req.model_id);
        for w in scope_before {
            if w.is_healthy() {
                if eligible(w) {
                    could_serve.push(Arc::clone(w));
                } else {
                    others.push(Arc::clone(w));
                }
            }
        }
        let (complete, _) = tokio::join!(
            self.refresh_external_models(&could_serve, auth.as_ref()),
            self.refresh_external_models(&others, auth.as_ref()),
        );

        self.find_best_worker(req).ok_or_else(|| {
            if self.any_worker_supports_model(req) {
                error::service_unavailable(
                    "service_unavailable",
                    format!(
                        "All workers for model '{}' are temporarily unavailable",
                        req.model_id
                    ),
                )
            } else if complete && {
                let after = self.registry.global_generation();
                let (scope_after, has_override_after) =
                    external_scope_workers(after.routing(), req.router, req.model_id);
                let same_readiness = req.runtime_type.is_some_and(|r| r != RuntimeType::External)
                    || (!has_override_before
                        && !has_override_after
                        && readiness_before.is_some()
                        && readiness_before == self.registry.external_readiness_generation(scope));
                (same_readiness && Arc::ptr_eq(fleet.members(), after.members())) || {
                    let mut now: Vec<_> = scope_after
                        .filter(|w| eligible(w) && w.is_healthy())
                        .cloned()
                        .collect();
                    could_serve.sort_unstable_by_key(|w| Arc::as_ptr(w).cast::<()>());
                    now.sort_unstable_by_key(|w| Arc::as_ptr(w).cast::<()>());
                    same_workers(&could_serve, &now)
                }
            } {
                error::model_not_found(req.model_id)
            } else {
                model_inventory_unavailable()
            }
        })
    }

    fn candidates<'b>(
        routing: &'b RoutingSnapshot,
        req: &'b SelectWorkerRequest<'_>,
        keep: impl Fn(&Arc<dyn Worker>) -> bool + 'b,
    ) -> impl Iterator<Item = &'b Arc<dyn Worker>> + 'b {
        let group = routing.model_provider_group(req.model_id);
        let filter_router = req.router.filter(|router| {
            routing.has_multiple_default_providers(
                req.worker_type,
                req.connection_mode,
                req.runtime_type,
            ) || group.is_some_and(|g| {
                g.overrides().iter().any(|(w, prov)| {
                    Self::matches_worker_filters(w, req)
                        && !router.takes(w.default_provider())
                        && router.takes(Some(prov))
                })
            })
        });
        let supporters = group
            .map_or(&[][..], ModelProviderGroup::supporters)
            .iter()
            .map(|(w, prov)| (w, prov.as_ref()));
        let wildcards = routing
            .wildcard_workers()
            .iter()
            .map(|w| (w, w.default_provider()));
        supporters
            .chain(wildcards)
            .filter_map(move |(w, effective)| {
                (Self::matches_worker_filters(w, req)
                    && keep(w)
                    && (!req.require_realtime_capable || w.is_realtime_capable())
                    && filter_router
                        .is_none_or(|r| r.takes(w.default_provider()) || r.takes(effective)))
                .then_some(w)
            })
    }

    /// The shed path takes the same pool without the `is_available()` veto, so the shed verdict
    /// describes exactly what selection saw.
    fn candidate_pool(
        &self,
        req: &SelectWorkerRequest<'_>,
        require_available: bool,
    ) -> Vec<Arc<dyn Worker>> {
        let fleet = self.registry.global_generation();
        Self::candidates(fleet.routing(), req, move |w| {
            !require_available || w.is_available()
        })
        .cloned()
        .collect()
    }

    fn find_best_worker(&self, req: &SelectWorkerRequest<'_>) -> Option<Arc<dyn Worker>> {
        let fleet = self.registry.global_generation();
        Self::candidates(fleet.routing(), req, |w| w.is_available())
            .min_by_key(|w| w.load())
            .cloned()
    }

    /// `None` when the pool is not all-vetoed or nothing in it is routable, so the usual miss
    /// handling continues.
    fn all_overloaded_verdict(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Option<Result<Arc<dyn Worker>, Response>> {
        let candidates = self.candidate_pool(req, false);
        let shedding = self.registry.overload_shed_enabled();
        if let Some(shed) = overload::shed_if_all_overloaded(&candidates, req.model_id, shedding) {
            let pools: &[(&'static str, RoutingPool)] =
                if req.router.is_some() || req.runtime_type == Some(RuntimeType::External) {
                    &[("external", RoutingPool::External)]
                } else {
                    &[("regular", RoutingPool::HttpRegular)]
                };
            return Some(Err(placement::report_candidate_overload_shed(
                self.registry,
                placement::RefusalSite {
                    function: "WorkerSelector::select_worker",
                    mode: "Regular",
                    pools,
                    canonical: false,
                },
                req.model_id,
                candidates.len(),
                shed,
            )));
        }
        overload::fallback_if_all_vetoed(&candidates, req.model_id, STAGE_SELECTION, shedding)
            .map(Ok)
    }

    /// Ignores the circuit breaker, to tell "model not found" from "all workers circuit-broken".
    fn any_worker_supports_model(&self, req: &SelectWorkerRequest<'_>) -> bool {
        Self::candidates(self.registry.global_generation().routing(), req, |w| {
            w.is_healthy()
        })
        .next()
        .is_some()
    }

    fn external_model_workers(&self, router: Option<&ExternalRouterSpec>) -> Vec<Arc<dyn Worker>> {
        self.registry
            .get_routing_workers()
            .iter()
            .filter(|worker| {
                worker.metadata().spec.runtime_type == RuntimeType::External
                    && worker.is_healthy()
                    && router_takes(router, worker)
            })
            .cloned()
            .collect()
    }

    /// Each worker uses its own configured key when the caller sends none.
    /// Returns whether every worker in the supplied scope gave its inventory.
    #[must_use = "a miss behind an incomplete refresh is unconfirmed"]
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

        tokio::time::timeout(MODEL_REFRESH_TIMEOUT, join_all(futures))
            .await
            .is_ok_and(|results| results.iter().all(Result::is_ok))
    }
}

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
                    let model_cards = ListModelsResponse::parse_upstream(&json, None);

                    let complete = data.len() == model_cards.len();
                    if !model_cards.is_empty() {
                        let model_cards = preserve_card_providers(worker.as_ref(), model_cards);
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

fn preserve_card_providers(worker: &dyn Worker, mut cards: Vec<ModelCard>) -> Vec<ModelCard> {
    use crate::workflow::steps::external::infer_provider_from_id;

    let spec = &worker.metadata().spec;
    let worker_provider = provider_support::provider_of(spec);
    let is_external = spec.runtime_type == RuntimeType::External;
    let spec_provider = worker
        .single_spec_provider()
        .filter(|_| is_external && worker_provider.is_none());
    for card in &mut cards {
        if card.provider.is_none() {
            let known = worker.known_card_provider(&card.id);
            let unseen = known.is_none();
            card.provider = known
                .flatten()
                .or_else(|| worker_provider.clone())
                .or_else(|| {
                    (is_external && unseen).then(|| {
                        infer_provider_from_id(&card.id).or_else(|| spec_provider.cloned())
                    })?
                });
        }
    }
    cards
}

#[cfg(test)]
mod tests {
    use openai_protocol::worker::{ProviderType, WorkerSpec};
    use smg_external_router::known;
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};

    use super::*;
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    // Wildcard model support (no `.models()`), so `supports_model` is always true.
    fn worker(url: &str, realtime: bool) -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check());
        if realtime {
            b = b.label("realtime", "true");
        }
        Arc::new(b.build())
    }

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

    #[tokio::test]
    async fn wildcard_overload_shed_reports_filtered_candidate_count() {
        use crate::{
            middleware::ReportedRefusal, observability::logging::test_support::every_line,
        };

        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let overloaded = worker("http://127.0.0.1:18185", false);
        let unhealthy = worker("http://127.0.0.1:18186", false);
        unhealthy.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        registry.register_or_replace(Arc::clone(&overloaded));
        registry.register_or_replace(Arc::clone(&unhealthy));
        registry.set_worker_overloaded(&overloaded, true);
        let lines = every_line();

        let refused = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "m-wildcard-shed",
                ..Default::default()
            })
            .await
            .expect_err("all routable wildcard workers overloaded must shed");

        assert!(refused.extensions().get::<ReportedRefusal>().is_some());
        lines.assert(|captured| {
            let joined = captured.join("\n");
            for expected in ["workers=2", "pool=regular 2"] {
                if !joined.contains(expected) {
                    return Err(format!("{expected} missing from {joined:?}"));
                }
            }
            if joined.contains("overloaded=") {
                return Err(format!(
                    "filtered shed must not count unready candidates as overloaded: {joined:?}"
                ));
            }
            Ok(())
        });
    }

    #[tokio::test]
    async fn external_router_overload_shed_reports_external_pool() {
        use crate::{
            middleware::ReportedRefusal, observability::logging::test_support::every_line,
        };

        let registry = WorkerRegistry::new();
        registry.set_overload_shed(true);
        let w = provider_worker("http://127.0.0.1:18187", "openai", "gpt-4o-shed");
        registry.register_or_replace(Arc::clone(&w));
        registry.set_worker_overloaded(&w, true);
        let lines = every_line();

        let refused = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o-shed",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("overloaded external worker must shed");

        assert!(refused.extensions().get::<ReportedRefusal>().is_some());
        lines.assert(|captured| {
            let joined = captured.join("\n");
            for expected in ["workers=1", "pool=external 1"] {
                if !joined.contains(expected) {
                    return Err(format!("{expected} missing from {joined:?}"));
                }
            }
            if joined.contains("overloaded=") {
                return Err(format!("unexpected overloaded field in {joined:?}"));
            }
            Ok(())
        });
    }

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

    async fn spawn_stub_server(
        app: axum::Router,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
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
        (addr, server)
    }

    #[tokio::test]
    async fn providerless_refresh_preserves_declared_card_providers_on_generic_proxy() {
        use std::sync::atomic::{AtomicBool, Ordering};

        use axum::{routing::get, Json, Router};

        let partial = Arc::new(AtomicBool::new(false));
        let app = Router::new().route(
            "/v1/models",
            get({
                let partial = Arc::clone(&partial);
                move || {
                    let partial = Arc::clone(&partial);
                    async move {
                        if partial.load(Ordering::Relaxed) {
                            Json(serde_json::json!({"data": [{"id": "private-ant"}]}))
                        } else {
                            Json(serde_json::json!({
                                "data": [
                                    {"id": "private-ant"},
                                    {"id": "private-ant-2026-01-01"}
                                ]
                            }))
                        }
                    }
                }
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}"))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .model(
                    ModelCard::new("private-ant")
                        .with_alias("private-ant-2026-01-01")
                        .with_provider(ProviderType::Anthropic),
                )
                .health_config(no_health_check())
                .build(),
        );
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");

        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("initial refresh succeeds");
        let cards = proxy.models();
        assert_eq!(cards.len(), 2);
        for card in &cards {
            assert_eq!(
                card.provider,
                Some(ProviderType::Anthropic),
                "refreshed card {} must keep declared provider",
                card.id
            );
            assert_eq!(card.provider.as_ref(), proxy.provider_for_model(&card.id));
            assert!(known::ANTHROPIC.takes(card.provider.as_ref()));
            assert!(!known::OPENAI.takes(card.provider.as_ref()));
        }

        partial.store(true, Ordering::Relaxed);
        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("partial refresh succeeds");
        partial.store(false, Ordering::Relaxed);
        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("restored refresh succeeds");
        server.abort();

        for card in proxy.models() {
            assert_eq!(card.provider, Some(ProviderType::Anthropic));
            assert!(!known::OPENAI.takes(card.provider.as_ref()));
        }
    }

    #[tokio::test]
    async fn providerless_refresh_preserves_id_inferred_providers_on_multi_provider_proxy() {
        use axum::{routing::get, Json, Router};

        use crate::workflow::steps::external::{group_models_into_cards, ModelInfo};

        let app = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [
                        {"id": "gpt-4o"},
                        {"id": "gpt-4o-2024-08-06"},
                        {"id": "claude-3-5-sonnet"},
                        {"id": "claude-3-5-sonnet-20241022"},
                        {"id": "claude-4-sonnet"},
                        {"id": "gemini-2.5-pro"},
                        {"id": "gemini-3-flash"},
                        {"id": "custom-local-model"}
                    ]
                }))
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let info = |id: &str| ModelInfo {
            id: id.to_owned(),
            object: "model".to_owned(),
            created: None,
            owned_by: None,
        };
        let discovered = group_models_into_cards(vec![
            info("gpt-4o"),
            info("gpt-4o-2024-08-06"),
            info("claude-3-5-sonnet"),
            info("claude-3-5-sonnet-20241022"),
            info("gemini-2.5-pro"),
            info("custom-local-model"),
        ]);
        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}"))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(discovered)
                .health_config(no_health_check())
                .build(),
        );
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");

        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("refresh succeeds");
        server.abort();

        let provider_of = |id: &str| {
            proxy
                .models()
                .into_iter()
                .find(|card| card.id == id)
                .unwrap_or_else(|| panic!("missing refreshed card {id}"))
                .provider
        };
        assert_eq!(provider_of("gpt-4o"), Some(ProviderType::OpenAI));
        assert_eq!(provider_of("gpt-4o-2024-08-06"), Some(ProviderType::OpenAI));
        assert_eq!(
            provider_of("claude-3-5-sonnet"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(
            provider_of("claude-3-5-sonnet-20241022"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(
            provider_of("claude-4-sonnet"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(provider_of("gemini-2.5-pro"), Some(ProviderType::Gemini));
        assert_eq!(provider_of("gemini-3-flash"), Some(ProviderType::Gemini));
        assert_eq!(provider_of("custom-local-model"), None);
    }

    #[tokio::test]
    async fn providerless_refresh_uses_worker_declared_provider_and_isolates_other_routers() {
        use axum::{routing::get, Json, Router};

        let app = Router::new().route(
            "/proxy/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [
                        {"id": "proxy-ant"},
                        {"id": "proxy-ant-v2"}
                    ]
                }))
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let proxy_url = format!("http://{addr}/proxy");
        let proxy = provider_worker(&proxy_url, "anthropic", "proxy-ant");
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&proxy))
            .expect("register anthropic proxy");
        registry
            .register(provider_worker(
                "http://127.0.0.1:18099",
                "openai",
                "gpt-4o",
            ))
            .expect("register openai worker");

        let selector = WorkerSelector::new(&registry);
        let picked = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "proxy-ant-v2",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("anthropic request discovers model on its proxy");
        assert_eq!(picked.url(), proxy_url);

        let refused = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "proxy-ant-v2",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await;
        server.abort();

        assert!(
            refused.is_err(),
            "openai-scoped request must not match the refreshed anthropic proxy"
        );
        for card in proxy.models() {
            assert_eq!(
                card.provider,
                Some(ProviderType::Anthropic),
                "refreshed card {} must inherit worker provider",
                card.id
            );
            assert!(!known::OPENAI.takes(card.provider.as_ref()));
        }
    }

    #[tokio::test]
    async fn refresh_carrying_provider_updates_cards_and_later_providerless_refresh_keeps_update() {
        use axum::{routing::get, Json, Router};

        let app = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [
                        {"id": "model-a"},
                        {"id": "model-b"},
                        {"id": "claude-explicit-none"}
                    ]
                }))
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}"))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(vec![
                    ModelCard::new("model-a").with_provider(ProviderType::OpenAI),
                    ModelCard::new("model-b").with_provider(ProviderType::Anthropic),
                    ModelCard::new("claude-explicit-none"),
                ])
                .health_config(no_health_check())
                .build(),
        );
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");

        let updated = preserve_card_providers(
            proxy.as_ref(),
            vec![
                ModelCard::new("model-a").with_provider(ProviderType::Anthropic),
                ModelCard::new("model-b"),
                ModelCard::new("claude-explicit-none"),
                ModelCard::new("model-c").with_provider(ProviderType::Gemini),
            ],
        );
        let provider_in = |cards: &[ModelCard], id: &str| {
            cards
                .iter()
                .find(|card| card.id == id)
                .unwrap_or_else(|| panic!("missing card {id}"))
                .provider
                .clone()
        };
        assert_eq!(
            provider_in(&updated, "model-a"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(
            provider_in(&updated, "model-b"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(provider_in(&updated, "claude-explicit-none"), None);
        assert_eq!(provider_in(&updated, "model-c"), Some(ProviderType::Gemini));

        assert!(registry.refresh_models(&proxy, updated));
        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("providerless refresh succeeds");
        server.abort();

        let after = proxy.models();
        assert_eq!(
            provider_in(&after, "model-a"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(
            provider_in(&after, "model-b"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(provider_in(&after, "claude-explicit-none"), None);

        let local = worker("http://127.0.0.1:18100", false);
        let local_cards = preserve_card_providers(local.as_ref(), vec![ModelCard::new("gpt-oss")]);
        assert_eq!(local_cards[0].provider, None);
    }

    #[tokio::test]
    async fn refresh_on_recognized_provider_url_preserves_card_and_declared_providers() {
        use axum::{routing::get, Json, Router};

        let app = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [
                        {"id": "claude-on-vertex"},
                        {"id": "vertex-custom"},
                        {"id": "gpt-4o"}
                    ]
                }))
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;
        let client = Arc::new(
            crate::server::worker_client_builder()
                .no_proxy()
                .resolve("proxy.googleapis.com", addr)
                .resolve("proxy.openai.com", addr)
                .build()
                .expect("build loopback client"),
        );

        let vertex: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://proxy.googleapis.com:{}", addr.port()))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("claude-on-vertex").with_provider(ProviderType::Anthropic))
                .http_client(Arc::clone(&client))
                .health_config(no_health_check())
                .build(),
        );
        let declared_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": format!("http://proxy.openai.com:{}", addr.port()),
            "runtime_type": "external",
            "provider": "anthropic",
        }))
        .expect("worker spec");
        let declared: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(declared_spec)
                .http_client(client)
                .health_config(no_health_check())
                .build(),
        );

        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&vertex))
            .expect("register vertex");
        registry
            .register(Arc::clone(&declared))
            .expect("register declared");

        refresh_worker_models(&registry, &vertex, None)
            .await
            .expect("vertex refresh succeeds");
        refresh_worker_models(&registry, &declared, None)
            .await
            .expect("declared refresh succeeds");
        server.abort();

        let provider_of = |w: &Arc<dyn Worker>, id: &str| {
            w.models()
                .into_iter()
                .find(|card| card.id == id)
                .unwrap_or_else(|| panic!("missing refreshed card {id}"))
                .provider
        };
        assert_eq!(
            provider_of(&vertex, "claude-on-vertex"),
            Some(ProviderType::Anthropic),
            "card provider must beat recognized URL"
        );
        assert_eq!(
            provider_of(&vertex, "vertex-custom"),
            Some(ProviderType::Gemini),
            "recognized URL applies through worker provider fallback"
        );
        assert_eq!(
            provider_of(&vertex, "gpt-4o"),
            Some(ProviderType::Gemini),
            "recognized URL beats id inference"
        );
        assert_eq!(
            provider_of(&declared, "gpt-4o"),
            Some(ProviderType::Anthropic),
            "declared worker provider must beat recognized URL and id inference"
        );
    }

    #[tokio::test]
    async fn providerless_refresh_enforces_precedence_and_single_spec_provider_fallback() {
        use axum::{routing::get, Json, Router};

        let app = Router::new()
            .route(
                "/v1/models",
                get(|| async {
                    Json(serde_json::json!({
                        "data": [
                            {"id": "claude-x"},
                            {"id": "claude-y"}
                        ]
                    }))
                }),
            )
            .route(
                "/scoped/v1/models",
                get(|| async {
                    Json(serde_json::json!({
                        "data": [
                            {"id": "private-ant"},
                            {"id": "private-ant-v2"},
                            {"id": "gpt-4o"}
                        ]
                    }))
                }),
            );
        let (addr, server) = spawn_stub_server(app).await;

        let precedence_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}"),
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "claude-x", "provider": "anthropic"}],
        }))
        .expect("worker spec");
        let precedence: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(precedence_spec)
                .health_config(no_health_check())
                .build(),
        );
        let card_scoped: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}/scoped"))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("private-ant").with_provider(ProviderType::Anthropic))
                .health_config(no_health_check())
                .build(),
        );

        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&precedence))
            .expect("register precedence worker");
        registry
            .register(Arc::clone(&card_scoped))
            .expect("register card-scoped proxy");

        refresh_worker_models(&registry, &precedence, None)
            .await
            .expect("precedence refresh succeeds");
        refresh_worker_models(&registry, &card_scoped, None)
            .await
            .expect("card-scoped refresh succeeds");
        server.abort();

        let provider_of = |w: &Arc<dyn Worker>, id: &str| {
            w.models()
                .into_iter()
                .find(|card| card.id == id)
                .unwrap_or_else(|| panic!("missing refreshed card {id}"))
                .provider
        };
        assert_eq!(
            provider_of(&precedence, "claude-x"),
            Some(ProviderType::Anthropic),
            "card provider must beat worker provider"
        );
        assert_eq!(
            provider_of(&precedence, "claude-y"),
            Some(ProviderType::OpenAI),
            "worker provider must beat id inference"
        );

        assert_eq!(
            provider_of(&card_scoped, "private-ant"),
            Some(ProviderType::Anthropic)
        );
        assert_eq!(
            provider_of(&card_scoped, "private-ant-v2"),
            Some(ProviderType::Anthropic),
            "unknown id on single-provider card-scoped proxy must keep its spec provider"
        );
        assert!(!known::OPENAI.takes(provider_of(&card_scoped, "private-ant-v2").as_ref()));
        assert_eq!(
            provider_of(&card_scoped, "gpt-4o"),
            Some(ProviderType::OpenAI),
            "id inference must beat single-spec-provider fallback for recognized prefixes"
        );

        let mixed: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:18101")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(vec![
                    ModelCard::new("private-ant").with_provider(ProviderType::Anthropic),
                    ModelCard::new("private-oai").with_provider(ProviderType::OpenAI),
                ])
                .health_config(no_health_check())
                .build(),
        );
        let mixed_cards =
            preserve_card_providers(mixed.as_ref(), vec![ModelCard::new("private-unknown")]);
        assert_eq!(mixed_cards[0].provider, None);
    }

    #[tokio::test]
    async fn providerless_refresh_does_not_mislabel_openai_vendor_models_on_initially_anthropic_proxy(
    ) {
        use axum::{routing::get, Json, Router};

        use crate::workflow::steps::external::{group_models_into_cards, ModelInfo};

        let app = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [
                        {"id": "claude-x"},
                        {"id": "o4-mini"},
                        {"id": "openai/gpt-4.1"},
                        {"id": "private-ant-v2"}
                    ]
                }))
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let discovered = group_models_into_cards(vec![ModelInfo {
            id: "claude-x".to_owned(),
            object: "model".to_owned(),
            created: None,
            owned_by: None,
        }]);
        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}"))
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(discovered)
                .health_config(no_health_check())
                .build(),
        );
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");

        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("first refresh succeeds");
        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("second refresh succeeds");
        server.abort();

        let provider_of = |id: &str| {
            proxy
                .models()
                .into_iter()
                .find(|card| card.id == id)
                .unwrap_or_else(|| panic!("missing refreshed card {id}"))
                .provider
        };
        assert_eq!(provider_of("claude-x"), Some(ProviderType::Anthropic));
        assert_eq!(
            provider_of("o4-mini"),
            Some(ProviderType::OpenAI),
            "o4-mini must not be mislabeled by single-spec-provider fallback"
        );
        assert_eq!(
            provider_of("openai/gpt-4.1"),
            Some(ProviderType::OpenAI),
            "openai/gpt-4.1 must not be mislabeled by single-spec-provider fallback"
        );
        assert_eq!(provider_of("private-ant-v2"), Some(ProviderType::Anthropic));
    }

    #[test]
    fn preserve_card_providers_uses_keyed_lookup_without_cloning_models() {
        use std::any::Any;

        use async_trait::async_trait;
        use smg_worker::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{BasicWorker, ConnectionMode, WorkerMetadata},
                error::WorkerResult,
            },
            worker::WorkerStatus,
        };

        #[derive(Debug)]
        struct NoModelsClone(BasicWorker);

        #[async_trait]
        impl Worker for NoModelsClone {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.0.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.0.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.0.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.0.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.0.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.0.set_status(status);
            }
            fn load(&self) -> usize {
                self.0.load()
            }
            fn increment_load(&self) {
                self.0.increment_load();
            }
            fn decrement_load(&self) {
                self.0.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.0.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.0.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.0.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.0.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.0.processed_requests()
            }
            fn increment_processed(&self) {
                self.0.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.0.metadata()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.0.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.0.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.0.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.0.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.0.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.0.http_client_handle_if_initialized()
            }
            fn models(&self) -> Vec<ModelCard> {
                panic!("preserve_card_providers must not clone worker.models()");
            }
            fn any_model(&self, _pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
                panic!("preserve_card_providers must not scan worker cards");
            }
            fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
                self.0.known_card_provider(model_id)
            }
            fn single_spec_provider(&self) -> Option<&ProviderType> {
                self.0.single_spec_provider()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.0.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.0.engine_connection().await
            }
        }

        let inner = BasicWorkerBuilder::new("http://127.0.0.1:18102")
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(
                ModelCard::new("private-ant")
                    .with_alias("private-ant-2026-01-01")
                    .with_provider(ProviderType::Anthropic),
            )
            .health_config(no_health_check())
            .build();
        inner.set_models(vec![
            ModelCard::new("private-ant").with_provider(ProviderType::Gemini)
        ]);
        let wrapped = NoModelsClone(inner);

        let refreshed = preserve_card_providers(
            &wrapped,
            vec![
                ModelCard::new("private-ant"),
                ModelCard::new("private-ant-2026-01-01"),
                ModelCard::new("private-ant-v2"),
            ],
        );
        assert_eq!(refreshed[0].provider, Some(ProviderType::Gemini));
        assert_eq!(refreshed[1].provider, Some(ProviderType::Anthropic));
        assert_eq!(refreshed[2].provider, Some(ProviderType::Anthropic));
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

    const INVENTORY_UNAVAILABLE: (u16, &str) = (503, "model_inventory_unavailable");

    /// The selector's refusal of a model that its one external worker, whose
    /// `/v1/models` is `listing`, does not list.
    async fn miss_behind(listing: axum::routing::MethodRouter) -> Response {
        let app = axum::Router::new().route("/v1/models", listing);
        let (addr, server) = spawn_stub_server(app).await;
        let registry = WorkerRegistry::new();
        registry
            .register(provider_worker(
                &format!("http://{addr}"),
                "openai",
                "declared-model",
            ))
            .expect("register worker");
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        server.abort();
        refusal
    }

    fn status_and_code(refusal: &Response) -> (u16, &str) {
        (
            refusal.status().as_u16(),
            error::extract_error_code_from_response(refusal),
        )
    }

    #[tokio::test]
    async fn a_miss_behind_a_failed_model_refresh_answers_inventory_unavailable() {
        use axum::{http::StatusCode, routing::get};

        let refusal = miss_behind(get(|| async { StatusCode::INTERNAL_SERVER_ERROR })).await;
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);
    }

    /// The worker never answers: the paused clock runs to the refresh's deadline.
    #[tokio::test(start_paused = true)]
    async fn a_miss_behind_a_model_refresh_that_times_out_answers_inventory_unavailable() {
        use axum::{http::StatusCode, routing::get};

        let asked = tokio::time::Instant::now();
        let refusal = miss_behind(get(std::future::pending::<StatusCode>)).await;
        assert!(asked.elapsed() >= MODEL_REFRESH_TIMEOUT);
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);
    }

    #[tokio::test]
    async fn a_miss_behind_a_model_list_read_in_part_answers_inventory_unavailable() {
        use axum::{routing::get, Json};

        let listing = || async {
            Json(serde_json::json!({"data": [{"id": "listed-model"}, {"malformed": true}]}))
        };
        let refusal = miss_behind(get(listing)).await;
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);
    }

    #[tokio::test]
    async fn a_miss_behind_a_complete_model_refresh_answers_model_not_found() {
        use axum::{routing::get, Json};

        let listing = || async { Json(serde_json::json!({"data": [{"id": "listed-model"}]})) };
        let refusal = miss_behind(get(listing)).await;
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
    }

    /// The stub replaces its worker while its list is read: nobody asked the replacement.
    #[tokio::test]
    async fn a_miss_behind_a_worker_replaced_during_its_refresh_answers_inventory_unavailable() {
        use axum::{
            http::{header::HOST, HeaderMap},
            routing::get,
            Json,
        };

        let registry = Arc::new(WorkerRegistry::new());
        let declared = |url: &str| provider_worker(url, "openai", "declared-model");
        let listing = {
            let registry = Arc::clone(&registry);
            move |headers: HeaderMap| {
                let host = headers[HOST].to_str().expect("a host");
                registry.register_or_replace(declared(&format!("http://{host}")));
                std::future::ready(Json(serde_json::json!({"data": [{"id": "listed-model"}]})))
            }
        };
        let app = axum::Router::new().route("/v1/models", get(listing));
        let (addr, server) = spawn_stub_server(app).await;
        registry
            .register(declared(&format!("http://{addr}")))
            .expect("register worker");
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        server.abort();
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);
    }

    /// A realtime session's refusal of a model that its one external worker,
    /// whose `/v1/models` is `listing`, does not list. Only a worker `labeled`
    /// realtime passes the request's filters.
    async fn realtime_miss_behind(listing: axum::routing::MethodRouter, labeled: bool) -> Response {
        use smg_worker::identity::basic::ConnectionMode;

        let app = axum::Router::new().route("/v1/models", listing);
        let (addr, server) = spawn_stub_server(app).await;
        let mut external = BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("declared-model"))
            .health_config(no_health_check());
        if labeled {
            external = external.label("realtime", "true");
        }
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::new(external.build()))
            .expect("register worker");
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                worker_type: Some(WorkerType::Regular),
                connection_mode: Some(ConnectionMode::Http),
                require_realtime_capable: true,
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        server.abort();
        refusal
    }

    #[tokio::test]
    async fn a_realtime_miss_behind_an_unlabeled_workers_refusal_answers_model_not_found() {
        use axum::{http::StatusCode, routing::get};

        let refusal = realtime_miss_behind(get(|| async { StatusCode::UNAUTHORIZED }), false).await;
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
    }

    /// The paused clock runs to the refresh's deadline, which ends the wait for the worker.
    #[tokio::test(start_paused = true)]
    async fn a_realtime_miss_behind_an_unlabeled_workers_silence_answers_model_not_found() {
        use axum::{http::StatusCode, routing::get};

        let asked = tokio::time::Instant::now();
        let refusal = realtime_miss_behind(get(std::future::pending::<StatusCode>), false).await;
        assert!(asked.elapsed() >= MODEL_REFRESH_TIMEOUT);
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
    }

    #[tokio::test]
    async fn a_realtime_miss_behind_a_realtime_workers_refusal_answers_inventory_unavailable() {
        use axum::{http::StatusCode, routing::get};

        let refusal = realtime_miss_behind(get(|| async { StatusCode::UNAUTHORIZED }), true).await;
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);
    }

    mod counting_realtime_worker {
        use std::{
            any::Any,
            sync::{
                atomic::{AtomicUsize, Ordering},
                Arc,
            },
        };

        use async_trait::async_trait;
        use openai_protocol::model_card::ModelCard;
        use smg_worker::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{BasicWorker, ConnectionMode, Worker, WorkerMetadata, WorkerType},
                error::WorkerResult,
            },
            worker::WorkerStatus,
        };

        #[derive(Debug)]
        pub(super) struct CountingRealtimeWorker(
            pub(super) BasicWorker,
            pub(super) Arc<AtomicUsize>,
            pub(super) Arc<AtomicUsize>,
        );

        #[async_trait]
        impl Worker for CountingRealtimeWorker {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.0.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.0.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.0.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.0.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.2.fetch_add(1, Ordering::Relaxed);
                self.0.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.0.set_status(status);
            }
            fn load(&self) -> usize {
                self.0.load()
            }
            fn increment_load(&self) {
                self.0.increment_load();
            }
            fn decrement_load(&self) {
                self.0.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.0.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.0.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.0.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.0.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.0.processed_requests()
            }
            fn increment_processed(&self) {
                self.0.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.0.metadata()
            }
            fn is_realtime_capable(&self) -> bool {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0.is_realtime_capable()
            }
            fn is_available(&self) -> bool {
                self.0.is_available()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.0.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.0.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.0.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.0.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.0.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.0.http_client_handle_if_initialized()
            }
            fn supports_model(&self, model_id: &str) -> bool {
                self.0.supports_model(model_id)
            }
            fn models(&self) -> Vec<ModelCard> {
                self.0.models()
            }
            fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
                self.0.any_model(pred)
            }
            fn set_models(&self, models: Vec<ModelCard>) {
                self.0.set_models(models);
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.0.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.0.engine_connection().await
            }
        }
    }

    use counting_realtime_worker::CountingRealtimeWorker;

    #[tokio::test]
    async fn a_confirmed_miss_after_a_card_refresh_keeps_one_member_list_and_skips_the_second_walk()
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{routing::get, Json};
        use smg_worker::identity::basic::ConnectionMode;

        let app = axum::Router::new().route(
            "/v1/models",
            get(|| async { Json(serde_json::json!({"data": [{"id": "listed-model"}]})) }),
        );
        let (addr, server) = spawn_stub_server(app).await;
        let checks = Arc::new(AtomicUsize::new(0));
        let health_checks = Arc::new(AtomicUsize::new(0));
        let worker = BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("declared-model"))
            .label("realtime", "true")
            .health_config(no_health_check())
            .build();
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::new(CountingRealtimeWorker(
                worker,
                Arc::clone(&checks),
                Arc::clone(&health_checks),
            )))
            .expect("register worker");

        let scope = ExternalReadinessScope::new(
            Some(WorkerType::Regular),
            Some(ConnectionMode::Http),
            true,
            |_| true,
            true,
        );
        let before = registry.global_generation();
        let readiness_before = registry.external_readiness_generation(scope);
        health_checks.store(0, Ordering::Relaxed);
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                worker_type: Some(WorkerType::Regular),
                connection_mode: Some(ConnectionMode::Http),
                require_realtime_capable: true,
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        let after = registry.global_generation();
        server.abort();

        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
        assert!(!Arc::ptr_eq(&before, &after));
        assert!(Arc::ptr_eq(before.members(), after.members()));
        assert!(readiness_before.is_some());
        assert_eq!(
            readiness_before,
            registry.external_readiness_generation(scope)
        );
        assert_eq!(checks.load(Ordering::Relaxed), 1);
        assert_eq!(health_checks.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_realtime_miss_skips_the_second_walk_when_an_unlabeled_external_worker_becomes_ready()
    {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{routing::get, Json};
        use smg_worker::{identity::basic::ConnectionMode, worker::WorkerStatus};

        let registry = Arc::new(WorkerRegistry::new());
        let unlabeled: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:19994")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("other-model"))
                .health_config(no_health_check())
                .build(),
        );
        let unlabeled_id = registry
            .register(Arc::clone(&unlabeled))
            .expect("register unlabeled");
        registry.transition_status(&unlabeled_id, WorkerStatus::NotReady);

        let listing = {
            let registry = Arc::clone(&registry);
            let unlabeled_id = unlabeled_id.clone();
            move || {
                registry.transition_status(&unlabeled_id, WorkerStatus::Ready);
                std::future::ready(Json(serde_json::json!({"data": [{"id": "listed-model"}]})))
            }
        };
        let app = axum::Router::new().route("/v1/models", get(listing));
        let (addr, server) = spawn_stub_server(app).await;
        let checks = Arc::new(AtomicUsize::new(0));
        let health_checks = Arc::new(AtomicUsize::new(0));
        let realtime = BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("declared-model"))
            .label("realtime", "true")
            .health_config(no_health_check())
            .build();
        registry
            .register(Arc::new(CountingRealtimeWorker(
                realtime,
                Arc::clone(&checks),
                Arc::clone(&health_checks),
            )))
            .expect("register realtime");

        let before = registry.global_generation();
        checks.store(0, Ordering::Relaxed);
        health_checks.store(0, Ordering::Relaxed);
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                worker_type: Some(WorkerType::Regular),
                connection_mode: Some(ConnectionMode::Http),
                require_realtime_capable: true,
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        let after = registry.global_generation();
        server.abort();

        assert!(unlabeled.is_healthy());
        assert!(Arc::ptr_eq(before.members(), after.members()));
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
        assert_eq!(checks.load(Ordering::Relaxed), 1);
        assert_eq!(health_checks.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn a_miss_behind_an_unrelated_worker_joining_during_refresh_answers_model_not_found() {
        use axum::{routing::get, Json};

        let registry = Arc::new(WorkerRegistry::new());
        let listing = {
            let registry = Arc::clone(&registry);
            move || {
                let joined = BasicWorkerBuilder::new("http://127.0.0.1:19991")
                    .worker_type(WorkerType::Regular)
                    .model(ModelCard::new("local-model"))
                    .health_config(no_health_check())
                    .build();
                registry.register(Arc::new(joined));
                std::future::ready(Json(serde_json::json!({"data": [{"id": "listed-model"}]})))
            }
        };
        let app = axum::Router::new().route("/v1/models", get(listing));
        let (addr, server) = spawn_stub_server(app).await;
        registry
            .register(provider_worker(
                &format!("http://{addr}"),
                "openai",
                "declared-model",
            ))
            .expect("register external worker");

        let before = registry.global_generation();
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        let after = registry.global_generation();
        server.abort();

        assert!(!Arc::ptr_eq(before.members(), after.members()));
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
    }

    #[tokio::test]
    async fn a_miss_behind_an_eligible_worker_becoming_healthy_during_refresh_answers_inventory_unavailable(
    ) {
        use axum::{routing::get, Json};
        use smg_worker::worker::WorkerStatus;

        let registry = Arc::new(WorkerRegistry::new());
        let second = provider_worker("http://127.0.0.1:19992", "openai", "other-model");
        let second_id = registry
            .register(Arc::clone(&second))
            .expect("register second worker");
        registry.transition_status(&second_id, WorkerStatus::NotReady);

        let listing = {
            let registry = Arc::clone(&registry);
            let second_id = second_id.clone();
            move || {
                registry.transition_status(&second_id, WorkerStatus::Ready);
                std::future::ready(Json(serde_json::json!({"data": [{"id": "listed-model"}]})))
            }
        };
        let app = axum::Router::new().route("/v1/models", get(listing));
        let (addr, server) = spawn_stub_server(app).await;
        let first = provider_worker(&format!("http://{addr}"), "openai", "declared-model");
        registry
            .register(Arc::clone(&first))
            .expect("register first worker");

        let before = registry.global_generation();
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        let after = registry.global_generation();
        server.abort();

        assert!(first.supports_model("listed-model"));
        assert!(second.is_healthy());
        assert!(Arc::ptr_eq(before.members(), after.members()));
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);
    }

    #[tokio::test]
    async fn a_miss_with_an_eligible_worker_staying_unhealthy_answers_model_not_found() {
        use axum::{routing::get, Json};
        use smg_worker::worker::WorkerStatus;

        let registry = WorkerRegistry::new();
        let second = provider_worker("http://127.0.0.1:19993", "openai", "other-model");
        let second_id = registry
            .register(Arc::clone(&second))
            .expect("register second worker");
        registry.transition_status(&second_id, WorkerStatus::NotReady);

        let app = axum::Router::new().route(
            "/v1/models",
            get(|| async { Json(serde_json::json!({"data": [{"id": "listed-model"}]})) }),
        );
        let (addr, server) = spawn_stub_server(app).await;
        let first = provider_worker(&format!("http://{addr}"), "openai", "declared-model");
        registry
            .register(Arc::clone(&first))
            .expect("register first worker");

        let before = registry.global_generation();
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        let after = registry.global_generation();
        server.abort();

        assert!(first.supports_model("listed-model"));
        assert!(!second.is_healthy());
        assert!(Arc::ptr_eq(before.members(), after.members()));
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
    }

    #[tokio::test]
    async fn a_miss_behind_an_eligible_worker_demoted_during_refresh_answers_inventory_unavailable()
    {
        use axum::{routing::get, Json};
        use smg_worker::worker::WorkerStatus;

        let registry = Arc::new(WorkerRegistry::new());
        let first_id: Arc<std::sync::OnceLock<smg_worker::registry::WorkerId>> =
            Arc::new(std::sync::OnceLock::new());
        let listing = {
            let registry = Arc::clone(&registry);
            let first_id = Arc::clone(&first_id);
            move || {
                let id = first_id.get().expect("worker registered before refresh");
                registry.transition_status(id, WorkerStatus::NotReady);
                std::future::ready(Json(serde_json::json!({"data": [{"id": "missing-model"}]})))
            }
        };
        let app = axum::Router::new().route("/v1/models", get(listing));
        let (addr, server) = spawn_stub_server(app).await;
        let first = provider_worker(&format!("http://{addr}"), "openai", "declared-model");
        let id = registry
            .register(Arc::clone(&first))
            .expect("register worker");
        first_id.set(id).expect("set worker id");

        let before = registry.global_generation();
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("demoted worker cannot serve the request");
        let after = registry.global_generation();
        server.abort();

        assert!(first.supports_model("missing-model"));
        assert!(!first.is_healthy());
        assert!(Arc::ptr_eq(before.members(), after.members()));
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);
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
    async fn effective_provider_override_isolates_wildcards_handles_breaker_and_refresh_scope() {
        use std::sync::{Mutex, OnceLock};

        use axum::{
            http::{header::AUTHORIZATION, HeaderMap},
            routing::get,
            Json, Router,
        };
        use smg_worker::{
            health::circuit_breaker::CircuitBreakerConfig, registry::WorkerId, worker::WorkerStatus,
        };

        let wildcard_registry = WorkerRegistry::new();
        let overridden_proxy = provider_worker(
            "http://127.0.0.1:18130",
            "openai",
            "proxy-claude-wildcard-test",
        );
        for _ in 0..4 {
            overridden_proxy.increment_load();
        }
        let wildcard_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": "http://127.0.0.1:18131",
            "runtime_type": "external",
            "provider": "openai",
        }))
        .expect("wildcard spec");
        let wildcard_openai: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(wildcard_spec)
                .health_config(no_health_check())
                .build(),
        );
        wildcard_registry
            .register(Arc::clone(&overridden_proxy))
            .expect("register overridden proxy");
        wildcard_registry
            .register(Arc::clone(&wildcard_openai))
            .expect("register wildcard openai");
        assert!(wildcard_registry.refresh_models(
            &overridden_proxy,
            vec![
                ModelCard::new("proxy-claude-wildcard-test").with_provider(ProviderType::Anthropic)
            ],
        ));

        let picked = WorkerSelector::new(&wildcard_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "proxy-claude-wildcard-test",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic router selects overridden proxy over wildcard OpenAI worker");
        assert_eq!(picked.url(), "http://127.0.0.1:18130");

        let breaker_registry = WorkerRegistry::new();
        let broken_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": "http://127.0.0.1:18132",
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "breaker-claude"}],
        }))
        .expect("breaker spec");
        let broken_proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(broken_spec)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        );
        breaker_registry
            .register(Arc::clone(&broken_proxy))
            .expect("register broken proxy");
        breaker_registry
            .register(provider_worker(
                "http://127.0.0.1:18133",
                "gemini",
                "gemini-2.5",
            ))
            .expect("register gemini");
        assert!(breaker_registry.refresh_models(
            &broken_proxy,
            vec![ModelCard::new("breaker-claude").with_provider(ProviderType::Anthropic)],
        ));
        broken_proxy.record_circuit_breaker_outcome(false);
        assert!(!broken_proxy.is_available());

        let refusal = WorkerSelector::new(&breaker_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "breaker-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("circuit-broken overridden proxy must fail with 503");
        assert_eq!(status_and_code(&refusal), (503, "service_unavailable"));

        let proxy_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let gemini_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let demote_registry = Arc::new(WorkerRegistry::new());
        let demote_id: Arc<OnceLock<WorkerId>> = Arc::new(OnceLock::new());
        let app = Router::new()
            .route(
                "/proxy/v1/models",
                get({
                    let seen = Arc::clone(&proxy_seen);
                    move |headers: HeaderMap| {
                        let seen = Arc::clone(&seen);
                        async move {
                            seen.lock()
                                .expect("proxy lock")
                                .push(recorded_credentials(&headers));
                            Json(serde_json::json!({"data": [{"id": "refresh-claude"}]}))
                        }
                    }
                }),
            )
            .route(
                "/gemini/v1/models",
                get({
                    let seen = Arc::clone(&gemini_seen);
                    move |headers: HeaderMap| {
                        let seen = Arc::clone(&seen);
                        async move {
                            seen.lock()
                                .expect("gemini lock")
                                .push(recorded_credentials(&headers));
                            Json(serde_json::json!({"data": [{"id": "gemini-2.5"}]}))
                        }
                    }
                }),
            )
            .route(
                "/demote/v1/models",
                get({
                    let registry = Arc::clone(&demote_registry);
                    let id = Arc::clone(&demote_id);
                    move || {
                        let id = id.get().expect("worker registered before refresh");
                        registry.transition_status(id, WorkerStatus::NotReady);
                        std::future::ready(Json(serde_json::json!({"data": [{"id": "other"}]})))
                    }
                }),
            );
        let (addr, server) = spawn_stub_server(app).await;

        let refresh_registry = WorkerRegistry::new();
        let refresh_proxy_url = format!("http://{addr}/proxy");
        let refresh_proxy_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": refresh_proxy_url,
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "refresh-claude", "provider": "anthropic"}],
        }))
        .expect("refresh proxy spec");
        let refresh_proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(refresh_proxy_spec)
                .health_config(no_health_check())
                .build(),
        );
        refresh_registry
            .register(Arc::clone(&refresh_proxy))
            .expect("register refresh proxy");
        refresh_registry
            .register(provider_worker(
                &format!("http://{addr}/gemini"),
                "gemini",
                "gemini-2.5",
            ))
            .expect("register gemini");
        assert!(refresh_registry.refresh_models(&refresh_proxy, vec![ModelCard::new("other")]));

        let mut headers = HeaderMap::new();
        headers.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer caller-override-key"),
        );
        let refreshed = WorkerSelector::new(&refresh_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "refresh-claude",
                headers: Some(&headers),
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic miss refresh must include proxy with Anthropic card override");
        assert_eq!(refreshed.url(), refresh_proxy_url);
        assert_eq!(proxy_seen.lock().expect("proxy lock").len(), 1);
        assert!(gemini_seen.lock().expect("gemini lock").is_empty());

        let demote_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}/demote"),
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "demote-claude", "provider": "anthropic"}],
        }))
        .expect("demote spec");
        let demote_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(demote_spec)
                .health_config(no_health_check())
                .build(),
        );
        let wid = demote_registry
            .register(Arc::clone(&demote_worker))
            .expect("register demote worker");
        demote_id.set(wid).expect("set demote worker id");
        assert!(demote_registry.refresh_models(&demote_worker, vec![ModelCard::new("other")]));

        let demote_refusal = WorkerSelector::new(&demote_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "demote-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("demoted override worker must not confirm 404");
        server.abort();
        assert_eq!(status_and_code(&demote_refusal), INVENTORY_UNAVAILABLE);
    }

    #[tokio::test]
    async fn single_router_mode_keeps_providerless_workers_with_non_matching_card_providers() {
        use axum::{routing::get, Json, Router};

        use crate::workflow::steps::external::{group_models_into_cards, ModelInfo};

        let info = |id: &str| ModelInfo {
            id: id.to_owned(),
            object: "model".to_owned(),
            created: None,
            owned_by: None,
        };
        let registry = WorkerRegistry::new();
        let gw_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:18140")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(group_models_into_cards(vec![
                    info("gemini-2.5-pro"),
                    info("claude-3-5-sonnet"),
                ]))
                .health_config(no_health_check())
                .build(),
        );
        let gw_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:18141")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(group_models_into_cards(vec![info("llama-3")]))
                .health_config(no_health_check())
                .build(),
        );
        registry.register(Arc::clone(&gw_a)).expect("register gw_a");
        registry.register(Arc::clone(&gw_b)).expect("register gw_b");

        let selector = WorkerSelector::new(&registry);
        for model in ["gemini-2.5-pro", "claude-3-5-sonnet"] {
            let picked = selector
                .select_worker(&SelectWorkerRequest {
                    model_id: model,
                    router: Some(known::OPENAI),
                    ..Default::default()
                })
                .await
                .unwrap_or_else(|resp| {
                    panic!(
                        "single-router OpenAI mode must select providerless worker for {model}: {:?}",
                        status_and_code(&resp)
                    )
                });
            assert_eq!(picked.url(), "http://127.0.0.1:18140");
        }

        let ant_registry = WorkerRegistry::new();
        let gw_oai: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:18142")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(group_models_into_cards(vec![info("gpt-4o")]))
                .health_config(no_health_check())
                .build(),
        );
        let gw_ant: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:18143")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(group_models_into_cards(vec![info("claude-3-5-sonnet")]))
                .health_config(no_health_check())
                .build(),
        );
        ant_registry.register(gw_oai).expect("register gw_oai");
        ant_registry.register(gw_ant).expect("register gw_ant");
        let picked_ant = WorkerSelector::new(&ant_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .unwrap_or_else(|resp| {
                panic!(
                    "single-router Anthropic mode must select providerless worker for gpt-4o: {:?}",
                    status_and_code(&resp)
                )
            });
        assert_eq!(picked_ant.url(), "http://127.0.0.1:18142");

        let app = Router::new().route(
            "/gw-a/v1/models",
            get(|| async { Json(serde_json::json!({"data": [{"id": "gemini-2.5-pro"}]})) }),
        );
        let (addr, server) = spawn_stub_server(app).await;
        let refresh_registry = WorkerRegistry::new();
        let gw_a_url = format!("http://{addr}/gw-a");
        let gw_a_refresh: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&gw_a_url)
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(group_models_into_cards(vec![info("gemini-2.5-pro")]))
                .health_config(no_health_check())
                .build(),
        );
        let gw_b_refresh: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:18144")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(group_models_into_cards(vec![info("llama-3")]))
                .health_config(no_health_check())
                .build(),
        );
        refresh_registry
            .register(Arc::clone(&gw_a_refresh))
            .expect("register gw_a_refresh");
        refresh_registry
            .register(gw_b_refresh)
            .expect("register gw_b_refresh");
        assert!(refresh_registry.refresh_models(&gw_a_refresh, vec![ModelCard::new("other")]));

        let refreshed = WorkerSelector::new(&refresh_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "gemini-2.5-pro",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await;
        server.abort();
        let refreshed = refreshed.unwrap_or_else(|resp| {
            panic!(
                "single-router OpenAI refresh must include providerless worker: {:?}",
                status_and_code(&resp)
            )
        });
        assert_eq!(refreshed.url(), gw_a_url);
    }

    #[tokio::test]
    async fn selection_support_checks_and_refresh_avoid_per_worker_model_lookups() {
        use std::{
            any::Any,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use async_trait::async_trait;
        use axum::{routing::get, Json, Router};
        use smg_worker::{
            connection::engine::EngineConnection,
            health::{
                circuit_breaker::{CircuitBreakerConfig, CircuitState},
                resilience::ResolvedResilience,
            },
            identity::{
                basic::{BasicWorker, ConnectionMode, WorkerMetadata},
                error::WorkerResult,
            },
            worker::WorkerStatus,
        };

        #[derive(Debug)]
        struct CountingLookupWorker(BasicWorker, Arc<AtomicUsize>);

        #[async_trait]
        impl Worker for CountingLookupWorker {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.0.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.0.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.0.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.0.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.0.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.0.set_status(status);
            }
            fn load(&self) -> usize {
                self.0.load()
            }
            fn increment_load(&self) {
                self.0.increment_load();
            }
            fn decrement_load(&self) {
                self.0.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.0.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.0.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.0.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.0.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.0.processed_requests()
            }
            fn increment_processed(&self) {
                self.0.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.0.metadata()
            }
            fn is_available(&self) -> bool {
                self.0.is_available()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.0.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.0.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.0.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.0.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.0.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.0.http_client_handle_if_initialized()
            }
            fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0.effective_provider_for_model(model_id)
            }
            fn supports_model(&self, model_id: &str) -> bool {
                self.1.fetch_add(1, Ordering::Relaxed);
                self.0.supports_model(model_id)
            }
            fn models(&self) -> Vec<ModelCard> {
                self.0.models()
            }
            fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
                self.0.any_model(pred)
            }
            fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
                self.0.known_card_provider(model_id)
            }
            fn single_spec_provider(&self) -> Option<&ProviderType> {
                self.0.single_spec_provider()
            }
            fn set_models(&self, models: Vec<ModelCard>) {
                self.0.set_models(models);
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.0.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.0.engine_connection().await
            }
        }

        let app = Router::new().route(
            "/proxy/v1/models",
            get(|| async { Json(serde_json::json!({"data": [{"id": "proxy-claude"}]})) }),
        );
        let (addr, server) = spawn_stub_server(app).await;
        let lookups = Arc::new(AtomicUsize::new(0));
        let proxy_url = format!("http://{addr}/proxy");
        let proxy_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": proxy_url,
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "proxy-claude", "provider": "anthropic"}],
        }))
        .expect("proxy spec");
        let proxy: Arc<dyn Worker> = Arc::new(CountingLookupWorker(
            BasicWorkerBuilder::from_spec(proxy_spec)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
            Arc::clone(&lookups),
        ));
        let gemini_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": "http://127.0.0.1:18145",
            "runtime_type": "external",
            "provider": "gemini",
            "models": [{"id": "gemini-2.5"}],
        }))
        .expect("gemini spec");
        let gemini: Arc<dyn Worker> = Arc::new(CountingLookupWorker(
            BasicWorkerBuilder::from_spec(gemini_spec)
                .health_config(no_health_check())
                .build(),
            Arc::clone(&lookups),
        ));

        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");
        registry
            .register(Arc::clone(&gemini))
            .expect("register gemini");
        let selector = WorkerSelector::new(&registry);

        lookups.store(0, Ordering::Relaxed);
        let picked = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "proxy-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("selection hit");
        assert_eq!(picked.url(), proxy_url);
        assert_eq!(
            lookups.load(Ordering::Relaxed),
            0,
            "selection hit must read published groups without per-worker model lookups"
        );

        proxy.record_circuit_breaker_outcome(false);
        lookups.store(0, Ordering::Relaxed);
        let broken = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "proxy-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("circuit-broken proxy returns 503");
        assert_eq!(status_and_code(&broken), (503, "service_unavailable"));
        assert_eq!(
            lookups.load(Ordering::Relaxed),
            0,
            "support check must read published groups without per-worker model lookups"
        );

        let refresh_registry = WorkerRegistry::new();
        let refresh_proxy: Arc<dyn Worker> = Arc::new(CountingLookupWorker(
            BasicWorkerBuilder::from_spec(
                serde_json::from_value(serde_json::json!({
                    "url": proxy_url,
                    "runtime_type": "external",
                    "provider": "openai",
                    "models": [{"id": "proxy-claude", "provider": "anthropic"}],
                }))
                .expect("refresh proxy spec"),
            )
            .health_config(no_health_check())
            .build(),
            Arc::clone(&lookups),
        ));
        refresh_registry
            .register(Arc::clone(&refresh_proxy))
            .expect("register refresh proxy");
        refresh_registry.register(gemini).expect("register gemini");
        assert!(refresh_registry.refresh_models(&refresh_proxy, vec![ModelCard::new("other")]));

        lookups.store(0, Ordering::Relaxed);
        let refreshed = WorkerSelector::new(&refresh_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "proxy-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("refresh discovers model on overridden proxy");
        server.abort();
        assert_eq!(refreshed.url(), proxy_url);
        assert_eq!(
            lookups.load(Ordering::Relaxed),
            0,
            "refresh scope must read published groups without per-worker model lookups"
        );
    }

    #[tokio::test]
    async fn worker_entering_effective_provider_scope_during_refresh_answers_inventory_unavailable()
    {
        use std::sync::OnceLock;

        use axum::{routing::get, Json, Router};

        let registry = Arc::new(WorkerRegistry::new());
        let proxy_slot: Arc<OnceLock<Arc<dyn Worker>>> = Arc::new(OnceLock::new());
        let app = Router::new().route(
            "/peer/v1/models",
            get({
                let registry = Arc::clone(&registry);
                let proxy_slot = Arc::clone(&proxy_slot);
                move || {
                    let proxy = proxy_slot.get().expect("proxy registered before refresh");
                    assert!(registry.refresh_models(proxy, vec![ModelCard::new("unrelated")]));
                    std::future::ready(Json(serde_json::json!({"data": [{"id": "other-claude"}]})))
                }
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let proxy_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": "http://127.0.0.1:18146",
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "race-claude", "provider": "anthropic"}],
        }))
        .expect("proxy spec");
        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(proxy_spec)
                .health_config(no_health_check())
                .build(),
        );
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");
        registry
            .register(provider_worker(
                &format!("http://{addr}/peer"),
                "anthropic",
                "other-claude",
            ))
            .expect("register anthropic peer");
        assert!(registry.refresh_models(
            &proxy,
            vec![ModelCard::new("race-claude").with_provider(ProviderType::OpenAI)],
        ));
        proxy_slot.set(Arc::clone(&proxy)).expect("set proxy slot");

        let before = registry.global_generation();
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "race-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("proxy entered Anthropic scope mid-refresh without being queried");
        let after = registry.global_generation();
        server.abort();

        assert!(Arc::ptr_eq(before.members(), after.members()));
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);

        let oai_app = Router::new().route(
            "/oai-proxy/v1/models",
            get(|| async { Json(serde_json::json!({"data": [{"id": "race-oai"}]})) }),
        );
        let (oai_addr, oai_server) = spawn_stub_server(oai_app).await;
        let oai_registry = WorkerRegistry::new();
        let oai_proxy_url = format!("http://{oai_addr}/oai-proxy");
        let oai_proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(
                serde_json::from_value(serde_json::json!({
                    "url": oai_proxy_url,
                    "runtime_type": "external",
                    "provider": "openai",
                    "models": [{"id": "race-oai", "provider": "anthropic"}],
                }))
                .expect("oai proxy spec"),
            )
            .health_config(no_health_check())
            .build(),
        );
        oai_registry
            .register(Arc::clone(&oai_proxy))
            .expect("register oai proxy");
        assert!(oai_registry.refresh_models(&oai_proxy, vec![ModelCard::new("other")]));

        let oai_picked = WorkerSelector::new(&oai_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "race-oai",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await;
        oai_server.abort();
        let oai_picked = oai_picked.expect(
            "OpenAI refresh must still query OpenAI-default proxy with Anthropic spec card",
        );
        assert_eq!(oai_picked.url(), oai_proxy_url);
    }

    #[tokio::test]
    async fn circuit_broken_proxy_with_wildcard_peer_returns_503_instead_of_cross_provider_selection(
    ) {
        use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

        let override_registry = WorkerRegistry::new();
        let broken_override_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": "http://127.0.0.1:18147",
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "breaker-wildcard-claude"}],
        }))
        .expect("broken override spec");
        let broken_override: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(broken_override_spec)
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    ..Default::default()
                })
                .build(),
        );
        let wildcard_openai: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(
                serde_json::from_value(serde_json::json!({
                    "url": "http://127.0.0.1:18148",
                    "runtime_type": "external",
                    "provider": "openai",
                }))
                .expect("wildcard openai spec"),
            )
            .health_config(no_health_check())
            .build(),
        );
        override_registry
            .register(Arc::clone(&broken_override))
            .expect("register broken override");
        override_registry
            .register(Arc::clone(&wildcard_openai))
            .expect("register wildcard openai");
        assert!(override_registry.refresh_models(
            &broken_override,
            vec![ModelCard::new("breaker-wildcard-claude").with_provider(ProviderType::Anthropic)],
        ));
        broken_override.record_circuit_breaker_outcome(false);
        assert!(!broken_override.is_available());

        let override_refusal = WorkerSelector::new(&override_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "breaker-wildcard-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("Anthropic router must return 503 rather than select OpenAI wildcard");
        assert_eq!(
            status_and_code(&override_refusal),
            (503, "service_unavailable")
        );

        let native_registry = WorkerRegistry::new();
        let broken_native: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(
                serde_json::from_value(serde_json::json!({
                    "url": "http://127.0.0.1:18149",
                    "runtime_type": "external",
                    "provider": "anthropic",
                    "models": [{"id": "native-breaker-claude"}],
                }))
                .expect("broken native spec"),
            )
            .health_config(no_health_check())
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .build(),
        );
        native_registry
            .register(Arc::clone(&broken_native))
            .expect("register broken native");
        native_registry
            .register(wildcard_openai)
            .expect("register wildcard openai");
        broken_native.record_circuit_breaker_outcome(false);
        assert!(!broken_native.is_available());

        let native_refusal = WorkerSelector::new(&native_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "native-breaker-claude",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("Anthropic router must return 503 rather than select OpenAI wildcard");
        assert_eq!(
            status_and_code(&native_refusal),
            (503, "service_unavailable")
        );
    }
}

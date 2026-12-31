use std::{
    sync::{Arc, Weak},
    time::Duration,
};

use axum::{http::HeaderValue, response::Response};
use futures_util::future::join_all;
use openai_protocol::{model_card::ModelCard, models::ListModelsResponse, worker::ProviderType};
use parking_lot::Mutex;
use smg_external_router::ExternalRouterSpec;
use smg_worker::{
    health::overload::STAGE_SELECTION,
    identity::{
        basic::{try_http_client, RuntimeType, Worker},
        endpoint::Endpoint,
    },
    registry::{ExternalReadinessScope, Generation, RoutingPool},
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
const MAX_REFRESH_PAGES: usize = 64;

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

/// `router.takes`, not `RoutingSnapshot::eligible_for_model`, even in a one-provider fleet: the caller's key
/// reaches every worker returned and must not reach another provider.
/// When `keyless`, each worker is asked with its own key, so a providerless fallback still holds.
fn router_takes(router: Option<&ExternalRouterSpec>, w: &Arc<dyn Worker>, keyless: bool) -> bool {
    router.is_none_or(|r| {
        r.takes(w.registered_provider()) || (keyless && r.takes(w.default_provider()))
    })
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
        let scope = auth
            .as_ref()
            .map_or(scope, |_| scope.by_registered_provider());
        let readiness_before = self.registry.external_readiness_generation(scope);
        let fleet = self.registry.global_generation();
        let in_scope = |w: &Arc<dyn Worker>| router_takes(router, w, auth.is_none());
        let eligible = |w: &Arc<dyn Worker>| {
            Self::matches_worker_filters(w, req)
                && (!req.require_realtime_capable || w.is_realtime_capable())
        };
        let (mut could_serve, mut others) = (Vec::new(), Vec::new());
        for w in fleet.pool(RoutingPool::External).iter() {
            if in_scope(w) && w.is_healthy() {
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
                let same_readiness = req.runtime_type.is_some_and(|r| r != RuntimeType::External)
                    || (readiness_before.is_some()
                        && readiness_before == self.registry.external_readiness_generation(scope));
                (same_readiness && Arc::ptr_eq(fleet.members(), after.members())) || {
                    let mut now: Vec<_> = after
                        .pool(RoutingPool::External)
                        .iter()
                        .filter(|w| in_scope(w) && eligible(w) && w.is_healthy())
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

    /// The shed path takes the same pool without the `is_available()` veto, so the shed verdict
    /// describes exactly what selection saw.
    fn candidate_pool(
        &self,
        req: &SelectWorkerRequest<'_>,
        require_available: bool,
    ) -> Vec<Arc<dyn Worker>> {
        let fleet = self.registry.global_generation();
        let eligible = fleet.routing().eligible_for_model(
            req.model_id,
            (req.worker_type, req.connection_mode, req.runtime_type),
            req.router
                .map(|r| move |p: Option<&ProviderType>| r.takes(p)),
        );
        debug_assert!(
            eligible.is_some() || fleet.is_empty(),
            "global_generation() with workers must carry a fleet provider index"
        );
        eligible
            .into_iter()
            .flatten()
            .filter(|w| !require_available || w.is_available())
            .filter(|w| !req.require_realtime_capable || w.is_realtime_capable())
            .cloned()
            .collect()
    }

    fn find_best_worker(&self, req: &SelectWorkerRequest<'_>) -> Option<Arc<dyn Worker>> {
        self.candidate_pool(req, true)
            .into_iter()
            .min_by_key(|w| w.load())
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
        self.candidate_pool(req, false)
            .iter()
            .any(|w| w.is_healthy())
    }

    fn external_model_workers(&self, router: Option<&ExternalRouterSpec>) -> Vec<Arc<dyn Worker>> {
        self.registry
            .get_routing_workers()
            .iter()
            .filter(|worker| {
                worker.metadata().spec.runtime_type == RuntimeType::External
                    && worker.is_healthy()
                    && router_takes(router, worker, true)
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
    use rustc_hash::FxHashSet;
    use serde_json::Value;

    let Ok(client) = try_http_client(worker.as_ref()) else {
        return Err(());
    };
    let url = worker.endpoint_url("/v1/models");
    let shown = Endpoint::redacted_str(&url);
    let worker_auth = auth_header.cloned().or_else(|| {
        worker
            .api_key()
            .and_then(|k| HeaderValue::from_str(&format!("Bearer {k}")).ok())
    });
    let (mut all_cards, mut seen_ids, mut seen_cursors) =
        (Vec::new(), FxHashSet::default(), FxHashSet::default());
    let mut after_id: Option<String> = None;

    let fail = |after_id: Option<&str>, why: &str| {
        tracing::warn!(after_id, "Model refresh from {shown}: {why}");
        Err(())
    };
    for _ in 0..MAX_REFRESH_PAGES {
        let cursor_log = after_id.as_deref();
        let json = fetch_models_page(&client, &url, worker_auth.as_ref(), cursor_log).await?;
        let Some(data) = json.get("data").and_then(Value::as_array) else {
            return fail(cursor_log, "missing data");
        };
        let page_cards = ListModelsResponse::parse_upstream(&json, None);
        let has_more = match json.get("has_more") {
            None | Some(Value::Null) if after_id.is_none() => false,
            Some(Value::Bool(more)) => *more,
            _ => return fail(cursor_log, "invalid has_more"),
        };
        let readable = data.len() == page_cards.len();
        if !readable && (has_more || after_id.is_some()) {
            return fail(cursor_log, "unreadable entries");
        }
        let next = has_more.then(|| {
            json.get("last_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| page_cards.last().map(|c| c.id.as_str()))
                .map(str::to_owned)
        });
        all_cards.extend(
            page_cards
                .into_iter()
                .filter(|c| seen_ids.insert(c.id.clone())),
        );
        if !has_more {
            if !all_cards.is_empty() {
                let model_cards = preserve_card_metadata(worker.as_ref(), all_cards);
                tracing::info!(
                    "Model refresh: found {} models from {shown}",
                    model_cards.len()
                );
                registry.refresh_models(worker, model_cards);
            }
            return if readable {
                Ok(())
            } else {
                fail(None, "unreadable entries")
            };
        }
        let Some(cursor) = next.flatten().filter(|c| seen_cursors.insert(c.clone())) else {
            return fail(cursor_log, "no new cursor");
        };
        after_id = Some(cursor);
    }
    fail(after_id.as_deref(), "exceeded page cap")
}

async fn fetch_models_page(
    client: &reqwest::Client,
    url: &str,
    auth: Option<&HeaderValue>,
    after_id: Option<&str>,
) -> Result<serde_json::Value, ()> {
    let mut parsed = url::Url::parse(url).map_err(|_| {
        tracing::warn!(
            after_id,
            "Invalid model refresh URL {}",
            Endpoint::redacted_str(url)
        );
    })?;
    if let Some(cursor) = after_id {
        parsed.query_pairs_mut().append_pair("after_id", cursor);
    }
    let mut backend_req = client.get(parsed.as_str());
    if let Some(auth) = auth {
        backend_req = apply_provider_headers(backend_req, url, Some(auth));
    }
    match backend_req.send().await {
        Ok(response) if response.status().is_success() => {
            match response.json::<serde_json::Value>().await {
                Ok(json) => Ok(json),
                Err(e) => {
                    tracing::warn!(
                        after_id,
                        "Failed to parse models response from {}: {}",
                        Endpoint::redacted_str(url),
                        e.without_url()
                    );
                    Err(())
                }
            }
        }
        Ok(response) => {
            tracing::debug!(
                after_id,
                "Model refresh returned non-success status {} from {}",
                response.status(),
                Endpoint::redacted_str(url)
            );
            Err(())
        }
        Err(e) => {
            tracing::warn!(
                after_id,
                "Failed to fetch models from backend {}: {}",
                Endpoint::redacted_str(url),
                e.without_url()
            );
            Err(())
        }
    }
}

fn preserve_card_metadata(worker: &dyn Worker, mut cards: Vec<ModelCard>) -> Vec<ModelCard> {
    use crate::workflow::steps::external::{infer_provider_from_id, is_known_passthrough_model};

    let spec = &worker.metadata().spec;
    let worker_provider = provider_support::provider_of(spec);
    let is_external = spec.runtime_type == RuntimeType::External;
    let spec_provider = worker
        .single_spec_provider()
        .filter(|_| is_external && worker_provider.is_none());
    let ids: rustc_hash::FxHashSet<String> = cards.iter().map(|c| c.id.clone()).collect();
    let meta = worker.metadata();
    let keep_aliases = !meta.has_discovered_models();
    for card in &mut cards {
        if let Some(s) = keep_aliases
            .then(|| meta.find_model(&card.id))
            .flatten()
            .filter(|s| s.id == card.id)
        {
            for a in &s.aliases {
                let owned = meta.find_model(a).is_some_and(|o| std::ptr::eq(o, s));
                if !ids.contains(a) && !card.aliases.contains(a) && owned {
                    card.aliases.push(a.clone());
                }
            }
        }
        if card.provider.is_none() {
            let known = worker.known_card_provider(&card.id);
            let unseen = known.is_none();
            card.provider = known
                .flatten()
                .or_else(|| worker_provider.clone())
                .or_else(|| {
                    (is_external && unseen).then(|| {
                        let sp = spec_provider.filter(|_| !is_known_passthrough_model(&card.id));
                        infer_provider_from_id(&card.id).or_else(|| sp.cloned())
                    })?
                });
        }
    }
    cards
}

#[cfg(test)]
mod tests {
    use openai_protocol::worker::WorkerSpec;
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

    /// Names no provider of its own; its one card names Anthropic.
    fn claude_proxy(url: &str) -> BasicWorkerBuilder {
        let card = ModelCard::new("proxied-claude").with_provider(ProviderType::Anthropic);
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(card)
            .health_config(no_health_check())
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

        let updated = preserve_card_metadata(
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
        let local_cards = preserve_card_metadata(local.as_ref(), vec![ModelCard::new("gpt-oss")]);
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
            preserve_card_metadata(mixed.as_ref(), vec![ModelCard::new("private-unknown")]);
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

    #[tokio::test]
    async fn providerless_refresh_keeps_known_passthrough_models_untagged_on_single_provider_proxy()
    {
        use axum::{routing::get, Json, Router};

        use crate::workflow::steps::external::{group_models_into_cards, ModelInfo};

        let app = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [
                        {"id": "grok-3"},
                        {"id": "Qwen/Qwen2.5-Omni-7B"},
                        {"id": "Qwen3-Omni-30B-A3B-Instruct"},
                        {"id": "meta-llama/Llama-3.3-70B-Instruct"},
                        {"id": "mistralai/Mistral-Small-3.1-24B-Instruct"},
                        {"id": "deepseek-ai/DeepSeek-V3"},
                        {"id": "google/gemma-3-27b-it"},
                        {"id": "microsoft/Phi-4"},
                        {"id": "openai/gpt-oss-120b"},
                        {"id": "private-xai-v2"},
                        {"id": "phi-internal"}
                    ]
                }))
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let discovered = group_models_into_cards(vec![ModelInfo {
            id: "grok-3".to_owned(),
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
        let explicit_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}"),
            "runtime_type": "external",
            "provider": "xai",
            "models": [{"id": "grok-3"}],
        }))
        .expect("explicit xai worker spec");
        let explicit_xai: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(explicit_spec)
                .health_config(no_health_check())
                .build(),
        );

        let registry = WorkerRegistry::new();
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");
        let explicit_registry = WorkerRegistry::new();
        explicit_registry
            .register(Arc::clone(&explicit_xai))
            .expect("register explicit xai worker");

        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("first proxy refresh succeeds");
        refresh_worker_models(&registry, &proxy, None)
            .await
            .expect("second proxy refresh succeeds");
        refresh_worker_models(&explicit_registry, &explicit_xai, None)
            .await
            .expect("explicit xai refresh succeeds");
        server.abort();

        let provider_of = |w: &Arc<dyn Worker>, id: &str| {
            w.models()
                .into_iter()
                .find(|card| card.id == id)
                .unwrap_or_else(|| panic!("missing refreshed card {id}"))
                .provider
        };
        assert_eq!(provider_of(&proxy, "grok-3"), Some(ProviderType::XAI));
        for passthrough in [
            "Qwen/Qwen2.5-Omni-7B",
            "Qwen3-Omni-30B-A3B-Instruct",
            "meta-llama/Llama-3.3-70B-Instruct",
            "mistralai/Mistral-Small-3.1-24B-Instruct",
            "deepseek-ai/DeepSeek-V3",
            "google/gemma-3-27b-it",
            "microsoft/Phi-4",
            "openai/gpt-oss-120b",
        ] {
            assert_eq!(
                provider_of(&proxy, passthrough),
                None,
                "{passthrough} must stay passthrough on providerless grok-3 proxy"
            );
        }
        assert_eq!(
            provider_of(&proxy, "private-xai-v2"),
            Some(ProviderType::XAI),
            "unknown custom alias still inherits uniform spec provider"
        );
        assert_eq!(
            provider_of(&proxy, "phi-internal"),
            Some(ProviderType::XAI),
            "non-versioned phi-internal is an unknown alias, not a Phi model"
        );
        assert_eq!(
            provider_of(&explicit_xai, "Qwen/Qwen2.5-Omni-7B"),
            Some(ProviderType::XAI),
            "explicit worker spec.provider must still beat passthrough inference"
        );
    }

    #[test]
    fn preserve_card_metadata_uses_keyed_lookup_without_cloning_models() {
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
                panic!("preserve_card_metadata must not clone worker.models()");
            }
            fn any_model(&self, _pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
                panic!("preserve_card_metadata must not scan worker cards");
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

        let refreshed = preserve_card_metadata(
            &wrapped,
            vec![
                ModelCard::new("private-ant"),
                ModelCard::new("private-ant-2026-01-01"),
                ModelCard::new("private-ant-v2"),
            ],
        );
        assert_eq!(refreshed[0].provider, Some(ProviderType::Gemini));
        assert!(refreshed[0].aliases.is_empty());
        assert_eq!(refreshed[1].provider, Some(ProviderType::Anthropic));
        assert_eq!(refreshed[2].provider, Some(ProviderType::Anthropic));

        let canonical_only = preserve_card_metadata(&wrapped, vec![ModelCard::new("private-ant")]);
        assert_eq!(
            canonical_only[0].aliases,
            vec!["private-ant-2026-01-01".to_owned()]
        );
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

    /// The answer to a realtime miss during whose refresh `other` becomes ready, and how often the
    /// one worker asked had its realtime label and its status read.
    async fn a_realtime_miss_while_another_becomes_ready(
        other: Arc<dyn Worker>,
        router: Option<ExternalRouterSpec>,
        headers: Option<&http::HeaderMap>,
    ) -> (Response, usize, usize) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{routing::get, Json};
        use smg_worker::{identity::basic::ConnectionMode, worker::WorkerStatus};

        let registry = Arc::new(WorkerRegistry::new());
        let other_id = registry
            .register(Arc::clone(&other))
            .expect("register other");
        registry.transition_status(&other_id, WorkerStatus::NotReady);

        let listing = {
            let registry = Arc::clone(&registry);
            let other_id = other_id.clone();
            move || {
                registry.transition_status(&other_id, WorkerStatus::Ready);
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
                router,
                headers,
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        let after = registry.global_generation();
        server.abort();

        assert!(other.is_healthy());
        assert!(Arc::ptr_eq(before.members(), after.members()));
        let read = |count: &AtomicUsize| count.load(Ordering::Relaxed);
        (refusal, read(&checks), read(&health_checks))
    }

    #[tokio::test]
    async fn a_realtime_miss_skips_the_second_walk_when_an_unlabeled_external_worker_becomes_ready()
    {
        let unlabeled = BasicWorkerBuilder::new("http://127.0.0.1:19994")
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("other-model"))
            .health_config(no_health_check())
            .build();
        let (refusal, checks, health_checks) =
            a_realtime_miss_while_another_becomes_ready(Arc::new(unlabeled), None, None).await;
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
        assert_eq!((checks, health_checks), (1, 1));
    }

    #[tokio::test]
    async fn a_miss_with_a_callers_key_skips_the_second_walk_when_a_proxy_kept_from_it_becomes_ready(
    ) {
        use axum::http::{header::AUTHORIZATION, HeaderMap};

        let claude = claude_proxy("http://127.0.0.1:19995").label("realtime", "true");
        let key = HeaderValue::from_static("Bearer callers-key");
        let headers = HeaderMap::from_iter([(AUTHORIZATION, key)]);
        let (refusal, checks, health_checks) = a_realtime_miss_while_another_becomes_ready(
            Arc::new(claude.build()),
            Some(known::OPENAI),
            Some(&headers),
        )
        .await;
        assert_eq!(status_and_code(&refusal), (404, "model_not_found"));
        assert_eq!((checks, health_checks), (1, 1));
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

    async fn miss_while_a_worker_becomes_ready(
        router: ExternalRouterSpec,
        provider: &str,
        second: Arc<dyn Worker>,
    ) -> Response {
        use axum::{routing::get, Json};
        use smg_worker::worker::WorkerStatus;

        let registry = Arc::new(WorkerRegistry::new());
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
        let first = provider_worker(&format!("http://{addr}"), provider, "declared-model");
        registry
            .register(Arc::clone(&first))
            .expect("register first worker");

        let before = registry.global_generation();
        let refusal = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-model",
                router: Some(router),
                ..Default::default()
            })
            .await
            .expect_err("no worker lists the model");
        let after = registry.global_generation();
        server.abort();

        assert!(first.supports_model("listed-model"));
        assert!(second.is_healthy());
        assert!(Arc::ptr_eq(before.members(), after.members()));
        refusal
    }

    #[tokio::test]
    async fn a_miss_behind_an_eligible_worker_becoming_healthy_during_refresh_answers_inventory_unavailable(
    ) {
        let url = "http://127.0.0.1:19992";
        let named = provider_worker(url, "openai", "other-model");
        let refusal = miss_while_a_worker_becomes_ready(known::OPENAI, "openai", named).await;
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);

        let by_cards = Arc::new(claude_proxy(url).build());
        let refusal =
            miss_while_a_worker_becomes_ready(known::ANTHROPIC, "anthropic", by_cards).await;
        assert_eq!(status_and_code(&refusal), INVENTORY_UNAVAILABLE);

        let without_a_callers_key = Arc::new(claude_proxy(url).build());
        let refusal =
            miss_while_a_worker_becomes_ready(known::OPENAI, "openai", without_a_callers_key).await;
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

    /// Registers a proxy of Claude models through the workflow and asks for one it has since added:
    /// the credentials it saw on that miss, and the answer.
    #[cfg(feature = "provider-anthropic")]
    async fn a_miss_behind_a_registered_claude_proxy(
        mut spec: serde_json::Value,
        patched: bool,
        router: ExternalRouterSpec,
        callers_key: Option<&'static str>,
    ) -> (Vec<Vec<String>>, Result<(), u16>) {
        use std::sync::atomic::{AtomicBool, Ordering};

        use axum::{
            http::{header::AUTHORIZATION, HeaderMap},
            routing::get,
            Json,
        };
        use smg_worker::{jobs::WorkerJobAsker, labels::DECLARED_PROVIDER_LABEL};
        use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

        use crate::{
            app_context::testing::app_context_for_tests,
            config::RouterConfig,
            workflow::{
                data::{WorkerRegistrationMode, WorkerUpdateWorkflowData, WorkerWorkflowData},
                steps::{
                    create_worker_update_workflow_data, create_worker_workflow_data,
                    ActivateWorkersStep, ClassifyWorkerTypeStep, CreateExternalWorkersStep,
                    DiscoverModelsStep, FindWorkerToUpdateStep, RegisterWorkersStep,
                    UpdateWorkerPropertiesStep,
                },
            },
        };

        let seen = Arc::new(Mutex::new(Vec::new()));
        let grown = Arc::new(AtomicBool::new(false));
        let (recorded, added) = (Arc::clone(&seen), Arc::clone(&grown));
        let listing = move |headers: HeaderMap| {
            recorded.lock().push(recorded_credentials(&headers));
            let mut models = vec![serde_json::json!({"id": "claude-x"})];
            if added.load(Ordering::SeqCst) {
                models.push(serde_json::json!({"id": "claude-new"}));
            }
            std::future::ready(Json(serde_json::json!({"data": models})))
        };
        let app = axum::Router::new().route("/v1/models", get(listing));
        let (addr, server) = spawn_stub_server(app).await;
        let url = format!("http://{addr}");
        spec["url"] = url.clone().into();
        spec["runtime_type"] = "external".into();

        let registry = Arc::new(WorkerRegistry::new());
        let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
        let data = create_worker_workflow_data(
            serde_json::from_value(spec).expect("worker spec"),
            WorkerRegistrationMode::Upsert,
            Arc::clone(&app_ctx),
            WorkerJobAsker::Api,
        );
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let register: [&dyn StepExecutor<WorkerWorkflowData>; 5] = [
            &ClassifyWorkerTypeStep,
            &DiscoverModelsStep,
            &CreateExternalWorkersStep,
            &RegisterWorkersStep,
            &ActivateWorkersStep,
        ];
        for step in register {
            let done = step.execute(&mut ctx).await.expect("registration step");
            assert_eq!(done, StepResult::Success);
        }
        if patched {
            let labels = serde_json::json!({ DECLARED_PROVIDER_LABEL: "" });
            let update =
                serde_json::from_value(serde_json::json!({"priority": 25, "labels": labels}));
            let data = create_worker_update_workflow_data(
                url.clone(),
                update.expect("priority update"),
                app_ctx,
                WorkerJobAsker::Api,
            );
            let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
            let update: [&dyn StepExecutor<WorkerUpdateWorkflowData>; 2] =
                [&FindWorkerToUpdateStep, &UpdateWorkerPropertiesStep];
            for step in update {
                let done = step.execute(&mut ctx).await.expect("update step");
                assert_eq!(done, StepResult::Success);
            }
            assert_eq!(registry.get_by_url(&url).expect("updated").priority(), 25);
        }

        grown.store(true, Ordering::SeqCst);
        seen.lock().clear();
        let key = callers_key.map(|key| (AUTHORIZATION, HeaderValue::from_static(key)));
        let answer = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-new",
                headers: Some(&HeaderMap::from_iter(key)),
                router: Some(router),
                ..Default::default()
            })
            .await;
        server.abort();
        let seen = std::mem::take(&mut *seen.lock());
        let answer = answer.map(drop);
        (seen, answer.map_err(|refusal| refusal.status().as_u16()))
    }

    #[cfg(feature = "provider-anthropic")]
    #[tokio::test]
    async fn a_miss_keeps_the_callers_key_from_a_proxy_whose_declared_cards_name_another_provider()
    {
        let declared = serde_json::json!([{"id": "claude-x", "provider": "anthropic"}]);
        let keyless = serde_json::json!({"models": declared});
        let own_key = serde_json::json!({"models": declared, "api_key": "proxy-key"});
        let undeclared = serde_json::json!({"api_key": "proxy-key"});
        let key = Some("Bearer callers-key");
        let (openai, anthropic) = (known::OPENAI, known::ANTHROPIC);
        let asked_with = |key: &str| (vec![vec![format!("authorization=Bearer {key}")]], Ok(()));
        let not_asked = || (vec![], Err(404));

        let mut cases = vec![
            (&keyless, false, openai, key, not_asked()),
            (&keyless, false, anthropic, key, asked_with("callers-key")),
            (&own_key, false, openai, key, not_asked()),
            (&own_key, true, openai, key, not_asked()),
            (&own_key, false, anthropic, key, asked_with("callers-key")),
            (&own_key, false, openai, None, asked_with("proxy-key")),
        ];
        // A proxy that declares no models registers only where the OpenAI-compatible router is built.
        if cfg!(feature = "provider-openai") {
            cases.push((&undeclared, false, openai, key, asked_with("callers-key")));
        }
        let (mut answers, mut expected) = (Vec::new(), Vec::new());
        for (spec, patched, router, callers_key, answer) in cases {
            let miss =
                a_miss_behind_a_registered_claude_proxy(spec.clone(), patched, router, callers_key);
            answers.push(Box::pin(miss).await);
            expected.push(answer);
        }
        assert_eq!(answers, expected);
    }

    #[tokio::test]
    async fn mixed_fleet_selects_providerless_proxy_by_card_provider_while_scoping_credentialed_refresh(
    ) {
        use std::sync::Mutex;

        use axum::{
            http::{header::AUTHORIZATION, HeaderMap, StatusCode},
            routing::get,
            Json, Router,
        };
        use smg_worker::{jobs::WorkerJobAsker, workflow::WorkerKind};
        use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

        use crate::{
            app_context::testing::app_context_for_tests,
            config::RouterConfig,
            workflow::{
                data::WorkerRegistrationMode,
                steps::{
                    create_worker_workflow_data,
                    external::{group_models_into_cards, CreateExternalWorkersStep, ModelInfo},
                },
            },
        };

        let openai_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let proxy_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let anthropic_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
        let record_empty = |seen: Arc<Mutex<Vec<Vec<String>>>>| {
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
        let anthropic_seen_route = Arc::clone(&anthropic_seen);
        let app = Router::new()
            .route("/openai/v1/models", record_empty(Arc::clone(&openai_seen)))
            .route("/proxy/v1/models", record_empty(Arc::clone(&proxy_seen)))
            .route(
                "/anthropic/v1/models",
                get(move |headers: HeaderMap| {
                    let seen = Arc::clone(&anthropic_seen_route);
                    async move {
                        seen.lock()
                            .expect("seen lock")
                            .push(recorded_credentials(&headers));
                        Json(serde_json::json!({"data": [{"id": "byok-claude"}]}))
                    }
                }),
            );
        let (addr, server) = spawn_stub_server(app).await;

        let registry = Arc::new(WorkerRegistry::new());
        let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
        let info = |id: &str| ModelInfo {
            id: id.to_owned(),
            object: "model".to_owned(),
            created: None,
            owned_by: None,
        };
        let build_via_step = |url: String, provider: Option<ProviderType>, ids: &[&str]| {
            let app_ctx = Arc::clone(&app_ctx);
            let cards = group_models_into_cards(ids.iter().map(|id| info(id)).collect());
            async move {
                let mut spec = WorkerSpec::new(url);
                spec.runtime_type = RuntimeType::External;
                spec.provider = provider;
                let mut data = create_worker_workflow_data(
                    spec,
                    WorkerRegistrationMode::Upsert,
                    app_ctx,
                    WorkerJobAsker::Api,
                );
                data.worker_kind = Some(WorkerKind::External);
                data.model_cards = cards;
                let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
                assert_eq!(
                    CreateExternalWorkersStep
                        .execute(&mut ctx)
                        .await
                        .expect("create external worker"),
                    StepResult::Success
                );
                Arc::clone(&ctx.data.actual_workers.as_ref().expect("workers")[0])
            }
        };

        let openai_stub_url = format!("http://{addr}/openai");
        let openai_stub_worker = build_via_step(
            openai_stub_url,
            Some(ProviderType::OpenAI),
            &["gpt-4o-stub"],
        )
        .await;
        let proxy_url = format!("http://{addr}/proxy");
        let proxy = build_via_step(
            proxy_url.clone(),
            None,
            &[
                "claude-3-5-sonnet",
                "gemini-2.5-pro",
                "gpt-4o",
                "custom-local",
            ],
        )
        .await;

        assert_eq!(
            openai_stub_worker.default_provider(),
            Some(&ProviderType::OpenAI)
        );
        assert_eq!(proxy.default_provider(), None);

        registry
            .register(openai_stub_worker)
            .expect("register openai stub");
        registry
            .register(Arc::clone(&proxy))
            .expect("register proxy");

        let selector = WorkerSelector::new(&registry);

        let claude_pick = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-3-5-sonnet",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect(
                "providerless proxy advertising claude card must be selected by Anthropic router",
            );
        assert_eq!(claude_pick.url(), proxy_url);

        let gemini_pick = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gemini-2.5-pro",
                router: Some(known::GEMINI),
                ..Default::default()
            })
            .await
            .expect("providerless proxy advertising gemini card must be selected by Gemini router");
        assert_eq!(gemini_pick.url(), proxy_url);

        let custom_pick = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "custom-local",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("untagged card on providerless proxy stays on fallback OpenAI router");
        assert_eq!(custom_pick.url(), proxy_url);

        let claude_on_openai = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-3-5-sonnet",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect(
                "providerless proxy must stay eligible on OpenAI router through fallback takes(None)",
            );
        assert_eq!(claude_on_openai.url(), proxy_url);
        openai_seen.lock().expect("openai lock").clear();
        proxy_seen.lock().expect("proxy lock").clear();

        let openai_host_worker =
            build_via_step("https://api.openai.com".to_owned(), None, &["gpt-4o"]).await;
        assert_eq!(
            openai_host_worker.default_provider(),
            Some(&ProviderType::OpenAI)
        );
        registry
            .register(openai_host_worker)
            .expect("register openai host");

        let claude_with_host_pick = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-3-5-sonnet",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("URL-inferred api.openai.com worker must not block proxy claude card");
        assert_eq!(claude_with_host_pick.url(), proxy_url);

        let gemini_with_host_pick = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gemini-2.5-pro",
                router: Some(known::GEMINI),
                ..Default::default()
            })
            .await
            .expect("URL-inferred api.openai.com worker must not block proxy gemini card");
        assert_eq!(gemini_with_host_pick.url(), proxy_url);

        let gpt_on_anthropic = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("OpenAI-tagged card must not be selected by Anthropic router");
        assert_eq!(gpt_on_anthropic.status(), StatusCode::NOT_FOUND);

        assert!(registry.refresh_models(
            &proxy,
            vec![
                ModelCard::new("claude-3-5-sonnet").with_provider(ProviderType::Anthropic),
                ModelCard::new("claude-4-sonnet").with_provider(ProviderType::Anthropic),
            ],
        ));
        let refreshed_claude_pick = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-4-sonnet",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("active refreshed Anthropic card must be eligible for Anthropic router");
        assert_eq!(refreshed_claude_pick.url(), proxy_url);

        let mut caller_anthropic = HeaderMap::new();
        caller_anthropic.insert(
            AUTHORIZATION,
            HeaderValue::from_static("Bearer caller-anthropic-key"),
        );
        let miss = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "missing-claude",
                headers: Some(&caller_anthropic),
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("unlisted model must miss");
        assert_eq!(miss.status(), StatusCode::NOT_FOUND);
        assert!(
            openai_seen.lock().expect("openai lock").is_empty(),
            "Anthropic miss must never forward caller credentials to OpenAI worker"
        );
        assert!(
            proxy_seen.lock().expect("proxy lock").is_empty(),
            "Anthropic miss must never forward caller credentials to providerless proxy"
        );

        let anthropic_url = format!("http://{addr}/anthropic");
        let anthropic_worker = build_via_step(
            anthropic_url.clone(),
            Some(ProviderType::Anthropic),
            &["claude-dedicated"],
        )
        .await;
        registry
            .register(anthropic_worker)
            .expect("register anthropic worker");

        let byok_pick = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "byok-claude",
                headers: Some(&caller_anthropic),
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic-scoped worker receives credentialed BYOK refresh");
        assert_eq!(byok_pick.url(), anthropic_url);
        assert_eq!(
            *anthropic_seen.lock().expect("anthropic lock"),
            vec![vec!["x-api-key=caller-anthropic-key".to_owned()]]
        );
        assert!(openai_seen.lock().expect("openai lock").is_empty());
        assert!(proxy_seen.lock().expect("proxy lock").is_empty());

        for _ in 0..10 {
            proxy.record_circuit_breaker_outcome(false);
        }
        assert!(proxy.is_healthy() && !proxy.is_available());
        let cb_err = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-3-5-sonnet",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("circuit-broken proxy must report 503 instead of 404");
        server.abort();
        assert_eq!(cb_err.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn single_router_openai_keeps_providerless_proxies_with_disjoint_claude_and_gemini_inventories(
    ) {
        use smg_worker::{jobs::WorkerJobAsker, workflow::WorkerKind};
        use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

        use crate::{
            app_context::testing::app_context_for_tests,
            config::RouterConfig,
            workflow::{
                data::WorkerRegistrationMode,
                steps::{
                    create_worker_workflow_data,
                    external::{group_models_into_cards, CreateExternalWorkersStep, ModelInfo},
                },
            },
        };

        let info = |id: &str| ModelInfo {
            id: id.to_owned(),
            object: "model".to_owned(),
            created: None,
            owned_by: None,
        };
        let register_proxy = |registry: &Arc<WorkerRegistry>, url: &str, ids: &[&str]| {
            let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::clone(registry));
            let cards = group_models_into_cards(ids.iter().map(|id| info(id)).collect());
            let url = url.to_owned();
            let registry = Arc::clone(registry);
            async move {
                let mut spec = WorkerSpec::new(url);
                spec.runtime_type = RuntimeType::External;
                let mut data = create_worker_workflow_data(
                    spec,
                    WorkerRegistrationMode::Upsert,
                    app_ctx,
                    WorkerJobAsker::Api,
                );
                data.worker_kind = Some(WorkerKind::External);
                data.model_cards = cards;
                let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
                assert_eq!(
                    CreateExternalWorkersStep
                        .execute(&mut ctx)
                        .await
                        .expect("create external proxy"),
                    StepResult::Success
                );
                let worker = Arc::clone(&ctx.data.actual_workers.as_ref().expect("workers")[0]);
                assert_eq!(worker.default_provider(), None);
                registry.register(worker).expect("register proxy");
            }
        };

        let claude_registry = Arc::new(WorkerRegistry::new());
        register_proxy(
            &claude_registry,
            "http://127.0.0.1:18210",
            &["claude-3-5-sonnet"],
        )
        .await;
        register_proxy(
            &claude_registry,
            "http://127.0.0.1:18211",
            &["meta-llama/Llama-3.1-8B-Instruct"],
        )
        .await;
        let picked_claude = WorkerSelector::new(&claude_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-3-5-sonnet",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("providerless LiteLLM proxy must remain selectable on OpenAI router");
        assert_eq!(picked_claude.url(), "http://127.0.0.1:18210");

        let gemini_registry = Arc::new(WorkerRegistry::new());
        register_proxy(
            &gemini_registry,
            "http://127.0.0.1:18212",
            &["gemini-2.5-pro"],
        )
        .await;
        register_proxy(
            &gemini_registry,
            "http://127.0.0.1:18213",
            &["gemini-2.5-flash"],
        )
        .await;
        let gemini_selector = WorkerSelector::new(&gemini_registry);
        let picked_pro = gemini_selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gemini-2.5-pro",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("disjoint providerless Gemini proxy 1 must stay selectable on OpenAI router");
        assert_eq!(picked_pro.url(), "http://127.0.0.1:18212");

        let picked_flash = gemini_selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gemini-2.5-flash",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("disjoint providerless Gemini proxy 2 must stay selectable on OpenAI router");
        assert_eq!(picked_flash.url(), "http://127.0.0.1:18213");
    }

    #[tokio::test]
    async fn select_worker_reads_published_snapshot_without_per_worker_provider_or_model_lookups() {
        use std::{
            any::Any,
            sync::atomic::{AtomicUsize, Ordering},
        };

        use async_trait::async_trait;
        use axum::http::StatusCode;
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
        struct CountingProviderWorker {
            inner: BasicWorker,
            effective_calls: Arc<AtomicUsize>,
            supports_calls: Arc<AtomicUsize>,
        }

        #[async_trait]
        impl Worker for CountingProviderWorker {
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.inner.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.inner.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.inner.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.inner.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.inner.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.inner.set_status(status);
            }
            fn load(&self) -> usize {
                self.inner.load()
            }
            fn increment_load(&self) {
                self.inner.increment_load();
            }
            fn decrement_load(&self) {
                self.inner.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.inner.routing_key_load()
            }
            fn routing_key_inflight(&self, routing_key: &str) -> usize {
                self.inner.routing_key_inflight(routing_key)
            }
            fn increment_routing_key_load(&self, routing_key: &str) {
                self.inner.increment_routing_key_load(routing_key);
            }
            fn decrement_routing_key_load(&self, routing_key: &str) {
                self.inner.decrement_routing_key_load(routing_key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
            }
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
            fn is_available(&self) -> bool {
                self.inner.is_available()
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.inner.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.inner.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.inner.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.inner.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.inner.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.inner.http_client_handle_if_initialized()
            }
            fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
                self.effective_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.effective_provider_for_model(model_id)
            }
            fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
                self.inner.known_card_provider(model_id)
            }
            fn single_spec_provider(&self) -> Option<&ProviderType> {
                self.inner.single_spec_provider()
            }
            fn supports_model(&self, model_id: &str) -> bool {
                self.supports_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.supports_model(model_id)
            }
            fn models(&self) -> Vec<ModelCard> {
                self.inner.models()
            }
            fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
                self.inner.any_model(pred)
            }
            fn set_models(&self, models: Vec<ModelCard>) {
                self.inner.set_models(models);
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.inner.engine_connection().await
            }
        }

        let effective_calls = Arc::new(AtomicUsize::new(0));
        let supports_calls = Arc::new(AtomicUsize::new(0));
        let wrap = |inner: BasicWorker| -> Arc<dyn Worker> {
            Arc::new(CountingProviderWorker {
                inner,
                effective_calls: Arc::clone(&effective_calls),
                supports_calls: Arc::clone(&supports_calls),
            })
        };

        let registry = WorkerRegistry::new();
        let proxy_a = wrap(
            BasicWorkerBuilder::new("http://127.0.0.1:18220")
                .runtime_type(RuntimeType::External)
                .model(
                    ModelCard::new("gemini-2.5-pro")
                        .with_alias("gemini-fast")
                        .with_provider(ProviderType::Gemini),
                )
                .health_config(no_health_check())
                .build(),
        );
        let proxy_b = wrap(
            BasicWorkerBuilder::new("http://127.0.0.1:18221")
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("llama-3.1").with_alias("llama-fast"))
                .health_config(no_health_check())
                .build(),
        );
        registry.register(Arc::clone(&proxy_a)).expect("proxy_a");
        registry.register(proxy_b).expect("proxy_b");

        let selector = WorkerSelector::new(&registry);
        effective_calls.store(0, Ordering::Relaxed);
        supports_calls.store(0, Ordering::Relaxed);

        let uniform_hit = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "llama-fast",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("uniform fleet alias hit");
        assert_eq!(uniform_hit.url(), "http://127.0.0.1:18221");
        assert_eq!(
            effective_calls.load(Ordering::Relaxed),
            0,
            "uniform fleet selection must not call effective_provider_for_model per worker"
        );
        assert_eq!(
            supports_calls.load(Ordering::Relaxed),
            0,
            "uniform fleet selection must not call supports_model per worker"
        );

        let uniform_gemini = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gemini-fast",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("uniform fleet Gemini alias hit on OpenAI router");
        assert_eq!(uniform_gemini.url(), "http://127.0.0.1:18220");
        assert_eq!(effective_calls.load(Ordering::Relaxed), 0);
        assert_eq!(supports_calls.load(Ordering::Relaxed), 0);

        let mut openai_spec = WorkerSpec::new("http://127.0.0.1:18222");
        openai_spec.runtime_type = RuntimeType::External;
        openai_spec.provider = Some(ProviderType::OpenAI);
        let openai_worker = wrap(
            BasicWorkerBuilder::from_spec(openai_spec)
                .model(ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI))
                .health_config(no_health_check())
                .build(),
        );
        let mut wildcard_spec = WorkerSpec::new("http://127.0.0.1:18223");
        wildcard_spec.runtime_type = RuntimeType::External;
        wildcard_spec.provider = Some(ProviderType::OpenAI);
        let wildcard_openai = wrap(
            BasicWorkerBuilder::from_spec(wildcard_spec)
                .health_config(no_health_check())
                .build(),
        );
        registry.register(openai_worker).expect("openai_worker");
        registry.register(wildcard_openai).expect("wildcard_openai");

        effective_calls.store(0, Ordering::Relaxed);
        supports_calls.store(0, Ordering::Relaxed);

        let mixed_gemini = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gemini-fast",
                router: Some(known::GEMINI),
                ..Default::default()
            })
            .await
            .expect("mixed fleet alias hit on Gemini router");
        assert_eq!(mixed_gemini.url(), "http://127.0.0.1:18220");

        let mixed_openai_wildcard = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "unlisted-openai-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("wildcard OpenAI worker matches on OpenAI router");
        assert_eq!(mixed_openai_wildcard.url(), "http://127.0.0.1:18223");

        let rejected = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("Anthropic router must reject OpenAI-only model");
        assert_eq!(rejected.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            effective_calls.load(Ordering::Relaxed),
            0,
            "mixed fleet selection must not call effective_provider_for_model per worker"
        );
        assert_eq!(
            supports_calls.load(Ordering::Relaxed),
            0,
            "mixed fleet selection must not call supports_model per worker"
        );

        let mut anthropic_spec = WorkerSpec::new("http://127.0.0.1:18224");
        anthropic_spec.runtime_type = RuntimeType::External;
        anthropic_spec.provider = Some(ProviderType::Anthropic);
        let anthropic_worker = wrap(
            BasicWorkerBuilder::from_spec(anthropic_spec)
                .model(ModelCard::new("claude-dedicated").with_provider(ProviderType::Anthropic))
                .health_config(no_health_check())
                .build(),
        );
        registry
            .register(anthropic_worker)
            .expect("anthropic_worker");
        effective_calls.store(0, Ordering::Relaxed);
        supports_calls.store(0, Ordering::Relaxed);

        let dedicated_on_openai = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-dedicated",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("wildcard OpenAI takes request, not dedicated Anthropic worker");
        assert_eq!(dedicated_on_openai.url(), "http://127.0.0.1:18223");
        assert_eq!(effective_calls.load(Ordering::Relaxed), 0);
        assert_eq!(supports_calls.load(Ordering::Relaxed), 0);

        assert!(registry.refresh_models(
            &proxy_a,
            vec![
                ModelCard::new("gemini-2.5-pro")
                    .with_alias("gemini-fast")
                    .with_provider(ProviderType::Gemini),
                ModelCard::new("claude-4-sonnet").with_provider(ProviderType::Anthropic),
            ],
        ));
        effective_calls.store(0, Ordering::Relaxed);
        supports_calls.store(0, Ordering::Relaxed);

        let refreshed_hit = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-4-sonnet",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("refreshed model card must be indexed in snapshot");
        assert_eq!(refreshed_hit.url(), "http://127.0.0.1:18220");
        assert_eq!(effective_calls.load(Ordering::Relaxed), 0);
        assert_eq!(supports_calls.load(Ordering::Relaxed), 0);

        const CARDS: usize = 8;
        let linear_registry = WorkerRegistry::new();
        let multi_cards: Vec<ModelCard> = (0..CARDS)
            .map(|i| ModelCard::new(format!("multi-{i}")).with_provider(ProviderType::Anthropic))
            .collect();
        let multi_proxy = wrap(
            BasicWorkerBuilder::new("http://127.0.0.1:18225")
                .runtime_type(RuntimeType::External)
                .models(multi_cards)
                .health_config(no_health_check())
                .build(),
        );
        effective_calls.store(0, Ordering::Relaxed);
        linear_registry
            .register(multi_proxy)
            .expect("register multi-model proxy");
        assert_eq!(
            effective_calls.load(Ordering::Relaxed),
            CARDS,
            "ModelWorkerSnapshot registration must build provider index only for fleet (O(K), not O(K^2))"
        );
        let linear_hit = WorkerSelector::new(&linear_registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "multi-5",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("multi-model proxy must remain selectable via fleet snapshot");
        assert_eq!(linear_hit.url(), "http://127.0.0.1:18225");
        assert_eq!(effective_calls.load(Ordering::Relaxed), CARDS);
    }

    #[tokio::test]
    async fn paginated_model_refresh_collects_all_pages_and_keeps_declared_aliases_and_providers() {
        use std::sync::Mutex;

        use axum::{
            extract::Query,
            http::{header::AUTHORIZATION, HeaderMap, StatusCode},
            routing::get,
            Json, Router,
        };

        let seen = Arc::new(Mutex::new(Vec::<(Option<String>, Vec<String>)>::new()));
        let recorded = Arc::clone(&seen);
        let app = Router::new().route(
            "/v1/models",
            get(
                move |headers: HeaderMap, Query(params): Query<std::collections::HashMap<String, String>>| {
                    let recorded = Arc::clone(&recorded);
                    async move {
                        let cursor = params.get("after_id").cloned();
                        recorded
                            .lock()
                            .expect("seen lock")
                            .push((cursor.clone(), recorded_credentials(&headers)));
                        match cursor.as_deref() {
                            None => Ok(Json(serde_json::json!({
                                "data": [{"id": "claude-p1-only"}, {"id": "claude-a"}],
                                "has_more": true,
                                "last_id": "claude-a"
                            }))),
                            Some("claude-a") => Ok(Json(serde_json::json!({
                                "data": [
                                    {"id": "claude-a"},
                                    {"id": "claude-b"},
                                    {"id": "claude-new"}
                                ],
                                "has_more": false,
                                "last_id": "claude-new"
                            }))),
                            _ => Err(StatusCode::BAD_REQUEST),
                        }
                    }
                },
            ),
        );
        let (addr, server) = spawn_stub_server(app).await;
        let url = format!("http://{addr}");
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": url,
            "runtime_type": "external",
            "models": [
                {"id": "claude-a", "aliases": ["alias-p1"], "provider": "anthropic"},
                {"id": "claude-b", "aliases": ["alias-p2"], "provider": "anthropic"},
                {"id": "retired-model", "aliases": ["alias-retired"], "provider": "anthropic"}
            ],
        }))
        .expect("proxy spec");
        let registry = WorkerRegistry::new();
        registry
            .register(Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build(),
            ))
            .expect("register");

        let selector = WorkerSelector::new(&registry);
        let mut headers = HeaderMap::new();
        headers.insert(AUTHORIZATION, HeaderValue::from_static("Bearer caller-key"));
        let found = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-new",
                headers: Some(&headers),
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("page-2 model found after paginated refresh");
        assert_eq!(found.url(), url);

        let listed_ids: Vec<String> = found.models().into_iter().map(|c| c.id).collect();
        assert_eq!(
            listed_ids,
            ["claude-p1-only", "claude-a", "claude-b", "claude-new"]
        );
        for (model, expected) in [
            ("claude-p1-only", Some(ProviderType::Anthropic)),
            ("alias-p1", Some(ProviderType::Anthropic)),
            ("claude-b", Some(ProviderType::Anthropic)),
            ("alias-p2", Some(ProviderType::Anthropic)),
        ] {
            let picked = selector
                .select_worker(&SelectWorkerRequest {
                    model_id: model,
                    router: Some(known::ANTHROPIC),
                    ..Default::default()
                })
                .await
                .unwrap_or_else(|_| panic!("{model} must survive paginated refresh"));
            assert_eq!(picked.url(), url, "{model}");
            assert_eq!(
                picked.effective_provider_for_model(model),
                expected,
                "{model}"
            );
        }

        assert_eq!(
            *seen.lock().expect("seen lock"),
            [
                (None, vec!["authorization=Bearer caller-key".to_owned()]),
                (
                    Some("claude-a".to_owned()),
                    vec!["authorization=Bearer caller-key".to_owned()]
                ),
            ]
        );

        let retired = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "alias-retired",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect_err("retired alias absent from all pages must not survive");
        server.abort();
        assert_eq!(retired.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn truncated_paginated_refresh_leaves_declared_cards_and_aliases_intact() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{extract::Query, http::StatusCode, routing::get, Json, Router};

        let mut bad = Vec::new();
        for (case, expected_hits) in [
            ("page2-500", 2),
            ("looping-cursor", 2),
            ("missing-cursor", 1),
            ("page-cap", MAX_REFRESH_PAGES),
            ("bad-has-more", 1),
            ("missing-has-more-on-page2", 2),
            ("null-has-more-on-page2", 2),
            ("malformed-entry-on-page2", 2),
        ] {
            let hits = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&hits);
            let app = Router::new().route(
                "/v1/models",
                get(
                    move |Query(params): Query<std::collections::HashMap<String, String>>| {
                        let counted = Arc::clone(&counted);
                        async move {
                            counted.fetch_add(1, Ordering::SeqCst);
                            let cursor = params.get("after_id").map(String::as_str);
                            let p1 = || {
                                Ok(Json(serde_json::json!({
                                    "data": [{"id": "claude-a"}],
                                    "has_more": true,
                                    "last_id": "claude-a"
                                })))
                            };
                            match (case, cursor) {
                                ("page2-500", None) => p1(),
                                ("page2-500", Some(_)) => Err(StatusCode::INTERNAL_SERVER_ERROR),
                                ("looping-cursor", _) => Ok(Json(serde_json::json!({
                                    "data": [{"id": "claude-a"}],
                                    "has_more": true,
                                    "last_id": "stuck"
                                }))),
                                ("missing-cursor", _) => Ok(Json(serde_json::json!({
                                    "data": [],
                                    "has_more": true
                                }))),
                                ("page-cap", c) => Ok(Json(serde_json::json!({
                                    "data": [{"id": "claude-a"}],
                                    "has_more": true,
                                    "last_id": format!("{}x", c.unwrap_or_default())
                                }))),
                                ("bad-has-more", _) => Ok(Json(serde_json::json!({
                                    "data": [{"id": "claude-a"}],
                                    "has_more": "true"
                                }))),
                                ("missing-has-more-on-page2", None) => p1(),
                                ("missing-has-more-on-page2", Some(_)) => {
                                    Ok(Json(serde_json::json!({
                                        "data": [{"id": "claude-c"}]
                                    })))
                                }
                                ("null-has-more-on-page2", None) => p1(),
                                ("null-has-more-on-page2", Some(_)) => {
                                    Ok(Json(serde_json::json!({
                                        "data": [{"id": "claude-c"}],
                                        "has_more": null
                                    })))
                                }
                                ("malformed-entry-on-page2", None) => p1(),
                                ("malformed-entry-on-page2", Some(_)) => {
                                    Ok(Json(serde_json::json!({
                                        "data": [{}],
                                        "has_more": false
                                    })))
                                }
                                _ => Err(StatusCode::BAD_REQUEST),
                            }
                        }
                    },
                ),
            );
            let (addr, server) = spawn_stub_server(app).await;
            let url = format!("http://{addr}");
            let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
                "url": url,
                "runtime_type": "external",
                "models": [
                    {"id": "claude-b", "aliases": ["fast-b"], "provider": "anthropic"}
                ],
            }))
            .expect("proxy spec");
            let registry = WorkerRegistry::new();
            registry
                .register(Arc::new(
                    BasicWorkerBuilder::from_spec(spec)
                        .health_config(no_health_check())
                        .build(),
                ))
                .expect("register");
            let selector = WorkerSelector::new(&registry);

            let refusal = selector
                .select_worker(&SelectWorkerRequest {
                    model_id: "missing-model",
                    router: Some(known::ANTHROPIC),
                    ..Default::default()
                })
                .await
                .expect_err("truncated refresh must fail closed");
            let actual_hits = hits.load(Ordering::SeqCst);
            if actual_hits != expected_hits {
                bad.push((case, format!("hits {actual_hits} != {expected_hits}")));
            }
            if status_and_code(&refusal) != INVENTORY_UNAVAILABLE {
                bad.push((case, format!("status {:?}", status_and_code(&refusal))));
            }
            for model in ["claude-b", "fast-b"] {
                match selector
                    .select_worker(&SelectWorkerRequest {
                        model_id: model,
                        router: Some(known::ANTHROPIC),
                        ..Default::default()
                    })
                    .await
                {
                    Ok(kept) if kept.url() == url => {}
                    other => bad.push((
                        case,
                        format!("{model}: {:?}", other.map(|w| w.url().to_owned())),
                    )),
                }
            }
            server.abort();
        }
        assert_eq!(bad, Vec::<(&str, String)>::new());
    }

    #[tokio::test]
    async fn unreadable_entry_warning_logs_the_malformed_pages_cursor() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{extract::Query, http::StatusCode, routing::get, Json, Router};

        use crate::observability::logging::test_support::every_line;

        for (malformed_page, expect_cursor) in [(1usize, false), (2usize, true)] {
            let hits = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&hits);
            let app = Router::new().route(
                "/v1/models",
                get(
                    move |Query(params): Query<std::collections::HashMap<String, String>>| {
                        let counted = Arc::clone(&counted);
                        async move {
                            counted.fetch_add(1, Ordering::SeqCst);
                            match (malformed_page, params.get("after_id").map(String::as_str)) {
                                (1, None) => Ok(Json(serde_json::json!({
                                    "data": [{"id": "claude-a"}, {}],
                                    "has_more": true,
                                    "last_id": "claude-a"
                                }))),
                                (1, Some("claude-a")) => Ok(Json(serde_json::json!({
                                    "data": [{"id": "claude-b"}],
                                    "has_more": false
                                }))),
                                (2, None) => Ok(Json(serde_json::json!({
                                    "data": [{"id": "claude-a"}],
                                    "has_more": true,
                                    "last_id": "claude-a"
                                }))),
                                (2, Some("claude-a")) => Ok(Json(serde_json::json!({
                                    "data": [{}],
                                    "has_more": false
                                }))),
                                _ => Err(StatusCode::BAD_REQUEST),
                            }
                        }
                    },
                ),
            );
            let (addr, server) = spawn_stub_server(app).await;
            let proxy =
                external_spec_worker(&format!("http://{addr}"), "anthropic", "declared", None);
            let registry = WorkerRegistry::new();
            registry.register(Arc::clone(&proxy)).expect("register");
            let logs = every_line();

            let result = refresh_worker_models(&registry, &proxy, None).await;
            server.abort();
            assert!(result.is_err(), "page {malformed_page}");
            assert_eq!(
                hits.load(Ordering::SeqCst),
                malformed_page,
                "page {malformed_page}: must stop as soon as an unreadable entry is seen"
            );
            logs.assert(|lines| {
                let matching: Vec<_> = lines
                    .iter()
                    .copied()
                    .filter(|line| line.contains("unreadable entries"))
                    .collect();
                if matching.len() != 1 {
                    return Err(format!(
                        "page {malformed_page}: expected 1 line, got {matching:?}"
                    ));
                }
                let line = matching[0];
                if line.split_whitespace().nth(1) != Some("WARN") {
                    return Err(format!(
                        "page {malformed_page}: expected WARN, got {line:?}"
                    ));
                }
                let has_after_id = line.contains("after_id=");
                let has_cursor = line
                    .split_whitespace()
                    .any(|tok| tok == "after_id=claude-a" || tok == r#"after_id="claude-a""#);
                if expect_cursor && !has_cursor {
                    return Err(format!(
                        "page {malformed_page}: missing after_id=claude-a in {line:?}"
                    ));
                }
                if !expect_cursor && has_after_id {
                    return Err(format!(
                        "page {malformed_page}: unexpected after_id in {line:?}"
                    ));
                }
                Ok(())
            });
        }
    }

    #[cfg(feature = "provider-openai")]
    #[tokio::test]
    async fn refresh_preserves_configured_aliases_for_surviving_canonical_models() {
        use axum::{http::StatusCode, routing::get, Json, Router};
        use smg_worker::jobs::WorkerJobAsker;
        use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

        use crate::{
            app_context::testing::app_context_for_tests,
            config::RouterConfig,
            workflow::{
                data::WorkerRegistrationMode,
                steps::{
                    create_worker_workflow_data, ActivateWorkersStep, ClassifyWorkerTypeStep,
                    CreateExternalWorkersStep, DiscoverModelsStep, RegisterWorkersStep,
                },
            },
        };

        let app = Router::new().route(
            "/v1/models",
            get(|| async { Json(serde_json::json!({"data": [{"id": "gpt-4o"}]})) }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let registry = Arc::new(WorkerRegistry::new());
        let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
        let url = format!("http://{addr}");
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": url,
            "runtime_type": "external",
            "models": [
                {"id": "gpt-4o", "aliases": ["fast"], "provider": "openai"},
                {"id": "retired-model", "aliases": ["old-alias"], "provider": "openai"}
            ],
        }))
        .expect("keyless proxy spec with aliases");
        let data = create_worker_workflow_data(
            spec,
            WorkerRegistrationMode::Upsert,
            app_ctx,
            WorkerJobAsker::Api,
        );
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        assert_eq!(
            ClassifyWorkerTypeStep
                .execute(&mut ctx)
                .await
                .expect("classify"),
            StepResult::Success
        );
        assert_eq!(
            DiscoverModelsStep
                .execute(&mut ctx)
                .await
                .expect("discover"),
            StepResult::Success
        );
        assert_eq!(
            CreateExternalWorkersStep
                .execute(&mut ctx)
                .await
                .expect("create"),
            StepResult::Success
        );
        assert_eq!(
            RegisterWorkersStep
                .execute(&mut ctx)
                .await
                .expect("register"),
            StepResult::Success
        );
        assert_eq!(
            ActivateWorkersStep
                .execute(&mut ctx)
                .await
                .expect("activate"),
            StepResult::Success
        );

        let selector = WorkerSelector::new(&registry);
        let before_refresh = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "fast",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("configured alias fast works before refresh");
        assert_eq!(before_refresh.url(), url);
        assert_eq!(
            before_refresh.effective_provider_for_model("fast"),
            Some(ProviderType::OpenAI)
        );

        let miss = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "unlisted-model",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("unlisted model misses and triggers /v1/models refresh");
        assert_eq!(miss.status(), StatusCode::NOT_FOUND);

        let after_refresh = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "fast",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("configured alias fast must survive /v1/models refresh for gpt-4o");
        assert_eq!(after_refresh.url(), url);
        assert_eq!(
            after_refresh.effective_provider_for_model("fast"),
            Some(ProviderType::OpenAI)
        );

        let retired = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "old-alias",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("alias of model absent from refresh must not survive");
        server.abort();
        assert_eq!(retired.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn select_worker_uses_effective_card_provider_over_worker_default_even_when_less_loaded()
    {
        let make_ant_default = |url: &str, card_provider: ProviderType| -> Arc<dyn Worker> {
            let mut spec = WorkerSpec::new(url);
            spec.runtime_type = RuntimeType::External;
            spec.provider = Some(ProviderType::Anthropic);
            Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .model(ModelCard::new("shared").with_provider(card_provider))
                    .health_config(no_health_check())
                    .build(),
            )
        };

        let registry = WorkerRegistry::new();
        let ant_card = make_ant_default("http://127.0.0.1:18230", ProviderType::Anthropic);
        let openai_card = make_ant_default("http://127.0.0.1:18231", ProviderType::OpenAI);
        ant_card.increment_load();
        ant_card.increment_load();
        registry
            .register(Arc::clone(&ant_card))
            .expect("register ant_card");
        registry
            .register(Arc::clone(&openai_card))
            .expect("register openai_card");

        let selector = WorkerSelector::new(&registry);
        let picked_two = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "shared",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic router picks Anthropic card");
        assert_eq!(
            picked_two.url(),
            ant_card.url(),
            "Anthropic router must not pick less-loaded OpenAI card on Anthropic-default proxy"
        );

        let mut gemini_spec = WorkerSpec::new("http://127.0.0.1:18232");
        gemini_spec.runtime_type = RuntimeType::External;
        gemini_spec.provider = Some(ProviderType::Gemini);
        registry
            .register(Arc::new(
                BasicWorkerBuilder::from_spec(gemini_spec)
                    .model(ModelCard::new("gemini-2.5").with_provider(ProviderType::Gemini))
                    .health_config(no_health_check())
                    .build(),
            ))
            .expect("register gemini");

        let picked_three = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "shared",
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
            .expect("Anthropic router picks Anthropic card with third provider present");
        assert_eq!(
            picked_three.url(),
            ant_card.url(),
            "Anthropic default must not rescue explicit OpenAI card in mixed fleet"
        );

        let picked_openai = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "shared",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("OpenAI router picks explicit OpenAI card");
        assert_eq!(picked_openai.url(), openai_card.url());
    }

    #[tokio::test]
    async fn concurrent_identical_refresh_completes_pending_fleet_publication_instead_of_404() {
        use std::{sync::mpsc, time::Duration};

        use axum::{routing::get, Json, Router};

        let app = Router::new().route(
            "/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "data": [{"id": "old-model"}, {"id": "just-discovered"}]
                }))
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let registry = Arc::new(WorkerRegistry::new());
        let url = format!("http://{addr}");
        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url.clone())
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("old-model"))
                .health_config(no_health_check())
                .build(),
        );
        registry.register(Arc::clone(&proxy)).expect("register");

        let (reached, at_pause) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        registry.pause_after_card_write(reached, paused);

        let reg_first = Arc::clone(&registry);
        let proxy_first = Arc::clone(&proxy);
        let first = std::thread::spawn(move || {
            reg_first.refresh_models(
                &proxy_first,
                vec![
                    ModelCard::new("old-model"),
                    ModelCard::new("just-discovered"),
                ],
            )
        });
        at_pause
            .recv_timeout(Duration::from_secs(10))
            .expect("first refresh pauses after installing cards");

        let picked = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "just-discovered",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await;

        resume.send(()).expect("resume first refresh");
        assert!(first.join().expect("first refresh finishes"));
        server.abort();

        let worker = picked.expect(
            "concurrent refresh seeing already-written cards must not return 404 before fleet swap",
        );
        assert_eq!(worker.url(), url);
    }

    #[cfg(feature = "provider-openai")]
    async fn discovered_dated_variant_stays_retired(update_priority_first: bool) {
        use std::sync::atomic::{AtomicBool, Ordering};

        use axum::{http::StatusCode, routing::get, Json, Router};
        use smg_worker::jobs::WorkerJobAsker;
        use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

        use crate::{
            app_context::testing::app_context_for_tests,
            config::RouterConfig,
            workflow::{
                data::WorkerRegistrationMode,
                steps::{
                    create_worker_update_workflow_data, create_worker_workflow_data,
                    ActivateWorkersStep, ClassifyWorkerTypeStep, CreateExternalWorkersStep,
                    DiscoverModelsStep, FindWorkerToUpdateStep, RegisterWorkersStep,
                    UpdateWorkerPropertiesStep,
                },
            },
        };

        let retired = Arc::new(AtomicBool::new(false));
        let retired_route = Arc::clone(&retired);
        let app = Router::new().route(
            "/v1/models",
            get(move || {
                let retired_route = Arc::clone(&retired_route);
                async move {
                    if retired_route.load(Ordering::Relaxed) {
                        Json(serde_json::json!({"data": [{"id": "gpt-4o"}]}))
                    } else {
                        Json(serde_json::json!({
                            "data": [{"id": "gpt-4o"}, {"id": "gpt-4o-2024-08-06"}]
                        }))
                    }
                }
            }),
        );
        let (addr, server) = spawn_stub_server(app).await;

        let registry = Arc::new(WorkerRegistry::new());
        let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
        let url = format!("http://{addr}");
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": url,
            "runtime_type": "external",
            "api_key": "test-discovery-key",
        }))
        .expect("discovered worker spec");
        let data = create_worker_workflow_data(
            spec,
            WorkerRegistrationMode::Upsert,
            Arc::clone(&app_ctx),
            WorkerJobAsker::Api,
        );
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        assert_eq!(
            ClassifyWorkerTypeStep
                .execute(&mut ctx)
                .await
                .expect("classify"),
            StepResult::Success
        );
        assert_eq!(
            DiscoverModelsStep
                .execute(&mut ctx)
                .await
                .expect("discover"),
            StepResult::Success
        );
        assert_eq!(
            CreateExternalWorkersStep
                .execute(&mut ctx)
                .await
                .expect("create"),
            StepResult::Success
        );
        assert_eq!(
            RegisterWorkersStep
                .execute(&mut ctx)
                .await
                .expect("register"),
            StepResult::Success
        );
        assert_eq!(
            ActivateWorkersStep
                .execute(&mut ctx)
                .await
                .expect("activate"),
            StepResult::Success
        );

        let selector = WorkerSelector::new(&registry);
        let before = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o-2024-08-06",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("discovered dated variant works before retirement");
        assert_eq!(before.url(), url);

        if update_priority_first {
            let update = serde_json::from_value(serde_json::json!({"priority": 25}))
                .expect("priority-only update");
            let data = create_worker_update_workflow_data(
                url.clone(),
                update,
                Arc::clone(&app_ctx),
                WorkerJobAsker::Api,
            );
            let mut update_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
            assert_eq!(
                FindWorkerToUpdateStep
                    .execute(&mut update_ctx)
                    .await
                    .expect("find"),
                StepResult::Success
            );
            assert_eq!(
                UpdateWorkerPropertiesStep
                    .execute(&mut update_ctx)
                    .await
                    .expect("update"),
                StepResult::Success
            );
            let updated = registry.get_by_url(&url).expect("still registered");
            assert_eq!(updated.priority(), 25);
        }

        retired.store(true, Ordering::Relaxed);
        let trigger = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "unlisted-trigger",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect_err("unlisted model triggers complete /v1/models refresh");
        assert_eq!(trigger.status(), StatusCode::NOT_FOUND);

        let after_retired = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o-2024-08-06",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await;
        let active = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "gpt-4o",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await
            .expect("canonical gpt-4o remains selectable after refresh");
        server.abort();

        assert_eq!(active.url(), url);
        assert_eq!(
            active.effective_provider_for_model("gpt-4o"),
            Some(ProviderType::OpenAI)
        );
        let err = after_retired.expect_err(
            "complete refresh omitting retired dated variant must not resurrect it as an alias",
        );
        assert_eq!(err.status(), StatusCode::NOT_FOUND);
        assert!(
            active.metadata().has_discovered_models(),
            "the worker's cards must stay marked as discovered"
        );
    }

    #[cfg(feature = "provider-openai")]
    #[tokio::test]
    async fn refresh_does_not_resurrect_retired_discovered_dated_variants() {
        discovered_dated_variant_stays_retired(false).await;
    }

    #[cfg(feature = "provider-openai")]
    #[tokio::test]
    async fn priority_only_update_does_not_resurrect_retired_discovered_dated_variants() {
        discovered_dated_variant_stays_retired(true).await;
    }

    #[test]
    fn temporary_omission_does_not_let_shadowed_alias_hijack_canonical_model_provider() {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:18235")
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .models(vec![
                    ModelCard::new("model-a")
                        .with_alias("model-b")
                        .with_provider(ProviderType::OpenAI),
                    ModelCard::new("model-b").with_provider(ProviderType::XAI),
                ])
                .health_config(no_health_check())
                .build(),
        );

        let first = preserve_card_metadata(worker.as_ref(), vec![ModelCard::new("model-a")]);
        assert!(
            first[0].aliases.is_empty(),
            "shadowed alias model-b must not be restored onto model-a when model-b is omitted"
        );
        worker.set_models(first);

        let second = preserve_card_metadata(
            worker.as_ref(),
            vec![ModelCard::new("model-a"), ModelCard::new("model-b")],
        );
        assert_eq!(second[0].provider, Some(ProviderType::OpenAI));
        assert_eq!(
            second[1].provider,
            Some(ProviderType::XAI),
            "returning canonical model-b must keep its spec XAI provider, not model-a's OpenAI"
        );
    }

    #[tokio::test]
    async fn lone_providerless_worker_serves_tagged_and_untagged_models_on_a_non_fallback_router() {
        let url = "https://llm-gateway.example";
        let registry = WorkerRegistry::new();
        registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::new(url)
                .runtime_type(RuntimeType::External)
                .models(vec![
                    ModelCard::new("claude-sonnet-4-5").with_provider(ProviderType::Anthropic),
                    ModelCard::new("sonnet-latest"),
                ])
                .health_config(no_health_check())
                .build(),
        ));

        let selector = WorkerSelector::new(&registry);
        for model_id in ["claude-sonnet-4-5", "sonnet-latest"] {
            let picked = selector
                .select_worker(&SelectWorkerRequest {
                    model_id,
                    router: Some(known::ANTHROPIC),
                    ..Default::default()
                })
                .await
                .map(|worker| worker.url().to_owned())
                .map_err(|response| response.status());
            assert_eq!(
                picked.as_deref(),
                Ok(url),
                "{model_id} on a non-fallback router"
            );
        }
    }

    #[tokio::test]
    async fn select_worker_tied_load_is_stable_across_provider_groups_and_yields_to_lower_load() {
        let registry = WorkerRegistry::new();
        let direct: Arc<dyn Worker> = Arc::new({
            let mut spec = WorkerSpec::new("http://group-direct:8000");
            spec.runtime_type = RuntimeType::External;
            spec.provider = Some(ProviderType::OpenAI);
            BasicWorkerBuilder::from_spec(spec)
                .model(ModelCard::new("shared").with_provider(ProviderType::OpenAI))
                .health_config(no_health_check())
                .build()
        });
        let proxy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://group-proxy:8000")
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("shared").with_provider(ProviderType::Anthropic))
                .health_config(no_health_check())
                .build(),
        );
        registry.register_or_replace(Arc::clone(&direct));
        registry.register_or_replace(Arc::clone(&proxy));

        let selector = WorkerSelector::new(&registry);
        let req = SelectWorkerRequest {
            model_id: "shared",
            router: Some(known::OPENAI),
            ..Default::default()
        };
        let first = selector
            .select_worker(&req)
            .await
            .expect("first pick succeeds");
        for _ in 0..8 {
            let again = selector
                .select_worker(&req)
                .await
                .expect("repeated pick on stable snapshot succeeds");
            assert_eq!(
                again.url(),
                first.url(),
                "tied-load selection must stay deterministic over a stable snapshot"
            );
        }

        first.increment_load();
        let less_loaded = selector
            .select_worker(&req)
            .await
            .expect("lower-loaded worker in another provider group is chosen");
        assert_ne!(
            less_loaded.url(),
            first.url(),
            "group order must never override a strictly lower load"
        );
        first.decrement_load();
    }
}

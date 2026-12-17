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
use rustc_hash::{FxHashMap, FxHashSet};
use smg_external_router::ExternalRouterSpec;
use smg_worker::{
    health::overload::STAGE_SELECTION,
    identity::{
        basic::{try_http_client, Worker},
        endpoint::Endpoint,
    },
    registry::{RoutingSnapshot, ServedAs},
};
use tokio::{
    sync::OnceCell,
    time::{sleep_until, timeout_at, Instant},
};

use crate::routers::{
    common::{
        header_utils::{apply_provider_headers, ApiProvider},
        overload,
        snapshot::WorkerRegistry,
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
const MAX_CONFIRM_RECHECKS: usize = 8;

enum ConfirmOutcome {
    Confirmed,
    Missed { workers: Vec<Arc<dyn Worker>> },
    Inconclusive,
}

/// Share a prewarm refresh for the same set of worker handles. Callers hold
/// it for the duration of the refresh, so results do not outlive requests and
/// a waiting caller can take over when the initiator disconnects.
#[derive(Default)]
pub(crate) struct OpenAiInventoryRefresh(Mutex<Weak<InventoryRead>>);

struct InventoryRead {
    workers: Vec<Arc<dyn Worker>>,
    read: OnceCell<ModelsRead>,
}

/// What a read of one worker's model list found.
struct WorkerModelsRead {
    /// The ids read, also those of a worker that keeps no card, as it serves any model.
    found: FxHashSet<String>,
    /// Whether this worker gave all of its cards.
    complete: bool,
}

/// What a read of workers' model lists found.
struct ModelsRead {
    /// Each id read, with the positions in `InventoryRead::workers` of the workers that reported it.
    reporters: FxHashMap<String, Vec<usize>>,
    /// Whether each worker gave all of its cards.
    complete: bool,
}

impl ModelsRead {
    /// Aggregate per-worker reads, in `InventoryRead::workers` order, into a reporter index.
    fn of(reads: Vec<WorkerModelsRead>) -> Self {
        let mut reporters = FxHashMap::<String, Vec<usize>>::default();
        let mut complete = true;
        for (at, worker_read) in reads.into_iter().enumerate() {
            for id in worker_read.found {
                reporters.entry(id).or_default().push(at);
            }
            complete &= worker_read.complete;
        }
        Self {
            reporters,
            complete,
        }
    }
}

fn worker_key(worker: &Arc<dyn Worker>) -> *const () {
    Arc::as_ptr(worker).cast::<()>()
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
            read: OnceCell::new(),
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

    /// Whether `select.model_id` is confirmed in `fleet` by a healthy worker: indexed in the
    /// registry, served by an explicit card passing `select`'s router/filters, or a wildcard in
    /// `fleet` that reported `select.model_id` in `confirmed`. Captures one readiness view of
    /// `router`'s external workers so confirmation and the post-miss comparison read the same
    /// health.
    fn confirms_in_fleet(
        &self,
        fleet: &RoutingSnapshot,
        select: &SelectWorkerRequest<'_>,
        router: &ExternalRouterSpec,
        confirmed: Option<(&InventoryRead, &ModelsRead)>,
    ) -> (bool, Vec<Arc<dyn Worker>>) {
        if self.registry.contains_model(select.model_id) {
            return (true, Vec::new());
        }
        let mut workers = Vec::new();
        let mut external_health = FxHashMap::default();
        for worker in fleet.external_reaching(|provider| router.takes(provider)) {
            let healthy = worker.is_healthy();
            external_health.insert(worker_key(worker), healthy);
            if healthy {
                workers.push(Arc::clone(worker));
            }
        }
        workers.sort_unstable_by_key(worker_key);
        let reporters: FxHashMap<*const (), usize> = confirmed
            .and_then(|(refresh, read)| {
                read.reporters.get(select.model_id).map(|positions| {
                    positions
                        .iter()
                        .filter_map(|&at| {
                            refresh
                                .workers
                                .get(at)
                                .map(|reporter| (worker_key(reporter), at))
                        })
                        .collect()
                })
            })
            .unwrap_or_default();
        let is_confirmed = Self::model_workers_as(fleet, select).any(|(worker, served_as)| {
            let healthy = external_health
                .get(&worker_key(worker))
                .copied()
                .unwrap_or_else(|| worker.is_healthy());
            healthy
                && (served_as.is_carded()
                    || confirmed.is_some_and(|(refresh, _)| {
                        reporters
                            .get(&worker_key(worker))
                            .and_then(|&at| refresh.workers.get(at))
                            .is_some_and(|reporter| Arc::ptr_eq(reporter, worker))
                    }))
        });
        (is_confirmed, workers)
    }

    /// Evaluate [`Self::confirms_in_fleet`] against a settled fleet and readiness view, bounding
    /// rechecks when fleet publications or status transitions keep churning.
    fn confirms_latest(
        &self,
        select: &SelectWorkerRequest<'_>,
        router: &ExternalRouterSpec,
        confirmed: Option<(&InventoryRead, &ModelsRead)>,
    ) -> ConfirmOutcome {
        let mut fleet = self.registry.global_generation();
        for _ in 0..MAX_CONFIRM_RECHECKS {
            let status_before = self.registry.status_revision_before();
            let (is_confirmed, workers) =
                self.confirms_in_fleet(fleet.routing(), select, router, confirmed);
            if is_confirmed {
                return ConfirmOutcome::Confirmed;
            }
            let latest = self.registry.global_generation();
            if Arc::ptr_eq(&latest, &fleet) && self.registry.status_unchanged_since(status_before) {
                return ConfirmOutcome::Missed { workers };
            }
            fleet = latest;
        }
        ConfirmOutcome::Inconclusive
    }

    /// Check the inventory before prewarm. An OpenAI-compatible worker can
    /// route requests before its model cards are known to the gateway.
    pub(crate) async fn discover_openai_model(
        &self,
        model_id: &str,
        inventory: &OpenAiInventoryRefresh,
    ) -> Result<(), Response> {
        let router = smg_external_router::known::OPENAI;
        let select = SelectWorkerRequest {
            model_id,
            router: Some(router),
            ..Default::default()
        };
        let unavailable = || {
            error::service_unavailable(
                "model_inventory_unavailable",
                "Model discovery was incomplete. Retry the request.",
            )
        };
        let mut workers = match self.confirms_latest(&select, &router, None) {
            ConfirmOutcome::Confirmed => return Ok(()),
            ConfirmOutcome::Missed { workers } => workers,
            ConfirmOutcome::Inconclusive => return Err(unavailable()),
        };

        let deadline = Instant::now() + MODEL_REFRESH_TIMEOUT;
        let result = timeout_at(deadline, async {
            // Allow one retry on membership/health changes within the same
            // deadline. Further churn leaves the answer inconclusive.
            for _ in 0..2 {
                let refresh = inventory.current(workers);
                let read = refresh
                    .read
                    .get_or_init(|| async {
                        ModelsRead::of(
                            self.refresh_external_models(&refresh.workers, None, deadline)
                                .await,
                        )
                    })
                    .await;
                // Evaluate wildcard confirmation, carded provider eligibility, and healthy
                // external membership against one settled fleet and readiness view.
                match self.confirms_latest(&select, &router, Some((&refresh, read))) {
                    ConfirmOutcome::Confirmed => return Ok(()),
                    ConfirmOutcome::Inconclusive => return Err(unavailable()),
                    ConfirmOutcome::Missed {
                        workers: current_workers,
                    } => {
                        workers = current_workers;
                        if same_workers(&refresh.workers, &workers) {
                            return if read.complete {
                                Err(error::model_not_found(model_id))
                            } else {
                                Err(unavailable())
                            };
                        }
                    }
                }
            }
            Err(unavailable())
        })
        .await;

        match result {
            Ok(result) => result,
            // Workers can publish their cards before all reads finish.
            Err(_)
                if matches!(
                    self.confirms_latest(&select, &router, None),
                    ConfirmOutcome::Confirmed
                ) =>
            {
                Ok(())
            }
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

    /// The pool selection walks, without its `is_available()` veto, so the
    /// shed verdict always describes exactly what selection saw.
    fn candidate_pool(&self, req: &SelectWorkerRequest<'_>) -> Vec<Arc<dyn Worker>> {
        Self::model_workers(self.registry.global_generation().routing(), req)
            .cloned()
            .collect()
    }

    /// The fleet's workers that serve the request's model and pass its
    /// filters, with each worker's [`ServedAs`] entry from that snapshot.
    fn model_workers_as<'s>(
        fleet: &'s RoutingSnapshot,
        req: &'s SelectWorkerRequest<'s>,
    ) -> impl Iterator<Item = (&'s Arc<dyn Worker>, ServedAs<'s>)> {
        let router = req.router.as_ref().filter(|_| fleet.several_providers());
        fleet
            .serving(req.model_id)
            .filter(move |(_, served_as)| {
                router.is_none_or(|router| served_as.taken_by(|provider| router.takes(provider)))
            })
            .filter(move |(worker, _)| Self::matches_worker_filters(worker, req))
            .filter(move |(worker, _)| {
                !req.require_realtime_capable || worker.is_realtime_capable()
            })
    }

    /// The fleet's workers that serve the request's model and pass its
    /// filters. Where the fleet's workers name several default providers,
    /// only the ones the router takes for the model.
    fn model_workers<'s>(
        fleet: &'s RoutingSnapshot,
        req: &'s SelectWorkerRequest<'s>,
    ) -> impl Iterator<Item = &'s Arc<dyn Worker>> {
        Self::model_workers_as(fleet, req).map(|(worker, _)| worker)
    }

    fn find_best_worker(&self, req: &SelectWorkerRequest<'_>) -> Option<Arc<dyn Worker>> {
        Self::model_workers(self.registry.global_generation().routing(), req)
            .filter(|worker| worker.is_available())
            .min_by_key(|worker| worker.load())
            .cloned()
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
        let candidates = self.candidate_pool(req);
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
        Self::model_workers(self.registry.global_generation().routing(), req)
            .any(|worker| worker.is_healthy())
    }

    fn external_model_workers_of(
        fleet: &RoutingSnapshot,
        router: Option<&ExternalRouterSpec>,
    ) -> Vec<Arc<dyn Worker>> {
        fleet
            .external_reaching(|provider| router.is_none_or(|router| router.takes(provider)))
            .filter(|worker| worker.is_healthy())
            .cloned()
            .collect()
    }

    /// Only include workers whose reached provider the router takes, as the
    /// models listing does, so a caller's key stays within its provider.
    fn external_model_workers(&self, router: Option<&ExternalRouterSpec>) -> Vec<Arc<dyn Worker>> {
        Self::external_model_workers_of(self.registry.global_generation().routing(), router)
    }

    /// Each worker uses its own configured key when the caller sends none.
    /// Each read ends by `deadline`, so a slow worker holds no request past
    /// it, and keeps what it read by then.
    async fn refresh_external_models(
        &self,
        external_workers: &[Arc<dyn Worker>],
        headers: Option<&HeaderMap>,
        deadline: Instant,
    ) -> Vec<WorkerModelsRead> {
        if external_workers.is_empty() {
            return Vec::new();
        }
        tracing::debug!(
            "Refreshing models for {} external workers",
            external_workers.len()
        );
        join_all(external_workers.iter().map(|worker| {
            refresh_worker_models(self.registry, worker, headers, sleep_until(deadline))
        }))
        .await
    }
}

/// Refresh a single worker's model list from its `/v1/models` pages.
///
/// The caller's key is read and sent as the worker's URL's provider takes it
/// (e.g. Anthropic's `x-api-key`), else the worker's own key is sent. A page
/// with `has_more` is followed from its `last_id`. Where a later page cannot
/// be read, or `until` ends the read first, the cards read are only added, as
/// the unread page may hold any card the worker has.
async fn refresh_worker_models(
    registry: &WorkerRegistry,
    worker: &Arc<dyn Worker>,
    headers: Option<&HeaderMap>,
    until: impl Future<Output = ()>,
) -> WorkerModelsRead {
    let mut until = std::pin::pin!(until);
    let Ok(client) = try_http_client(worker.as_ref()) else {
        return WorkerModelsRead {
            found: FxHashSet::default(),
            complete: false,
        };
    };
    let url = worker.endpoint_url("/v1/models");
    let auth = ApiProvider::from_url(&url).extract_auth_header(headers, worker.api_key());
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
        let mut page_req = client.get(&asked);
        if let Some(auth) = &auth {
            page_req = apply_provider_headers(page_req, &url, Some(auth));
        }
        let page = tokio::select! {
            page = read_models_page(page_req, &url) => page,
            () = until.as_mut() => {
                tracing::debug!(
                    "Model refresh of {} reached its deadline",
                    Endpoint::redacted_str(&url)
                );
                break false;
            }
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
        if page.get("has_more").and_then(serde_json::Value::as_bool) != Some(true) {
            break true;
        }
        match page.get("last_id").and_then(serde_json::Value::as_str) {
            Some(last_id) if cursors.insert(last_id.to_owned()) => {
                after_id = Some(last_id.to_owned());
            }
            _ => {
                tracing::debug!(
                    "Model refresh found no new page cursor from {}",
                    Endpoint::redacted_str(&url)
                );
                break false;
            }
        }
    };
    let read = WorkerModelsRead {
        found,
        complete: read_every_page && parsed_every_card,
    };
    if model_cards.is_empty() {
        return read;
    }
    tracing::info!(
        "Model refresh: found {} models from {}",
        model_cards.len(),
        Endpoint::redacted_str(&url)
    );
    if read_every_page {
        registry.refresh_models(worker, model_cards);
    } else {
        registry.add_models(worker, model_cards);
    }
    read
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
    use openai_protocol::{
        model_card::ModelCard,
        worker::{WorkerSpec, WorkerStatus},
    };
    use smg_external_router::known;
    use smg_worker::{
        identity::basic::{RuntimeType, WorkerType},
        test_support::no_health_check,
    };

    use super::*;
    use crate::routers::{
        common::snapshot::WorkerRegistryExt, grpc::backend_client::BasicWorkerBuilder,
    };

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
    async fn a_router_takes_a_worker_by_its_cards_provider_whatever_other_workers_status() {
        // The proxy names Anthropic on its card only, as the gateway picks
        // the model's router by; the OpenAI worker makes the fleet mixed.
        let registry = WorkerRegistry::new();
        let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": "http://127.0.0.1:18092",
            "runtime_type": "external",
            "models": [{"id": "claude-x", "provider": "anthropic"}],
        }))
        .expect("worker spec");
        let proxy = BasicWorkerBuilder::from_spec(spec).health_config(no_health_check());
        registry.register_or_replace(Arc::new(proxy.build()));
        let openai = provider_worker("http://127.0.0.1:18093", "openai", "gpt-4o");
        registry.register_or_replace(Arc::clone(&openai));

        for status in [WorkerStatus::Ready, WorkerStatus::NotReady] {
            openai.set_status(status);
            let picked = WorkerSelector::new(&registry)
                .select_worker(&SelectWorkerRequest {
                    model_id: "claude-x",
                    router: Some(known::ANTHROPIC),
                    ..Default::default()
                })
                .await
                .expect("the Anthropic router takes the proxy");
            assert_eq!(picked.url(), "http://127.0.0.1:18092", "{status:?}");
        }
    }

    /// A worker naming no provider is taken by the fallback router and, if
    /// external, by its URL's provider's router, whatever the other workers'
    /// status.
    #[tokio::test]
    async fn a_router_takes_an_unnamed_worker_by_its_url_whatever_other_workers_status() {
        use RuntimeType::{External, Sglang};
        use WorkerStatus::{NotReady, Ready};

        for (runtime, router, status, taken) in [
            (External, known::ANTHROPIC, Ready, true),
            (External, known::ANTHROPIC, NotReady, true),
            (External, known::OPENAI, Ready, true),
            (External, known::OPENAI, NotReady, true),
            (External, known::GEMINI, Ready, false),
            (External, known::GEMINI, NotReady, false),
            (Sglang, known::ANTHROPIC, Ready, false),
            (Sglang, known::OPENAI, Ready, true),
            (Sglang, known::GEMINI, Ready, false),
        ] {
            let registry = WorkerRegistry::new();
            let unnamed = BasicWorkerBuilder::new("https://api.anthropic.com")
                .runtime_type(runtime)
                .health_config(no_health_check());
            registry.register_or_replace(Arc::new(unnamed.build()));
            let openai = provider_worker("http://127.0.0.1:18094", "openai", "gpt-4o");
            registry.register_or_replace(Arc::clone(&openai));
            openai.set_status(status);
            let picked = WorkerSelector::new(&registry)
                .select_worker(&SelectWorkerRequest {
                    model_id: "claude-x",
                    router: Some(router),
                    ..Default::default()
                })
                .await
                .ok();
            let picked = picked.as_ref().map(|worker| worker.url());
            let wanted = taken.then_some("https://api.anthropic.com");
            assert_eq!(
                picked, wanted,
                "{runtime:?} {} {status:?}",
                router.router_id
            );
        }
    }

    /// A miss refreshes the external workers whose reached provider the
    /// router takes, an unnamed one by its URL's, so a caller's key stays
    /// within its provider.
    #[tokio::test]
    async fn a_miss_refreshes_the_workers_that_reach_the_routers_provider() {
        let registry = WorkerRegistry::new();
        for url in ["https://api.anthropic.com", "http://127.0.0.1:18095"] {
            let unnamed = BasicWorkerBuilder::new(url)
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check());
            registry.register_or_replace(Arc::new(unnamed.build()));
        }
        registry.register_or_replace(provider_worker(
            "http://127.0.0.1:18096",
            "openai",
            "gpt-4o",
        ));

        for (router, wanted) in [
            (
                known::OPENAI,
                &["http://127.0.0.1:18095", "http://127.0.0.1:18096"][..],
            ),
            (known::ANTHROPIC, &["https://api.anthropic.com"][..]),
            (known::GEMINI, &[][..]),
        ] {
            let selector = WorkerSelector::new(&registry);
            let mut refreshed: Vec<_> = selector
                .external_model_workers(Some(&router))
                .iter()
                .map(|worker| worker.url().to_owned())
                .collect();
            refreshed.sort();
            assert_eq!(refreshed, wanted, "{}", router.router_id);
        }
    }

    /// The worker names no provider and sits at Anthropic's URL; the OpenAI router still takes it
    /// while it is ready.
    #[tokio::test]
    async fn prewarm_accepts_a_cached_model_where_selection_takes_its_worker() {
        for (runtime, status) in [
            (RuntimeType::External, WorkerStatus::Ready),
            (RuntimeType::External, WorkerStatus::NotReady),
            (RuntimeType::Sglang, WorkerStatus::Ready),
            (RuntimeType::Sglang, WorkerStatus::NotReady),
        ] {
            let registry = WorkerRegistry::new();
            let unnamed: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("https://api.anthropic.com")
                    .runtime_type(runtime)
                    .health_config(no_health_check())
                    .build(),
            );
            registry.register_or_replace(Arc::clone(&unnamed));
            registry.register_or_replace(provider_worker(
                "http://127.0.0.1:18097",
                "openai",
                "gpt-4o",
            ));
            assert!(registry.refresh_models(&unnamed, vec![ModelCard::new("claude-x")]));
            unnamed.set_status(status);

            let selector = WorkerSelector::new(&registry);
            let picked = selector
                .select_worker(&SelectWorkerRequest {
                    model_id: "claude-x",
                    router: Some(known::OPENAI),
                    ..Default::default()
                })
                .await;
            let prewarmed = selector
                .discover_openai_model("claude-x", &OpenAiInventoryRefresh::default())
                .await;
            let taken = status == WorkerStatus::Ready;
            assert_eq!(
                (picked.is_ok(), prewarmed.is_ok()),
                (taken, taken),
                "{runtime:?} {status:?}"
            );
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum SecondPage {
        Read,
        Fails,
        Stalls,
        /// Fails after the caller passes the barrier twice.
        FailsWhenReleased,
    }

    /// An upstream serving `/anthropic/v1/models` in two pages, `claude-a` then `claude-b`, the
    /// second as `second` says; it records the `x-api-key` of each read. Asked for a second page
    /// that stalls or is released, it waits at the returned barrier.
    #[expect(clippy::disallowed_methods, reason = "test infrastructure")]
    async fn two_page_provider(
        second_page: SecondPage,
    ) -> (String, Arc<Mutex<Vec<String>>>, Arc<tokio::sync::Barrier>) {
        use axum::{
            http::{StatusCode, Uri},
            response::IntoResponse,
        };

        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_by_app = Arc::clone(&seen);
        let second_asked = Arc::new(tokio::sync::Barrier::new(2));
        let second_asked_by_app = Arc::clone(&second_asked);
        let app = axum::Router::new().route(
            "/anthropic/v1/models",
            axum::routing::get(move |uri: Uri, headers: HeaderMap| {
                let seen = Arc::clone(&seen_by_app);
                let second_asked = Arc::clone(&second_asked_by_app);
                async move {
                    let key = headers.get("x-api-key").and_then(|key| key.to_str().ok());
                    seen.lock().push(key.unwrap_or_default().to_owned());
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
                        "data": [{"id": id}], "has_more": has_more, "first_id": id, "last_id": id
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
        (format!("http://{addr}/anthropic"), seen, second_asked)
    }

    /// The model is on the second page; each page read carries the caller's `x-api-key`.
    #[tokio::test]
    async fn a_miss_reads_every_page_with_the_callers_key_for_the_workers_provider() {
        let (url, seen, _) = two_page_provider(SecondPage::Read).await;
        let registry = WorkerRegistry::new();
        registry.register_or_replace(provider_worker(&url, "anthropic", "claude-old"));
        let mut headers = HeaderMap::new();
        headers.insert("x-api-key", HeaderValue::from_static("the-callers-key"));

        let picked = WorkerSelector::new(&registry)
            .select_worker(&SelectWorkerRequest {
                model_id: "claude-b",
                headers: Some(&headers),
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await;
        assert!(picked.is_ok(), "the second page's model is found");
        assert_eq!(*seen.lock(), ["the-callers-key", "the-callers-key"]);
    }

    /// The next page is asked for after the worker URL's own query. A page that fails keeps the
    /// worker's cards beside those read.
    #[tokio::test]
    async fn a_paged_refresh_keeps_the_worker_query_and_the_cards_an_unread_page_may_hold() {
        for (query, second_fails, asked, cards) in [
            ("", false, "claude-b", ["claude-a", "claude-b"]),
            ("?region=west", false, "claude-b", ["claude-a", "claude-b"]),
            ("", true, "claude-a", ["claude-a", "claude-old"]),
        ] {
            let second_page = if second_fails {
                SecondPage::Fails
            } else {
                SecondPage::Read
            };
            let (url, _, _) = two_page_provider(second_page).await;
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
            assert_eq!(
                (picked.is_ok(), held),
                (true, cards.map(str::to_owned).to_vec()),
                "query {query:?}, second page fails: {second_fails}"
            );
        }
    }

    /// A read of every page replaces the worker's cards. A read a failed or stalled page ends
    /// only adds the cards of ids the worker holds none of, and a worker holding no card serves
    /// any model still.
    #[tokio::test]
    async fn a_refresh_that_reads_part_of_the_pages_adds_cards_and_removes_none() {
        use SecondPage::{Fails, Read, Stalls};

        let held = || ModelCard::new("claude-a").with_alias("x");
        let old = || ModelCard::new("claude-old");
        let none = Vec::<&str>::new;
        for (second_page, holds, wanted) in [
            (
                Read,
                vec![held()],
                vec![("claude-a", none()), ("claude-b", none())],
            ),
            (Fails, vec![held()], vec![("claude-a", vec!["x"])]),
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
            let (url, _, second_asked) = two_page_provider(second_page).await;
            let registry = WorkerRegistry::new();
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&url)
                    .runtime_type(RuntimeType::External)
                    .models(holds.clone())
                    .health_config(no_health_check())
                    .build(),
            );
            registry.register_or_replace(Arc::clone(&worker));
            // The deadline passes once the stalled page is asked for, and never otherwise.
            let until = async {
                if second_page == Stalls {
                    second_asked.wait().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };

            let read = refresh_worker_models(&registry, &worker, None, until).await;
            let mut found: Vec<&str> = read.found.iter().map(String::as_str).collect();
            found.sort_unstable();
            let wanted_found: &[&str] = match second_page {
                Read => &["claude-a", "claude-b"],
                Fails | Stalls | SecondPage::FailsWhenReleased => &["claude-a"],
            };
            assert_eq!(found, wanted_found, "{second_page:?}");
            assert_eq!(
                worker.supports_model("claude-z"),
                holds.is_empty(),
                "{holds:?}"
            );
            let cards = worker.models();
            let cards: Vec<(&str, Vec<&str>)> = cards
                .iter()
                .map(|card| {
                    (
                        card.id.as_str(),
                        card.aliases.iter().map(String::as_str).collect(),
                    )
                })
                .collect();
            assert_eq!(
                (read.complete, cards),
                (second_page == Read, wanted),
                "holds {holds:?}, second page: {second_page:?}"
            );
        }
    }

    /// Prewarm takes a model the first page lists from a worker that serves any model and whose
    /// second page fails, and the worker serves any model still.
    #[tokio::test]
    async fn prewarm_takes_a_model_a_partial_read_found_on_a_worker_serving_any_model() {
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

        let found = selector
            .discover_openai_model("claude-a", &OpenAiInventoryRefresh::default())
            .await;
        let unread = selector
            .discover_openai_model("claude-b", &OpenAiInventoryRefresh::default())
            .await;
        assert_eq!(
            (found.is_ok(), unread.map_err(|response| response.status())),
            (true, Err(StatusCode::SERVICE_UNAVAILABLE))
        );
        assert!(worker.supports_model("claude-b"));
    }

    /// Prewarm takes no model from the partial read of a worker removed before the read ends.
    #[tokio::test]
    async fn prewarm_takes_no_model_from_the_read_of_a_removed_worker() {
        use axum::http::StatusCode;

        let (url, _, second_asked) = two_page_provider(SecondPage::FailsWhenReleased).await;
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
        .expect("discovery must reach page two within timeout");
        assert_eq!(
            found.map_err(|response| response.status()),
            Err(StatusCode::NOT_FOUND)
        );
    }

    /// Prewarm must still confirm a model reported by a healthy wildcard when a concurrent
    /// refresh has written live cards onto that handle before publishing the new fleet snapshot.
    #[tokio::test]
    async fn prewarm_accepts_a_wildcard_model_when_live_cards_arrive_before_fleet_publish() {
        let (url, _, second_asked) = two_page_provider(SecondPage::FailsWhenReleased).await;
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
                    // Simulate the window between `worker.set_models` and `publish_global`.
                    worker.set_models(vec![ModelCard::new("claude-a")]);
                    second_asked.wait().await;
                }
            )
        })
        .await
        .expect("discovery must reach page two within timeout");
        assert!(
            found.is_ok(),
            "wildcard confirmation and carded eligibility must use one fleet snapshot: {:?}",
            found.err().map(|r| r.status())
        );
    }

    /// When a wildcard reporter is demoted and removed while a peer refreshes to serve the model
    /// between capturing the fleet snapshot and checking confirmation, prewarm must recheck the
    /// latest fleet rather than returning 503.
    #[tokio::test]
    async fn prewarm_rechecks_latest_fleet_when_wildcard_demotes_and_peer_refreshes() {
        use std::{
            any::Any,
            sync::{
                atomic::{AtomicBool, Ordering},
                Mutex as StdMutex,
            },
        };

        use async_trait::async_trait;
        use axum::{
            http::{StatusCode, Uri},
            response::IntoResponse,
            routing::get,
            Json, Router,
        };
        use smg_worker::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{BasicWorker, ConnectionMode, WorkerMetadata},
                error::WorkerResult,
            },
        };

        type ProviderHook = Arc<StdMutex<Option<Box<dyn FnOnce() + Send>>>>;

        struct HookedProviderWorker {
            inner: BasicWorker,
            on_provider: ProviderHook,
        }

        impl std::fmt::Debug for HookedProviderWorker {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("HookedProviderWorker")
                    .field("inner", &self.inner)
                    .finish()
            }
        }

        #[async_trait]
        impl Worker for HookedProviderWorker {
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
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
            fn routing_key_inflight(&self, key: &str) -> usize {
                self.inner.routing_key_inflight(key)
            }
            fn increment_routing_key_load(&self, key: &str) {
                self.inner.increment_routing_key_load(key);
            }
            fn decrement_routing_key_load(&self, key: &str) {
                self.inner.decrement_routing_key_load(key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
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
            fn default_provider(&self) -> Option<&ProviderType> {
                let hook = self.on_provider.lock().expect("hook lock").take();
                if let Some(hook) = hook {
                    hook();
                }
                self.inner.default_provider()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.inner.engine_connection().await
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let on_provider: ProviderHook = Arc::new(StdMutex::new(None));
        let hook_fired = Arc::new(AtomicBool::new(false));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url_a = format!("http://{addr}/a");
        let url_b = format!("http://{addr}/b");

        let worker_a: Arc<dyn Worker> = Arc::new(HookedProviderWorker {
            inner: BasicWorkerBuilder::new(&url_a)
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
            on_provider: Arc::clone(&on_provider),
        });
        let worker_b = provider_worker(&url_b, "openai", "gpt-b");
        registry.register_or_replace(Arc::clone(&worker_a));
        registry.register_or_replace(Arc::clone(&worker_b));

        let app = Router::new()
            .route(
                "/a/v1/models",
                get({
                    let registry = Arc::clone(&registry);
                    let on_provider = Arc::clone(&on_provider);
                    let hook_fired = Arc::clone(&hook_fired);
                    let worker_b = Arc::clone(&worker_b);
                    let url_a = url_a.clone();
                    move |uri: Uri| {
                        let registry = Arc::clone(&registry);
                        let on_provider = Arc::clone(&on_provider);
                        let hook_fired = Arc::clone(&hook_fired);
                        let worker_b = Arc::clone(&worker_b);
                        let url_a = url_a.clone();
                        async move {
                            let second = uri
                                .query()
                                .is_some_and(|q| q.split('&').any(|p| p == "after_id=claude-a"));
                            if second {
                                // Arm the hook right before page 2 fails so it runs inside
                                // `confirms_in_fleet` on the post-refresh fleet snapshot.
                                *on_provider.lock().expect("lock") = Some(Box::new(move || {
                                    assert!(registry.refresh_models(
                                        &worker_b,
                                        vec![ModelCard::new("claude-a")]
                                    ));
                                    assert!(registry.remove_by_url(&url_a).is_some());
                                    hook_fired.store(true, Ordering::SeqCst);
                                }));
                                return StatusCode::SERVICE_UNAVAILABLE.into_response();
                            }
                            Json(serde_json::json!({
                                "data": [{"id": "claude-a"}],
                                "has_more": true,
                                "first_id": "claude-a",
                                "last_id": "claude-a",
                            }))
                            .into_response()
                        }
                    }
                }),
            )
            .route(
                "/b/v1/models",
                get(|| async { Json(serde_json::json!({"data": []})) }),
            );
        #[expect(clippy::disallowed_methods, reason = "test server")]
        let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

        let selector = WorkerSelector::new(&registry);
        let inventory = OpenAiInventoryRefresh::default();
        let found = selector.discover_openai_model("claude-a", &inventory).await;
        server.abort();

        assert!(
            hook_fired.load(Ordering::SeqCst),
            "hook must fire during post-refresh confirms_in_fleet"
        );
        assert!(
            found.is_ok(),
            "prewarm must recheck latest fleet after demotion + peer refresh: {:?}",
            found.err().map(|r| r.status())
        );
    }

    /// Unrelated OpenAI workers joining during a partial wildcard read must not turn a confirmed
    /// model into a 503 while the reporting wildcard stays healthy and registered.
    #[tokio::test]
    async fn prewarm_accepts_a_confirmed_wildcard_model_despite_unrelated_worker_churn() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{
            http::{StatusCode, Uri},
            response::IntoResponse,
            routing::get,
            Json, Router,
        };

        let registry = Arc::new(WorkerRegistry::new());
        let peers = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("address");
        let app = Router::new()
            .route(
                "/anthropic/v1/models",
                get({
                    let registry = Arc::clone(&registry);
                    let peers = Arc::clone(&peers);
                    move |uri: Uri| {
                        let registry = Arc::clone(&registry);
                        let peers = Arc::clone(&peers);
                        async move {
                            let second = uri
                                .query()
                                .is_some_and(|q| q.split('&').any(|p| p == "after_id=claude-a"));
                            if second {
                                let n = peers.fetch_add(1, Ordering::Relaxed) + 1;
                                registry.register_or_replace(provider_worker(
                                    &format!("http://{addr}/peer-{n}"),
                                    "openai",
                                    &format!("peer-model-{n}"),
                                ));
                                return StatusCode::SERVICE_UNAVAILABLE.into_response();
                            }
                            Json(serde_json::json!({
                                "data": [{"id": "claude-a"}],
                                "has_more": true,
                                "first_id": "claude-a",
                                "last_id": "claude-a",
                            }))
                            .into_response()
                        }
                    }
                }),
            )
            .route(
                "/{peer}/v1/models",
                get(|| async { Json(serde_json::json!({"data": []})) }),
            );
        #[expect(clippy::disallowed_methods, reason = "test infrastructure")]
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let wildcard: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}/anthropic"))
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
        );
        registry.register_or_replace(Arc::clone(&wildcard));

        let selector = WorkerSelector::new(&registry);
        let found = selector
            .discover_openai_model("claude-a", &OpenAiInventoryRefresh::default())
            .await;
        assert!(found.is_ok(), "confirmed by healthy wildcard despite churn");
        assert_eq!(peers.load(Ordering::Relaxed), 1);
        assert!(wildcard.supports_model("claude-z"));

        let unread = selector
            .discover_openai_model("claude-b", &OpenAiInventoryRefresh::default())
            .await;
        assert_eq!(
            unread.map_err(|response| response.status()),
            Err(StatusCode::SERVICE_UNAVAILABLE)
        );
        server.abort();
    }

    /// Prewarm must not confirm a model from a read when a concurrent refresh has replaced that
    /// reporter's cards with a set that no longer serves the model.
    #[tokio::test]
    async fn prewarm_rejects_a_model_a_concurrent_refresh_dropped_from_its_reporter() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::{http::StatusCode, routing::get, Json, Router};

        let registry = Arc::new(WorkerRegistry::new());
        let a_calls = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("address");
        let worker_a: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}/a"))
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
        );
        let worker_b: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://{addr}/b"))
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
        );
        registry.register_or_replace(Arc::clone(&worker_a));
        registry.register_or_replace(Arc::clone(&worker_b));

        let app = Router::new()
            .route(
                "/a/v1/models",
                get({
                    let a_calls = Arc::clone(&a_calls);
                    move || {
                        let a_calls = Arc::clone(&a_calls);
                        async move {
                            let id = if a_calls.fetch_add(1, Ordering::Relaxed) == 0 {
                                "model-a"
                            } else {
                                "model-b"
                            };
                            Json(serde_json::json!({"data": [{"id": id}]}))
                        }
                    }
                }),
            )
            .route(
                "/b/v1/models",
                get({
                    let registry = Arc::clone(&registry);
                    let worker_a = Arc::clone(&worker_a);
                    let worker_b_url = worker_b.url().to_owned();
                    move || {
                        let registry = Arc::clone(&registry);
                        let worker_a = Arc::clone(&worker_a);
                        let worker_b_url = worker_b_url.clone();
                        async move {
                            while worker_a.models().is_empty() {
                                tokio::task::yield_now().await;
                            }
                            assert!(
                                registry.refresh_models(&worker_a, vec![ModelCard::new("model-b")])
                            );
                            assert!(registry.remove_by_url(&worker_b_url).is_some());
                            Json(serde_json::json!({"data": []}))
                        }
                    }
                }),
            );
        #[expect(clippy::disallowed_methods, reason = "test infrastructure")]
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let found = WorkerSelector::new(&registry)
            .discover_openai_model("model-a", &OpenAiInventoryRefresh::default())
            .await;
        assert_eq!(
            found.map_err(|response| response.status()),
            Err(StatusCode::NOT_FOUND)
        );
        assert_eq!(a_calls.load(Ordering::Relaxed), 2);
        server.abort();
    }

    /// Confirmation evaluates both wildcard reporters and carded provider eligibility against the
    /// same fleet snapshot: a healthy wildcard reporter counts even if live cards were written
    /// before fleet publication, while carded workers must match the model and router provider.
    #[test]
    fn a_listing_counts_only_for_a_current_wildcard_reporter() {
        let other: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://other.invalid")
                .runtime_type(RuntimeType::External)
                .models(vec![ModelCard::new("other")])
                .health_config(no_health_check())
                .build(),
        );
        for (case, spec_cards, refreshed_cards, live_after_publish, present, healthy, counts) in [
            ("healthy wildcard", vec![], None, None, true, true, true),
            (
                "wildcard with unpublished live cards",
                vec![],
                None,
                Some(vec![ModelCard::new("a")]),
                true,
                true,
                true,
            ),
            (
                "carded matching openai",
                vec![ModelCard::new("init")],
                Some(vec![ModelCard::new("a")]),
                None,
                true,
                true,
                true,
            ),
            (
                "carded different model",
                vec![ModelCard::new("b")],
                None,
                None,
                true,
                true,
                false,
            ),
            (
                "carded other provider",
                vec![ModelCard::new("claude-a")
                    .with_alias("a")
                    .with_provider(ProviderType::Anthropic)],
                None,
                None,
                true,
                true,
                false,
            ),
            ("removed wildcard", vec![], None, None, false, true, false),
            ("unhealthy wildcard", vec![], None, None, true, false, false),
        ] {
            let registry = WorkerRegistry::new();
            registry.register_or_replace(Arc::clone(&other));
            // Second provider enables per-router filtering for the carded other-provider row.
            registry.register_or_replace(provider_worker(
                "https://anthropic-peer.invalid",
                "anthropic",
                "claude-peer",
            ));
            let reporter: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("https://reporter.invalid")
                    .runtime_type(RuntimeType::External)
                    .models(spec_cards)
                    .health_config(no_health_check())
                    .build(),
            );
            if present {
                registry.register_or_replace(Arc::clone(&reporter));
                if let Some(cards) = refreshed_cards {
                    assert!(registry.refresh_models(&reporter, cards));
                }
            }
            // Drop any alias index entry for `a` so every row exercises the fleet snapshot check
            // rather than `registry.contains_model("a")`.
            registry.register_or_replace(provider_worker("https://shadow.invalid", "openai", "a"));
            assert!(registry.remove_by_url("https://shadow.invalid").is_some());
            assert!(!registry.contains_model("a"), "{case}");
            if !healthy {
                reporter.set_status(WorkerStatus::NotReady);
            }
            let fleet = registry.global_generation();
            if let Some(live_cards) = live_after_publish {
                reporter.set_models(live_cards);
            }
            // Put the reporter at position 1 (after an unrelated carded worker) so position
            // mapping and `InventoryRead::workers` vs `fleet` are both exercised.
            let refresh = InventoryRead {
                workers: vec![Arc::clone(&other), Arc::clone(&reporter)],
                read: OnceCell::new(),
            };
            let read = ModelsRead::of(vec![
                WorkerModelsRead {
                    found: FxHashSet::default(),
                    complete: true,
                },
                WorkerModelsRead {
                    found: ["a".to_owned()].into_iter().collect(),
                    complete: false,
                },
            ]);
            let select = SelectWorkerRequest {
                model_id: "a",
                router: Some(known::OPENAI),
                ..Default::default()
            };
            assert_eq!(
                WorkerSelector::new(&registry)
                    .confirms_in_fleet(
                        fleet.routing(),
                        &select,
                        &known::OPENAI,
                        Some((&refresh, &read))
                    )
                    .0,
                counts,
                "{case}"
            );
        }
    }

    /// Prewarm must not confirm a model listed by an OpenAI-scope proxy whose registration card
    /// marks that model for another provider, which OpenAI selection rejects.
    #[tokio::test]
    async fn prewarm_rejects_a_listed_model_whose_registration_card_names_another_provider() {
        use axum::{http::StatusCode, routing::get, Json, Router};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("address");
        let app = Router::new().route(
            "/v1/models",
            get(|| async { Json(serde_json::json!({"data": [{"id": "x"}]})) }),
        );
        #[expect(clippy::disallowed_methods, reason = "test infrastructure")]
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let registry = WorkerRegistry::new();
        let proxy_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
            "url": format!("http://{addr}"),
            "runtime_type": "external",
            "provider": "openai",
            "models": [{"id": "claude-x", "provider": "anthropic", "aliases": ["x"]}],
        }))
        .expect("proxy spec");
        registry.register_or_replace(Arc::new(
            BasicWorkerBuilder::from_spec(proxy_spec)
                .health_config(no_health_check())
                .build(),
        ));
        // Second provider enables per-router filtering; registering and removing canonical `x`
        // leaves alias `x` unindexed, as in `an_alias_a_removed_model_shadowed_answers_no_card`.
        registry.register_or_replace(provider_worker(
            "http://127.0.0.1:18099",
            "anthropic",
            "claude-other",
        ));
        registry.register_or_replace(provider_worker("http://127.0.0.1:18100", "openai", "x"));
        assert!(registry.remove_by_url("http://127.0.0.1:18100").is_some());

        let selector = WorkerSelector::new(&registry);
        let prewarmed = selector
            .discover_openai_model("x", &OpenAiInventoryRefresh::default())
            .await;
        let selected = selector
            .select_worker(&SelectWorkerRequest {
                model_id: "x",
                router: Some(known::OPENAI),
                ..Default::default()
            })
            .await;
        assert_eq!(
            prewarmed.map_err(|response| response.status()),
            Err(StatusCode::NOT_FOUND)
        );
        assert!(
            selected.is_err(),
            "OpenAI selection rejects Anthropic card x"
        );
        server.abort();
    }

    /// What one pick reads of the workers does not grow with the fleet.
    #[tokio::test]
    async fn a_pick_reads_the_models_workers_not_the_fleet() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::routers::common::snapshot::test_support::counted;

        async fn reads_of_one_pick(fleet: u16) -> usize {
            let registry = WorkerRegistry::new();
            let reads = Arc::new(AtomicUsize::new(0));
            let served = 20000 + fleet / 2;
            for port in 20000..20000 + fleet {
                let model = if port == served {
                    "gpt-x".to_owned()
                } else {
                    format!("other-{port}")
                };
                let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
                    "url": format!("http://127.0.0.1:{port}"),
                    "runtime_type": "external",
                    "provider": "openai",
                    "models": [{"id": model}],
                }))
                .expect("worker spec");
                let inner = BasicWorkerBuilder::from_spec(spec)
                    .health_config(no_health_check())
                    .build();
                registry
                    .register(counted(inner, Arc::clone(&reads)))
                    .expect("register");
            }
            reads.store(0, Ordering::Relaxed);
            let picked = WorkerSelector::new(&registry)
                .select_worker(&SelectWorkerRequest {
                    model_id: "gpt-x",
                    router: Some(known::OPENAI),
                    ..Default::default()
                })
                .await
                .expect("the gpt-x worker");
            assert_eq!(picked.url(), format!("http://127.0.0.1:{served}"));
            reads.load(Ordering::Relaxed)
        }

        assert_eq!(reads_of_one_pick(512).await, reads_of_one_pick(8).await);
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
            refresh_worker_models(&registry, &slashed, None, std::future::pending())
                .await
                .complete,
            "the refresh reads the stub's one model"
        );
        // The cards go through the registry: a snapshot is published for
        // them, and none when the same cards come again.
        let after = published();
        assert!(!Arc::ptr_eq(&before, &after));
        assert!(
            refresh_worker_models(&registry, &slashed, None, std::future::pending())
                .await
                .complete
        );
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

        let refreshed = refresh_worker_models(
            &WorkerRegistry::new(),
            &queried,
            None,
            std::future::pending(),
        )
        .await;
        server.abort();

        assert!(!refreshed.complete);
        assert!(logs.contain(&format!(
            "Failed to parse models response from http://127.0.0.1:{port}/v1/models: "
        )));
        assert!(!logs.contain("s3cret"));
    }

    /// Unrelated fleet churn during confirmation must stop after the bounded recheck budget and
    /// return 503 (`model_inventory_unavailable`) rather than spinning without bound.
    #[tokio::test]
    async fn prewarm_bounds_fleet_recheck_churn_and_returns_unavailable() {
        use std::{
            any::Any,
            sync::{
                atomic::{AtomicUsize, Ordering},
                Mutex as StdMutex,
            },
        };

        use async_trait::async_trait;
        use smg_worker::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{BasicWorker, ConnectionMode, WorkerMetadata},
                error::WorkerResult,
            },
        };

        struct ChurningWorker {
            inner: BasicWorker,
            registry: Arc<WorkerRegistry>,
            checks: Arc<AtomicUsize>,
            limit: usize,
            active: Arc<StdMutex<bool>>,
        }

        impl std::fmt::Debug for ChurningWorker {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("ChurningWorker")
                    .field("inner", &self.inner)
                    .finish()
            }
        }

        #[async_trait]
        impl Worker for ChurningWorker {
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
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
                let status = self.inner.status();
                if *self.active.lock().expect("active lock") {
                    let count = self.checks.fetch_add(1, Ordering::SeqCst);
                    if count < self.limit {
                        self.registry.register_or_replace(provider_worker(
                            "http://churn.invalid:8000",
                            "anthropic",
                            "claude-churn",
                        ));
                    }
                }
                status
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
            fn routing_key_inflight(&self, key: &str) -> usize {
                self.inner.routing_key_inflight(key)
            }
            fn increment_routing_key_load(&self, key: &str) {
                self.inner.increment_routing_key_load(key);
            }
            fn decrement_routing_key_load(&self, key: &str) {
                self.inner.decrement_routing_key_load(key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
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
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.inner.engine_connection().await
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let checks = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(StdMutex::new(false));
        let worker: Arc<dyn Worker> = Arc::new(ChurningWorker {
            inner: BasicWorkerBuilder::new("http://127.0.0.1:1")
                .runtime_type(RuntimeType::External)
                .health_config(no_health_check())
                .build(),
            registry: Arc::clone(&registry),
            checks: Arc::clone(&checks),
            limit: 32,
            active: Arc::clone(&active),
        });
        registry.register_or_replace(worker);
        *active.lock().expect("active lock") = true;

        let selector = WorkerSelector::new(&registry);
        let inventory = OpenAiInventoryRefresh::default();
        let err = selector
            .discover_openai_model("missing-model", &inventory)
            .await
            .expect_err("churning fleet must return unavailable");
        assert_eq!(
            err.status(),
            http::StatusCode::SERVICE_UNAVAILABLE,
            "exhausting confirmation rechecks must return 503"
        );
        let seen = checks.load(Ordering::SeqCst);
        assert!(
            seen <= 16,
            "confirmation rechecks must be bounded instead of spinning all 32 churns (saw {seen})"
        );
    }

    /// When two carded workers holding an unindexed model swap readiness via `transition_status`
    /// between visits inside `confirms_in_fleet`, prewarm must not return 404.
    #[tokio::test]
    async fn prewarm_recovers_from_health_only_handoff_between_carded_workers() {
        use std::{
            any::Any,
            sync::{
                atomic::{AtomicBool, Ordering},
                Mutex as StdMutex,
            },
        };

        use async_trait::async_trait;
        use axum::{routing::get, Json, Router};
        use smg_worker::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{BasicWorker, ConnectionMode, WorkerMetadata},
                error::WorkerResult,
            },
        };

        type StatusHook = Arc<StdMutex<Option<Box<dyn FnOnce() + Send>>>>;

        struct HookedStatusWorker {
            inner: BasicWorker,
            on_status: StatusHook,
        }

        impl std::fmt::Debug for HookedStatusWorker {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("HookedStatusWorker")
                    .field("inner", &self.inner)
                    .finish()
            }
        }

        #[async_trait]
        impl Worker for HookedStatusWorker {
            fn metadata(&self) -> &WorkerMetadata {
                self.inner.metadata()
            }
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
                let status = self.inner.status();
                let hook = self.on_status.lock().expect("status hook lock").take();
                if let Some(hook) = hook {
                    hook();
                }
                status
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
            fn routing_key_inflight(&self, key: &str) -> usize {
                self.inner.routing_key_inflight(key)
            }
            fn increment_routing_key_load(&self, key: &str) {
                self.inner.increment_routing_key_load(key);
            }
            fn decrement_routing_key_load(&self, key: &str) {
                self.inner.decrement_routing_key_load(key);
            }
            fn processed_requests(&self) -> usize {
                self.inner.processed_requests()
            }
            fn increment_processed(&self) {
                self.inner.increment_processed();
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
            fn models(&self) -> Vec<ModelCard> {
                self.inner.models()
            }
            fn models_generation(&self) -> u64 {
                self.inner.models_generation()
            }
            fn any_model(&self, pick: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
                self.inner.any_model(pick)
            }
            fn set_models(&self, models: Vec<ModelCard>) {
                self.inner.set_models(models);
            }
            fn default_provider(&self) -> Option<&ProviderType> {
                self.inner.default_provider()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.inner.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.inner.engine_connection().await
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let url_0 = format!("http://{addr}/w0");
        let url_1 = format!("http://{addr}/w1");

        let registry = Arc::new(WorkerRegistry::new());
        let hook_0: StatusHook = Arc::new(StdMutex::new(None));
        let hook_1: StatusHook = Arc::new(StdMutex::new(None));
        let make = |url: &str, card: &str, hook: StatusHook| -> Arc<dyn Worker> {
            Arc::new(HookedStatusWorker {
                inner: BasicWorkerBuilder::new(url)
                    .runtime_type(RuntimeType::External)
                    .models(vec![ModelCard::new(card)])
                    .health_config(no_health_check())
                    .build(),
                on_status: hook,
            })
        };
        let w0 = make(&url_0, "seed-0", Arc::clone(&hook_0));
        let w1 = make(&url_1, "seed-1", Arc::clone(&hook_1));
        registry.register_or_replace(Arc::clone(&w0));
        registry.register_or_replace(Arc::clone(&w1));

        // Determine deterministic fleet member order so the hook always fires on the first visited.
        let members: Vec<String> = {
            use smg_worker::registry::Generation;
            registry
                .global_generation()
                .routing()
                .members()
                .iter()
                .map(|w| w.url().to_owned())
                .collect()
        };
        let (first_url, second_url, first_w, second_w, first_hook) = if members[0] == url_0 {
            (url_0, url_1, w0, w1, hook_0)
        } else {
            (url_1, url_0, w1, w0, hook_1)
        };
        let first_id = registry.get_id_by_url(&first_url).expect("first id");
        let second_id = registry.get_id_by_url(&second_url).expect("second id");

        // Second worker already holds unindexed `x`, but starts NotReady so only `first` is
        // refreshed (`refresh.workers = [first]`).
        assert!(registry.refresh_models(&second_w, vec![ModelCard::new("x")]));
        registry.transition_status(&second_id, WorkerStatus::NotReady);

        let hook_fired = Arc::new(AtomicBool::new(false));
        let first_path = first_url
            .strip_prefix(&format!("http://{addr}"))
            .expect("path");
        let route_path = format!("{first_path}/v1/models");
        let app = Router::new().route(
            &route_path,
            get({
                let registry = Arc::clone(&registry);
                let first_id = first_id.clone();
                let second_id = second_id.clone();
                let first_hook = Arc::clone(&first_hook);
                let hook_fired = Arc::clone(&hook_fired);
                move || {
                    let registry = Arc::clone(&registry);
                    let first_id = first_id.clone();
                    let second_id = second_id.clone();
                    let first_hook = Arc::clone(&first_hook);
                    let hook_fired = Arc::clone(&hook_fired);
                    async move {
                        // Before `refresh_worker_models` completes, swap health so only `second`
                        // is Ready when `confirms_in_fleet` starts, and arm `first` to swap back
                        // after `first` is read as NotReady and before `second` is checked.
                        registry.transition_status(&second_id, WorkerStatus::Ready);
                        registry.transition_status(&first_id, WorkerStatus::NotReady);
                        *first_hook.lock().expect("hook lock") = Some(Box::new(move || {
                            registry.transition_status(&first_id, WorkerStatus::Ready);
                            registry.transition_status(&second_id, WorkerStatus::NotReady);
                            hook_fired.store(true, Ordering::SeqCst);
                        }));
                        Json(serde_json::json!({
                            "data": [{"id": "x"}],
                            "has_more": false,
                        }))
                    }
                }
            }),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "test-only server for health-only handoff; handle is aborted at test end"
        )]
        let server = tokio::spawn(async move { axum::serve(listener, app).await.expect("serve") });

        let _keep = (&first_w, &second_w);
        let selector = WorkerSelector::new(&registry);
        let inventory = OpenAiInventoryRefresh::default();
        let found = selector.discover_openai_model("x", &inventory).await;
        server.abort();

        assert!(hook_fired.load(Ordering::SeqCst), "status hook must fire");
        assert!(
            found.is_ok(),
            "health-only handoff between carded workers must not return 404: {:?}",
            found.err().map(|r| r.status())
        );
    }
}

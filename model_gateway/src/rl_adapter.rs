use std::{
    collections::HashMap,
    fmt,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use async_trait::async_trait;
use openai_protocol::worker::{ConnectionMode, HttpPoolConfig, RuntimeType};
use smg_rl::{
    resolve_control_url, CallFailure, RankReply, RankedOutcome, RlCacheClear, RlControlCalls,
    RlState, RlWorkerInfo, RlWorkerView,
};
use smg_worker::{
    connection::http_client::{LazyHttpClient, WorkerHttpClientCache, STALE_POOL_TLS_POLICY},
    identity::basic::{is_tls_policy_current, try_http_client, Worker},
    registry::WorkerId,
};
use tracing::{error, warn};

use crate::{
    config::RouterConfig,
    policies::PolicyRegistry,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::backend_client::{connected_backend_client, get_backend_client, BackendClient},
    },
};

/// Label an engine (or an operator) sets to name the worker's RL control app.
pub const CONTROL_URL_LABEL: &str = "rl.control_url";

/// Retry a cached build failure on the next lookup after the TLS generation advances.
type ControlClientEntry = Result<Arc<LazyHttpClient>, (u64, String)>;

/// The client cache holds weak references, so retain `LazyHttpClient` slots to keep pools warm even
/// without an HTTP worker on the same config.
pub struct RegistryRlView {
    registry: Arc<WorkerRegistry>,
    client_cache: Arc<WorkerHttpClientCache>,
    control_clients: Mutex<HashMap<HttpPoolConfig, ControlClientEntry>>,
}

impl RegistryRlView {
    pub fn new(registry: Arc<WorkerRegistry>, client_cache: Arc<WorkerHttpClientCache>) -> Self {
        Self {
            registry,
            client_cache,
            control_clients: Mutex::new(HashMap::new()),
        }
    }

    /// HTTP/1.1 because the control apps are uvicorn.
    fn control_client(&self, pool: &HttpPoolConfig) -> Result<Arc<reqwest::Client>, String> {
        let mut clients = self
            .control_clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let live_gen = self.client_cache.tls_generation();
        if let Some(entry) = clients.get(pool) {
            match entry {
                Ok(slot) => return Ok(slot.client()),
                Err((failed_gen, err)) if *failed_gen >= live_gen => return Err(err.clone()),
                Err(_) => {}
            }
        }
        match self.client_cache.slot(pool, false) {
            Ok(slot) => {
                let slot = Arc::new(slot);
                let client = slot.client();
                clients.insert(pool.clone(), Ok(slot));
                Ok(client)
            }
            Err(e) => {
                warn!(
                    error = %e, ?pool,
                    "no HTTP client for RL control endpoints with this pool config"
                );
                clients.insert(pool.clone(), Err((live_gen, e.clone())));
                Err(e)
            }
        }
    }

    fn prune_control_clients(&self, workers: &[Arc<dyn Worker>]) {
        let mut clients = self
            .control_clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        clients.retain(|pool, _| {
            workers.iter().any(|w| {
                *w.connection_mode() != ConnectionMode::Http && w.metadata().spec.http_pool == *pool
            })
        });
    }

    fn control_endpoint(
        &self,
        worker: &Arc<dyn Worker>,
    ) -> (
        Option<String>,
        Option<String>,
        Result<Arc<reqwest::Client>, String>,
    ) {
        let spec = &worker.metadata().spec;
        if *worker.connection_mode() == ConnectionMode::Http {
            let client = if is_tls_policy_current(worker.as_ref()) {
                worker.http_client_handle_if_initialized().map_or_else(
                    || try_http_client(worker.as_ref()).map_err(str::to_owned),
                    Ok,
                )
            } else {
                Err(STALE_POOL_TLS_POLICY.to_string())
            };
            let base = worker.base_url();
            let http_base = worker.http_base_url();
            let dial_url = (http_base != base).then(|| http_base.to_string());
            return (Some(base.to_string()), dial_url, client);
        }
        let url = spec
            .labels
            .get(CONTROL_URL_LABEL)
            .map(String::as_str)
            .filter(|v| !v.trim().is_empty())
            .map(|advertised| resolve_control_url(advertised, worker.base_url()));
        let client = if is_tls_policy_current(worker.as_ref()) {
            self.control_client(&spec.http_pool)
        } else {
            Err(STALE_POOL_TLS_POLICY.to_string())
        };
        (url, None, client)
    }

    fn info(&self, worker: &Arc<dyn Worker>) -> Option<RlWorkerInfo> {
        let id = self.registry.get_id_by_url(worker.url())?;
        let spec = &worker.metadata().spec;
        let (control_url, control_dial_url, control_client) = self.control_endpoint(worker);
        // Assume direct TokenSpeed ZMQ control until the handshake completes; without a declared
        // control reply the wire carries only generate and abort.
        let control_calls = (*worker.connection_mode() == ConnectionMode::Zmq
            && spec.runtime_type == RuntimeType::TokenSpeed
            && connected_backend_client(worker.as_ref()).is_none_or(|client| {
                matches!(client.as_ref(), BackendClient::Zmq(client) if client.carries_control_calls())
            }))
            .then(|| {
                Arc::new(EngineConnectionControl {
                    worker: Arc::clone(worker),
                }) as Arc<dyn RlControlCalls>
            });
        Some(RlWorkerInfo {
            id: id.as_str().to_string(),
            url: worker.url().to_string(),
            base_url: worker.base_url().to_string(),
            api_key: worker.api_key().cloned(),
            model_id: worker.model_id().to_string(),
            runtime: spec.runtime_type,
            worker_type: *worker.worker_type(),
            connection_mode: *worker.connection_mode(),
            status: worker.status(),
            is_dp_aware: worker.is_dp_aware(),
            dp_size: worker.dp_size(),
            labels: spec.labels.clone(),
            control_url,
            control_dial_url,
            control_client,
            control_calls,
        })
    }
}

/// Look up the direct ZMQ connection at call time because discovery may precede the handshake.
struct EngineConnectionControl {
    worker: Arc<dyn Worker>,
}

impl fmt::Debug for EngineConnectionControl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineConnectionControl")
            .field("worker", &self.worker.url())
            .finish()
    }
}

fn map_control_status(status: tonic::Status) -> CallFailure {
    match status.code() {
        tonic::Code::DeadlineExceeded => CallFailure::Timeout,
        tonic::Code::Unimplemented => CallFailure::Unsupported(status.message().to_string()),
        _ => CallFailure::Failed(status.message().to_string()),
    }
}

#[async_trait]
impl RlControlCalls for EngineConnectionControl {
    async fn call(
        &self,
        method: &str,
        body: Option<serde_json::Value>,
        timeout: Duration,
    ) -> Result<Vec<RankReply>, CallFailure> {
        let client = get_backend_client(self.worker.as_ref())
            .await
            .map_err(|e| CallFailure::Failed(format!("the engine is not connected: {e}")))?
            .ok_or_else(|| {
                CallFailure::Failed("the worker has no engine connection".to_string())
            })?;
        let BackendClient::Zmq(client) = client.as_ref() else {
            return Err(CallFailure::Failed(
                "the worker is not a direct-ZMQ worker".to_string(),
            ));
        };
        match client.rl_control_call(method, body, timeout).await {
            Ok(replies) => Ok(replies
                .into_iter()
                .map(|(success, message)| RankReply { success, message })
                .collect()),
            Err(status) if status.code() == tonic::Code::DeadlineExceeded => {
                Err(CallFailure::Timeout)
            }
            // Missing wire support maps to HTTP 422, distinct from a reachable engine's failure.
            Err(status) if status.code() == tonic::Code::Unimplemented => {
                Err(CallFailure::Unsupported(status.message().to_string()))
            }
            Err(status) => Err(CallFailure::Failed(status.message().to_string())),
        }
    }

    async fn call_ranked(
        &self,
        method: &str,
        body: Option<serde_json::Value>,
        timeout: Duration,
        on_rank_ok: &(dyn Fn(Option<usize>) + Send + Sync),
    ) -> Result<Vec<RankedOutcome>, CallFailure> {
        let client = get_backend_client(self.worker.as_ref())
            .await
            .map_err(|e| CallFailure::Failed(format!("the engine is not connected: {e}")))?
            .ok_or_else(|| {
                CallFailure::Failed("the worker has no engine connection".to_string())
            })?;
        let BackendClient::Zmq(client) = client.as_ref() else {
            return Err(CallFailure::Failed(
                "the worker is not a direct-ZMQ worker".to_string(),
            ));
        };
        let res = client
            .rl_control_call_with_ranks_hook(method, body, timeout, |rank| {
                on_rank_ok(rank.and_then(|r| usize::try_from(r).ok()));
            })
            .await
            .map_err(map_control_status)?;
        Ok(res
            .into_iter()
            .map(|(rank, out)| {
                (
                    rank.and_then(|r| usize::try_from(r).ok()),
                    out.map(|(success, message)| RankReply { success, message })
                        .map_err(map_control_status),
                )
            })
            .collect())
    }
}

impl RlWorkerView for RegistryRlView {
    fn list(&self) -> Vec<RlWorkerInfo> {
        let workers = self.registry.get_all();
        let infos = workers.iter().filter_map(|w| self.info(w)).collect();
        self.prune_control_clients(&workers);
        infos
    }

    fn get(&self, id: &str) -> Option<RlWorkerInfo> {
        let worker = self.registry.get(&WorkerId::from_string(id.to_string()))?;
        self.info(&worker)
    }

    fn dp_rank_urls(&self, base_url: &str) -> Vec<String> {
        self.registry
            .global_generation()
            .routing()
            .dp_rank_urls(base_url)
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    fn dp_rank_url(&self, base_url: &str, rank: usize) -> Option<String> {
        self.registry
            .global_generation()
            .routing()
            .dp_rank_url(base_url, rank)
            .map(str::to_owned)
    }
}

/// The RL state over the workers of `registry`, or `None` when `config.rl.enabled` is false.
pub fn build_rl_state(
    registry: &Arc<WorkerRegistry>,
    client_cache: &Arc<WorkerHttpClientCache>,
    policy_registry: &Arc<PolicyRegistry>,
    config: &RouterConfig,
) -> Option<Arc<RlState>> {
    if !config.rl.enabled {
        return None;
    }
    let view = Arc::new(RegistryRlView::new(
        Arc::clone(registry),
        Arc::clone(client_cache),
    ));
    let state = RlState::new(view, config.rl.clone())
        .with_cache_clear(Arc::new(PolicyCacheClear(Arc::clone(policy_registry))));
    Some(Arc::new(state))
}

struct PolicyCacheClear(Arc<PolicyRegistry>);

async fn finish_cache_clear(
    worker_count: usize,
    handle: tokio::task::JoinHandle<()>,
) -> Result<(), String> {
    handle.await.map_err(|error| {
        error!(%error, worker_count, "Failed to clear policy caches after RL cache flush");
        error.to_string()
    })
}

#[async_trait]
impl RlCacheClear for PolicyCacheClear {
    async fn clear_cache_for_workers(&self, urls: Vec<String>) -> Result<(), String> {
        let policies = Arc::clone(&self.0);
        finish_cache_clear(
            urls.len(),
            tokio::task::spawn_blocking(move || policies.clear_cache_for_workers(&urls)),
        )
        .await
    }

    fn needs_clear(&self) -> bool {
        self.0.has_cache_aware_policy()
    }
}

#[cfg(test)]
#[path = "../tests/unit/rl_adapter/tests.rs"]
mod tests;

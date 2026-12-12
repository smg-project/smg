//! The data the worker workflows pass from step to step.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use wfaas::{StepId, WorkflowData, WorkflowError, WorkflowResult};

use super::{
    find_workers_to_remove::WorkerRemovalRequest,
    host::{
        check_plaintext_inference_pool, registration_client, require_host, WorkflowHost,
        POOL_TLS_SUPERSEDED,
    },
    registration::WORKER_REGISTRATION_WORKFLOW,
    removal::WORKER_REMOVAL_WORKFLOW,
};
use crate::{
    connection::{
        backend_tls::PoolTlsPolicyGuard,
        http_client::{LazyHttpClient, STALE_POOL_TLS_POLICY},
    },
    identity::basic::{ConnectionMode, Worker},
    inference_pool::is_inference_pool_spec,
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    model_card::ModelCard,
    worker::WorkerSpec,
};

/// Wrapper for worker list that can be serialized
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkerList {
    /// Worker URLs (we can't serialize `Arc<dyn Worker>`, so we store URLs)
    pub worker_urls: Vec<String>,
}

impl WorkerList {
    pub fn new() -> Self {
        Self {
            worker_urls: Vec::new(),
        }
    }

    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Self {
        Self {
            worker_urls: workers.iter().map(|w| w.url().to_string()).collect(),
        }
    }
}

/// Data for worker removal workflow, over the host `H` that runs it.
#[derive(Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct WorkerRemovalWorkflowData<H> {
    pub config: WorkerRemovalRequest,
    /// Who asked for the removal. A host's own step reads it.
    pub asker: WorkerJobAsker,
    pub workers_to_remove: Option<WorkerList>,
    /// URLs of workers being removed
    pub worker_urls: Vec<String>,
    /// Model IDs affected by the removal. The selection writes it; no step of
    /// this crate reads it.
    pub affected_models: HashSet<String>,
    /// The host (transient, must be re-initialized after deserialization)
    #[serde(skip, default)]
    pub host: Option<Arc<H>>,
    /// Actual worker objects to remove (transient, not serialized)
    #[serde(skip, default)]
    pub actual_workers_to_remove: Option<Vec<Arc<dyn Worker>>>,
    /// The workers marked `Draining` by the registry drain or the host's
    /// drain. The settle reads its window from them. The list stays in memory.
    #[serde(skip, default)]
    pub drained_workers: Vec<Arc<dyn Worker>>,
    /// The workers the registry step removed at those URLs, a same-URL
    /// replacement that landed during the drain rather than the worker found
    /// (transient, not serialized)
    #[serde(skip, default)]
    pub removed_workers: Vec<Arc<dyn Worker>>,
}

// By hand: the derive would ask `H: Clone`, and the host is shared, not copied.
impl<H> Clone for WorkerRemovalWorkflowData<H> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            asker: self.asker.clone(),
            workers_to_remove: self.workers_to_remove.clone(),
            worker_urls: self.worker_urls.clone(),
            affected_models: self.affected_models.clone(),
            host: self.host.clone(),
            actual_workers_to_remove: self.actual_workers_to_remove.clone(),
            drained_workers: self.drained_workers.clone(),
            removed_workers: self.removed_workers.clone(),
        }
    }
}

impl<H> WorkerRemovalWorkflowData<H> {
    /// Narrows the job to `kept`, the workers it still holds: the selection's
    /// result, or what a step left after it found some of them standing on
    /// their own (a pin that moved, a registration under the URL since the
    /// selection). The worker list, the URLs and the affected models move
    /// together, so the steps after it touch nothing of the others.
    pub fn keep_only(&mut self, kept: Vec<Arc<dyn Worker>>) {
        self.worker_urls = kept.iter().map(|worker| worker.url().to_string()).collect();
        self.affected_models = kept
            .iter()
            .map(|worker| worker.model_id().to_string())
            .collect();
        self.workers_to_remove = Some(WorkerList::from_workers(&kept));
        self.actual_workers_to_remove = Some(kept);
    }
}

impl<H: Send + Sync + 'static> WorkflowData for WorkerRemovalWorkflowData<H> {
    fn workflow_type() -> &'static str {
        WORKER_REMOVAL_WORKFLOW
    }
}

/// What a registration adds: a worker this deployment runs, or an API another
/// party serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerKind {
    /// An inference engine this deployment runs.
    Local,
    /// An API another party serves.
    External,
}

/// What a worker reports of its data-parallel ranks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DpInfo {
    pub dp_size: usize,
    pub model_id: String,
}

/// Data for the worker registration workflow, over the host `H` that runs it.
///
/// One workflow registers both kinds of worker. The host's first step sets
/// `worker_kind`, and a step of one kind skips a worker of the other.
#[derive(Debug, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct WorkerRegistrationWorkflowData<H: WorkflowHost> {
    pub config: WorkerSpec,
    /// Defaults to upsert so persisted workflows from older versions preserve
    /// their historical registration behavior when deserialized.
    #[serde(default)]
    pub registration_mode: WorkerRegistrationMode,
    /// Who asked for the registration. A host's own step reads it.
    pub asker: WorkerJobAsker,
    /// Which kind of worker this is, set by the host's first step.
    pub worker_kind: Option<WorkerKind>,
    // -- Local-only fields --
    pub connection_mode: Option<ConnectionMode>,
    /// HTTP workers: whether the host speaks HTTP/2 with prior knowledge to
    /// the worker, resolved by the connection detection.
    #[serde(default)]
    pub http2: Option<bool>,
    /// The worker-directed client for `http2` (transient; see
    /// [`Self::http_client`]).
    #[serde(skip, default)]
    pub http_client_handle: Option<Arc<reqwest::Client>>,
    /// Transient HTTP dial base URL (e.g. `https://<sni>:<port>` for a
    /// Pod-IP-pinned TLS client), never serialized and distinct from
    /// [`WorkerSpec::url`].
    #[serde(skip, default)]
    pub http_request_base_url: Option<String>,
    /// Expected `BackendTlsPolicyConfig` BLAKE3 digest for a discovery-queued
    /// `https://` `InferencePool` registration (kept process-local and outside
    /// [`WorkerSpec`]). Verified when acquiring the TLS client and before
    /// committing the worker so a policy rotation/rollback never installs a
    /// client that disagrees with the recorded discovery fingerprint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_pool_tls_digest: Option<[u8; 32]>,
    /// Live `InferencePool` TLS policy guard captured when the TLS client was
    /// acquired (transient, never serialized).
    #[serde(skip, default)]
    pub pool_tls_policy_guard: Option<PoolTlsPolicyGuard>,
    /// Hot-reloadable cache-backed HTTP client slot for `http2` (transient;
    /// set by connection detection when probing through the host's cache).
    #[serde(skip, default)]
    pub http_client_slot: Option<Arc<LazyHttpClient>>,
    pub detected_runtime_type: Option<String>,
    /// What the worker's engine reports about itself, as labels. The metadata
    /// read writes it. For a worker whose engine reports nothing ahead of its
    /// handshake, a step of the host's own writes what the host knows.
    pub discovered_labels: HashMap<String, String>,
    /// The worker's data-parallel shape. The DP read writes it, where the
    /// worker reports a shape.
    pub dp_info: Option<DpInfo>,
    /// What the host's own steps keep on this registration between them
    /// (transient). No step of this crate reads or writes it.
    #[serde(skip, default)]
    pub host_notes: H::RegistrationNotes,
    // -- External-only fields --
    pub model_cards: Vec<ModelCard>,
    // -- Shared fields --
    pub workers: Option<WorkerList>,
    pub final_labels: HashMap<String, String>,
    /// The host (transient, must be re-initialized after deserialization)
    #[serde(skip, default)]
    pub host: Option<Arc<H>>,
    /// Actual worker objects (transient, not serialized)
    #[serde(skip, default)]
    pub actual_workers: Option<Vec<Arc<dyn Worker>>>,
}

// By hand: the derive would ask `H: Clone`, and the host is shared, not copied.
impl<H: WorkflowHost> Clone for WorkerRegistrationWorkflowData<H> {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            registration_mode: self.registration_mode.clone(),
            asker: self.asker.clone(),
            worker_kind: self.worker_kind,
            connection_mode: self.connection_mode,
            http2: self.http2,
            http_client_handle: self.http_client_handle.clone(),
            http_request_base_url: self.http_request_base_url.clone(),
            expected_pool_tls_digest: self.expected_pool_tls_digest,
            pool_tls_policy_guard: self.pool_tls_policy_guard.clone(),
            http_client_slot: self.http_client_slot.clone(),
            detected_runtime_type: self.detected_runtime_type.clone(),
            discovered_labels: self.discovered_labels.clone(),
            dp_info: self.dp_info.clone(),
            host_notes: self.host_notes.clone(),
            model_cards: self.model_cards.clone(),
            workers: self.workers.clone(),
            final_labels: self.final_labels.clone(),
            host: self.host.clone(),
            actual_workers: self.actual_workers.clone(),
        }
    }
}

impl<H: WorkflowHost> WorkerRegistrationWorkflowData<H> {
    /// A registration of `config` as it enters the workflow, asked by
    /// `asker`: nothing found out about the worker yet, and the host's notes
    /// at their default.
    pub fn new(
        config: WorkerSpec,
        registration_mode: WorkerRegistrationMode,
        host: Arc<H>,
        asker: WorkerJobAsker,
    ) -> Self {
        Self {
            config,
            registration_mode,
            asker,
            worker_kind: None,
            connection_mode: None,
            http2: None,
            http_client_handle: None,
            http_request_base_url: None,
            expected_pool_tls_digest: None,
            pool_tls_policy_guard: None,
            http_client_slot: None,
            detected_runtime_type: None,
            discovered_labels: HashMap::new(),
            dp_info: None,
            host_notes: H::RegistrationNotes::default(),
            model_cards: Vec::new(),
            workers: None,
            final_labels: HashMap::new(),
            host: Some(host),
            actual_workers: None,
        }
    }

    /// Verify that any attached (or deserialized plaintext `InferencePool`)
    /// [`PoolTlsPolicyGuard`] is still current in the host's
    /// [`PoolBackendTlsRegistry`](crate::connection::backend_tls::PoolBackendTlsRegistry),
    /// failing closed with [`POOL_TLS_SUPERSEDED`] so the workflow terminates
    /// immediately without retrying.
    pub(crate) fn check_pool_tls_guard(
        &self,
        step_id: &str,
    ) -> WorkflowResult<Option<PoolTlsPolicyGuard>> {
        if let Some(guard) = &self.pool_tls_policy_guard {
            if !guard.is_current() {
                return Err(WorkflowError::StepFailed {
                    step_id: StepId::new(step_id),
                    message: format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"),
                });
            }
            return Ok(Some(guard.clone()));
        }
        if !is_inference_pool_spec(&self.config) {
            return Ok(None);
        }
        let host = require_host(self.host.as_ref())?;
        check_plaintext_inference_pool(host.as_ref(), &self.config).map_err(|message| {
            WorkflowError::StepFailed {
                step_id: StepId::new(step_id),
                message,
            }
        })
    }

    /// The worker-directed HTTP client, optional SNI-origin dial base URL, and
    /// optional live `InferencePool` TLS policy guard for the resolved HTTP
    /// version, re-fetched from the host's cache when a deserialize dropped the
    /// transient handles.
    ///
    /// Fails closed if an attached [`PoolTlsPolicyGuard`]
    /// has become stale due to a policy rotation or removal mid-workflow.
    pub fn http_target_with_guard(
        &self,
        step_id: &str,
    ) -> WorkflowResult<(
        Arc<reqwest::Client>,
        Option<String>,
        Option<PoolTlsPolicyGuard>,
    )> {
        if let Some(slot) = &self.http_client_slot {
            let guard = self.check_pool_tls_guard(step_id)?;
            return Ok((slot.client(), self.http_request_base_url.clone(), guard));
        }
        if let Some(client) = &self.http_client_handle {
            let guard = self.check_pool_tls_guard(step_id)?;
            return Ok((
                Arc::clone(client),
                self.http_request_base_url.clone(),
                guard,
            ));
        }
        let host = require_host(self.host.as_ref())?;
        let target = registration_client(
            host.as_ref(),
            &self.config,
            self.http2.unwrap_or(false),
            self.expected_pool_tls_digest,
        )
        .map_err(|message| WorkflowError::StepFailed {
            step_id: StepId::new(step_id),
            message,
        })?;
        Ok((target.client, target.request_base_url, target.policy_guard))
    }

    /// The worker-directed HTTP client and optional SNI-origin dial base URL
    /// for the resolved HTTP version, re-fetched from the host's cache when a
    /// deserialize dropped the transient handles.
    pub fn http_target(
        &self,
        step_id: &str,
    ) -> WorkflowResult<(Arc<reqwest::Client>, Option<String>)> {
        self.http_target_with_guard(step_id)
            .map(|(client, base, _)| (client, base))
    }

    /// The worker-directed client for the resolved HTTP version, re-fetched
    /// from the host's cache when a deserialize dropped the transient handle.
    pub fn http_client(&self, step_id: &str) -> WorkflowResult<Arc<reqwest::Client>> {
        self.http_target(step_id).map(|(client, _)| client)
    }

    /// The worker-directed HTTP client slot, optional SNI-origin dial base URL,
    /// and optional live `InferencePool` TLS policy guard for the registered
    /// worker: uses the hot-reloadable cache slot when present, wraps an
    /// explicit `http_client_handle` override as-is, or re-resolves via
    /// `registration_client` (preserving per-pool `BackendTLSPolicy`
    /// fail-closed checks and SNI origins) when a deserialize dropped both
    /// transient fields.
    pub fn http_slot_target_with_guard(
        &self,
        step_id: &str,
    ) -> WorkflowResult<(
        Arc<LazyHttpClient>,
        Option<String>,
        Option<PoolTlsPolicyGuard>,
    )> {
        if let Some(slot) = &self.http_client_slot {
            let guard = self.check_pool_tls_guard(step_id)?;
            return Ok((Arc::clone(slot), self.http_request_base_url.clone(), guard));
        }
        if let Some(client) = &self.http_client_handle {
            let guard = self.check_pool_tls_guard(step_id)?;
            return Ok((
                Arc::new(LazyHttpClient::ready(Arc::clone(client))),
                self.http_request_base_url.clone(),
                guard,
            ));
        }
        let host = require_host(self.host.as_ref())?;
        let target = registration_client(
            host.as_ref(),
            &self.config,
            self.http2.unwrap_or(false),
            self.expected_pool_tls_digest,
        )
        .map_err(|message| WorkflowError::StepFailed {
            step_id: StepId::new(step_id),
            message,
        })?;
        Ok((target.slot, target.request_base_url, target.policy_guard))
    }

    /// The worker-directed HTTP client slot and optional SNI-origin dial base
    /// URL for the registered worker.
    pub fn http_slot_target(
        &self,
        step_id: &str,
    ) -> WorkflowResult<(Arc<LazyHttpClient>, Option<String>)> {
        self.http_slot_target_with_guard(step_id)
            .map(|(slot, base, _)| (slot, base))
    }

    /// The worker-directed HTTP client slot for the registered worker.
    pub fn http_client_slot(&self, step_id: &str) -> WorkflowResult<Arc<LazyHttpClient>> {
        self.http_slot_target(step_id).map(|(slot, _)| slot)
    }
}

impl<H: WorkflowHost> WorkflowData for WorkerRegistrationWorkflowData<H> {
    fn workflow_type() -> &'static str {
        WORKER_REGISTRATION_WORKFLOW
    }
}

#[cfg(test)]
mod tests;

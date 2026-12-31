use std::{any::Any, borrow::Cow, fmt::Debug, sync::Arc};

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use openai_protocol::worker::{ConnectionMode, ProviderType, RuntimeType, WorkerType};

use crate::{ExternalRouterSpec, RetryConfig};

/// Dropping it releases the load.
pub type LoadHold = Box<dyn Any + Send + Sync>;

/// How a selected external worker matches the requested model name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalWorkerModel {
    /// Matched an explicit model card (direct or alias) with this canonical ID.
    Card(String),
    /// Accepts any model in wildcard mode (no explicit card for the model).
    Wildcard,
    /// Does not advertise the requested model (e.g. a concurrent card refresh dropped it).
    Unsupported,
}

/// One worker as an external router may use it.
pub trait ExternalWorker: Send + Sync + Debug {
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
    fn url(&self) -> &str;
    /// The registered URL byte for byte when it has no userinfo, query or fragment, otherwise the
    /// gateway's masked rendering.
    fn redacted_url(&self) -> &str;
    fn api_key(&self) -> Option<&String>;
    fn model_id(&self) -> &str;
    /// Canonical model card ID for `model` on this worker, if advertised.
    fn canonical_model_id(&self, _model: &str) -> Option<String> {
        None
    }
    /// How this worker currently resolves `model`: an explicit card's canonical ID, wildcard
    /// support, or unsupported after a concurrent card refresh.
    fn resolve_model(&self, model: &str) -> ExternalWorkerModel {
        match self.canonical_model_id(model) {
            Some(id) => ExternalWorkerModel::Card(id),
            None => ExternalWorkerModel::Wildcard,
        }
    }
    fn is_healthy(&self) -> bool;
    /// Spec-only provider for `model_id`; see [`Self::effective_provider_for_model`].
    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType>;
    /// Effective provider for `model_id`, honoring runtime model-card overrides.
    fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
        self.provider_for_model(model_id).cloned()
    }
    /// Report the upstream status so health and circuit state follow it.
    fn record_outcome(&self, status_code: u16);
    fn http_client(&self) -> Arc<reqwest::Client>;
    /// Count a long-lived session in the worker's load until the returned hold is dropped.
    #[must_use = "dropping the hold releases the worker's load at once"]
    fn hold_load(&self, headers: Option<&HeaderMap>) -> LoadHold;
    /// Called as the request goes to the upstream's client, after every check the router makes.
    fn on_send(&self) {}
}

/// What a worker selection asks for.
#[derive(Debug, Default)]
pub struct SelectWorkerRequest<'a> {
    pub model_id: &'a str,

    pub headers: Option<&'a HeaderMap>,

    /// The router selecting, so only workers it takes are candidates: a
    /// caller's credentials must not reach a worker of another provider.
    pub router: Option<ExternalRouterSpec>,

    pub worker_type: Option<WorkerType>,

    pub connection_mode: Option<ConnectionMode>,

    pub runtime_type: Option<RuntimeType>,

    pub require_realtime_capable: bool,
}

/// Counts of the registered workers and models, and how many workers are healthy.
#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerStats {
    pub total_workers: usize,
    pub total_models: usize,
    pub healthy_workers: usize,
    pub unhealthy_workers: usize,
}

/// The gateway's worker registry as an external router may use it.
#[async_trait]
pub trait WorkerSource: Send + Sync + Debug {
    /// Pick a worker for a request, or answer with the response that says why none fits.
    async fn select(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response>;
    /// Whether `worker` is still registered, available (or eligible under overload fallback when
    /// `require_available` is `false`), and eligible for `req`. Callers must also recheck
    /// [`ExternalWorker::resolve_model`] before reusing a worker across an await.
    fn is_still_eligible(
        &self,
        _worker: &dyn ExternalWorker,
        _req: &SelectWorkerRequest<'_>,
        require_available: bool,
    ) -> bool {
        !require_available
    }
    /// A retry policy a worker registered for the model, if any.
    fn retry_config(&self, model_id: &str) -> Option<RetryConfig>;
    fn stats(&self) -> WorkerStats;
    /// Every worker that fronts a third-party provider.
    fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>>;
}

pub(crate) fn redacted_url(url: &str) -> Cow<'_, str> {
    let authority_start = url
        .find("://")
        .filter(|&at| {
            url[..at]
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"+-.".contains(&byte))
        })
        .map_or(0, |at| at + 3);
    let authority_end = url[authority_start..]
        .find(['/', '?', '#'])
        .map_or(url.len(), |at| authority_start + at);
    let host_start = url[authority_start..authority_end]
        .rfind('@')
        .map(|at| authority_start + at + 1);
    let cut = url[authority_end..]
        .find(['?', '#'])
        .map(|at| authority_end + at);
    if host_start.is_none() && cut.is_none() {
        return Cow::Borrowed(url);
    }
    let mut path_end = cut.unwrap_or(url.len());
    // As the gateway renders it: a lone `/` is no path.
    if &url[authority_end..path_end] == "/" {
        path_end = authority_end;
    }
    let mut masked = String::with_capacity(path_end);
    masked.push_str(&url[..authority_start]);
    if host_start.is_some() {
        masked.push_str("***@");
    }
    masked.push_str(&url[host_start.unwrap_or(authority_start)..path_end]);
    Cow::Owned(masked)
}

#[cfg(test)]
#[path = "../tests/unit/worker/tests.rs"]
mod tests;

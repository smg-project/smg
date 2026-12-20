use std::{any::Any, borrow::Cow, fmt::Debug, sync::Arc};

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use openai_protocol::worker::{ConnectionMode, ProviderType, RuntimeType, WorkerType};

use crate::{ExternalRouterSpec, RetryConfig};

/// Dropping it releases the load.
pub type LoadHold = Box<dyn Any + Send + Sync>;

pub trait ExternalWorker: Send + Sync + Debug {
    fn url(&self) -> &str;
    /// The registered URL byte for byte when it has no userinfo, query or fragment, otherwise the
    /// gateway's masked rendering.
    fn redacted_url(&self) -> &str;
    fn api_key(&self) -> Option<&String>;
    fn model_id(&self) -> &str;
    fn is_healthy(&self) -> bool;
    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType>;
    fn record_outcome(&self, status_code: u16);
    fn http_client(&self) -> Arc<reqwest::Client>;
    #[must_use = "dropping the hold releases the worker's load at once"]
    fn hold_load(&self, headers: Option<&HeaderMap>) -> LoadHold;
    fn on_send(&self) {}
}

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

#[derive(Debug, Clone, Copy, Default)]
pub struct WorkerStats {
    pub total_workers: usize,
    pub total_models: usize,
    pub healthy_workers: usize,
    pub unhealthy_workers: usize,
}

#[async_trait]
pub trait WorkerSource: Send + Sync + Debug {
    async fn select(
        &self,
        req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response>;
    fn retry_config(&self, model_id: &str) -> Option<RetryConfig>;
    fn stats(&self) -> WorkerStats;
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

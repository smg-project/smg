use std::{collections::HashMap, fmt, sync::Arc};

use openai_protocol::worker::{ConnectionMode, RuntimeType, WorkerStatus, WorkerType};

use crate::calls::RlControlCalls;

/// A snapshot of one registered worker, read from the gateway registry.
#[derive(Clone)]
pub struct RlWorkerInfo {
    pub id: String,
    /// `Worker::url()`; carries an `@<rank>` suffix for DP-aware workers.
    pub url: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub model_id: String,
    pub runtime: RuntimeType,
    pub worker_type: WorkerType,
    pub connection_mode: ConnectionMode,
    pub status: WorkerStatus,
    pub is_dp_aware: bool,
    pub dp_size: Option<usize>,
    pub labels: HashMap<String, String>,
    /// The worker itself for an HTTP worker, the engine-advertised `rl.control_url` for a gRPC or
    /// ZMQ worker, `None` when it has neither.
    pub control_url: Option<String>,
    /// Dial-target override for HTTP control requests; [`Self::control_url`] keeps the canonical
    /// per-worker identity reported by discovery.
    pub control_dial_url: Option<String>,
    pub control_client: Result<Arc<reqwest::Client>, String>,
    pub control_calls: Option<Arc<dyn RlControlCalls>>,
}

impl fmt::Debug for RlWorkerInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RlWorkerInfo")
            .field("id", &self.id)
            .field("url", &self.url)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("model_id", &self.model_id)
            .field("runtime", &self.runtime)
            .field("worker_type", &self.worker_type)
            .field("connection_mode", &self.connection_mode)
            .field("status", &self.status)
            .field("is_dp_aware", &self.is_dp_aware)
            .field("dp_size", &self.dp_size)
            .field("labels", &self.labels)
            .field("control_url", &self.control_url)
            .field("control_dial_url", &self.control_dial_url)
            .field(
                "control_client",
                &self.control_client.as_ref().map(|_| ".."),
            )
            .field("control_calls", &self.control_calls.is_some())
            .finish()
    }
}

/// Read-only access to the worker registry.
pub trait RlWorkerView: Send + Sync {
    /// Every registered worker the view can describe.
    fn list(&self) -> Vec<RlWorkerInfo>;
    /// One worker by registry UUID; `None` when it is not registered or cannot be described.
    fn get(&self, id: &str) -> Option<RlWorkerInfo>;
    /// Exact registered URLs of DP-aware workers sharing `base_url`, excluding non-DP entries.
    fn dp_rank_urls(&self, base_url: &str) -> Vec<String> {
        self.list()
            .into_iter()
            .filter(|other| other.is_dp_aware && other.base_url == base_url)
            .map(|other| other.url)
            .collect()
    }
    /// Exact registered URL of one DP rank sharing `base_url`.
    fn dp_rank_url(&self, base_url: &str, rank: usize) -> Option<String> {
        self.dp_rank_urls(base_url)
            .into_iter()
            .find(|u| u.rsplit_once('@').and_then(|(_, r)| r.parse().ok()) == Some(rank))
    }
}

#[cfg(test)]
#[path = "../tests/unit/view/tests.rs"]
mod tests;

//! Worker type classification step.
//!
//! Classifies a worker as Local or External based on the `runtime_type` field
//! and URL-based heuristics. Only `RuntimeType::External` or known cloud
//! provider URLs (OpenAI, Anthropic, xAI, Gemini) yield an external worker.
//! When `Unspecified` (the default) and the URL is not a known provider,
//! the step probes the endpoint and defaults to Local.

use std::time::Duration;

use async_trait::async_trait;
use openai_protocol::worker::{ConnectionMode, ProviderType, WorkerSpec};
use reqwest::Client;
use smg_worker::{
    identity::{
        basic::RuntimeType, endpoint::Endpoint, metadata::http_route_url,
        url_door::ONLY_GRPCS_WORKERS,
    },
    inference_pool::is_inference_pool_spec,
    workflow::{http_base_url, try_grpc_reachable, try_http_reachable, WorkerKind, WorkflowHost},
};
use tracing::debug;
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    routers::provider_support,
    workflow::data::{require_app_context, WorkerWorkflowData},
};

/// Why an external worker at a `grpcs://` URL is refused.
pub(crate) const NO_EXTERNAL_GRPCS_WORKER: &str =
    "a grpcs:// URL names a gRPC engine to dial under TLS, and an external worker is reached \
     over HTTP: it is refused rather than dialled in plaintext";

/// Quick-probe timeout for classification. Deliberately short — the full
/// connection timeout is applied later by `DetectConnectionModeStep`.
pub(crate) const CLASSIFY_PROBE_TIMEOUT_SECS: u64 = 2;

/// Known local backend `owned_by` values returned by `/v1/models`.
const LOCAL_OWNED_BY: &[&str] = &["sglang", "vllm", "trtllm", "nvidia"];

/// Fetch `/v1/models` and check the `owned_by` field of the first model.
/// Returns `Some("sglang")`, `Some("vllm")`, etc. if recognized as a local
/// backend, or `None` if the response is missing, a redirect, not parsable,
/// or the `owned_by` value does not match a known local backend.
async fn probe_models_owned_by(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
) -> Option<String> {
    let base = http_base_url(url);
    let models_url = http_route_url(&base, "/v1/models");
    let mut req = client
        .get(&models_url)
        .timeout(Duration::from_secs(timeout_secs));
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.ok()?;
    // The client follows no redirect: a redirect answer lists no model.
    let status = resp.status();
    if status.is_server_error() || status.is_redirection() {
        return None;
    }
    let body: serde_json::Value = resp.json().await.ok()?;
    let owned_by = body
        .get("data")?
        .as_array()?
        .first()?
        .get("owned_by")?
        .as_str()?
        .to_lowercase();
    if LOCAL_OWNED_BY.iter().any(|&local| owned_by == local) {
        Some(owned_by)
    } else {
        None
    }
}

/// The kind a spec states with no probe: an explicit runtime says it, a
/// discovery-owned `InferencePool` worker is always a cluster-local backend,
/// a gRPC or bare address with a key is local (it must skip the HTTP
/// fallback to `/v1/models`), a spec that names no runtime at a known
/// provider's URL is external, and a `grpcs://` worker is local.
/// `None` for a spec the probes classify: it ends local whatever they answer.
fn stated_kind(config: &WorkerSpec) -> Option<WorkerKind> {
    if config.runtime_type.is_specified() {
        return Some(if config.runtime_type == RuntimeType::External {
            WorkerKind::External
        } else {
            WorkerKind::Local
        });
    }
    if is_inference_pool_spec(config)
        || config.check_key().is_err()
        || (config.api_key.is_some()
            && matches!(
                ConnectionMode::from_url(&config.url),
                None | Some(ConnectionMode::Grpc)
            ))
    {
        return Some(WorkerKind::Local);
    }
    if ProviderType::from_url(&config.url).is_some() {
        return Some(WorkerKind::External);
    }
    // No external API speaks gRPC, and the probes ask over plain HTTP: the
    // last of them sends the worker's API key. A worker dialled under TLS
    // alone is asked nothing that way.
    config
        .url
        .starts_with("grpcs://")
        .then_some(WorkerKind::Local)
}

/// Step 0: Classify the worker as Local or External.
///
/// Detection logic:
/// 1. Any explicit runtime → classify immediately (External or Local)
/// 2. URL matches known cloud provider (OpenAI, Anthropic, xAI, Gemini) → External
/// 3. A `grpcs://` URL → Local, with no probe (the probes ask in plaintext)
/// 4. `/health` responds → Local (only local backends expose `/health`)
/// 5. gRPC health responds → Local (external APIs never use gRPC)
/// 6. `/v1/models` responds with `owned_by` matching a local backend → Local
/// 7. Nothing conclusive → default Local (backend may still be starting)
///
/// A host that requires TLS to its workers probes none: a worker it would
/// probe is not a `grpcs://` worker, and is refused here, ahead of the
/// probes, as the detection step refuses it.
///
/// An external worker is reached over HTTP, and its steps dial the address
/// in plaintext whatever its scheme. So an external worker at a `grpcs://`
/// URL is refused, and a host that requires TLS to its workers refuses
/// every external worker: the detection step, which refuses for such a
/// host, is no step of an external worker.
///
/// Note: external providers on private IPs (e.g., a proxy to OpenAI) must set
/// `runtime_type: external` explicitly — URL-based detection cannot identify them.
pub struct ClassifyWorkerTypeStep;

#[async_trait]
impl StepExecutor<WorkerWorkflowData> for ClassifyWorkerTypeStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let config = &context.data.config;

        // A provider target needs the provider's router, which exists only in
        // a build that compiled it in; a worker nothing could route to must
        // not enter the registry.
        if let Some(missing) = provider_support::missing_router(config) {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("classify_worker_type"),
                message: format!(
                    "worker {} targets the {} provider, but this build carries no {} router; \
                     rebuild with the `{}` Cargo feature to admit it",
                    Endpoint::redacted_str(&config.url),
                    missing.label,
                    missing.label,
                    missing.feature
                ),
            });
        }

        let app_context = require_app_context(context.data.host.as_ref())?;
        let tls_only = app_context.registration_settings().tls_only;
        let stated = stated_kind(config);
        if stated == Some(WorkerKind::External) {
            let refusal = if tls_only {
                Some(ONLY_GRPCS_WORKERS)
            } else if config.url.starts_with("grpcs://") {
                Some(NO_EXTERNAL_GRPCS_WORKER)
            } else {
                None
            };
            if let Some(reason) = refusal {
                return Err(WorkflowError::StepFailed {
                    step_id: StepId::new("classify_worker_type"),
                    message: format!("worker {}: {reason}", Endpoint::redacted_str(&config.url)),
                });
            }
        }

        // 1-3. Any explicit runtime, or a known cloud provider's URL →
        // classify immediately, no probing needed
        if let Some(kind) = stated {
            debug!(
                "Worker {} states its kind (runtime {}) → {:?}",
                Endpoint::redacted_str(&config.url),
                config.runtime_type,
                kind
            );
            context.data.worker_kind = Some(kind);
            return Ok(StepResult::Success);
        }

        // Unspecified + unknown URL — probe the endpoint
        // The probes dial in plaintext, and the last sends the worker's API
        // key. A host that requires TLS to its workers takes `grpcs://`
        // workers and no other, and a `grpcs://` worker never comes this far.
        if tls_only {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("classify_worker_type"),
                message: format!(
                    "worker {}: {ONLY_GRPCS_WORKERS}",
                    Endpoint::redacted_str(&config.url)
                ),
            });
        }
        let timeout = CLASSIFY_PROBE_TIMEOUT_SECS;
        let client = app_context.current_client();

        // 4. /health → Local (only local backends expose this)
        if try_http_reachable(&config.url, timeout, &client)
            .await
            .is_ok()
        {
            debug!(
                "Worker {} responded to /health → Local",
                Endpoint::redacted_str(&config.url)
            );
            context.data.worker_kind = Some(WorkerKind::Local);
            return Ok(StepResult::Success);
        }

        // 5. gRPC health → Local (external APIs never use gRPC)
        if try_grpc_reachable(
            app_context.engine_connector().as_ref(),
            &config.url,
            timeout,
        )
        .await
        .is_ok()
        {
            debug!(
                "Worker {} responded to gRPC health → Local",
                Endpoint::redacted_str(&config.url)
            );
            context.data.worker_kind = Some(WorkerKind::Local);
            return Ok(StepResult::Success);
        }

        // 6. /v1/models with recognized local owned_by → Local
        if let Some(owned_by) =
            probe_models_owned_by(&config.url, timeout, &client, config.api_key.as_deref()).await
        {
            debug!(
                "Worker {} /v1/models owned_by={} → Local",
                Endpoint::redacted_str(&config.url),
                owned_by
            );
            context.data.worker_kind = Some(WorkerKind::Local);
            return Ok(StepResult::Success);
        }

        // 7. Nothing conclusive — assume Local (backend may still be starting;
        // detect_connection_mode will retry with the full startup timeout).
        debug!(
            "Worker {} not reachable on any probe → defaulting to Local",
            Endpoint::redacted_str(&config.url)
        );
        context.data.worker_kind = Some(WorkerKind::Local);
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/workflow/steps/classify/tests.rs"]
mod tests;

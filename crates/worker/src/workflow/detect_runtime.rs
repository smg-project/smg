use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{FuturesUnordered, StreamExt};
use reqwest::{Client, StatusCode};
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::{WorkerKind, WorkerRegistrationWorkflowData},
    host::{is_pool_tls_superseded, require_host, WorkflowHost, POOL_TLS_SUPERSEDED},
    model_list::ModelsResponse,
    reach::{grpc_health_answer_guarded, grpc_probe, http_base_url},
    registration::{DETECT_RUNTIME_STEP, DETECT_RUNTIME_TIMEOUT_SECS},
    runtimes::{listed, runtime_of_owner, HttpRuntime, GRPC_DETECTION_ORDER, HTTP_RUNTIMES},
};
use crate::{
    connection::{
        backend_tls::PoolTlsPolicyGuard, engine::EngineConnector,
        http_client::STALE_POOL_TLS_POLICY,
    },
    identity::{
        basic::{ConnectionMode, RuntimeType},
        endpoint::Endpoint,
        metadata::http_route_url,
    },
    worker::EngineDial,
};

fn ensure_policy_current(policy_guard: Option<&PoolTlsPolicyGuard>) -> Result<(), String> {
    if policy_guard.is_some_and(|guard| !guard.is_current()) {
        return Err(format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"));
    }
    Ok(())
}

#[cfg(test)]
async fn detect_grpc_runtime(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<RuntimeType, String> {
    let dial = EngineDial::default().with_policy_guard(policy_guard.cloned());
    detect_grpc_runtime_with(connector, url, timeout_secs, &dial).await
}

/// Even an engine still loading or draining identifies its runtime by answering; connection
/// detection already checked health.
async fn detect_grpc_runtime_with(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
    dial: &EngineDial,
) -> Result<RuntimeType, String> {
    dial.check_grpc(url)?;
    let mut errors = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);

    for (i, runtime) in GRPC_DETECTION_ORDER.into_iter().enumerate() {
        let share = deadline.saturating_duration_since(tokio::time::Instant::now())
            / (GRPC_DETECTION_ORDER.len() - i) as u32;
        let answer = grpc_health_answer_guarded(connector, url, timeout_secs, runtime, dial);
        match grpc_probe(dial, tokio::time::timeout(share, answer))
            .await?
            .unwrap_or_else(|_| Err("gRPC health check timeout".to_string()))
        {
            Ok(_) => return Ok(runtime),
            Err(error) if error.contains(POOL_TLS_SUPERSEDED) => return Err(error),
            Err(error) => errors.push(format!("{runtime}: {error}")),
        }
    }

    Err(format!(
        "gRPC backend detection failed for {} (tried {}): {}",
        Endpoint::redacted_str(url),
        listed(&GRPC_DETECTION_ORDER),
        errors.join("; ")
    ))
}

enum ModelsProbe {
    Detected(RuntimeType),
    UnrecognizedOwnedBy(Option<String>),
    Failed(String),
}

async fn probe_models_endpoint(
    url: &str,
    timeout: Duration,
    client: &Client,
    api_key: Option<&str>,
) -> ModelsProbe {
    let models_url = http_route_url(&http_base_url(url), "/v1/models");
    let shown = Endpoint::redacted_str(&models_url);

    let mut req = client.get(&models_url).timeout(timeout);
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }

    let response = match req.send().await {
        Ok(response) => response,
        Err(e) => {
            return ModelsProbe::Failed(format!("failed to reach {shown}: {}", e.without_url()))
        }
    };

    if !response.status().is_success() {
        return ModelsProbe::Failed(format!("{shown} returned status {}", response.status()));
    }

    let models: ModelsResponse = match response.json().await {
        Ok(models) => models,
        Err(e) => {
            return ModelsProbe::Failed(format!(
                "failed to parse {shown} response: {}",
                e.without_url()
            ))
        }
    };

    let Some(first_model) = models.data.first() else {
        return ModelsProbe::Failed(format!("{shown} returned an empty data array"));
    };

    match first_model.owned_by.as_deref().and_then(runtime_of_owner) {
        Some(runtime) => ModelsProbe::Detected(runtime),
        None => ModelsProbe::UnrecognizedOwnedBy(first_model.owned_by.clone()),
    }
}

async fn probe_path(
    url: &str,
    path: &str,
    timeout: Duration,
    client: &Client,
    api_key: Option<&str>,
) -> Result<Option<StatusCode>, String> {
    let probe_url = http_route_url(&http_base_url(url), path);

    let mut req = client
        .get(&probe_url)
        .timeout(timeout.max(Duration::from_nanos(1)));
    if let Some(key) = api_key {
        req = req.bearer_auth(key);
    }

    let response = req.send().await.map_err(|e| {
        format!(
            "Failed to reach {}: {}",
            Endpoint::redacted_str(&probe_url),
            e.without_url()
        )
    })?;

    let status = response.status();
    if matches!(status.as_u16(), 408 | 429 | 500 | 502..=599) {
        return Err(format!("{path} returned {status}"));
    }

    Ok((!status.is_success()).then_some(status))
}

async fn detect_http_runtime(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<RuntimeType, String> {
    ensure_policy_current(policy_guard)?;
    let budget = Duration::from_secs(timeout_secs);
    let deadline = tokio::time::Instant::now() + budget;
    let models_probe = probe_models_endpoint(url, budget / 2, client, api_key).await;
    match &models_probe {
        ModelsProbe::Detected(runtime) => {
            debug!("Detected HTTP backend via /v1/models owned_by: {}", runtime);
            return Ok(*runtime);
        }
        ModelsProbe::UnrecognizedOwnedBy(owned_by) => {
            debug!(
                "No known engine in /v1/models owned_by ({:?}), trying fallback probes",
                owned_by
            );
        }
        ModelsProbe::Failed(e) => {
            debug!(
                "Could not detect backend via /v1/models, trying fallback: {}",
                e
            );
        }
    }

    // Re-check so a policy update during `/v1/models` cannot send more probes, with bearer
    // credentials, over a superseded client or plaintext.
    ensure_policy_current(policy_guard)?;

    // A later row's path may be served by an earlier row's runtime too, so the earliest row whose
    // path answers decides.
    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
    let mut pending: FuturesUnordered<_> = HTTP_RUNTIMES
        .iter()
        .enumerate()
        .map(|(i, row)| async move { (i, probe_path(url, row.path, rem, client, api_key).await) })
        .collect();
    let mut probes = [const { None }; HTTP_RUNTIMES.len()];
    let mut inconclusive = false;
    while let Some((i, probe)) = pending.next().await {
        probes[i] = Some(probe);
        match probes.iter().position(|s| !matches!(s, Some(Ok(Some(_))))) {
            Some(j) if matches!(probes[j], Some(Ok(None))) => break,
            Some(j) if matches!(probes[j], Some(Err(_))) => {
                inconclusive = true;
                break;
            }
            _ => {}
        }
    }
    let answered: Vec<&HttpRuntime> = HTTP_RUNTIMES
        .iter()
        .zip(&probes)
        .filter(|(_, probe)| matches!(probe, Some(Ok(None))))
        .map(|(row, _)| row)
        .collect();
    if let Some(row) = answered.first().filter(|_| !inconclusive) {
        if let Some(later) = answered.get(1) {
            debug!(
                "Both {} and {} succeeded for {}; {} is {}-specific, detecting as {}",
                row.path,
                later.path,
                Endpoint::redacted_str(url),
                row.path,
                row.runtime,
                row.runtime
            );
        } else if row.path != HTTP_RUNTIMES[0].path {
            debug!(
                "Detected HTTP backend via {} (no {}): {}",
                row.path, HTTP_RUNTIMES[0].path, row.runtime
            );
        }
        return Ok(row.runtime);
    }

    let models_probe = match models_probe {
        ModelsProbe::UnrecognizedOwnedBy(o) if inconclusive => {
            ModelsProbe::Failed(format!("unrecognized owned_by ({o:?})"))
        }
        other => other,
    };
    match models_probe {
        // A gateway in front of an engine reports its own owner and serves no row's path; register
        // it as generic instead of rejecting a healthy worker.
        ModelsProbe::UnrecognizedOwnedBy(owned_by) => {
            let probed = HTTP_RUNTIMES
                .iter()
                .map(|row| format!("{} ({})", row.path, row.runtime))
                .collect::<Vec<_>>()
                .join(" nor ");
            warn!(
                worker = %Endpoint::redacted_str(url),
                owned_by = ?owned_by,
                "Could not identify backend engine: /v1/models responded but its \
                 owned_by is not a known engine, and neither {probed} is exposed; \
                 registering as `generic` OpenAI-compatible. Set runtime_type on \
                 the worker to override."
            );
            Ok(RuntimeType::Generic)
        }
        ModelsProbe::Failed(models_failure) => {
            let paths: String = HTTP_RUNTIMES
                .iter()
                .zip(probes)
                .map(|(row, probe)| match probe {
                    Some(Ok(None)) => format!("; {}: answered", row.path),
                    Some(Ok(Some(s))) => format!("; {}: returned {s}", row.path),
                    Some(Err(e)) => format!("; {}: {e}", row.path),
                    None => format!("; {}: not completed", row.path),
                })
                .collect();
            Err(format!(
                "Could not detect HTTP backend for {}: /v1/models: {models_failure}{paths}",
                Endpoint::redacted_str(url)
            ))
        }
        ModelsProbe::Detected(runtime) => Ok(runtime),
    }
}

/// Detects the runtime a local worker runs, or takes the one its spec declares.
pub struct DetectRuntimeStep;

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRegistrationWorkflowData<H>> for DetectRuntimeStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRegistrationWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }

        let config = &context.data.config;
        let connection_mode =
            context.data.connection_mode.as_ref().ok_or_else(|| {
                WorkflowError::ContextValueNotFound("connection_mode".to_string())
            })?;
        let host = require_host(context.data.host.as_ref())?;

        let timeout = DETECT_RUNTIME_TIMEOUT_SECS;

        let config_runtime = config.runtime_type;
        if config_runtime.is_specified() {
            debug!(
                "Using explicitly configured runtime type: {} for {}",
                config_runtime,
                Endpoint::redacted_str(&config.url)
            );
            context.data.detected_runtime_type = Some(config_runtime.to_string());
            return Ok(StepResult::Success);
        }

        debug!(
            "Detecting backend for {} ({:?})",
            Endpoint::redacted_str(&config.url),
            connection_mode
        );

        let detected = match connection_mode {
            ConnectionMode::Http => {
                let (client, request_base_url, policy_guard) =
                    context.data.http_target_with_guard(DETECT_RUNTIME_STEP)?;
                let request_url = request_base_url.as_deref().unwrap_or(&config.url);
                detect_http_runtime(
                    request_url,
                    timeout,
                    &client,
                    config.api_key.as_deref(),
                    policy_guard.as_ref(),
                )
                .await
                .map_err(|e| WorkflowError::StepFailed {
                    step_id: StepId::new(DETECT_RUNTIME_STEP),
                    message: format!(
                        "HTTP backend detection failed for {}: {}",
                        Endpoint::redacted_str(&config.url),
                        e
                    ),
                })?
            }
            ConnectionMode::Grpc => {
                let policy_guard = context.data.check_pool_tls_guard(DETECT_RUNTIME_STEP)?;
                let connector = host.engine_connector();
                let dial =
                    EngineDial::for_key(config.api_key.as_deref()).with_policy_guard(policy_guard);
                detect_grpc_runtime_with(connector.as_ref(), &config.url, timeout, &dial)
                    .await
                    .map_err(|e| WorkflowError::StepFailed {
                        step_id: StepId::new(DETECT_RUNTIME_STEP),
                        message: format!(
                            "gRPC backend detection failed for {}: {}",
                            Endpoint::redacted_str(&config.url),
                            e
                        ),
                    })?
            }
            // The ZMQ handshake is shared across the runtimes, so the runtime cannot be probed
            // here; its host settles it.
            ConnectionMode::Zmq => {
                debug!(
                    "No runtime is told apart over ZMQ for {}",
                    Endpoint::redacted_str(&config.url)
                );
                return Ok(StepResult::Success);
            }
        };

        debug!(
            "Detected backend: {} for {} ({:?})",
            detected,
            Endpoint::redacted_str(&config.url),
            connection_mode
        );
        context.data.detected_runtime_type = Some(detected.to_string());
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, error: &WorkflowError) -> bool {
        !is_pool_tls_superseded(error)
    }
}

#[cfg(test)]
mod tests;

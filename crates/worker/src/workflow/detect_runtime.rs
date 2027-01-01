use std::time::Duration;

use async_trait::async_trait;
use futures::stream::{FuturesUnordered, StreamExt};
use reqwest::{Client, StatusCode};
use tokio::time::{sleep_until, Instant};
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

const MAX_DETECT_TIMEOUT_SECS: u64 = 946_080_000;

fn add_deadline(start: Instant, delta: Duration) -> Instant {
    start
        .checked_add(delta)
        .or_else(|| start.checked_add(Duration::from_secs(MAX_DETECT_TIMEOUT_SECS)))
        .unwrap_or(start)
}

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
    dial.check_grpc_with_tls(url, connector.supports_tls())?;
    let mut errors = Vec::new();
    let timeout_secs = timeout_secs.min(MAX_DETECT_TIMEOUT_SECS);
    let budget = Duration::from_secs(timeout_secs);
    let n = GRPC_DETECTION_ORDER.len();
    let (deadline, hedge) = (
        add_deadline(Instant::now(), budget),
        budget / (n * 2) as u32,
    );
    let mut errs = [const { None }; GRPC_DETECTION_ORDER.len()];
    let mut pending = FuturesUnordered::new();
    let (mut next, mut latest, mut hedge_at) = (0usize, None, deadline);
    if let Some(runtime) = grpc_probe(dial, async {
        loop {
            if latest.is_none() && next < n {
                let (i, rt) = (next, GRPC_DETECTION_ORDER[next]);
                let at = add_deadline(Instant::now(), hedge).min(deadline);
                (next, latest, hedge_at) = (i + 1, Some(i), at);
                let fut = grpc_health_answer_guarded(connector, url, timeout_secs, rt, dial);
                pending.push(async move { (i, fut.await) });
            }
            if pending.is_empty() {
                return Ok(None);
            }
            tokio::select! {
                biased;
                Some((i, res)) = pending.next() => match res {
                    Ok(_) => return Ok(Some(GRPC_DETECTION_ORDER[i])),
                    Err(e) if e.contains(POOL_TLS_SUPERSEDED) => return Err(e),
                    Err(e) => {
                        errs[i] = Some(e);
                        if latest == Some(i) { latest = None; }
                    }
                },
                () = sleep_until(hedge_at), if next < n => latest = None,
                () = sleep_until(deadline) => return Ok(None),
            }
        }
    })
    .await??
    {
        return Ok(runtime);
    }
    for (rt, e) in GRPC_DETECTION_ORDER.into_iter().zip(errs) {
        let msg = e.as_deref().unwrap_or("gRPC health check timeout");
        errors.push(format!("{rt}: {msg}"));
    }
    Err(format!(
        "gRPC backend detection failed for {} (tried {}): {}. \
         Set runtime_type on the worker to skip detection.",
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

impl ModelsProbe {
    fn has_unrecognized_owner(&self) -> bool {
        matches!(self, Self::UnrecognizedOwnedBy(Some(o)) if !o.trim().is_empty())
    }
}

async fn probe_models_endpoint(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
) -> ModelsProbe {
    let models_url = http_route_url(&http_base_url(url), "/v1/models");
    let shown = Endpoint::redacted_str(&models_url);

    let mut req = client.get(&models_url).timeout(Duration::from_secs(
        timeout_secs.min(MAX_DETECT_TIMEOUT_SECS),
    ));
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

enum RowProbe {
    Answered(&'static str, Option<StatusCode>),
    Absent(String),
    PendingLegacy(StatusCode, &'static str),
    Inconclusive(String, bool),
}

impl RowProbe {
    fn is_absent(&self, ignore_legacy: bool) -> bool {
        match self {
            Self::Absent(_) => true,
            Self::Answered(_, primary) => ignore_legacy && primary.is_some(),
            Self::PendingLegacy(_, _) => ignore_legacy,
            Self::Inconclusive(_, legacy_only) => ignore_legacy && *legacy_only,
        }
    }
}

async fn probe_path(
    url: &str,
    path: &str,
    deadline: Instant,
    client: &Client,
    api_key: Option<&str>,
) -> Result<Option<(StatusCode, bool)>, String> {
    let probe_url = http_route_url(&http_base_url(url), path);

    let timeout = deadline.saturating_duration_since(Instant::now());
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

    // SMG answers unknown routes with `unknown_url` (`model_gateway/src/server.rs`) yet proxies
    // `/get_server_info` to a worker, so its 404 must not trigger the legacy probe.
    let smg_unknown = status == StatusCode::NOT_FOUND
        && response
            .headers()
            .get("x-smg-error-code")
            .and_then(|v| v.to_str().ok())
            == Some("unknown_url");
    Ok((!status.is_success()).then_some((status, smg_unknown)))
}

async fn detect_http_runtime(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<RuntimeType, String> {
    ensure_policy_current(policy_guard)?;
    let timeout_secs = timeout_secs.min(MAX_DETECT_TIMEOUT_SECS);
    let (budget, now) = (Duration::from_secs(timeout_secs), Instant::now());
    let deadline = add_deadline(now, budget);
    let mut models_fut = Box::pin(probe_models_endpoint(url, timeout_secs, client, api_key));
    let mut models_probe = tokio::select! {
        biased;
        probe = &mut models_fut => Some(probe),
        () = sleep_until(add_deadline(now, budget / 2)) => None,
    };
    match &models_probe {
        Some(ModelsProbe::Detected(runtime)) => {
            debug!("Detected HTTP backend via /v1/models owned_by: {}", runtime);
            return Ok(*runtime);
        }
        Some(ModelsProbe::UnrecognizedOwnedBy(owned_by)) => {
            debug!(
                "No known engine in /v1/models owned_by ({:?}), trying fallback probes",
                owned_by
            );
        }
        Some(ModelsProbe::Failed(e)) => {
            debug!(
                "Could not detect backend via /v1/models, trying fallback: {}",
                e
            );
        }
        None => {}
    }

    // Re-check so a policy update during `/v1/models` cannot send more probes, with bearer
    // credentials, over a superseded client or plaintext.
    ensure_policy_current(policy_guard)?;

    // A later row's path may be served by an earlier row's runtime too, so the earliest row whose
    // path answers decides.
    let start_probe = |i: usize, path: &'static str, primary: Option<StatusCode>| async move {
        (
            i,
            path,
            primary,
            probe_path(url, path, deadline, client, api_key).await,
        )
    };
    let mut pending = FuturesUnordered::new();
    for (i, row) in HTTP_RUNTIMES.iter().enumerate() {
        pending.push(start_probe(i, row.path, None));
    }
    let mut probes = [const { None }; HTTP_RUNTIMES.len()];
    // Hold a legacy-only answer for a slow `/v1/models` until one tenth of the budget remains.
    let (legacy_deadline, mut legacy_only_winner) =
        (deadline.checked_sub(budget / 10).unwrap_or(now), false);
    while !pending.is_empty() || models_probe.is_none() {
        tokio::select! {
            biased;
            probe = &mut models_fut, if models_probe.is_none() => {
                ensure_policy_current(policy_guard)?;
                if let ModelsProbe::Detected(runtime) = probe {
                    debug!("Detected HTTP backend via /v1/models owned_by: {}", runtime);
                    return Ok(runtime);
                }
                models_probe = Some(probe);
            }
            Some((i, path, primary, res)) = pending.next(), if !pending.is_empty() => {
                ensure_policy_current(policy_guard)?;
                match (primary, res) {
                    (None, Ok(None)) => probes[i] = Some(RowProbe::Answered(path, None)),
                    (None, Err(e)) => probes[i] = Some(RowProbe::Inconclusive(e, false)),
                    (None, Ok(Some((s, smg_unknown)))) => {
                        // Gateways proxy `/get_server_info`; skip if `/v1/models` names an owner.
                        let skip_legacy = models_probe
                            .as_ref()
                            .is_some_and(ModelsProbe::has_unrecognized_owner);
                        if let Some(legacy) = HTTP_RUNTIMES[i]
                            .legacy_path
                            .filter(|_| s == StatusCode::NOT_FOUND && !smg_unknown && !skip_legacy)
                        {
                            probes[i] = Some(RowProbe::PendingLegacy(s, legacy));
                            pending.push(start_probe(i, legacy, Some(s)));
                        } else {
                            probes[i] = Some(RowProbe::Absent(format!("returned {s}")));
                        }
                    }
                    (Some(s), Ok(None)) => probes[i] = Some(RowProbe::Answered(path, Some(s))),
                    (Some(s), Ok(Some((l, _)))) => {
                        probes[i] = Some(RowProbe::Absent(format!("returned {s} ({path}: returned {l})")));
                    }
                    (Some(s), Err(e)) => {
                        probes[i] = Some(RowProbe::Inconclusive(format!("returned {s} ({e})"), true));
                    }
                }
            }
            () = sleep_until(legacy_deadline), if legacy_only_winner && models_probe.is_none() => {
                break;
            }
        }
        let ignore_legacy = models_probe
            .as_ref()
            .is_some_and(ModelsProbe::has_unrecognized_owner);
        legacy_only_winner = false;
        match probes
            .iter()
            .find(|s| !s.as_ref().is_some_and(|p| p.is_absent(ignore_legacy)))
        {
            Some(Some(RowProbe::Answered(_, None))) => break,
            Some(Some(RowProbe::Answered(_, Some(_)))) if models_probe.is_some() => break,
            Some(Some(RowProbe::Answered(_, Some(_)))) => legacy_only_winner = true,
            Some(Some(RowProbe::Inconclusive(_, legacy_only)))
                if !legacy_only || models_probe.is_some() =>
            {
                pending.clear();
            }
            None if models_probe.is_some() => break,
            _ => {}
        }
    }
    ensure_policy_current(policy_guard)?;
    let ignore_legacy = models_probe
        .as_ref()
        .is_some_and(ModelsProbe::has_unrecognized_owner);
    let inconclusive = matches!(
        probes
            .iter()
            .find(|s| !s.as_ref().is_some_and(|p| p.is_absent(ignore_legacy))),
        Some(Some(RowProbe::Inconclusive(..)))
    );
    let answered: Vec<(&HttpRuntime, &'static str)> = HTTP_RUNTIMES
        .iter()
        .zip(&probes)
        .filter_map(|(row, probe)| match probe {
            Some(p @ RowProbe::Answered(path, _)) if !p.is_absent(ignore_legacy) => {
                Some((row, *path))
            }
            _ => None,
        })
        .collect();
    if let Some(&(row, path)) = answered.first().filter(|_| !inconclusive) {
        if let Some(&(_, later_path)) = answered.get(1) {
            debug!(
                "Both {} and {} succeeded for {}; {} is {}-specific, detecting as {}",
                path,
                later_path,
                Endpoint::redacted_str(url),
                path,
                row.runtime,
                row.runtime
            );
        } else if path != HTTP_RUNTIMES[0].path {
            debug!(
                "Detected HTTP backend via {} (no {}): {}",
                path, HTTP_RUNTIMES[0].path, row.runtime
            );
        }
        return Ok(row.runtime);
    }

    let models_probe = match models_probe.unwrap_or_else(|| ModelsProbe::Failed("timed out".into()))
    {
        ModelsProbe::UnrecognizedOwnedBy(o) if inconclusive => {
            ModelsProbe::Failed(format!("unrecognized owned_by ({o:?})"))
        }
        other => other,
    };
    match models_probe {
        // A gateway in front of an engine reports its own owner and serves no row's primary path;
        // register it as generic instead of rejecting a healthy worker.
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
                    Some(RowProbe::Answered(_, None)) => format!("; {}: answered", row.path),
                    Some(RowProbe::Answered(p, Some(s))) => {
                        format!("; {}: returned {s} ({p}: answered)", row.path)
                    }
                    Some(RowProbe::PendingLegacy(s, p)) => {
                        format!("; {}: returned {s} ({p}: not completed)", row.path)
                    }
                    Some(RowProbe::Absent(d) | RowProbe::Inconclusive(d, _)) => {
                        format!("; {}: {d}", row.path)
                    }
                    None => format!("; {}: not completed", row.path),
                })
                .collect();
            Err(format!(
                "Could not detect HTTP backend for {}: /v1/models: {models_failure}{paths}. \
                 Set runtime_type on the worker to skip detection.",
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

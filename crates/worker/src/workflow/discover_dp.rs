use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use async_trait::async_trait;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::{DpInfo, WorkerKind, WorkerRegistrationWorkflowData},
    detect_connection::registration_transport,
    host::{is_pool_tls_superseded, require_host, WorkflowHost, POOL_TLS_SUPERSEDED},
    reach::{connect_grpc_for_probe, grpc_probe, http_base_url},
    registration::DISCOVER_DP_STEP,
    runtimes::reports_dp,
};
use crate::{
    identity::{
        basic::{ConnectionMode, RuntimeType},
        endpoint::Endpoint,
    },
    load::{
        counts::FetchFailure,
        monitor::{NativeLoads, WorkerMonitor, ENGINE_LOADS_ROUTE},
    },
    runtime_profile::RuntimeProfile,
    worker::{EngineDial, WorkerSpec, WorkerType},
    UNKNOWN_MODEL_ID,
};

/// The DP info the discovered labels hold: `None` where they name no DP size, an error where the
/// size they name is not a usable number.
pub fn dp_info_from_labels(labels: &HashMap<String, String>) -> Result<Option<DpInfo>, String> {
    let dp_size = crate::labels::routing_dp_width_from_labels(labels)?;

    Ok(dp_size.map(|dp_size| DpInfo {
        dp_size,
        model_id: model_id_from_labels(labels),
    }))
}

fn model_id_from_labels(labels: &HashMap<String, String>) -> String {
    labels
        .get("model_id")
        .or_else(|| labels.get("served_model_name"))
        .filter(|s| !s.is_empty())
        .cloned()
        .or_else(|| {
            labels
                .get("model_path")
                .and_then(|p| p.split('/').rfind(|s| !s.is_empty()))
                .map(str::to_string)
        })
        .unwrap_or_else(|| UNKNOWN_MODEL_ID.to_string())
}

pub(super) fn zmq_dp_info(config: &WorkerSpec, labels: &HashMap<String, String>) -> DpInfo {
    DpInfo {
        dp_size: config.dp_size.unwrap_or(1).max(1),
        model_id: model_id_from_labels(labels),
    }
}

/// A reported width of one is authoritative, and malformed metadata still registers a plain worker.
fn dp_info_of(
    labels: &HashMap<String, String>,
    url: &str,
    fallback: Option<usize>,
) -> Option<DpInfo> {
    match dp_info_from_labels(labels) {
        Ok(Some(info)) => Some(info),
        Ok(None) => fallback.filter(|&n| n > 1).map(|dp_size| DpInfo {
            dp_size,
            model_id: model_id_from_labels(labels),
        }),
        Err(e) => {
            warn!(
                "Unusable DP info for {} ({e}); registering as a single non-DP worker",
                Endpoint::redacted_str(url)
            );
            None
        }
    }
}

/// A servicer may start above rank zero. A policy refusal must stop registration even when an
/// unconfirmed width would give a single worker.
async fn grpc_fallback_width<H: WorkflowHost>(
    host: &H,
    url: &str,
    runtime: RuntimeType,
    count: usize,
    dial: &EngineDial,
) -> Result<Option<usize>, String> {
    let connector = host.engine_connector();
    dial.check_grpc_with_tls(url, connector.supports_tls())?;
    let read = async {
        let connection = connect_grpc_for_probe(connector.as_ref(), url, runtime, dial).await?;
        let loads = connection
            .get_loads()
            .await
            .map_err(|error| error.to_string())?;
        if loads.loads.len() == count && loads.names_dp_ranks(count) {
            Ok(())
        } else {
            Err(format!(
                "GetLoads did not report ranks 0 through {}",
                count - 1
            ))
        }
    };
    let deadline = Duration::from_secs(host.registration_settings().health_check_timeout_secs);
    let result = grpc_probe(dial, tokio::time::timeout(deadline, read))
        .await?
        .map_err(|expired| expired.to_string())
        .and_then(|answer| answer);
    match result {
        Ok(()) => Ok(Some(count)),
        Err(reason) if reason.contains(POOL_TLS_SUPERSEDED) => Err(reason),
        Err(reason) => {
            warn!(worker = %Endpoint::redacted_str(url), count, %reason, "Configured engine count could not be confirmed; registering one worker");
            Ok(None)
        }
    }
}

// Bounded below the 10 s `discover_dp_info` step budget so a stalled `GetLoads` never fails registration.
const VLLM_LOCAL_DP_PROBE_MAX_TIMEOUT: Duration = Duration::from_secs(5);

enum LocalDpProbeError {
    Connect(String),
    Rpc(tonic::Status),
}

async fn vllm_local_dp_width<H: WorkflowHost>(
    host: &H,
    url: &str,
    dp: usize,
    dial: &EngineDial,
) -> Result<usize, String> {
    let connector = host.engine_connector();
    dial.check_grpc_with_tls(url, connector.supports_tls())?;
    let deadline = Duration::from_secs(host.registration_settings().health_check_timeout_secs)
        .clamp(Duration::from_secs(1), VLLM_LOCAL_DP_PROBE_MAX_TIMEOUT);
    let read = async {
        let conn = connect_grpc_for_probe(connector.as_ref(), url, RuntimeType::Vllm, dial)
            .await
            .map_err(LocalDpProbeError::Connect)?;
        conn.get_loads().await.map_err(LocalDpProbeError::Rpc)
    };
    let worker = Endpoint::redacted_str(url);
    match grpc_probe(dial, tokio::time::timeout(deadline, read)).await? {
        Ok(Ok(loads)) => {
            if !loads.dp_rank_count_unverified && loads.dp_rank_count >= 1 {
                return Ok((loads.dp_rank_count as usize).min(dp));
            }
            let listed = loads
                .loads
                .iter()
                .map(|row| row.dp_rank)
                .collect::<HashSet<_>>()
                .len();
            if listed >= dp {
                return Ok(dp);
            }
            debug!(
                %worker,
                dp,
                listed,
                "vLLM GetLoads unverified and partial; seeding per-rank window"
            );
            Ok(1)
        }
        Ok(Err(LocalDpProbeError::Rpc(e))) if e.code() == tonic::Code::Unimplemented => {
            debug!(%worker, dp, "vLLM GetLoads unimplemented; seeding per-rank window");
            Ok(1)
        }
        Ok(Err(LocalDpProbeError::Rpc(e))) => {
            warn!(
                %worker,
                dp,
                error = %e,
                "vLLM GetLoads failed during DP discovery; seeding per-rank window"
            );
            Ok(1)
        }
        Ok(Err(LocalDpProbeError::Connect(reason))) if reason.contains(POOL_TLS_SUPERSEDED) => {
            Err(reason)
        }
        Ok(Err(LocalDpProbeError::Connect(reason))) => {
            warn!(
                %worker,
                dp,
                %reason,
                "vLLM GetLoads connect failed during DP discovery; seeding per-rank window"
            );
            Ok(1)
        }
        Err(_) => {
            warn!(
                %worker,
                dp,
                timeout_secs = deadline.as_secs(),
                "vLLM GetLoads timed out during DP discovery; seeding per-rank window"
            );
            Ok(1)
        }
    }
}

/// A read that learned nothing lacks the rank loads too: the step has no later read.
fn missing_rank_loads(loads: &NativeLoads, ranks: usize) -> Option<&'static str> {
    match loads {
        NativeLoads::Available(answer) if answer.names_dp_ranks(ranks) => None,
        NativeLoads::Available(_) => Some("does not name every rank"),
        NativeLoads::Absent => Some("is not served"),
        NativeLoads::Unreadable(FetchFailure::Answer) => Some("answered what is no load report"),
        NativeLoads::Inconclusive(FetchFailure::Answer) => {
            Some("answered with an error status or a body too large to read")
        }
        NativeLoads::Unreadable(_) | NativeLoads::Inconclusive(_) => Some("gave no answer"),
    }
}

fn plain_worker_warning(url: &str, ranks: usize, read: &str) -> String {
    format!(
        "{} reports {ranks} DP ranks, but its load route {ENGINE_LOADS_ROUTE} {read}; registering \
         as a single non-DP worker with no rank pinning (remove the worker and register it \
         again once the route answers by rank)",
        Endpoint::redacted_str(url)
    )
}

pub(super) async fn discover_grpc_dp<H: WorkflowHost>(
    host: &H,
    data: &WorkerRegistrationWorkflowData<H>,
    rank_aware: bool,
) -> WorkflowResult<Option<DpInfo>> {
    let (config, labels) = (&data.config, &data.discovered_labels);
    if !rank_aware {
        let runtime = data
            .detected_runtime_type
            .as_deref()
            .and_then(|s| s.parse::<RuntimeType>().ok())
            .unwrap_or(config.runtime_type);
        let dp = config
            .labels
            .get("dp_size")
            .or_else(|| labels.get("dp_size"))
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 1);
        if runtime != RuntimeType::Vllm || config.labels.contains_key("dp_size_local") {
            return Ok(None);
        }
        let Some(dp) = dp else {
            return Ok(None);
        };
        let guard = data.check_pool_tls_guard(DISCOVER_DP_STEP)?;
        let dial = EngineDial::for_key(config.api_key.as_deref()).with_policy_guard(guard);
        let local = vllm_local_dp_width(host, &config.url, dp, &dial)
            .await
            .map_err(|message| WorkflowError::StepFailed {
                step_id: StepId::new(DISCOVER_DP_STEP),
                message,
            })?;
        return Ok(Some(DpInfo {
            dp_size: local,
            model_id: model_id_from_labels(labels),
        }));
    }
    let guard = data.check_pool_tls_guard(DISCOVER_DP_STEP)?;
    let profile = data
        .detected_runtime_type
        .as_deref()
        .and_then(RuntimeProfile::by_str)
        .filter(|p| p.supports_grpc_dp_width_fallback());
    let mut fallback = None;
    if let (Some(profile), Some(count)) = (profile, config.dp_size) {
        if count > 1 && !labels.contains_key("dp_size") && !labels.contains_key("attn_dp_size") {
            let dial = EngineDial::for_key(config.api_key.as_deref()).with_policy_guard(guard);
            fallback = grpc_fallback_width(host, &config.url, profile.runtime(), count, &dial)
                .await
                .map_err(|message| WorkflowError::StepFailed {
                    step_id: StepId::new(DISCOVER_DP_STEP),
                    message,
                })?;
        }
    }
    Ok(dp_info_of(labels, &config.url, fallback))
}

pub(super) async fn discover_http_dp<H: WorkflowHost>(
    host: &H,
    data: &WorkerRegistrationWorkflowData<H>,
    rank_aware: bool,
) -> WorkflowResult<Option<DpInfo>> {
    let (config, labels) = (&data.config, &data.discovered_labels);
    let runtime = data.detected_runtime_type.as_deref();
    if !rank_aware {
        // HTTP prefill chooses a rank for a bootstrap room within a grouped worker.
        let keep = config.worker_type == WorkerType::Prefill && runtime.is_some_and(reports_dp);
        return Ok(keep
            .then(|| dp_info_of(labels, &config.url, None))
            .flatten());
    }
    if !runtime.is_some_and(reports_dp) {
        debug!(
            "No DP size is read for {} HTTP workers ({}); registering as a single \
             non-DP worker",
            runtime.unwrap_or("unknown"),
            Endpoint::redacted_str(&config.url)
        );
        return Ok(None);
    }
    let Some(info) = dp_info_of(labels, &config.url, config.dp_size) else {
        return Ok(None);
    };
    if info.dp_size <= 1 {
        return Ok(Some(info));
    }
    let (client, base) = data.http_target(DISCOVER_DP_STEP)?;
    let url = base.as_deref().unwrap_or(&config.url);
    let rt = runtime
        .and_then(|id| id.parse().ok())
        .unwrap_or(config.runtime_type);
    let read = WorkerMonitor::<H::Generation>::read_engine_loads(
        host.engine_connector().as_ref(),
        rt,
        &client,
        &http_base_url(url),
        config.api_key.as_deref(),
    )
    .await;
    if let Some(read) = read.and_then(|loads| missing_rank_loads(&loads, info.dp_size)) {
        warn!("{}", plain_worker_warning(&config.url, info.dp_size, read));
        return Ok(None);
    }
    Ok(Some(info))
}

/// Unless the host's connector keeps a load source for it, an HTTP worker of several ranks keeps
/// its shape only if one read of its load route holds a row for every rank; its rank workers read
/// loads there alone.
pub struct DiscoverDpInfoStep;

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRegistrationWorkflowData<H>> for DiscoverDpInfoStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRegistrationWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }

        let config = &context.data.config;
        let host = require_host(context.data.host.as_ref())?;
        let rank_aware = host
            .registration_settings()
            .dp_aware_for(config.worker_type);
        let dp_info = match context
            .data
            .connection_mode
            .or_else(|| rank_aware.then(ConnectionMode::default))
        {
            Some(mode) => {
                registration_transport(mode)
                    .discover_dp(host.as_ref(), &context.data, rank_aware)
                    .await?
            }
            None => None,
        };

        if let Some(dp_info) = &dp_info {
            debug!(
                "Discovered DP size {} for {} (model: {})",
                dp_info.dp_size,
                Endpoint::redacted_str(&config.url),
                dp_info.model_id
            );
        }

        context.data.dp_info = dp_info;
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, error: &WorkflowError) -> bool {
        !is_pool_tls_superseded(error)
    }
}

#[cfg(test)]
mod tests;

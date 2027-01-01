use std::{collections::HashMap, time::Duration};

use async_trait::async_trait;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::{DpInfo, WorkerKind, WorkerRegistrationWorkflowData},
    host::{is_pool_tls_superseded, require_host, WorkflowHost, POOL_TLS_SUPERSEDED},
    reach::{connect_grpc_for_probe, grpc_probe, http_base_url},
    registration::DISCOVER_DP_STEP,
    runtimes::reports_dp,
};
use crate::{
    identity::{
        basic::{ConnectionMode, RuntimeType},
        endpoint::Endpoint,
        running_window::DP_SIZE_LOCAL_LABEL,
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

fn zmq_dp_info(config: &WorkerSpec, labels: &HashMap<String, String>) -> DpInfo {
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
        let labels = &context.data.discovered_labels;
        let dp_info = match context.data.connection_mode {
            // HTTP prefill can still choose a rank for a bootstrap room within a grouped worker, so
            // it needs the reported width without the load probe.
            Some(ConnectionMode::Http)
                if !rank_aware && config.worker_type == WorkerType::Prefill =>
            {
                context
                    .data
                    .detected_runtime_type
                    .as_deref()
                    .filter(|runtime| reports_dp(runtime))
                    .and_then(|_| dp_info_of(labels, &config.url, None))
            }
            _ if !rank_aware => None,
            Some(ConnectionMode::Grpc) => {
                let policy_guard = context.data.check_pool_tls_guard(DISCOVER_DP_STEP)?;
                let fallback = match (
                    context
                        .data
                        .detected_runtime_type
                        .as_deref()
                        .and_then(RuntimeProfile::by_str)
                        .filter(|profile| profile.supports_grpc_dp_width_fallback()),
                    config.dp_size,
                ) {
                    (Some(profile), Some(count))
                        if count > 1
                            && !labels.contains_key("dp_size")
                            && !labels.contains_key("attn_dp_size") =>
                    {
                        let dial = EngineDial::for_key(config.api_key.as_deref())
                            .with_policy_guard(policy_guard);
                        grpc_fallback_width(
                            host.as_ref(),
                            &config.url,
                            profile.runtime(),
                            count,
                            &dial,
                        )
                        .await
                        .map_err(|message| WorkflowError::StepFailed {
                            step_id: StepId::new(DISCOVER_DP_STEP),
                            message,
                        })?
                    }
                    _ => None,
                };
                let info = dp_info_of(labels, &config.url, fallback);
                let is_vllm = context
                    .data
                    .detected_runtime_type
                    .as_deref()
                    .map_or(config.runtime_type == RuntimeType::Vllm, |rt| rt == "vllm");
                let partial_local = is_vllm
                    .then(|| {
                        info.as_ref()
                            .filter(|info| info.dp_size > 1)
                            .and_then(|info| {
                                labels
                                    .get(DP_SIZE_LOCAL_LABEL)
                                    .and_then(|v| v.parse::<usize>().ok())
                                    .filter(|&local| local > 0 && local < info.dp_size)
                                    .map(|local| (info.dp_size, local))
                            })
                    })
                    .flatten();
                if let Some((dp_size, dp_size_local)) = partial_local {
                    warn!(
                        worker = %Endpoint::redacted_str(&config.url),
                        dp_size,
                        dp_size_local,
                        "Partial vLLM DP frontend serves a subset of cluster ranks; \
                         registering as a single grouped worker without rank pinning"
                    );
                    None
                } else {
                    info
                }
            }
            Some(ConnectionMode::Zmq) => Some(zmq_dp_info(config, labels)),
            _ => {
                let runtime = context.data.detected_runtime_type.as_deref();
                if runtime.is_some_and(reports_dp) {
                    match dp_info_of(labels, &config.url, config.dp_size) {
                        Some(info) if info.dp_size > 1 => {
                            let (client, request_base_url) =
                                context.data.http_target(DISCOVER_DP_STEP)?;
                            let request_url = request_base_url.as_deref().unwrap_or(&config.url);
                            let read = WorkerMonitor::<H::Generation>::read_engine_loads(
                                host.engine_connector().as_ref(),
                                runtime
                                    .and_then(|id| id.parse().ok())
                                    .unwrap_or(config.runtime_type),
                                &client,
                                &http_base_url(request_url),
                                config.api_key.as_deref(),
                            )
                            .await;
                            match read.and_then(|loads| missing_rank_loads(&loads, info.dp_size)) {
                                None => Some(info),
                                Some(read) => {
                                    warn!(
                                        "{}",
                                        plain_worker_warning(&config.url, info.dp_size, read)
                                    );
                                    None
                                }
                            }
                        }
                        shape => shape,
                    }
                } else {
                    debug!(
                        "No DP size is read for {} HTTP workers ({}); registering as a single \
                         non-DP worker",
                        runtime.unwrap_or("unknown"),
                        Endpoint::redacted_str(&config.url)
                    );
                    None
                }
            }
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

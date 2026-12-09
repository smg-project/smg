//! The read of a local worker's data-parallel (DP) shape, as a step of its
//! registration.

use std::{collections::HashMap, time::Duration};

use async_trait::async_trait;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::{DpInfo, WorkerKind, WorkerRegistrationWorkflowData},
    host::{is_pool_tls_superseded, require_host, WorkflowHost, POOL_TLS_SUPERSEDED},
    reach::http_base_url,
    registration::DISCOVER_DP_STEP,
    runtimes::reports_dp,
};
use crate::{
    connection::{backend_tls::PoolTlsPolicyGuard, http_client::STALE_POOL_TLS_POLICY},
    identity::{
        basic::{ConnectionMode, RuntimeType},
        endpoint::{grpc_base_url, Endpoint},
    },
    load::{
        counts::FetchFailure,
        monitor::{NativeLoads, WorkerMonitor, ENGINE_LOADS_ROUTE},
    },
    worker::{EngineDial, WorkerSpec, WorkerType},
    UNKNOWN_MODEL_ID,
};

/// The DP info the discovered metadata labels hold, as the metadata read
/// normalized them: none where they name no DP size, an error where they
/// name one that cannot be used (not a number, zero, a product past `usize`).
pub fn dp_info_from_labels(labels: &HashMap<String, String>) -> Result<Option<DpInfo>, String> {
    let width = |name: &str| {
        labels
            .get(name)
            .map(|value| {
                value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid {name} in discovered metadata: {value}"))
            })
            .transpose()
    };
    let dp_size = routing_dp_size(width("dp_size")?, width("attn_dp_size")?)?;

    Ok(dp_size.map(|dp_size| DpInfo {
        dp_size,
        model_id: model_id_from_labels(labels),
    }))
}

/// The routing width of an engine that names `dp_size`, `attn_dp_size` or
/// both: none where it names neither.
fn routing_dp_size(
    dp_size: Option<usize>,
    attn_dp_size: Option<usize>,
) -> Result<Option<usize>, String> {
    if dp_size.is_none() && attn_dp_size.is_none() {
        return Ok(None);
    }
    // A newer engine reports model replicas apart from attention-DP groups;
    // an older one reports its routing width in dp_size alone.
    dp_size
        .unwrap_or(1)
        .checked_mul(attn_dp_size.unwrap_or(1))
        .filter(|&width| width > 0)
        .map(Some)
        .ok_or_else(|| "DP sizes must be positive and their product must fit usize".to_string())
}

/// Best-effort model identity from discovered metadata labels.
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

/// DP info for a ZMQ worker. There is nothing to read: its engines dial in
/// later and serve no metadata route, so the spec's own `dp_size` (N engines
/// dialing one socket set) is the answer. Reporting it lets the creation
/// register one worker per rank.
fn zmq_dp_info(config: &WorkerSpec, labels: &HashMap<String, String>) -> DpInfo {
    DpInfo {
        dp_size: config.dp_size.unwrap_or(1).max(1),
        model_id: model_id_from_labels(labels),
    }
}

/// Use a configured width only when the engine reports none. A reported width
/// of one is authoritative, and malformed metadata still registers a plain worker.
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

/// A vLLM servicer may manage only part of a DP group, including a slice
/// starting above rank zero. Before creating workers at ranks 0..count from a
/// configured count, read its own ranks under the registration probe deadline.
///
/// Propagates `Err` only when `policy_guard` becomes stale (policy superseded);
/// ordinary connect or RPC failures log a warning and fall back to `Ok(None)`.
async fn vllm_fallback_width<H: WorkflowHost>(
    host: &H,
    url: &str,
    count: usize,
    api_key: Option<&str>,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<Option<usize>, String> {
    let check_guard = || {
        if policy_guard.is_some_and(|guard| !guard.is_current()) {
            return Err(format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"));
        }
        Ok(())
    };
    check_guard()?;
    // The worker's key rides the read, as on every call to the worker.
    let dial = api_key.map_or_else(EngineDial::default, |key| {
        EngineDial::default().with_api_key(key)
    });
    let read = async {
        let connection = host
            .engine_connector()
            .connect_grpc_with(&grpc_base_url(url), RuntimeType::Vllm, &dial)
            .await?;
        check_guard()?;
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
    let result = tokio::time::timeout(deadline, read)
        .await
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

/// What one read of an HTTP engine's load route lacks for rank workers: none
/// where it holds a row for every one of the `ranks` the engine's server
/// info counted, else what the read found, as the warning says it. A read
/// that learned nothing lacks them too: the step has no later read.
fn missing_rank_loads(loads: &NativeLoads, ranks: usize) -> Option<&'static str> {
    match loads {
        NativeLoads::Available(answer) if answer.names_dp_ranks(ranks) => None,
        NativeLoads::Available(_) => Some("does not name every rank"),
        NativeLoads::Absent => Some("is not served"),
        NativeLoads::Unreadable(FetchFailure::Answer) => Some("answered what is no load report"),
        // A status that is no success (a server error, a refused key) is the engine's answer
        // too, and so is a success whose body runs past the size the monitor reads.
        NativeLoads::Inconclusive(FetchFailure::Answer) => {
            Some("answered with an error status or a body too large to read")
        }
        // A send or a body read that failed on the way is no answer of the engine's.
        NativeLoads::Unreadable(_) | NativeLoads::Inconclusive(_) => Some("gave no answer"),
    }
}

/// The warning for an HTTP engine at `url` that counts `ranks` and registers
/// as one plain worker: the engine, the route and what one read of it found.
fn plain_worker_warning(url: &str, ranks: usize, read: &str) -> String {
    format!(
        "{} reports {ranks} DP ranks, but its load route {ENGINE_LOADS_ROUTE} {read}; registering \
         as a single non-DP worker with no rank pinning (remove the worker and register it \
         again once the route answers by rank)",
        Endpoint::redacted_str(url)
    )
}

/// Reads a local worker's DP shape when the host exposes ranks for its role.
/// A grouped role needs no rank pin or rank-specific load probe.
///
/// A gRPC worker's shape stands in the labels the metadata read left. An
/// HTTP worker's stands there too, and counts where its runtime's row of the
/// runtime table says its server info reports the size: a worker of any
/// other runtime, or of none detected, is left with no shape whatever its
/// labels hold, since a host that fronts an engine answers with that
/// engine's labels and is one worker. A ZMQ worker's shape is its spec's.
///
/// An HTTP worker of several ranks keeps its shape only where one read of
/// its load route holds a row for every rank. Its rank workers read their
/// loads there alone: without those rows none would report a load or be
/// held back as overloaded. Any other outcome of that read, a failed one
/// too, leaves no shape and is logged, and the plain worker reads the
/// engine's own gauges. The route is not read where the host keeps its own
/// load source for the worker, which then serves each rank's load.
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
            // HTTP prefill can still choose a rank for a bootstrap room within
            // a grouped worker. It needs the reported width, without the load
            // probe that verifies a set of independently registered workers.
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
            // A gRPC worker reports its DP size in its server info, already
            // flattened into the discovered labels. The vLLM wire accepts rank
            // pins independently of its width report. Other servicers either
            // have no pin or advertise a width as their pin capability.
            Some(ConnectionMode::Grpc) => {
                let policy_guard = context.data.check_pool_tls_guard(DISCOVER_DP_STEP)?;
                let fallback = match (
                    context.data.detected_runtime_type.as_deref(),
                    config.dp_size,
                ) {
                    (Some("vllm"), Some(count))
                        if count > 1
                            && !labels.contains_key("dp_size")
                            && !labels.contains_key("attn_dp_size") =>
                    {
                        vllm_fallback_width(
                            host.as_ref(),
                            &config.url,
                            count,
                            config.api_key.as_deref(),
                            policy_guard.as_ref(),
                        )
                        .await
                        .map_err(|message| WorkflowError::StepFailed {
                            step_id: StepId::new(DISCOVER_DP_STEP),
                            message,
                        })?
                    }
                    _ => None,
                };
                dp_info_of(labels, &config.url, fallback)
            }
            // An explicitly sized ZMQ endpoint can expose its ranks immediately.
            // A link whose engines declare the count learns it at the handshake.
            Some(ConnectionMode::Zmq) => Some(zmq_dp_info(config, labels)),
            _ => {
                // Over HTTP the DP size stands in the server info of the
                // runtimes whose row of the table says so, which the
                // metadata read flattened into the labels. No other runtime
                // reports it there, and a runtime nobody detected has no row.
                let runtime = context.data.detected_runtime_type.as_deref();
                if runtime.is_some_and(reports_dp) {
                    match dp_info_of(labels, &config.url, config.dp_size) {
                        // Rank workers read their loads rank by rank. One
                        // read says whether the engine's route names them
                        // all: an outcome, never an error. A host that
                        // keeps its own load source for the engine reads
                        // them there, and the route is not asked.
                        Some(info) if info.dp_size > 1 => {
                            let (client, request_base_url) =
                                context.data.http_target(DISCOVER_DP_STEP)?;
                            let request_url = request_base_url.as_deref().unwrap_or(&config.url);
                            let read = WorkerMonitor::<H::Generation>::read_engine_loads(
                                host.engine_connector().as_ref(),
                                // The runtime the creation gives the worker.
                                runtime
                                    .and_then(|id| id.parse().ok())
                                    .unwrap_or(config.runtime_type),
                                &client,
                                // The base the metadata read asked, which a
                                // poll asks too: a bare address is HTTP.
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

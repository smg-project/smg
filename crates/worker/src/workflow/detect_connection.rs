//! Connection mode detection step.
//!
//! Determines whether a worker communicates via HTTP or gRPC, and for HTTP
//! which version the host speaks to it.
//! This step only answers "HTTP or gRPC?"; which runtime the worker runs is
//! the runtime detection's question.

use std::sync::Arc;

use async_trait::async_trait;
use tracing::{debug, info};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    data::{WorkerKind, WorkerRegistrationWorkflowData},
    host::{
        check_plaintext_inference_pool, is_https_url, is_pool_tls_superseded, registration_client,
        require_host, WorkflowHost,
    },
    reach::{
        http_reachable_where_answered, http_reachable_with, probe_grpc, require_healthy,
        try_grpc_reachable_guarded,
    },
    registration::DETECT_CONNECTION_MODE_STEP,
};
use crate::{
    connection::{backend_tls::PoolTlsPolicyGuard, http_client::LazyHttpClient},
    identity::{
        basic::ConnectionMode, endpoint::Endpoint, metadata::KEYED_GRPC_NEEDS_TLS,
        url_door::ONLY_GRPCS_WORKERS,
    },
    jobs::WorkerJobAsker,
};

/// Detects the connection mode (HTTP or gRPC).
///
/// At a bare address, probe both protocols in parallel and prefer HTTP.
/// With a key, probe gRPC first without it. An address that answers gRPC is
/// refused, or registered without the key when the key is the host's own.
/// The key rides an HTTP probe only after an HTTP server answered one
/// without it on the same HTTP version. The HTTP probe also selects the
/// HTTP version.
/// It does not detect the worker's runtime.
pub struct DetectConnectionModeStep;

/// How the HTTP probe picks the version the host speaks to a worker.
enum HttpVersionPolicy {
    /// `http_pool.http2` was declared, or negotiation does not apply.
    Fixed(bool),
    /// `upstream_http2` on a cleartext URL: probe HTTP/2 prior knowledge and
    /// HTTP/1.1 in parallel and prefer HTTP/2.
    Negotiate,
}

impl HttpVersionPolicy {
    fn resolve(url: &str, declared: Option<bool>, upstream_http2: bool) -> Self {
        match declared {
            Some(http2) => Self::Fixed(http2),
            // TLS negotiates the version via ALPN; prior knowledge would pin it.
            None if upstream_http2 && !is_https_url(url) => Self::Negotiate,
            None => Self::Fixed(false),
        }
    }
}

/// A reachable HTTP worker: the version it answered, the hot-reloadable cache
/// slot to keep, any SNI-origin dial base URL paired with an IP-pinned TLS
/// client, and any live `InferencePool` TLS policy guard.
struct HttpProbe {
    http2: bool,
    slot: Arc<LazyHttpClient>,
    request_base_url: Option<String>,
    policy_guard: Option<PoolTlsPolicyGuard>,
}

/// The refusal of a keyed address that names no transport and has a query or a fragment.
/// It names only the schemes a keyed worker can register under: a keyed `grpc://` or `grpcs://`
/// address is refused.
const KEYED_ADDRESS_NEEDS_TRANSPORT: &str = "an address with an API key and a query \
     or fragment must name its transport (http:// or https://); a gRPC worker registers \
     without an API key.";

/// Who the HTTP probe may send the key to.
#[derive(Clone, Copy)]
enum KeyTo {
    /// Any worker that answers: the address names HTTP, or there is no key.
    Any,
    /// Only a worker an HTTP server answered for without the key, on the same HTTP version:
    /// the address names no transport.
    HttpAnswerer,
}

/// One health probe on `client`, the key sent only as `key_to` allows.
async fn reach_http(
    url: &str,
    timeout: u64,
    client: &reqwest::Client,
    key: Option<&str>,
    key_to: KeyTo,
) -> Result<(), String> {
    match (key, key_to) {
        (Some(key), KeyTo::HttpAnswerer) => {
            http_reachable_where_answered(url, timeout, client, key).await
        }
        _ => http_reachable_with(url, timeout, client, key).await,
    }
}

async fn probe_http<H: WorkflowHost>(
    host: &H,
    data: &WorkerRegistrationWorkflowData<H>,
    timeout: u64,
    key_to: KeyTo,
) -> Result<HttpProbe, String> {
    let config = &data.config;
    let policy = HttpVersionPolicy::resolve(
        &config.url,
        config.http_pool.http2,
        host.registration_settings().upstream_http2,
    );
    let key = config.api_key.as_deref();
    let expected_digest = data.expected_pool_tls_digest;
    match policy {
        HttpVersionPolicy::Fixed(http2) => {
            let target = registration_client(host, config, http2, expected_digest)?;
            let probe_url = target.request_base_url.as_deref().unwrap_or(&config.url);
            reach_http(probe_url, timeout, &target.client, key, key_to).await?;
            Ok(HttpProbe {
                http2,
                slot: target.slot,
                request_base_url: target.request_base_url,
                policy_guard: target.policy_guard,
            })
        }
        HttpVersionPolicy::Negotiate => {
            let h2 = registration_client(host, config, true, expected_digest)?;
            let h1 = registration_client(host, config, false, expected_digest)?;
            let h2_url = h2.request_base_url.as_deref().unwrap_or(&config.url);
            let h1_url = h1.request_base_url.as_deref().unwrap_or(&config.url);
            let (h2_result, h1_result) = tokio::join!(
                reach_http(h2_url, timeout, &h2.client, key, key_to),
                reach_http(h1_url, timeout, &h1.client, key, key_to)
            );
            match (h2_result, h1_result) {
                (Ok(()), _) => Ok(HttpProbe {
                    http2: true,
                    slot: h2.slot,
                    request_base_url: h2.request_base_url,
                    policy_guard: h2.policy_guard,
                }),
                (Err(h2_err), Ok(())) => {
                    debug!(
                        worker = %Endpoint::redacted_str(&config.url),
                        error = %h2_err,
                        "HTTP/2 prior-knowledge probe failed; staying on HTTP/1.1"
                    );
                    Ok(HttpProbe {
                        http2: false,
                        slot: h1.slot,
                        request_base_url: h1.request_base_url,
                        policy_guard: h1.policy_guard,
                    })
                }
                (Err(h2_err), Err(h1_err)) => Err(format!("HTTP/2: {h2_err}; HTTP/1.1: {h1_err}")),
            }
        }
    }
}

fn record_http<H: WorkflowHost>(
    context: &mut WorkflowContext<WorkerRegistrationWorkflowData<H>>,
    probe: HttpProbe,
) {
    context.data.http2 = Some(probe.http2);
    context.data.http_client_handle = Some(probe.slot.client());
    context.data.http_client_slot = Some(probe.slot);
    context.data.http_request_base_url = probe.request_base_url;
    context.data.pool_tls_policy_guard = probe.policy_guard;
}

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRegistrationWorkflowData<H>> for DetectConnectionModeStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRegistrationWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        let host = require_host(context.data.host.as_ref())?.clone();
        // A host that requires TLS to its workers registers `grpcs://`
        // workers and no other. This step runs in every registration, so
        // the refusal stands behind every way an address arrives (a way
        // that writes the address itself, a discovered pod's, passes no
        // worker URL door) and before any dial of this crate's steps. A
        // host that puts a step of its own ahead of this one, and dials
        // there, refuses there as well.
        if host.registration_settings().tls_only && !context.data.config.url.starts_with("grpcs://")
        {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new(DETECT_CONNECTION_MODE_STEP),
                message: format!(
                    "worker {}: {ONLY_GRPCS_WORKERS}",
                    Endpoint::redacted_str(&context.data.config.url)
                ),
            });
        }
        if context.data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }

        let connector = host.engine_connector();
        let config = &context.data.config;

        let url = config.url.clone();
        // The address as the step's lines and messages write it: a secret in
        // its userinfo masked.
        let shown = Endpoint::redacted_str(&url);
        debug!(
            "Detecting connection mode for {shown} (timeout: {:?}s, max_attempts: {})",
            config.health.timeout_secs, config.max_connection_attempts
        );

        let timeout = config
            .health
            .timeout_secs
            .unwrap_or_else(|| host.registration_settings().health_check_timeout_secs);

        let failed = |message: String| WorkflowError::StepFailed {
            step_id: StepId::new(DETECT_CONNECTION_MODE_STEP),
            message,
        };
        config
            .check_key()
            .map_err(|reason| failed(reason.to_owned()))?;
        let connection_mode = if let Some(connection_mode) = ConnectionMode::from_url(&url) {
            let result = match connection_mode {
                ConnectionMode::Http => {
                    match probe_http(host.as_ref(), &context.data, timeout, KeyTo::Any).await {
                        Ok(probe) => {
                            record_http(context, probe);
                            Ok(())
                        }
                        Err(err) => Err(err),
                    }
                }
                ConnectionMode::Grpc => {
                    match check_plaintext_inference_pool(host.as_ref(), &context.data.config) {
                        Ok(guard) => {
                            let res = try_grpc_reachable_guarded(
                                connector.as_ref(),
                                &url,
                                timeout,
                                guard.as_ref(),
                            )
                            .await;
                            if res.is_ok() {
                                context.data.pool_tls_policy_guard = guard;
                            }
                            res
                        }
                        Err(err) => Err(err),
                    }
                }
                // The host binds the ZMQ sockets and the engine dials in, so there is
                // no endpoint to probe before binding; an explicit ipc:// URL is
                // taken as reachable.
                ConnectionMode::Zmq => Ok(()),
            };

            if let Err(err) = result {
                return Err(WorkflowError::StepFailed {
                    step_id: StepId::new(DETECT_CONNECTION_MODE_STEP),
                    message: format!(
                        "{connection_mode} health check failed for explicitly configured worker URL {shown}: {err}"
                    ),
                });
            }
            debug!("{shown} explicitly configured as {connection_mode}");
            connection_mode
        } else if config.api_key.is_some() {
            // The keyless request that learns the transport cannot carry the query or fragment
            // (either may hold a credential), so it could not show where the keyed request goes.
            if url.contains(['?', '#']) {
                return Err(failed(format!("{shown}: {KEYED_ADDRESS_NEEDS_TRANSPORT}")));
            }
            let grpc = match check_plaintext_inference_pool(host.as_ref(), config) {
                Ok(guard) => probe_grpc(connector.as_ref(), &url, timeout, guard.as_ref(), Ok)
                    .await
                    .map(|answer| (answer, guard)),
                Err(err) => Err(err),
            };
            match grpc {
                Ok((answer, guard))
                    if host.withholds_its_key_from_grpc()
                        && matches!(
                            context.data.asker,
                            WorkerJobAsker::Startup | WorkerJobAsker::Discovery
                        ) =>
                {
                    require_healthy(&answer).map_err(|err| failed(format!("{shown}: {err}")))?;
                    debug!("{shown} detected as gRPC; registered without the host's key");
                    context.data.config.api_key = None;
                    context.data.pool_tls_policy_guard = guard;
                    ConnectionMode::Grpc
                }
                Ok(_) => {
                    return Err(failed(format!(
                        "{shown} answers gRPC: {KEYED_GRPC_NEEDS_TLS}"
                    )));
                }
                Err(grpc_err) => {
                    let probe = probe_http(host.as_ref(), &context.data, timeout, KeyTo::HttpAnswerer)
                        .await
                        .map_err(|http_err| {
                            failed(format!(
                                "Both HTTP and gRPC health checks failed for {shown}: HTTP: {http_err}, gRPC: {grpc_err}"
                            ))
                        })?;
                    debug!("{shown} detected as HTTP");
                    record_http(context, probe);
                    ConnectionMode::Http
                }
            }
        } else {
            let grpc_guard = check_plaintext_inference_pool(host.as_ref(), &context.data.config);
            let (http_result, grpc_result) = tokio::join!(
                probe_http(host.as_ref(), &context.data, timeout, KeyTo::Any),
                async {
                    match &grpc_guard {
                        Ok(guard) => {
                            try_grpc_reachable_guarded(
                                connector.as_ref(),
                                &url,
                                timeout,
                                guard.as_ref(),
                            )
                            .await
                        }
                        Err(err) => Err(err.clone()),
                    }
                }
            );

            match (http_result, grpc_result) {
                (Ok(probe), _) => {
                    debug!("{shown} detected as HTTP");
                    record_http(context, probe);
                    ConnectionMode::Http
                }
                (_, Ok(())) => {
                    debug!("{shown} detected as gRPC");
                    if let Ok(guard) = grpc_guard {
                        context.data.pool_tls_policy_guard = guard;
                    }
                    ConnectionMode::Grpc
                }
                (Err(http_err), Err(grpc_err)) => {
                    return Err(WorkflowError::StepFailed {
                        step_id: StepId::new(DETECT_CONNECTION_MODE_STEP),
                        message: format!(
                            "Both HTTP and gRPC health checks failed for {shown}: HTTP: {http_err}, gRPC: {grpc_err}"
                        ),
                    });
                }
            }
        };

        if let Some(http2) = context
            .data
            .http2
            .filter(|_| host.registration_settings().upstream_http2)
        {
            info!(worker = %shown, http2, "resolved worker HTTP version");
        }
        context.data.connection_mode = Some(connection_mode);
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, error: &WorkflowError) -> bool {
        let keyed_grpc = matches!(
            error,
            WorkflowError::StepFailed { message, .. }
                if message.contains(KEYED_GRPC_NEEDS_TLS)
                    || message.contains(KEYED_ADDRESS_NEEDS_TRANSPORT)
        );
        !keyed_grpc && !is_pool_tls_superseded(error) && !refuses_a_plain_worker(error)
    }
}

/// Whether `error` is this step's refusal of a worker that is no `grpcs://`
/// one, on a host that requires TLS to its workers. The host's settings
/// and the worker's address are the same at every attempt, so the refusal
/// is final.
fn refuses_a_plain_worker(error: &WorkflowError) -> bool {
    matches!(
        error,
        WorkflowError::StepFailed { message, .. } if message.contains(ONLY_GRPCS_WORKERS)
    )
}

#[cfg(test)]
mod tests;

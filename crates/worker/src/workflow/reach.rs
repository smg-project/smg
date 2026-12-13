//! How a registration reaches a worker before it knows what the worker is:
//! the addresses its probes ask, the HTTP probe and the gRPC reach.

use std::{future::Future, time::Duration};

use futures::stream::{FuturesUnordered, StreamExt};
use reqwest::{
    header::{HeaderMap, CONTENT_TYPE},
    Client,
};

use super::{
    host::POOL_TLS_SUPERSEDED,
    runtimes::{listed, GRPC_RUNTIMES},
};
use crate::{
    connection::{
        backend_tls::PoolTlsPolicyGuard,
        engine::{EngineConnector, HealthAnswer},
        http_client::STALE_POOL_TLS_POLICY,
    },
    identity::{
        basic::RuntimeType,
        endpoint::{strip_protocol, strip_scheme, Endpoint},
    },
    worker::EngineDial,
};

/// The scheme `url` starts with, lowercased: a word of scheme characters
/// (RFC 3986's, a digit or a sign first too, and the empty word) before a
/// `://`, as every scheme the address type knows is.
/// An address that starts with no such word has no scheme, as the address
/// type reads it. A `://` further in belongs to its path or its query, and
/// what stands before it may hold a userinfo, which a refusal would name.
fn url_scheme(url: &str) -> Option<String> {
    let (word, _) = url.split_once("://")?;
    word.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        .then(|| word.to_ascii_lowercase())
}

/// Ensure URL has an HTTP(S) scheme — handles bare `host:port` and gRPC inputs.
pub fn http_base_url(url: &str) -> String {
    if strip_scheme(url, "http://").is_some() || strip_scheme(url, "https://").is_some() {
        url.trim_end_matches('/').to_string()
    } else {
        format!("http://{}", strip_protocol(url).trim_end_matches('/'))
    }
}

/// The URL of the worker's HTTP health route. Keep the worker's HTTP or
/// HTTPS scheme and use HTTP for an address without a scheme. Refuse any
/// other scheme and mask credentials in the error.
pub fn http_health_url(url: &str) -> Result<String, String> {
    match url_scheme(url).as_deref() {
        Some("http") | Some("https") => Ok(format!("{}/health", url.trim_end_matches('/'))),
        // The refusals name the address masked: on the detection step's
        // auto-detect arm (a URL whose scheme names no mode) a scheme neither
        // probe accepts ends in the step's failure message, which a log line
        // carries.
        Some("grpc") | Some("grpcs") => Err(format!(
            "HTTP health check does not accept gRPC URL scheme: {}",
            Endpoint::redacted_str(url)
        )),
        Some(scheme) => Err(format!(
            "HTTP health check does not accept URL scheme '{scheme}': {}",
            Endpoint::redacted_str(url)
        )),
        None => Ok(format!("http://{}/health", url.trim_end_matches('/'))),
    }
}

/// The address the gRPC reach dials for `url`: `url` itself under a gRPC
/// scheme, or under `grpc://` for an address with none. A scheme the reach
/// does not take is refused, the address masked.
pub fn grpc_reachable_url(url: &str) -> Result<String, String> {
    match url_scheme(url).as_deref() {
        Some("grpc") | Some("grpcs") => Ok(url.trim_end_matches('/').to_string()),
        Some("http") | Some("https") => Err(format!(
            "gRPC health check does not accept HTTP URL scheme: {}",
            Endpoint::redacted_str(url)
        )),
        Some(scheme) => Err(format!(
            "gRPC health check does not accept URL scheme '{scheme}': {}",
            Endpoint::redacted_str(url)
        )),
        None => Ok(format!("grpc://{}", url.trim_end_matches('/'))),
    }
}

/// The content type every gRPC answer starts with, whatever codec it names
/// behind it (`application/grpc+proto`, say).
const GRPC_CONTENT_TYPE: &[u8] = b"application/grpc";

/// The header a gRPC server states its own status in.
const GRPC_STATUS: &str = "grpc-status";

/// What the HTTP probe says of a 2xx answer that is a gRPC server's.
const GRPC_ANSWER: &str = "Health check failed: the answer is a gRPC server's, by its headers";

/// Whether an answer under `headers` is a gRPC server's: its content type
/// is a gRPC one, in any case, or it states a gRPC status. A gRPC server
/// answers a path it does not serve with the HTTP status 200 and states its
/// refusal in those headers, so the HTTP status alone reads its port as an
/// HTTP worker's.
fn answers_grpc(headers: &HeaderMap) -> bool {
    let grpc_content = headers.get(CONTENT_TYPE).is_some_and(|content| {
        let head = content.as_bytes().get(..GRPC_CONTENT_TYPE.len());
        head.is_some_and(|head| head.eq_ignore_ascii_case(GRPC_CONTENT_TYPE))
    });
    grpc_content || headers.contains_key(GRPC_STATUS)
}

/// Try HTTP health check (2xx response required). A 2xx answer that is a
/// gRPC server's by its headers, its content type or its own status, is
/// refused: the port is no HTTP worker's. It sends no API key: a
/// registration that holds the worker's key sends it on its own probes.
pub async fn try_http_reachable(
    url: &str,
    timeout_secs: u64,
    client: &Client,
) -> Result<(), String> {
    http_reachable_with(url, timeout_secs, client, None).await
}

/// [`try_http_reachable`] with the worker's API key, where its registration
/// states one. The key is sent as a bearer token, as on every later request
/// to the worker, so an engine whose health route asks for the key answers
/// the check. The error names the status and no part of the request.
pub async fn http_reachable_with(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
) -> Result<(), String> {
    let health_url = http_health_url(url)?;
    reachable_at(&health_url, timeout_secs, client, api_key).await
}

/// The health probe of [`http_reachable_with`], sent to `health_url` as it stands.
async fn reachable_at(
    health_url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
) -> Result<(), String> {
    let timeout = Duration::from_secs(timeout_secs);
    let mut request = client.get(health_url).timeout(timeout);
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    }

    let answer = request
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| format!("Health check failed: {}", e.without_url()))?;
    // The client follows no redirect: a redirect answer is no health answer.
    if !answer.status().is_success() {
        return Err(format!(
            "Health check failed: HTTP status {}",
            answer.status()
        ));
    }
    if answers_grpc(answer.headers()) {
        return Err(GRPC_ANSWER.to_string());
    }

    Ok(())
}

/// The health route of `url`, parsed: `/health` joined to the address's path, the userinfo
/// kept. The caller refuses a keyed address with a query or a fragment, so the route is the one
/// the worker's later health checks use. A scheme the HTTP probe does not take is refused.
fn parsed_health_url(url: &str) -> Result<url::Url, String> {
    // It refuses any scheme but HTTP's and HTTPS's, the address masked.
    http_health_url(url)?;
    let address = match url_scheme(url) {
        Some(_) => url.to_owned(),
        None => format!("http://{url}"),
    };
    let mut health = url::Url::parse(&address).map_err(|_| {
        format!(
            "Health check failed: invalid URL {}",
            Endpoint::redacted_str(url)
        )
    })?;
    health.set_fragment(None);
    let path = format!("{}/health", health.path().trim_end_matches('/'));
    health.set_path(&path);
    Ok(health)
}

/// Whether an HTTP server, not a gRPC one, answers `health` with any status. The request
/// carries no credential: no key, no userinfo and no query.
async fn answers_http(health: &url::Url, timeout_secs: u64, client: &Client) -> Result<(), String> {
    let mut health = health.clone();
    // Setting them fails only on an address that cannot hold a userinfo, which has none.
    let _ = health.set_username("");
    let _ = health.set_password(None);
    health.set_query(None);
    let answer = client
        .get(health)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .map_err(|e| format!("Health check failed: {}", e.without_url()))?;
    if answers_grpc(answer.headers()) {
        return Err(GRPC_ANSWER.to_string());
    }
    Ok(())
}

/// The keyed probe of an address that names no transport: a keyless request first learns that
/// an HTTP server, not a gRPC one, answers the health route, so a registration learns the
/// transport before it sends a credential; then the request with `api_key` goes to that same
/// route, both built from one parsed URL.
pub(super) async fn http_reachable_where_answered(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: &str,
) -> Result<(), String> {
    let health = parsed_health_url(url)?;
    answers_http(&health, timeout_secs, client).await?;
    reachable_at(health.as_str(), timeout_secs, client, Some(api_key)).await
}

/// One gRPC health RPC to the engine at `grpc_url`, spoken to as `runtime`
/// through `connector`: its answer, healthy or not, or why there was none
/// (the endpoint unreachable, the RPC failed or timed out, another runtime's
/// service there). An answer identifies the runtime whatever it says about
/// the engine; the runtime detection reads it so.
pub async fn grpc_health_answer(
    connector: &dyn EngineConnector,
    grpc_url: &str,
    timeout_secs: u64,
    runtime: RuntimeType,
) -> Result<HealthAnswer, String> {
    let dial = EngineDial::default();
    grpc_health_answer_guarded(connector, grpc_url, timeout_secs, runtime, &dial, None).await
}

/// [`grpc_health_answer`] over a connection made with `dial`, whose API key
/// rides the call, under the pool's TLS policy where `policy_guard` holds one.
pub(super) async fn grpc_health_answer_guarded(
    connector: &dyn EngineConnector,
    grpc_url: &str,
    timeout_secs: u64,
    runtime: RuntimeType,
    dial: &EngineDial,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<HealthAnswer, String> {
    if policy_guard.is_some_and(|guard| !guard.is_current()) {
        return Err(format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"));
    }
    let connect_future = connector.connect_grpc_with(grpc_url, runtime, dial);
    let connection = tokio::time::timeout(Duration::from_secs(timeout_secs), connect_future)
        .await
        .map_err(|_| "gRPC connection timeout".to_string())?
        .map_err(|e| format!("gRPC connection failed: {e}"))?;
    if policy_guard.is_some_and(|guard| !guard.is_current()) {
        return Err(format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"));
    }

    let health_future = connection.health_answer();
    tokio::time::timeout(Duration::from_secs(timeout_secs), health_future)
        .await
        .map_err(|_| "gRPC health check timeout".to_string())?
        .map_err(|e| format!("gRPC health check failed: {e}"))
}

/// Perform a single gRPC health check with a specific runtime: the
/// engine answered on that runtime's service and reports itself healthy.
///
/// The answer counts, not only the RPC: an engine that reports itself not
/// healthy (a servicer that bound its port while its engine still loads the
/// model answers so, as does one that is draining) is not reachable yet, as
/// an HTTP engine whose health route answers an error status is not. The
/// startup detection keeps polling until the engine can serve, instead of
/// admitting a worker whose every request would fail until then.
async fn do_grpc_health_check(
    connector: &dyn EngineConnector,
    grpc_url: &str,
    timeout_secs: u64,
    runtime: RuntimeType,
    dial: &EngineDial,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<(), String> {
    let response = grpc_health_answer_guarded(
        connector,
        grpc_url,
        timeout_secs,
        runtime,
        dial,
        policy_guard,
    )
    .await?;
    if !response.healthy {
        return Err(not_healthy_error(&response.message));
    }

    Ok(())
}

/// The error for a health answer that says the engine is not healthy, with
/// the engine's own reason when it gives one.
fn not_healthy_error(message: &str) -> String {
    let message = message.trim();
    if message.is_empty() {
        "gRPC health check reports the engine not healthy".to_string()
    } else {
        format!("gRPC health check reports the engine not healthy: {message}")
    }
}

/// Dial the endpoint once to decide whether it is worth probing per-runtime.
///
/// Every runtime's client dials the same authority, so an endpoint that
/// cannot be reached at the transport level fails one identical connect a
/// runtime. One dial answers that question, which matters during a mass
/// worker registration: an unready worker that black-holes SYN would
/// otherwise hold one in-flight socket a runtime per attempt instead of one.
async fn grpc_transport_reachable(
    connector: &dyn EngineConnector,
    grpc_url: &str,
    timeout_secs: u64,
) -> Result<(), String> {
    let timeout = Duration::from_secs(timeout_secs);
    let connect_future = connector.dial_grpc(grpc_url, timeout);

    // The dial bounds its own connect with the timeout. Keep an outer
    // deadline as a safety net for the rest of the channel's setup.
    tokio::time::timeout(timeout, connect_future)
        .await
        .map_err(|_| "gRPC connection timeout".to_string())?
        .map_err(|e| format!("gRPC connection failed: {e}"))?;
    Ok(())
}

async fn first_success_or_all_errors<F>(
    mut checks: FuturesUnordered<F>,
    runtimes: &[RuntimeType],
) -> Result<(), String>
where
    F: Future<Output = (usize, Result<(), String>)>,
{
    let mut errors = vec![None; runtimes.len()];

    while let Some((index, result)) = checks.next().await {
        match result {
            Ok(()) => return Ok(()),
            Err(error) => {
                if let Some(slot) = errors.get_mut(index) {
                    *slot = Some(error);
                }
            }
        }
    }

    let details = runtimes
        .iter()
        .enumerate()
        .map(|(index, runtime)| match errors[index].as_deref() {
            Some(error) => format!("{runtime}={error}"),
            None => format!("{runtime}=health check did not complete"),
        })
        .collect::<Vec<_>>()
        .join(", ");

    Err(format!(
        "gRPC not reachable (tried {}): {details}",
        listed(runtimes)
    ))
}

/// Check if gRPC is reachable by trying all known runtimes in parallel,
/// through `connector`.
///
/// Which runtime answers is the runtime detection's question. This one is:
/// does this endpoint speak gRPC at all?
///
/// The per-runtime fan-out is gated behind a single transport probe so an
/// unreachable endpoint costs one connect rather than one a runtime.
/// The remaining runtime probes are cancelled after the first success.
/// `timeout_secs` bounds the gate and fan-out together, not each phase.
pub async fn try_grpc_reachable(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
) -> Result<(), String> {
    try_grpc_reachable_with(connector, url, timeout_secs, &EngineDial::default()).await
}

/// [`try_grpc_reachable`] with what the dial brings beside the address: the
/// worker's API key rides each health call, as on every later call to the
/// worker, so an engine that asks for the key answers the check. The
/// transport probe asks the server nothing and sends no key.
pub async fn try_grpc_reachable_with(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
    dial: &EngineDial,
) -> Result<(), String> {
    try_grpc_reachable_guarded(connector, url, timeout_secs, dial, None).await
}

pub(super) async fn try_grpc_reachable_guarded(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
    dial: &EngineDial,
    policy_guard: Option<&PoolTlsPolicyGuard>,
) -> Result<(), String> {
    let grpc_url = grpc_reachable_url(url)?;
    let timeout = Duration::from_secs(timeout_secs);

    let reachability = Box::pin(async {
        if policy_guard.is_some_and(|guard| !guard.is_current()) {
            return Err(format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"));
        }
        grpc_transport_reachable(connector, &grpc_url, timeout_secs).await?;
        if policy_guard.is_some_and(|guard| !guard.is_current()) {
            return Err(format!("{STALE_POOL_TLS_POLICY} ({POOL_TLS_SUPERSEDED})"));
        }

        let checks = FuturesUnordered::new();
        for (index, runtime) in GRPC_RUNTIMES.iter().copied().enumerate() {
            let grpc_url = &grpc_url;
            checks.push(async move {
                (
                    index,
                    do_grpc_health_check(
                        connector,
                        grpc_url,
                        timeout_secs,
                        runtime,
                        dial,
                        policy_guard,
                    )
                    .await,
                )
            });
        }

        first_success_or_all_errors(checks, &GRPC_RUNTIMES).await
    });

    tokio::time::timeout(timeout, reachability)
        .await
        .map_err(|_| "gRPC reachability timeout".to_string())?
}

#[cfg(test)]
mod tests;

use std::{future::Future, sync::Arc, time::Duration};

use futures::stream::{FuturesUnordered, StreamExt};
use reqwest::{Client, StatusCode};

use super::{
    host::POOL_TLS_SUPERSEDED,
    runtimes::{listed, GRPC_RUNTIMES},
};
use crate::{
    connection::{
        engine::{EngineConnection, EngineConnector, HealthAnswer},
        http_client::answers_grpc,
    },
    identity::{
        basic::RuntimeType,
        endpoint::{grpc_base_url, strip_protocol, strip_scheme, Endpoint},
        metadata::http_route_url,
    },
    worker::EngineDial,
};

// 30 years in seconds, matching Tokio's safe timer ceiling.
const MAX_PROBE_TIMEOUT_SECS: u64 = 946_080_000;

fn probe_timeout(timeout_secs: u64) -> Duration {
    Duration::from_secs(timeout_secs.min(MAX_PROBE_TIMEOUT_SECS))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UrlScheme<'a> {
    None,
    Valid(&'a str),
    Invalid,
}

/// A `://` after `/`, `?`, or `#` belongs to the path, query, or fragment; anything else before
/// `://` must be a valid RFC 3986 scheme or is rejected as malformed.
fn url_scheme(url: &str) -> UrlScheme<'_> {
    let Some((word, _)) = url.split_once("://") else {
        return UrlScheme::None;
    };
    if word.bytes().any(|b| matches!(b, b'/' | b'?' | b'#')) {
        return UrlScheme::None;
    }
    let mut bytes = word.bytes();
    if bytes.next().is_some_and(|b| b.is_ascii_alphabetic())
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        UrlScheme::Valid(word)
    } else {
        UrlScheme::Invalid
    }
}

/// `url` with an HTTP(S) scheme: kept when it has one, else `http://` in place of a gRPC scheme or
/// none.
pub fn http_base_url(url: &str) -> String {
    let url = if url.contains(['?', '#']) {
        url
    } else {
        url.trim_end_matches('/')
    };
    if strip_scheme(url, "http://").is_some() || strip_scheme(url, "https://").is_some() {
        url.to_string()
    } else {
        format!("http://{}", strip_protocol(url))
    }
}

/// The URL of the worker's HTTP `/health` route, or an error when `url` has a non-HTTP or
/// malformed scheme.
pub fn http_health_url(url: &str) -> Result<String, String> {
    match url_scheme(url) {
        UrlScheme::Valid(s)
            if s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https") =>
        {
            Ok(http_route_url(url, "/health"))
        }
        UrlScheme::Valid(s)
            if s.eq_ignore_ascii_case("grpc") || s.eq_ignore_ascii_case("grpcs") =>
        {
            Err(format!(
                "HTTP health check does not accept gRPC URL scheme: {}",
                Endpoint::redacted_str(url)
            ))
        }
        UrlScheme::Valid(scheme) => Err(format!(
            "HTTP health check does not accept URL scheme '{}': {}",
            scheme.to_ascii_lowercase(),
            Endpoint::redacted_str(url)
        )),
        UrlScheme::Invalid => Err(format!(
            "HTTP health check does not accept malformed URL scheme: {}",
            Endpoint::redacted_str(url)
        )),
        UrlScheme::None => Ok(http_route_url(&format!("http://{url}"), "/health")),
    }
}

/// The gRPC address to dial for `url`: `url` itself under a gRPC scheme, under `grpc://` when it
/// has none, else an error.
pub fn grpc_reachable_url(url: &str) -> Result<String, String> {
    match url_scheme(url) {
        UrlScheme::Valid(s)
            if s.eq_ignore_ascii_case("grpc") || s.eq_ignore_ascii_case("grpcs") =>
        {
            Ok(url.trim_end_matches('/').to_string())
        }
        UrlScheme::Valid(s)
            if s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https") =>
        {
            Err(format!(
                "gRPC health check does not accept HTTP URL scheme: {}",
                Endpoint::redacted_str(url)
            ))
        }
        UrlScheme::Valid(scheme) => Err(format!(
            "gRPC health check does not accept URL scheme '{}': {}",
            scheme.to_ascii_lowercase(),
            Endpoint::redacted_str(url)
        )),
        UrlScheme::Invalid => Err(format!(
            "gRPC health check does not accept malformed URL scheme: {}",
            Endpoint::redacted_str(url)
        )),
        UrlScheme::None => Ok(format!("grpc://{}", url.trim_end_matches('/'))),
    }
}

const GRPC_ANSWER: &str = "Health check failed: the answer is a gRPC server's, by its headers";

/// Ok when a GET of the worker's HTTP `/health` route answers 2xx from a server that is not gRPC.
pub async fn try_http_reachable(
    url: &str,
    timeout_secs: u64,
    client: &Client,
) -> Result<(), String> {
    http_reachable_with(url, timeout_secs, client, None).await
}

/// [`try_http_reachable`] with the worker's API key, where its registration states one.
pub async fn http_reachable_with(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
) -> Result<(), String> {
    reachable_at(parsed_health_url(url)?, timeout_secs, client, api_key).await
}

async fn reachable_at(
    health_url: url::Url,
    timeout_secs: u64,
    client: &Client,
    api_key: Option<&str>,
) -> Result<(), String> {
    let timeout = probe_timeout(timeout_secs);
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

fn parsed_health_url(url: &str) -> Result<url::Url, String> {
    url::Url::parse(&http_health_url(url)?).map_err(|_| {
        format!(
            "Health check failed: invalid URL {}",
            Endpoint::redacted_str(url)
        )
    })
}

/// A gRPC listener may reject the keyless GET with 415 and no gRPC headers.
async fn answers_http(health: &url::Url, timeout_secs: u64, client: &Client) -> Result<(), String> {
    let mut health = health.clone();
    let _ = health.set_username("");
    let _ = health.set_password(None);
    health.set_query(None);
    let answer = client
        .get(health)
        .timeout(probe_timeout(timeout_secs))
        .send()
        .await
        .map_err(|e| format!("Health check failed: {}", e.without_url()))?;
    if answers_grpc(answer.headers()) {
        return Err(GRPC_ANSWER.to_string());
    }
    let status = answer.status();
    if !status.is_success() && !matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
        return Err(format!("Health check failed: HTTP status {status}"));
    }
    Ok(())
}

/// A keyless request first learns that an HTTP server answers, so a registration learns the
/// transport before it sends a credential.
pub(super) async fn http_reachable_where_answered(
    url: &str,
    timeout_secs: u64,
    client: &Client,
    api_key: &str,
) -> Result<(), String> {
    let health = parsed_health_url(url)?;
    answers_http(&health, timeout_secs, client).await?;
    reachable_at(health, timeout_secs, client, Some(api_key)).await
}

/// Returns the engine's answer, healthy or not; an answer identifies the runtime whatever it says
/// about the engine.
pub async fn grpc_health_answer(
    connector: &dyn EngineConnector,
    grpc_url: &str,
    timeout_secs: u64,
    runtime: RuntimeType,
) -> Result<HealthAnswer, String> {
    let dial = EngineDial::default();
    grpc_health_answer_guarded(connector, grpc_url, timeout_secs, runtime, &dial).await
}

// A revoked policy ends registration even if the probe failed, timed out or allows a fallback.
pub(super) async fn grpc_probe<T>(
    dial: &EngineDial,
    probe: impl Future<Output = T>,
) -> Result<T, String> {
    let current = || {
        dial.policy_guard().map_or(Ok(()), |policy| {
            policy
                .check()
                .map_err(|e| format!("{e} ({POOL_TLS_SUPERSEDED})"))
        })
    };
    current()?;
    let result = probe.await;
    current()?;
    Ok(result)
}

/// Connects to the gRPC engine at `url` for a probe, refused when `dial` may not send its key to
/// `url` or its live TLS policy no longer holds.
pub async fn connect_grpc_for_probe(
    connector: &dyn EngineConnector,
    url: &str,
    runtime: RuntimeType,
    dial: &EngineDial,
) -> Result<Arc<dyn EngineConnection>, String> {
    dial.check_grpc_with_tls(url, connector.supports_tls())?;
    grpc_probe(
        dial,
        connector.connect_grpc_with(&grpc_base_url(url), runtime, dial),
    )
    .await?
    .map_err(|e| e.to_string())
}

pub(super) async fn grpc_health_answer_guarded(
    connector: &dyn EngineConnector,
    grpc_url: &str,
    timeout_secs: u64,
    runtime: RuntimeType,
    dial: &EngineDial,
) -> Result<HealthAnswer, String> {
    let timeout = probe_timeout(timeout_secs);
    let connect = connect_grpc_for_probe(connector, grpc_url, runtime, dial);
    let connection = grpc_probe(dial, tokio::time::timeout(timeout, connect))
        .await?
        .map_err(|_| "gRPC connection timeout".to_string())?
        .map_err(|e| format!("gRPC connection failed: {e}"))?;
    grpc_probe(
        dial,
        tokio::time::timeout(timeout, connection.health_answer()),
    )
    .await?
    .map_err(|_| "gRPC health check timeout".to_string())?
    .map_err(|e| format!("gRPC health check failed: {e}"))
}

pub(super) fn require_healthy(response: &HealthAnswer) -> Result<(), String> {
    if !response.healthy {
        return Err(not_healthy_error(&response.message));
    }

    Ok(())
}

fn not_healthy_error(message: &str) -> String {
    let message = message.trim();
    if message.is_empty() {
        "gRPC health check reports the engine not healthy".to_string()
    } else {
        format!("gRPC health check reports the engine not healthy: {message}")
    }
}

/// An unready worker that black-holes SYN would otherwise hold one in-flight socket per runtime per
/// attempt instead of one.
async fn grpc_transport_reachable(
    connector: &dyn EngineConnector,
    grpc_url: &str,
    timeout_secs: u64,
) -> Result<(), String> {
    let timeout = probe_timeout(timeout_secs);
    let connect_future = connector.dial_grpc(grpc_url, timeout);

    // The dial bounds its own connect with the timeout. Keep an outer
    // deadline as a safety net for the rest of the channel's setup.
    tokio::time::timeout(timeout, connect_future)
        .await
        .map_err(|_| "gRPC connection timeout".to_string())?
        .map_err(|e| format!("gRPC connection failed: {e}"))?;
    Ok(())
}

async fn first_success_or_all_errors<F, T>(
    mut checks: FuturesUnordered<F>,
    runtimes: &[RuntimeType],
) -> Result<T, String>
where
    F: Future<Output = (usize, Result<T, String>)>,
{
    let mut errors = vec![None; runtimes.len()];

    while let Some((index, result)) = checks.next().await {
        match result {
            Ok(answer) => return Ok(answer),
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

/// `timeout_secs` bounds the gate and fan-out together, not each phase.
pub async fn try_grpc_reachable(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
) -> Result<(), String> {
    try_grpc_reachable_with(connector, url, timeout_secs, &EngineDial::default()).await
}

/// [`try_grpc_reachable`] dialed through `dial`, which puts its key, if any, on each health call.
pub async fn try_grpc_reachable_with(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
    dial: &EngineDial,
) -> Result<(), String> {
    probe_grpc(connector, url, timeout_secs, dial, |answer| {
        require_healthy(&answer)
    })
    .await
}

pub(super) async fn probe_grpc<T>(
    connector: &dyn EngineConnector,
    url: &str,
    timeout_secs: u64,
    dial: &EngineDial,
    accept: fn(HealthAnswer) -> Result<T, String>,
) -> Result<T, String> {
    dial.check_grpc_with_tls(url, connector.supports_tls())?;
    let grpc_url = grpc_reachable_url(url)?;
    let timeout = probe_timeout(timeout_secs);

    let reachability = Box::pin(async {
        grpc_transport_reachable(connector, &grpc_url, timeout_secs).await?;

        let checks = FuturesUnordered::new();
        for (index, runtime) in GRPC_RUNTIMES.iter().copied().enumerate() {
            let grpc_url = &grpc_url;
            checks.push(async move {
                let answer =
                    grpc_health_answer_guarded(connector, grpc_url, timeout_secs, runtime, dial)
                        .await;
                (index, answer.and_then(accept))
            });
        }

        first_success_or_all_errors(checks, &GRPC_RUNTIMES).await
    });

    grpc_probe(dial, tokio::time::timeout(timeout, reachability))
        .await?
        .map_err(|_| "gRPC reachability timeout".to_string())?
}

#[cfg(test)]
mod tests;

//! Verbatim proxy of one engine-native route to one worker.

use std::{
    borrow::Cow,
    fmt,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    body::Bytes,
    extract::{Path, RawQuery, State},
    http::{header::CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use openai_protocol::{rl::RlCallOutcome, worker::ConnectionMode};
use serde_json::Value;
use tracing::info;

use crate::{
    calls::{route_answer, CallFailure, RlControlCalls},
    discovery::{enum_str, merged_labels},
    error::RlError,
    metrics::{op_label, record_control_call},
    path::{passthrough_query, validate_engine_path},
    selector::Selector,
    state::{FlushCollector, FlushGuard, RlState},
    view::RlWorkerInfo,
};

/// Largest response body kept in the envelope (bytes).
pub(crate) const BODY_CAP: usize = 1 << 20;

/// Request headers copied from the caller to the engine. `authorization` is
/// deliberately absent: it authenticates the caller to SMG, not to the engine.
const FORWARDED_HEADERS: &[&str] = &["x-request-id", "traceparent", "tracestate"];

/// Everything needed to replay a caller's request against one engine.
#[derive(Debug, Clone)]
pub struct ProxyRequest {
    pub method: Method,
    pub path: String,
    pub query: Option<String>,
    pub content_type: Option<HeaderValue>,
    pub forward: Vec<(HeaderName, HeaderValue)>,
    pub body: Bytes,
}

impl ProxyRequest {
    pub fn from_parts(
        method: Method,
        raw_path: &str,
        raw_query: Option<&str>,
        headers: &HeaderMap,
        body: Bytes,
    ) -> Result<Self, RlError> {
        let path = validate_engine_path(raw_path)?;
        let content_type = headers
            .get(CONTENT_TYPE)
            .cloned()
            .or_else(|| (!body.is_empty()).then(|| HeaderValue::from_static("application/json")));
        let forward = FORWARDED_HEADERS
            .iter()
            .filter_map(|name| {
                let hn = HeaderName::from_static(name);
                headers.get(&hn).map(|v| (hn, v.clone()))
            })
            .collect();
        Ok(Self {
            method,
            path,
            query: passthrough_query(raw_query),
            content_type,
            forward,
            body,
        })
    }

    fn url_for(&self, base: &str) -> String {
        let base = base.trim_end_matches('/');
        match &self.query {
            Some(q) => format!("{base}/{}?{q}", self.path),
            None => format!("{base}/{}", self.path),
        }
    }
}

fn is_json_media_type(ct: &str) -> bool {
    let (_, s) = match ct.split(';').next().unwrap_or("").trim().split_once('/') {
        Some(p) if !p.0.is_empty() && !p.1.contains('/') => p,
        _ => return false,
    };
    let suf = s.rsplit_once('+');
    s.eq_ignore_ascii_case("json")
        || suf.is_some_and(|(b, x)| !b.is_empty() && x.eq_ignore_ascii_case("json"))
}

/// When `truncated_by_read` is true the bytes were cut off while reading, so JSON parsing is
/// skipped and the result is always reported truncated.
pub(crate) fn parse_body(
    content_type: Option<&HeaderValue>,
    bytes: &[u8],
    truncated_by_read: bool,
) -> (Value, bool) {
    if truncated_by_read {
        return (
            Value::String(String::from_utf8_lossy(bytes).into_owned()),
            true,
        );
    }
    let is_json = content_type
        .and_then(|v| v.to_str().ok())
        .is_some_and(is_json_media_type);
    if is_json {
        if let Ok(v) = serde_json::from_slice::<Value>(bytes) {
            return (v, false);
        }
    }
    let truncated = bytes.len() > BODY_CAP;
    let slice = if truncated { &bytes[..BODY_CAP] } else { bytes };
    (
        Value::String(String::from_utf8_lossy(slice).into_owned()),
        truncated,
    )
}

fn no_control_endpoint(worker: &RlWorkerInfo, message: &str) -> RlError {
    RlError::NoControlEndpoint {
        worker_id: worker.id.clone(),
        url: worker.url.clone(),
        connection_mode: enum_str(&worker.connection_mode),
        message: message.to_string(),
    }
}

fn same_selected_target(selected: &RlWorkerInfo, live: &RlWorkerInfo) -> bool {
    selected.url == live.url
        && selected.base_url == live.base_url
        && selected.api_key == live.api_key
        && selected.model_id == live.model_id
        && selected.runtime == live.runtime
        && selected.worker_type == live.worker_type
        && selected.connection_mode == live.connection_mode
        && selected.is_dp_aware == live.is_dp_aware
        && selected.dp_size == live.dp_size
        && selected.labels == live.labels
        && selected.control_url == live.control_url
        && selected.control_dial_url == live.control_dial_url
}

fn last_json_field(body: &[u8], key: &str) -> Result<Option<Value>, serde_json::Error> {
    use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, Visitor};
    struct Field<'a>(&'a str);
    impl<'de> Visitor<'de> for Field<'_> {
        type Value = Option<Value>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Option<Value>, A::Error> {
            let mut found = None;
            while let Some(k) = m.next_key::<Cow<'de, str>>()? {
                if k == self.0 {
                    found = Some(m.next_value()?);
                } else {
                    let _ = m.next_value::<IgnoredAny>()?;
                }
            }
            Ok(found)
        }
    }
    impl<'de> DeserializeSeed<'de> for Field<'_> {
        type Value = Option<Value>;
        fn deserialize<D: serde::Deserializer<'de>>(self, d: D) -> Result<Option<Value>, D::Error> {
            d.deserialize_map(self)
        }
    }
    let mut de = serde_json::Deserializer::from_slice(body);
    let value = Field(key).deserialize(&mut de)?;
    de.end()?;
    Ok(value)
}

fn release_memory_flushes_cache(body: &[u8]) -> bool {
    if body.is_empty() {
        return true;
    }
    match last_json_field(body, "tags") {
        Ok(None | Some(Value::Null)) => true,
        Ok(Some(Value::Array(tags))) => {
            tags.is_empty() || tags.iter().any(|tag| tag.as_str() == Some("kv_cache"))
        }
        Ok(Some(_)) | Err(_) => false,
    }
}

fn decode_query_part(raw: &str) -> Cow<'_, str> {
    if !raw.bytes().any(|b| matches!(b, b'%' | b'+')) {
        return Cow::Borrowed(raw);
    }
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(hi), Some(lo)) = (hi, lo) {
                    out.push(((hi as u8) << 4) | (lo as u8));
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    Cow::Owned(String::from_utf8_lossy(&out).into_owned())
}

fn sleep_query_level(query: Option<&str>) -> Option<Cow<'_, str>> {
    let mut level = None;
    if let Some(query) = query {
        for pair in query.split('&').filter(|p| !p.is_empty()) {
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if decode_query_part(k) == "level" {
                level = Some(decode_query_part(v));
            }
        }
    }
    level
}

fn sleep_flushes_cache(query: Option<&str>) -> bool {
    sleep_query_level(query).is_none_or(|v| matches!(v.trim().parse::<i32>(), Ok(1 | 2)))
}

pub(crate) fn flushes_cache(req: &ProxyRequest) -> bool {
    match req.path.as_str() {
        "flush_cache" => true,
        "release_memory_occupation" => release_memory_flushes_cache(&req.body),
        "reset_prefix_cache" if req.method == Method::POST => true,
        "sleep" if req.method == Method::POST => sleep_flushes_cache(req.query.as_deref()),
        path if req.method == Method::POST
            && path.starts_with("update_weights_")
            && !path.contains('/') =>
        {
            req.body.is_empty()
                || last_json_field(&req.body, "flush_cache")
                    .is_ok_and(|v| v != Some(Value::Bool(false)))
        }
        _ => false,
    }
}

/// Send `req` to `worker`. `Err` only for transport failures; an upstream
/// 4xx/5xx is a successful proxy with that status in the outcome.
pub async fn call_worker(
    state: &RlState,
    worker: &RlWorkerInfo,
    req: &ProxyRequest,
) -> Result<RlCallOutcome, RlError> {
    let collector = flushes_cache(req).then(|| FlushCollector::new(state));
    let res = call_worker_matching(state, worker, req, None, collector.as_ref()).await;
    if let Some(collector) = collector {
        collector.finish().await;
    }
    res
}

/// The selector is re-evaluated against the live worker at slot admission, so selector-dependent
/// health transitions are rejected and unrelated health changes still succeed.
pub(crate) async fn call_worker_matching(
    state: &RlState,
    worker: &RlWorkerInfo,
    req: &ProxyRequest,
    selector: Option<&Selector>,
    collector: Option<&FlushCollector<'_>>,
) -> Result<RlCallOutcome, RlError> {
    // Re-read the worker at concurrency-slot admission so queued fan-out calls never use a stale
    // TLS policy or a worker whose endpoint, labels or selector match changed.
    let live = state.view.get(&worker.id).ok_or_else(|| {
        no_control_endpoint(
            worker,
            "worker was removed from the registry before the control call started",
        )
    })?;
    if !same_selected_target(worker, &live) {
        return Err(no_control_endpoint(
            worker,
            "worker configuration or labels changed while the control call was queued",
        ));
    }
    if let Some(sel) = selector {
        if !sel.matches(&merged_labels(&live)) {
            return Err(no_control_endpoint(
                worker,
                "worker no longer matches the fan-out selector",
            ));
        }
    }
    let worker = &live;
    let Some(control_url) = worker.control_url.as_deref() else {
        if let Some(calls) = &worker.control_calls {
            return call_over_engine_connection(state, worker, calls.as_ref(), req, collector)
                .await;
        }
        return Err(no_control_endpoint(
            worker,
            "no `rl.control_url` label: set it at registration or through the worker update route (a TokenSpeed gRPC engine advertises it when launched with a routable --rl-control-host; a TokenSpeed engine on the direct ZMQ lane carries the calls itself)",
        ));
    };
    let client = worker.control_client.as_ref().map_err(|e| {
        no_control_endpoint(
            worker,
            &format!("no HTTP client for the control endpoint: {e}"),
        )
    })?;
    let dial_base = worker.control_dial_url.as_deref().unwrap_or(control_url);
    let url = req.url_for(dial_base);
    // The worker's client carries the gateway's request timeout, which a refit can outlive, so the
    // control deadline is set per request.
    let mut builder = client
        .request(req.method.clone(), &url)
        .timeout(Duration::from_secs(state.config.control_timeout_secs));
    if let Some(ct) = &req.content_type {
        builder = builder.header(CONTENT_TYPE, ct.clone());
    }
    for (name, value) in &req.forward {
        builder = builder.header(name.clone(), value.clone());
    }
    if let Some(key) = &worker.api_key {
        if worker.connection_mode == ConnectionMode::Grpc
            && !reqwest::Url::parse(&url).is_ok_and(|target| target.scheme() == "https")
        {
            return Err(no_control_endpoint(
                worker,
                "a gRPC worker with an API key requires an HTTPS control URL",
            ));
        }
        builder = builder.bearer_auth(key);
    }
    if !req.body.is_empty() {
        builder = builder.body(req.body.clone());
    }

    let op = op_label(&req.path);
    let started = Instant::now();
    let mut flush = FlushGuard::arm(collector, worker);
    let mut response = match builder.send().await {
        Ok(r) => r,
        Err(e) => {
            if e.is_builder() || e.is_connect() {
                flush.disarm();
            }
            let elapsed = started.elapsed();
            let err = if e.is_timeout() {
                record_control_call(op, "timeout", elapsed);
                RlError::UpstreamTimeout {
                    worker_id: worker.id.clone(),
                    url: worker.url.clone(),
                    timeout_secs: state.config.control_timeout_secs,
                }
            } else {
                record_control_call(op, "unreachable", elapsed);
                RlError::UpstreamUnreachable {
                    worker_id: worker.id.clone(),
                    url: worker.url.clone(),
                    message: e.to_string(),
                }
            };
            return Err(err);
        }
    };
    let status = response.status().as_u16();
    if !response.status().is_success() {
        flush.disarm();
    }
    let content_type = response.headers().get(CONTENT_TYPE).cloned();
    let mut collected: Vec<u8> = Vec::new();
    let mut truncated_by_read = false;
    loop {
        let chunk = match response.chunk().await {
            Ok(Some(c)) => c,
            Ok(None) => break,
            Err(e) => {
                record_control_call(op, "unreachable", started.elapsed());
                return Err(RlError::UpstreamUnreachable {
                    worker_id: worker.id.clone(),
                    url: worker.url.clone(),
                    message: format!("reading response body: {e}"),
                });
            }
        };
        let remaining = BODY_CAP.saturating_sub(collected.len());
        if remaining == 0 {
            truncated_by_read = true;
            break;
        }
        if chunk.len() > remaining {
            collected.extend_from_slice(&chunk[..remaining]);
            truncated_by_read = true;
            break;
        }
        collected.extend_from_slice(&chunk);
    }
    let elapsed = started.elapsed();
    let (body, body_truncated) = parse_body(content_type.as_ref(), &collected, truncated_by_read);
    let outcome = RlCallOutcome {
        worker_id: worker.id.clone(),
        url: worker.url.clone(),
        status,
        latency_ms: elapsed.as_millis() as u64,
        body,
        body_truncated,
    };
    if outcome.body["success"] == false {
        flush.disarm();
    }
    record_control_call(
        op,
        if outcome.is_success() {
            "ok"
        } else {
            "upstream_error"
        },
        elapsed,
    );
    info!(
        target: "smg_rl",
        worker_id = %worker.id, url = %worker.url, control_url = %control_url,
        method = %req.method, path = %req.path, status,
        latency_ms = outcome.latency_ms, "rl.proxy"
    );
    Ok(outcome)
}

async fn call_over_engine_connection(
    state: &RlState,
    worker: &RlWorkerInfo,
    calls: &dyn RlControlCalls,
    req: &ProxyRequest,
    collector: Option<&FlushCollector<'_>>,
) -> Result<RlCallOutcome, RlError> {
    if req.method != Method::POST || req.path.contains('/') {
        return Err(no_control_endpoint(
            worker,
            &format!(
                "its engine connection carries the engine's POST control operations only, not \
                 {} /{}; label `rl.control_url` to reach the engine's own control app",
                req.method, req.path
            ),
        ));
    }
    if req.path == "sleep" && sleep_query_level(req.query.as_deref()).is_some() {
        return Err(no_control_endpoint(
            worker,
            "its engine connection cannot forward `sleep` query `level`; label `rl.control_url` \
             to reach the engine's own control app",
        ));
    }
    // An empty object means the route's defaults, as no body does (callers send `{}` where the
    // framework requires a JSON body), so it is a call without an argument.
    let body = if req.body.is_empty() {
        None
    } else {
        match serde_json::from_slice::<Value>(&req.body) {
            Ok(Value::Object(fields)) if fields.is_empty() => None,
            Ok(body @ Value::Object(_)) => Some(body),
            Ok(other) => {
                return Err(RlError::InvalidBody(format!(
                    "a control call takes a JSON object, got {other}"
                )))
            }
            Err(e) => return Err(RlError::InvalidBody(e.to_string())),
        }
    };
    let op = op_label(&req.path);
    let timeout = Duration::from_secs(state.config.control_timeout_secs);
    let started = Instant::now();
    let mut flush = FlushGuard::arm(collector, worker);
    let mut ok = None;
    let replies = calls.call_ranks(&req.path, body, timeout, &mut ok).await;
    let elapsed = started.elapsed();
    let replies = match replies {
        Ok(replies) => replies,
        Err(CallFailure::Timeout) => {
            record_control_call(op, "timeout", elapsed);
            return Err(RlError::UpstreamTimeout {
                worker_id: worker.id.clone(),
                url: worker.url.clone(),
                timeout_secs: state.config.control_timeout_secs,
            });
        }
        Err(CallFailure::Failed(message)) => {
            record_control_call(op, "unreachable", elapsed);
            return Err(RlError::UpstreamUnreachable {
                worker_id: worker.id.clone(),
                url: worker.url.clone(),
                message,
            });
        }
        Err(CallFailure::Unsupported(message)) => {
            flush.disarm();
            return Err(no_control_endpoint(
                worker,
                &format!("{message}; label `rl.control_url` to reach the engine's own control app"),
            ));
        }
    };
    let (status, body) = route_answer(&replies);
    let outcome = RlCallOutcome {
        worker_id: worker.id.clone(),
        url: worker.url.clone(),
        status,
        latency_ms: elapsed.as_millis() as u64,
        body,
        body_truncated: false,
    };
    if !replies.iter().any(|reply| reply.success) {
        flush.disarm();
    } else if (!outcome.is_success() || outcome.body["success"] == false) && worker.is_dp_aware {
        if let Some(confirmed) = ok
            .as_deref()
            .filter(|rs| !rs.is_empty() && !rs.contains(&None))
        {
            if let Some(c) = collector {
                let mut urls = state.view.dp_rank_urls(&worker.base_url);
                urls.extend((!urls.contains(&worker.url)).then(|| worker.url.clone()));
                let id = &worker.id;
                c.push_keys(urls.into_iter().filter_map(|u| {
                    let rank = u.rsplit_once('@').and_then(|(_, s)| s.parse().ok())?;
                    confirmed.contains(&Some(rank)).then_some(())?;
                    Some((format!("{id}@rank{rank}"), u, None))
                }));
            }
            flush.disarm();
        }
        // Otherwise an unattributed success keeps the guard armed to clear all.
    }
    record_control_call(
        op,
        if outcome.is_success() {
            "ok"
        } else {
            "upstream_error"
        },
        elapsed,
    );
    info!(
        target: "smg_rl",
        worker_id = %worker.id, url = %worker.url, transport = "engine_connection",
        path = %req.path, status, ranks = replies.len(),
        latency_ms = outcome.latency_ms, "rl.proxy"
    );
    Ok(outcome)
}

pub(crate) async fn proxy_handler(
    State(state): State<Arc<RlState>>,
    Path((id, raw_path)): Path<(String, String)>,
    method: Method,
    RawQuery(raw_query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req =
        match ProxyRequest::from_parts(method, &raw_path, raw_query.as_deref(), &headers, body) {
            Ok(r) => r,
            Err(e) => return e.into_response(),
        };
    let Some(worker) = state.view.get(&id) else {
        return RlError::WorkerNotFound(id).into_response();
    };
    match call_worker(&state, &worker, &req).await {
        Ok(outcome) => {
            let status = StatusCode::from_u16(outcome.status).unwrap_or(StatusCode::BAD_GATEWAY);
            (status, Json(outcome)).into_response()
        }
        Err(e) => e.into_response(),
    }
}

#[cfg(test)]
#[path = "../tests/unit/proxy/tests.rs"]
mod tests;

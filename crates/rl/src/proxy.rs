//! Verbatim proxy of one engine-native route to one worker.

use std::{
    borrow::Cow,
    collections::HashSet,
    mem,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use axum::{
    body::Bytes,
    extract::{Path, RawQuery, State},
    http::{header::CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures::{channel::mpsc, StreamExt};
use openai_protocol::{rl::RlCallOutcome, worker::ConnectionMode};
use serde::{
    de::{IgnoredAny, MapAccess, Visitor},
    Deserialize,
};
use serde_json::Value;
use tokio::runtime::Handle;
use tracing::info;

use crate::{
    calls::{route_answer, CallFailure, RankReply, RlControlCalls},
    discovery::{enum_str, merged_labels},
    error::RlError,
    metrics::{op_label, record_control_call},
    path::{passthrough_query, validate_engine_path},
    selector::Selector,
    state::{RlCacheClear, RlState},
    view::{RlWorkerInfo, RlWorkerView},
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
        .and_then(|ct| ct.split(';').next())
        .is_some_and(|media| {
            media
                .as_bytes()
                .windows(4)
                .any(|w| w.eq_ignore_ascii_case(b"json"))
        });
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

struct LastFlushCache(Option<Value>);

impl<'de> Deserialize<'de> for LastFlushCache {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct LastFlushVisitor;
        impl<'de> Visitor<'de> for LastFlushVisitor {
            type Value = LastFlushCache;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut last = None;
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    if key == "flush_cache" {
                        last = Some(map.next_value::<Value>()?);
                    } else {
                        let _ = map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(LastFlushCache(last))
            }
        }
        d.deserialize_map(LastFlushVisitor)
    }
}

fn value_flushes_cache(body: Option<&Value>) -> bool {
    match body {
        None => true,
        Some(Value::Object(fields)) => fields
            .get("flush_cache")
            .is_none_or(|v| v == &Value::Bool(true)),
        Some(_) => false,
    }
}

/// Engine `update_weights_*` refit routes flush KV caches by default unless `"flush_cache": false`.
fn request_flushes_cache(req: &ProxyRequest, parsed_body: Option<Option<&Value>>) -> bool {
    let path = req.path.trim_start_matches('/');
    if path == "flush_cache" {
        return matches!(req.method, Method::GET | Method::POST);
    }
    if req.method != Method::POST || !path.starts_with("update_weights_") || path.contains('/') {
        return false;
    }
    if let Some(body) = parsed_body {
        return value_flushes_cache(body);
    }
    req.body.is_empty()
        || serde_json::from_slice::<LastFlushCache>(&req.body)
            .is_ok_and(|f| f.0.is_none_or(|v| v == Value::Bool(true)))
}

pub(crate) struct ProxyCallError(pub(crate) RlError, pub(crate) Option<String>);

impl From<RlError> for ProxyCallError {
    fn from(err: RlError) -> Self {
        Self(err, None)
    }
}

fn active_cache_clear<'a>(state: &'a RlState, req: &ProxyRequest) -> Option<&'a dyn RlCacheClear> {
    if !request_flushes_cache(req, None) {
        return None;
    }
    state.cache_clear.as_deref().filter(|h| h.needs_clear())
}

fn all_worker_urls(view: &dyn RlWorkerView, worker: &RlWorkerInfo) -> Vec<String> {
    let mut urls = if worker.is_dp_aware {
        let mut urls = view.dp_rank_urls(&worker.base_url);
        if !urls.iter().any(|u| u == &worker.url) {
            urls.push(worker.url.clone());
        }
        urls
    } else {
        vec![worker.url.clone()]
    };
    urls.sort();
    urls.dedup();
    urls
}

async fn clear_cache(
    view: &dyn RlWorkerView,
    hook: &dyn RlCacheClear,
    worker: &RlWorkerInfo,
) -> Option<String> {
    let urls = all_worker_urls(view, worker);
    if urls.is_empty() {
        return None;
    }
    hook.clear_cache_for_workers(urls).await.err()
}

struct IncrementalCacheClear {
    hook: Arc<dyn RlCacheClear>,
    active: bool,
    seen_ranks: HashSet<usize>,
    seen_urls: HashSet<String>,
    deferred_urls: Vec<String>,
    tx: Option<mpsc::UnboundedSender<String>>,
    task: Option<tokio::task::JoinHandle<Vec<String>>>,
}

impl IncrementalCacheClear {
    fn new(hook: Arc<dyn RlCacheClear>, active: bool) -> Self {
        Self {
            hook,
            active,
            seen_ranks: HashSet::new(),
            seen_urls: HashSet::new(),
            deferred_urls: Vec::new(),
            tx: None,
            task: None,
        }
    }

    fn is_active(&mut self) -> bool {
        if !self.active && self.hook.needs_clear() {
            self.active = true;
            for url in mem::take(&mut self.deferred_urls) {
                self.enqueue(url);
            }
        }
        self.active
    }

    fn enqueue(&mut self, url: String) {
        if !self.seen_urls.insert(url.clone()) {
            return;
        }
        let tx = self.tx.get_or_insert_with(|| {
            let (tx, mut rx) = mpsc::unbounded::<String>();
            let hook = Arc::clone(&self.hook);
            #[expect(
                clippy::disallowed_methods,
                reason = "shutdown discards in-memory policy caches; detaching preserves confirmed rank invalidation across caller disconnect"
            )]
            let task = tokio::spawn(async move {
                let mut errors = Vec::new();
                while let Some(first) = rx.next().await {
                    let mut batch = vec![first];
                    let closed = loop {
                        match rx.try_recv() {
                            Ok(more) => batch.push(more),
                            Err(err) => break err.is_closed(),
                        }
                    };
                    if let Err(err) = hook.clear_cache_for_workers(batch).await {
                        if !errors.contains(&err) {
                            errors.push(err);
                        }
                    }
                    if closed {
                        break;
                    }
                }
                errors
            });
            self.task = Some(task);
            tx
        });
        let _ = tx.unbounded_send(url);
    }

    fn record_url(&mut self, url: String) {
        if self.is_active() {
            self.enqueue(url);
        } else if !self.deferred_urls.contains(&url) {
            self.deferred_urls.push(url);
        }
    }

    fn enqueue_rank(
        &mut self,
        view: &dyn RlWorkerView,
        worker: &RlWorkerInfo,
        target_rank: Option<usize>,
        rank: Option<usize>,
    ) {
        if !worker.is_dp_aware {
            self.record_url(worker.url.clone());
        } else if let Some(r) = rank.filter(|r| !self.seen_ranks.contains(r)) {
            if let Some(url) = view
                .dp_rank_url(&worker.base_url, r)
                .or_else(|| (target_rank == Some(r)).then(|| worker.url.clone()))
            {
                self.seen_ranks.insert(r);
                self.record_url(url);
            }
        }
    }

    async fn finish(mut self, extra_urls: Vec<String>, unmapped: bool) -> Option<String> {
        self.deferred_urls.clear();
        for url in extra_urls {
            self.enqueue(url);
        }
        drop(self.tx.take());
        let mut errors = match self.task.take() {
            Some(task) => task.await.unwrap_or_else(|err| vec![err.to_string()]),
            None => Vec::new(),
        };
        if unmapped {
            let msg = "one or more flushed ranks had no mapped DP rank".to_string();
            if !errors.contains(&msg) {
                errors.push(msg);
            }
        }
        (!errors.is_empty()).then(|| errors.join("; "))
    }
}

impl Drop for IncrementalCacheClear {
    fn drop(&mut self) {
        if !self.deferred_urls.is_empty() && Handle::try_current().is_ok() {
            let _ = self.is_active();
        }
        self.deferred_urls.clear();
    }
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

/// The selector is re-evaluated against the live worker at slot admission, so selector-dependent
/// health transitions are rejected and unrelated health changes still succeed.
pub(crate) async fn call_worker_matching(
    state: &RlState,
    worker: &RlWorkerInfo,
    req: &ProxyRequest,
    selector: Option<&Selector>,
) -> Result<(RlCallOutcome, Option<String>), ProxyCallError> {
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
        )
        .into());
    }
    if let Some(sel) = selector {
        if !sel.matches(&merged_labels(&live)) {
            return Err(no_control_endpoint(
                worker,
                "worker no longer matches the fan-out selector",
            )
            .into());
        }
    }
    let worker = &live;
    let Some(control_url) = worker.control_url.as_deref() else {
        if let Some(calls) = &worker.control_calls {
            return call_over_engine_connection(state, worker, calls.as_ref(), req).await;
        }
        return Err(no_control_endpoint(
            worker,
            "no `rl.control_url` label: set it at registration or through the worker update route (a TokenSpeed gRPC engine advertises it when launched with a routable --rl-control-host; a TokenSpeed engine on the direct ZMQ lane carries the calls itself)",
        )
        .into());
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
            )
            .into());
        }
        builder = builder.bearer_auth(key);
    }
    if !req.body.is_empty() {
        builder = builder.body(req.body.clone());
    }

    let op = op_label(&req.path);
    let started = Instant::now();
    let mut response = match builder.send().await {
        Ok(r) => r,
        Err(e) => {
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
            return Err(err.into());
        }
    };
    let status = response.status().as_u16();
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
                }
                .into());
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
    let cleanup_error =
        if outcome.is_success() && outcome.body.get("success") != Some(&Value::Bool(false)) {
            if let Some(hook) = active_cache_clear(state, req) {
                clear_cache(state.view.as_ref(), hook, worker).await
            } else {
                None
            }
        } else {
            None
        };
    Ok((outcome, cleanup_error))
}

fn map_control_failure(
    state: &RlState,
    worker: &RlWorkerInfo,
    op: &'static str,
    failure: CallFailure,
    elapsed: Duration,
) -> RlError {
    match failure {
        CallFailure::Timeout => {
            record_control_call(op, "timeout", elapsed);
            RlError::UpstreamTimeout {
                worker_id: worker.id.clone(),
                url: worker.url.clone(),
                timeout_secs: state.config.control_timeout_secs,
            }
        }
        CallFailure::Failed(message) => {
            record_control_call(op, "unreachable", elapsed);
            RlError::UpstreamUnreachable {
                worker_id: worker.id.clone(),
                url: worker.url.clone(),
                message,
            }
        }
        CallFailure::Unsupported(message) => no_control_endpoint(
            worker,
            &format!("{message}; label `rl.control_url` to reach the engine's own control app"),
        ),
    }
}

async fn call_ranked_with_cleanup(
    state: &RlState,
    worker: &RlWorkerInfo,
    calls: &dyn RlControlCalls,
    pending: IncrementalCacheClear,
    path: &str,
    body: Option<Value>,
) -> Result<(Vec<RankReply>, Option<String>, Duration), ProxyCallError> {
    let op = op_label(path);
    let timeout = Duration::from_secs(state.config.control_timeout_secs);
    let target_rank = worker
        .url
        .rsplit_once('@')
        .and_then(|(_, r)| r.parse().ok());
    let pending = Mutex::new(pending);
    let started = Instant::now();
    let replies = {
        let on_rank_ok = |rank: Option<usize>| {
            let mut guard = pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.enqueue_rank(state.view.as_ref(), worker, target_rank, rank);
        };
        calls.call_ranked(path, body, timeout, &on_rank_ok).await
    };
    let elapsed = started.elapsed();
    let mut pending = pending.into_inner().unwrap_or_else(|e| e.into_inner());
    let replies = match replies {
        Ok(r) => r,
        Err(f) => {
            if !pending.deferred_urls.is_empty() {
                let _ = pending.is_active();
            }
            let cleanup_error = pending.finish(Vec::new(), false).await;
            return Err(ProxyCallError(
                map_control_failure(state, worker, op, f, elapsed),
                cleanup_error,
            ));
        }
    };
    let any_ok = replies
        .iter()
        .any(|(_, res)| matches!(res, Ok(r) if r.success));
    let cleanup_error = if any_ok && pending.is_active() {
        let all_ok = !replies.is_empty()
            && replies
                .iter()
                .all(|(_, res)| matches!(res, Ok(r) if r.success));
        let partial = worker.is_dp_aware && !all_ok;
        let mut extra_urls = Vec::new();
        let mut unmapped = false;
        if partial {
            for &(rank, ref res) in &replies {
                if matches!(res, Ok(r) if r.success) {
                    if rank.is_none() {
                        unmapped = true;
                    } else {
                        pending.enqueue_rank(state.view.as_ref(), worker, target_rank, rank);
                    }
                }
            }
        } else {
            extra_urls = all_worker_urls(state.view.as_ref(), worker);
        }
        pending.finish(extra_urls, unmapped).await
    } else {
        pending.finish(Vec::new(), false).await
    };
    let plain: Vec<RankReply> = replies
        .into_iter()
        .map(|(_, res)| {
            res.map_err(|f| {
                ProxyCallError(
                    map_control_failure(state, worker, op, f, elapsed),
                    cleanup_error.clone(),
                )
            })
        })
        .collect::<Result<_, _>>()?;
    Ok((plain, cleanup_error, elapsed))
}

async fn call_over_engine_connection(
    state: &RlState,
    worker: &RlWorkerInfo,
    calls: &dyn RlControlCalls,
    req: &ProxyRequest,
) -> Result<(RlCallOutcome, Option<String>), ProxyCallError> {
    if req.method != Method::POST || req.path.contains('/') {
        return Err(no_control_endpoint(
            worker,
            &format!(
                "its engine connection carries the engine's POST control operations only, not \
                 {} /{}; label `rl.control_url` to reach the engine's own control app",
                req.method, req.path
            ),
        )
        .into());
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
                ))
                .into())
            }
            Err(e) => return Err(RlError::InvalidBody(e.to_string()).into()),
        }
    };
    let op = op_label(&req.path);
    let timeout = Duration::from_secs(state.config.control_timeout_secs);
    let flushes = request_flushes_cache(req, Some(body.as_ref()));
    let pending = state
        .cache_clear
        .as_ref()
        .filter(|_| flushes)
        .and_then(|h| {
            if h.needs_clear() {
                Some(IncrementalCacheClear::new(Arc::clone(h), true))
            } else if h.may_activate_clear() {
                Some(IncrementalCacheClear::new(Arc::clone(h), false))
            } else {
                None
            }
        });
    let (plain, cleanup_error, elapsed) = match pending {
        Some(pending) => {
            call_ranked_with_cleanup(state, worker, calls, pending, &req.path, body).await?
        }
        None => {
            let started = Instant::now();
            let replies = calls.call(&req.path, body, timeout).await;
            let elapsed = started.elapsed();
            let plain = replies.map_err(|f| map_control_failure(state, worker, op, f, elapsed))?;
            (plain, None, elapsed)
        }
    };
    let ranks = plain.len();
    let (status, body) = route_answer(&plain);
    let outcome = RlCallOutcome {
        worker_id: worker.id.clone(),
        url: worker.url.clone(),
        status,
        latency_ms: elapsed.as_millis() as u64,
        body,
        body_truncated: false,
    };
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
        path = %req.path, status, ranks,
        latency_ms = outcome.latency_ms, "rl.proxy"
    );
    Ok((outcome, cleanup_error))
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
    match call_worker_matching(&state, &worker, &req, None).await {
        Ok((outcome, None)) => {
            let status = StatusCode::from_u16(outcome.status).unwrap_or(StatusCode::BAD_GATEWAY);
            (status, Json(outcome)).into_response()
        }
        Ok((outcome, Some(cleanup_error))) => {
            let body = serde_json::json!({
                "error": "cache_cleanup_failed",
                "message": format!("gateway cache cleanup failed: {cleanup_error}"),
                "cache_cleanup_error": cleanup_error,
                "outcome": outcome,
            });
            (StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response()
        }
        Err(ProxyCallError(e, Some(cleanup_error))) => {
            let body = serde_json::json!({
                "error": "cache_cleanup_failed",
                "message": format!("{e}; gateway cache cleanup failed: {cleanup_error}"),
                "cache_cleanup_error": cleanup_error,
                "upstream_error": e.to_json(),
            });
            (StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response()
        }
        Err(ProxyCallError(e, None)) => e.into_response(),
    }
}

#[cfg(test)]
#[path = "../tests/unit/proxy/tests.rs"]
mod tests;

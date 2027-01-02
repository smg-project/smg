use std::{
    collections::BTreeMap,
    convert::Infallible,
    future::{pending, Future},
    io,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    task::Poll,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    serve::ListenerExt,
    Json, Router,
};
use futures::{stream, Stream, StreamExt};
use serde_json::{json, Value};
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
};

use crate::{
    admin_ops::{AdminOps, Call, HttpConcurrency, ProfileOptions},
    bootstrap::{accept_and_close, bind},
    config::{Config, Role},
    drain::InFlight,
    engine::{self, Engine, NewRequest},
    grpc::KV_TRANSPORT,
    kv_transfer::{vllm_prefill_transfer_params, PrefillHandoff},
    overrides::WorkerOverrides,
    script::{self, Answer, MatchedStop},
    stated_load,
};

const DEFAULT_BOOTSTRAP_PORT: u16 = 8998;
const DEFAULT_WEIGHT_VERSION: &str = "default";

#[derive(Clone)]
enum CutEnd {
    Status(u16),
    EngineError(Arc<AtomicBool>),
}

impl CutEnd {
    fn status(&self) -> u16 {
        match self {
            Self::Status(status) => *status,
            Self::EngineError(_) => 500,
        }
    }
}

type Cut = Option<(u32, CutEnd, Arc<AtomicU64>)>;

struct AppState {
    cfg: Arc<Config>,
    engine: Option<Engine>,
    concurrency: Arc<HttpConcurrency>,
    ops: Arc<AdminOps>,
    overrides: Option<Arc<WorkerOverrides>>,
    bootstrap_port: Option<u16>,
}

impl AppState {
    fn info_overrides(&self) -> BTreeMap<String, Value> {
        self.overrides
            .as_ref()
            .map_or_else(BTreeMap::new, |o| o.info())
    }
}

fn router(state: Arc<AppState>, overrides: Arc<WorkerOverrides>) -> Router {
    let probe = get(health).with_state((overrides, Arc::clone(&state.ops)));
    let generate_routes = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/generate", post(generate))
        .route("/v1/messages", post(messages));
    // Where media parts count, generate routes take a body of any size, past axum's 2 MiB `Bytes`
    // limit; unset, they keep that bound.
    let generate_routes = if state.cfg.media_tokens_per_item > 0 {
        generate_routes.layer(DefaultBodyLimit::disable())
    } else {
        generate_routes
    };
    Router::new()
        .route("/health", probe.clone())
        .route("/health_generate", probe)
        .route("/v1/models", get(models))
        .merge(generate_routes)
        .route("/v1/loads", get(loads))
        .route("/server_info", get(server_info))
        .route("/get_server_info", get(server_info))
        .route("/model_info", get(model_info))
        .route("/get_model_info", get(model_info))
        .route("/flush_cache", post(flush_cache))
        .route("/start_profile", post(start_profile))
        .route("/stop_profile", post(stop_profile))
        .with_state(state)
}

pub async fn serve(cfg: Arc<Config>, host: String, port: u16) {
    serve_until(cfg, host, port, pending()).await;
}

pub async fn serve_until(
    cfg: Arc<Config>,
    host: String,
    port: u16,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    let listener = match TcpListener::bind((host.as_str(), port)).await {
        Ok(listener) => listener,
        Err(e) => {
            tracing::error!("http worker bind {host}:{port} failed: {e}");
            return;
        }
    };
    serve_with_listener_until(cfg, listener, shutdown).await;
}

pub async fn serve_with_listener(cfg: Arc<Config>, listener: TcpListener) {
    serve_with_listener_until(cfg, listener, pending()).await;
}

pub async fn serve_with_listener_until(
    cfg: Arc<Config>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    let port = listener.local_addr().map(|a| a.port()).unwrap_or(0);
    if let Err(e) = script::ensure_loaded(&cfg) {
        tracing::error!("http worker {port} cannot load script: {e}");
        return;
    }
    let bootstrap_port = port
        .checked_sub(cfg.http_base_port)
        .and_then(|index| cfg.bootstrap_port_for(index));
    let bootstrap = match bind(&cfg.host, bootstrap_port).await {
        Ok(listener) => listener,
        Err(e) => {
            tracing::error!("http worker {port} {e}");
            return;
        }
    };
    let (ops, concurrency, overrides) = AdminOps::register_http(port);
    let name = ops.name();
    let _stated = stated_load::register(name, 1);
    script::register(name);
    let engine = cfg
        .realistic
        .then(|| ops.start_http_engine(cfg.engine_for(name)));
    let _retire = engine::Retire(engine.clone());
    let state = AppState {
        cfg,
        engine,
        concurrency,
        ops,
        overrides: Some(Arc::clone(&overrides)),
        bootstrap_port,
    };
    // TCP_NODELAY: without it Nagle holds each small SSE frame until the gateway's delayed ACK
    // (~40ms) arrives, which stalls streamed responses on a pooled keep-alive connection.
    let listener = listener.tap_io(move |tcp| {
        if let Err(e) = tcp.set_nodelay(true) {
            tracing::warn!("http worker {port}: set_nodelay failed: {e}");
        }
    });
    let (stop, stopped) = watch::channel(false);
    let shutdown = async move {
        shutdown.await;
        let _ = stop.send(true);
    };
    let bootstrap = async {
        if let Some(listener) = bootstrap {
            accept_and_close(listener, stopped).await;
        }
    };
    let server = async {
        if let Err(e) = axum::serve(listener, router(Arc::new(state), overrides))
            .with_graceful_shutdown(shutdown)
            .await
        {
            tracing::error!("http worker {port} stopped: {e}");
        }
    };
    tokio::join!(server, bootstrap);
}

async fn health(
    State((worker, ops)): State<(Arc<WorkerOverrides>, Arc<AdminOps>)>,
) -> (StatusCode, &'static str) {
    ops.record_call(Call::HttpHealth);
    if worker.serving() {
        (StatusCode::OK, "OK")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "NOT_SERVING")
    }
}

async fn models(State(state): State<Arc<AppState>>) -> Response {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.cfg.model_id,
            "object": "model",
            "created": unix_timestamp(),
            "owned_by": "sglang",
            "root": state.cfg.model_id,
            "max_model_len": state.cfg.context_length,
        }],
    }))
    .into_response()
}

async fn loads(State(state): State<Arc<AppState>>) -> Response {
    state.ops.record_call(Call::HttpLoad);
    if let Some(status) = state.engine.as_ref().and_then(Engine::load_refused) {
        return injected_error(status);
    }
    let mut s = state.engine.as_ref().map_or_else(
        || engine::LoadSnapshot::canned(state.concurrency.in_flight()),
        |e| e.load().as_reported_by(state.cfg.loads_like),
    );
    let name = state.ops.name();
    let fields = stated_load::current(name).overlay(0, &mut s, || state.cfg.load_values(name, 0));
    let mut value = json!({
        "dp_rank": 0,
        "num_running_reqs": s.num_running_reqs,
        "num_waiting_reqs": s.num_waiting_reqs,
        "num_waiting_uncached_tokens": s.num_waiting_uncached_tokens,
        // Held to the 32 bits a gateway reads the total in, whatever is stated.
        "num_total_reqs": s.num_running_reqs.saturating_add(s.num_waiting_reqs),
        "num_used_tokens": s.num_used_tokens,
        "max_total_num_tokens": s.max_total_num_tokens,
        "token_usage": s.token_usage,
        "gen_throughput": s.gen_throughput,
        "cache_hit_rate": s.cache_hit_rate,
        "utilization": s.token_usage,
        "max_running_requests": s.max_running_requests,
    });
    if fields.num_resident_tokens.is_some() {
        value["num_resident_tokens"] = json!(s.num_resident_tokens);
    }
    if let Some(active) = fields.active_token_usage {
        value["active_token_usage"] = json!(active);
    }
    if let Some(values) = fields.values {
        value["values"] = values
            .iter()
            .map(|stated| {
                let mut entry =
                    json!({ "name": stated.name, "unit": stated.unit, "value": stated.value });
                if let Some(age_ms) = stated.age_ms {
                    entry["age_ms"] = json!(age_ms);
                }
                entry
            })
            .collect();
    }
    Json(json!({ "timestamp": "", "dp_rank_count": 1, "loads": [value] })).into_response()
}

#[derive(Clone, Copy)]
enum Endpoint {
    Chat,
    Completions,
}

impl Endpoint {
    fn mock_id(self) -> &'static str {
        match self {
            Endpoint::Chat => "chatcmpl-mock",
            Endpoint::Completions => "cmpl-mock",
        }
    }

    fn stream_object(self) -> &'static str {
        match self {
            Endpoint::Chat => "chat.completion.chunk",
            Endpoint::Completions => "text_completion",
        }
    }
}

#[derive(Clone, Copy)]
enum Route {
    Chat,
    Completions,
    Generate,
}

impl Route {
    fn endpoint(self) -> Endpoint {
        match self {
            Route::Chat | Route::Generate => Endpoint::Chat,
            Route::Completions => Endpoint::Completions,
        }
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle(Route::Chat, state, headers, body).await
}

async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle(Route::Completions, state, headers, body).await
}

async fn generate(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    handle(Route::Generate, state, headers, body).await
}

async fn messages(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    receive(state, headers, body, handle_messages).await
}

async fn flush_cache(State(state): State<Arc<AppState>>) -> Response {
    let message = state.ops.flush(state.engine.iter());
    Json(json!({ "status": "ok", "message": message })).into_response()
}

async fn start_profile(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let options = if body.is_empty() {
        ProfileOptions::default()
    } else {
        match serde_json::from_slice::<ProfileOptions>(&body) {
            Ok(options) => options,
            Err(e) => {
                return (StatusCode::BAD_REQUEST, format!("profile options: {e}")).into_response()
            }
        }
    };
    profile_answer(state.ops.start_profile(options))
}

async fn stop_profile(State(state): State<Arc<AppState>>) -> Response {
    profile_answer(state.ops.stop_profile())
}

fn profile_answer(result: Result<String, String>) -> Response {
    match result {
        Ok(message) => Json(json!({ "status": "ok", "message": message })).into_response(),
        Err(message) => (StatusCode::CONFLICT, message).into_response(),
    }
}

/// `GET /server_info` (and its older spelling `/get_server_info`): what the
/// gateway's metadata read of an HTTP engine asks for. A disaggregated worker
/// reports its role and, on the prefill side, the port its partners
/// rendezvous on, as the engines' server info carries them; the mock moves
/// no KV cache and names the one transport the gateway pairs its workers on.
async fn server_info(State(state): State<Arc<AppState>>) -> Response {
    state.ops.record_call(Call::HttpServerInfo);
    let mut info = json!({ "model_path": state.cfg.model_id });
    if let Some(role) = state.cfg.role {
        info["disaggregation_mode"] = json!(role.as_str());
        info["disaggregation_transfer_backend"] = json!(KV_TRANSPORT);
        if let Some(port) = state.bootstrap_port {
            info["disaggregation_bootstrap_port"] = json!(port);
        }
    }
    Json(info).into_response()
}

async fn model_info(State(state): State<Arc<AppState>>) -> Response {
    state.ops.record_call(Call::HttpModelInfo);
    Json(json!({ "model_path": state.cfg.model_id, "is_generation": true })).into_response()
}

fn bootstrap_of(request: &Value, own_port: Option<u16>) -> Result<(), (&'static str, String)> {
    match request.get("bootstrap_room") {
        Some(room) if !room.is_null() => {}
        _ => {
            return Err((
                "bootstrap_room",
                "a disaggregated request carries no bootstrap_room".to_string(),
            ));
        }
    }
    let Some(own) = own_port else {
        return Ok(());
    };
    // A missing or null port means the engines' default 8998; a worker on another port refuses it.
    let names_own = |port: &Value| match port {
        Value::Null => own == DEFAULT_BOOTSTRAP_PORT,
        port => port.as_u64() == Some(u64::from(own)),
    };
    let named: &[Value] = match request.get("bootstrap_port") {
        Some(Value::Array(ports)) => ports,
        Some(port) => std::slice::from_ref(port),
        None => &[Value::Null],
    };
    if named.is_empty() || !named.iter().all(names_own) {
        return Err((
            "bootstrap_port",
            format!(
                "bootstrap_port {} is not this worker's {own} (a missing port means {DEFAULT_BOOTSTRAP_PORT})",
                request.get("bootstrap_port").unwrap_or(&Value::Null)
            ),
        ));
    }
    Ok(())
}

fn error_response(status: StatusCode, kind: &str, message: &str, param: Option<&str>) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": kind,
                "param": param,
                "code": status.as_u16(),
            }
        })),
    )
        .into_response()
}

fn bad_request(param: &'static str, why: String) -> Response {
    error_response(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        &why,
        Some(param),
    )
}

const MOCK_INPUT_TOKEN_LOGPROB: f64 = -0.1;

fn wants_generate_logprob(request: &Value) -> bool {
    request
        .get("return_logprob")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn generate_input_token_logprobs(
    role: Option<Role>,
    request: &Value,
    prompt_ids: &[u32],
    prompt_text: &str,
    media_tokens_per_item: u32,
) -> Result<Option<Value>, Response> {
    if !wants_generate_logprob(request) {
        return Ok(None);
    }
    let start_len = match request.get("logprob_start_len") {
        None | Some(Value::Null) => -1i64,
        Some(v) => match v.as_i64() {
            Some(n) => n,
            None => {
                return Err(bad_request(
                    "logprob_start_len",
                    format!("logprob_start_len must be an integer, got {v}"),
                ));
            }
        },
    };
    if start_len > i64::try_from(prompt_ids.len()).unwrap_or(i64::MAX) {
        let error_msg = format!(
            "req.logprob_start_len={start_len} is higher than the number of input tokens \
             len(req.origin_input_ids)={}. Please use a smaller logprob_start_len.",
            prompt_ids.len()
        );
        return Err(bad_request("logprob_start_len", error_msg));
    }
    if role == Some(Role::Decode) {
        return Ok(Some(json!([])));
    }
    let start = if start_len < 0 {
        prompt_ids.len()
    } else {
        usize::try_from(start_len).unwrap_or(prompt_ids.len())
    };
    if start >= prompt_ids.len() {
        return Ok(Some(json!([])));
    }
    let return_text = request
        .get("return_text_in_logprobs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let labels: Vec<Option<&str>> = if return_text {
        prompt_token_labels(request, prompt_text, media_tokens_per_item)
    } else {
        Vec::new()
    };
    let entries: Vec<Value> = prompt_ids[start..]
        .iter()
        .enumerate()
        .map(|(offset, &token_id)| {
            let logprob = if offset == 0 {
                Value::Null
            } else {
                json!(MOCK_INPUT_TOKEN_LOGPROB)
            };
            let text = if return_text {
                Value::String(
                    labels
                        .get(start + offset)
                        .copied()
                        .flatten()
                        .unwrap_or("x")
                        .to_string(),
                )
            } else {
                Value::Null
            };
            json!([logprob, token_id, text])
        })
        .collect();
    Ok(Some(Value::Array(entries)))
}

fn prompt_side_response(
    route: Route,
    model: &str,
    prompt_len: usize,
    finish_reason: &str,
    stream: bool,
    (started, created): (Instant, u64),
    input_logprobs: Option<&Value>,
) -> Response {
    if matches!(route, Route::Generate) {
        let id = next_request_id();
        let prompt = u32::try_from(prompt_len).unwrap_or(u32::MAX);
        let frame = generate_frame(
            "",
            &[],
            &id,
            Some((finish_reason, started)),
            (prompt, 0, 0),
            input_logprobs,
        );
        if stream {
            let frames: [Result<Event, Infallible>; 2] = [
                Ok(Event::default().data(frame.to_string())),
                Ok(Event::default().data("[DONE]")),
            ];
            return Sse::new(stream::iter(frames)).into_response();
        }
        return Json(frame).into_response();
    }
    let endpoint = route.endpoint();
    if stream {
        let mut frames: Vec<Result<Event, Infallible>> = Vec::with_capacity(3);
        if matches!(endpoint, Endpoint::Chat) {
            let role = role_chunk(endpoint.mock_id(), created, model, 0);
            frames.push(Ok(Event::default().data(role.to_string())));
        }
        let finish = match endpoint {
            Endpoint::Chat => json!({"index": 0, "delta": {}, "finish_reason": finish_reason}),
            Endpoint::Completions => {
                json!({"index": 0, "text": "", "finish_reason": finish_reason})
            }
        };
        frames.push(Ok(
            Event::default().data(scripted_chunk(endpoint, created, model, finish).to_string())
        ));
        frames.push(Ok(Event::default().data("[DONE]")));
        return Sse::new(stream::iter(frames)).into_response();
    }
    let usage = json!({
        "prompt_tokens": prompt_len,
        "completion_tokens": 0,
        "total_tokens": prompt_len,
    });
    let id = endpoint.mock_id();
    let body = match endpoint {
        Endpoint::Chat => json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": ""},
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }),
        Endpoint::Completions => json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
            "usage": usage,
        }),
    };
    Json(body).into_response()
}

fn is_vllm_handoff_only(parsed: &Value) -> bool {
    parsed.get("bootstrap_room").is_none_or(Value::is_null)
        && parsed
            .get("kv_transfer_params")
            .is_some_and(Value::is_object)
}

fn vllm_handoff_request(parsed: &Value) -> Option<&serde_json::Map<String, Value>> {
    if !is_vllm_handoff_only(parsed) {
        return None;
    }
    let params = parsed.get("kv_transfer_params")?.as_object()?;
    (params.get("do_remote_decode") == Some(&Value::Bool(true))).then_some(params)
}

fn is_u32_id_list(items: &[Value]) -> bool {
    !items.is_empty()
        && items
            .iter()
            .all(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()).is_some())
}

fn vllm_prefill_prompt_len(endpoint: Endpoint, parsed: &Value, fallback: usize) -> usize {
    if matches!(endpoint, Endpoint::Completions) {
        if let Some(items) = parsed.get("prompt").and_then(Value::as_array) {
            if is_u32_id_list(items) {
                return items.len();
            }
            if !items.is_empty()
                && items
                    .iter()
                    .all(|v| v.as_array().is_some_and(|inner| is_u32_id_list(inner)))
            {
                return items.iter().filter_map(Value::as_array).map(Vec::len).sum();
            }
        }
    }
    fallback
}

fn vllm_prefill_response(
    endpoint: Endpoint,
    state: &AppState,
    prompt_len: usize,
    req_params: &serde_json::Map<String, Value>,
    finish_reason: &str,
    stream: bool,
    created: u64,
) -> Response {
    let errored = finish_reason == "error";
    let id = next_request_id();
    let reason = if errored { "error" } else { "length" };
    let info_overrides = state.info_overrides();
    let kv_params = (!errored).then(|| {
        vllm_prefill_transfer_params(PrefillHandoff {
            cfg: &state.cfg,
            info_overrides: &info_overrides,
            worker_name: state.ops.name(),
            request_id: &id,
            prompt_tokens: prompt_len,
            cached_tokens: 0,
            req_params,
        })
    });
    let kv_params = kv_params.flatten();
    let model = state.cfg.model_id.as_str();
    if stream {
        let mut events: Vec<Result<Event, Infallible>> = Vec::with_capacity(4);
        if matches!(endpoint, Endpoint::Chat) {
            let role = role_chunk(&id, created, model, 0);
            events.push(Ok(Event::default().data(role.to_string())));
        }
        if !errored {
            let tok = token_chunk(endpoint, &id, created, model);
            events.push(Ok(Event::default().data(tok.to_string())));
        }
        let mut finish = final_chunk(endpoint, &id, created, model, reason);
        if let Some(params) = kv_params {
            finish["kv_transfer_params"] = params;
        }
        events.push(Ok(Event::default().data(finish.to_string())));
        events.push(Ok(Event::default().data("[DONE]")));
        return Sse::new(stream::iter(events)).into_response();
    }
    let (content, completion_tokens) = if errored { ("", 0usize) } else { ("x", 1usize) };
    let usage = json!({
        "prompt_tokens": prompt_len,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_len + completion_tokens,
    });
    let mut body = match endpoint {
        Endpoint::Chat => json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": reason,
            }],
            "usage": usage,
        }),
        Endpoint::Completions => json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": content, "finish_reason": reason}],
            "usage": usage,
        }),
    };
    if let Some(params) = kv_params {
        body["kv_transfer_params"] = params;
    }
    Json(body).into_response()
}

struct Incoming {
    parsed: Value,
    stream_requested: bool,
    script_active: bool,
    prompt_text: String,
    prompt_ids: Vec<u32>,
}

struct RequestGuard {
    _drain: InFlight,
    state: Arc<AppState>,
    abort_id: Option<String>,
    engine_abort: Option<String>,
    engine_error_fired: Option<Arc<AtomicBool>>,
    admitted: bool,
}

impl RequestGuard {
    fn admit(&mut self) {
        if !self.admitted {
            self.state.concurrency.admit();
            self.admitted = true;
        }
    }

    fn track_engine(&mut self, request_id: String, engine_error_fired: Option<Arc<AtomicBool>>) {
        self.engine_abort = Some(request_id);
        self.engine_error_fired = engine_error_fired;
    }

    fn engine_error_fired(&self) -> bool {
        self.engine_error_fired
            .as_ref()
            .is_some_and(|fired| fired.load(Ordering::Acquire))
    }

    async fn admit_canned(&mut self) {
        self.admit();
        let delay = self.state.cfg.gen_delay;
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
    }

    async fn admit_prefill(&mut self) -> Result<&'static str, Response> {
        let finish_error = match &self.state.engine {
            Some(engine) => engine
                .admit_without_tokens()
                .await
                .map_err(injected_error)?,
            None => false,
        };
        self.admit_canned().await;
        Ok(if finish_error { "error" } else { "stop" })
    }

    fn finish(mut self) {
        self.abort_id = None;
        self.engine_abort = None;
    }

    fn finish_cut(mut self) {
        self.abort_id = None;
    }

    fn watch(self, response: Response) -> Response {
        if response
            .headers()
            .get(CONTENT_TYPE)
            .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"))
        {
            return response.map(|body| {
                let mut frames = body.into_data_stream();
                let mut request = Some(self);
                Body::from_stream(stream::poll_fn(move |cx| {
                    let next = frames.poll_next_unpin(cx);
                    match &next {
                        Poll::Ready(None) => {
                            if let Some(done) = request.take() {
                                done.finish();
                            }
                        }
                        Poll::Ready(Some(Err(_))) => {
                            if let Some(done) = request.take() {
                                done.finish_cut();
                            }
                        }
                        Poll::Ready(Some(Ok(_))) => {
                            if request
                                .as_ref()
                                .is_some_and(RequestGuard::engine_error_fired)
                            {
                                if let Some(done) = request.take() {
                                    done.finish_cut();
                                }
                            }
                        }
                        Poll::Pending => {}
                    }
                    next
                }))
            });
        }
        // Non-streamed realistic handlers return 2xx only after reading `GenEvent::Done`.
        if response.status().is_success() {
            self.finish();
        } else {
            self.finish_cut();
        }
        response
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        if self.admitted {
            self.state.concurrency.finish();
        }
        if let Some(id) = &self.abort_id {
            self.state.ops.record_abort(id);
        }
        // Last, so a reader that sees the engine release also sees the counts above.
        if let Some(id) = self.engine_abort.take() {
            if let Some(engine) = &self.state.engine {
                engine.abort(id);
            }
        }
    }
}

async fn receive(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Bytes,
    answer: impl AsyncFnOnce(Arc<AppState>, Incoming, &mut RequestGuard) -> Response,
) -> Response {
    receive_on(state, headers, body, false, answer).await
}

async fn receive_on(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Bytes,
    allow_kv_handoff: bool,
    answer: impl AsyncFnOnce(Arc<AppState>, Incoming, &mut RequestGuard) -> Response,
) -> Response {
    let drain = InFlight::enter();
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let rid = parsed.get("rid").and_then(Value::as_str);
    let x_request_id = headers.get("x-request-id").and_then(|v| v.to_str().ok());
    state
        .ops
        .record_request(state.cfg.role, rid.unwrap_or_default(), x_request_id);
    let mut request = RequestGuard {
        _drain: drain,
        state: Arc::clone(&state),
        abort_id: Some(rid.or(x_request_id).unwrap_or_default().to_string()),
        engine_abort: None,
        engine_error_fired: None,
        admitted: false,
    };
    let response = match incoming(&state, parsed, allow_kv_handoff) {
        Ok(input) => answer(state, input, &mut request).await,
        Err(refused) => refused,
    };
    request.watch(response)
}

fn incoming(state: &AppState, parsed: Value, allow_kv_handoff: bool) -> Result<Incoming, Response> {
    // The rendezvous check is pure and runs before anything is spent, so an armed fault waits for a
    // request this side serves.
    if state.cfg.role.is_some() {
        let has_vllm_handoff = allow_kv_handoff && is_vllm_handoff_only(&parsed);
        if !has_vllm_handoff {
            if let Err((param, why)) = bootstrap_of(&parsed, state.bootstrap_port) {
                return Err(bad_request(param, why));
            }
        }
    }
    let stream_requested = parsed
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let script_active = script::active();
    let (prompt_text, prompt_ids) = if script_active
        || state.engine.is_some()
        || state.cfg.role == Some(Role::Prefill)
        || wants_generate_logprob(&parsed)
    {
        let text = extract_prompt_text(&parsed);
        let ids = prompt_token_ids(&parsed, &text, state.cfg.media_tokens_per_item);
        (text, ids)
    } else {
        (String::new(), Vec::new())
    };
    Ok(Incoming {
        parsed,
        stream_requested,
        script_active,
        prompt_text,
        prompt_ids,
    })
}

struct Submitted {
    request_id: String,
    rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    cut: Cut,
    prompt_tokens: u32,
}

async fn submit_realistic(
    engine: &Engine,
    parsed: &Value,
    prompt_ids: Vec<u32>,
    request: &mut RequestGuard,
) -> Result<Submitted, Response> {
    let injected = engine.inject();
    if let Some(fault) = &injected {
        if !fault.stall.is_zero() {
            tokio::time::sleep(fault.stall).await;
        }
        if fault.status != 0 && fault.after_tokens.is_none() {
            engine.record_failure();
            return Err(injected_error(fault.status));
        }
    }
    // Streamed OpenAI routes report `finish=error` in band as vLLM's error frame;
    // the other HTTP paths answer or cut with 500.
    let mut engine_error_fired = None;
    let cut = injected.and_then(|fault| {
        let after = fault.after_tokens?;
        let end = if fault.finish_error {
            let fired = Arc::new(AtomicBool::new(false));
            engine_error_fired = Some(Arc::clone(&fired));
            CutEnd::EngineError(fired)
        } else {
            CutEnd::Status(fault.status)
        };
        Some((after, end, engine.cut_counter()))
    });
    let prompt_tokens = u32::try_from(prompt_ids.len()).unwrap_or(u32::MAX);
    let max_new = extract_max_tokens(parsed).unwrap_or(request.state.cfg.output_tokens);
    let request_id = next_request_id();
    let (tx, rx) = mpsc::unbounded_channel();
    request.admit();
    engine.submit(NewRequest {
        request_id: request_id.clone(),
        prompt_token_ids: prompt_ids,
        max_new,
        choice: 0,
        events: tx,
    });
    request.track_engine(request_id.clone(), engine_error_fired);
    Ok(Submitted {
        request_id,
        rx,
        cut,
        prompt_tokens,
    })
}

async fn handle(route: Route, state: Arc<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let started = Instant::now();
    let created = unix_timestamp();
    let allow_kv_handoff = matches!(route, Route::Chat | Route::Completions);
    receive_on(
        state,
        headers,
        body,
        allow_kv_handoff,
        async move |state, input, request| {
            completion_response(route, state, input, request, started, created).await
        },
    )
    .await
}

async fn completion_response(
    route: Route,
    state: Arc<AppState>,
    input: Incoming,
    request: &mut RequestGuard,
    started: Instant,
    created: u64,
) -> Response {
    let endpoint = route.endpoint();
    let Incoming {
        parsed,
        stream_requested,
        script_active,
        prompt_text,
        prompt_ids,
    } = input;

    if let Err(refused) = validate_openai_max_tokens(route, &parsed) {
        return refused;
    }

    let (input_logprobs, logprob_prompt_tokens) =
        if matches!(route, Route::Generate) && wants_generate_logprob(&parsed) {
            match extract_input_ids(&parsed) {
                Ok(Some(ids)) => {
                    match generate_input_token_logprobs(state.cfg.role, &parsed, &ids, "", 0) {
                        Ok(lp) => (lp, Some(u32::try_from(ids.len()).unwrap_or(u32::MAX))),
                        Err(refused) => return refused,
                    }
                }
                Ok(None) => match generate_input_token_logprobs(
                    state.cfg.role,
                    &parsed,
                    &prompt_ids,
                    &prompt_text,
                    state.cfg.media_tokens_per_item,
                ) {
                    Ok(lp) => (
                        lp,
                        Some(u32::try_from(prompt_ids.len()).unwrap_or(u32::MAX)),
                    ),
                    Err(refused) => return refused,
                },
                Err(_) => (None, None),
            }
        } else {
            (None, None)
        };

    if state.cfg.role == Some(Role::Prefill) {
        let finish_reason = match request.admit_prefill().await {
            Ok(finish_reason) => finish_reason,
            Err(refused) => return refused,
        };
        if matches!(route, Route::Chat | Route::Completions) {
            if let Some(params) = vllm_handoff_request(&parsed) {
                let prompt_len = vllm_prefill_prompt_len(endpoint, &parsed, prompt_ids.len());
                return vllm_prefill_response(
                    endpoint,
                    &state,
                    prompt_len,
                    params,
                    finish_reason,
                    stream_requested,
                    created,
                );
            }
        }
        let prompt_len = match route {
            Route::Generate => match extract_input_ids(&parsed) {
                Ok(Some(ids)) => ids.len(),
                _ => prompt_ids.len(),
            },
            Route::Chat | Route::Completions => prompt_ids.len(),
        };
        return prompt_side_response(
            route,
            &state.cfg.model_id,
            prompt_len,
            finish_reason,
            stream_requested,
            (started, created),
            input_logprobs.as_ref(),
        );
    }

    let (prompt_ids, batch_missed) =
        if matches!(route, Route::Generate) && (script_active || state.engine.is_some()) {
            match extract_input_ids(&parsed) {
                Ok(Some(ids)) => (ids, false),
                Ok(None) => (prompt_ids, false),
                Err(why) => {
                    let refuse =
                        state.engine.is_some() || script::refuses_batch_or_misses(state.ops.name());
                    if refuse {
                        tracing::error!("{}: {why}", state.ops.name());
                        return (StatusCode::PRECONDITION_FAILED, why).into_response();
                    }
                    (prompt_ids, true)
                }
            }
        } else {
            (prompt_ids, false)
        };

    if script_active && !batch_missed {
        match script::take_per_choice(
            state.ops.name(),
            &prompt_ids,
            Some(&prompt_text),
            extract_n(route, &parsed),
        ) {
            Ok(Some(answers)) => {
                let limit = extract_max_tokens(&parsed);
                if let Some(why) = answers
                    .iter()
                    .find_map(|answer| answer.http_cut_refusal(limit))
                {
                    tracing::error!("{}: {why}", state.ops.name());
                    return (StatusCode::PRECONDITION_FAILED, why).into_response();
                }
                request.admit();
                let answers = answers
                    .into_iter()
                    .map(|answer| answer.cut_to(limit))
                    .collect();
                if matches!(route, Route::Generate) {
                    return scripted_generate_response(
                        answers,
                        prompt_ids.len(),
                        stream_requested,
                        started,
                        input_logprobs,
                    )
                    .await;
                }
                return scripted_response(
                    endpoint,
                    &state.cfg,
                    &parsed,
                    answers,
                    prompt_ids.len(),
                    stream_requested,
                    created,
                )
                .await;
            }
            Ok(None) => {}
            // A failed script precondition answers a status the gateway does not retry, so the reason
            // reaches the test instead of a retry's canned choice.
            Err(why) => return (StatusCode::PRECONDITION_FAILED, why).into_response(),
        }
    }

    let include_usage = wants_usage(&parsed);
    if let Some(engine) = &state.engine {
        let Submitted {
            request_id,
            rx,
            cut,
            prompt_tokens,
        } = match submit_realistic(engine, &parsed, prompt_ids, request).await {
            Ok(submitted) => submitted,
            Err(refused) => return refused,
        };
        if matches!(route, Route::Generate) {
            return if stream_requested {
                Sse::new(realistic_generate_frames(
                    rx,
                    request_id,
                    started,
                    cut,
                    input_logprobs,
                ))
                .into_response()
            } else {
                realistic_generate_completion(rx, request_id, started, cut, input_logprobs).await
            };
        }
        let model = state.cfg.model_id.clone();
        return if stream_requested {
            Sse::new(realistic_frames(
                rx,
                request_id,
                created,
                model,
                endpoint,
                include_usage,
                cut,
            ))
            .into_response()
        } else {
            realistic_completion(rx, request_id, created, model, prompt_tokens, endpoint, cut).await
        };
    }

    request.admit_canned().await;
    let canned_logprobs = input_logprobs.as_ref().zip(logprob_prompt_tokens);
    if stream_requested {
        canned_stream(route, &state.cfg, created, include_usage, canned_logprobs).into_response()
    } else {
        Json(canned_answer(route, &state.cfg, created, canned_logprobs)).into_response()
    }
}

async fn handle_messages(
    state: Arc<AppState>,
    input: Incoming,
    request: &mut RequestGuard,
) -> Response {
    let Incoming {
        parsed,
        stream_requested,
        script_active,
        prompt_text,
        prompt_ids,
    } = input;
    let model = state.cfg.model_id.clone();
    let prompt_tokens = u32::try_from(prompt_ids.len()).unwrap_or(u32::MAX);

    if state.cfg.role == Some(Role::Prefill) {
        let finish_reason = match request.admit_prefill().await {
            Ok(finish_reason) => finish_reason,
            Err(refused) => return refused,
        };
        let answer = MessageAnswer {
            text: String::new(),
            pieces: Vec::new(),
            finish_reason: finish_reason.to_string(),
            stop_sequence: None,
            input_tokens: prompt_tokens,
            output_tokens: 0,
            delay: Duration::ZERO,
        };
        return answer.response(&model, stream_requested).await;
    }

    if script_active {
        match script::take_per_choice(state.ops.name(), &prompt_ids, Some(&prompt_text), 1) {
            Ok(Some(answers)) => {
                if let Some(answer) = answers.into_iter().next() {
                    let limit = extract_max_tokens(&parsed);
                    if let Some(why) = answer.http_cut_refusal(limit) {
                        tracing::error!("{}: {why}", state.ops.name());
                        return (StatusCode::PRECONDITION_FAILED, why).into_response();
                    }
                    request.admit();
                    let answer = answer.cut_to(limit);
                    if !answer.stall.is_zero() {
                        tokio::time::sleep(answer.stall).await;
                    }
                    let answer = MessageAnswer::scripted(&answer, prompt_ids.len());
                    return answer.response(&model, stream_requested).await;
                }
            }
            Ok(None) => {}
            Err(why) => return (StatusCode::PRECONDITION_FAILED, why).into_response(),
        }
    }

    if let Some(engine) = &state.engine {
        let Submitted {
            rx,
            cut,
            prompt_tokens,
            ..
        } = match submit_realistic(engine, &parsed, prompt_ids, request).await {
            Ok(submitted) => submitted,
            Err(refused) => return refused,
        };
        return if stream_requested {
            let frames = messages_realistic_frames(rx, model, prompt_tokens, cut);
            Sse::new(frames).into_response()
        } else {
            messages_realistic_body(rx, &model, prompt_tokens, cut).await
        };
    }

    request.admit_canned().await;
    let answer = MessageAnswer {
        text: "mock".to_string(),
        pieces: vec![
            "x".to_string();
            usize::try_from(state.cfg.output_tokens).unwrap_or(usize::MAX)
        ],
        finish_reason: "stop".to_string(),
        stop_sequence: None,
        input_tokens: 1,
        output_tokens: state.cfg.output_tokens,
        delay: Duration::ZERO,
    };
    answer.response(&model, stream_requested).await
}

struct MessageAnswer {
    text: String,
    pieces: Vec<String>,
    finish_reason: String,
    stop_sequence: Option<Value>,
    input_tokens: u32,
    output_tokens: u32,
    delay: Duration,
}

impl MessageAnswer {
    fn scripted(answer: &Answer, prompt_len: usize) -> Self {
        MessageAnswer {
            text: answer.text(),
            pieces: answer
                .text_frames()
                .iter()
                .map(script::Frame::text)
                .collect(),
            finish_reason: answer.finish_reason.clone(),
            stop_sequence: match answer.matched_stop.as_ref() {
                Some(MatchedStop::Text(text)) => Some(json!(text)),
                Some(MatchedStop::Token(_)) | None => None,
            },
            input_tokens: answer.prompt_tokens(prompt_len),
            output_tokens: answer.completion_tokens(),
            delay: answer.delay,
        }
    }

    fn stop_reason(&self) -> &'static str {
        stop_reason(&self.finish_reason, self.stop_sequence.is_some())
    }

    async fn response(self, model: &str, stream: bool) -> Response {
        // The Messages shape has no `error` stop reason, so an `error` finish answers a 500.
        if self.finish_reason == "error" {
            return injected_error(500);
        }
        if stream {
            return Sse::new(self.events(model)).into_response();
        }
        let pauses = answer_pauses(self.delay, self.pieces.len());
        if !pauses.is_zero() {
            tokio::time::sleep(pauses).await;
        }
        Json(self.json(model)).into_response()
    }

    fn json(&self, model: &str) -> Value {
        json!({
            "id": "msg-mock",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": self.text}],
            "stop_reason": self.stop_reason(),
            "stop_sequence": self.stop_sequence,
            "usage": {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens},
        })
    }

    fn events(self, model: &str) -> impl Stream<Item = Result<Event, Infallible>> {
        let prelude = [
            message_start_event(model, self.input_tokens),
            content_block_start_event(),
        ];
        let tail = [
            content_block_stop_event(),
            message_delta_event(
                self.stop_reason(),
                self.stop_sequence.as_ref(),
                self.output_tokens,
            ),
            message_stop_event(),
        ];
        let delay = self.delay;
        let deltas = stream::iter(self.pieces.into_iter().enumerate()).then(
            move |(index, piece)| async move {
                if index > 0 && !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                text_delta_event(&piece)
            },
        );
        stream::iter(prelude)
            .chain(deltas)
            .chain(stream::iter(tail))
            .map(Ok::<Event, Infallible>)
    }
}

fn stop_reason(finish_reason: &str, stopped_on_sequence: bool) -> &'static str {
    if stopped_on_sequence {
        return "stop_sequence";
    }
    match finish_reason {
        "length" => "max_tokens",
        "tool_calls" => "tool_use",
        _ => "end_turn",
    }
}

fn message_start_event(model: &str, input_tokens: u32) -> Event {
    let message = json!({
        "type": "message_start",
        "message": {
            "id": "msg-mock",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": Value::Null,
            "stop_sequence": Value::Null,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    });
    Event::default()
        .event("message_start")
        .data(message.to_string())
}

fn content_block_start_event() -> Event {
    let start = json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    });
    Event::default()
        .event("content_block_start")
        .data(start.to_string())
}

fn text_delta_event(text: &str) -> Event {
    let delta = json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": text},
    });
    Event::default()
        .event("content_block_delta")
        .data(delta.to_string())
}

fn content_block_stop_event() -> Event {
    let stop = json!({"type": "content_block_stop", "index": 0});
    Event::default()
        .event("content_block_stop")
        .data(stop.to_string())
}

fn message_delta_event(
    stop_reason: &str,
    stop_sequence: Option<&Value>,
    output_tokens: u32,
) -> Event {
    let delta = json!({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
        "usage": {"output_tokens": output_tokens},
    });
    Event::default()
        .event("message_delta")
        .data(delta.to_string())
}

fn message_stop_event() -> Event {
    Event::default()
        .event("message_stop")
        .data(json!({"type": "message_stop"}).to_string())
}

async fn messages_realistic_body(
    mut rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    model: &str,
    prompt_tokens: u32,
    cut: Cut,
) -> Response {
    let mut served = 0u32;
    let mut completion_tokens = 0u32;
    let mut finish_reason = "stop";
    let mut done = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            engine::GenEvent::Token { .. } => {
                if let Some(end) = cut_after(&cut, served) {
                    return injected_error(end.status());
                }
                served += 1;
            }
            engine::GenEvent::Done {
                completion_tokens: c,
                finish_reason: reason,
                ..
            } => {
                completion_tokens = c;
                finish_reason = reason;
                done = true;
            }
        }
    }
    if !done {
        return engine_closed_response();
    }
    let answer = MessageAnswer {
        text: "x".repeat(usize::try_from(served).unwrap_or(usize::MAX)),
        pieces: Vec::new(),
        finish_reason: finish_reason.to_string(),
        stop_sequence: None,
        input_tokens: prompt_tokens,
        output_tokens: completion_tokens,
        delay: Duration::ZERO,
    };
    Json(answer.json(model)).into_response()
}

fn messages_realistic_frames(
    rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    model: String,
    prompt_tokens: u32,
    cut: Cut,
) -> impl Stream<Item = Result<Event, io::Error>> {
    enum St {
        Start {
            rx: mpsc::UnboundedReceiver<engine::GenEvent>,
            cut: Cut,
        },
        BlockStart {
            rx: mpsc::UnboundedReceiver<engine::GenEvent>,
            cut: Cut,
        },
        Active {
            rx: mpsc::UnboundedReceiver<engine::GenEvent>,
            cut: Cut,
            served: u32,
        },
        MessageDelta {
            served: u32,
            finish_reason: &'static str,
        },
        MessageStop,
        Ended,
    }
    stream::unfold(
        (St::Start { rx, cut }, model),
        move |(st, model)| async move {
            let (event, next) = match st {
                St::Start { rx, cut } => (
                    message_start_event(&model, prompt_tokens),
                    St::BlockStart { rx, cut },
                ),
                St::BlockStart { rx, cut } => (
                    content_block_start_event(),
                    St::Active { rx, cut, served: 0 },
                ),
                St::Active {
                    mut rx,
                    cut,
                    served,
                } => match rx.recv().await {
                    Some(engine::GenEvent::Token { .. }) => {
                        if let Some(end) = cut_after(&cut, served) {
                            let cut = io::Error::other(format!("injected {}", end.status()));
                            return Some((Err(cut), (St::Ended, model)));
                        }
                        (
                            text_delta_event("x"),
                            St::Active {
                                rx,
                                cut,
                                served: served + 1,
                            },
                        )
                    }
                    Some(engine::GenEvent::Done { finish_reason, .. }) => (
                        content_block_stop_event(),
                        St::MessageDelta {
                            served,
                            finish_reason,
                        },
                    ),
                    None => return Some((Err(engine_closed_error()), (St::Ended, model))),
                },
                St::MessageDelta {
                    served,
                    finish_reason,
                } => (
                    message_delta_event(stop_reason(finish_reason, false), None, served),
                    St::MessageStop,
                ),
                St::MessageStop => (message_stop_event(), St::Ended),
                St::Ended => return None,
            };
            Some((Ok(event), (next, model)))
        },
    )
}

fn canned_usage(cfg: &Config) -> Value {
    json!({
        "prompt_tokens": 1,
        "completion_tokens": cfg.output_tokens,
        "total_tokens": u64::from(cfg.output_tokens) + 1,
    })
}

fn canned_answer(
    route: Route,
    cfg: &Config,
    created: u64,
    input_logprobs: Option<(&Value, u32)>,
) -> Value {
    let usage = canned_usage(cfg);
    match route {
        Route::Chat => json!({
            "id": Endpoint::Chat.mock_id(),
            "object": "chat.completion",
            "created": created,
            "model": cfg.model_id,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "mock"},
                "finish_reason": "stop",
            }],
            "usage": usage,
        }),
        Route::Completions => json!({
            "id": Endpoint::Completions.mock_id(),
            "object": "text_completion",
            "created": created,
            "model": cfg.model_id,
            "choices": [{
                "index": 0,
                "text": "mock",
                "logprobs": null,
                "finish_reason": "stop",
            }],
            "usage": usage,
        }),
        Route::Generate => {
            let (prompt_tokens, logprobs) = match input_logprobs {
                Some((lp, prompt_tokens)) => (prompt_tokens, lp.clone()),
                None => (1, Value::Null),
            };
            json!({
                "text": "mock",
                "meta_info": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": cfg.output_tokens,
                    "completion_tokens_wo_jump_forward": cfg.output_tokens,
                    "input_token_logprobs": logprobs,
                    "output_token_logprobs": null,
                    "first_token_latency": cfg.gen_delay.as_secs_f64(),
                    "time_to_first_token": cfg.gen_delay.as_secs_f64(),
                    "time_per_output_token": 0.0,
                    "finish_reason": {"type": "stop", "reason": "stop"},
                },
            })
        }
    }
}

fn canned_stream(
    route: Route,
    cfg: &Config,
    created: u64,
    include_usage: bool,
    input_logprobs: Option<(&Value, u32)>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let mut events: Vec<Result<Event, Infallible>> = Vec::new();
    match route {
        Route::Generate => {
            events.push(Ok(Event::default().data(
                canned_answer(route, cfg, created, input_logprobs).to_string(),
            )));
        }
        Route::Chat | Route::Completions => {
            let endpoint = route.endpoint();
            let id = endpoint.mock_id();
            if matches!(endpoint, Endpoint::Chat) {
                let role = role_chunk(id, created, &cfg.model_id, 0);
                events.push(Ok(Event::default().data(role.to_string())));
            }
            let token = token_chunk(endpoint, id, created, &cfg.model_id).to_string();
            for _ in 0..cfg.output_tokens {
                events.push(Ok(Event::default().data(token.as_str())));
            }
            let frame = final_chunk(endpoint, id, created, &cfg.model_id, "stop");
            events.push(Ok(Event::default().data(frame.to_string())));
            if include_usage {
                let frame = usage_chunk(endpoint, id, created, &cfg.model_id, canned_usage(cfg));
                events.push(Ok(Event::default().data(frame.to_string())));
            }
        }
    }
    events.push(Ok(Event::default().data("[DONE]")));
    Sse::new(stream::iter(events))
}

fn wants_usage(request: &Value) -> bool {
    request
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn wants_logprobs(endpoint: Endpoint, request: &Value) -> bool {
    match (endpoint, request.get("logprobs")) {
        (Endpoint::Chat, Some(value)) => value.as_bool().unwrap_or(false),
        (Endpoint::Completions, Some(value)) => value.as_u64().is_some(),
        (_, None) => false,
    }
}

fn wants_top(endpoint: Endpoint, request: &Value) -> usize {
    let key = match endpoint {
        Endpoint::Chat => "top_logprobs",
        Endpoint::Completions => "logprobs",
    };
    request
        .get(key)
        .and_then(Value::as_u64)
        .map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX))
}

fn scripted_usage(answers: &[Answer], prompt_len: usize) -> Value {
    let first = answers.first();
    let prompt_tokens = first.map_or(0, |answer| answer.prompt_tokens(prompt_len));
    let completion_tokens: u32 = answers.iter().map(Answer::completion_tokens).sum();
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": { "cached_tokens": first.map_or(0, |answer| answer.cached_tokens) },
    })
}

fn scripted_logprobs(
    endpoint: Endpoint,
    answer: &Answer,
    pieces: &[String],
    logprobs: &[f32],
    top: &mut script::TopTable<String>,
) -> Value {
    let mut alternatives = answer.top_pieces_in(top, pieces, logprobs).into_iter();
    match endpoint {
        Endpoint::Chat => json!({
            "content": pieces.iter().zip(logprobs).map(|(piece, logprob)| json!({
                "token": piece,
                "logprob": logprob,
                "bytes": Value::Null,
                "top_logprobs": alternatives.next().unwrap_or_default().into_iter().map(|(token, logprob)| json!({
                    "token": token,
                    "logprob": logprob,
                    "bytes": Value::Null,
                })).collect::<Vec<Value>>(),
            })).collect::<Vec<Value>>(),
        }),
        Endpoint::Completions => json!({
            "tokens": pieces,
            "token_logprobs": logprobs,
            "top_logprobs": pieces.iter().map(|_| {
                alternatives
                    .next()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(token, logprob)| (token, json!(logprob)))
                    .collect::<serde_json::Map<String, Value>>()
            }).collect::<Vec<serde_json::Map<String, Value>>>(),
            "text_offset": [],
        }),
    }
}

fn answer_pauses(delay: Duration, frames: usize) -> Duration {
    let gaps = u32::try_from(frames.saturating_sub(1)).unwrap_or(u32::MAX);
    delay.saturating_mul(gaps)
}

fn buffered_pauses(answers: &[Answer]) -> Duration {
    answers.iter().fold(Duration::ZERO, |sum, answer| {
        sum.saturating_add(answer_pauses(answer.delay, answer.text_frames().len()))
    })
}

async fn scripted_response(
    endpoint: Endpoint,
    cfg: &Config,
    request: &Value,
    answers: Vec<Answer>,
    prompt_len: usize,
    stream: bool,
    created: u64,
) -> Response {
    let stall = Answer::stall_of(&answers);
    if !stall.is_zero() {
        tokio::time::sleep(stall).await;
    }
    let want_logprobs = wants_logprobs(endpoint, request);
    let top = if want_logprobs {
        wants_top(endpoint, request)
    } else {
        0
    };
    let usage = scripted_usage(&answers, prompt_len);
    let model = cfg.model_id.clone();
    if stream {
        let usage = wants_usage(request).then_some(usage);
        return Sse::new(scripted_frames(
            endpoint,
            created,
            model,
            answers,
            want_logprobs,
            top,
            usage,
        ))
        .into_response();
    }
    let pauses = buffered_pauses(&answers);
    if !pauses.is_zero() {
        tokio::time::sleep(pauses).await;
    }
    let choices: Vec<Value> = answers
        .iter()
        .enumerate()
        .map(|(index, answer)| {
            let text = answer.text();
            let mut choice = match endpoint {
                Endpoint::Chat => json!({
                    "index": index,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": answer.finish_reason,
                }),
                Endpoint::Completions => json!({
                    "index": index,
                    "text": text,
                    "finish_reason": answer.finish_reason,
                }),
            };
            if let Some(stop) = &answer.matched_stop {
                choice["matched_stop"] = stop.to_json();
            }
            if let (true, Some(pieces), Some(logprobs)) =
                (want_logprobs, &answer.output_text, &answer.logprobs)
            {
                if pieces.len() == logprobs.len() {
                    choice["logprobs"] = scripted_logprobs(
                        endpoint,
                        answer,
                        pieces,
                        logprobs,
                        &mut script::TopTable::new(top),
                    );
                }
            }
            choice
        })
        .collect();
    let id = endpoint.mock_id();
    let body = match endpoint {
        Endpoint::Chat => json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": choices,
            "usage": usage,
        }),
        Endpoint::Completions => json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": choices,
            "usage": usage,
        }),
    };
    Json(body).into_response()
}

fn scripted_frames(
    endpoint: Endpoint,
    created: u64,
    model: String,
    answers: Vec<Answer>,
    want_logprobs: bool,
    top: usize,
    usage: Option<Value>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    struct Choice {
        index: usize,
        answer: Answer,
        frames: std::collections::VecDeque<script::Frame>,
        started: bool,
        top: script::TopTable<String>,
    }
    struct Scripted {
        endpoint: Endpoint,
        created: u64,
        model: String,
        pending_roles: std::collections::VecDeque<usize>,
        choices: std::collections::VecDeque<Choice>,
        want_logprobs: bool,
        usage: Option<Value>,
        ended: bool,
    }
    let pending_roles = if matches!(endpoint, Endpoint::Chat) {
        (0..answers.len()).collect()
    } else {
        std::collections::VecDeque::new()
    };
    let choices = answers
        .into_iter()
        .enumerate()
        .map(|(index, answer)| Choice {
            index,
            frames: answer.text_frames().into(),
            answer,
            started: false,
            top: script::TopTable::new(top),
        })
        .collect();
    let init = Scripted {
        endpoint,
        created,
        model,
        pending_roles,
        choices,
        want_logprobs,
        usage,
        ended: false,
    };
    stream::unfold(init, |mut st| async move {
        if st.ended {
            return None;
        }
        if let Some(index) = st.pending_roles.pop_front() {
            let frame = role_chunk(Endpoint::Chat.mock_id(), st.created, &st.model, index);
            return Some((Ok(Event::default().data(frame.to_string())), st));
        }
        if st
            .choices
            .front()
            .is_some_and(|choice| choice.frames.is_empty())
        {
            let choice = st.choices.pop_front()?;
            let mut finish = match st.endpoint {
                Endpoint::Chat => json!({
                    "index": choice.index, "delta": {}, "finish_reason": choice.answer.finish_reason
                }),
                Endpoint::Completions => json!({
                    "index": choice.index, "text": "", "finish_reason": choice.answer.finish_reason
                }),
            };
            if let Some(stop) = &choice.answer.matched_stop {
                finish["matched_stop"] = stop.to_json();
            }
            let frame = scripted_chunk(st.endpoint, st.created, &st.model, finish);
            return Some((Ok(Event::default().data(frame.to_string())), st));
        }
        let Some(choice) = st.choices.front_mut() else {
            if let Some(usage) = st.usage.take() {
                let chunk = usage_chunk(
                    st.endpoint,
                    st.endpoint.mock_id(),
                    st.created,
                    &st.model,
                    usage,
                );
                return Some((Ok(Event::default().data(chunk.to_string())), st));
            }
            st.ended = true;
            return Some((Ok(Event::default().data("[DONE]")), st));
        };
        let frame = choice.frames.pop_front()?;
        if choice.started && !choice.answer.delay.is_zero() {
            tokio::time::sleep(choice.answer.delay).await;
        }
        let text = frame.text();
        let mut delta = match st.endpoint {
            Endpoint::Chat => json!({
                "index": choice.index, "delta": {"content": text}, "finish_reason": Value::Null
            }),
            Endpoint::Completions => json!({
                "index": choice.index, "text": text, "finish_reason": Value::Null
            }),
        };
        if st.want_logprobs
            && !frame.logprobs.is_empty()
            && frame.logprobs.len() == frame.pieces.len()
        {
            delta["logprobs"] = scripted_logprobs(
                st.endpoint,
                &choice.answer,
                &frame.pieces,
                &frame.logprobs,
                &mut choice.top,
            );
        }
        choice.started = true;
        let frame = scripted_chunk(st.endpoint, st.created, &st.model, delta);
        Some((Ok(Event::default().data(frame.to_string())), st))
    })
}

fn scripted_chunk(endpoint: Endpoint, created: u64, model: &str, choice: Value) -> Value {
    stream_chunk(
        endpoint,
        endpoint.mock_id(),
        created,
        model,
        vec![choice],
        None,
    )
}

fn scripted_generate_frame(
    text: &str,
    ids: &[u32],
    id: &str,
    index: Option<usize>,
    finish: Option<(&str, Instant, Option<&MatchedStop>)>,
    counts: (u32, u32, u32),
    input_logprobs: Option<&Value>,
) -> Value {
    let mut f = generate_frame(
        text,
        ids,
        id,
        finish.map(|(r, s, _)| (r, s)),
        counts,
        input_logprobs,
    );
    if let Some((_, _, Some(stop))) = finish {
        f["meta_info"]["matched_stop"] = stop.to_json();
    }
    if let Some(index) = index {
        f["index"] = json!(index);
    }
    f
}

async fn scripted_generate_response(
    answers: Vec<Answer>,
    prompt_len: usize,
    stream: bool,
    started: Instant,
    input_logprobs: Option<Value>,
) -> Response {
    let stall = Answer::stall_of(&answers);
    if !stall.is_zero() {
        tokio::time::sleep(stall).await;
    }
    let id = next_request_id();
    if stream {
        return Sse::new(scripted_generate_frames(
            answers,
            prompt_len,
            id,
            started,
            input_logprobs,
        ))
        .into_response();
    }
    let pauses = buffered_pauses(&answers);
    if !pauses.is_zero() {
        tokio::time::sleep(pauses).await;
    }
    let mut frames: Vec<Value> = answers
        .iter()
        .map(|a| {
            let counts = (
                a.prompt_tokens(prompt_len),
                a.completion_tokens(),
                a.cached_tokens,
            );
            let finish = Some((a.finish_reason.as_str(), started, a.matched_stop.as_ref()));
            scripted_generate_frame(
                &a.text(),
                &a.output_ids,
                &id,
                None,
                finish,
                counts,
                input_logprobs.as_ref(),
            )
        })
        .collect();
    let body = if frames.len() == 1 {
        frames.pop().unwrap_or(Value::Null)
    } else {
        Value::Array(frames)
    };
    Json(body).into_response()
}

fn scripted_generate_frames(
    answers: Vec<Answer>,
    prompt_len: usize,
    id: String,
    started: Instant,
    input_logprobs: Option<Value>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    struct Choice {
        index: Option<usize>,
        id: String,
        answer: Answer,
        frames: std::collections::VecDeque<script::Frame>,
        text: String,
        sent: u32,
        sent_ids: usize,
        started: bool,
    }
    let multi = answers.len() > 1;
    let choices: std::collections::VecDeque<Choice> = answers
        .into_iter()
        .enumerate()
        .map(|(i, answer)| Choice {
            index: multi.then_some(i),
            id: if multi {
                format!("{id}-{i}")
            } else {
                id.clone()
            },
            frames: answer.text_frames().into(),
            answer,
            text: String::new(),
            sent: 0,
            sent_ids: 0,
            started: false,
        })
        .collect();
    let input_logprobs = input_logprobs.map(|v| v.to_string());
    stream::unfold(
        (choices, false, input_logprobs),
        move |(mut choices, ended, input_logprobs)| async move {
            if ended {
                return None;
            }
            if choices.front().is_some_and(|c| c.frames.is_empty()) {
                let c = choices.pop_front()?;
                let a = &c.answer;
                let counts = (
                    a.prompt_tokens(prompt_len),
                    a.completion_tokens(),
                    a.cached_tokens,
                );
                let finish = Some((a.finish_reason.as_str(), started, a.matched_stop.as_ref()));
                let tail_ids = a.output_ids.get(c.sent_ids..).unwrap_or(&[]);
                let f = scripted_generate_frame(
                    &c.text,
                    tail_ids,
                    &c.id,
                    c.index,
                    finish,
                    counts,
                    input_logprobs.is_some().then_some(&Value::Null),
                );
                return Some((
                    Ok(Event::default().data(encode_generate_frame(&f, input_logprobs.as_deref()))),
                    (choices, false, input_logprobs),
                ));
            }
            let Some(c) = choices.front_mut() else {
                return Some((
                    Ok(Event::default().data("[DONE]")),
                    (choices, true, input_logprobs),
                ));
            };
            let frame = c.frames.pop_front()?;
            if c.started && !c.answer.delay.is_zero() {
                tokio::time::sleep(c.answer.delay).await;
            }
            c.started = true;
            c.text.push_str(&frame.text());
            c.sent = c
                .sent
                .saturating_add(u32::try_from(frame.pieces.len()).unwrap_or(u32::MAX));
            c.sent_ids += frame.ids.len();
            let counts = (
                c.answer.prompt_tokens(prompt_len),
                c.sent.min(c.answer.completion_tokens()),
                c.answer.cached_tokens,
            );
            let f = scripted_generate_frame(
                &c.text,
                &frame.ids,
                &c.id,
                c.index,
                None,
                counts,
                input_logprobs.is_some().then_some(&Value::Null),
            );
            Some((
                Ok(Event::default().data(encode_generate_frame(&f, input_logprobs.as_deref()))),
                (choices, false, input_logprobs),
            ))
        },
    )
}

fn injected_error(status: u16) -> Response {
    let code = StatusCode::from_u16(status)
        .ok()
        .filter(|code| code.is_client_error() || code.is_server_error())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    error_response(code, "fault", "injected", None)
}

fn engine_closed_error() -> io::Error {
    io::Error::new(
        io::ErrorKind::UnexpectedEof,
        "engine closed stream before completion",
    )
}

fn engine_closed_response() -> Response {
    error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        "server_error",
        "engine closed stream before completion",
        None,
    )
}

fn realistic_usage(prompt_tokens: u32, completion_tokens: u32, cached_tokens: u32) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": u64::from(prompt_tokens) + u64::from(completion_tokens),
        "cached_tokens": cached_tokens,
        "prompt_tokens_details": { "cached_tokens": cached_tokens },
    })
}

async fn realistic_completion(
    mut rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    request_id: String,
    created: u64,
    model: String,
    prompt_tokens: u32,
    endpoint: Endpoint,
    cut: Cut,
) -> Response {
    let mut served = 0u32;
    let mut done = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            engine::GenEvent::Token { .. } => {
                if let Some(end) = cut_after(&cut, served) {
                    return injected_error(end.status());
                }
                served += 1;
            }
            engine::GenEvent::Done {
                finish_reason,
                completion_tokens: c,
                cached_tokens,
                ..
            } => {
                done = Some((finish_reason, c, cached_tokens));
            }
        }
    }
    let Some((finish_reason, completion_tokens, cached_tokens)) = done else {
        return engine_closed_response();
    };
    let usage = realistic_usage(prompt_tokens, completion_tokens, cached_tokens);
    let text = "x".repeat(usize::try_from(served).unwrap_or(usize::MAX));
    let body = match endpoint {
        Endpoint::Chat => json!({
            "id": request_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }),
        Endpoint::Completions => json!({
            "id": request_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": finish_reason,
            }],
            "usage": usage,
        }),
    };
    Json(body).into_response()
}

fn stream_error_frame() -> Value {
    json!({
        "error": {
            "message": "Internal server error",
            "type": "InternalServerError",
            "param": Value::Null,
            "code": 500,
        }
    })
}

fn realistic_frames(
    rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    request_id: String,
    created: u64,
    model: String,
    endpoint: Endpoint,
    include_usage: bool,
    cut: Cut,
) -> impl Stream<Item = Result<Event, io::Error>> {
    enum St {
        Active {
            rx: mpsc::UnboundedReceiver<engine::GenEvent>,
            served: u32,
            cut: Cut,
            role_pending: bool,
        },
        Token {
            rx: mpsc::UnboundedReceiver<engine::GenEvent>,
            served: u32,
            cut: Cut,
        },
        Finish {
            frame: Value,
            usage: Option<Value>,
        },
        Usage(Value),
        Closing,
        Ended,
    }

    let token_frame = token_chunk(endpoint, &request_id, created, &model).to_string();
    let role_pending = matches!(endpoint, Endpoint::Chat);
    stream::unfold(
        (
            St::Active {
                rx,
                served: 0,
                cut,
                role_pending,
            },
            request_id,
            model,
            token_frame,
        ),
        move |(st, request_id, model, token_frame)| async move {
            let (item, next) = match st {
                St::Active {
                    mut rx,
                    served,
                    cut,
                    role_pending,
                } => match rx.recv().await {
                    Some(engine::GenEvent::Token { .. }) => {
                        if let Some(end) = cut_after(&cut, served) {
                            match end {
                                CutEnd::Status(status) => {
                                    let err = io::Error::other(format!("injected {status}"));
                                    return Some((
                                        Err(err),
                                        (St::Ended, request_id, model, token_frame),
                                    ));
                                }
                                CutEnd::EngineError(fired) => {
                                    fired.store(true, Ordering::Release);
                                    if role_pending {
                                        let role = role_chunk(&request_id, created, &model, 0);
                                        return Some((
                                            Ok(Event::default().data(role.to_string())),
                                            (
                                                St::Finish {
                                                    frame: stream_error_frame(),
                                                    usage: None,
                                                },
                                                request_id,
                                                model,
                                                token_frame,
                                            ),
                                        ));
                                    }
                                    return Some((
                                        Ok(Event::default().data(stream_error_frame().to_string())),
                                        (St::Closing, request_id, model, token_frame),
                                    ));
                                }
                            }
                        }
                        if role_pending {
                            let role = role_chunk(&request_id, created, &model, 0);
                            (
                                Event::default().data(role.to_string()),
                                St::Token {
                                    rx,
                                    served: served + 1,
                                    cut,
                                },
                            )
                        } else {
                            (
                                Event::default().data(token_frame.as_str()),
                                St::Active {
                                    rx,
                                    served: served + 1,
                                    cut,
                                    role_pending: false,
                                },
                            )
                        }
                    }
                    Some(engine::GenEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        ..
                    }) => {
                        let frame =
                            final_chunk(endpoint, &request_id, created, &model, finish_reason);
                        let usage = include_usage.then(|| {
                            let usage =
                                realistic_usage(prompt_tokens, completion_tokens, cached_tokens);
                            usage_chunk(endpoint, &request_id, created, &model, usage)
                        });
                        if role_pending {
                            let role = role_chunk(&request_id, created, &model, 0);
                            (
                                Event::default().data(role.to_string()),
                                St::Finish { frame, usage },
                            )
                        } else {
                            let next = usage.map_or(St::Closing, St::Usage);
                            (Event::default().data(frame.to_string()), next)
                        }
                    }
                    None => {
                        return Some((
                            Err(engine_closed_error()),
                            (St::Ended, request_id, model, token_frame),
                        ));
                    }
                },
                St::Token { rx, served, cut } => (
                    Event::default().data(token_frame.as_str()),
                    St::Active {
                        rx,
                        served,
                        cut,
                        role_pending: false,
                    },
                ),
                St::Finish { frame, usage } => (
                    Event::default().data(frame.to_string()),
                    usage.map_or(St::Closing, St::Usage),
                ),
                St::Usage(frame) => (Event::default().data(frame.to_string()), St::Closing),
                St::Closing => (Event::default().data("[DONE]"), St::Ended),
                St::Ended => return None,
            };
            Some((Ok(item), (next, request_id, model, token_frame)))
        },
    )
}

fn generate_frame(
    text: &str,
    ids: &[u32],
    id: &str,
    finish: Option<(&str, Instant)>,
    (prompt, completion, cached): (u32, u32, u32),
    input_logprobs: Option<&Value>,
) -> Value {
    let reason = match finish {
        None => Value::Null,
        Some(("stop", _)) => json!({"type": "stop"}),
        Some(("length", _)) => json!({"type": "length", "length": completion}),
        Some((other, _)) => json!(other),
    };
    let mut meta = json!({
        "id": id,
        "finish_reason": reason,
        "prompt_tokens": prompt,
        "weight_version": DEFAULT_WEIGHT_VERSION,
        "completion_tokens": completion,
        "cached_tokens": cached,
    });
    if let Some((_, started)) = finish {
        meta["e2e_latency"] = json!(started.elapsed().as_secs_f64());
    }
    if let Some(logprobs) = input_logprobs {
        meta["input_token_logprobs"] = logprobs.clone();
    }
    // No top-level `index`: the gateway's stream reader treats an index as multi-sample and drops
    // `prompt_tokens`.
    json!({"text": text, "output_ids": ids, "meta_info": meta})
}

fn encode_generate_frame(frame: &Value, input_logprobs_json: Option<&str>) -> String {
    let encoded = frame.to_string();
    let Some(raw) = input_logprobs_json else {
        return encoded;
    };
    // Quotes inside JSON string values are backslash-escaped, so this unescaped key/value pair
    // can match only the placeholder written into `meta_info` by `generate_frame`.
    const PLACEHOLDER: &str = r#""input_token_logprobs":null"#;
    let Some((head, tail)) = encoded.split_once(PLACEHOLDER) else {
        return encoded;
    };
    let mut out = String::with_capacity(
        head.len() + r#""input_token_logprobs":"#.len() + raw.len() + tail.len(),
    );
    out.push_str(head);
    out.push_str(r#""input_token_logprobs":"#);
    out.push_str(raw);
    out.push_str(tail);
    out
}

fn cut_after(cut: &Cut, seen: u32) -> Option<CutEnd> {
    let (after, end, cut_total) = cut.as_ref()?;
    (seen >= *after).then(|| {
        cut_total.fetch_add(1, Ordering::Relaxed);
        end.clone()
    })
}

async fn realistic_generate_completion(
    mut rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    id: String,
    started: Instant,
    cut: Cut,
    input_logprobs: Option<Value>,
) -> Response {
    use engine::GenEvent::{Done, Token};
    let (mut ids, mut done) = (Vec::new(), None);
    while let Some(ev) = rx.recv().await {
        match ev {
            Token { token_id, .. } => {
                if let Some(end) = cut_after(&cut, u32::try_from(ids.len()).unwrap_or(u32::MAX)) {
                    return injected_error(end.status());
                }
                ids.push(token_id);
            }
            Done {
                finish_reason: r,
                prompt_tokens: p,
                completion_tokens: c,
                cached_tokens: h,
                ..
            } => done = Some((r, (p, c, h))),
        }
    }
    let Some((reason, counts)) = done else {
        return engine_closed_response();
    };
    let text = "x".repeat(ids.len());
    Json(generate_frame(
        &text,
        &ids,
        &id,
        Some((reason, started)),
        counts,
        input_logprobs.as_ref(),
    ))
    .into_response()
}

fn realistic_generate_frames(
    rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    id: String,
    started: Instant,
    cut: Cut,
    input_logprobs: Option<Value>,
) -> impl Stream<Item = Result<Event, io::Error>> {
    use engine::GenEvent::{Done, Token};
    enum Stage {
        Active(mpsc::UnboundedReceiver<engine::GenEvent>, u32, String),
        Closing,
        Ended,
    }
    let input_logprobs = input_logprobs.map(|v| v.to_string());
    let init = (Stage::Active(rx, 0, String::new()), id, cut, input_logprobs);
    stream::unfold(init, move |(st, id, cut, input_logprobs)| async move {
        let (item, next) = match st {
            Stage::Active(mut rx, served, mut text) => match rx.recv().await {
                Some(Token {
                    token_id,
                    prompt_tokens: p,
                    cached_tokens: h,
                    ..
                }) => {
                    if let Some(end) = cut_after(&cut, served) {
                        let err = io::Error::other(format!("injected {}", end.status()));
                        return Some((Err(err), (Stage::Ended, id, cut, input_logprobs)));
                    }
                    text.push('x');
                    let f = generate_frame(
                        &text,
                        &[token_id],
                        &id,
                        None,
                        (p, served + 1, h),
                        input_logprobs.is_some().then_some(&Value::Null),
                    );
                    let ev =
                        Event::default().data(encode_generate_frame(&f, input_logprobs.as_deref()));
                    (ev, Stage::Active(rx, served + 1, text))
                }
                Some(Done {
                    finish_reason: r,
                    prompt_tokens: p,
                    completion_tokens: c,
                    cached_tokens: h,
                    ..
                }) => {
                    let f = generate_frame(
                        &text,
                        &[],
                        &id,
                        Some((r, started)),
                        (p, c, h),
                        input_logprobs.is_some().then_some(&Value::Null),
                    );
                    (
                        Event::default().data(encode_generate_frame(&f, input_logprobs.as_deref())),
                        Stage::Closing,
                    )
                }
                None => {
                    return Some((
                        Err(engine_closed_error()),
                        (Stage::Ended, id, cut, input_logprobs),
                    ))
                }
            },
            Stage::Closing => (Event::default().data("[DONE]"), Stage::Ended),
            Stage::Ended => return None,
        };
        Some((Ok(item), (next, id, cut, input_logprobs)))
    })
}

fn stream_chunk(
    endpoint: Endpoint,
    id: &str,
    created: u64,
    model: &str,
    choices: Vec<Value>,
    usage: Option<Value>,
) -> Value {
    let mut map = serde_json::Map::with_capacity(if usage.is_some() { 6 } else { 5 });
    map.insert("id".into(), Value::String(id.to_owned()));
    map.insert(
        "object".into(),
        Value::String(endpoint.stream_object().into()),
    );
    map.insert("created".into(), Value::from(created));
    map.insert("model".into(), Value::String(model.to_owned()));
    map.insert("choices".into(), Value::Array(choices));
    if let Some(usage) = usage {
        map.insert("usage".into(), usage);
    }
    Value::Object(map)
}

fn role_chunk(id: &str, created: u64, model: &str, index: usize) -> Value {
    let choice = json!({
        "index": index,
        "delta": {"role": "assistant", "content": ""},
        "logprobs": Value::Null,
        "finish_reason": Value::Null,
    });
    stream_chunk(Endpoint::Chat, id, created, model, vec![choice], None)
}

fn token_chunk(endpoint: Endpoint, id: &str, created: u64, model: &str) -> Value {
    let choice = match endpoint {
        Endpoint::Chat => json!({"index": 0, "delta": {"content": "x"}, "finish_reason": null}),
        Endpoint::Completions => json!({"index": 0, "text": "x", "finish_reason": null}),
    };
    stream_chunk(endpoint, id, created, model, vec![choice], None)
}

fn final_chunk(
    endpoint: Endpoint,
    id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
) -> Value {
    let choice = match endpoint {
        Endpoint::Chat => json!({"index": 0, "delta": {}, "finish_reason": finish_reason}),
        Endpoint::Completions => json!({"index": 0, "text": "", "finish_reason": finish_reason}),
    };
    stream_chunk(endpoint, id, created, model, vec![choice], None)
}

fn usage_chunk(endpoint: Endpoint, id: &str, created: u64, model: &str, usage: Value) -> Value {
    stream_chunk(endpoint, id, created, model, Vec::new(), Some(usage))
}

fn extract_prompt_text(v: &Value) -> String {
    if let Some(messages) = v.get("messages").and_then(Value::as_array) {
        let system = v.get("system").map(texts_of).unwrap_or_default();
        return system
            .into_iter()
            .chain(
                messages
                    .iter()
                    .filter_map(|m| m.get("content"))
                    .flat_map(texts_of),
            )
            .collect::<Vec<_>>()
            .join(" ");
    }
    for key in ["prompt", "text", "inputs"] {
        if let Some(value) = v.get(key) {
            let texts = texts_of(value);
            if !texts.is_empty() {
                return texts.join(" ");
            }
        }
    }
    String::new()
}

fn texts_of(value: &Value) -> Vec<&str> {
    parts_of(value).iter().filter_map(text_of_part).collect()
}

fn parts_of(content: &Value) -> &[Value] {
    match content {
        Value::Array(parts) => parts,
        Value::String(_) => std::slice::from_ref(content),
        _ => &[],
    }
}

fn text_of_part(part: &Value) -> Option<&str> {
    part.as_str()
        .or_else(|| part.get("text").and_then(Value::as_str))
}

fn prompt_token_ids(v: &Value, text: &str, per_item: u32) -> Vec<u32> {
    let messages = match v.get("messages").and_then(Value::as_array) {
        Some(messages) if per_item > 0 => messages,
        _ => return synth_token_ids(text),
    };
    let system = v.get("system").map(parts_of).unwrap_or_default();
    let contents = messages
        .iter()
        .filter_map(|m| m.get("content"))
        .flat_map(parts_of);
    let mut ids = Vec::new();
    for part in system.iter().chain(contents) {
        if let Some(words) = text_of_part(part) {
            ids.extend(words.split_whitespace().map(hash_word));
        }
        if is_media_part(part) {
            let seed = hash_strings(part, FNV_OFFSET);
            ids.extend((0..per_item).map(|i| fnv1a(seed, &i.to_le_bytes()) % 30_000));
        }
    }
    ids
}

fn prompt_token_labels<'a>(v: &'a Value, text: &'a str, per_item: u32) -> Vec<Option<&'a str>> {
    let messages = match v.get("messages").and_then(Value::as_array) {
        Some(messages) if per_item > 0 => messages,
        _ => return text.split_whitespace().map(Some).collect(),
    };
    let system = v.get("system").map(parts_of).unwrap_or_default();
    let contents = messages
        .iter()
        .filter_map(|m| m.get("content"))
        .flat_map(parts_of);
    let mut labels = Vec::new();
    for part in system.iter().chain(contents) {
        if let Some(words) = text_of_part(part) {
            labels.extend(words.split_whitespace().map(Some));
        }
        if is_media_part(part) {
            labels.extend(std::iter::repeat_n(None, per_item as usize));
        }
    }
    labels
}

fn is_media_part(part: &Value) -> bool {
    matches!(
        part.get("type").and_then(Value::as_str),
        Some("image_url" | "audio_url" | "input_audio" | "video_url" | "image")
    )
}

fn hash_strings(value: &Value, h: u32) -> u32 {
    match value {
        Value::String(s) => fnv1a(h, s.as_bytes()),
        Value::Array(items) => items.iter().fold(h, |h, item| hash_strings(item, h)),
        Value::Object(map) => {
            let mut members: Vec<_> = map.iter().collect();
            members.sort_unstable_by_key(|&(key, _)| key);
            members
                .into_iter()
                .fold(h, |h, (_, item)| hash_strings(item, h))
        }
        _ => h,
    }
}

pub fn synth_token_ids(text: &str) -> Vec<u32> {
    text.split_whitespace().map(hash_word).collect()
}

fn hash_word(w: &str) -> u32 {
    fnv1a(FNV_OFFSET, w.as_bytes()) % 30_000
}

const FNV_OFFSET: u32 = 2_166_136_261;

fn fnv1a(h: u32, bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .fold(h, |h, b| (h ^ u32::from(*b)).wrapping_mul(16_777_619))
}

fn extract_n(route: Route, v: &Value) -> usize {
    let n = match route {
        Route::Generate => v.get("sampling_params").and_then(|params| params.get("n")),
        Route::Chat | Route::Completions => v.get("n"),
    };
    n.and_then(Value::as_u64)
        .map_or(1, |n| usize::try_from(n).unwrap_or(usize::MAX))
        .max(1)
}

fn extract_input_ids(v: &Value) -> Result<Option<Vec<u32>>, String> {
    let Some(ids) = v.get("input_ids").and_then(Value::as_array) else {
        return Ok(None);
    };
    if ids.is_empty() {
        return Ok(None);
    }
    if ids.iter().any(Value::is_array) {
        return Err(format!(
            "input_ids is a batch of {} list(s); /generate takes one prompt: send one flat list",
            ids.len()
        ));
    }
    Ok(ids
        .iter()
        .map(|el| el.as_u64().and_then(|n| u32::try_from(n).ok()))
        .collect())
}

fn extract_max_tokens(v: &Value) -> Option<u32> {
    for key in ["max_completion_tokens", "max_tokens", "max_new_tokens"] {
        if let Some(n) = v
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
        {
            return Some(n);
        }
    }
    v.get("sampling_params")
        .and_then(|params| params.get("max_new_tokens"))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

fn validate_openai_max_tokens(route: Route, parsed: &Value) -> Result<(), Response> {
    let limit = match route {
        Route::Chat => parsed
            .get("max_completion_tokens")
            .filter(|v| v.as_i64().is_some_and(|n| n <= i64::from(u32::MAX)))
            .or_else(|| parsed.get("max_tokens")),
        Route::Completions => parsed.get("max_tokens"),
        Route::Generate => return Ok(()),
    };
    let Some(n) = limit.and_then(Value::as_i64) else {
        return Ok(());
    };
    if n >= 1 {
        return Ok(());
    }
    if matches!(route, Route::Completions)
        && n == 0
        && parsed.get("echo").and_then(Value::as_bool) == Some(true)
    {
        return Ok(());
    }
    Err(error_response(
        StatusCode::BAD_REQUEST,
        "BadRequestError",
        &format!("max_tokens must be at least 1, got {n}."),
        Some("max_tokens"),
    ))
}

fn next_request_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    format!("mock-http-{}", COUNTER.fetch_add(1, Ordering::Relaxed))
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

#[cfg(test)]
mod request_tests;

#[cfg(test)]
mod tests {
    use futures::StreamExt;
    use tokio::sync::oneshot;

    use super::*;
    use crate::config::KvConnector;

    async fn handle(route: Route, state: Arc<AppState>, body: Bytes) -> Response {
        super::handle(route, state, HeaderMap::new(), body).await
    }

    async fn handle_messages(state: Arc<AppState>, body: Bytes) -> Response {
        messages(State(state), HeaderMap::new(), body).await
    }

    #[test]
    fn the_prompt_text_is_read_from_string_content_text_parts_and_prompt_arrays() {
        use serde_json::json;
        assert_eq!(
            extract_prompt_text(&json!({"messages": [{"role": "user", "content": "say apricot"}]})),
            "say apricot"
        );
        assert_eq!(
            extract_prompt_text(&json!({"messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": [
                    {"type": "text", "text": "say"},
                    {"type": "image_url", "image_url": {"url": "data:,"}},
                    {"type": "text", "text": "apricot"},
                ]},
            ]})),
            "be brief say apricot"
        );
        assert_eq!(
            extract_prompt_text(
                &json!({"system": "be brief", "messages": [{"role": "user", "content": "say apricot"}]})
            ),
            "be brief say apricot"
        );
        assert_eq!(
            extract_prompt_text(&json!({
                "system": [{"type": "text", "text": "be"}, {"type": "text", "text": "brief"}],
                "messages": [{"role": "user", "content": "say apricot"}],
            })),
            "be brief say apricot"
        );
        assert_eq!(
            extract_prompt_text(&json!({"prompt": "say apricot"})),
            "say apricot"
        );
        assert_eq!(
            extract_prompt_text(&json!({"prompt": ["say", "apricot"]})),
            "say apricot"
        );
        assert_eq!(extract_prompt_text(&json!({"prompt": [1, 2, 3]})), "");
    }

    #[tokio::test]
    async fn a_worker_states_its_named_values_on_the_loads_list() {
        use smg_grpc_client::common_proto::NamedValue;
        let value = |name: &str, unit: &str, value: f64, age_ms| NamedValue {
            name: name.to_string(),
            unit: unit.to_string(),
            value,
            age_ms,
        };
        let cfg = Arc::new(Config {
            worker_load_values: [(
                "http:65201".to_string(),
                vec![
                    value("queue_age", "ms", 6.5, Some(37)),
                    value("read_rate", "items/s", 0.125, None),
                ],
            )]
            .into(),
            ..Config::default()
        });
        let entry = |name: &'static str| {
            let state = Arc::new(AppState::new(Arc::clone(&cfg), name, None));
            async move {
                let body = loads(State(state)).await.into_body();
                let bytes = axum::body::to_bytes(body, usize::MAX)
                    .await
                    .expect("a body");
                let answer: Value = serde_json::from_slice(&bytes).expect("json");
                answer["loads"][0].clone()
            }
        };
        assert_eq!(
            entry("http:65201").await["values"],
            json!([
                { "name": "queue_age", "unit": "ms", "value": 6.5, "age_ms": 37 },
                { "name": "read_rate", "unit": "items/s", "value": 0.125 },
            ])
        );
        assert!(entry("http:65202").await.get("values").is_none());
    }

    #[tokio::test]
    async fn a_load_fail_answers_the_loads_list_with_its_status() {
        let engine = Engine::spawn(engine::EngineParams::default());
        let mut state = AppState::new(Arc::default(), "http:65203", None);
        state.engine = Some(engine.clone());
        let state = Arc::new(state);
        let poll = || async {
            let answer = loads(State(Arc::clone(&state))).await;
            let status = answer.status();
            let bytes = axum::body::to_bytes(answer.into_body(), usize::MAX)
                .await
                .expect("a body");
            let body: Value = serde_json::from_slice(&bytes).expect("json");
            (status, body)
        };
        engine.fault_load_fail(501).expect("armed");
        let (status, body) = poll().await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(body["error"]["type"], "fault");
        engine.fault_load_fail(0).expect("cleared");
        let (status, body) = poll().await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["loads"][0]["dp_rank"], 0);
    }

    #[tokio::test]
    async fn http_loads_ignores_stated_num_skipped_waiting_reqs() {
        let name = "http:loads-ignore-skipped";
        let _serving = stated_load::register(name, 1);
        let state = state_of(None, None, name);

        stated_load::replace(name, Some(json!({"num_waiting_reqs": 3})))
            .expect("valid")
            .expect("known");
        let baseline = text_of(loads(State(Arc::clone(&state))).await).await;

        stated_load::replace(
            name,
            Some(json!({"num_waiting_reqs": 3, "num_skipped_waiting_reqs": 4})),
        )
        .expect("valid")
        .expect("known");
        let with_skipped = text_of(loads(State(Arc::clone(&state))).await).await;

        assert_eq!(with_skipped, baseline);
        let parsed: Value = serde_json::from_str(&with_skipped).expect("json");
        assert_eq!(parsed["loads"][0]["num_waiting_reqs"], 3);
        assert!(
            parsed["loads"][0].get("num_skipped_waiting_reqs").is_none(),
            "{parsed}"
        );
    }

    fn token() -> engine::GenEvent {
        engine::GenEvent::Token {
            token_id: 7,
            prompt_tokens: 3,
            cached_tokens: 0,
            scheduling: Vec::new(),
        }
    }

    fn done(tokens: u32) -> engine::GenEvent {
        engine::GenEvent::Done {
            finish_reason: "stop",
            prompt_tokens: 3,
            completion_tokens: tokens,
            cached_tokens: 0,
            scheduling: Vec::new(),
        }
    }

    #[test]
    fn the_request_limit_is_read_under_each_of_its_names() {
        let over = u64::from(u32::MAX) + 1;
        for key in ["max_completion_tokens", "max_tokens", "max_new_tokens"] {
            assert_eq!(extract_max_tokens(&json!({ key: 7 })), Some(7), "{key}");
            assert_eq!(
                extract_max_tokens(&json!({ key: u32::MAX })),
                Some(u32::MAX),
                "{key} u32::MAX"
            );
            assert_eq!(
                extract_max_tokens(&json!({ key: over })),
                None,
                "{key} > u32"
            );
            assert_eq!(
                extract_max_tokens(&json!({ key: 1, "sampling_params": { "max_new_tokens": 9 } })),
                Some(1),
                "top-level {key} wins over nested sampling_params.max_new_tokens"
            );
            assert_eq!(
                extract_max_tokens(
                    &json!({ key: over, "sampling_params": { "max_new_tokens": 9 } })
                ),
                Some(9),
                "oversized top-level {key} falls through to nested"
            );
        }
        for n in [7, 0, u32::MAX] {
            let body = json!({ "sampling_params": { "max_new_tokens": n } });
            assert_eq!(extract_max_tokens(&body), Some(n), "nested {n}");
        }
        assert_eq!(extract_max_tokens(&json!({ "max_tokens": 0 })), Some(0));
        assert_eq!(extract_max_tokens(&json!({ "stream": true })), None);
        assert_eq!(
            extract_max_tokens(&json!({ "max_completion_tokens": 3, "max_tokens": 9 })),
            Some(3),
            "the current name wins over the deprecated one"
        );
        assert_eq!(
            extract_max_tokens(&json!({ "max_completion_tokens": over, "max_tokens": 9 })),
            Some(9),
            "oversized max_completion_tokens falls through to max_tokens"
        );
        for bad in [
            json!(-1),
            json!(2.5),
            json!(2.0),
            json!("2"),
            json!(null),
            json!(over),
        ] {
            let body = json!({ "sampling_params": { "max_new_tokens": bad } });
            assert_eq!(extract_max_tokens(&body), None, "nested {bad}");
        }
        for bad in [json!(null), json!(7), json!("7"), json!([7]), json!(true)] {
            let body = json!({ "sampling_params": bad });
            assert_eq!(extract_max_tokens(&body), None, "sampling_params {bad}");
        }
    }

    #[test]
    fn the_choice_count_is_read_from_each_routes_field() {
        let over_limit = script::CHOICES_LIMIT + 1;
        let max_usize = usize::try_from(u64::MAX).unwrap_or(usize::MAX);
        let over_u64_top: Value =
            serde_json::from_str(r#"{"n":18446744073709551616}"#).expect("json");
        let over_u64_nested: Value =
            serde_json::from_str(r#"{"sampling_params":{"n":18446744073709551616}}"#)
                .expect("json");
        for (body, gen_want, openai_want) in [
            (json!({"text": "hi"}), 1, 1),
            (json!({"n": 3}), 1, 3),
            (json!({"sampling_params": {"n": 2}}), 2, 1),
            (json!({"n": 3, "sampling_params": {"n": 2}}), 2, 3),
            (json!({"n": 0, "sampling_params": {"n": 2}}), 2, 1),
            (json!({"n": 3, "sampling_params": {"n": 0}}), 1, 3),
            (json!({"n": over_limit}), 1, over_limit),
            (json!({"sampling_params": {"n": over_limit}}), over_limit, 1),
            (json!({"n": u64::MAX}), 1, max_usize),
            (json!({"sampling_params": {"n": u64::MAX}}), max_usize, 1),
            (over_u64_top, 1, 1),
            (over_u64_nested, 1, 1),
        ] {
            assert_eq!(extract_n(Route::Generate, &body), gen_want, "gen {body}");
            for route in [Route::Chat, Route::Completions] {
                assert_eq!(extract_n(route, &body), openai_want, "openai {body}");
            }
        }
        for bad in [
            json!(0),
            json!(-1),
            json!("2"),
            json!(2.5),
            json!(2.0),
            json!(null),
        ] {
            assert_eq!(
                extract_n(
                    Route::Generate,
                    &json!({"n": 3, "sampling_params": {"n": bad}})
                ),
                1,
                "gen {bad}"
            );
            for route in [Route::Chat, Route::Completions] {
                assert_eq!(
                    extract_n(route, &json!({"n": bad, "sampling_params": {"n": 2}})),
                    1,
                    "openai {bad}"
                );
            }
        }
        for bad in [json!(null), json!(7), json!("7"), json!([2]), json!(true)] {
            assert_eq!(
                extract_n(Route::Generate, &json!({"n": 3, "sampling_params": bad})),
                1,
                "sampling_params {bad}"
            );
        }
    }

    #[tokio::test]
    async fn the_admin_fan_out_routes_answer_on_a_canned_worker() {
        let state = Arc::new(AppState::new(Arc::default(), "http:test", None));
        let start =
            |body: &str| start_profile(State(Arc::clone(&state)), Bytes::from(body.to_string()));
        let stop = || stop_profile(State(Arc::clone(&state)));

        assert_eq!(
            flush_cache(State(Arc::clone(&state))).await.status(),
            StatusCode::OK
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let traces = dir.path().join("traces");
        let options =
            json!({ "output_dir": traces.display().to_string(), "num_steps": 2 }).to_string();
        assert_eq!(start(&options).await.status(), StatusCode::OK);
        assert_eq!(
            start(&options).await.status(),
            StatusCode::CONFLICT,
            "a run is in progress"
        );
        assert_eq!(stop().await.status(), StatusCode::OK);
        assert_eq!(
            std::fs::read_dir(&traces)
                .expect("the output directory")
                .count(),
            1
        );
        assert_eq!(
            stop().await.status(),
            StatusCode::CONFLICT,
            "no run in progress"
        );
        assert_eq!(start("{not json").await.status(), StatusCode::BAD_REQUEST);
        let ops = AdminOps::find("http:test").expect("the worker's operations");
        assert_eq!(ops.status()["flushes"], 1);
        assert_eq!(ops.status()["profiles_stopped"], 1);
    }

    #[tokio::test]
    async fn a_cut_stream_ends_in_an_error_after_the_given_frames() {
        let (tx, rx) = mpsc::unbounded_channel();
        for _ in 0..3 {
            tx.send(token()).unwrap();
        }
        tx.send(done(3)).unwrap();
        drop(tx);
        let cuts = Arc::new(AtomicU64::new(0));
        let frames: Vec<Result<Event, io::Error>> = realistic_frames(
            rx,
            "mock-http-0".to_string(),
            0,
            "m".to_string(),
            Endpoint::Chat,
            false,
            Some((1, CutEnd::Status(502), Arc::clone(&cuts))),
        )
        .collect()
        .await;
        assert_eq!(frames.len(), 3, "role frame, one token frame, then the cut");
        assert_eq!(cuts.load(Ordering::Relaxed), 1, "the cut is counted once");
        assert!(frames[0].is_ok());
        assert!(frames[1].is_ok());
        assert!(
            matches!(&frames[2], Err(e) if e.to_string() == "injected 502"),
            "{:?}",
            frames[2]
        );
    }

    #[tokio::test]
    async fn finish_error_reports_vllm_error_frame_in_band_on_streamed_openai_routes() {
        let state = realistic_state("http:finish-error-in-band", 5);
        let engine = state.engine.as_ref().expect("realistic engine").clone();
        let expected_error = json!({
            "error": {
                "message": "Internal server error",
                "type": "InternalServerError",
                "param": Value::Null,
                "code": 500,
            }
        });
        let mut expected_cuts = 0u64;
        for (label, route, content_ptr, endpoint_body) in [
            (
                "chat",
                Route::Chat,
                "/choices/0/delta/content",
                json!({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 5,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                }),
            ),
            (
                "completions",
                Route::Completions,
                "/choices/0/text",
                json!({
                    "model": "mock-model",
                    "prompt": "hello world",
                    "max_tokens": 5,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                }),
            ),
        ] {
            for k in [0usize, 2] {
                let records_before = engine::records_since(0, usize::MAX)
                    .iter()
                    .filter(|r| r.worker == "http:finish-error-in-band")
                    .count();
                engine
                    .fault_fail(Some(engine::RequestFault {
                        status: 0,
                        stall: Duration::ZERO,
                        after_tokens: Some(k as u32),
                        finish_error: true,
                        error: None,
                        scope: engine::FaultScope::Requests(1),
                    }))
                    .expect("armed");
                let response = handle(
                    route,
                    Arc::clone(&state),
                    Bytes::from(endpoint_body.to_string()),
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK);
                assert!(
                    response
                        .headers()
                        .get(CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .is_some_and(|v| v.starts_with("text/event-stream")),
                    "stream response must be text/event-stream"
                );
                let body = text_of(response).await;
                let chunks = sse_chunks(&body);
                let role_offset = usize::from(matches!(route, Route::Chat));
                assert_eq!(
                    chunks.len(),
                    role_offset + k + 1,
                    "route={label} k={k}: expected {role_offset} role + {k} token + 1 error frame: {body}"
                );
                if role_offset == 1 {
                    assert_eq!(
                        chunks[0]["choices"][0],
                        json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null})
                    );
                }
                for (idx, chunk) in chunks[role_offset..role_offset + k].iter().enumerate() {
                    assert!(chunk.get("error").is_none(), "frame {idx}: {chunk}");
                    assert!(chunk.get("usage").is_none(), "frame {idx}: {chunk}");
                    assert_eq!(
                        chunk.pointer("/choices/0/finish_reason"),
                        Some(&Value::Null),
                        "frame {idx}: {chunk}"
                    );
                    assert_eq!(
                        chunk.pointer(content_ptr),
                        Some(&json!("x")),
                        "frame {idx}: {chunk}"
                    );
                }
                assert_eq!(
                    chunks[role_offset + k],
                    expected_error,
                    "route={label} k={k}: error frame must match vLLM ErrorResponse"
                );
                assert!(
                    chunks.iter().all(|c| c.get("usage").is_none()),
                    "no usage chunk may follow the error frame: {chunks:?}"
                );

                expected_cuts += 1;
                engine.restart_publisher().await.expect("applied");
                let status = engine.fault_status();
                assert_eq!(status.cut_total, expected_cuts);
                assert_eq!(status.failed_total, 0);
                assert_eq!(engine.in_flight(), 0);
                assert_eq!(state.concurrency.in_flight(), 0);
                assert_eq!(state.ops.status()["aborts"]["count"], 0);
                let records_after = engine::records_since(0, usize::MAX)
                    .iter()
                    .filter(|r| r.worker == "http:finish-error-in-band")
                    .count();
                assert_eq!(records_after, records_before + 1);
            }
        }
    }

    #[tokio::test]
    async fn finish_error_frees_a_long_running_engine_request_at_once() {
        let name = "http:finish-error-releases";
        let cfg = Arc::new(Config {
            realistic: true,
            output_tokens: 4096,
            engine: engine::EngineParams {
                block_size: 16,
                prefix_cache: true,
                timing: engine::TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 50.0,
                    decode_per_req_ms: 0.0,
                },
                ..engine::EngineParams::default()
            },
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), name, None);
        let engine = Engine::spawn_named(cfg.engine_for(name), name.to_string(), false);
        state.engine = Some(engine.clone());
        let state = Arc::new(state);
        engine
            .fault_fail(Some(engine::RequestFault {
                status: 0,
                stall: Duration::ZERO,
                after_tokens: Some(0),
                finish_error: true,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("armed");
        let body = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 4096,
            "stream": true,
        });
        let response = handle(
            Route::Chat,
            Arc::clone(&state),
            Bytes::from(body.to_string()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        tokio::time::timeout(Duration::from_secs(5), async {
            while engine.load().num_used_tokens == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("timed out waiting for prefill pass");
        // Pause and fence before polling the body so no further pass can drop the
        // closed receiver: only the guard's abort can bring in_flight to 0.
        engine.pause();
        engine.restart_publisher().await.expect("applied");
        assert_eq!(engine.in_flight(), 1);
        let mut stream = response.into_body().into_data_stream();
        let first_bytes = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("timed out waiting for first frame")
            .expect("first frame")
            .expect("clean first frame bytes");
        // Assert release while the body is still open (before [DONE] / EOF is polled).
        engine.restart_publisher().await.expect("applied");
        assert_eq!(engine.in_flight(), 0);
        assert_eq!(state.concurrency.in_flight(), 0);
        assert_eq!(engine.fault_status().cut_total, 1);
        assert_eq!(state.ops.status()["aborts"]["count"], 0);

        let mut raw = first_bytes.to_vec();
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(chunk) = stream.next().await {
                raw.extend_from_slice(&chunk.expect("clean trailing frame"));
            }
        })
        .await
        .expect("timed out draining [DONE]");
        let text = String::from_utf8(raw).expect("utf-8");
        let chunks = sse_chunks(&text);
        assert_eq!(
            chunks.len(),
            2,
            "role and error frame before [DONE]: {text}"
        );
        assert_eq!(
            chunks[0]["choices"][0],
            json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null})
        );
        assert_eq!(chunks[1]["error"]["type"], "InternalServerError");
        assert_eq!(chunks[1]["error"]["code"], 500);
        assert_eq!(state.ops.status()["aborts"]["count"], 0);
    }

    #[tokio::test]
    async fn status_after_tokens_without_finish_error_still_cuts_the_http_stream() {
        let state = realistic_state("http:status-cut-still-cuts", 5);
        let engine = state.engine.as_ref().expect("realistic engine").clone();
        let mut expected_cuts = 0u64;
        for (label, route, body) in [
            (
                "chat",
                Route::Chat,
                json!({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 5,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                }),
            ),
            (
                "completions",
                Route::Completions,
                json!({
                    "model": "mock-model",
                    "prompt": "hello world",
                    "max_tokens": 5,
                    "stream": true,
                    "stream_options": {"include_usage": true},
                }),
            ),
        ] {
            engine
                .fault_fail(Some(engine::RequestFault {
                    status: 503,
                    stall: Duration::ZERO,
                    after_tokens: Some(2),
                    finish_error: false,
                    error: None,
                    scope: engine::FaultScope::Requests(1),
                }))
                .expect("armed");
            let response = handle(route, Arc::clone(&state), Bytes::from(body.to_string())).await;
            assert_eq!(response.status(), StatusCode::OK);
            let mut stream = response.into_body().into_data_stream();
            let mut raw = Vec::new();
            let mut cut_err = None;
            while let Some(item) = stream.next().await {
                match item {
                    Ok(chunk) => raw.extend_from_slice(&chunk),
                    Err(err) => {
                        cut_err = Some(err);
                        break;
                    }
                }
            }
            assert!(
                cut_err.is_some(),
                "route={label}: status+after_tokens must still cut the body"
            );
            let text = String::from_utf8(raw).expect("utf-8");
            let frames: Vec<&str> = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .collect();
            let want_frames = if matches!(route, Route::Chat) { 3 } else { 2 };
            assert_eq!(
                frames.len(),
                want_frames,
                "route={label}: expected {want_frames} frames before cut: {text}"
            );
            assert!(
                !text.contains("[DONE]") && !text.contains("\"error\""),
                "route={label}: transport cut must emit neither error frame nor [DONE]: {text}"
            );
            expected_cuts += 1;
            engine.restart_publisher().await.expect("applied");
            assert_eq!(engine.fault_status().cut_total, expected_cuts);
            assert_eq!(engine.fault_status().failed_total, 0);
            assert_eq!(engine.in_flight(), 0);
            assert_eq!(state.ops.status()["aborts"]["count"], 0);
        }
    }

    #[tokio::test]
    async fn finish_error_keeps_http_500_on_non_streamed_http_routes() {
        let state = realistic_state("http:finish-error-non-stream", 5);
        let engine = state.engine.as_ref().expect("realistic engine").clone();
        let mut expected_cuts = 0u64;
        for (label, route, body) in [
            (
                "chat",
                Some(Route::Chat),
                json!({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 5,
                    "stream": false,
                }),
            ),
            (
                "completions",
                Some(Route::Completions),
                json!({
                    "model": "mock-model",
                    "prompt": "hello world",
                    "max_tokens": 5,
                    "stream": false,
                }),
            ),
            (
                "generate",
                Some(Route::Generate),
                json!({
                    "text": "hello world",
                    "sampling_params": {"max_new_tokens": 5},
                    "stream": false,
                }),
            ),
            (
                "messages",
                None,
                json!({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 5,
                    "stream": false,
                }),
            ),
        ] {
            engine
                .fault_fail(Some(engine::RequestFault {
                    status: 0,
                    stall: Duration::ZERO,
                    after_tokens: Some(0),
                    finish_error: true,
                    error: None,
                    scope: engine::FaultScope::Requests(1),
                }))
                .expect("armed");
            let bytes = Bytes::from(body.to_string());
            let response = match route {
                Some(route) => handle(route, Arc::clone(&state), bytes).await,
                None => handle_messages(Arc::clone(&state), bytes).await,
            };
            assert_eq!(
                response.status(),
                StatusCode::INTERNAL_SERVER_ERROR,
                "route={label}: non-streamed finish=error must stay HTTP 500"
            );
            let answer = json_of(response).await;
            assert_eq!(answer["error"]["type"], "fault", "route={label}: {answer}");
            assert_eq!(
                answer["error"]["message"], "injected",
                "route={label}: {answer}"
            );
            expected_cuts += 1;
            engine.restart_publisher().await.expect("applied");
            let status = engine.fault_status();
            assert_eq!(status.cut_total, expected_cuts, "route={label}");
            assert_eq!(status.failed_total, 0, "route={label}");
            assert_eq!(engine.in_flight(), 0, "route={label}");
            assert_eq!(state.concurrency.in_flight(), 0, "route={label}");
            assert_eq!(state.ops.status()["aborts"]["count"], 0, "route={label}");
        }
    }

    #[tokio::test]
    async fn finish_error_that_never_fires_completes_normally_without_abort() {
        let name = "http:finish-error-uncut";
        let state = realistic_state(name, 3);
        let engine = state.engine.as_ref().expect("realistic engine").clone();
        for (label, route, text_ptr, base) in [
            (
                "chat",
                Route::Chat,
                "/choices/0/message/content",
                json!({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hello world"}],
                    "max_tokens": 3,
                    "stream_options": {"include_usage": true},
                }),
            ),
            (
                "completions",
                Route::Completions,
                "/choices/0/text",
                json!({
                    "model": "mock-model",
                    "prompt": "hello world",
                    "max_tokens": 3,
                    "stream_options": {"include_usage": true},
                }),
            ),
        ] {
            for (stream, after) in [(true, 3u32), (false, 3u32), (true, 5u32), (false, 5u32)] {
                engine
                    .fault_fail(Some(engine::RequestFault {
                        status: 0,
                        stall: Duration::ZERO,
                        after_tokens: Some(after),
                        finish_error: true,
                        error: None,
                        scope: engine::FaultScope::Requests(1),
                    }))
                    .expect("armed");
                let mut body = base.clone();
                body["stream"] = json!(stream);
                let resp = handle(route, Arc::clone(&state), Bytes::from(body.to_string())).await;
                assert_eq!(resp.status(), StatusCode::OK);
                let id = if stream {
                    let chunks = sse_chunks(&text_of(resp).await);
                    let role_offset = usize::from(matches!(route, Route::Chat));
                    assert_eq!(
                        chunks.len(),
                        role_offset + 5,
                        "route={label} after={after}: {role_offset} role + 3 tokens + finish + usage: {chunks:?}"
                    );
                    assert!(chunks.iter().all(|c| c.get("error").is_none()));
                    assert_eq!(
                        chunks[role_offset + 3]["choices"][0]["finish_reason"],
                        "length"
                    );
                    assert_eq!(chunks[role_offset + 4]["choices"], json!([]));
                    assert_eq!(chunks[role_offset + 4]["usage"]["prompt_tokens"], 2);
                    assert_eq!(chunks[role_offset + 4]["usage"]["completion_tokens"], 3);
                    assert_eq!(chunks[role_offset + 4]["usage"]["total_tokens"], 5);
                    stream_id(&chunks)
                } else {
                    let answer = json_of(resp).await;
                    assert_eq!(answer.pointer(text_ptr), Some(&json!("xxx")), "{answer}");
                    assert_eq!(answer["choices"][0]["finish_reason"], "length");
                    assert_eq!(answer["usage"]["prompt_tokens"], 2);
                    assert_eq!(answer["usage"]["completion_tokens"], 3);
                    assert_eq!(answer["usage"]["total_tokens"], 5);
                    answer["id"].as_str().expect("id").to_string()
                };
                engine.restart_publisher().await.expect("applied");
                let status = engine.fault_status();
                assert_eq!(
                    status.cut_total, 0,
                    "route={label} stream={stream} after={after}"
                );
                assert_eq!(status.failed_total, 0);
                assert_eq!(engine.in_flight(), 0);
                assert_eq!(state.concurrency.in_flight(), 0);
                assert_eq!(state.ops.status()["aborts"]["count"], 0);
                assert_recorded(&id, 2, 0);
            }
        }
    }

    #[tokio::test]
    async fn an_uncut_stream_still_finishes_with_done() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(token()).unwrap();
        tx.send(done(1)).unwrap();
        drop(tx);
        let cuts = Arc::new(AtomicU64::new(0));
        let frames: Vec<Result<Event, io::Error>> = realistic_frames(
            rx,
            "mock-http-0".to_string(),
            0,
            "m".to_string(),
            Endpoint::Chat,
            false,
            Some((5, CutEnd::Status(502), Arc::clone(&cuts))),
        )
        .collect()
        .await;
        assert_eq!(frames.len(), 4, "role, token, finish, [DONE]");
        assert!(frames.iter().all(Result::is_ok));
        assert_eq!(cuts.load(Ordering::Relaxed), 0, "nothing was cut");
    }

    #[tokio::test]
    async fn a_dropped_engine_channel_ends_realistic_answers_in_an_error() {
        let truncated = || {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(token()).unwrap();
            rx
        };
        let frames: Vec<Result<Event, io::Error>> = realistic_frames(
            truncated(),
            "mock-http-0".to_string(),
            0,
            "m".to_string(),
            Endpoint::Chat,
            true,
            None,
        )
        .collect()
        .await;
        assert_eq!(
            frames.len(),
            3,
            "role frame, one token frame, then unexpected EOF"
        );
        assert!(frames[0].is_ok());
        assert!(frames[1].is_ok());
        assert!(
            matches!(&frames[2], Err(e) if e.kind() == io::ErrorKind::UnexpectedEof),
            "{:?}",
            frames[2]
        );

        let completion = realistic_completion(
            truncated(),
            "mock-http-0".to_string(),
            0,
            "m".to_string(),
            3,
            Endpoint::Chat,
            None,
        )
        .await;
        assert_eq!(completion.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            json_of(completion).await["error"]["message"],
            "engine closed stream before completion"
        );

        let msg_frames: Vec<Result<Event, io::Error>> =
            messages_realistic_frames(truncated(), "m".to_string(), 3, None)
                .collect()
                .await;
        assert_eq!(
            msg_frames.len(),
            4,
            "start, block start, token, unexpected EOF"
        );
        assert!(msg_frames[..3].iter().all(Result::is_ok));
        assert!(
            matches!(&msg_frames[3], Err(e) if e.kind() == io::ErrorKind::UnexpectedEof),
            "{:?}",
            msg_frames[3]
        );

        let msg_body = messages_realistic_body(truncated(), "m", 3, None).await;
        assert_eq!(msg_body.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            json_of(msg_body).await["error"]["message"],
            "engine closed stream before completion"
        );
    }

    #[tokio::test]
    async fn a_cut_completion_answers_the_status_and_counts_the_cut() {
        let (tx, rx) = mpsc::unbounded_channel();
        for _ in 0..3 {
            tx.send(token()).unwrap();
        }
        tx.send(done(3)).unwrap();
        drop(tx);
        let cuts = Arc::new(AtomicU64::new(0));
        let response = realistic_completion(
            rx,
            "mock-http-0".to_string(),
            0,
            "m".to_string(),
            3,
            Endpoint::Chat,
            Some((1, CutEnd::Status(502), Arc::clone(&cuts))),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(cuts.load(Ordering::Relaxed), 1, "the cut is counted once");
    }

    #[tokio::test]
    async fn a_cut_messages_answer_stops_after_the_given_tokens() {
        let cuts = Arc::new(AtomicU64::new(0));
        let cut = |n| Some((n, CutEnd::Status(502), Arc::clone(&cuts)));
        let resp =
            messages_realistic_body(gen_events(&[1, 2, 3], Some("length")), "m", 4, cut(1)).await;
        assert_eq!(
            (resp.status(), cuts.load(Ordering::Relaxed)),
            (StatusCode::BAD_GATEWAY, 1)
        );
        let ok =
            messages_realistic_body(gen_events(&[1, 2, 3], Some("length")), "m", 4, cut(3)).await;
        assert_eq!(
            (ok.status(), cuts.load(Ordering::Relaxed)),
            (StatusCode::OK, 1)
        );
        let frames: Vec<_> = messages_realistic_frames(
            gen_events(&[1, 2, 3], Some("length")),
            "m".into(),
            4,
            cut(1),
        )
        .collect()
        .await;
        assert!(frames.len() == 4 && frames[..3].iter().all(Result::is_ok));
        assert!(matches!(&frames[3], Err(e) if e.to_string() == "injected 502"));
        assert_eq!(cuts.load(Ordering::Relaxed), 2);
        let engine_err = Some((
            1,
            CutEnd::EngineError(Arc::new(AtomicBool::new(false))),
            Arc::clone(&cuts),
        ));
        let err_frames: Vec<_> = messages_realistic_frames(
            gen_events(&[1, 2, 3], Some("length")),
            "m".into(),
            4,
            engine_err,
        )
        .collect()
        .await;
        assert!(err_frames.len() == 4 && err_frames[..3].iter().all(Result::is_ok));
        assert!(matches!(&err_frames[3], Err(e) if e.to_string() == "injected 500"));
        assert_eq!(cuts.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn an_injected_error_carries_the_status_and_an_error_body() {
        let response = injected_error(503);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], "fault");
        assert_eq!(body["error"]["message"], "injected");
        assert_eq!(
            injected_error(999).status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            injected_error(200).status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(injected_error(429).status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[tokio::test]
    async fn http_error_bodies_carry_param_and_integer_code() {
        let err = |message: &str, kind: &str, param: Value, code: u16| json!({"error": {"message": message, "type": kind, "param": param, "code": code}});

        let prefill = state_of(Some(Role::Prefill), Some(8998), "http:error-shape-prefill");
        let missing_room = handle(
            Route::Chat,
            Arc::clone(&prefill),
            disaggregated_chat(None, None, false),
        )
        .await;
        assert_eq!(missing_room.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            json_of(missing_room).await,
            err(
                "a disaggregated request carries no bootstrap_room",
                "invalid_request_error",
                json!("bootstrap_room"),
                400,
            )
        );

        let wrong_port_body = Bytes::from(
            json!({"prompt": "hi", "bootstrap_room": 7, "bootstrap_port": 8999}).to_string(),
        );
        let wrong_port = handle(Route::Completions, prefill, wrong_port_body).await;
        assert_eq!(wrong_port.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            json_of(wrong_port).await,
            err(
                "bootstrap_port 8999 is not this worker's 8998 (a missing port means 8998)",
                "invalid_request_error",
                json!("bootstrap_port"),
                400,
            )
        );

        let realistic = realistic_state("http:error-shape-fault", 2);
        let engine = realistic.engine.as_ref().expect("realistic engine").clone();
        let req = Bytes::from(
            json!({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "stream": false})
                .to_string(),
        );
        for (raw, want_status, want_code) in [
            (503u16, StatusCode::SERVICE_UNAVAILABLE, 503u16),
            (429, StatusCode::TOO_MANY_REQUESTS, 429),
        ] {
            engine
                .fault_fail(Some(engine::RequestFault {
                    status: raw,
                    stall: Duration::ZERO,
                    after_tokens: None,
                    finish_error: false,
                    error: None,
                    scope: engine::FaultScope::Requests(1),
                }))
                .expect("arm request fault");
            let resp = handle(Route::Chat, Arc::clone(&realistic), req.clone()).await;
            assert_eq!(resp.status(), want_status, "raw={raw}");
            assert_eq!(
                json_of(resp).await,
                err("injected", "fault", Value::Null, want_code),
                "raw={raw}"
            );
        }
        for raw in [999u16, 200] {
            let refused = engine
                .fault_fail(Some(engine::RequestFault {
                    status: raw,
                    stall: Duration::ZERO,
                    after_tokens: None,
                    finish_error: false,
                    error: None,
                    scope: engine::FaultScope::Requests(1),
                }))
                .expect_err("non-4xx/5xx fault status refused");
            assert_eq!(refused.kind(), io::ErrorKind::InvalidInput, "raw={raw}");
            assert!(
                engine.fault_status().fail.is_none(),
                "refused status must not arm fault (raw={raw})"
            );
            let resp = injected_error(raw);
            assert_eq!(
                resp.status(),
                StatusCode::INTERNAL_SERVER_ERROR,
                "raw={raw}"
            );
            assert_eq!(
                json_of(resp).await,
                err("injected", "fault", Value::Null, 500),
                "raw={raw}"
            );
        }

        engine.fault_load_fail(503).expect("arm load fail");
        let load_resp = loads(State(Arc::clone(&realistic))).await;
        assert_eq!(load_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            json_of(load_resp).await,
            err("injected", "fault", Value::Null, 503)
        );
        engine.fault_load_fail(0).expect("clear load fail");

        let closed = err(
            "engine closed stream before completion",
            "server_error",
            Value::Null,
            500,
        );
        let truncated = || {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(token()).unwrap();
            rx
        };
        for resp in [
            realistic_completion(
                truncated(),
                "mock-http-0".into(),
                0,
                "m".into(),
                3,
                Endpoint::Chat,
                None,
            )
            .await,
            realistic_generate_completion(
                truncated(),
                "mock-http-0".into(),
                Instant::now(),
                None,
                None,
            )
            .await,
            messages_realistic_body(truncated(), "m", 3, None).await,
        ] {
            assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
            assert_eq!(json_of(resp).await, closed);
        }
    }

    #[tokio::test]
    async fn openai_routes_refuse_non_positive_max_tokens_and_preserve_echo_completions() {
        let state = realistic_state("http:max-tokens-validation", 2);
        let expected_err = |n: i64| {
            json!({
                "error": {
                    "message": format!("max_tokens must be at least 1, got {n}."),
                    "type": "BadRequestError",
                    "param": "max_tokens",
                    "code": 400,
                }
            })
        };

        let rejected = [
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
                0i64,
            ),
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 0}),
                0,
            ),
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": -3}),
                -3,
            ),
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": -2}),
                -2,
            ),
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0, "echo": true}),
                0,
            ),
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 0, "max_tokens": 5}),
                0,
            ),
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": null, "max_tokens": 0}),
                0,
            ),
            (
                Route::Completions,
                json!({"model": "m", "prompt": "hi", "max_tokens": 0}),
                0,
            ),
            (
                Route::Completions,
                json!({"model": "m", "prompt": "hi", "max_tokens": 0, "echo": false}),
                0,
            ),
            (
                Route::Completions,
                json!({"model": "m", "prompt": "hi", "max_tokens": -1}),
                -1,
            ),
            (
                Route::Completions,
                json!({"model": "m", "prompt": "hi", "max_tokens": -1, "echo": true}),
                -1,
            ),
        ];
        for (route, mut body, bad_n) in rejected {
            for stream in [false, true] {
                body["stream"] = json!(stream);
                let resp = handle(route, Arc::clone(&state), Bytes::from(body.to_string())).await;
                assert_eq!(
                    resp.status(),
                    StatusCode::BAD_REQUEST,
                    "stream={stream} body={body}"
                );
                let content_type = resp
                    .headers()
                    .get(CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                assert!(
                    content_type.starts_with("application/json"),
                    "stream={stream} must answer plain JSON, not SSE: {content_type}"
                );
                assert_eq!(
                    json_of(resp).await,
                    expected_err(bad_n),
                    "stream={stream} body={body}"
                );
            }
        }

        let prec = post_json(
            &state,
            Route::Chat,
            &json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 5, "max_tokens": 0, "stream": false}),
        )
        .await;
        assert_eq!(prec["usage"]["completion_tokens"], 5, "{prec}");

        for body in [
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": null, "max_tokens": null, "stream": false}),
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": false}),
        ] {
            let ok = post_json(&state, Route::Chat, &body).await;
            assert_eq!(ok["usage"]["completion_tokens"], 2, "{ok}");
        }

        let echo_whole = post_json(
            &state,
            Route::Completions,
            &json!({"model": "m", "prompt": "hi", "max_tokens": 0, "echo": true, "stream": false}),
        )
        .await;
        assert_eq!(echo_whole["object"], "text_completion", "{echo_whole}");
        assert_eq!(
            echo_whole["choices"],
            json!([{"index": 0, "text": "", "finish_reason": "length"}]),
            "{echo_whole}"
        );
        assert_eq!(echo_whole["usage"]["completion_tokens"], 0, "{echo_whole}");
        let echo_stream = post_sse(
            &state,
            Route::Completions,
            &json!({
                "model": "m",
                "prompt": "hi",
                "max_tokens": 0,
                "echo": true,
                "stream": true,
                "stream_options": {"include_usage": true},
            }),
        )
        .await;
        assert_eq!(echo_stream.len(), 2, "finish + usage: {echo_stream:?}");
        assert_eq!(echo_stream[0]["choices"][0]["text"], "");
        assert_eq!(echo_stream[0]["choices"][0]["finish_reason"], "length");
        assert_eq!(echo_stream[1]["choices"], json!([]));
        assert_eq!(echo_stream[1]["usage"]["completion_tokens"], 0);

        let canned = state_of(None, None, "http:max-tokens-canned-echo");
        let canned_whole = post_json(
            &canned,
            Route::Completions,
            &json!({"model": "m", "prompt": "hi", "max_tokens": 0, "echo": true, "stream": false}),
        )
        .await;
        assert_eq!(canned_whole["object"], "text_completion", "{canned_whole}");
        assert_eq!(
            canned_whole["choices"],
            json!([{"index": 0, "text": "mock", "logprobs": null, "finish_reason": "stop"}]),
            "{canned_whole}"
        );
        assert_eq!(
            canned_whole["usage"],
            json!({"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}),
            "{canned_whole}"
        );
        let canned_stream = post_sse(
            &canned,
            Route::Completions,
            &json!({
                "model": "m",
                "prompt": "hi",
                "max_tokens": 0,
                "echo": true,
                "stream": true,
                "stream_options": {"include_usage": true},
            }),
        )
        .await;
        assert_eq!(
            canned_stream.len(),
            4,
            "2 canned tokens + finish + usage: {canned_stream:?}"
        );
        assert_eq!(
            canned_stream[0]["choices"],
            json!([{"index": 0, "text": "x", "finish_reason": null}])
        );
        assert_eq!(
            canned_stream[1]["choices"],
            json!([{"index": 0, "text": "x", "finish_reason": null}])
        );
        assert_eq!(
            canned_stream[2]["choices"],
            json!([{"index": 0, "text": "", "finish_reason": "stop"}])
        );
        assert_eq!(canned_stream[3]["choices"], json!([]));
        assert_eq!(
            canned_stream[3]["usage"],
            json!({"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
        );

        for body in [
            json!({"model": "m", "prompt": "hi", "max_completion_tokens": 0, "max_tokens": 5, "stream": false}),
            json!({"model": "m", "prompt": "hi", "max_completion_tokens": 0, "stream": false}),
        ] {
            let resp = handle(
                Route::Completions,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
            .await;
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "completions ignores max_completion_tokens in validation: {body}"
            );
            let served = json_of(resp).await;
            assert_eq!(served["usage"]["completion_tokens"], 0, "{served}");
            assert_eq!(served["choices"][0]["finish_reason"], "length", "{served}");
        }
        let cmpl_refused = handle(
            Route::Completions,
            Arc::clone(&state),
            Bytes::from(
                json!({"model": "m", "prompt": "hi", "max_completion_tokens": 5, "max_tokens": 0, "stream": false})
                    .to_string(),
            ),
        )
        .await;
        assert_eq!(cmpl_refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(json_of(cmpl_refused).await, expected_err(0));

        let gen = post_json(
            &state,
            Route::Generate,
            &json!({"text": "hi", "sampling_params": {"max_new_tokens": 0}, "stream": false}),
        )
        .await;
        assert_eq!(gen["meta_info"]["completion_tokens"], 0, "{gen}");
    }

    #[tokio::test]
    async fn chat_validation_falls_through_unusable_max_completion_tokens_to_max_tokens() {
        let name = "http:chat-mct-fallthrough";
        let state = state_of(None, None, name);
        let five_tokens =
            || Answer::parse(&json!({"output_text": ["a", "b", "c", "d", "e"]})).expect("answer");

        let table: &[(Value, StatusCode, Option<i64>, Option<u64>)] = &[
            (
                json!({"max_completion_tokens": 4_294_967_296u64, "max_tokens": 0}),
                StatusCode::BAD_REQUEST,
                Some(0),
                None,
            ),
            (
                json!({"max_completion_tokens": "5", "max_tokens": 0}),
                StatusCode::BAD_REQUEST,
                Some(0),
                None,
            ),
            (
                json!({"max_completion_tokens": 5.0, "max_tokens": 0}),
                StatusCode::BAD_REQUEST,
                Some(0),
                None,
            ),
            (
                json!({"max_completion_tokens": true, "max_tokens": 0}),
                StatusCode::BAD_REQUEST,
                Some(0),
                None,
            ),
            (
                json!({"max_completion_tokens": u64::MAX, "max_tokens": 0}),
                StatusCode::BAD_REQUEST,
                Some(0),
                None,
            ),
            (
                json!({"max_completion_tokens": -1, "max_tokens": 5}),
                StatusCode::BAD_REQUEST,
                Some(-1),
                None,
            ),
            (
                json!({"max_completion_tokens": 4_294_967_296u64}),
                StatusCode::OK,
                None,
                Some(5),
            ),
            (
                json!({"max_completion_tokens": "3"}),
                StatusCode::OK,
                None,
                Some(5),
            ),
            (
                json!({"max_completion_tokens": u64::from(u32::MAX), "max_tokens": 0}),
                StatusCode::OK,
                None,
                Some(5),
            ),
            (
                json!({"max_completion_tokens": 3, "max_tokens": 0}),
                StatusCode::OK,
                None,
                Some(3),
            ),
            (json!({"max_new_tokens": 0}), StatusCode::OK, None, Some(0)),
            (
                json!({"sampling_params": {"max_new_tokens": 0}}),
                StatusCode::OK,
                None,
                Some(0),
            ),
            (
                json!({"max_tokens": 3, "max_new_tokens": 0}),
                StatusCode::OK,
                None,
                Some(3),
            ),
            (
                json!({"max_new_tokens": 3, "sampling_params": {"max_new_tokens": 0}}),
                StatusCode::OK,
                None,
                Some(3),
            ),
        ];

        let stated_zero_rows = [
            json!({"max_new_tokens": 0}),
            json!({"sampling_params": {"max_new_tokens": 0}}),
        ];
        let mut expected_hits = 0u64;
        let mut stated_zero_seen = 0usize;
        for (extra, want_status, want_err_n, want_tokens) in table {
            let mut body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
            });
            for (k, v) in extra.as_object().expect("row object") {
                body[k] = v.clone();
            }
            if *want_status == StatusCode::OK {
                script::enqueue(name, vec![five_tokens()]).expect("registered worker");
            }
            let resp = handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
            .await;
            assert_eq!(resp.status(), *want_status, "row={extra}");
            let payload = json_of(resp).await;
            if let Some(n) = want_err_n {
                assert_eq!(
                    payload,
                    json!({
                        "error": {
                            "message": format!("max_tokens must be at least 1, got {n}."),
                            "type": "BadRequestError",
                            "param": "max_tokens",
                            "code": 400,
                        }
                    }),
                    "row={extra}"
                );
            } else {
                let served = payload["usage"]["completion_tokens"]
                    .as_u64()
                    .expect("completion_tokens");
                if stated_zero_rows.contains(extra) {
                    assert_eq!(
                        served, 0,
                        "stated route-blind limit-reader limit on chat: row={extra} passes validation and serves 0 tokens until extract_max_tokens becomes route-aware: payload={payload}"
                    );
                    assert_eq!(
                        payload["choices"][0]["finish_reason"], "length",
                        "stated route-blind limit-reader limit on chat must finish with length: row={extra} payload={payload}"
                    );
                    stated_zero_seen += 1;
                } else {
                    assert!(
                        served >= 1,
                        "no served row (except stated max_new_tokens=0 rows) may have 0 tokens: row={extra} payload={payload}"
                    );
                }
                assert_eq!(Some(served), *want_tokens, "row={extra} payload={payload}");
                expected_hits += 1;
            }
            assert_eq!(
                script::status(name).expect("worker")["hits"],
                expected_hits,
                "row={extra}"
            );
        }
        assert_eq!(
            stated_zero_seen,
            stated_zero_rows.len(),
            "every stated zero-token exception row must run"
        );
    }

    #[tokio::test]
    async fn openai_zero_limit_refusal_has_no_serving_side_effects_across_modes_and_roles() {
        let check_arrival_only = |state: &AppState, name: &str, want_arrivals: u64| {
            assert_eq!(state.ops.status()["requests"], want_arrivals, "{name}");
            assert_eq!(
                AdminOps::received(name, 0, usize::MAX).len(),
                want_arrivals as usize,
                "{name}"
            );
            assert_eq!(state.concurrency.in_flight(), 0, "{name}");
            assert_eq!(state.ops.status()["peak_in_flight"], 0, "{name}");
            if let Some(engine) = &state.engine {
                assert_eq!(engine.in_flight(), 0, "{name}");
                let load = engine.load();
                assert_eq!(
                    (load.num_running_reqs, load.num_waiting_reqs),
                    (0, 0),
                    "{name}"
                );
                let faults = engine.fault_status();
                assert_eq!((faults.failed_total, faults.cut_total), (0, 0), "{name}");
                let admitted = engine::records_since(0, usize::MAX)
                    .into_iter()
                    .filter(|r| r.worker == name)
                    .count();
                assert_eq!(
                    admitted, 0,
                    "{name}: refused request must not enter /admin/requests"
                );
            }
        };

        for (label, state, extra) in [
            (
                "http:zero-side-canned",
                state_of(None, None, "http:zero-side-canned"),
                json!({}),
            ),
            (
                "http:zero-side-realistic",
                realistic_state("http:zero-side-realistic", 2),
                json!({}),
            ),
            (
                "http:zero-side-prefill",
                state_of(Some(Role::Prefill), Some(8998), "http:zero-side-prefill"),
                json!({"bootstrap_room": 1, "bootstrap_port": 8998}),
            ),
            (
                "http:zero-side-vllm-prefill",
                vllm_role_state(
                    Role::Prefill,
                    KvConnector::Nixl,
                    Some(8998),
                    "http:zero-side-vllm-prefill",
                ),
                json!({"kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false}}),
            ),
            (
                "http:zero-side-decode",
                state_of(Some(Role::Decode), Some(8998), "http:zero-side-decode"),
                json!({"bootstrap_room": 1, "bootstrap_port": 8998}),
            ),
        ] {
            let mut arrivals = 0u64;
            for (route, mut body) in [
                (
                    Route::Chat,
                    json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
                ),
                (
                    Route::Completions,
                    json!({"model": "m", "prompt": "hi", "max_tokens": 0}),
                ),
            ] {
                for (k, v) in extra.as_object().expect("extra object") {
                    body[k] = v.clone();
                }
                for stream in [false, true] {
                    body["stream"] = json!(stream);
                    let resp =
                        handle(route, Arc::clone(&state), Bytes::from(body.to_string())).await;
                    assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{label} {body}");
                    let err = json_of(resp).await;
                    assert_eq!(err["error"]["type"], "BadRequestError", "{label} {err}");
                    assert_eq!(err["error"]["param"], "max_tokens", "{label} {err}");
                    arrivals += 1;
                    check_arrival_only(&state, label, arrivals);
                }
            }
        }

        let scripted_name = "http:zero-side-scripted";
        let scripted = state_of(None, None, scripted_name);
        script::enqueue(
            scripted_name,
            vec![Answer::parse(&json!({"output_text": ["kept"]})).expect("answer")],
        )
        .expect("registered worker");
        let resp = handle(
            Route::Chat,
            Arc::clone(&scripted),
            Bytes::from(
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0, "stream": false})
                    .to_string(),
            ),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let err = json_of(resp).await;
        assert_eq!(err["error"]["type"], "BadRequestError", "{err}");
        assert_eq!(err["error"]["param"], "max_tokens", "{err}");
        check_arrival_only(&scripted, scripted_name, 1);
        assert_eq!(script::status(scripted_name).expect("worker")["hits"], 0);

        let served = post_json(
            &scripted,
            Route::Chat,
            &json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "stream": false}),
        )
        .await;
        assert_eq!(served["choices"][0]["message"]["content"], "kept");
        assert_eq!(script::status(scripted_name).expect("worker")["hits"], 1);

        let faulty_name = "http:zero-side-fault";
        let faulty = realistic_state(faulty_name, 2);
        let engine = faulty.engine.as_ref().expect("realistic engine").clone();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("ephemeral admin port");
        let addr = listener.local_addr().expect("local addr");
        let fail_url = format!("http://{addr}/admin/fault/{faulty_name}/fail?status=503&count=1");
        crate::tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let armed_resp = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::select! {
                () = crate::admin::serve_with_listener_until(
                    Arc::clone(&faulty.cfg),
                    listener,
                    pending(),
                ) => panic!("admin server exited early"),
                resp = http.post(&fail_url).send() => resp,
            }
        })
        .await
        .expect("timed out arming fail hook via admin")
        .expect("admin fail request");
        assert_eq!(armed_resp.status(), StatusCode::OK);
        let refused = handle(
            Route::Chat,
            Arc::clone(&faulty),
            Bytes::from(
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0, "stream": true})
                    .to_string(),
            ),
        )
        .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        let err = json_of(refused).await;
        assert_eq!(err["error"]["type"], "BadRequestError", "{err}");
        assert_eq!(err["error"]["param"], "max_tokens", "{err}");
        check_arrival_only(&faulty, faulty_name, 1);

        let hit = handle(
            Route::Chat,
            Arc::clone(&faulty),
            Bytes::from(
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "stream": false})
                    .to_string(),
            ),
        )
        .await;
        assert_eq!(hit.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(engine.fault_status().failed_total, 1);
    }

    fn state_of(role: Option<Role>, bootstrap_port: Option<u16>, name: &str) -> Arc<AppState> {
        script::register(name);
        let cfg = Config {
            role,
            output_tokens: 2,
            ..Config::default()
        };
        Arc::new(AppState::new(Arc::new(cfg), name, bootstrap_port))
    }

    fn disaggregated_chat(room: Option<u64>, port: Option<Value>, stream: bool) -> Bytes {
        let mut body = json!({
            "messages": [{"role": "user", "content": "say apricot now"}],
            "stream": stream,
        });
        if let Some(room) = room {
            body["bootstrap_host"] = json!("127.0.0.1");
            body["bootstrap_room"] = json!(room);
        }
        if let Some(port) = port {
            body["bootstrap_port"] = port;
        }
        Bytes::from(body.to_string())
    }

    async fn text_of(response: Response) -> String {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body");
        String::from_utf8(bytes.to_vec()).expect("utf-8")
    }

    async fn json_of(response: Response) -> Value {
        serde_json::from_str(&text_of(response).await).expect("json")
    }

    #[tokio::test]
    async fn the_health_generate_check_answers_as_health_does() {
        crate::tls::install_crypto_provider();
        #[expect(
            clippy::disallowed_methods,
            reason = "a test's client; the process TLS crypto provider is installed first"
        )]
        let http = reqwest::Client::new();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the worker listener");
        let port = listener.local_addr().expect("address").port();
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "the server task is joined at the end of the case"
        )]
        let server = tokio::spawn(serve_with_listener_until(
            Arc::new(Config::default()),
            listener,
            async {
                let _ = stopped.await;
            },
        ));
        for path in ["/health", "/health_generate"] {
            let response = http
                .get(format!("http://127.0.0.1:{port}{path}"))
                .send()
                .await
                .expect("the worker answers");
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            assert_eq!(response.text().await.expect("a body"), "OK", "{path}");
        }
        stop.send(()).expect("the server waits on its shutdown");
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the server stops at its shutdown")
            .expect("the server task");
    }

    #[tokio::test]
    async fn a_generate_route_takes_a_body_past_two_mebibytes_where_media_count() {
        crate::tls::install_crypto_provider();
        #[expect(
            clippy::disallowed_methods,
            reason = "a test's client; the process TLS crypto provider is installed first"
        )]
        let http = reqwest::Client::new();
        let image = format!("data:image/png;base64,{}", "A".repeat(3 << 20));
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "describe it"},
            {"type": "image_url", "image_url": {"url": image}},
        ]}]});
        for (media_tokens_per_item, want) in
            [(1, StatusCode::OK), (0, StatusCode::PAYLOAD_TOO_LARGE)]
        {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind the worker listener");
            let port = listener.local_addr().expect("address").port();
            let (stop, stopped) = oneshot::channel::<()>();
            #[expect(
                clippy::disallowed_methods,
                reason = "the server task is joined at the end of the round"
            )]
            let server = tokio::spawn(serve_with_listener_until(
                Arc::new(Config {
                    media_tokens_per_item,
                    ..Config::default()
                }),
                listener,
                async {
                    let _ = stopped.await;
                },
            ));
            let status = http
                .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
                .json(&body)
                .send()
                .await
                .expect("the worker answers")
                .status();
            assert_eq!(
                status, want,
                "media_tokens_per_item {media_tokens_per_item}"
            );
            stop.send(()).expect("the server waits on its shutdown");
            tokio::time::timeout(Duration::from_secs(10), server)
                .await
                .expect("the server stops at its shutdown")
                .expect("the server task");
        }
    }

    #[tokio::test]
    async fn media_parts_add_their_tokens_to_the_prompt() {
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "compare them"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
        ]}]});
        for (per_item, name, prompt_tokens) in [
            (0, "http:media-none-test", 2),
            (5, "http:media-five-test", 12),
        ] {
            script::register(name);
            let cfg = Config {
                media_tokens_per_item: per_item,
                ..Config::default()
            };
            let state = Arc::new(AppState::new(Arc::new(cfg), name, None));
            let scripted = Answer::parse(&json!({"output_text": "same"})).expect("an answer");
            script::enqueue(name, vec![scripted]).expect("a known worker");
            let answer =
                json_of(handle(Route::Chat, state, Bytes::from(body.to_string())).await).await;
            assert_eq!(
                answer["usage"]["prompt_tokens"].as_u64(),
                Some(prompt_tokens),
                "two words and two images at {per_item} tokens each: {answer}"
            );
        }
    }

    #[test]
    fn media_ids_stand_where_their_part_stands() {
        let chat = |url: &str| {
            json!({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "what is in the picture"},
            ]}]})
        };
        let ids = |body: &Value| prompt_token_ids(body, &extract_prompt_text(body), 2);
        let a = ids(&chat("https://example.com/a.png"));
        let b = ids(&chat("https://example.com/b.png"));
        let words = synth_token_ids("what is in the picture");
        assert_eq!(a.len(), 7, "five words and an image of two ids: {a:?}");
        assert_ne!(a[..2], b[..2], "the image leads: {a:?} against {b:?}");
        assert_eq!(a[2..], words[..], "the words follow the image: {a:?}");
        assert_eq!(b[2..], words[..], "the words follow the image: {b:?}");
    }

    #[test]
    fn media_ids_do_not_follow_the_order_of_the_members_of_a_part() {
        let ids = |part: Value| {
            let body = json!({"messages": [{"role": "user", "content": [
                part,
                {"type": "text", "text": "what is in the picture"},
            ]}]});
            prompt_token_ids(&body, &extract_prompt_text(&body), 2)
        };
        let url = "https://example.com/a.png";
        let written = ids(json!({"type": "image_url", "image_url": {"url": url, "detail": "low"}}));
        let reordered =
            ids(json!({"image_url": {"detail": "low", "url": url}, "type": "image_url"}));
        assert_eq!(written, reordered);
    }

    #[tokio::test]
    async fn the_messages_stop_reason_follows_the_finish_reason() {
        let limit = || {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(token()).unwrap();
            tx.send(engine::GenEvent::Done {
                finish_reason: "length",
                prompt_tokens: 3,
                completion_tokens: 1,
                cached_tokens: 0,
                scheduling: Vec::new(),
            })
            .unwrap();
            rx
        };
        let body = json_of(messages_realistic_body(limit(), "m", 3, None).await).await;
        assert_eq!(body["stop_reason"], "max_tokens", "{body}");
        let frames = text_of(
            Sse::new(messages_realistic_frames(limit(), "m".to_string(), 3, None)).into_response(),
        )
        .await;
        let delta: Value = frames
            .split("event: message_delta\n")
            .nth(1)
            .and_then(|rest| rest.lines().next())
            .and_then(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).expect("delta json"))
            .expect("a message_delta frame");
        assert_eq!(delta["delta"]["stop_reason"], "max_tokens", "{frames}");
        let state = state_of(None, None, "http:messages-stops");
        let request = || {
            Bytes::from(
                json!({
                    "model": "m",
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "say apricot"}],
                })
                .to_string(),
            )
        };
        let answer = |stop: Value| {
            Answer::parse(&json!({
                "output_text": "apricot",
                "finish_reason": "stop",
                "matched_stop": stop,
            }))
            .expect("an answer")
        };
        script::enqueue(
            "http:messages-stops",
            vec![answer(json!("</s>")), answer(json!(2))],
        )
        .expect("a known worker");
        let text_stop = json_of(handle_messages(Arc::clone(&state), request()).await).await;
        assert_eq!(text_stop["stop_reason"], "stop_sequence", "{text_stop}");
        assert_eq!(text_stop["stop_sequence"], "</s>");
        let token_stop = json_of(handle_messages(Arc::clone(&state), request()).await).await;
        assert_eq!(token_stop["stop_reason"], "end_turn", "{token_stop}");
        assert!(token_stop["stop_sequence"].is_null(), "{token_stop}");
        script::enqueue(
            "http:messages-stops",
            vec![
                Answer::parse(&json!({"output_text": "x", "finish_reason": "error"}))
                    .expect("an answer"),
            ],
        )
        .expect("a known worker");
        let failed = handle_messages(Arc::clone(&state), request()).await;
        assert_eq!(failed.status(), 500);
    }

    #[tokio::test]
    async fn realistic_http_routes_report_the_engines_length_finish_reason() {
        let state = realistic_state("http:realistic-finish-reason-test", 8);
        let cases = [
            (
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hello world"}], "max_tokens": 2}),
            ),
            (
                Route::Completions,
                json!({"model": "m", "prompt": "hello world", "max_tokens": 2}),
            ),
            (
                Route::Generate,
                json!({"text": "hello world", "max_new_tokens": 2}),
            ),
        ];

        for (route, base) in cases {
            let (count_ptr, reason_ptr, want_reason) = if matches!(route, Route::Generate) {
                let want = json!({"type": "length", "length": 2});
                (
                    "/meta_info/completion_tokens",
                    "/meta_info/finish_reason",
                    want,
                )
            } else {
                (
                    "/usage/completion_tokens",
                    "/choices/0/finish_reason",
                    json!("length"),
                )
            };
            let mut non_stream = base.clone();
            non_stream["stream"] = json!(false);
            let resp = handle(
                route,
                Arc::clone(&state),
                Bytes::from(non_stream.to_string()),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
            let body = json_of(resp).await;
            assert_eq!(body.pointer(count_ptr), Some(&json!(2)), "{body}");
            assert_eq!(body.pointer(reason_ptr), Some(&want_reason), "{body}");

            let mut streamed = base.clone();
            streamed["stream"] = json!(true);
            let resp = handle(route, Arc::clone(&state), Bytes::from(streamed.to_string())).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let chunks = sse_chunks(&text_of(resp).await);
            let role_offset = usize::from(matches!(route, Route::Chat));
            assert_eq!(
                chunks.len(),
                role_offset + 3,
                "{role_offset} role + 2 token frames + final frame: {chunks:?}"
            );
            assert!(
                chunks[..role_offset + 2]
                    .iter()
                    .all(|chunk| chunk.pointer(reason_ptr) == Some(&Value::Null)),
                "leading and token frames carry null finish_reason: {chunks:?}"
            );
            assert_eq!(
                chunks[role_offset + 2].pointer(reason_ptr),
                Some(&want_reason),
                "{chunks:?}"
            );
        }

        let with_usage = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_tokens": 2,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let chunks = sse_chunks(
            &text_of(handle(Route::Chat, state, Bytes::from(with_usage.to_string())).await).await,
        );
        assert_eq!(
            chunks.len(),
            5,
            "role + 2 tokens + finish + usage: {chunks:?}"
        );
        assert!(
            chunks[..3]
                .iter()
                .all(|chunk| chunk.pointer("/choices/0/finish_reason") == Some(&Value::Null)),
            "role and token frames carry null finish_reason: {chunks:?}"
        );
        assert_eq!(
            chunks[3]["choices"][0]["finish_reason"], "length",
            "{chunks:?}"
        );
        assert_eq!(chunks[4]["choices"], json!([]));
    }

    #[tokio::test]
    async fn realistic_generate_honors_sampling_params_max_new_tokens() {
        let state = realistic_state("http:realistic-generate-nested-limit", 8);
        let post = |body: Value| {
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };
        for limit in [3usize, 12usize] {
            let plain = json!({"text": "hello world", "sampling_params": {"max_new_tokens": limit}, "stream": false});
            let resp = post(plain).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let body = json_of(resp).await;
            let want_reason = json!({"type": "length", "length": limit});
            assert_eq!(body["meta_info"]["completion_tokens"], limit, "{body}");
            assert_eq!(body["meta_info"]["finish_reason"], want_reason, "{body}");
            assert_eq!(body["output_ids"].as_array().map(Vec::len), Some(limit));

            let streamed = json!({
                "text": "hello world",
                "sampling_params": {"max_new_tokens": limit},
                "stream": true,
                "stream_options": {"include_usage": true},
            });
            let resp = post(streamed).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let chunks = sse_chunks(&text_of(resp).await);
            assert_eq!(chunks.len(), limit + 1, "{chunks:?}");
            assert!(chunks[..limit]
                .iter()
                .all(|chunk| chunk.pointer("/meta_info/finish_reason") == Some(&Value::Null)));
            assert_eq!(chunks[limit]["meta_info"]["finish_reason"], want_reason);
            assert_eq!(chunks[limit]["meta_info"]["completion_tokens"], limit);
            assert!(chunks
                .iter()
                .all(|c| c.get("usage").is_none() && c.get("choices").is_none()));
        }
    }

    fn assert_generate_frame(
        frame: &Value,
        id: &str,
        finish: Value,
        counts: (u32, u32, u32),
        final_ids: Option<usize>,
    ) {
        let obj = frame.as_object().expect("json object");
        assert_eq!(obj.len(), 3, "{frame}");
        assert!(obj["text"].is_string(), "{frame}");
        let ids = obj["output_ids"].as_array().expect("output_ids");
        assert_eq!(ids.len(), final_ids.unwrap_or(1), "{frame}");
        assert!(ids
            .iter()
            .all(|v| v.as_u64().is_some_and(|n| u32::try_from(n).is_ok())));
        let mut meta = obj["meta_info"].as_object().unwrap().clone();
        if final_ids.is_some() {
            assert!(meta
                .remove("e2e_latency")
                .and_then(|v| v.as_f64())
                .is_some_and(|v| v >= 0.0));
        }
        let want = json!({
            "id": id, "finish_reason": finish, "prompt_tokens": counts.0,
            "weight_version": "default", "completion_tokens": counts.1, "cached_tokens": counts.2,
        });
        assert_eq!(Value::Object(meta), want, "{frame}");
    }

    fn assert_recorded(id: &str, prompt: u32, cached: u32) {
        let recs = engine::records_since(0, 100_000);
        let r = recs.iter().find(|r| r.request_id == id).expect("recorded");
        assert_eq!((r.prompt_tokens, r.cached_tokens), (prompt, cached));
    }

    fn gen_events(
        ids: &[u32],
        reason: Option<&'static str>,
    ) -> mpsc::UnboundedReceiver<engine::GenEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        let (p, h) = (4, 0);
        for &token_id in ids {
            tx.send(engine::GenEvent::Token {
                token_id,
                prompt_tokens: p,
                cached_tokens: h,
                scheduling: Vec::new(),
            })
            .unwrap();
        }
        if let Some(finish_reason) = reason {
            let c = ids.len() as u32;
            tx.send(engine::GenEvent::Done {
                finish_reason,
                prompt_tokens: p,
                completion_tokens: c,
                cached_tokens: h,
                scheduling: Vec::new(),
            })
            .unwrap();
        }
        rx
    }

    #[tokio::test]
    async fn realistic_generate_body_matches_native_shape() {
        let state = realistic_state("http:realistic-generate-body", 3);
        let req = Bytes::from(json!({"text": "hello world", "stream": false}).to_string());
        let resp = handle(Route::Generate, state, req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert_eq!(body["text"], "xxx", "{body}");
        let id = body["meta_info"]["id"].as_str().expect("id");
        assert!(!id.is_empty(), "{body}");
        let len = json!({"type": "length", "length": 3});
        assert_generate_frame(&body, id, len, (2, 3, 0), Some(3));
        assert_recorded(id, 2, 0);

        let run = |ids, r, cut| {
            realistic_generate_completion(gen_events(ids, r), "r".into(), Instant::now(), cut, None)
        };
        for (reason, want) in [("stop", json!({"type": "stop"})), ("abort", json!("abort"))] {
            let done = json_of(run(&[11, 22], Some(reason), None).await).await;
            assert_eq!(done["output_ids"], json!([11, 22]), "{done}");
            assert_eq!(done["text"], "xx", "{done}");
            assert_generate_frame(&done, "r", want, (4, 2, 0), Some(2));
        }
        let cuts = Arc::new(AtomicU64::new(0));
        let cut = Some((1, CutEnd::Status(502), Arc::clone(&cuts)));
        assert_eq!(
            run(&[1, 2], Some("length"), cut).await.status(),
            StatusCode::BAD_GATEWAY
        );
        assert_eq!(cuts.load(Ordering::Relaxed), 1);
        assert_eq!(
            run(&[1], None, None).await.status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[tokio::test]
    async fn realistic_generate_stream_matches_native_shape() {
        let state = realistic_state("http:realistic-generate-stream", 3);
        let bodies = [
            json!({"text": "hello world", "stream": true}),
            json!({"text": "hello world", "stream": true, "stream_options": {"include_usage": true}}),
        ];
        for body in bodies {
            let req = Bytes::from(body.to_string());
            let resp = handle(Route::Generate, Arc::clone(&state), req).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let chunks = sse_chunks(&text_of(resp).await);
            assert_eq!(chunks.len(), 4, "{chunks:?}");
            let id = chunks[0]["meta_info"]["id"].as_str().expect("id");
            assert!(!id.is_empty());

            let mut prev = "";
            for (k, chunk) in chunks[..3].iter().enumerate() {
                let text = chunk["text"].as_str().expect("text");
                assert!(
                    text == "x".repeat(k + 1) && text.starts_with(prev),
                    "{chunk}"
                );
                prev = text;
                assert_generate_frame(chunk, id, Value::Null, (2, k as u32 + 1, 0), None);
            }
            assert_eq!(chunks[3]["text"], prev, "{chunks:?}");
            let len = json!({"type": "length", "length": 3});
            assert_generate_frame(&chunks[3], id, len, (2, 3, 0), Some(0));
            assert_recorded(id, 2, 0);
        }

        let run = |ids, r, cut| {
            realistic_generate_frames(gen_events(ids, r), "r".into(), Instant::now(), cut, None)
        };
        for (reason, want) in [("stop", json!({"type": "stop"})), ("abort", json!("abort"))] {
            let sse = Sse::new(run(&[41, 42], Some(reason), None));
            let chunks = sse_chunks(&text_of(sse.into_response()).await);
            let ids: Vec<&Value> = chunks.iter().map(|c| &c["output_ids"]).collect();
            assert_eq!(ids, [&json!([41]), &json!([42]), &json!([])]);
            assert_generate_frame(&chunks[2], "r", want, (4, 2, 0), Some(0));
        }
        let cuts = Arc::new(AtomicU64::new(0));
        let cut = Some((1, CutEnd::Status(502), Arc::clone(&cuts)));
        let fs: Vec<_> = run(&[1, 2], Some("length"), cut).collect().await;
        assert!(fs.len() == 2 && fs[0].is_ok());
        assert!(matches!(&fs[1], Err(e) if e.to_string() == "injected 502"));
        assert_eq!(cuts.load(Ordering::Relaxed), 1);
        let engine_err = Some((
            1,
            CutEnd::EngineError(Arc::new(AtomicBool::new(false))),
            Arc::clone(&cuts),
        ));
        let fs: Vec<_> = run(&[1, 2], Some("length"), engine_err).collect().await;
        assert!(fs.len() == 2 && fs[0].is_ok());
        assert!(matches!(&fs[1], Err(e) if e.to_string() == "injected 500"));
        assert_eq!(cuts.load(Ordering::Relaxed), 2);
        let fs: Vec<_> = run(&[1], None, None).collect().await;
        assert!(fs.len() == 2 && fs[0].is_ok());
        assert!(matches!(&fs[1], Err(e) if e.kind() == io::ErrorKind::UnexpectedEof));
    }

    fn assert_scripted_generate_frame(
        frame: &Value,
        (text, ids): (&str, &[u32]),
        (id, index): (&str, Option<usize>),
        (finish, matched_stop): (Value, Option<Value>),
        counts: (u32, u32, u32),
    ) {
        let obj = frame.as_object().expect("json object");
        assert_eq!(obj.len(), 3 + usize::from(index.is_some()), "{frame}");
        assert_eq!(obj["text"], text, "{frame}");
        assert_eq!(obj["output_ids"], json!(ids), "{frame}");
        assert_eq!(
            obj.get("index"),
            index.map(|i| json!(i)).as_ref(),
            "{frame}"
        );
        let mut meta = obj["meta_info"].as_object().expect("meta_info").clone();
        if finish.is_null() {
            assert!(!meta.contains_key("e2e_latency"), "{frame}");
        } else {
            assert!(
                meta.remove("e2e_latency")
                    .and_then(|v| v.as_f64())
                    .is_some_and(|v| v >= 0.0),
                "{frame}"
            );
        }
        let mut want = json!({
            "id": id,
            "finish_reason": finish,
            "prompt_tokens": counts.0,
            "weight_version": "default",
            "completion_tokens": counts.1,
            "cached_tokens": counts.2,
        });
        if let Some(stop) = matched_stop {
            want["matched_stop"] = stop;
        }
        assert_eq!(Value::Object(meta), want, "{frame}");
    }

    fn assert_scripted_generate_frame_with_input_logprobs(
        frame: &Value,
        output: (&str, &[u32]),
        identity: (&str, Option<usize>),
        ending: (Value, Option<Value>),
        counts: (u32, u32, u32),
        want_input_logprobs: Value,
    ) {
        let mut stripped = frame.clone();
        let got = stripped["meta_info"]
            .as_object_mut()
            .expect("meta_info")
            .remove("input_token_logprobs")
            .expect("meta_info.input_token_logprobs");
        assert_eq!(got, want_input_logprobs, "{frame}");
        assert_scripted_generate_frame(&stripped, output, identity, ending, counts);
    }

    #[tokio::test]
    async fn scripted_generate_body_matches_native_shape() {
        let name = "http:scripted-generate-body";
        let state = state_of(None, None, name);
        let enqueue = |specs: &[Value]| {
            let answers = specs
                .iter()
                .map(|s| Answer::parse(s).expect("scripted answer"))
                .collect();
            script::enqueue(name, answers).expect("known worker");
        };
        let post = |body: Value| {
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };

        enqueue(&[
            json!({
                "output_ids": [20, 21],
                "output_text": ["Hello", " world"],
                "finish_reason": "stop",
                "matched_stop": "\n",
                "cached_tokens": 1,
                "logprobs": [-0.5, -1.0],
            }),
            json!({"output_text": ["Hello", " world"], "matched_stop": 151_645}),
            json!({"output_ids": [30, 31, 32]}),
            json!({"output_ids": [30, 31, 32], "completion_tokens": 5}),
            json!({"output_text": ["a", "b"], "finish_reason": "length"}),
            json!({"output_text": "boom", "finish_reason": "error"}),
            json!({"output_text": "cut", "finish_reason": "abort"}),
        ]);

        let with_ids = json_of(
            post(json!({
                "text": "hello world",
                "logprobs": true,
                "return_logprob": true,
                "top_logprobs_num": 2,
            }))
            .await,
        )
        .await;
        let id1 = with_ids["meta_info"]["id"].as_str().expect("id");
        assert!(!id1.is_empty(), "{with_ids}");
        assert_scripted_generate_frame_with_input_logprobs(
            &with_ids,
            ("Hello world", &[20, 21]),
            (id1, None),
            (json!({"type": "stop"}), Some(json!("\n"))),
            (2, 2, 1),
            json!([]),
        );

        let text_only = json_of(post(json!({"text": "hello world"})).await).await;
        let id2 = text_only["meta_info"]["id"].as_str().expect("id");
        assert!(id2 != id1 && !id2.is_empty(), "{text_only}");
        assert_scripted_generate_frame(
            &text_only,
            ("Hello world", &[]),
            (id2, None),
            (json!({"type": "stop"}), Some(json!(151_645))),
            (2, 2, 0),
        );

        for (counts, expected_ids) in [((2, 3, 0), &[30, 31, 32][..]), ((2, 5, 0), &[30, 31, 32])] {
            let ids_only = json_of(post(json!({"text": "hello world"})).await).await;
            let id = ids_only["meta_info"]["id"].as_str().expect("id");
            assert_scripted_generate_frame(
                &ids_only,
                ("", expected_ids),
                (id, None),
                (json!({"type": "stop"}), None),
                counts,
            );
        }

        for (text, want_reason, completion) in [
            ("ab", json!({"type": "length", "length": 2}), 2),
            ("boom", json!("error"), 1),
            ("cut", json!("abort"), 1),
        ] {
            let resp = post(json!({"text": "hello world"})).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let body = json_of(resp).await;
            let id = body["meta_info"]["id"].as_str().expect("id");
            assert_scripted_generate_frame(
                &body,
                (text, &[]),
                (id, None),
                (want_reason, None),
                (2, completion, 0),
            );
        }

        enqueue(&[
            json!({
                "output_ids": [10],
                "output_text": "one",
                "cached_tokens": 1,
                "matched_stop": "\n",
            }),
            json!({
                "output_ids": [20, 21],
                "output_text": ["two", " more"],
                "finish_reason": "length",
                "prompt_tokens": 5,
            }),
        ]);
        let two =
            json_of(post(json!({"text": "pick two", "sampling_params": {"n": 2}})).await).await;
        let items = two.as_array().expect("array of two choices");
        assert_eq!(items.len(), 2, "{two}");
        let id = items[0]["meta_info"]["id"].as_str().expect("id");
        assert_scripted_generate_frame(
            &items[0],
            ("one", &[10]),
            (id, None),
            (json!({"type": "stop"}), Some(json!("\n"))),
            (2, 1, 1),
        );
        assert_scripted_generate_frame(
            &items[1],
            ("two more", &[20, 21]),
            (id, None),
            (json!({"type": "length", "length": 2}), None),
            (5, 2, 0),
        );
    }

    #[tokio::test]
    async fn scripted_generate_stream_matches_native_shape() {
        let name = "http:scripted-generate-stream";
        let state = state_of(None, None, name);
        let enqueue = |specs: &[Value]| {
            let answers = specs
                .iter()
                .map(|s| Answer::parse(s).expect("scripted answer"))
                .collect();
            script::enqueue(name, answers).expect("known worker");
        };
        let post = |body: Value| {
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };

        enqueue(&[json!({
            "output_ids": [20, 21, 22],
            "output_text": ["Hello", " world", "!"],
            "chunk_tokens": 2,
            "finish_reason": "stop",
            "matched_stop": "\n",
            "cached_tokens": 1,
            "logprobs": [-0.1, -0.2, -0.3],
        })]);
        let chunks = sse_chunks(
            &text_of(
                post(json!({
                    "text": "hello world",
                    "stream": true,
                    "stream_options": {"include_usage": true},
                    "logprobs": true,
                    "return_logprob": true,
                }))
                .await,
            )
            .await,
        );
        assert_eq!(
            chunks.len(),
            3,
            "2 text frames + finish, no usage: {chunks:?}"
        );
        let id = chunks[0]["meta_info"]["id"].as_str().expect("id");
        assert!(!id.is_empty());
        assert_scripted_generate_frame_with_input_logprobs(
            &chunks[0],
            ("Hello world", &[20, 21]),
            (id, None),
            (Value::Null, None),
            (2, 2, 1),
            json!([]),
        );
        assert_scripted_generate_frame_with_input_logprobs(
            &chunks[1],
            ("Hello world!", &[22]),
            (id, None),
            (Value::Null, None),
            (2, 3, 1),
            json!([]),
        );
        assert_scripted_generate_frame_with_input_logprobs(
            &chunks[2],
            ("Hello world!", &[]),
            (id, None),
            (json!({"type": "stop"}), Some(json!("\n"))),
            (2, 3, 1),
            json!([]),
        );

        enqueue(&[
            json!({"output_text": ["a", "b"]}),
            json!({"output_ids": [1, 2, 3], "output_text": "hello world"}),
            json!({"output_ids": [30, 31, 32]}),
            json!({"output_ids": [30, 31, 32], "completion_tokens": 5}),
            json!({"output_text": ["a", "b"], "finish_reason": "length"}),
            json!({"output_text": "boom", "finish_reason": "error"}),
        ]);
        let text_only =
            sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
        assert_eq!(text_only.len(), 3, "{text_only:?}");
        let tid = text_only[0]["meta_info"]["id"].as_str().expect("id");
        assert_scripted_generate_frame(
            &text_only[0],
            ("a", &[]),
            (tid, None),
            (Value::Null, None),
            (1, 1, 0),
        );
        assert_scripted_generate_frame(
            &text_only[1],
            ("ab", &[]),
            (tid, None),
            (Value::Null, None),
            (1, 2, 0),
        );
        assert_scripted_generate_frame(
            &text_only[2],
            ("ab", &[]),
            (tid, None),
            (json!({"type": "stop"}), None),
            (1, 2, 0),
        );

        let whole_str =
            sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
        assert_eq!(whole_str.len(), 2, "{whole_str:?}");
        let wid = whole_str[0]["meta_info"]["id"].as_str().expect("id");
        assert_scripted_generate_frame(
            &whole_str[0],
            ("hello world", &[]),
            (wid, None),
            (Value::Null, None),
            (1, 1, 0),
        );
        assert_scripted_generate_frame(
            &whole_str[1],
            ("hello world", &[1, 2, 3]),
            (wid, None),
            (json!({"type": "stop"}), None),
            (1, 3, 0),
        );

        for want_completion in [3u32, 5u32] {
            let ids_only =
                sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
            assert_eq!(
                ids_only.len(),
                1,
                "ids-only emits only the last frame: {ids_only:?}"
            );
            let iid = ids_only[0]["meta_info"]["id"].as_str().expect("id");
            assert_scripted_generate_frame(
                &ids_only[0],
                ("", &[30, 31, 32]),
                (iid, None),
                (json!({"type": "stop"}), None),
                (1, want_completion, 0),
            );
        }

        let len_chunks =
            sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
        assert_eq!(len_chunks.len(), 3, "{len_chunks:?}");
        assert_eq!(
            len_chunks[2]["meta_info"]["finish_reason"],
            json!({"type": "length", "length": 2})
        );

        let err_resp = post(json!({"text": "hi", "stream": true})).await;
        assert_eq!(err_resp.status(), StatusCode::OK);
        let err_chunks = sse_chunks(&text_of(err_resp).await);
        assert_eq!(err_chunks.len(), 2, "{err_chunks:?}");
        assert_eq!(err_chunks[1]["meta_info"]["finish_reason"], json!("error"));

        enqueue(&[
            json!({"output_ids": [10], "output_text": ["one"], "matched_stop": 10}),
            json!({
                "output_ids": [20, 21],
                "output_text": ["two", " more"],
                "finish_reason": "length",
            }),
        ]);
        let two = sse_chunks(
            &text_of(
                post(json!({
                    "text": "pick two",
                    "sampling_params": {"n": 2},
                    "stream": true,
                    "stream_options": {"include_usage": true},
                }))
                .await,
            )
            .await,
        );
        assert_eq!(two.len(), 5, "{two:?}");
        let id0 = two[0]["meta_info"]["id"].as_str().expect("id0");
        let base_id = id0.strip_suffix("-0").expect("choice 0 id suffix");
        let id1 = format!("{base_id}-1");
        assert_scripted_generate_frame(
            &two[0],
            ("one", &[10]),
            (id0, Some(0)),
            (Value::Null, None),
            (2, 1, 0),
        );
        assert_scripted_generate_frame(
            &two[1],
            ("one", &[]),
            (id0, Some(0)),
            (json!({"type": "stop"}), Some(json!(10))),
            (2, 1, 0),
        );
        assert_scripted_generate_frame(
            &two[2],
            ("two", &[20]),
            (&id1, Some(1)),
            (Value::Null, None),
            (2, 1, 0),
        );
        assert_scripted_generate_frame(
            &two[3],
            ("two more", &[21]),
            (&id1, Some(1)),
            (Value::Null, None),
            (2, 2, 0),
        );
        assert_scripted_generate_frame(
            &two[4],
            ("two more", &[]),
            (&id1, Some(1)),
            (json!({"type": "length", "length": 2}), None),
            (2, 2, 0),
        );
    }

    #[tokio::test]
    async fn scripted_generate_stream_delivers_all_output_ids_once_and_clamps_running_count() {
        let name = "http:scripted-generate-stream-ids-and-clamp";
        let state = state_of(None, None, name);
        let post = |body: Value| {
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };
        let collect_ids = |chunks: &[Value]| -> Vec<u64> {
            chunks
                .iter()
                .flat_map(|c| c["output_ids"].as_array().expect("output_ids"))
                .map(|v| v.as_u64().expect("id"))
                .collect()
        };

        let mut mismatched =
            Answer::parse(&json!({"output_text": ["a", "b"]})).expect("two pieces");
        mismatched.answer.output_ids = vec![1, 2, 3];
        script::enqueue(
            name,
            vec![
                Answer::parse(&json!({
                    "output_ids": [10, 11, 12],
                    "output_text": ["a", "b", "c"],
                    "chunk_tokens": 2,
                }))
                .expect("aligned"),
                Answer::parse(&json!({"output_ids": [30, 31, 32]})).expect("ids only"),
                Answer::parse(&json!({"output_ids": [1, 2, 3], "output_text": "hello world"}))
                    .expect("one string"),
                mismatched,
            ],
        )
        .expect("known worker");

        let aligned = sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
        assert_eq!(
            aligned.iter().map(|c| &c["output_ids"]).collect::<Vec<_>>(),
            [&json!([10, 11]), &json!([12]), &json!([])]
        );
        assert_eq!(collect_ids(&aligned), vec![10, 11, 12]);

        let ids_only =
            sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
        assert_eq!(ids_only.len(), 1);
        assert_eq!(ids_only[0]["output_ids"], json!([30, 31, 32]));

        let one_str = sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
        assert_eq!(
            one_str.iter().map(|c| &c["output_ids"]).collect::<Vec<_>>(),
            [&json!([]), &json!([1, 2, 3])]
        );

        let diff_count =
            sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
        assert_eq!(
            diff_count
                .iter()
                .map(|c| &c["output_ids"])
                .collect::<Vec<_>>(),
            [&json!([]), &json!([]), &json!([1, 2, 3])]
        );

        script::enqueue(
            name,
            vec![
                Answer::parse(&json!({"output_ids": [10, 11], "output_text": ["x", "y"]}))
                    .expect("aligned choice"),
                Answer::parse(&json!({"output_ids": [20, 21]})).expect("ids-only choice"),
                Answer::parse(&json!({"output_ids": [30, 31], "output_text": "hi"}))
                    .expect("string choice"),
                Answer::parse(&json!({"output_text": ["a", "b"]})).expect("text-only choice"),
            ],
        )
        .expect("known worker");

        let mixed1 = sse_chunks(
            &text_of(
                post(json!({"text": "hi", "sampling_params": {"n": 2}, "stream": true})).await,
            )
            .await,
        );
        assert_eq!(mixed1.len(), 4, "{mixed1:?}");
        assert_eq!(collect_ids(&mixed1[..3]), vec![10, 11]);
        assert_eq!(mixed1[2]["output_ids"], json!([]));
        assert_eq!(mixed1[3]["output_ids"], json!([20, 21]));
        assert_eq!(mixed1[3]["index"], 1);

        let mixed2 = sse_chunks(
            &text_of(
                post(json!({"text": "hi", "sampling_params": {"n": 2}, "stream": true})).await,
            )
            .await,
        );
        assert_eq!(mixed2.len(), 5, "{mixed2:?}");
        assert_eq!(
            mixed2.iter().map(|c| &c["output_ids"]).collect::<Vec<_>>(),
            [
                &json!([]),
                &json!([30, 31]),
                &json!([]),
                &json!([]),
                &json!([])
            ]
        );

        script::enqueue(
            name,
            vec![
                Answer::parse(&json!({
                    "output_text": ["a", "b", "c"],
                    "completion_tokens": 1,
                }))
                .expect("below"),
                Answer::parse(&json!({
                    "output_text": ["a", "b", "c"],
                    "completion_tokens": 0,
                }))
                .expect("zero"),
                Answer::parse(&json!({
                    "output_text": ["a", "b"],
                    "completion_tokens": 5,
                }))
                .expect("above"),
            ],
        )
        .expect("known worker");

        for expected in [&[1u64, 1, 1, 1][..], &[0, 0, 0, 0], &[1, 2, 5]] {
            let chunks =
                sse_chunks(&text_of(post(json!({"text": "hi", "stream": true})).await).await);
            let counts: Vec<u64> = chunks
                .iter()
                .map(|c| c["meta_info"]["completion_tokens"].as_u64().expect("count"))
                .collect();
            assert_eq!(counts, expected, "{chunks:?}");
        }
    }

    #[tokio::test]
    async fn scripted_generate_paces_by_chunk_tokens_stall_and_delay() {
        let name = "http:scripted-generate-pacing";
        let state = state_of(None, None, name);
        let answers = [
            json!({
                "output_text": ["a", "b", "c", "d", "e"],
                "chunk_tokens": 2,
                "stall_ms": 30,
                "delay_ms": 30,
            }),
            json!({
                "output_text": ["a", "b", "c"],
                "delay_ms": 30,
            }),
        ]
        .iter()
        .map(|s| Answer::parse(s).expect("answer"))
        .collect();
        script::enqueue(name, answers).expect("known worker");

        let started = Instant::now();
        let resp = handle(
            Route::Generate,
            Arc::clone(&state),
            Bytes::from(json!({"text": "pace", "stream": true}).to_string()),
        )
        .await;
        let chunks = sse_chunks(&text_of(resp).await);
        let elapsed = started.elapsed();
        let texts: Vec<&str> = chunks
            .iter()
            .map(|c| c["text"].as_str().expect("text"))
            .collect();
        let counts: Vec<u64> = chunks
            .iter()
            .map(|c| c["meta_info"]["completion_tokens"].as_u64().expect("count"))
            .collect();
        assert_eq!(texts, ["ab", "abcd", "abcde", "abcde"]);
        assert_eq!(counts, [2, 4, 5, 5]);
        assert!(
            elapsed >= Duration::from_millis(90),
            "30 ms stall + two 30 ms delays, took {elapsed:?}"
        );

        let started = Instant::now();
        let plain = json_of(
            handle(
                Route::Generate,
                state,
                Bytes::from(json!({"text": "pace", "stream": false}).to_string()),
            )
            .await,
        )
        .await;
        let elapsed = started.elapsed();
        assert_eq!(plain["text"], "abc", "{plain}");
        assert!(
            elapsed >= Duration::from_millis(60),
            "two 30 ms delays, took {elapsed:?}"
        );
        assert!(
            plain["meta_info"]["e2e_latency"]
                .as_f64()
                .is_some_and(|v| v >= 0.06),
            "{plain}"
        );

        let mut huge =
            Answer::parse(&json!({"output_text": ["a", "b", "c"]})).expect("three pieces");
        huge.answer.delay = Duration::MAX;
        assert_eq!(answer_pauses(Duration::MAX, 3), Duration::MAX);
        assert_eq!(
            buffered_pauses(std::slice::from_ref(&huge.answer)),
            Duration::MAX
        );
        let msg = MessageAnswer::scripted(&huge.answer, 1);
        assert!(
            tokio::time::timeout(Duration::from_millis(5), msg.response("m", false))
                .await
                .is_err(),
            "overflowing /v1/messages pause saturates and sleeps instead of panicking"
        );
    }

    #[tokio::test]
    async fn scripted_chat_and_completions_keep_their_shapes_beside_generate() {
        let name = "http:scripted-route-shapes";
        let state = state_of(None, None, name);
        let spec = json!({
            "output_ids": [20, 21],
            "output_text": ["Hello", " world"],
            "finish_reason": "stop",
            "matched_stop": "\n",
            "cached_tokens": 1,
            "logprobs": [-0.5, -1.0],
        });
        let queue = (0..6)
            .map(|_| Answer::parse(&spec).expect("answer"))
            .collect();
        script::enqueue(name, queue).expect("known worker");
        let model = state.cfg.model_id.clone();
        let usage = json!({
            "prompt_tokens": 2,
            "completion_tokens": 2,
            "total_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 1},
        });
        let post =
            |route, body: Value| handle(route, Arc::clone(&state), Bytes::from(body.to_string()));

        let chat_req = |stream| {
            json!({
                "model": model,
                "messages": [{"role": "user", "content": "hi there"}],
                "stream": stream,
                "logprobs": true,
                "stream_options": {"include_usage": true},
            })
        };
        let before = now_unix_secs();
        let chat = json_of(post(Route::Chat, chat_req(false)).await).await;
        let chat_created = assert_created_in(&chat, before, now_unix_secs());
        assert_eq!(
            chat,
            json!({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": chat_created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello world"},
                    "finish_reason": "stop",
                    "matched_stop": "\n",
                    "logprobs": {"content": [
                        {"token": "Hello", "logprob": -0.5, "bytes": null, "top_logprobs": []},
                        {"token": " world", "logprob": -1.0, "bytes": null, "top_logprobs": []},
                    ]},
                }],
                "usage": usage,
            })
        );
        let before = now_unix_secs();
        let chat_stream = sse_chunks(&text_of(post(Route::Chat, chat_req(true)).await).await);
        let chat_stream_created = assert_stream_created_in(&chat_stream, before, now_unix_secs());
        assert_eq!(
            chat_stream,
            vec![
                json!({
                    "id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": chat_stream_created, "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null}],
                }),
                json!({
                    "id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": chat_stream_created, "model": model,
                    "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": null,
                                 "logprobs": {"content": [{"token": "Hello", "logprob": -0.5, "bytes": null, "top_logprobs": []}]}}],
                }),
                json!({
                    "id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": chat_stream_created, "model": model,
                    "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": null,
                                 "logprobs": {"content": [{"token": " world", "logprob": -1.0, "bytes": null, "top_logprobs": []}]}}],
                }),
                json!({
                    "id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": chat_stream_created, "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop", "matched_stop": "\n"}],
                }),
                json!({
                    "id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": chat_stream_created, "model": model,
                    "choices": [], "usage": usage,
                }),
            ]
        );

        let cmpl_req = |stream| {
            json!({
                "model": model,
                "prompt": "hi there",
                "stream": stream,
                "logprobs": 1,
                "stream_options": {"include_usage": true},
            })
        };
        let before = now_unix_secs();
        let cmpl = json_of(post(Route::Completions, cmpl_req(false)).await).await;
        let cmpl_created = assert_created_in(&cmpl, before, now_unix_secs());
        assert_eq!(
            cmpl,
            json!({
                "id": "cmpl-mock",
                "object": "text_completion",
                "created": cmpl_created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": "Hello world",
                    "finish_reason": "stop",
                    "matched_stop": "\n",
                    "logprobs": {
                        "tokens": ["Hello", " world"],
                        "token_logprobs": [-0.5, -1.0],
                        "top_logprobs": [{"Hello": -0.5}, {" world": -1.0}],
                        "text_offset": [],
                    },
                }],
                "usage": usage,
            })
        );
        let before = now_unix_secs();
        let cmpl_stream =
            sse_chunks(&text_of(post(Route::Completions, cmpl_req(true)).await).await);
        let cmpl_stream_created = assert_stream_created_in(&cmpl_stream, before, now_unix_secs());
        assert_eq!(
            cmpl_stream,
            vec![
                json!({
                    "id": "cmpl-mock", "object": "text_completion", "created": cmpl_stream_created, "model": model,
                    "choices": [{"index": 0, "text": "Hello", "finish_reason": null,
                                 "logprobs": {"tokens": ["Hello"], "token_logprobs": [-0.5],
                                              "top_logprobs": [{"Hello": -0.5}], "text_offset": []}}],
                }),
                json!({
                    "id": "cmpl-mock", "object": "text_completion", "created": cmpl_stream_created, "model": model,
                    "choices": [{"index": 0, "text": " world", "finish_reason": null,
                                 "logprobs": {"tokens": [" world"], "token_logprobs": [-1.0],
                                              "top_logprobs": [{" world": -1.0}], "text_offset": []}}],
                }),
                json!({
                    "id": "cmpl-mock", "object": "text_completion", "created": cmpl_stream_created, "model": model,
                    "choices": [{"index": 0, "text": "", "finish_reason": "stop", "matched_stop": "\n"}],
                }),
                json!({
                    "id": "cmpl-mock", "object": "text_completion", "created": cmpl_stream_created, "model": model,
                    "choices": [], "usage": usage,
                }),
            ]
        );

        let gen_req = |stream| {
            json!({
                "text": "hi there",
                "stream": stream,
                "logprobs": true,
                "return_logprob": true,
                "stream_options": {"include_usage": true},
            })
        };
        let gen = json_of(post(Route::Generate, gen_req(false)).await).await;
        let gid = gen["meta_info"]["id"].as_str().expect("id");
        assert_scripted_generate_frame_with_input_logprobs(
            &gen,
            ("Hello world", &[20, 21]),
            (gid, None),
            (json!({"type": "stop"}), Some(json!("\n"))),
            (2, 2, 1),
            json!([]),
        );
        let gen_stream = sse_chunks(&text_of(post(Route::Generate, gen_req(true)).await).await);
        assert_eq!(gen_stream.len(), 3, "{gen_stream:?}");
        let gsid = gen_stream[0]["meta_info"]["id"].as_str().expect("id");
        assert_scripted_generate_frame_with_input_logprobs(
            &gen_stream[0],
            ("Hello", &[20]),
            (gsid, None),
            (Value::Null, None),
            (2, 1, 1),
            json!([]),
        );
        assert_scripted_generate_frame_with_input_logprobs(
            &gen_stream[1],
            ("Hello world", &[21]),
            (gsid, None),
            (Value::Null, None),
            (2, 2, 1),
            json!([]),
        );
        assert_scripted_generate_frame_with_input_logprobs(
            &gen_stream[2],
            ("Hello world", &[]),
            (gsid, None),
            (json!({"type": "stop"}), Some(json!("\n"))),
            (2, 2, 1),
            json!([]),
        );
    }

    #[tokio::test]
    async fn realistic_generate_reports_cached_tokens() {
        let state = realistic_state("http:realistic-generate-cache", 3);
        let prompt = (0..32)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let post = |stream: bool| {
            let req = Bytes::from(json!({"text": prompt, "stream": stream}).to_string());
            handle(Route::Generate, Arc::clone(&state), req)
        };
        let cold = sse_chunks(&text_of(post(true).await).await);
        let warm = sse_chunks(&text_of(post(true).await).await);
        let plain = json_of(post(false).await).await;
        assert!(cold.iter().all(|c| c["meta_info"]["cached_tokens"] == 0));
        assert!(warm.iter().all(|c| c["meta_info"]["cached_tokens"] == 16));
        assert_eq!(plain["meta_info"]["cached_tokens"], 16, "{plain}");
        for (frame, cached) in [(&cold[3], 0), (&warm[3], 16), (&plain, 16)] {
            assert_recorded(frame["meta_info"]["id"].as_str().unwrap(), 32, cached);
        }
    }

    #[tokio::test]
    async fn realistic_generate_reads_input_ids_and_keys_cache() {
        let state = realistic_state("http:realistic-generate-input-ids", 3);
        let post = |body: Value| {
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };

        for batch in [json!([[1, 2], [3, 4]]), json!([[1, 2, 3]])] {
            for with_text in [false, true] {
                for stream in [false, true] {
                    let mut body = json!({"input_ids": batch, "stream": stream});
                    if with_text {
                        body["text"] = json!("alpha beta");
                    }
                    let resp = post(body).await;
                    assert_eq!(resp.status(), StatusCode::PRECONDITION_FAILED);
                    let why = text_of(resp).await;
                    assert!(why.contains("batch") && why.contains("flat list"), "{why}");
                }
            }
        }
        assert_eq!(
            state.ops.status()["peak_in_flight"],
            0,
            "refused batches are never admitted"
        );
        let records = engine::records_since(0, 100_000)
            .into_iter()
            .filter(|r| r.worker == "http:realistic-generate-input-ids")
            .count();
        assert_eq!(records, 0, "refused batches leave no engine record");

        let plain = json_of(post(json!({"input_ids": [1, 2, 3], "stream": false})).await).await;
        assert_eq!(plain["meta_info"]["prompt_tokens"], 3, "{plain}");
        assert_recorded(plain["meta_info"]["id"].as_str().unwrap(), 3, 0);

        let chunks =
            sse_chunks(&text_of(post(json!({"input_ids": [1, 2, 3], "stream": true})).await).await);
        assert_eq!(chunks.len(), 4, "{chunks:?}");
        assert!(chunks.iter().all(|c| c["meta_info"]["prompt_tokens"] == 3));
        assert_recorded(chunks[3]["meta_info"]["id"].as_str().unwrap(), 3, 0);

        let both =
            json_of(post(json!({"text": "one two three four five", "input_ids": [1, 2, 3]})).await)
                .await;
        assert_eq!(both["meta_info"]["prompt_tokens"], 3, "{both}");

        for bad in [
            json!([]),
            json!([1, -2, 3]),
            json!([1, "2"]),
            json!([1, 2.5]),
            json!([1, u64::from(u32::MAX) + 1]),
        ] {
            let with_text =
                json_of(post(json!({"text": "alpha beta", "input_ids": bad})).await).await;
            let bare = json_of(post(json!({"input_ids": bad})).await).await;
            assert_eq!(with_text["meta_info"]["prompt_tokens"], 2, "bad={bad}");
            assert_eq!(bare["meta_info"]["prompt_tokens"], 0, "bad={bad}");
        }

        let ids: Vec<u32> = (10..42).collect();
        let cold = json_of(post(json!({"input_ids": ids})).await).await;
        let warm = json_of(post(json!({"input_ids": ids})).await).await;
        assert_eq!(
            (
                &cold["meta_info"]["cached_tokens"],
                &warm["meta_info"]["cached_tokens"]
            ),
            (&json!(0), &json!(16))
        );
        assert_recorded(warm["meta_info"]["id"].as_str().unwrap(), 32, 16);
    }

    #[tokio::test]
    async fn scripted_generate_reads_input_ids_and_refuses_batches() {
        let name = "http:scripted-generate-input-ids";
        let state = state_of(None, None, name);
        let post = |body: Value| {
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };
        script::enqueue(
            name,
            vec![Answer::parse(&json!({"output_text": "queued"})).expect("answer")],
        )
        .expect("known worker");

        for batch in [json!([[1, 2], [3, 4]]), json!([[1, 2, 3]])] {
            for with_text in [false, true] {
                for stream in [false, true] {
                    let mut body = json!({"input_ids": batch, "stream": stream});
                    if with_text {
                        body["text"] = json!("alpha beta");
                    }
                    let resp = post(body).await;
                    assert_eq!(resp.status(), StatusCode::PRECONDITION_FAILED);
                    let why = text_of(resp).await;
                    assert!(why.contains("batch") && why.contains("flat list"), "{why}");
                }
            }
        }
        assert_eq!(state.ops.status()["peak_in_flight"], 0);
        let status = script::status(name).expect("known worker");
        assert_eq!(
            (&status["queued"], &status["hits"], &status["misses"]),
            (&json!(1), &json!(0), &json!(0)),
            "refused batches take nothing from the script: {status}"
        );

        script::clear(name);
        let keyed_ids = [7101u32, 7102, 7103];
        script::enqueue(
            name,
            vec![
                Answer::parse(&json!({
                    "input_ids": keyed_ids,
                    "output_ids": [81, 82],
                    "output_text": ["by", " ids"],
                }))
                .expect("ids answer"),
                Answer::parse(&json!({
                    "input_ids": synth_token_ids("unique fallback prompt"),
                    "output_text": "by text",
                }))
                .expect("text answer"),
            ],
        )
        .expect("known worker");

        let plain = json_of(post(json!({"input_ids": keyed_ids, "stream": false})).await).await;
        assert_eq!(plain["text"], "by ids", "{plain}");
        assert_eq!(plain["meta_info"]["prompt_tokens"], 3, "{plain}");

        let chunks =
            sse_chunks(&text_of(post(json!({"input_ids": keyed_ids, "stream": true})).await).await);
        assert_eq!(chunks.len(), 3, "{chunks:?}");
        assert!(chunks.iter().all(|c| c["meta_info"]["prompt_tokens"] == 3));
        assert_eq!(chunks[2]["text"], "by ids");

        let both =
            json_of(post(json!({"text": "one two three four five", "input_ids": keyed_ids})).await)
                .await;
        assert_eq!(both["text"], "by ids", "{both}");
        assert_eq!(both["meta_info"]["prompt_tokens"], 3, "{both}");

        for bad in [
            json!([]),
            json!([1, -2, 3]),
            json!([1, "2"]),
            json!([1, 2.5]),
            json!([1, u64::from(u32::MAX) + 1]),
        ] {
            let body =
                json_of(post(json!({"text": "unique fallback prompt", "input_ids": bad})).await)
                    .await;
            assert_eq!(body["text"], "by text", "bad={bad}: {body}");
            assert_eq!(body["meta_info"]["prompt_tokens"], 3, "bad={bad}: {body}");
        }
    }

    #[tokio::test]
    async fn scripted_false_reading_skips_store_even_after_enqueue() {
        let name = "http:scripted-false-reading";
        let state = state_of(None, None, name);
        script::enqueue(
            name,
            vec![Answer::parse(&json!({"output_text": "queued"})).expect("answer")],
        )
        .expect("known worker");
        let call = |route: Route, body: Value| {
            let state = Arc::clone(&state);
            async move {
                let mut input = incoming(
                    &state,
                    body,
                    matches!(route, Route::Chat | Route::Completions),
                )
                .expect("incoming");
                input.script_active = false;
                let mut guard = RequestGuard {
                    _drain: InFlight::enter(),
                    state: Arc::clone(&state),
                    abort_id: None,
                    engine_abort: None,
                    engine_error_fired: None,
                    admitted: false,
                };
                completion_response(route, state, input, &mut guard, Instant::now(), 0).await
            }
        };

        let gen_batch = call(Route::Generate, json!({"input_ids": [[1, 2], [3, 4]]})).await;
        assert_eq!(gen_batch.status(), StatusCode::OK);
        assert_eq!(json_of(gen_batch).await["text"], "mock");

        let gen_plain = call(Route::Generate, json!({"text": "hi"})).await;
        assert_eq!(gen_plain.status(), StatusCode::OK);
        assert_eq!(json_of(gen_plain).await["text"], "mock");

        let chat = call(
            Route::Chat,
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(chat.status(), StatusCode::OK);
        assert_eq!(
            json_of(chat).await["choices"][0]["message"]["content"],
            "mock"
        );

        let cmpl = call(Route::Completions, json!({"prompt": "hi"})).await;
        assert_eq!(cmpl.status(), StatusCode::OK);
        assert_eq!(json_of(cmpl).await["choices"][0]["text"], "mock");

        let mut msg_in = incoming(
            &state,
            json!({"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]}),
            false,
        )
        .expect("incoming");
        msg_in.script_active = false;
        let mut guard = RequestGuard {
            _drain: InFlight::enter(),
            state: Arc::clone(&state),
            abort_id: None,
            engine_abort: None,
            engine_error_fired: None,
            admitted: false,
        };
        let msg = super::handle_messages(Arc::clone(&state), msg_in, &mut guard).await;
        assert_eq!(msg.status(), StatusCode::OK);
        assert_eq!(json_of(msg).await["content"][0]["text"], "mock");

        let status = script::status(name).expect("known worker");
        assert_eq!(
            (&status["queued"], &status["hits"], &status["misses"]),
            (&json!(1), &json!(0), &json!(0)),
            "a false reading touches nothing in the store: {status}"
        );
    }

    #[tokio::test]
    async fn realistic_generate_refuses_batch_ahead_of_pending_script() {
        let name = "http:realistic-generate-batch-ahead-of-script";
        let state = realistic_state(name, 3);
        script::enqueue(
            name,
            vec![Answer::parse(&json!({"output_text": "queued"})).expect("answer")],
        )
        .expect("known worker");
        let post = |body: Value| {
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };

        for stream in [false, true] {
            let resp = post(json!({"input_ids": [[1, 2], [3, 4]], "stream": stream})).await;
            assert_eq!(resp.status(), StatusCode::PRECONDITION_FAILED);
            let why = text_of(resp).await;
            assert!(why.contains("batch") && why.contains("flat list"), "{why}");
        }
        assert_eq!(state.ops.status()["peak_in_flight"], 0);
        let status = script::status(name).expect("known worker");
        assert_eq!(
            (&status["queued"], &status["hits"], &status["misses"]),
            (&json!(1), &json!(0), &json!(0)),
            "realistic batch refusal leaves pending script untouched: {status}"
        );
        let records = engine::records_since(0, 100_000)
            .into_iter()
            .filter(|r| r.worker == name)
            .count();
        assert_eq!(records, 0);

        let hit = json_of(post(json!({"text": "go"})).await).await;
        assert_eq!(hit["text"], "queued", "{hit}");
    }

    #[tokio::test]
    async fn realistic_generate_output_ids_stay_within_local_tokenizer_vocab() {
        let dir = tempfile::tempdir().expect("temp dir");
        let vocab: String = (0..300)
            .map(|id| format!(r#""w{id}":{id}"#))
            .collect::<Vec<_>>()
            .join(",");
        let special = r#"{"id":300,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#;
        let tok = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{special}],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{vocab}}},"unk_token":"w0"}}}}"#
        );
        std::fs::write(dir.path().join("tokenizer.json"), tok).expect("write tokenizer");

        let name = "http:realistic-generate-vocab";
        script::register(name);
        let cfg = Arc::new(Config {
            realistic: true,
            tokenizer_path: dir.path().display().to_string(),
            output_tokens: 48,
            engine: engine::EngineParams {
                timing: engine::TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                ..engine::EngineParams::default()
            },
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), name, None);
        state.engine = Some(Engine::spawn_named(
            cfg.engine_for(name),
            name.to_string(),
            true,
        ));
        let state = Arc::new(state);

        let req =
            |stream| Bytes::from(json!({"text": "hello world", "stream": stream}).to_string());
        let plain = json_of(handle(Route::Generate, Arc::clone(&state), req(false)).await).await;
        let ids = plain["output_ids"].as_array().expect("output_ids");
        assert!(
            ids.len() == 48
                && ids
                    .iter()
                    .all(|v| v.as_u64().is_some_and(|id| (100..300).contains(&id)))
        );

        let chunks = sse_chunks(&text_of(handle(Route::Generate, state, req(true)).await).await);
        assert_eq!(chunks.len(), 49);
        let stream_ids: Vec<u64> = chunks[..48]
            .iter()
            .flat_map(|c| c["output_ids"].as_array().unwrap())
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert!(stream_ids.len() == 48 && stream_ids.iter().all(|id| (100..300).contains(id)));
    }

    #[tokio::test]
    async fn realistic_chat_and_messages_routes_agree_on_the_finish_reason() {
        let state = realistic_state("http:realistic-chat-messages-finish", 8);
        let request = |stream: bool| {
            Bytes::from(
                json!({
                    "model": "m",
                    "max_tokens": 2,
                    "messages": [{"role": "user", "content": "hello world"}],
                    "stream": stream,
                })
                .to_string(),
            )
        };

        let chat = json_of(handle(Route::Chat, Arc::clone(&state), request(false)).await).await;
        let msg = json_of(handle_messages(Arc::clone(&state), request(false)).await).await;
        let chat_reason = chat["choices"][0]["finish_reason"]
            .as_str()
            .expect("chat finish_reason");
        assert_eq!(chat_reason, "length", "{chat}");
        assert_eq!(msg["stop_reason"], stop_reason(chat_reason, false), "{msg}");

        let chat_chunks = sse_chunks(
            &text_of(handle(Route::Chat, Arc::clone(&state), request(true)).await).await,
        );
        let chat_stream_reason = chat_chunks
            .last()
            .and_then(|chunk| chunk["choices"][0]["finish_reason"].as_str())
            .expect("streamed chat finish_reason");
        let msg_frames = text_of(handle_messages(state, request(true)).await).await;
        let delta: Value = msg_frames
            .split("event: message_delta\n")
            .nth(1)
            .and_then(|rest| rest.lines().next())
            .and_then(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).expect("delta json"))
            .expect("a message_delta frame");
        assert_eq!(chat_stream_reason, "length", "{chat_chunks:?}");
        assert_eq!(
            delta["delta"]["stop_reason"],
            stop_reason(chat_stream_reason, false),
            "{msg_frames}"
        );
    }

    async fn post_json(state: &Arc<AppState>, route: Route, body: &Value) -> Value {
        json_of(handle(route, Arc::clone(state), Bytes::from(body.to_string())).await).await
    }

    async fn post_sse(state: &Arc<AppState>, route: Route, body: &Value) -> Vec<Value> {
        sse_chunks(
            &text_of(handle(route, Arc::clone(state), Bytes::from(body.to_string())).await).await,
        )
    }

    fn joined_delta(chunks: &[Value], ptr: &str) -> String {
        chunks
            .iter()
            .filter_map(|chunk| chunk.pointer(ptr).and_then(Value::as_str))
            .collect()
    }

    fn messages_sse_events(body: &str) -> Vec<Value> {
        let events: Vec<Value> = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).expect("messages event json"))
            .collect();
        assert_eq!(
            events.last().and_then(|ev| ev["type"].as_str()),
            Some("message_stop"),
            "{body}"
        );
        events
    }

    fn joined_messages_delta(events: &[Value]) -> String {
        events
            .iter()
            .filter(|ev| ev["type"] == "content_block_delta")
            .filter_map(|ev| ev.pointer("/delta/text").and_then(Value::as_str))
            .collect()
    }

    #[tokio::test]
    async fn realistic_whole_answer_text_matches_stream_across_routes_and_lengths() {
        let check = |state: Arc<AppState>, limit: Option<u32>, expected: usize| async move {
            let want = "x".repeat(expected);
            let mut chat = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hello world"}],
                "stream": false,
                "stream_options": {"include_usage": true},
            });
            let mut cmpl = json!({
                "model": "m",
                "prompt": "hello world",
                "stream": false,
                "stream_options": {"include_usage": true},
            });
            let mut msg = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hello world"}],
                "stream": false,
            });
            if let Some(n) = limit {
                chat["max_tokens"] = json!(n);
                cmpl["max_tokens"] = json!(n);
                msg["max_tokens"] = json!(n);
            }

            let whole_chat = post_json(&state, Route::Chat, &chat).await;
            chat["stream"] = json!(true);
            let chat_chunks = post_sse(&state, Route::Chat, &chat).await;
            let chat_text = whole_chat["choices"][0]["message"]["content"]
                .as_str()
                .expect("chat content");
            assert_eq!(
                chat_text,
                joined_delta(&chat_chunks, "/choices/0/delta/content"),
                "{whole_chat}"
            );
            assert_eq!(chat_text, want, "{whole_chat}");
            assert_eq!(
                whole_chat["usage"]["completion_tokens"], expected,
                "{whole_chat}"
            );
            assert_eq!(
                chat_chunks.last().expect("usage")["usage"]["completion_tokens"],
                expected
            );

            let whole_cmpl = post_json(&state, Route::Completions, &cmpl).await;
            cmpl["stream"] = json!(true);
            let cmpl_chunks = post_sse(&state, Route::Completions, &cmpl).await;
            let cmpl_text = whole_cmpl["choices"][0]["text"]
                .as_str()
                .expect("completions text");
            assert_eq!(
                cmpl_text,
                joined_delta(&cmpl_chunks, "/choices/0/text"),
                "{whole_cmpl}"
            );
            assert_eq!(cmpl_text, want, "{whole_cmpl}");
            assert_eq!(
                whole_cmpl["usage"]["completion_tokens"], expected,
                "{whole_cmpl}"
            );
            assert_eq!(
                cmpl_chunks.last().expect("usage")["usage"]["completion_tokens"],
                expected
            );

            let whole_msg =
                json_of(handle_messages(Arc::clone(&state), Bytes::from(msg.to_string())).await)
                    .await;
            msg["stream"] = json!(true);
            let msg_events = messages_sse_events(
                &text_of(handle_messages(state, Bytes::from(msg.to_string())).await).await,
            );
            let msg_text = whole_msg["content"][0]["text"]
                .as_str()
                .expect("messages text");
            assert_eq!(msg_text, joined_messages_delta(&msg_events), "{whole_msg}");
            assert_eq!(msg_text, want, "{whole_msg}");
            assert_eq!(whole_msg["usage"]["output_tokens"], expected, "{whole_msg}");
            let delta = msg_events
                .iter()
                .find(|ev| ev["type"] == "message_delta")
                .expect("message_delta");
            assert_eq!(delta["usage"]["output_tokens"], expected, "{msg_events:?}");
        };

        for output_tokens in [1u32, 3, 25] {
            let state = realistic_state(
                &format!("http:realistic-whole-text-{output_tokens}"),
                output_tokens,
            );
            check(state, None, output_tokens as usize).await;
        }
        let limited = realistic_state("http:realistic-whole-text-limited", 25);
        check(Arc::clone(&limited), Some(5), 5).await;

        let mut req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello world"}],
            "max_completion_tokens": 4,
            "stream": false,
        });
        let whole = post_json(&limited, Route::Chat, &req).await;
        req["stream"] = json!(true);
        let chunks = post_sse(&limited, Route::Chat, &req).await;
        assert_eq!(whole["choices"][0]["message"]["content"], "xxxx");
        assert_eq!(joined_delta(&chunks, "/choices/0/delta/content"), "xxxx");
        assert_eq!(whole["usage"]["completion_tokens"], 4);
    }

    #[tokio::test]
    async fn realistic_whole_answer_text_zero_output_tokens_is_empty_with_same_shape() {
        let state = realistic_state("http:realistic-zero-tokens-text", 5);
        let zero_chat_state = realistic_state("http:realistic-zero-tokens-chat", 0);

        let mut chat_req = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello world"}],
            "stream": false,
        });
        let chat = post_json(&zero_chat_state, Route::Chat, &chat_req).await;
        let mut msg_req = chat_req.clone();
        msg_req["max_tokens"] = json!(0);
        let msg =
            json_of(handle_messages(Arc::clone(&state), Bytes::from(msg_req.to_string())).await)
                .await;
        chat_req["stream"] = json!(true);
        let chat_chunks = post_sse(&zero_chat_state, Route::Chat, &chat_req).await;
        msg_req["stream"] = json!(true);
        let msg_stream =
            handle_messages(Arc::clone(&state), Bytes::from(msg_req.to_string())).await;
        assert_eq!(msg_stream.status(), StatusCode::OK);
        let msg_events = messages_sse_events(&text_of(msg_stream).await);
        assert_eq!(chat["object"], "chat.completion", "{chat}");
        assert_eq!(
            chat["choices"],
            json!([{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}]),
            "{chat}"
        );
        assert_eq!(chat["usage"]["completion_tokens"], 0, "{chat}");
        assert_eq!(joined_delta(&chat_chunks, "/choices/0/delta/content"), "");

        assert_eq!(msg["type"], "message", "{msg}");
        assert_eq!(msg["role"], "assistant", "{msg}");
        assert_eq!(
            msg["content"],
            json!([{"type": "text", "text": ""}]),
            "{msg}"
        );
        assert_eq!(msg["stop_reason"], "max_tokens", "{msg}");
        assert_eq!(msg["usage"]["output_tokens"], 0, "{msg}");
        let msg_delta = msg_events
            .iter()
            .find(|ev| ev["type"] == "message_delta")
            .expect("message_delta");
        assert_eq!(msg_delta["usage"]["output_tokens"], 0, "{msg_events:?}");
        assert_eq!(
            msg_delta["delta"]["stop_reason"], "max_tokens",
            "{msg_events:?}"
        );
        assert_eq!(joined_messages_delta(&msg_events), "");

        let mut cmpl_req = json!({
            "model": "m",
            "prompt": "hello world",
            "stream": false,
        });
        let cmpl = post_json(&zero_chat_state, Route::Completions, &cmpl_req).await;
        cmpl_req["stream"] = json!(true);
        let cmpl_chunks = post_sse(&zero_chat_state, Route::Completions, &cmpl_req).await;
        assert_eq!(cmpl["object"], "text_completion", "{cmpl}");
        assert_eq!(
            cmpl["choices"],
            json!([{"index": 0, "text": "", "finish_reason": "length"}]),
            "{cmpl}"
        );
        assert_eq!(cmpl["usage"]["completion_tokens"], 0, "{cmpl}");
        assert_eq!(joined_delta(&cmpl_chunks, "/choices/0/text"), "");

        let mut gen_req = json!({"text": "hello world", "sampling_params": {"max_new_tokens": 0}, "stream": false});
        let gen = post_json(&state, Route::Generate, &gen_req).await;
        gen_req["stream"] = json!(true);
        let gen_chunks = post_sse(&state, Route::Generate, &gen_req).await;
        assert_eq!(gen["text"], "", "{gen}");
        assert_eq!(gen["output_ids"], json!([]), "{gen}");
        assert_eq!(gen["meta_info"]["completion_tokens"], 0, "{gen}");
        assert_eq!(gen_chunks.last().expect("final frame")["text"], "");
    }

    #[tokio::test]
    async fn realistic_whole_answer_text_keeps_single_choice_canned_scripted_and_generate() {
        let realistic = realistic_state("http:realistic-n-and-scripted", 3);
        let chat_hi = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let cmpl_hi = json!({"model": "m", "prompt": "hi"});

        for (endpoint, route, mut body) in [
            (
                Endpoint::Chat,
                Route::Chat,
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "n": 2, "stream": false}),
            ),
            (
                Endpoint::Completions,
                Route::Completions,
                json!({"model": "m", "prompt": "hi", "n": 2, "stream": false}),
            ),
        ] {
            let whole = post_json(&realistic, route, &body).await;
            body["stream"] = json!(true);
            let chunks = post_sse(&realistic, route, &body).await;
            assert_eq!(
                whole["choices"].as_array().map(Vec::len),
                Some(1),
                "{whole}"
            );
            let (whole_text, stream_text) = match endpoint {
                Endpoint::Chat => (
                    whole["choices"][0]["message"]["content"]
                        .as_str()
                        .expect("content"),
                    joined_delta(&chunks, "/choices/0/delta/content"),
                ),
                Endpoint::Completions => (
                    whole["choices"][0]["text"].as_str().expect("text"),
                    joined_delta(&chunks, "/choices/0/text"),
                ),
            };
            assert_eq!(whole_text, "xxx", "{whole}");
            assert_eq!(whole_text, stream_text, "{whole}");
        }

        let gen = post_json(
            &realistic,
            Route::Generate,
            &json!({"text": "hi", "stream": false}),
        )
        .await;
        assert_eq!(gen["text"], "xxx", "{gen}");

        script::enqueue(
            "http:realistic-n-and-scripted",
            [
                json!({"output_text": "alpha"}),
                json!({"output_text": ["beta", " gamma"]}),
                json!({"output_text": "one"}),
                json!({"output_text": ["two", " three"]}),
                json!({"output_text": "hello world"}),
            ]
            .iter()
            .map(|spec| Answer::parse(spec).expect("answer"))
            .collect(),
        )
        .expect("registered worker");

        let s_chat = post_json(
            &realistic,
            Route::Chat,
            &json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "n": 2}),
        )
        .await;
        assert_eq!(s_chat["choices"].as_array().map(Vec::len), Some(2));
        assert_eq!(s_chat["choices"][0]["message"]["content"], "alpha");
        assert_eq!(s_chat["choices"][1]["message"]["content"], "beta gamma");

        let s_cmpl = post_json(
            &realistic,
            Route::Completions,
            &json!({"model": "m", "prompt": "hi", "n": 2}),
        )
        .await;
        assert_eq!(s_cmpl["choices"].as_array().map(Vec::len), Some(2));
        assert_eq!(s_cmpl["choices"][0]["text"], "one");
        assert_eq!(s_cmpl["choices"][1]["text"], "two three");

        let msg_hi = Bytes::from(
            json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
        );
        let s_msg = json_of(handle_messages(Arc::clone(&realistic), msg_hi.clone()).await).await;
        assert_eq!(s_msg["content"][0]["text"], "hello world");

        let after_chat = post_json(&realistic, Route::Chat, &chat_hi).await;
        assert_eq!(after_chat["choices"][0]["message"]["content"], "xxx");

        let canned = state_of(None, None, "http:canned-unchanged-text");
        assert_eq!(
            post_json(&canned, Route::Chat, &chat_hi).await["choices"][0]["message"]["content"],
            "mock"
        );
        assert_eq!(
            post_json(&canned, Route::Completions, &cmpl_hi).await["choices"][0]["text"],
            "mock"
        );
        assert_eq!(
            json_of(handle_messages(Arc::clone(&canned), msg_hi).await).await["content"][0]["text"],
            "mock"
        );
        assert_eq!(
            post_json(&canned, Route::Generate, &json!({"text": "hi"})).await["text"],
            "mock"
        );
    }

    #[tokio::test]
    async fn realistic_completion_and_frames_forward_an_engine_abort_reason() {
        let aborted = || {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(token()).unwrap();
            tx.send(engine::GenEvent::Done {
                finish_reason: "abort",
                prompt_tokens: 3,
                completion_tokens: 1,
                cached_tokens: 0,
                scheduling: Vec::new(),
            })
            .unwrap();
            rx
        };
        for endpoint in [Endpoint::Chat, Endpoint::Completions] {
            let body = json_of(
                realistic_completion(
                    aborted(),
                    "req-abort".into(),
                    0,
                    "m".into(),
                    3,
                    endpoint,
                    None,
                )
                .await,
            )
            .await;
            assert_eq!(body["choices"][0]["finish_reason"], "abort", "{body}");

            let chunks = sse_chunks(
                &text_of(
                    Sse::new(realistic_frames(
                        aborted(),
                        "req-abort".into(),
                        0,
                        "m".into(),
                        endpoint,
                        false,
                        None,
                    ))
                    .into_response(),
                )
                .await,
            );
            let role_offset = usize::from(matches!(endpoint, Endpoint::Chat));
            assert_eq!(
                chunks.len(),
                role_offset + 2,
                "{role_offset} role + 1 token + abort finish: {chunks:?}"
            );
            assert_eq!(
                chunks[role_offset].pointer("/choices/0/finish_reason"),
                Some(&Value::Null),
                "{chunks:?}"
            );
            assert_eq!(
                chunks[role_offset + 1]["choices"][0]["finish_reason"],
                "abort",
                "{chunks:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_prefill_worker_answers_the_prompt_side_alone_and_leaves_the_script_to_decode() {
        let state = state_of(Some(Role::Prefill), Some(8998), "http:prefill-test");
        let scripted = Answer::parse(&json!({"output_text": "apricot"})).expect("an answer");
        script::enqueue("http:prefill-test", vec![scripted]).expect("a known worker");

        for stream in [false, true] {
            let response = handle(
                Route::Chat,
                Arc::clone(&state),
                disaggregated_chat(Some(7), Some(json!(8998)), stream),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let text = text_of(response).await;
            if stream {
                assert!(
                    text.contains(r#""finish_reason":"stop""#) && text.contains("[DONE]"),
                    "the finish frame and the end: {text}"
                );
                assert!(
                    !text.contains(r#""content":"x""#),
                    "no output on the prompt side: {text}"
                );
            } else {
                let body: Value = serde_json::from_str(&text).expect("json");
                assert_eq!(body["choices"][0]["message"]["content"], "");
                assert_eq!(body["choices"][0]["finish_reason"], "stop");
                assert_eq!(
                    (
                        body["usage"]["prompt_tokens"].as_u64(),
                        body["usage"]["completion_tokens"].as_u64()
                    ),
                    (Some(3), Some(0)),
                    "the prompt's words, no output: {body}"
                );
            }
        }
        let completion = json_of(
            handle(
                Route::Completions,
                Arc::clone(&state),
                Bytes::from(
                    json!({"prompt": "say apricot", "bootstrap_room": 1, "bootstrap_port": 8998})
                        .to_string(),
                ),
            )
            .await,
        )
        .await;
        assert_eq!(completion["object"], "text_completion");
        assert_eq!(completion["choices"][0]["text"], "");
        let status = script::status("http:prefill-test").expect("a known worker");
        assert_eq!(
            (
                status["queued"].as_u64(),
                status["hits"].as_u64(),
                status["misses"].as_u64()
            ),
            (Some(1), Some(0), Some(0)),
            "the scripted answer waits for the decode side, and no miss is counted: {status}"
        );
    }

    #[tokio::test]
    async fn a_prefill_worker_answers_generate_in_the_native_shape_without_changing_openai_routes()
    {
        let state = state_of(Some(Role::Prefill), Some(8998), "http:prefill-gen-shape");
        let scripted = Answer::parse(&json!({"output_text": "apricot"})).expect("an answer");
        script::enqueue("http:prefill-gen-shape", vec![scripted]).expect("a known worker");

        for (prompt_body, expected_prompt) in [
            (
                json!({"text": "say apricot", "bootstrap_room": 7, "bootstrap_port": 8998}),
                2u32,
            ),
            (
                json!({"input_ids": [10, 20, 30], "bootstrap_room": 8, "bootstrap_port": 8998}),
                3u32,
            ),
        ] {
            for stream in [false, true] {
                let mut body = prompt_body.clone();
                body["stream"] = json!(stream);
                let resp = handle(
                    Route::Generate,
                    Arc::clone(&state),
                    Bytes::from(body.to_string()),
                )
                .await;
                assert_eq!(resp.status(), StatusCode::OK);
                let frame = if stream {
                    assert!(
                        resp.headers()
                            .get(CONTENT_TYPE)
                            .and_then(|v| v.to_str().ok())
                            .is_some_and(|v| v.starts_with("text/event-stream")),
                        "streamed /generate prefill must be text/event-stream"
                    );
                    let chunks = sse_chunks(&text_of(resp).await);
                    assert_eq!(chunks.len(), 1, "one frame before [DONE]: {chunks:?}");
                    chunks.into_iter().next().expect("one chunk")
                } else {
                    json_of(resp).await
                };
                assert_eq!(frame["text"], "", "{frame}");
                let id = frame["meta_info"]["id"].as_str().expect("meta_info.id");
                assert!(!id.is_empty(), "{frame}");
                assert_generate_frame(
                    &frame,
                    id,
                    json!({"type": "stop"}),
                    (expected_prompt, 0, 0),
                    Some(0),
                );
            }
        }

        for stream in [false, true] {
            let chat_resp = handle(
                Route::Chat,
                Arc::clone(&state),
                disaggregated_chat(Some(9), Some(json!(8998)), stream),
            )
            .await;
            assert_eq!(chat_resp.status(), StatusCode::OK);
            if stream {
                let chunks = sse_chunks(&text_of(chat_resp).await);
                assert_eq!(chunks.len(), 2, "role + finish: {chunks:?}");
                assert_eq!(chunks[0]["object"], "chat.completion.chunk");
                assert_eq!(
                    chunks[0]["choices"][0],
                    json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null})
                );
                assert_eq!(chunks[1]["object"], "chat.completion.chunk");
                assert_eq!(chunks[1]["choices"][0]["finish_reason"], "stop");
            } else {
                let chat = json_of(chat_resp).await;
                assert_eq!(chat["object"], "chat.completion");
                assert_eq!(chat["choices"][0]["finish_reason"], "stop");
                assert_eq!(chat["usage"]["prompt_tokens"], 3);
                assert_eq!(chat["usage"]["completion_tokens"], 0);
            }

            let cmpl_body = json!({
                "prompt": "say apricot",
                "bootstrap_room": 10,
                "bootstrap_port": 8998,
                "stream": stream,
            });
            let cmpl_resp = handle(
                Route::Completions,
                Arc::clone(&state),
                Bytes::from(cmpl_body.to_string()),
            )
            .await;
            assert_eq!(cmpl_resp.status(), StatusCode::OK);
            if stream {
                let chunks = sse_chunks(&text_of(cmpl_resp).await);
                assert_eq!(chunks.len(), 1);
                assert_eq!(chunks[0]["object"], "text_completion");
                assert_eq!(chunks[0]["choices"][0]["finish_reason"], "stop");
            } else {
                let cmpl = json_of(cmpl_resp).await;
                assert_eq!(cmpl["object"], "text_completion");
                assert_eq!(cmpl["choices"][0]["finish_reason"], "stop");
                assert_eq!(cmpl["usage"]["prompt_tokens"], 2);
                assert_eq!(cmpl["usage"]["completion_tokens"], 0);
            }
        }

        let status = script::status("http:prefill-gen-shape").expect("a known worker");
        assert_eq!(status["queued"], 1);
        assert_eq!(status["hits"], 0);
        assert_eq!(status["misses"], 0);
    }

    #[tokio::test]
    async fn a_realistic_prefill_worker_answers_generate_in_the_native_shape_under_finish_error() {
        let name = "http:prefill-gen-fault";
        let cfg = Arc::new(Config {
            realistic: true,
            role: Some(Role::Prefill),
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), name, Some(8998));
        let engine = Engine::spawn_named(cfg.engine_for(name), name.to_string(), false);
        state.engine = Some(engine.clone());
        let state = Arc::new(state);
        engine
            .fault_fail(Some(engine::RequestFault {
                status: 0,
                stall: Duration::from_millis(30),
                after_tokens: Some(0),
                finish_error: true,
                error: None,
                scope: engine::FaultScope::Requests(2),
            }))
            .expect("armed");

        for stream in [false, true] {
            let body = json!({
                "text": "say apricot",
                "bootstrap_room": 1,
                "bootstrap_port": 8998,
                "stream": stream,
            });
            let resp = handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
            .await;
            assert_eq!(resp.status(), StatusCode::OK);
            let frame = if stream {
                let chunks = sse_chunks(&text_of(resp).await);
                assert_eq!(chunks.len(), 1, "one frame before [DONE]: {chunks:?}");
                chunks.into_iter().next().expect("one chunk")
            } else {
                json_of(resp).await
            };
            assert_eq!(frame["text"], "", "{frame}");
            let id = frame["meta_info"]["id"].as_str().expect("meta_info.id");
            assert!(!id.is_empty(), "{frame}");
            assert!(
                frame["meta_info"]["e2e_latency"]
                    .as_f64()
                    .is_some_and(|v| v >= 0.03),
                "{frame}"
            );
            assert_generate_frame(&frame, id, json!("error"), (2, 0, 0), Some(0));
        }

        let status = engine.fault_status();
        assert_eq!(status.cut_total, 2);
        assert_eq!(status.failed_total, 0);
        assert_eq!(state.ops.status()["aborts"]["count"], 0);
        assert_eq!(state.concurrency.in_flight(), 0);
    }

    #[tokio::test]
    async fn generate_input_token_logprobs_follow_sglang_across_roles_modes_and_start_len() {
        let make_state = |role: Option<Role>, realistic: bool, tag: &str| -> Arc<AppState> {
            let name = format!("http:logprob-{tag}");
            let cfg = Arc::new(Config {
                realistic,
                role,
                output_tokens: 2,
                gen_delay: Duration::ZERO,
                ..Config::default()
            });
            let mut st = AppState::new(
                Arc::clone(&cfg),
                &name,
                (role == Some(Role::Prefill)).then_some(8998),
            );
            if realistic {
                st.engine = Some(Engine::spawn_named(cfg.engine_for(&name), name, false));
            }
            Arc::new(st)
        };
        let frames_of = |resp: Response, stream: bool| async move {
            assert_eq!(resp.status(), StatusCode::OK);
            if stream {
                sse_chunks(&text_of(resp).await)
            } else {
                vec![json_of(resp).await]
            }
        };

        for (role, role_tag) in [
            (Some(Role::Prefill), "prefill"),
            (None, "none"),
            (Some(Role::Decode), "decode"),
        ] {
            for (realistic, mode_tag) in [(false, "canned"), (true, "realistic")] {
                let state = make_state(role, realistic, &format!("{role_tag}-{mode_tag}"));
                let with_room = |mut body: Value| {
                    if role.is_some() {
                        body["bootstrap_room"] = json!(7);
                        body["bootstrap_port"] = json!(8998);
                    }
                    body
                };

                for (prompt_kind, base_prompt, ids) in [
                    (
                        "text",
                        json!({"text": "alpha beta gamma"}),
                        [28_667u32, 25_511, 23_034],
                    ),
                    (
                        "input_ids",
                        json!({"input_ids": [10, 20, 30]}),
                        [10u32, 20, 30],
                    ),
                ] {
                    let mut whole_k0: Option<Value> = None;
                    let mut whole_k1: Option<Value> = None;
                    for stream in [false, true] {
                        let expect_frames = |frames: &[Value], want: &Value, case: &str| {
                            let want_len = if realistic && stream && role != Some(Role::Prefill) {
                                3
                            } else {
                                1
                            };
                            assert_eq!(
                                frames.len(),
                                want_len,
                                "{role_tag}/{mode_tag}/{prompt_kind}/stream={stream}/{case}: {frames:?}"
                            );
                            for (idx, frame) in frames.iter().enumerate() {
                                assert_eq!(
                                    frame["meta_info"]["prompt_tokens"], 3,
                                    "{role_tag}/{mode_tag}/{prompt_kind}/stream={stream}/{case} frame {idx}: {frame}"
                                );
                                assert_eq!(
                                    &frame["meta_info"]["input_token_logprobs"], want,
                                    "{role_tag}/{mode_tag}/{prompt_kind}/stream={stream}/{case} frame {idx}: {frame}"
                                );
                            }
                        };

                        // Omitted, null, and -1 logprob_start_len all yield [].
                        for (label, start) in [
                            ("omitted", None),
                            ("null", Some(Value::Null)),
                            ("neg1", Some(json!(-1))),
                            ("eq_len", Some(json!(3))),
                        ] {
                            let mut body = with_room(base_prompt.clone());
                            body["return_logprob"] = json!(true);
                            body["stream"] = json!(stream);
                            if let Some(s) = start {
                                body["logprob_start_len"] = s;
                            }
                            let resp = handle(
                                Route::Generate,
                                Arc::clone(&state),
                                Bytes::from(body.to_string()),
                            )
                            .await;
                            let frames = frames_of(resp, stream).await;
                            expect_frames(&frames, &json!([]), label);
                        }

                        // k = 0: all 3 prompt tokens on prefill/none, [] on decode.
                        let mut k0 = with_room(base_prompt.clone());
                        k0["return_logprob"] = json!(true);
                        k0["logprob_start_len"] = json!(0);
                        k0["stream"] = json!(stream);
                        let resp = handle(
                            Route::Generate,
                            Arc::clone(&state),
                            Bytes::from(k0.to_string()),
                        )
                        .await;
                        let frames = frames_of(resp, stream).await;
                        let want_k0 = if role == Some(Role::Decode) {
                            json!([])
                        } else {
                            json!([
                                [null, ids[0], null],
                                [-0.1, ids[1], null],
                                [-0.1, ids[2], null],
                            ])
                        };
                        expect_frames(&frames, &want_k0, "k=0");
                        if !stream {
                            whole_k0 = Some(frames[0]["meta_info"]["input_token_logprobs"].clone());
                        } else if let Some(whole) = &whole_k0 {
                            for frame in &frames {
                                assert_eq!(&frame["meta_info"]["input_token_logprobs"], whole);
                            }
                        }

                        // k = 1: slice from index 1; first entry of returned slice has null logprob.
                        let mut k1 = with_room(base_prompt.clone());
                        k1["return_logprob"] = json!(true);
                        k1["logprob_start_len"] = json!(1);
                        k1["stream"] = json!(stream);
                        let resp = handle(
                            Route::Generate,
                            Arc::clone(&state),
                            Bytes::from(k1.to_string()),
                        )
                        .await;
                        let frames = frames_of(resp, stream).await;
                        let want_k1 = if role == Some(Role::Decode) {
                            json!([])
                        } else {
                            json!([[null, ids[1], null], [-0.1, ids[2], null]])
                        };
                        expect_frames(&frames, &want_k1, "k=1");
                        if !stream {
                            whole_k1 = Some(frames[0]["meta_info"]["input_token_logprobs"].clone());
                        } else if let Some(whole) = &whole_k1 {
                            for frame in &frames {
                                assert_eq!(&frame["meta_info"]["input_token_logprobs"], whole);
                            }
                        }

                        // return_text_in_logprobs: true populates the third tuple element.
                        let mut with_text = with_room(base_prompt.clone());
                        with_text["return_logprob"] = json!(true);
                        with_text["logprob_start_len"] = json!(1);
                        with_text["return_text_in_logprobs"] = json!(true);
                        with_text["stream"] = json!(stream);
                        let resp = handle(
                            Route::Generate,
                            Arc::clone(&state),
                            Bytes::from(with_text.to_string()),
                        )
                        .await;
                        let frames = frames_of(resp, stream).await;
                        let want_text = if role == Some(Role::Decode) {
                            json!([])
                        } else if prompt_kind == "text" {
                            json!([[null, 25_511, "beta"], [-0.1, 23_034, "gamma"]])
                        } else {
                            json!([[null, 20, "x"], [-0.1, 30, "x"]])
                        };
                        expect_frames(&frames, &want_text, "k=1+text");

                        // k > prompt_len: HTTP 400 with SGLang's exact message before any frame.
                        let mut too_high = with_room(base_prompt.clone());
                        too_high["return_logprob"] = json!(true);
                        too_high["logprob_start_len"] = json!(4);
                        too_high["stream"] = json!(stream);
                        let resp = handle(
                            Route::Generate,
                            Arc::clone(&state),
                            Bytes::from(too_high.to_string()),
                        )
                        .await;
                        assert_eq!(
                            resp.status(),
                            StatusCode::BAD_REQUEST,
                            "{role_tag}/{mode_tag}/{prompt_kind}/stream={stream}: k=4"
                        );
                        let err_body = json_of(resp).await;
                        assert_eq!(
                            err_body["error"]["message"],
                            "req.logprob_start_len=4 is higher than the number of input tokens len(req.origin_input_ids)=3. Please use a smaller logprob_start_len.",
                            "{err_body}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn generate_without_return_logprob_is_byte_identical_across_roles_and_modes() {
        let strip_ephemeral = |mut frame: Value| -> Value {
            if let Some(ids) = frame.get_mut("output_ids").and_then(Value::as_array_mut) {
                for id in ids {
                    *id = json!(0);
                }
            }
            if let Some(meta) = frame.get_mut("meta_info").and_then(Value::as_object_mut) {
                if meta.contains_key("id") {
                    meta.insert("id".to_string(), json!("normalized"));
                }
                if meta.contains_key("e2e_latency") {
                    meta.insert("e2e_latency".to_string(), json!(0.0));
                }
            }
            frame
        };

        for (role, role_tag) in [
            (Some(Role::Prefill), "prefill"),
            (None, "none"),
            (Some(Role::Decode), "decode"),
        ] {
            for (realistic, mode_tag) in [(false, "canned"), (true, "realistic")] {
                let name = format!("http:logprob-off-{role_tag}-{mode_tag}");
                let cfg = Arc::new(Config {
                    realistic,
                    role,
                    output_tokens: 2,
                    gen_delay: Duration::ZERO,
                    ..Config::default()
                });
                let mut st = AppState::new(
                    Arc::clone(&cfg),
                    &name,
                    (role == Some(Role::Prefill)).then_some(8998),
                );
                if realistic {
                    st.engine = Some(Engine::spawn_named(cfg.engine_for(&name), name, false));
                }
                let state = Arc::new(st);

                for stream in [false, true] {
                    let mut omitted = json!({"input_ids": [10, 20, 30], "stream": stream});
                    if role.is_some() {
                        omitted["bootstrap_room"] = json!(11);
                        omitted["bootstrap_port"] = json!(8998);
                    }
                    let mut explicit_false = omitted.clone();
                    explicit_false["return_logprob"] = json!(false);
                    // Ignored when return_logprob is false (SGLang scheduler.py:3043-3045).
                    explicit_false["logprob_start_len"] = json!(99);

                    let r_omitted = handle(
                        Route::Generate,
                        Arc::clone(&state),
                        Bytes::from(omitted.to_string()),
                    )
                    .await;
                    let r_false = handle(
                        Route::Generate,
                        Arc::clone(&state),
                        Bytes::from(explicit_false.to_string()),
                    )
                    .await;
                    assert_eq!(r_omitted.status(), StatusCode::OK);
                    assert_eq!(r_false.status(), StatusCode::OK);

                    let raw_omitted = text_of(r_omitted).await;
                    let raw_false = text_of(r_false).await;
                    if !realistic && role != Some(Role::Prefill) {
                        assert_eq!(
                            raw_omitted, raw_false,
                            "{role_tag}/{mode_tag}/stream={stream}: canned answers must be byte-identical"
                        );
                        let frame = if stream {
                            let mut chunks = sse_chunks(&raw_omitted);
                            assert_eq!(
                                chunks.len(),
                                1,
                                "{role_tag}/{mode_tag}/stream=true: expected 1 canned frame: {raw_omitted}"
                            );
                            chunks.pop().expect("chunk")
                        } else {
                            serde_json::from_str(&raw_omitted).expect("json")
                        };
                        assert_eq!(
                            frame["meta_info"]["prompt_tokens"], 1,
                            "{role_tag}/{mode_tag}/stream={stream}: canned count without return_logprob stays 1"
                        );
                        assert_eq!(
                            frame["meta_info"].get("input_token_logprobs"),
                            Some(&Value::Null),
                            "{role_tag}/{mode_tag}/stream={stream}: canned answer must carry explicit null: {frame}"
                        );
                    } else {
                        let norm = |raw: &str| -> Vec<Value> {
                            if stream {
                                sse_chunks(raw).into_iter().map(strip_ephemeral).collect()
                            } else {
                                vec![strip_ephemeral(serde_json::from_str(raw).expect("json"))]
                            }
                        };
                        let frames_omitted = norm(&raw_omitted);
                        let frames_false = norm(&raw_false);
                        let want_len = if realistic && stream && role != Some(Role::Prefill) {
                            3
                        } else {
                            1
                        };
                        assert_eq!(
                            frames_omitted.len(),
                            want_len,
                            "{role_tag}/{mode_tag}/stream={stream}: {frames_omitted:?}"
                        );
                        assert_eq!(
                            frames_omitted, frames_false,
                            "{role_tag}/{mode_tag}/stream={stream}: answers must match without return_logprob"
                        );
                        for frame in &frames_omitted {
                            assert!(
                                frame["meta_info"].get("input_token_logprobs").is_none(),
                                "{role_tag}/{mode_tag}/stream={stream}: {frame}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn prefill_and_decode_input_token_logprobs_merge_like_gateway_pd_router() {
        // Mirrors `model_gateway/src/routers/http/pd_router.rs:3149-3171` (`merge_logprobs_in_json`):
        // both sides must carry JSON arrays under `meta_info.input_token_logprobs`, and prefill's
        // entries are prepended ahead of decode's entries.
        let gateway_merge = |prefill_json: &mut Value, decode_json: &mut Value| -> bool {
            if let (Some(prefill_meta), Some(decode_meta)) = (
                prefill_json.get_mut("meta_info"),
                decode_json.get_mut("meta_info"),
            ) {
                if let (Some(prefill_lp), Some(decode_lp)) = (
                    prefill_meta.get_mut("input_token_logprobs"),
                    decode_meta.get_mut("input_token_logprobs"),
                ) {
                    if let Some(prefill_arr) = prefill_lp.as_array_mut() {
                        let decode_arr = std::mem::take(decode_lp);
                        if let Value::Array(decode_vec) = decode_arr {
                            let mut merged = std::mem::take(prefill_arr);
                            merged.extend(decode_vec);
                            decode_meta["input_token_logprobs"] = Value::Array(merged);
                            return true;
                        }
                    }
                }
            }
            false
        };

        for (realistic, tag) in [(false, "canned"), (true, "realistic")] {
            let mk = |role: Role| {
                let name = format!("http:logprob-merge-{tag}-{}", role.as_str());
                let cfg = Arc::new(Config {
                    realistic,
                    role: Some(role),
                    output_tokens: 2,
                    gen_delay: Duration::ZERO,
                    ..Config::default()
                });
                let mut st = AppState::new(
                    Arc::clone(&cfg),
                    &name,
                    (role == Role::Prefill).then_some(8998),
                );
                if realistic {
                    st.engine = Some(Engine::spawn_named(cfg.engine_for(&name), name, false));
                }
                Arc::new(st)
            };
            let prefill = mk(Role::Prefill);
            let decode = mk(Role::Decode);
            let req_body = json!({
                "input_ids": [10, 20, 30],
                "return_logprob": true,
                "logprob_start_len": 0,
                "bootstrap_room": 42,
                "bootstrap_port": 8998,
                "stream": false,
            })
            .to_string();

            let mut prefill_json =
                json_of(handle(Route::Generate, prefill, Bytes::from(req_body.clone())).await)
                    .await;
            let mut decode_json =
                json_of(handle(Route::Generate, decode, Bytes::from(req_body)).await).await;

            assert!(
                gateway_merge(&mut prefill_json, &mut decode_json),
                "{tag}: both sides must present arrays so gateway merge succeeds"
            );
            assert_eq!(
                decode_json["meta_info"]["input_token_logprobs"],
                json!([[null, 10, null], [-0.1, 20, null], [-0.1, 30, null]]),
                "{tag}: merged input_token_logprobs"
            );
        }
    }

    #[tokio::test]
    async fn generate_input_token_logprobs_apply_to_scripted_media_and_non_integer_start_len() {
        // 1. Scripted /generate answers carry input_token_logprobs on every frame when requested,
        //    matching the whole answer's array even when output_text contains the placeholder text.
        for (role, tag, want) in [
            (None, "none", json!([[null, 20, null], [-0.1, 30, null]])),
            (Some(Role::Decode), "decode", json!([])),
        ] {
            let name = format!("http:logprob-scripted-{tag}");
            let state = state_of(role, None, &name);
            let mut whole_logprobs: Option<Value> = None;
            for stream in [false, true] {
                let answer = Answer::parse(&json!({
                    "output_text": ["hi", r#" "input_token_logprobs":null"#],
                    "output_ids": [101, 102],
                }))
                .expect("scripted answer");
                script::enqueue(&name, vec![answer]).expect("registered worker");

                let mut body = json!({
                    "input_ids": [10, 20, 30],
                    "return_logprob": true,
                    "logprob_start_len": 1,
                    "stream": stream,
                });
                if role.is_some() {
                    body["bootstrap_room"] = json!(51);
                    body["bootstrap_port"] = json!(8998);
                }
                let resp = handle(
                    Route::Generate,
                    Arc::clone(&state),
                    Bytes::from(body.to_string()),
                )
                .await;
                assert_eq!(resp.status(), StatusCode::OK);
                let frames = if stream {
                    let chunks = sse_chunks(&text_of(resp).await);
                    assert_eq!(
                        chunks.len(),
                        3,
                        "{tag}: 2 pieces + 1 final frame: {chunks:?}"
                    );
                    chunks
                } else {
                    vec![json_of(resp).await]
                };
                if !stream {
                    whole_logprobs = Some(frames[0]["meta_info"]["input_token_logprobs"].clone());
                }
                assert_eq!(
                    frames.last().expect("final frame")["text"],
                    r#"hi "input_token_logprobs":null"#,
                    "{tag}/stream={stream}: literal text inside JSON string must stay untouched"
                );
                for (i, frame) in frames.iter().enumerate() {
                    assert_eq!(
                        frame["meta_info"]["input_token_logprobs"], want,
                        "{tag}/stream={stream} frame {i}: {frame}"
                    );
                    if let Some(whole) = &whole_logprobs {
                        assert_eq!(
                            &frame["meta_info"]["input_token_logprobs"], whole,
                            "{tag}/stream={stream} frame {i} must match whole answer"
                        );
                    }
                }

                // Without return_logprob, scripted answers omit input_token_logprobs.
                let plain_answer = Answer::parse(&json!({
                    "output_text": ["ok"],
                    "output_ids": [103],
                }))
                .expect("scripted answer");
                script::enqueue(&name, vec![plain_answer]).expect("registered worker");
                let mut off = json!({"input_ids": [10, 20, 30], "stream": stream});
                if role.is_some() {
                    off["bootstrap_room"] = json!(52);
                    off["bootstrap_port"] = json!(8998);
                }
                let resp = handle(
                    Route::Generate,
                    Arc::clone(&state),
                    Bytes::from(off.to_string()),
                )
                .await;
                assert_eq!(resp.status(), StatusCode::OK);
                let frames = if stream {
                    let chunks = sse_chunks(&text_of(resp).await);
                    assert_eq!(
                        chunks.len(),
                        2,
                        "{tag} off: 1 piece + 1 final frame: {chunks:?}"
                    );
                    chunks
                } else {
                    vec![json_of(resp).await]
                };
                for frame in frames {
                    assert!(
                        frame["meta_info"].get("input_token_logprobs").is_none(),
                        "{tag}/stream={stream} off: {frame}"
                    );
                }
            }
        }

        // 2. Media items: list length matches prompt_tokens at k = 0 and words stay aligned.
        for (role, role_tag) in [(Some(Role::Prefill), "prefill"), (None, "none")] {
            for (realistic, mode_tag) in [(false, "canned"), (true, "realistic")] {
                let name = format!("http:logprob-media-{role_tag}-{mode_tag}");
                let cfg = Arc::new(Config {
                    realistic,
                    role,
                    media_tokens_per_item: 2,
                    output_tokens: 1,
                    gen_delay: Duration::ZERO,
                    ..Config::default()
                });
                let mut st = AppState::new(
                    Arc::clone(&cfg),
                    &name,
                    (role == Some(Role::Prefill)).then_some(8998),
                );
                if realistic {
                    st.engine = Some(Engine::spawn_named(cfg.engine_for(&name), name, false));
                }
                let state = Arc::new(st);

                let mut body = json!({
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "alpha"},
                            {"type": "image_url", "image_url": {"url": "data:,"}},
                            {"type": "text", "text": "beta"},
                        ],
                    }],
                    "return_logprob": true,
                    "logprob_start_len": 0,
                    "return_text_in_logprobs": true,
                    "stream": false,
                });
                if role.is_some() {
                    body["bootstrap_room"] = json!(61);
                    body["bootstrap_port"] = json!(8998);
                }
                let resp = handle(
                    Route::Generate,
                    Arc::clone(&state),
                    Bytes::from(body.to_string()),
                )
                .await;
                assert_eq!(resp.status(), StatusCode::OK);
                let frame = json_of(resp).await;
                let entries = frame["meta_info"]["input_token_logprobs"]
                    .as_array()
                    .expect("input_token_logprobs array");
                assert_eq!(entries.len(), 4, "{role_tag}/{mode_tag}: {frame}");
                assert_eq!(
                    frame["meta_info"]["prompt_tokens"], 4,
                    "{role_tag}/{mode_tag}: list length must equal prompt_tokens"
                );
                assert_eq!(entries[0], json!([null, 28_667, "alpha"]));
                assert_eq!(entries[1][0], json!(-0.1));
                assert_eq!(entries[1][2], json!("x"));
                assert_eq!(entries[2][0], json!(-0.1));
                assert_eq!(entries[2][2], json!("x"));
                assert_eq!(entries[3], json!([-0.1, 25_511, "beta"]));

                // With a leading `system` text before messages + media, every token's label stays aligned.
                let mut with_system = body;
                with_system["system"] = json!("sys");
                let resp =
                    handle(Route::Generate, state, Bytes::from(with_system.to_string())).await;
                assert_eq!(resp.status(), StatusCode::OK);
                let frame = json_of(resp).await;
                let entries = frame["meta_info"]["input_token_logprobs"]
                    .as_array()
                    .expect("system input_token_logprobs array");
                assert_eq!(entries.len(), 5, "{role_tag}/{mode_tag} system: {frame}");
                assert_eq!(frame["meta_info"]["prompt_tokens"], 5);
                assert_eq!(entries[0], json!([null, 15_014, "sys"]));
                assert_eq!(entries[1], json!([-0.1, 28_667, "alpha"]));
                assert_eq!(entries[2][0], json!(-0.1));
                assert_eq!(entries[2][2], json!("x"));
                assert_eq!(entries[3][0], json!(-0.1));
                assert_eq!(entries[3][2], json!("x"));
                assert_eq!(entries[4], json!([-0.1, 25_511, "beta"]));
            }
        }

        // 3. Non-integer logprob_start_len returns HTTP 400 across all roles, streamed or not.
        for (role, role_tag) in [
            (Some(Role::Prefill), "prefill"),
            (None, "none"),
            (Some(Role::Decode), "decode"),
        ] {
            let state = state_of(
                role,
                (role == Some(Role::Prefill)).then_some(8998),
                &format!("http:logprob-nonint-{role_tag}"),
            );
            for bad in [json!("abc"), json!(1.5), json!(true)] {
                for stream in [false, true] {
                    let mut body = json!({
                        "input_ids": [10, 20, 30],
                        "return_logprob": true,
                        "logprob_start_len": bad,
                        "stream": stream,
                    });
                    if role.is_some() {
                        body["bootstrap_room"] = json!(71);
                        body["bootstrap_port"] = json!(8998);
                    }
                    let resp = handle(
                        Route::Generate,
                        Arc::clone(&state),
                        Bytes::from(body.to_string()),
                    )
                    .await;
                    assert_eq!(
                        resp.status(),
                        StatusCode::BAD_REQUEST,
                        "{role_tag}/stream={stream} bad={bad}"
                    );
                    let err = json_of(resp).await;
                    assert!(
                        err["error"]["message"]
                            .as_str()
                            .is_some_and(|m| m.contains("logprob_start_len must be an integer")),
                        "{role_tag}/stream={stream} bad={bad}: {err}"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn generate_logprob_400_counts_like_bootstrap_400_without_spending_fault_or_script() {
        let received_ids = |worker: &str| -> Vec<String> {
            serde_json::to_value(AdminOps::received(worker, 0, usize::MAX))
                .expect("receipts")
                .as_array()
                .expect("receipt array")
                .iter()
                .map(|r| r["request_id"].as_str().expect("request_id").to_string())
                .collect()
        };

        let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind admin");
        let admin_port = admin_listener.local_addr().expect("admin addr").port();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "stopped and joined before returning"
        )]
        let admin_task = tokio::spawn(crate::admin::serve_with_listener_until(
            Arc::new(Config::default()),
            admin_listener,
            async move {
                let _ = stop_rx.await;
            },
        ));
        crate::tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");

        // Prefill and Decode realistic workers: compare bootstrap 400 and logprob 400 against
        // requests, /admin/received, concurrency, and an armed 1-shot 503 fault.
        for (role, tag) in [(Role::Prefill, "prefill"), (Role::Decode, "decode")] {
            let name = format!("http:logprob-400-fault-{tag}");
            let cfg = Arc::new(Config {
                realistic: true,
                role: Some(role),
                output_tokens: 1,
                gen_delay: Duration::ZERO,
                ..Config::default()
            });
            let mut st = AppState::new(
                Arc::clone(&cfg),
                &name,
                (role == Role::Prefill).then_some(8998),
            );
            let engine = Engine::spawn_named(cfg.engine_for(&name), name.clone(), true);
            st.engine = Some(engine);
            let state = Arc::new(st);

            http.post(format!(
                "http://127.0.0.1:{admin_port}/admin/fault/{name}/fail?status=503&count=1"
            ))
            .send()
            .await
            .expect("arm fault")
            .error_for_status()
            .expect("200");

            let boot_err = handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(json!({"rid": "r-boot", "input_ids": [1, 2]}).to_string()),
            )
            .await;
            assert_eq!(boot_err.status(), StatusCode::BAD_REQUEST);
            assert_eq!(state.ops.requests(), 1);
            assert_eq!(received_ids(&name), vec!["r-boot".to_string()]);
            assert_eq!(state.concurrency.in_flight(), 0);

            let hi_err = handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(
                    json!({
                        "rid": "r-hi",
                        "input_ids": [1, 2],
                        "bootstrap_room": 1,
                        "bootstrap_port": 8998,
                        "return_logprob": true,
                        "logprob_start_len": 9,
                    })
                    .to_string(),
                ),
            )
            .await;
            assert_eq!(hi_err.status(), StatusCode::BAD_REQUEST);
            assert_eq!(state.ops.requests(), 2);
            assert_eq!(
                received_ids(&name),
                vec!["r-boot".to_string(), "r-hi".to_string()]
            );
            assert_eq!(state.concurrency.in_flight(), 0);

            let nonint_err = handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(
                    json!({
                        "rid": "r-str",
                        "input_ids": [1, 2],
                        "bootstrap_room": 2,
                        "bootstrap_port": 8998,
                        "return_logprob": true,
                        "logprob_start_len": "bad",
                    })
                    .to_string(),
                ),
            )
            .await;
            assert_eq!(nonint_err.status(), StatusCode::BAD_REQUEST);
            assert_eq!(state.ops.requests(), 3);
            assert_eq!(
                received_ids(&name),
                vec![
                    "r-boot".to_string(),
                    "r-hi".to_string(),
                    "r-str".to_string()
                ]
            );
            assert_eq!(state.concurrency.in_flight(), 0);

            let armed = handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(
                    json!({
                        "rid": "r-armed",
                        "input_ids": [1, 2],
                        "bootstrap_room": 3,
                        "bootstrap_port": 8998,
                    })
                    .to_string(),
                ),
            )
            .await;
            assert_eq!(
                armed.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{tag}: armed fault must survive all 400 refusals"
            );
            assert_eq!(state.ops.requests(), 4);
        }
        let _ = stop_tx.send(());
        admin_task.await.expect("admin exits cleanly");

        // Scripted no-role worker: logprob 400 is counted and leaves queued script unconsumed.
        let sname = "http:logprob-400-script";
        let scripted = state_of(None, None, sname);
        let ans = Answer::parse(&json!({"output_text": "apricot"})).expect("answer");
        script::enqueue(sname, vec![ans]).expect("registered worker");

        let refused = handle(
            Route::Generate,
            Arc::clone(&scripted),
            Bytes::from(
                json!({
                    "rid": "r-s400",
                    "input_ids": [1, 2],
                    "return_logprob": true,
                    "logprob_start_len": 9,
                })
                .to_string(),
            ),
        )
        .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(scripted.ops.requests(), 1);
        assert_eq!(received_ids(sname), vec!["r-s400".to_string()]);
        let st = script::status(sname).expect("known worker");
        assert_eq!(st["queued"], 1);
        assert_eq!(st["hits"], 0);

        let served = handle(
            Route::Generate,
            Arc::clone(&scripted),
            Bytes::from(json!({"rid": "r-sok", "input_ids": [1, 2]}).to_string()),
        )
        .await;
        assert_eq!(served.status(), StatusCode::OK);
        let body = json_of(served).await;
        assert_eq!(body["text"], "apricot");
        assert_eq!(scripted.ops.requests(), 2);
        let st = script::status(sname).expect("known worker");
        assert_eq!(st["hits"], 1);
    }

    #[tokio::test]
    async fn generate_batch_input_ids_with_return_logprob_keeps_main_behavior() {
        // Canned no-role and prefill batch cases live in tests/http_input_logprobs.rs so they
        // never race with process-wide keyed scripts installed by other lib tests.
        // 1. Realistic worker: batch with return_logprob (valid and too-high start) gets 412, not 400.
        let rname = "http:logprob-batch-realistic";
        let rcfg = Arc::new(Config {
            realistic: true,
            output_tokens: 1,
            gen_delay: Duration::ZERO,
            ..Config::default()
        });
        let mut rst = AppState::new(Arc::clone(&rcfg), rname, None);
        rst.engine = Some(Engine::spawn_named(
            rcfg.engine_for(rname),
            rname.to_string(),
            false,
        ));
        let realistic = Arc::new(rst);
        for start in [0, 9] {
            let body = json!({
                "input_ids": [[1, 2], [3, 4]],
                "return_logprob": true,
                "logprob_start_len": start,
                "stream": false,
            });
            let resp = handle(
                Route::Generate,
                Arc::clone(&realistic),
                Bytes::from(body.to_string()),
            )
            .await;
            assert_eq!(
                resp.status(),
                StatusCode::PRECONDITION_FAILED,
                "start={start}"
            );
            assert_eq!(
                text_of(resp).await,
                "input_ids is a batch of 2 list(s); /generate takes one prompt: send one flat list"
            );
        }

        // 2. Scripted worker with a queued answer: batch with return_logprob gets 412 and leaves
        //    the queued answer unconsumed.
        let sname = "http:logprob-batch-scripted";
        let scripted = state_of(None, None, sname);
        let ans = Answer::parse(&json!({"output_text": "apricot"})).expect("answer");
        script::enqueue(sname, vec![ans]).expect("registered worker");
        for start in [0, 9] {
            let body = json!({
                "input_ids": [[1, 2], [3, 4]],
                "return_logprob": true,
                "logprob_start_len": start,
                "stream": false,
            });
            let resp = handle(
                Route::Generate,
                Arc::clone(&scripted),
                Bytes::from(body.to_string()),
            )
            .await;
            assert_eq!(
                resp.status(),
                StatusCode::PRECONDITION_FAILED,
                "scripted start={start}"
            );
            assert_eq!(
                text_of(resp).await,
                "input_ids is a batch of 2 list(s); /generate takes one prompt: send one flat list"
            );
        }
        let st = script::status(sname).expect("known worker");
        assert_eq!(st["queued"], 1);
        assert_eq!(st["hits"], 0);
    }

    #[tokio::test]
    async fn openai_routes_ignore_generate_logprob_fields() {
        let strip_ephemeral = |mut body: Value| -> Value {
            if let Some(obj) = body.as_object_mut() {
                if obj.contains_key("id") {
                    obj.insert("id".to_string(), json!("normalized"));
                }
                if obj.contains_key("created") {
                    obj.insert("created".to_string(), json!(0));
                }
            }
            body
        };

        let state = state_of(None, None, "http:logprob-openai-guard");
        for (route, label, plain) in [
            (
                Route::Chat,
                "chat",
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": false,
                }),
            ),
            (
                Route::Completions,
                "completions",
                json!({
                    "model": "m",
                    "prompt": "hi",
                    "stream": false,
                }),
            ),
        ] {
            let baseline_resp =
                handle(route, Arc::clone(&state), Bytes::from(plain.to_string())).await;
            assert_eq!(baseline_resp.status(), StatusCode::OK, "{label} baseline");
            let baseline = strip_ephemeral(json_of(baseline_resp).await);

            for (case, start) in [
                ("valid-k0", json!(0)),
                ("above-prompt", json!(99)),
                ("non-integer", json!("bad")),
            ] {
                let mut req = plain.clone();
                req["return_logprob"] = json!(true);
                req["logprob_start_len"] = start;
                let resp = handle(route, Arc::clone(&state), Bytes::from(req.to_string())).await;
                assert_eq!(
                    resp.status(),
                    StatusCode::OK,
                    "{label}/{case}: OpenAI route must ignore generate logprob fields"
                );
                assert_eq!(
                    strip_ephemeral(json_of(resp).await),
                    baseline,
                    "{label}/{case}: body must match baseline apart from id/created"
                );
            }
        }
    }

    #[test]
    fn encode_generate_frame_replaces_only_placeholder_and_falls_back_unchanged() {
        let raw_array = r#"[[null,10,null],[-0.1,20,"beta"]]"#;
        let tricky_text = r#"prefix "input_token_logprobs":null suffix"#;

        // 1. No encoded array: byte-for-byte identical to `frame.to_string()`.
        let with_placeholder = json!({
            "text": tricky_text,
            "output_ids": [101],
            "meta_info": {
                "id": "req-1",
                "prompt_tokens": 2,
                "input_token_logprobs": null,
            },
        });
        assert_eq!(
            encode_generate_frame(&with_placeholder, None),
            with_placeholder.to_string()
        );

        // 2. Placeholder present + encoded array: parses with the spliced array while leaving
        //    escaped text containing `"input_token_logprobs":null` untouched.
        let spliced = encode_generate_frame(&with_placeholder, Some(raw_array));
        let parsed: Value = serde_json::from_str(&spliced).expect("valid JSON");
        assert_eq!(parsed["text"], tricky_text);
        assert_eq!(
            parsed["meta_info"]["input_token_logprobs"],
            json!([[null, 10, null], [-0.1, 20, "beta"]])
        );
        let mut expected = with_placeholder;
        expected["meta_info"]["input_token_logprobs"] =
            json!([[null, 10, null], [-0.1, 20, "beta"]]);
        assert_eq!(parsed, expected);

        // 3. No placeholder in meta_info + encoded array: falls back byte-for-byte to `frame.to_string()`.
        let without_placeholder = json!({
            "text": tricky_text,
            "output_ids": [101],
            "meta_info": {
                "id": "req-2",
                "prompt_tokens": 2,
            },
        });
        assert_eq!(
            encode_generate_frame(&without_placeholder, Some(raw_array)),
            without_placeholder.to_string()
        );
    }

    #[tokio::test]
    async fn the_messages_route_answers_in_the_messages_shape() {
        let state = state_of(None, None, "http:messages-test");
        let request = |stream: bool| {
            Bytes::from(
                json!({
                    "model": "m",
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "say apricot"}],
                    "stream": stream,
                })
                .to_string(),
            )
        };
        let events_of = |frames: &str| -> Vec<String> {
            frames
                .lines()
                .filter_map(|line| line.strip_prefix("event: "))
                .map(str::to_string)
                .collect()
        };
        let canned = json_of(handle_messages(Arc::clone(&state), request(false)).await).await;
        assert_eq!(canned["type"], "message", "{canned}");
        assert_eq!(canned["content"][0]["text"], "mock");
        assert_eq!(canned["stop_reason"], "end_turn");
        assert_eq!(canned["usage"]["output_tokens"], 2);
        assert!(canned.get("choices").is_none(), "{canned}");
        let frames = text_of(handle_messages(Arc::clone(&state), request(true)).await).await;
        assert_eq!(
            events_of(&frames),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ],
            "{frames}"
        );
        assert!(!frames.contains("[DONE]"), "{frames}");
        let parse = || {
            Answer::parse(&json!({"output_text": "apricot", "finish_reason": "length"}))
                .expect("an answer")
        };
        let deltas = parse().answer.text_frames().len();
        script::enqueue("http:messages-test", vec![parse(), parse()]).expect("a known worker");
        let body = json_of(handle_messages(Arc::clone(&state), request(false)).await).await;
        assert_eq!(body["content"][0]["text"], "apricot", "{body}");
        assert_eq!(body["stop_reason"], "max_tokens");
        assert_eq!(
            body["usage"]["input_tokens"], 2,
            "the prompt's two words: {body}"
        );
        assert!(
            body["usage"]["output_tokens"]
                .as_u64()
                .is_some_and(|n| n >= 1),
            "{body}"
        );
        let frames = text_of(handle_messages(Arc::clone(&state), request(true)).await).await;
        let events = events_of(&frames);
        assert_eq!(
            events
                .iter()
                .filter(|e| *e == "content_block_delta")
                .count(),
            deltas,
            "{frames}"
        );
        assert!(
            events.first().is_some_and(|e| e == "message_start")
                && events.last().is_some_and(|e| e == "message_stop")
                && frames.contains(r#""stop_reason":"max_tokens""#)
                && frames.contains("apricot"),
            "{frames}"
        );
        let prefill = state_of(
            Some(Role::Prefill),
            Some(8998),
            "http:messages-prefill-test",
        );
        let on_the_prompt_side = |stream: bool| {
            Bytes::from(
                json!({
                    "max_tokens": 8,
                    "messages": [{"role": "user", "content": "say apricot"}],
                    "stream": stream,
                    "bootstrap_room": 7,
                    "bootstrap_port": 8998,
                })
                .to_string(),
            )
        };
        let body =
            json_of(handle_messages(Arc::clone(&prefill), on_the_prompt_side(false)).await).await;
        assert_eq!(body["content"][0]["text"], "", "{body}");
        assert_eq!(
            (
                body["usage"]["input_tokens"].as_u64(),
                body["usage"]["output_tokens"].as_u64()
            ),
            (Some(2), Some(0))
        );
        let frames = text_of(handle_messages(prefill, on_the_prompt_side(true)).await).await;
        assert!(
            !events_of(&frames)
                .iter()
                .any(|e| e == "content_block_delta")
                && frames.contains("message_stop"),
            "{frames}"
        );
    }

    #[tokio::test]
    async fn the_canned_answers_take_the_shape_of_their_route() {
        let state = state_of(None, None, "http:canned-shape-test");
        let request = |stream: bool| {
            Bytes::from(json!({"prompt": "say apricot", "stream": stream}).to_string())
        };

        let chat = json_of(handle(Route::Chat, Arc::clone(&state), request(false)).await).await;
        assert_eq!(chat["object"], "chat.completion", "{chat}");
        assert_eq!(chat["choices"][0]["message"]["content"], "mock");

        let completion =
            json_of(handle(Route::Completions, Arc::clone(&state), request(false)).await).await;
        assert_eq!(completion["object"], "text_completion", "{completion}");
        assert_eq!(completion["id"], "cmpl-mock");
        assert_eq!(completion["choices"][0]["text"], "mock");
        assert_eq!(completion["choices"][0]["logprobs"], Value::Null);
        assert_eq!(completion["choices"][0]["finish_reason"], "stop");
        assert!(
            completion["choices"][0].get("message").is_none(),
            "{completion}"
        );
        assert_eq!(completion["usage"]["completion_tokens"], 2);

        let generate =
            json_of(handle(Route::Generate, Arc::clone(&state), request(false)).await).await;
        assert_eq!(generate["text"], "mock", "{generate}");
        assert!(generate.get("choices").is_none(), "{generate}");
        assert_eq!(generate["meta_info"]["prompt_tokens"], 1);
        assert_eq!(generate["meta_info"]["completion_tokens"], 2);
        assert_eq!(generate["meta_info"]["finish_reason"]["type"], "stop");

        let frames =
            text_of(handle(Route::Completions, Arc::clone(&state), request(true)).await).await;
        assert_eq!(
            frames.matches(r#""text":"x""#).count(),
            2,
            "one frame per output token: {frames}"
        );
        assert!(
            frames.contains(r#""object":"text_completion""#)
                && !frames.contains("delta")
                && frames.ends_with("data: [DONE]\n\n"),
            "{frames}"
        );
        let frames = text_of(handle(Route::Generate, state, request(true)).await).await;
        assert!(
            frames.contains(r#""text":"mock""#)
                && frames.contains(r#""meta_info""#)
                && frames.ends_with("data: [DONE]\n\n"),
            "{frames}"
        );
    }

    fn now_unix_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after Unix epoch")
            .as_secs()
    }

    fn assert_created_in(value: &Value, before: u64, after: u64) -> u64 {
        let created = value["created"]
            .as_u64()
            .unwrap_or_else(|| panic!("expected u64 created in {value}"));
        assert!(
            (before..=after).contains(&created),
            "created {created} outside [{before}, {after}]: {value}"
        );
        created
    }

    fn assert_stream_created_in(chunks: &[Value], before: u64, after: u64) -> u64 {
        assert!(!chunks.is_empty(), "stream must contain at least one chunk");
        let created = assert_created_in(&chunks[0], before, after);
        for chunk in chunks {
            assert_eq!(
                chunk["created"].as_u64(),
                Some(created),
                "every chunk must share one created timestamp: {chunks:?}"
            );
        }
        created
    }

    #[tokio::test]
    async fn openai_answers_stamp_unix_created_across_routes_and_modes() {
        let check_pair = |state: Arc<AppState>, extra: Value| async move {
            let cases = [
                (
                    Route::Chat,
                    json!({"model": "mock-model", "messages": [{"role": "user", "content": "hello world"}], "stream_options": {"include_usage": true}}),
                ),
                (
                    Route::Completions,
                    json!({"model": "mock-model", "prompt": "hello world", "stream_options": {"include_usage": true}}),
                ),
            ];
            for (route, mut body) in cases {
                for (k, v) in extra.as_object().into_iter().flatten() {
                    body[k] = v.clone();
                }
                body["stream"] = json!(false);
                let before = now_unix_secs();
                let whole = post_json(&state, route, &body).await;
                assert_created_in(&whole, before, now_unix_secs());

                body["stream"] = json!(true);
                let before = now_unix_secs();
                let chunks = post_sse(&state, route, &body).await;
                assert_stream_created_in(&chunks, before, now_unix_secs());
            }
        };

        let canned = state_of(None, None, "http:created-canned");
        let before = now_unix_secs();
        let listed = json_of(models(State(Arc::clone(&canned))).await).await;
        assert_created_in(&listed["data"][0], before, now_unix_secs());
        check_pair(canned, json!({})).await;

        let scripted = state_of(None, None, "http:created-scripted");
        let answers = (0..4)
            .map(|_| Answer::parse(&json!({"output_text": ["a", "b"]})).expect("answer"))
            .collect();
        script::enqueue("http:created-scripted", answers).expect("known worker");
        check_pair(scripted, json!({})).await;

        check_pair(realistic_state("http:created-realistic", 2), json!({})).await;

        let prefill = state_of(Some(Role::Prefill), Some(8998), "http:created-prefill");
        check_pair(
            prefill,
            json!({"bootstrap_room": 1, "bootstrap_port": 8998}),
        )
        .await;

        let vllm_prefill = vllm_role_state(
            Role::Prefill,
            KvConnector::Nixl,
            Some(8998),
            "http:created-vllm-prefill",
        );
        check_pair(
            vllm_prefill,
            json!({"kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false}}),
        )
        .await;
    }

    #[tokio::test]
    async fn created_is_read_once_at_request_acceptance_across_a_clock_tick() {
        let state = realistic_state("http:created-clock-tick", 2);
        let engine = state.engine.as_ref().expect("realistic engine").clone();
        engine.pause();
        engine.restart_publisher().await.expect("restart applied");

        let before = now_unix_secs();
        let stream_req = Bytes::from(
            json!({"model": "mock-model", "messages": [{"role": "user", "content": "hold across tick"}], "max_tokens": 2, "stream": true, "stream_options": {"include_usage": true}})
                .to_string(),
        );
        let whole_chat_req = Bytes::from(
            json!({"model": "mock-model", "messages": [{"role": "user", "content": "hold across tick"}], "max_tokens": 2, "stream": false})
                .to_string(),
        );
        let later_req = whole_chat_req.clone();
        let whole_cmpl_req = Bytes::from(
            json!({"model": "mock-model", "prompt": "hold across tick", "max_tokens": 2, "stream": false})
                .to_string(),
        );
        let stream_fut = async {
            let resp = handle(Route::Chat, Arc::clone(&state), stream_req).await;
            assert_eq!(resp.status(), StatusCode::OK);
            sse_chunks(&text_of(resp).await)
        };
        let whole_chat_fut = async {
            let resp = handle(Route::Chat, Arc::clone(&state), whole_chat_req).await;
            assert_eq!(resp.status(), StatusCode::OK);
            json_of(resp).await
        };
        let whole_cmpl_fut = async {
            let resp = handle(Route::Completions, Arc::clone(&state), whole_cmpl_req).await;
            assert_eq!(resp.status(), StatusCode::OK);
            json_of(resp).await
        };
        let control_fut = async {
            const EXPECTED_IN_FLIGHT: usize = 3;
            tokio::time::timeout(Duration::from_secs(5), async {
                while engine.in_flight() < EXPECTED_IN_FLIGHT {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "timed out waiting for {EXPECTED_IN_FLIGHT} in-flight requests (saw {})",
                    engine.in_flight()
                )
            });
            let mid = now_unix_secs();
            while now_unix_secs() <= mid {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            engine.resume();
            mid
        };

        let (chunks, whole_chat, whole_cmpl, mid) =
            tokio::join!(stream_fut, whole_chat_fut, whole_cmpl_fut, control_fut);
        assert_eq!(
            chunks.len(),
            5,
            "role + 2 tokens + finish + usage: {chunks:?}"
        );
        assert_stream_created_in(&chunks, before, mid);
        assert_created_in(&whole_chat, before, mid);
        assert_created_in(&whole_cmpl, before, mid);

        let later_resp = handle(Route::Chat, Arc::clone(&state), later_req).await;
        assert_eq!(later_resp.status(), StatusCode::OK);
        let later = json_of(later_resp).await;
        assert_created_in(&later, mid + 1, now_unix_secs());
    }

    #[tokio::test]
    async fn chat_stream_emits_role_chunk_on_first_engine_event_not_at_acceptance() {
        use futures::FutureExt;

        let state = realistic_state("http:role-chunk-paused", 2);
        let engine = state.engine.as_ref().expect("realistic engine").clone();
        engine.pause();
        engine.restart_publisher().await.expect("applied");

        let chat_req = Bytes::from(
            json!({"model": "mock-model", "messages": [{"role": "user", "content": "wait for pass"}], "max_tokens": 2, "stream": true, "stream_options": {"include_usage": true}})
                .to_string(),
        );
        let resp = handle(Route::Chat, Arc::clone(&state), chat_req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        tokio::time::timeout(Duration::from_secs(5), async {
            while engine.in_flight() < 1 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "timed out waiting for 1 in-flight request (saw {})",
                engine.in_flight()
            )
        });
        engine.restart_publisher().await.expect("applied");

        let mut body = resp.into_body().into_data_stream();
        assert!(
            body.next().now_or_never().is_none(),
            "no chunk may be sent before the engine yields its first event"
        );

        engine.resume();
        let mut raw = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(part) = body.next().await {
                raw.extend_from_slice(&part.expect("stream bytes"));
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "timed out draining chat stream after resume ({} bytes seen)",
                raw.len()
            )
        });

        let chunks = sse_chunks(&String::from_utf8(raw).expect("utf-8"));
        assert_eq!(
            chunks.len(),
            5,
            "role + 2 tokens + finish + usage: {chunks:?}"
        );
        let id = stream_id(&chunks);
        let created = chunks[0]["created"].as_u64().expect("created");
        assert_eq!(
            chunks[0],
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "logprobs": null,
                    "finish_reason": null,
                }],
            })
        );
        assert!(chunks[0].get("usage").is_none(), "no usage on role chunk");
        assert!(
            chunks[1..]
                .iter()
                .all(|c| c.pointer("/choices/0/delta/role").is_none()),
            "later chunks must omit role: {chunks:?}"
        );

        let cmpl_req = json!({"model": "mock-model", "prompt": "no role here", "max_tokens": 2, "stream": true});
        let cmpl = post_sse(&state, Route::Completions, &cmpl_req).await;
        assert_eq!(
            cmpl.len(),
            3,
            "2 tokens + finish on /v1/completions: {cmpl:?}"
        );
        assert_eq!(cmpl[0]["choices"][0]["text"], "x");
        assert!(cmpl[0]["choices"][0].get("delta").is_none());
    }

    #[tokio::test]
    async fn chat_stream_keeps_role_chunk_on_engine_errors_and_omits_it_on_cuts_and_eof() {
        let state = realistic_state("http:role-chunk-failures", 5);
        let engine = state.engine.as_ref().expect("realistic engine").clone();
        let req = Bytes::from(
            json!({"model": "mock-model", "messages": [{"role": "user", "content": "fail test"}], "max_tokens": 5, "stream": true})
                .to_string(),
        );

        engine
            .fault_fail(Some(engine::RequestFault {
                status: 0,
                stall: Duration::ZERO,
                after_tokens: Some(0),
                finish_error: true,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("armed");
        let chunks =
            sse_chunks(&text_of(handle(Route::Chat, Arc::clone(&state), req.clone()).await).await);
        assert_eq!(
            chunks.len(),
            2,
            "role chunk before zero-token engine error: {chunks:?}"
        );
        assert_eq!(
            chunks[0]["choices"][0],
            json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null})
        );
        assert_eq!(chunks[1]["error"]["code"], 500);

        engine
            .fault_fail(Some(engine::RequestFault {
                status: 502,
                stall: Duration::ZERO,
                after_tokens: Some(0),
                finish_error: false,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("armed");
        let mut cut_stream = handle(Route::Chat, Arc::clone(&state), req.clone())
            .await
            .into_body()
            .into_data_stream();
        let first = tokio::time::timeout(Duration::from_secs(5), cut_stream.next())
            .await
            .expect("timed out waiting for zero-token transport cut");
        assert!(
            matches!(first, Some(Err(_))),
            "expected immediate cut with no role frame, got {first:?}"
        );

        let (tx, rx) = mpsc::unbounded_channel();
        drop(tx);
        let closed: Vec<Result<Event, io::Error>> =
            realistic_frames(rx, "r".into(), 0, "m".into(), Endpoint::Chat, false, None)
                .collect()
                .await;
        assert_eq!(
            closed.len(),
            1,
            "no role chunk before empty EOF: {closed:?}"
        );
        assert!(matches!(&closed[0], Err(e) if e.kind() == io::ErrorKind::UnexpectedEof));

        engine
            .fault_fail(Some(engine::RequestFault {
                status: 0,
                stall: Duration::ZERO,
                after_tokens: Some(2),
                finish_error: true,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("armed");
        let chunks = sse_chunks(&text_of(handle(Route::Chat, state, req).await).await);
        assert_eq!(chunks.len(), 4, "role + 2 tokens + error: {chunks:?}");
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "x");
        assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "x");
        assert_eq!(chunks[3]["error"]["code"], 500);
    }

    #[tokio::test]
    async fn chat_stream_prefill_roles_and_multi_choice_role_order() {
        let name = "http:role-chunk-multi";
        let state = state_of(None, None, name);
        let queued = ["first", "second", "third", "c0", "c1"]
            .into_iter()
            .map(|t| Answer::parse(&json!({"output_text": [t]})).expect("answer"))
            .collect();
        script::enqueue(name, queued).expect("known worker");

        let chat_n3 = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "three"}],
            "n": 3,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let chunks = post_sse(&state, Route::Chat, &chat_n3).await;
        assert_eq!(
            chunks.len(),
            10,
            "3 roles + 3*(content+finish) + usage: {chunks:?}"
        );
        for idx in 0..3 {
            assert_eq!(
                chunks[idx]["choices"][0],
                json!({"index": idx, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null}),
                "role chunk {idx}: {chunks:?}"
            );
            assert!(chunks[idx].get("usage").is_none());
        }
        assert!(
            chunks[3..]
                .iter()
                .all(|c| c.pointer("/choices/0/delta/role").is_none()),
            "no later chunk carries role: {chunks:?}"
        );
        assert_eq!(chunks[3]["choices"][0]["delta"]["content"], "first");
        assert_eq!(chunks[5]["choices"][0]["delta"]["content"], "second");
        assert_eq!(chunks[7]["choices"][0]["delta"]["content"], "third");

        let cmpl_n2 = json!({"model": "mock-model", "prompt": "two", "n": 2, "stream": true});
        let cmpl = post_sse(&state, Route::Completions, &cmpl_n2).await;
        assert_eq!(cmpl.len(), 4, "no role chunks on completions: {cmpl:?}");
        assert_eq!(cmpl[0]["choices"][0]["text"], "c0");

        let zero_err = (0..3)
            .map(|_| {
                Answer::parse(&json!({"output_text": "", "finish_reason": "error"}))
                    .expect("answer")
            })
            .collect();
        script::enqueue(name, zero_err).expect("known worker");
        let err_chunks = post_sse(
            &state,
            Route::Chat,
            &json!({"model": "mock-model", "messages": [{"role": "user", "content": "err"}], "n": 3, "stream": true}),
        )
        .await;
        assert_eq!(
            err_chunks.len(),
            6,
            "3 roles ahead of 3 zero-token error finishes: {err_chunks:?}"
        );
        for idx in 0..3 {
            assert_eq!(
                err_chunks[idx]["choices"][0],
                json!({"index": idx, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null}),
                "zero-token error role {idx}: {err_chunks:?}"
            );
            assert_eq!(
                err_chunks[3 + idx]["choices"][0],
                json!({"index": idx, "delta": {}, "finish_reason": "error"}),
                "zero-token error finish {idx}: {err_chunks:?}"
            );
        }

        for (prefill_name, connector, extra, ok_chat_len, ok_cmpl_len) in [
            (
                "http:role-chunk-prefill-prompt",
                KvConnector::Mooncake,
                json!({"bootstrap_room": 1, "bootstrap_port": 8998}),
                2usize,
                1usize,
            ),
            (
                "http:role-chunk-prefill-vllm",
                KvConnector::Nixl,
                json!({"kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false}}),
                3usize,
                2usize,
            ),
        ] {
            let cfg = Arc::new(Config {
                realistic: true,
                role: Some(Role::Prefill),
                kv_connector: connector,
                ..Config::default()
            });
            let mut st = AppState::new(Arc::clone(&cfg), prefill_name, Some(8998));
            let eng = Engine::spawn_named(cfg.engine_for(prefill_name), prefill_name.into(), false);
            st.engine = Some(eng.clone());
            let st = Arc::new(st);

            let mut chat_body = json!({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}], "stream": true});
            let mut cmpl_body = json!({"model": "mock-model", "prompt": "hi", "stream": true});
            for (k, v) in extra.as_object().expect("extra object") {
                chat_body[k] = v.clone();
                cmpl_body[k] = v.clone();
            }

            let ok_chat = post_sse(&st, Route::Chat, &chat_body).await;
            assert_eq!(ok_chat.len(), ok_chat_len, "{prefill_name}: {ok_chat:?}");
            assert_eq!(
                ok_chat[0]["choices"][0],
                json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null})
            );
            assert!(ok_chat[0].get("kv_transfer_params").is_none());

            let ok_cmpl = post_sse(&st, Route::Completions, &cmpl_body).await;
            assert_eq!(ok_cmpl.len(), ok_cmpl_len, "{prefill_name}: {ok_cmpl:?}");
            assert!(ok_cmpl[0]["choices"][0].get("delta").is_none());

            eng.fault_fail(Some(engine::RequestFault {
                status: 0,
                stall: Duration::ZERO,
                after_tokens: Some(0),
                finish_error: true,
                error: None,
                scope: engine::FaultScope::Requests(2),
            }))
            .expect("armed");
            let err_chat = post_sse(&st, Route::Chat, &chat_body).await;
            assert_eq!(
                err_chat.len(),
                2,
                "role chunk ahead of error prefill: {err_chat:?}"
            );
            assert_eq!(
                err_chat[0]["choices"][0],
                json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "logprobs": null, "finish_reason": null})
            );
            assert!(err_chat[0].get("kv_transfer_params").is_none());
            assert_eq!(err_chat[1]["choices"][0]["finish_reason"], "error");

            let err_cmpl = post_sse(&st, Route::Completions, &cmpl_body).await;
            assert_eq!(
                err_cmpl.len(),
                1,
                "no role chunk on error completions prefill: {err_cmpl:?}"
            );
            assert_eq!(err_cmpl[0]["choices"][0]["finish_reason"], "error");
            assert!(err_cmpl[0]["choices"][0].get("delta").is_none());
        }
    }

    #[tokio::test]
    async fn chat_stream_emits_role_chunk_before_zero_token_and_pre_token_abort_finish() {
        let state = realistic_state("http:role-chunk-zero-and-abort", 4);
        let zero_chat_state = realistic_state("http:role-chunk-zero-chat", 0);

        for include_usage in [false, true] {
            let req = json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "zero tokens"}],
                "stream": true,
                "stream_options": {"include_usage": include_usage},
            });
            let chunks = post_sse(&zero_chat_state, Route::Chat, &req).await;
            let want_len = if include_usage { 3 } else { 2 };
            assert_eq!(
                chunks.len(),
                want_len,
                "include_usage={include_usage}: {chunks:?}"
            );
            let id = stream_id(&chunks);
            let created = chunks[0]["created"].as_u64().expect("created");
            assert_eq!(
                chunks[0],
                json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": "mock-model",
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "logprobs": null,
                        "finish_reason": null,
                    }],
                })
            );
            assert!(chunks[0].get("usage").is_none());
            assert_eq!(chunks[1]["choices"][0]["delta"], json!({}));
            assert_eq!(chunks[1]["choices"][0]["finish_reason"], "length");
            if include_usage {
                assert_eq!(chunks[2]["choices"], json!([]));
                assert_eq!(chunks[2]["usage"]["completion_tokens"], 0);
            }
        }

        let cmpl_zero = json!({
            "model": "mock-model",
            "prompt": "zero tokens",
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let cmpl = post_sse(&zero_chat_state, Route::Completions, &cmpl_zero).await;
        assert_eq!(cmpl.len(), 2, "finish + usage without role: {cmpl:?}");
        assert_eq!(cmpl[0]["choices"][0]["text"], "");
        assert_eq!(cmpl[0]["choices"][0]["finish_reason"], "length");
        assert!(cmpl[0]["choices"][0].get("delta").is_none());
        assert_eq!(cmpl[1]["choices"], json!([]));
        assert_eq!(cmpl[1]["usage"]["completion_tokens"], 0);

        let engine = state.engine.as_ref().expect("realistic engine").clone();
        engine.pause();
        engine.restart_publisher().await.expect("applied");
        let (tx, rx) = mpsc::unbounded_channel();
        let abort_id = "req-pre-token-abort".to_string();
        engine.submit(NewRequest {
            request_id: abort_id.clone(),
            prompt_token_ids: vec![1, 2],
            max_new: 4,
            choice: 0,
            events: tx,
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while engine.in_flight() < 1 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "timed out waiting for 1 queued request (saw {})",
                engine.in_flight()
            )
        });
        engine.abort(abort_id.clone());
        engine.resume();

        let aborted_resp = Sse::new(realistic_frames(
            rx,
            abort_id.clone(),
            0,
            "mock-model".into(),
            Endpoint::Chat,
            false,
            None,
        ))
        .into_response();
        let raw = tokio::time::timeout(Duration::from_secs(5), text_of(aborted_resp))
            .await
            .expect("timed out draining pre-token aborted chat stream");
        let chunks = sse_chunks(&raw);
        assert_eq!(chunks.len(), 2, "role + abort finish: {chunks:?}");
        assert_eq!(
            chunks[0],
            json!({
                "id": abort_id,
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "logprobs": null,
                    "finish_reason": null,
                }],
            })
        );
        assert_eq!(chunks[1]["choices"][0]["delta"], json!({}));
        assert_eq!(chunks[1]["choices"][0]["finish_reason"], "abort");
    }

    #[tokio::test]
    async fn scripted_generate_cuts_to_sampling_params_max_new_tokens() {
        let name = "http:scripted-generate-nested-limit";
        let state = state_of(None, None, name);
        let answer = || {
            let spec = json!({"output_text": ["one", " two", " three"], "finish_reason": "stop", "matched_stop": "\n"});
            Answer::parse(&spec).expect("an answer")
        };
        script::enqueue(name, vec![answer(), answer()]).expect("a known worker");
        let ask = |limit: u32| {
            let body =
                json!({"text": "count for me", "sampling_params": {"max_new_tokens": limit}});
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };

        let cut = json_of(ask(2).await).await;
        assert_eq!(cut["text"], "one two", "{cut}");
        assert_eq!(
            cut["meta_info"]["finish_reason"],
            json!({"type": "length", "length": 2}),
            "{cut}"
        );
        assert!(cut["meta_info"].get("matched_stop").is_none(), "{cut}");
        assert_eq!(cut["meta_info"]["completion_tokens"], 2, "{cut}");

        let whole = json_of(ask(8).await).await;
        assert_eq!(whole["text"], "one two three");
        assert_eq!(
            whole["meta_info"]["finish_reason"],
            json!({"type": "stop"}),
            "{whole}"
        );
        assert_eq!(whole["meta_info"]["matched_stop"], "\n", "{whole}");
        assert_eq!(whole["meta_info"]["completion_tokens"], 3, "{whole}");
    }

    #[tokio::test]
    async fn canned_generate_keeps_configured_output_tokens_when_nested_limit_differs() {
        let state = state_of(None, None, "http:canned-generate-nested-limit");
        let ask = |stream: bool| {
            let body = json!({"text": "hello", "sampling_params": {"max_new_tokens": 10}, "stream": stream});
            handle(
                Route::Generate,
                Arc::clone(&state),
                Bytes::from(body.to_string()),
            )
        };

        let plain = json_of(ask(false).await).await;
        assert_eq!(plain["meta_info"]["completion_tokens"], 2, "{plain}");
        assert_eq!(plain["meta_info"]["finish_reason"]["type"], "stop");

        let chunks = sse_chunks(&text_of(ask(true).await).await);
        assert_eq!(chunks.len(), 1, "{chunks:?}");
        assert_eq!(chunks[0]["meta_info"]["completion_tokens"], 2, "{chunks:?}");
        assert_eq!(chunks[0]["meta_info"]["finish_reason"]["type"], "stop");
    }

    #[tokio::test]
    async fn a_disaggregated_worker_refuses_a_request_without_its_bootstrap_room() {
        for role in [Role::Prefill, Role::Decode] {
            let state = state_of(
                Some(role),
                None,
                &format!("http:{}-room-test", role.as_str()),
            );
            let refused = handle(
                Route::Chat,
                Arc::clone(&state),
                disaggregated_chat(None, None, false),
            )
            .await;
            assert_eq!(refused.status(), StatusCode::BAD_REQUEST, "{role:?}");
            let body = json_of(refused).await;
            assert!(
                body["error"]["message"]
                    .as_str()
                    .is_some_and(|message| message.contains("bootstrap_room")),
                "{body}"
            );
            let served = handle(
                Route::Chat,
                state,
                disaggregated_chat(Some(3), Some(json!(8998)), false),
            )
            .await;
            assert_eq!(served.status(), StatusCode::OK, "{role:?}");
        }
        let regular = state_of(None, None, "http:regular-room-test");
        assert_eq!(
            handle(Route::Chat, regular, disaggregated_chat(None, None, false))
                .await
                .status(),
            StatusCode::OK,
            "a regular worker reads no rendezvous"
        );
    }

    fn vllm_role_state(
        role: Role,
        connector: KvConnector,
        bootstrap_port: Option<u16>,
        name: &str,
    ) -> Arc<AppState> {
        let cfg = Config {
            role: Some(role),
            kv_connector: connector,
            output_tokens: 2,
            ..Config::default()
        };
        Arc::new(AppState::new(Arc::new(cfg), name, bootstrap_port))
    }

    #[tokio::test]
    async fn vllm_handoff_is_served_by_both_roles_on_both_openai_routes_streamed_and_not() {
        for role in [Role::Prefill, Role::Decode] {
            let state = vllm_role_state(
                role,
                KvConnector::Mooncake,
                (role == Role::Prefill).then_some(8998),
                &format!("http:vllm-handoff-{}", role.as_str()),
            );
            let params = match role {
                Role::Prefill => json!({"do_remote_decode": true, "do_remote_prefill": false}),
                Role::Decode => json!({"do_remote_prefill": true, "do_remote_decode": false}),
                Role::Encode => continue,
            };
            for (route, mut base) in [
                (
                    Route::Chat,
                    json!({
                        "model": "mock-model",
                        "messages": [{"role": "user", "content": "one two three"}],
                        "kv_transfer_params": params,
                    }),
                ),
                (
                    Route::Completions,
                    json!({
                        "model": "mock-model",
                        "prompt": "one two three",
                        "kv_transfer_params": params,
                    }),
                ),
            ] {
                for stream in [false, true] {
                    base["stream"] = json!(stream);
                    let resp =
                        handle(route, Arc::clone(&state), Bytes::from(base.to_string())).await;
                    assert_eq!(
                        resp.status(),
                        StatusCode::OK,
                        "role={role:?} stream={stream}"
                    );
                    if stream {
                        let chunks = sse_chunks(&text_of(resp).await);
                        assert!(!chunks.is_empty());
                    } else {
                        let body = json_of(resp).await;
                        assert!(body["choices"].is_array(), "{body}");
                    }
                }
            }

            let no_rendezvous = json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "one two three"}],
                "stream": false,
            });
            assert_eq!(
                handle(
                    Route::Chat,
                    Arc::clone(&state),
                    Bytes::from(no_rendezvous.to_string()),
                )
                .await
                .status(),
                StatusCode::BAD_REQUEST
            );
            let non_object = json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "one two three"}],
                "kv_transfer_params": null,
            });
            assert_eq!(
                handle(
                    Route::Chat,
                    Arc::clone(&state),
                    Bytes::from(non_object.to_string()),
                )
                .await
                .status(),
                StatusCode::BAD_REQUEST
            );
            let gen_handoff = json!({
                "text": "one two three",
                "kv_transfer_params": params,
            });
            assert_eq!(
                handle(
                    Route::Generate,
                    Arc::clone(&state),
                    Bytes::from(gen_handoff.to_string()),
                )
                .await
                .status(),
                StatusCode::BAD_REQUEST
            );
            let msg_handoff = json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "one two three"}],
                "kv_transfer_params": params,
            });
            assert_eq!(
                handle_messages(Arc::clone(&state), Bytes::from(msg_handoff.to_string()))
                    .await
                    .status(),
                StatusCode::BAD_REQUEST
            );
        }

        let prefill = vllm_role_state(
            Role::Prefill,
            KvConnector::Nixl,
            Some(8998),
            "http:vllm-bootstrap-kept",
        );
        let room_body = json_of(
            handle(
                Route::Chat,
                Arc::clone(&prefill),
                disaggregated_chat(Some(7), Some(json!(8998)), false),
            )
            .await,
        )
        .await;
        assert_eq!(room_body["choices"][0]["message"]["content"], "");
        assert_eq!(room_body["choices"][0]["finish_reason"], "stop");
        assert_eq!(room_body["usage"]["completion_tokens"], 0);
        assert!(room_body.get("kv_transfer_params").is_none());

        let mixed_bad_port = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two three"}],
            "stream": false,
            "bootstrap_room": 7,
            "bootstrap_port": 8999,
            "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
        });
        assert_eq!(
            handle(
                Route::Chat,
                Arc::clone(&prefill),
                Bytes::from(mixed_bad_port.to_string()),
            )
            .await
            .status(),
            StatusCode::BAD_REQUEST
        );

        let mixed_good_port = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two three"}],
            "stream": false,
            "bootstrap_room": 7,
            "bootstrap_port": 8998,
            "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
        });
        let mixed_body = json_of(
            handle(
                Route::Chat,
                Arc::clone(&prefill),
                Bytes::from(mixed_good_port.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(mixed_body["choices"][0]["message"]["content"], "");
        assert_eq!(mixed_body["choices"][0]["finish_reason"], "stop");
        assert_eq!(mixed_body["usage"]["completion_tokens"], 0);
        assert!(mixed_body.get("kv_transfer_params").is_none());

        let null_room = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two three"}],
            "stream": false,
            "bootstrap_room": Value::Null,
            "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
        });
        let null_room_resp = handle(
            Route::Chat,
            Arc::clone(&prefill),
            Bytes::from(null_room.to_string()),
        )
        .await;
        assert_eq!(null_room_resp.status(), StatusCode::OK);
        let null_room_body = json_of(null_room_resp).await;
        assert_eq!(null_room_body["choices"][0]["message"]["content"], "x");
        assert_eq!(null_room_body["choices"][0]["finish_reason"], "length");
        assert_eq!(
            null_room_body["kv_transfer_params"]["transfer_mode"],
            "pull"
        );
        assert_eq!(null_room_body["kv_transfer_params"]["remote_port"], 5600);

        let non_remote = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two three"}],
            "stream": false,
            "kv_transfer_params": {"do_remote_decode": false, "do_remote_prefill": false},
        });
        let plain_body =
            json_of(handle(Route::Chat, prefill, Bytes::from(non_remote.to_string())).await).await;
        assert_eq!(plain_body["choices"][0]["message"]["content"], "");
        assert_eq!(plain_body["choices"][0]["finish_reason"], "stop");
        assert_eq!(plain_body["usage"]["completion_tokens"], 0);
        assert!(plain_body.get("kv_transfer_params").is_none());
    }

    #[tokio::test]
    async fn vllm_prefill_returns_connector_transfer_params_per_connector() {
        for (connector, req_kv, name) in [
            (
                KvConnector::Mooncake,
                json!({"do_remote_decode": true, "do_remote_prefill": false, "transfer_id": "xfer-1"}),
                "http:prefill-mooncake",
            ),
            (
                KvConnector::Nixl,
                json!({"do_remote_decode": true, "do_remote_prefill": false}),
                "http:prefill-nixl",
            ),
            (
                KvConnector::MoriIo,
                json!({
                    "do_remote_decode": true,
                    "do_remote_prefill": false,
                    "transfer_id": "tx-abc",
                    "remote_dp_rank": 2,
                    "remote_dp_size": 4,
                }),
                "http:prefill-moriio",
            ),
        ] {
            let state = vllm_role_state(Role::Prefill, connector, Some(9100), name);
            for (route, mut body, token_ptr) in [
                (
                    Route::Chat,
                    json!({
                        "model": "mock-model",
                        "messages": [{"role": "user", "content": "one two three"}],
                        "max_tokens": 1,
                        "kv_transfer_params": req_kv,
                    }),
                    "/choices/0/message/content",
                ),
                (
                    Route::Completions,
                    json!({
                        "model": "mock-model",
                        "prompt": "one two three",
                        "max_tokens": 1,
                        "kv_transfer_params": req_kv,
                    }),
                    "/choices/0/text",
                ),
            ] {
                for stream in [false, true] {
                    body["stream"] = json!(stream);
                    let resp =
                        handle(route, Arc::clone(&state), Bytes::from(body.to_string())).await;
                    assert_eq!(resp.status(), StatusCode::OK);
                    let last = if stream {
                        let chunks = sse_chunks(&text_of(resp).await);
                        let role_offset = usize::from(matches!(route, Route::Chat));
                        assert_eq!(
                            chunks.len(),
                            role_offset + 2,
                            "{role_offset} role + 1 token + 1 finish: {chunks:?}"
                        );
                        assert!(chunks[..=role_offset]
                            .iter()
                            .all(|c| c.get("kv_transfer_params").is_none()));
                        assert_eq!(
                            chunks[role_offset + 1]["choices"][0]["finish_reason"],
                            "length"
                        );
                        chunks[role_offset + 1].clone()
                    } else {
                        let answer = json_of(resp).await;
                        assert_eq!(answer.pointer(token_ptr), Some(&json!("x")), "{answer}");
                        assert_eq!(answer["choices"][0]["finish_reason"], "length");
                        assert_eq!(
                            answer["usage"],
                            json!({"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4})
                        );
                        answer
                    };
                    let id = last["id"].as_str().expect("id");
                    match connector {
                        KvConnector::Mooncake => {
                            assert!(last.get("kv_transfer_params").is_none(), "{last}");
                        }
                        KvConnector::Nixl => {
                            assert_eq!(
                                last["kv_transfer_params"],
                                json!({
                                    "do_remote_prefill": true,
                                    "do_remote_decode": false,
                                    "remote_block_ids": [[1]],
                                    "remote_engine_id": name,
                                    "remote_request_id": id,
                                    "remote_host": "127.0.0.1",
                                    "remote_port": 5600,
                                    "tp_size": 1,
                                    "dcp_size": 1,
                                    "pp_size": 1,
                                    "remote_num_tokens": 3,
                                    "remote_blocks_expiry_time": Value::Null,
                                    "remote_lease_extension": Value::Null,
                                    "remote_registration_generation": 0,
                                    "transfer_mode": "pull",
                                    "remote_prefill_cached_tokens": 0,
                                }),
                                "{last}"
                            );
                        }
                        KvConnector::MoriIo => {
                            assert_eq!(
                                last["kv_transfer_params"],
                                json!({
                                    "do_remote_prefill": true,
                                    "do_remote_decode": false,
                                    "remote_block_ids": [[1]],
                                    "remote_engine_id": name,
                                    "remote_host": "127.0.0.1",
                                    "remote_handshake_port": 6301,
                                    "remote_notify_port": 61005,
                                    "remote_dp_rank": 2,
                                    "remote_dp_rank_override": true,
                                    "remote_dp_size": 4,
                                    "remote_dp_size_local": 4,
                                    "tp_size": 1,
                                    "transfer_id": "tx-abc",
                                    "remote_prefill_cached_tokens": 0,
                                }),
                                "{last}"
                            );
                        }
                    }
                }
            }
        }

        let token_id_prefill = vllm_role_state(
            Role::Prefill,
            KvConnector::Nixl,
            None,
            "http:prefill-nixl-ids",
        );
        for (prompt, want_prompt) in [
            (json!([11, 12, 13]), 3u64),
            (json!([[11, 12, 13]]), 3u64),
            (json!([[11, 12], [13, 14]]), 4u64),
            (json!([]), 0u64),
            (json!([[]]), 0u64),
            (json!([["a", "b"]]), 0u64),
            (json!([[4_294_967_296u64]]), 0u64),
            (json!([[11, 12], ["a"]]), 0u64),
            (json!([[11, 12], []]), 0u64),
        ] {
            let id_prompt = json!({
                "model": "mock-model",
                "prompt": prompt,
                "max_tokens": 1,
                "stream": false,
                "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
            });
            let id_answer = json_of(
                handle(
                    Route::Completions,
                    Arc::clone(&token_id_prefill),
                    Bytes::from(id_prompt.to_string()),
                )
                .await,
            )
            .await;
            assert_eq!(
                id_answer["usage"],
                json!({
                    "prompt_tokens": want_prompt,
                    "completion_tokens": 1,
                    "total_tokens": want_prompt + 1,
                }),
                "prompt={prompt}"
            );
            assert_eq!(
                id_answer["kv_transfer_params"]["remote_num_tokens"], want_prompt,
                "prompt={prompt}"
            );
        }

        let moriio_no_id = vllm_role_state(
            Role::Prefill,
            KvConnector::MoriIo,
            Some(9100),
            "http:prefill-moriio-no-id",
        );
        let no_tid = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two three"}],
            "max_tokens": 1,
            "stream": false,
            "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
        });
        let answer = json_of(
            handle(
                Route::Chat,
                Arc::clone(&moriio_no_id),
                Bytes::from(no_tid.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(answer["choices"][0]["finish_reason"], "length");
        assert!(answer.get("kv_transfer_params").is_none(), "{answer}");

        let zero_dp = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two three"}],
            "max_tokens": 1,
            "stream": false,
            "kv_transfer_params": {
                "do_remote_decode": true,
                "do_remote_prefill": false,
                "transfer_id": "tx-zero-dp",
                "remote_dp_size": 0,
            },
        });
        let zero_dp_resp =
            json_of(handle(Route::Chat, moriio_no_id, Bytes::from(zero_dp.to_string())).await)
                .await;
        assert_eq!(zero_dp_resp["kv_transfer_params"]["remote_dp_size"], 1);
        assert_eq!(
            zero_dp_resp["kv_transfer_params"]["remote_dp_size_local"],
            1
        );

        let name = "http:prefill-nixl-fault";
        let cfg = Arc::new(Config {
            realistic: true,
            role: Some(Role::Prefill),
            kv_connector: KvConnector::Nixl,
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), name, Some(9102));
        let engine = Engine::spawn_named(cfg.engine_for(name), name.to_string(), false);
        state.engine = Some(engine.clone());
        let state = Arc::new(state);
        engine
            .fault_fail(Some(engine::RequestFault {
                status: 0,
                stall: Duration::ZERO,
                after_tokens: Some(0),
                finish_error: true,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("armed");
        let body = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two three"}],
            "max_tokens": 1,
            "stream": false,
            "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
        });
        let answer = json_of(handle(Route::Chat, state, Bytes::from(body.to_string())).await).await;
        assert_eq!(answer["choices"][0]["finish_reason"], "error");
        assert_eq!(answer["choices"][0]["message"]["content"], "");
        assert_eq!(answer["usage"]["completion_tokens"], 0);
        assert!(answer.get("kv_transfer_params").is_none());
    }

    #[tokio::test]
    async fn kv_connector_resolution_uses_admin_patch_then_server_arg_then_flag_and_leaves_server_info_unchanged(
    ) {
        let overrides = crate::overrides::fresh_for_port(65491);
        let mut server_args = BTreeMap::new();
        server_args.insert("kv_connector".to_string(), "NixlConnector".to_string());
        let cfg = Arc::new(Config {
            role: Some(Role::Prefill),
            kv_connector: KvConnector::Mooncake,
            server_args,
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), "http:kv-precedence", Some(8998));
        state.overrides = Some(Arc::clone(&overrides));
        let state = Arc::new(state);
        let expected_info = json!({
            "model_path": "mock-model",
            "disaggregation_mode": "prefill",
            "disaggregation_transfer_backend": "mooncake",
            "disaggregation_bootstrap_port": 8998,
        });
        let handoff = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two"}],
            "max_tokens": 1,
            "stream": false,
            "kv_transfer_params": {
                "do_remote_decode": true,
                "do_remote_prefill": false,
                "transfer_id": "tx-prec",
            },
        });

        assert_eq!(
            json_of(server_info(State(Arc::clone(&state))).await).await,
            expected_info
        );
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["transfer_mode"], "pull");

        let mut patch = serde_json::Map::new();
        patch.insert("kv_connector".to_string(), json!("MoRIIOConnector"));
        overrides.patch_info(&patch);
        assert_eq!(
            json_of(server_info(State(Arc::clone(&state))).await).await,
            expected_info
        );
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["transfer_id"], "tx-prec");
        assert_eq!(resp["kv_transfer_params"]["remote_handshake_port"], 6301);
        assert_eq!(resp["kv_transfer_params"]["remote_notify_port"], 61005);

        patch.insert("kv_connector".to_string(), json!("LMCacheConnectorV1"));
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert!(
            resp.get("kv_transfer_params").is_none(),
            "unknown admin connector must yield no parameters instead of falling through: {resp}"
        );

        patch.insert("kv_connector".to_string(), json!("mooncake"));
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert!(resp.get("kv_transfer_params").is_none());

        patch.insert("kv_connector".to_string(), Value::Null);
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["transfer_mode"], "pull");

        for (label, connector) in [
            ("mooncake", KvConnector::Mooncake),
            ("nixl", KvConnector::Nixl),
            ("moriio", KvConnector::MoriIo),
        ] {
            let worker = vllm_role_state(
                Role::Prefill,
                connector,
                Some(8998),
                &format!("http:kv-info-{label}"),
            );
            assert_eq!(
                json_of(server_info(State(Arc::clone(&worker))).await).await,
                expected_info
            );
        }

        let flag_only = vllm_role_state(
            Role::Prefill,
            KvConnector::MoriIo,
            None,
            "http:kv-flag-only",
        );
        let resp =
            json_of(handle(Route::Chat, flag_only, Bytes::from(handoff.to_string())).await).await;
        assert_eq!(resp["kv_transfer_params"]["transfer_id"], "tx-prec");
    }

    #[tokio::test]
    async fn vllm_prefill_remote_engine_id_uses_admin_patch_then_server_arg_then_default() {
        let handoff = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two"}],
            "max_tokens": 1,
            "stream": false,
            "kv_transfer_params": {"do_remote_decode": true, "do_remote_prefill": false},
        });
        let overrides = crate::overrides::fresh_for_port(65492);
        let mut server_args = BTreeMap::new();
        server_args.insert("kv_engine_id".to_string(), "arg-engine".to_string());
        let cfg = Arc::new(Config {
            role: Some(Role::Prefill),
            kv_connector: KvConnector::Nixl,
            server_args,
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), "http:engine-id-test", None);
        state.overrides = Some(Arc::clone(&overrides));
        let state = Arc::new(state);

        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_engine_id"], "arg-engine");

        let mut patch = serde_json::Map::new();
        patch.insert("kv_engine_id".to_string(), json!("patch-engine"));
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(
            resp["kv_transfer_params"]["remote_engine_id"],
            "patch-engine"
        );

        patch.insert("kv_engine_id".to_string(), json!(42));
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_engine_id"], "42");

        patch.insert("kv_engine_id".to_string(), json!(""));
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_engine_id"], "arg-engine");

        patch.insert("kv_engine_id".to_string(), Value::Null);
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_engine_id"], "arg-engine");

        let mut empty_args = BTreeMap::new();
        empty_args.insert("kv_engine_id".to_string(), String::new());
        let empty_cfg = Arc::new(Config {
            role: Some(Role::Prefill),
            kv_connector: KvConnector::Nixl,
            server_args: empty_args,
            ..Config::default()
        });
        let empty_state = Arc::new(AppState::new(empty_cfg, "http:engine-id-empty", None));
        let resp =
            json_of(handle(Route::Chat, empty_state, Bytes::from(handoff.to_string())).await).await;
        assert_eq!(
            resp["kv_transfer_params"]["remote_engine_id"],
            "http:engine-id-empty"
        );

        let default_state = vllm_role_state(
            Role::Prefill,
            KvConnector::Nixl,
            None,
            "http:engine-id-default",
        );
        let resp =
            json_of(handle(Route::Chat, default_state, Bytes::from(handoff.to_string())).await)
                .await;
        assert_eq!(
            resp["kv_transfer_params"]["remote_engine_id"],
            "http:engine-id-default"
        );
    }

    #[tokio::test]
    async fn vllm_prefill_moriio_ports_use_admin_patch_then_server_arg_then_default() {
        let handoff = json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "one two"}],
            "max_tokens": 1,
            "stream": false,
            "kv_transfer_params": {
                "do_remote_decode": true,
                "do_remote_prefill": false,
                "transfer_id": "tx-ports",
            },
        });
        let overrides = crate::overrides::fresh_for_port(65493);
        let mut server_args = BTreeMap::new();
        server_args.insert("moriio_handshake_port".to_string(), " 7301 ".to_string());
        server_args.insert("moriio_notify_port".to_string(), " 7302 ".to_string());
        let cfg = Arc::new(Config {
            role: Some(Role::Prefill),
            kv_connector: KvConnector::MoriIo,
            server_args,
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), "http:moriio-ports-test", None);
        state.overrides = Some(Arc::clone(&overrides));
        let state = Arc::new(state);

        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_handshake_port"], 7301);
        assert_eq!(resp["kv_transfer_params"]["remote_notify_port"], 7302);

        let mut patch = serde_json::Map::new();
        patch.insert("moriio_handshake_port".to_string(), json!(8301));
        patch.insert("moriio_notify_port".to_string(), json!(8302));
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_handshake_port"], 8301);
        assert_eq!(resp["kv_transfer_params"]["remote_notify_port"], 8302);

        patch.insert("moriio_handshake_port".to_string(), json!(" 9301 "));
        patch.insert("moriio_notify_port".to_string(), json!(" 9302 "));
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_handshake_port"], 9301);
        assert_eq!(resp["kv_transfer_params"]["remote_notify_port"], 9302);

        for (bad_hs, bad_nt) in [(json!(0), json!(65536)), (json!("abc"), json!(""))] {
            patch.insert("moriio_handshake_port".to_string(), bad_hs);
            patch.insert("moriio_notify_port".to_string(), bad_nt);
            overrides.patch_info(&patch);
            let resp = json_of(
                handle(
                    Route::Chat,
                    Arc::clone(&state),
                    Bytes::from(handoff.to_string()),
                )
                .await,
            )
            .await;
            assert_eq!(resp["kv_transfer_params"]["remote_handshake_port"], 7301);
            assert_eq!(resp["kv_transfer_params"]["remote_notify_port"], 7302);
        }

        patch.insert("moriio_handshake_port".to_string(), Value::Null);
        patch.insert("moriio_notify_port".to_string(), Value::Null);
        overrides.patch_info(&patch);
        let resp = json_of(
            handle(
                Route::Chat,
                Arc::clone(&state),
                Bytes::from(handoff.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(resp["kv_transfer_params"]["remote_handshake_port"], 7301);
        assert_eq!(resp["kv_transfer_params"]["remote_notify_port"], 7302);

        let mut bad_args = BTreeMap::new();
        bad_args.insert("moriio_handshake_port".to_string(), "0".to_string());
        bad_args.insert("moriio_notify_port".to_string(), "70000".to_string());
        let bad_cfg = Arc::new(Config {
            role: Some(Role::Prefill),
            kv_connector: KvConnector::MoriIo,
            server_args: bad_args,
            ..Config::default()
        });
        let bad_state = Arc::new(AppState::new(bad_cfg, "http:moriio-ports-bad-arg", None));
        let resp =
            json_of(handle(Route::Chat, bad_state, Bytes::from(handoff.to_string())).await).await;
        assert_eq!(resp["kv_transfer_params"]["remote_handshake_port"], 6301);
        assert_eq!(resp["kv_transfer_params"]["remote_notify_port"], 61005);
    }

    #[tokio::test]
    async fn a_prefill_worker_takes_the_bootstrap_port_it_bound_alone() {
        let bound = state_of(Some(Role::Prefill), Some(8998), "http:port-test");
        for (port, status) in [
            (json!(8998), StatusCode::OK),
            (json!([8998, 8998]), StatusCode::OK),
            (json!(null), StatusCode::OK),
            (json!([null, 8998]), StatusCode::OK),
            (json!(8999), StatusCode::BAD_REQUEST),
            (json!([8998, 8999]), StatusCode::BAD_REQUEST),
            (json!("8998"), StatusCode::BAD_REQUEST),
            (json!([]), StatusCode::BAD_REQUEST),
        ] {
            let response = handle(
                Route::Chat,
                Arc::clone(&bound),
                disaggregated_chat(Some(1), Some(port.clone()), false),
            )
            .await;
            assert_eq!(response.status(), status, "bootstrap_port {port}");
        }
        let missing = handle(
            Route::Chat,
            Arc::clone(&bound),
            disaggregated_chat(Some(1), None, false),
        )
        .await;
        assert_eq!(
            missing.status(),
            StatusCode::OK,
            "no port named: the default"
        );
        let elsewhere = state_of(Some(Role::Prefill), Some(9001), "http:elsewhere-test");
        for port in [Some(json!(null)), None] {
            let response = handle(
                Route::Chat,
                Arc::clone(&elsewhere),
                disaggregated_chat(Some(1), port.clone(), false),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "bootstrap_port {port:?} on a worker off the default port"
            );
        }
        let unbound = state_of(Some(Role::Prefill), None, "http:unbound-test");
        assert_eq!(
            handle(
                Route::Chat,
                unbound,
                disaggregated_chat(Some(1), Some(json!(8999)), false)
            )
            .await
            .status(),
            StatusCode::OK
        );
    }

    #[tokio::test]
    async fn the_server_info_reports_the_role_and_the_bootstrap_port() {
        let regular =
            json_of(server_info(State(state_of(None, None, "http:info-regular"))).await).await;
        assert_eq!(regular["model_path"], Config::default().model_id);
        assert!(regular.get("disaggregation_mode").is_none(), "{regular}");
        let prefill = json_of(
            server_info(State(state_of(
                Some(Role::Prefill),
                Some(8998),
                "http:info-prefill",
            )))
            .await,
        )
        .await;
        assert_eq!(prefill["disaggregation_mode"], "prefill");
        assert_eq!(prefill["disaggregation_bootstrap_port"], 8998);
        assert_eq!(prefill["disaggregation_transfer_backend"], KV_TRANSPORT);
        let decode = json_of(
            server_info(State(state_of(
                Some(Role::Decode),
                None,
                "http:info-decode",
            )))
            .await,
        )
        .await;
        assert_eq!(decode["disaggregation_mode"], "decode");
        assert!(
            decode.get("disaggregation_bootstrap_port").is_none(),
            "{decode}"
        );
    }

    #[tokio::test]
    async fn the_model_info_answers_under_both_spellings() {
        crate::tls::install_crypto_provider();
        #[expect(
            clippy::disallowed_methods,
            reason = "a test's client; the process TLS crypto provider is installed first"
        )]
        let http = reqwest::Client::new();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the worker listener");
        let port = listener.local_addr().expect("address").port();
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "the server task is joined at the end of the case"
        )]
        let server = tokio::spawn(serve_with_listener_until(
            Arc::new(Config::default()),
            listener,
            async {
                let _ = stopped.await;
            },
        ));
        for path in ["/model_info", "/get_model_info"] {
            let response = http
                .get(format!("http://127.0.0.1:{port}{path}"))
                .send()
                .await
                .expect("the worker answers");
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            let body = response.text().await.expect("a body");
            let info: Value = serde_json::from_str(&body).expect("a JSON body");
            assert_eq!(info["model_path"], Config::default().model_id, "{path}");
            assert_eq!(info["is_generation"], true, "{path}");
        }
        stop.send(()).expect("the server waits on its shutdown");
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the server stops at its shutdown")
            .expect("the server task");
    }

    fn realistic_state(name: &str, output_tokens: u32) -> Arc<AppState> {
        script::register(name);
        let cfg = Arc::new(Config {
            realistic: true,
            output_tokens,
            engine: engine::EngineParams {
                block_size: 16,
                prefix_cache: true,
                timing: engine::TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                ..engine::EngineParams::default()
            },
            ..Config::default()
        });
        let mut state = AppState::new(Arc::clone(&cfg), name, None);
        state.engine = Some(Engine::spawn_named(
            cfg.engine_for(name),
            name.to_string(),
            true,
        ));
        Arc::new(state)
    }

    fn sse_chunks(body: &str) -> Vec<Value> {
        let frames: Vec<&str> = body
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        assert_eq!(frames.last().copied(), Some("[DONE]"), "{body}");
        frames[..frames.len() - 1]
            .iter()
            .map(|frame| serde_json::from_str(frame).expect("chunk json"))
            .collect()
    }

    fn stream_id(chunks: &[Value]) -> String {
        let id = chunks[0]["id"].as_str().expect("chunk id").to_string();
        assert!(!id.is_empty());
        assert!(
            chunks.iter().all(|c| c["id"].as_str() == Some(id.as_str())),
            "every chunk carries the same id: {chunks:?}"
        );
        id
    }

    #[tokio::test]
    async fn a_streamed_realistic_chat_reports_usage_matching_non_streaming_including_cache_hits() {
        let state = realistic_state("http:realistic-usage-test", 3);
        let prompt = (0..32)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let post = |route, body: Value| {
            let state = Arc::clone(&state);
            async move { text_of(handle(route, state, Bytes::from(body.to_string())).await).await }
        };
        let chat = |stream: bool| {
            json!({"model": "mock-model", "messages": [{"role": "user", "content": prompt}],
                   "stream": stream, "stream_options": {"include_usage": true}})
        };

        let cold = sse_chunks(&post(Route::Chat, chat(true)).await);
        assert_eq!(cold.len(), 6, "role, 3 tokens, finish, usage: {cold:?}");
        let id1 = stream_id(&cold);
        assert_ne!(id1, "chatcmpl-mock");
        assert!(cold[..5].iter().all(|c| c.get("usage").is_none()));
        assert_eq!(cold[5]["object"], "chat.completion.chunk");
        assert_eq!(cold[5]["choices"], json!([]));
        assert_eq!(
            cold[5]["usage"],
            json!({"prompt_tokens": 32, "completion_tokens": 3, "total_tokens": 35,
                   "cached_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}})
        );

        let warm = sse_chunks(&post(Route::Chat, chat(true)).await);
        assert_eq!(warm.len(), 6);
        let id2 = stream_id(&warm);
        assert_ne!(id2, id1);
        assert_eq!(warm[5]["choices"], json!([]));
        assert_eq!(
            warm[5]["usage"]["prompt_tokens_details"]["cached_tokens"],
            16
        );

        let whole: Value = serde_json::from_str(&post(Route::Chat, chat(false)).await).unwrap();
        let id3 = whole["id"].as_str().unwrap().to_string();
        assert!(id3 != id1 && id3 != id2);
        assert_eq!(warm[5]["usage"], whole["usage"]);

        let cmpl = sse_chunks(
            &post(
                Route::Completions,
                json!({"model": "mock-model", "prompt": prompt, "stream": true,
                       "stream_options": {"include_usage": true}}),
            )
            .await,
        );
        assert_eq!(cmpl.len(), 5);
        let id4 = stream_id(&cmpl);
        assert_ne!(id4, id3);
        assert_eq!(cmpl[4]["object"], "text_completion");
        assert_eq!(cmpl[4]["choices"], json!([]));
        assert_eq!(cmpl[4]["usage"], whole["usage"]);

        let records = engine::records_since(0, 100_000);
        for (id, cached) in [(&id1, 0), (&id2, 16), (&id3, 16), (&id4, 16)] {
            let rec = records
                .iter()
                .find(|r| &r.request_id == id)
                .unwrap_or_else(|| panic!("{id} missing from /admin/requests"));
            assert_eq!((rec.prompt_tokens, rec.cached_tokens), (32, cached), "{id}");
        }
    }

    #[tokio::test]
    async fn a_streamed_realistic_chat_omits_usage_unless_requested() {
        let state = realistic_state("http:realistic-no-usage-test", 2);
        let send = |body: Value| {
            let state = Arc::clone(&state);
            async move {
                sse_chunks(
                    &text_of(handle(Route::Chat, state, Bytes::from(body.to_string())).await).await,
                )
            }
        };
        let a =
            send(json!({"messages": [{"role": "user", "content": "hi"}], "stream": true})).await;
        let b = send(
            json!({"messages": [{"role": "user", "content": "hi"}], "stream": true,
                            "stream_options": {"include_usage": false}}),
        )
        .await;
        for chunks in [&a, &b] {
            assert_eq!(
                chunks.len(),
                4,
                "role, 2 tokens and finish, no usage: {chunks:?}"
            );
            assert!(chunks.iter().all(|c| c.get("usage").is_none()));
        }
        let (id_a, id_b) = (stream_id(&a), stream_id(&b));
        assert_ne!(id_a, id_b);
        let records = engine::records_since(0, 100_000);
        assert!(records.iter().any(|r| r.request_id == id_a));
        assert!(records.iter().any(|r| r.request_id == id_b));
    }

    #[tokio::test]
    async fn a_canned_stream_reports_usage_only_when_requested() {
        let state = state_of(None, None, "http:canned-usage-test");
        for route in [Route::Chat, Route::Completions] {
            let role_offset = usize::from(matches!(route, Route::Chat));
            let without = Bytes::from(json!({"prompt": "hi", "stream": true}).to_string());
            let chunks =
                sse_chunks(&text_of(handle(route, Arc::clone(&state), without).await).await);
            assert_eq!(chunks.len(), role_offset + 3);
            assert!(chunks.iter().all(|c| c.get("usage").is_none()));

            let with = Bytes::from(
                json!({"prompt": "hi", "stream": true, "stream_options": {"include_usage": true}})
                    .to_string(),
            );
            let chunks = sse_chunks(&text_of(handle(route, Arc::clone(&state), with).await).await);
            assert_eq!(chunks.len(), role_offset + 4);
            assert_eq!(chunks[role_offset + 3]["choices"], json!([]));
            assert_eq!(
                chunks[role_offset + 3]["usage"],
                canned_answer(route, &state.cfg, 0, None)["usage"]
            );
        }
    }

    #[tokio::test]
    async fn an_http_worker_refuses_publisher_restarts_after_shutdown_and_abort() {
        let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind admin");
        let admin_port = admin_listener.local_addr().expect("addr").port();
        let (admin_stop, admin_stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let admin_server = tokio::spawn(crate::admin::serve_with_listener_until(
            Arc::new(Config::default()),
            admin_listener,
            async move {
                let _ = admin_stopped.await;
            },
        ));
        crate::tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.post(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let wait_live = async |name: String| {
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    if let Some(found) = engine::fleet_engines()
                        .into_iter()
                        .find(|e| e.name() == name && e.is_live())
                    {
                        return found;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("HTTP worker engine joins fleet")
        };

        for abort in [false, true] {
            let http_port = crate::kv_zmq::alloc_non_ephemeral_port(1);
            let listener = TcpListener::bind(("127.0.0.1", http_port))
                .await
                .expect("bind http");
            let cfg = Arc::new(Config {
                realistic: true,
                http_base_port: http_port,
                http_count: 1,
                ..Config::default()
            });
            let (stop, stopped) = oneshot::channel::<()>();
            #[expect(clippy::disallowed_methods, reason = "joined before returning")]
            let worker = tokio::spawn(serve_with_listener_until(
                Arc::clone(&cfg),
                listener,
                async move {
                    let _ = stopped.await;
                },
            ));
            let worker_name = format!("http:{http_port}");
            let old = wait_live(worker_name.clone()).await;

            let (status, body) = post(&format!("fault/{worker_name}/restart-publisher")).await;
            assert_eq!(status, 200, "abort={abort}: {body}");
            assert_eq!(old.fault_status().generation, 1);

            let want_gen;
            if abort {
                want_gen = 1;
                worker.abort();
                let err = tokio::time::timeout(Duration::from_secs(5), worker)
                    .await
                    .expect("aborted worker completes")
                    .expect_err("worker was cancelled");
                assert!(err.is_cancelled());
            } else {
                // Graceful shutdown keeps the engine live until in-flight HTTP requests finish.
                old.pause();
                let in_flight_http = http.clone();
                let req_url = format!("http://127.0.0.1:{http_port}/v1/chat/completions");
                #[expect(clippy::disallowed_methods, reason = "joined before returning")]
                let in_flight = tokio::spawn(async move {
                    let resp = in_flight_http
                        .post(req_url)
                        .json(&json!({
                            "model": "mock-model",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 2,
                            "stream": true,
                        }))
                        .send()
                        .await
                        .expect("in-flight response");
                    assert_eq!(resp.status(), StatusCode::OK);
                    resp.text().await.expect("stream body")
                });
                tokio::time::timeout(Duration::from_secs(5), async {
                    while old.in_flight() == 0 {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("request reaches engine");
                let _ = stop.send(());
                tokio::time::timeout(Duration::from_secs(5), async {
                    while tokio::net::TcpStream::connect(("127.0.0.1", http_port))
                        .await
                        .is_ok()
                    {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("listener closes on graceful shutdown");
                assert!(old.is_live(), "live while request is in flight");
                let (status, body) = post(&format!("fault/{worker_name}/restart-publisher")).await;
                assert_eq!(status, 200, "live during drain: {body}");
                want_gen = 2;
                assert_eq!(old.fault_status().generation, want_gen);
                old.resume();
                let body = tokio::time::timeout(Duration::from_secs(5), in_flight)
                    .await
                    .expect("in-flight finishes")
                    .expect("in-flight join");
                assert!(body.contains("[DONE]"), "{body}");
                tokio::time::timeout(Duration::from_secs(5), worker)
                    .await
                    .expect("worker stops")
                    .expect("worker join ok");
            }

            assert!(!old.is_live(), "abort={abort}: {worker_name} must retire");
            let err = old
                .restart_publisher()
                .await
                .expect_err("retired HTTP worker must refuse restart");
            assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
            let (status, why) = post(&format!("fault/{worker_name}/restart-publisher")).await;
            assert_eq!(status, 503, "abort={abort}: {why}");
            assert!(why.contains(&format!("{worker_name}: ")), "{why}");
            assert_eq!(old.fault_status().generation, want_gen);

            let listener2 = TcpListener::bind(("127.0.0.1", http_port))
                .await
                .expect("rebind http replacement");
            let (stop2, stopped2) = oneshot::channel::<()>();
            #[expect(clippy::disallowed_methods, reason = "joined before returning")]
            let worker2 = tokio::spawn(serve_with_listener_until(cfg, listener2, async move {
                let _ = stopped2.await;
            }));
            let live = wait_live(worker_name.clone()).await;
            let (status, body) = post(&format!("fault/{worker_name}/restart-publisher")).await;
            assert_eq!(status, 200, "abort={abort} replacement: {body}");
            let parsed: Value = serde_json::from_str(&body).expect("json");
            assert_eq!(parsed["workers"].as_array().expect("workers").len(), 1);
            assert_eq!(live.fault_status().generation, 1);
            assert_eq!(old.fault_status().generation, want_gen);

            let _ = stop2.send(());
            tokio::time::timeout(Duration::from_secs(5), worker2)
                .await
                .expect("replacement stops")
                .expect("replacement join ok");
            assert!(!live.is_live());
        }

        let _ = admin_stop.send(());
        tokio::time::timeout(Duration::from_secs(5), admin_server)
            .await
            .expect("admin stops")
            .expect("admin join ok");
    }

    #[tokio::test]
    async fn a_draining_http_worker_cannot_hide_a_stopped_same_port_replacement_and_resume_unblocks_drain(
    ) {
        let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind admin");
        let admin_port = admin_listener.local_addr().expect("addr").port();
        let (admin_stop, admin_stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let admin_server = tokio::spawn(crate::admin::serve_with_listener_until(
            Arc::new(Config::default()),
            admin_listener,
            async move {
                let _ = admin_stopped.await;
            },
        ));
        crate::tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.post(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let get = async |path: &str| {
            let url = format!("http://127.0.0.1:{admin_port}/admin/{path}");
            let answer = http.get(url).send().await.expect("admin response");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };

        let http_port = crate::kv_zmq::alloc_non_ephemeral_port(1);
        let listener1 = TcpListener::bind(("127.0.0.1", http_port))
            .await
            .expect("bind h1");
        let worker_name = format!("http:{http_port}");
        let cfg = Arc::new(Config {
            realistic: true,
            http_base_port: http_port,
            http_count: 1,
            ..Config::default()
        });
        let (stop1, stopped1) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let task1 = tokio::spawn(serve_with_listener_until(
            Arc::clone(&cfg),
            listener1,
            async move {
                let _ = stopped1.await;
            },
        ));
        let h1 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Some(e) = engine::fleet_engines()
                    .into_iter()
                    .find(|e| e.name() == worker_name && e.is_live())
                {
                    return e;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("h1 registers");

        assert_eq!(post(&format!("fault/{worker_name}/pause")).await.0, 200);
        assert!(h1.fault_status().paused);

        let in_flight_http = http.clone();
        let req_url = format!("http://127.0.0.1:{http_port}/v1/chat/completions");
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let in_flight = tokio::spawn(async move {
            let resp = in_flight_http
                .post(req_url)
                .json(&json!({
                    "model": "mock-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4,
                    "stream": true,
                }))
                .send()
                .await
                .expect("in-flight response");
            assert_eq!(resp.status(), StatusCode::OK);
            resp.text().await.expect("stream body")
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while h1.in_flight() == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("request reaches h1");

        let _ = stop1.send(());
        let listener2 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(l) = TcpListener::bind(("127.0.0.1", http_port)).await {
                    return l;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("h1 drops listener before drain ends");
        assert!(h1.is_live() && !task1.is_finished());

        let (stop2, stopped2) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let task2 = tokio::spawn(serve_with_listener_until(
            Arc::clone(&cfg),
            listener2,
            async move {
                let _ = stopped2.await;
            },
        ));
        let h2 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let found: Vec<Engine> = engine::fleet_engines()
                    .into_iter()
                    .filter(|e| e.name() == worker_name && e.is_live())
                    .collect();
                if found.len() == 2 {
                    return found.into_iter().last().expect("h2");
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("h2 registers");
        let _ = stop2.send(());
        tokio::time::timeout(Duration::from_secs(5), task2)
            .await
            .expect("h2 stops")
            .expect("join h2");
        assert!(!h2.is_live() && h1.is_live());

        let (s_one, why_one) = post(&format!("fault/{worker_name}/restart-publisher")).await;
        assert_eq!(s_one, 503, "{why_one}");
        assert!(why_one.contains(&format!("{worker_name}: ")), "{why_one}");
        assert_eq!(h1.fault_status().generation, 0);

        let (s_all, all_body) = get("fault/all").await;
        assert_eq!(s_all, 200, "{all_body}");
        let all_json: Value = serde_json::from_str(&all_body).expect("json");
        let rows: Vec<_> = all_json["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter(|w| w["worker"] == worker_name)
            .collect();
        assert_eq!(rows.len(), 1, "{all_body}");
        assert_eq!(
            rows[0]["paused"], false,
            "fault/all must select stopped h2, not paused draining h1: {all_body}"
        );

        let (s_res, res_body) = post(&format!("fault/{worker_name}/resume")).await;
        assert_eq!(s_res, 200, "{res_body}");
        let body = tokio::time::timeout(Duration::from_secs(5), in_flight)
            .await
            .expect("draining HTTP stream finishes after resume")
            .expect("in-flight join");
        let chunks = sse_chunks(&body);
        assert_eq!(
            chunks.len(),
            6,
            "role + 4 tokens + finish chunk: {chunks:?}"
        );
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(chunks[5]["choices"][0]["finish_reason"], "length");
        tokio::time::timeout(Duration::from_secs(5), task1)
            .await
            .expect("h1 finishes drain")
            .expect("join h1");
        assert!(!h1.is_live());

        let _ = admin_stop.send(());
        tokio::time::timeout(Duration::from_secs(5), admin_server)
            .await
            .expect("admin stops")
            .expect("admin join ok");
    }
}

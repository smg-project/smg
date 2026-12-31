use std::{
    collections::{BTreeMap, HashMap, HashSet},
    future::{pending, Future},
    sync::Arc,
    time::Duration,
};

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Value};
use tokio::{net::TcpListener, time::Instant};

use crate::{
    admin_ops::AdminOps,
    config::Config,
    engine::{self, locked, owner, Engine, ErrorCause, FaultScope, RequestFault},
    overrides::for_port,
    script, stated_load,
    zmq::{rank_output_counts, send_engine_dead},
};

struct AdminState {
    cfg: Arc<Config>,
}

fn router(state: Arc<AdminState>) -> Router {
    Router::new()
        .route("/admin/health", get(health))
        .route("/admin/fleet", get(fleet))
        .route("/admin/requests", get(requests))
        .route("/admin/received/{worker}", get(received))
        .route("/admin/cache/{worker}", get(cache))
        .route("/admin/reset", post(reset_all))
        .route("/admin/reset/{worker}", post(reset_one))
        .route("/admin/fault/{worker}", get(fault_status))
        .route("/admin/fault/{worker}/drop", post(fault_drop))
        .route("/admin/fault/{worker}/duplicate", post(fault_duplicate))
        .route("/admin/fault/{worker}/swap", post(fault_swap))
        .route("/admin/fault/{worker}/cut-streams", post(fault_cut_streams))
        .route("/admin/fault/{worker}/delay", post(fault_delay))
        .route("/admin/fault/{worker}/admit-delay", post(fault_admit_delay))
        .route("/admin/fault/{worker}/admit-rate", post(fault_admit_rate))
        .route("/admin/fault/{worker}/cold-shape", post(fault_cold_shape))
        .route("/admin/fault/{worker}/load-lag", post(fault_load_lag))
        .route("/admin/fault/{worker}/load-freeze", post(fault_load_freeze))
        .route(
            "/admin/fault/{worker}/restart-publisher",
            post(fault_restart_publisher),
        )
        .route("/admin/fault/{worker}/pause", post(fault_pause))
        .route("/admin/fault/{worker}/resume", post(fault_resume))
        .route("/admin/fault/{worker}/fail", post(fault_fail))
        .route("/admin/fault/{worker}/load-fail", post(fault_load_fail))
        .route("/admin/fault/{worker}/load-mute", post(fault_load_mute))
        .route("/admin/ops/{worker}", get(ops_status))
        .route(
            "/admin/load/{worker}",
            get(load_status).post(load_set).delete(load_clear),
        )
        .route("/admin/truth", get(truth_served))
        .route("/admin/truth/{worker}", post(truth_prompt))
        .route(
            "/admin/script/{worker}",
            get(script_status).post(script_enqueue).delete(script_clear),
        )
        .route("/admin/serving/{port}", get(serving_get).post(serving_set))
        .route("/admin/zmq/{worker}", get(zmq_rank))
        .route("/admin/zmq/{worker}/engine-dead", post(zmq_engine_dead))
        .route("/admin/info/{port}", get(info_get).post(info_patch))
        .with_state(state)
}

async fn serving_get(Path(port): Path<u16>) -> Json<Value> {
    Json(json!({ "port": port, "serving": for_port(port).serving() }))
}

async fn serving_set(Path(port): Path<u16>, Json(body): Json<Value>) -> Response {
    match body.get("serving").and_then(Value::as_bool) {
        Some(serving) => {
            for_port(port).set_serving(serving);
            Json(json!({ "port": port, "serving": serving })).into_response()
        }
        None => (StatusCode::BAD_REQUEST, "body: {\"serving\": true|false}").into_response(),
    }
}

async fn info_get(Path(port): Path<u16>) -> Json<Value> {
    Json(Value::Object(for_port(port).info().into_iter().collect()))
}

async fn info_patch(Path(port): Path<u16>, Json(body): Json<Value>) -> Response {
    match body.as_object() {
        Some(patch) => {
            let overrides = for_port(port);
            overrides.patch_info(patch);
            Json(Value::Object(overrides.info().into_iter().collect())).into_response()
        }
        None => (StatusCode::BAD_REQUEST, "body: a JSON object").into_response(),
    }
}

async fn script_enqueue(Path(worker): Path<String>, Json(body): Json<Value>) -> Response {
    let items: Vec<&Value> = match &body {
        Value::Array(items) => items.iter().collect(),
        one => vec![one],
    };
    let mut answers = Vec::with_capacity(items.len());
    for (n, item) in items.into_iter().enumerate() {
        match script::Answer::parse(item) {
            Ok(scripted) => answers.push(scripted),
            Err(why) => {
                return (StatusCode::BAD_REQUEST, format!("answer {n}: {why}")).into_response()
            }
        }
    }
    worker_state(script::enqueue(&worker, answers))
}

async fn script_status(Path(worker): Path<String>) -> Response {
    worker_state(script::status(&worker))
}

async fn script_clear(Path(worker): Path<String>) -> Response {
    worker_state(script::clear(&worker))
}

fn worker_state(state: Option<Value>) -> Response {
    match state {
        Some(state) => Json(state).into_response(),
        None => (StatusCode::NOT_FOUND, "unknown worker").into_response(),
    }
}

async fn load_status(Path(worker): Path<String>) -> Response {
    worker_state(stated_load::status(&worker))
}

async fn load_set(Path(worker): Path<String>, Json(body): Json<Value>) -> Response {
    replace_load(&worker, Some(body))
}

async fn load_clear(Path(worker): Path<String>) -> Response {
    replace_load(&worker, None)
}

fn replace_load(worker: &str, body: Option<Value>) -> Response {
    match stated_load::replace(worker, body) {
        Ok(state) => worker_state(state),
        Err(why) => (StatusCode::BAD_REQUEST, why).into_response(),
    }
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
            tracing::error!("admin bind {host}:{port} failed: {e}");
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
    let state = Arc::new(AdminState { cfg });
    if let Err(e) = axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown)
        .await
    {
        tracing::error!("admin server stopped: {e}");
    }
}

async fn health() -> &'static str {
    "ok"
}

fn find(name: &str) -> Option<Engine> {
    select(name).ok()?.into_iter().find(|e| e.name() == name)
}

fn is_engine_of(worker: &str, engine: &str) -> bool {
    engine
        .strip_prefix(worker)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(":r"))
}

fn select(worker: &str) -> Result<Vec<Engine>, Response> {
    select_from(engine::fleet_engines(), worker, false)
}

fn select_from(v: Vec<Engine>, worker: &str, drain: bool) -> Result<Vec<Engine>, Response> {
    let g = |e: &Engine| locked(e.controls()).group;
    let r: Vec<_> = v.iter().map(|e| (e, e.name(), e.is_live(), g(e))).collect();
    let t = |w, g| !r.iter().any(|&(_, o, _, h)| h > g && owner(o) == w);
    let up = |n, g| r.iter().any(|&(_, o, l, h)| l && h == g && o == n);
    let ok = |&&(_, n, l, g): &&_| (drain && l) || (t(owner(n), g) && (l || !up(n, g)));
    let mut engines: Vec<_> = r.iter().filter(ok).map(|&(e, ..)| e.clone()).collect();
    if worker != "all" {
        engines.retain(|e| is_engine_of(worker, e.name()));
        if engines.is_empty() {
            return Err((StatusCode::NOT_FOUND, "unknown worker").into_response());
        }
    }
    Ok(engines)
}

fn status_json(e: &Engine) -> Value {
    let s = e.fault_status();
    let fail = s.fail;
    let (fail_pending, fail_secs_left) = match fail.as_ref().map(|f| f.scope) {
        Some(FaultScope::Requests(n)) => (Some(n), None),
        Some(FaultScope::Until(at)) => (
            None,
            Some(at.saturating_duration_since(Instant::now()).as_secs_f64()),
        ),
        Some(FaultScope::Open) | None => (None, None),
    };
    let fail_error = fail.as_ref().and_then(|f| f.error.as_ref());
    json!({
        "worker": e.name(),
        "drop_pending": s.drop_pending,
        "drop_unreplayable_pending": s.drop_unreplayable_pending,
        "dropped_total": s.dropped_total,
        "dropped_unreplayable_total": s.dropped_unreplayable_total,
        "duplicate_pending": s.duplicate_pending,
        "duplicated_total": s.duplicated_total,
        "swap_pending": s.swap_pending,
        "swap_waiting": s.swap_waiting,
        "swapped_total": s.swapped_total,
        "stream_cuts": s.stream_cuts,
        "delay_ms": s.delay_ms,
        "admit_delay_ms": s.admit_delay_ms,
        "admit_per_sec": s.admit_per_sec,
        "cold_shape_ms": s.cold_shape_ms,
        "load_lag_ms": s.load_lag_ms,
        "load_frozen": s.load_frozen,
        "paused": s.paused,
        "generation": s.generation,
        "restarts": s.restarts,
        "replay_page_cap": s.replay_page_cap,
        "replay_drop_pending": s.replay_drop_pending,
        "replay_dropped_total": s.replay_dropped_total,
        "fail_status": fail.as_ref().map_or(0, |f| f.status),
        "fail_pending": fail_pending,
        "fail_secs_left": fail_secs_left,
        "fail_after_tokens": fail.as_ref().and_then(|f| f.after_tokens),
        "fail_finish_error": fail.as_ref().is_some_and(|f| f.finish_error),
        "fail_error_code": fail_error.map(|e| e.code.as_str()),
        "fail_error_message": fail_error.map(|e| e.message.as_str()),
        "fail_error_retryable": fail_error.map(|e| e.retryable),
        "fail_stall_ms": fail.as_ref().map_or(0, |f| f.stall.as_millis() as u64),
        "failed_total": s.failed_total,
        "cut_total": s.cut_total,
        "stalled_total": s.stalled_total,
        "load_fail_status": s.load_fail_status,
        "load_muted": s.load_muted,
    })
}

fn param<T: std::str::FromStr>(q: &HashMap<String, String>, name: &str) -> Result<T, Response> {
    q.get(name).and_then(|v| v.parse().ok()).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            format!("missing or invalid query parameter {name}"),
        )
            .into_response()
    })
}

fn optional<T: std::str::FromStr>(
    q: &HashMap<String, String>,
    name: &str,
) -> Result<Option<T>, String> {
    match q.get(name) {
        None => Ok(None),
        Some(v) => v
            .parse()
            .map(Some)
            .map_err(|_| format!("invalid query parameter {name}: {v}")),
    }
}

fn check_status(status: u16) -> Result<(), String> {
    if status == 0 || (400..=599).contains(&status) {
        return Ok(());
    }
    Err(format!(
        "status must be 0 or an error status (400-599), got {status}"
    ))
}

fn fail_query(q: &HashMap<String, String>) -> Result<Option<RequestFault>, String> {
    let status: u16 = optional(q, "status")?.unwrap_or(0);
    let count: Option<u32> = optional(q, "count")?;
    let secs: Option<f64> = optional(q, "secs")?;
    let mut after_tokens: Option<u32> = optional(q, "after_tokens")?;
    let stall_ms: u64 = optional(q, "stall_ms")?.unwrap_or(0);
    let finish_error = match q.get("finish").map(String::as_str) {
        None => false,
        Some("error") => true,
        Some(other) => return Err(format!("finish must be \"error\", got {other}")),
    };
    let error_code = q.get("error_code").map(String::as_str);
    let error_message = q.get("error_message").map(String::as_str);
    let error_retryable: Option<bool> = optional(q, "error_retryable")?;
    check_status(status)?;
    if finish_error {
        after_tokens = Some(after_tokens.unwrap_or(0));
    } else if status == 0 && after_tokens.is_some() {
        return Err("after_tokens needs a status to cut the stream with".to_string());
    }
    let error = match error_code {
        None => {
            if error_message.is_some() {
                return Err("error_message requires error_code".to_string());
            }
            if error_retryable.is_some() {
                return Err("error_retryable requires error_code".to_string());
            }
            None
        }
        Some("") => return Err("error_code must not be empty".to_string()),
        Some(code) => {
            if status == 0 && !finish_error {
                return Err("error_code needs a status or finish=error".to_string());
            }
            Some(ErrorCause {
                code: code.to_string(),
                message: error_message.unwrap_or("injected").to_string(),
                retryable: error_retryable.unwrap_or(false),
            })
        }
    };
    if status == 0 && stall_ms == 0 && !finish_error {
        return Ok(None);
    }
    let scope = match (count, secs) {
        (Some(_), Some(_)) => return Err("count and secs exclude each other".to_string()),
        (Some(0), None) => return Err("count must be at least 1".to_string()),
        (Some(n), None) => FaultScope::Requests(n),
        (None, Some(t)) if t.is_finite() && t > 0.0 => Duration::try_from_secs_f64(t)
            .ok()
            .and_then(|d| Instant::now().checked_add(d))
            .map(FaultScope::Until)
            .ok_or_else(|| format!("secs out of range, got {t}"))?,
        (None, Some(t)) => return Err(format!("secs must be positive, got {t}")),
        (None, None) => FaultScope::Open,
    };
    Ok(Some(RequestFault {
        status,
        stall: Duration::from_millis(stall_ms),
        after_tokens,
        finish_error,
        error,
        scope,
    }))
}

async fn fleet(State(state): State<Arc<AdminState>>) -> Json<Value> {
    let mut fleet = json!({ "workers": fleet_rows(&state.cfg) });
    if state.cfg.engine.global_l3_blocks > 0 {
        let (blocks, restored_tokens) = engine::global_l3_stats();
        fleet["global_l3"] = json!({ "blocks": blocks, "restored_tokens": restored_tokens });
    }
    Json(fleet)
}

fn fleet_rows(cfg: &Config) -> Vec<Value> {
    let engines = engine::fleet_engines();
    let mut listed = vec![false; engines.len()];
    let mut rows = Vec::with_capacity(engines.len());
    // HTTP and gRPC register counts before names. Read names first so one registry
    // read finds the counts for all those canned listeners.
    let workers = script::registered();
    let received: HashMap<String, u64> = if cfg.realistic {
        HashMap::new()
    } else {
        AdminOps::all()
            .iter()
            .map(|ops| (ops.name().to_string(), ops.requests()))
            .collect()
    };
    for worker in workers {
        let mut found = false;
        for (index, e) in engines.iter().enumerate() {
            if is_engine_of(&worker, e.name()) {
                rows.push(engine_row(e, cfg));
                listed[index] = true;
                found = true;
            }
        }
        if !found && !cfg.realistic {
            let mut row = json!({ "worker": worker, "engine": "canned" });
            if let Some(requests) = received.get(&worker) {
                row["requests"] = json!(requests);
            }
            rows.push(row);
        }
    }
    for (index, e) in engines.iter().enumerate() {
        if !listed[index] {
            rows.push(engine_row(e, cfg));
        }
    }
    rows
}

fn engine_row(e: &Engine, cfg: &Config) -> Value {
    let load = e.load_truth();
    json!({
        "worker": e.name(),
        "engine": "realistic",
        "cache_blocks": e.cache_len(),
        "block_size": cfg.engine.block_size,
        "num_running_reqs": load.num_running_reqs,
        "num_waiting_reqs": load.num_waiting_reqs,
        "num_waiting_uncached_tokens": load.num_waiting_uncached_tokens,
        "token_usage": load.token_usage,
        "cache_hit_rate": load.cache_hit_rate,
        "num_cached_blocks": load.num_cached_blocks,
        "num_preemptions": load.num_preemptions,
        "num_kv_batches": load.num_kv_batches,
    })
}

fn page_params(q: &HashMap<String, String>) -> (u64, usize) {
    let since = q.get("since").and_then(|v| v.parse().ok()).unwrap_or(0u64);
    let limit = q
        .get("limit")
        .and_then(|v| v.parse().ok())
        .unwrap_or(100_000usize);
    (since, limit)
}

async fn received(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !script::knows(&worker) {
        return (StatusCode::NOT_FOUND, "unknown worker").into_response();
    }
    let (since, limit) = page_params(&q);
    let records = AdminOps::received(&worker, since, limit);
    let next = records.last().map(|r| r.seq).unwrap_or(since);
    Json(json!({ "records": records, "next": next })).into_response()
}

async fn requests(Query(q): Query<HashMap<String, String>>) -> Json<Value> {
    let (since, limit) = page_params(&q);
    let records = engine::records_since(since, limit);
    let next = records.last().map(|r| r.seq).unwrap_or(since);
    let rows: Vec<Value> = records
        .iter()
        .map(|r| {
            json!({
                "seq": r.seq,
                "request_id": r.request_id,
                "worker": r.worker,
                "prompt_tokens": r.prompt_tokens,
                "cached_tokens": r.cached_tokens,
                "restored_tokens": r.restored_tokens,
                "oracle_tokens": r.oracle_tokens,
                "queued_ms": r.queued_ms,
                "running_at_admit": r.running_at_admit,
                "waiting_at_admit": r.waiting_at_admit,
                "admitted_unix_ms": r.admitted_unix_ms,
            })
        })
        .collect();
    Json(json!({
        "records": rows,
        "next": next,
        "injected_failures": injected_failures(),
    }))
}

fn injected_failures() -> Value {
    let workers: serde_json::Map<String, Value> = engine::fleet_engines()
        .iter()
        .map(|e| {
            let s = e.fault_status();
            (
                e.name().to_string(),
                json!({ "failed": s.failed_total, "cut": s.cut_total }),
            )
        })
        .collect();
    Value::Object(workers)
}

/// A rank name is required (`all` is invalid). Counts start at connection and survive resets.
async fn zmq_rank(Path(worker): Path<String>) -> Response {
    match rank_output_counts(&worker) {
        Some(counts) => {
            let (batch_messages, outputs) = counts.read();
            let (parks, wakes, wave) = counts.waves();
            Json(json!({
                "worker": worker,
                "batch_messages": batch_messages,
                "outputs": outputs,
                "parks": parks,
                "wakes": wakes,
                "wave": wave,
            }))
            .into_response()
        }
        None => (StatusCode::NOT_FOUND, "unknown ZMQ rank").into_response(),
    }
}

async fn zmq_engine_dead(Path(worker): Path<String>) -> Response {
    if send_engine_dead(&worker) {
        Json(json!({ "worker": worker, "dead": true })).into_response()
    } else {
        (StatusCode::NOT_FOUND, "unknown ZMQ rank").into_response()
    }
}

async fn cache(Path(worker): Path<String>) -> Response {
    match find(&worker) {
        Some(e) => {
            let mut keys = e.cache_keys();
            keys.sort_unstable();
            Json(json!({ "worker": worker, "blocks": keys })).into_response()
        }
        None => (StatusCode::NOT_FOUND, "unknown worker").into_response(),
    }
}

async fn reset_one(Path(worker): Path<String>) -> Response {
    if worker == "all" {
        return reset_all().await.into_response();
    }
    if worker.starts_with("http:") {
        let reset = AdminOps::find(&worker)
            .and_then(|ops| ops.reset_http().map(|name| json!({ "reset": [name] })));
        return worker_state(reset);
    }
    match select(&worker) {
        Ok(engines) => reset_fleet(&engines, &[]).into_response(),
        Err(response) => response,
    }
}

async fn ops_status(Path(worker): Path<String>) -> Response {
    if worker == "all" {
        let workers: Vec<Value> = AdminOps::all().iter().map(|ops| ops.status()).collect();
        return Json(json!({ "workers": workers })).into_response();
    }
    match AdminOps::find(&worker) {
        Some(ops) => Json(ops.status()).into_response(),
        None => (StatusCode::NOT_FOUND, "unknown worker").into_response(),
    }
}

async fn reset_all() -> Json<Value> {
    let mut engines = engine::fleet_engines();
    engines.extend(engine::oracle_only_engines());
    reset_fleet(&engines, &AdminOps::all())
}

fn reset_fleet(engines: &[Engine], workers: &[Arc<AdminOps>]) -> Json<Value> {
    let http: Vec<_> = workers.iter().filter_map(|ops| ops.reset_http()).collect();
    let handled: HashSet<_> = http.iter().copied().collect();
    for engine in engines {
        if !handled.contains(engine.name()) {
            engine.reset();
        }
    }
    let mut seen = HashSet::new();
    let names: Vec<_> = engines
        .iter()
        .map(Engine::name)
        .chain(http)
        .filter(|name| seen.insert(*name))
        .collect();
    Json(json!({ "reset": names }))
}

async fn fault_status(Path(worker): Path<String>) -> Response {
    match select(&worker) {
        Ok(engines) => {
            let workers: Vec<Value> = engines.iter().map(status_json).collect();
            Json(json!({ "workers": workers })).into_response()
        }
        Err(response) => response,
    }
}

async fn fault_drop(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let batches: u32 = match param(&q, "batches") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_drop(batches))
}

async fn fault_duplicate(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let batches: u32 = match param(&q, "batches") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_duplicate(batches))
}

async fn fault_swap(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let pairs: u32 = match param(&q, "pairs") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_swap(pairs))
}

async fn fault_cut_streams(Path(worker): Path<String>) -> Response {
    apply(&worker, Engine::fault_cut_streams)
}

async fn fault_delay(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let ms: u64 = match param(&q, "ms") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_delay_ms(ms))
}

async fn fault_admit_delay(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let ms: u64 = match param(&q, "ms") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_admit_delay_ms(ms))
}

async fn fault_cold_shape(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let ms: u64 = match param(&q, "ms") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_cold_shape_ms(ms))
}

async fn fault_load_lag(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let ms: u64 = match param(&q, "ms") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_load_lag_ms(ms))
}

async fn fault_load_freeze(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let on: bool = match param(&q, "on") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_load_freeze(on))
}

async fn fault_admit_rate(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let per_sec: u64 = match param(&q, "per_sec") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_admit_per_sec(per_sec))
}

async fn fault_restart_publisher(Path(worker): Path<String>) -> Response {
    match select(&worker) {
        Ok(engines) => {
            // Asked together, so no rank's 2 s starts only after another rank's wait.
            let r = futures::future::join_all(engines.iter().map(Engine::restart_publisher)).await;
            let (mut timeout, mut why) = (false, String::new());
            for (e, err) in std::iter::zip(&engines, r).filter_map(|(e, a)| Some((e, a.err()?))) {
                timeout |= err.kind() == std::io::ErrorKind::TimedOut;
                why.push_str(&format!("{}: restart not confirmed: {err}\n", e.name()));
            }
            if !why.is_empty() {
                let s = timeout.then_some(StatusCode::GATEWAY_TIMEOUT);
                return (s.unwrap_or(StatusCode::SERVICE_UNAVAILABLE), why).into_response();
            }
            let workers: Vec<Value> = engines.iter().map(status_json).collect();
            Json(json!({ "workers": workers })).into_response()
        }
        Err(response) => response,
    }
}

async fn fault_pause(Path(worker): Path<String>) -> Response {
    apply(&worker, Engine::pause)
}

async fn fault_fail(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let fault = match fail_query(&q) {
        Ok(fault) => fault,
        Err(why) => return (StatusCode::BAD_REQUEST, why).into_response(),
    };
    apply(&worker, |e| _ = e.fault_fail(fault.clone()))
}

async fn fault_load_fail(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let status: u16 = match param(&q, "status") {
        Ok(v) => v,
        Err(response) => return response,
    };
    if let Err(why) = check_status(status) {
        return (StatusCode::BAD_REQUEST, why).into_response();
    }
    apply(&worker, |e| _ = e.fault_load_fail(status))
}

async fn fault_load_mute(
    Path(worker): Path<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let on: bool = match param(&q, "on") {
        Ok(v) => v,
        Err(response) => return response,
    };
    apply(&worker, |e| e.fault_load_mute(on))
}

async fn fault_resume(Path(worker): Path<String>) -> Response {
    apply_in(&worker, true, Engine::resume)
}

fn apply(worker: &str, hook: impl Fn(&Engine)) -> Response {
    apply_in(worker, false, hook)
}

fn apply_in(worker: &str, drain: bool, hook: impl Fn(&Engine)) -> Response {
    match select_from(engine::fleet_engines(), worker, drain) {
        Ok(engines) => {
            for e in &engines {
                hook(e);
            }
            let workers: Vec<Value> = engines.iter().map(status_json).collect();
            Json(json!({ "workers": workers })).into_response()
        }
        Err(response) => response,
    }
}

async fn truth_prompt(Path(worker): Path<String>, Json(body): Json<Value>) -> Response {
    let Some(token_ids) = body.get("token_ids").and_then(Value::as_array).map(|ids| {
        ids.iter()
            .filter_map(Value::as_u64)
            .map(|t| u32::try_from(t).unwrap_or(u32::MAX))
            .collect::<Vec<u32>>()
    }) else {
        return (StatusCode::BAD_REQUEST, "body needs token_ids: [u32]").into_response();
    };
    match select(&worker) {
        Ok(engines) => {
            let workers: Vec<Value> = engines
                .iter()
                .map(|e| {
                    let truth = e.cached_tokens_for(&token_ids);
                    json!({
                        "worker": e.name(),
                        "cached_tokens": truth.cached_tokens,
                        "cached_blocks": truth.cached_blocks,
                        "restored_tokens": truth.restored_tokens,
                        "block_size": truth.block_size,
                        "prompt_tokens": token_ids.len(),
                    })
                })
                .collect();
            Json(json!({ "workers": workers })).into_response()
        }
        Err(response) => response,
    }
}

async fn truth_served() -> Json<Value> {
    let mut totals: BTreeMap<String, (u64, u64, u64, u64, u64)> = BTreeMap::new();
    for r in engine::records_since(0, usize::MAX) {
        let t = totals.entry(r.worker).or_insert((0, 0, 0, 0, 0));
        t.0 += 1;
        t.1 += u64::from(r.prompt_tokens);
        t.2 += u64::from(r.cached_tokens);
        t.3 += u64::from(r.oracle_tokens);
        t.4 += u64::from(r.restored_tokens);
    }
    let injected: BTreeMap<String, (u64, u64)> = engine::fleet_engines()
        .iter()
        .map(|e| {
            let s = e.fault_status();
            (e.name().to_string(), (s.failed_total, s.cut_total))
        })
        .collect();
    for worker in injected.keys() {
        totals.entry(worker.clone()).or_insert((0, 0, 0, 0, 0));
    }
    let workers: Vec<Value> = totals
        .iter()
        .map(|(worker, (requests, prompt, cached, oracle, restored))| {
            let (failed, cut) = injected.get(worker).copied().unwrap_or((0, 0));
            json!({
                "worker": worker,
                "requests": requests,
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "oracle_tokens": oracle,
                "restored_tokens": restored,
                "injected_failures": failed,
                "cut_streams": cut,
            })
        })
        .collect();
    Json(json!({ "workers": workers }))
}

#[cfg(test)]
mod tests {
    use tokio::sync::{mpsc, oneshot};

    use super::*;
    use crate::{
        config::Role,
        engine::{GenEvent, NewRequest},
        grpc::serve_with_listener,
        tls::install_crypto_provider,
    };

    async fn cached_tokens(engine: &Engine) -> u32 {
        let (events, mut answers) = mpsc::unbounded_channel();
        engine.submit(NewRequest {
            request_id: "cache".to_string(),
            prompt_token_ids: vec![1; 32],
            max_new: 1,
            choice: 0,
            events,
        });
        match answers.recv().await.expect("the engine answers") {
            GenEvent::Token { cached_tokens, .. } | GenEvent::Done { cached_tokens, .. } => {
                cached_tokens
            }
        }
    }

    #[tokio::test]
    async fn fleet_reset_includes_a_replacement_after_the_engine_snapshot() {
        let (ops, _, _) = AdminOps::register_http(18_101);
        let name = ops.name();
        let snapshot = [
            ops.start_http_engine(Default::default()),
            Engine::spawn_named(Default::default(), "grpc:other:r0".to_string(), false),
        ];
        let (_, current, _) = AdminOps::register_http(18_101);
        let replacement = ops.start_http_engine(Default::default());
        let engines = [
            ("draining listener", &snapshot[0]),
            ("gRPC rank", &snapshot[1]),
            ("replacement", &replacement),
        ];
        for (label, engine) in engines {
            assert_eq!(cached_tokens(engine).await, 0, "{label}");
            assert!(cached_tokens(engine).await > 0, "{label}");
        }
        ops.count_request();
        current.admit();
        current.finish();
        assert_eq!(ops.status()["peak_in_flight"], 1);

        let workers = [Arc::clone(&ops), AdminOps::register("grpc:other")];
        let Json(result) = reset_fleet(&snapshot, &workers);
        assert_eq!(result["reset"], json!([name, "grpc:other:r0"]));
        assert_eq!(ops.status()["peak_in_flight"], 0);
        for (label, engine) in engines {
            assert_eq!(cached_tokens(engine).await, 0, "{label}");
        }
    }

    fn query(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect()
    }

    #[tokio::test]
    async fn a_listener_that_cannot_bind_its_bootstrap_port_never_joins_the_fleet() {
        let taken = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port to occupy");
        let taken_port = taken.local_addr().expect("address").port();
        // Process-wide registries retain names from earlier tests. Pick an unused name and
        // keep the port bound until handing it to the worker so another test cannot take it.
        let (listener, port) = loop {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("the worker's port");
            let port = listener.local_addr().expect("address").port();
            let name = format!("grpc:{port}");
            let known = script::registered().contains(&name)
                || engine::fleet_engines().iter().any(|e| e.name() == name);
            if !known {
                break (listener, port);
            }
        };
        let cfg = Arc::new(Config {
            host: "127.0.0.1".to_string(),
            grpc_base_port: port,
            grpc_count: 1,
            realistic: true,
            role: Some(Role::Prefill),
            bootstrap_base_port: Some(taken_port),
            ..Config::default()
        });
        tokio::time::timeout(
            Duration::from_secs(10),
            serve_with_listener(Arc::clone(&cfg), listener),
        )
        .await
        .expect("the worker stops at the bootstrap bind");
        let name = format!("grpc:{port}");
        assert!(
            !script::registered().contains(&name),
            "a worker that never served is registered"
        );
        assert!(
            engine::fleet_engines().iter().all(|e| e.name() != name),
            "a worker that never served spawned its engine"
        );
        assert!(
            fleet_rows(&cfg).iter().all(|row| row["worker"] != name),
            "a worker that never served is listed: {:?}",
            fleet_rows(&cfg)
        );
        drop(taken);
    }

    #[tokio::test]
    async fn the_admin_api_serves_a_listener_the_caller_bound_until_its_shutdown() {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the admin listener");
        let port = listener.local_addr().expect("address").port();
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "the server task is joined at the end of the test"
        )]
        let server = tokio::spawn(serve_with_listener_until(
            Arc::new(Config::default()),
            listener,
            async {
                let _ = stopped.await;
            },
        ));
        install_crypto_provider();
        #[expect(
            clippy::disallowed_methods,
            reason = "a test's client; the process TLS crypto provider is installed first"
        )]
        let http = reqwest::Client::new();
        let health = http
            .get(format!("http://127.0.0.1:{port}/admin/health"))
            .send()
            .await
            .expect("the admin API answers on the port read back");
        assert_eq!(health.text().await.expect("the body"), "ok");
        stop.send(()).expect("the server waits on its shutdown");
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the server stops at its shutdown")
            .expect("the server task");
    }

    #[tokio::test]
    async fn a_taken_admin_port_stops_the_server_before_it_serves() {
        let taken = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port to occupy");
        let port = taken.local_addr().expect("address").port();
        tokio::time::timeout(
            Duration::from_secs(10),
            serve_until(
                Arc::new(Config::default()),
                "127.0.0.1".to_string(),
                port,
                pending(),
            ),
        )
        .await
        .expect("the server stops at the bind");
        drop(taken);
    }

    #[tokio::test]
    async fn a_workers_name_addresses_each_of_its_ranks() {
        let ranks = ["grpc:hooked-dp:r0", "grpc:hooked-dp:r1"]
            .map(|name| Engine::spawn_named(engine::EngineParams::default(), name.into(), true));
        let paused = || ranks.each_ref().map(|rank| rank.fault_status().paused);
        let answer = fault_pause(Path("grpc:hooked-dp".to_string())).await;
        assert_eq!(
            answer.status(),
            StatusCode::OK,
            "the name of the worker reaches its ranks"
        );
        assert_eq!(paused(), [true, true]);
        let answer = fault_resume(Path("grpc:hooked-dp:r1".to_string())).await;
        assert_eq!(answer.status(), StatusCode::OK);
        assert_eq!(paused(), [true, false]);
        let answer = fault_resume(Path("grpc:hooked".to_string())).await;
        assert_eq!(answer.status(), StatusCode::NOT_FOUND);
        assert_eq!(paused(), [true, false]);
        fault_resume(Path("grpc:hooked-dp".to_string())).await;
        assert_eq!(paused(), [false, false]);

        assert!(find("grpc:hooked-dp:r0").is_some() && find("grpc:hooked-dp:r1").is_some());
        let (st, body) = response_parts(fault_status(Path("grpc:hooked-dp".into())).await).await;
        let v: Value = serde_json::from_str(&body).expect("json");
        let names: Vec<_> = v["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter_map(|w| w["worker"].as_str())
            .collect();
        assert_eq!(
            (st, names),
            (
                StatusCode::OK,
                vec!["grpc:hooked-dp:r0", "grpc:hooked-dp:r1"]
            )
        );
        let (p0, r0_path) = (
            Path("grpc:hooked-dp:r0".into()),
            Path("grpc:hooked-dp:r0".into()),
        );
        assert_eq!(fault_pause(p0).await.status(), StatusCode::OK);
        assert_eq!(paused(), [true, false]);
        assert_eq!(fault_resume(r0_path).await.status(), StatusCode::OK);
        assert_eq!(paused(), [false, false]);
        assert_eq!(restart("grpc:hooked-dp:r0").await.0, StatusCode::OK);
        assert_eq!(ranks.each_ref().map(gen_of), [1, 0]);
        assert_eq!(restart("grpc:hooked-dp:r1").await.0, StatusCode::OK);
        assert_eq!(ranks.each_ref().map(gen_of), [1, 1]);
        let g0 = locked(ranks[0].controls()).group;
        assert!(g0 > 0 && locked(ranks[1].controls()).group == g0);
    }

    fn gen_of(e: &Engine) -> u64 {
        e.fault_status().generation
    }

    fn spawn_reg(name: &str) -> Engine {
        Engine::spawn_named(Default::default(), name.into(), true)
    }

    fn spawn_bound(name: &str) -> Engine {
        let e = Engine::spawn_named(Default::default(), name.into(), false);
        Engine::register_group(std::slice::from_ref(&e));
        e
    }

    #[tokio::test]
    async fn a_retired_listener_never_hides_a_standalone_spawn_named_replacement() {
        for w in ["grpc:retired-standalone", "http:retired-standalone"] {
            let old = spawn_bound(w);
            let old_group = locked(old.controls()).group;
            old.retire_from_oracle();
            assert_eq!(restart(w).await.0, StatusCode::SERVICE_UNAVAILABLE);

            let live = spawn_reg(w);
            let (st, body) = restart(w).await;
            assert_eq!(st, StatusCode::OK, "{w}: {body}");
            assert!(old_group > 0 && locked(live.controls()).group > old_group);
            assert_eq!((gen_of(&live), gen_of(&old)), (1, 0));
            live.retire_from_oracle();
        }

        let dp = "grpc:retired-dp-standalone";
        let old_dp =
            [0, 1].map(|r| Engine::spawn_named(Default::default(), format!("{dp}:r{r}"), false));
        Engine::register_group(&old_dp);
        old_dp.iter().for_each(Engine::retire_from_oracle);
        assert_eq!(restart(dp).await.0, StatusCode::SERVICE_UNAVAILABLE);

        let r0 = spawn_reg(&format!("{dp}:r0"));
        let r1 = spawn_reg(&format!("{dp}:r1"));
        let g = locked(r0.controls()).group;
        assert!(g > locked(old_dp[0].controls()).group && locked(r1.controls()).group == g);
        let (st, body) = restart(dp).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(
            ([gen_of(&r0), gen_of(&r1)], old_dp.each_ref().map(gen_of)),
            ([1, 1], [0, 0])
        );
        r0.retire_from_oracle();
        r1.retire_from_oracle();
    }

    async fn restart(worker: &str) -> (StatusCode, String) {
        response_parts(fault_restart_publisher(Path(worker.to_string())).await).await
    }

    fn hold_for(rank: &Engine, ms: u64) -> mpsc::UnboundedReceiver<GenEvent> {
        rank.fault_cold_shape_ms(ms);
        let (events, answers) = mpsc::unbounded_channel();
        rank.submit(NewRequest {
            request_id: "cold".into(),
            prompt_token_ids: vec![1; 32],
            max_new: 1,
            choice: 0,
            events,
        });
        answers
    }

    fn spawn_stopped_in(name: String, register: bool) -> Engine {
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("rt");
            rt.block_on(async { Engine::spawn_named(Default::default(), name, register) })
        })
        .join()
        .expect("runtime ends")
    }

    #[tokio::test]
    async fn select_from_scopes_rebinds_drains_and_replacements() {
        let sel =
            |v: &[&Engine], w: &str, d| select_from(v.iter().map(|&e| e.clone()).collect(), w, d);
        let name = "grpc:stopped-replaced";
        let old = spawn_stopped_in(name.into(), true);
        let (st, why) = restart(name).await;
        assert!(st == StatusCode::SERVICE_UNAVAILABLE && why.contains("the engine has stopped"));
        assert_eq!(gen_of(&old), 0);

        let live = spawn_reg(name);
        let (st, body) = restart(name).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(
            (&v["workers"][0]["worker"], &v["workers"][0]["generation"]),
            (&json!(name), &json!(1))
        );
        assert_eq!((gen_of(&live), gen_of(&old)), (1, 0));
        assert!(find(name).is_some_and(|e| e.is_live()));
        assert!(sel(&[&live, &old], name, false).expect("rev")[0].is_live());
        assert_eq!(sel(&[&old, &live], "all", false).expect("all").len(), 1);

        let unrep = spawn_stopped_in("grpc:stopped-unreplaced".into(), true);
        let (st, why) = restart("grpc:stopped-unreplaced").await;
        assert!(
            st == StatusCode::SERVICE_UNAVAILABLE && why.starts_with("grpc:stopped-unreplaced: ")
        );
        let mixed = sel(&[&old, &live, &unrep], "all", false).expect("mixed");
        assert!(mixed.len() == 2 && mixed[0].is_live() && !mixed[1].is_live());
        assert!(find("zmq:missing-4691").is_none() && find("all").is_none());
        let _dp = spawn_reg("grpc:find-dp-4691:r0");
        assert!(find("grpc:find-dp-4691").is_none() && find("grpc:find-dp-4691:r0").is_some());
        assert!(sel(&[], "all", false).expect("empty").is_empty());
        assert_eq!(
            sel(&[&old], "zmq:9999", false).err().expect("404").status(),
            StatusCode::NOT_FOUND
        );

        let w = "grpc:scope-rebind";
        let old2 =
            [0, 1].map(|r| Engine::spawn_named(Default::default(), format!("{w}:r{r}"), false));
        Engine::register_group(&old2);
        old2.iter().for_each(Engine::retire_from_oracle);
        let single = spawn_bound(w);
        assert_eq!((restart(w).await.0, gen_of(&single)), (StatusCode::OK, 1));
        assert!(sel(&[&old2[0], &old2[1], &single], "all", false).expect("s")[0].name() == w);
        assert!(sel(&[&old2[0], &old2[1], &single], &format!("{w}:r0"), false).is_err());

        single.retire_from_oracle();
        let live2 =
            [0, 1].map(|r| Engine::spawn_named(Default::default(), format!("{w}:r{r}"), false));
        Engine::register_group(&live2);
        assert_eq!(
            (restart(w).await.0, live2.each_ref().map(gen_of)),
            (StatusCode::OK, [1, 1])
        );
        let five = [&old2[0], &old2[1], &single, &live2[0], &live2[1]];
        assert_eq!(sel(&five, "all", false).expect("2").len(), 2);
        live2[0].retire_from_oracle();
        let (s3, w3) = restart(w).await;
        assert!(
            s3 == StatusCode::SERVICE_UNAVAILABLE
                && w3.contains(&format!("{w}:r0: "))
                && !w3.contains(&format!("{w}:r1: "))
        );
        let other = Engine::spawn_named(Default::default(), "grpc:other-dead-kqi07".into(), false);
        other.retire_from_oracle();
        let six = [&old2[0], &old2[1], &single, &live2[0], &live2[1], &other];
        let names: Vec<_> = sel(&six, "all", false)
            .expect("d")
            .into_iter()
            .map(|e| e.name().to_string())
            .collect();
        assert_eq!(
            names,
            [
                format!("{w}:r0"),
                format!("{w}:r1"),
                "grpc:other-dead-kqi07".into()
            ]
        );

        let wd = "grpc:drain-rebind-unit";
        let (draining, stopped_rep) = (spawn_bound(wd), spawn_bound(wd));
        draining.pause();
        stopped_rep.retire_from_oracle();
        for target in [wd, "all"] {
            let s = sel(&[&draining, &stopped_rep], target, false).expect("stopped");
            assert!(s.len() == 1 && !s[0].is_live(), "target={target}");
        }
        assert_eq!(
            (restart(wd).await.0, gen_of(&draining)),
            (StatusCode::SERVICE_UNAVAILABLE, 0)
        );
        assert_eq!(fault_resume(Path(wd.into())).await.status(), StatusCode::OK);
        assert!(!draining.fault_status().paused);

        let wl = "grpc:drain-both-live";
        let (ol, nl) = (spawn_bound(wl), spawn_bound(wl));
        assert_eq!(sel(&[&ol, &nl], wl, false).expect("new").len(), 1);
        assert_eq!(
            (restart(wl).await.0, gen_of(&ol), gen_of(&nl)),
            (StatusCode::OK, 0, 1)
        );
        ol.retire_from_oracle();
        nl.retire_from_oracle();
        assert_eq!(sel(&[&ol, &nl], wl, true).expect("dead").len(), 1);

        let dp0 = spawn_bound("grpc:drain-dp-unit:r0");
        dp0.pause();
        let s_dead = spawn_bound("grpc:drain-dp-unit");
        s_dead.retire_from_oracle();
        assert!(sel(&[&dp0, &s_dead], "grpc:drain-dp-unit:r0", false).is_err());
        assert_eq!(
            sel(&[&dp0, &s_dead], "grpc:drain-dp-unit:r0", true)
                .expect("d")
                .len(),
            1
        );
        assert_eq!(
            fault_resume(Path("grpc:drain-dp-unit:r0".into()))
                .await
                .status(),
            StatusCode::OK
        );
        assert!(!dp0.fault_status().paused);
        dp0.retire_from_oracle();
        draining.retire_from_oracle();
    }

    async fn response_parts(answer: Response) -> (StatusCode, String) {
        let status = answer.status();
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX)
            .await
            .expect("body");
        (status, String::from_utf8(body.to_vec()).expect("text"))
    }

    #[tokio::test]
    async fn select_from_never_drops_an_unreplaced_rank_retiring_concurrently() {
        use std::sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Barrier,
        };

        let old = Engine::spawn_named(Default::default(), "zmq:race-rep".into(), false);
        old.retire_from_oracle();
        let rep = Engine::spawn_named(Default::default(), "zmq:race-rep".into(), false);
        let ranks: Vec<_> = (0..128)
            .map(|i| Engine::spawn_named(Default::default(), format!("zmq:race-all-{i}"), false))
            .collect();
        let expected = ranks.len() + 1;
        let batch: Vec<_> = [old, rep]
            .into_iter()
            .chain(ranks.iter().cloned())
            .collect();
        let (start, calls, done) = (Barrier::new(2), AtomicUsize::new(0), AtomicBool::new(false));
        let mut dropped = None;
        std::thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                while calls.load(Ordering::Acquire) == 0 {
                    std::hint::spin_loop();
                }
                for rank in &ranks {
                    rank.retire_from_oracle();
                    for _ in 0..256 {
                        std::hint::spin_loop();
                    }
                }
                done.store(true, Ordering::Release);
            });
            start.wait();
            while !done.load(Ordering::Acquire) {
                let selected = select_from(batch.clone(), "all", false).expect("all");
                calls.fetch_add(1, Ordering::Release);
                if selected.len() != expected && dropped.is_none() {
                    dropped = Some(selected.len());
                }
                assert!(selected
                    .iter()
                    .any(|e| e.name() == "zmq:race-rep" && e.is_live()));
            }
        });
        assert!(calls.load(Ordering::Acquire) > 0 && dropped.is_none());
        assert_eq!(
            select_from(batch, "all", false).expect("after").len(),
            expected
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_restart_timeout_outranks_a_stopped_engine_and_shares_two_seconds() {
        let held_ranks = ["grpc:restart-held:r0", "grpc:restart-held:r1"]
            .map(|n| Engine::spawn_named(Default::default(), n.into(), false));
        Engine::register_group(&held_ranks);
        let _h = hold_for(&held_ranks[0], 4_000);
        tokio::time::sleep(Duration::from_millis(1)).await;
        let (st, why) = restart("grpc:restart-held").await;
        assert!(
            st == StatusCode::GATEWAY_TIMEOUT
                && why.starts_with("grpc:restart-held:r0: ")
                && why.lines().count() == 1
        );
        assert_eq!(held_ranks.each_ref().map(gen_of), [0, 1]);
        tokio::time::sleep(Duration::from_secs(4)).await;
        assert_eq!(
            (
                restart("grpc:restart-held").await.0,
                held_ranks.each_ref().map(gen_of)
            ),
            (StatusCode::OK, [2, 2])
        );

        for (worker, held) in [("grpc:restart-mixed-a", 1), ("grpc:restart-mixed-b", 0)] {
            let ranks = [0, 1].map(|r| {
                let n = format!("{worker}:r{r}");
                if r == held {
                    Engine::spawn_named(Default::default(), n, false)
                } else {
                    spawn_stopped_in(n, false)
                }
            });
            Engine::register_group(&ranks);
            let _a = hold_for(&ranks[held], 4_000);
            tokio::time::sleep(Duration::from_millis(1)).await;
            let (status, why) = restart(worker).await;
            let stopped: Vec<bool> = why.lines().map(|l| l.contains("has stopped")).collect();
            assert_eq!(
                (status, stopped),
                (StatusCode::GATEWAY_TIMEOUT, vec![held != 0, held != 1])
            );
        }
        for (worker, holds) in [
            ("grpc:restart-together-a", [1_500, 3_000]),
            ("grpc:restart-together-b", [3_000, 1_500]),
        ] {
            let ranks = [0, 1]
                .map(|r| Engine::spawn_named(Default::default(), format!("{worker}:r{r}"), false));
            Engine::register_group(&ranks);
            let _a = [0, 1].map(|r| hold_for(&ranks[r], holds[r]));
            tokio::time::sleep(Duration::from_millis(1)).await;
            let asked_at = Instant::now();
            let (status, why) = restart(worker).await;
            let late: Vec<bool> = [0, 1]
                .map(|r| why.contains(&format!("{worker}:r{r}: ")))
                .into();
            assert_eq!(
                (status, late),
                (
                    StatusCode::GATEWAY_TIMEOUT,
                    holds.map(|ms| ms > 2_000).into()
                )
            );
            assert!(asked_at.elapsed() < Duration::from_millis(2_100));
        }
    }

    #[tokio::test]
    async fn the_fleet_lists_canned_listeners_beside_the_engines() {
        script::register("http:fleet-canned");
        script::register("grpc:fleet-real");
        script::register("grpc:fleet-dp");
        let engines = [
            Engine::spawn_named(
                engine::EngineParams::default(),
                "grpc:fleet-real".into(),
                true,
            ),
            Engine::spawn_named(
                engine::EngineParams::default(),
                "grpc:fleet-dp:r0".into(),
                true,
            ),
            Engine::spawn_named(
                engine::EngineParams::default(),
                "grpc:fleet-dp:r1".into(),
                true,
            ),
            Engine::spawn_named(
                engine::EngineParams::default(),
                "grpc:fleet-orphan".into(),
                true,
            ),
        ];
        let cfg = Config::default();
        let rows = fleet_rows(&cfg);
        let row = |name: &str| {
            rows.iter()
                .find(|row| row["worker"] == name)
                .cloned()
                .expect("a row for the name")
        };
        let canned = row("http:fleet-canned");
        assert_eq!(canned["engine"], "canned");
        assert!(
            canned.get("num_running_reqs").is_none(),
            "a canned row carries no load"
        );
        let real = row("grpc:fleet-real");
        assert_eq!(real["engine"], "realistic");
        assert_eq!(real["num_running_reqs"], 0);
        assert_eq!(real["block_size"], json!(cfg.engine.block_size));
        assert_eq!(row("grpc:fleet-dp:r0")["engine"], "realistic");
        assert_eq!(row("grpc:fleet-dp:r1")["engine"], "realistic");
        let named = |name: &str| rows.iter().filter(|row| row["worker"] == name).count();
        assert_eq!((named("grpc:fleet-dp"), named("grpc:fleet-real")), (0, 1));
        assert_eq!(named("grpc:fleet-orphan"), 1);
        assert_eq!(row("grpc:fleet-orphan")["engine"], "realistic");
        let realistic = fleet_rows(&Config {
            realistic: true,
            ..Config::default()
        });
        assert!(realistic.iter().all(|row| row["engine"] == "realistic"));
        let listed = |name: &str| realistic.iter().filter(|row| row["worker"] == name).count();
        assert_eq!(
            (listed("http:fleet-canned"), listed("grpc:fleet-orphan")),
            (0, 1)
        );
        drop(engines);
    }

    #[tokio::test]
    async fn the_fleet_reports_the_shared_tier_while_it_is_on() {
        let with_tier = |global_l3_blocks| {
            let engine = engine::EngineParams {
                global_l3_blocks,
                ..Default::default()
            };
            let cfg = Arc::new(Config {
                realistic: true,
                engine,
                ..Config::default()
            });
            State(Arc::new(AdminState { cfg }))
        };
        let Json(off) = fleet(with_tier(0)).await;
        assert!(off.get("global_l3").is_none(), "{off}");
        let Json(on) = fleet(with_tier(4096)).await;
        let tier = &on["global_l3"];
        assert!(
            tier["blocks"].is_u64() && tier["restored_tokens"].is_u64(),
            "{on}"
        );
    }

    #[tokio::test]
    async fn admin_engine_dead_triggers_once_and_rejects_unknown_all_and_exited_ranks() {
        use engine_zmq_client::{connect_handshake, ENGINE_CORE_DEAD_SENTINEL};
        use zeromq::prelude::SocketRecv;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (admin_stop, admin_stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let admin_task = tokio::spawn(serve_with_listener_until(
            Arc::new(Config::default()),
            listener,
            async move {
                let _ = admin_stopped.await;
            },
        ));
        install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let post = |worker: &str| {
            http.post(format!(
                "http://127.0.0.1:{port}/admin/zmq/{worker}/engine-dead"
            ))
            .send()
        };

        assert_eq!(post("zmq:9999").await.expect("unknown").status(), 404);
        assert_eq!(post("all").await.expect("all").status(), 404);

        let dir = tempfile::tempdir().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let cfg = Arc::new(Config {
            realistic: true,
            ..Config::default()
        });

        let (ex_stop, ex_stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let exited = tokio::spawn(crate::zmq::serve_until(
            Arc::clone(&cfg),
            ep("hs-ex.sock"),
            4_607,
            async move {
                let _ = ex_stopped.await;
            },
        ));
        let _ex_t = connect_handshake(
            &ep("hs-ex.sock"),
            1,
            &ep("in-ex.sock"),
            &ep("out-ex.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("exited handshake");
        let _ = ex_stop.send(());
        tokio::time::timeout(Duration::from_secs(10), exited)
            .await
            .expect("exited rank stops")
            .expect("join exited");
        assert_eq!(post("zmq:4607").await.expect("gone").status(), 404);

        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let live = tokio::spawn(crate::zmq::serve_until(
            cfg,
            ep("hs-live.sock"),
            4_606,
            pending(),
        ));
        let mut transport = connect_handshake(
            &ep("hs-live.sock"),
            1,
            &ep("in-live.sock"),
            &ep("out-live.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("live handshake");

        let resp = post("zmq:4606").await.expect("first dead");
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.expect("json");
        assert_eq!(body, json!({ "worker": "zmq:4606", "dead": true }));
        assert_eq!(post("zmq:4606").await.expect("second dead").status(), 404);

        let frames = tokio::time::timeout(Duration::from_secs(10), transport.output_socket.recv())
            .await
            .expect("dead frame arrives")
            .expect("recv")
            .into_vec();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].as_ref(), ENGINE_CORE_DEAD_SENTINEL);
        tokio::time::timeout(Duration::from_secs(10), live)
            .await
            .expect("live rank exits")
            .expect("join live");
        assert!(
            tokio::time::timeout(Duration::from_millis(150), transport.output_socket.recv())
                .await
                .is_err(),
            "no message after ENGINE_CORE_DEAD"
        );

        let _ = admin_stop.send(());
        tokio::time::timeout(Duration::from_secs(10), admin_task)
            .await
            .expect("admin stops")
            .expect("join admin");
    }

    #[test]
    fn fail_query_arms_counts_and_clears() {
        assert_eq!(fail_query(&query(&[("status", "0")])), Ok(None));
        assert_eq!(fail_query(&query(&[])), Ok(None));
        let next_two = fail_query(&query(&[("status", "503"), ("count", "2")]))
            .unwrap()
            .expect("armed");
        assert_eq!(
            (next_two.status, next_two.scope, next_two.after_tokens),
            (503, FaultScope::Requests(2), None)
        );
        assert_eq!(next_two.stall, Duration::ZERO);
        let open = fail_query(&query(&[("status", "500")]))
            .unwrap()
            .expect("armed");
        assert_eq!(open.scope, FaultScope::Open);
        let cut = fail_query(&query(&[
            ("status", "502"),
            ("after_tokens", "4"),
            ("stall_ms", "250"),
        ]))
        .unwrap()
        .expect("armed");
        assert_eq!(cut.after_tokens, Some(4));
        assert_eq!(cut.stall, Duration::from_millis(250));
        let stall_only = fail_query(&query(&[("stall_ms", "3000"), ("count", "1")]))
            .unwrap()
            .expect("armed");
        assert_eq!(
            (stall_only.status, stall_only.scope),
            (0, FaultScope::Requests(1))
        );
        let timed = fail_query(&query(&[("status", "429"), ("secs", "0.5")]))
            .unwrap()
            .expect("armed");
        assert!(matches!(timed.scope, FaultScope::Until(at) if at > Instant::now()));
        let finish_default = fail_query(&query(&[("finish", "error")]))
            .unwrap()
            .expect("armed");
        assert_eq!(
            (
                finish_default.status,
                finish_default.after_tokens,
                finish_default.finish_error,
                finish_default.scope,
            ),
            (0, Some(0), true, FaultScope::Open)
        );
        let finish_after = fail_query(&query(&[("finish", "error"), ("after_tokens", "2")]))
            .unwrap()
            .expect("armed");
        assert_eq!(
            (finish_after.after_tokens, finish_after.finish_error),
            (Some(2), true)
        );
    }

    #[test]
    fn fail_query_rejects_what_it_cannot_mean() {
        for bad in [
            query(&[("status", "200")]),
            query(&[("status", "503"), ("count", "1"), ("secs", "1")]),
            query(&[("status", "503"), ("count", "0")]),
            query(&[("status", "503"), ("secs", "0")]),
            query(&[("status", "503"), ("secs", "1e30")]),
            query(&[("after_tokens", "2")]),
            query(&[("status", "many")]),
        ] {
            assert!(fail_query(&bad).is_err(), "{bad:?}");
        }
    }

    #[tokio::test]
    async fn fail_query_handles_error_cause_fields_and_status_json() {
        let default_msg = fail_query(&query(&[
            ("status", "400"),
            ("error_code", "validation_error"),
        ]))
        .unwrap()
        .expect("armed");
        assert_eq!(
            default_msg.error,
            Some(ErrorCause {
                code: "validation_error".to_string(),
                message: "injected".to_string(),
                retryable: false,
            })
        );

        let paused_hint = fail_query(&query(&[
            ("status", "503"),
            ("error_code", "engine_paused"),
            ("error_retryable", "true"),
        ]))
        .unwrap()
        .expect("armed");
        assert_eq!(
            (paused_hint.status, paused_hint.error),
            (
                503,
                Some(ErrorCause {
                    code: "engine_paused".to_string(),
                    message: "injected".to_string(),
                    retryable: true,
                }),
            )
        );

        let paused = fail_query(&query(&[
            ("status", "503"),
            ("error_code", "engine_paused"),
            ("error_message", "Generation is paused."),
            ("error_retryable", "true"),
            ("count", "1"),
        ]))
        .unwrap()
        .expect("armed");
        assert_eq!(
            (paused.status, paused.scope, paused.error.clone()),
            (
                503,
                FaultScope::Requests(1),
                Some(ErrorCause {
                    code: "engine_paused".to_string(),
                    message: "Generation is paused.".to_string(),
                    retryable: true,
                }),
            )
        );

        let finish_cause = fail_query(&query(&[
            ("finish", "error"),
            ("error_code", "validation_error"),
            ("error_message", "Invalid structured outputs: bad schema"),
            ("error_retryable", "false"),
        ]))
        .unwrap()
        .expect("armed");
        assert_eq!(
            (
                finish_cause.status,
                finish_cause.finish_error,
                finish_cause.after_tokens,
                finish_cause.error.clone(),
            ),
            (
                0,
                true,
                Some(0),
                Some(ErrorCause {
                    code: "validation_error".to_string(),
                    message: "Invalid structured outputs: bad schema".to_string(),
                    retryable: false,
                }),
            )
        );

        let empty_msg = fail_query(&query(&[
            ("status", "400"),
            ("error_code", "custom_code"),
            ("error_message", ""),
        ]))
        .unwrap()
        .expect("armed");
        assert_eq!(empty_msg.error.as_ref().unwrap().message, "");

        for bad in [
            query(&[("status", "400"), ("error_code", "")]),
            query(&[("status", "400"), ("error_message", "orphan")]),
            query(&[("status", "400"), ("error_retryable", "true")]),
            query(&[("status", "400"), ("error_retryable", "false")]),
            query(&[
                ("status", "400"),
                ("error_code", "validation_error"),
                ("error_retryable", "yes"),
            ]),
            query(&[("error_code", "validation_error")]),
            query(&[
                ("status", "0"),
                ("stall_ms", "50"),
                ("error_code", "validation_error"),
            ]),
        ] {
            assert!(fail_query(&bad).is_err(), "{bad:?}");
        }

        let engine = Engine::spawn(engine::EngineParams::default());
        let unarmed = status_json(&engine);
        assert_eq!(
            (
                &unarmed["fail_error_code"],
                &unarmed["fail_error_message"],
                &unarmed["fail_error_retryable"],
            ),
            (&Value::Null, &Value::Null, &Value::Null)
        );

        engine.fault_fail(Some(paused.clone())).expect("armed");
        let armed = status_json(&engine);
        assert_eq!(
            (
                &armed["fail_error_code"],
                &armed["fail_error_message"],
                &armed["fail_error_retryable"],
            ),
            (
                &json!("engine_paused"),
                &json!("Generation is paused."),
                &json!(true),
            )
        );
        let injected = engine.inject().expect("count=1 armed");
        assert_eq!(injected.error, paused.error);
        assert_eq!(engine.inject(), None);
        let spent = status_json(&engine);
        assert_eq!(
            (
                &spent["fail_error_code"],
                &spent["fail_error_message"],
                &spent["fail_error_retryable"],
            ),
            (&Value::Null, &Value::Null, &Value::Null)
        );

        engine.fault_fail(Some(default_msg)).expect("armed");
        let def_status = status_json(&engine);
        assert_eq!(
            (
                &def_status["fail_error_code"],
                &def_status["fail_error_message"],
                &def_status["fail_error_retryable"],
            ),
            (
                &json!("validation_error"),
                &json!("injected"),
                &json!(false),
            )
        );
        engine
            .fault_fail(fail_query(&query(&[("status", "0")])).unwrap())
            .expect("cleared");
        let cleared = status_json(&engine);
        assert_eq!(
            (
                &cleared["fail_error_code"],
                &cleared["fail_error_message"],
                &cleared["fail_error_retryable"],
            ),
            (&Value::Null, &Value::Null, &Value::Null)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn timed_error_cause_survives_multiple_injects_and_clears_at_expiry() {
        let engine = Engine::spawn(engine::EngineParams::default());
        let fault = fail_query(&query(&[
            ("status", "503"),
            ("secs", "10"),
            ("error_code", "engine_paused"),
            ("error_message", "timed pause"),
            ("error_retryable", "true"),
        ]))
        .unwrap()
        .expect("armed");
        let want = fault.error.clone();
        engine.fault_fail(Some(fault)).expect("armed");

        for step in 0..3 {
            let injected = engine.inject().expect("still armed before expiry");
            assert_eq!(injected.error, want, "inject #{step} must keep error cause");
            let mid = status_json(&engine);
            assert_eq!(
                (
                    &mid["fail_error_code"],
                    &mid["fail_error_message"],
                    &mid["fail_error_retryable"],
                ),
                (&json!("engine_paused"), &json!("timed pause"), &json!(true),)
            );
            tokio::time::advance(Duration::from_secs(3)).await;
        }

        tokio::time::advance(Duration::from_secs(1)).await;
        let expired = status_json(&engine);
        assert_eq!(
            (
                &expired["fail_error_code"],
                &expired["fail_error_message"],
                &expired["fail_error_retryable"],
            ),
            (&Value::Null, &Value::Null, &Value::Null)
        );
        assert_eq!(engine.inject(), None);
    }

    #[tokio::test(start_paused = true)]
    async fn paused_clock_advances_admin_fail_until_expiry() {
        let engine = Engine::spawn(engine::EngineParams::default());
        let fault = fail_query(&query(&[("status", "503"), ("secs", "10")]))
            .unwrap()
            .expect("armed");
        engine.fault_fail(Some(fault)).expect("armed");

        tokio::time::advance(Duration::from_secs(4)).await;
        let mid = status_json(&engine);
        let left = mid["fail_secs_left"].as_f64().expect("remaining seconds");
        assert!(
            (5.5..=6.5).contains(&left),
            "expected ~6s left after 4s advance, got {left}"
        );

        tokio::time::advance(Duration::from_secs(6)).await;
        let expired = status_json(&engine);
        assert_eq!(expired["fail_status"], 0);
        assert!(expired["fail_secs_left"].is_null());
        assert_eq!(engine.inject(), None);
    }

    #[test]
    fn admin_and_engine_clocks_do_not_panic_outside_tokio_runtime() {
        let engine = std::thread::spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .start_paused(true)
                .build()
                .expect("build paused runtime");
            rt.block_on(async {
                tokio::time::advance(Duration::from_secs(10)).await;
                let engine = Engine::spawn(engine::EngineParams::default());
                engine.pause();
                let (tx, _rx) = mpsc::unbounded_channel();
                engine.submit(NewRequest {
                    request_id: "sync-probe".to_string(),
                    prompt_token_ids: vec![1; 16],
                    max_new: 2,
                    choice: 0,
                    events: tx,
                });
                tokio::task::yield_now().await;
                engine
            })
        })
        .join()
        .expect("paused runtime thread");

        let fault = fail_query(&query(&[("status", "503"), ("secs", "5")]))
            .unwrap()
            .expect("armed");
        engine.fault_fail(Some(fault)).expect("armed");
        let status = status_json(&engine);
        assert_eq!(status["fail_status"], 503);
        let left = status["fail_secs_left"]
            .as_f64()
            .expect("remaining seconds");
        assert!((0.0..=5.0).contains(&left), "unexpected left: {left}");
        assert!(engine.inject().is_some());
        assert!(engine.fault_status().fail.is_some());
        assert!(engine.output_silence().is_some());
        engine.fault_load_lag_ms(100);
        let _ = engine.load();
        let _ = engine.load_truth();
        engine.fault_load_freeze(true);
        let _ = engine.load();
    }
}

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
use futures::future::join_all;
use serde_json::{json, Value};
use tokio::{net::TcpListener, time::Instant};

use crate::{
    admin_ops::AdminOps,
    config::Config,
    engine::{self, check_status, Engine, FaultScope, RequestFault},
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
    select_from(engine::fleet_engines(), worker)
}

fn select_from(mut engines: Vec<Engine>, worker: &str) -> Result<Vec<Engine>, Response> {
    if worker != "all" {
        engines.retain(|e| is_engine_of(worker, e.name()));
        if engines.is_empty() {
            return Err((StatusCode::NOT_FOUND, "unknown worker").into_response());
        }
    }
    let rows: Vec<_> = engines.iter().map(|e| (e, e.is_live())).collect();
    let live = HashSet::<_>::from_iter(rows.iter().filter(|&&(_, l)| l).map(|&(e, _)| e.name()));
    let kept = rows.iter().filter(|(e, l)| *l || !live.contains(e.name()));
    let engines = kept.map(|&(e, _)| e.clone()).collect();
    Ok(engines)
}

fn status_json(e: &Engine) -> Value {
    let s = e.fault_status();
    let fail = s.fail;
    let (fail_pending, fail_secs_left) = match fail.map(|f| f.scope) {
        Some(FaultScope::Requests(n)) => (Some(n), None),
        Some(FaultScope::Until(at)) => (
            None,
            Some(at.saturating_duration_since(Instant::now()).as_secs_f64()),
        ),
        Some(FaultScope::Open) | None => (None, None),
    };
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
        "fail_status": fail.map_or(0, |f| f.status),
        "fail_pending": fail_pending,
        "fail_secs_left": fail_secs_left,
        "fail_after_tokens": fail.and_then(|f| f.after_tokens),
        "fail_finish_error": fail.is_some_and(|f| f.finish_error),
        "fail_stall_ms": fail.map_or(0, |f| f.stall.as_millis() as u64),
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

fn fail_query(q: &HashMap<String, String>) -> Result<Option<RequestFault>, String> {
    let status: u16 = optional(q, "status")?.unwrap_or(0);
    let count: Option<u32> = optional(q, "count")?;
    let secs: Option<f64> = optional(q, "secs")?;
    let after_tokens: Option<u32> = optional(q, "after_tokens")?;
    let stall_ms: u64 = optional(q, "stall_ms")?.unwrap_or(0);
    let finish_error = match q.get("finish").map(String::as_str) {
        None => false,
        Some("error") => true,
        Some(other) => return Err(format!("finish must be \"error\", got {other}")),
    };
    if status == 0 && stall_ms == 0 && !finish_error && after_tokens.is_none() {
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
    engine::check_fault(RequestFault {
        status,
        stall: Duration::from_millis(stall_ms),
        after_tokens,
        finish_error,
        scope,
    })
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
    reset_fleet(&engine::fleet_engines(), &AdminOps::all())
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
    restart_selected(select(&worker)).await
}

async fn restart_selected(selected: Result<Vec<Engine>, Response>) -> Response {
    match selected {
        Ok(engines) => {
            let (mut timeout, mut failed) = (false, Vec::new());
            // Asked together, so no rank's 2 s starts only after another rank's wait.
            let answers = join_all(engines.iter().map(Engine::restart_publisher)).await;
            for (e, answer) in engines.iter().zip(answers) {
                let Err(err) = answer else { continue };
                timeout |= err.kind() == std::io::ErrorKind::TimedOut;
                failed.push(format!("{}: restart not confirmed: {err}", e.name()));
            }
            if !failed.is_empty() {
                let why = failed.join("\n");
                tracing::warn!("KV publisher {why}");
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
    try_apply(&worker, |e| e.fault_fail(fault))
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
    try_apply(&worker, |e| e.fault_load_fail(status))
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
    apply(&worker, Engine::resume)
}

fn apply(worker: &str, hook: impl Fn(&Engine)) -> Response {
    try_apply(worker, |e| {
        hook(e);
        Ok(())
    })
}

fn try_apply(worker: &str, hook: impl Fn(&Engine) -> std::io::Result<()>) -> Response {
    match select(worker) {
        Ok(engines) => {
            for e in &engines {
                if let Err(why) = hook(e) {
                    return (StatusCode::BAD_REQUEST, why.to_string()).into_response();
                }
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
        kv_zmq,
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
    }

    async fn restart(worker: &str) -> (StatusCode, String) {
        response_parts(fault_restart_publisher(Path(worker.to_string())).await).await
    }

    fn hold_for(rank: &Engine, ms: u64) -> mpsc::UnboundedReceiver<GenEvent> {
        rank.fault_cold_shape_ms(ms);
        let (events, answers) = mpsc::unbounded_channel();
        rank.submit(NewRequest {
            request_id: "cold".to_string(),
            prompt_token_ids: vec![1; 32],
            max_new: 1,
            choice: 0,
            events,
        });
        answers
    }

    fn spawn_stopped(name: String) -> Engine {
        std::thread::spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("a runtime");
            rt.block_on(async { Engine::spawn_named(Default::default(), name, true) })
        })
        .join()
        .expect("the runtime ends with its thread")
    }

    #[tokio::test(start_paused = true)]
    async fn a_restart_a_rank_has_not_applied_is_a_gateway_timeout() {
        let ranks = ["grpc:restart-held:r0", "grpc:restart-held:r1"]
            .map(|name| Engine::spawn_named(Default::default(), name.into(), true));
        let generations = || ranks.each_ref().map(|rank| rank.fault_status().generation);
        let _answers = hold_for(&ranks[0], 4_000);
        tokio::time::sleep(Duration::from_millis(1)).await;

        let (status, why) = restart("grpc:restart-held").await;
        assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
        assert!(why.starts_with("grpc:restart-held:r0: "), "{why}");
        assert_eq!(why.lines().count(), 1, "rank 1 applied its own: {why}");
        assert_eq!(generations(), [0, 1]);

        tokio::time::sleep(Duration::from_secs(4)).await;
        let (status, body) = restart("grpc:restart-held").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(generations(), [2, 2], "the late restart applied too");
    }

    #[tokio::test]
    async fn a_restart_of_a_stopped_engine_is_service_unavailable() {
        let name = "grpc:restart-stopped";
        let engine = spawn_stopped(name.into());

        let (status, why) = restart(name).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(why.contains("the engine has stopped"), "{why}");
        assert_eq!(engine.fault_status().generation, 0);
    }

    #[tokio::test]
    async fn a_replaced_stopped_engine_targets_its_live_replacement_while_unreplaced_stays_503() {
        let name = "grpc:stopped-replaced";
        let old = spawn_stopped(name.into());
        assert!(!old.is_live());

        let (status, why) = restart(name).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{why}");
        assert!(why.contains("the engine has stopped"), "{why}");
        assert_eq!(old.fault_status().generation, 0);

        let live = Engine::spawn_named(Default::default(), name.into(), true);
        assert!(live.is_live());

        let (status, body) = restart(name).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let parsed: Value = serde_json::from_str(&body).expect("json");
        let workers = parsed["workers"].as_array().expect("workers");
        assert_eq!(workers.len(), 1, "{body}");
        assert_eq!(workers[0]["worker"], name);
        assert_eq!(workers[0]["generation"], 1);
        assert_eq!(live.fault_status().generation, 1);
        assert_eq!(old.fault_status().generation, 0);
        assert!(find(name).is_some_and(|e| e.is_live()));

        let rev = select_from(vec![live.clone(), old.clone()], name).expect("reverse");
        assert_eq!(rev.len(), 1);
        assert!(rev[0].is_live());

        let (status, body) = response_parts(
            restart_selected(select_from(vec![old.clone(), live.clone()], "all")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let parsed: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(parsed["workers"].as_array().expect("workers").len(), 1);
        assert_eq!(live.fault_status().generation, 2);
        assert_eq!(old.fault_status().generation, 0);

        let unreplaced_name = "grpc:stopped-unreplaced";
        let unreplaced = spawn_stopped(unreplaced_name.into());
        let (status, why) = restart(unreplaced_name).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{why}");
        assert!(why.starts_with("grpc:stopped-unreplaced: "), "{why}");
        assert_eq!(unreplaced.fault_status().generation, 0);

        let (status, why) = response_parts(
            restart_selected(select_from(
                vec![old.clone(), live.clone(), unreplaced.clone()],
                "all",
            ))
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{why}");
        assert!(why.contains("grpc:stopped-unreplaced: "), "{why}");
        assert!(!why.contains("grpc:stopped-replaced: "), "{why}");
        assert_eq!(live.fault_status().generation, 3);
        assert_eq!(unreplaced.fault_status().generation, 0);
        assert_eq!(old.fault_status().generation, 0);
    }

    #[tokio::test]
    async fn a_restart_of_a_zmq_rank_that_died_is_service_unavailable() {
        let (port, http, stop, server) = spawn_admin().await;
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{port}/admin/{path}");
            let answer = http.post(url).send().await.expect("an answer");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let (rank, engine, _transport) = spawn_zmq_rank(&dir, "died", 4_618).await;

        let (status, body) = post("fault/zmq:4618/restart-publisher").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(engine.fault_status().generation, 1);

        assert_eq!(post("zmq/zmq:4618/engine-dead").await.0, 200);
        tokio::time::timeout(Duration::from_secs(10), rank)
            .await
            .expect("the rank exits")
            .expect("join rank");
        let (status, why) = post("fault/zmq:4618/restart-publisher").await;
        assert_eq!(status, 503, "{why}");
        assert!(why.starts_with("zmq:4618: "), "{why}");
        assert_eq!(engine.fault_status().generation, 1, "nothing restarted");

        let _ = stop.send(());
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("admin stops")
            .expect("join admin");
    }

    async fn spawn_admin() -> (
        u16,
        reqwest::Client,
        oneshot::Sender<()>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let server = tokio::spawn(serve_with_listener_until(
            Arc::new(Config::default()),
            listener,
            async move {
                let _ = stopped.await;
            },
        ));
        install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        (port, http, stop, server)
    }

    async fn spawn_zmq_rank(
        dir: &tempfile::TempDir,
        tag: &str,
        index: u32,
    ) -> (
        tokio::task::JoinHandle<()>,
        Engine,
        Box<dyn std::any::Any + Send>,
    ) {
        let ep = |n: &str| format!("ipc://{}", dir.path().join(format!("{tag}-{n}")).display());
        let name = format!("zmq:{index}");
        let before = engine::fleet_engines()
            .into_iter()
            .filter(|e| e.name() == name)
            .count();
        let cfg = Arc::new(Config {
            realistic: true,
            ..Config::default()
        });
        let publisher = kv_zmq::bind_ephemeral(true).await.expect("bind publisher");
        #[expect(clippy::disallowed_methods, reason = "joined or aborted by caller")]
        let rank = tokio::spawn(crate::zmq::serve_until_with_kv(
            cfg,
            ep("hs.sock"),
            index,
            Some((kv_zmq::KvZmqConfig::default(), publisher)),
            pending(),
        ));
        let transport = engine_zmq_client::connect_handshake(
            &ep("hs.sock"),
            1,
            &ep("in.sock"),
            &ep("out.sock"),
            Duration::from_secs(10),
        )
        .await
        .expect("handshake");
        let engine = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let mut found: Vec<_> = engine::fleet_engines()
                    .into_iter()
                    .filter(|e| e.name() == name)
                    .collect();
                if found.len() > before {
                    return found.pop().expect("registered engine");
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the rank's engine joins the fleet");
        (rank, engine, Box::new(transport))
    }

    async fn response_parts(answer: Response) -> (StatusCode, String) {
        let status = answer.status();
        let body = axum::body::to_bytes(answer.into_body(), usize::MAX)
            .await
            .expect("the body");
        (status, String::from_utf8(body.to_vec()).expect("text"))
    }

    #[tokio::test]
    async fn an_aborted_zmq_rank_refuses_a_publisher_restart() {
        let (port, http, stop, server) = spawn_admin().await;
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{port}/admin/{path}");
            let answer = http.post(url).send().await.expect("an answer");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let (rank, engine, _transport) = spawn_zmq_rank(&dir, "abort", 4_690).await;

        let (status, body) = post("fault/zmq:4690/restart-publisher").await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(engine.fault_status().generation, 1);

        rank.abort();
        let err = tokio::time::timeout(Duration::from_secs(10), rank)
            .await
            .expect("aborted rank completes")
            .expect_err("rank was aborted");
        assert!(err.is_cancelled());
        assert!(!engine.is_live());

        let (status, why) = post("fault/zmq:4690/restart-publisher").await;
        assert_eq!(status, 503, "{why}");
        assert!(why.starts_with("zmq:4690: "), "{why}");
        assert_eq!(engine.fault_status().generation, 1, "nothing restarted");

        let _ = stop.send(());
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("admin stops")
            .expect("join admin");
    }

    #[tokio::test]
    async fn a_replaced_zmq_rank_targets_its_live_replacement_on_rank_and_all() {
        let (port, http, stop, server) = spawn_admin().await;
        let post = async |path: &str| {
            let url = format!("http://127.0.0.1:{port}/admin/{path}");
            let answer = http.post(url).send().await.expect("an answer");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let get = async |path: &str| {
            let url = format!("http://127.0.0.1:{port}/admin/{path}");
            let answer = http.get(url).send().await.expect("an answer");
            (answer.status().as_u16(), answer.text().await.expect("text"))
        };
        let dir = tempfile::tempdir().expect("tempdir");

        let (rank1, old, _t1) = spawn_zmq_rank(&dir, "r1", 4_691).await;
        assert_eq!(post("fault/zmq:4691/restart-publisher").await.0, 200);
        assert_eq!(old.fault_status().generation, 1);

        assert_eq!(post("zmq/zmq:4691/engine-dead").await.0, 200);
        tokio::time::timeout(Duration::from_secs(10), rank1)
            .await
            .expect("rank1 exits")
            .expect("join rank1");
        assert_eq!(post("fault/zmq:4691/restart-publisher").await.0, 503);

        let (rank2, live, _t2) = spawn_zmq_rank(&dir, "r2", 4_691).await;
        assert_eq!(
            engine::fleet_engines()
                .iter()
                .filter(|e| e.name() == "zmq:4691")
                .count(),
            2
        );

        let (status, body) = post("fault/zmq:4691/restart-publisher").await;
        assert_eq!(status, 200, "{body}");
        let parsed: Value = serde_json::from_str(&body).expect("json");
        let workers = parsed["workers"].as_array().expect("workers");
        assert_eq!(workers.len(), 1, "{body}");
        assert_eq!(workers[0]["worker"], "zmq:4691");
        assert_eq!(workers[0]["generation"], 1);
        assert_eq!(live.fault_status().generation, 1);
        assert_eq!(old.fault_status().generation, 1);

        let (status, body) = get("fault/zmq:4691").await;
        assert_eq!(status, 200, "{body}");
        let status_body: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(status_body["workers"].as_array().expect("workers").len(), 1);
        assert!(find("zmq:4691").is_some_and(|e| e.is_live()));
        assert!(find("zmq:missing-4691").is_none());
        assert!(find("all").is_none());
        let _dp = Engine::spawn_named(Default::default(), "grpc:find-dp-4691:r0".into(), true);
        assert!(find("grpc:find-dp-4691").is_none());
        assert!(find("grpc:find-dp-4691:r0").is_some());

        let (status, body) = response_parts(
            restart_selected(select_from(vec![old.clone(), live.clone()], "all")).await,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let all_json: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(all_json["workers"].as_array().expect("workers").len(), 1);
        assert_eq!(live.fault_status().generation, 2);
        assert_eq!(old.fault_status().generation, 1);

        let (status, body) = get("fault/all").await;
        assert_eq!(status, 200, "{body}");
        let all_status: Value = serde_json::from_str(&body).expect("json");
        let zmq_rows: Vec<_> = all_status["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter(|w| w["worker"] == "zmq:4691")
            .collect();
        assert_eq!(zmq_rows.len(), 1, "{body}");
        assert_eq!(zmq_rows[0]["generation"], 2);

        let (rank_dead, unreplaced, _t3) = spawn_zmq_rank(&dir, "dead", 4_692).await;
        assert_eq!(post("zmq/zmq:4692/engine-dead").await.0, 200);
        tokio::time::timeout(Duration::from_secs(10), rank_dead)
            .await
            .expect("dead rank exits")
            .expect("join dead rank");
        let (status, why) = post("fault/zmq:4692/restart-publisher").await;
        assert_eq!(status, 503, "{why}");
        assert!(why.starts_with("zmq:4692: "), "{why}");

        let (status, why) = response_parts(
            restart_selected(select_from(
                vec![old.clone(), live.clone(), unreplaced.clone()],
                "all",
            ))
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{why}");
        assert!(why.contains("zmq:4692: "), "{why}");
        assert!(!why.contains("zmq:4691: "), "{why}");
        assert_eq!(live.fault_status().generation, 3);
        assert_eq!(unreplaced.fault_status().generation, 0);
        assert_eq!(old.fault_status().generation, 1);

        assert!(select_from(Vec::new(), "all")
            .expect("empty all")
            .is_empty());
        let missing = match select_from(vec![old.clone()], "zmq:9999") {
            Err(response) => response.status(),
            Ok(_) => panic!("unknown worker must be 404"),
        };
        assert_eq!(missing, StatusCode::NOT_FOUND);
        let rev = select_from(vec![live.clone(), old.clone()], "zmq:4691").expect("reverse");
        assert_eq!(rev.len(), 1);
        assert!(rev[0].is_live());

        rank2.abort();
        let _ = rank2.await;
        let _ = stop.send(());
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("admin stops")
            .expect("join admin");
    }

    #[tokio::test]
    async fn select_from_and_restart_never_drop_an_unreplaced_rank_retiring_concurrently() {
        use std::sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            Barrier,
        };

        let old = Engine::spawn_named(Default::default(), "zmq:race-rep".into(), false);
        old.retire_from_oracle();
        let replacement = Engine::spawn_named(Default::default(), "zmq:race-rep".into(), false);
        let ranks: Vec<Engine> = (0..128)
            .map(|i| Engine::spawn_named(Default::default(), format!("zmq:race-all-{i}"), false))
            .collect();
        let expected = ranks.len() + 1;
        let mut batch = Vec::with_capacity(ranks.len() + 2);
        batch.push(old);
        batch.push(replacement);
        batch.extend(ranks.iter().cloned());

        let start = Arc::new(Barrier::new(2));
        let calls = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let retire_ranks = ranks.clone();
        let (t_start, t_calls, t_done) =
            (Arc::clone(&start), Arc::clone(&calls), Arc::clone(&done));
        let retiree = std::thread::spawn(move || {
            t_start.wait();
            while t_calls.load(Ordering::Acquire) == 0 {
                std::hint::spin_loop();
            }
            for rank in &retire_ranks {
                rank.retire_from_oracle();
                for _ in 0..256 {
                    std::hint::spin_loop();
                }
            }
            t_done.store(true, Ordering::Release);
        });

        start.wait();
        let mut dropped = None;
        while !done.load(Ordering::Acquire) {
            let selected = select_from(batch.clone(), "all").expect("all");
            calls.fetch_add(1, Ordering::Release);
            if selected.len() != expected && dropped.is_none() {
                dropped = Some(selected.len());
            }
            assert!(
                selected
                    .iter()
                    .any(|e| e.name() == "zmq:race-rep" && e.is_live()),
                "live replacement stays selected"
            );
        }
        retiree.join().expect("retire thread");
        assert!(calls.load(Ordering::Acquire) > 0);
        assert_eq!(
            dropped, None,
            "concurrent retire must never drop an unreplaced rank (expected {expected})"
        );

        let final_selected = select_from(batch, "all").expect("all after retire");
        assert_eq!(final_selected.len(), expected);

        let singles: Vec<Engine> = (0..64)
            .map(|i| Engine::spawn_named(Default::default(), format!("zmq:race-one-{i}"), false))
            .collect();
        let pair_start = Arc::new(Barrier::new(2));
        let t_singles = singles.clone();
        let t_pair = Arc::clone(&pair_start);
        let single_retiree = std::thread::spawn(move || {
            for rank in &t_singles {
                t_pair.wait();
                rank.retire_from_oracle();
            }
        });
        let mut unexpected = Vec::new();
        for (i, rank) in singles.iter().enumerate() {
            let target = if i % 2 == 0 { rank.name() } else { "all" };
            pair_start.wait();
            let (status, body) =
                response_parts(restart_selected(select_from(vec![rank.clone()], target)).await)
                    .await;
            match status {
                StatusCode::OK => {
                    let parsed: Value = serde_json::from_str(&body).expect("json");
                    let workers = parsed["workers"].as_array().expect("workers");
                    if workers.len() != 1
                        || workers[0]["worker"] != rank.name()
                        || workers[0]["generation"] != 1
                        || rank.fault_status().generation != 1
                    {
                        unexpected.push(format!("{}: bad 200 body {body}", rank.name()));
                    }
                }
                StatusCode::SERVICE_UNAVAILABLE => {
                    if !body.starts_with(&format!("{}: ", rank.name()))
                        || rank.fault_status().generation != 0
                    {
                        unexpected.push(format!("{}: bad 503 body {body}", rank.name()));
                    }
                }
                other => unexpected.push(format!("{}: unexpected {other}: {body}", rank.name())),
            }
        }
        single_retiree.join().expect("single retire thread");
        assert!(unexpected.is_empty(), "{unexpected:?}");
    }

    #[tokio::test]
    async fn fault_status_json_reports_unreplayable_and_replay_fault_fields() {
        let name = "grpc:fault-status-replay-fields";
        let params = engine::EngineParams {
            block_size: 16,
            prefix_cache: true,
            kv_capacity_tokens: 4096,
            ..Default::default()
        };
        let engine = Engine::spawn_named(params, name.into(), true);

        let initial = status_json(&engine);
        assert_eq!(initial["drop_unreplayable_pending"], 0);
        assert_eq!(initial["dropped_unreplayable_total"], 0);
        assert!(initial["replay_page_cap"].is_null());
        assert_eq!(initial["replay_drop_pending"], 0);
        assert_eq!(initial["replay_dropped_total"], 0);

        engine.fault_drop_unreplayable(4);
        let _ = cached_tokens(&engine).await;
        engine.fault_replay_page_cap(Some(5));
        engine.fault_replay_drop(6);
        let controls = engine.publisher_controls();
        assert!(engine::take_replay_action(&controls).is_none());
        assert!(engine::take_replay_action(&controls).is_none());

        let (status, body) = response_parts(fault_status(Path(name.to_string())).await).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let parsed: Value = serde_json::from_str(&body).expect("json");
        let w = &parsed["workers"][0];
        assert_eq!(w["drop_unreplayable_pending"], 3);
        assert_eq!(w["dropped_unreplayable_total"], 1);
        assert_eq!(w["dropped_total"], 1);
        assert_eq!(w["replay_page_cap"], 5);
        assert_eq!(w["replay_drop_pending"], 4);
        assert_eq!(w["replay_dropped_total"], 2);

        engine.fault_replay_page_cap(None);
        assert!(status_json(&engine)["replay_page_cap"].is_null());
    }

    #[tokio::test(start_paused = true)]
    async fn a_restart_timeout_outranks_a_stopped_engine_in_either_rank_order() {
        for (worker, held) in [("grpc:restart-mixed-a", 1), ("grpc:restart-mixed-b", 0)] {
            let ranks = [0, 1].map(|rank| {
                let name = format!("{worker}:r{rank}");
                if rank == held {
                    Engine::spawn_named(Default::default(), name, true)
                } else {
                    spawn_stopped(name)
                }
            });
            let _answers = hold_for(&ranks[held], 4_000);
            tokio::time::sleep(Duration::from_millis(1)).await;

            let (status, why) = restart(worker).await;
            let stopped: Vec<bool> = why.lines().map(|l| l.contains("has stopped")).collect();
            assert_eq!(stopped, [held != 0, held != 1], "in rank order: {why}");
            assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{why}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_restart_gives_every_held_rank_the_same_two_seconds_in_either_rank_order() {
        for (worker, holds) in [
            ("grpc:restart-together-a", [1_500, 3_000]),
            ("grpc:restart-together-b", [3_000, 1_500]),
        ] {
            let ranks = [0, 1].map(|rank| {
                Engine::spawn_named(Default::default(), format!("{worker}:r{rank}"), true)
            });
            let _answers = [0, 1].map(|rank| hold_for(&ranks[rank], holds[rank]));
            tokio::time::sleep(Duration::from_millis(1)).await;

            let asked_at = Instant::now();
            let (status, why) = restart(worker).await;
            assert_eq!(status, StatusCode::GATEWAY_TIMEOUT, "{holds:?}: {why}");
            let late: Vec<bool> = [0, 1]
                .map(|rank| why.contains(&format!("{worker}:r{rank}: ")))
                .into();
            assert_eq!(late, holds.map(|ms| ms > 2_000), "{holds:?}: {why}");
            assert!(asked_at.elapsed() < Duration::from_millis(2_100));
        }
    }

    #[tokio::test]
    async fn a_refused_load_fail_is_a_bad_request_and_keeps_the_armed_status() {
        let name = "grpc:load-fail-refused";
        let engine = Engine::spawn_named(Default::default(), name.into(), true);
        let post = |status| {
            let worker = Path(name.to_string());
            fault_load_fail(worker, Query(query(&[("status", status)])))
        };
        assert_eq!(post("503").await.status(), StatusCode::OK);
        assert_eq!(post("200").await.status(), StatusCode::BAD_REQUEST);
        let refused = try_apply(name, |e| e.fault_load_fail(200));
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        assert_eq!(engine.fault_status().load_fail_status, 503);
        assert_eq!(post("0").await.status(), StatusCode::OK);
        assert_eq!(engine.fault_status().load_fail_status, 0);
    }

    #[tokio::test]
    async fn a_fail_that_would_do_nothing_clears_the_armed_fault() {
        let name = "grpc:fail-cleared";
        let engine = Engine::spawn_named(Default::default(), name.into(), true);
        let post = |pairs| fault_fail(Path(name.to_string()), Query(query(pairs)));
        for no_op in [
            &[][..],
            &[("status", "0")],
            &[("stall_ms", "0")],
            &[("status", "0"), ("count", "0")],
            &[("status", "0"), ("count", "1"), ("secs", "1")],
        ] {
            assert_eq!(post(&[("status", "503")]).await.status(), StatusCode::OK);
            assert!(engine.fault_status().fail.is_some());
            assert_eq!(post(no_op).await.status(), StatusCode::OK, "{no_op:?}");
            assert_eq!(engine.fault_status().fail, None, "{no_op:?}");
            assert_eq!(engine.inject(), None, "{no_op:?}");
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

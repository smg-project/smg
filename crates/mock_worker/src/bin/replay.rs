//! Replay a Mooncake-format trace through the gateway and score the routing.
//!
//! Each trace row is `{timestamp (ms), input_length, output_length, hash_ids}`,
//! where every `hash_id` stands for one 512-token block of prompt. The replayer
//! synthesizes a deterministic text block per `hash_id` (so rows sharing ids
//! share prompt prefixes exactly as the trace intends), sends each request as a
//! streaming chat completion at `timestamp / speedup` (open loop), and records
//! time to first token, inter-token latencies, the serving worker (the
//! gateway's `system_fingerprint`, set from the worker's `weight_version`
//! label) and the engine-reported `cached_tokens`. When the mock fleet's admin
//! API is given, every request is joined with the fleet's record of it, which
//! carries the arrival-time oracle: the most cached tokens any worker held.
//! A thinking model's streamed `reasoning_content` counts as output for TTFT
//! and ITL (reported separately as `reasoning_tokens`), and
//! `--chat-template-kwargs` reaches the chat template, e.g. to turn thinking off.
//! Requests share HTTP/1.1 keep-alive connections by default (`--connections
//! pooled`); `--connections fresh` gives every request a connection of its
//! own, for tail-sensitive runs, so a request is never queued behind a stream
//! in flight on a reused connection, which would show as one stream's worth
//! of TTFT on an otherwise idle gateway.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    convert::Infallible,
    fs,
    io::Write,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use futures::StreamExt;
use mock_worker::sse::{LineSplitter, SplitError, MAX_SSE_EVENT_BYTES};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::{
    sync::{watch, Semaphore},
    task::JoinSet,
};

#[derive(Parser, Debug, Clone)]
#[command(about = "Replay a Mooncake trace through the gateway and score routing quality")]
struct Args {
    /// Mooncake JSONL trace.
    #[arg(long)]
    trace: PathBuf,
    /// Gateway base URL.
    #[arg(long, default_value = "http://127.0.0.1:31000")]
    gateway: String,
    /// Model id to request.
    #[arg(long, default_value = "mock-model")]
    model: String,
    /// Arrival speedup: trace time is divided by this (finite, greater than 0).
    #[arg(long, default_value_t = 2.0, value_parser = parse_speedup)]
    speedup: f64,
    /// Rows to skip from the start of the trace.
    #[arg(long, default_value_t = 0)]
    skip: usize,
    /// Rows to replay after `skip` (0 = all).
    #[arg(long, default_value_t = 4000)]
    limit: usize,
    /// Words synthesized per 512-token trace block (about one token each).
    #[arg(long, default_value_t = 480)]
    words_per_block: usize,
    /// Cap on `max_tokens` per request (the trace's output_length otherwise).
    #[arg(long, default_value_t = 512)]
    max_output: u32,
    /// Safety cap on concurrently open requests.
    #[arg(long, default_value_t = 4096)]
    max_inflight: usize,
    /// Mock fleet admin API base URL (enables the oracle join).
    #[arg(long)]
    admin: Option<String>,
    /// First rows whose results are excluded from the statistics (warm-up).
    #[arg(long, default_value_t = 0)]
    warmup: usize,
    /// TTFT SLO in ms for goodput.
    #[arg(long, default_value_t = 500.0)]
    slo_ttft_ms: f64,
    /// Per-request mean inter-token latency (TPOT) SLO in ms for goodput.
    #[arg(long, default_value_t = 50.0)]
    slo_itl_ms: f64,
    /// Output directory for `summary.json` and `requests.csv`.
    #[arg(long, default_value = "replay-out")]
    out: PathBuf,
    /// Label stored in the summary.
    #[arg(long, default_value = "run")]
    label: String,
    /// Seed mixed into the synthesized text.
    #[arg(long, default_value_t = 7)]
    seed: u64,
    /// The gateway's log at debug level: its routing decisions are joined to
    /// the requests by request id, so the gateway's cache credit can be
    /// compared with what the engine served.
    #[arg(long)]
    gateway_log: Option<PathBuf>,
    /// The fleet's block size, to turn a credit in blocks into tokens.
    #[arg(long, default_value_t = 16)]
    block_size: u32,
    /// Rows of the per-request decision table written to `t4.md`.
    #[arg(long, default_value_t = 40)]
    t4_rows: usize,
    /// JSON object sent as `chat_template_kwargs` in every request body, for
    /// example `{"enable_thinking":false}` on a model that reasons by default;
    /// nothing is sent when absent.
    #[arg(long, value_parser = parse_json_object)]
    chat_template_kwargs: Option<Value>,
    /// How requests use connections: `pooled` (the default) reuses HTTP/1.1
    /// keep-alive connections, fewer handshakes, but a request can be handed
    /// a connection whose previous response is still streaming and then
    /// waits for that stream to end before the gateway reads it (rare: a
    /// few per hundred thousand streamed requests); `fresh` opens a
    /// connection per request and has it closed after the response, so a
    /// request never shares a connection with a stream in flight, the
    /// choice for tail-sensitive runs (max TTFT, stall hunting).
    #[arg(long, value_enum, default_value_t = Connections::Pooled)]
    connections: Connections,
}

/// The addresses a URL's host name resolves to now, for the client to pin:
/// a connection then never waits on a name lookup, which is one per
/// connection otherwise, one per request with `Connections::Fresh`, and a
/// lost lookup costs a resolver timeout of seconds. A host that is already
/// an address, or one that does not resolve here, is left to the client.
async fn pinned_addresses(url: &str) -> Option<(String, Vec<std::net::SocketAddr>)> {
    let url = reqwest::Url::parse(url).ok()?;
    let host = url.host_str()?.trim_matches(['[', ']']).to_string();
    if host.parse::<std::net::IpAddr>().is_ok() {
        return None;
    }
    let port = url.port_or_known_default()?;
    let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host.as_str(), port))
        .await
        .ok()?
        .collect();
    (!addrs.is_empty()).then_some((host, addrs))
}

/// How the replayer's requests use connections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Connections {
    /// A connection per request, closed after the response.
    Fresh,
    /// HTTP/1.1 keep-alive connections reused from a pool.
    Pooled,
}

/// The HTTP client for `connections`. With `Fresh` no idle connection is
/// kept and every request asks the server to close after the response
/// (`Connection: close`), so the server's side carries the TIME_WAIT and the
/// client's ephemeral ports stay free at rate; with `Pooled` up to
/// `max_inflight` keep-alive connections are kept and reused. The `pins`
/// are host names resolved once, so that no connection waits on a lookup.
fn http_client(
    connections: Connections,
    max_inflight: usize,
    pins: &[(String, Vec<std::net::SocketAddr>)],
) -> reqwest::Result<reqwest::Client> {
    let mut builder = http_client_builder().timeout(Duration::from_secs(600));
    for (host, addrs) in pins {
        builder = builder.resolve_to_addrs(host, addrs);
    }
    match connections {
        Connections::Fresh => {
            let mut headers = reqwest::header::HeaderMap::new();
            headers.insert(
                reqwest::header::CONNECTION,
                reqwest::header::HeaderValue::from_static("close"),
            );
            builder
                .pool_max_idle_per_host(0)
                .default_headers(headers)
                .build()
        }
        Connections::Pooled => builder.pool_max_idle_per_host(max_inflight).build(),
    }
}

/// A client builder with the process-level TLS crypto provider installed
/// (`ring`, the only backend compiled in, unless one is there already):
/// the tool's clients all come from here.
#[expect(
    clippy::disallowed_methods,
    reason = "the tool's one direct client construction; the process TLS crypto provider is installed first"
)]
fn http_client_builder() -> reqwest::ClientBuilder {
    mock_worker::tls::install_crypto_provider();
    reqwest::Client::builder()
}

#[derive(Deserialize, Debug, Clone)]
struct TraceRow {
    timestamp: u64,
    input_length: u32,
    output_length: u32,
    hash_ids: Vec<u64>,
}

#[derive(Serialize, Debug, Clone, Default)]
struct ReqResult {
    row: usize,
    trace_row: usize,
    trace_ts_ms: u64,
    trace_input_length: u32,
    sent_at_ms: f64,
    status: String,
    request_id: String,
    worker: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    completion_tokens_stated: bool,
    finish_reason_stated: bool,
    saw_done: bool,
    cached_above_prompt: bool,
    cached_tokens: u32,
    oracle_tokens: Option<u32>,
    queued_ms: Option<f64>,
    ttft_ms: Option<f64>,
    latency_ms: f64,
    itl_mean_ms: Option<f64>,
    itl_p99_ms: Option<f64>,
    tokens_seen: u32,
    /// Reasoning deltas (`reasoning_content`) the stream showed: they count
    /// for TTFT and ITL like text, separately from `tokens_seen`.
    reasoning_tokens: u32,
    /// Output tokens the engine counted but the stream never showed as text
    /// or reasoning (an incomplete UTF-8 piece the detokenizer holds back).
    invisible_tokens: u32,
    /// The gateway's `x-request-id` (the response id without its uuid tail).
    gateway_request_id: String,
    /// The gateway's routing branch for this request (from its debug log).
    branch: String,
    /// The gateway's cache credit in tokens, when its log states one.
    credit_tokens: Option<u32>,
    /// Whether the gateway's credit agrees with what the engine served.
    agree: Option<bool>,
}

const WORDS: &[&str] = &[
    "time",
    "year",
    "people",
    "way",
    "day",
    "man",
    "thing",
    "woman",
    "life",
    "child",
    "world",
    "school",
    "state",
    "family",
    "student",
    "group",
    "country",
    "problem",
    "hand",
    "part",
    "place",
    "case",
    "week",
    "company",
    "system",
    "program",
    "question",
    "work",
    "government",
    "number",
    "night",
    "point",
    "home",
    "water",
    "room",
    "mother",
    "area",
    "money",
    "story",
    "fact",
    "month",
    "lot",
    "right",
    "study",
    "book",
    "eye",
    "job",
    "word",
    "business",
    "issue",
    "side",
    "kind",
    "head",
    "house",
    "service",
    "friend",
    "father",
    "power",
    "hour",
    "game",
    "line",
    "end",
    "member",
    "law",
    "car",
    "city",
    "community",
    "name",
    "president",
    "team",
    "minute",
    "idea",
    "kid",
    "body",
    "information",
    "back",
    "parent",
    "face",
    "others",
    "level",
    "office",
    "door",
    "health",
    "person",
    "art",
    "war",
    "history",
    "party",
    "result",
    "change",
    "morning",
    "reason",
    "research",
    "girl",
    "guy",
    "moment",
    "air",
    "teacher",
    "force",
    "education",
    "foot",
    "boy",
    "age",
    "policy",
    "process",
    "music",
    "market",
    "sense",
    "nation",
    "plan",
    "college",
    "interest",
    "death",
    "experience",
    "effect",
    "use",
    "class",
    "control",
    "care",
    "field",
    "development",
    "role",
    "effort",
    "rate",
    "heart",
    "drug",
    "show",
    "leader",
    "light",
    "voice",
    "wife",
    "police",
    "mind",
    "price",
    "report",
    "decision",
    "son",
    "view",
    "relationship",
    "town",
    "road",
    "arm",
    "difference",
    "value",
    "building",
    "action",
    "model",
    "season",
    "society",
    "tax",
    "director",
    "position",
    "player",
    "record",
    "paper",
    "space",
    "ground",
    "form",
    "event",
    "official",
    "matter",
    "center",
    "couple",
    "site",
    "project",
    "activity",
    "star",
    "table",
    "need",
    "court",
    "oil",
    "situation",
    "cost",
    "industry",
    "figure",
    "street",
    "image",
    "phone",
    "data",
    "picture",
    "practice",
    "piece",
    "land",
    "product",
    "doctor",
    "wall",
    "patient",
    "worker",
    "news",
    "test",
    "movie",
    "north",
    "love",
    "support",
    "technology",
    "step",
    "baby",
    "computer",
    "type",
    "attention",
    "film",
    "tree",
    "source",
    "nothing",
    "network",
    "trade",
    "economy",
    "author",
    "window",
    "energy",
    "letter",
    "church",
    "cell",
    "ship",
    "island",
    "plant",
    "garden",
    "river",
    "bridge",
    "engine",
    "metal",
    "glass",
    "stone",
    "storm",
    "forest",
    "valley",
    "ocean",
    "desert",
    "signal",
    "memory",
    "logic",
];

/// Deterministic text for one trace block: `words_per_block` words drawn from
/// the vocabulary by a splitmix64 stream seeded with the block id.
fn block_text(hash_id: u64, seed: u64, words_per_block: usize) -> String {
    let mut x = hash_id
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed ^ 0xD1B5_4A32_D192_ED03);
    let mut out = String::with_capacity(words_per_block * 7);
    for i in 0..words_per_block {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        if i > 0 {
            out.push(' ');
        }
        out.push_str(WORDS[(z % WORDS.len() as u64) as usize]);
    }
    out
}

fn prompt_for(row: &TraceRow, seed: u64, words_per_block: usize) -> String {
    let mut prompt = String::new();
    for (i, id) in row.hash_ids.iter().enumerate() {
        if i > 0 {
            prompt.push('\n');
        }
        prompt.push_str(&block_text(*id, seed, words_per_block));
    }
    prompt
}

/// `--speedup`: a divisor of trace time, so it must be a finite number
/// greater than zero; anything else would make a due time infinite, negative
/// or NaN.
fn parse_speedup(raw: &str) -> Result<f64, String> {
    match raw.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!(
            "speedup must be a finite number greater than 0, got {raw}"
        )),
    }
}

/// `--chat-template-kwargs` must be a JSON object.
fn parse_json_object(raw: &str) -> Result<Value, String> {
    match serde_json::from_str::<Value>(raw) {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Err(format!("expected a JSON object, got {raw}")),
        Err(e) => Err(format!("not JSON: {e}")),
    }
}

/// The streaming chat completion for one trace row.
fn request_body(
    model: &str,
    prompt: &str,
    max_tokens: u32,
    chat_template_kwargs: Option<&Value>,
) -> Value {
    let mut body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    if let Some(kwargs) = chat_template_kwargs {
        body["chat_template_kwargs"] = kwargs.clone();
    }
    body
}

/// When a row stamped `trace_ts_ms` is due, relative to the window's first
/// row at `t0_ms`, at `speedup`. A row stamped before the first one (an
/// unsorted or hand-edited trace, or a window that starts on a reordered
/// row) is due at once rather than never: the difference saturates at zero
/// instead of wrapping. A due time too far ahead to represent is clamped.
fn due_after(trace_ts_ms: u64, t0_ms: u64, speedup: f64) -> Duration {
    let secs = trace_ts_ms.saturating_sub(t0_ms) as f64 / 1000.0 / speedup;
    Duration::try_from_secs_f64(secs).unwrap_or(Duration::MAX)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

struct Job {
    client: reqwest::Client,
    url: String,
    model: String,
    row_index: usize,
    trace_row: usize,
    row: TraceRow,
    body_prompt: String,
    max_output: u32,
    sent_at_ms: f64,
    chat_template_kwargs: Option<Value>,
}

async fn run_one(job: Job) -> ReqResult {
    let Job {
        client,
        url,
        model,
        row_index,
        trace_row,
        row,
        body_prompt,
        max_output,
        sent_at_ms,
        chat_template_kwargs,
    } = job;
    let max_tokens = row.output_length.clamp(1, max_output);
    let body = request_body(
        &model,
        &body_prompt,
        max_tokens,
        chat_template_kwargs.as_ref(),
    );
    let mut result = ReqResult {
        row: row_index,
        trace_row,
        trace_ts_ms: row.timestamp,
        trace_input_length: row.input_length,
        sent_at_ms,
        status: "ok".to_string(),
        ..Default::default()
    };
    let started = Instant::now();
    let response = match client.post(&url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            result.status = format!("send-error: {e}");
            result.latency_ms = started.elapsed().as_secs_f64() * 1000.0;
            return result;
        }
    };
    if !response.status().is_success() {
        result.status = format!("http-{}", response.status().as_u16());
        result.latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        return result;
    }
    result.gateway_request_id = response
        .headers()
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let mut stream = response.bytes_stream();
    let mut reader = SseReader::default();
    let mut observer = StreamObserver::default();
    while let Some(chunk) = stream.next().await {
        let chunk = match chunk {
            Ok(c) => c,
            Err(e) => {
                result.status = format!("stream-error: {e}");
                break;
            }
        };
        if let Err(e) = reader.feed(&chunk, |v| observer.observe(&v, Instant::now())) {
            result.status = format!("stream-error: {e}");
            break;
        }
    }
    result.latency_ms = started.elapsed().as_secs_f64() * 1000.0;
    result.saw_done = reader.saw_done();
    observer.finish(started, &mut result);
    result
}

/// What one streamed response reveals, chunk by chunk.
#[derive(Default)]
struct StreamObserver {
    request_id: String,
    worker: String,
    /// The first chunk that carried a token (text or reasoning) or the
    /// finish: a one-token answer whose token has no visible text still
    /// arrives here.
    first_signal: Option<Instant>,
    last_token: Option<Instant>,
    itls: Vec<f64>,
    tokens_seen: u32,
    reasoning_tokens: u32,
    prompt_tokens: u32,
    stated_completion_tokens: Option<u32>,
    cached_tokens: u32,
    sse_error: Option<String>,
    failed_finish: Option<&'static str>,
    finish_reason_stated: bool,
}

fn sse_error_status(err: &Value) -> String {
    let detail = ["code", "type"].into_iter().find_map(|key| {
        err.get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    });
    match detail {
        Some(detail) => format!("sse-error: {detail}"),
        None => "sse-error".to_string(),
    }
}

fn failed_finish_status(reason: &str) -> Option<&'static str> {
    match reason {
        "abort" => Some("finish-abort"),
        "error" => Some("finish-error"),
        "failed" => Some("finish-failed"),
        _ => None,
    }
}

impl StreamObserver {
    fn observe(&mut self, v: &Value, now: Instant) {
        if self.sse_error.is_some() {
            return;
        }
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            self.sse_error = Some(sse_error_status(err));
            return;
        }
        if self.request_id.is_empty() {
            if let Some(id) = v.get("id").and_then(Value::as_str) {
                self.request_id = id.to_string();
            }
        }
        if self.worker.is_empty() {
            if let Some(fp) = v.get("system_fingerprint").and_then(Value::as_str) {
                self.worker = fp.to_string();
            }
        }
        let choice = v
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first());
        let delta = choice.and_then(|c| c.get("delta"));
        let non_empty = |key: &str| {
            delta
                .and_then(|d| d.get(key))
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        };
        let has_content = non_empty("content");
        // A thinking model streams its reasoning first: `reasoning_content`
        // on chat deltas (`reasoning` on some engines). It is output too.
        let has_reasoning = non_empty("reasoning_content") || non_empty("reasoning");
        let finish_reason = choice
            .and_then(|c| c.get("finish_reason"))
            .filter(|f| !f.is_null());
        if let Some(reason) = finish_reason.and_then(Value::as_str) {
            self.failed_finish = failed_finish_status(reason);
        }
        let finished = finish_reason.is_some();
        if finished {
            self.finish_reason_stated = true;
        }
        if has_content || has_reasoning {
            if has_content {
                self.tokens_seen += 1;
            } else {
                self.reasoning_tokens += 1;
            }
            if let Some(prev) = self.last_token {
                self.itls.push((now - prev).as_secs_f64() * 1000.0);
            }
            self.first_signal.get_or_insert(now);
            self.last_token = Some(now);
            // A count that output follows is a running count, not the answer's.
            self.stated_completion_tokens = None;
        } else if finished {
            self.first_signal.get_or_insert(now);
        }
        if let Some(usage) = v.get("usage").filter(|u| !u.is_null()) {
            let as_u32 = |v: &Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
            let prompt = usage.get("prompt_tokens").and_then(as_u32);
            if let Some(n) = prompt.filter(|&n| n > 0) {
                self.prompt_tokens = n;
            }
            if let Some(n) = usage.get("completion_tokens").and_then(as_u32) {
                self.stated_completion_tokens = Some(n);
            }
            if let Some(n) = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(as_u32)
                .or_else(|| usage.get("cached_tokens").and_then(as_u32))
                .filter(|_| prompt != Some(0))
            {
                self.cached_tokens = n;
            }
        }
    }

    /// Fold observations into `result`. On an `ok` stream, `sse-error` wins
    /// over a failed finish reason (`abort`, `error`, `failed`), both ahead of
    /// `no-tokens` while keeping all seen fields; otherwise a finish-only
    /// stream with a counted token is invisible output and none is `no-tokens`.
    fn finish(self, started: Instant, result: &mut ReqResult) {
        result.request_id = self.request_id;
        result.worker = self.worker;
        result.prompt_tokens = self.prompt_tokens;
        result.cached_tokens = self.cached_tokens;
        result.finish_reason_stated = self.finish_reason_stated;
        result.cached_above_prompt =
            self.prompt_tokens > 0 && self.cached_tokens > self.prompt_tokens;
        result.tokens_seen = self.tokens_seen;
        result.reasoning_tokens = self.reasoning_tokens;
        let shown = self.tokens_seen + self.reasoning_tokens;
        result.ttft_ms = self
            .first_signal
            .map(|t| (t - started).as_secs_f64() * 1000.0);
        if !self.itls.is_empty() {
            let mut sorted = self.itls.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            result.itl_mean_ms = Some(mean(&self.itls));
            result.itl_p99_ms = Some(percentile(&sorted, 0.99));
        }
        match self.stated_completion_tokens {
            Some(n) => {
                result.completion_tokens = n;
                result.completion_tokens_stated = true;
            }
            None => {
                result.completion_tokens = shown;
                result.completion_tokens_stated = false;
            }
        }
        if shown == 0 && result.completion_tokens > 0 && result.ttft_ms.is_some() {
            result.invisible_tokens = result.completion_tokens;
        }
        if result.status == "ok" {
            if let Some(status) = self.sse_error {
                result.status = status;
            } else if let Some(status) = self.failed_finish {
                result.status = status.to_string();
            } else if result.ttft_ms.is_none() || (result.completion_tokens == 0 && shown == 0) {
                result.status = "no-tokens".to_string();
            }
        }
    }
}

/// One routing decision from the gateway's debug log.
#[derive(Clone, Debug, Default, PartialEq)]
struct Decision {
    worker: String,
    branch: String,
    /// `matched_ratio=` on the tree path.
    matched_ratio: Option<f64>,
    /// `overlap_tokens=` / `overlap_blocks=`, when the gateway logs them.
    overlap_tokens: Option<u32>,
    overlap_blocks: Option<u32>,
}

impl Decision {
    /// The credit in tokens, floored to the block, when the log states one.
    fn credit_tokens(&self, prompt_tokens: u32, block_size: u32) -> Option<u32> {
        let bs = block_size.max(1);
        if let Some(t) = self.overlap_tokens {
            return Some(t / bs * bs);
        }
        if let Some(b) = self.overlap_blocks {
            return Some(b * bs);
        }
        self.matched_ratio
            .map(|r| ((r * f64::from(prompt_tokens)) as u32) / bs * bs)
    }

    fn claims_overlap(&self) -> bool {
        matches!(self.branch.as_str(), "event_hit" | "event_spill")
            || self.branch.starts_with("hit")
            || self.branch.contains("cache_hit")
    }
}

/// The value of `name="..."` or `name=<token>` in a log line.
fn log_field<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let start = line.find(&format!("{name}="))? + name.len() + 1;
    let rest = &line[start..];
    if let Some(quoted) = rest.strip_prefix('"') {
        quoted.split('"').next()
    } else {
        rest.split(|c: char| c.is_whitespace() || c == ',' || c == '}')
            .next()
    }
}

/// A log line without its ANSI colour sequences (`ESC [ ... m`), which the
/// gateway writes even into a file.
fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' && chars.peek() == Some(&'[') {
            chars.next();
            for d in chars.by_ref() {
                if ('@'..='~').contains(&d) {
                    break;
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// The gateway's routing decisions by request id: the last decision line of
/// each request (`Event-driven routing` and `Cache-aware selection` lines).
fn parse_decisions(text: &str) -> HashMap<String, Decision> {
    let mut out = HashMap::new();
    for raw in text.lines() {
        if !(raw.contains("Event-driven routing") || raw.contains("Cache-aware selection")) {
            continue;
        }
        let clean = strip_ansi(raw);
        let line = clean.as_str();
        let Some(id) = log_field(line, "request_id") else {
            continue;
        };
        let branch = log_field(line, "branch").unwrap_or_else(|| {
            if line.contains("no overlap") {
                "expected_wait_fallback"
            } else {
                "?"
            }
        });
        out.insert(
            id.to_string(),
            Decision {
                worker: log_field(line, "worker").unwrap_or_default().to_string(),
                branch: branch.to_string(),
                matched_ratio: log_field(line, "matched_ratio").and_then(|v| v.parse().ok()),
                overlap_tokens: log_field(line, "overlap_tokens").and_then(|v| v.parse().ok()),
                overlap_blocks: log_field(line, "overlap_blocks").and_then(|v| v.parse().ok()),
            },
        );
    }
    out
}

/// The gateway's request id is the response id without its uuid tail
/// (`-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`, 37 bytes).
fn request_id_prefix(id: &str) -> String {
    let bytes = id.as_bytes();
    if bytes.len() > 37 {
        let tail = &bytes[bytes.len() - 37..];
        let uuid_shaped = [0usize, 9, 14, 19, 24].iter().all(|&i| tail[i] == b'-')
            && tail
                .iter()
                .enumerate()
                .all(|(i, b)| matches!(i, 0 | 9 | 14 | 19 | 24) || b.is_ascii_hexdigit());
        if uuid_shaped {
            return id[..bytes.len() - 37].to_string();
        }
    }
    id.to_string()
}

fn decision_summary(ok: &[&ReqResult], decisions: usize) -> Value {
    let joined: Vec<&&ReqResult> = ok.iter().filter(|r| !r.branch.is_empty()).collect();
    let agree = joined.iter().filter(|r| r.agree == Some(true)).count();
    let credit_known = joined.iter().filter(|r| r.credit_tokens.is_some()).count();
    let mut by_branch: BTreeMap<String, (usize, usize, u64)> = BTreeMap::new();
    for r in &joined {
        let e = by_branch.entry(r.branch.clone()).or_insert((0, 0, 0));
        e.0 += 1;
        e.1 += usize::from(r.agree == Some(true));
        e.2 += u64::from(r.cached_tokens);
    }
    json!({
        "decisions_in_log": decisions,
        "joined": joined.len(),
        "credit_known": credit_known,
        "agree": agree,
        "disagree": joined.len() - agree,
        "by_branch": by_branch.iter().map(|(b, (n, a, cached))| json!({
            "branch": b, "requests": n, "agree": a,
            "engine_cached_tokens_mean": if *n == 0 { 0.0 } else { *cached as f64 / *n as f64 },
        })).collect::<Vec<_>>(),
    })
}

/// Replaces `,` with `;`, CR/LF with a space and `"` with `'` so plain CSV rows never shift or split.
fn csv_cell<'a>(raw: &'a str, altered: &mut usize) -> Cow<'a, str> {
    if !raw
        .bytes()
        .any(|b| matches!(b, b',' | b'"' | b'\r' | b'\n'))
    {
        return Cow::Borrowed(raw);
    }
    *altered += 1;
    Cow::Owned(
        raw.chars()
            .map(|c| match c {
                ',' => ';',
                '"' => '\'',
                '\r' | '\n' => ' ',
                c => c,
            })
            .collect(),
    )
}

/// Escapes `|` as `\|` (doubling preceding `\`) and replaces CR/LF with a space for Markdown cells.
fn md_cell<'a>(raw: &'a str, altered: &mut usize) -> Cow<'a, str> {
    if !raw.bytes().any(|b| matches!(b, b'|' | b'\r' | b'\n')) {
        return Cow::Borrowed(raw);
    }
    *altered += 1;
    let mut out = String::with_capacity(raw.len() + 2);
    let mut slashes = 0usize;
    for ch in raw.chars() {
        match ch {
            '\\' => slashes += 1,
            '|' => {
                out.extend(std::iter::repeat_n('\\', slashes * 2 + 1));
                out.push('|');
                slashes = 0;
            }
            '\r' | '\n' => {
                out.extend(std::iter::repeat_n('\\', slashes));
                out.push(' ');
                slashes = 0;
            }
            other => {
                out.extend(std::iter::repeat_n('\\', slashes));
                out.push(other);
                slashes = 0;
            }
        }
    }
    out.extend(std::iter::repeat_n('\\', slashes));
    Cow::Owned(out)
}

fn warn_sanitized(file: &str, altered: usize) {
    if altered > 0 {
        let noun = if altered == 1 { "cell" } else { "cells" };
        eprintln!("{file}: sanitized {altered} text {noun} to keep columns aligned");
    }
}

fn unstated_completion_token_requests<'a>(rows: impl IntoIterator<Item = &'a ReqResult>) -> usize {
    rows.into_iter()
        .filter(|r| r.status == "ok" && !r.completion_tokens_stated)
        .count()
}

fn ok_rows_notice(count: usize, msg: &str) -> Option<String> {
    (count > 0).then(|| {
        let noun = if count == 1 { "request" } else { "requests" };
        format!("requests.csv: {count} ok {noun} {msg}")
    })
}

fn warn_unstated_completion_tokens(count: usize) {
    if let Some(line) = ok_rows_notice(
        count,
        "stated no final usage.completion_tokens; wrote the count of chunks seen",
    ) {
        eprintln!("{line}");
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct StreamShapeCounts {
    unstated_finish_reason: usize,
    missing_done: usize,
    cached_above_prompt: usize,
}

fn stream_shape_counts<'a>(rows: impl IntoIterator<Item = &'a ReqResult>) -> StreamShapeCounts {
    let mut counts = StreamShapeCounts::default();
    for r in rows {
        if r.status != "ok" {
            continue;
        }
        counts.unstated_finish_reason += usize::from(!r.finish_reason_stated);
        counts.missing_done += usize::from(!r.saw_done);
        counts.cached_above_prompt += usize::from(r.cached_above_prompt);
    }
    counts
}

fn stream_shape_notices(counts: StreamShapeCounts) -> Vec<String> {
    [
        (
            counts.unstated_finish_reason,
            "stated no non-null choices[0].finish_reason",
        ),
        (counts.missing_done, "ended without data: [DONE]"),
        (
            counts.cached_above_prompt,
            "stated cached_tokens above prompt_tokens",
        ),
    ]
    .into_iter()
    .filter_map(|(n, msg)| ok_rows_notice(n, msg))
    .collect()
}

/// The per-request decision table (`t4.md`): `implied overlap` is the
/// gateway's stated credit when its log carries one, `-` otherwise (then
/// `agree` compares the branch's claim of an overlap with the engine).
fn decision_table(results: &[ReqResult], rows: usize) -> (String, usize) {
    let mut out = String::from(
        "| phase | idx | worker | branch | prompt_tokens | engine cached_tokens | implied overlap | agree |
|---|---|---|---|---|---|---|---|
",
    );
    let joined: Vec<&ReqResult> = results
        .iter()
        .filter(|r| r.status == "ok" && !r.branch.is_empty())
        .collect();
    let mut altered = 0usize;
    for r in joined.iter().take(rows) {
        let worker = r.worker.rsplit(':').next().unwrap_or(&r.worker);
        out.push_str(&format!(
            "| replay | {} | {} | {} | {} | {} | {} | {} |
",
            r.row,
            md_cell(worker, &mut altered),
            md_cell(&r.branch, &mut altered),
            r.prompt_tokens,
            r.cached_tokens,
            r.credit_tokens
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string()),
            r.agree.map(|v| v.to_string()).unwrap_or_default()
        ));
    }
    let agree = joined.iter().filter(|r| r.agree == Some(true)).count();
    out.push_str(&format!(
        "
agreement: {agree}/{} (gateway credit vs engine truth; {} rows shown)
",
        joined.len(),
        joined.len().min(rows)
    ));
    (out, altered)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SseReadError {
    LineTooLong { limit: usize },
    EventTooLong { limit: usize },
}

impl std::fmt::Display for SseReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::LineTooLong { limit } => {
                SplitError::<Infallible>::LineTooLong { limit: *limit }.fmt(f)
            }
            Self::EventTooLong { limit } => write!(f, "SSE event exceeded {limit} bytes"),
        }
    }
}

struct SseReader {
    lines: LineSplitter,
    frame: String,
    frame_lines: usize,
    failed: Option<SseReadError>,
    saw_done: bool,
}

impl Default for SseReader {
    fn default() -> Self {
        Self {
            lines: LineSplitter::new(Some(MAX_SSE_EVENT_BYTES)),
            frame: String::new(),
            frame_lines: 0,
            failed: None,
            saw_done: false,
        }
    }
}

impl SseReader {
    fn saw_done(&self) -> bool {
        self.saw_done
    }

    fn clear_frame(&mut self) {
        self.frame.clear();
        self.frame_lines = 0;
    }

    fn feed(&mut self, bytes: &[u8], mut on_value: impl FnMut(Value)) -> Result<(), SseReadError> {
        if let Some(err) = self.failed {
            return Err(err);
        }
        let mut lines = std::mem::take(&mut self.lines);
        let res = lines.try_feed(bytes, |line| {
            if line.is_empty() {
                self.flush_frame(&mut on_value);
            } else if let Some(rest) = String::from_utf8_lossy(line).strip_prefix("data:") {
                let data = rest.trim();
                let needed = self
                    .frame
                    .len()
                    .saturating_add(usize::from(self.frame_lines > 0))
                    .saturating_add(data.len());
                if needed >= MAX_SSE_EVENT_BYTES {
                    self.clear_frame();
                    return Err(SseReadError::EventTooLong {
                        limit: MAX_SSE_EVENT_BYTES,
                    });
                }
                if needed > self.frame.capacity() {
                    let target = self
                        .frame
                        .capacity()
                        .saturating_mul(2)
                        .max(needed)
                        .min(MAX_SSE_EVENT_BYTES);
                    self.frame.reserve_exact(target - self.frame.len());
                }
                if self.frame_lines > 0 {
                    self.frame.push('\n');
                }
                self.frame.push_str(data);
                self.frame_lines += 1;
            }
            Ok(())
        });
        self.lines = lines;
        match res {
            Ok(()) => Ok(()),
            Err(SplitError::LineTooLong { limit }) => {
                let err = SseReadError::LineTooLong { limit };
                self.failed = Some(err);
                self.clear_frame();
                Err(err)
            }
            Err(SplitError::Callback(err)) => {
                self.failed = Some(err);
                Err(err)
            }
        }
    }

    #[cfg(test)]
    fn feed_vec(&mut self, bytes: &[u8]) -> Vec<Value> {
        let mut out = Vec::new();
        self.feed(bytes, |v| out.push(v))
            .expect("SSE stream within limits");
        out
    }

    fn flush_frame(&mut self, on_value: &mut impl FnMut(Value)) {
        if self.frame_lines == 0 {
            return;
        }
        match parse_sse_payload(&self.frame) {
            Some(SsePayload::Done) => self.saw_done = true,
            Some(SsePayload::Json(v)) => on_value(v),
            None if self.frame_lines > 1 => {
                for line in self.frame.split('\n') {
                    match parse_sse_payload(line) {
                        Some(SsePayload::Done) => self.saw_done = true,
                        Some(SsePayload::Json(v)) => on_value(v),
                        None => {}
                    }
                }
            }
            None => {}
        }
        self.clear_frame();
    }
}

enum SsePayload {
    Done,
    Json(Value),
}

fn parse_sse_payload(data: &str) -> Option<SsePayload> {
    if data.trim() == "[DONE]" {
        Some(SsePayload::Done)
    } else {
        serde_json::from_str::<Value>(data)
            .ok()
            .map(SsePayload::Json)
    }
}

#[derive(Deserialize, Debug)]
struct AdminRecords {
    records: Vec<AdminRecord>,
    next: u64,
}

#[derive(Deserialize, Debug, Clone)]
struct AdminRecord {
    request_id: String,
    worker: String,
    cached_tokens: u32,
    /// Of `cached_tokens`, those restored from the mock's shared KV tier (0
    /// without the tier; absent from mock builds older than the tier).
    #[serde(default)]
    restored_tokens: u32,
    oracle_tokens: u32,
    queued_ms: f64,
}

async fn fetch_admin_records(client: &reqwest::Client, admin: &str) -> Result<Vec<AdminRecord>> {
    let mut since = 0u64;
    let mut all = Vec::new();
    loop {
        let page: AdminRecords = client
            .get(format!("{admin}/admin/requests?since={since}&limit=50000"))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        if page.records.is_empty() {
            break;
        }
        since = page.next;
        all.extend(page.records);
    }
    Ok(all)
}

/// One worker's line of the mock admin API's `GET /admin/fleet` snapshot.
#[derive(Deserialize, Debug, Clone)]
struct FleetWorker {
    worker: String,
    #[serde(default)]
    num_running_reqs: u64,
    #[serde(default)]
    num_waiting_reqs: u64,
    #[serde(default)]
    num_waiting_uncached_tokens: u64,
    #[serde(default)]
    token_usage: f64,
    #[serde(default)]
    num_cached_blocks: u64,
    #[serde(default)]
    num_preemptions: u64,
    #[serde(default)]
    num_kv_batches: u64,
}

#[derive(Deserialize, Debug)]
struct FleetSnapshot {
    workers: Vec<FleetWorker>,
}

const FLEET_CSV_HEADER: &str =
    "t_s,worker,running,waiting,waiting_uncached_tokens,token_usage,cached_blocks,preemptions,kv_batches";

/// Samples the fleet's admin snapshot once a second into `path` (`fleet.csv`:
/// one row per worker per tick, seconds since `start`) until `stop` turns
/// true. The header is written before the first poll, so the file exists
/// with a header even when the admin API never answers; a failed poll is
/// skipped, not fatal. Returns `(rows, altered_cells)`.
async fn sample_fleet(
    client: reqwest::Client,
    admin: String,
    path: PathBuf,
    start: Instant,
    mut stop: watch::Receiver<bool>,
) -> Result<(usize, usize)> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut out = String::from(FLEET_CSV_HEADER);
    out.push('\n');
    fs::write(&path, &out)?;
    let mut file = fs::OpenOptions::new().append(true).open(&path)?;
    let url = format!("{}/admin/fleet", admin.trim_end_matches('/'));
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let (mut rows, mut altered) = (0usize, 0usize);
    loop {
        tokio::select! {
            _ = tick.tick() => {}
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    break;
                }
                continue;
            }
        }
        let t_s = start.elapsed().as_secs_f64();
        let snapshot = match client.get(&url).send().await {
            Ok(resp) => resp.json::<FleetSnapshot>().await,
            Err(e) => Err(e),
        };
        let Ok(snapshot) = snapshot else {
            continue;
        };
        let mut chunk = String::new();
        for w in &snapshot.workers {
            chunk.push_str(&format!(
                "{t_s:.1},{},{},{},{},{:.4},{},{},{}\n",
                csv_cell(&w.worker, &mut altered),
                w.num_running_reqs,
                w.num_waiting_reqs,
                w.num_waiting_uncached_tokens,
                w.token_usage,
                w.num_cached_blocks,
                w.num_preemptions,
                w.num_kv_batches
            ));
            rows += 1;
        }
        file.write_all(chunk.as_bytes())?;
    }
    file.flush()?;
    Ok((rows, altered))
}

fn requests_csv(results: &[ReqResult]) -> (String, usize) {
    let mut csv = String::from("row,trace_ts_ms,trace_input_length,sent_at_ms,status,request_id,worker,prompt_tokens,completion_tokens,cached_tokens,oracle_tokens,queued_ms,ttft_ms,latency_ms,itl_mean_ms,itl_p99_ms,tokens_seen,reasoning_tokens,invisible_tokens,gateway_request_id,branch,credit_tokens,agree,trace_row\n");
    let mut altered = 0usize;
    for r in results {
        csv.push_str(&format!(
            "{},{},{},{:.1},{},{},{},{},{},{},{},{},{},{:.1},{},{},{},{},{},{},{},{},{},{}\n",
            r.row,
            r.trace_ts_ms,
            r.trace_input_length,
            r.sent_at_ms,
            csv_cell(&r.status, &mut altered),
            csv_cell(&r.request_id, &mut altered),
            csv_cell(&r.worker, &mut altered),
            r.prompt_tokens,
            r.completion_tokens,
            r.cached_tokens,
            r.oracle_tokens.map(|v| v.to_string()).unwrap_or_default(),
            r.queued_ms.map(|v| format!("{v:.1}")).unwrap_or_default(),
            r.ttft_ms.map(|v| format!("{v:.1}")).unwrap_or_default(),
            r.latency_ms,
            r.itl_mean_ms.map(|v| format!("{v:.2}")).unwrap_or_default(),
            r.itl_p99_ms.map(|v| format!("{v:.2}")).unwrap_or_default(),
            r.tokens_seen,
            r.reasoning_tokens,
            r.invisible_tokens,
            csv_cell(&r.gateway_request_id, &mut altered),
            csv_cell(&r.branch, &mut altered),
            r.credit_tokens.map(|v| v.to_string()).unwrap_or_default(),
            r.agree.map(|v| v.to_string()).unwrap_or_default(),
            r.trace_row,
        ));
    }
    (csv, altered)
}

fn build_summary(
    args: &Args,
    results: &[ReqResult],
    row_count: usize,
    wall_s: f64,
    decisions: usize,
    truth_per_worker: &Value,
) -> Value {
    let scored: Vec<&ReqResult> = results.iter().filter(|r| r.row >= args.warmup).collect();
    let ok: Vec<&ReqResult> = scored
        .iter()
        .copied()
        .filter(|r| r.status == "ok")
        .collect();
    let mut ttft: Vec<f64> = ok.iter().filter_map(|r| r.ttft_ms).collect();
    ttft.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut itl_means: Vec<f64> = ok.iter().filter_map(|r| r.itl_mean_ms).collect();
    itl_means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut itl_p99s: Vec<f64> = ok.iter().filter_map(|r| r.itl_p99_ms).collect();
    itl_p99s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut e2e: Vec<f64> = ok.iter().map(|r| r.latency_ms).collect();
    e2e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let prompt_total: u64 = ok.iter().map(|r| u64::from(r.prompt_tokens)).sum();
    let cached_total: u64 = ok.iter().map(|r| u64::from(r.cached_tokens)).sum();
    let oracle_total: u64 = ok
        .iter()
        .filter_map(|r| r.oracle_tokens)
        .map(u64::from)
        .sum();
    let oracle_known = ok.iter().filter(|r| r.oracle_tokens.is_some()).count();
    let within_slo = ok
        .iter()
        .filter(|r| {
            r.ttft_ms.is_some_and(|t| t <= args.slo_ttft_ms)
                && r.itl_mean_ms.is_none_or(|m| m <= args.slo_itl_ms)
        })
        .count();
    let within_slo_strict = ok
        .iter()
        .filter(|r| {
            r.ttft_ms.is_some_and(|t| t <= args.slo_ttft_ms)
                && r.itl_p99_ms.is_none_or(|p| p <= args.slo_itl_ms)
        })
        .count();
    let mut per_worker: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for r in &ok {
        let e = per_worker.entry(r.worker.clone()).or_insert((0, 0));
        e.0 += 1;
        e.1 += u64::from(r.prompt_tokens.saturating_sub(r.cached_tokens));
    }
    let counts: Vec<f64> = per_worker.values().map(|v| v.0 as f64).collect();
    let balance_max_over_mean = if counts.is_empty() {
        f64::NAN
    } else {
        counts.iter().copied().fold(0.0, f64::max) / mean(&counts)
    };
    let stream_shape = stream_shape_counts(ok.iter().copied());
    json!({
        "label": args.label,
        "rows": row_count,
        "scored": scored.len(),
        "ok": ok.len(),
        "errors": scored.len() - ok.len(),
        "invisible_token_requests": ok.iter().filter(|r| r.invisible_tokens > 0).count(),
        "unstated_completion_token_requests": unstated_completion_token_requests(ok.iter().copied()),
        "unstated_finish_reason_requests": stream_shape.unstated_finish_reason,
        "missing_done_requests": stream_shape.missing_done,
        "cached_above_prompt_requests": stream_shape.cached_above_prompt,
        "reasoning_tokens": ok.iter().map(|r| u64::from(r.reasoning_tokens)).sum::<u64>(),
        "speedup": args.speedup,
        "wall_s": wall_s,
        "req_per_s": ok.len() as f64 / wall_s,
        "ttft_ms": {"mean": mean(&ttft), "p50": percentile(&ttft, 0.5), "p90": percentile(&ttft, 0.9), "p99": percentile(&ttft, 0.99)},
        "itl_mean_ms": {"mean": mean(&itl_means), "p90": percentile(&itl_means, 0.9), "p99": percentile(&itl_means, 0.99)},
        "itl_p99_ms_per_request": {"p50": percentile(&itl_p99s, 0.5), "p90": percentile(&itl_p99s, 0.9)},
        "e2e_ms": {"p50": percentile(&e2e, 0.5), "p99": percentile(&e2e, 0.99)},
        "goodput_req_per_s": within_slo as f64 / wall_s,
        "within_slo_fraction": if ok.is_empty() { f64::NAN } else { within_slo as f64 / ok.len() as f64 },
        "within_slo_strict_fraction": if ok.is_empty() { f64::NAN } else { within_slo_strict as f64 / ok.len() as f64 },
        "prefix_reuse": if prompt_total == 0 { f64::NAN } else { cached_total as f64 / prompt_total as f64 },
        "oracle_prefix_reuse": if prompt_total == 0 || oracle_known == 0 { f64::NAN } else { oracle_total as f64 / prompt_total as f64 },
        "hit_over_oracle": if oracle_total == 0 { f64::NAN } else { cached_total as f64 / oracle_total as f64 },
        "oracle_known": oracle_known,
        "per_worker_requests": per_worker.iter().map(|(w, v)| json!({"worker": w, "requests": v.0, "uncached_prompt_tokens": v.1})).collect::<Vec<_>>(),
        "t4": decision_summary(&ok, decisions),
        "engine_truth_per_worker": truth_per_worker.get("workers").cloned().unwrap_or(Value::Array(Vec::new())),
        "balance_max_over_mean": balance_max_over_mean,
        "slo": {"ttft_ms": args.slo_ttft_ms, "itl_ms": args.slo_itl_ms, "itl_metric": "per-request mean (strict variant: per-request p99)"},
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    mock_worker::tls::install_crypto_provider();
    let args = Args::parse();
    let text = fs::read_to_string(&args.trace)
        .with_context(|| format!("reading {}", args.trace.display()))?;
    let rows: Vec<TraceRow> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<TraceRow>(l).map_err(|e| anyhow!("{e}: {l}")))
        .collect::<Result<_>>()?;
    let end = if args.limit == 0 {
        rows.len()
    } else {
        (args.skip + args.limit).min(rows.len())
    };
    let rows: Vec<TraceRow> = rows[args.skip.min(rows.len())..end].to_vec();
    if rows.is_empty() {
        return Err(anyhow!("no rows selected"));
    }
    let t0 = rows[0].timestamp;
    let mut pins = Vec::new();
    for url in std::iter::once(&args.gateway).chain(args.admin.iter()) {
        if let Some(pin) = pinned_addresses(url).await {
            pins.push(pin);
        }
    }
    let client = http_client(args.connections, args.max_inflight, &pins)?;
    let url = format!("{}/v1/chat/completions", args.gateway.trim_end_matches('/'));
    let inflight = Arc::new(Semaphore::new(args.max_inflight));
    let mut set: JoinSet<ReqResult> = JoinSet::new();
    let start = Instant::now();
    let (stop_fleet, fleet_stop_rx) = watch::channel(false);
    let mut fleet_set: JoinSet<Result<(usize, usize)>> = JoinSet::new();
    if let Some(admin) = &args.admin {
        fleet_set.spawn(sample_fleet(
            client.clone(),
            admin.clone(),
            args.out.join("fleet.csv"),
            start,
            fleet_stop_rx,
        ));
    }
    eprintln!(
        "replaying {} rows at {}x ({:.0} s of trace), {} words/block, max_output {}",
        rows.len(),
        args.speedup,
        rows.last().map_or(0, |r| r.timestamp.saturating_sub(t0)) as f64 / 1000.0,
        args.words_per_block,
        args.max_output
    );
    for (i, row) in rows.iter().enumerate() {
        let due = due_after(row.timestamp, t0, args.speedup);
        let elapsed = start.elapsed();
        if due > elapsed {
            tokio::time::sleep(due - elapsed).await;
        }
        let permit = inflight.clone().acquire_owned().await?;
        let prompt = prompt_for(row, args.seed, args.words_per_block);
        let job = Job {
            client: client.clone(),
            url: url.clone(),
            model: args.model.clone(),
            row_index: i,
            trace_row: args.skip + i,
            row: row.clone(),
            body_prompt: prompt,
            max_output: args.max_output,
            sent_at_ms: start.elapsed().as_secs_f64() * 1000.0,
            chat_template_kwargs: args.chat_template_kwargs.clone(),
        };
        set.spawn(async move {
            let _permit = permit;
            run_one(job).await
        });
        if (i + 1) % 500 == 0 {
            eprintln!(
                "  sent {} / {} ({:.0} s)",
                i + 1,
                rows.len(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    let mut results: Vec<ReqResult> = Vec::with_capacity(rows.len());
    while let Some(joined) = set.join_next().await {
        match joined {
            Ok(r) => results.push(r),
            Err(e) => eprintln!("task failed: {e}"),
        }
    }
    let wall_s = start.elapsed().as_secs_f64();
    results.sort_by_key(|r| r.row);
    if !fleet_set.is_empty() {
        let _ = stop_fleet.send(true);
        match fleet_set.join_next().await {
            Some(Ok(Ok((rows, altered)))) => {
                eprintln!("fleet series: {rows} rows in fleet.csv");
                warn_sanitized("fleet.csv", altered);
            }
            Some(Ok(Err(e))) => eprintln!("fleet series not written: {e}"),
            Some(Err(e)) => eprintln!("fleet series task failed: {e}"),
            None => {}
        }
    }

    let mut admin_rows: HashMap<String, AdminRecord> = HashMap::new();
    if let Some(admin) = &args.admin {
        match fetch_admin_records(&client, admin.trim_end_matches('/')).await {
            Ok(recs) => {
                for r in recs {
                    admin_rows.insert(r.request_id.clone(), r);
                }
            }
            Err(e) => eprintln!("admin records unavailable: {e}"),
        }
        for r in &mut results {
            if let Some(a) = admin_rows.get(&r.request_id) {
                r.oracle_tokens = Some(a.oracle_tokens.max(a.cached_tokens));
                r.queued_ms = Some(a.queued_ms);
                if r.worker.is_empty() {
                    r.worker = a.worker.clone();
                }
                if r.cached_tokens == 0 && a.cached_tokens > 0 {
                    r.cached_tokens = a.cached_tokens;
                }
            }
        }
    }

    let mut decisions: HashMap<String, Decision> = HashMap::new();
    if let Some(log) = &args.gateway_log {
        match fs::read_to_string(log) {
            Ok(text) => decisions = parse_decisions(&text),
            Err(e) => eprintln!("gateway log unreadable: {e}"),
        }
        for r in &mut results {
            let key = if r.gateway_request_id.is_empty() {
                request_id_prefix(&r.request_id)
            } else {
                r.gateway_request_id.clone()
            };
            if let Some(d) = decisions.get(&key) {
                r.branch.clone_from(&d.branch);
                r.credit_tokens = d.credit_tokens(r.prompt_tokens, args.block_size);
                // The gateway's index holds the workers' own caches: what an engine restored from
                // the shared tier is no credit it could have given.
                let restored = admin_rows
                    .get(&r.request_id)
                    .map_or(0, |a| a.restored_tokens);
                let own = r.cached_tokens.saturating_sub(restored);
                r.agree = Some(match r.credit_tokens {
                    Some(credit) => credit == own,
                    None => d.claims_overlap() == (own > 0),
                });
            }
        }
    }
    let mut truth_per_worker: Value = Value::Null;
    if let Some(admin) = &args.admin {
        match client
            .get(format!("{}/admin/truth", admin.trim_end_matches('/')))
            .send()
            .await
        {
            Ok(resp) => truth_per_worker = resp.json().await.unwrap_or(Value::Null),
            Err(e) => eprintln!("engine truth unavailable: {e}"),
        }
    }

    let summary = build_summary(
        &args,
        &results,
        rows.len(),
        wall_s,
        decisions.len(),
        &truth_per_worker,
    );
    fs::create_dir_all(&args.out)?;
    fs::write(
        args.out.join("summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    let (csv, altered_csv) = requests_csv(&results);
    fs::write(args.out.join("requests.csv"), csv)?;
    warn_sanitized("requests.csv", altered_csv);
    warn_unstated_completion_tokens(unstated_completion_token_requests(&results));
    for line in stream_shape_notices(stream_shape_counts(&results)) {
        eprintln!("{line}");
    }
    let (table, altered_t4) = decision_table(&results, args.t4_rows);
    fs::write(args.out.join("t4.md"), table)?;
    warn_sanitized("t4.md", altered_t4);
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-endpoint HTTP/1.1 server answering every request with the given
    /// body (what `GET /admin/fleet` returns), for the fleet sampler test.
    async fn serve_json(body: &'static str) -> (String, JoinSet<()>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut server: JoinSet<()> = JoinSet::new();
        server.spawn(async move {
            let mut conns: JoinSet<()> = JoinSet::new();
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                conns.spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let mut n = 0;
                    while n < buf.len() {
                        let Ok(k) = sock.read(&mut buf[n..]).await else {
                            return;
                        };
                        if k == 0 {
                            return;
                        }
                        n += k;
                        if buf[..n].windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        (format!("http://{addr}"), server)
    }

    #[tokio::test]
    async fn fleet_series_has_a_header_and_one_row_per_worker_per_second() {
        let (admin, _server) = serve_json(
            r#"{"workers":[{"worker":"grpc:1","num_running_reqs":2,"num_waiting_reqs":1,"num_waiting_uncached_tokens":300,"token_usage":0.25,"num_cached_blocks":40,"num_preemptions":0,"num_kv_batches":9},{"worker":"grpc:2","num_running_reqs":0,"num_waiting_reqs":0,"token_usage":0.0,"num_cached_blocks":0,"num_preemptions":0,"num_kv_batches":0}]}"#,
        )
        .await;
        let dir = std::env::temp_dir().join(format!("replay-fleet-{}", std::process::id()));
        let path = dir.join("fleet.csv");
        let (stop, rx) = watch::channel(false);
        let client = http_client_builder().no_proxy().build().expect("client");
        let mut sampler: JoinSet<Result<(usize, usize)>> = JoinSet::new();
        sampler.spawn(sample_fleet(
            client,
            admin,
            path.clone(),
            Instant::now(),
            rx,
        ));
        tokio::time::sleep(Duration::from_millis(2600)).await;
        let _ = stop.send(true);
        let (rows, altered) = sampler
            .join_next()
            .await
            .expect("a task")
            .expect("join")
            .expect("sampler");
        assert_eq!(altered, 0);
        let text = fs::read_to_string(&path).expect("fleet.csv");
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some(FLEET_CSV_HEADER));
        let data: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
        assert_eq!(data.len(), rows);
        assert!((4..=8).contains(&rows) && rows % 2 == 0, "rows {rows}");
        assert_eq!(data[0][1], "grpc:1");
        assert_eq!(data[1][1], "grpc:2");
        assert_eq!(&data[0][2..], &["2", "1", "300", "0.2500", "40", "0", "9"]);
        let t: Vec<f64> = data
            .iter()
            .step_by(2)
            .map(|r| r[0].parse().expect("t_s"))
            .collect();
        for w in t.windows(2) {
            assert!(
                (w[1] - w[0] - 1.0).abs() < 0.3,
                "one tick per second: {t:?}"
            );
        }
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[tokio::test]
    async fn fleet_series_sanitizes_worker_names() {
        let (admin, _server) = serve_json(
            r#"{"workers":[{"worker":"w,1\"a\r\nb","num_running_reqs":2,"num_waiting_reqs":1,"num_waiting_uncached_tokens":300,"token_usage":0.25,"num_cached_blocks":40,"num_preemptions":0,"num_kv_batches":9}]}"#,
        )
        .await;
        let dir = std::env::temp_dir().join(format!("replay-fleet-san-{}", std::process::id()));
        let path = dir.join("fleet.csv");
        let _ = fs::remove_file(&path);
        let (stop, rx) = watch::channel(false);
        let client = http_client_builder().no_proxy().build().expect("client");
        let mut sampler: JoinSet<Result<(usize, usize)>> = JoinSet::new();
        sampler.spawn(sample_fleet(
            client,
            admin,
            path.clone(),
            Instant::now(),
            rx,
        ));
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline
            && !fs::read_to_string(&path).is_ok_and(|t| t.lines().count() >= 2)
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let _ = stop.send(true);
        let (rows, altered) = sampler.join_next().await.unwrap().unwrap().unwrap();
        assert!(rows >= 1);
        let text = fs::read_to_string(&path).expect("fleet.csv");
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some(FLEET_CSV_HEADER));
        let data: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
        assert_eq!(data.len(), rows);
        for row in &data {
            assert_eq!(row.len(), FLEET_CSV_HEADER.split(',').count(), "{row:?}");
            assert_eq!(row[1], "w;1'a  b");
            assert_eq!(&row[2..], &["2", "1", "300", "0.2500", "40", "0", "9"]);
        }
        assert_eq!(altered, rows);
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    fn block_text_is_deterministic_per_hash_id() {
        assert_eq!(block_text(42, 7, 32), block_text(42, 7, 32));
        assert_ne!(block_text(42, 7, 32), block_text(43, 7, 32));
        assert_ne!(block_text(42, 7, 32), block_text(42, 8, 32));
        assert_eq!(block_text(1, 7, 32).split(' ').count(), 32);
    }

    #[test]
    fn prompts_share_prefixes_when_rows_share_hash_ids() {
        let a = TraceRow {
            timestamp: 0,
            input_length: 1024,
            output_length: 1,
            hash_ids: vec![0, 1],
        };
        let b = TraceRow {
            timestamp: 0,
            input_length: 1024,
            output_length: 1,
            hash_ids: vec![0, 2],
        };
        let pa = prompt_for(&a, 7, 16);
        let pb = prompt_for(&b, 7, 16);
        let shared = block_text(0, 7, 16);
        assert!(pa.starts_with(&shared) && pb.starts_with(&shared));
        assert_ne!(pa, pb);
    }

    #[test]
    fn percentile_and_mean() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(percentile(&v, 0.5), 3.0);
        assert_eq!(percentile(&v, 0.0), 1.0);
        assert_eq!(percentile(&v, 1.0), 5.0);
        assert_eq!(mean(&v), 3.0);
        assert!(percentile(&[], 0.5).is_nan());
    }

    #[test]
    fn a_finish_only_stream_counts_as_served() {
        let finish: Value = serde_json::from_str(
            r#"{"id":"chatcmpl-x","object":"chat.completion.chunk","created":1,"model":"m","system_fingerprint":"grpc:19600","choices":[{"index":0,"delta":{"reasoning_content":null},"logprobs":null,"finish_reason":"length"}]}"#,
        )
        .unwrap();
        let usage: Value = serde_json::from_str(
            r#"{"id":"chatcmpl-x","object":"chat.completion.chunk","created":1,"model":"m","system_fingerprint":"grpc:19600","choices":[],"usage":{"prompt_tokens":34,"completion_tokens":1,"total_tokens":35,"prompt_tokens_details":{"cached_tokens":16}}}"#,
        )
        .unwrap();
        let started = Instant::now();
        let mut observer = StreamObserver::default();
        observer.observe(&finish, started + Duration::from_millis(40));
        observer.observe(&usage, started + Duration::from_millis(41));
        let mut result = ReqResult {
            status: "ok".to_string(),
            ..Default::default()
        };
        observer.finish(started, &mut result);
        assert_eq!(result.status, "ok");
        assert_eq!(result.request_id, "chatcmpl-x");
        assert_eq!(result.worker, "grpc:19600");
        assert_eq!(result.completion_tokens, 1);
        assert_eq!(result.cached_tokens, 16);
        assert_eq!(result.tokens_seen, 0);
        assert_eq!(result.invisible_tokens, 1);
        assert!((result.ttft_ms.unwrap() - 40.0).abs() < 1.0);
    }

    #[test]
    fn a_finish_only_stream_with_non_string_finish_reason_counts_as_served() {
        for reason in [json!({"type": "abort"}), json!(1)] {
            let row = observe_ok(&[finish_reason_chunk(reason.clone()), usage_full(34, 16, 1)]);
            assert_eq!(
                token_summary(&row),
                ("ok", 1, true, 0, 0, 1),
                "reason: {reason}"
            );
            assert_eq!(row.ttft_ms, Some(10.0), "reason: {reason}");
            assert_eq!((row.prompt_tokens, row.cached_tokens), (34, 16));
        }
    }

    #[test]
    fn a_stream_with_no_output_at_all_is_no_tokens() {
        let usage: Value = serde_json::from_str(
            r#"{"id":"chatcmpl-y","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":0,"total_tokens":3}}"#,
        )
        .unwrap();
        let started = Instant::now();
        let mut observer = StreamObserver::default();
        observer.observe(&usage, started + Duration::from_millis(5));
        let mut result = ReqResult {
            status: "ok".to_string(),
            ..Default::default()
        };
        observer.finish(started, &mut result);
        assert_eq!(result.status, "no-tokens");
        assert!(result.ttft_ms.is_none());
    }

    #[test]
    fn sse_error_after_output_marks_status_and_keeps_seen_columns() {
        let started = Instant::now();
        let mut observer = StreamObserver::default();
        let first = json!({
            "id": "chatcmpl-err",
            "system_fingerprint": "grpc:19600",
            "choices": [{"index": 0, "delta": {"reasoning_content": "think"}, "finish_reason": null}]
        });
        let err =
            json!({"error": {"message": "Stream error: broken pipe", "type": "stream_error"}});
        observer.observe(&first, started + Duration::from_millis(40));
        observer.observe(
            &delta_chunk("content", "hi"),
            started + Duration::from_millis(60),
        );
        observer.observe(
            &delta_chunk("content", "!"),
            started + Duration::from_millis(90),
        );
        observer.observe(&err, started + Duration::from_millis(95));
        observer.observe(
            &delta_chunk("content", "ignored"),
            started + Duration::from_millis(120),
        );
        let mut result = ReqResult {
            status: "ok".to_string(),
            ..Default::default()
        };
        observer.finish(started, &mut result);
        assert_eq!(result.status, "sse-error: stream_error");
        assert_eq!(result.request_id, "chatcmpl-err");
        assert_eq!(result.worker, "grpc:19600");
        assert_eq!(result.tokens_seen, 2);
        assert_eq!(result.reasoning_tokens, 1);
        assert_eq!(result.completion_tokens, 3);
        assert!(!result.completion_tokens_stated);
        assert!((result.ttft_ms.unwrap() - 40.0).abs() < 1.0);
        assert!((result.itl_mean_ms.unwrap() - 25.0).abs() < 1.0);
        assert!((result.itl_p99_ms.unwrap() - 30.0).abs() < 1.0);

        let usage = json!({
            "id": "chatcmpl-err2",
            "system_fingerprint": "http:8000",
            "choices": [],
            "usage": {"prompt_tokens": 32, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 16}}
        });
        let with_usage = observe_ok(&[delta_chunk("content", "a"), usage, err]);
        assert_eq!(with_usage.status, "sse-error: stream_error");
        assert_eq!(
            (
                with_usage.prompt_tokens,
                with_usage.cached_tokens,
                with_usage.completion_tokens,
                with_usage.completion_tokens_stated,
                with_usage.tokens_seen,
            ),
            (32, 16, 5, true, 1)
        );
    }

    #[test]
    fn sse_error_before_output_beats_no_tokens() {
        let err =
            json!({"error": {"message": "Stream error: upstream closed", "type": "stream_error"}});
        let r = observe_ok(&[err]);
        assert_eq!(r.status, "sse-error: stream_error");
        assert!(r.ttft_ms.is_none());
        assert_eq!(
            token_summary(&r),
            ("sse-error: stream_error", 0, false, 0, 0, 0)
        );
    }

    #[test]
    fn sse_error_status_prefers_code_then_type_else_bare() {
        let c = || delta_chunk("content", "a");
        let cases = [
            (
                json!({"error": {"message": "timed out", "type": "stream_error", "code": "call_upstream_timeout"}}),
                "sse-error: call_upstream_timeout",
            ),
            (
                json!({"error": {"message": "reset", "type": "stream_error"}}),
                "sse-error: stream_error",
            ),
            (json!({"error": "serialization_failed"}), "sse-error"),
            (
                json!({"error": {"code": 500, "type": "internal_error", "message": "boom"}}),
                "sse-error: internal_error",
            ),
            (
                json!({"error": {"code": "", "type": "stream_error", "message": "boom"}}),
                "sse-error: stream_error",
            ),
            (
                json!({"error": {"code": 500, "message": "boom"}}),
                "sse-error",
            ),
            (
                json!({"error": {"code": "", "type": "", "message": "boom"}}),
                "sse-error",
            ),
            (json!({"error": {"message": "only message"}}), "sse-error"),
        ];
        for (frame, expected) in cases {
            let r = observe_ok(&[c(), frame.clone()]);
            assert_eq!(r.status, expected, "frame: {frame}");
        }
    }

    #[test]
    fn sse_error_null_in_ordinary_chunk_stays_ok() {
        let chunk = json!({
            "id": "chatcmpl-n",
            "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": null}],
            "error": null
        });
        let usage = json!({
            "id": "chatcmpl-n",
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 4}},
            "error": null
        });
        let r = observe_ok(&[chunk, usage]);
        assert_eq!(token_summary(&r), ("ok", 1, true, 1, 0, 0));
        assert_eq!((r.prompt_tokens, r.cached_tokens), (10, 4));
    }

    #[test]
    fn sse_error_first_frame_decides_status() {
        let c = delta_chunk("content", "a");
        let first = json!({"error": {"code": "call_upstream_timeout", "type": "stream_error"}});
        let second = json!({"error": {"code": "reader_panicked", "type": "internal_error"}});
        let r = observe_ok(&[c.clone(), first, second.clone()]);
        assert_eq!(r.status, "sse-error: call_upstream_timeout");

        let bare_first = json!({"error": "serialization_failed"});
        let r_bare = observe_ok(&[c, bare_first, second]);
        assert_eq!(r_bare.status, "sse-error");
    }

    fn finish_reason_chunk(reason: Value) -> Value {
        json!({"id": "chatcmpl-f", "system_fingerprint": "grpc:19600", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
    }

    #[test]
    fn failed_finish_reasons_mark_status_and_keep_counts_and_times() {
        let stream_for = |reason: &str| {
            observe_ok(&[
                delta_chunk("reasoning_content", "think"),
                delta_chunk("content", "hi"),
                delta_chunk("content", "!"),
                finish_reason_chunk(json!(reason)),
                usage_full(32, 16, 3),
            ])
        };
        let baseline = stream_for("stop");
        assert_eq!(baseline.status, "ok");
        let baseline_json = serde_json::to_value(&baseline).expect("serialize");

        for (reason, expected) in [
            ("abort", "finish-abort"),
            ("error", "finish-error"),
            ("failed", "finish-failed"),
        ] {
            let mut row = stream_for(reason);
            assert_eq!(row.status, expected);
            row.status = "ok".to_string();
            assert_eq!(
                serde_json::to_value(&row).expect("serialize"),
                baseline_json,
                "only status may differ for {reason}"
            );

            let empty = observe_ok(&[finish_reason_chunk(json!(reason))]);
            assert_eq!(token_summary(&empty), (expected, 0, false, 0, 0, 0));
            assert_eq!(empty.ttft_ms, Some(10.0));

            let empty_zero = observe_ok(&[finish_reason_chunk(json!(reason)), usage_ct(0)]);
            assert_eq!(token_summary(&empty_zero), (expected, 0, true, 0, 0, 0));

            let finish_only =
                observe_ok(&[finish_reason_chunk(json!(reason)), usage_full(34, 16, 1)]);
            assert_eq!(token_summary(&finish_only), (expected, 1, true, 0, 0, 1));
            assert_eq!(
                (finish_only.prompt_tokens, finish_only.cached_tokens),
                (34, 16)
            );
        }
    }

    #[test]
    fn last_non_null_string_finish_reason_wins_and_sse_error_beats_it() {
        let c = |s| delta_chunk("content", s);
        let f = finish_reason_chunk;
        let err = json!({"error": {"message": "upstream reset", "type": "stream_error"}});
        let other_choice = json!({"id": "chatcmpl-c", "choices": [
            {"index": 0, "delta": {}, "finish_reason": "stop"},
            {"index": 1, "delta": {}, "finish_reason": "abort"}
        ]});
        let check = |chunks: &[Value], want: &str| assert_eq!(observe_ok(chunks).status, want);
        check(&[c("a"), finish_stop(), f(json!("abort"))], "finish-abort");
        check(&[c("a"), f(json!("abort")), finish_stop()], "ok");
        check(
            &[c("a"), content_usage("b", Some("abort"), 2)],
            "finish-abort",
        );
        check(
            &[
                c("a"),
                f(json!("abort")),
                content_usage("b", Some("stop"), 2),
            ],
            "ok",
        );
        check(
            &[c("a"), f(json!("abort")), f(json!("failed"))],
            "finish-failed",
        );
        check(
            &[
                c("a"),
                f(json!("error")),
                f(Value::Null),
                usage_full(12, 4, 1),
            ],
            "finish-error",
        );
        check(
            &[c("a"), f(json!("abort")), f(json!({"type": "stop"}))],
            "finish-abort",
        );
        check(&[c("a"), f(json!("abort")), f(json!(1))], "finish-abort");
        check(
            &[c("a"), f(json!("abort")), err.clone()],
            "sse-error: stream_error",
        );
        check(&[c("a"), err, f(json!("abort"))], "sse-error: stream_error");
        check(&[c("a"), other_choice], "ok");
        assert_eq!(
            observe_stream(&[c("a"), f(json!("abort"))], "stream-error: eof").status,
            "stream-error: eof"
        );
    }

    #[test]
    fn other_and_non_string_finish_reasons_stay_ok() {
        let c = |s| delta_chunk("content", s);
        let strings = [
            "stop",
            "length",
            "tool_calls",
            "content_filter",
            "custom_reason",
            "",
            "ABORT",
            "Error",
            "FAILED",
        ];
        for reason in strings.into_iter().map(Value::from).chain([
            json!({"type": "abort"}),
            json!(1),
            json!(true),
        ]) {
            assert_eq!(
                observe_ok(&[c("a"), finish_reason_chunk(reason.clone()), usage_ct(1)]).status,
                "ok",
                "{reason}"
            );
            assert_eq!(
                observe_ok(&[finish_reason_chunk(reason.clone()), usage_ct(0)]).status,
                "no-tokens",
                "{reason}"
            );
        }
    }

    #[test]
    fn stream_shape_observer_tracks_non_null_choice_zero_finish_reason() {
        let c = |s| delta_chunk("content", s);
        let check = |chunks: &[Value], stated: bool| {
            let r = observe_ok(chunks);
            assert_eq!((r.status.as_str(), r.finish_reason_stated), ("ok", stated));
        };
        check(
            &[
                c("a"),
                finish_stop(),
                finish_reason_chunk(Value::Null),
                usage_full(10, 4, 1),
            ],
            true,
        );
        let missing_key =
            json!({"id": "chatcmpl-m", "choices": [{"index": 0, "delta": {"content": "a"}}]});
        check(&[missing_key, usage_full(10, 0, 1)], false);
        for reason in [json!({"type": "stop"}), json!(1), json!(true)] {
            check(&[c("a"), finish_reason_chunk(reason), usage_ct(1)], true);
        }
        check(&[content_usage("a", Some("length"), 1)], true);
        let reasoning_and_finish = json!({"id": "chatcmpl-r", "choices": [
            {"index": 0, "delta": {"reasoning_content": "t"}, "finish_reason": "length"}
        ]});
        check(&[reasoning_and_finish, usage_ct(1)], true);
        check(
            &[c("a"), finish_reason_chunk(Value::Null), usage_ct(1)],
            false,
        );
        let choice_one = json!({"id": "chatcmpl-c", "choices": [
            {"index": 0, "delta": {"content": "a"}, "finish_reason": null},
            {"index": 1, "delta": {}, "finish_reason": "stop"}
        ]});
        check(&[choice_one, usage_ct(1)], false);
    }

    #[test]
    fn visible_tokens_give_ttft_and_itl() {
        let tok = |s: &str| -> Value {
            serde_json::from_str(&format!(
                r#"{{"id":"chatcmpl-z","choices":[{{"index":0,"delta":{{"content":"{s}"}},"finish_reason":null}}]}}"#
            ))
            .unwrap()
        };
        let started = Instant::now();
        let mut observer = StreamObserver::default();
        observer.observe(&tok("a"), started + Duration::from_millis(100));
        observer.observe(&tok("b"), started + Duration::from_millis(120));
        observer.observe(&tok("c"), started + Duration::from_millis(150));
        let mut result = ReqResult {
            status: "ok".to_string(),
            ..Default::default()
        };
        observer.finish(started, &mut result);
        assert_eq!(result.tokens_seen, 3);
        assert!((result.ttft_ms.unwrap() - 100.0).abs() < 1.0);
        assert!((result.itl_mean_ms.unwrap() - 25.0).abs() < 1.0);
        assert_eq!(result.invisible_tokens, 0);
        assert_eq!(result.status, "ok");
        assert_eq!(result.completion_tokens, 3);
    }

    /// A chat completion chunk whose delta carries the given field.
    fn delta_chunk(field: &str, text: &str) -> Value {
        serde_json::from_str(&format!(
            r#"{{"id":"chatcmpl-r","choices":[{{"index":0,"delta":{{"{field}":"{text}"}},"finish_reason":null}}]}}"#
        ))
        .unwrap()
    }

    #[test]
    fn reasoning_deltas_count_for_ttft_and_itl() {
        let finish: Value = serde_json::from_str(
            r#"{"id":"chatcmpl-r","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
        )
        .unwrap();
        let usage: Value = serde_json::from_str(
            r#"{"id":"chatcmpl-r","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}"#,
        )
        .unwrap();
        let started = Instant::now();
        let mut observer = StreamObserver::default();
        observer.observe(
            &delta_chunk("reasoning_content", "think"),
            started + Duration::from_millis(40),
        );
        observer.observe(
            &delta_chunk("reasoning_content", "more"),
            started + Duration::from_millis(60),
        );
        observer.observe(
            &delta_chunk("content", "answer"),
            started + Duration::from_millis(80),
        );
        observer.observe(&finish, started + Duration::from_millis(81));
        observer.observe(&usage, started + Duration::from_millis(82));
        let mut result = ReqResult {
            status: "ok".to_string(),
            ..Default::default()
        };
        observer.finish(started, &mut result);
        assert_eq!(result.status, "ok");
        assert!((result.ttft_ms.unwrap() - 40.0).abs() < 1.0);
        assert!((result.itl_mean_ms.unwrap() - 20.0).abs() < 1.0);
        assert_eq!(result.reasoning_tokens, 2);
        assert_eq!(result.tokens_seen, 1);
        assert_eq!(result.completion_tokens, 3);
        assert_eq!(result.invisible_tokens, 0);
    }

    #[test]
    fn a_reasoning_only_stream_is_served_not_invisible() {
        let finish: Value = serde_json::from_str(
            r#"{"id":"chatcmpl-r","choices":[{"index":0,"delta":{},"finish_reason":"length"}]}"#,
        )
        .unwrap();
        let usage: Value = serde_json::from_str(
            r#"{"id":"chatcmpl-r","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}"#,
        )
        .unwrap();
        let started = Instant::now();
        let mut observer = StreamObserver::default();
        observer.observe(
            &delta_chunk("reasoning", "a"),
            started + Duration::from_millis(30),
        );
        observer.observe(
            &delta_chunk("reasoning", "b"),
            started + Duration::from_millis(50),
        );
        observer.observe(&finish, started + Duration::from_millis(500));
        observer.observe(&usage, started + Duration::from_millis(501));
        let mut result = ReqResult {
            status: "ok".to_string(),
            ..Default::default()
        };
        observer.finish(started, &mut result);
        assert_eq!(result.status, "ok");
        assert!((result.ttft_ms.unwrap() - 30.0).abs() < 1.0);
        assert!((result.itl_mean_ms.unwrap() - 20.0).abs() < 1.0);
        assert_eq!(result.reasoning_tokens, 2);
        assert_eq!(result.tokens_seen, 0);
        assert_eq!(result.invisible_tokens, 0);
    }

    fn observe_stream(chunks: &[Value], status: &str) -> ReqResult {
        let started = Instant::now();
        let mut observer = StreamObserver::default();
        for (i, chunk) in chunks.iter().enumerate() {
            observer.observe(chunk, started + Duration::from_millis((i as u64 + 1) * 10));
        }
        let mut result = ReqResult {
            status: status.to_string(),
            ..Default::default()
        };
        observer.finish(started, &mut result);
        result
    }

    fn observe_ok(chunks: &[Value]) -> ReqResult {
        observe_stream(chunks, "ok")
    }

    fn token_summary(r: &ReqResult) -> (&str, u32, bool, u32, u32, u32) {
        (
            r.status.as_str(),
            r.completion_tokens,
            r.completion_tokens_stated,
            r.tokens_seen,
            r.reasoning_tokens,
            r.invisible_tokens,
        )
    }

    fn finish_stop() -> Value {
        json!({"id": "chatcmpl-t", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    }

    fn usage_ct(n: u32) -> Value {
        json!({"id": "chatcmpl-t", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": n}})
    }

    fn usage_chunk(usage: Value) -> Value {
        json!({"id": "chatcmpl-t", "choices": [], "usage": usage})
    }

    fn usage_full(prompt: u32, cached: u32, completion: u32) -> Value {
        usage_chunk(json!({
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_tokens_details": {"cached_tokens": cached}
        }))
    }

    fn content_usage(text: &str, finish: Option<&str>, completion: u32) -> Value {
        json!({"id": "chatcmpl-t", "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}], "usage": {"prompt_tokens": 10, "completion_tokens": completion}})
    }

    #[test]
    fn stated_completion_tokens_below_chunk_count_is_not_inflated() {
        let r = |s| delta_chunk("reasoning_content", s);
        let c = |s| delta_chunk("content", s);
        let mixed = observe_ok(&[
            r("r1"),
            r("r2"),
            c("c1"),
            c("c2"),
            finish_stop(),
            usage_ct(2),
        ]);
        assert_eq!(token_summary(&mixed), ("ok", 2, true, 2, 2, 0));

        let split = observe_ok(&[c("hel"), c("lo"), finish_stop(), usage_ct(1)]);
        assert_eq!(token_summary(&split), ("ok", 1, true, 2, 0, 0));
    }

    #[test]
    fn stated_completion_tokens_above_chunk_count_is_preserved() {
        let c = |s| delta_chunk("content", s);
        let r = observe_ok(&[c("hello world today"), finish_stop(), usage_ct(5)]);
        assert_eq!(token_summary(&r), ("ok", 5, true, 1, 0, 0));
    }

    #[test]
    fn missing_or_partial_usage_falls_back_to_chunk_count() {
        let r = |s| delta_chunk("reasoning_content", s);
        let c = |s| delta_chunk("content", s);
        let no_usage = observe_ok(&[r("r1"), c("c1"), c("c2"), finish_stop()]);
        assert_eq!(token_summary(&no_usage), ("ok", 3, false, 2, 1, 0));

        let partial_u = json!({"id": "chatcmpl-t", "choices": [], "usage": {"prompt_tokens": 10}});
        let partial = observe_ok(&[c("a"), c("b"), finish_stop(), partial_u]);
        assert_eq!(partial.prompt_tokens, 10);
        assert_eq!(token_summary(&partial), ("ok", 2, false, 2, 0, 0));
    }

    #[test]
    fn a_usage_block_without_the_count_keeps_an_earlier_stated_count() {
        let c = |s| delta_chunk("content", s);
        let partial = json!({"id": "chatcmpl-t", "choices": [], "usage": {"prompt_tokens": 7}});
        let kept = observe_ok(&[c("a"), c("b"), finish_stop(), usage_ct(1), partial.clone()]);
        assert_eq!(kept.prompt_tokens, 7);
        assert_eq!(token_summary(&kept), ("ok", 1, true, 2, 0, 0));

        let null_count =
            json!({"id": "chatcmpl-t", "choices": [], "usage": {"completion_tokens": null}});
        let kept = observe_ok(&[c("a"), c("b"), usage_ct(1), null_count]);
        assert_eq!(token_summary(&kept), ("ok", 1, true, 2, 0, 0));

        let dropped = observe_ok(&[c("a"), usage_ct(1), c("b"), partial]);
        assert_eq!(token_summary(&dropped), ("ok", 2, false, 2, 0, 0));
    }

    #[test]
    fn partial_usage_with_only_completion_tokens_keeps_prompt_and_cached() {
        let c = |s| delta_chunk("content", s);
        let r = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"completion_tokens": 5})),
        ]);
        assert_eq!((r.prompt_tokens, r.cached_tokens), (32, 16));
        assert_eq!(token_summary(&r), ("ok", 5, true, 1, 0, 0));
    }

    #[test]
    fn partial_usage_with_prompt_tokens_updates_prompt_and_keeps_cached() {
        let c = |s| delta_chunk("content", s);
        let r = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"prompt_tokens": 40, "completion_tokens": 5})),
        ]);
        assert_eq!((r.prompt_tokens, r.cached_tokens), (40, 16));
        assert_eq!(token_summary(&r), ("ok", 5, true, 1, 0, 0));
    }

    #[test]
    fn non_count_usage_fields_keep_earlier_counts() {
        let c = |s| delta_chunk("content", s);
        let cases = [
            json!({"prompt_tokens": null, "prompt_tokens_details": {"cached_tokens": null}}),
            json!({"prompt_tokens": "40", "cached_tokens": "8"}),
            json!({"prompt_tokens": -1, "prompt_tokens_details": {"cached_tokens": 1.5}}),
            json!({"prompt_tokens": true, "cached_tokens": false}),
        ];
        for bad in cases {
            let r = observe_ok(&[c("a"), usage_full(32, 16, 1), usage_chunk(bad.clone())]);
            assert_eq!((r.prompt_tokens, r.cached_tokens), (32, 16), "usage: {bad}");
        }
    }

    #[test]
    fn invalid_details_cached_tokens_falls_back_to_top_level_cached_tokens() {
        let c = |s| delta_chunk("content", s);
        let over = u64::from(u32::MAX) + 1;
        let cases = [
            (
                json!({"prompt_tokens_details": {"cached_tokens": null}, "cached_tokens": 8}),
                8,
            ),
            (
                json!({"prompt_tokens_details": {"cached_tokens": "bad"}, "cached_tokens": 4}),
                4,
            ),
            (
                json!({"prompt_tokens_details": {"cached_tokens": over}, "cached_tokens": 6}),
                6,
            ),
        ];
        for (later, expected_cached) in cases {
            let r = observe_ok(&[c("a"), usage_full(32, 16, 1), usage_chunk(later.clone())]);
            assert_eq!(
                (r.prompt_tokens, r.cached_tokens),
                (32, expected_cached),
                "usage: {later}"
            );
        }
    }

    #[test]
    fn details_cached_tokens_wins_over_top_level_cached_tokens() {
        let c = |s| delta_chunk("content", s);
        let both = observe_ok(&[
            c("a"),
            usage_chunk(json!({
                "prompt_tokens": 32,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 16},
                "cached_tokens": 8
            })),
        ]);
        assert_eq!((both.prompt_tokens, both.cached_tokens), (32, 16));

        let explicit_zero = observe_ok(&[
            c("a"),
            usage_chunk(json!({
                "prompt_tokens": 32,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0},
                "cached_tokens": 8
            })),
        ]);
        assert_eq!(
            (explicit_zero.prompt_tokens, explicit_zero.cached_tokens),
            (32, 0)
        );
    }

    #[test]
    fn zero_prompt_tokens_changes_neither_count_while_explicit_zero_replaces_cached() {
        let c = |s| delta_chunk("content", s);
        let details_zero = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"prompt_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}})),
        ]);
        assert_eq!(
            (details_zero.prompt_tokens, details_zero.cached_tokens),
            (32, 16)
        );

        let top_zero = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"prompt_tokens": 0, "cached_tokens": 0})),
        ]);
        assert_eq!((top_zero.prompt_tokens, top_zero.cached_tokens), (32, 16));

        let prompt_zero_cached_five = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"prompt_tokens": 0, "prompt_tokens_details": {"cached_tokens": 5}})),
        ]);
        assert_eq!(
            (
                prompt_zero_cached_five.prompt_tokens,
                prompt_zero_cached_five.cached_tokens
            ),
            (32, 16)
        );

        let no_prompt_cached_zero = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"prompt_tokens_details": {"cached_tokens": 0}})),
        ]);
        assert_eq!(
            (
                no_prompt_cached_zero.prompt_tokens,
                no_prompt_cached_zero.cached_tokens
            ),
            (32, 0)
        );

        let positive_prompt_cached_zero = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(
                json!({"prompt_tokens": 32, "prompt_tokens_details": {"cached_tokens": 0}}),
            ),
        ]);
        assert_eq!(
            (
                positive_prompt_cached_zero.prompt_tokens,
                positive_prompt_cached_zero.cached_tokens
            ),
            (32, 0)
        );

        let prompt_zero_only = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"prompt_tokens": 0, "completion_tokens": 5})),
        ]);
        assert_eq!(
            (
                prompt_zero_only.prompt_tokens,
                prompt_zero_only.cached_tokens
            ),
            (32, 16)
        );
        assert_eq!(token_summary(&prompt_zero_only), ("ok", 5, true, 1, 0, 0));

        let single_zero_with_cached = observe_ok(&[
            c("a"),
            usage_chunk(json!({"prompt_tokens": 0, "cached_tokens": 5, "completion_tokens": 3})),
        ]);
        assert_eq!(
            (
                single_zero_with_cached.prompt_tokens,
                single_zero_with_cached.cached_tokens
            ),
            (0, 0)
        );
        assert_eq!(
            token_summary(&single_zero_with_cached),
            ("ok", 3, true, 1, 0, 0)
        );

        let single_zero = observe_ok(&[
            c("a"),
            usage_chunk(json!({"prompt_tokens": 0, "completion_tokens": 3})),
        ]);
        assert_eq!(
            (single_zero.prompt_tokens, single_zero.cached_tokens),
            (0, 0)
        );
        assert_eq!(token_summary(&single_zero), ("ok", 3, true, 1, 0, 0));
    }

    #[test]
    fn output_between_usage_blocks_keeps_prompt_and_cached_and_updates_completion() {
        let c = |s| delta_chunk("content", s);
        let with_later = observe_ok(&[
            usage_full(32, 16, 1),
            c("a"),
            finish_stop(),
            usage_chunk(json!({"completion_tokens": 2})),
        ]);
        assert_eq!(
            (with_later.prompt_tokens, with_later.cached_tokens),
            (32, 16)
        );
        assert_eq!(token_summary(&with_later), ("ok", 2, true, 1, 0, 0));

        let without_later = observe_ok(&[usage_full(32, 16, 1), c("a"), c("b"), finish_stop()]);
        assert_eq!(
            (without_later.prompt_tokens, without_later.cached_tokens),
            (32, 16)
        );
        assert_eq!(token_summary(&without_later), ("ok", 2, false, 2, 0, 0));
    }

    #[test]
    fn usage_fields_above_u32_max_are_ignored() {
        let c = |s| delta_chunk("content", s);
        let over = u64::from(u32::MAX) + 1;
        let kept = observe_ok(&[
            c("a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({
                "prompt_tokens": over + 7,
                "prompt_tokens_details": {"cached_tokens": over + 3}
            })),
        ]);
        assert_eq!((kept.prompt_tokens, kept.cached_tokens), (32, 16));

        let first_over = observe_ok(&[
            c("a"),
            usage_chunk(json!({"prompt_tokens": over + 7, "cached_tokens": over + 3})),
        ]);
        assert_eq!((first_over.prompt_tokens, first_over.cached_tokens), (0, 0));

        let max_valid = observe_ok(&[
            c("a"),
            usage_chunk(json!({
                "prompt_tokens": u32::MAX,
                "prompt_tokens_details": {"cached_tokens": u32::MAX}
            })),
        ]);
        assert_eq!(
            (max_valid.prompt_tokens, max_valid.cached_tokens),
            (u32::MAX, u32::MAX)
        );
    }

    #[test]
    fn single_usage_block_without_prompt_or_cached_writes_zeros() {
        let c = |s| delta_chunk("content", s);
        let r = observe_ok(&[c("a"), usage_chunk(json!({"completion_tokens": 3}))]);
        assert_eq!((r.prompt_tokens, r.cached_tokens), (0, 0));
        assert_eq!(token_summary(&r), ("ok", 3, true, 1, 0, 0));
    }

    #[test]
    fn stream_shape_observer_flags_cached_tokens_above_stated_prompt() {
        let check = |usages: &[Value], want: bool| {
            let mut chunks = vec![delta_chunk("content", "a"), finish_stop()];
            chunks.extend_from_slice(usages);
            let r = observe_ok(&chunks);
            assert_eq!((r.status.as_str(), r.cached_above_prompt), ("ok", want));
        };
        check(&[usage_full(16, 16, 1)], false);
        check(&[usage_full(16, 8, 1)], false);
        check(&[usage_full(16, 17, 1)], true);
        check(
            &[usage_chunk(
                json!({"prompt_tokens": 16, "cached_tokens": 20, "completion_tokens": 1}),
            )],
            true,
        );
        check(
            &[usage_chunk(
                json!({"cached_tokens": 5, "completion_tokens": 1}),
            )],
            false,
        );
        check(
            &[usage_chunk(
                json!({"prompt_tokens_details": {"cached_tokens": 5}, "completion_tokens": 1}),
            )],
            false,
        );
        check(
            &[usage_chunk(
                json!({"prompt_tokens": 0, "cached_tokens": 5, "completion_tokens": 1}),
            )],
            false,
        );
        check(&[], false);
        check(
            &[
                usage_full(32, 16, 1),
                usage_chunk(json!({"prompt_tokens": 8})),
            ],
            true,
        );
    }

    #[test]
    fn usage_followed_by_output_uses_chunk_count_unless_later_usage_arrives() {
        let r = |s| delta_chunk("reasoning_content", s);
        let c = |s| delta_chunk("content", s);
        let trailing = observe_ok(&[content_usage("a", None, 1), c("b"), c("c"), finish_stop()]);
        assert_eq!(token_summary(&trailing), ("ok", 3, false, 3, 0, 0));

        let stale = observe_ok(&[content_usage("a", None, 10), r("r"), finish_stop()]);
        assert_eq!(token_summary(&stale), ("ok", 2, false, 1, 1, 0));

        let with_final = observe_ok(&[
            content_usage("a", None, 1),
            c("b"),
            c("c"),
            finish_stop(),
            usage_ct(2),
        ]);
        assert_eq!(token_summary(&with_final), ("ok", 2, true, 3, 0, 0));
    }

    #[test]
    fn stated_zero_with_shown_output_stays_ok_and_without_output_is_no_tokens() {
        let c = |s| delta_chunk("content", s);
        let shown = observe_ok(&[c("a"), c("b"), finish_stop(), usage_ct(0)]);
        assert_eq!(token_summary(&shown), ("ok", 0, true, 2, 0, 0));

        let empty = observe_ok(&[finish_stop(), usage_ct(0)]);
        assert_eq!(token_summary(&empty), ("no-tokens", 0, true, 0, 0, 0));
    }

    #[test]
    fn usage_inside_last_content_chunk_matches_separate_usage_chunk() {
        let c = |s| delta_chunk("content", s);
        let inline = observe_ok(&[c("a"), content_usage("b", Some("stop"), 1)]);
        let separate = observe_ok(&[c("a"), c("b"), finish_stop(), usage_ct(1)]);
        assert_eq!(inline.prompt_tokens, separate.prompt_tokens);
        assert_eq!(token_summary(&inline), token_summary(&separate));
        assert_eq!(token_summary(&inline), ("ok", 1, true, 2, 0, 0));
    }

    #[test]
    fn unstated_completion_token_requests_counts_only_ok_fallback_rows() {
        let c = |s| delta_chunk("content", s);
        let partial = json!({"id": "chatcmpl-t", "choices": [], "usage": {"prompt_tokens": 5}});
        let rows = [
            observe_ok(&[c("a"), c("b"), usage_ct(1)]),
            observe_ok(&[c("a"), usage_ct(0)]),
            observe_ok(&[c("a"), finish_stop()]),
            observe_ok(&[c("a"), partial]),
            observe_ok(&[usage_ct(1), c("a")]),
            observe_ok(&[finish_stop()]),
            observe_stream(&[c("a")], "stream-error: eof"),
        ];
        assert_eq!(rows[5].status, "no-tokens");
        assert_eq!(unstated_completion_token_requests(&rows), 3);
        assert_eq!(unstated_completion_token_requests(&rows[..2]), 0);
    }

    #[test]
    fn unstated_completion_token_requests_excludes_sse_error_rows() {
        let c = |s| delta_chunk("content", s);
        let err = json!({"error": {"type": "stream_error", "message": "Stream error: cut"}});
        let row = observe_ok(&[c("a"), c("b"), err]);
        assert_eq!(row.status, "sse-error: stream_error");
        assert!(!row.completion_tokens_stated);
        assert_eq!(row.completion_tokens, 2);
        assert_eq!(unstated_completion_token_requests(&[row]), 0);
    }

    #[test]
    fn summary_moves_failed_finish_row_from_ok_to_errors() {
        let c = |s| delta_chunk("content", s);
        let make = |idx: usize, chunks: &[Value], worker: &str, agree: bool, latency_ms: f64| {
            let mut r = observe_ok(chunks);
            (
                r.row,
                r.trace_row,
                r.worker,
                r.branch,
                r.agree,
                r.latency_ms,
            ) = (
                idx,
                idx,
                worker.to_string(),
                "event_hit".to_string(),
                Some(agree),
                latency_ms,
            );
            r
        };
        let ok_chunks = [c("a"), c("b"), finish_stop(), usage_full(100, 50, 2)];
        let abort_chunks = [
            delta_chunk("reasoning_content", "think"),
            c("cut"),
            finish_reason_chunk(json!("abort")),
        ];
        let rows = [
            make(0, &ok_chunks, "http:1", true, 50.0),
            make(1, &abort_chunks, "http:2", false, 900.0),
            make(2, &ok_chunks, "http:1", true, 70.0),
        ];
        assert_eq!(rows[1].status, "finish-abort");
        let args = Args::try_parse_from(["replay", "--trace", "t.jsonl"]).expect("args");
        let s = build_summary(&args, &rows, rows.len(), 2.0, 3, &Value::Null);
        assert_eq!(
            (&s["rows"], &s["scored"], &s["ok"], &s["errors"]),
            (&json!(3), &json!(3), &json!(2), &json!(1))
        );
        assert_eq!(
            (
                &s["unstated_completion_token_requests"],
                &s["reasoning_tokens"]
            ),
            (&json!(0), &json!(0))
        );
        assert_eq!(
            (&s["e2e_ms"]["p99"], &s["t4"]["joined"]),
            (&json!(70.0), &json!(2))
        );
        assert_eq!(
            s["per_worker_requests"],
            json!([{"worker": "http:1", "requests": 2, "uncached_prompt_tokens": 100}])
        );
        assert!(decision_table(&rows, 10).0.contains("agreement: 2/2"));
        let (csv, altered) = requests_csv(&rows);
        assert_eq!(altered, 0);
        let parsed = mock_worker::fidelity::parse_requests_csv(&csv, "requests.csv").expect("csv");
        assert_eq!(
            (parsed[&0].ok, parsed[&1].ok, parsed[&2].ok),
            (Some(true), Some(false), Some(true))
        );
    }

    #[test]
    fn stream_shape_summary_counts_only_scored_ok_rows_without_changing_status() {
        let row = |idx: usize, status: &str, fin: bool, done: bool, cached: bool| ReqResult {
            row: idx,
            trace_row: idx,
            status: status.to_string(),
            completion_tokens_stated: true,
            finish_reason_stated: fin,
            saw_done: done,
            cached_above_prompt: cached,
            ..Default::default()
        };
        let rows = [
            row(0, "ok", false, false, true),
            row(1, "ok", true, true, false),
            row(2, "ok", false, true, false),
            row(3, "ok", true, false, false),
            row(4, "ok", true, true, true),
            row(5, "ok", false, false, false),
            row(6, "ok", false, true, false),
            row(7, "finish-abort", false, false, true),
            row(8, "stream-error: eof", false, false, true),
        ];
        let args = Args::try_parse_from(["replay", "--trace", "t.jsonl", "--warmup", "1"]).unwrap();
        let s = build_summary(&args, &rows, rows.len(), 2.0, 0, &Value::Null);
        assert_eq!(
            (&s["rows"], &s["scored"], &s["ok"], &s["errors"]),
            (&json!(9), &json!(8), &json!(6), &json!(2))
        );
        assert_eq!(
            (
                &s["unstated_finish_reason_requests"],
                &s["missing_done_requests"],
                &s["cached_above_prompt_requests"],
            ),
            (&json!(3), &json!(2), &json!(1))
        );
        assert_eq!(
            stream_shape_counts(&rows),
            StreamShapeCounts {
                unstated_finish_reason: 4,
                missing_done: 3,
                cached_above_prompt: 2,
            }
        );
        assert_eq!(
            stream_shape_counts(&rows[7..]),
            StreamShapeCounts::default()
        );
    }

    #[test]
    fn stream_shape_notices_formats_zero_one_and_several() {
        let cases: &[(usize, usize, usize, &[&str])] = &[
            (0, 0, 0, &[]),
            (
                1,
                0,
                0,
                &["requests.csv: 1 ok request stated no non-null choices[0].finish_reason"],
            ),
            (
                0,
                1,
                0,
                &["requests.csv: 1 ok request ended without data: [DONE]"],
            ),
            (
                0,
                0,
                1,
                &["requests.csv: 1 ok request stated cached_tokens above prompt_tokens"],
            ),
            (
                3,
                0,
                2,
                &[
                    "requests.csv: 3 ok requests stated no non-null choices[0].finish_reason",
                    "requests.csv: 2 ok requests stated cached_tokens above prompt_tokens",
                ],
            ),
            (
                2,
                4,
                5,
                &[
                    "requests.csv: 2 ok requests stated no non-null choices[0].finish_reason",
                    "requests.csv: 4 ok requests ended without data: [DONE]",
                    "requests.csv: 5 ok requests stated cached_tokens above prompt_tokens",
                ],
            ),
        ];
        for &(f, d, c, want) in cases {
            let counts = StreamShapeCounts {
                unstated_finish_reason: f,
                missing_done: d,
                cached_above_prompt: c,
            };
            assert_eq!(stream_shape_notices(counts), want);
        }
    }

    #[test]
    fn chat_template_kwargs_are_forwarded_only_when_given() {
        let plain = request_body("m", "hi", 5, None);
        assert!(plain.get("chat_template_kwargs").is_none());
        assert_eq!(plain["max_tokens"], 5);
        let kwargs = parse_json_object(r#"{"enable_thinking": false}"#).unwrap();
        let body = request_body("m", "hi", 5, Some(&kwargs));
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(body["messages"][0]["content"], "hi");
        assert!(parse_json_object("[1]").is_err());
        assert!(parse_json_object("nope").is_err());
    }

    /// A one-route HTTP/1.1 server that records, per request, the client's
    /// port and whether the request asked for the connection to close; it
    /// keeps a connection open until the client closes it or asked it to.
    #[expect(
        clippy::disallowed_methods,
        reason = "test server tasks end with the test's runtime"
    )]
    async fn recording_server() -> (String, Arc<std::sync::Mutex<Vec<(u16, bool)>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let url = format!("http://{}/", listener.local_addr().expect("addr"));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, peer)) = listener.accept().await else {
                    return;
                };
                let log = log.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut byte = [0u8; 1];
                    loop {
                        buf.clear();
                        while !buf.ends_with(b"\r\n\r\n") {
                            match socket.read(&mut byte).await {
                                Ok(0) | Err(_) => return,
                                Ok(_) => buf.push(byte[0]),
                            }
                        }
                        let head = String::from_utf8_lossy(&buf).to_ascii_lowercase();
                        let close = head.contains("connection: close");
                        log.lock().unwrap().push((peer.port(), close));
                        let response = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
                        if socket.write_all(response.as_bytes()).await.is_err() || close {
                            return;
                        }
                    }
                });
            }
        });
        (url, seen)
    }

    #[tokio::test]
    async fn fresh_connections_are_never_shared_between_requests() {
        let (url, seen) = recording_server().await;
        let client = http_client(Connections::Fresh, 16, &[]).expect("client");
        for _ in 0..3 {
            let response = client.get(&url).send().await.expect("send");
            assert_eq!(response.text().await.expect("body"), "ok");
        }
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 3);
        assert!(
            seen.iter().all(|(_, close)| *close),
            "every request asks the server to close: {seen:?}"
        );
        let ports: std::collections::BTreeSet<u16> = seen.iter().map(|(port, _)| *port).collect();
        assert_eq!(ports.len(), 3, "a connection per request: {seen:?}");
    }

    #[tokio::test]
    async fn host_names_are_pinned_once_and_addresses_left_alone() {
        assert!(pinned_addresses("http://127.0.0.1:1/").await.is_none());
        assert!(pinned_addresses("http://[::1]:1/").await.is_none());
        assert!(pinned_addresses("not a url").await.is_none());
        let (host, addrs) = pinned_addresses("http://localhost:1/")
            .await
            .expect("localhost resolves");
        assert_eq!(host, "localhost");
        assert!(!addrs.is_empty());
        assert!(addrs.iter().all(|a| a.ip().is_loopback()), "{addrs:?}");
    }

    #[tokio::test]
    async fn pooled_connections_are_reused_between_requests() {
        let (url, seen) = recording_server().await;
        let client = http_client(Connections::Pooled, 16, &[]).expect("client");
        for _ in 0..3 {
            let response = client.get(&url).send().await.expect("send");
            assert_eq!(response.text().await.expect("body"), "ok");
        }
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 3);
        assert!(
            seen.iter().all(|(_, close)| !*close),
            "keep-alive requests: {seen:?}"
        );
        let ports: std::collections::BTreeSet<u16> = seen.iter().map(|(port, _)| *port).collect();
        assert_eq!(ports.len(), 1, "one connection reused: {seen:?}");
    }

    #[test]
    fn gateway_decisions_are_parsed_and_joined_by_request_id() {
        let log = concat!(
            "2026-10-05 10:23:43 DEBUG http_request{method=POST uri=/v1/chat/completions version=HTTP/1.1 module=\"smg\" request_id=\"chatcmpl-nukU\"}: smg::policies::cache_aware: cache_aware.rs:1681: Cache-aware selection index=\"tree\" branch=\"expected_wait_fallback\" worker=\"grpc://127.0.0.1:19611\" model_id=\"mock-model\" matched_ratio=0.0 threshold=0.30000001192092896\n",
            "2026-10-05 10:23:46 DEBUG http_request{method=POST uri=/v1/chat/completions version=HTTP/1.1 module=\"smg\" request_id=\"chatcmpl-UNiu\"}: smg::policies::cache_aware: cache_aware.rs:1493: Event-driven routing: overlap match worker=\"grpc://127.0.0.1:19611\" branch=\"event_hit\" model_id=\"mock-model\"\n",
            "2026-10-05 10:23:48 DEBUG http_request{request_id=\"chatcmpl-fut\"}: smg::policies::cache_aware: Event-driven routing: overlap match worker=\"grpc://127.0.0.1:19610\" branch=\"event_hit\" overlap_blocks=12 model_id=\"mock-model\"\n",
            "2026-10-05 10:23:49 DEBUG http_request{request_id=\"chatcmpl-none\"}: smg::policies::cache_aware: Event-driven routing: no overlap, expected-wait fallback worker=\"grpc://127.0.0.1:19610\" model_id=\"mock-model\"\n",
            "2026-10-05 10:23:50 DEBUG some other line request_id=\"x\" branch=\"nope\"\n",
            "\u{1b}[2m2026-10-05 10:59:48\u{1b}[0m \u{1b}[34mDEBUG\u{1b}[0m \u{1b}[1mhttp_request\u{1b}[0m\u{1b}[1m{\u{1b}[0m\u{1b}[3mrequest_id\u{1b}[0m\u{1b}[2m=\u{1b}[0m\"chatcmpl-7lE1\"\u{1b}[1m}\u{1b}[0m\u{1b}[2m:\u{1b}[0m Event-driven routing: overlap match \u{1b}[3mworker\u{1b}[0m\u{1b}[2m=\u{1b}[0m\"grpc://127.0.0.1:19702\" \u{1b}[3mbranch\u{1b}[0m\u{1b}[2m=\u{1b}[0m\"event_spill\"\n",
        );
        let d = parse_decisions(log);
        assert_eq!(d.len(), 5);
        assert_eq!(d["chatcmpl-7lE1"].branch, "event_spill");
        assert_eq!(d["chatcmpl-7lE1"].worker, "grpc://127.0.0.1:19702");
        assert_eq!(d["chatcmpl-nukU"].branch, "expected_wait_fallback");
        assert_eq!(d["chatcmpl-nukU"].matched_ratio, Some(0.0));
        assert_eq!(d["chatcmpl-nukU"].credit_tokens(1000, 16), Some(0));
        assert_eq!(d["chatcmpl-UNiu"].branch, "event_hit");
        assert!(d["chatcmpl-UNiu"].claims_overlap());
        assert_eq!(d["chatcmpl-UNiu"].credit_tokens(1000, 16), None);
        assert_eq!(d["chatcmpl-fut"].credit_tokens(1000, 16), Some(192));
        assert_eq!(d["chatcmpl-none"].branch, "expected_wait_fallback");
        assert!(!d["chatcmpl-none"].claims_overlap());
        assert_eq!(
            request_id_prefix(
                "chatcmpl-nukUelurU5QeHF4GhOUknktv-01a10b97-428b-7f72-9728-a08fad5787ae"
            ),
            "chatcmpl-nukUelurU5QeHF4GhOUknktv"
        );
    }

    #[test]
    fn decision_table_has_the_expected_columns() {
        let mut r = ReqResult {
            row: 3,
            status: "ok".to_string(),
            worker: "grpc:19500".to_string(),
            branch: "event_hit".to_string(),
            prompt_tokens: 640,
            cached_tokens: 512,
            agree: Some(true),
            ..Default::default()
        };
        let (table, altered) = decision_table(std::slice::from_ref(&r), 10);
        assert_eq!(altered, 0);
        assert!(table.starts_with("| phase | idx | worker | branch | prompt_tokens | engine cached_tokens | implied overlap | agree |"));
        assert!(table.contains("| replay | 3 | 19500 | event_hit | 640 | 512 | - | true |"));
        assert!(table.contains("agreement: 1/1"));
        r.credit_tokens = Some(512);
        let (table, altered) = decision_table(std::slice::from_ref(&r), 10);
        assert_eq!(altered, 0);
        assert!(table.contains("| 640 | 512 | 512 | true |"));
    }

    #[test]
    fn decision_table_escapes_pipes_and_line_breaks() {
        let unescaped_pipes = |s: &str| {
            let (mut n, mut slashes) = (0usize, 0usize);
            for ch in s.chars() {
                if ch == '\\' {
                    slashes += 1;
                } else {
                    if ch == '|' && slashes % 2 == 0 {
                        n += 1;
                    }
                    slashes = 0;
                }
            }
            n
        };
        let r = ReqResult {
            row: 3,
            status: "ok".to_string(),
            worker: "grpc:w\\|1\r\nx".to_string(),
            branch: "hit|a\nb\rc".to_string(),
            prompt_tokens: 640,
            cached_tokens: 512,
            agree: Some(true),
            ..Default::default()
        };
        let (table, altered) = decision_table(std::slice::from_ref(&r), 10);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 5, "table:\n{table}");
        assert_eq!(unescaped_pipes(lines[2]), unescaped_pipes(lines[0]));
        assert_eq!(
            lines[2],
            r"| replay | 3 | w\\\|1  x | hit\|a b c | 640 | 512 | - | true |"
        );
        assert_eq!(altered, 2);
    }

    #[test]
    fn a_row_stamped_before_the_first_is_due_at_once() {
        assert_eq!(due_after(3_010, 10, 2.0), Duration::from_millis(1_500));
        assert_eq!(due_after(10, 10, 2.0), Duration::ZERO);
        assert_eq!(due_after(5, 10, 2.0), Duration::ZERO);
        assert_eq!(due_after(0, u64::MAX, 0.5), Duration::ZERO);
        assert_eq!(due_after(u64::MAX, 0, 1e-300), Duration::MAX);
    }

    #[test]
    fn speedup_must_be_finite_and_positive() {
        assert_eq!(parse_speedup("2"), Ok(2.0));
        assert_eq!(parse_speedup(" 0.5 "), Ok(0.5));
        for bad in ["0", "-1", "inf", "-inf", "NaN", "fast", ""] {
            assert!(parse_speedup(bad).is_err(), "{bad:?} must be rejected");
        }
        for bad in ["0", "-2", "inf", "nan"] {
            assert!(
                Args::try_parse_from(["replay", "--trace", "t.jsonl", "--speedup", bad]).is_err(),
                "--speedup {bad} must be rejected"
            );
        }
        let ok = Args::try_parse_from(["replay", "--trace", "t.jsonl", "--speedup", "4"])
            .expect("a valid speedup parses");
        assert_eq!(ok.speedup, 4.0);
    }

    #[test]
    fn sse_reader_splits_lf_crlf_cr_and_mixed_at_every_byte_offset() {
        let lines = [
            ": keep-alive",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}",
            "",
            "data: {\"choices\":[{\"delta\":",
            "data: {\"content\":\"!\"}}]}",
            "",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":2}}",
            "",
            "data: [DONE]",
            "",
            "data: {\"trailing\":true}",
        ];
        let expected = vec![
            json!({"choices": [{"delta": {"content": "hi"}}]}),
            json!({"choices": [{"delta": {"content": "!"}}]}),
            json!({"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 2}}),
        ];

        let mixed = {
            let eols = [
                "\r\n", "\n", "\r", "\r", "\n", "\n", "\r", "\r\n", "\n", "\r\n", "",
            ];
            let mut s = String::new();
            for (line, eol) in lines.iter().zip(eols) {
                s.push_str(line);
                s.push_str(eol);
            }
            s
        };
        let variants = [
            ("lf", lines.join("\n")),
            ("crlf", lines.join("\r\n")),
            ("cr", lines.join("\r")),
            ("mixed", mixed),
        ];

        for (label, raw) in variants {
            let bytes = raw.as_bytes();
            let mut whole = SseReader::default();
            assert_eq!(whole.feed_vec(bytes), expected, "{label} whole");

            for split in 0..=bytes.len() {
                let mut reader = SseReader::default();
                let mut got = reader.feed_vec(&bytes[..split]);
                got.extend(reader.feed_vec(&bytes[split..]));
                assert_eq!(got, expected, "{label} split at {split}");
            }

            let mut byte_reader = SseReader::default();
            let mut byte_got = Vec::new();
            for b in bytes.chunks(1) {
                byte_got.extend(byte_reader.feed_vec(b));
            }
            assert_eq!(byte_got, expected, "{label} 1-byte chunks");
        }
    }

    #[test]
    fn sse_reader_treats_split_crlf_across_chunks_as_one_line_end() {
        let mut reader = SseReader::default();
        assert!(reader.feed_vec(b"data: {\"a\":1,\r").is_empty());
        assert!(reader.feed_vec(b"\n").is_empty());
        assert_eq!(
            reader.feed_vec(b"data: \"b\":2}\r\n\r"),
            vec![json!({"a": 1, "b": 2})]
        );
        assert!(reader.feed_vec(b"\n").is_empty());

        let mut two = SseReader::default();
        assert!(two.feed_vec(b"data: {\"x\":1}\r").is_empty());
        assert!(two.feed_vec(b"\n").is_empty());
        assert_eq!(
            two.feed_vec(b"data: {\"y\":2}\r\n\r\n"),
            vec![json!({"x": 1}), json!({"y": 2})]
        );
    }

    #[test]
    fn sse_reader_joins_multiline_data_and_falls_back_per_line() {
        let mut reader = SseReader::default();
        let split_json = b"data: {\"choices\":[{\"delta\":\ndata: {\"content\":\"hi\"}}]}\n\n";
        assert_eq!(
            reader.feed_vec(split_json),
            vec![json!({"choices": [{"delta": {"content": "hi"}}]})]
        );

        let two_values = b"data: {\"n\":1}\ndata: {\"n\":2}\n\n";
        assert_eq!(
            reader.feed_vec(two_values),
            vec![json!({"n": 1}), json!({"n": 2})]
        );

        let with_done = b"data: {\"n\":3}\ndata: [DONE]\n\n";
        assert_eq!(reader.feed_vec(with_done), vec![json!({"n": 3})]);

        let nested = b"data: {\"usage\":\ndata: {\"prompt_tokens\":8}\ndata: }\n\n";
        assert_eq!(
            reader.feed_vec(nested),
            vec![json!({"usage": {"prompt_tokens": 8}})]
        );
    }

    #[test]
    fn sse_reader_handles_empty_data_nospace_colon_comments_and_non_data_fields() {
        let mut reader = SseReader::default();
        assert!(reader.feed_vec(b"data:\n\ndata:   \n\n").is_empty());
        assert_eq!(
            reader.feed_vec(b"data:{\"n\":1}\n\n"),
            vec![json!({"n": 1})]
        );

        let frame = concat!(
            ": ping\n",
            "event: message\n",
            "id: 7\n",
            "retry: 500\n",
            "data: {\n",
            ": ping\n",
            "data:\n",
            "data:\"n\":2}\n",
            "\n",
        );
        assert_eq!(reader.feed_vec(frame.as_bytes()), vec![json!({"n": 2})]);
    }

    #[test]
    fn sse_reader_ignores_consecutive_empty_lines_and_unterminated_tail() {
        let mut reader = SseReader::default();
        let stream = b"\n\n\r\n\r\n\r\rdata: {\"n\":1}\n\n\n\ndata: {\"n\":2}\r\n\r\n\r\n\r\rdata: {\"n\":3}\n";
        assert_eq!(
            reader.feed_vec(stream),
            vec![json!({"n": 1}), json!({"n": 2})]
        );
        assert!(reader.feed_vec(b"data: {\"n\":4}").is_empty());
    }

    #[test]
    fn stream_shape_sse_reader_tracks_done_payload() {
        for eol in ["\n", "\r\n", "\r"] {
            let stream = format!("data: {{\"n\":1}}{eol}{eol}data: [DONE]{eol}{eol}");
            let bytes = stream.as_bytes();
            let mut whole = SseReader::default();
            assert_eq!(whole.feed_vec(bytes), vec![json!({"n": 1})]);
            assert!(whole.saw_done(), "whole ({eol:?})");

            for split in 0..=bytes.len() {
                let mut reader = SseReader::default();
                let mut got = reader.feed_vec(&bytes[..split]);
                got.extend(reader.feed_vec(&bytes[split..]));
                assert_eq!(got, vec![json!({"n": 1})], "split {split} ({eol:?})");
                assert!(reader.saw_done(), "split {split} ({eol:?})");
            }
        }

        for raw in [
            &b"data:[DONE]\n\n"[..],
            b"data: [DONE]\n\n",
            b"data: [DONE] \n\n",
            b"data:  [DONE]\n\n",
            b"data:\t[DONE]\t\n\n",
            b"data: {\"n\":3}\ndata: [DONE]\n\n",
            b"data:\ndata: [DONE]\n\n",
            b"data: [DONE]\n\ndata: {\"after\":1}\n\n",
        ] {
            let mut reader = SseReader::default();
            let vals = reader.feed_vec(raw);
            assert!(
                reader.saw_done(),
                "expected done for {:?}",
                String::from_utf8_lossy(raw)
            );
            if raw.ends_with(b"{\"after\":1}\n\n") {
                assert_eq!(vals, vec![json!({"after": 1})]);
            }
        }

        for padded in ["[DONE] ", "  [DONE]", "\t[DONE]\t"] {
            assert!(
                matches!(parse_sse_payload(padded), Some(SsePayload::Done)),
                "expected done for {padded:?}"
            );
        }
        for bad in ["[done]", " [done] ", "[DONE] extra", "\"[DONE]\""] {
            assert!(
                !matches!(parse_sse_payload(bad), Some(SsePayload::Done)),
                "did not expect done for {bad:?}"
            );
        }

        for raw in [
            &b"data: [DONE]"[..],
            b"data: [DONE]\n",
            b"data: {\"delta\":{\"content\":\"[DONE]\"}}\n\n",
            b"data: \"[DONE]\"\n\n",
            b"data: [done]\n\n",
            b"data: [DONE] extra\n\n",
            b": [DONE]\n\n",
            b"event: [DONE]\n\n",
            b"data: {\"n\":1}\n\n",
        ] {
            let mut reader = SseReader::default();
            let _ = reader.feed_vec(raw);
            assert!(
                !reader.saw_done(),
                "did not expect done for {:?}",
                String::from_utf8_lossy(raw)
            );
        }
    }

    #[test]
    fn sse_reader_ends_line_at_bare_cr_inside_lf_data_value_and_reads_next_frame() {
        let mut reader = SseReader::default();
        let stream = concat!(
            "data: {\"id\":\"x\",\r\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            "data: {\"id\":\"x\",\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
        );
        assert_eq!(
            reader.feed_vec(stream.as_bytes()),
            vec![json!({"id": "x", "choices": [{"delta": {"content": "b"}}]})]
        );
    }

    #[test]
    fn sse_reader_rejects_line_above_one_mib_and_accepts_exact_limit() {
        let (head, tail) = ("data: {\"content\":\"", "\"}");
        let exact_content = "a".repeat(MAX_SSE_EVENT_BYTES - head.len() - tail.len());
        let exact_line = format!("{head}{exact_content}{tail}");
        let over_line = format!("{head}{exact_content}a{tail}");
        assert_eq!(
            (exact_line.len(), over_line.len()),
            (MAX_SSE_EVENT_BYTES, MAX_SSE_EVENT_BYTES + 1)
        );
        let expected = vec![json!({"content": exact_content})];
        let want_err = SseReadError::LineTooLong {
            limit: MAX_SSE_EVENT_BYTES,
        };
        assert_eq!(
            want_err.to_string(),
            format!("SSE line exceeded {MAX_SSE_EVENT_BYTES} bytes")
        );

        for eol in ["\n", "\r\n", "\r"] {
            let exact_stream = format!("{exact_line}{eol}{eol}");
            assert_eq!(
                SseReader::default().feed_vec(exact_stream.as_bytes()),
                expected
            );

            let over_stream = format!("{over_line}{eol}{eol}");
            let over_bytes = over_stream.as_bytes();
            let (mut reader, mut emitted) = (SseReader::default(), Vec::new());
            assert_eq!(
                reader.feed(&over_bytes[..MAX_SSE_EVENT_BYTES], |v| emitted.push(v)),
                Ok(())
            );
            assert_eq!(
                reader.feed(
                    &over_bytes[MAX_SSE_EVENT_BYTES..=MAX_SSE_EVENT_BYTES],
                    |v| emitted.push(v)
                ),
                Err(want_err)
            );
            let follow = format!(
                "{}data: {{\"ok\":1}}{eol}{eol}",
                &over_stream[MAX_SSE_EVENT_BYTES + 1..]
            );
            assert_eq!(
                reader.feed(follow.as_bytes(), |v| emitted.push(v)),
                Err(want_err)
            );
            assert!(emitted.is_empty());

            let exact_bytes = exact_stream.as_bytes();
            let max_cut = (MAX_SSE_EVENT_BYTES + 1 + eol.len() + 1).min(exact_bytes.len());
            for cut in (MAX_SSE_EVENT_BYTES - 4)..=max_cut {
                let mut reader = SseReader::default();
                let mut got = reader.feed_vec(&exact_bytes[..cut]);
                got.extend(reader.feed_vec(&exact_bytes[cut..]));
                assert_eq!(got, expected, "exact line cut {cut} ({eol:?})");

                let (mut reader, mut got) = (SseReader::default(), Vec::new());
                let r1 = reader.feed(&over_bytes[..cut], |v| got.push(v));
                let r2 = reader.feed(&over_bytes[cut..], |v| got.push(v));
                let want_r1 = if cut <= MAX_SSE_EVENT_BYTES {
                    Ok(())
                } else {
                    Err(want_err)
                };
                assert_eq!(
                    (r1, r2),
                    (want_r1, Err(want_err)),
                    "over cut {cut} ({eol:?})"
                );
                assert!(got.is_empty(), "over line leaked value at cut {cut}");
            }
        }
    }

    #[test]
    fn sse_reader_bounds_frame_data_bytes_and_empty_data_lines() {
        let half = MAX_SSE_EVENT_BYTES / 2;
        let a_val = "a".repeat(half - 1 - 8);
        let b_val = "b".repeat(MAX_SSE_EVENT_BYTES - half - 1 - 7);
        let p1 = format!("{{\"a\":\"{a_val}\",");
        let p2_exact = format!("\"b\":\"{b_val}\"}}");
        let p2_over = format!("\"b\":\"{b_val}b\"}}");
        assert_eq!((p1.len() + 1) + (p2_exact.len() + 1), MAX_SSE_EVENT_BYTES);
        let want_err = SseReadError::EventTooLong {
            limit: MAX_SSE_EVENT_BYTES,
        };
        assert_eq!(
            want_err.to_string(),
            format!("SSE event exceeded {MAX_SSE_EVENT_BYTES} bytes")
        );

        let three_quarters = MAX_SSE_EVENT_BYTES * 3 / 4;
        let long_a = "a".repeat(three_quarters - 1 - 8);
        let short_b = "b".repeat(MAX_SSE_EVENT_BYTES - three_quarters - 1 - 7);
        let q1 = format!("{{\"a\":\"{long_a}\",");
        let q2 = format!("\"b\":\"{short_b}\"}}");
        assert_eq!((q1.len(), q2.len()), (786_431, 262_143));
        assert_eq!((q1.len() + 1) + (q2.len() + 1), MAX_SSE_EVENT_BYTES);

        for eol in ["\n", "\r\n", "\r"] {
            let exact =
                format!("data: {p1}{eol}data: {p2_exact}{eol}{eol}data: {{\"ok\":1}}{eol}{eol}");
            let mut exact_reader = SseReader::default();
            assert_eq!(
                exact_reader.feed_vec(exact.as_bytes()),
                vec![json!({"a": a_val, "b": b_val}), json!({"ok": 1})]
            );
            assert!(exact_reader.frame.capacity() <= MAX_SSE_EVENT_BYTES);

            let asym_exact = format!("data: {q1}{eol}data: {q2}{eol}{eol}");
            let mut asym_reader = SseReader::default();
            assert_eq!(
                asym_reader.feed_vec(asym_exact.as_bytes()),
                vec![json!({"a": long_a, "b": short_b})]
            );
            assert!(asym_reader.frame.capacity() <= MAX_SSE_EVENT_BYTES);

            let asym_short = format!("data: {q1}{eol}data: \"b\":\"x\"}}{eol}{eol}");
            let mut short_reader = SseReader::default();
            assert_eq!(
                short_reader.feed_vec(asym_short.as_bytes()),
                vec![json!({"a": long_a, "b": "x"})]
            );
            assert!(short_reader.frame.capacity() <= MAX_SSE_EVENT_BYTES);

            let over = format!("data: {p1}{eol}data: {p2_over}{eol}{eol}");
            let (mut reader, mut got) = (SseReader::default(), Vec::new());
            assert_eq!(reader.feed(over.as_bytes(), |v| got.push(v)), Err(want_err));
            assert_eq!(
                reader.feed(format!("data: {{\"ok\":2}}{eol}{eol}").as_bytes(), |v| {
                    got.push(v);
                }),
                Err(want_err)
            );
            assert!(got.is_empty());

            let block = format!("data:{eol}").repeat(1024);
            let blocks = MAX_SSE_EVENT_BYTES / 1024;
            let (mut exact_empty, mut over_empty) = (SseReader::default(), SseReader::default());
            for _ in 0..blocks {
                assert_eq!(exact_empty.feed(block.as_bytes(), |_| panic!()), Ok(()));
                assert_eq!(over_empty.feed(block.as_bytes(), |_| panic!()), Ok(()));
            }
            assert_eq!(exact_empty.frame.len(), MAX_SSE_EVENT_BYTES - 1);
            assert!(exact_empty.frame.capacity() <= MAX_SSE_EVENT_BYTES);
            assert_eq!(
                exact_empty.feed_vec(format!("{eol}data: {{\"ok\":3}}{eol}{eol}").as_bytes()),
                vec![json!({"ok": 3})]
            );
            assert_eq!(
                over_empty.feed(format!("data:{eol}").as_bytes(), |_| panic!()),
                Err(want_err)
            );
            assert_eq!(
                over_empty.feed(
                    format!("{eol}data: {{\"ok\":4}}{eol}{eol}").as_bytes(),
                    |_| panic!()
                ),
                Err(want_err)
            );
        }
    }

    #[test]
    fn sse_reader_64_mib_without_line_end_stops_at_limit() {
        let mut reader = SseReader::default();
        let chunk = vec![b'a'; 64 * 1024];
        let chunks_per_mib = MAX_SSE_EVENT_BYTES / chunk.len();
        let mut emitted = 0usize;
        for _ in 0..chunks_per_mib {
            assert_eq!(reader.feed(&chunk, |_| emitted += 1), Ok(()));
        }
        let want_err = SseReadError::LineTooLong {
            limit: MAX_SSE_EVENT_BYTES,
        };
        assert_eq!(reader.feed(b"a", |_| emitted += 1), Err(want_err));
        for _ in 0..(63 * chunks_per_mib) {
            assert_eq!(reader.feed(&chunk, |_| emitted += 1), Err(want_err));
        }
        assert_eq!((emitted, reader.frame.len(), reader.frame_lines), (0, 0, 0));
    }

    #[test]
    fn requests_csv_appends_trace_row_as_last_column() {
        let row = ReqResult {
            row: 0,
            trace_row: 1724,
            trace_ts_ms: 61_285,
            trace_input_length: 3_584,
            status: "ok".to_string(),
            prompt_tokens: 3_584,
            completion_tokens: 32,
            ..Default::default()
        };
        let (csv, altered) = requests_csv(&[row]);
        assert_eq!(altered, 0);
        let mut lines = csv.lines();
        let header = lines.next().expect("header");
        let data = lines.next().expect("data");
        assert!(header.ends_with(",agree,trace_row"), "{header}");
        assert!(data.starts_with("0,61285,3584,"), "{data}");
        assert!(data.ends_with(",,1724"), "{data}");
        assert_eq!(header.split(',').count(), data.split(',').count());
    }

    #[test]
    fn csv_and_md_cells_replace_delimiter_characters() {
        let mut n = 0;
        assert_eq!(csv_cell("grpc:19500", &mut n), "grpc:19500");
        assert_eq!(n, 0);
        assert_eq!(csv_cell("a,b", &mut n), "a;b");
        assert_eq!(csv_cell("a\"b", &mut n), "a'b");
        assert_eq!(csv_cell("a\rb", &mut n), "a b");
        assert_eq!(csv_cell("a\nb", &mut n), "a b");
        assert_eq!(csv_cell("a\r\nb", &mut n), "a  b");
        assert_eq!(n, 5);

        let mut m = 0;
        assert_eq!(md_cell("event_hit", &mut m), "event_hit");
        assert_eq!(md_cell(r"a\b", &mut m), r"a\b");
        assert_eq!(m, 0);
        assert_eq!(md_cell("a|b", &mut m), r"a\|b");
        assert_eq!(md_cell(r"a\|b", &mut m), r"a\\\|b");
        assert_eq!(md_cell(r"a\\|b", &mut m), r"a\\\\\|b");
        assert_eq!(md_cell("a\rb", &mut m), "a b");
        assert_eq!(md_cell("a\nb", &mut m), "a b");
        assert_eq!(m, 5);
    }

    #[test]
    fn requests_csv_sanitizes_text_cells_and_keeps_clean_rows_exact() {
        let dirty = ReqResult {
            row: 7,
            trace_row: 1724,
            trace_ts_ms: 61_285,
            trace_input_length: 3_584,
            sent_at_ms: 12.5,
            status: "err,1\"a\r\nb".to_string(),
            request_id: "id,2\"c\r\nd".to_string(),
            worker: "w,3\"e\r\nf".to_string(),
            prompt_tokens: 3_584,
            completion_tokens: 32,
            cached_tokens: 1_024,
            ttft_ms: Some(15.2),
            latency_ms: 88.4,
            itl_mean_ms: Some(2.35),
            gateway_request_id: "gw,4\"g\r\nh".to_string(),
            branch: "br,5\"i\r\nj".to_string(),
            ..Default::default()
        };
        let (csv, altered) = requests_csv(&[dirty]);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 2, "csv:\n{csv}");
        let cols: Vec<&str> = lines[1].split(',').collect();
        assert_eq!(cols.len(), lines[0].split(',').count());
        assert_eq!(
            [cols[4], cols[5], cols[6], cols[19], cols[20]],
            [
                "err;1'a  b",
                "id;2'c  d",
                "w;3'e  f",
                "gw;4'g  h",
                "br;5'i  j"
            ]
        );
        assert_eq!(altered, 5);
        let parsed = mock_worker::fidelity::parse_requests_csv(&csv, "requests.csv")
            .expect("sanitized csv parses");
        let row = &parsed[&7];
        assert_eq!(
            (
                row.trace_row,
                row.trace_ts_ms,
                row.trace_input_length,
                row.ok
            ),
            (Some(1724), Some(61_285), Some(3_584), Some(false))
        );
        assert_eq!(row.u32s, [Some(3_584), Some(32), Some(1_024)]);
        assert_eq!(row.f64s, [Some(15.2), Some(88.4), Some(2.35)]);

        let clean = ReqResult {
            row: 1,
            trace_row: 99,
            trace_ts_ms: 500,
            trace_input_length: 128,
            sent_at_ms: 3.5,
            status: "ok".to_string(),
            request_id: "req-1".to_string(),
            worker: "grpc:19500".to_string(),
            prompt_tokens: 128,
            completion_tokens: 16,
            cached_tokens: 64,
            ttft_ms: Some(10.0),
            latency_ms: 42.5,
            itl_mean_ms: Some(2.1),
            gateway_request_id: "gw-1".to_string(),
            branch: "event_hit".to_string(),
            ..Default::default()
        };
        let (clean_csv, clean_altered) = requests_csv(&[clean]);
        assert_eq!(clean_altered, 0);
        assert_eq!(
            clean_csv.lines().nth(1),
            Some("1,500,128,3.5,ok,req-1,grpc:19500,128,16,64,,,10.0,42.5,2.10,,0,0,0,gw-1,event_hit,,,99")
        );
    }

    #[test]
    fn requests_csv_sanitizes_sse_error_code_with_comma_or_quote() {
        let err = json!({"error": {"code": "bad,code\"v1", "type": "stream_error"}});
        let mut row = observe_ok(&[delta_chunk("content", "a"), err]);
        row.row = 4;
        assert_eq!(row.status, "sse-error: bad,code\"v1");
        let (csv, altered) = requests_csv(&[row]);
        assert_eq!(altered, 1);
        let lines: Vec<&str> = csv.lines().collect();
        let cols: Vec<&str> = lines[1].split(',').collect();
        assert_eq!(cols.len(), lines[0].split(',').count());
        assert_eq!(cols[4], "sse-error: bad;code'v1");
        let parsed = mock_worker::fidelity::parse_requests_csv(&csv, "requests.csv")
            .expect("sanitized csv parses");
        assert_eq!(parsed[&4].ok, Some(false));
    }

    #[test]
    fn requests_csv_preserves_prompt_tokens_across_partial_usage_for_fidelity() {
        let mut row = observe_ok(&[
            delta_chunk("content", "a"),
            usage_full(32, 16, 1),
            usage_chunk(json!({"completion_tokens": 5})),
        ]);
        row.row = 0;
        let (csv, altered) = requests_csv(&[row]);
        assert_eq!(altered, 0);
        let parsed =
            mock_worker::fidelity::parse_requests_csv(&csv, "requests.csv").expect("csv parses");
        assert_eq!(parsed[&0].ok, Some(true));
        assert_eq!(parsed[&0].u32s, [Some(32), Some(5), Some(16)]);
    }

    async fn read_http_request(sock: &mut tokio::net::TcpStream) -> std::io::Result<Vec<u8>> {
        use tokio::io::AsyncReadExt;
        let mut req = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut header_end = None;
        let mut content_len = 0usize;
        while header_end.is_none() || req.len() < header_end.unwrap() + content_len {
            let n = sock.read(&mut chunk).await?;
            if n == 0 {
                break;
            }
            req.extend_from_slice(&chunk[..n]);
            if header_end.is_none() {
                if let Some(pos) = req.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&req[..pos]);
                    content_len = head
                        .lines()
                        .find_map(|line| {
                            let (name, val) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| val.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    header_end = Some(pos + 4);
                }
            }
        }
        Ok(req)
    }

    /// A one-shot HTTP/1.1 listener that drains the request (headers + body)
    /// and writes raw response bytes before closing the socket.
    async fn serve_raw_http(response: Vec<u8>) -> (String, JoinSet<()>) {
        use tokio::io::AsyncWriteExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut server: JoinSet<()> = JoinSet::new();
        server.spawn(async move {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            if read_http_request(&mut sock).await.is_err() {
                return;
            }
            let _ = sock.write_all(&response).await;
            let _ = sock.shutdown().await;
        });
        (format!("http://{addr}/v1/chat/completions"), server)
    }

    #[tokio::test]
    async fn run_one_marks_sse_error_frame_and_lets_transport_error_win() {
        let sse_body = concat!(
            "data: {\"id\":\"chatcmpl-sse\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-sse\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n",
            "data: {\"error\":{\"message\":\"Stream error: upstream reset\",\"type\":\"stream_error\",\"code\":\"call_upstream_timeout\"}}\n\n",
            "data: [DONE]\n\n",
        );
        let complete_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        )
        .into_bytes();
        let (url_ok_end, _srv1) = serve_raw_http(complete_resp).await;

        let cut_body = concat!(
            "data: {\"id\":\"chatcmpl-cut\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-cut\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}\n\n",
            "data: {\"error\":{\"message\":\"Stream error: upstream reset\",\"type\":\"stream_error\"}}\n\n",
        );
        let cut_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n{:x}\r\n{}\r\n",
            cut_body.len(),
            cut_body
        )
        .into_bytes();
        let (url_cut, _srv2) = serve_raw_http(cut_resp).await;

        let client = http_client_builder().no_proxy().build().expect("client");
        let make_job = |url: String, row_index: usize| Job {
            client: client.clone(),
            url,
            model: "mock-model".to_string(),
            row_index,
            trace_row: row_index,
            row: TraceRow {
                timestamp: 0,
                input_length: 16,
                output_length: 4,
                hash_ids: vec![1],
            },
            body_prompt: "hello".to_string(),
            max_output: 4,
            sent_at_ms: 0.0,
            chat_template_kwargs: None,
        };

        let sse_row = run_one(make_job(url_ok_end, 0)).await;
        assert_eq!(sse_row.status, "sse-error: call_upstream_timeout");
        assert_eq!(sse_row.request_id, "chatcmpl-sse");
        assert_eq!(sse_row.worker, "http:mock");
        assert_eq!(sse_row.tokens_seen, 2);
        assert_eq!(sse_row.completion_tokens, 2);
        assert!(!sse_row.completion_tokens_stated);
        assert!(sse_row.ttft_ms.is_some());
        assert!(sse_row.itl_mean_ms.is_some());

        let cut_row = run_one(make_job(url_cut, 1)).await;
        assert!(
            cut_row.status.starts_with("stream-error:"),
            "expected transport failure to win over sse-error, got: {}",
            cut_row.status
        );
        assert_eq!(cut_row.request_id, "chatcmpl-cut");
        assert_eq!(cut_row.tokens_seen, 2);
        assert_eq!(cut_row.completion_tokens, 2);
        assert!(cut_row.ttft_ms.is_some());
    }

    #[tokio::test]
    async fn run_one_marks_failed_finish_reason_lets_stream_error_win_and_serves_next_row() {
        use tokio::io::AsyncWriteExt;

        const TEST_TIMEOUT: Duration = Duration::from_secs(30);
        let tok = |id: &str, t: &str| {
            format!("data: {{\"id\":\"{id}\",\"system_fingerprint\":\"http:mock\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{t}\"}},\"finish_reason\":null}}]}}\n\n")
        };
        let fin = |id: &str, reason: &str| {
            format!("data: {{\"id\":\"{id}\",\"system_fingerprint\":\"http:mock\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n\n")
        };
        let usage = |id: &str, p: u32| {
            format!("data: {{\"id\":\"{id}\",\"system_fingerprint\":\"http:mock\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{p},\"completion_tokens\":2,\"prompt_tokens_details\":{{\"cached_tokens\":4}}}}}}\n\n")
        };
        let http_200 = |body: String| {
            format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).into_bytes()
        };
        let abort_resp = http_200(format!(
            "{}{}{}{}data: [DONE]\n\n",
            tok("chatcmpl-abort", "hel"),
            tok("chatcmpl-abort", "lo"),
            fin("chatcmpl-abort", "abort"),
            usage("chatcmpl-abort", 16),
        ));
        let cut_body = format!(
            "{}{}{}",
            tok("chatcmpl-cut", "hel"),
            tok("chatcmpl-cut", "lo"),
            fin("chatcmpl-cut", "abort"),
        );
        let cut_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n{:x}\r\n{cut_body}\r\n",
            cut_body.len(),
        )
        .into_bytes();
        let next_resp = http_200(format!(
            "{}{}{}{}data: [DONE]\n\n",
            tok("chatcmpl-next", "ok"),
            tok("chatcmpl-next", "!"),
            fin("chatcmpl-next", "stop"),
            usage("chatcmpl-next", 12),
        ));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut server: JoinSet<()> = JoinSet::new();
        server.spawn(async move {
            for resp in [abort_resp, cut_resp, next_resp] {
                let (mut sock, _) = listener.accept().await.expect("accept");
                read_http_request(&mut sock).await.expect("read req");
                let _ = sock.write_all(&resp).await;
                let _ = sock.shutdown().await;
            }
        });

        let client = http_client_builder().no_proxy().build().expect("client");
        let url = format!("http://{addr}/v1/chat/completions");
        let run_row = |row_index: usize| {
            run_one(Job {
                client: client.clone(),
                url: url.clone(),
                model: "mock-model".to_string(),
                row_index,
                trace_row: row_index,
                row: TraceRow {
                    timestamp: 0,
                    input_length: 16,
                    output_length: 4,
                    hash_ids: vec![1],
                },
                body_prompt: "hello".to_string(),
                max_output: 4,
                sent_at_ms: 0.0,
                chat_template_kwargs: None,
            })
        };

        let [abort_row, cut_row, next_row] = tokio::time::timeout(TEST_TIMEOUT, async {
            [run_row(0).await, run_row(1).await, run_row(2).await]
        })
        .await
        .expect("requests timed out");

        assert_eq!(abort_row.status, "finish-abort");
        assert_eq!(
            (abort_row.request_id.as_str(), abort_row.worker.as_str()),
            ("chatcmpl-abort", "http:mock")
        );
        assert_eq!((abort_row.prompt_tokens, abort_row.cached_tokens), (16, 4));
        assert_eq!(
            token_summary(&abort_row),
            ("finish-abort", 2, true, 2, 0, 0)
        );
        assert!(abort_row.ttft_ms.is_some() && abort_row.itl_mean_ms.is_some());

        assert!(
            cut_row.status.starts_with("stream-error:"),
            "got: {}",
            cut_row.status
        );
        assert_eq!(
            (
                cut_row.request_id.as_str(),
                cut_row.tokens_seen,
                cut_row.completion_tokens
            ),
            ("chatcmpl-cut", 2, 2)
        );
        assert!(cut_row.ttft_ms.is_some());

        assert_eq!(token_summary(&next_row), ("ok", 2, true, 2, 0, 0));
        assert_eq!(next_row.request_id, "chatcmpl-next");

        tokio::time::timeout(TEST_TIMEOUT, server.join_next())
            .await
            .expect("server timed out")
            .expect("server task")
            .expect("server join");
    }

    #[tokio::test]
    async fn stream_shape_run_one_tracks_done_and_excludes_stream_errors() {
        const TEST_TIMEOUT: Duration = Duration::from_secs(30);
        let sse = concat!(
            "data: {\"id\":\"c\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"id\":\"c\",\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":1,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\n",
        );
        let http_200 = |body: String| {
            format!("HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).into_bytes()
        };
        let cut_body = "data: {\"id\":\"cut\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";
        let cut_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n{:x}\r\n{cut_body}\r\n",
            cut_body.len(),
        )
        .into_bytes();
        let (u_done, mut s1) = serve_raw_http(http_200(format!("{sse}data: [DONE]\n\n"))).await;
        let (u_nodone, mut s2) = serve_raw_http(http_200(sse.to_string())).await;
        let (u_cut, mut s3) = serve_raw_http(cut_resp).await;

        let client = http_client_builder().no_proxy().build().expect("client");
        let run_row = |url: String, row_index: usize| {
            run_one(Job {
                client: client.clone(),
                url,
                model: "mock-model".to_string(),
                row_index,
                trace_row: row_index,
                row: TraceRow {
                    timestamp: 0,
                    input_length: 16,
                    output_length: 4,
                    hash_ids: vec![1],
                },
                body_prompt: "hello".to_string(),
                max_output: 4,
                sent_at_ms: 0.0,
                chat_template_kwargs: None,
            })
        };

        let [done_row, no_done_row, cut_row] = tokio::time::timeout(TEST_TIMEOUT, async {
            [
                run_row(u_done, 0).await,
                run_row(u_nodone, 1).await,
                run_row(u_cut, 2).await,
            ]
        })
        .await
        .expect("requests timed out");

        fn shape(r: &ReqResult) -> (&str, bool, bool, bool) {
            (
                r.status.as_str(),
                r.saw_done,
                r.finish_reason_stated,
                r.cached_above_prompt,
            )
        }
        assert_eq!(shape(&done_row), ("ok", true, true, false));
        assert_eq!(shape(&no_done_row), ("ok", false, true, false));
        assert!(
            cut_row.status.starts_with("stream-error:"),
            "{}",
            cut_row.status
        );
        assert_eq!(
            (cut_row.saw_done, cut_row.finish_reason_stated),
            (false, false)
        );
        assert_eq!(
            stream_shape_counts(&[done_row, no_done_row, cut_row]),
            StreamShapeCounts {
                unstated_finish_reason: 0,
                missing_done: 1,
                cached_above_prompt: 0
            }
        );

        for srv in [&mut s1, &mut s2, &mut s3] {
            tokio::time::timeout(TEST_TIMEOUT, srv.join_next())
                .await
                .expect("server timed out")
                .expect("server task")
                .expect("server join");
        }
    }

    #[tokio::test]
    async fn run_one_reads_crlf_and_cr_streams_like_lf_and_catches_crlf_sse_error() {
        let ok_lines = [
            "data: {\"id\":\"chatcmpl-eol\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"chatcmpl-eol\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}",
            "",
            "data: {\"id\":\"chatcmpl-eol\",\"system_fingerprint\":\"http:mock\",\"choices\":[],\"usage\":{\"prompt_tokens\":16,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":4}}}",
            "",
            "data: [DONE]",
            "",
            "",
        ];
        let http_200 = |body: String| {
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            )
            .into_bytes()
        };
        let (url_lf, _srv_lf) = serve_raw_http(http_200(ok_lines.join("\n"))).await;
        let (url_crlf, _srv_crlf) = serve_raw_http(http_200(ok_lines.join("\r\n"))).await;
        let (url_cr, _srv_cr) = serve_raw_http(http_200(ok_lines.join("\r"))).await;

        let err_lines = [
            "data: {\"id\":\"chatcmpl-err\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hel\"},\"finish_reason\":null}]}",
            "",
            "data: {\"id\":\"chatcmpl-err\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"},\"finish_reason\":null}]}",
            "",
            "data: {\"error\":{\"message\":\"Stream error: upstream reset\",\"type\":\"stream_error\",\"code\":\"call_upstream_timeout\"}}",
            "",
            "data: [DONE]",
            "",
            "",
        ];
        let (url_err_crlf, _srv_err) = serve_raw_http(http_200(err_lines.join("\r\n"))).await;

        let client = http_client_builder().no_proxy().build().expect("client");
        let make_job = |url: String, row_index: usize| Job {
            client: client.clone(),
            url,
            model: "mock-model".to_string(),
            row_index,
            trace_row: row_index,
            row: TraceRow {
                timestamp: 0,
                input_length: 16,
                output_length: 4,
                hash_ids: vec![1],
            },
            body_prompt: "hello".to_string(),
            max_output: 4,
            sent_at_ms: 0.0,
            chat_template_kwargs: None,
        };

        fn row_summary(r: &ReqResult) -> (&str, &str, &str, u32, u32, bool, u32, u32, u32, u32) {
            (
                r.status.as_str(),
                r.request_id.as_str(),
                r.worker.as_str(),
                r.prompt_tokens,
                r.completion_tokens,
                r.completion_tokens_stated,
                r.cached_tokens,
                r.tokens_seen,
                r.reasoning_tokens,
                r.invisible_tokens,
            )
        }

        let lf = run_one(make_job(url_lf, 0)).await;
        let crlf = run_one(make_job(url_crlf, 1)).await;
        let cr = run_one(make_job(url_cr, 2)).await;
        assert_eq!(
            row_summary(&lf),
            ("ok", "chatcmpl-eol", "http:mock", 16, 2, true, 4, 2, 0, 0)
        );
        assert_eq!(row_summary(&crlf), row_summary(&lf));
        assert_eq!(row_summary(&cr), row_summary(&lf));
        assert!(lf.ttft_ms.is_some() && lf.itl_mean_ms.is_some());
        assert!(crlf.ttft_ms.is_some() && crlf.itl_mean_ms.is_some());
        assert!(cr.ttft_ms.is_some() && cr.itl_mean_ms.is_some());

        let err = run_one(make_job(url_err_crlf, 3)).await;
        assert_eq!(err.status, "sse-error: call_upstream_timeout");
        assert_eq!(err.request_id, "chatcmpl-err");
        assert_eq!(err.worker, "http:mock");
        assert_eq!(err.tokens_seen, 2);
        assert_eq!(err.completion_tokens, 2);
        assert!(!err.completion_tokens_stated);
        assert!(err.ttft_ms.is_some() && err.itl_mean_ms.is_some());
    }

    #[tokio::test]
    async fn run_one_enforces_sse_limits_stops_reading_and_serves_next_row() {
        use tokio::io::AsyncWriteExt;

        const TAIL_BYTES: usize = 64 * 1024 * 1024;
        const TEST_TIMEOUT: Duration = Duration::from_secs(30);
        let tok = |id: &str, t: &str| {
            format!("data: {{\"id\":\"{id}\",\"system_fingerprint\":\"http:mock\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{t}\"}},\"finish_reason\":null}}]}}\n\n")
        };
        let usage = |id: &str, p: u32, c: u32, comp: Option<u32>| {
            let ct = comp.map_or(String::new(), |n| format!(",\"completion_tokens\":{n}"));
            format!("data: {{\"id\":\"{id}\",\"system_fingerprint\":\"http:mock\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{p}{ct},\"prompt_tokens_details\":{{\"cached_tokens\":{c}}}}}}}\n\n")
        };

        let over_line = format!(
            "{}{}{}data: {}\n\n",
            tok("chatcmpl-line", "hel"),
            tok("chatcmpl-line", "lo"),
            usage("chatcmpl-line", 20, 4, None),
            "x".repeat(MAX_SSE_EVENT_BYTES - 5),
        );
        let over_frame = format!(
            "{}{}{}{}\n",
            tok("chatcmpl-frame", "hel"),
            tok("chatcmpl-frame", "lo"),
            usage("chatcmpl-frame", 24, 8, None),
            format!("data: {}\n", "a".repeat(1023)).repeat(1025),
        );
        let (eh, et) = (
            "data: {\"id\":\"chatcmpl-exact\",\"system_fingerprint\":\"http:mock\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"",
            "\"},\"finish_reason\":null}]}",
        );
        let exact_line = format!(
            "{eh}{}{et}\n\n",
            "a".repeat(MAX_SSE_EVENT_BYTES - eh.len() - et.len())
        );
        let half = MAX_SSE_EVENT_BYTES / 2;
        let (f1h, f1t) = (
            "{\"id\":\"chatcmpl-exact\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"",
            "\"},",
        );
        let (f2h, f2t) = ("\"finish_reason\":\"stop\"}],\"pad\":\"", "\"}");
        let f1 = format!("{f1h}{}{f1t}", "b".repeat(half - 1 - f1h.len() - f1t.len()));
        let f2 = format!(
            "{f2h}{}{f2t}",
            "c".repeat(MAX_SSE_EVENT_BYTES - half - 1 - f2h.len() - f2t.len())
        );
        assert_eq!((f1.len() + 1) + (f2.len() + 1), MAX_SSE_EVENT_BYTES);
        let exact_body = format!(
            "{exact_line}data: {f1}\ndata: {f2}\n\n{}data: [DONE]\n\n",
            usage("chatcmpl-exact", 16, 4, Some(2))
        );
        let normal_body = format!(
            "{}{}{}data: [DONE]\n\n",
            tok("chatcmpl-next", "ok"),
            tok("chatcmpl-next", "!"),
            usage("chatcmpl-next", 12, 4, Some(2)),
        );
        let plans = vec![
            (over_line.into_bytes(), TAIL_BYTES),
            (over_frame.into_bytes(), TAIL_BYTES),
            (exact_body.into_bytes(), 0),
            (normal_body.into_bytes(), 0),
        ];

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let mut server: JoinSet<Vec<(usize, bool)>> = JoinSet::new();
        server.spawn(async move {
            let (mut outcomes, tail_chunk) =
                (Vec::with_capacity(plans.len()), vec![b'z'; 64 * 1024]);
            for (prefix, tail_total) in plans {
                let (mut sock, _) = listener.accept().await.expect("accept");
                read_http_request(&mut sock).await.expect("read req");
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    prefix.len() + tail_total
                );
                let (mut tail_written, mut stopped_early) = (0usize, false);
                if sock.write_all(head.as_bytes()).await.is_err()
                    || sock.write_all(&prefix).await.is_err()
                    || sock.flush().await.is_err()
                {
                    stopped_early = true;
                } else {
                    while tail_written < tail_total {
                        if sock.write_all(&tail_chunk).await.is_err() {
                            stopped_early = true;
                            break;
                        }
                        tail_written += tail_chunk.len();
                    }
                }
                let _ = sock.shutdown().await;
                outcomes.push((tail_written, stopped_early));
            }
            outcomes
        });

        let client = http_client_builder()
            .no_proxy()
            .pool_max_idle_per_host(4)
            .build()
            .expect("client");
        let url = format!("http://{addr}/v1/chat/completions");
        let run_row = |row_index: usize| {
            run_one(Job {
                client: client.clone(),
                url: url.clone(),
                model: "mock-model".to_string(),
                row_index,
                trace_row: row_index,
                row: TraceRow {
                    timestamp: 0,
                    input_length: 16,
                    output_length: 4,
                    hash_ids: vec![1],
                },
                body_prompt: "hello".to_string(),
                max_output: 4,
                sent_at_ms: 0.0,
                chat_template_kwargs: None,
            })
        };

        let rows = tokio::time::timeout(TEST_TIMEOUT, async {
            [
                run_row(0).await,
                run_row(1).await,
                run_row(2).await,
                run_row(3).await,
            ]
        })
        .await
        .expect("replay requests timed out");
        fn summary(r: &ReqResult) -> (&str, &str, &str, u32, u32, bool, u32, u32, bool) {
            (
                r.status.as_str(),
                r.request_id.as_str(),
                r.worker.as_str(),
                r.prompt_tokens,
                r.completion_tokens,
                r.completion_tokens_stated,
                r.cached_tokens,
                r.tokens_seen,
                r.ttft_ms.is_some() && r.itl_mean_ms.is_some(),
            )
        }
        let line_err = format!("stream-error: SSE line exceeded {MAX_SSE_EVENT_BYTES} bytes");
        let frame_err = format!("stream-error: SSE event exceeded {MAX_SSE_EVENT_BYTES} bytes");
        let want = [
            (
                line_err.as_str(),
                "chatcmpl-line",
                "http:mock",
                20,
                2,
                false,
                4,
                2,
                true,
            ),
            (
                frame_err.as_str(),
                "chatcmpl-frame",
                "http:mock",
                24,
                2,
                false,
                8,
                2,
                true,
            ),
            ("ok", "chatcmpl-exact", "http:mock", 16, 2, true, 4, 2, true),
            ("ok", "chatcmpl-next", "http:mock", 12, 2, true, 4, 2, true),
        ];
        for (got, expected) in rows.iter().zip(want) {
            assert_eq!(summary(got), expected);
        }
        let outcomes = tokio::time::timeout(TEST_TIMEOUT, server.join_next())
            .await
            .expect("server timed out")
            .expect("server outcome")
            .expect("server task");
        assert!(
            outcomes[0].1 && outcomes[0].0 < TAIL_BYTES,
            "line overflow: {:?}",
            outcomes[0]
        );
        assert!(
            outcomes[1].1 && outcomes[1].0 < TAIL_BYTES,
            "frame overflow: {:?}",
            outcomes[1]
        );
        assert_eq!((outcomes[2].1, outcomes[3].1), (false, false));
    }

    #[tokio::test]
    async fn replaying_against_a_realistic_http_mock_reads_usage_and_joins_admin_records() {
        let cfg = Arc::new(mock_worker::config::Config {
            realistic: true,
            output_tokens: 2,
            engine: mock_worker::engine::EngineParams {
                timing: mock_worker::engine::TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                ..mock_worker::engine::EngineParams::default()
            },
            ..mock_worker::config::Config::default()
        });
        let worker = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let admin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (worker_addr, admin_addr) = (worker.local_addr().unwrap(), admin.local_addr().unwrap());

        let (stop_tx, stop_rx) = watch::channel(false);
        let mut servers: JoinSet<()> = JoinSet::new();
        let (mut w_stop, mut a_stop) = (stop_rx.clone(), stop_rx);
        servers.spawn(mock_worker::http::serve_with_listener_until(
            Arc::clone(&cfg),
            worker,
            async move {
                let _ = w_stop.wait_for(|&done| done).await;
            },
        ));
        servers.spawn(mock_worker::admin::serve_with_listener_until(
            cfg,
            admin,
            async move {
                let _ = a_stop.wait_for(|&done| done).await;
            },
        ));

        let client = http_client_builder().no_proxy().build().expect("client");
        let url = format!("http://{worker_addr}/v1/chat/completions");
        let row = TraceRow {
            timestamp: 0,
            input_length: 32,
            output_length: 2,
            hash_ids: vec![1, 2],
        };
        let prompt = prompt_for(&row, 7, 16);
        let mut results = Vec::new();
        for row_index in 0..2 {
            results.push(
                run_one(Job {
                    client: client.clone(),
                    url: url.clone(),
                    model: "mock-model".to_string(),
                    row_index,
                    trace_row: row_index,
                    row: row.clone(),
                    body_prompt: prompt.clone(),
                    max_output: 2,
                    sent_at_ms: 0.0,
                    chat_template_kwargs: None,
                })
                .await,
            );
        }
        let by_id: HashMap<String, AdminRecord> =
            fetch_admin_records(&client, &format!("http://{admin_addr}"))
                .await
                .expect("admin records")
                .into_iter()
                .map(|r| (r.request_id.clone(), r))
                .collect();
        let _ = stop_tx.send(true);
        while let Some(joined) = servers.join_next().await {
            joined.expect("server stopped");
        }

        for (res, cached) in [(&results[0], 0u32), (&results[1], 16)] {
            assert_eq!(res.status, "ok");
            assert_eq!(
                (res.prompt_tokens, res.completion_tokens, res.cached_tokens),
                (32, 2, cached)
            );
            assert_eq!(by_id[&res.request_id].cached_tokens, cached);
        }
        assert_ne!(results[0].request_id, results[1].request_id);
        assert_ne!(results[0].request_id, "chatcmpl-mock");
    }
}

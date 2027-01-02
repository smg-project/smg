//! Mock gRPC worker: the scheduler service of one engine wire, chosen per process (`--grpc-wire`),
//! streaming back canned token ids to a gateway that sends token ids.

use std::{
    collections::{hash_map::RandomState, VecDeque},
    convert::Infallible,
    fmt::Write as _,
    fs::{self, File},
    future::{pending, ready, Future},
    hash::BuildHasher,
    io::{self, Cursor},
    path::{Path, PathBuf},
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::Duration,
};

use axum::{
    extract::FromRequestParts, http::request::Parts, middleware::from_extractor_with_state,
};
use bytes::Buf;
use futures::{stream, Stream, StreamExt};
use llm_tokenizer::factory::TOKENIZER_COMPAT_CHAT_TEMPLATE;
use sha2::{Digest, Sha256};
use smg_grpc_client::{common_proto as common, constraint_failed_status, INSTANCE_ID_METADATA_KEY};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{mpsc, watch},
    time::Instant,
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{
    metadata::AsciiMetadataValue, server::NamedService, service::InterceptorLayer,
    transport::Server, Request, Response, Status,
};
use tonic_health::pb::{
    health_check_response::ServingStatus,
    health_server::{Health, HealthServer},
    HealthCheckRequest, HealthCheckResponse,
};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipWriter};

use crate::{
    admin_ops::{AdminOps, Call, Media, ProfileOptions},
    bootstrap::{accept_and_close, bind, handed, serve_encode_bootstrap, EncodeRooms},
    config::{ApiKey, Config, Role, SchedulerWire},
    drain::{Counted, InFlight, WorkerInFlight},
    engine::{self, Engine, KvEventStream, LoadsLike, NewRequest},
    kv_zmq,
    overrides::{self, for_port, WorkerOverrides},
    replay::Capture,
    script::{self, Answer, MatchedStop},
    stated_load,
};

mod record;
mod sglang;
mod tokenspeed;
mod trtllm;
mod vllm;

struct RecordedModel {
    max_context_length: i32,
    max_req_input_len: i32,
    vocab_size: i32,
    supports_vision: bool,
    model_type: String,
    architectures: Vec<String>,
    eos_token_ids: Vec<i32>,
    pad_token_id: i32,
    bos_token_id: i32,
    default_sampling_params_json: String,
}

fn recorded_model() -> Option<RecordedModel> {
    vllm::recorded_model()
        .or_else(tokenspeed::recorded_model)
        .or_else(sglang::recorded_model)
}

fn own_tokenizer(cfg: &Config) -> bool {
    cfg.advertised_tokenizer_path.is_some()
        || (!cfg.tokenizer_path.is_empty() && cfg.tokenizer_path != cfg.model_id)
}

fn state_tokenizer(cfg: &Config, args: Option<&mut prost_types::Struct>, key: &str) {
    use prost_types::value::Kind;

    if !own_tokenizer(cfg) {
        return;
    }
    let Some(entry) = args.and_then(|args| args.fields.get_mut(key)) else {
        return;
    };
    entry.kind = Some(Kind::StringValue(
        cfg.advertised_tokenizer_path().to_string(),
    ));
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
            tracing::error!("grpc worker bind {host}:{port} failed: {e}");
            return;
        }
    };
    serve_with_listener_until(cfg, listener, shutdown).await;
}

pub async fn serve_with_listener(cfg: Arc<Config>, listener: TcpListener) {
    serve_with_listener_until(cfg, listener, pending()).await;
}

pub(crate) fn recorder_starts(cfg: &Config) -> Result<(), String> {
    match &cfg.replay.record_upstream {
        Some(upstream) => record::parts(cfg, upstream).map(drop),
        None => Ok(()),
    }
}

pub async fn serve_with_listener_until(
    cfg: Arc<Config>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    serve_on(cfg, listener, None, Subscriptions::Enabled, None, shutdown).await;
}

/// Serve a mock gRPC worker with an optional `smg.grpc.realtime.v1.RealtimeService` mounted on the
/// same listener. Pass `None` to emulate an older worker that predates the service.
pub async fn serve_with_realtime_until(
    cfg: Arc<Config>,
    listener: TcpListener,
    realtime: Option<crate::realtime::MockRealtimeService>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    serve_on(
        cfg,
        listener,
        None,
        Subscriptions::Enabled,
        realtime,
        shutdown,
    )
    .await;
}

pub async fn serve_polled_until(
    cfg: Arc<Config>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    serve_on(
        cfg,
        listener,
        None,
        Subscriptions::Unimplemented,
        None,
        shutdown,
    )
    .await;
}

pub async fn serve_with_listeners_until(
    cfg: Arc<Config>,
    listener: TcpListener,
    bootstrap: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    serve_on(
        cfg,
        listener,
        Some(bootstrap),
        Subscriptions::Enabled,
        None,
        shutdown,
    )
    .await;
}

#[derive(Clone, Copy)]
enum Subscriptions {
    Enabled,
    Unimplemented,
}

fn asks_for_key(
    key: Option<&ApiKey>,
    overrides: Arc<WorkerOverrides>,
) -> impl FnMut(Request<()>) -> Result<Request<()>, Status> + Clone {
    let asked = key.map(|key| format!("Bearer {}", key.0));
    move |request: Request<()>| {
        let Some(asked) = &asked else {
            return Ok(request);
        };
        let sent = request.metadata().get("authorization");
        if sent.is_some_and(|sent| sent.as_bytes() == asked.as_bytes()) {
            Ok(request)
        } else {
            overrides.note_key_refusal();
            Err(Status::unauthenticated("this worker asks for its API key"))
        }
    }
}

fn counted_call(scheduler: &str, path: &str) -> Option<Call> {
    let (service, method) = path.strip_prefix('/')?.split_once('/')?;
    if service == <HealthServer<MockHealth> as NamedService>::NAME {
        return matches!(method, "Check" | "Watch").then_some(Call::Health);
    }
    if service != scheduler {
        return None;
    }
    match method {
        "HealthCheck" => Some(Call::Health),
        "GetLoads" => Some(Call::GetLoads),
        "GetTokenizer" => Some(Call::GetTokenizer),
        "GetModelInfo" => Some(Call::GetModelInfo),
        "GetServerInfo" => Some(Call::GetServerInfo),
        "SubscribeKvEvents" => Some(Call::SubscribeKvEvents),
        _ => None,
    }
}

#[derive(Clone)]
struct CallCounter {
    ops: Arc<AdminOps>,
    scheduler: &'static str,
}

struct CountedCall;

impl FromRequestParts<CallCounter> for CountedCall {
    type Rejection = Infallible;

    fn from_request_parts(
        parts: &mut Parts,
        counter: &CallCounter,
    ) -> impl Future<Output = Result<Self, Infallible>> + Send {
        if let Some(call) = counted_call(counter.scheduler, parts.uri.path()) {
            counter.ops.record_call(call);
        }
        ready(Ok(Self))
    }
}

async fn bind_kv_ranks(cfg: &Config, worker: Option<u16>) -> Result<Vec<kv_zmq::Bound>, String> {
    let Some(worker) = worker else {
        if cfg.check_kv_zmq_ports(1)?.is_some() && cfg.realistic {
            return Err("kv-events ZMQ requires listener port >= --grpc-base-port".into());
        }
        return Ok(Vec::new());
    };
    let dp_size = cfg.grpc_dp_size.max(1);
    let mut bounds = Vec::with_capacity(usize::from(dp_size));
    for dp_rank in 0..u32::from(dp_size) {
        let kv_cfg = cfg.try_kv_zmq_for_grpc(u32::from(worker), dp_rank);
        match kv_zmq::bind_checked(&cfg.engine, kv_cfg).await {
            Ok(Some(bound)) => bounds.push(bound),
            Ok(None) => {}
            Err(err) => {
                kv_zmq::close_all(bounds).await;
                return Err(err);
            }
        }
    }
    Ok(bounds)
}

async fn serve_on(
    cfg: Arc<Config>,
    listener: TcpListener,
    bootstrap: Option<TcpListener>,
    subscriptions: Subscriptions,
    realtime: Option<crate::realtime::MockRealtimeService>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    let addr = listener.local_addr().ok();
    if let Some(upstream) = cfg.replay.record_upstream.clone() {
        // A recorder forwards every call to its upstream unchecked, so it
        // serves no worker that asks for a key: it does not start.
        if cfg.grpc_api_key.is_some() {
            tracing::error!("grpc worker {addr:?}: a recorder asks for no API key");
            return;
        }
        if let Some(Err(e)) = bootstrap.map(|bound| handed(bound, None)) {
            tracing::error!("grpc worker {addr:?} {e}");
            return;
        }
        return record::serve(&cfg, &upstream, listener, shutdown).await;
    }
    if cfg.engine.block_size == 0 {
        tracing::error!("grpc worker {addr:?}: --block-size must be at least 1");
        return;
    }
    let capture = match &cfg.replay.capture {
        Some(path) => match Capture::open(path) {
            Ok(capture) => Some(Arc::new(capture)),
            Err(e) => {
                tracing::error!(
                    "grpc worker {addr:?} cannot open capture file {}: {e}",
                    path.display()
                );
                return;
            }
        },
        None => None,
    };
    if let Err(e) = script::ensure_loaded(&cfg) {
        tracing::error!("grpc worker {addr:?} cannot load script: {e}");
        return;
    }
    let worker_index = addr.and_then(|a| a.port().checked_sub(cfg.grpc_base_port));
    // Bound before the worker joins the fleet and serves, as an engine's bootstrap server is up
    // when its health answers.
    let bootstrap_port = addr
        .map(|a| a.port())
        .and_then(|port| port.checked_sub(cfg.grpc_base_port))
        .and_then(|index| cfg.bootstrap_port_for(index));
    let bootstrap = match bootstrap {
        Some(bound) => handed(bound, bootstrap_port),
        None => bind(&cfg.host, bootstrap_port).await,
    };
    let bootstrap = match bootstrap {
        Ok(listener) => listener,
        Err(e) => {
            tracing::error!("grpc worker {addr:?} {e}");
            return;
        }
    };
    let kv_bounds = match bind_kv_ranks(&cfg, worker_index).await {
        Ok(kv) => kv,
        Err(e) => return tracing::error!("grpc worker {addr:?}: {e}"),
    };
    let name = format!("grpc:{}", addr.map(|a| a.port()).unwrap_or(0));
    let ops = AdminOps::register(&name);
    let registration = stated_load::register(&name, Rank::reported(&cfg));
    script::register(&name);
    let ranks = Rank::spawn_all(&cfg, &name);
    let kv_pairs = ranks
        .iter()
        .zip(kv_bounds)
        .map(|(r, kv)| (r.engine.clone(), kv));
    let kv_guard = kv_zmq::KvPublisherGuard::spawn(kv_pairs);
    let retire = Vec::from_iter(ranks.iter().map(|r| engine::Retire(Some(r.engine.clone()))));
    let max_message_bytes = cfg.grpc_max_message_bytes;
    // The stop must reach the streams with no end of their own (a KV-event subscription) before
    // graceful shutdown begins, which waits for every open stream.
    let (stop, stopped) = watch::channel(false);
    let shutdown = async move {
        shutdown.await;
        let _ = stop.send(true);
    };
    let overrides = overrides_at_start(&cfg, addr.map(|a| a.port()).unwrap_or(0));
    let key_check = asks_for_key(cfg.grpc_api_key.as_ref(), Arc::clone(&overrides));
    let wire = cfg.grpc_wire;
    let counter = CallCounter {
        ops: Arc::clone(&ops),
        scheduler: service_name(wire),
    };
    let health = MockHealth::new(
        Arc::clone(&overrides),
        stopped.clone(),
        health_service_names(wire, cfg.role),
    );
    let encode_rooms = (cfg.role == Some(Role::Encode) && wire == SchedulerWire::TokenSpeed)
        .then(|| Arc::new(EncodeRooms::new()));
    let bootstrap = bootstrap.map(|listener| {
        let rooms = encode_rooms.clone();
        let stopped = stopped.clone();
        async move {
            match rooms {
                Some(rooms) => serve_encode_bootstrap(listener, rooms, stopped).await,
                None => accept_and_close(listener, stopped).await,
            }
        }
    });
    let realtime = realtime.map(|service| service.with_shutdown(stopped.clone()));
    let service = MockScheduler {
        cfg,
        name,
        ranks,
        stated: registration.source(),
        subscriptions,
        scan_start: Arc::new(AtomicUsize::new(0)),
        capture,
        stopped,
        in_flight: WorkerInFlight::default(),
        overrides,
        bootstrap_port,
        encode_rooms,
        ops,
    };
    let server = async {
        // tonic drains on incoming EOF when graceful shutdown is enabled but retains the stream
        // while waiting for existing connections; drop the listener at EOF so the port closes
        // before that wait.
        let incoming = stream::unfold(
            Box::pin(connections(listener).take_until(shutdown)),
            |mut incoming| async move {
                incoming
                    .next()
                    .await
                    .map(|connection| (connection, incoming))
            },
        );
        // tonic's 4 MiB default would refuse the Generate of a long prompt, so the limit follows
        // the config; the window sizes follow the engine servicer, as hyper's defaults stall on
        // media requests.
        let mut builder = Server::builder()
            .initial_stream_window_size(Some(16 * 1024 * 1024))
            .initial_connection_window_size(Some(64 * 1024 * 1024))
            .max_frame_size(Some(1024 * 1024))
            .layer(from_extractor_with_state::<CountedCall, _>(counter))
            .layer(InterceptorLayer::new(key_check));
        let routes = match wire {
            SchedulerWire::TokenSpeed => {
                let encoder = (service.cfg.role == Some(Role::Encode)).then(|| {
                    tokenspeed::EncoderServer::new(service.clone())
                        .max_decoding_message_size(max_message_bytes)
                        .max_encoding_message_size(max_message_bytes)
                });
                builder
                    .add_service(
                        tokenspeed::Server::new(service)
                            .max_decoding_message_size(max_message_bytes)
                            .max_encoding_message_size(max_message_bytes),
                    )
                    .add_optional_service(encoder)
            }
            SchedulerWire::Vllm => builder.add_service(
                vllm::Server::new(service)
                    .max_decoding_message_size(max_message_bytes)
                    .max_encoding_message_size(max_message_bytes),
            ),
            SchedulerWire::Sglang => {
                let encoder = (service.cfg.role == Some(Role::Encode)).then(|| {
                    sglang::EncoderServer::new(service.clone())
                        .max_decoding_message_size(max_message_bytes)
                        .max_encoding_message_size(max_message_bytes)
                });
                builder
                    .add_service(
                        sglang::Server::new(service)
                            .max_decoding_message_size(max_message_bytes)
                            .max_encoding_message_size(max_message_bytes),
                    )
                    .add_optional_service(encoder)
            }
            SchedulerWire::Trtllm => builder.add_service(
                trtllm::Server::new(service)
                    .max_decoding_message_size(max_message_bytes)
                    .max_encoding_message_size(max_message_bytes),
            ),
        };
        if let Err(e) = routes
            .add_optional_service(realtime.map(crate::realtime::MockRealtimeService::into_server))
            .add_service(HealthServer::new(health))
            .serve_with_incoming_shutdown(incoming, pending())
            .await
        {
            tracing::error!("grpc worker {addr:?} stopped: {e}");
        }
    };
    let mut server = pin!(server);
    let sides = async {
        let bootstrap = async {
            match bootstrap {
                Some(bootstrap) => bootstrap.await,
                None => pending().await,
            }
        };
        bootstrap.await;
    };
    tokio::select! {
        () = &mut server => {}
        () = sides => server.await,
    }
    drop(retire);
    kv_guard.stop().await;
}

/// tonic ignores its own `tcp_nodelay` for a caller-provided incoming stream, and with Nagle on the
/// first token waits for the gateway's delayed ACK (~40 ms).
fn connections(listener: TcpListener) -> impl Stream<Item = io::Result<TcpStream>> {
    TcpListenerStream::new(listener).map(|conn| {
        if let Ok(stream) = &conn {
            if let Err(e) = stream.set_nodelay(true) {
                tracing::warn!("grpc worker: set_nodelay failed: {e}");
            }
        }
        conn
    })
}

#[derive(Clone)]
struct MockScheduler {
    cfg: Arc<Config>,
    name: String,
    ranks: Vec<Rank>,
    stated: Arc<stated_load::Source>,
    subscriptions: Subscriptions,
    scan_start: Arc<AtomicUsize>,
    capture: Option<Arc<Capture>>,
    stopped: watch::Receiver<bool>,
    in_flight: WorkerInFlight,
    ops: Arc<AdminOps>,
    overrides: Arc<WorkerOverrides>,
    bootstrap_port: Option<u16>,
    encode_rooms: Option<Arc<EncodeRooms>>,
}

#[derive(Clone)]
struct Rank {
    engine: Engine,
    prefill_pending: Arc<AtomicU64>,
    in_flight: Arc<AtomicUsize>,
}

impl Rank {
    fn reported(cfg: &Config) -> usize {
        if cfg.realistic {
            usize::from(cfg.grpc_dp_size.max(1))
        } else {
            1
        }
    }

    fn spawn_all(cfg: &Config, worker: &str) -> Vec<Rank> {
        if !cfg.realistic {
            return Vec::new();
        }
        let size = Self::reported(cfg);
        let engine = cfg.engine_for(worker);
        let ranks: Vec<Rank> = (0..size)
            .map(|rank| {
                let mut params = engine.clone();
                params.dp_rank = i32::try_from(rank).unwrap_or(i32::MAX);
                let name = if size > 1 {
                    format!("{worker}:r{rank}")
                } else {
                    worker.to_string()
                };
                Rank {
                    engine: Engine::spawn_named(params, name, false),
                    prefill_pending: Arc::new(AtomicU64::new(0)),
                    in_flight: Arc::new(AtomicUsize::new(0)),
                }
            })
            .collect();
        Engine::register_group(ranks.iter().map(|r| &r.engine));
        ranks
    }
}

struct Placed(Arc<AtomicUsize>);

impl Drop for Placed {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// `e2e_test/router/test_dp_routing.py` reads `dp_rank=<n>` or `dp_rank=None` off this line.
fn rank_line(request_id: &str, pin: Option<i32>, rank: usize) -> String {
    let pin = pin.map_or_else(|| "None".to_string(), |pin| pin.to_string());
    format!("request {request_id}: dp_rank={pin}, ran on rank {rank}")
}

impl MockScheduler {
    fn place(&self, pin: Option<i32>) -> Result<(usize, Placed), Status> {
        let count = self.ranks.len();
        let rank = match pin {
            Some(rank) => usize::try_from(rank)
                .ok()
                .filter(|rank| *rank < count)
                .ok_or_else(|| {
                    Status::invalid_argument(format!(
                        "data_parallel_rank {rank} out of range [0, {count})"
                    ))
                })?,
            None => {
                let start = self.scan_start.fetch_add(1, Ordering::Relaxed) % count.max(1);
                (0..count)
                    .map(|offset| (start + offset) % count)
                    .min_by_key(|&rank| self.ranks[rank].in_flight.load(Ordering::Relaxed))
                    .unwrap_or(0)
            }
        };
        Ok((rank, self.hold(rank)))
    }

    fn hold(&self, rank: usize) -> Placed {
        let in_flight = Arc::clone(&self.ranks[rank].in_flight);
        in_flight.fetch_add(1, Ordering::Relaxed);
        Placed(in_flight)
    }
}

pub(crate) struct GenerateInput {
    pub(crate) request_id: String,
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) rendered: String,
    pub(crate) choices: usize,
    pub(crate) max_new: Option<u32>,
    pub(crate) stream: bool,
    pub(crate) logprobs: Option<usize>,
    pub(crate) score_ids: Vec<u32>,
    pub(crate) named_logprobs: Option<i64>,
    pub(crate) named_score_ids: Vec<u32>,
    pub(crate) pin: Option<i32>,
    pub(crate) rendezvous: Rendezvous,
    pub(crate) encode_items: usize,
    pub(crate) media: Box<dyn FnOnce() -> Vec<MediaSpan> + Send>,
    pub(crate) asked: Option<serde_json::Value>,
    pub(crate) traceparent: Option<String>,
}

pub(crate) fn trace_context(metadata: &tonic::metadata::MetadataMap) -> Option<String> {
    metadata
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

const ASKED_IN_LOG: usize = 2048;

pub(crate) struct MediaSpan {
    pub(crate) identity: u64,
    pub(crate) offset: u32,
    pub(crate) length: u32,
    pub(crate) slot: Option<u32>,
}

pub(crate) fn media_identity(hash: &[u8]) -> u64 {
    hash.iter().fold(0xcbf2_9ce4_8422_2325, |digest, byte| {
        (digest ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn overrides_at_start(cfg: &Config, port: u16) -> Arc<WorkerOverrides> {
    let overrides = for_port(port);
    if let Some(vision) = cfg.supports_vision {
        overrides.patch_info(&serde_json::Map::from_iter([(
            "supports_vision".to_string(),
            serde_json::Value::Bool(vision),
        )]));
    }
    overrides
}

pub(crate) fn media_id(stated: &str, payload: &[u8]) -> String {
    match stated.len() {
        0 => format!("fold:{:016x}", script::fold_bytes(payload)),
        1..=200 => stated.to_string(),
        _ => format!("fold:{:016x}", script::fold_bytes(stated.as_bytes())),
    }
}

pub(crate) fn constraint(kind: &str, value: impl Into<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({ "kind": kind, "value": value.into() })
}

pub(crate) struct Shaping<'a> {
    pub(crate) min_p: f32,
    pub(crate) frequency_penalty: f32,
    pub(crate) presence_penalty: f32,
    pub(crate) repetition_penalty: f32,
    pub(crate) min_new_tokens: u32,
    pub(crate) ignore_eos: bool,
    pub(crate) no_stop_trim: bool,
    pub(crate) logit_bias: Vec<(String, f32)>,
    pub(crate) score_ids: &'a [u32],
}

impl Shaping<'_> {
    pub(crate) fn join(self, mut asked: serde_json::Value) -> serde_json::Value {
        use serde_json::json;
        let other_than = |alone: f32, value: f32| {
            (value != 0.0 && value != alone).then(|| crate::replay::f32_json(value))
        };
        let stated = [
            ("min_p", other_than(0.0, self.min_p)),
            ("frequency_penalty", other_than(0.0, self.frequency_penalty)),
            ("presence_penalty", other_than(0.0, self.presence_penalty)),
            (
                "repetition_penalty",
                other_than(1.0, self.repetition_penalty),
            ),
            (
                "min_new_tokens",
                (self.min_new_tokens > 0).then(|| json!(self.min_new_tokens)),
            ),
            ("ignore_eos", self.ignore_eos.then(|| json!(true))),
            ("no_stop_trim", self.no_stop_trim.then(|| json!(true))),
            (
                "logit_bias",
                (!self.logit_bias.is_empty()).then(|| {
                    let bias = self.logit_bias.iter();
                    bias.map(|(token, bias)| (token.clone(), crate::replay::f32_json(*bias)))
                        .collect::<serde_json::Map<String, serde_json::Value>>()
                        .into()
                }),
            ),
            (
                "token_ids_logprob",
                (!self.score_ids.is_empty()).then(|| json!(self.score_ids)),
            ),
        ];
        if let Some(asked) = asked.as_object_mut() {
            for (name, value) in stated {
                if let Some(value) = value {
                    asked.insert(name.to_string(), value);
                }
            }
        }
        asked
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rendezvous {
    #[default]
    None,
    Named {
        host: String,
        port: i32,
        room: i64,
    },
    Opaque,
}

pub(crate) fn check_placeholder_spans(
    prompt_ids: Option<&[u32]>,
    spans: impl IntoIterator<Item = (u32, u32)>,
    placeholder_token_id: Option<u32>,
    claimed: &mut Vec<(usize, usize)>,
    what: &str,
) -> Result<usize, Status> {
    let mut covered = 0usize;
    let mut any = false;
    for (offset, length) in spans {
        any = true;
        if length == 0 {
            return Err(Status::invalid_argument(format!(
                "mock-worker: {what} carries a placeholder of length 0 at offset {offset}"
            )));
        }
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = start.checked_add(usize::try_from(length).unwrap_or(usize::MAX));
        let end = if let Some(prompt_ids) = prompt_ids {
            let Some(end) = end.filter(|end| *end <= prompt_ids.len()) else {
                return Err(Status::invalid_argument(format!(
                    "mock-worker: {what}'s placeholder at offset {offset} of length {length} lies \
                     outside the prompt of {} tokens",
                    prompt_ids.len()
                )));
            };
            if let Some(id) = placeholder_token_id {
                if let Some(other) = prompt_ids[start..end].iter().find(|token| **token != id) {
                    return Err(Status::invalid_argument(format!(
                        "mock-worker: {what}'s placeholder at offset {offset} of length {length} \
                         covers token {other}, not its placeholder token {id}"
                    )));
                }
            }
            end
        } else {
            end.unwrap_or(usize::MAX)
        };
        if let Some(&(from, _)) = claimed.iter().find(|(from, to)| start < *to && *from < end) {
            return Err(Status::invalid_argument(format!(
                "mock-worker: {what}'s placeholder at offset {offset} of length {length} overlaps \
                 an earlier placeholder at token {}",
                start.max(from)
            )));
        }
        claimed.push((start, end));
        covered += end - start;
    }
    if !any {
        return Err(Status::invalid_argument(format!(
            "mock-worker: {what} carries no placeholders"
        )));
    }
    Ok(covered)
}

pub(crate) fn check_placeholder_tokens(
    prompt_ids: &[u32],
    id: u32,
    covered: usize,
) -> Result<(), Status> {
    let in_prompt = prompt_ids.iter().filter(|token| **token == id).count();
    if in_prompt != covered {
        return Err(Status::invalid_argument(format!(
            "mock-worker: the prompt holds {in_prompt} placeholder token(s) {id} and the media \
             items' spans cover {covered}"
        )));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct LogProbs {
    pub(crate) token_logprobs: Vec<f32>,
    pub(crate) token_ids: Vec<u32>,
    pub(crate) top: Vec<script::TopAlternatives>,
    pub(crate) scores: Vec<(u32, f32)>,
}

#[derive(Clone, Debug)]
pub(crate) struct Chunk {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) prompt_tokens: u32,
    pub(crate) completion_tokens: u32,
    pub(crate) cached_tokens: u32,
    pub(crate) logprobs: Option<LogProbs>,
    pub(crate) index: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Complete {
    pub(crate) output_ids: Vec<u32>,
    pub(crate) finish_reason: String,
    pub(crate) prompt_tokens: u32,
    pub(crate) completion_tokens: u32,
    pub(crate) cached_tokens: u32,
    pub(crate) logprobs: Option<LogProbs>,
    pub(crate) matched_stop: Option<MatchedStop>,
    pub(crate) index: u32,
}

#[derive(Clone, Debug)]
pub(crate) enum Frame {
    Chunk(Chunk),
    Complete(Complete),
}

pub(crate) type FrameStream = Pin<Box<dyn Stream<Item = Result<Frame, Status>> + Send>>;
pub(crate) type TokenizerStream =
    Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;

const TOKENIZER_CHUNK_SIZE: usize = 64 * 1024;
const TOKENIZER_FILES: [&str; 15] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "tiktoken.model",
    "tekken.json",
    "chat_template.json",
    "preprocessor_config.json",
    "image_preprocessing.json",
    "processor_config.json",
    "video_preprocessor_config.json",
];
const TOKENIZER_SUFFIXES: [&str; 3] = [".tiktoken", ".jinja", ".model"];

async fn recorded_tokenizer(cfg: &Config, call: &str) -> Result<Option<TokenizerStream>, Status> {
    if !own_tokenizer(cfg) {
        if let Some(fetch) = script::recorded_fetch(call) {
            return fetch.map(|recorded| Some(tokenizer_chunks(recorded)));
        }
    }
    match cfg.tokenizer_bundle.as_deref() {
        Some(dir) => bundle_tokenizer(dir.to_path_buf()).await.map(Some),
        None => Ok(None),
    }
}

async fn bundle_tokenizer(dir: PathBuf) -> Result<TokenizerStream, Status> {
    let (zip, sha256) = tokio::task::spawn_blocking(move || {
        zip_dir(&dir)
            .map_err(|e| Status::internal(format!("tokenizer bundle {}: {e}", dir.display())))
    })
    .await
    .map_err(|e| Status::internal(format!("tokenizer bundle task failed: {e}")))??;
    let mut chunks: Vec<_> = zip
        .chunks(TOKENIZER_CHUNK_SIZE)
        .map(|data| common::GetTokenizerChunk {
            data: data.to_vec(),
            sha256: String::new(),
        })
        .collect();
    if let Some(last) = chunks.last_mut() {
        last.sha256 = sha256;
    }
    Ok(Box::pin(stream::iter(chunks.into_iter().map(Ok))))
}

fn is_tokenizer_file(name: &str) -> bool {
    TOKENIZER_FILES.contains(&name)
        || TOKENIZER_SUFFIXES
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

fn zip_dir(dir: &Path) -> io::Result<(Vec<u8>, String)> {
    let mut files: Vec<(String, PathBuf)> = fs::read_dir(dir)?
        .filter_map(Result::ok)
        .filter(|e| e.path().is_file())
        .filter_map(|e| e.file_name().into_string().ok().map(|n| (n, e.path())))
        .filter(|(n, _)| is_tokenizer_file(n))
        .collect();
    let compat_template = dir.join(TOKENIZER_COMPAT_CHAT_TEMPLATE);
    if compat_template.is_file() {
        files.push((TOKENIZER_COMPAT_CHAT_TEMPLATE.to_string(), compat_template));
    }
    files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no tokenizer files found",
        ));
    }
    let options = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .unix_permissions(0o644);
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, path) in &files {
        writer.start_file(name, options).map_err(io::Error::other)?;
        io::copy(&mut File::open(path)?, &mut writer)?;
    }
    let zip = writer.finish().map_err(io::Error::other)?.into_inner();
    let sha256 = Sha256::digest(&zip)
        .iter()
        .fold(String::with_capacity(64), |mut hex, b| {
            let _ = write!(hex, "{b:02x}");
            hex
        });
    Ok((zip, sha256))
}

fn tokenizer_chunks(mut recorded: impl Buf + Send + 'static) -> TokenizerStream {
    use prost::Message as _;

    let chunks = std::iter::from_fn(move || {
        if !recorded.has_remaining() {
            return None;
        }
        let chunk = common::GetTokenizerChunk::decode_length_delimited(&mut recorded)
            .map_err(|e| Status::internal(format!("the recorded tokenizer: {e}")));
        if chunk.is_err() {
            recorded.advance(recorded.remaining());
        }
        Some(chunk)
    });
    Box::pin(stream::iter(chunks))
}

pub(crate) const KV_TRANSPORT: &str = "mooncake";

pub(super) fn embedding_of(input_ids: &[u32]) -> Vec<f32> {
    (0..8)
        .map(|i| input_ids.get(i).copied().unwrap_or(0) as f32 / 1024.0)
        .collect()
}

pub(crate) fn service_name(wire: SchedulerWire) -> &'static str {
    match wire {
        SchedulerWire::TokenSpeed => <tokenspeed::Server as NamedService>::NAME,
        SchedulerWire::Vllm => <vllm::Server as NamedService>::NAME,
        SchedulerWire::Sglang => <sglang::Server as NamedService>::NAME,
        SchedulerWire::Trtllm => <trtllm::Server as NamedService>::NAME,
    }
}

pub(crate) fn health_service_names(
    wire: SchedulerWire,
    role: Option<Role>,
) -> &'static [&'static str] {
    const TOKEN_SPEED: &[&str] = &["", <tokenspeed::Server as NamedService>::NAME];
    const TOKEN_SPEED_ENCODE: &[&str] = &["", <tokenspeed::EncoderServer as NamedService>::NAME];
    const VLLM: &[&str] = &["", <vllm::Server as NamedService>::NAME];
    const SGLANG: &[&str] = &["", <sglang::Server as NamedService>::NAME];
    const SGLANG_ENCODE: &[&str] = &[
        "",
        <sglang::Server as NamedService>::NAME,
        <sglang::EncoderServer as NamedService>::NAME,
    ];
    const TRTLLM: &[&str] = &["", <trtllm::Server as NamedService>::NAME];
    match (wire, role) {
        (SchedulerWire::TokenSpeed, Some(Role::Encode)) => TOKEN_SPEED_ENCODE,
        (SchedulerWire::TokenSpeed, _) => TOKEN_SPEED,
        (SchedulerWire::Vllm, _) => VLLM,
        (SchedulerWire::Sglang, Some(Role::Encode)) => SGLANG_ENCODE,
        (SchedulerWire::Sglang, _) => SGLANG,
        (SchedulerWire::Trtllm, _) => TRTLLM,
    }
}

pub(crate) fn encode_wait(ms_per_item: u64, references: usize) -> Duration {
    let references = u64::try_from(references).unwrap_or(u64::MAX);
    Duration::from_millis(ms_per_item.saturating_mul(references))
}

pub(crate) fn media_of(modality: common::Modality) -> Media {
    match modality {
        common::Modality::Video => Media::Video,
        common::Modality::Audio => Media::Audio,
        _ => Media::Image,
    }
}

impl MockScheduler {
    pub(crate) async fn admit_without_tokens(
        &self,
        request_id: &str,
        pin: Option<i32>,
    ) -> Result<(bool, Option<usize>), Status> {
        let mut finish_error = false;
        let mut admitted_on = None;
        if !self.ranks.is_empty() {
            let (rank, _placed) = self.place_logged(request_id, pin)?;
            admitted_on = Some(rank);
            finish_error = self.ranks[rank]
                .engine
                .admit_without_tokens()
                .await
                .map_err(injected_status)?;
        }
        if !self.cfg.gen_delay.is_zero() {
            tokio::time::sleep(self.cfg.gen_delay).await;
        }
        Ok((finish_error, admitted_on))
    }

    pub(crate) async fn encode_media(&self, rank: Option<usize>, taken: &[(Media, usize)]) {
        for &(media, references) in taken {
            self.ops.record_encoded(media, references);
        }
        let references = taken.iter().map(|&(_, references)| references).sum();
        self.hold_encode(rank, references).await;
    }

    async fn hold_encode(&self, rank: Option<usize>, references: usize) {
        let wait = encode_wait(self.cfg.encode_ms_per_item, references);
        if !wait.is_zero() {
            let _placed = rank.map(|rank| self.hold(rank));
            tokio::time::sleep(wait).await;
        }
    }

    fn place_logged(&self, request_id: &str, pin: Option<i32>) -> Result<(usize, Placed), Status> {
        let (rank, placed) = self.place(pin)?;
        if self.ranks.len() > 1 {
            let line = rank_line(request_id, pin, rank);
            tracing::info!("{line}");
        }
        Ok((rank, placed))
    }

    async fn prefill_on_engine(
        &self,
        mut input: GenerateInput,
        in_flight: InFlight,
    ) -> Result<Counted<Result<Frame, Status>>, Status> {
        let (rank, placed) = self.place_logged(&input.request_id, input.pin)?;
        let rank = &self.ranks[rank];
        let finish_error = rank
            .engine
            .admit_without_tokens()
            .await
            .map_err(injected_status)?;
        self.hold_encode(None, input.encode_items).await;
        let key_ids = key_by_media(
            self.cfg.grpc_wire == SchedulerWire::Vllm,
            (input.media)(),
            &mut input.prompt_ids,
        );
        let (share, from_engine) =
            submit_choice(rank, input.request_id, input.prompt_ids, key_ids, 0, 0);
        let frames = EngineStream::new(
            generate_stream(from_engine, share, false, None, 0),
            placed,
            rank.engine.clone(),
            1,
        );
        let stream = frames.map(move |item| {
            item.map(|frame| match frame {
                Frame::Complete(mut complete) => {
                    if finish_error {
                        complete.finish_reason = "error".to_string();
                    } else if complete.finish_reason == "length" {
                        complete.finish_reason = "stop".to_string();
                    }
                    Frame::Complete(complete)
                }
                chunk @ Frame::Chunk(_) => chunk,
            })
        });
        Ok(in_flight.until_done(stream))
    }

    fn check_rendezvous(&self, rendezvous: &Rendezvous) -> Result<(), Status> {
        let role = match self.cfg.role {
            Some(role @ (Role::Prefill | Role::Decode)) => role,
            Some(Role::Encode) | None => return Ok(()),
        };
        let wire = self.cfg.grpc_wire;
        let field = wire.rendezvous_field();
        match rendezvous {
            Rendezvous::None if role == Role::Prefill && !wire.prefill_takes_rendezvous() => Ok(()),
            Rendezvous::None => Err(Status::invalid_argument(format!(
                "mock-worker: a {} worker takes a disaggregated request with its {field}",
                role.as_str()
            ))),
            Rendezvous::Named { host, port, room } => {
                if host.is_empty() || *port <= 0 {
                    return Err(Status::invalid_argument(format!(
                        "mock-worker: {field} names no rendezvous (host {host:?}, port {port}, \
                         room {room})"
                    )));
                }
                match self.bootstrap_port {
                    Some(own) if role == Role::Prefill && i32::from(own) != *port => {
                        Err(Status::invalid_argument(format!(
                            "mock-worker: {field} names bootstrap port {port}, this prefill \
                             worker bound {own}"
                        )))
                    }
                    _ => Ok(()),
                }
            }
            Rendezvous::Opaque => Ok(()),
        }
    }

    pub(crate) async fn generate_frames(
        &self,
        input: GenerateInput,
    ) -> Result<Counted<Result<Frame, Status>>, Status> {
        self.receive(&input.request_id);
        self.generate_received(input).await
    }

    pub(crate) fn receive(&self, request_id: &str) {
        self.ops.file_receipt(self.cfg.role, request_id, None);
    }

    pub(crate) async fn generate_received(
        &self,
        mut input: GenerateInput,
    ) -> Result<Counted<Result<Frame, Status>>, Status> {
        self.ops.count_request();
        self.check_rendezvous(&input.rendezvous)?;
        let in_flight = InFlight::enter_on(&self.in_flight);

        if self.cfg.role == Some(Role::Prefill) {
            if self.cfg.prefill_engine && !self.ranks.is_empty() {
                return self.prefill_on_engine(input, in_flight).await;
            }
            let (finish_error, rank) = self
                .admit_without_tokens(&input.request_id, input.pin)
                .await?;
            self.hold_encode(rank, input.encode_items).await;
            let finish_reason = if finish_error { "error" } else { "stop" };
            let complete = Frame::Complete(Complete {
                output_ids: Vec::new(),
                finish_reason: finish_reason.to_string(),
                prompt_tokens: u32::try_from(input.prompt_ids.len()).unwrap_or(u32::MAX),
                completion_tokens: 0,
                cached_tokens: 0,
                logprobs: None,
                matched_stop: None,
                index: 0,
            });
            return Ok(in_flight.until_done(stream::iter([Ok(complete)])));
        }

        let ask = input.asked.as_ref().map(script::ask_fold);
        let scripted = script::take_ids_kept(
            &self.cfg,
            &self.name,
            &input.prompt_ids,
            &input.rendered,
            input.choices,
            ask,
            Some(&|| script::Asked {
                request_id: input.request_id.clone(),
                prompt_ids: input.prompt_ids.clone(),
                choices: input.choices,
                max_new: input.max_new,
                stream: input.stream,
                logprobs: input.named_logprobs,
                score_ids: input.named_score_ids.clone(),
                traceparent: input.traceparent.clone(),
            }),
        )
        .map_err(Status::failed_precondition)?;
        if let Some(answers) = scripted {
            let answers: Vec<Answer> = answers
                .into_iter()
                .map(|answer| answer.cut_to(input.max_new).counted_on(self.cfg.grpc_wire))
                .collect();
            for rank in &self.ranks {
                rank.engine.until_resumed().await;
            }
            let stall = Answer::stall_of(&answers);
            if !stall.is_zero() {
                tokio::time::sleep(stall).await;
            }
            if let Some(refusal) = answers.iter().find_map(|answer| answer.status.as_ref()) {
                let delivers = |answer: &Answer| {
                    !answer.left_open() || (input.stream && !answer.chunk_frames().is_empty())
                };
                if !answers.iter().any(delivers) {
                    return Err(refusal.status());
                }
            }
            let stream = scripted_stream(
                answers,
                input.prompt_ids.len(),
                input.stream,
                input.logprobs,
                input.score_ids,
            );
            return Ok(in_flight.until_done(stream));
        }
        if let Some((why, otherwise)) =
            ask.and_then(|ask| script::not_recorded(&input.prompt_ids, ask))
        {
            match input.asked.filter(|_| otherwise) {
                Some(asked) => {
                    let asked = asked.to_string();
                    let (shown, rest) = asked.split_at(asked.floor_char_boundary(ASKED_IN_LOG));
                    let more = match rest.len() {
                        0 => String::new(),
                        bytes => format!(" (and {bytes} bytes more)"),
                    };
                    tracing::error!("{}: {why}; this request asked {shown}{more}", self.name);
                }
                None => tracing::error!("{}: {why}", self.name),
            }
            return Err(Status::internal(why));
        }

        if !self.ranks.is_empty() {
            if input.choices > 128 {
                return Err(Status::invalid_argument(format!(
                    "n {} is above the gateway's bound of 128 choices",
                    input.choices
                )));
            }
            let (rank, placed) = self.place_logged(&input.request_id, input.pin)?;
            let rank = &self.ranks[rank];
            let engine = &rank.engine;
            let injected = engine.inject();
            if let Some(fault) = &injected {
                if !fault.stall.is_zero() {
                    tokio::time::sleep(fault.stall).await;
                }
                if fault.status != 0 && fault.after_tokens.is_none() {
                    engine.record_failure();
                    return Err(injected_status(fault.status));
                }
            }
            let cut = injected.and_then(|fault| {
                let end = if fault.finish_error {
                    CutEnd::EngineError
                } else {
                    CutEnd::Status(injected_status(fault.status))
                };
                fault
                    .after_tokens
                    .map(|after| (after, end, engine.cut_counter()))
            });
            // Omitted limit falls back to the worker default, matching the HTTP path;
            // `unwrap_or(0)` would make unbounded requests generate nothing.
            let max_new = input.max_new.unwrap_or(self.cfg.output_tokens);
            let choices = u32::try_from(input.choices.max(1)).unwrap_or(128);
            let mut relays = Vec::with_capacity(if choices > 1 { choices as usize } else { 0 });
            let mut current = None;
            let mut streams = VecDeque::with_capacity(choices as usize - 1);
            engine.admit().await;
            let mut key_ids = key_by_media(
                self.cfg.grpc_wire == SchedulerWire::Vllm,
                (input.media)(),
                &mut input.prompt_ids,
            );
            for index in 0..choices {
                let (request_id, prompt_ids, keys) = if index + 1 == choices {
                    (
                        std::mem::take(&mut input.request_id),
                        std::mem::take(&mut input.prompt_ids),
                        key_ids.take(),
                    )
                } else {
                    (
                        input.request_id.clone(),
                        input.prompt_ids.clone(),
                        key_ids.clone(),
                    )
                };
                let (share, from_engine) =
                    submit_choice(rank, request_id, prompt_ids, keys, max_new, index);
                let frames = choice_stream(
                    from_engine,
                    share,
                    choices,
                    &mut relays,
                    input.stream,
                    cut.clone(),
                    index,
                );
                if index == 0 {
                    current = Some(frames);
                } else {
                    streams.push_back(frames);
                }
            }
            let stream = EngineStream::new(
                FanOut {
                    relays,
                    streams,
                    current,
                },
                placed,
                rank.engine.clone(),
                choices,
            );
            return Ok(in_flight.until_done(stream));
        }

        if !self.cfg.gen_delay.is_zero() {
            tokio::time::sleep(self.cfg.gen_delay).await;
        }
        let ids: Vec<u32> = (0..self.cfg.output_tokens)
            .map(|i| {
                self.cfg
                    .engine
                    .output_prefix
                    .get(i as usize)
                    .copied()
                    .unwrap_or(100 + i)
            })
            .collect();
        let complete = Frame::Complete(Complete {
            output_ids: ids.clone(),
            finish_reason: "stop".to_string(),
            prompt_tokens: 1,
            completion_tokens: self.cfg.output_tokens,
            cached_tokens: 0,
            logprobs: None,
            matched_stop: None,
            index: 0,
        });
        let frames = ids
            .into_iter()
            .map(|id| {
                Frame::Chunk(Chunk {
                    token_ids: vec![id],
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    cached_tokens: 0,
                    logprobs: None,
                    index: 0,
                })
            })
            .chain(std::iter::once(complete))
            .map(Ok);
        Ok(in_flight.until_done(stream::iter(frames)))
    }

    pub(crate) fn flush_cache_response(&self) -> common::FlushCacheResponse {
        let message = self.ops.flush(self.ranks.iter().map(|rank| &rank.engine));
        common::FlushCacheResponse {
            success: true,
            message,
        }
    }

    pub(crate) fn start_profile_response(
        &self,
        request: common::StartProfileRequest,
    ) -> common::ProfileResponse {
        let options = ProfileOptions {
            output_dir: request.output_dir,
            start_step: request.start_step,
            num_steps: request.num_steps,
            activities: request.activities,
            with_stack: request.with_stack,
            record_shapes: request.record_shapes,
            profile_by_stage: request.profile_by_stage,
        };
        profile_response(self.ops.start_profile(options))
    }

    pub(crate) fn stop_profile_response(&self) -> common::ProfileResponse {
        profile_response(self.ops.stop_profile())
    }

    pub(crate) fn health(&self) -> (bool, &'static str) {
        let serving = self.overrides.serving();
        (serving, if serving { "ok" } else { "not serving" })
    }

    pub(crate) fn abort_everywhere(&self, request_id: &str) {
        self.ops.record_abort(request_id);
        for rank in &self.ranks {
            rank.engine.abort(request_id.to_string());
        }
    }

    pub(crate) fn dp_size(&self) -> usize {
        self.ranks.len().max(1)
    }

    pub(crate) fn port(&self) -> u16 {
        self.name
            .rsplit(':')
            .next()
            .and_then(|port| port.parse().ok())
            .unwrap_or(0)
    }

    pub(crate) fn server_args(&self) -> Option<prost_types::Struct> {
        let string = |value: String| prost_types::Value {
            kind: Some(prost_types::value::Kind::StringValue(value)),
        };
        let mut fields: std::collections::BTreeMap<String, prost_types::Value> = self
            .cfg
            .server_args
            .iter()
            .map(|(k, v)| (k.clone(), string(v.clone())))
            .collect();
        if self.ranks.len() > 1 {
            fields.insert("dp_size".to_string(), string(self.ranks.len().to_string()));
        }
        if let Some(role) = self.cfg.role {
            fields.insert(
                "disaggregation_mode".to_string(),
                string(role.as_str().to_string()),
            );
            fields.insert(
                "disaggregation_transfer_backend".to_string(),
                string(KV_TRANSPORT.to_string()),
            );
            if let Some(port) = self.bootstrap_port {
                fields.insert(
                    "disaggregation_bootstrap_port".to_string(),
                    prost_types::Value {
                        kind: Some(prost_types::value::Kind::NumberValue(f64::from(port))),
                    },
                );
            }
        }
        if let Some(protocol) = &self.cfg.pairing_protocol {
            fields.insert("pairing_protocol".to_string(), string(protocol.clone()));
        }
        fields.extend(overrides::server_args(&self.overrides.info()).fields);
        (!fields.is_empty()).then_some(prost_types::Struct { fields })
    }

    pub(crate) fn load_values(&self, dp_rank: impl std::fmt::Display) -> Vec<common::NamedValue> {
        self.cfg.load_values(&self.name, dp_rank)
    }

    pub(crate) fn load_rows(
        &self,
        wanted: Option<i32>,
    ) -> Result<Vec<(i32, engine::LoadSnapshot, stated_load::Fields)>, Status> {
        self.overrides.note_loads_poll();
        let asked = |rank: i32| wanted.is_none_or(|wanted| wanted == rank);
        let mut refused = None;
        let mut rows = Vec::new();
        let stated = self.stated.current();
        for index in 0..self.dp_size() {
            let dp_rank = i32::try_from(index).unwrap_or(i32::MAX);
            if !asked(dp_rank) {
                continue;
            }
            let mut load = if let Some(rank) = self.ranks.get(index) {
                if let Some(status) = rank.engine.load_refused() {
                    refused.get_or_insert(status);
                    continue;
                }
                rank.engine.load().as_reported_by(self.cfg.loads_like)
            } else {
                engine::LoadSnapshot::canned(self.in_flight.get())
            };
            let fields = stated.overlay(index, &mut load, || self.load_values(index));
            rows.push((dp_rank, load, fields));
        }
        match refused {
            Some(status) if rows.is_empty() => {
                Err(Status::new(injected_status(status).code(), "injected"))
            }
            _ => Ok(rows),
        }
    }

    pub(super) fn load_rank_count(&self, wanted: Option<i32>, rows: usize) -> (i32, bool) {
        if wanted.is_some() {
            (i32::try_from(rows).unwrap_or(i32::MAX), rows == 1)
        } else {
            let width = self.dp_size();
            (i32::try_from(width).unwrap_or(i32::MAX), rows == width)
        }
    }
    pub(crate) fn kv_events(
        &self,
        request: common::SubscribeKvEventsRequest,
    ) -> Result<KvEventStream, Status> {
        if matches!(self.subscriptions, Subscriptions::Unimplemented) {
            return Err(Status::unimplemented("SubscribeKvEvents"));
        }
        let batches = if request.loads_only {
            let sources = (0..self.dp_size())
                .map(|index| RankLoadSource::of(self, index))
                .collect();
            let records = load_records_only(sources);
            self.ranks
                .iter()
                .fold(records, |records, rank| rank.engine.until_cut(records))
        } else {
            self.cache_events(request)?
        };
        let mut stopped = self.stopped.clone();
        Ok(Box::pin(batches.take_until(async move {
            let _ = stopped.wait_for(|stop| *stop).await;
        })))
    }

    fn cache_events(
        &self,
        request: common::SubscribeKvEventsRequest,
    ) -> Result<KvEventStream, Status> {
        let ranks: Vec<_> = self
            .ranks
            .iter()
            .enumerate()
            .filter(|(_, rank)| self.cfg.grpc_kv_events && rank.engine.kv_enabled())
            .collect();
        if ranks.is_empty() {
            // Unimplemented, on which the gateway's KvEventMonitor gives up
            // cleanly instead of keeping an idle per-worker task.
            return Err(Status::unimplemented(
                "mock-worker (KV events require --engine realistic with --prefix-cache true \
                 and --grpc-kv-events true)",
            ));
        }
        if ranks.len() > 1 && request.start_sequence_number != 0 {
            // One cursor names one rank's sequence; resuming every rank at it would silently skip
            // the other ranks' batches below it, so the relay refuses it and the gateway
            // resubscribes from zero.
            return Err(Status::out_of_range(format!(
                "mock-worker: {} ranks and a cursor names one rank's sequence; \
                 resubscribe from zero",
                ranks.len()
            )));
        }
        let sources = ranks
            .iter()
            .map(|&(index, _)| RankLoadSource::of(self, index))
            .collect();
        let req = request.publisher_incarnation;
        let subs: Vec<_> = ranks
            .into_iter()
            .map(|(_, r)| r.engine.subscribe_kv_checked(request.start_sequence_number))
            .collect();
        if req != 0
            && (!subs.iter().any(|(_, inc, _)| *inc == req)
                || (subs.len() > 1 && subs.iter().any(|(_, inc, u)| *inc != req && *u)))
        {
            let msg = format!("mock-worker: incarnation {req} stale; resubscribe from zero");
            return Err(Status::out_of_range(msg));
        }
        let streams = subs.into_iter().map(|(stream, _, _)| stream);
        Ok(with_load_records(
            sources,
            request.load_records_before_first_batch,
            request.start_sequence_number,
            Box::pin(stream::select_all(streams)),
        ))
    }
}

#[cfg(test)]
impl MockScheduler {
    pub(super) fn for_tests(cfg: Config, port: u16) -> (Self, watch::Sender<bool>) {
        let cfg = Arc::new(cfg);
        let name = format!("grpc:{port}");
        script::register(&name);
        let (stop, stopped) = watch::channel(false);
        let service = MockScheduler {
            ranks: Rank::spawn_all(&cfg, &name),
            stated: Arc::default(),
            subscriptions: Subscriptions::Enabled,
            scan_start: Arc::new(AtomicUsize::new(0)),
            capture: None,
            stopped,
            in_flight: WorkerInFlight::default(),
            overrides: overrides_at_start(&cfg, port),
            bootstrap_port: cfg.bootstrap_base_port,
            encode_rooms: None,
            ops: AdminOps::register(&name),
            name,
            cfg,
        };
        (service, stop)
    }
}

const HEALTH_WATCH_INTERVAL: Duration = Duration::from_millis(250);

type HealthWatchStream = Pin<Box<dyn Stream<Item = Result<HealthCheckResponse, Status>> + Send>>;

#[derive(Clone)]
struct MockHealth {
    overrides: Arc<WorkerOverrides>,
    stopped: watch::Receiver<bool>,
    services: &'static [&'static str],
    instance_id: Option<AsciiMetadataValue>,
}

impl MockHealth {
    fn new(
        overrides: Arc<WorkerOverrides>,
        stopped: watch::Receiver<bool>,
        services: &'static [&'static str],
    ) -> Self {
        let hash = RandomState::new();
        let id = format!("{:016x}{:016x}", hash.hash_one(0u64), hash.hash_one(1u64));
        Self {
            overrides,
            stopped,
            services,
            instance_id: AsciiMetadataValue::try_from(id).ok(),
        }
    }

    fn status(&self, service: &str) -> ServingStatus {
        if !self.services.contains(&service) {
            ServingStatus::ServiceUnknown
        } else if self.overrides.serving() {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        }
    }

    fn attach_instance_id<T>(&self, response: &mut Response<T>) {
        if let Some(instance_id) = &self.instance_id {
            response
                .metadata_mut()
                .insert(INSTANCE_ID_METADATA_KEY, instance_id.clone());
        }
    }
}

#[tonic::async_trait]
impl Health for MockHealth {
    type WatchStream = HealthWatchStream;

    async fn check(
        &self,
        request: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        let service = request.into_inner().service;
        match self.status(&service) {
            ServingStatus::ServiceUnknown => {
                Err(Status::not_found(format!("unknown service {service:?}")))
            }
            status => {
                let mut response = Response::new(HealthCheckResponse {
                    status: status as i32,
                });
                self.attach_instance_id(&mut response);
                Ok(response)
            }
        }
    }

    async fn watch(
        &self,
        request: Request<HealthCheckRequest>,
    ) -> Result<Response<Self::WatchStream>, Status> {
        let service = request.into_inner().service;
        let known = self.status(&service) != ServingStatus::ServiceUnknown;
        let stream = stream::unfold(
            (self.clone(), service, None, self.stopped.clone(), false),
            move |(health, service, last, mut stopped, ended)| async move {
                if ended {
                    return None;
                }
                loop {
                    let status = health.status(&service) as i32;
                    if last != Some(status) {
                        return Some((
                            Ok(HealthCheckResponse { status }),
                            (health, service, Some(status), stopped, false),
                        ));
                    }
                    let stopping = tokio::select! {
                        () = tokio::time::sleep(HEALTH_WATCH_INTERVAL) => false,
                        _ = stopped.wait_for(|stop| *stop) => true,
                    };
                    if stopping {
                        let not_serving = ServingStatus::NotServing as i32;
                        if known && last != Some(not_serving) {
                            return Some((
                                Ok(HealthCheckResponse {
                                    status: not_serving,
                                }),
                                (health, service, Some(not_serving), stopped, true),
                            ));
                        }
                        return None;
                    }
                }
            },
        );
        let mut response = Response::new(Box::pin(stream) as Self::WatchStream);
        self.attach_instance_id(&mut response);
        Ok(response)
    }
}

fn injected_status(status: u16) -> Status {
    const MESSAGE: &str = "injected";
    match status {
        400 => Status::invalid_argument(MESSAGE),
        401 => Status::unauthenticated(MESSAGE),
        403 => Status::permission_denied(MESSAGE),
        404 => Status::not_found(MESSAGE),
        408 | 504 => Status::deadline_exceeded(MESSAGE),
        409 => Status::aborted(MESSAGE),
        422 => constraint_failed_status(MESSAGE),
        429 => Status::resource_exhausted(MESSAGE),
        // The call the worker's side ended: what a connection that closed
        // under it produces at the gateway.
        499 => Status::cancelled(MESSAGE),
        501 => Status::unimplemented(MESSAGE),
        502 | 503 => Status::unavailable(MESSAGE),
        other if (400..=499).contains(&other) => Status::invalid_argument(MESSAGE),
        _ => Status::internal(MESSAGE),
    }
}

#[derive(Clone, Debug)]
enum CutEnd {
    Status(Status),
    EngineError,
}

struct Generating {
    /// Declared ahead of `rx`: fields drop in order, so a dropped stream settles its share before
    /// the engine sees its channel close.
    share: PrefillShare,
    rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    output_ids: Vec<u32>,
    stream_chunks: bool,
    cut: Option<(u32, CutEnd, Arc<AtomicU64>)>,
    index: u32,
    ended: bool,
}

struct ChoiceRelay {
    share: PrefillShare,
    from_engine: Option<mpsc::UnboundedReceiver<engine::GenEvent>>,
    to_frames: Option<mpsc::UnboundedSender<engine::GenEvent>>,
}

struct PrefillShare(Option<(Arc<AtomicU64>, u64)>);

impl PrefillShare {
    fn settle(&mut self) {
        if let Some((counter, tokens)) = self.0.take() {
            counter.fetch_sub(tokens, Ordering::Relaxed);
        }
    }
}

impl Drop for PrefillShare {
    fn drop(&mut self) {
        self.settle();
    }
}

impl ChoiceRelay {
    fn pump(&mut self, cx: &mut Context<'_>) {
        loop {
            let polled = match self.from_engine.as_mut() {
                Some(from_engine) => from_engine.poll_recv(cx),
                None => return,
            };
            match polled {
                Poll::Ready(Some(event)) => {
                    if matches!(event, engine::GenEvent::Token { .. }) {
                        self.share.settle();
                    }
                    if let Some(to_frames) = &self.to_frames {
                        let _ = to_frames.send(event);
                    }
                }
                Poll::Ready(None) => {
                    self.share.settle();
                    self.from_engine = None;
                    self.to_frames = None;
                    return;
                }
                Poll::Pending => return,
            }
        }
    }
}

struct ReapGuard(Option<Engine>);

impl Drop for ReapGuard {
    fn drop(&mut self) {
        if let Some(engine) = self.0.take() {
            engine.reap_closed();
        }
    }
}

/// Drops fields in order: `inner` closes receivers and settles `PrefillShare`, `_placed` clears
/// `rank.in_flight`, and `reap` wakes the engine last.
struct LiveStream<S> {
    inner: S,
    _placed: Placed,
    reap: ReapGuard,
}

struct EngineStream<S> {
    live: Option<LiveStream<S>>,
    choices_left: u32,
}

impl<S> EngineStream<S> {
    fn new(inner: S, placed: Placed, engine: Engine, choices: u32) -> Self {
        let live = LiveStream {
            inner,
            _placed: placed,
            reap: ReapGuard(Some(engine)),
        };
        Self {
            live: Some(live),
            choices_left: choices,
        }
    }
}

/// Matches `engine_zmq_client::Error::EngineCoreDead` as surfaced by SMG's Rust gRPC servicer.
const ENGINE_DEAD_MESSAGE: &str = "engine core reported fatal failure";

impl<S: Stream<Item = Result<Frame, Status>> + Unpin> Stream for EngineStream<S> {
    type Item = Result<Frame, Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        let Some(live) = this.live.as_mut() else {
            return Poll::Ready(None);
        };
        match live.inner.poll_next_unpin(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(None) => {
                this.live = None;
                if this.choices_left > 0 {
                    Poll::Ready(Some(Err(Status::unavailable(ENGINE_DEAD_MESSAGE))))
                } else {
                    Poll::Ready(None)
                }
            }
            Poll::Ready(Some(item)) => {
                match &item {
                    Err(_) => this.live = None,
                    Ok(Frame::Complete(c)) if c.finish_reason == "error" => this.live = None,
                    Ok(Frame::Complete(_)) => {
                        this.choices_left = this.choices_left.saturating_sub(1);
                        if this.choices_left == 0 {
                            live.reap.0 = None;
                        }
                    }
                    Ok(Frame::Chunk(_)) => {}
                }
                Poll::Ready(Some(item))
            }
        }
    }
}

struct FanOut {
    relays: Vec<ChoiceRelay>,
    streams: VecDeque<Generating>,
    current: Option<Generating>,
}

impl Stream for FanOut {
    type Item = <FrameStream as Stream>::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        for relay in &mut this.relays {
            if relay.share.0.is_some() {
                relay.pump(cx);
            }
        }
        loop {
            if this.current.is_none() {
                this.current = this.streams.pop_front();
            }
            let reading = this.relays.len().saturating_sub(this.streams.len() + 1);
            if let Some(relay) = this.relays.get_mut(reading) {
                relay.pump(cx);
            }
            let Some(current) = this.current.as_mut() else {
                return Poll::Ready(None);
            };
            match current.poll_next_unpin(cx) {
                Poll::Ready(Some(item)) => return Poll::Ready(Some(item)),
                Poll::Ready(None) => this.current = None,
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

fn choice_stream(
    from_engine: mpsc::UnboundedReceiver<engine::GenEvent>,
    share: PrefillShare,
    choices: u32,
    relays: &mut Vec<ChoiceRelay>,
    stream_chunks: bool,
    cut: Option<(u32, CutEnd, Arc<AtomicU64>)>,
    index: u32,
) -> Generating {
    if choices == 1 {
        return generate_stream(from_engine, share, stream_chunks, cut, index);
    }
    let (to_frames, frames) = mpsc::unbounded_channel();
    relays.push(ChoiceRelay {
        share,
        from_engine: Some(from_engine),
        to_frames: Some(to_frames),
    });
    generate_stream(frames, PrefillShare(None), stream_chunks, cut, index)
}

fn generate_stream(
    rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    share: PrefillShare,
    stream_chunks: bool,
    cut: Option<(u32, CutEnd, Arc<AtomicU64>)>,
    index: u32,
) -> Generating {
    Generating {
        rx,
        share,
        output_ids: Vec::new(),
        stream_chunks,
        cut,
        index,
        ended: false,
    }
}

impl Stream for Generating {
    type Item = Result<Frame, Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let st = &mut *self;
        if st.ended {
            return Poll::Ready(None);
        }
        loop {
            match std::task::ready!(st.rx.poll_recv(cx)) {
                Some(engine::GenEvent::Token {
                    token_id,
                    prompt_tokens,
                    cached_tokens,
                    ..
                }) => {
                    st.share.settle();
                    st.output_ids.push(token_id);
                    if let Some((after, end, cut_total)) = &st.cut {
                        if st.output_ids.len() > *after as usize {
                            let item = match end {
                                CutEnd::Status(status) => Err(status.clone()),
                                CutEnd::EngineError => {
                                    st.output_ids.truncate(*after as usize);
                                    Ok(Frame::Complete(Complete {
                                        output_ids: std::mem::take(&mut st.output_ids),
                                        finish_reason: "error".to_string(),
                                        prompt_tokens,
                                        completion_tokens: *after,
                                        cached_tokens,
                                        logprobs: None,
                                        matched_stop: None,
                                        index: st.index,
                                    }))
                                }
                            };
                            cut_total.fetch_add(1, Ordering::Relaxed);
                            st.ended = true;
                            return Poll::Ready(Some(item));
                        }
                    }
                    if st.stream_chunks {
                        let chunk = Frame::Chunk(Chunk {
                            token_ids: vec![token_id],
                            prompt_tokens,
                            completion_tokens: st.output_ids.len() as u32,
                            cached_tokens,
                            logprobs: None,
                            index: st.index,
                        });
                        return Poll::Ready(Some(Ok(chunk)));
                    }
                }
                Some(engine::GenEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    ..
                }) => {
                    st.share.settle();
                    let complete = Frame::Complete(Complete {
                        output_ids: std::mem::take(&mut st.output_ids),
                        finish_reason: finish_reason.to_string(),
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        logprobs: None,
                        matched_stop: None,
                        index: st.index,
                    });
                    return Poll::Ready(Some(Ok(complete)));
                }
                None => return Poll::Ready(None),
            }
        }
    }
}

fn key_by_media(
    vllm: bool,
    mut media: Vec<MediaSpan>,
    prompt_ids: &mut Vec<u32>,
) -> Option<Vec<u32>> {
    media.sort_by_key(|span| span.offset);
    let mut key_ids = None;
    if !media.is_empty() {
        let ids = if vllm {
            key_ids.insert(prompt_ids.clone())
        } else {
            prompt_ids
        };
        let mut open = std::collections::BTreeMap::<Option<u32>, VecDeque<usize>>::new();
        let mut next = 0;
        for (at, id) in ids.iter_mut().enumerate() {
            while media
                .get(next)
                .is_some_and(|span| span.offset as usize <= at)
            {
                open.entry(media[next].slot).or_default().push_back(next);
                next += 1;
            }
            let mut first = |slot: Option<u32>| {
                let row = open.get_mut(&slot)?;
                while row.front().is_some_and(|&span| {
                    let span = &media[span];
                    (span.offset as usize).saturating_add(span.length as usize) <= at
                }) {
                    row.pop_front();
                }
                row.front().copied()
            };
            let (any, own) = (first(None), first(Some(*id)));
            if let Some(span) = any.into_iter().chain(own).min() {
                *id = (media[span].identity % (1 << 30)) as u32;
            }
        }
    }
    key_ids
}

fn submit_choice(
    rank: &Rank,
    request_id: String,
    prompt_ids: Vec<u32>,
    key_ids: Option<Vec<u32>>,
    max_new: u32,
    choice: u32,
) -> (PrefillShare, mpsc::UnboundedReceiver<engine::GenEvent>) {
    let prompt_tokens = prompt_ids.len() as u64;
    let (to_engine, from_engine) = mpsc::unbounded_channel();
    rank.prefill_pending
        .fetch_add(prompt_tokens, Ordering::Relaxed);
    let request = NewRequest {
        request_id,
        prompt_token_ids: prompt_ids,
        max_new,
        choice,
        events: to_engine,
    };
    rank.engine.submit_keyed(request, key_ids);
    let share = (prompt_tokens > 0).then(|| (Arc::clone(&rank.prefill_pending), prompt_tokens));
    (PrefillShare(share), from_engine)
}

fn scripted_stream(
    answers: Vec<Answer>,
    prompt_len: usize,
    stream_chunks: bool,
    logprobs: Option<usize>,
    score_ids: Vec<u32>,
) -> FrameStream {
    struct Choice {
        index: u32,
        answer: Answer,
        frames: VecDeque<script::Frame>,
        sent: u32,
        started: bool,
        top: script::TopTable<u32>,
    }
    struct Scripted {
        choices: VecDeque<Choice>,
        prompt_len: usize,
        stream_chunks: bool,
        logprobs: Option<usize>,
        score_ids: Vec<u32>,
        failed: Option<Status>,
    }
    let failed = answers
        .iter()
        .find_map(|answer| answer.status.as_ref())
        .map(script::Refusal::status);
    let choices = answers
        .into_iter()
        .enumerate()
        .map(|(index, answer)| Choice {
            index: u32::try_from(index).unwrap_or(u32::MAX),
            frames: answer.chunk_frames().into(),
            answer,
            sent: 0,
            started: false,
            top: script::TopTable::new(logprobs.unwrap_or(0)),
        })
        .collect();
    let init = Scripted {
        choices,
        prompt_len,
        stream_chunks,
        logprobs,
        score_ids,
        failed,
    };
    Box::pin(stream::unfold(init, |mut st| async move {
        loop {
            if st
                .choices
                .front()
                .is_some_and(|choice| choice.frames.is_empty())
            {
                let mut choice = st.choices.pop_front()?;
                let answer = &choice.answer;
                if answer.left_open() {
                    continue;
                }
                let mut logprobs = st.logprobs.and_then(|_| {
                    answer
                        .logprobs
                        .as_ref()
                        .filter(|logprobs| logprobs.len() == answer.output_ids.len())
                        .map(|logprobs| LogProbs {
                            token_logprobs: logprobs.clone(),
                            token_ids: answer.output_ids.clone(),
                            top: answer.top_logprobs_in(
                                &mut choice.top,
                                &answer.output_ids,
                                logprobs,
                            ),
                            scores: Vec::new(),
                        })
                });
                if let Some(values) = &answer.token_id_logprobs {
                    if st.logprobs.is_none() {
                        let status = Status::failed_precondition(format!(
                            "the scripted answer scores {} token ids, the request asks for no logprobs",
                            values.len()
                        ));
                        return Some((Err(status), st));
                    }
                    if values.len() != st.score_ids.len() {
                        let status = Status::failed_precondition(format!(
                            "the scripted answer scores {} token ids, the request asks for {}",
                            values.len(),
                            st.score_ids.len()
                        ));
                        return Some((Err(status), st));
                    }
                    let scores = st
                        .score_ids
                        .iter()
                        .copied()
                        .zip(values.iter().copied())
                        .collect();
                    logprobs = Some(match logprobs {
                        Some(logprobs) => LogProbs { scores, ..logprobs },
                        None => LogProbs {
                            token_logprobs: Vec::new(),
                            token_ids: Vec::new(),
                            top: Vec::new(),
                            scores,
                        },
                    });
                }
                let complete = Frame::Complete(Complete {
                    output_ids: answer.output_ids.clone(),
                    finish_reason: answer.finish_reason.clone(),
                    prompt_tokens: answer.prompt_tokens(st.prompt_len),
                    completion_tokens: answer.completion_tokens(),
                    cached_tokens: answer.cached_tokens,
                    logprobs,
                    matched_stop: answer.matched_stop.clone(),
                    index: choice.index,
                });
                return Some((Ok(complete), st));
            }
            let Some(choice) = st.choices.front_mut() else {
                let status = st.failed.take()?;
                return Some((Err(status), st));
            };
            let frame = choice.frames.pop_front()?;
            if choice.started && !choice.answer.delay.is_zero() {
                tokio::time::sleep(choice.answer.delay).await;
            }
            choice.started = true;
            choice.sent += u32::try_from(frame.ids.len()).unwrap_or(u32::MAX);
            if !st.stream_chunks {
                continue;
            }
            let logprobs = st
                .logprobs
                .filter(|_| frame.logprobs.len() == frame.ids.len())
                .map(|_| LogProbs {
                    token_logprobs: frame.logprobs.clone(),
                    token_ids: frame.ids.clone(),
                    top: choice.answer.top_logprobs_in(
                        &mut choice.top,
                        &frame.ids,
                        &frame.logprobs,
                    ),
                    scores: Vec::new(),
                });
            let chunk = Frame::Chunk(Chunk {
                token_ids: frame.ids,
                prompt_tokens: choice.answer.prompt_tokens(st.prompt_len),
                completion_tokens: choice.sent,
                cached_tokens: choice.answer.cached_tokens,
                logprobs,
                index: choice.index,
            });
            return Some((Ok(chunk), st));
        }
    }))
}

/// Delegate vLLM's `active_kv_usage` sanitization to the gateway's own `SchedulerStats` ->
/// `EngineLoad` conversion so the mock follows any future change to that rule.
#[expect(
    clippy::field_reassign_with_default,
    reason = "avoid external crate struct literal"
)]
fn active_kv_ratio(usage: f64) -> Option<f64> {
    use engine_zmq_client::protocol::{vllm::stats::SchedulerStats, EngineLoad};
    let mut stats = SchedulerStats::default();
    stats.kv_cache_usage = usage;
    EngineLoad::from(stats).active_kv_usage
}

/// Resolve `active_token_usage` for a vLLM gRPC load report: an explicit admin statement wins
/// (including `Some(None)` for JSON `null`, or `Some(Some(0.0))` beside running requests);
/// otherwise derive `active_kv_ratio(snapshot.token_usage)` except for `0.0` beside running
/// requests, because the mock's canned worker has no block pool and would report `0.0` while busy.
fn vllm_active_token_usage(
    snapshot: &engine::LoadSnapshot,
    stated: Option<Option<f64>>,
) -> Option<f64> {
    match stated {
        Some(explicit) => explicit,
        None => active_kv_ratio(snapshot.token_usage)
            .filter(|&ratio| ratio > 0.0 || snapshot.num_running_reqs == 0),
    }
}

/// Resolve `active_token_usage` for a TokenSpeed gRPC load report (`is_placeholder == false`):
/// an explicit admin statement wins (including `Some(None)` for JSON `null`); otherwise mirror
/// the direct TokenSpeed servicer (`crates/engine_servicer/src/tokenspeed/info.rs`), which
/// populates `Some(figures.usage)` with no range check, no `-0.0` normalization, and no
/// running-vs-usage filter.
fn tokenspeed_active_token_usage(
    snapshot: &engine::LoadSnapshot,
    stated: Option<Option<f64>>,
) -> Option<f64> {
    match stated {
        Some(explicit) => explicit,
        None => Some(snapshot.token_usage),
    }
}

fn load_record(snapshot: &engine::LoadSnapshot) -> common::EngineLoad {
    let unsigned = |value: i32| u32::try_from(value).unwrap_or(0);
    common::EngineLoad {
        running_requests: unsigned(snapshot.num_running_reqs),
        waiting_requests: unsigned(snapshot.num_waiting_reqs),
        waiting_uncached_tokens: Some(unsigned(snapshot.num_waiting_uncached_tokens)),
        token_usage: snapshot.token_usage,
        gen_throughput: snapshot.gen_throughput,
        prefill_throughput: snapshot.prefill_throughput,
        max_running_requests: unsigned(snapshot.max_running_requests),
        age_ms: 0,
        load_only: false,
        cache_hit_rate: Some(snapshot.cache_hit_rate),
        num_used_tokens: Some(snapshot.num_used_tokens),
        max_total_num_tokens: Some(snapshot.max_total_num_tokens),
        ..Default::default()
    }
}

fn pending_u32(counter: &AtomicU64) -> u32 {
    u32::try_from(counter.load(Ordering::Relaxed)).unwrap_or(u32::MAX)
}

fn silence_ms(engine: &Engine) -> Option<u32> {
    engine
        .output_silence()
        .map(|silence| u32::try_from(silence.as_millis()).unwrap_or(u32::MAX))
}

fn load_changed(last: &common::EngineLoad, current: &common::EngineLoad) -> bool {
    let active = |load: &common::EngineLoad| load.active_token_usage.unwrap_or(load.token_usage);
    let prefill_changed = match (last.prefill_throughput, current.prefill_throughput) {
        (Some(last), Some(current)) => throughput_changed(last, current),
        (None, None) => false,
        _ => true,
    };
    prefill_changed
        || last.running_requests != current.running_requests
        || last.waiting_requests != current.waiting_requests
        || last.waiting_uncached_tokens != current.waiting_uncached_tokens
        || last.num_resident_tokens != current.num_resident_tokens
        || last.max_running_requests != current.max_running_requests
        || (last.token_usage - current.token_usage).abs() > 0.005
        || (active(last) - active(current)).abs() > 0.005
        || throughput_changed(last.gen_throughput, current.gen_throughput)
        || last.engine_silence_ms.map(|ms| ms / 1000)
            != current.engine_silence_ms.map(|ms| ms / 1000)
        || last.prefill_pending_tokens != current.prefill_pending_tokens
        || last.dp_rank_count != current.dp_rank_count
        || last.dp_rank_mask != current.dp_rank_mask
}

/// Rate noise is no change; a move of 5 % or 50 tokens per second is, as in the engine servicer's
/// relay.
fn throughput_changed(last: f64, current: f64) -> bool {
    let delta = (last - current).abs();
    delta > 50.0 || delta > 0.05 * last.max(current)
}

// The engine servicer's relay figures (`crates/engine_servicer/src/kv_events.rs`).
const LOAD_TICK: Duration = Duration::from_millis(100);
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(1);
const HEARTBEAT_BACKOFF: Duration = Duration::from_secs(5);

enum RankState {
    Canned(WorkerInFlight),
    Realistic(Rank),
}

struct RankLoadSource {
    stated: Arc<stated_load::Source>,
    dp_rank: usize,
    dp_rank_count: u32,
    state: RankState,
    loads_like: LoadsLike,
    step_reports: bool,
    wire: SchedulerWire,
    values: Arc<Vec<common::NamedValue>>,
}

struct LoadSample {
    record: common::EngineLoad,
    values: Arc<Vec<common::NamedValue>>,
}

impl RankLoadSource {
    fn of(worker: &MockScheduler, dp_rank: usize) -> Self {
        Self {
            stated: Arc::clone(&worker.stated),
            dp_rank,
            dp_rank_count: u32::try_from(worker.dp_size()).unwrap_or(u32::MAX),
            state: match worker.ranks.get(dp_rank) {
                Some(rank) => RankState::Realistic(rank.clone()),
                None => RankState::Canned(worker.in_flight.clone()),
            },
            loads_like: worker.cfg.loads_like,
            step_reports: worker.cfg.step_reports,
            wire: worker.cfg.grpc_wire,
            values: Arc::new(worker.load_values(dp_rank)),
        }
    }

    fn changed(&self, last: &mut LoadSample, current: &LoadSample) -> bool {
        if matches!(self.state, RankState::Realistic(_)) {
            let active_presence_changed =
                matches!(self.wire, SchedulerWire::Vllm | SchedulerWire::TokenSpeed)
                    && last.record.active_token_usage.is_some()
                        != current.record.active_token_usage.is_some();
            return active_presence_changed || load_changed(&last.record, &current.record);
        }
        if last.record != current.record {
            return true;
        }
        if Arc::ptr_eq(&last.values, &current.values) {
            return false;
        }
        if last.values != current.values {
            return true;
        }
        last.values.clone_from(&current.values);
        false
    }

    fn sample(&self, core_only: bool) -> Option<LoadSample> {
        let mut snapshot = match &self.state {
            RankState::Canned(in_flight) => engine::LoadSnapshot::canned(in_flight.get()),
            RankState::Realistic(rank) if rank.engine.load_muted() => return None,
            RankState::Realistic(rank) => rank.engine.load().as_reported_by(self.loads_like),
        };
        let fields = self
            .stated
            .current()
            .overlay(self.dp_rank, &mut snapshot, Vec::new);
        let mut record = load_record(&snapshot);
        if core_only {
            smg_grpc_client::engine_load::core_only(&mut record);
            record.num_used_tokens = fields.num_used_tokens;
            record.max_total_num_tokens = fields.max_total_num_tokens;
        }
        if self.wire.counts_resident_tokens() {
            record.num_resident_tokens = snapshot
                .num_resident_tokens
                .map(|held| u64::try_from(held).unwrap_or(0));
        }
        match self.wire {
            SchedulerWire::Vllm => {
                record.active_token_usage =
                    vllm_active_token_usage(&snapshot, fields.active_token_usage);
            }
            SchedulerWire::TokenSpeed => {
                record.active_token_usage =
                    tokenspeed_active_token_usage(&snapshot, fields.active_token_usage);
            }
            SchedulerWire::Sglang => {
                record.active_token_usage = fields.active_token_usage.flatten();
            }
            SchedulerWire::Trtllm => {}
        }
        record.engine_reports_steps = Some(self.step_reports);
        if let RankState::Realistic(rank) = &self.state {
            record.engine_silence_ms = silence_ms(&rank.engine);
            record.prefill_pending_tokens = Some(pending_u32(&rank.prefill_pending));
        }
        record.dp_rank_count = Some(self.dp_rank_count);
        record.dp_rank_mask =
            smg_grpc_client::engine_load::dp_rank_mask(self.dp_rank_count as usize);
        Some(LoadSample {
            record,
            values: fields.values.unwrap_or_else(|| Arc::clone(&self.values)),
        })
    }
}

struct RankClock {
    source: RankLoadSource,
    sequence: Option<u64>,
    last: Option<(LoadSample, Instant)>,
    last_telemetry_at: Option<Instant>,
    idle_heartbeats: u32,
}

impl RankClock {
    fn new(source: RankLoadSource, sequence: Option<u64>) -> Self {
        Self {
            source,
            sequence,
            last: None,
            last_telemetry_at: None,
            idle_heartbeats: 0,
        }
    }

    fn due(&mut self, current: &LoadSample, now: Instant) -> bool {
        let Some((last, sent_at)) = &mut self.last else {
            return true;
        };
        if self.source.changed(last, current) {
            self.idle_heartbeats = 0;
            return true;
        }
        let interval = if self.idle_heartbeats >= 2 {
            HEARTBEAT_BACKOFF
        } else {
            HEARTBEAT_INTERVAL
        };
        if now.saturating_duration_since(*sent_at) < interval {
            return false;
        }
        self.idle_heartbeats = self.idle_heartbeats.saturating_add(1);
        true
    }

    fn due_batch(&mut self, now: Instant, sample: &mut u64) -> Option<common::KvEventBatch> {
        let sequence_number = self.sequence?;
        let current = self.source.sample(false)?;
        if !self.due(&current, now) {
            return None;
        }
        self.last_telemetry_at = Some(now);
        let mut record = self.sent(current, now, sample);
        record.load_only = true;
        Some(common::KvEventBatch {
            sequence_number,
            timestamp: engine::unix_seconds(),
            dp_rank: Some(i32::try_from(self.source.dp_rank).unwrap_or(i32::MAX)),
            load: Some(record),
            ..Default::default()
        })
    }

    fn stamp(&mut self, batch: &mut common::KvEventBatch, sample: &mut u64) {
        // A muted rank still advances the sequence its next heartbeat repeats.
        self.sequence = Some(batch.sequence_number);
        let now = Instant::now();
        let send_telemetry = self
            .last_telemetry_at
            .is_none_or(|at| now.saturating_duration_since(at) >= HEARTBEAT_INTERVAL);
        let current = self.source.sample(!send_telemetry);
        batch.load = current.map(|current| {
            if send_telemetry {
                self.last_telemetry_at = Some(now);
            }
            self.idle_heartbeats = 0;
            self.sent(current, now, sample)
        });
    }

    fn sent(&mut self, current: LoadSample, now: Instant, sample: &mut u64) -> common::EngineLoad {
        *sample += 1;
        let record = common::EngineLoad {
            sample: *sample,
            values: current.values.as_ref().clone(),
            ..current.record.clone()
        };
        self.last = Some((current, now));
        record
    }
}

struct LoadRecords {
    ranks: Vec<RankClock>,
    to_visit: std::ops::Range<usize>,
    next_tick: Instant,
    sample: u64,
}

impl LoadRecords {
    fn new(sources: Vec<RankLoadSource>, sequence: Option<u64>) -> Self {
        Self {
            ranks: sources
                .into_iter()
                .map(|source| RankClock::new(source, sequence))
                .collect(),
            to_visit: 0..0,
            next_tick: Instant::now() + LOAD_TICK,
            sample: 0,
        }
    }

    async fn next(&mut self) -> common::KvEventBatch {
        loop {
            for index in self.to_visit.by_ref() {
                if let Some(batch) = self.ranks[index].due_batch(Instant::now(), &mut self.sample) {
                    return batch;
                }
            }
            tokio::time::sleep_until(self.next_tick).await;
            self.next_tick = Instant::now() + LOAD_TICK;
            self.to_visit = 0..self.ranks.len();
        }
    }

    fn stamp(&mut self, batch: &mut common::KvEventBatch) {
        let index = batch
            .dp_rank
            .and_then(|rank| usize::try_from(rank).ok())
            .filter(|&index| index < self.ranks.len())
            .unwrap_or(0);
        self.ranks[index].stamp(batch, &mut self.sample);
    }
}

fn load_records_only(ranks: Vec<RankLoadSource>) -> KvEventStream {
    let mut records = LoadRecords::new(ranks, Some(0));
    records.to_visit = 0..records.ranks.len();
    Box::pin(stream::unfold(records, |mut records| async move {
        let batch = records.next().await;
        Some((Ok(batch), records))
    }))
}

fn with_load_records(
    ranks: Vec<RankLoadSource>,
    records_before_first_batch: bool,
    cursor: u64,
    stream: KvEventStream,
) -> KvEventStream {
    assert!(!ranks.is_empty(), "a load record needs a rank's source");
    let sequence = (cursor != 0 || records_before_first_batch).then_some(cursor);
    let records = LoadRecords::new(ranks, sequence);
    Box::pin(stream::unfold(
        (records, stream),
        |(mut records, mut stream)| async move {
            let batch = tokio::select! {
                event = stream.next() => event?.map(|mut batch| {
                    records.stamp(&mut batch);
                    batch
                }),
                load = records.next() => Ok(load),
            };
            Some((batch, (records, stream)))
        },
    ))
}

fn profile_response(result: Result<String, String>) -> common::ProfileResponse {
    match result {
        Ok(message) => common::ProfileResponse {
            success: true,
            message,
        },
        Err(message) => common::ProfileResponse {
            success: false,
            message,
        },
    }
}

#[cfg(test)]
mod tests {
    use smg_grpc_client::tokenspeed_scheduler::tokenspeed_proto as ts;
    use tokio::sync::oneshot;
    use tonic::{transport::Channel, Code};
    use tonic_health::pb::health_client::HealthClient;
    use ts::{
        token_speed_scheduler_client::TokenSpeedSchedulerClient,
        token_speed_scheduler_server::TokenSpeedScheduler,
    };

    use super::*;
    use crate::engine::{FaultScope, RequestFault};

    async fn next(watch: &mut tonic::Streaming<HealthCheckResponse>) -> ServingStatus {
        tokio::time::timeout(Duration::from_secs(5), watch.message())
            .await
            .expect("a watch item in time")
            .expect("watch item")
            .expect("a stream item")
            .status()
    }

    struct Watched {
        record: bytes::Bytes,
        read: Arc<AtomicUsize>,
    }

    impl Buf for Watched {
        fn remaining(&self) -> usize {
            self.record.remaining()
        }

        fn chunk(&self) -> &[u8] {
            self.record.chunk()
        }

        fn advance(&mut self, cnt: usize) {
            self.read.fetch_add(cnt, Ordering::Relaxed);
            self.record.advance(cnt);
        }
    }

    #[tokio::test]
    async fn a_recorded_tokenizer_fetch_reads_one_chunk_of_its_record_a_poll() {
        use prost::Message as _;

        let chunks = [("the first chunk, ", ""), ("the last", "f00d")].map(|(data, sha256)| {
            common::GetTokenizerChunk {
                data: data.as_bytes().to_vec(),
                sha256: sha256.to_string(),
            }
        });
        let (mut record, mut ends) = (Vec::new(), Vec::new());
        for chunk in &chunks {
            chunk
                .encode_length_delimited(&mut record)
                .expect("a chunk behind its length");
            ends.push(record.len());
        }
        let read = Arc::new(AtomicUsize::new(0));
        let mut fetch = tokenizer_chunks(Watched {
            record: record.into(),
            read: Arc::clone(&read),
        });
        assert_eq!(read.load(Ordering::Relaxed), 0);
        for (chunk, end) in chunks.iter().zip(ends) {
            let handed = fetch.next().await.expect("a chunk").expect("it decodes");
            assert_eq!(&handed, chunk);
            assert_eq!(read.load(Ordering::Relaxed), end, "one chunk a poll");
        }
        assert!(fetch.next().await.is_none());
    }

    #[tokio::test]
    async fn a_recorded_tokenizer_fetch_ends_at_a_chunk_that_does_not_decode() {
        let record: &[u8] = &[0x04, 0x0a, 0x02, 0x61, 0x62, 0x10, 0x0a];
        let mut fetch = tokenizer_chunks(record);
        let whole = fetch.next().await.expect("a chunk").expect("it decodes");
        assert_eq!(whole.data, b"ab");
        let status = fetch
            .next()
            .await
            .expect("a status")
            .expect_err("cut short");
        assert_eq!(status.code(), Code::Internal);
        assert!(
            status.message().starts_with("the recorded tokenizer: "),
            "{}",
            status.message()
        );
        assert!(fetch.next().await.is_none());
    }

    #[test]
    fn a_call_counts_under_its_method_only_on_the_services_the_worker_serves() {
        let scheduler = service_name(SchedulerWire::Sglang);
        let other = service_name(SchedulerWire::Vllm);
        let health = <HealthServer<MockHealth> as NamedService>::NAME;
        let table = [
            (format!("/{scheduler}/HealthCheck"), Some(Call::Health)),
            (format!("/{scheduler}/GetLoads"), Some(Call::GetLoads)),
            (
                format!("/{scheduler}/GetTokenizer"),
                Some(Call::GetTokenizer),
            ),
            (
                format!("/{scheduler}/GetModelInfo"),
                Some(Call::GetModelInfo),
            ),
            (
                format!("/{scheduler}/GetServerInfo"),
                Some(Call::GetServerInfo),
            ),
            (
                format!("/{scheduler}/SubscribeKvEvents"),
                Some(Call::SubscribeKvEvents),
            ),
            (format!("/{health}/Check"), Some(Call::Health)),
            (format!("/{health}/Watch"), Some(Call::Health)),
            (format!("/{scheduler}/Generate"), None),
            (format!("/{other}/HealthCheck"), None),
            (format!("/{other}/GetLoads"), None),
            (format!("/{health}/List"), None),
            ("/".to_owned(), None),
        ];
        for (path, call) in table {
            assert_eq!(counted_call(scheduler, &path), call, "{path}");
        }
    }

    #[tokio::test]
    async fn a_worker_that_asks_for_its_key_serves_only_the_calls_that_carry_it() {
        const KEY: &str = "made-up-key";
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let overrides = overrides::fresh_for_port(addr.port());
        let health_calls = || {
            AdminOps::find(&format!("grpc:{}", addr.port()))
                .and_then(|ops| ops.status()["calls"]["health"].as_u64())
                .unwrap_or(0)
        };
        let before = health_calls();
        let cfg = Config {
            grpc_api_key: Some(ApiKey(KEY.to_owned())),
            ..Config::default()
        };
        assert!(
            !format!("{cfg:?}").contains(KEY),
            "the config prints the key"
        );
        let (_stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "the worker serves for the test's length and ends with its runtime"
        )]
        tokio::spawn(serve_with_listener_until(
            Arc::new(cfg),
            listener,
            async move {
                let _ = stopped.await;
            },
        ));
        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let carrying = |sent: Option<&str>| {
            let mut request = Request::new(ts::HealthCheckRequest::default());
            if let Some(sent) = sent {
                let value = sent.parse().expect("a header value");
                request.metadata_mut().insert("authorization", value);
            }
            request
        };
        let mut scheduler = TokenSpeedSchedulerClient::new(channel.clone());
        let served = scheduler
            .health_check(carrying(Some("Bearer made-up-key")))
            .await;
        assert!(
            served
                .expect("the keyed call is served")
                .into_inner()
                .healthy
        );
        for sent in [None, Some("Bearer another-key"), Some("made-up-key")] {
            let refused = scheduler
                .health_check(carrying(sent))
                .await
                .expect_err("a call without the key is refused");
            assert_eq!(refused.code(), Code::Unauthenticated, "{refused:?}");
            assert!(!refused.message().contains(KEY), "{refused:?}");
        }
        let mut health = HealthClient::new(channel);
        let bare = HealthCheckRequest {
            service: String::new(),
        };
        let refused = health.check(bare.clone()).await.expect_err("refused");
        assert_eq!(refused.code(), Code::Unauthenticated, "{refused:?}");
        let mut keyed = Request::new(bare);
        let value = "Bearer made-up-key".parse().expect("a header value");
        keyed.metadata_mut().insert("authorization", value);
        let answer = health
            .check(keyed)
            .await
            .expect("the keyed check is served");
        assert_eq!(answer.into_inner().status(), ServingStatus::Serving);
        assert_eq!(overrides.key_refusals(), 4, "each refusal is counted");
        assert_eq!(
            health_calls() - before,
            6,
            "each call counts, refused or served"
        );
    }

    #[tokio::test]
    async fn a_recorder_with_a_key_does_not_start() {
        let port = kv_zmq::alloc_non_ephemeral_port(1);
        let listener = TcpListener::bind(("127.0.0.1", port)).await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut cfg = Config {
            grpc_api_key: Some(ApiKey("made-up-key".to_owned())),
            ..Config::default()
        };
        let records = tempfile::tempdir().expect("a scratch folder");
        cfg.replay.record_upstream = Some("http://127.0.0.1:1".to_owned());
        cfg.replay.record = Some(records.path().join("record.jsonl"));
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_with_listener_until(Arc::new(cfg), listener, pending()),
        )
        .await
        .expect("the recorder returns at once");
        let dialled = TcpStream::connect(addr).await;
        assert!(dialled.is_err(), "the recorder's listener still stands");
    }

    async fn bind_unregistered_listener() -> (TcpListener, std::net::SocketAddr) {
        loop {
            let port = kv_zmq::alloc_non_ephemeral_port(1);
            let listener = TcpListener::bind(("127.0.0.1", port)).await.expect("bind");
            let addr = listener.local_addr().expect("local addr");
            let name = format!("grpc:{}", addr.port());
            let prefix = format!("{name}:r");
            let known = script::registered().contains(&name)
                || engine::fleet_engines()
                    .iter()
                    .any(|e| e.name() == name || e.name().starts_with(&prefix));
            if !known {
                return (listener, addr);
            }
        }
    }

    fn assert_unregistered(port: u16) {
        let name = format!("grpc:{port}");
        let prefix = format!("{name}:r");
        assert!(
            !script::registered().contains(&name),
            "{name} must not register before startup checks pass"
        );
        assert!(
            !engine::fleet_engines()
                .iter()
                .any(|e| e.name() == name || e.name().starts_with(&prefix)),
            "{name} must not spawn fleet engines before startup checks pass"
        );
    }

    #[tokio::test]
    async fn serve_on_refuses_overflowing_kv_zmq_ports_before_registering() {
        for grpc_count in [2u16, 1] {
            let (listener, addr) = bind_unregistered_listener().await;
            let cfg = Config {
                realistic: true,
                grpc_base_port: addr.port() - 1,
                grpc_count,
                kv_events_zmq_base_port: Some(19_100),
                kv_events_zmq_replay_base_port: Some(u16::MAX),
                ..Config::default()
            };
            tokio::time::timeout(
                Duration::from_secs(5),
                serve_with_listener_until(Arc::new(cfg), listener, pending()),
            )
            .await
            .expect("overflowing KV ZMQ port config returns immediately");
            assert!(
                TcpStream::connect(addr).await.is_err(),
                "worker listener must close without serving"
            );
            assert_unregistered(addr.port());
        }
    }

    #[tokio::test]
    async fn serve_on_refuses_colliding_kv_port_and_multi_group_sglang_before_registering() {
        use crate::{
            engine::{EngineParams, KvCacheGroup},
            kv_zmq::Wire,
        };

        let (listener, addr) = bind_unregistered_listener().await;
        let pub_port = kv_zmq::alloc_non_ephemeral_port(1);
        let cfg = Config {
            realistic: true,
            grpc_base_port: addr.port(),
            grpc_count: 1,
            kv_events_zmq_base_port: Some(pub_port),
            kv_events_zmq_replay_base_port: Some(addr.port()),
            ..Config::default()
        };
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_with_listener_until(Arc::new(cfg), listener, pending()),
        )
        .await
        .expect("colliding KV replay port returns immediately");
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port released immediately on replay bind collision");
        assert!(TcpStream::connect(addr).await.is_err());
        assert_unregistered(addr.port());

        let (listener, addr) = bind_unregistered_listener().await;
        let pub_port = kv_zmq::alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let cfg = Config {
            realistic: true,
            grpc_base_port: addr.port(),
            grpc_count: 1,
            kv_events_zmq_base_port: Some(pub_port),
            kv_events_zmq_replay_base_port: Some(replay_port),
            kv_events_wire: Wire::Sglang,
            engine: EngineParams {
                kv_cache_groups: vec![
                    KvCacheGroup::full_attention(),
                    KvCacheGroup {
                        kind: "mamba".to_string(),
                        sliding_window: 0,
                    },
                ],
                ..EngineParams::default()
            },
            ..Config::default()
        };
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_with_listener_until(Arc::new(cfg), listener, pending()),
        )
        .await
        .expect("2-group SGLang engine returns immediately");
        assert!(TcpStream::connect(addr).await.is_err());
        assert_unregistered(addr.port());
    }

    #[tokio::test]
    async fn serve_on_refuses_zero_block_size_and_invalid_kv_without_worker_index_before_registering(
    ) {
        use crate::engine::EngineParams;

        let (listener, addr) = bind_unregistered_listener().await;
        let cfg = Config {
            realistic: true,
            grpc_base_port: addr.port(),
            grpc_count: 1,
            engine: EngineParams {
                block_size: 0,
                ..EngineParams::default()
            },
            ..Config::default()
        };
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_with_listener_until(Arc::new(cfg), listener, pending()),
        )
        .await
        .expect("zero block_size returns immediately");
        assert!(TcpStream::connect(addr).await.is_err());
        assert_unregistered(addr.port());

        let (listener, addr) = bind_unregistered_listener().await;
        let cfg = Config {
            realistic: true,
            grpc_base_port: u16::MAX,
            grpc_count: 1,
            grpc_dp_size: 2,
            kv_events_zmq_base_port: Some(19_100),
            ..Config::default()
        };
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_with_listener_until(Arc::new(cfg), listener, pending()),
        )
        .await
        .expect("invalid KV flags without worker_index return immediately");
        assert!(TcpStream::connect(addr).await.is_err());
        assert_unregistered(addr.port());

        let pub_port = kv_zmq::alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let (listener, addr) = bind_unregistered_listener().await;
        let cfg = Config {
            realistic: true,
            grpc_base_port: u16::MAX,
            grpc_count: 1,
            kv_events_zmq_base_port: Some(pub_port),
            kv_events_zmq_replay_base_port: Some(replay_port),
            ..Config::default()
        };
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_with_listener_until(Arc::new(cfg), listener, pending()),
        )
        .await
        .expect("realistic worker with KV config and port < grpc_base_port rejects immediately");
        assert!(TcpStream::connect(addr).await.is_err());
        assert_unregistered(addr.port());
        std::net::TcpListener::bind(("127.0.0.1", pub_port))
            .expect("PUB port stays unbound when listener port < grpc_base_port");
        std::net::TcpListener::bind(("127.0.0.1", replay_port))
            .expect("ROUTER port stays unbound when listener port < grpc_base_port");

        for realistic in [true, false] {
            let (listener, addr) = bind_unregistered_listener().await;
            let cfg = Config {
                realistic,
                grpc_base_port: u16::MAX,
                grpc_count: 1,
                kv_events_zmq_replay_base_port: Some(19_110),
                ..Config::default()
            };
            tokio::time::timeout(
                Duration::from_secs(5),
                serve_with_listener_until(Arc::new(cfg), listener, pending()),
            )
            .await
            .expect("replay-only KV flag without worker_index returns immediately");
            assert!(TcpStream::connect(addr).await.is_err());
            assert_unregistered(addr.port());
        }

        for (realistic, base_port) in [(false, Some(pub_port)), (true, None)] {
            let (listener, addr) = bind_unregistered_listener().await;
            let cfg = Config {
                realistic,
                grpc_base_port: u16::MAX,
                grpc_count: 1,
                kv_events_zmq_base_port: base_port,
                ..Config::default()
            };
            let (stop, stopped) = oneshot::channel::<()>();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stops and joins the worker task"
            )]
            let worker = tokio::spawn(serve_with_listener_until(
                Arc::new(cfg),
                listener,
                async move {
                    let _ = stopped.await;
                },
            ));
            let connected = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    if Channel::from_shared(format!("http://{addr}"))
                        .expect("uri")
                        .connect()
                        .await
                        .is_ok()
                    {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await;
            assert!(
                connected.is_ok(),
                "realistic={realistic}, base_port={base_port:?} should serve when port < grpc_base_port"
            );
            let _ = stop.send(());
            tokio::time::timeout(Duration::from_secs(5), worker)
                .await
                .expect("worker stops cleanly")
                .expect("worker ok");
            std::net::TcpListener::bind(("127.0.0.1", pub_port))
                .expect("canned worker leaves KV PUB port unbound");
        }
    }

    #[tokio::test]
    async fn multi_rank_grpc_worker_publishes_and_unbinds_all_ranks() {
        use engine_servicer::kv_wire::{WireBatch, WireEvent, WireTokens};
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, ZmqMessage,
        };

        use crate::engine::{EngineParams, TimingModel};

        let (listener, addr) = bind_unregistered_listener().await;
        let pub_base = kv_zmq::alloc_non_ephemeral_port(4);
        let replay_base = pub_base + 2;
        let cfg = Config {
            realistic: true,
            grpc_base_port: addr.port(),
            grpc_count: 1,
            grpc_dp_size: 2,
            kv_events_zmq_base_port: Some(pub_base),
            kv_events_zmq_replay_base_port: Some(replay_base),
            engine: EngineParams {
                timing: TimingModel::Linear {
                    prefill_tps: 1e9,
                    decode_base_ms: 0.0,
                    decode_per_req_ms: 0.0,
                },
                ..EngineParams::default()
            },
            ..Config::default()
        };
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stops and joins the worker task"
        )]
        let worker = tokio::spawn(async move {
            serve_with_listener_until(Arc::new(cfg), listener, async move {
                let _ = stopped.await;
            })
            .await;
            (pub_base..pub_base + 4)
                .map(|port| std::net::TcpListener::bind(("127.0.0.1", port)).is_ok())
                .collect::<Vec<_>>()
        });

        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("uri")
            .connect()
            .await
            .expect("connect");
        let mut client = TokenSpeedSchedulerClient::new(channel);
        for (rank, base_tok) in [(0i32, 10_000u32), (1, 20_000)] {
            let mut stream = client
                .generate(ts::GenerateRequest {
                    request_id: format!("dp-r{rank}"),
                    tokenized: Some(ts::TokenizedInput {
                        input_ids: (base_tok..base_tok + 32).collect(),
                        ..Default::default()
                    }),
                    sampling_params: Some(ts::SamplingParams {
                        max_new_tokens: Some(1),
                        ..Default::default()
                    }),
                    stream: true,
                    data_parallel_rank: Some(rank),
                    ..Default::default()
                })
                .await
                .expect("pinned generate")
                .into_inner();
            while stream.message().await.expect("chunk").is_some() {}
        }

        for (rank, base_tok) in [(0u16, 10_000u32), (1, 20_000)] {
            let mut dealer = DealerSocket::new();
            dealer
                .connect(&format!("tcp://127.0.0.1:{}", replay_base + rank))
                .await
                .expect("dealer connects to rank replay port");
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(0u64.to_be_bytes().to_vec().into());
            let first = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    dealer.send(req.clone()).await.expect("replay req");
                    let reply = dealer.recv().await.expect("replay reply");
                    assert_eq!(reply.len(), 4);
                    if reply.get(2).map(|f| f.as_ref()) != Some(&[0xff; 8][..]) {
                        break reply;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("rank replay batch before timeout");
            let wire: WireBatch =
                rmp_serde::from_slice(first.get(3).expect("payload")).expect("decodes");
            assert_eq!(wire.dp_rank, Some(i32::from(rank)));
            let stored_tokens: Vec<u32> = wire
                .events
                .iter()
                .filter_map(|ev| match ev {
                    WireEvent::BlockStored(stored) => match &stored.token_ids {
                        WireTokens::Ids(ids) => Some(ids.as_slice()),
                        WireTokens::Bigrams(_) => None,
                    },
                    _ => None,
                })
                .flatten()
                .copied()
                .collect();
            let expected: Vec<u32> = (base_tok..base_tok + 32).collect();
            assert_eq!(
                stored_tokens, expected,
                "rank {rank} BlockStored token_ids must match rank {rank}'s prompt"
            );
            let end = tokio::time::timeout(Duration::from_secs(2), dealer.recv())
                .await
                .expect("end marker before timeout")
                .expect("end marker ok");
            assert_eq!(end.get(2).map(|f| f.as_ref()), Some(&[0xff; 8][..]));
        }

        let _ = stop.send(());
        let freed = tokio::time::timeout(Duration::from_secs(5), worker)
            .await
            .expect("multi-rank worker stops before timeout")
            .expect("worker task ok");
        assert_eq!(
            freed,
            vec![true; 4],
            "all 4 rank PUB/ROUTER ports must unbind before serve_on returns"
        );
    }

    #[tokio::test]
    async fn multi_rank_grpc_partial_bind_collision_releases_earlier_ranks_before_registering() {
        let (listener, addr) = bind_unregistered_listener().await;
        let pub_base = kv_zmq::alloc_non_ephemeral_port(4);
        let replay_base = pub_base + 2;
        let occupied = std::net::TcpListener::bind(("127.0.0.1", replay_base + 1))
            .expect("occupy rank 1 replay port");
        let cfg = Config {
            realistic: true,
            grpc_base_port: addr.port(),
            grpc_count: 1,
            grpc_dp_size: 2,
            kv_events_zmq_base_port: Some(pub_base),
            kv_events_zmq_replay_base_port: Some(replay_base),
            ..Config::default()
        };
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_with_listener_until(Arc::new(cfg), listener, pending()),
        )
        .await
        .expect("partial rank bind collision returns immediately");
        for port in [pub_base, pub_base + 1, replay_base] {
            std::net::TcpListener::bind(("127.0.0.1", port))
                .expect("earlier rank port must be released synchronously on rollback");
        }
        assert!(TcpStream::connect(addr).await.is_err());
        assert_unregistered(addr.port());
        drop(occupied);
    }

    #[tokio::test]
    async fn aborting_grpc_worker_aborts_kv_publisher_tasks() {
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, ZmqMessage,
        };

        let (listener, addr) = bind_unregistered_listener().await;
        let pub_base = kv_zmq::alloc_non_ephemeral_port(4);
        let replay_base = pub_base + 2;
        let cfg = Config {
            realistic: true,
            grpc_base_port: addr.port(),
            grpc_count: 1,
            grpc_dp_size: 2,
            kv_events_zmq_base_port: Some(pub_base),
            kv_events_zmq_replay_base_port: Some(replay_base),
            ..Config::default()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "test explicitly aborts worker task to exercise KvPublisherGuard::drop"
        )]
        let worker = tokio::spawn(serve_with_listener_until(
            Arc::new(cfg),
            listener,
            pending(),
        ));

        for rank in 0..2u16 {
            let endpoint = format!("tcp://127.0.0.1:{}", replay_base + rank);
            let mut dealer = DealerSocket::new();
            tokio::time::timeout(Duration::from_secs(2), async {
                while dealer.connect(&endpoint).await.is_err() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("dealer connects");
            let mut req = ZmqMessage::from(Vec::new());
            req.push_back(0u64.to_be_bytes().to_vec().into());
            dealer.send(req).await.expect("probe");
            let reply = tokio::time::timeout(Duration::from_secs(2), dealer.recv())
                .await
                .expect("probe reply")
                .expect("reply ok");
            assert_eq!(reply.get(2).map(|f| f.as_ref()), Some(&[0xff; 8][..]));
        }

        worker.abort();
        let _ = worker.await;
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let all_free = (pub_base..pub_base + 4)
                    .all(|port| std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
                if all_free {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("aborting worker must abort all rank publisher tasks and free all 4 ports");
    }

    #[tokio::test]
    async fn a_grpc_worker_refuses_publisher_restarts_after_shutdown_and_abort() {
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
        let wait_live_ranks = async |prefix: String| {
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let found: Vec<Engine> = engine::fleet_engines()
                        .into_iter()
                        .filter(|e| e.name().starts_with(&prefix) && e.is_live())
                        .collect();
                    if found.len() == 2 {
                        return found;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("both gRPC rank engines join fleet")
        };

        for abort in [false, true] {
            let base = kv_zmq::alloc_non_ephemeral_port(5);
            let (grpc_port, pub_base, replay_base) = (base, base + 1, base + 3);
            let listener = TcpListener::bind(("127.0.0.1", grpc_port))
                .await
                .expect("bind grpc");
            let cfg = Arc::new(Config {
                realistic: true,
                grpc_base_port: grpc_port,
                grpc_count: 1,
                grpc_dp_size: 2,
                kv_events_zmq_base_port: Some(pub_base),
                kv_events_zmq_replay_base_port: Some(replay_base),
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
            let worker_name = format!("grpc:{grpc_port}");
            let ranks = wait_live_ranks(format!("{worker_name}:r")).await;

            let (status, body) = post(&format!("fault/{worker_name}/restart-publisher")).await;
            assert_eq!(status, 200, "abort={abort}: {body}");
            assert!(ranks.iter().all(|r| r.fault_status().generation == 1));

            if abort {
                worker.abort();
                let err = tokio::time::timeout(Duration::from_secs(5), worker)
                    .await
                    .expect("aborted worker completes")
                    .expect_err("worker was cancelled");
                assert!(err.is_cancelled());
            } else {
                let _ = stop.send(());
                tokio::time::timeout(Duration::from_secs(5), worker)
                    .await
                    .expect("worker stops")
                    .expect("worker join ok");
            }
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let all_free = (pub_base..pub_base + 4)
                        .all(|port| std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
                    if all_free {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("publisher ports freed");

            for rank in &ranks {
                assert!(
                    !rank.is_live(),
                    "abort={abort}: {} must retire",
                    rank.name()
                );
                let err = rank
                    .restart_publisher()
                    .await
                    .expect_err("retired gRPC rank must refuse restart");
                assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
            }
            let (status, why) = post(&format!("fault/{worker_name}/restart-publisher")).await;
            assert_eq!(status, 503, "abort={abort}: {why}");
            assert!(why.contains(&format!("{worker_name}:r0: ")), "{why}");
            assert!(why.contains(&format!("{worker_name}:r1: ")), "{why}");
            assert!(ranks.iter().all(|r| r.fault_status().generation == 1));

            let listener2 = TcpListener::bind(("127.0.0.1", grpc_port))
                .await
                .expect("rebind grpc replacement");
            let (stop2, stopped2) = oneshot::channel::<()>();
            #[expect(clippy::disallowed_methods, reason = "joined before returning")]
            let worker2 = tokio::spawn(serve_with_listener_until(cfg, listener2, async move {
                let _ = stopped2.await;
            }));
            let live_ranks = wait_live_ranks(format!("{worker_name}:r")).await;
            let (status, body) = post(&format!("fault/{worker_name}/restart-publisher")).await;
            assert_eq!(status, 200, "abort={abort} replacement: {body}");
            let parsed: serde_json::Value = serde_json::from_str(&body).expect("json");
            assert_eq!(parsed["workers"].as_array().expect("workers").len(), 2);
            assert!(live_ranks.iter().all(|r| r.fault_status().generation == 1));
            assert!(ranks.iter().all(|r| r.fault_status().generation == 1));

            let _ = stop2.send(());
            tokio::time::timeout(Duration::from_secs(5), worker2)
                .await
                .expect("replacement stops")
                .expect("replacement join ok");
            assert!(live_ranks.iter().all(|r| !r.is_live()));
        }

        let _ = admin_stop.send(());
        tokio::time::timeout(Duration::from_secs(5), admin_server)
            .await
            .expect("admin stops")
            .expect("admin join ok");
    }

    #[tokio::test]
    async fn rebinding_a_grpc_worker_with_a_different_dp_width_replaces_old_ranks() {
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

        let base = kv_zmq::alloc_non_ephemeral_port(5);
        let (grpc_port, pub_base, replay_base) = (base, base + 1, base + 3);
        let worker_name = format!("grpc:{grpc_port}");
        let matches_worker = |name: &str| {
            name.strip_prefix(&worker_name)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(":r"))
        };
        let wait_ports_free = async || {
            tokio::time::timeout(Duration::from_secs(3), async {
                while !(pub_base..pub_base + 4)
                    .all(|p| std::net::TcpListener::bind(("127.0.0.1", p)).is_ok())
                {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("publisher ports freed");
        };
        let spawn_grpc = async |dp_size: u16| {
            let listener = TcpListener::bind(("127.0.0.1", grpc_port))
                .await
                .expect("bind grpc");
            let cfg = Arc::new(Config {
                realistic: true,
                grpc_base_port: grpc_port,
                grpc_count: 1,
                grpc_dp_size: dp_size,
                kv_events_zmq_base_port: Some(pub_base),
                kv_events_zmq_replay_base_port: Some(replay_base),
                ..Config::default()
            });
            let (stop, stopped) = oneshot::channel::<()>();
            #[expect(clippy::disallowed_methods, reason = "joined before returning")]
            let task = tokio::spawn(serve_with_listener_until(cfg, listener, async move {
                let _ = stopped.await;
            }));
            let expected = usize::from(dp_size);
            let live: Vec<Engine> = tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let found: Vec<Engine> = engine::fleet_engines()
                        .into_iter()
                        .filter(|e| matches_worker(e.name()) && e.is_live())
                        .collect();
                    if found.len() == expected {
                        return found;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("gRPC ranks join fleet");
            (stop, task, live)
        };

        // 1. Start 2-rank gRPC worker, shut it down, verify 503 names both ranks.
        let (stop1, task1, old_ranks) = spawn_grpc(2).await;
        assert_eq!(
            post(&format!("fault/{worker_name}/restart-publisher"))
                .await
                .0,
            200
        );
        let _ = stop1.send(());
        tokio::time::timeout(Duration::from_secs(5), task1)
            .await
            .expect("2-rank stops")
            .expect("join 2-rank");
        wait_ports_free().await;
        assert!(old_ranks.iter().all(|r| !r.is_live()));
        let (status, why) = post(&format!("fault/{worker_name}/restart-publisher")).await;
        assert_eq!(status, 503, "{why}");
        assert!(why.contains(&format!("{worker_name}:r0: ")), "{why}");
        assert!(why.contains(&format!("{worker_name}:r1: ")), "{why}");

        // 2. Rebind as 1-rank on the same port: worker restart 200, old :r0 is 404, /fault/all lists only grpc:P.
        let (stop2, task2, single_vec) = spawn_grpc(1).await;
        let single = &single_vec[0];
        let (status, body) = post(&format!("fault/{worker_name}/restart-publisher")).await;
        assert_eq!(status, 200, "{body}");
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("json");
        let workers = parsed["workers"].as_array().expect("workers");
        assert_eq!(workers.len(), 1, "{body}");
        assert_eq!(workers[0]["worker"], worker_name);
        assert_eq!(single.fault_status().generation, 1);
        let (status, all_get) = get("fault/all").await;
        assert_eq!(status, 200, "{all_get}");
        let all_json: serde_json::Value = serde_json::from_str(&all_get).expect("json");
        let port_rows: Vec<_> = all_json["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter(|w| w["worker"].as_str().is_some_and(matches_worker))
            .collect();
        assert_eq!(port_rows.len(), 1, "{all_get}");
        assert_eq!(port_rows[0]["worker"], worker_name);
        assert_eq!(
            post(&format!("fault/{worker_name}:r0/restart-publisher"))
                .await
                .0,
            404
        );

        // 3. Shut down 1-rank (503 names only grpc:P), rebind as 2-rank (200).
        let _ = stop2.send(());
        tokio::time::timeout(Duration::from_secs(5), task2)
            .await
            .expect("1-rank stops")
            .expect("join 1-rank");
        wait_ports_free().await;
        let (status, why) = post(&format!("fault/{worker_name}/restart-publisher")).await;
        assert_eq!(status, 503, "{why}");
        assert!(why.contains(&format!("{worker_name}: ")), "{why}");
        assert!(!why.contains(&format!("{worker_name}:r0: ")), "{why}");

        let (stop3, task3, new_ranks) = spawn_grpc(2).await;
        let (status, body) = post(&format!("fault/{worker_name}/restart-publisher")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&body).expect("json")["workers"]
                .as_array()
                .expect("workers")
                .len(),
            2
        );
        assert!(new_ranks.iter().all(|r| r.fault_status().generation == 1));

        // 4. Stopping one rank within the active 2-rank group STILL returns 503.
        new_ranks[0].stop_for_test();
        tokio::time::timeout(Duration::from_secs(2), async {
            while new_ranks[0].is_live() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("rank 0 stops");
        let (status, why) = post(&format!("fault/{worker_name}/restart-publisher")).await;
        assert_eq!(status, 503, "{why}");
        assert!(why.contains(&format!("{worker_name}:r0: ")), "{why}");
        assert!(!why.contains(&format!("{worker_name}:r1: ")), "{why}");
        assert!(!why.contains(&format!("{worker_name}: restart")), "{why}");
        assert_eq!(new_ranks[1].fault_status().generation, 2);

        let _ = stop3.send(());
        tokio::time::timeout(Duration::from_secs(5), task3)
            .await
            .expect("2-rank replacement stops")
            .expect("join 2-rank replacement");
        let _ = admin_stop.send(());
        tokio::time::timeout(Duration::from_secs(5), admin_server)
            .await
            .expect("admin stops")
            .expect("admin join ok");
    }

    #[tokio::test]
    async fn a_draining_grpc_worker_cannot_hide_a_stopped_same_port_replacement_and_resume_unblocks_drain(
    ) {
        let admin_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind admin");
        let admin_port = admin_listener.local_addr().expect("admin addr").port();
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

        let port = kv_zmq::alloc_non_ephemeral_port(1);
        let listener1 = TcpListener::bind(("127.0.0.1", port))
            .await
            .expect("bind g1");
        let worker_name = format!("grpc:{port}");
        let cfg = Arc::new(Config {
            realistic: true,
            grpc_base_port: port,
            grpc_count: 1,
            grpc_dp_size: 1,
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
        let g1 = tokio::time::timeout(Duration::from_secs(5), async {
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
        .expect("g1 registers");

        let channel = Channel::from_shared(format!("http://127.0.0.1:{port}"))
            .expect("uri")
            .connect()
            .await
            .expect("connect g1");
        let mut client = TokenSpeedSchedulerClient::new(channel);
        let mut stream = client
            .generate(ts::GenerateRequest {
                request_id: "draining-req".to_string(),
                tokenized: Some(ts::TokenizedInput {
                    input_ids: vec![1, 2, 3, 4],
                    ..Default::default()
                }),
                sampling_params: Some(ts::SamplingParams {
                    max_new_tokens: Some(40),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            })
            .await
            .expect("start streaming generate")
            .into_inner();
        fn record_frame(
            frame: ts::GenerateResponse,
            chunk_tokens: &mut usize,
            completes: &mut Vec<(String, u32, usize)>,
        ) {
            match frame.response {
                Some(ts::generate_response::Response::Chunk(chunk)) => {
                    assert!(completes.is_empty(), "chunk after complete: {chunk:?}");
                    *chunk_tokens += chunk.token_ids.len();
                }
                Some(ts::generate_response::Response::Complete(complete)) => {
                    completes.push((
                        complete.finish_reason,
                        complete.completion_tokens,
                        complete.output_ids.len(),
                    ));
                }
                other => panic!("unexpected generate frame: {other:?}"),
            }
        }
        let mut chunk_tokens = 0usize;
        let mut completes = Vec::new();
        let first = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("first chunk")
            .expect("stream ok")
            .expect("first frame before pause");
        record_frame(first, &mut chunk_tokens, &mut completes);
        assert!(
            chunk_tokens > 0 && completes.is_empty(),
            "paused mid-stream"
        );
        assert_eq!(post(&format!("fault/{worker_name}/pause")).await.0, 200);
        assert!(g1.fault_status().paused);

        let _ = stop1.send(());
        let listener2 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(l) = TcpListener::bind(("127.0.0.1", port)).await {
                    return l;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("g1 drops listener before drain ends");
        assert!(g1.is_live() && !task1.is_finished());

        let (stop2, stopped2) = oneshot::channel::<()>();
        #[expect(clippy::disallowed_methods, reason = "joined before returning")]
        let task2 = tokio::spawn(serve_with_listener_until(
            Arc::clone(&cfg),
            listener2,
            async move {
                let _ = stopped2.await;
            },
        ));
        let g2 = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let found: Vec<Engine> = engine::fleet_engines()
                    .into_iter()
                    .filter(|e| e.name() == worker_name && e.is_live())
                    .collect();
                if found.len() == 2 {
                    return found.into_iter().last().expect("g2");
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("g2 registers");
        let _ = stop2.send(());
        tokio::time::timeout(Duration::from_secs(5), task2)
            .await
            .expect("g2 stops")
            .expect("join g2");
        assert!(!g2.is_live() && g1.is_live());

        let (s_one, why_one) = post(&format!("fault/{worker_name}/restart-publisher")).await;
        assert_eq!(s_one, 503, "{why_one}");
        assert!(why_one.contains(&format!("{worker_name}: ")), "{why_one}");
        assert_eq!(g1.fault_status().generation, 0);

        let (s_all, all_body) = get("fault/all").await;
        assert_eq!(s_all, 200, "{all_body}");
        let all_json: serde_json::Value = serde_json::from_str(&all_body).expect("json");
        let rows: Vec<_> = all_json["workers"]
            .as_array()
            .expect("workers")
            .iter()
            .filter(|w| w["worker"] == worker_name)
            .collect();
        assert_eq!(rows.len(), 1, "{all_body}");
        assert_eq!(
            rows[0]["paused"], false,
            "fault/all must select stopped g2, not paused draining g1: {all_body}"
        );

        let (s_res, res_body) = post(&format!("fault/{worker_name}/resume")).await;
        assert_eq!(s_res, 200, "{res_body}");
        tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(frame) = stream.message().await.expect("draining chunk") {
                record_frame(frame, &mut chunk_tokens, &mut completes);
            }
        })
        .await
        .expect("draining stream finishes after resume");
        assert_eq!(chunk_tokens, 40, "all 40 streamed tokens must arrive");
        assert_eq!(
            completes,
            vec![("length".to_string(), 40, 40)],
            "exactly one terminal Complete with finish_reason=length and 40 tokens before EOF"
        );
        tokio::time::timeout(Duration::from_secs(5), task1)
            .await
            .expect("g1 finishes drain")
            .expect("join g1");
        assert!(!g1.is_live());

        let _ = admin_stop.send(());
        tokio::time::timeout(Duration::from_secs(5), admin_server)
            .await
            .expect("admin stops")
            .expect("admin join ok");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dp_group_registers_all_ranks_atomically_under_one_group() {
        use std::{
            collections::BTreeMap,
            sync::{
                atomic::{AtomicBool, AtomicU64, Ordering},
                mpsc as std_mpsc,
            },
        };

        const MAX_STALLED_SCANS: usize = 50_000;
        type ReaderOutcome = (Option<(u64, usize, usize)>, usize);
        struct ReaderGuard {
            done: Arc<AtomicBool>,
            handle: Option<std::thread::JoinHandle<ReaderOutcome>>,
        }
        impl ReaderGuard {
            fn finish(mut self) -> ReaderOutcome {
                self.done.store(true, Ordering::Release);
                self.handle
                    .take()
                    .expect("reader running")
                    .join()
                    .expect("reader thread")
            }
        }
        impl Drop for ReaderGuard {
            fn drop(&mut self) {
                self.done.store(true, Ordering::Release);
                if let Some(handle) = self.handle.take() {
                    let _ = handle.join();
                }
            }
        }

        let cfg = Config {
            realistic: true,
            grpc_dp_size: 2,
            ..Config::default()
        };
        let w = "grpc:dp-atomic-group";
        let g1 = Rank::spawn_all(&cfg, w);
        assert_eq!(g1.len(), 2);
        let group_of = |r: &Rank| engine::locked(r.engine.controls()).group;
        let id1 = group_of(&g1[0]);
        assert!(id1 > 0 && group_of(&g1[1]) == id1);
        let g2 = Rank::spawn_all(&cfg, w);
        assert_eq!(g2.len(), 2);
        let id2 = group_of(&g2[0]);
        assert!(id2 > id1 && group_of(&g2[1]) == id2);
        for r in g1.iter().chain(g2.iter()) {
            r.engine.retire_from_oracle();
        }

        let race = "grpc:dp-atomic-race";
        let r0 = format!("{race}:r0");
        let r1 = format!("{race}:r1");
        let initial = Rank::spawn_all(&cfg, race);
        assert_eq!(initial.len(), 2);
        let initial_group = group_of(&initial[0]);
        assert_eq!(group_of(&initial[1]), initial_group);

        let done = Arc::new(AtomicBool::new(false));
        let want = Arc::new(AtomicU64::new(0));
        let (seen_tx, seen_rx) = std_mpsc::channel::<Result<u64, u64>>();
        let (t_done, t_want, t_r0, t_r1) =
            (Arc::clone(&done), Arc::clone(&want), r0.clone(), r1.clone());
        let reader = ReaderGuard {
            done: Arc::clone(&done),
            handle: Some(std::thread::spawn(move || {
                let mut partial = None;
                let mut last_sent = 0u64;
                let mut replacement_scans = 0usize;
                let mut stalled = 0usize;
                while !t_done.load(Ordering::Acquire) {
                    let mut groups: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
                    for e in engine::fleet_engines() {
                        let name = e.name();
                        if name == t_r0 || name == t_r1 {
                            let g = engine::locked(e.controls()).group;
                            let counts = groups.entry(g).or_default();
                            if name == t_r0 {
                                counts.0 += 1;
                            } else {
                                counts.1 += 1;
                            }
                        }
                    }
                    let newest = groups.keys().next_back().copied().unwrap_or(0);
                    for (&g, &(c0, c1)) in &groups {
                        if (c0, c1) != (1, 1) && partial.is_none() {
                            partial = Some((g, c0, c1));
                        }
                    }
                    if newest > initial_group {
                        replacement_scans += 1;
                    }
                    if newest > last_sent {
                        last_sent = newest;
                        let _ = seen_tx.send(Ok(newest));
                    }
                    let wanted = t_want.load(Ordering::Acquire);
                    if wanted > 0 && newest < wanted {
                        stalled += 1;
                        if stalled >= MAX_STALLED_SCANS {
                            let _ = seen_tx.send(Err(newest));
                            break;
                        }
                    } else {
                        stalled = 0;
                    }
                }
                (partial, replacement_scans)
            })),
        };

        let mut last_obs = 0u64;
        let mut wait_seen = |target: u64| -> u64 {
            if last_obs >= target {
                return last_obs;
            }
            want.store(target, Ordering::Release);
            loop {
                match seen_rx.recv() {
                    Ok(Ok(seen)) => {
                        last_obs = seen;
                        if seen >= target {
                            want.store(0, Ordering::Release);
                            return seen;
                        }
                    }
                    Ok(Err(newest)) => {
                        panic!(
                            "reader did not observe target group {target} in fleet after {MAX_STALLED_SCANS} scans (newest={newest})"
                        );
                    }
                    Err(_) => {
                        panic!("reader thread exited before observing target group {target}");
                    }
                }
            }
        };

        assert_eq!(wait_seen(initial_group), initial_group);
        let mut prev = initial;
        for i in 0..64 {
            let next = Rank::spawn_all(&cfg, race);
            let next_group = group_of(&next[0]);
            assert_eq!(next_group, group_of(&next[1]));
            assert!(next_group > group_of(&prev[0]));
            if i == 0 {
                assert!(wait_seen(next_group) >= next_group);
            }
            for r in &prev {
                r.engine.retire_from_oracle();
            }
            prev = next;
        }
        let final_group = group_of(&prev[0]);
        let final_seen = wait_seen(final_group);
        let (partial, replacement_scans) = reader.finish();
        assert_eq!(partial, None, "partial DP group observed in fleet snapshot");
        assert_eq!(final_seen, final_group);
        assert!(final_seen > initial_group);
        assert!(
            replacement_scans > 0,
            "reader must observe replacement groups"
        );
        for r in &prev {
            r.engine.retire_from_oracle();
        }
    }

    #[tokio::test]
    async fn serve_on_prebinds_and_serves_kv_replay_on_valid_ports() {
        use zeromq::{
            prelude::{Socket, SocketRecv, SocketSend},
            DealerSocket, ZmqMessage,
        };

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let pub_port = kv_zmq::alloc_non_ephemeral_port(2);
        let replay_port = pub_port + 1;
        let cfg = Config {
            realistic: true,
            grpc_base_port: addr.port(),
            grpc_count: 1,
            kv_events_zmq_base_port: Some(pub_port),
            kv_events_zmq_replay_base_port: Some(replay_port),
            ..Config::default()
        };
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "test stops and joins the worker task"
        )]
        let worker = tokio::spawn(async move {
            serve_with_listener_until(Arc::new(cfg), listener, async move {
                let _ = stopped.await;
            })
            .await;
            (
                std::net::TcpListener::bind(("127.0.0.1", pub_port)).is_ok(),
                std::net::TcpListener::bind(("127.0.0.1", replay_port)).is_ok(),
            )
        });

        let endpoint = format!("tcp://127.0.0.1:{replay_port}");
        let mut dealer = DealerSocket::new();
        tokio::time::timeout(Duration::from_secs(2), async {
            while dealer.connect(&endpoint).await.is_err() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dealer connects to prebound replay port");
        let mut req = ZmqMessage::from(Vec::new());
        req.push_back(0u64.to_be_bytes().to_vec().into());
        dealer.send(req).await.expect("send replay probe");
        let reply = tokio::time::timeout(Duration::from_secs(2), dealer.recv())
            .await
            .expect("replay reply before timeout")
            .expect("replay reply ok");
        assert_eq!(reply.get(2).map(|f| f.as_ref()), Some(&[0xff; 8][..]));

        let _ = stop.send(());
        let (pub_free, replay_free) = tokio::time::timeout(Duration::from_secs(5), worker)
            .await
            .expect("worker stops before timeout")
            .expect("worker task ok");
        assert!(pub_free, "PUB port must unbind before serve_on returns");
        assert!(
            replay_free,
            "ROUTER port must unbind before serve_on returns"
        );
        drop(dealer);
    }

    #[tokio::test]
    async fn an_open_watch_ends_when_the_worker_stops() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let (stop, stopped) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "the test joins the server's task: its drain is what it checks"
        )]
        let server = tokio::spawn(serve_with_listener_until(
            Arc::new(Config::default()),
            listener,
            async move {
                let _ = stopped.await;
            },
        ));
        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let mut health = HealthClient::new(channel);
        let mut watch = health
            .watch(HealthCheckRequest {
                service: String::new(),
            })
            .await
            .expect("watch")
            .into_inner();
        assert_eq!(next(&mut watch).await, ServingStatus::Serving);

        stop.send(()).expect("the server waits for the stop");
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the drain finishes with a watch open")
            .expect("the server task");
        assert_eq!(next(&mut watch).await, ServingStatus::NotServing);
        let end = tokio::time::timeout(Duration::from_secs(5), watch.message())
            .await
            .expect("the watch ends in time")
            .expect("a clean end of the stream");
        assert!(end.is_none(), "the watch did not end: {end:?}");
    }

    #[tokio::test]
    async fn the_standard_health_service_follows_the_serving_override() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "the server serves until the test process exits"
        )]
        let _server = tokio::spawn(serve_with_listener(Arc::new(Config::default()), listener));
        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let mut health = HealthClient::new(channel.clone());
        let mut scheduler = TokenSpeedSchedulerClient::new(channel);
        let scheduler_service = service_name(SchedulerWire::TokenSpeed);

        let probe = health.clone();
        let check = |service: &str| {
            let request = HealthCheckRequest {
                service: service.to_string(),
            };
            let mut probe = probe.clone();
            async move {
                probe
                    .check(request)
                    .await
                    .map(|response| response.into_inner().status())
            }
        };
        assert_eq!(check("").await.expect("check"), ServingStatus::Serving);
        assert_eq!(
            check(scheduler_service).await.expect("check"),
            ServingStatus::Serving
        );
        assert_eq!(
            check("not.a.Service").await.expect_err("unknown").code(),
            Code::NotFound
        );

        let mut watch = health
            .watch(HealthCheckRequest {
                service: String::new(),
            })
            .await
            .expect("watch")
            .into_inner();
        assert_eq!(next(&mut watch).await, ServingStatus::Serving);

        // The override map is process-wide and keyed by port: restore the entry on the way out, or
        // a later test drawing the same port would start out not serving.
        struct Restore(Arc<WorkerOverrides>);
        impl Drop for Restore {
            fn drop(&mut self) {
                self.0.set_serving(true);
            }
        }
        let overrides = for_port(addr.port());
        let _restore = Restore(Arc::clone(&overrides));
        overrides.set_serving(false);
        assert_eq!(check("").await.expect("check"), ServingStatus::NotServing);
        assert_eq!(
            check(scheduler_service).await.expect("check"),
            ServingStatus::NotServing
        );
        assert_eq!(next(&mut watch).await, ServingStatus::NotServing);
        let own = scheduler
            .health_check(ts::HealthCheckRequest::default())
            .await
            .expect("the scheduler's own health check")
            .into_inner();
        assert!(!own.healthy, "the two health answers disagree: {own:?}");

        let mut unknown = health
            .watch(HealthCheckRequest {
                service: "not.a.Service".to_string(),
            })
            .await
            .expect("watch")
            .into_inner();
        assert_eq!(next(&mut unknown).await, ServingStatus::ServiceUnknown);
    }

    #[tokio::test]
    async fn the_tokenspeed_encode_role_reports_health_under_the_encoder_name() {
        let check = |addr: std::net::SocketAddr, service: &str| {
            let request = HealthCheckRequest {
                service: service.to_string(),
            };
            async move {
                let channel = Channel::from_shared(format!("http://{addr}"))
                    .expect("endpoint")
                    .connect()
                    .await
                    .expect("connect");
                HealthClient::new(channel)
                    .check(request)
                    .await
                    .map(|response| response.into_inner().status())
            }
        };
        let encoder_service = <tokenspeed::EncoderServer as NamedService>::NAME;
        let scheduler_service = service_name(SchedulerWire::TokenSpeed);
        let serve = |role: Option<Role>| async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let addr = listener.local_addr().expect("local addr");
            let cfg = Config {
                grpc_wire: SchedulerWire::TokenSpeed,
                role,
                ..Config::default()
            };
            #[expect(
                clippy::disallowed_methods,
                reason = "the server serves until the test process exits"
            )]
            let _server = tokio::spawn(serve_with_listener(Arc::new(cfg), listener));
            addr
        };

        let encode = serve(Some(Role::Encode)).await;
        assert_eq!(
            check(encode, "").await.expect("check"),
            ServingStatus::Serving
        );
        assert_eq!(
            check(encode, encoder_service).await.expect("check"),
            ServingStatus::Serving
        );
        assert_eq!(
            check(encode, scheduler_service)
                .await
                .expect_err("unknown")
                .code(),
            Code::NotFound
        );

        let plain = serve(None).await;
        assert_eq!(
            check(plain, scheduler_service).await.expect("check"),
            ServingStatus::Serving
        );
        assert_eq!(
            check(plain, encoder_service)
                .await
                .expect_err("unknown")
                .code(),
            Code::NotFound
        );
    }

    #[tokio::test]
    async fn health_service_names_match_every_wire_and_role_on_check_and_watch() {
        let ts_sched = service_name(SchedulerWire::TokenSpeed);
        let ts_enc = <tokenspeed::EncoderServer as NamedService>::NAME;
        let vllm_svc = service_name(SchedulerWire::Vllm);
        let sg_sched = service_name(SchedulerWire::Sglang);
        let sg_enc = <sglang::EncoderServer as NamedService>::NAME;
        let trt_svc = service_name(SchedulerWire::Trtllm);

        let table: &[(SchedulerWire, Option<Role>, &[&str])] = &[
            (SchedulerWire::TokenSpeed, None, &["", ts_sched]),
            (
                SchedulerWire::TokenSpeed,
                Some(Role::Prefill),
                &["", ts_sched],
            ),
            (
                SchedulerWire::TokenSpeed,
                Some(Role::Decode),
                &["", ts_sched],
            ),
            (SchedulerWire::TokenSpeed, Some(Role::Encode), &["", ts_enc]),
            (SchedulerWire::Vllm, None, &["", vllm_svc]),
            (SchedulerWire::Vllm, Some(Role::Prefill), &["", vllm_svc]),
            (SchedulerWire::Vllm, Some(Role::Decode), &["", vllm_svc]),
            (SchedulerWire::Vllm, Some(Role::Encode), &["", vllm_svc]),
            (SchedulerWire::Sglang, None, &["", sg_sched]),
            (SchedulerWire::Sglang, Some(Role::Prefill), &["", sg_sched]),
            (SchedulerWire::Sglang, Some(Role::Decode), &["", sg_sched]),
            (
                SchedulerWire::Sglang,
                Some(Role::Encode),
                &["", sg_sched, sg_enc],
            ),
            (SchedulerWire::Trtllm, None, &["", trt_svc]),
            (SchedulerWire::Trtllm, Some(Role::Prefill), &["", trt_svc]),
            (SchedulerWire::Trtllm, Some(Role::Decode), &["", trt_svc]),
            (SchedulerWire::Trtllm, Some(Role::Encode), &["", trt_svc]),
        ];
        for &(wire, role, expected) in table {
            assert_eq!(
                health_service_names(wire, role),
                expected,
                "wire={wire:?} role={role:?}"
            );
        }

        let start = |role: Option<Role>| async move {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            let addr = listener.local_addr().expect("local addr");
            let (stop, stopped) = oneshot::channel::<()>();
            let cfg = Config {
                grpc_wire: SchedulerWire::Sglang,
                role,
                ..Config::default()
            };
            #[expect(
                clippy::disallowed_methods,
                reason = "the test stops and joins each server before returning"
            )]
            let task = tokio::spawn(serve_with_listener_until(
                Arc::new(cfg),
                listener,
                async move {
                    let _ = stopped.await;
                },
            ));
            (addr, stop, task)
        };

        let (encode_addr, stop_encode, encode_task) = start(Some(Role::Encode)).await;
        {
            let channel = Channel::from_shared(format!("http://{encode_addr}"))
                .expect("endpoint")
                .connect()
                .await
                .expect("connect");
            let mut health = HealthClient::new(channel);
            for known in ["", sg_sched, sg_enc] {
                let checked = health
                    .check(HealthCheckRequest {
                        service: known.to_string(),
                    })
                    .await
                    .expect("known check")
                    .into_inner();
                assert_eq!(checked.status(), ServingStatus::Serving, "check {known:?}");
                let mut watched = health
                    .watch(HealthCheckRequest {
                        service: known.to_string(),
                    })
                    .await
                    .expect("known watch")
                    .into_inner();
                assert_eq!(
                    next(&mut watched).await,
                    ServingStatus::Serving,
                    "watch {known:?}"
                );
            }
            let unknown_check = health
                .check(HealthCheckRequest {
                    service: vllm_svc.to_string(),
                })
                .await
                .expect_err("unknown check");
            assert_eq!(unknown_check.code(), Code::NotFound);
            let mut unknown_watch = health
                .watch(HealthCheckRequest {
                    service: vllm_svc.to_string(),
                })
                .await
                .expect("unknown watch")
                .into_inner();
            assert_eq!(
                next(&mut unknown_watch).await,
                ServingStatus::ServiceUnknown
            );
        }
        let _ = stop_encode.send(());
        tokio::time::timeout(Duration::from_secs(10), encode_task)
            .await
            .expect("encode server stops")
            .expect("encode task ok");

        for role in [None, Some(Role::Prefill), Some(Role::Decode)] {
            let (addr, stop, task) = start(role).await;
            {
                let channel = Channel::from_shared(format!("http://{addr}"))
                    .expect("endpoint")
                    .connect()
                    .await
                    .expect("connect");
                let mut health = HealthClient::new(channel);
                for known in ["", sg_sched] {
                    let checked = health
                        .check(HealthCheckRequest {
                            service: known.to_string(),
                        })
                        .await
                        .expect("known check")
                        .into_inner();
                    assert_eq!(checked.status(), ServingStatus::Serving);
                    let mut watched = health
                        .watch(HealthCheckRequest {
                            service: known.to_string(),
                        })
                        .await
                        .expect("known watch")
                        .into_inner();
                    assert_eq!(next(&mut watched).await, ServingStatus::Serving);
                }
                let err = health
                    .check(HealthCheckRequest {
                        service: sg_enc.to_string(),
                    })
                    .await
                    .expect_err("non-encode sglang must reject SglangEncoder");
                assert_eq!(err.code(), Code::NotFound, "role={role:?}");
                let mut unknown_watch = health
                    .watch(HealthCheckRequest {
                        service: sg_enc.to_string(),
                    })
                    .await
                    .expect("unknown watch")
                    .into_inner();
                assert_eq!(
                    next(&mut unknown_watch).await,
                    ServingStatus::ServiceUnknown,
                    "role={role:?}"
                );
            }
            let _ = stop.send(());
            tokio::time::timeout(Duration::from_secs(10), task)
                .await
                .expect("sglang server stops")
                .expect("sglang task ok");
        }
    }

    #[tokio::test]
    async fn health_reports_per_port_32_hex_instance_id_and_rotates_on_restart() {
        fn assert_32_hex(id: &str) {
            assert_eq!(id.len(), 32, "instance id must be 32 hex chars: {id:?}");
            assert!(
                id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
                "instance id must be lowercase hex: {id:?}"
            );
        }

        let start_on = |listener: TcpListener| {
            let addr = listener.local_addr().expect("local addr");
            let (stop, stopped) = oneshot::channel::<()>();
            #[expect(
                clippy::disallowed_methods,
                reason = "the test stops and joins each server before returning"
            )]
            let task = tokio::spawn(serve_with_listener_until(
                Arc::new(Config::default()),
                listener,
                async move {
                    let _ = stopped.await;
                },
            ));
            (addr, stop, task)
        };

        let socket_a = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind a")
            .into_std()
            .expect("std listener a");
        let first_listener_a =
            TcpListener::from_std(socket_a.try_clone().expect("clone listener a"))
                .expect("first listener a");
        let (addr_a, stop_a, task_a) = start_on(first_listener_a);
        let listener_b = TcpListener::bind("127.0.0.1:0").await.expect("bind b");
        let (addr_b, stop_b, task_b) = start_on(listener_b);

        let id_a = {
            let probe_a = smg_grpc_client::connect_channel(&format!("http://{addr_a}"))
                .await
                .expect("gateway channel a");
            let first = probe_a
                .probe_instance_id()
                .await
                .expect("probe a")
                .expect("mock must report smg-instance-id");
            assert_32_hex(&first);
            assert_eq!(
                probe_a
                    .probe_instance_id()
                    .await
                    .expect("repeat probe a")
                    .as_deref(),
                Some(first.as_str())
            );
            {
                struct Restore(Arc<WorkerOverrides>);
                impl Drop for Restore {
                    fn drop(&mut self) {
                        self.0.set_serving(true);
                    }
                }
                let restore = Restore(for_port(addr_a.port()));
                restore.0.set_serving(false);
                assert_eq!(
                    probe_a
                        .probe_instance_id()
                        .await
                        .expect("probe a while not serving")
                        .as_deref(),
                    Some(first.as_str())
                );
            }

            let channel = Channel::from_shared(format!("http://{addr_a}"))
                .expect("endpoint a")
                .connect()
                .await
                .expect("connect a");
            let mut health = HealthClient::new(channel);
            for known in ["", service_name(Config::default().grpc_wire)] {
                let checked = health
                    .check(HealthCheckRequest {
                        service: known.to_string(),
                    })
                    .await
                    .expect("known check");
                assert_eq!(
                    checked
                        .metadata()
                        .get(INSTANCE_ID_METADATA_KEY)
                        .and_then(|v| v.to_str().ok()),
                    Some(first.as_str()),
                    "check {known:?}"
                );
            }
            let unknown_err = health
                .check(HealthCheckRequest {
                    service: "not.a.Service".to_string(),
                })
                .await
                .expect_err("unknown check");
            assert_eq!(unknown_err.code(), Code::NotFound);
            assert!(
                unknown_err
                    .metadata()
                    .get(INSTANCE_ID_METADATA_KEY)
                    .is_none(),
                "Check NOT_FOUND must not carry smg-instance-id"
            );

            let watch_known = health
                .watch(HealthCheckRequest {
                    service: String::new(),
                })
                .await
                .expect("watch known");
            assert_eq!(
                watch_known
                    .metadata()
                    .get(INSTANCE_ID_METADATA_KEY)
                    .and_then(|v| v.to_str().ok()),
                Some(first.as_str())
            );
            let mut known_stream = watch_known.into_inner();
            assert_eq!(next(&mut known_stream).await, ServingStatus::Serving);

            let watch_unknown = health
                .watch(HealthCheckRequest {
                    service: "not.a.Service".to_string(),
                })
                .await
                .expect("watch unknown");
            assert_eq!(
                watch_unknown
                    .metadata()
                    .get(INSTANCE_ID_METADATA_KEY)
                    .and_then(|v| v.to_str().ok()),
                Some(first.as_str())
            );
            let mut unknown_stream = watch_unknown.into_inner();
            assert_eq!(
                next(&mut unknown_stream).await,
                ServingStatus::ServiceUnknown
            );
            first
        };

        let id_b = {
            let probe_b = smg_grpc_client::connect_channel(&format!("http://{addr_b}"))
                .await
                .expect("gateway channel b");
            let id = probe_b
                .probe_instance_id()
                .await
                .expect("probe b")
                .expect("second port must report smg-instance-id");
            assert_32_hex(&id);
            id
        };
        assert_ne!(
            id_a, id_b,
            "two ports in one process must report distinct ids"
        );

        let _ = stop_a.send(());
        tokio::time::timeout(Duration::from_secs(10), task_a)
            .await
            .expect("port a stops before restart")
            .expect("port a task ok");

        let restarted_listener = TcpListener::from_std(socket_a).expect("restarted listener a");
        let (restarted_addr, stop_a2, task_a2) = start_on(restarted_listener);
        assert_eq!(restarted_addr, addr_a);
        let id_a2 = {
            let probe_a2 = smg_grpc_client::connect_channel(&format!("http://{restarted_addr}"))
                .await
                .expect("gateway channel a2");
            let id = probe_a2
                .probe_instance_id()
                .await
                .expect("probe restarted a")
                .expect("restarted port must report smg-instance-id");
            assert_32_hex(&id);
            id
        };
        assert_ne!(
            id_a2, id_a,
            "restarting a mock on the same port must report a new smg-instance-id"
        );

        let _ = stop_a2.send(());
        let _ = stop_b.send(());
        tokio::time::timeout(Duration::from_secs(10), task_a2)
            .await
            .expect("restarted port a stops")
            .expect("restarted port a task ok");
        tokio::time::timeout(Duration::from_secs(10), task_b)
            .await
            .expect("port b stops")
            .expect("port b task ok");
    }

    #[tokio::test]
    async fn served_connections_have_nodelay_set() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut incoming = std::pin::pin!(connections(listener));
        let client = TcpStream::connect(addr).await.expect("connect");
        let accepted = incoming
            .next()
            .await
            .expect("a connection")
            .expect("accepted");
        assert!(
            accepted.nodelay().expect("nodelay"),
            "the accepted socket runs with Nagle on"
        );
        drop(client);
    }

    fn token(id: u32) -> engine::GenEvent {
        engine::GenEvent::Token {
            token_id: id,
            prompt_tokens: 4,
            cached_tokens: 0,
            scheduling: Vec::new(),
        }
    }

    fn done(tokens: u32) -> engine::GenEvent {
        engine::GenEvent::Done {
            finish_reason: "stop",
            prompt_tokens: 4,
            completion_tokens: tokens,
            cached_tokens: 0,
            scheduling: Vec::new(),
        }
    }

    fn chunk_ids(item: Option<Result<Frame, Status>>) -> Vec<u32> {
        match item.expect("an item").expect("ok") {
            Frame::Chunk(chunk) => chunk.token_ids,
            other @ Frame::Complete(_) => panic!("not a chunk: {other:?}"),
        }
    }

    fn scheduler_with_ranks(ranks: u16, port: u16) -> (MockScheduler, watch::Sender<bool>) {
        MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_dp_size: ranks,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Default::default()
            },
            port,
        )
    }

    fn generate_request(id: &str, pin: Option<i32>, max_new: u32) -> ts::GenerateRequest {
        ts::GenerateRequest {
            request_id: id.to_string(),
            tokenized: Some(ts::TokenizedInput {
                input_ids: vec![11, 12, 13, 14],
                ..Default::default()
            }),
            sampling_params: Some(ts::SamplingParams {
                max_new_tokens: Some(max_new),
                ..Default::default()
            }),
            stream: true,
            data_parallel_rank: pin,
            ..Default::default()
        }
    }

    fn admitted_on(request_id: &str) -> String {
        engine::records_since(0, usize::MAX)
            .into_iter()
            .find(|record| record.request_id == request_id)
            .unwrap_or_else(|| panic!("{request_id} was admitted"))
            .worker
    }

    #[tokio::test]
    async fn the_admin_fan_out_rpcs_answer_on_a_canned_worker() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "the server serves until the test process exits"
        )]
        let _server = tokio::spawn(serve_with_listener(Arc::new(Config::default()), listener));
        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let mut scheduler = TokenSpeedSchedulerClient::new(channel);

        let flushed = scheduler
            .flush_cache(common::FlushCacheRequest { timeout_s: 0.0 })
            .await
            .expect("flush")
            .into_inner();
        assert!(flushed.success, "{}", flushed.message);
        assert!(
            flushed.message.ends_with("cache cleared on 0 engine(s)"),
            "{}",
            flushed.message
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let traces = dir.path().join("traces");
        let started = scheduler
            .start_profile(common::StartProfileRequest {
                output_dir: Some(traces.display().to_string()),
                num_steps: Some(2),
                ..Default::default()
            })
            .await
            .expect("start")
            .into_inner();
        assert!(started.success, "{}", started.message);
        let stopped = scheduler
            .stop_profile(common::StopProfileRequest {})
            .await
            .expect("stop")
            .into_inner();
        assert!(stopped.success, "{}", stopped.message);
        let files: Vec<_> = fs::read_dir(&traces)
            .expect("the output directory")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1, "{}", stopped.message);
        assert!(stopped.message.ends_with(&files[0].display().to_string()));

        let again = scheduler
            .stop_profile(common::StopProfileRequest {})
            .await
            .expect("stop")
            .into_inner();
        assert!(!again.success, "a stop with no run in progress is refused");
        let status = AdminOps::find(&format!("grpc:{}", addr.port()))
            .expect("the worker's operations")
            .status();
        assert_eq!(status["flushes"], 1);
        assert_eq!(status["profiles_started"], 1);
        assert_eq!(status["profiles_stopped"], 1);
    }

    #[tokio::test]
    async fn a_flush_clears_every_rank_s_cache_on_a_realistic_worker() {
        let (service, _stop) = scheduler_with_ranks(2, 65_108);
        for (id, rank) in [("flush-r0", 0), ("flush-r1", 1)] {
            let mut request = generate_request(id, Some(rank), 2);
            request.tokenized = Some(ts::TokenizedInput {
                input_ids: vec![3; 64],
                ..Default::default()
            });
            let mut stream = service
                .generate(Request::new(request))
                .await
                .expect("accepted")
                .into_inner();
            while stream.next().await.is_some() {}
        }
        let cached = |service: &MockScheduler| -> Vec<usize> {
            service
                .ranks
                .iter()
                .map(|rank| rank.engine.cache_keys().len())
                .collect()
        };
        assert!(
            cached(&service).iter().all(|blocks| *blocks > 0),
            "both ranks cached the prompt: {:?}",
            cached(&service)
        );
        let flushed = service
            .flush_cache(Request::new(common::FlushCacheRequest { timeout_s: 0.0 }))
            .await
            .expect("flush")
            .into_inner();
        assert!(flushed.success, "{}", flushed.message);
        assert!(
            flushed.message.ends_with("cache cleared on 2 engine(s)"),
            "{}",
            flushed.message
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while cached(&service).iter().any(|blocks| *blocks > 0) {
            assert!(
                Instant::now() < deadline,
                "the caches did not clear: {:?}",
                cached(&service)
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn a_zero_limit_completes_with_no_output_token_on_a_realistic_worker() {
        let (service, _stop) = scheduler_with_ranks(1, 65_109);
        let mut stream = service
            .generate(Request::new(generate_request("score", None, 0)))
            .await
            .expect("accepted")
            .into_inner();
        let mut frames = Vec::new();
        while let Some(frame) = stream.next().await {
            frames.push(frame.expect("a frame"));
        }
        let [frame] = frames.as_slice() else {
            panic!("one complete frame, got {frames:?}");
        };
        let Some(ts::generate_response::Response::Complete(complete)) = &frame.response else {
            panic!("a complete frame, got {frame:?}");
        };
        assert!(complete.output_ids.is_empty(), "{complete:?}");
        assert_eq!(complete.finish_reason, "length");
        assert_eq!(complete.completion_tokens, 0);
        assert_eq!(complete.prompt_tokens, 4);
    }

    #[tokio::test]
    async fn a_pinned_request_runs_on_its_rank() {
        let (service, _stop) = scheduler_with_ranks(4, 65_101);
        let mut stream = service
            .generate(Request::new(generate_request("dp-pin-2", Some(2), 2)))
            .await
            .expect("accepted")
            .into_inner();
        while stream.next().await.is_some() {}
        assert_eq!(admitted_on("dp-pin-2"), "grpc:65101:r2");
        let refused = match service
            .generate(Request::new(generate_request("dp-pin-4", Some(4), 2)))
            .await
        {
            Err(status) => status,
            Ok(_) => panic!("a pin past the ranks was accepted"),
        };
        assert_eq!(refused.code(), Code::InvalidArgument);
        assert!(
            refused.message().contains("out of range [0, 4)"),
            "{refused}"
        );
    }

    #[tokio::test]
    async fn two_choices_stream_one_after_the_other_with_their_indexes_on_a_realistic_worker() {
        let (service, _stop) = scheduler_with_ranks(1, 65_110);
        let mut request = generate_request("two-choices", None, 2);
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(2),
            n: 2,
            ..Default::default()
        });
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        let mut frames = Vec::new();
        while let Some(frame) = stream.next().await {
            frames.push(frame.expect("a frame"));
        }
        let mut indexes = Vec::new();
        let mut completes = Vec::new();
        let mut outputs = Vec::new();
        for frame in &frames {
            match &frame.response {
                Some(ts::generate_response::Response::Chunk(chunk)) => indexes.push(chunk.index),
                Some(ts::generate_response::Response::Complete(complete)) => {
                    indexes.push(complete.index);
                    completes.push((
                        complete.index,
                        complete.completion_tokens,
                        complete.output_ids.len(),
                    ));
                    outputs.push(complete.output_ids.clone());
                }
                other => panic!("a chunk or a complete frame, got {other:?}"),
            }
        }
        assert_eq!(completes, vec![(0, 2, 2), (1, 2, 2)], "{frames:?}");
        assert_eq!(
            indexes,
            vec![0, 0, 0, 1, 1, 1],
            "two chunks then the complete per choice, in index order: {frames:?}"
        );
        assert_ne!(
            outputs[0], outputs[1],
            "the two choices differ by their seed: {outputs:?}"
        );
    }

    #[tokio::test]
    async fn an_abort_ends_every_choice_of_a_fanned_out_request_on_a_realistic_worker() {
        let (service, _stop) = scheduler_with_ranks(1, 65_111);
        let mut request = generate_request("two-choices-abort", None, 1_000);
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(1_000),
            n: 2,
            ..Default::default()
        });
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        let first = stream
            .next()
            .await
            .expect("a first frame")
            .expect("a frame");
        assert!(
            matches!(
                &first.response,
                Some(ts::generate_response::Response::Chunk(_))
            ),
            "{first:?}"
        );
        service
            .abort(Request::new(ts::AbortRequest {
                request_id: "two-choices-abort".to_string(),
                ..Default::default()
            }))
            .await
            .expect("aborted");
        let mut completes = Vec::new();
        while let Some(frame) = stream.next().await {
            if let Some(ts::generate_response::Response::Complete(complete)) =
                frame.expect("a frame").response
            {
                completes.push((complete.index, complete.finish_reason));
            }
        }
        assert_eq!(
            completes,
            vec![(0, "abort".to_string()), (1, "abort".to_string())],
            "each choice ends with its abort completion"
        );
        let load = service.ranks[0].engine.load();
        assert_eq!(
            (
                load.num_running_reqs,
                load.num_waiting_reqs,
                load.num_used_tokens
            ),
            (0, 0, 0),
            "the engine holds nothing of the request: {load:?}"
        );
    }

    #[tokio::test]
    async fn a_later_choice_settles_its_prompt_at_the_engines_first_token_not_at_its_turn() {
        let (service, _stop) = scheduler_with_ranks(1, 65_112);
        let mut request = generate_request("two-choices-pending", None, 2);
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(2),
            n: 2,
            ..Default::default()
        });
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        let mut first_choice = Vec::new();
        while first_choice.len() < 3 {
            let frame = stream.next().await.expect("a frame").expect("a frame");
            first_choice.push(frame);
        }
        assert!(
            matches!(
                &first_choice[2].response,
                Some(ts::generate_response::Response::Complete(complete)) if complete.index == 0
            ),
            "{:?}",
            first_choice[2]
        );
        assert_eq!(
            service.ranks[0].prefill_pending.load(Ordering::Relaxed),
            0,
            "the second choice's prompt settled at the engine's first token, before its turn"
        );
        while stream.next().await.is_some() {}
        assert_eq!(
            service.ranks[0].prefill_pending.load(Ordering::Relaxed),
            0,
            "nothing left pending"
        );
    }

    #[test]
    fn a_settled_later_choice_stops_waking_the_stream_until_its_turn() {
        struct Wakes(AtomicUsize);
        impl std::task::Wake for Wakes {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        const TOKENS: usize = 32;
        let mut counts = Vec::new();
        for choices in [1usize, 4, 16] {
            let pending = Arc::new(AtomicU64::new(choices as u64));
            let mut engines = Vec::new();
            let mut relays = Vec::new();
            let mut streams = VecDeque::new();
            for index in 0..choices {
                let (to_relay, from_engine) = mpsc::unbounded_channel();
                let (to_frames, frames) = mpsc::unbounded_channel();
                relays.push(ChoiceRelay {
                    from_engine: Some(from_engine),
                    to_frames: Some(to_frames),
                    share: PrefillShare(Some((Arc::clone(&pending), 1))),
                });
                streams.push_back(generate_stream(
                    frames,
                    PrefillShare(None),
                    true,
                    None,
                    index as u32,
                ));
                engines.push(to_relay);
            }
            let mut fan_out = FanOut {
                relays,
                streams,
                current: None,
            };
            let wakes = Arc::new(Wakes(AtomicUsize::new(0)));
            let waker = std::task::Waker::from(Arc::clone(&wakes));
            let mut cx = Context::from_waker(&waker);
            let mut read = 0;
            assert!(fan_out.poll_next_unpin(&mut cx).is_pending());
            for token_id in 0..TOKENS as u32 {
                for engine in &engines {
                    engine
                        .send(engine::GenEvent::Token {
                            token_id,
                            prompt_tokens: 1,
                            cached_tokens: 0,
                            scheduling: Vec::new(),
                        })
                        .expect("the relay reads");
                }
                while let Poll::Ready(Some(frame)) = fan_out.poll_next_unpin(&mut cx) {
                    frame.expect("a chunk");
                    read += 1;
                }
            }
            assert_eq!(
                read, TOKENS,
                "the first choice streams each token as it comes"
            );
            assert_eq!(pending.load(Ordering::Relaxed), 0, "every prompt settled");
            counts.push((choices, wakes.0.load(Ordering::Relaxed)));
            drop(engines);
            while let Poll::Ready(Some(_)) = fan_out.poll_next_unpin(&mut cx) {}
            assert!(
                fan_out.current.is_none() && fan_out.streams.is_empty(),
                "every choice read"
            );
        }
        let expected: Vec<_> = [1usize, 4, 16]
            .into_iter()
            .map(|choices| (choices, 2 * TOKENS + 2 * (choices - 1)))
            .collect();
        assert_eq!(
            counts, expected,
            "the wakes of the stream by its count of choices"
        );
    }

    #[tokio::test]
    async fn the_first_cut_ends_a_fanned_out_request_before_the_next_choice_is_read() {
        let (service, _stop) = scheduler_with_ranks(1, 65_113);
        service.ranks[0]
            .engine
            .fault_fail(Some(RequestFault {
                status: 503,
                stall: Duration::ZERO,
                after_tokens: Some(1),
                finish_error: true,
                error: None,
                scope: FaultScope::Requests(1),
            }))
            .expect("armed");
        let mut request = generate_request("two-choices-cut", None, 4);
        request.stream = false;
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(4),
            n: 2,
            ..Default::default()
        });
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        let mut completes = Vec::new();
        while let Some(frame) = stream.next().await {
            match frame.expect("a frame").response {
                Some(ts::generate_response::Response::Complete(complete)) => {
                    completes.push((complete.index, complete.finish_reason));
                }
                other => panic!("a complete frame alone on a non-streaming request, got {other:?}"),
            }
        }
        assert_eq!(
            completes,
            vec![(0, "error".to_string())],
            "the first choice's cut ends the stream"
        );
        assert_eq!(
            service.ranks[0].engine.fault_status().cut_total,
            1,
            "one cut, counted once"
        );
    }

    #[tokio::test]
    async fn an_armed_finish_error_with_no_cutoff_cuts_before_the_first_token() {
        let (service, _stop) = scheduler_with_ranks(1, 65_118);
        let engine = &service.ranks[0].engine;
        let fault = RequestFault {
            status: 0,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: true,
            error: None,
            scope: FaultScope::Requests(1),
        };
        engine.fault_fail(Some(fault)).expect("armed");
        let request = generate_request("no-cutoff", None, 4);
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        let frame = stream.next().await.expect("a frame").expect("a frame");
        match frame.response {
            Some(ts::generate_response::Response::Complete(complete)) => {
                assert_eq!(complete.finish_reason, "error");
            }
            other => panic!("the cut comes before any token, got {other:?}"),
        }
        assert_eq!(engine.fault_status().cut_total, 1);
    }

    #[tokio::test]
    async fn an_armed_finish_error_ends_an_aborted_prefill_prompt_with_error() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                role: Some(Role::Prefill),
                prefill_engine: true,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Default::default()
            },
            65_152,
        );
        let engine = &service.ranks[0].engine;
        engine.pause();
        engine
            .fault_fail(Some(RequestFault {
                status: 503,
                stall: Duration::ZERO,
                after_tokens: Some(1),
                finish_error: true,
                error: None,
                scope: FaultScope::Requests(1),
            }))
            .expect("armed");
        let mut request = generate_request("aborted-prompt-side", None, 4);
        request.kv_bootstrap_info = Some(ts::KvBootstrapInfo {
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: 8998,
            bootstrap_room: 7,
        });
        let stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        service.abort_everywhere("aborted-prompt-side");
        let frames: Vec<_> = stream.collect().await;
        let [Ok(ts::GenerateResponse {
            response: Some(ts::generate_response::Response::Complete(complete)),
            ..
        })] = &frames[..]
        else {
            panic!("the prompt side's completion alone: {frames:?}");
        };
        assert_eq!(
            complete.finish_reason, "error",
            "the word of the counted cut"
        );
        assert_eq!(engine.fault_status().cut_total, 1, "one cut, counted once");
    }

    #[tokio::test(start_paused = true)]
    async fn abort_on_rank_zero_leaves_rank_one_gen_throughput_untouched() {
        let (service, _stop) = scheduler_with_ranks(2, 65_418);
        let rank1_tp = || async {
            TokenSpeedScheduler::get_loads(&service, Request::new(Default::default()))
                .await
                .expect("loads")
                .into_inner()
                .loads[1]
                .gen_throughput
        };
        let finish = |frames: Vec<Result<ts::GenerateResponse, Status>>| match frames.last() {
            Some(Ok(ts::GenerateResponse {
                response: Some(ts::generate_response::Response::Complete(c)),
                ..
            })) => c.finish_reason.clone(),
            other => panic!("expected Complete, got {other:?}"),
        };
        let req = |id, rank, max_new| Request::new(generate_request(id, Some(rank), max_new));
        let warm = TokenSpeedScheduler::generate(&service, req("r1-warm", 1, 4))
            .await
            .expect("rank 1")
            .into_inner();
        let frames: Vec<_> = tokio::time::timeout(Duration::from_secs(5), warm.collect())
            .await
            .expect("rank 1 finished");
        assert_eq!(finish(frames), "length");
        tokio::time::sleep(Duration::from_millis(7)).await;
        let before = rank1_tp().await;
        assert!(before > 0.0);

        service.ranks[0].engine.pause();
        let on_rank0 = TokenSpeedScheduler::generate(&service, req("r0-aborted", 0, 6))
            .await
            .expect("rank 0")
            .into_inner();
        tokio::time::sleep(Duration::from_millis(9)).await;
        let abort_req = ts::AbortRequest {
            request_id: "r0-aborted".to_string(),
            ..Default::default()
        };
        TokenSpeedScheduler::abort(&service, Request::new(abort_req))
            .await
            .expect("abort rpc");
        let frames: Vec<_> = tokio::time::timeout(Duration::from_secs(5), on_rank0.collect())
            .await
            .expect("rank 0 aborted");
        assert_eq!(finish(frames), "abort");
        tokio::time::sleep(Duration::from_millis(11)).await;
        let after = rank1_tp().await;
        assert_eq!(after.to_bits(), before.to_bits(), "{before} -> {after}");
    }

    async fn fence(e: &Engine) {
        let n = e.fault_status().restarts;
        e.restart_publisher().await.expect("restart applied");
        assert!(e.fault_status().restarts > n);
    }

    async fn pause(e: &Engine) {
        e.pause();
        fence(e).await;
    }

    fn triple(e: &Engine) -> (i32, i32, i32) {
        let s = e.load();
        (s.num_running_reqs, s.num_waiting_reqs, s.num_used_tokens)
    }

    async fn open_ts(
        svc: &MockScheduler,
        id: &str,
        max_new: u32,
        n: u32,
        stream: bool,
    ) -> Pin<Box<dyn Stream<Item = Result<ts::GenerateResponse, Status>> + Send>> {
        let mut req = generate_request(id, None, max_new);
        req.stream = stream;
        req.sampling_params.as_mut().unwrap().n = n;
        let res = TokenSpeedScheduler::generate(svc, Request::new(req)).await;
        res.unwrap().into_inner()
    }

    async fn abort_ts(svc: &MockScheduler, id: &str) {
        let req = ts::AbortRequest {
            request_id: id.into(),
            ..Default::default()
        };
        TokenSpeedScheduler::abort(svc, Request::new(req))
            .await
            .unwrap();
    }

    async fn drain_ready(
        s: &mut Pin<Box<dyn Stream<Item = Result<ts::GenerateResponse, Status>> + Send>>,
    ) {
        loop {
            match futures::poll!(s.next()) {
                Poll::Ready(Some(Ok(_))) => {}
                Poll::Ready(Some(Err(err))) => panic!("buffered blocker frame failed: {err}"),
                Poll::Ready(None) => panic!("blocker stream ended unexpectedly while draining"),
                Poll::Pending => break,
            }
        }
    }

    async fn finish_reason_of(
        mut s: Pin<Box<dyn Stream<Item = Result<ts::GenerateResponse, Status>> + Send>>,
    ) -> String {
        let mut reason = None;
        while let Some(f) = s.next().await {
            if let Some(ts::generate_response::Response::Complete(c)) = f.unwrap().response {
                reason = Some(c.finish_reason);
            }
        }
        reason.expect("Complete")
    }

    #[tokio::test(start_paused = true)]
    async fn drop_order_waiting_fanned_out_and_prefill_streams_release_paused_engine() {
        use std::sync::atomic::AtomicBool;
        let (svc, _s) = scheduler_with_ranks(1, 65_430);
        let r = &svc.ranks[0];
        let (tx, rx) = mpsc::unbounded_channel();
        r.prefill_pending.fetch_add(8, Ordering::Relaxed);
        let share = PrefillShare(Some((Arc::clone(&r.prefill_pending), 8)));
        let inner = generate_stream(rx, share, true, None, 0);
        let g = EngineStream::new(inner, svc.hold(0), r.engine.clone(), 1);
        let seen = Arc::new(AtomicBool::new(false));
        let (sh, ph, ih) = (
            Arc::clone(&seen),
            Arc::clone(&r.prefill_pending),
            Arc::clone(&r.in_flight),
        );
        r.engine.set_on_reap_send(move || {
            assert!(tx.is_closed() && ph.load(Ordering::Relaxed) == 0);
            assert_eq!(ih.load(Ordering::Relaxed), 0);
            sh.store(true, Ordering::Release);
        });
        drop(g);
        assert!(seen.load(Ordering::Acquire));

        let mut cfg1 = Config {
            realistic: true,
            ..Default::default()
        };
        cfg1.engine.max_running = 1;
        cfg1.engine.timing = engine::TimingModel::linear();
        let (svc1, _s1) = MockScheduler::for_tests(cfg1, 65_435);
        let e = &svc1.ranks[0].engine;
        let mut blk = open_ts(&svc1, "blk", 4096, 1, true).await;
        assert!(blk.next().await.unwrap().is_ok());
        pause(e).await;
        drain_ready(&mut blk).await;
        let waiter = open_ts(&svc1, "wait-drop", 4, 1, false).await;
        fence(e).await;
        e.resume();
        assert!(blk.next().await.unwrap().is_ok());
        pause(e).await;
        let l = e.load();
        assert!(l.num_running_reqs == 1 && l.num_waiting_reqs == 1);
        assert!(l.num_waiting_uncached_tokens > 0);
        drop(waiter);
        fence(e).await;
        let l = e.load();
        assert_eq!((l.num_running_reqs, l.num_waiting_reqs), (1, 0));
        assert_eq!(l.num_waiting_uncached_tokens, 0);
        let recs = engine::records_since(0, usize::MAX);
        assert!(!recs.iter().any(|rec| rec.request_id == "wait-drop"));
        drain_ready(&mut blk).await;
        let waiter2 = open_ts(&svc1, "wait-keep", 2, 1, false).await;
        fence(e).await;
        e.resume();
        assert!(blk.next().await.unwrap().is_ok());
        pause(e).await;
        drop(blk);
        fence(e).await;
        assert_eq!(triple(e), (0, 1, 0));
        e.resume();
        assert_eq!(finish_reason_of(waiter2).await, "length");

        let mut mid = open_ts(&svc1, "fan-mid", 16, 2, true).await;
        while !matches!(mid.next().await.unwrap().unwrap().response, Some(ts::generate_response::Response::Complete(c)) if c.index == 0)
        {
        }
        pause(e).await;
        assert_eq!(e.in_flight(), 1);
        drop(mid);
        fence(e).await;
        assert_eq!((triple(e), e.in_flight()), ((0, 0, 0), 0));

        let mut pcfg = Config {
            realistic: true,
            role: Some(Role::Prefill),
            prefill_engine: true,
            ..Default::default()
        };
        pcfg.engine.timing = engine::TimingModel::linear();
        let (psvc, _ps) = MockScheduler::for_tests(pcfg, 65_438);
        let pr = &psvc.ranks[0];
        pause(&pr.engine).await;
        let mut preq = generate_request("prefill-drop", None, 4);
        preq.kv_bootstrap_info = Some(ts::KvBootstrapInfo {
            bootstrap_host: "127.0.0.1".into(),
            bootstrap_port: 8998,
            bootstrap_room: 1,
        });
        let ps = TokenSpeedScheduler::generate(&psvc, Request::new(preq))
            .await
            .unwrap()
            .into_inner();
        fence(&pr.engine).await;
        assert_eq!(pr.engine.in_flight(), 1);
        drop(ps);
        fence(&pr.engine).await;
        assert_eq!(pr.engine.in_flight(), 0);
        assert_eq!(pr.prefill_pending.load(Ordering::Relaxed), 0);
        assert_eq!(pr.in_flight.load(Ordering::Relaxed), 0);
        pr.engine.resume();
        fence(&pr.engine).await;
        let recs = engine::records_since(0, usize::MAX);
        assert!(!recs.iter().any(|rec| rec.request_id == "prefill-drop"));
    }

    #[tokio::test(start_paused = true)]
    async fn worker_cut_releases_paused_engine_before_stream_is_dropped() {
        for (port, finish_error, n) in [(65_439, false, 1u32), (65_440, true, 2u32)] {
            let (svc, _s) = scheduler_with_ranks(1, port);
            let e = &svc.ranks[0].engine;
            e.fault_fail(Some(RequestFault {
                status: 503,
                stall: Duration::ZERO,
                after_tokens: Some(0),
                finish_error,
                error: None,
                scope: FaultScope::Requests(1),
            }))
            .expect("arm cut fault");
            let mut cut = open_ts(&svc, "cut-req", 4096, n, true).await;
            let probe = open_ts(&svc, "probe", 1, 1, false).await;
            assert_eq!(finish_reason_of(probe).await, "length");
            pause(e).await;
            assert_eq!(e.load().num_running_reqs, n as i32);
            let first = cut.next().await.unwrap();
            if finish_error {
                assert!(
                    matches!(first.unwrap().response, Some(ts::generate_response::Response::Complete(c)) if c.finish_reason == "error")
                );
            } else {
                assert_eq!(first.unwrap_err().code(), Code::Unavailable);
            }
            fence(e).await;
            assert_eq!(triple(e), (0, 0, 0));
            assert_eq!(e.fault_status().cut_total, 1);
            assert_eq!(svc.ops.status()["aborts"]["count"], 0);
            assert!(cut.next().await.is_none());
        }
    }

    #[tokio::test(start_paused = true)]
    async fn dropped_stream_leaves_same_id_live_stream_running_and_abortable() {
        let (svc, _s) = scheduler_with_ranks(1, 65_441);
        let e = &svc.ranks[0].engine;
        let mut s1 = open_ts(&svc, "dup", 4096, 1, true).await;
        let mut s2 = open_ts(&svc, "dup", 16, 1, true).await;
        assert!(s1.next().await.unwrap().is_ok() && s2.next().await.unwrap().is_ok());
        pause(e).await;
        assert_eq!(e.load().num_running_reqs, 2);
        drop(s1);
        fence(e).await;
        assert!(matches!(triple(e), (1, 0, u) if u > 0));
        e.resume();
        assert_eq!(finish_reason_of(s2).await, "length");

        let mut a1 = open_ts(&svc, "dup-ab", 4096, 1, true).await;
        let mut a2 = open_ts(&svc, "dup-ab", 4096, 1, true).await;
        assert!(a1.next().await.unwrap().is_ok() && a2.next().await.unwrap().is_ok());
        pause(e).await;
        drop(a1);
        fence(e).await;
        assert_eq!(e.load().num_running_reqs, 1);
        abort_ts(&svc, "dup-ab").await;
        fence(e).await;
        assert_eq!(triple(e), (0, 0, 0));
        assert_eq!(finish_reason_of(a2).await, "abort");
        assert_eq!(svc.ops.status()["aborts"]["count"], 1);
    }

    #[tokio::test(start_paused = true)]
    async fn drop_and_reused_id_new_request_in_either_order_keeps_new_request_alive() {
        let (svc, _s) = scheduler_with_ranks(1, 65_442);
        let e = &svc.ranks[0].engine;
        for drop_first in [true, false] {
            let id = if drop_first { "reuse-a" } else { "reuse-b" };
            let mut old = open_ts(&svc, id, 4096, 1, true).await;
            assert!(old.next().await.unwrap().is_ok());
            pause(e).await;
            let new_s = if drop_first {
                drop(old);
                fence(e).await;
                assert_eq!(triple(e), (0, 0, 0));
                let s = open_ts(&svc, id, 2, 1, false).await;
                fence(e).await;
                s
            } else {
                let s = open_ts(&svc, id, 2, 1, false).await;
                fence(e).await;
                assert_eq!(e.in_flight(), 2);
                drop(old);
                fence(e).await;
                assert_eq!(triple(e), (0, 1, 0));
                s
            };
            assert_eq!(e.in_flight(), 1);
            e.resume();
            assert_eq!(finish_reason_of(new_s).await, "length");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn normal_completion_disarms_guard_and_explicit_abort_interactions_are_harmless() {
        let (svc, _s) = scheduler_with_ranks(1, 65_443);
        let e = &svc.ranks[0].engine;
        let (tx, mut rx) = mpsc::unbounded_channel();
        e.submit(NewRequest {
            request_id: "canary".into(),
            prompt_token_ids: vec![1; 16],
            max_new: 4096,
            choice: 0,
            events: tx,
        });
        let mut done = open_ts(&svc, "done-ok", 1, 1, false).await;
        assert!(
            matches!(done.next().await.unwrap().unwrap().response, Some(ts::generate_response::Response::Complete(c)) if c.finish_reason == "length")
        );
        assert!(rx.recv().await.is_some() && rx.recv().await.is_some());
        pause(e).await;
        drop(rx);
        drop(done);
        fence(e).await;
        assert_eq!(e.load().num_running_reqs, 1);
        e.reap_closed();
        fence(e).await;
        assert_eq!(triple(e), (0, 0, 0));

        e.resume();
        for drop_first in [true, false] {
            let id = if drop_first { "ord-d" } else { "ord-a" };
            let mut s = open_ts(&svc, id, 4096, 1, true).await;
            assert!(s.next().await.unwrap().is_ok());
            pause(e).await;
            let tp = e.load().gen_throughput;
            let aborts = svc.ops.status()["aborts"]["count"].as_u64().unwrap();
            if drop_first {
                drop(s);
                fence(e).await;
                assert_eq!(triple(e), (0, 0, 0));
                abort_ts(&svc, id).await;
            } else {
                abort_ts(&svc, id).await;
                fence(e).await;
                assert_eq!(triple(e), (0, 0, 0));
                drop(s);
            }
            fence(e).await;
            assert_eq!(e.load().gen_throughput.to_bits(), tp.to_bits());
            assert_eq!(svc.ops.status()["aborts"]["count"], aborts + 1);
            e.resume();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn engine_stream_releases_placement_and_fuses_on_eof() {
        struct PanicAfterEof(bool);
        impl Stream for PanicAfterEof {
            type Item = Result<Frame, Status>;
            fn poll_next(
                mut self: Pin<&mut Self>,
                _: &mut Context<'_>,
            ) -> Poll<Option<Self::Item>> {
                assert!(!self.0, "inner stream polled after EOF");
                self.0 = true;
                Poll::Ready(None)
            }
        }

        let (svc, _s) = scheduler_with_ranks(1, 65_445);
        let r = &svc.ranks[0];
        let mut s = open_ts(&svc, "eof-hold", 1, 1, false).await;
        assert_eq!(r.in_flight.load(Ordering::Relaxed), 1);
        assert!(s.next().await.unwrap().is_ok());
        assert!(s.next().await.is_none());
        assert_eq!(r.in_flight.load(Ordering::Relaxed), 0);
        assert_eq!(triple(&r.engine), (0, 0, 0));
        drop(s);

        let mut clean = EngineStream::new(PanicAfterEof(false), svc.hold(0), r.engine.clone(), 0);
        assert_eq!(r.in_flight.load(Ordering::Relaxed), 1);
        assert!(clean.next().await.is_none());
        assert_eq!(r.in_flight.load(Ordering::Relaxed), 0);
        assert!(clean.next().await.is_none());

        let mut cut = EngineStream::new(PanicAfterEof(false), svc.hold(0), r.engine.clone(), 1);
        assert_eq!(r.in_flight.load(Ordering::Relaxed), 1);
        let status = cut.next().await.unwrap().unwrap_err();
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), "engine core reported fatal failure");
        assert_eq!(
            status.message(),
            engine_zmq_client::Error::EngineCoreDead.to_string()
        );
        assert_eq!(r.in_flight.load(Ordering::Relaxed), 0);
        assert!(cut.next().await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn engine_stop_fails_live_and_subsequent_streams_across_dialects_and_shapes() {
        use smg_grpc_client::{
            sglang_proto::{self as sg, sglang_scheduler_server::SglangScheduler},
            trtllm_proto::{self as trt, trtllm_service_server::TrtllmService},
            vllm_proto::{self as vllm, vllm_engine_server::VllmEngine},
        };

        macro_rules! check_dialect_stop {
            ($wire:ident, $port:expr, $trait:ident, $req:expr, $is_complete:expr) => {{
                let mut cfg = Config {
                    realistic: true,
                    grpc_wire: SchedulerWire::$wire,
                    output_tokens: 4096,
                    ..Default::default()
                };
                cfg.engine.timing = engine::TimingModel::linear();
                let (svc, _stop) = MockScheduler::for_tests(cfg, $port);
                let r = &svc.ranks[0];
                let mut s = $trait::generate(&svc, Request::new($req))
                    .await
                    .unwrap()
                    .into_inner();
                assert!(s.next().await.unwrap().is_ok());
                pause(&r.engine).await;
                r.engine.stop_for_test();
                let mut completes = 0usize;
                let mut errors = Vec::new();
                while let Some(item) = s.next().await {
                    match item {
                        Ok(resp) => {
                            if $is_complete(&resp) {
                                completes += 1;
                            }
                        }
                        Err(status) => {
                            errors.push(status);
                            if errors.len() > 4 {
                                break;
                            }
                        }
                    }
                }
                assert_eq!(
                    completes,
                    0,
                    "{:?}: no Complete on dead engine",
                    SchedulerWire::$wire
                );
                assert_eq!(
                    errors.len(),
                    1,
                    "{:?}: exactly one error",
                    SchedulerWire::$wire
                );
                assert_eq!(errors[0].code(), Code::Unavailable);
                assert_eq!(errors[0].message(), "engine core reported fatal failure");
                assert_eq!(r.in_flight.load(Ordering::Relaxed), 0);
                assert_eq!(r.prefill_pending.load(Ordering::Relaxed), 0);
                assert!(s.next().await.is_none());
                (svc, _stop)
            }};
        }

        check_dialect_stop!(
            Vllm,
            65_446,
            VllmEngine,
            vllm::GenerateRequest {
                request_id: "dead-vllm".into(),
                stream: true,
                ..Default::default()
            },
            |resp: &vllm::GenerateResponse| matches!(
                resp.response,
                Some(vllm::generate_response::Response::Complete(_))
            )
        );
        check_dialect_stop!(
            Sglang,
            65_447,
            SglangScheduler,
            sg::GenerateRequest {
                request_id: "dead-sg".into(),
                stream: true,
                ..Default::default()
            },
            |resp: &sg::GenerateResponse| matches!(
                resp.response,
                Some(sg::generate_response::Response::Complete(_))
            )
        );
        let (ts_svc, _ts_stop) = check_dialect_stop!(
            TokenSpeed,
            65_448,
            TokenSpeedScheduler,
            generate_request("dead-ts", None, 4096),
            |resp: &ts::GenerateResponse| matches!(
                resp.response,
                Some(ts::generate_response::Response::Complete(_))
            )
        );
        check_dialect_stop!(
            Trtllm,
            65_449,
            TrtllmService,
            trt::GenerateRequest {
                request_id: "dead-trt".into(),
                max_tokens: 4096,
                streaming: true,
                ..Default::default()
            },
            |resp: &trt::GenerateResponse| matches!(
                resp.response,
                Some(trt::generate_response::Response::Complete(_))
            )
        );

        let mut after_stop = open_ts(&ts_svc, "after-stop", 8, 1, true).await;
        let status = after_stop.next().await.unwrap().unwrap_err();
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), "engine core reported fatal failure");
        assert!(after_stop.next().await.is_none());
        assert_eq!(ts_svc.ranks[0].in_flight.load(Ordering::Relaxed), 0);
        assert_eq!(ts_svc.ranks[0].prefill_pending.load(Ordering::Relaxed), 0);

        let (ns_svc, _ns_stop) = scheduler_with_ranks(1, 65_450);
        let ns_r = &ns_svc.ranks[0];
        pause(&ns_r.engine).await;
        let mut ns = open_ts(&ns_svc, "dead-nonstream", 8, 1, false).await;
        fence(&ns_r.engine).await;
        ns_r.engine.stop_for_test();
        let status = ns.next().await.unwrap().unwrap_err();
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), "engine core reported fatal failure");
        assert!(ns.next().await.is_none());
        assert_eq!(ns_r.in_flight.load(Ordering::Relaxed), 0);
        assert_eq!(ns_r.prefill_pending.load(Ordering::Relaxed), 0);

        let mut pcfg = Config {
            realistic: true,
            role: Some(Role::Prefill),
            prefill_engine: true,
            ..Default::default()
        };
        pcfg.engine.timing = engine::TimingModel::linear();
        let (psvc, _ps_stop) = MockScheduler::for_tests(pcfg, 65_451);
        let pr = &psvc.ranks[0];
        pause(&pr.engine).await;
        let mut preq = generate_request("dead-prefill", None, 4);
        preq.kv_bootstrap_info = Some(ts::KvBootstrapInfo {
            bootstrap_host: "127.0.0.1".into(),
            bootstrap_port: 8998,
            bootstrap_room: 1,
        });
        let mut ps = TokenSpeedScheduler::generate(&psvc, Request::new(preq))
            .await
            .unwrap()
            .into_inner();
        fence(&pr.engine).await;
        pr.engine.stop_for_test();
        let status = ps.next().await.unwrap().unwrap_err();
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), "engine core reported fatal failure");
        assert!(ps.next().await.is_none());
        assert_eq!(pr.in_flight.load(Ordering::Relaxed), 0);
        assert_eq!(pr.prefill_pending.load(Ordering::Relaxed), 0);

        let (ok_svc, _ok_stop) = scheduler_with_ranks(1, 65_452);
        let mut normal = open_ts(&ok_svc, "normal-ok", 2, 1, false).await;
        assert!(matches!(
            normal.next().await.unwrap().unwrap().response,
            Some(ts::generate_response::Response::Complete(c)) if c.finish_reason == "length"
        ));
        assert!(normal.next().await.is_none());
        let mut ab_s = open_ts(&ok_svc, "abort-ok", 4096, 1, true).await;
        assert!(ab_s.next().await.unwrap().is_ok());
        abort_ts(&ok_svc, "abort-ok").await;
        let mut saw_abort = false;
        while let Some(item) = ab_s.next().await {
            if matches!(
                item.unwrap().response,
                Some(ts::generate_response::Response::Complete(c)) if c.finish_reason == "abort"
            ) {
                saw_abort = true;
            }
        }
        assert!(saw_abort);
    }

    #[tokio::test(start_paused = true)]
    async fn engine_stop_with_two_choices_flushes_complete_first_and_emits_one_status() {
        let mut cfg1 = Config {
            realistic: true,
            ..Default::default()
        };
        cfg1.engine.max_running = 1;
        cfg1.engine.timing = engine::TimingModel::linear();
        let (svc1, _s1) = MockScheduler::for_tests(cfg1, 65_453);
        let r1 = &svc1.ranks[0];
        let mut s = open_ts(&svc1, "c0-done-c1-cut", 8, 2, true).await;
        let mut saw_c0_complete = false;
        while let Some(item) = s.next().await {
            if matches!(
                item.unwrap().response,
                Some(ts::generate_response::Response::Complete(c)) if c.index == 0
            ) {
                saw_c0_complete = true;
                break;
            }
        }
        assert!(saw_c0_complete);
        pause(&r1.engine).await;
        assert_eq!(r1.engine.in_flight(), 1);
        r1.engine.stop_for_test();
        let rest: Vec<_> = s.take(16).collect().await;
        assert!(
            rest.iter().all(|item| !matches!(
                item,
                Ok(resp) if matches!(resp.response, Some(ts::generate_response::Response::Complete(_)))
            )),
            "interrupted choice 1 must not send Complete"
        );
        let errors: Vec<_> = rest.into_iter().filter_map(Result::err).collect();
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].code(), Code::Unavailable);
        assert_eq!(errors[0].message(), "engine core reported fatal failure");
        assert_eq!(r1.in_flight.load(Ordering::Relaxed), 0);
        assert_eq!(r1.prefill_pending.load(Ordering::Relaxed), 0);

        let (svc2, _s2) = scheduler_with_ranks(1, 65_454);
        let r2 = &svc2.ranks[0];
        let (tx0, rx0) = mpsc::unbounded_channel();
        let (tx1, rx1) = mpsc::unbounded_channel();
        tx0.send(engine::GenEvent::Token {
            token_id: 10,
            prompt_tokens: 4,
            cached_tokens: 0,
            scheduling: Vec::new(),
        })
        .unwrap();
        drop(tx0);
        tx1.send(engine::GenEvent::Token {
            token_id: 20,
            prompt_tokens: 4,
            cached_tokens: 0,
            scheduling: Vec::new(),
        })
        .unwrap();
        tx1.send(engine::GenEvent::Done {
            finish_reason: "length",
            prompt_tokens: 4,
            completion_tokens: 1,
            cached_tokens: 0,
            scheduling: Vec::new(),
        })
        .unwrap();
        drop(tx1);
        let mut relays = Vec::new();
        let mut streams = VecDeque::new();
        streams.push_back(choice_stream(
            rx0,
            PrefillShare(None),
            2,
            &mut relays,
            true,
            None,
            0,
        ));
        streams.push_back(choice_stream(
            rx1,
            PrefillShare(None),
            2,
            &mut relays,
            true,
            None,
            1,
        ));
        let current = streams.pop_front();
        let fan = EngineStream::new(
            FanOut {
                relays,
                streams,
                current,
            },
            svc2.hold(0),
            r2.engine.clone(),
            2,
        );
        let items: Vec<_> = fan.take(16).collect().await;
        assert_eq!(items.len(), 4);
        assert!(matches!(&items[0], Ok(Frame::Chunk(c)) if c.index == 0));
        assert!(matches!(&items[1], Ok(Frame::Chunk(c)) if c.index == 1));
        assert!(matches!(&items[2], Ok(Frame::Complete(c)) if c.index == 1));
        let err = items[3].as_ref().unwrap_err();
        assert_eq!(err.code(), Code::Unavailable);
        assert_eq!(err.message(), "engine core reported fatal failure");
        assert_eq!(r2.in_flight.load(Ordering::Relaxed), 0);

        let (svc3, _s3) = scheduler_with_ranks(1, 65_455);
        let r3 = &svc3.ranks[0];
        let mut both = open_ts(&svc3, "both-cut", 4096, 2, true).await;
        assert!(both.next().await.unwrap().is_ok());
        pause(&r3.engine).await;
        assert_eq!(r3.engine.load().num_running_reqs, 2);
        r3.engine.stop_for_test();
        let rest: Vec<_> = both.take(16).collect().await;
        assert!(
            rest.iter().all(|item| !matches!(
                item,
                Ok(resp) if matches!(resp.response, Some(ts::generate_response::Response::Complete(_)))
            )),
            "neither cut choice sends Complete"
        );
        let errors: Vec<_> = rest.into_iter().filter_map(Result::err).collect();
        assert_eq!(errors.len(), 1, "both cut emits one status, not two");
        assert_eq!(errors[0].code(), Code::Unavailable);
        assert_eq!(errors[0].message(), "engine core reported fatal failure");
        assert_eq!(r3.in_flight.load(Ordering::Relaxed), 0);
        assert_eq!(r3.prefill_pending.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn raw_tonic_stream_drop_without_abort_rpc_frees_paused_engine_over_tcp() {
        use smg_grpc_client::{
            sglang_proto::{self as sg, sglang_scheduler_client::SglangSchedulerClient},
            trtllm_proto::{self as trt, trtllm_service_client::TrtllmServiceClient},
            vllm_proto::{self as vllm, vllm_engine_client::VllmEngineClient},
        };
        macro_rules! tcp_drop {
            ($wire:ident, $client:ident, $proto:ident, $req:expr) => {{
                let (listener, addr) = bind_unregistered_listener().await;
                let name = format!("grpc:{}", addr.port());
                let (stop, stopped) = oneshot::channel::<()>();
                let mut cfg = Config {
                    realistic: true,
                    grpc_wire: SchedulerWire::$wire,
                    output_tokens: 4096,
                    ..Default::default()
                };
                cfg.engine.timing = engine::TimingModel::linear();
                #[expect(clippy::disallowed_methods, reason = "stops and joins server")]
                let srv = tokio::spawn(serve_with_listener_until(
                    Arc::new(cfg),
                    listener,
                    async move {
                        let _ = stopped.await;
                    },
                ));
                let ep = Channel::from_shared(format!("http://{addr}")).unwrap();
                let mut c = $client::new(ep.connect().await.unwrap());
                let eng = engine::fleet_engines()
                    .into_iter()
                    .rev()
                    .find(|e| e.name() == name)
                    .unwrap();
                let mut s = c.generate($req).await.unwrap().into_inner();
                assert!(s.message().await.unwrap().is_some());
                pause(&eng).await;
                let r = c.get_loads($proto::GetLoadsRequest::default()).await;
                assert_eq!(r.unwrap().into_inner().loads[0].num_running_reqs, 1);
                let sub = common::SubscribeKvEventsRequest {
                    loads_only: true,
                    ..Default::default()
                };
                let mut loads = c.subscribe_kv_events(sub).await.unwrap().into_inner();
                drop(s);
                tokio::time::timeout(Duration::from_secs(15), async {
                    while let Some(b) = loads.message().await.unwrap() {
                        if b.load.is_some_and(|l| l.running_requests == 0) {
                            return;
                        }
                    }
                    panic!("loads stream closed");
                })
                .await
                .unwrap();
                let r = c.get_loads($proto::GetLoadsRequest::default()).await;
                let l = &r.unwrap().into_inner().loads[0];
                assert_eq!(
                    (l.num_running_reqs, l.num_waiting_reqs, l.num_used_tokens),
                    (0, 0, 0)
                );
                assert!(eng.output_silence().is_none() && eng.fault_status().cut_total == 0);
                let ops = AdminOps::find(&name).unwrap().status();
                assert_eq!(ops["aborts"]["count"], 0);
                let _ = stop.send(());
                srv.await.unwrap();
            }};
            ($wire:ident, $client:ident, $proto:ident) => {
                tcp_drop!(
                    $wire,
                    $client,
                    $proto,
                    $proto::GenerateRequest {
                        request_id: "t".into(),
                        stream: true,
                        ..Default::default()
                    }
                )
            };
        }
        tcp_drop!(Vllm, VllmEngineClient, vllm);
        tcp_drop!(Sglang, SglangSchedulerClient, sg);
        tcp_drop!(TokenSpeed, TokenSpeedSchedulerClient, ts);
        tcp_drop!(
            Trtllm,
            TrtllmServiceClient,
            trt,
            trt::GenerateRequest {
                request_id: "t".into(),
                max_tokens: 4096,
                streaming: true,
                ..Default::default()
            }
        );
    }

    #[tokio::test]
    async fn a_prefill_worker_under_prefill_engine_runs_the_prompt_on_its_engine() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                role: Some(Role::Prefill),
                prefill_engine: true,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Default::default()
            },
            65_151,
        );
        let mut events = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: false,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: 0,
            }))
            .await
            .expect("subscribed")
            .into_inner();
        let mut cached = Vec::new();
        for id in ["prompt-side-1", "prompt-side-2"] {
            let mut request = generate_request(id, None, 4);
            request.tokenized = Some(ts::TokenizedInput {
                input_ids: (100..180).collect(),
                ..Default::default()
            });
            request.kv_bootstrap_info = Some(ts::KvBootstrapInfo {
                bootstrap_host: "127.0.0.1".to_string(),
                bootstrap_port: 8998,
                bootstrap_room: 7,
            });
            let frames: Vec<_> = service
                .generate(Request::new(request))
                .await
                .expect("accepted")
                .into_inner()
                .collect()
                .await;
            let [Ok(ts::GenerateResponse {
                response: Some(ts::generate_response::Response::Complete(complete)),
                ..
            })] = &frames[..]
            else {
                panic!("the prompt side's completion alone: {frames:?}");
            };
            assert_eq!(
                (
                    complete.finish_reason.as_str(),
                    complete.prompt_tokens,
                    complete.completion_tokens,
                    complete.output_ids.len(),
                ),
                ("stop", 80, 0, 0),
            );
            cached.push(complete.cached_tokens);
        }
        assert_eq!(cached, [0, 64], "the second reads the first's blocks");
        let recorded: Vec<u32> = engine::records_since(0, usize::MAX)
            .into_iter()
            .filter(|record| record.request_id.starts_with("prompt-side-"))
            .map(|record| record.cached_tokens)
            .collect();
        assert_eq!(recorded, [0, 64], "a record a prompt");
        let batch = tokio::time::timeout(Duration::from_secs(5), events.next())
            .await
            .expect("a batch in time")
            .expect("an item")
            .expect("a batch");
        assert!(!batch.events.is_empty(), "the prompt's stored blocks");
    }

    #[tokio::test]
    async fn an_unpinned_request_goes_to_the_rank_with_the_fewest_requests() {
        let (service, _stop) = scheduler_with_ranks(3, 65_102);
        let mut streams = Vec::new();
        for id in ["dp-free-a", "dp-free-b", "dp-free-c"] {
            streams.push(
                service
                    .generate(Request::new(generate_request(id, None, 2)))
                    .await
                    .expect("accepted")
                    .into_inner(),
            );
        }
        let counts: Vec<usize> = service
            .ranks
            .iter()
            .map(|rank| rank.in_flight.load(Ordering::Relaxed))
            .collect();
        assert_eq!(counts, vec![1, 1, 1]);
        for stream in &mut streams {
            while stream.next().await.is_some() {}
        }
        let mut placed: Vec<String> = ["dp-free-a", "dp-free-b", "dp-free-c"]
            .iter()
            .map(|id| admitted_on(id))
            .collect();
        placed.sort();
        assert_eq!(
            placed,
            vec!["grpc:65102:r0", "grpc:65102:r1", "grpc:65102:r2"]
        );
        drop(streams);
        let counts: Vec<usize> = service
            .ranks
            .iter()
            .map(|rank| rank.in_flight.load(Ordering::Relaxed))
            .collect();
        assert_eq!(counts, vec![0, 0, 0]);
    }

    #[tokio::test]
    async fn a_priced_encode_wait_counts_on_its_rank() {
        use futures::FutureExt;

        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_dp_size: 2,
                role: Some(Role::Encode),
                encode_ms_per_item: 60_000,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Default::default()
            },
            65_417,
        );
        let counts = |service: &MockScheduler| -> Vec<usize> {
            service
                .ranks
                .iter()
                .map(|rank| rank.in_flight.load(Ordering::Relaxed))
                .collect()
        };
        async fn admit(service: &MockScheduler, id: &str) -> usize {
            let (finish_error, rank) = service.admit_without_tokens(id, None).await.expect(id);
            assert!(!finish_error);
            rank.expect("a worker of ranks places its requests")
        }
        let busy = admit(&service, "enc-wait-a").await;
        let mut wait = Box::pin(service.encode_media(Some(busy), &[(Media::Image, 1)]));
        assert!(
            wait.as_mut().now_or_never().is_none(),
            "the image takes its cost"
        );
        let mut expected = vec![0, 0];
        expected[busy] = 1;
        assert_eq!(counts(&service), expected);
        admit(&service, "enc-wait-b").await;
        let next = admit(&service, "enc-wait-c").await;
        assert_ne!(next, busy, "the scan starts at the busy rank");
        drop(wait);
        assert_eq!(counts(&service), vec![0, 0]);
    }

    #[tokio::test]
    async fn the_worker_an_override_names_reports_its_own_pool_on_every_rank() {
        let cfg = Config {
            realistic: true,
            grpc_dp_size: 2,
            engine: engine::EngineParams {
                kv_capacity_tokens: 131_072,
                ..Default::default()
            },
            worker_kv_tokens: [("grpc:65121".to_string(), 65_536)].into(),
            ..Default::default()
        };
        let (named, _stop) = MockScheduler::for_tests(cfg.clone(), 65_121);
        let (other, _stop_other) = MockScheduler::for_tests(cfg, 65_122);
        for (service, tokens) in [(named, 65_536), (other, 131_072)] {
            let loads = service
                .get_loads(Request::new(ts::GetLoadsRequest::default()))
                .await
                .expect("loads")
                .into_inner();
            let pools: Vec<i32> = loads
                .loads
                .iter()
                .map(|load| load.max_total_num_tokens)
                .collect();
            assert_eq!(pools, vec![tokens, tokens], "{}", service.name);
        }
    }

    #[tokio::test]
    async fn sglang_mock_preserves_optional_active_kv_on_poll_and_push() {
        use smg_grpc_client::sglang_proto::sglang_scheduler_server::SglangScheduler;

        let (mut service, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Sglang,
                ..Default::default()
            },
            65_198,
        );
        let registration = stated_load::register(&service.name, 1);
        service.stated = registration.source();
        for active in [None, Some(0.0)] {
            let mut stated = serde_json::json!({ "token_usage": 0.95 });
            if let Some(active) = active {
                stated["active_token_usage"] = serde_json::json!(active);
            }
            stated_load::replace(&service.name, Some(stated))
                .unwrap()
                .expect("registered worker");
            let poll = SglangScheduler::get_loads(&service, Request::new(Default::default()))
                .await
                .expect("polled")
                .into_inner();
            let mut records = SglangScheduler::subscribe_kv_events(
                &service,
                Request::new(common::SubscribeKvEventsRequest {
                    loads_only: true,
                    ..Default::default()
                }),
            )
            .await
            .expect("subscribed")
            .into_inner();
            let record = tokio::time::timeout(Duration::from_secs(2), records.next())
                .await
                .expect("initial tick")
                .expect("an item")
                .expect("a batch")
                .load
                .expect("a load record");
            assert_eq!(poll.loads[0].token_usage, 0.95);
            assert_eq!(record.token_usage, 0.95);
            assert_eq!(
                [poll.loads[0].active_token_usage, record.active_token_usage],
                [active; 2]
            );
        }
    }

    #[test]
    fn active_kv_ratio_and_vllm_active_token_usage_follow_vllm_rules() {
        let snap = |running: i32, usage: f64| engine::LoadSnapshot {
            num_running_reqs: running,
            token_usage: usage,
            ..Default::default()
        };

        for (raw, expected) in [(0.0, 0.0), (-0.0, 0.0), (0.25, 0.25), (1.0, 1.0)] {
            let got = active_kv_ratio(raw);
            assert_eq!(got, Some(expected), "raw={raw}");
            if expected == 0.0 {
                assert!(got.expect("zero").is_sign_positive());
            }
            assert_eq!(vllm_active_token_usage(&snap(0, raw), None), Some(expected));
        }
        for invalid in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.001,
            -1.0,
            1.001,
            1.5,
        ] {
            assert_eq!(active_kv_ratio(invalid), None, "invalid={invalid}");
            assert_eq!(vllm_active_token_usage(&snap(0, invalid), None), None);
        }
        // The mock derives no 0.0 beside running requests (the canned worker has no block pool
        // and would report 0.0 while busy); an explicit admin statement still wins.
        assert_eq!(vllm_active_token_usage(&snap(3, 0.0), None), None);
        assert_eq!(vllm_active_token_usage(&snap(3, -0.0), None), None);
        assert_eq!(vllm_active_token_usage(&snap(3, 0.4), None), Some(0.4));
        assert_eq!(
            vllm_active_token_usage(&snap(3, 0.0), Some(Some(0.0))),
            Some(0.0)
        );
        assert_eq!(
            vllm_active_token_usage(&snap(1, 0.9), Some(Some(0.25))),
            Some(0.25)
        );
        assert_eq!(
            vllm_active_token_usage(&snap(0, f64::NAN), Some(Some(0.4))),
            Some(0.4)
        );
        assert_eq!(vllm_active_token_usage(&snap(1, 0.5), Some(None)), None);
        assert_eq!(vllm_active_token_usage(&snap(0, 0.0), Some(None)), None);
    }

    #[tokio::test]
    async fn vllm_mock_reports_active_token_usage_on_poll_and_push() {
        use smg_grpc_client::vllm_proto::{self as vllm, vllm_engine_server::VllmEngine};

        async fn poll_and_push(
            service: &MockScheduler,
        ) -> (vllm::SchedulerLoad, common::EngineLoad) {
            #[expect(
                clippy::field_reassign_with_default,
                reason = "avoid external crate struct literal"
            )]
            let sub = {
                let mut req = common::SubscribeKvEventsRequest::default();
                req.loads_only = true;
                req
            };
            let poll = VllmEngine::get_loads(service, Request::new(Default::default()))
                .await
                .expect("polled")
                .into_inner();
            let mut records = VllmEngine::subscribe_kv_events(service, Request::new(sub))
                .await
                .expect("subscribed")
                .into_inner();
            let record = tokio::time::timeout(Duration::from_secs(2), records.next())
                .await
                .expect("initial tick")
                .expect("an item")
                .expect("a batch")
                .load
                .expect("a load record");
            (poll.loads[0].clone(), record)
        }

        // 1. Canned vLLM worker: idle reports 0.0 active_token_usage, busy (in-flight > 0 with
        //    zero usage) leaves it unset, and admin stated_load applies post-overlay consistency
        //    while honoring explicit active_token_usage overrides (including null).
        let (mut canned, _stop_canned) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            64_901,
        );
        let reg = stated_load::register(&canned.name, 1);
        canned.stated = reg.source();

        let (polled, pushed) = poll_and_push(&canned).await;
        assert_eq!(polled.num_running_reqs, 0);
        assert_eq!(polled.token_usage, 0.0);
        assert_eq!(pushed.token_usage, 0.0);
        assert_eq!(
            [polled.active_token_usage, pushed.active_token_usage],
            [Some(0.0); 2]
        );

        {
            let _busy = InFlight::enter_on(&canned.in_flight);
            let (polled, pushed) = poll_and_push(&canned).await;
            assert_eq!(polled.num_running_reqs, 1);
            assert_eq!(pushed.running_requests, 1);
            assert_eq!(polled.token_usage, 0.0);
            assert_eq!(pushed.token_usage, 0.0);
            assert_eq!(
                [polled.active_token_usage, pushed.active_token_usage],
                [None; 2]
            );
        }

        for (body, want_running, want_usage, want_active) in [
            (
                serde_json::json!({ "num_running_reqs": 3, "token_usage": 0.0 }),
                3,
                0.0,
                None,
            ),
            (
                serde_json::json!({ "num_running_reqs": 3, "token_usage": 0.4 }),
                3,
                0.4,
                Some(0.4),
            ),
            (
                serde_json::json!({
                    "num_running_reqs": 1,
                    "token_usage": 0.0,
                    "active_token_usage": 0.0,
                }),
                1,
                0.0,
                Some(0.0),
            ),
            (
                serde_json::json!({
                    "num_running_reqs": 3,
                    "token_usage": 0.0,
                    "active_token_usage": 0.0,
                }),
                3,
                0.0,
                Some(0.0),
            ),
            (
                serde_json::json!({ "token_usage": 0.65 }),
                0,
                0.65,
                Some(0.65),
            ),
            (serde_json::json!({ "token_usage": 1.5 }), 0, 1.5, None),
            (
                serde_json::json!({ "token_usage": 0.9, "active_token_usage": 0.25 }),
                0,
                0.9,
                Some(0.25),
            ),
            (
                serde_json::json!({ "token_usage": 0.9, "active_token_usage": null }),
                0,
                0.9,
                None,
            ),
        ] {
            stated_load::replace(&canned.name, Some(body))
                .unwrap()
                .expect("registered worker");
            let (polled, pushed) = poll_and_push(&canned).await;
            assert_eq!(polled.num_running_reqs, want_running);
            assert_eq!(polled.token_usage, want_usage);
            assert_eq!(pushed.token_usage, want_usage);
            assert_eq!(
                [polled.active_token_usage, pushed.active_token_usage],
                [want_active; 2]
            );
        }

        // 2. Realistic vLLM worker: busy reports referenced-blocks ratio; idle with a warm
        //    prefix cache reports 0.0 on both poll and push.
        let (real, _stop_real) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_wire: SchedulerWire::Vllm,
                engine: engine::EngineParams {
                    kv_capacity_tokens: 64,
                    block_size: 16,
                    prefix_cache: true,
                    max_running: 4,
                    timing: engine::TimingModel::Linear {
                        prefill_tps: 1_000_000.0,
                        decode_base_ms: 200.0,
                        decode_per_req_ms: 0.0,
                    },
                    ..Default::default()
                },
                ..Config::default()
            },
            64_902,
        );

        #[expect(
            clippy::field_reassign_with_default,
            reason = "avoid external crate struct literal"
        )]
        let make_vllm_req = |id: &str, max_tokens: u32| {
            let mut tokenized = vllm::TokenizedInput::default();
            tokenized.input_ids = (1..=16).collect();
            let mut sampling = vllm::SamplingParams::default();
            sampling.max_tokens = Some(max_tokens);
            let mut req = vllm::GenerateRequest::default();
            req.request_id = id.to_string();
            req.input = Some(vllm::generate_request::Input::Tokenized(tokenized));
            req.sampling_params = Some(sampling);
            req.stream = true;
            req
        };

        // Warm the prefix cache with a 1-token request, then verify idle active_token_usage == 0.0.
        let warm = VllmEngine::generate(&real, Request::new(make_vllm_req("vllm-warm", 1)))
            .await
            .expect("warm accepted")
            .into_inner();
        let warm_frames: Vec<_> = tokio::time::timeout(Duration::from_secs(5), warm.collect())
            .await
            .expect("warm completes");
        assert!(warm_frames.iter().all(Result::is_ok), "{warm_frames:?}");
        let idle_snap = real.ranks[0].engine.load();
        assert_eq!(idle_snap.num_running_reqs, 0);
        assert_eq!(idle_snap.num_cached_blocks, 1, "prefix cache must be warm");

        let (polled, pushed) = poll_and_push(&real).await;
        assert_eq!(polled.token_usage, 0.0);
        assert_eq!(pushed.token_usage, 0.0);
        assert_eq!(
            [polled.active_token_usage, pushed.active_token_usage],
            [Some(0.0); 2]
        );

        // Hold a running request after its first token (16-token prompt = 1 full block + 1 partial
        // decode block = 32 / 64 = 0.5) and verify both poll and push report 0.5.
        let mut busy =
            VllmEngine::generate(&real, Request::new(make_vllm_req("vllm-busy", 10_000)))
                .await
                .expect("busy accepted")
                .into_inner();
        let first = tokio::time::timeout(Duration::from_secs(5), busy.next())
            .await
            .expect("first chunk")
            .expect("stream item")
            .expect("ok frame");
        assert!(
            matches!(
                first.response,
                Some(vllm::generate_response::Response::Chunk(_))
            ),
            "{first:?}"
        );
        real.ranks[0].engine.pause();

        let (polled, pushed) = poll_and_push(&real).await;
        assert_eq!(polled.num_running_reqs, 1);
        assert_eq!(polled.num_used_tokens, 32);
        assert_eq!(polled.token_usage, 0.5);
        assert_eq!(pushed.token_usage, 0.5);
        assert_eq!(
            [polled.active_token_usage, pushed.active_token_usage],
            [Some(0.5); 2]
        );

        real.abort_everywhere("vllm-busy");
        real.ranks[0].engine.resume();
        let _ = tokio::time::timeout(Duration::from_secs(5), busy.collect::<Vec<_>>()).await;
    }

    #[tokio::test(start_paused = true)]
    async fn realistic_subscription_pushes_on_active_presence_change_for_vllm_and_tokenspeed_only()
    {
        use smg_grpc_client::{
            sglang_proto::sglang_scheduler_server::SglangScheduler,
            vllm_proto::vllm_engine_server::VllmEngine,
        };

        #[expect(
            clippy::field_reassign_with_default,
            reason = "avoid external crate struct literal"
        )]
        let loads_only_req = || {
            let mut req = common::SubscribeKvEventsRequest::default();
            req.loads_only = true;
            req
        };

        // Advance well under HEARTBEAT_INTERVAL (1 s) but past LOAD_TICK (100 ms) so only a
        // change-triggered push arrives within this window.
        let change_window = Duration::from_millis(250);
        assert!(change_window > LOAD_TICK && change_window < HEARTBEAT_INTERVAL);

        // 1. Realistic vLLM and TokenSpeed workers: stating null pushes active_token_usage ==
        //    None; clearing pushes active_token_usage == Some(0.0) on the same subscription.
        for (wire, port) in [
            (SchedulerWire::Vllm, 64_903),
            (SchedulerWire::TokenSpeed, 64_905),
        ] {
            let (mut svc, _stop) = MockScheduler::for_tests(
                Config {
                    realistic: true,
                    grpc_wire: wire,
                    ..Config::default()
                },
                port,
            );
            let reg = stated_load::register(&svc.name, 1);
            svc.stated = reg.source();
            let mut stream = match wire {
                SchedulerWire::Vllm => {
                    VllmEngine::subscribe_kv_events(&svc, Request::new(loads_only_req()))
                        .await
                        .expect("subscribed")
                        .into_inner()
                }
                SchedulerWire::TokenSpeed => {
                    TokenSpeedScheduler::subscribe_kv_events(&svc, Request::new(loads_only_req()))
                        .await
                        .expect("subscribed")
                        .into_inner()
                }
                other => panic!("unexpected wire {other:?}"),
            };
            let initial = tokio::time::timeout(change_window, stream.next())
                .await
                .expect("initial push")
                .expect("item")
                .expect("batch")
                .load
                .expect("load");
            assert_eq!(initial.token_usage, 0.0, "{wire:?}");
            assert_eq!(initial.active_token_usage, Some(0.0), "{wire:?}");

            stated_load::replace(
                &svc.name,
                Some(serde_json::json!({ "active_token_usage": null })),
            )
            .unwrap()
            .expect("registered");
            let after_null = tokio::time::timeout(change_window, stream.next())
                .await
                .expect("null presence transition must push before heartbeat")
                .expect("item")
                .expect("batch")
                .load
                .expect("load");
            assert_eq!(after_null.token_usage, 0.0, "{wire:?}");
            assert_eq!(after_null.active_token_usage, None, "{wire:?}");

            stated_load::replace(&svc.name, None)
                .unwrap()
                .expect("registered");
            let after_clear = tokio::time::timeout(change_window, stream.next())
                .await
                .expect("clear presence transition must push before heartbeat")
                .expect("item")
                .expect("batch")
                .load
                .expect("load");
            assert_eq!(after_clear.token_usage, 0.0, "{wire:?}");
            assert_eq!(after_clear.active_token_usage, Some(0.0), "{wire:?}");
        }

        // 2. Realistic SGLang worker keeps today's load_changed behavior: stating
        //    active_token_usage equal to token_usage (0.0) does not trigger a change push before
        //    the heartbeat.
        let (mut sglang_svc, _stop_sglang) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_wire: SchedulerWire::Sglang,
                ..Config::default()
            },
            64_904,
        );
        let sglang_reg = stated_load::register(&sglang_svc.name, 1);
        sglang_svc.stated = sglang_reg.source();
        let mut sglang_stream =
            SglangScheduler::subscribe_kv_events(&sglang_svc, Request::new(loads_only_req()))
                .await
                .expect("subscribed")
                .into_inner();
        let initial = tokio::time::timeout(change_window, sglang_stream.next())
            .await
            .expect("initial push")
            .expect("item")
            .expect("batch")
            .load
            .expect("load");
        assert_eq!(initial.token_usage, 0.0);
        assert_eq!(initial.active_token_usage, None);

        stated_load::replace(
            &sglang_svc.name,
            Some(serde_json::json!({ "active_token_usage": 0.0 })),
        )
        .unwrap()
        .expect("registered");
        assert!(
            tokio::time::timeout(change_window, sglang_stream.next())
                .await
                .is_err(),
            "Sglang: presence change with same numeric value must not push ahead of heartbeat"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn realistic_subscription_pushes_on_load_change_without_presence_change() {
        use smg_grpc_client::{
            sglang_proto::{self as sglang, sglang_scheduler_server::SglangScheduler},
            vllm_proto::{self as vllm, vllm_engine_server::VllmEngine},
        };

        #[expect(
            clippy::field_reassign_with_default,
            reason = "avoid external crate struct literal"
        )]
        let loads_only_req = || {
            let mut req = common::SubscribeKvEventsRequest::default();
            req.loads_only = true;
            req
        };

        let engine_params = || engine::EngineParams {
            kv_capacity_tokens: 64,
            block_size: 16,
            max_running: 4,
            timing: engine::TimingModel::Linear {
                prefill_tps: 1_000_000.0,
                decode_base_ms: 20.0,
                decode_per_req_ms: 0.0,
            },
            ..Default::default()
        };

        // Advance past LOAD_TICK (100 ms) while staying well under HEARTBEAT_INTERVAL (1 s) so
        // only a load_changed push arrives within this window.
        let change_window = Duration::from_millis(250);
        assert!(change_window > LOAD_TICK && change_window < HEARTBEAT_INTERVAL);

        // 1. Realistic vLLM worker: starting an in-process request keeps active_token_usage
        //    Some(_) (no presence change) while moving running_requests and token_usage.
        let (vllm_svc, _stop_vllm) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_wire: SchedulerWire::Vllm,
                engine: engine_params(),
                ..Config::default()
            },
            64_906,
        );
        let mut vllm_stream =
            VllmEngine::subscribe_kv_events(&vllm_svc, Request::new(loads_only_req()))
                .await
                .expect("subscribed")
                .into_inner();
        let initial = tokio::time::timeout(change_window, vllm_stream.next())
            .await
            .expect("vllm initial push")
            .expect("item")
            .expect("batch")
            .load
            .expect("load");
        assert_eq!(initial.running_requests, 0);
        assert_eq!(initial.waiting_requests, 0);
        assert_eq!(initial.num_used_tokens, Some(0));
        assert_eq!(initial.max_total_num_tokens, Some(64));
        assert_eq!(initial.token_usage, 0.0);
        assert_eq!(initial.active_token_usage, Some(0.0));

        #[expect(
            clippy::field_reassign_with_default,
            reason = "avoid external crate struct literal"
        )]
        let vllm_req = {
            let mut tokenized = vllm::TokenizedInput::default();
            tokenized.input_ids = (1..=16).collect();
            let mut sampling = vllm::SamplingParams::default();
            sampling.max_tokens = Some(10_000);
            let mut req = vllm::GenerateRequest::default();
            req.request_id = "vllm-load-change".to_string();
            req.input = Some(vllm::generate_request::Input::Tokenized(tokenized));
            req.sampling_params = Some(sampling);
            req.stream = true;
            req
        };
        let mut vllm_busy = VllmEngine::generate(&vllm_svc, Request::new(vllm_req))
            .await
            .expect("vllm busy accepted")
            .into_inner();
        let vllm_first = tokio::time::timeout(change_window, vllm_busy.next())
            .await
            .expect("vllm first chunk")
            .expect("stream item")
            .expect("ok frame");
        assert!(
            matches!(
                vllm_first.response,
                Some(vllm::generate_response::Response::Chunk(_))
            ),
            "{vllm_first:?}"
        );
        vllm_svc.ranks[0].engine.pause();

        let moved = tokio::time::timeout(change_window, vllm_stream.next())
            .await
            .expect("vllm load change must push before heartbeat")
            .expect("item")
            .expect("batch")
            .load
            .expect("load");
        assert_eq!(moved.running_requests, 1);
        assert_eq!(moved.waiting_requests, 0);
        assert_eq!(moved.num_used_tokens, Some(32));
        assert_eq!(moved.max_total_num_tokens, Some(64));
        assert_eq!(moved.token_usage, 0.5);
        assert_eq!(moved.active_token_usage, Some(0.5));

        vllm_svc.abort_everywhere("vllm-load-change");
        vllm_svc.ranks[0].engine.resume();
        let _ = tokio::time::timeout(Duration::from_secs(1), vllm_busy.collect::<Vec<_>>()).await;

        // 2. Realistic SGLang worker: the vLLM presence rule does not apply and active_token_usage
        //    stays None, so starting an in-process request pushes solely via load_changed.
        let (sglang_svc, _stop_sglang) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_wire: SchedulerWire::Sglang,
                engine: engine_params(),
                ..Config::default()
            },
            64_907,
        );
        let mut sglang_stream =
            SglangScheduler::subscribe_kv_events(&sglang_svc, Request::new(loads_only_req()))
                .await
                .expect("subscribed")
                .into_inner();
        let initial = tokio::time::timeout(change_window, sglang_stream.next())
            .await
            .expect("sglang initial push")
            .expect("item")
            .expect("batch")
            .load
            .expect("load");
        assert_eq!(initial.running_requests, 0);
        assert_eq!(initial.waiting_requests, 0);
        assert_eq!(initial.num_used_tokens, Some(0));
        assert_eq!(initial.max_total_num_tokens, Some(64));
        assert_eq!(initial.token_usage, 0.0);
        assert_eq!(initial.active_token_usage, None);

        #[expect(
            clippy::field_reassign_with_default,
            reason = "avoid external crate struct literal"
        )]
        let sglang_req = {
            let mut tokenized = sglang::TokenizedInput::default();
            tokenized.input_ids = (1..=16).collect();
            let mut sampling = sglang::SamplingParams::default();
            sampling.max_new_tokens = Some(10_000);
            let mut req = sglang::GenerateRequest::default();
            req.request_id = "sglang-load-change".to_string();
            req.tokenized = Some(tokenized);
            req.sampling_params = Some(sampling);
            req.stream = true;
            req
        };
        let mut sglang_busy = SglangScheduler::generate(&sglang_svc, Request::new(sglang_req))
            .await
            .expect("sglang busy accepted")
            .into_inner();
        let sglang_first = tokio::time::timeout(change_window, sglang_busy.next())
            .await
            .expect("sglang first chunk")
            .expect("stream item")
            .expect("ok frame");
        assert!(
            matches!(
                sglang_first.response,
                Some(sglang::generate_response::Response::Chunk(_))
            ),
            "{sglang_first:?}"
        );
        sglang_svc.ranks[0].engine.pause();

        let moved = tokio::time::timeout(change_window, sglang_stream.next())
            .await
            .expect("sglang load change must push before heartbeat")
            .expect("item")
            .expect("batch")
            .load
            .expect("load");
        assert_eq!(moved.running_requests, 1);
        assert_eq!(moved.waiting_requests, 0);
        assert_eq!(moved.num_used_tokens, Some(32));
        assert_eq!(moved.max_total_num_tokens, Some(64));
        assert_eq!(moved.token_usage, 0.5);
        assert_eq!(moved.active_token_usage, None);

        sglang_svc.abort_everywhere("sglang-load-change");
        sglang_svc.ranks[0].engine.resume();
        let _ = tokio::time::timeout(Duration::from_secs(1), sglang_busy.collect::<Vec<_>>()).await;
    }

    #[test]
    fn tokenspeed_active_token_usage_differs_from_vllm_on_range_sign_and_running_zero() {
        let snap = |running: i32, usage: f64| engine::LoadSnapshot {
            num_running_reqs: running,
            token_usage: usage,
            ..Default::default()
        };

        assert_eq!(
            tokenspeed_active_token_usage(&snap(0, 0.0), None),
            Some(0.0)
        );
        assert_eq!(vllm_active_token_usage(&snap(0, 0.0), None), Some(0.0));
        assert_eq!(
            tokenspeed_active_token_usage(&snap(2, 0.4), None),
            Some(0.4)
        );
        assert_eq!(vllm_active_token_usage(&snap(2, 0.4), None), Some(0.4));

        let ts_neg_zero = tokenspeed_active_token_usage(&snap(0, -0.0), None).expect("ts -0.0");
        assert!(ts_neg_zero.is_sign_negative());
        let vllm_pos_zero = vllm_active_token_usage(&snap(0, -0.0), None).expect("vllm +0.0");
        assert!(vllm_pos_zero.is_sign_positive());

        assert_eq!(
            tokenspeed_active_token_usage(&snap(3, 0.0), None),
            Some(0.0)
        );
        assert_eq!(vllm_active_token_usage(&snap(3, 0.0), None), None);

        for bad in [-0.5, 1.5, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                tokenspeed_active_token_usage(&snap(1, bad), None),
                Some(bad),
                "tokenspeed must pass {bad} through"
            );
            assert_eq!(vllm_active_token_usage(&snap(1, bad), None), None);
        }
        assert!(tokenspeed_active_token_usage(&snap(1, f64::NAN), None)
            .expect("ts NaN")
            .is_nan());
        assert_eq!(vllm_active_token_usage(&snap(1, f64::NAN), None), None);

        assert_eq!(
            tokenspeed_active_token_usage(&snap(1, 0.9), Some(Some(0.25))),
            Some(0.25)
        );
        assert_eq!(
            tokenspeed_active_token_usage(&snap(1, 0.9), Some(None)),
            None
        );
    }

    #[tokio::test]
    async fn tokenspeed_mock_reports_active_token_usage_on_poll_and_push() {
        async fn poll_and_push(svc: &MockScheduler) -> (ts::SchedulerLoad, common::EngineLoad) {
            let req = common::SubscribeKvEventsRequest {
                loads_only: true,
                ..Default::default()
            };
            let poll = TokenSpeedScheduler::get_loads(svc, Request::new(Default::default()))
                .await
                .expect("polled")
                .into_inner();
            let mut records = TokenSpeedScheduler::subscribe_kv_events(svc, Request::new(req))
                .await
                .expect("subscribed")
                .into_inner();
            let record = tokio::time::timeout(Duration::from_secs(2), records.next())
                .await
                .expect("initial tick")
                .expect("an item")
                .expect("a batch")
                .load
                .expect("a load record");
            (poll.loads[0].clone(), record)
        }

        // 1. Canned TokenSpeed worker: idle and busy both report Some(0.0), and stated
        //    overrides including out-of-range usage and explicit null are honored.
        let (mut canned, _stop_canned) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::TokenSpeed,
                ..Config::default()
            },
            64_908,
        );
        let registration = stated_load::register(&canned.name, 1);
        canned.stated = registration.source();

        let (polled, pushed) = poll_and_push(&canned).await;
        assert!(!polled.is_placeholder);
        assert_eq!(polled.num_running_reqs, 0);
        assert_eq!(polled.token_usage, 0.0);
        assert_eq!(pushed.token_usage, 0.0);
        assert_eq!(
            [polled.active_token_usage, pushed.active_token_usage],
            [Some(0.0); 2]
        );

        let make_ts_req = |id: &str, max_new: u32| ts::GenerateRequest {
            request_id: id.to_string(),
            tokenized: Some(ts::TokenizedInput {
                input_ids: (1..=16).collect(),
                ..Default::default()
            }),
            sampling_params: Some(ts::SamplingParams {
                max_new_tokens: Some(max_new),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };

        // Busy canned TokenSpeed worker: num_running_reqs == 1, token_usage == 0.0 -> Some(0.0)
        // (differs intentionally from vLLM, which leaves active_token_usage unset when busy canned).
        let canned_busy =
            TokenSpeedScheduler::generate(&canned, Request::new(make_ts_req("ts-canned-busy", 4)))
                .await
                .expect("canned busy accepted")
                .into_inner();
        let (polled, pushed) = poll_and_push(&canned).await;
        assert_eq!(polled.num_running_reqs, 1);
        assert_eq!(polled.token_usage, 0.0);
        assert_eq!(pushed.token_usage, 0.0);
        assert_eq!(
            [polled.active_token_usage, pushed.active_token_usage],
            [Some(0.0); 2]
        );
        drop(canned_busy);

        for (body, want_running, want_usage, want_active) in [
            (
                serde_json::json!({ "num_running_reqs": 3, "token_usage": 0.0 }),
                3,
                0.0,
                Some(0.0),
            ),
            (
                serde_json::json!({ "token_usage": 0.95 }),
                0,
                0.95,
                Some(0.95),
            ),
            (serde_json::json!({ "token_usage": 1.5 }), 0, 1.5, Some(1.5)),
            (
                serde_json::json!({ "token_usage": 0.95, "active_token_usage": 0.25 }),
                0,
                0.95,
                Some(0.25),
            ),
            (
                serde_json::json!({ "token_usage": 0.95, "active_token_usage": null }),
                0,
                0.95,
                None,
            ),
        ] {
            stated_load::replace(&canned.name, Some(body))
                .unwrap()
                .expect("registered worker");
            let (polled, pushed) = poll_and_push(&canned).await;
            assert_eq!(polled.num_running_reqs, want_running);
            assert_eq!(polled.token_usage, want_usage);
            assert_eq!(pushed.token_usage, want_usage);
            assert_eq!(
                [polled.active_token_usage, pushed.active_token_usage],
                [want_active; 2]
            );
        }

        // 2. Realistic TokenSpeed worker: idle with warm prefix cache reports Some(0.0); busy
        //    reports referenced-blocks ratio Some(0.5) on both poll and push.
        let (real, _stop_real) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_wire: SchedulerWire::TokenSpeed,
                engine: engine::EngineParams {
                    kv_capacity_tokens: 64,
                    block_size: 16,
                    prefix_cache: true,
                    max_running: 4,
                    timing: engine::TimingModel::Linear {
                        prefill_tps: 1_000_000.0,
                        decode_base_ms: 200.0,
                        decode_per_req_ms: 0.0,
                    },
                    ..Default::default()
                },
                ..Config::default()
            },
            64_921,
        );

        let warm = TokenSpeedScheduler::generate(&real, Request::new(make_ts_req("ts-warm", 1)))
            .await
            .expect("warm accepted")
            .into_inner();
        let warm_frames: Vec<_> = tokio::time::timeout(Duration::from_secs(5), warm.collect())
            .await
            .expect("warm completes");
        assert!(warm_frames.iter().all(Result::is_ok), "{warm_frames:?}");
        let idle_snap = real.ranks[0].engine.load();
        assert_eq!(idle_snap.num_running_reqs, 0);
        assert_eq!(idle_snap.num_cached_blocks, 1, "prefix cache must be warm");

        let (polled, pushed) = poll_and_push(&real).await;
        assert_eq!(polled.token_usage, 0.0);
        assert_eq!(pushed.token_usage, 0.0);
        assert_eq!(
            [polled.active_token_usage, pushed.active_token_usage],
            [Some(0.0); 2]
        );

        let mut busy =
            TokenSpeedScheduler::generate(&real, Request::new(make_ts_req("ts-busy", 10_000)))
                .await
                .expect("busy accepted")
                .into_inner();
        let first = tokio::time::timeout(Duration::from_secs(5), busy.next())
            .await
            .expect("first chunk")
            .expect("stream item")
            .expect("ok frame");
        assert!(
            matches!(
                first.response,
                Some(ts::generate_response::Response::Chunk(_))
            ),
            "{first:?}"
        );
        real.ranks[0].engine.pause();

        let (polled, pushed) = poll_and_push(&real).await;
        assert_eq!(polled.num_running_reqs, 1);
        assert_eq!(polled.num_used_tokens, 32);
        assert_eq!(polled.token_usage, 0.5);
        assert_eq!(pushed.token_usage, 0.5);
        assert_eq!(
            [polled.active_token_usage, pushed.active_token_usage],
            [Some(0.5); 2]
        );

        real.abort_everywhere("ts-busy");
        real.ranks[0].engine.resume();
        let _ = tokio::time::timeout(Duration::from_secs(5), busy.collect::<Vec<_>>()).await;
    }

    #[tokio::test]
    async fn stated_skipped_waiting_is_ignored_on_grpc_load_wires() {
        use smg_grpc_client::{
            sglang_proto::sglang_scheduler_server::SglangScheduler,
            trtllm_proto::trtllm_service_server::TrtllmService,
            vllm_proto::vllm_engine_server::VllmEngine,
        };

        let loads_only_req = || common::SubscribeKvEventsRequest {
            loads_only: true,
            ..Default::default()
        };

        let base = serde_json::json!({ "num_waiting_reqs": 3, "token_usage": 0.25 });
        let with_skipped = serde_json::json!({
            "num_waiting_reqs": 3,
            "num_skipped_waiting_reqs": 4,
            "token_usage": 0.25,
        });

        for (wire, port) in [
            (SchedulerWire::Vllm, 64_911),
            (SchedulerWire::Sglang, 64_912),
            (SchedulerWire::TokenSpeed, 64_913),
            (SchedulerWire::Trtllm, 64_914),
        ] {
            let (mut service, _stop) = MockScheduler::for_tests(
                Config {
                    grpc_wire: wire,
                    ..Default::default()
                },
                port,
            );
            let registration = stated_load::register(&service.name, 1);
            service.stated = registration.source();

            let mut snapshots = Vec::new();
            for body in [&base, &with_skipped] {
                stated_load::replace(&service.name, Some(body.clone()))
                    .unwrap()
                    .expect("registered worker");
                let (polled_waiting, pushed) = match wire {
                    SchedulerWire::Vllm => {
                        let poll =
                            VllmEngine::get_loads(&service, Request::new(Default::default()))
                                .await
                                .expect("poll")
                                .into_inner();
                        let mut stream = VllmEngine::subscribe_kv_events(
                            &service,
                            Request::new(loads_only_req()),
                        )
                        .await
                        .expect("sub")
                        .into_inner();
                        let rec = tokio::time::timeout(Duration::from_secs(2), stream.next())
                            .await
                            .expect("tick")
                            .expect("item")
                            .expect("batch")
                            .load
                            .expect("load");
                        (poll.loads[0].num_waiting_reqs, rec)
                    }
                    SchedulerWire::Sglang => {
                        let poll =
                            SglangScheduler::get_loads(&service, Request::new(Default::default()))
                                .await
                                .expect("poll")
                                .into_inner();
                        let mut stream = SglangScheduler::subscribe_kv_events(
                            &service,
                            Request::new(loads_only_req()),
                        )
                        .await
                        .expect("sub")
                        .into_inner();
                        let rec = tokio::time::timeout(Duration::from_secs(2), stream.next())
                            .await
                            .expect("tick")
                            .expect("item")
                            .expect("batch")
                            .load
                            .expect("load");
                        (poll.loads[0].num_waiting_reqs, rec)
                    }
                    SchedulerWire::TokenSpeed => {
                        let poll = TokenSpeedScheduler::get_loads(
                            &service,
                            Request::new(Default::default()),
                        )
                        .await
                        .expect("poll")
                        .into_inner();
                        let mut stream = TokenSpeedScheduler::subscribe_kv_events(
                            &service,
                            Request::new(loads_only_req()),
                        )
                        .await
                        .expect("sub")
                        .into_inner();
                        let rec = tokio::time::timeout(Duration::from_secs(2), stream.next())
                            .await
                            .expect("tick")
                            .expect("item")
                            .expect("batch")
                            .load
                            .expect("load");
                        (poll.loads[0].num_waiting_reqs, rec)
                    }
                    SchedulerWire::Trtllm => {
                        let poll =
                            TrtllmService::get_loads(&service, Request::new(Default::default()))
                                .await
                                .expect("poll")
                                .into_inner();
                        let mut stream = TrtllmService::subscribe_kv_events(
                            &service,
                            Request::new(loads_only_req()),
                        )
                        .await
                        .expect("sub")
                        .into_inner();
                        let rec = tokio::time::timeout(Duration::from_secs(2), stream.next())
                            .await
                            .expect("tick")
                            .expect("item")
                            .expect("batch")
                            .load
                            .expect("load");
                        (poll.loads[0].num_waiting_reqs, rec)
                    }
                };
                assert_eq!(polled_waiting, 3, "{wire:?}");
                assert_eq!(pushed.waiting_requests, 3, "{wire:?}");
                snapshots.push((polled_waiting, pushed));
            }
            assert_eq!(snapshots[0], snapshots[1], "{wire:?} must ignore skipped");
        }
    }

    #[tokio::test]
    async fn the_worker_a_values_flag_names_states_its_list_on_every_load_path() {
        use smg_grpc_client::{
            sglang_proto::sglang_scheduler_server::SglangScheduler,
            vllm_proto::vllm_engine_server::VllmEngine,
        };
        let value = |value: f64, age_ms| common::NamedValue {
            name: "queue_age".to_string(),
            unit: "ms".to_string(),
            value,
            age_ms,
        };
        let whole = vec![value(6.5, Some(37)), value(0.5, None)];
        let own = vec![value(1.5, None)];
        let cfg = Config {
            realistic: true,
            grpc_dp_size: 2,
            worker_load_values: [
                ("grpc:65141".to_string(), whole.clone()),
                ("grpc:65141:r1".to_string(), own.clone()),
            ]
            .into(),
            ..Default::default()
        };
        let (named, _stop) = MockScheduler::for_tests(cfg.clone(), 65_141);
        let (other, _stop_other) = MockScheduler::for_tests(cfg, 65_142);
        for (service, stated) in [(&named, [whole, own]), (&other, [Vec::new(), Vec::new()])] {
            let on_sg = SglangScheduler::get_loads(service, Request::new(Default::default()))
                .await
                .expect("loads")
                .into_inner();
            let on_vllm = VllmEngine::get_loads(service, Request::new(Default::default()))
                .await
                .expect("loads")
                .into_inner();
            let on_ts = TokenSpeedScheduler::get_loads(service, Request::new(Default::default()))
                .await
                .expect("loads")
                .into_inner();
            let mut records = TokenSpeedScheduler::subscribe_kv_events(
                service,
                Request::new(common::SubscribeKvEventsRequest {
                    loads_only: true,
                    ..Default::default()
                }),
            )
            .await
            .expect("subscribed")
            .into_inner();
            for (rank, stated) in stated.iter().enumerate() {
                let polled = [
                    &on_sg.loads[rank].values,
                    &on_vllm.loads[rank].values,
                    &on_ts.loads[rank].values,
                ];
                assert_eq!(polled, [stated; 3], "{} rank {rank}", service.name);
                let batch = tokio::time::timeout(Duration::from_secs(2), records.next())
                    .await
                    .expect("a record at the first tick")
                    .expect("an item")
                    .expect("a batch");
                assert_eq!(batch.dp_rank, i32::try_from(rank).ok());
                let record = batch.load.expect("a load record");
                assert_eq!(&record.values, stated, "{} rank {rank}", service.name);
            }
            drop(records);
            let mut events = TokenSpeedScheduler::subscribe_kv_events(
                service,
                Request::new(common::SubscribeKvEventsRequest {
                    load_records_before_first_batch: true,
                    ..Default::default()
                }),
            )
            .await
            .expect("subscribed")
            .into_inner();
            for (rank, stated) in stated.iter().enumerate() {
                let batch = tokio::time::timeout(Duration::from_secs(2), events.next())
                    .await
                    .expect("a record ahead of the first batch")
                    .expect("an item")
                    .expect("a batch");
                assert_eq!(batch.dp_rank, i32::try_from(rank).ok());
                let record = batch.load.expect("a load record");
                assert_eq!(&record.values, stated, "{} rank {rank}", service.name);
            }
        }
    }

    #[tokio::test]
    async fn a_canned_workers_polled_row_carries_no_resident_tokens() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_131);
        let loads = service
            .get_loads(Request::new(ts::GetLoadsRequest::default()))
            .await
            .expect("loads")
            .into_inner();
        let counted: Vec<Option<i64>> = loads
            .loads
            .iter()
            .map(|load| load.num_resident_tokens)
            .collect();
        assert_eq!(
            counted,
            vec![None],
            "one row, and no count of what it holds"
        );
    }

    #[tokio::test]
    async fn loads_and_server_info_report_the_ranks() {
        let (service, _stop) = scheduler_with_ranks(4, 65_103);
        let loads = service
            .get_loads(Request::new(ts::GetLoadsRequest::default()))
            .await
            .expect("loads")
            .into_inner();
        assert_eq!(loads.dp_rank_count, 4);
        let ranks: Vec<i32> = loads.loads.iter().map(|load| load.dp_rank).collect();
        assert_eq!(ranks, vec![0, 1, 2, 3]);
        assert!(
            loads
                .loads
                .iter()
                .all(|load| load.prefill_throughput.is_none()),
            "no rank has prefilled: no measured capacity yet"
        );
        assert!(
            loads
                .loads
                .iter()
                .all(|load| load.num_resident_tokens == Some(0)),
            "an idle rank counts zero resident tokens, never none"
        );
        let one = service
            .get_loads(Request::new(ts::GetLoadsRequest {
                dp_rank: Some(3),
                include: Vec::new(),
            }))
            .await
            .expect("loads")
            .into_inner();
        assert_eq!(
            (one.dp_rank_count, one.loads.len(), one.loads[0].dp_rank),
            (1, 1, 3)
        );
        let info = service
            .get_server_info(Request::new(ts::GetServerInfoRequest::default()))
            .await
            .expect("info")
            .into_inner();
        let width = info
            .server_args
            .expect("server args")
            .fields
            .remove("dp_size")
            .expect("dp_size");
        assert_eq!(
            width.kind,
            Some(prost_types::value::Kind::StringValue("4".to_string()))
        );
    }

    #[tokio::test]
    async fn a_load_fail_answers_a_load_poll_with_its_status() {
        let (service, _stop) = scheduler_with_ranks(2, 65_117);
        let poll = |dp_rank| {
            service.get_loads(Request::new(ts::GetLoadsRequest {
                dp_rank,
                include: Vec::new(),
            }))
        };
        let ranks = |answer: Response<ts::GetLoadsResponse>| -> Vec<i32> {
            let loads = answer.into_inner().loads;
            loads.iter().map(|load| load.dp_rank).collect()
        };
        service.ranks[1].engine.fault_load_fail(501).expect("armed");
        assert_eq!(
            ranks(poll(None).await.expect("rank 0 reports")),
            vec![0],
            "the rank under the hook has no row"
        );
        let refused = poll(Some(1)).await.expect_err("no row is left");
        assert_eq!(refused.code(), Code::Unimplemented);
        service.ranks[1].engine.fault_load_fail(422).expect("armed");
        let refused = poll(Some(1)).await.expect_err("no row is left");
        assert_eq!(refused.code(), Code::FailedPrecondition);
        assert!(!smg_grpc_client::is_constraint_failure(&refused));
        service.ranks[1].engine.fault_load_fail(0).expect("cleared");
        assert_eq!(ranks(poll(None).await.expect("both report")), vec![0, 1]);
    }

    fn load_source(engine: Engine, dp_rank: usize) -> RankLoadSource {
        RankLoadSource {
            stated: Arc::default(),
            dp_rank,
            dp_rank_count: 1,
            state: RankState::Realistic(Rank {
                engine,
                prefill_pending: Arc::default(),
                in_flight: Arc::default(),
            }),
            loads_like: LoadsLike::Mock,
            step_reports: false,
            wire: SchedulerWire::Vllm,
            values: Arc::default(),
        }
    }

    #[tokio::test]
    async fn a_load_record_counts_resident_tokens_where_the_wire_reports_them() {
        let mut source = load_source(Engine::spawn(engine::EngineParams::default()), 0);
        for (wire, wanted) in [
            (SchedulerWire::TokenSpeed, Some(0)),
            (SchedulerWire::Vllm, None),
        ] {
            source.wire = wire;
            let sample = source.sample(false).expect("unmuted");
            assert_eq!(sample.record.num_resident_tokens, wanted);
        }
    }

    #[tokio::test]
    async fn a_load_record_carries_the_queued_token_work_on_both_shapes() {
        let mut source = load_source(Engine::spawn(engine::EngineParams::default()), 0);
        for like in [LoadsLike::Mock, LoadsLike::Vllm] {
            source.loads_like = like;
            let sample = source.sample(false).expect("unmuted");
            assert_eq!(sample.record.waiting_uncached_tokens, Some(0), "{like:?}");
        }
    }

    #[tokio::test]
    async fn the_cut_hook_ends_a_loads_only_subscription() {
        let (service, _stop) = scheduler_with_ranks(2, 65_116);
        let mut records = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                loads_only: true,
                ..Default::default()
            }))
            .await
            .expect("subscribed")
            .into_inner();
        let first = tokio::time::timeout(Duration::from_secs(2), records.next())
            .await
            .expect("a record at the first tick")
            .expect("an item")
            .expect("a batch");
        assert!(first.load.is_some_and(|load| load.load_only));

        service.ranks[1].engine.fault_cut_streams();
        let cut = tokio::time::timeout(Duration::from_secs(2), records.next())
            .await
            .expect("the cut reaches the stream")
            .expect("as an item")
            .expect_err("that is a status");
        assert_eq!(cut.code(), Code::Unavailable);
        assert!(records.next().await.is_none(), "nothing follows the status");
        assert_eq!(service.ranks[1].engine.fault_status().stream_cuts, 1);
        assert_eq!(service.ranks[0].engine.fault_status().stream_cuts, 0);
    }

    #[tokio::test]
    async fn a_loads_only_subscription_streams_each_ranks_record_and_no_events() {
        let (service, _stop) = scheduler_with_ranks(3, 65_105);
        let mut records = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                loads_only: true,
                ..Default::default()
            }))
            .await
            .expect("subscribed")
            .into_inner();
        let mut ranks = Vec::new();
        for _ in 0..3 {
            let batch = tokio::time::timeout(Duration::from_secs(2), records.next())
                .await
                .expect("a record at the first tick")
                .expect("an item")
                .expect("a batch");
            assert!(batch.load.as_ref().is_some_and(|load| load.load_only));
            assert!(batch.events.is_empty());
            assert_eq!(batch.sequence_number, 0);
            ranks.push(batch.dp_rank.expect("a rank"));
        }
        ranks.sort_unstable();
        assert_eq!(ranks, vec![0, 1, 2]);

        let mut request = generate_request("dp-loads-1", Some(1), 4);
        request.tokenized = Some(ts::TokenizedInput {
            input_ids: (100..180).collect(),
            ..Default::default()
        });
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        while stream.next().await.is_some() {}
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let batch = tokio::time::timeout_at(deadline, records.next())
                .await
                .expect("rank 1's record in time")
                .expect("an item")
                .expect("a batch");
            assert!(batch.events.is_empty(), "{batch:?}");
            assert!(batch.load.as_ref().is_some_and(|load| load.load_only));
            if batch.dp_rank == Some(1) {
                assert!(
                    batch
                        .load
                        .as_ref()
                        .and_then(|load| load.prefill_throughput)
                        .is_some_and(|rate| rate > 0.0),
                    "{batch:?}"
                );
                break;
            }
        }
        let rank1 = service
            .get_loads(Request::new(ts::GetLoadsRequest {
                dp_rank: Some(1),
                include: Vec::new(),
            }))
            .await
            .expect("loads")
            .into_inner();
        assert!(
            rank1.loads[0]
                .prefill_throughput
                .is_some_and(|rate| rate > 0.0),
            "the poll reports it too: {rank1:?}"
        );
    }

    #[tokio::test]
    async fn a_worker_without_grpc_kv_events_keeps_its_cache() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_kv_events: false,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Default::default()
            },
            65_143,
        );
        let mut cached = Vec::new();
        for id in ["quiet-1", "quiet-2"] {
            let mut request = generate_request(id, None, 4);
            request.tokenized = Some(ts::TokenizedInput {
                input_ids: (100..180).collect(),
                ..Default::default()
            });
            let mut stream = service
                .generate(Request::new(request))
                .await
                .expect("accepted")
                .into_inner();
            while let Some(frame) = stream.next().await {
                if let Some(ts::generate_response::Response::Complete(complete)) =
                    frame.expect("a frame").response
                {
                    cached.push(complete.cached_tokens);
                }
            }
        }
        assert_eq!(cached, [0, 64], "the second reads the first's blocks");
        let subscribe = |loads_only| {
            service.subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only,
                content_hashes_only: false,
                publisher_incarnation: 0,
            }))
        };
        let refused = subscribe(false).await.err().expect("no KV events");
        assert_eq!(refused.code(), Code::Unimplemented);
        let mut records = subscribe(true).await.expect("load records").into_inner();
        let first = tokio::time::timeout(Duration::from_secs(5), records.next())
            .await
            .expect("a record in time")
            .expect("an item")
            .expect("a record");
        assert!(first.load.is_some_and(|load| load.load_only));
    }

    #[tokio::test]
    async fn grpc_multi_turn_pair_omits_last_token_block_and_streams_ruled_kv_events() {
        let out = vec![201_u32, 202, 203, 204, 205, 206];
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                engine: engine::EngineParams {
                    block_size: 4,
                    output_prefix: out.clone(),
                    timing: engine::TimingModel::linear(),
                    pass_time_scale: 0.001,
                    ..Default::default()
                },
                ..Default::default()
            },
            65_144,
        );
        let mut kv_stream = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: false,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: 0,
            }))
            .await
            .expect("kv events")
            .into_inner();

        let run = |id: &'static str, ids: Vec<u32>, max_new: u32| {
            let service = &service;
            async move {
                tokio::time::timeout(Duration::from_secs(20), async move {
                    let mut req = generate_request(id, None, max_new);
                    req.tokenized = Some(ts::TokenizedInput {
                        input_ids: ids,
                        ..Default::default()
                    });
                    let mut stream = service
                        .generate(Request::new(req))
                        .await
                        .expect("accepted")
                        .into_inner();
                    let mut streamed = Vec::new();
                    while let Some(frame) = stream.next().await {
                        match frame.expect("frame").response {
                            Some(ts::generate_response::Response::Chunk(chunk)) => {
                                streamed.extend(chunk.token_ids);
                            }
                            Some(ts::generate_response::Response::Complete(complete)) => {
                                assert_eq!(complete.output_ids, streamed);
                                return (complete.cached_tokens, complete.output_ids);
                            }
                            _ => {}
                        }
                    }
                    panic!("{id}: missing Complete");
                })
                .await
                .unwrap_or_else(|_| panic!("{id}: timed out after 20s"))
            }
        };

        let p_bound: Vec<u32> = (10..16).collect();
        let (c1, o1) = run("turn-1-bound", p_bound.clone(), 6).await;
        assert_eq!((c1, o1.as_slice()), (0, out.as_slice()));
        let t2_bound: Vec<u32> = p_bound
            .iter()
            .copied()
            .chain(o1.iter().copied())
            .chain([301, 302])
            .collect();
        let keys_bound = Engine::block_keys(&t2_bound, 4);
        let (c2, _) = run("turn-2-bound", t2_bound, 1).await;
        assert_eq!(c2, 8, "turn 2 misses turn 1's last-token block");

        let p_short: Vec<u32> = (40..46).collect();
        let (c1s, o1s) = run("turn-1-short", p_short.clone(), 5).await;
        assert_eq!((c1s, o1s.as_slice()), (0, &out[..5]));
        let t2_short: Vec<u32> = p_short
            .iter()
            .copied()
            .chain(o1s.iter().copied())
            .chain([501, 502])
            .collect();
        let keys_short = Engine::block_keys(&t2_short, 4);
        let (c2s, _) = run("turn-2-short", t2_short, 1).await;
        assert_eq!(c2s, 8, "one token short of boundary loses nothing");

        let mut stores = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while stores.len() < 6 {
            let batch = tokio::time::timeout_at(deadline, kv_stream.next())
                .await
                .unwrap_or_else(|_| {
                    panic!(
                        "timed out waiting for 6 Stored events (got {})",
                        stores.len()
                    )
                })
                .expect("open")
                .expect("ok");
            for ev in batch.events {
                if let Some(common::kv_cache_event::Data::Stored(s)) = ev.data {
                    let hashes: Vec<u64> = s.blocks.iter().map(|b| b.block_hash as u64).collect();
                    stores.push((s.parent_block_hash.map(|h| h as u64), hashes));
                }
            }
        }
        assert_eq!(
            stores,
            [
                (None, vec![keys_bound[0]]),
                (Some(keys_bound[0]), vec![keys_bound[1]]),
                (Some(keys_bound[1]), vec![keys_bound[2]]),
                (None, vec![keys_short[0]]),
                (Some(keys_short[0]), vec![keys_short[1]]),
                (Some(keys_short[1]), vec![keys_short[2]]),
            ],
            "both multi-turn chains emit their ruled Stored events and parents"
        );
    }

    #[tokio::test]
    async fn one_subscription_carries_every_ranks_batches_with_their_ranks_records() {
        let (service, _stop) = scheduler_with_ranks(3, 65_104);
        let mut events = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: 0,
            }))
            .await
            .expect("subscribed")
            .into_inner();
        let first = tokio::time::timeout(Duration::from_secs(2), events.next())
            .await
            .expect("a record before the first batch")
            .expect("an item")
            .expect("a batch");
        assert!(first.load.as_ref().is_some_and(|load| load.load_only));
        assert_eq!((first.sequence_number, first.dp_rank), (0, Some(0)));

        let mut request = generate_request("dp-sub-2", Some(2), 4);
        request.tokenized = Some(ts::TokenizedInput {
            input_ids: (100..180).collect(),
            ..Default::default()
        });
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        while stream.next().await.is_some() {}
        let batch = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let batch = events.next().await.expect("an item").expect("a batch");
                if !batch.events.is_empty() {
                    break batch;
                }
            }
        })
        .await
        .expect("rank 2's batch in time");
        assert_eq!(batch.dp_rank, Some(2));
        assert!(batch.load.as_ref().is_some_and(|load| !load.load_only));
        let mut last_of_rank_2 = batch.sequence_number;
        let mut beats = std::collections::BTreeMap::new();
        while beats.len() < 3 {
            let batch = tokio::time::timeout(Duration::from_secs(5), events.next())
                .await
                .expect("a heartbeat in time")
                .expect("an item")
                .expect("a batch");
            if batch.events.is_empty() {
                assert!(batch.load.as_ref().is_some_and(|load| load.load_only));
                beats.insert(batch.dp_rank, batch.sequence_number);
            } else {
                last_of_rank_2 = batch.sequence_number;
                beats.remove(&Some(2));
            }
        }
        assert_eq!(
            beats,
            std::collections::BTreeMap::from([
                (Some(0), 0),
                (Some(1), 0),
                (Some(2), last_of_rank_2)
            ]),
            "every rank's heartbeat, each with the rank's own last sequence"
        );
    }

    #[tokio::test]
    async fn a_resume_cursor_over_several_ranks_is_out_of_range() {
        let (ranks, _stop) = scheduler_with_ranks(2, 65_106);
        let subscribed = ranks
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 5,
                ..Default::default()
            }))
            .await;
        let status = match subscribed {
            Err(status) => status,
            Ok(_) => panic!("a cursor over two ranks is refused"),
        };
        assert_eq!(status.code(), Code::OutOfRange);
        assert!(status.message().contains("resubscribe from zero"));

        let (one, _stop) = scheduler_with_ranks(1, 65_107);
        assert!(
            one.subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 5,
                ..Default::default()
            }))
            .await
            .is_ok(),
            "one rank resumes at its cursor"
        );
    }

    #[tokio::test]
    async fn load_records_before_the_first_batch_go_to_the_subscriber_that_asked() {
        let engine = Engine::spawn(engine::EngineParams::default());
        let records = |asked: bool, kv: KvEventStream| {
            with_load_records(vec![load_source(engine.clone(), 0)], asked, 0, kv)
        };
        let quiet = || Box::pin(stream::pending()) as KvEventStream;
        let load_only =
            |batch: &common::KvEventBatch| batch.load.as_ref().is_some_and(|load| load.load_only);

        let mut asked = records(true, quiet());
        let first = tokio::time::timeout(Duration::from_millis(500), asked.next())
            .await
            .expect("a record before the stream's first batch")
            .expect("an item")
            .expect("a batch");
        assert!(load_only(&first), "{first:?}");
        assert_eq!((first.sequence_number, first.events.len()), (0, 0));

        let mut waiting = records(false, quiet());
        assert!(
            tokio::time::timeout(Duration::from_millis(400), waiting.next())
                .await
                .is_err(),
            "no batch may precede the stream's first for a subscriber that did not ask"
        );

        let seventh = common::KvEventBatch {
            sequence_number: 7,
            ..Default::default()
        };
        let mut after = records(
            false,
            Box::pin(stream::iter([Ok::<_, Status>(seventh)]).chain(stream::pending())),
        );
        let live = after
            .next()
            .await
            .expect("the first batch")
            .expect("a batch");
        assert_eq!(live.sequence_number, 7);
        assert!(!load_only(&live));
        let beat = tokio::time::timeout(
            HEARTBEAT_INTERVAL + Duration::from_millis(500),
            after.next(),
        )
        .await
        .expect("a heartbeat after the interval")
        .expect("an item")
        .expect("a batch");
        assert!(load_only(&beat));
        assert_eq!(beat.sequence_number, 7, "repeats the last sequence sent");
    }

    #[tokio::test]
    async fn a_resumed_quiet_stream_repeats_its_cursor() {
        let engine = Engine::spawn(engine::EngineParams::default());
        for asked in [true, false] {
            let mut resumed = with_load_records(
                vec![load_source(engine.clone(), 0)],
                asked,
                5,
                Box::pin(stream::pending()) as KvEventStream,
            );
            let beat = tokio::time::timeout(Duration::from_millis(500), resumed.next())
                .await
                .expect("a heartbeat on the resumed stream")
                .expect("an item")
                .expect("a batch");
            assert!(
                beat.load.as_ref().is_some_and(|load| load.load_only),
                "{beat:?}"
            );
            assert_eq!(
                (beat.sequence_number, beat.events.len()),
                (5, 0),
                "asked: {asked}"
            );
        }
    }

    #[tokio::test]
    async fn a_load_mute_withholds_a_ranks_pushed_record() {
        let engines: Vec<Engine> = (0..3)
            .map(|_| Engine::spawn(engine::EngineParams::default()))
            .collect();
        let source = |rank: usize| {
            let mut source = load_source(engines[rank].clone(), rank);
            source.dp_rank_count = 3;
            source
        };
        engines[1].fault_load_mute(true);
        let seventh = common::KvEventBatch {
            sequence_number: 7,
            events: vec![common::KvCacheEvent::default()],
            ..Default::default()
        };
        let mut events = with_load_records(
            vec![source(1)],
            true,
            0,
            Box::pin(stream::iter([Ok::<_, Status>(seventh)]).chain(stream::pending())),
        );
        let live = events.next().await.expect("the batch").expect("a batch");
        assert_eq!(
            (live.sequence_number, live.events.len(), live.load),
            (7, 1, None),
            "the events go out without a record"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(400), events.next())
                .await
                .is_err(),
            "no heartbeat goes out under the hook"
        );
        engines[1].fault_load_mute(false);
        let beat = tokio::time::timeout(Duration::from_millis(500), events.next())
            .await
            .expect("a heartbeat once the hook is cleared")
            .expect("an item")
            .expect("a batch");
        assert!(beat.load.as_ref().is_some_and(|load| load.load_only));
        assert_eq!(beat.sequence_number, 7, "the batch under the hook counts");

        let mut records = load_records_only(vec![source(0), source(1), source(2)]);
        let first = records.next().await.expect("an item").expect("a batch");
        assert_eq!(first.dp_rank, Some(0));
        engines[1].fault_load_mute(true);
        let second = records.next().await.expect("an item").expect("a batch");
        assert_eq!(second.dp_rank, Some(2), "the look skips the muted rank");
    }

    #[tokio::test]
    async fn a_stream_that_reads_its_engine_settles_the_share_at_the_first_token() {
        let pending = Arc::new(AtomicU64::new(7));
        let (tx, rx) = mpsc::unbounded_channel();
        let share = PrefillShare(Some((Arc::clone(&pending), 5)));
        let mut stream = generate_stream(rx, share, true, None, 0);
        tx.send(token(1)).unwrap();
        assert_eq!(chunk_ids(stream.next().await), vec![1]);
        assert_eq!(
            pending.load(Ordering::Relaxed),
            2,
            "settled at the first token"
        );
        tx.send(token(2)).unwrap();
        assert_eq!(chunk_ids(stream.next().await), vec![2]);
        assert_eq!(pending.load(Ordering::Relaxed), 2, "settled once");
    }

    #[tokio::test]
    async fn one_choice_reads_its_engine_and_more_choices_relay() {
        let pending = Arc::new(AtomicU64::new(7));
        let mut relays = Vec::new();
        let (tx, rx) = mpsc::unbounded_channel();
        let share = PrefillShare(Some((Arc::clone(&pending), 5)));
        let mut stream = choice_stream(rx, share, 1, &mut relays, true, None, 0);
        assert!(relays.is_empty(), "one choice builds no relay");
        tx.send(token(1)).unwrap();
        assert_eq!(chunk_ids(stream.next().await), vec![1]);
        assert_eq!(
            pending.load(Ordering::Relaxed),
            2,
            "its stream settled the share"
        );
        let (_tx, rx) = mpsc::unbounded_channel();
        let share = PrefillShare(Some((Arc::clone(&pending), 2)));
        let _stream = choice_stream(rx, share, 2, &mut relays, true, None, 1);
        assert_eq!(relays.len(), 1, "each of more choices has a relay");
    }

    #[tokio::test]
    async fn a_stream_that_reads_its_engine_settles_the_share_at_an_end_of_no_output() {
        let pending = Arc::new(AtomicU64::new(5));
        let (tx, rx) = mpsc::unbounded_channel();
        let share = PrefillShare(Some((Arc::clone(&pending), 5)));
        let mut stream = generate_stream(rx, share, false, None, 0);
        tx.send(done(0)).unwrap();
        assert!(matches!(stream.next().await, Some(Ok(Frame::Complete(_)))));
        assert_eq!(pending.load(Ordering::Relaxed), 0, "settled at the end");
        drop(tx);
    }

    #[test]
    fn a_stream_dropped_before_its_first_token_settles_the_share() {
        let pending = Arc::new(AtomicU64::new(7));
        let mut relays = Vec::new();
        let (_one_tx, rx) = mpsc::unbounded_channel();
        let share = PrefillShare(Some((Arc::clone(&pending), 5)));
        drop(choice_stream(rx, share, 1, &mut relays, true, None, 0));
        assert_eq!(
            pending.load(Ordering::Relaxed),
            2,
            "the dropped stream settled its share"
        );
        let (_two_tx, rx) = mpsc::unbounded_channel();
        let share = PrefillShare(Some((Arc::clone(&pending), 2)));
        drop(choice_stream(rx, share, 2, &mut relays, true, None, 1));
        drop(relays);
        assert_eq!(
            pending.load(Ordering::Relaxed),
            0,
            "the dropped relay settled its share"
        );
    }

    #[tokio::test]
    async fn a_cut_stream_ends_with_the_status_after_the_given_tokens() {
        let (tx, rx) = mpsc::unbounded_channel();
        for id in 1..=4 {
            tx.send(token(id)).unwrap();
        }
        tx.send(done(4)).unwrap();
        drop(tx);
        let cuts = Arc::new(AtomicU64::new(0));
        let cut = Some((
            2,
            CutEnd::Status(Status::unavailable("injected")),
            Arc::clone(&cuts),
        ));
        let mut stream = generate_stream(rx, PrefillShare(None), true, cut, 0);
        assert_eq!(chunk_ids(stream.next().await), vec![1]);
        assert_eq!(chunk_ids(stream.next().await), vec![2]);
        let cut = stream.next().await.expect("the cut");
        assert!(matches!(cut, Err(ref status) if status.code() == Code::Unavailable));
        assert!(stream.next().await.is_none(), "nothing after the cut");
        assert_eq!(cuts.load(Ordering::Relaxed), 1, "the cut is counted once");
    }

    #[tokio::test]
    async fn an_engine_failure_cut_ends_with_an_error_complete_after_the_given_tokens() {
        let (tx, rx) = mpsc::unbounded_channel();
        for id in 1..=4 {
            tx.send(token(id)).unwrap();
        }
        tx.send(done(4)).unwrap();
        drop(tx);
        let cuts = Arc::new(AtomicU64::new(0));
        let cut = Some((2, CutEnd::EngineError, Arc::clone(&cuts)));
        let mut stream = generate_stream(rx, PrefillShare(None), true, cut, 0);
        assert_eq!(chunk_ids(stream.next().await), vec![1]);
        assert_eq!(chunk_ids(stream.next().await), vec![2]);
        let item = stream
            .next()
            .await
            .expect("the cut")
            .expect("a response, not a status");
        match item {
            Frame::Complete(complete) => {
                assert_eq!(complete.finish_reason, "error");
                assert_eq!(
                    complete.output_ids,
                    vec![1, 2],
                    "the output the engine had sent"
                );
                assert_eq!(complete.completion_tokens, 2);
            }
            other @ Frame::Chunk(_) => panic!("not an error completion: {other:?}"),
        }
        assert!(stream.next().await.is_none(), "nothing after the cut");
        assert_eq!(cuts.load(Ordering::Relaxed), 1, "the cut is counted once");
    }

    #[tokio::test]
    async fn an_output_no_longer_than_the_cut_completes_as_usual() {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(token(1)).unwrap();
        tx.send(done(1)).unwrap();
        drop(tx);
        let cuts = Arc::new(AtomicU64::new(0));
        let cut = Some((
            1,
            CutEnd::Status(Status::internal("injected")),
            Arc::clone(&cuts),
        ));
        let mut stream = generate_stream(rx, PrefillShare(None), true, cut, 0);
        assert_eq!(chunk_ids(stream.next().await), vec![1]);
        let complete = stream.next().await.expect("complete").expect("ok");
        assert!(matches!(complete, Frame::Complete(_)));
        assert!(stream.next().await.is_none());
        assert_eq!(
            cuts.load(Ordering::Relaxed),
            0,
            "an output no longer than the cut is not counted as cut"
        );
    }

    #[test]
    fn injected_statuses_map_to_the_closest_grpc_code() {
        assert_eq!(injected_status(503).code(), Code::Unavailable);
        assert_eq!(injected_status(502).code(), Code::Unavailable);
        assert_eq!(injected_status(500).code(), Code::Internal);
        assert_eq!(injected_status(429).code(), Code::ResourceExhausted);
        assert_eq!(injected_status(504).code(), Code::DeadlineExceeded);
        assert_eq!(injected_status(400).code(), Code::InvalidArgument);
        assert_eq!(injected_status(499).code(), Code::Cancelled);
        assert_eq!(injected_status(408).code(), Code::DeadlineExceeded);
        assert_eq!(injected_status(502).code(), Code::Unavailable);
        assert_eq!(injected_status(418).code(), Code::InvalidArgument);
        let constraint = injected_status(422);
        assert_eq!(constraint.code(), Code::FailedPrecondition);
        assert!(smg_grpc_client::is_constraint_failure(&constraint));
    }

    #[test]
    fn a_canned_load_change_resets_heartbeat_backoff() {
        let (worker, _stop) = MockScheduler::for_tests(Config::default(), 65_132);
        let mut clock = RankClock::new(RankLoadSource::of(&worker, 0), Some(0));
        let start = Instant::now();
        let mut sample = 0;
        let mut sends = |ms| {
            let now = start + Duration::from_millis(ms);
            clock.due_batch(now, &mut sample).is_some()
        };
        assert!(sends(0));
        assert!(!sends(999));
        assert!(sends(1_000));
        assert!(!sends(1_999));
        assert!(sends(2_000));
        assert!(!sends(6_999));
        assert!(sends(7_000));

        let _request = InFlight::enter_on(&worker.in_flight);
        assert!(sends(7_100));
        assert!(!sends(8_099));
        assert!(sends(8_100));
    }

    #[test]
    fn resident_tokens_and_active_kv_usage_each_trigger_a_load_record() {
        let last = common::EngineLoad {
            token_usage: 0.75,
            num_resident_tokens: Some(10),
            ..Default::default()
        };
        let mut resident = last.clone();
        resident.num_resident_tokens = Some(11);
        assert!(load_changed(&last, &resident));
        resident.num_resident_tokens = None;
        assert!(load_changed(&last, &resident));

        let active = |usage| common::EngineLoad {
            active_token_usage: Some(usage),
            ..last.clone()
        };
        assert!(!load_changed(&last, &active(0.749)));
        assert!(load_changed(&last, &active(0.70)));
        assert!(load_changed(&active(0.70), &active(0.60)));
        assert!(load_changed(&active(0.70), &last));
    }

    #[test]
    fn the_measured_input_capacity_alone_changes_a_record() {
        let last = common::EngineLoad {
            prefill_throughput: Some(20_000.0),
            ..Default::default()
        };
        let with = |rate| common::EngineLoad {
            prefill_throughput: rate,
            ..last.clone()
        };
        assert!(!load_changed(&last, &with(Some(20_000.0))), "unmoved");
        assert!(!load_changed(&last, &with(Some(20_040.0))), "noise");
        assert!(load_changed(&last, &with(Some(22_000.0))), "5 % more");
        assert!(load_changed(&last, &with(None)), "expired");
        assert!(load_changed(&with(None), &last), "appeared");
    }

    #[tokio::test]
    async fn dp_rank_mask_stamps_sample_bounds_and_triggers_load_changed() {
        let engine = Engine::spawn(engine::EngineParams::default());
        for (count, expected) in [
            (0, None),
            (1, Some(0b1)),
            (2, Some(0b11)),
            (63, Some((1_u64 << 63) - 1)),
            (64, Some(u64::MAX)),
            (65, None),
        ] {
            let mut source = load_source(engine.clone(), 0);
            source.dp_rank_count = count;
            for core_only in [false, true] {
                let sample = source.sample(core_only).expect("sample");
                assert_eq!(sample.record.dp_rank_count, Some(count));
                assert_eq!(
                    sample.record.dp_rank_mask, expected,
                    "count={count}, core_only={core_only}"
                );
            }
        }

        let first = common::EngineLoad {
            dp_rank_count: Some(2),
            dp_rank_mask: Some(0b0011),
            ..Default::default()
        };
        let remapped = common::EngineLoad {
            dp_rank_mask: Some(0b1100),
            ..first.clone()
        };
        let unmasked = common::EngineLoad {
            dp_rank_mask: None,
            ..first.clone()
        };
        assert!(!load_changed(&first, &first));
        assert!(load_changed(&first, &remapped));
        assert!(load_changed(&first, &unmasked));
        assert!(load_changed(&unmasked, &first));
    }

    #[test]
    fn the_rank_line_names_the_pin_and_the_rank() {
        assert_eq!(
            rank_line("r-7", Some(1), 1),
            "request r-7: dp_rank=1, ran on rank 1"
        );
        assert_eq!(
            rank_line("r-8", None, 0),
            "request r-8: dp_rank=None, ran on rank 0"
        );
    }

    #[tokio::test]
    async fn an_n_above_the_gateways_bound_is_refused_before_the_fault_hook() {
        let (service, _stop) = scheduler_with_ranks(1, 65_114);
        service.ranks[0]
            .engine
            .fault_fail(Some(RequestFault {
                status: 503,
                stall: Duration::ZERO,
                after_tokens: None,
                finish_error: false,
                error: None,
                scope: FaultScope::Requests(1),
            }))
            .expect("armed");
        let mut request = generate_request("too-many-choices", None, 2);
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(2),
            n: 129,
            ..Default::default()
        });
        let error = service
            .generate(Request::new(request))
            .await
            .err()
            .expect("refused");
        assert_eq!(error.code(), Code::InvalidArgument, "{error:?}");
        let status = service.ranks[0].engine.fault_status();
        assert_eq!(status.failed_total, 0, "the fault hook was not consulted");
        assert!(
            status.fail.is_some(),
            "the armed fault waits for the next request"
        );
    }

    fn scheduler_with_serialized_admission(port: u16) -> (MockScheduler, watch::Sender<bool>) {
        MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_dp_size: 1,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    max_running: 1,
                    prefix_cache: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            port,
        )
    }

    #[tokio::test]
    async fn a_queued_choice_keeps_its_prompt_pending_under_serialized_admission() {
        let (service, _stop) = scheduler_with_serialized_admission(65_115);
        let mut request = generate_request("two-choices-serialized", None, 2);
        request.sampling_params = Some(ts::SamplingParams {
            max_new_tokens: Some(2),
            n: 2,
            ..Default::default()
        });
        let mut stream = service
            .generate(Request::new(request))
            .await
            .expect("accepted")
            .into_inner();
        let first = stream
            .next()
            .await
            .expect("a first frame")
            .expect("a frame");
        assert!(
            matches!(
                &first.response,
                Some(ts::generate_response::Response::Chunk(_))
            ),
            "{first:?}"
        );
        assert_eq!(
            service.ranks[0].prefill_pending.load(Ordering::Relaxed),
            4,
            "the queued choice's prompt is still pending after the first token"
        );
        while stream.next().await.is_some() {}
        assert_eq!(
            service.ranks[0].prefill_pending.load(Ordering::Relaxed),
            0,
            "settled once the queued choice streamed"
        );
    }

    #[test]
    fn the_mock_embedding_is_the_first_eight_ids_over_1024() {
        assert_eq!(
            embedding_of(&[1024, 512, 0]),
            vec![1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(embedding_of(&[]), vec![0.0; 8]);
        let long: Vec<u32> = (1..=12).map(|i| i * 1024).collect();
        assert_eq!(
            embedding_of(&long),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    fn a_field_that_shapes_an_answer_joins_the_ask_where_it_is_stated() {
        use smg_grpc_client::{sglang_proto as sg, vllm_proto as vl};
        let on_vllm = |shaped: bool| {
            let stated = vl::SamplingParams {
                min_p: 0.1,
                frequency_penalty: 0.2,
                presence_penalty: -0.3,
                repetition_penalty: 1.2,
                min_tokens: 4,
                ignore_eos: true,
                include_stop_str_in_output: true,
                logit_bias: [(7, 2.0)].into(),
                ..Default::default()
            };
            let alone = vl::SamplingParams {
                repetition_penalty: 1.0,
                ..Default::default()
            };
            vllm::asked(&vl::GenerateRequest {
                sampling_params: Some(vl::SamplingParams {
                    top_p: 1.0,
                    n: 1,
                    ..if shaped { stated } else { alone }
                }),
                ..Default::default()
            })
        };
        let on_sglang = |shaped: bool| {
            let stated = sg::SamplingParams {
                min_p: 0.1,
                frequency_penalty: 0.2,
                presence_penalty: -0.3,
                repetition_penalty: 1.2,
                min_new_tokens: 4,
                ignore_eos: true,
                no_stop_trim: true,
                logit_bias: [("7".to_string(), 2.0)].into(),
                ..Default::default()
            };
            let alone = sg::SamplingParams {
                repetition_penalty: 1.0,
                ..Default::default()
            };
            sglang::asked(&sg::GenerateRequest {
                sampling_params: Some(sg::SamplingParams {
                    temperature: 1.0,
                    top_p: 1.0,
                    top_k: -1,
                    n: 1,
                    ..if shaped { stated } else { alone }
                }),
                ..Default::default()
            })
        };
        let on_tokenspeed = |shape: &dyn Fn(&mut ts::SamplingParams)| {
            let mut params = ts::SamplingParams {
                temperature: Some(1.0),
                top_p: Some(1.0),
                top_k: Some(-1),
                n: 1,
                min_p: Some(0.0),
                frequency_penalty: Some(0.0),
                presence_penalty: Some(0.0),
                repetition_penalty: Some(1.0),
                ..Default::default()
            };
            shape(&mut params);
            tokenspeed::asked(&ts::GenerateRequest {
                sampling_params: Some(params),
                ..Default::default()
            })
        };
        type Shape = fn(&mut ts::SamplingParams);
        let each: [Shape; 8] = [
            |p| p.min_p = Some(0.1),
            |p| p.frequency_penalty = Some(0.2),
            |p| p.presence_penalty = Some(-0.3),
            |p| p.repetition_penalty = Some(1.2),
            |p| p.min_new_tokens = 4,
            |p| p.ignore_eos = true,
            |p| p.no_stop_trim = true,
            |p| p.logit_bias = [("7".to_string(), 2.0)].into(),
        ];

        let alone = [on_vllm(false), on_sglang(false), on_tokenspeed(&|_| {})];
        for asked in &alone {
            let names = asked.as_object().map(serde_json::Map::len);
            assert_eq!(
                names,
                Some(13),
                "nothing joins an ask that states none: {asked}"
            );
        }
        let alone = alone.map(|asked| script::ask_fold(&asked));
        assert_eq!((alone[0], alone[1]), (alone[1], alone[2]), "one key");

        let all = |p: &mut ts::SamplingParams| each.iter().for_each(|shape| shape(p));
        let shaped = [on_vllm(true), on_sglang(true), on_tokenspeed(&all)]
            .map(|asked| script::ask_fold(&asked));
        assert_eq!((shaped[0], shaped[1]), (shaped[1], shaped[2]), "one key");
        assert_ne!(
            shaped[0], alone[0],
            "and not the key of a request that states none"
        );

        let mut keys: Vec<u64> = each
            .iter()
            .map(|shape| script::ask_fold(&on_tokenspeed(&|p| shape(p))))
            .collect();
        keys.push(alone[0]);
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), 9);
    }

    #[test]
    fn a_batch_of_two_hashes_asks_two_media_items_on_either_wire() {
        use smg_grpc_client::vllm_proto as vl;
        let on_vllm = |hashes: &[&str]| {
            vllm::asked(&vl::GenerateRequest {
                mm_inputs: Some(vl::MultimodalInputs {
                    mm_hashes: hashes.iter().map(ToString::to_string).collect(),
                    ..Default::default()
                }),
                ..Default::default()
            })
        };
        let item = |hash: u8| ts::MultimodalItem {
            content_hash: vec![hash],
            ..Default::default()
        };
        let on_tokenspeed = tokenspeed::asked(&ts::GenerateRequest {
            mm_inputs: Some(ts::MultimodalInputs {
                items: vec![item(0xaa), item(0xbb)],
            }),
            ..Default::default()
        });
        let two = on_vllm(&["aa", "bb"]);
        assert_eq!(two["media"], serde_json::json!(2));
        assert_eq!(
            (&two["media"], &two["media_ids"]),
            (&on_tokenspeed["media"], &on_tokenspeed["media_ids"]),
            "one count and one list of ids on the two wires"
        );
        assert_eq!(on_vllm(&["aa"])["media"], serde_json::json!(1));
        assert_eq!(on_vllm(&[])["media"], serde_json::json!(1));

        let batch = |hashes: &[&str]| vl::MultimodalInputs {
            mm_hashes: hashes.iter().map(ToString::to_string).collect(),
            ..Default::default()
        };
        let in_turn = |first: &[&str], second: &[&str]| {
            vllm::asked(&vl::GenerateRequest {
                mm_inputs: Some(batch(first)),
                extra_mm_inputs: vec![batch(second)],
                ..Default::default()
            })
        };
        let (ahead, behind) = (in_turn(&[], &["aa"]), in_turn(&["aa"], &[]));
        assert_eq!(
            (&ahead["media"], &behind["media"]),
            (&two["media"], &two["media"])
        );
        assert_ne!(ahead["media_ids"], behind["media_ids"]);
        assert_ne!(script::ask_fold(&ahead), script::ask_fold(&behind));
        let unstated_ahead = tokenspeed::asked(&ts::GenerateRequest {
            mm_inputs: Some(ts::MultimodalInputs {
                items: vec![ts::MultimodalItem::default(), item(0xaa)],
            }),
            ..Default::default()
        });
        assert_eq!(ahead["media_ids"], unstated_ahead["media_ids"]);
    }

    #[tokio::test]
    async fn a_recorded_count_stands_on_its_wire_and_is_a_total_on_the_other_two() {
        let line = |stated: u32, recorded: bool| {
            let mut line = serde_json::json!({
                "output_ids": [7, 8, 9], "chunks": [1, 1, 1], "completion_tokens": stated
            });
            if recorded {
                line["recorded"] = serde_json::json!({"wire": "vllm"});
            }
            Answer::parse(&line).expect("a line")
        };
        for (port, grpc_wire, of_the_last_frame) in [
            (65_161, SchedulerWire::Vllm, 1),
            (65_162, SchedulerWire::Sglang, 3),
            (65_163, SchedulerWire::TokenSpeed, 3),
        ] {
            let cfg = Config {
                grpc_wire,
                ..Config::default()
            };
            let (service, _stop) = MockScheduler::for_tests(cfg, port);
            for (stated, recorded, reported) in
                [(1, true, of_the_last_frame), (4, true, 4), (1, false, 1)]
            {
                script::enqueue(&service.name, vec![line(stated, recorded)])
                    .expect("a registered worker");
                let frames = service
                    .generate_frames(GenerateInput {
                        request_id: format!("count-{port}-{stated}"),
                        prompt_ids: vec![1, 2],
                        rendered: String::new(),
                        choices: 1,
                        max_new: None,
                        stream: true,
                        logprobs: None,
                        score_ids: Vec::new(),
                        named_logprobs: None,
                        named_score_ids: Vec::new(),
                        pin: None,
                        rendezvous: Rendezvous::None,
                        encode_items: 0,
                        media: Box::new(Vec::new),
                        asked: None,
                        traceparent: None,
                    })
                    .await
                    .expect("accepted");
                let counts: Vec<(usize, u32)> = frames
                    .map(|frame| match frame.expect("a frame") {
                        Frame::Chunk(chunk) => (chunk.token_ids.len(), chunk.completion_tokens),
                        Frame::Complete(complete) => {
                            (complete.output_ids.len(), complete.completion_tokens)
                        }
                    })
                    .collect()
                    .await;
                assert_eq!(
                    counts,
                    [(1, 1), (1, 2), (1, 3), (3, reported)],
                    "{grpc_wire:?}: stated {stated}, recorded {recorded}"
                );
            }
        }
    }

    #[tokio::test]
    async fn cuts_that_hold_none_leave_the_output_to_the_completion_on_every_wire() {
        for (port, grpc_wire) in [
            (65_171, SchedulerWire::Vllm),
            (65_172, SchedulerWire::Sglang),
            (65_173, SchedulerWire::TokenSpeed),
        ] {
            let cfg = Config {
                grpc_wire,
                ..Config::default()
            };
            let (service, _stop) = MockScheduler::for_tests(cfg, port);
            let line = serde_json::json!({"output_ids": [7, 8, 9], "chunks": [0]});
            script::enqueue(&service.name, vec![Answer::parse(&line).expect("a line")])
                .expect("a registered worker");
            let frames = service
                .generate_frames(GenerateInput {
                    request_id: format!("alone-{port}"),
                    prompt_ids: vec![1, 2],
                    rendered: String::new(),
                    choices: 1,
                    max_new: None,
                    stream: true,
                    logprobs: None,
                    score_ids: Vec::new(),
                    named_logprobs: None,
                    named_score_ids: Vec::new(),
                    pin: None,
                    rendezvous: Rendezvous::None,
                    encode_items: 0,
                    media: Box::new(Vec::new),
                    asked: None,
                    traceparent: None,
                })
                .await
                .expect("accepted");
            let ids: Vec<Vec<u32>> = frames
                .map(|frame| match frame.expect("a frame") {
                    Frame::Chunk(chunk) => chunk.token_ids,
                    Frame::Complete(complete) => complete.output_ids,
                })
                .collect()
                .await;
            assert_eq!(ids, [vec![], vec![7, 8, 9]], "{grpc_wire:?}");
        }
    }

    #[tokio::test]
    async fn a_paused_worker_holds_its_scripted_answer_until_the_resume() {
        let (service, _stop) = scheduler_with_ranks(1, 65_181);
        let line = serde_json::json!({"output_ids": [7, 8, 9], "chunks": [0]});
        script::enqueue(&service.name, vec![Answer::parse(&line).expect("a line")])
            .expect("a registered worker");
        let engine = &service.ranks[0].engine;
        engine.pause();
        let mut answer = std::pin::pin!(async {
            let frames = service
                .generate_frames(GenerateInput {
                    request_id: "paused-scripted".to_string(),
                    prompt_ids: vec![1, 2],
                    rendered: String::new(),
                    choices: 1,
                    max_new: None,
                    stream: true,
                    logprobs: None,
                    score_ids: Vec::new(),
                    named_logprobs: None,
                    named_score_ids: Vec::new(),
                    pin: None,
                    rendezvous: Rendezvous::None,
                    encode_items: 0,
                    media: Box::new(Vec::new),
                    asked: None,
                    traceparent: None,
                })
                .await
                .expect("accepted");
            frames
                .map(|frame| match frame.expect("a frame") {
                    Frame::Chunk(chunk) => chunk.token_ids,
                    Frame::Complete(complete) => complete.output_ids,
                })
                .collect::<Vec<Vec<u32>>>()
                .await
        });
        let paused = tokio::time::timeout(Duration::from_millis(200), answer.as_mut()).await;
        assert!(paused.is_err(), "a paused worker sent its scripted answer");
        engine.resume();
        let ids = tokio::time::timeout(Duration::from_secs(5), answer)
            .await
            .expect("the answer is sent once the worker is resumed");
        assert_eq!(ids, [vec![], vec![7, 8, 9]]);
    }

    #[tokio::test]
    async fn multi_rank_worker_isolates_kv_incarnation_per_dp_rank() {
        let (service, _stop) = scheduler_with_ranks(2, 65_191);
        let subscribe = |incarnation: u64| {
            service.subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: false,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: incarnation,
            }))
        };
        let run_on = |id: &str, rank: i32, base: u32| {
            let mut req = generate_request(id, Some(rank), 2);
            req.tokenized = Some(ts::TokenizedInput {
                input_ids: (base..base + 64).collect(),
                ..Default::default()
            });
            async {
                let _frames: Vec<_> = service
                    .generate(Request::new(req))
                    .await
                    .expect("accepted")
                    .into_inner()
                    .collect()
                    .await;
            }
        };
        async fn next_kv(stream: &mut KvEventStream, expected_rank: i32) -> common::KvEventBatch {
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let batch = stream.next().await.expect("open").expect("batch");
                    if batch.load.as_ref().is_some_and(|load| load.load_only) {
                        continue;
                    }
                    if batch.dp_rank == Some(expected_rank) {
                        return batch;
                    }
                }
            })
            .await
            .expect("kv batch arrived")
        }

        let mut first = subscribe(0).await.expect("initial subscribe").into_inner();
        run_on("dp-inc-r1-a", 1, 100).await;
        let r1_before = next_kv(&mut first, 1).await;
        let r1_inc = r1_before.publisher_incarnation;
        assert_ne!(r1_inc, 0);
        drop(first);

        let mut live = subscribe(r1_inc)
            .await
            .expect("reconnect with rank 1 incarnation should not return OUT_OF_RANGE")
            .into_inner();
        let _replayed_r1 = next_kv(&mut live, 1).await;
        run_on("dp-inc-r0-a", 0, 200).await;
        let r0_before = next_kv(&mut live, 0).await;
        let r0_inc = r0_before.publisher_incarnation;
        assert_ne!(r0_inc, 0);

        service.ranks[1]
            .engine
            .restart_publisher()
            .await
            .expect("applied");
        run_on("dp-inc-r0-b", 0, 300).await;
        let r0_after = next_kv(&mut live, 0).await;
        assert_eq!(
            r0_after.publisher_incarnation, r0_inc,
            "restarting rank 1 must leave rank 0's incarnation intact on an open stream"
        );
        assert_eq!(r0_after.sequence_number, r0_before.sequence_number + 1);
        run_on("dp-inc-r1-b", 1, 400).await;
        let r1_after = next_kv(&mut live, 1).await;
        assert_ne!(r1_after.publisher_incarnation, 0);
        assert_ne!(r1_after.publisher_incarnation, r1_inc);
        assert_eq!(r1_after.sequence_number, 1);

        let rejected = subscribe(r1_inc)
            .await
            .err()
            .expect("stale rank 1 incarnation must be rejected after restart");
        assert_eq!(rejected.code(), Code::OutOfRange);
        let still_valid = subscribe(r0_inc)
            .await
            .expect("unaffected rank 0 incarnation must still be accepted");
        drop(still_valid);

        service.ranks[0]
            .engine
            .restart_publisher()
            .await
            .expect("applied");
        run_on("dp-inc-r0-c", 0, 500).await;
        let r0_restarted = next_kv(&mut live, 0).await;
        assert_ne!(r0_restarted.publisher_incarnation, 0);
        assert_ne!(r0_restarted.publisher_incarnation, r0_inc);
        assert_eq!(r0_restarted.sequence_number, 1);

        service.ranks[1]
            .engine
            .restart_publisher()
            .await
            .expect("applied");
        run_on("dp-inc-r0-d", 0, 600).await;
        let r0_after_r1_restart = next_kv(&mut live, 0).await;
        assert_eq!(
            r0_after_r1_restart.publisher_incarnation, r0_restarted.publisher_incarnation,
            "sequential whole-worker restart must not rotate rank 0 again when rank 1 restarts"
        );
        assert_eq!(r0_after_r1_restart.sequence_number, 2);
        drop(live);

        for stale in [r0_inc, r1_after.publisher_incarnation] {
            let err = subscribe(stale)
                .await
                .err()
                .expect("stale incarnation must be rejected after whole-worker restart");
            assert_eq!(err.code(), Code::OutOfRange);
        }
    }

    #[tokio::test]
    async fn three_rank_resume_emits_seq_zero_incarnation_for_restarted_rank() {
        let (service, _stop) = scheduler_with_ranks(3, 65_192);
        let subscribe = |incarnation: u64| {
            service.subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: incarnation,
            }))
        };
        let run_on = |id: &str, rank: i32, base: u32| {
            let mut req = generate_request(id, Some(rank), 2);
            req.tokenized = Some(ts::TokenizedInput {
                input_ids: (base..base + 64).collect(),
                ..Default::default()
            });
            async {
                let _frames: Vec<_> = service
                    .generate(Request::new(req))
                    .await
                    .expect("accepted")
                    .into_inner()
                    .collect()
                    .await;
            }
        };
        async fn next_non_load(
            stream: &mut KvEventStream,
            wait: Duration,
        ) -> Option<common::KvEventBatch> {
            tokio::time::timeout(wait, async {
                loop {
                    let batch = stream.next().await?.ok()?;
                    if !batch.load.as_ref().is_some_and(|load| load.load_only) {
                        return Some(batch);
                    }
                }
            })
            .await
            .ok()
            .flatten()
        }

        let mut first = subscribe(0).await.expect("initial subscribe").into_inner();
        run_on("r1-a", 1, 100).await;
        let r1_before = next_non_load(&mut first, Duration::from_secs(5))
            .await
            .expect("rank 1 initial batch");
        assert_eq!(r1_before.dp_rank, Some(1));
        let r1_inc = r1_before.publisher_incarnation;
        assert_ne!(r1_inc, 0);

        run_on("r2-a", 2, 200).await;
        let r2_before = next_non_load(&mut first, Duration::from_secs(5))
            .await
            .expect("rank 2 initial batch");
        assert_eq!(r2_before.dp_rank, Some(2));
        let r2_inc = r2_before.publisher_incarnation;
        assert_ne!(r2_inc, 0);
        drop(first);

        let mut r1_pub = service.ranks[1].engine.subscribe_published();
        service.ranks[1].engine.reset();
        let cleared = tokio::time::timeout(Duration::from_secs(5), r1_pub.next())
            .await
            .expect("rank 1 reset published in time")
            .expect("published stream open");
        assert!(
            cleared
                .batch
                .events
                .iter()
                .any(|e| matches!(e.data, Some(common::kv_cache_event::Data::Cleared(_)))),
            "rank 1 reset must emit a Cleared batch into replay before restart"
        );
        drop(r1_pub);

        service.ranks[1]
            .engine
            .restart_publisher()
            .await
            .expect("applied");

        let mut resumed = subscribe(r2_inc)
            .await
            .expect("reconnect with unchanged rank 2 incarnation must succeed")
            .into_inner();
        let (mut r1_notice, mut r2_replay) = (None, None);
        let deadline = Instant::now() + Duration::from_secs(1);
        while r1_notice.is_none() || r2_replay.is_none() {
            let left = deadline.saturating_duration_since(Instant::now());
            let Some(batch) = next_non_load(&mut resumed, left).await else {
                break;
            };
            match batch.dp_rank {
                Some(1) => r1_notice = Some(batch),
                Some(2) => r2_replay = Some(batch),
                other => panic!("unexpected non-load batch from silent rank {other:?}: {batch:?}"),
            }
        }
        let r1_notice = r1_notice.expect(
            "restarted rank 1 must emit a non-load seq-0 batch with its new incarnation on reconnect",
        );
        let r2_replay = r2_replay.expect("rank 2 replay must arrive on reconnect");
        assert_eq!(r1_notice.sequence_number, 0);
        assert!(r1_notice.events.is_empty());
        assert!(!r1_notice.load.as_ref().is_some_and(|load| load.load_only));
        assert_ne!(r1_notice.publisher_incarnation, 0);
        assert_ne!(r1_notice.publisher_incarnation, r1_inc);
        assert_eq!(r2_replay.sequence_number, 1);
        assert_eq!(r2_replay.publisher_incarnation, r2_inc);
        assert!(!r2_replay.events.is_empty());

        run_on("r1-b", 1, 300).await;
        let r1_next = next_non_load(&mut resumed, Duration::from_secs(5))
            .await
            .expect("rank 1 post-restart live batch");
        assert_eq!(r1_next.dp_rank, Some(1));
        assert_eq!(r1_next.sequence_number, 1);
        assert_eq!(
            r1_next.publisher_incarnation,
            r1_notice.publisher_incarnation
        );
        assert!(!r1_next.events.is_empty());
        drop(resumed);

        let mut resumed_again = subscribe(r2_inc)
            .await
            .expect("second reconnect with rank 2 incarnation must succeed")
            .into_inner();
        let (mut r1_replayed, mut r2_replayed) = (None, None);
        let deadline = Instant::now() + Duration::from_secs(1);
        while r1_replayed.is_none() || r2_replayed.is_none() {
            let left = deadline.saturating_duration_since(Instant::now());
            let Some(batch) = next_non_load(&mut resumed_again, left).await else {
                break;
            };
            match batch.dp_rank {
                Some(1) => r1_replayed = Some(batch),
                Some(2) => r2_replayed = Some(batch),
                other => panic!("unexpected non-load batch from silent rank {other:?}: {batch:?}"),
            }
        }
        let r1_replayed = r1_replayed.expect("rank 1 non-empty replay");
        assert_eq!(r1_replayed.sequence_number, 1);
        assert_eq!(
            r1_replayed.publisher_incarnation,
            r1_notice.publisher_incarnation
        );
        assert!(r2_replayed.is_some());
    }

    #[tokio::test]
    async fn three_rank_zero_replay_rejects_tagged_resume_after_restarted_sibling_clears() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_dp_size: 3,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    kv_replay_capacity: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
            65_193,
        );
        let subscribe = |incarnation: u64| {
            service.subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only: false,
                content_hashes_only: false,
                publisher_incarnation: incarnation,
            }))
        };
        let run_on = |id: &str, rank: i32, base: u32| {
            let mut req = generate_request(id, Some(rank), 2);
            req.tokenized = Some(ts::TokenizedInput {
                input_ids: (base..base + 64).collect(),
                ..Default::default()
            });
            async {
                let _frames: Vec<_> = service
                    .generate(Request::new(req))
                    .await
                    .expect("accepted")
                    .into_inner()
                    .collect()
                    .await;
            }
        };
        async fn next_non_load(
            stream: &mut KvEventStream,
            wait: Duration,
        ) -> Option<common::KvEventBatch> {
            tokio::time::timeout(wait, async {
                loop {
                    let batch = stream.next().await?.ok()?;
                    if !batch.load.as_ref().is_some_and(|load| load.load_only) {
                        return Some(batch);
                    }
                }
            })
            .await
            .ok()
            .flatten()
        }

        let mut first = subscribe(0).await.expect("initial subscribe").into_inner();
        run_on("z0-r1-a", 1, 100).await;
        let r1_before = next_non_load(&mut first, Duration::from_secs(5))
            .await
            .expect("rank 1 initial batch");
        assert_eq!(r1_before.dp_rank, Some(1));
        let r1_inc = r1_before.publisher_incarnation;
        assert_ne!(r1_inc, 0);

        run_on("z0-r2-a", 2, 200).await;
        let r2_before = next_non_load(&mut first, Duration::from_secs(5))
            .await
            .expect("rank 2 initial batch");
        assert_eq!(r2_before.dp_rank, Some(2));
        let r2_inc = r2_before.publisher_incarnation;
        assert_ne!(r2_inc, 0);
        drop(first);

        service.ranks[1]
            .engine
            .restart_publisher()
            .await
            .expect("applied");

        let mut before_clear = subscribe(r2_inc)
            .await
            .expect("restarted rank 1 still has pending notice before clear")
            .into_inner();
        let notice = next_non_load(&mut before_clear, Duration::from_secs(5))
            .await
            .expect("pending seq-0 notice from restarted rank 1");
        assert_eq!((notice.dp_rank, notice.sequence_number), (Some(1), 0));
        let r1_inc_new = notice.publisher_incarnation;
        assert_ne!(r1_inc_new, 0);
        assert_ne!(r1_inc_new, r1_inc);
        drop(before_clear);

        let mut r1_pub = service.ranks[1].engine.subscribe_published();
        service.ranks[1].engine.reset();
        let cleared = tokio::time::timeout(Duration::from_secs(5), r1_pub.next())
            .await
            .expect("rank 1 reset published in time")
            .expect("published stream open");
        assert!(
            cleared
                .batch
                .events
                .iter()
                .any(|e| matches!(e.data, Some(common::kv_cache_event::Data::Cleared(_)))),
            "rank 1 reset must emit a Cleared batch"
        );
        drop(r1_pub);

        let rejected = subscribe(r2_inc)
            .await
            .err()
            .expect("tagged multi-rank resume must be rejected when restarted sibling lost notice and replay");
        assert_eq!(rejected.code(), Code::OutOfRange);

        let stale = subscribe(r1_inc)
            .await
            .err()
            .expect("stale rank 1 incarnation must be rejected");
        assert_eq!(stale.code(), Code::OutOfRange);

        let own = subscribe(r1_inc_new).await.expect(
            "restarted rank 1's own new incarnation remains valid when siblings did not restart",
        );
        drop(own);

        let mut resynced = subscribe(0)
            .await
            .expect("untagged resync from zero must succeed")
            .into_inner();
        run_on("z0-r1-b", 1, 300).await;
        let r1_after = next_non_load(&mut resynced, Duration::from_secs(5))
            .await
            .expect("rank 1 post-resync live batch");
        assert_eq!(
            (
                r1_after.dp_rank,
                r1_after.sequence_number,
                r1_after.publisher_incarnation
            ),
            (Some(1), 2, r1_inc_new)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn paused_clock_drives_load_records_ticks_and_heartbeats() {
        tokio::time::advance(Duration::from_secs(10)).await;
        let (worker, _stop) = MockScheduler::for_tests(Config::default(), 65_182);
        let mut records = LoadRecords::new(vec![RankLoadSource::of(&worker, 0)], Some(0));

        let t0 = Instant::now();
        let first = records.next().await;
        assert_eq!(t0.elapsed(), LOAD_TICK);
        assert_eq!(first.load.expect("initial load").sample, 1);

        let second = records.next().await;
        assert_eq!(t0.elapsed(), LOAD_TICK + HEARTBEAT_INTERVAL);
        assert_eq!(second.load.expect("first heartbeat").sample, 2);

        let third = records.next().await;
        assert_eq!(t0.elapsed(), LOAD_TICK + HEARTBEAT_INTERVAL * 2);
        assert_eq!(third.load.expect("second heartbeat").sample, 3);

        let fourth = records.next().await;
        assert_eq!(
            t0.elapsed(),
            LOAD_TICK + HEARTBEAT_INTERVAL * 2 + HEARTBEAT_BACKOFF
        );
        assert_eq!(fourth.load.expect("backoff heartbeat").sample, 4);
    }

    #[test]
    fn load_records_and_rank_clock_do_not_panic_outside_tokio_runtime() {
        std::thread::spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .start_paused(true)
                .build()
                .expect("build paused runtime");
            rt.block_on(async {
                tokio::time::advance(Duration::from_secs(10)).await;
            });
        })
        .join()
        .expect("paused runtime thread");

        let (worker, _stop) = MockScheduler::for_tests(Config::default(), 65_183);
        let mut records = LoadRecords::new(vec![RankLoadSource::of(&worker, 0)], Some(0));
        let mut batch = common::KvEventBatch {
            sequence_number: 1,
            dp_rank: Some(0),
            ..Default::default()
        };
        records.stamp(&mut batch);
        assert_eq!(batch.load.expect("stamped load").sample, 1);
    }
}

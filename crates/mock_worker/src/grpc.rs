//! Mock gRPC worker: the scheduler service of one engine wire, chosen per
//! process (`--grpc-wire`). The gateway tokenizes and sends token ids; the
//! service streams back canned token ids. This module is what the wires
//! share: the server, the worker's state and its ranks, the generate paths (a
//! prefill side's answer, a scripted answer, the realistic engine, the canned
//! ids) as wire-neutral frames, the loads, the KV-event streams, and the
//! standard `grpc.health.v1` service, which answers as the scheduler's own
//! `HealthCheck` does. The wire modules read each proto's request and shape
//! its responses.

use std::{
    collections::VecDeque,
    convert::Infallible,
    future::{pending, ready, Future},
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};

use axum::{
    extract::FromRequestParts, http::request::Parts, middleware::from_extractor_with_state,
};
use bytes::Buf;
use futures::{stream, Stream, StreamExt};
use smg_grpc_client::{common_proto as common, constraint_failed_status};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{mpsc, watch},
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{
    server::NamedService, service::InterceptorLayer, transport::Server, Request, Response, Status,
};
use tonic_health::pb::{
    health_check_response::ServingStatus,
    health_server::{Health, HealthServer},
    HealthCheckRequest, HealthCheckResponse,
};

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

/// What a recorded engine's model info says that shapes the requests a
/// gateway sends on (the sampling defaults, the context length, whether it
/// takes media, its end tokens), read off whichever wire recorded it: a
/// replay on another wire states the same in that wire's model info.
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

/// The model of the record file a replay holds, where an info file stands
/// beside it ([`script::recorded_info`]).
fn recorded_model() -> Option<RecordedModel> {
    vllm::recorded_model()
        .or_else(tokenspeed::recorded_model)
        .or_else(sglang::recorded_model)
}

/// Whether a replay was started with a tokenizer of its own, which it then
/// states in place of the recorded one: a path that is stated (a config
/// built in process may state none) and is not the model id (what the
/// command line lays where the flag is absent).
fn own_tokenizer(cfg: &Config) -> bool {
    !cfg.tokenizer_path.is_empty() && cfg.tokenizer_path != cfg.model_id
}

/// Lay the tokenizer path a replay was started with over the entry `key` of
/// its recorded server arguments. An engine names its tokenizer there as
/// well as in the model info and a gateway reads both, so the path of the
/// command line goes in both places. Arguments without the entry stay as
/// recorded, and so does a replay with no tokenizer of its own
/// ([`own_tokenizer`]).
fn state_tokenizer(cfg: &Config, args: Option<&mut prost_types::Struct>, key: &str) {
    use prost_types::value::Kind;

    if !own_tokenizer(cfg) {
        return;
    }
    let Some(entry) = args.and_then(|args| args.fields.get_mut(key)) else {
        return;
    };
    if let Some(Kind::StringValue(path)) = &mut entry.kind {
        path.clone_from(&cfg.tokenizer_path);
    } else {
        entry.kind = Some(Kind::StringValue(cfg.tokenizer_path.clone()));
    }
}

/// Serve the mock gRPC service of the configured wire on `port` until the
/// process exits.
pub async fn serve(cfg: Arc<Config>, host: String, port: u16) {
    serve_until(cfg, host, port, pending()).await;
}

/// Serve on `port` until `shutdown` resolves, then stop accepting connections
/// and let the requests in flight finish (the drain of a termination signal).
pub async fn serve_until(
    cfg: Arc<Config>,
    host: String,
    port: u16,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    // What the HTTP listener accepts: a bare IP of either family or a name.
    let listener = match TcpListener::bind((host.as_str(), port)).await {
        Ok(listener) => listener,
        Err(e) => {
            tracing::error!("grpc worker bind {host}:{port} failed: {e}");
            return;
        }
    };
    serve_with_listener_until(cfg, listener, shutdown).await;
}

/// Serve on an already-bound listener. Callers that need a free port bind
/// port 0 and read it back instead of picking one and binding it later.
pub async fn serve_with_listener(cfg: Arc<Config>, listener: TcpListener) {
    serve_with_listener_until(cfg, listener, pending()).await;
}

/// Whether the recorder `cfg` asks for can start: the engine's address
/// parses and its two files open. `Ok` where `cfg` asks for none. Each gRPC
/// worker opens the recorder again, and one that cannot would stop while the
/// process kept running, so a process checks it once as it reads its flags
/// ([`Config::from_args`]).
pub(crate) fn recorder_starts(cfg: &Config) -> Result<(), String> {
    match &cfg.replay.record_upstream {
        Some(upstream) => record::parts(cfg, upstream).map(drop),
        None => Ok(()),
    }
}

/// [`serve_with_listener`] with the shutdown of [`serve_until`].
pub async fn serve_with_listener_until(
    cfg: Arc<Config>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    serve_on(cfg, listener, None, Subscriptions::Enabled, shutdown).await;
}

/// Simulate an older worker that answers `GetLoads` but lacks `SubscribeKvEvents`.
pub async fn serve_polled_until(
    cfg: Arc<Config>,
    listener: TcpListener,
    shutdown: impl Future<Output = ()> + Send + 'static,
) {
    serve_on(cfg, listener, None, Subscriptions::Unimplemented, shutdown).await;
}

/// [`serve_with_listener_until`] with the bootstrap port bound by the caller
/// too: `bootstrap` stands on the port the configuration numbers for this
/// worker ([`Config::bootstrap_port_for`]), and the worker answers it as it
/// answers the one it binds itself. A caller that needs a free bootstrap
/// port binds port 0, reads the number back into the configuration and hands
/// the listener over, so the number is never free between the pick and the
/// worker's bind. A listener on any other port stops the worker as a port
/// that cannot be bound does, and so does one handed to a worker that
/// numbers none or to a recorder, which binds none.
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
        shutdown,
    )
    .await;
}

#[derive(Clone, Copy)]
enum Subscriptions {
    Enabled,
    Unimplemented,
}

/// The check every call of a worker's server passes, as an engine that asks
/// for its API key checks it: with `key`, a call whose `authorization` is not
/// `Bearer KEY` is refused `UNAUTHENTICATED`, in words that name no key, and
/// counted in `overrides`; with none, every call passes.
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

/// The method a call to `path` counts under, on a worker whose scheduler
/// service is `scheduler`: none for a call not for the worker's data.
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

/// The first step of a worker's server: it counts each call as it arrives,
/// before any check can refuse it (the API key's included).
#[derive(Clone)]
struct CallCounter {
    ops: Arc<AdminOps>,
    scheduler: &'static str,
}

/// What the counting step extracts: nothing, once the call is counted.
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

/// The worker behind both listener forms. `bootstrap` is the bootstrap
/// listener its caller bound; with `None` the worker binds the port its
/// configuration numbers, where it numbers one.
async fn serve_on(
    cfg: Arc<Config>,
    listener: TcpListener,
    bootstrap: Option<TcpListener>,
    subscriptions: Subscriptions,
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
        // A recorder binds no bootstrap port: it advertises none to a
        // listener handed to it.
        if let Some(Err(e)) = bootstrap.map(|bound| handed(bound, None)) {
            tracing::error!("grpc worker {addr:?} {e}");
            return;
        }
        return record::serve(&cfg, &upstream, listener, shutdown).await;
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
    // A prefill worker's bootstrap port, numbered by the worker's port offset:
    // bound before the worker joins the fleet and serves, as an engine's
    // bootstrap server is up when its health answers; a port that cannot be
    // bound stops the worker as its own port would, and a worker that never
    // served is in no registry.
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
    // One simulated engine per listener (i.e. per virtual worker), registered
    // in the process fleet under `grpc:<port>` for the oracle and admin API.
    let name = format!("grpc:{}", addr.map(|a| a.port()).unwrap_or(0));
    // The count before the name: a fleet list that names the worker finds it.
    let ops = AdminOps::register(&name);
    // Ahead of the script's name, which lists the worker in the fleet, and
    // held until the worker stops.
    let registration = stated_load::register(&name, Rank::reported(&cfg));
    script::register(&name);
    let ranks = Rank::spawn_all(&cfg, &name);
    // The worker's vLLM-wire KV-event publisher, numbered by its port offset:
    // its one rank's (the publisher ports are per worker, not per rank, so
    // `Config::parse` refuses the flag on a worker of several ranks).
    let publisher = ranks.first().and_then(|rank| {
        let port = addr.map(|a| a.port())?;
        let index = port.checked_sub(cfg.grpc_base_port)?;
        cfg.kv_zmq_for(index, 0)
            .map(|kv| kv_zmq::serve(rank.engine.clone(), kv))
    });
    let max_message_bytes = cfg.grpc_max_message_bytes;
    // The stop reaches the service's streams that have no end of their own
    // (a KV-event subscription) before the server's graceful shutdown
    // begins, which waits for every open stream.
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
    let health = MockHealth {
        overrides: Arc::clone(&overrides),
        stopped: stopped.clone(),
        service: health_service_name(wire, cfg.role),
    };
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
        // tonic drains on incoming EOF when graceful shutdown is enabled,
        // but retains the stream while waiting for existing connections.
        // Drop the listener at EOF so the port closes before that wait.
        let incoming = stream::unfold(
            Box::pin(connections(listener).take_until(shutdown)),
            |mut incoming| async move {
                incoming
                    .next()
                    .await
                    .map(|connection| (connection, incoming))
            },
        );
        // tonic's 4 MiB default would refuse the Generate of a long prompt (a
        // million token ids are a few megabytes as varints, more with the
        // prompt text alongside); the limit follows the config: none by
        // default, as the engine servicers run.
        // The one scheduler service of the configured wire: the gateway's
        // detection asks each wire's health check in turn and takes the
        // first that answers, so another wire's scheduler here would name the
        // worker's runtime for it.
        // A receiver's windows set the sender's pace. The gateway's media
        // requests carry inline tensors of tens of megabytes; on hyper's
        // server defaults each one stalls on window updates frame by frame.
        // The windows and frames follow the engine servicer's.
        let mut builder = Server::builder()
            .initial_stream_window_size(Some(16 * 1024 * 1024))
            .initial_connection_window_size(Some(64 * 1024 * 1024))
            .max_frame_size(Some(1024 * 1024))
            .layer(from_extractor_with_state::<CountedCall, _>(counter))
            .layer(InterceptorLayer::new(key_check));
        let routes = match wire {
            // An encode worker on this wire mounts the engine's encoder service
            // beside the scheduler's, as the servicer does: the gateway's encode
            // request is that service's `Encode`.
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
            // An encode worker on this wire serves the engine's encoder
            // service on the scheduler's port: the gateway's encode request
            // is that service's `Encode`, sent over the channel of its
            // scheduler client.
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
            .add_service(HealthServer::new(health))
            .serve_with_incoming_shutdown(incoming, pending())
            .await
        {
            tracing::error!("grpc worker {addr:?} stopped: {e}");
        }
    };
    // The worker's side tasks run beside the server and go with it when it
    // stops (the shutdown, or an error): the KV-event publisher, which leaves
    // the server serving when it stops on its own, as before, and a prefill
    // worker's bootstrap listener, which ends at the stop. The two are
    // joined, so one ending early leaves the other polled.
    let mut server = pin!(server);
    let sides = async {
        let publisher = async {
            match publisher {
                Some(publisher) => publisher.await,
                None => pending().await,
            }
        };
        let bootstrap = async {
            match bootstrap {
                Some(bootstrap) => bootstrap.await,
                None => pending().await,
            }
        };
        tokio::join!(publisher, bootstrap);
    };
    tokio::select! {
        () = &mut server => {}
        () = sides => server.await,
    }
}

/// The listener's connections with `TCP_NODELAY` set, as the engine
/// servicers serve theirs. tonic ignores its own `tcp_nodelay` setting for a
/// caller-provided incoming stream, and with Nagle on the response HEADERS
/// frame goes out alone while the first DATA frame (the first token) waits
/// for its acknowledgement, which the gateway's delayed ACK holds for ~40 ms
/// on every other request.
fn connections(listener: TcpListener) -> impl Stream<Item = std::io::Result<TcpStream>> {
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
    /// The worker's name in the process (`grpc:<port>`): what the admin API
    /// and the script store address it by.
    name: String,
    /// The worker's data-parallel ranks, one realistic engine each (empty for
    /// a canned worker). A pinned request runs on its rank, an unpinned one
    /// on the rank holding the fewest of this worker's requests.
    ranks: Vec<Rank>,
    stated: Arc<stated_load::Source>,
    subscriptions: Subscriptions,
    /// Where the unpinned scan starts, one rank further each time, so
    /// all-zero ties do not always resolve to rank 0.
    scan_start: Arc<AtomicUsize>,
    /// Present iff `--capture` is set: every `Generate` request is recorded.
    capture: Option<Arc<Capture>>,
    /// Flips when the worker stops: ends the streams that have no end of
    /// their own.
    stopped: watch::Receiver<bool>,
    /// The requests this worker is serving: what its load report counts as
    /// running on a canned worker, which runs no engine simulation.
    in_flight: WorkerInFlight,
    /// The flush and profile operations the gateway fans out, and their counts.
    ops: Arc<AdminOps>,
    /// What the admin API made this worker report about itself (serving,
    /// server args, model capabilities).
    overrides: Arc<WorkerOverrides>,
    /// The bootstrap port this worker bound and advertises: a prefill
    /// worker's, when it was given one.
    bootstrap_port: Option<u16>,
    /// Rendezvous rooms completed by a TokenSpeed encode worker.
    encode_rooms: Option<Arc<EncodeRooms>>,
}

/// One data-parallel rank of a gRPC worker: its engine, the prefill work in
/// hand on it (prompt tokens handed to the engine with no token yet, as a
/// servicer reports them on the rank's load record), and the requests this
/// worker placed on it whose streams have not ended.
#[derive(Clone)]
struct Rank {
    engine: Engine,
    prefill_pending: Arc<AtomicU64>,
    in_flight: Arc<AtomicUsize>,
}

impl Rank {
    /// How many ranks a worker of `cfg` reports its load by: its engines,
    /// and one for a canned worker, which has none.
    fn reported(cfg: &Config) -> usize {
        if cfg.realistic {
            usize::from(cfg.grpc_dp_size.max(1))
        } else {
            1
        }
    }

    /// The worker's ranks: `--grpc-dp-size` realistic engines with the
    /// worker's parameters ([`Config::engine_for`]), rank `r` named
    /// `<worker>:r<r>` in the process fleet (a single rank keeps the worker's
    /// name) and stamping `r` on its KV-event batches; none for a canned
    /// worker.
    fn spawn_all(cfg: &Config, worker: &str) -> Vec<Rank> {
        if !cfg.realistic {
            return Vec::new();
        }
        let size = Self::reported(cfg);
        let engine = cfg.engine_for(worker);
        (0..size)
            .map(|rank| {
                let mut params = engine.clone();
                params.dp_rank = i32::try_from(rank).unwrap_or(i32::MAX);
                let name = if size > 1 {
                    format!("{worker}:r{rank}")
                } else {
                    worker.to_string()
                };
                Rank {
                    engine: Engine::spawn_named(params, name, true),
                    prefill_pending: Arc::new(AtomicU64::new(0)),
                    in_flight: Arc::new(AtomicUsize::new(0)),
                }
            })
            .collect()
    }
}

/// A request placed on a rank: the rank's count comes down when this is
/// dropped, with the stream that carries it (however the stream ends).
struct Placed(Arc<AtomicUsize>);

impl Drop for Placed {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The line a worker of several ranks logs per request: the rank the request
/// came pinned to (`dp_rank=<n>`, or `dp_rank=None` for an unpinned one) and
/// the rank it ran on. An engine's servicer logs the pinned rank in this form
/// and the data-parallel e2e class reads a worker's log for it, so the mock
/// twin of that class reads the mock as it reads an engine. A worker of one
/// rank logs nothing: the line is about the placement, not the request.
fn rank_line(request_id: &str, pin: Option<i32>, rank: usize) -> String {
    let pin = pin.map_or_else(|| "None".to_string(), |pin| pin.to_string());
    format!("request {request_id}: dp_rank={pin}, ran on rank {rank}")
}

impl MockScheduler {
    /// The rank a request runs on: its `data_parallel_rank` when pinned (a
    /// rank past the worker's is the caller's error, as the servicers answer
    /// it), else the rank holding the fewest of this worker's requests, the
    /// scan starting one rank further each time. The rank's count is taken
    /// here, under no lock: two unpinned requests placed at once may read the
    /// same counts, as a servicer's own balancer may.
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

    /// Count one more request on `rank` until the guard is dropped.
    fn hold(&self, rank: usize) -> Placed {
        let in_flight = Arc::clone(&self.ranks[rank].in_flight);
        in_flight.fetch_add(1, Ordering::Relaxed);
        Placed(in_flight)
    }
}

/// What a wire's `Generate` asks of the core, whatever its proto's spelling:
/// the gateway's token ids and the prompt it rendered them from, how many
/// choices the request samples, its token limit, whether it streams, the
/// logprobs it wants (the alternatives per token; `None` for none), the token
/// ids it asks a score for (a prefill-only scoring request's; empty on the
/// wires without the field), the rank it is pinned to, and the KV
/// rendezvous a disaggregated request carries ([`Rendezvous`]), and the
/// placeholder spans of its media items ([`MediaSpan`]; none for a text
/// request), built where the realistic engine's cache reads them: a
/// prefill-role or scripted request never asks for them, but a gRPC prefill
/// worker under `--prefill-engine true` does.
pub(crate) struct GenerateInput {
    pub(crate) request_id: String,
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) rendered: String,
    pub(crate) choices: usize,
    pub(crate) max_new: Option<u32>,
    pub(crate) stream: bool,
    pub(crate) logprobs: Option<usize>,
    pub(crate) score_ids: Vec<u32>,
    /// The top logprobs and the ids to score as the request names them,
    /// where `logprobs` and `score_ids` are what the worker serves of them:
    /// what [`script::asked`] reads.
    pub(crate) named_logprobs: Option<i64>,
    pub(crate) named_score_ids: Vec<u32>,
    pub(crate) pin: Option<i32>,
    pub(crate) rendezvous: Rendezvous,
    /// How many of the request's media items an encode worker encodes for
    /// this prefill side, whose engine waits on their embeddings before it
    /// prefills: the rooms of a TokenSpeed request's encode bootstrap info,
    /// the media an SGLang prepared control counts; 0 on any other request.
    pub(crate) encode_items: usize,
    pub(crate) media: Box<dyn FnOnce() -> Vec<MediaSpan> + Send>,
    /// What the request asks beyond its prompt, as a recorder writes it under
    /// `recorded.asked`: its fold keys the recorded lines of a script
    /// ([`script::ask_fold`]), and the log says it where its prompt is
    /// recorded asked otherwise; read off the request only while such lines
    /// are held.
    pub(crate) asked: Option<serde_json::Value>,
    /// The W3C `traceparent` of the call's metadata, where the caller sent
    /// one: what [`script::asked`] reads.
    pub(crate) traceparent: Option<String>,
}

/// The W3C `traceparent` a call's metadata carries, where it is text.
pub(crate) fn trace_context(metadata: &tonic::metadata::MetadataMap) -> Option<String> {
    metadata
        .get("traceparent")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

/// How many bytes of what a request asked the error log line of a replay
/// miss holds: a longer ask is cut there, at a character boundary, and the
/// line says how many bytes it leaves out.
const ASKED_IN_LOG: usize = 2048;

/// One placeholder span of a media item as the realistic engine's cache keys
/// it: where the item's tokens sit in the prompt, and the item's identity, a
/// fold of the hash its wire carries ([`media_identity`]). The gateway
/// writes one placeholder id under every image, so the ids alone read two
/// requests with the same text and different images as one prompt, where an
/// engine tells them apart by the item.
pub(crate) struct MediaSpan {
    pub(crate) identity: u64,
    pub(crate) offset: u32,
    pub(crate) length: u32,
    /// The placeholder id the wire names for the item, if any: under the
    /// span the tokens of that id alone are the item's, and a token of
    /// another id (a marker around the item, the end of a row) stays as
    /// sent.
    pub(crate) slot: Option<u32>,
}

/// The identity a media item's hash gives its tokens: FNV-1a over the hash's
/// bytes, the same for the same item on every request.
pub(crate) fn media_identity(hash: &[u8]) -> u64 {
    hash.iter().fold(0xcbf2_9ce4_8422_2325, |digest, byte| {
        (digest ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The overrides of the worker on `port` as it starts: `--supports-vision`
/// seeds the `supports_vision` entry of its info, which the admin API's info
/// patch then reads, replaces and removes like an entry of its own.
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

/// The identity of a media item for [`GenerateInput::asked`]: what the request
/// states for it (a content hash), else the fold of its payload. A reference
/// is handed in as a payload, so its URL is folded whatever its length; a
/// statement past 200 bytes is folded too.
pub(crate) fn media_id(stated: &str, payload: &[u8]) -> String {
    match stated.len() {
        0 => format!("fold:{:016x}", script::fold_bytes(payload)),
        1..=200 => stated.to_string(),
        _ => format!("fold:{:016x}", script::fold_bytes(stated.as_bytes())),
    }
}

/// A request's constraint for [`GenerateInput::asked`], as `{"kind", "value"}`.
pub(crate) fn constraint(kind: &str, value: impl Into<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({ "kind": kind, "value": value.into() })
}

/// The fields of a request that shape its answer and that most requests
/// leave alone, as every wire carries them, for [`GenerateInput::asked`].
pub(crate) struct Shaping<'a> {
    pub(crate) min_p: f32,
    pub(crate) frequency_penalty: f32,
    pub(crate) presence_penalty: f32,
    pub(crate) repetition_penalty: f32,
    pub(crate) min_new_tokens: u32,
    pub(crate) ignore_eos: bool,
    pub(crate) no_stop_trim: bool,
    /// The bias of each token the request names, under the token as text.
    pub(crate) logit_bias: Vec<(String, f32)>,
    /// The token ids the request asks a score for, on a wire that scores.
    pub(crate) score_ids: &'a [u32],
}

impl Shaping<'_> {
    /// `asked` with each of these fields the request states: one that
    /// differs from the value that leaves the answer alone (a number a wire
    /// reads as 0 where the request left it out counts as left out). A
    /// request that states none asks what it asked without them, so it keeps
    /// its key on every wire.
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

/// The KV rendezvous a disaggregated request carries, read from each
/// wire's own field ([`SchedulerWire::rendezvous_field`]): the prefill
/// side's bootstrap server and the room both sides meet under on the
/// TokenSpeed and SGLang wires, or the connector's parameters the vLLM
/// wire carries, opaque to the mock. A request without one is a regular
/// request, or a disaggregated one the gateway sent without its rendezvous.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rendezvous {
    #[default]
    None,
    Named {
        host: String,
        port: i32,
        room: i64,
    },
    /// A rendezvous field the request carries emptied (no host, or no port),
    /// reported under that field's name rather than as the field's absence:
    /// the vLLM wire's typed pair, which the legacy connector path sends. The
    /// port is the wire's `uint32` as carried, so the refusal names it whole.
    Emptied {
        field: &'static str,
        host: String,
        port: u32,
    },
    Opaque,
}

/// One media item's placeholder spans against the prompt, as the engines
/// check them before they place its embedding: at least one span, none
/// empty, each inside the prompt when there is one (an encode request has
/// none), none over a token an earlier span of the request claimed
/// (`claimed` holds the request's spans so far, one list shared across its
/// items), and, when the item names its placeholder token id, every prompt
/// token under its spans is that id. Returns the spans' total length, which
/// the caller sums per token id for [`check_placeholder_tokens`]. `what`
/// names the item in the refusal.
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
            // An encode request has no prompt: the span is held against the
            // request's other spans alone.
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

/// The prompt's placeholder tokens against the items' spans: every prompt
/// token equal to `id` belongs to an item's span (`covered` is the spans'
/// total under that id, a count of distinct tokens as the spans are
/// disjoint), so an item the gateway dropped while another item of that
/// id remains, or a placeholder it left unexpanded, is refused rather than
/// fed to the engine as text (the ids come from the items that remain: a
/// request that lost every item of an id is the engine's to refuse).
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

/// The logprobs of a frame's tokens: the sampled token's per position, the
/// alternatives the request asked for, and on a completion the score of each
/// token id the request asked for (empty elsewhere).
#[derive(Clone, Debug)]
pub(crate) struct LogProbs {
    pub(crate) token_logprobs: Vec<f32>,
    pub(crate) token_ids: Vec<u32>,
    pub(crate) top: Vec<script::TopAlternatives>,
    pub(crate) scores: Vec<(u32, f32)>,
}

/// A streamed frame: the tokens new since the frame before, and the running
/// counts. Every wire's chunk carries the frame's new ids; the gateway sums
/// them on the wire whose counts are deltas and reads the completion's on
/// the others, so nothing here differs per wire.
#[derive(Clone, Debug)]
pub(crate) struct Chunk {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) prompt_tokens: u32,
    pub(crate) completion_tokens: u32,
    pub(crate) cached_tokens: u32,
    pub(crate) logprobs: Option<LogProbs>,
    pub(crate) index: u32,
}

/// A choice's completion: the whole output and its totals.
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

/// One item of a generate stream before it takes a wire's shape.
#[derive(Clone, Debug)]
pub(crate) enum Frame {
    Chunk(Chunk),
    Complete(Complete),
}

pub(crate) type FrameStream = Pin<Box<dyn Stream<Item = Result<Frame, Status>> + Send>>;
pub(crate) type TokenizerStream =
    Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;

/// The tokenizer fetch a replay hands back: the chunks its record holds for
/// `call`, as the engine sent them. `None` where the record holds no fetch,
/// and where the replay was started with a tokenizer path of its own: it
/// states that path in its model info, and the recorded bundle is the one
/// of another path.
fn recorded_tokenizer(cfg: &Config, call: &str) -> Result<Option<TokenizerStream>, Status> {
    if own_tokenizer(cfg) {
        return Ok(None);
    }
    // A record that does not decode ends the call here, before its first
    // chunk: the store read the chunks once, as the record was loaded.
    script::recorded_fetch(call)
        .map(|fetch| fetch.map(tokenizer_chunks))
        .transpose()
}

/// The chunks of a recorded tokenizer fetch, each decoded as the stream is
/// polled for it, off the bytes the store shares: a fetch holds one chunk
/// beside them and no copy of the bundle.
fn tokenizer_chunks(mut recorded: impl Buf + Send + 'static) -> TokenizerStream {
    use prost::Message as _;

    let chunks = std::iter::from_fn(move || {
        if !recorded.has_remaining() {
            return None;
        }
        let chunk = common::GetTokenizerChunk::decode_length_delimited(&mut recorded)
            .map_err(|e| Status::internal(format!("the recorded tokenizer: {e}")));
        // The store read every chunk, so none fails here; were one to, its
        // status ends the fetch.
        if chunk.is_err() {
            recorded.advance(recorded.remaining());
        }
        Some(chunk)
    });
    Box::pin(stream::iter(chunks))
}

/// The KV transport a disaggregated mock worker advertises on every wire (as
/// a transfer backend, or as the connector that carries it): the mock moves
/// no KV cache, and the gateway pairs its workers on this one transport.
pub(crate) const KV_TRANSPORT: &str = "mooncake";

/// The vector the mock embeds an input into, deterministic from its ids so a
/// bed can check an answer: eight dimensions, the first eight ids each over
/// 1024, zero where the input is shorter.
pub(super) fn embedding_of(input_ids: &[u32]) -> Vec<f32> {
    (0..8)
        .map(|i| input_ids.get(i).copied().unwrap_or(0) as f32 / 1024.0)
        .collect()
}

/// The name of the scheduler service a worker of `wire` serves: what the
/// standard health service answers for, and what a gateway's detection asks.
pub(crate) fn service_name(wire: SchedulerWire) -> &'static str {
    match wire {
        SchedulerWire::TokenSpeed => <tokenspeed::Server as NamedService>::NAME,
        SchedulerWire::Vllm => <vllm::Server as NamedService>::NAME,
        SchedulerWire::Sglang => <sglang::Server as NamedService>::NAME,
        SchedulerWire::Trtllm => <trtllm::Server as NamedService>::NAME,
    }
}

/// The service name the standard health service knows beside the empty
/// name: the scheduler's, or the encoder's for an encode worker on the
/// TokenSpeed wire, where the engine servicer reports health under the
/// encoder's name (a probe of the scheduler's name reads NOT_FOUND there, as
/// on the engine).
pub(crate) fn health_service_name(wire: SchedulerWire, role: Option<Role>) -> &'static str {
    match (wire, role) {
        (SchedulerWire::TokenSpeed, Some(Role::Encode)) => {
            <tokenspeed::EncoderServer as NamedService>::NAME
        }
        _ => service_name(wire),
    }
}

/// How long an encode worker takes for `references` media references at
/// `ms_per_item` each (`--encode-ms-per-item`): zero at the default.
pub(crate) fn encode_wait(ms_per_item: u64, references: usize) -> Duration {
    let references = u64::try_from(references).unwrap_or(u64::MAX);
    Duration::from_millis(ms_per_item.saturating_mul(references))
}

/// The [`Media`] of a wire's modality: video and audio as named, anything
/// else an image, as the engines read a media item that names no modality.
pub(crate) fn media_of(modality: common::Modality) -> Media {
    match modality {
        common::Modality::Video => Media::Video,
        common::Modality::Audio => Media::Audio,
        _ => Media::Image,
    }
}

impl MockScheduler {
    /// The realistic engine's fault and admission hooks for a side that
    /// serves no tokens (the prefill role's prompt-side completion, the
    /// encode role's encoder completion), as the regular path counts them
    /// ([`Engine::admit_without_tokens`]), then the canned delay. The first
    /// field is true when the fault asks for a `finish=error` completion,
    /// counted as a cut; the second is the rank the request was admitted on
    /// (`None` on a worker of no ranks), whose count it leaves before the
    /// canned delay.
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

    /// The encode role's own work on the media of an admitted request, each
    /// entry `references` of one [`Media`]: they count in the admin answer,
    /// then the answer waits `encode_ms_per_item` for each of them
    /// ([`encode_wait`]; none at the default), the request in flight and
    /// counted on `rank`, the rank it was admitted on.
    pub(crate) async fn encode_media(&self, rank: Option<usize>, taken: &[(Media, usize)]) {
        for &(media, references) in taken {
            self.ops.record_encoded(media, references);
        }
        let references = taken.iter().map(|&(_, references)| references).sum();
        self.hold_encode(rank, references).await;
    }

    /// Wait `encode_ms_per_item` for each of `references` media references
    /// ([`encode_wait`]; none at the default), the request in flight and
    /// counted on `rank` where one is given (`None` where the caller's own
    /// guard counts it): the encode worker's work on its media, and the wait
    /// of a prefill worker for the embeddings an encode worker sends it.
    async fn hold_encode(&self, rank: Option<usize>, references: usize) {
        let wait = encode_wait(self.cfg.encode_ms_per_item, references);
        if !wait.is_zero() {
            let _placed = rank.map(|rank| self.hold(rank));
            tokio::time::sleep(wait).await;
        }
    }

    /// Place a request on a rank ([`Self::place`]) and, where the worker
    /// runs several ranks, log the rank it went to.
    fn place_logged(&self, request_id: &str, pin: Option<i32>) -> Result<(usize, Placed), Status> {
        let (rank, placed) = self.place(pin)?;
        if self.ranks.len() > 1 {
            let line = rank_line(request_id, pin, rank);
            tracing::info!("{line}");
        }
        Ok((rank, placed))
    }

    /// A prefill worker's answer under `--prefill-engine true`: after the
    /// fault and admission hooks of the answer without the engine, the
    /// prompt goes to the rank's engine as a request of no output, so the
    /// engine prefills it as a regular worker's prompt: its prefix cache,
    /// its request record, its KV events and its load record see it, and
    /// the rank counts it as pending prefill until its stream settles its
    /// share: the engine's end once the stream is read, or its drop. The
    /// answer stays the prompt side's completion alone, sent once the
    /// engine has prefilled the prompt, with the engine's cached count; the
    /// engine's prefill paces it in place of the canned delay. An armed
    /// `finish=error` ends it with `error` whatever the engine's end, as it
    /// ends the other answer; with none armed, a prompt the engine aborts
    /// keeps the engine's `abort`. A media item's tokens are keyed by the
    /// item, as on a regular worker ([`key_by_media`]).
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
        // The embeddings of the media an encode worker encodes come first;
        // `placed` counts the request on its rank meanwhile.
        self.hold_encode(None, input.encode_items).await;
        let key_ids = key_by_media(
            self.cfg.grpc_wire == SchedulerWire::Vllm,
            (input.media)(),
            &mut input.prompt_ids,
        );
        let (share, from_engine) =
            submit_choice(rank, input.request_id, input.prompt_ids, key_ids, 0, 0);
        let frames = generate_stream(from_engine, share, false, None, 0);
        // The hook counted an armed `finish=error` as a cut: the prompt
        // side's completion says `error` whatever the engine's end. With none
        // armed the engine ends a request of no output at its limit, where
        // the completion says `stop`; any other end keeps the engine's word
        // (an abort).
        let stream = frames.map(move |item| {
            let _placed = &placed;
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

    /// A prefill or decode worker refuses a request without its KV rendezvous,
    /// as the engines' disaggregated servers do and as the HTTP wire refuses a
    /// request without its `bootstrap_room`: a request without one would pair
    /// nowhere. The wire says which sides the gateway names it to: both on
    /// TokenSpeed and SGLang, the decode side on vLLM, whose prefill request
    /// carries the connector's parameters only when a connector relays them.
    /// A named rendezvous needs a host and a port (a field the request
    /// carries emptied is refused under its own name). Its room may be 0:
    /// the gateway draws SGLang rooms from 0 and a TokenSpeed room residue
    /// can land on 0, and the engines take it. A prefill worker that bound
    /// a bootstrap port refuses one naming another port, where its decode
    /// partner would come. A regular worker takes any request. The check
    /// comes before the realistic engine's hooks: a request sent to the wrong
    /// pool spends no armed fault.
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
            Rendezvous::Emptied { .. }
                if role == Role::Prefill && !wire.prefill_takes_rendezvous() =>
            {
                Ok(())
            }
            Rendezvous::Emptied { field, host, port } => Err(Status::invalid_argument(format!(
                "mock-worker: {field} names no rendezvous (host {host:?}, port {port})"
            ))),
            Rendezvous::Opaque => Ok(()),
        }
    }

    /// The generate stream of one request, as every wire's `Generate` answers
    /// it, in wire-neutral frames. In flight from here until the stream is
    /// done (or dropped by the gateway), so a shutdown knows what it waits
    /// for and this worker's load report counts it.
    pub(crate) async fn generate_frames(
        &self,
        input: GenerateInput,
    ) -> Result<Counted<Result<Frame, Status>>, Status> {
        self.receive(&input.request_id);
        self.generate_received(input).await
    }

    /// The receipt of a generation request, filed as the request arrives
    /// ([`AdminOps::file_receipt`]).
    pub(crate) fn receive(&self, request_id: &str) {
        self.ops.file_receipt(self.cfg.role, request_id, None);
    }

    /// [`Self::generate_frames`] of a request whose receipt is filed
    /// already: a wire that holds a request ahead of its frames receives it
    /// first ([`Self::receive`]), and the request is counted here, where
    /// every request is.
    pub(crate) async fn generate_received(
        &self,
        mut input: GenerateInput,
    ) -> Result<Counted<Result<Frame, Status>>, Status> {
        self.ops.count_request();
        self.check_rendezvous(&input.rendezvous)?;
        let in_flight = InFlight::enter_on(&self.in_flight);

        // A prefill worker's answer: the prompt side's completion alone,
        // ahead of the script and of either engine mode. The decode side of
        // the pair has the prompt and generates the output, so nothing is
        // scripted here and nothing counts as a miss; the canned delay paces
        // it as it paces a canned answer. The realistic engine's fault and
        // admission hooks apply as to any request (`admit_without_tokens`):
        // `finish=error` ends the prompt side with `error` whatever the
        // status; with no output to cut after, a status cut fires at once.
        // Where an encode worker encodes the request's media
        // (`encode_items`), the answer first waits for them on its rank, as
        // the engine's prefill waits on their embeddings
        // ([`Self::hold_encode`]). Under `--prefill-engine` the realistic
        // engine prefills the prompt before that answer
        // ([`Self::prefill_on_engine`]).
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

        // A scripted answer, ahead of either engine mode: the worker's queue
        // or the prompt's key decides ([`crate::script`]), one answer per
        // choice the request samples; the rendered prompt the gateway sends
        // beside the ids serves the answers filed under a text (read without
        // a tokenizer).
        let ask = input.asked.as_ref().map(script::ask_fold);
        // What this call asked stays with its worker ([`script::asked`]):
        // kept where it takes its answers, under the lock of the take.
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
            // The request's limit ends each answer as it would an engine's,
            // and a count recorded on another wire reads as this wire's.
            let answers: Vec<Answer> = answers
                .into_iter()
                .map(|answer| answer.cut_to(input.max_new).counted_on(self.cfg.grpc_wire))
                .collect();
            // A paused worker sends nothing: the answers wait, taken at
            // their arrival, until no rank of the worker is paused (a canned
            // worker runs no rank, so the pause holds nothing there).
            for rank in &self.ranks {
                rank.engine.until_resumed().await;
            }
            // The answers' stall, ahead of all the call sends: the head of
            // the call waits with its first frame, and with the status of a
            // call that fails with nothing sent.
            let stall = Answer::stall_of(&answers);
            if !stall.is_zero() {
                tokio::time::sleep(stall).await;
            }
            // A call the recorded engine failed. With nothing to send ahead
            // of the status (every choice left open, none with a chunk for
            // this request) the status answers the call, as the engine
            // refused it; else it ends the stream behind what the call
            // delivered.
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
        // A recording is replayed whole: a request none of its lines answers
        // fails as a request an engine took and failed on, with the key it
        // missed, and reads no answer of the worker's own engine. Where the
        // prompt is recorded asked otherwise, the log says what this request
        // asked, to read beside `recorded.asked` of the prompt's lines; the
        // status keeps to the key, as an ask has no size a header must hold.
        if let Some((why, otherwise)) =
            ask.and_then(|ask| script::not_recorded(&input.prompt_ids, ask))
        {
            match input.asked.filter(|_| otherwise) {
                Some(asked) => {
                    // The line holds the ask up to a bound of its own and,
                    // behind a longer one, the count of the bytes it leaves
                    // out.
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

        // Realistic mode: place the request on a rank, submit it to that
        // rank's engine simulator and stream its output.
        if !self.ranks.is_empty() {
            // An `n` above the gateway's own bound is refused before the
            // request touches a rank or the fault hook.
            if input.choices > 128 {
                return Err(Status::invalid_argument(format!(
                    "n {} is above the gateway's bound of 128 choices",
                    input.choices
                )));
            }
            let (rank, placed) = self.place_logged(&input.request_id, input.pin)?;
            let rank = &self.ranks[rank];
            let engine = &rank.engine;
            // The fault hook's answer for this request, when one is armed: a
            // stall, a status before admission, or a cut after some output.
            let injected = engine.inject();
            if let Some(fault) = injected {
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
            // Omitted limit falls back to the worker default, matching the HTTP
            // path; `unwrap_or(0)` here would make unbounded requests generate
            // nothing (zero tokens), starving the routing signals.
            let max_new = input.max_new.unwrap_or(self.cfg.output_tokens);
            // One engine request per choice: the realistic branch samples `n`
            // outputs as the scripted path does, each under its own limit and
            // its own seed (the choice salts it), and streams them one choice
            // after another with the index on every frame. The admission hold
            // is paid once; each choice counts its prompt as pending prefill
            // from its submission until the engine's first token for it,
            // relayed as it arrives whatever the choice's place in the
            // streaming order: a queued choice keeps the count up while it
            // waits, a choice prefilled beside the one streaming does not
            // (the liveness bound reads that count).
            // The choices share the request id: an abort ends every one of
            // them, a dropped stream releases them all at the next pass. The
            // first cut of the fault hook, of either kind, ends the whole stream.
            let choices = u32::try_from(input.choices.max(1)).unwrap_or(128);
            // One choice streams from the start: it reads the engine's events
            // itself, and only more choices relay them (see [`FanOut`]). The
            // first choice is read from the start; the rest wait in order.
            let mut relays = Vec::with_capacity(if choices > 1 { choices as usize } else { 0 });
            let mut current = None;
            let mut streams = VecDeque::with_capacity(choices as usize - 1);
            // The admission hooks: the request is held here, between the
            // gateway and the engine, as a backlog in transit would hold it;
            // the load record does not see it until it lands.
            engine.admit().await;
            // The cache keys a media item's tokens by the item
            // ([`key_by_media`]).
            let mut key_ids = key_by_media(
                self.cfg.grpc_wire == SchedulerWire::Vllm,
                (input.media)(),
                &mut input.prompt_ids,
            );
            for index in 0..choices {
                // The last choice takes what the request owns; the others copy it.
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
            let stream = stream::unfold(
                (
                    FanOut {
                        relays,
                        streams,
                        current,
                    },
                    false,
                ),
                |(mut rest, cut)| async move {
                    // Read before the next choice is polled: polling it would
                    // run that choice to its own cut, counted once more.
                    if cut {
                        return None;
                    }
                    let item = rest.next().await?;
                    let cut = match &item {
                        Err(_) => true,
                        Ok(Frame::Complete(complete)) => complete.finish_reason == "error",
                        Ok(_) => false,
                    };
                    Some((item, (rest, cut)))
                },
            )
            // The rank's count rides with the stream: down when it is dropped.
            .map(move |item| {
                let _placed = &placed;
                item
            });
            return Ok(in_flight.until_done(stream));
        }

        // Canned mode: a single up-front delay, then synthetic token ids.
        if !self.cfg.gen_delay.is_zero() {
            tokio::time::sleep(self.cfg.gen_delay).await;
        }
        // The configured prefix first, then synthetic ids.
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
        // Each chunk is built when the stream is polled, not held up front.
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

    /// The admin fan-out's flush: every rank's cache cleared at once, whatever
    /// is in flight (the request's wait for an idle scheduler is not
    /// simulated), answered with success; a canned worker has no cache and
    /// answers the same. One answer for the three wires, which all carry the
    /// common proto's messages.
    pub(crate) fn flush_cache_response(&self) -> common::FlushCacheResponse {
        let message = self.ops.flush(self.ranks.iter().map(|rank| &rank.engine));
        common::FlushCacheResponse {
            success: true,
            message,
        }
    }

    /// A profiling run starts with the request's options; a second start
    /// while one runs answers `success: false`, as an engine's profiler does.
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

    /// The run ends with one trace file in its output directory; no run in
    /// progress answers `success: false`.
    pub(crate) fn stop_profile_response(&self) -> common::ProfileResponse {
        profile_response(self.ops.stop_profile())
    }

    /// Every wire's `HealthCheck` answer: healthy unless the admin API set
    /// the worker not serving, with the message each proto carries.
    pub(crate) fn health(&self) -> (bool, &'static str) {
        let serving = self.overrides.serving();
        (serving, if serving { "ok" } else { "not serving" })
    }

    /// Abort `request_id` on every rank: the abort does not name the
    /// request's rank, and an unknown id is harmless.
    pub(crate) fn abort_everywhere(&self, request_id: &str) {
        self.ops.record_abort(request_id);
        for rank in &self.ranks {
            rank.engine.abort(request_id.to_string());
        }
    }

    /// The data-parallel width the worker advertises: its ranks, one for a
    /// canned worker.
    pub(crate) fn dp_size(&self) -> usize {
        self.ranks.len().max(1)
    }

    /// The port this worker serves on, read off its fleet name
    /// (`grpc:<port>`): what an encode worker names as its own address in
    /// the transfer handles it hands out.
    pub(crate) fn port(&self) -> u16 {
        self.name
            .rsplit(':')
            .next()
            .and_then(|port| port.parse().ok())
            .unwrap_or(0)
    }

    /// The `server_args` of the wires whose server info carries a struct of
    /// them: the configured args, with the admin API's overrides on top (what
    /// the gateway flattens into this worker's labels). A multi-rank worker
    /// advertises its width, as an engine's server args carry it; a
    /// disaggregated worker advertises its role and, on the prefill side, the
    /// port its partners rendezvous on, as the engines' server args carry
    /// them; the pairing protocol as the engine servicers advertise theirs.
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
        // The admin API's info patch may still override the width.
        if self.ranks.len() > 1 {
            fields.insert("dp_size".to_string(), string(self.ranks.len().to_string()));
        }
        if let Some(role) = self.cfg.role {
            fields.insert(
                "disaggregation_mode".to_string(),
                string(role.as_str().to_string()),
            );
            // The mock moves no KV cache; it names the one transport the
            // gateway pairs its workers on, as the engines name theirs.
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

    /// The named values rank `dp_rank` of this worker states in a load
    /// report (`--worker-load-values`): on its `GetLoads` row of every wire
    /// and on its pushed record alike.
    pub(crate) fn load_values(&self, dp_rank: impl std::fmt::Display) -> Vec<common::NamedValue> {
        self.cfg.load_values(&self.name, dp_rank)
    }

    /// One load row per rank, the request's `dp_rank` keeping that rank's
    /// alone, as the servicers answer; each wire shapes the rows into its
    /// `SchedulerLoad`. A canned worker is one rank whose running count is
    /// the canned and scripted answers with a stream still open on this
    /// worker. Only a stated load can give it a queue or resident tokens.
    /// A rank under the load-fail hook has no row, and a poll the hook
    /// leaves with none is answered with the hook's status.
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
            // The mapping's code alone: a load poll is no constrained
            // request, so 422 carries no constraint report here.
            Some(status) if rows.is_empty() => {
                Err(Status::new(injected_status(status).code(), "injected"))
            }
            _ => Ok(rows),
        }
    }

    /// Reported `(dp_rank_count, dp_rank_count_verified)` for a `GetLoads`
    /// answer: an unfiltered poll states the managed `dp_size` and verifies
    /// only when every managed rank returned a row; a rank-filtered poll
    /// states and verifies a single matching rank.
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
            // A loads-only stream has no first KV batch to wait for.
            let sources = (0..self.dp_size())
                .map(|index| RankLoadSource::of(self, index))
                .collect();
            let records = load_records_only(sources);
            // A cut on any engine ends the whole subscription.
            self.ranks
                .iter()
                .fold(records, |records, rank| rank.engine.until_cut(records))
        } else {
            self.cache_events(request)?
        };
        // Graceful shutdown waits for open streams, including subscriptions.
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
            // One cursor names one rank's sequence (the gateway resumes with
            // rank 0's). The relay refuses it over several ranks and the
            // gateway comes back from zero; resuming every rank at that
            // cursor would skip the other ranks' batches below it in silence.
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
        let streams = ranks
            .into_iter()
            .map(|(_, rank)| rank.engine.subscribe_kv(request.start_sequence_number));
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
    /// A scheduler as `serve_with_listener_until` builds one for `cfg` on
    /// `port`, without the server: its ranks spawned, its name registered for
    /// scripted answers, no capture, the configured bootstrap base port as its
    /// own. The wire modules' tests drive it through their trait.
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

/// `Health.Watch` poll interval: the override is read, not signalled.
const HEALTH_WATCH_INTERVAL: Duration = Duration::from_millis(250);

type HealthWatchStream = Pin<Box<dyn Stream<Item = Result<HealthCheckResponse, Status>> + Send>>;

/// The standard `grpc.health.v1` service of a gRPC worker: the whole server
/// (the empty name) and the one service it names (the scheduler's, or the
/// encoder's in the TokenSpeed encode role, as the engine servicer names it)
/// are SERVING exactly when the scheduler's own `HealthCheck` answers
/// healthy, i.e. unless the admin API set the worker not serving
/// (`/admin/serving/{port}`); any other name is unknown. It is the service a
/// harness or a probe asks before it asks the engine's own protocol, as every
/// engine servicer hosts it.
#[derive(Clone)]
struct MockHealth {
    overrides: Arc<WorkerOverrides>,
    /// Flips when the worker stops: ends the watch streams, which have no
    /// end of their own, so the server's drain can finish.
    stopped: watch::Receiver<bool>,
    /// The one service name known beside the empty one
    /// ([`health_service_name`]).
    service: &'static str,
}

impl MockHealth {
    /// The serving status of `service`, read from the override per probe.
    fn status(&self, service: &str) -> ServingStatus {
        if !service.is_empty() && service != self.service {
            ServingStatus::ServiceUnknown
        } else if self.overrides.serving() {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        }
    }
}

#[tonic::async_trait]
impl Health for MockHealth {
    type WatchStream = HealthWatchStream;

    /// An unknown service is NOT_FOUND, as the health protocol specifies.
    async fn check(
        &self,
        request: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        let service = request.into_inner().service;
        match self.status(&service) {
            ServingStatus::ServiceUnknown => {
                Err(Status::not_found(format!("unknown service {service:?}")))
            }
            status => Ok(Response::new(HealthCheckResponse {
                status: status as i32,
            })),
        }
    }

    /// The current status first, then every change; an unknown service is
    /// SERVICE_UNKNOWN on the stream rather than an error, as the health
    /// protocol specifies. The stream ends when the worker stops (a known
    /// name reads NOT_SERVING once more first): the server's drain waits for
    /// every open stream, and a client keeps a watch open for as long as it
    /// lives.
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
        Ok(Response::new(Box::pin(stream)))
    }
}

/// The gRPC status code closest to the HTTP status a request fault answers,
/// chosen so the gateway's mapping of codes to HTTP statuses gives that status
/// back where it can: 408 reads back as 504 and 502 as 503 (both still
/// retryable), 499 as 502 (`cancelled`: the worker's side ending the call,
/// retryable and charged to the worker), 422 as the engine's report that it
/// could not continue the request under its constraint (a 422
/// `constraint_failed` at the gateway, never replayed), any other 4xx as 400
/// (not retryable, as on the HTTP worker), any other 5xx as 500.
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

/// How the fault hook's cut ends a stream.
#[derive(Clone, Debug)]
enum CutEnd {
    /// The gRPC status the stream ends with.
    Status(Status),
    /// A `Complete` whose finish reason is `error`, as an engine that failed
    /// the request sends it: the output so far, no status.
    EngineError,
}

/// The generate stream of a choice and its state between items.
struct Generating {
    /// The choice's share of the rank's pending prefill where this stream
    /// reads the engine itself, settled at the first token or the end.
    /// Declared ahead of `rx`: fields drop in order, so a dropped stream
    /// settles its share before the engine sees its channel close.
    share: PrefillShare,
    rx: mpsc::UnboundedReceiver<engine::GenEvent>,
    output_ids: Vec<u32>,
    stream_chunks: bool,
    /// The fault hook's cut: the stream ends with the given end once the
    /// engine has produced more than this many tokens; the counter records
    /// the cut.
    cut: Option<(u32, CutEnd, Arc<AtomicU64>)>,
    /// The choice this stream is, on every frame it emits.
    index: u32,
    ended: bool,
}

/// One choice of a fanned-out request between the engine and its frame
/// stream. The engine's events are relayed as they arrive, whatever the
/// choice's place in the streaming order, so the choice's share of the rank's
/// pending prefill count settles at the engine's first token for it (or at
/// the engine's end, or at the drop), not when its turn to stream comes.
struct ChoiceRelay {
    /// This choice's share of the rank's pending prefill, settled first at
    /// the drop.
    share: PrefillShare,
    /// The engine's events for this choice; `None` once the engine is done.
    from_engine: Option<mpsc::UnboundedReceiver<engine::GenEvent>>,
    /// The frame stream's side, dropped with the engine's end so the stream
    /// sees it.
    to_frames: Option<mpsc::UnboundedSender<engine::GenEvent>>,
}

/// A choice's share of its rank's pending prefill count (its own prompt),
/// settled once: at the engine's first token for it, at the engine's end, or
/// at the drop.
struct PrefillShare(Option<(Arc<AtomicU64>, u64)>);

impl PrefillShare {
    /// The prompt is prefilled: it no longer counts as pending prefill.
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
    /// Relays what the engine has produced so far: a first token settles the
    /// share, the engine's end closes the frame stream's channel.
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
                        // A frame stream that ended early (a cut) reads
                        // nothing more; its events have nowhere to go.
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

/// The choices of one request, streamed one after another in index order;
/// every poll relays the engine events of the choice being read and of each
/// choice whose prompt still counts as pending prefill, so a later choice's
/// prefill settles as the engine produces it while an earlier one streams.
/// Once settled, a later choice is relayed again at its turn: its events wait
/// in its channel and wake the stream at most once more meanwhile, by the
/// waker its last relay left. A request of one choice has no relay: its
/// frame stream reads the engine's events and settles the share itself.
struct FanOut {
    relays: Vec<ChoiceRelay>,
    /// The frame streams still to be read, in index order.
    streams: VecDeque<Generating>,
    /// The frame stream being read.
    current: Option<Generating>,
}

impl Stream for FanOut {
    type Item = <FrameStream as Stream>::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        // A choice whose prompt still counts as pending prefill is relayed
        // first, so it settles as the engine produces its first token.
        for relay in &mut this.relays {
            if relay.share.0.is_some() {
                relay.pump(cx);
            }
        }
        loop {
            if this.current.is_none() {
                this.current = this.streams.pop_front();
            }
            // The streams taken so far are done but the current one: its
            // relay is the last of them.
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

/// The frame stream of a choice: the only choice of a request reads the
/// engine's events itself; each of more choices reads a channel that its
/// relay, pushed onto `relays`, fills (see [`FanOut`]).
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

/// Map the engine's [`engine::GenEvent`] channel to the generate stream's
/// frames. In streaming mode each token becomes a chunk; otherwise tokens
/// are accumulated and only the final completion is sent. After the engine's
/// `Done` it has dropped the sender, so the next read yields `None` and
/// the stream ends. With `cut`, the stream ends with the given status or
/// engine-failure completion instead once the engine has produced more than
/// the given number of tokens (the fault hook's `after_tokens`); an output no
/// longer than that completes as usual. A stream given a share settles it at
/// the engine's first token or at its end, as a relay would.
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
                }) => {
                    st.share.settle();
                    st.output_ids.push(token_id);
                    if let Some((after, end, cut_total)) = &st.cut {
                        if st.output_ids.len() > *after as usize {
                            let item = match end {
                                CutEnd::Status(status) => Err(status.clone()),
                                CutEnd::EngineError => {
                                    // The output the engine had produced
                                    // before it failed: the tokens it sent.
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
                    // Non-streaming: keep accumulating until Done.
                }
                Some(engine::GenEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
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

/// The cache keys a media item's tokens by the item: the ids
/// under each of its placeholder spans give way to one id of its
/// identity (below 2^30), so the same item is the same prompt
/// and another item parts the prompt at its first token; where
/// the span names the item's placeholder id, a token of another
/// id under it stays. The count stays; the script and a
/// capture read the ids as sent.
/// The spans in the prompt's order: a token goes to the first
/// span over it that takes its id. One sweep over the prompt
/// finds it: the spans over a position wait in that order under
/// their slot, and a span that has ended leaves the head of its
/// row, so the work is the tokens and the spans, whatever the
/// spans cover.
/// An engine that writes the item's id under its tokens itself
/// (SGLang, TokenSpeed) publishes those ids in its stored-block
/// events, so there the keyed ids are the prompt. The vLLM engine
/// keeps the ids as sent in its events and puts the item into
/// the block's hash beside them, so on that wire the engine gets
/// the keyed ids beside the prompt.
/// Returns the keyed ids where the wire hands them beside the prompt
/// (`vllm`); on the other wires the prompt's ids are keyed in place.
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

/// Submit one choice of a request to a rank's engine. The prompt counts as
/// the rank's pending prefill until the returned share settles; the engine's
/// events for the choice come back on the returned channel.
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
    // A prompt of no tokens leaves nothing to settle.
    let share = (prompt_tokens > 0).then(|| (Arc::clone(&rank.prefill_pending), prompt_tokens));
    (PrefillShare(share), from_engine)
}

/// The generate stream of the scripted answers of a request, one per choice
/// in order: a chunk per frame when the request streams, then the choice's
/// completion with its index, with the answer's pause before every frame but
/// the first; the logprobs ride along when the request asked for them
/// (`logprobs`, the alternatives per token). The completions that follow no
/// chunk are what a non-streaming request reads, as it reads the engine's.
/// Where an answer holds a status, the stream ends with it behind every
/// choice; a choice the engine left open sends its frames and no completion.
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
        /// Output tokens sent so far (the chunks' running `completion_tokens`).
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
        /// The status a failed call ends with, behind what it delivered.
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
                // Every frame of the choice went out: its completion, then
                // the next choice from its first frame.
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
                // A scoring answer: the score of each token id the request asked
                // for, in the request's order, on the completion. The engine
                // computes the row only for a request that asks for logprobs,
                // so one that does not is refused, as a wrong count is.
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

/// The load record the engine's `GetLoads` figures make: the queued
/// token-work on every load shape, as each servicer's pushed record has it.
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
        // What both reports carry beyond the core (the mock has no
        // memory, queue, speculative, LoRA or disaggregation sections).
        cache_hit_rate: Some(snapshot.cache_hit_rate),
        num_used_tokens: Some(snapshot.num_used_tokens),
        max_total_num_tokens: Some(snapshot.max_total_num_tokens),
        ..Default::default()
    }
}

/// The worker's pending prefill as the record carries it.
fn pending_u32(counter: &AtomicU64) -> u32 {
    u32::try_from(counter.load(Ordering::Relaxed)).unwrap_or(u32::MAX)
}

/// The engine's silence on its in-flight requests, as the Rust servicer's
/// record carries it (`EngineLoad.engine_silence_ms`).
fn silence_ms(engine: &Engine) -> Option<u32> {
    engine
        .output_silence()
        .map(|silence| u32::try_from(silence.as_millis()).unwrap_or(u32::MAX))
}

/// Match the Rust relay's thresholds for noisy engine measurements.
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

/// Rate noise is no change; a move of 5 % or 50 tokens per second is.
fn throughput_changed(last: f64, current: f64) -> bool {
    let delta = (last - current).abs();
    delta > 50.0 || delta > 0.05 * last.max(current)
}

/// How often the stream checks the record while no batch flows, the silence
/// after which a heartbeat goes out, and the heartbeat interval once the
/// engine has been idle for two of them: the Rust relay's figures.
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
            return load_changed(&last.record, &current.record);
        }
        // Canned values have no measurement noise. A configured NaN is
        // unchanged while it belongs to the same list.
        if last.record != current.record {
            return true;
        }
        if Arc::ptr_eq(&last.values, &current.values) {
            return false;
        }
        if last.values != current.values {
            return true;
        }
        // Compare a repeated POST's equal values only once.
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
        if matches!(
            self.wire,
            SchedulerWire::TokenSpeed | SchedulerWire::Vllm | SchedulerWire::Sglang
        ) {
            record.active_token_usage = fields.active_token_usage.flatten();
        }
        record.engine_reports_steps = Some(self.step_reports);
        if let RankState::Realistic(rank) = &self.state {
            record.engine_silence_ms = silence_ms(&rank.engine);
            record.prefill_pending_tokens = Some(pending_u32(&rank.prefill_pending));
        }
        record.dp_rank_count = Some(self.dp_rank_count);
        record.dp_rank_mask = match self.dp_rank_count {
            1..=63 => Some((1_u64 << self.dp_rank_count) - 1),
            64 => Some(u64::MAX),
            _ => None,
        };
        Some(LoadSample {
            record,
            values: fields.values.unwrap_or_else(|| Arc::clone(&self.values)),
        })
    }
}

/// Each rank has its own heartbeat, even when other ranks are busy.
struct RankClock {
    source: RankLoadSource,
    /// The sequence a heartbeat repeats. Older event subscribers need a batch first.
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
        // Keep the stream number and load_only flag out of the change check.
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
    // Sample one rank per batch so a mute between batches takes effect immediately.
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
            tokio::time::sleep_until(self.next_tick.into()).await;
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

/// An event stream keeps its heartbeat deadline across batches. A cursor can
/// name only one rank, so multi-rank subscriptions always start at zero.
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

/// A profile call's answer: the engines report a refused call as
/// `success: false` with the reason, not as a status.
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

    /// The next item of a health watch, within the test's patience.
    async fn next(watch: &mut tonic::Streaming<HealthCheckResponse>) -> ServingStatus {
        tokio::time::timeout(Duration::from_secs(5), watch.message())
            .await
            .expect("a watch item in time")
            .expect("watch item")
            .expect("a stream item")
            .status()
    }

    /// A recorded fetch that counts the bytes read off it.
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

        // Two chunks as a recorder keeps them, each behind its length, the
        // fingerprint on the last; `ends` is where each ends in the record.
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
        // The stream is made of a record nobody read: no chunk is decoded,
        // and none of the record is copied, before the first poll.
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
        // One whole chunk (two bytes of data behind its length), then one
        // whose length promises more than the record holds: what the store
        // refuses as it loads a record, handed to the stream all the same.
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

    /// A call counts under its method on the worker's scheduler service and
    /// on the standard health service, and under none elsewhere.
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

    /// A worker that asks for its API key serves a call that carries it as
    /// `authorization: Bearer KEY`, on the scheduler's service and on the
    /// standard health service alike, and refuses one with no key or another
    /// key `UNAUTHENTICATED`, in words that name no key.
    #[tokio::test]
    async fn a_worker_that_asks_for_its_key_serves_only_the_calls_that_carry_it() {
        const KEY: &str = "made-up-key";
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let overrides = overrides::fresh_for_port(addr.port());
        // A port an earlier test served keeps its counts, so this reads the change.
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

    /// A recorder forwards its calls unchecked, so one configured with a key
    /// does not start: its listener closes and no call reaches an upstream.
    #[tokio::test]
    async fn a_recorder_with_a_key_does_not_start() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut cfg = Config {
            grpc_api_key: Some(ApiKey("made-up-key".to_owned())),
            ..Config::default()
        };
        // A writable record file: the recorder would start but for the key.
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

    /// A watch has no end of its own, so the worker's stop ends it: the
    /// server's drain finishes with a watch open, and the watcher reads
    /// NOT_SERVING once more, then the stream's end.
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

    /// The standard health service answers as the scheduler's own
    /// `HealthCheck`: SERVING for the whole server and for the scheduler
    /// service, NOT_FOUND for another name, NOT_SERVING on both once the admin
    /// override flips, and `Watch` reports the flip.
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

        // One `Check` on a clone of the client, so `health` stays free to watch.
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

        // The override map is process-wide and keyed by port: put the entry
        // back on the way out (a failed assertion included), or a later test
        // that draws the same ephemeral port would start out not serving.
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

    /// An encode worker on the TokenSpeed wire reports health under the
    /// encoder service's name, as the engine servicer does in that role: the
    /// scheduler's name is unknown there, and the encoder's name is unknown
    /// on a worker without the role.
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

    /// The sockets the gRPC worker serves carry `TCP_NODELAY`, so a token
    /// frame is never held back for the acknowledgement of the frame before.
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
        }
    }

    fn done(tokens: u32) -> engine::GenEvent {
        engine::GenEvent::Done {
            finish_reason: "stop",
            prompt_tokens: 4,
            completion_tokens: tokens,
            cached_tokens: 0,
        }
    }

    fn chunk_ids(item: Option<Result<Frame, Status>>) -> Vec<u32> {
        match item.expect("an item").expect("ok") {
            Frame::Chunk(chunk) => chunk.token_ids,
            other @ Frame::Complete(_) => panic!("not a chunk: {other:?}"),
        }
    }

    /// A realistic scheduler of `ranks` ranks, as `serve_with_listener_until`
    /// builds one, with no listener behind it; the stop sender keeps the
    /// worker running.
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

    /// The engine the request was admitted on, from the process records.
    fn admitted_on(request_id: &str) -> String {
        engine::records_since(0, usize::MAX)
            .into_iter()
            .find(|record| record.request_id == request_id)
            .unwrap_or_else(|| panic!("{request_id} was admitted"))
            .worker
    }

    /// The admin fan-out's three RPCs on a canned worker, over the wire: the
    /// flush answers success, a profiling run ends with one trace file in the
    /// requested directory, a stop with no run in progress is `success:
    /// false`, and the admin operations count them.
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
        let files: Vec<_> = std::fs::read_dir(&traces)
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

    /// On a realistic worker the flush clears every rank's cache: the blocks
    /// a request stored are gone once the engines have run the reset pass.
    #[tokio::test]
    async fn a_flush_clears_every_rank_s_cache_on_a_realistic_worker() {
        let (service, _stop) = scheduler_with_ranks(2, 65_108);
        for (id, rank) in [("flush-r0", 0), ("flush-r1", 1)] {
            // A prompt of four blocks: a shorter one stores nothing to clear.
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

    /// A zero limit is a prefill-only request on the wire too: one complete
    /// frame, no output token, `length`, a zero completion count; not the
    /// worker's default length, which belongs to an omitted limit.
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

    /// A pinned request runs on its rank's engine; a pin past the worker's
    /// ranks is the caller's error, as the servicers answer it.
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

    /// `n` samples on the realistic branch: one engine request per choice,
    /// streamed one choice after another with its index on every frame,
    /// each cut by its own limit and each with its own output, the shape
    /// the scripted path has.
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

    /// An abort of an `n = 2` request ends both choices: the stream closes
    /// with each choice's `abort` completion and the engine holds nothing of
    /// the request afterwards.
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

    /// A later choice's prompt settles as pending prefill at the engine's
    /// first token for it, not when its turn to stream comes: with two
    /// choices on the default engine both are prefilled together, so by the
    /// time the first choice's own complete frame is read, no frame of the
    /// second read yet, the count is down; it stays down through the rest.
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
        // The first choice's two chunks and its complete: nothing of the second.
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

    /// A later choice whose prompt has settled stops waking the stream while
    /// an earlier choice is read: its events wait in its channel for its turn.
    /// Each engine pass gives every choice one token and the stream is read
    /// dry between passes: a pass wakes it twice for the choice being read
    /// (its engine event and its frame), and a later choice only in the first
    /// two passes (its first token, then once by the waker that the poll which
    /// settled it left).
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

    /// One `finish=error` cut on a non-streaming `n = 2` request ends the
    /// stream at the first choice's `error` complete and counts once: the
    /// second choice is never read, so it cannot run to a cut of its own.
    #[tokio::test]
    async fn the_first_cut_ends_a_fanned_out_request_before_the_next_choice_is_read() {
        let (service, _stop) = scheduler_with_ranks(1, 65_113);
        service.ranks[0].engine.fault_fail(Some(RequestFault {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: Some(1),
            finish_error: true,
            scope: FaultScope::Requests(1),
        }));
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

    /// An armed `finish=error` is counted as a cut when the prompt is
    /// admitted, so the prompt side's completion says `error` also where the
    /// engine ends the prompt another way: here an abort under a pause.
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
        engine.fault_fail(Some(RequestFault {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: Some(1),
            finish_error: true,
            scope: FaultScope::Requests(1),
        }));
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

    /// `--prefill-engine true`: a prefill worker's realistic engine prefills
    /// the prompt as a regular worker's, so a prompt sent again reads its
    /// blocks from the cache, the request records hold both prompts with
    /// their cached counts and the KV subscription carries the stored
    /// blocks, while each answer stays the prompt side's completion alone.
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

    /// Unpinned requests go to the rank holding the fewest of the worker's
    /// requests, the scan start rotating, so three in a row on an idle worker
    /// cover its three ranks; the counts come down when the streams end.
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

    /// An encode request's priced wait counts on the rank it was admitted
    /// on, so an unpinned request admitted meanwhile goes to the other rank
    /// even where the scan starts at the busy one.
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

    /// Every rank of the worker `--worker-kv-tokens` names reports the
    /// worker's own pool in `GetLoads`; a worker it does not name reports the
    /// fleet's.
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

    /// The worker `--worker-load-values` names states its list on every
    /// load path it has: each rank's `GetLoads` row on each wire and each
    /// rank's pushed record, on a records-only stream and ahead of the
    /// first batch of a stream of cache events. A rank named by itself
    /// states its own list, and a worker the flag does not name states none.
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

    /// A canned worker runs no engine: its one polled row holds requests
    /// and counts none of them, so it carries no resident figure where a
    /// rank that runs nothing carries zero.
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

    /// `GetLoads` lists one entry per rank, the request's `dp_rank` keeping
    /// one; `GetServerInfo` advertises the width.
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

    /// A worker whose load poll fails or is missing: a rank under the
    /// load-fail hook has no row in the answer, a poll the hook leaves with
    /// no row is answered with the hook's status (at 422 its code alone, no
    /// constraint report), and a cleared hook has the rank report again.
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
        service.ranks[1].engine.fault_load_fail(501);
        assert_eq!(
            ranks(poll(None).await.expect("rank 0 reports")),
            vec![0],
            "the rank under the hook has no row"
        );
        let refused = poll(Some(1)).await.expect_err("no row is left");
        assert_eq!(refused.code(), Code::Unimplemented);
        service.ranks[1].engine.fault_load_fail(422);
        let refused = poll(Some(1)).await.expect_err("no row is left");
        assert_eq!(refused.code(), Code::FailedPrecondition);
        assert!(!smg_grpc_client::is_constraint_failure(&refused));
        service.ranks[1].engine.fault_load_fail(0);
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

    /// One report on two wires: a rank's pushed record carries the resident
    /// figure where its wire's polled answer does, zero for an idle rank,
    /// and none on a wire whose engine reports none.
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

    /// A rank's pushed record carries the queued token-work on both load
    /// shapes, as the vLLM servicer's record does: zero for an idle rank,
    /// never unset.
    #[tokio::test]
    async fn a_load_record_carries_the_queued_token_work_on_both_shapes() {
        let mut source = load_source(Engine::spawn(engine::EngineParams::default()), 0);
        for like in [LoadsLike::Mock, LoadsLike::Vllm] {
            source.loads_like = like;
            let sample = source.sample(false).expect("unmuted");
            assert_eq!(sample.record.waiting_uncached_tokens, Some(0), "{like:?}");
        }
    }

    /// The cut hook ends a `loads_only` subscription as it ends the event
    /// streams, whichever rank's engine it cuts: `UNAVAILABLE`, then nothing.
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

    /// A `loads_only` subscription carries every rank's record and never an
    /// event: one batch per rank at once, then the rank whose record moved.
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

        // A request on rank 1 fills blocks the engine would publish as
        // events: this stream carries rank 1's moved record and no event.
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
        // Whatever comes next (rank 1's moved record, or the heartbeats) is
        // a record without events; rank 1's arrives within its heartbeat.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let batch = tokio::time::timeout_at(deadline, records.next())
                .await
                .expect("rank 1's record in time")
                .expect("an item")
                .expect("a batch");
            assert!(batch.events.is_empty(), "{batch:?}");
            assert!(batch.load.as_ref().is_some_and(|load| load.load_only));
            if batch.dp_rank == Some(1) {
                // The rank prefilled the request: its record carries the
                // measured prefill capacity, as the servicers' records do.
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

    /// `--grpc-kv-events false`: the engine keeps its prefix cache, so a
    /// prompt sent again reads its blocks from it, and the subscription to
    /// its KV events is refused as by an engine without the call, while the
    /// load records alone stay served.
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

    /// One subscription carries every rank's stream with one record state,
    /// as the relay's: the first record (before any batch) is rank 0's, a
    /// batch carries its own rank's record, and after it every rank's
    /// heartbeat keeps coming on the rank's own clock: the publishing rank's
    /// repeats its last sequence, a rank that sent no batch stays numbered 0.
    #[tokio::test]
    async fn one_subscription_carries_every_ranks_batches_with_their_ranks_records() {
        let (service, _stop) = scheduler_with_ranks(3, 65_104);
        let mut events = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest {
                start_sequence_number: 0,
                load_records_before_first_batch: true,
                loads_only: false,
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

        // A request on rank 2 long enough to fill blocks (the engine
        // publishes a batch per completed block): its batches name rank 2
        // and carry a record.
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
        let batch = loop {
            let batch = tokio::time::timeout(Duration::from_secs(5), events.next())
                .await
                .expect("rank 2's batch in time")
                .expect("an item")
                .expect("a batch");
            if !batch.events.is_empty() {
                break batch;
            }
        };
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
                // A later block of the request: rank 2's heartbeat is owed
                // its sequence from here.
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

    /// As the relays: a resume cursor names one rank's sequence, so a
    /// worker of several ranks refuses it (`OutOfRange`, on which the
    /// gateway resubscribes from zero) instead of resuming every rank at
    /// it and skipping the other ranks' earlier batches; a one-rank worker
    /// resumes at the cursor as before.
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

    /// As the Rust relay: a subscriber that asks for records before the
    /// stream's first batch gets a `load_only` one numbered 0 within a tick;
    /// one that does not waits for the first batch, whose sequence the
    /// heartbeats repeat from there.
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

    /// As the Rust relay: a stream that resumed at a cursor repeats the
    /// cursor in its `load_only` batches from its first tick, whether or not
    /// the subscriber asked for records before the first batch.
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

    /// A rank under the load-mute hook pushes no load record. Its batch of
    /// events goes out without one and counts as the rank's last: cleared,
    /// the rank's `load_only` batch repeats that sequence. A hook set
    /// between two batches of one look holds: the next batch is the next
    /// rank's.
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

    /// A stream dropped before the engine's first token for it (a caller
    /// gone during prefill) settles its share, whether it reads the engine
    /// itself or its relay drops with the request.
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
        // The three non-inverse cases (408 and 502 read back as 504 and 503,
        // 499 as 502) and a 4xx without its own code (read back as 400).
        assert_eq!(injected_status(408).code(), Code::DeadlineExceeded);
        assert_eq!(injected_status(502).code(), Code::Unavailable);
        assert_eq!(injected_status(418).code(), Code::InvalidArgument);
        // 422 is the engine's report that it could not continue the request
        // under its constraint, which the gateway reads back as its 422.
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

    /// The measured input capacity alone moves a record: appearing, expiring
    /// or moving by the relay's margin is a change worth a push, noise within
    /// the margin is not.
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

    /// The per-request line of a worker of several ranks carries the pin as
    /// an engine's servicer writes it, and the rank the request ran on.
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

    /// An `n` above the gateway's bound of 128 is refused as an invalid
    /// argument before the request reaches a rank or the fault hook: the
    /// armed fault is neither consumed nor answered.
    #[tokio::test]
    async fn an_n_above_the_gateways_bound_is_refused_before_the_fault_hook() {
        let (service, _stop) = scheduler_with_ranks(1, 65_114);
        service.ranks[0].engine.fault_fail(Some(RequestFault {
            status: 503,
            stall: Duration::ZERO,
            after_tokens: None,
            finish_error: false,
            scope: FaultScope::Requests(1),
        }));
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

    /// One rank whose engine runs one request at a time, prefix caching off:
    /// the shape under which the pending count has to cover a choice still
    /// queued behind the one that streams.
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

    /// Under serialized admission the second choice of an `n = 2` request is
    /// queued while the first streams; its prompt stays pending prefill
    /// after the first choice's first token (the liveness bound reads that
    /// count while the queued choice prefills) and settles when it streams.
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

    /// The mock's embedding of an input is deterministic from its ids: eight
    /// dimensions, the first eight ids each over 1024, zero past the input.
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

    /// A field that shapes an answer joins what a request asks where the
    /// request states it, under one name on the three wires: a request that
    /// states none keeps its key, and one that states them has another, the
    /// same on every wire.
    #[test]
    fn a_field_that_shapes_an_answer_joins_the_ask_where_it_is_stated() {
        use smg_grpc_client::{sglang_proto as sg, vllm_proto as vl};
        // One client request as a gateway states it on each wire, with the
        // fields that shape an answer left alone or all of them stated.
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

        // Each field alone is a key of its own.
        let mut keys: Vec<u64> = each
            .iter()
            .map(|shape| script::ask_fold(&on_tokenspeed(&|p| shape(p))))
            .collect();
        keys.push(alone[0]);
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), 9);
    }

    /// A batch of the vLLM wire that states two hashes asks two media items,
    /// as the TokenSpeed wire counts the same two, so the two requests share
    /// what they ask of media. A batch of one hash and a batch that states
    /// none count one, and a batch that states none holds its place among
    /// the others.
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

        // A batch that states no hash ahead of a hashed one and behind it:
        // two requests, two keys, each the list the TokenSpeed wire makes of
        // an item with no hash at that place.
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

    /// A recorded line states its completion count as the wire it was read
    /// off carried it: a worker of that wire reports it as it stands, were
    /// it the tokens of the last frame alone. The completion of the other
    /// two wires carries the total, so a worker of theirs never reports a
    /// count below the output's ids. A count above them (the engine took a
    /// matched stop token off) and the count of a hand-written line stand
    /// on every wire.
    #[tokio::test]
    async fn a_recorded_count_stands_on_its_wire_and_is_a_total_on_the_other_two() {
        // Three frames of one token each, and the count the completion states.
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
                // The tokens and the count of each frame, the completion last.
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

    /// Cuts that hold none of the output: on every wire the stream is a
    /// chunk of no ids for each cut, and the completion carries the output.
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

    /// A paused worker holds its scripted answer as its engine holds a
    /// queued request: nothing is sent while it is paused, and the whole
    /// answer once it is resumed.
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
}

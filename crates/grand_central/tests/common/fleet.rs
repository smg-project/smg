//! The end-to-end harness: a controller started on ephemeral loopback ports
//! in the case's own process, a fleet of mock engines beside it, and one
//! handle, [`Harness`], through which a case registers the fleet, feeds the
//! store and asks the service through the crate's reference client.
//! Included by path beside `common/engines.rs`, `common/net.rs` and
//! `common/pair.rs` (the including binary names them `engines`, `net` and
//! `pair`).
//!
//! Every fact the store holds of an engine came from that engine, through a
//! sink. Loads are the controller's own load monitor's: the harness writes
//! none. Health is the controller's own too: its prober moves a worker's
//! status, and the harness's dialer ([`probe`]) writes nothing. It asks
//! each engine its wire's health check once an interval and keeps how the
//! dial ended, for a case to read. KV events are the controller's own too:
//! its feed is the one writer of its worker host's KV tables, and a
//! listener ([`kv_events`]) holds one event stream an engine and keeps what
//! the stream said, for a case to read beside the tables. A dial is
//! bounded, so an engine that stops answering costs a turn that bound and
//! no more.
//!
//! An engine speaks the wire of its kind ([`Shape::runtime`]): the fleet's
//! first wire, or the one whose load report counts resident tokens. The
//! controller's load monitor polls each through that kind's own arm, the
//! prober asks each its own health check, and the subscriber speaks the
//! first wire alone.
//!
//! A fleet registers as an operator's does ([`Harness::register`]): an
//! engine of one rank is an add on the control listener, under the name the
//! harness states there. The call makes one rank, so a rank of a wider
//! engine is still the store's membership write. The rows a case reads
//! ([`Harness::pool`]) are the store's too: its workers' table, as the
//! controller's own writers left it, each row with the load monitor's
//! newest report of it. A case calls the handle alone, so a move of either
//! rewrites no case.

// The harness is itself included by path, so a plain `mod` line would look for
// this file in `tests/common/`.
#[path = "fleet/kv_events.rs"]
mod kv_events;

use std::{
    collections::HashMap,
    io::ErrorKind,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use mock_worker::{
    config::{Config as EngineConfig, SchedulerWire},
    engine::{EngineParams, LoadsLike, TimingModel},
};
use openai_protocol::worker::RuntimeType;
use parking_lot::Mutex;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{fingerprint, LoadRow, Role, SignalSource, WireModes, WorkerId},
    load::load_row,
    service::{
        client::Client,
        controller::{Config, Controller, Error, LeasePlace, Listener, Readiness, Scope, State},
        proto::{
            self, completed::Class, grand_central_client::GrandCentralClient,
            register_worker_request::Mode, worker_event::Event, Completed, Dispatched, LeaderInfo,
            Side, Welcome,
        },
        replication::{Entry, Event as Logged, Log, LogPositionLost},
    },
    stages::StageRegistry,
    store::{
        GatewayId, HealthPolicy, LeaseState, MemoryStore, Position, Registrant, Signals,
        WorkerFacts, WorkerRow, WorkerStatus,
    },
    tracking::LeaseId,
    worker_host::{KvTables, Members, Objects},
};
use smg_grpc_client::{tokenspeed_proto, vllm_proto, TokenSpeedSchedulerClient, VllmEngineClient};
use smg_worker::load::state::{LoadReceiver, LoadSnapshot};
use tokio::{
    io::{copy, sink},
    net::{TcpListener, TcpStream},
    sync::{oneshot, watch},
    task::JoinSet,
    time::MissedTickBehavior,
};
use tonic::{
    codegen::tokio_stream::StreamExt, metadata::AsciiMetadataValue, transport::Channel, Request,
};

use self::kv_events::Events;
use crate::{
    engines::{engine_config, eventually},
    net::loopback,
    pair,
};

/// The leader's address and the standby's of a pair: one host, two
/// addresses, so both listen on one replication port as replicas
/// configured alike do. Linux routes the second with no alias; another
/// host refuses its bind, and a case that binds it is ignored there.
const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));

/// How often the harness's dialer asks every engine: the check interval of
/// every registration.
pub const PROBE_INTERVAL: Duration = Duration::from_millis(500);

/// The bound on one dial of an engine, connect included: the timeout of
/// every registration.
pub const DIAL_TIMEOUT: Duration = Duration::from_secs(1);

/// How often the controller's load monitor polls an engine.
pub const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Room for a loaded host on top of a wait's own timing.
pub const ROOM: Duration = Duration::from_secs(30);

/// The metadata entry a caller states its name in.
const PRINCIPAL: &str = "x-smg-principal";

/// The name the harness states on the control listener.
const OPERATOR: &str = "fleet-operator";

/// The tokens a held request asks for: at the engines' decode step it
/// outlasts any case.
const HELD_TOKENS: u32 = 1 << 20;

/// The tokens a sent request asks for: a few, read to the stream's end.
const SENT_TOKENS: u32 = 4;

/// The name the harness's client states as its gateway id.
pub const GATEWAY: &str = "fleet-gateway";

/// One kind of engine in a fleet's table: a model, a role and its
/// data-parallel ranks.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub model: &'static str,
    pub role: Role,
    pub ranks: u16,
    /// The engine's kind, as its registration states it: the wire it speaks.
    pub runtime: RuntimeType,
}

/// One row of a pool as the store holds it, named by the engine that
/// registered it.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// The engine's index in the harness, in registration order.
    pub engine: usize,
    pub rank: u16,
    pub healthy: bool,
    /// The load monitor's newest report of the row, where it has one.
    pub load: Option<LoadRow>,
}

/// One status the store moved, whoever probed: the engine of the row, where
/// its status came from and where it went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moved {
    pub engine: usize,
    pub from: WorkerStatus,
    pub to: WorkerStatus,
}

/// An engine's death.
#[derive(Clone, Copy, Debug)]
pub struct Death {
    /// When the kill was asked: no socket of the engine had closed yet.
    pub at: Instant,
}

/// A mock engine on a runtime and a thread of its own. Its kill drops that
/// runtime, so every socket of the engine closes at once, as a dead
/// process's do.
struct Engine {
    endpoint: String,
    /// Its kind: the wire a request the harness holds on it is sent on.
    runtime: RuntimeType,
    /// Where its listener is bound.
    addr: SocketAddr,
    kill: Option<oneshot::Sender<()>>,
    /// Its sender drops when the engine's thread ends, the runtime gone: a
    /// wait on it is bounded, where a join of the thread is not.
    ended: Option<oneshot::Receiver<()>>,
    /// A connection of the harness's own, opened at the start and never
    /// written: it reads its end when the engine's sockets close.
    witness: Option<TcpStream>,
    /// Hangs the engine: its thread waits on the receiver it is sent, so
    /// nothing of the engine answers while its sockets stay open.
    hang: Option<oneshot::Sender<mpsc::Receiver<()>>>,
    /// Held while the engine hangs: its drop lets the thread go on to its
    /// end.
    release: Option<mpsc::Sender<()>>,
}

impl Engine {
    /// Kills the engine: its runtime is dropped, and the call returns once
    /// its thread has ended and the connection the harness held to it read
    /// its end, so every socket of the engine closed. A hung engine is let
    /// go first. `false` for an engine that is dead already.
    async fn die(&mut self) -> Result<bool, String> {
        let (Some(kill), Some(ended), Some(mut witness)) =
            (self.kill.take(), self.ended.take(), self.witness.take())
        else {
            return Ok(false);
        };
        self.hang = None;
        self.release = None;
        drop(kill);
        // The sender's drop is the thread's end: the wait ends on the error.
        let _ = bounded("a killed engine's thread ends", ROOM, ended).await?;
        // The proof of death is a socket of the harness's own: it reads to
        // its end once the engine's side closed. A reset is an end too.
        let _ = bounded(
            "a killed engine's sockets close",
            ROOM,
            copy(&mut witness, &mut sink()),
        )
        .await?;
        Ok(true)
    }
}

/// What the harness's dialer counts.
#[derive(Default)]
struct Turns {
    begun: AtomicU64,
    /// What each dial heard, in the order dialed.
    dialed: Mutex<Vec<Dialed>>,
}

/// How one dial of an engine ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialEnd {
    /// The engine's wire answered: healthy or not.
    Answered(bool),
    /// The dial failed inside its bound: a refused connection, a broken
    /// one.
    Failed,
    /// Nothing came within [`DIAL_TIMEOUT`]: the bound ended the dial.
    TimedOut,
}

impl DialEnd {
    /// Whether the engine answered healthy.
    fn healthy(self) -> bool {
        self == Self::Answered(true)
    }
}

/// One dial of an engine: the turn that dialed it and how it ended.
#[derive(Clone, Copy, Debug)]
struct Dialed {
    engine: usize,
    turn: u64,
    end: DialEnd,
}

/// An engine as the harness's dialer dials it: its address and the rows its
/// one answer speaks for.
#[derive(Clone)]
struct Probed {
    engine: usize,
    runtime: RuntimeType,
    endpoint: String,
    ids: Vec<WorkerId>,
}

/// A controller in the binary's default shape, served on ephemeral loopback
/// ports in the case's own process. Its gateway listener takes a gateway's
/// name as told: the reference client states its own on every call. Its
/// control listener takes an operator's the same way.
pub struct Replica {
    gateway: SocketAddr,
    control: SocketAddr,
    replication: SocketAddr,
    store: Arc<MemoryStore>,
    /// The controller's KV tables: the index its feed writes, its cursors
    /// and its resync counts.
    tables: Arc<KvTables>,
    /// The holder of the controller's worker objects: what a membership
    /// write of the harness's own goes through.
    workers: Arc<Objects<Members>>,
    /// The channel of the controller's load monitor: what a decision is
    /// given of its workers' load.
    loads: LoadReceiver,
    readiness: Readiness,
    stop: Option<oneshot::Sender<()>>,
    serve: JoinSet<Result<(), Error>>,
}

/// The one handle a case holds: register, feed, ask.
pub struct Harness {
    replica: Replica,
    store: Arc<MemoryStore>,
    tables: Arc<KvTables>,
    client: Client,
    operator: GrandCentralClient<Channel>,
    engines: Vec<Engine>,
    members: HashMap<WorkerId, (usize, u16)>,
    probed: Arc<Mutex<Vec<Probed>>>,
    turns: Arc<Turns>,
    events: Arc<Events>,
    /// Whether the feeds run: an engine registered after their start gets
    /// its subscriber at its registration.
    feeding: bool,
    /// What the next one-rank engines' registrations state for a request's
    /// hard demands ([`Self::states`]).
    stating: Option<proto::DemandFacts>,
    /// Whether the next one-rank engines' registrations state that their
    /// workers take images ([`Self::sees`]).
    seeing: Option<bool>,
    held: Vec<Box<dyn std::any::Any>>,
    /// The requests sent so far: the next one's lease id.
    sent: u64,
    /// The spec generations applied so far.
    generation: u64,
    stop_feeds: watch::Sender<bool>,
    feeds: JoinSet<()>,
    /// Whether the controller the harness asks elects over a lease file: a
    /// leader that elects can stop leading for a moment.
    elects: bool,
}

/// Waits for `check` under the bound named `name`; the error names the
/// bound that ran out. Returns how long the wait took.
pub async fn within(
    name: &str,
    bound: Duration,
    check: impl FnMut() -> bool,
) -> Result<Duration, String> {
    let started = Instant::now();
    if eventually(bound, check).await {
        Ok(started.elapsed())
    } else {
        Err(format!("{name}: not within {bound:?}"))
    }
}

/// `step` under the bound named `name`; the error names the bound that ran
/// out.
async fn bounded<T>(
    name: &str,
    bound: Duration,
    step: impl std::future::Future<Output = T>,
) -> Result<T, String> {
    tokio::time::timeout(bound, step)
        .await
        .map_err(|_| format!("{name}: not within {bound:?}"))
}

fn millis(duration: Duration) -> u32 {
    u32::try_from(duration.as_millis()).unwrap_or(u32::MAX)
}

/// The health policy every registration states: one probe turn moves a
/// rank between ready and unhealthy, at the harness's dialer's interval and
/// under its dial bound. The controller's prober counts both in whole
/// seconds: it asks an engine once a second.
fn health_policy() -> HealthPolicy {
    HealthPolicy {
        failure_threshold: 1,
        success_threshold: 1,
        check_interval_ms: millis(PROBE_INTERVAL),
        timeout_ms: millis(DIAL_TIMEOUT),
        probes: true,
    }
}

/// The policy in the contract's form, for an operator's add.
fn wire_health(policy: HealthPolicy) -> proto::HealthPolicy {
    let mut health_policy = proto::HealthPolicy::default();
    health_policy.failure_threshold = policy.failure_threshold;
    health_policy.success_threshold = policy.success_threshold;
    health_policy.check_interval_ms = policy.check_interval_ms;
    health_policy.timeout_ms = policy.timeout_ms;
    health_policy.disabled = !policy.probes;
    health_policy
}

/// `role` as the contract names it.
fn wire_role(role: Role) -> proto::Role {
    match role {
        Role::Single => proto::Role::Single,
        Role::Prefill => proto::Role::Prefill,
        Role::Decode => proto::Role::Decode,
        Role::Encode => proto::Role::Encode,
    }
}

/// A fleet engine's parameters: a decode step of 10 ms whatever the batch,
/// so a held request stays in the running set for as long as it is held.
fn engine_params() -> EngineParams {
    EngineParams {
        timing: TimingModel::Linear {
            prefill_tps: 8000.0,
            decode_base_ms: 10.0,
            decode_per_req_ms: 0.0,
        },
        ..EngineParams::default()
    }
}

/// The mock engine's configuration at `port` for an engine of kind
/// `runtime`: the fleet's first wire, or the wire whose load report counts
/// resident tokens, served with its report in full.
fn wire_config(runtime: RuntimeType, port: u16, ranks: u16) -> EngineConfig {
    let config = engine_config(port, ranks);
    if counts_resident(runtime) {
        EngineConfig {
            grpc_wire: SchedulerWire::TokenSpeed,
            loads_like: LoadsLike::Mock,
            ..config
        }
    } else {
        config
    }
}

/// Whether an engine of kind `runtime` speaks the wire whose load report
/// counts resident tokens. The harness's listener speaks the first wire
/// alone: an engine of this kind states no events signal, and none of its
/// streams is opened.
fn counts_resident(runtime: RuntimeType) -> bool {
    runtime == RuntimeType::TokenSpeed
}

/// One mock engine of kind `kind` with `ranks` ranks, served on a runtime of this thread
/// until `killed` resolves; the runtime is dropped at the return, and every
/// task of the engine with it. `bound` takes the listener's address. A
/// receiver sent on `hung` stops the thread on it: nothing of the engine
/// answers and its sockets stay open, until that receiver's sender drops.
fn serve_engine(
    ranks: u16,
    kind: RuntimeType,
    bound: oneshot::Sender<Result<SocketAddr, String>>,
    killed: oneshot::Receiver<()>,
    hung: oneshot::Receiver<mpsc::Receiver<()>>,
) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = bound.send(Err(error.to_string()));
            return;
        }
    };
    runtime.block_on(async move {
        let listener = match TcpListener::bind(loopback()).await {
            Ok(listener) => listener,
            Err(error) => {
                let _ = bound.send(Err(error.to_string()));
                return;
            }
        };
        let addr = match listener.local_addr() {
            Ok(addr) => addr,
            Err(error) => {
                let _ = bound.send(Err(error.to_string()));
                return;
            }
        };
        // A port handed out again keeps a finished engine's overrides.
        mock_worker::overrides::fresh_for_port(addr.port());
        let config = Arc::new(EngineConfig {
            engine: engine_params(),
            ..wire_config(kind, addr.port(), ranks)
        });
        if bound.send(Ok(addr)).is_err() {
            return;
        }
        // Held outside the select: a branch's future is dropped before its
        // arm runs, and this one owns the listener, which a hang keeps.
        let mut serving = std::pin::pin!(mock_worker::grpc::serve_with_listener_until(
            config,
            listener,
            std::future::pending(),
        ));
        tokio::select! {
            () = &mut serving => {}
            _ = killed => {}
            Ok(release) = hung => {
                // The thread stops here, and the runtime with it; the
                // serving future, the listener in it, is still held.
                let _ = release.recv();
            }
        }
    });
}

/// Starts one mock engine of kind `runtime` with `ranks` ranks on a runtime and a thread of
/// its own.
async fn start_engine(ranks: u16, runtime: RuntimeType) -> Result<Engine, String> {
    let (bound, address) = oneshot::channel::<Result<SocketAddr, String>>();
    let (kill, killed) = oneshot::channel::<()>();
    let (ending, ended) = oneshot::channel::<()>();
    let (hang, hung) = oneshot::channel::<mpsc::Receiver<()>>();
    thread::Builder::new()
        .name("mock-engine".to_owned())
        .spawn(move || {
            serve_engine(ranks, runtime, bound, killed, hung);
            drop(ending);
        })
        .map_err(|error| error.to_string())?;
    let addr = bounded("an engine's listener is bound", ROOM, address)
        .await?
        .map_err(|_| "an engine's thread ended before its listener was bound".to_owned())??;
    let witness = bounded(
        "an engine accepts a connection",
        ROOM,
        TcpStream::connect(addr),
    )
    .await?
    .map_err(|error| error.to_string())?;
    Ok(Engine {
        endpoint: format!("http://{addr}"),
        runtime,
        addr,
        kill: Some(kill),
        ended: Some(ended),
        witness: Some(witness),
        hang: Some(hang),
        release: None,
    })
}

/// One rank written through the controller's holder, as a registration
/// call writes one, pending: a rank of a wider engine under a controller.
fn written(replica: &Replica, endpoint: &str, shape: &Shape, rank: u16) -> Option<WorkerId> {
    let stated = WorkerFacts {
        key: format!("{endpoint}@{rank}"),
        engine: endpoint.to_owned(),
        incarnation: 1,
        role: shape.role,
        wire_modes: WireModes::GRPC,
        engine_kind: shape.runtime.as_str().to_owned(),
        models: vec![shape.model.to_owned()],
        dp_rank: rank,
        dp_size: shape.ranks,
        signals: Signals {
            events: !counts_resident(shape.runtime),
            ..Signals::default()
        },
        health: health_policy(),
        ..WorkerFacts::default()
    };
    replica.write(stated)
}

/// Sends one short request named `id` to the engine at `endpoint` on the
/// fleet's first wire and reads it to its end, the whole under `bound`:
/// the class the transport read (a stream read to its end, a connection
/// refused or the bound run out) and the frames read.
///
/// The bound is the caller's, by what it waits for. An engine that answers
/// is waited for under [`ROOM`]: on a loaded host its answer can take
/// longer than one dial may ([`DIAL_TIMEOUT`]), and the wait ends at the
/// answer all the same. Only an engine that answers nothing is waited out,
/// and its caller states the short bound.
async fn sent(endpoint: &str, id: String, bound: Duration) -> (Class, u32) {
    let request = vllm_proto::GenerateRequest {
        request_id: id,
        input: Some(vllm_proto::generate_request::Input::Tokenized(
            vllm_proto::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1; 8],
            },
        )),
        sampling_params: Some(vllm_proto::SamplingParams {
            max_tokens: Some(SENT_TOKENS),
            ..Default::default()
        }),
        stream: true,
        ..Default::default()
    };
    let asked = tokio::time::timeout(bound, async {
        let Ok(client) = VllmEngineClient::connect(endpoint).await else {
            return (Class::ConnectFailed, 0);
        };
        let Ok(mut stream) = client.generate(request).await else {
            return (Class::ServerError, 0);
        };
        let mut frames = 0;
        loop {
            match stream.next().await {
                Some(Ok(_)) => frames += 1,
                Some(Err(_)) => return (Class::ServerError, frames),
                None => return (Class::Ok, frames),
            }
        }
    })
    .await;
    asked.unwrap_or((Class::Timeout, 0))
}

/// An engine's client on the wire its kind speaks.
#[derive(Clone)]
enum EngineClient {
    First(VllmEngineClient),
    Counting(TokenSpeedSchedulerClient),
}

impl EngineClient {
    /// Dials an engine of kind `runtime`.
    async fn connect(runtime: RuntimeType, endpoint: &str) -> Option<Self> {
        if counts_resident(runtime) {
            let client = TokenSpeedSchedulerClient::connect(endpoint).await.ok()?;
            Some(Self::Counting(client))
        } else {
            let client = VllmEngineClient::connect(endpoint).await.ok()?;
            Some(Self::First(client))
        }
    }

    /// The wire's health answer, when one came.
    async fn healthy(&self) -> Option<bool> {
        match self {
            Self::First(client) => Some(client.health_check().await.ok()?.healthy),
            Self::Counting(client) => Some(client.health_check().await.ok()?.healthy),
        }
    }
}

/// How one dial of an engine ended: its wire's health answer, a failure,
/// or nothing within [`DIAL_TIMEOUT`]. The connection is kept across turns
/// and dropped when no answer came, so the next turn dials anew.
async fn dial(
    clients: &mut HashMap<String, EngineClient>,
    runtime: RuntimeType,
    endpoint: &str,
) -> DialEnd {
    let kept = clients.get(endpoint).cloned();
    let asked = tokio::time::timeout(DIAL_TIMEOUT, async {
        let client = match kept {
            Some(client) => client,
            None => EngineClient::connect(runtime, endpoint).await?,
        };
        let healthy = client.healthy().await?;
        Some((client, healthy))
    })
    .await;
    match asked {
        Ok(Some((client, healthy))) => {
            clients.insert(endpoint.to_owned(), client);
            DialEnd::Answered(healthy)
        }
        Ok(None) => {
            clients.remove(endpoint);
            DialEnd::Failed
        }
        Err(_) => {
            clients.remove(endpoint);
            DialEnd::TimedOut
        }
    }
}

/// The harness's dialer: every [`PROBE_INTERVAL`] one turn asks each engine
/// once and keeps how the dial ended. It writes nothing: the controller
/// under test probes its own workers.
async fn probe(
    probed: Arc<Mutex<Vec<Probed>>>,
    turns: Arc<Turns>,
    mut stop: watch::Receiver<bool>,
) {
    let mut clients = HashMap::new();
    let mut tick = tokio::time::interval(PROBE_INTERVAL);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = tick.tick() => {}
            _ = stop.wait_for(|stop| *stop) => return,
        }
        let turn = turns.begun.fetch_add(1, Ordering::SeqCst) + 1;
        let engines = probed.lock().clone();
        for Probed {
            engine,
            runtime,
            endpoint,
            ..
        } in engines
        {
            let end = dial(&mut clients, runtime, &endpoint).await;
            turns.dialed.lock().push(Dialed { engine, turn, end });
        }
    }
}

impl Replica {
    /// Binds and serves a controller named `id`. Replicas given one `lease`
    /// file elect over it; with none the controller leads itself.
    pub async fn start(id: &str, lease: Option<&Path>) -> Result<Self, String> {
        Self::start_over(id, lease, StageRegistry::builtin(), None).await
    }

    /// As [`Replica::start`], over the stages `catalog` holds, a host's own
    /// among them. With `spec` the controller takes its policy document
    /// from that file and applies it itself, as a host's own build does: a
    /// document names a host's stage where the controller bound over that
    /// catalog validates it, and nowhere else.
    pub async fn start_over(
        id: &str,
        lease: Option<&Path>,
        catalog: StageRegistry,
        spec: Option<&Path>,
    ) -> Result<Self, String> {
        Self::serve(id, lease, loopback().ip(), 0, false, (Some(catalog), spec)).await
    }

    /// As [`Replica::start`], with every listener on `ip` and the
    /// replication listener at `port`. Replicas of one lease listen on one
    /// replication port, each at an address of its own, as replicas
    /// configured alike do: the one that follows finds its leader's stream
    /// there, and the leader takes its name as told. `0` takes a number of
    /// the pairs' own ([`pair::ports`]), the next one free on `ip` and, at
    /// the leader's address, on the standby's too ([`pair::free`]): a bind
    /// of port `0` is handed none of them, so the number stays free on the
    /// address a standby binds it at.
    pub async fn start_at(
        id: &str,
        lease: Option<&Path>,
        ip: IpAddr,
        port: u16,
    ) -> Result<Self, String> {
        Self::serve(id, lease, ip, port, true, (None, None)).await
    }

    /// Binds and serves the controller over the stages `catalog` holds,
    /// the stock build's where it names none, and on the `spec` file where
    /// one is given; with `standbys` its replication listener takes a
    /// standby's name as told.
    async fn serve(
        id: &str,
        lease: Option<&Path>,
        ip: IpAddr,
        port: u16,
        standbys: bool,
        (catalog, spec): (Option<StageRegistry>, Option<&Path>),
    ) -> Result<Self, String> {
        let listener = |name: &str, scopes: &[Scope], port: u16| {
            Listener::of(
                name.to_owned(),
                SocketAddr::new(ip, port),
                scopes.to_vec(),
                None,
            )
        };
        let config = |port: u16| {
            let mut configuration = Config::of(
                id.to_owned(),
                vec![
                    listener("gateway", &[Scope::Gateway], 0),
                    listener("control", &[Scope::Control], 0),
                    listener("replication", &[Scope::Replication], port),
                ],
                SocketAddr::new(ip, 0),
            );
            configuration.shutdown_settle = Duration::ZERO;
            configuration.shutdown_grace = Duration::from_secs(5);
            configuration.load_poll_interval = POLL_INTERVAL;
            configuration.election.lease = lease.map_or(LeasePlace::Process, |file| {
                LeasePlace::File(file.to_owned())
            });
            configuration
        };
        // A pair's first replica draws its replication port from the pairs'
        // own numbers and takes the next one free on its address. A bind
        // takes its catalog: the stock build's is made again for each
        // number, and a host's own is bound once, at the port its start
        // names.
        let drawn = standbys && port == 0 && catalog.is_none();
        let mut numbers = pair::ports(ip);
        let mut host = catalog;
        let mut controller = loop {
            let port = if drawn {
                numbers
                    .next()
                    .ok_or("no port among the pairs' own is free")?
            } else {
                port
            };
            let catalog = host.take().unwrap_or_else(StageRegistry::builtin);
            let bound = bounded(
                "the controller binds its listeners",
                ROOM,
                Controller::bind_with(config(port), catalog),
            )
            .await?;
            match bound {
                // In use on this address: the next number.
                Err(Error::Bind { source, .. })
                    if drawn && source.kind() == ErrorKind::AddrInUse => {}
                // Held on the standby's address by a standby that outlived
                // its leader: the next number, and this bind is let go.
                Ok(_)
                    if drawn
                        && ip == LEADER
                        && !pair::free(STANDBY, port).map_err(|error| error.to_string())? => {}
                bound => break bound.map_err(|error| error.to_string())?,
            }
        };
        controller
            .identity_as_told("gateway")
            .map_err(|error| error.to_string())?;
        // The registration calls open to a caller with a principal.
        controller
            .identity_as_told("control")
            .map_err(|error| error.to_string())?;
        // A standby states its name on its stream, as a gateway does.
        if standbys {
            controller
                .identity_as_told("replication")
                .map_err(|error| error.to_string())?;
        }
        if let Some(spec) = spec {
            bounded(
                "the controller takes its spec file",
                ROOM,
                controller.spec_file(spec),
            )
            .await?
            .map_err(|error| error.to_string())?;
        }
        let addresses = controller.addresses();
        let gateway = addresses
            .of(Scope::Gateway)
            .ok_or("the controller has no gateway listener")?;
        let control = addresses
            .of(Scope::Control)
            .ok_or("the controller has no control listener")?;
        let replication = addresses
            .of(Scope::Replication)
            .ok_or("the controller has no replication listener")?;
        let (store, workers) = (controller.store(), controller.workers());
        let tables = controller.kv_tables();
        let loads = controller.loads();
        let readiness = controller.readiness();
        let (stop, stopped) = oneshot::channel::<()>();
        let mut serve = JoinSet::new();
        serve.spawn(async move {
            controller
                .serve(async move {
                    let _ = stopped.await;
                })
                .await
        });
        Ok(Self {
            gateway,
            control,
            replication,
            store,
            tables,
            workers,
            loads,
            readiness,
            stop: Some(stop),
            serve,
        })
    }

    /// Waits, under a bound, until the controller leads or follows. A serve
    /// that ended first fails the wait with the serve's own end.
    pub async fn reaches(&mut self, state: State) -> Result<(), String> {
        let name = if state == State::Leader {
            "the controller leads"
        } else {
            "the controller follows"
        };
        let reached = bounded(name, ROOM, self.readiness.wait_for(state)).await?;
        if reached == Some(state) {
            return Ok(());
        }
        let ended = self.ended().await;
        Err(format!(
            "the controller ended as {reached:?} before it was {state:?}: {ended}"
        ))
    }

    /// How the serve ended, read under a bound: a serve that ends before
    /// its stop is asked holds the reason in its own result.
    async fn ended(&mut self) -> String {
        match bounded("the serve ends", ROOM, self.serve.join_next()).await {
            Ok(Some(Ok(Ok(())))) => "the serve ended clean".to_owned(),
            Ok(Some(Ok(Err(error)))) => format!("the serve ended with: {error}"),
            Ok(Some(Err(error))) => format!("the serve's task ended with: {error}"),
            Ok(None) => "the serve's task is gone".to_owned(),
            Err(bound) => bound,
        }
    }

    /// The gateway listener's address.
    pub fn gateway(&self) -> SocketAddr {
        self.gateway
    }

    /// The port of the replication listener. A pair's standby is started
    /// on the same port, at an address of its own.
    fn replication_port(&self) -> u16 {
        self.replication.port()
    }

    /// What a harness keeps of the controller it asks: the controller's
    /// store, which the harness applies a document to and reads the leases
    /// of, and its KV tables, which a case reads beside what an engine's
    /// stream said. A harness takes the two at once, at its start and at a
    /// hand-over: one of them from another controller is a fault no case
    /// would name.
    fn handles(&self) -> (Arc<MemoryStore>, Arc<KvTables>) {
        (Arc::clone(&self.store), Arc::clone(&self.tables))
    }

    /// The rows of the controller's first copy, by registration key: what
    /// its worker objects state, each in the status its own store was
    /// told.
    fn rows(&self) -> Vec<WorkerRow> {
        self.workers.checkpoint(&self.store).rows
    }

    /// The row the holder keeps under `id`, as its object states it.
    fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        self.workers.read_row(id)
    }

    /// Writes `stated` through the controller's holder, as a registration
    /// call writes a row: the row's id, or none where the store took no
    /// write.
    fn write(&self, stated: WorkerFacts) -> Option<WorkerId> {
        let written = self
            .workers
            .upsert(&self.store, stated, Registrant::Control)?;
        Some(written.id())
    }

    /// The load monitor's newest snapshot: the one the controller hands a
    /// decision whose document reads loads. A call reads one snapshot and
    /// holds the monitor's channel no longer than the read.
    fn loads(&self) -> Arc<LoadSnapshot> {
        Arc::clone(&self.loads.borrow())
    }

    /// Where the controller's membership log stands.
    fn log_head(&self) -> Position {
        self.readiness.log_head()
    }

    /// The entries of the controller's membership log after `at`, oldest
    /// first, into `batch`: one batch at most, so a caller reads on from
    /// the last entry it took until a read finds nothing.
    fn log_after(&self, at: Position, batch: &mut Vec<Entry>) -> Result<(), LogPositionLost> {
        self.readiness.log_after(at, Log::BATCH, batch)
    }

    /// Stops the serve under a bound; it must end clean. A serve that
    /// ended before its stop fails with its own end.
    pub async fn stop(mut self) -> Result<(), String> {
        let stop = self.stop.take().ok_or("the serve was stopped already")?;
        if stop.send(()).is_err() {
            let ended = self.ended().await;
            return Err(format!("the serve ended before its stop: {ended}"));
        }
        bounded("the serve ends", ROOM, self.serve.join_next())
            .await?
            .ok_or("the serve's task is gone")?
            .map_err(|error| error.to_string())?
            .map_err(|error| error.to_string())
    }
}

impl Harness {
    /// Starts a lone controller, waits until it leads and connects the
    /// reference client to its gateway listener and the generated client to
    /// its control listener, which takes the name its caller states.
    pub async fn start() -> Result<Self, String> {
        let replica = Replica::start("fleet-controller", None).await?;
        Self::around(replica).await
    }

    /// Starts a lone controller of a host's own build: over the stages
    /// `catalog` holds and on the policy document at `spec`, which the
    /// controller reads and applies itself. The case applies no generation
    /// in its own process beside it.
    #[cfg(feature = "wasm")]
    pub async fn start_hosting(catalog: StageRegistry, spec: &Path) -> Result<Self, String> {
        let replica = Replica::start_over("fleet-controller", None, catalog, Some(spec)).await?;
        Self::around(replica).await
    }

    /// The harness around a controller once it leads: the reference client
    /// at its gateway listener and the generated client at its control
    /// listener.
    async fn around(mut replica: Replica) -> Result<Self, String> {
        replica.reaches(State::Leader).await?;
        let (client, operator) = Self::clients(&replica).await?;
        let (stop_feeds, _) = watch::channel(false);
        let (store, tables) = replica.handles();
        Ok(Self {
            store,
            tables,
            replica,
            client,
            operator,
            engines: Vec::new(),
            members: HashMap::new(),
            probed: Arc::default(),
            turns: Arc::default(),
            events: Arc::default(),
            feeding: false,
            stating: None,
            seeing: None,
            held: Vec::new(),
            sent: 0,
            generation: 0,
            stop_feeds,
            feeds: JoinSet::new(),
            elects: false,
        })
    }

    /// Starts two controllers over the lease file `lease`, each at an
    /// address of its own on one replication port, waits until the first
    /// leads and the second follows, and returns the harness around the
    /// leader with its standby.
    pub async fn start_pair(lease: &Path) -> Result<(Self, Replica), String> {
        let mut leader = Replica::start_at("fleet-leader", Some(lease), LEADER, 0).await?;
        leader.reaches(State::Leader).await?;
        let port = leader.replication_port();
        let mut standby = Replica::start_at("fleet-standby", Some(lease), STANDBY, port).await?;
        standby.reaches(State::Follower).await?;
        let mut harness = Self::around(leader).await?;
        harness.elects = true;
        Ok((harness, standby))
    }

    /// The reference client at `replica`'s gateway listener and the
    /// generated client at its control listener.
    async fn clients(replica: &Replica) -> Result<(Client, GrandCentralClient<Channel>), String> {
        let gateway = replica.gateway();
        let client = bounded(
            "the client connects to the gateway listener",
            ROOM,
            Client::connect(&format!("http://{gateway}"), GATEWAY),
        )
        .await?
        .map_err(|error| error.to_string())?;
        let operator = bounded(
            "the operator connects to the control listener",
            ROOM,
            GrandCentralClient::connect(format!("http://{}", replica.control)),
        )
        .await?
        .map_err(|error| error.to_string())?;
        Ok((client, operator))
    }

    /// How many of the fleet's ranks `standby` holds ready in a first copy:
    /// the rows its worker objects state, each in the status its own store
    /// was told. It is what a controller that follows has of its leader's
    /// log. A row no registration made is an error, and so is a load
    /// report: a leader sends a standby none, and a standby polls nobody.
    pub fn followed(&self, standby: &Replica) -> Result<usize, String> {
        let rows = standby.rows();
        let reports = standby.loads();
        let mut held = 0;
        for row in &rows {
            if reports.report(&row.facts.key).is_some() {
                return Err(format!("the standby holds a load report: {:?}", row.id));
            }
            if !self.members.contains_key(&row.id) {
                return Err(format!(
                    "the standby holds a row no registration made: {:?}",
                    row.id
                ));
            }
            if row.status == WorkerStatus::Ready {
                held += 1;
            }
        }
        Ok(held)
    }

    /// Stops the controller the harness asks, the planned stop that
    /// releases the lease, and turns the harness to `standby` once it
    /// leads: the two clients connect to its listeners, and the store and
    /// the KV tables read from here on are its own. The registrations
    /// stand, since a standby holds its leader's rows under their ids. The
    /// promoted controller probes its rows from its take on.
    pub async fn hand_over(&mut self, standby: Replica) -> Result<(), String> {
        let stopped = std::mem::replace(&mut self.replica, standby);
        // Taken with the replica, ahead of the first wait: a hand-over that
        // ends at one of its waits leaves the harness no controller's store
        // or tables beside another's replica.
        (self.store, self.tables) = self.replica.handles();
        stopped.stop().await?;
        self.replica.reaches(State::Leader).await?;
        let (client, operator) = Self::clients(&self.replica).await?;
        self.client = client;
        self.operator = operator;
        Ok(())
    }

    /// Whether the controller the harness asks elects over a lease file.
    pub const fn elects(&self) -> bool {
        self.elects
    }

    /// Opens the harness's session again at the controller it asks, as a
    /// gateway does whose session that controller ended. The dial is tried
    /// until the controller welcomes it, inside the room.
    pub async fn redial(&mut self) -> Result<(), String> {
        let gateway = format!("http://{}", self.replica.gateway());
        let asked = Instant::now();
        loop {
            match Client::connect(&gateway, GATEWAY).await {
                Ok(client) => {
                    self.client = client;
                    return Ok(());
                }
                Err(_) if asked.elapsed() < ROOM => {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
                Err(refused) => return Err(format!("no session opens inside the room: {refused}")),
            }
        }
    }

    /// Ask: who leads, as the reference client hears it on the gateway
    /// listener.
    pub async fn leader(&mut self) -> Result<LeaderInfo, String> {
        bounded("the leader call answers", ROOM, self.client.leader())
            .await?
            .map_err(|error| error.to_string())
    }

    /// The welcome that answered the harness's client.
    pub fn welcome(&self) -> &Welcome {
        self.client.welcome()
    }

    /// The term floor the harness's client holds.
    pub fn term_floor(&self) -> u64 {
        self.client.term_floor()
    }

    /// The gateway listener's address.
    pub fn gateway(&self) -> SocketAddr {
        self.replica.gateway()
    }

    /// What the one-rank engines registered from now on state for a
    /// request's hard demands: the block of their add on the control
    /// listener, or none.
    pub fn states(&mut self, stated: Option<proto::DemandFacts>) {
        self.stating = stated;
    }

    /// Whether the one-rank engines registered from now on state that their
    /// workers take images: the bit of their add on the control listener,
    /// or none.
    pub fn sees(&mut self, vision: Option<bool>) {
        self.seeing = vision;
    }

    /// Applies the preset named `preset` as the store's next generation,
    /// in the case's process: no call of the controller applies a spec yet.
    pub fn apply(&mut self, preset: &str) -> Result<(), String> {
        let document = PolicySpec::preset(preset).map_err(|error| error.to_string())?;
        self.apply_document(document)
    }

    /// Applies `document` as the store's next generation, in the case's
    /// process: a form of a preset that the catalog spells under no name.
    pub fn apply_document(&mut self, mut document: PolicySpec) -> Result<(), String> {
        self.generation += 1;
        document.generation = self.generation;
        let spec = AppliedSpec::validate(&document).map_err(|error| error.to_string())?;
        self.store.apply(spec).map_err(|error| error.to_string())
    }

    /// The engine and the rank of the row a decision names by `id`, where
    /// it names a row of the fleet.
    pub fn named(&self, id: u64) -> Option<(usize, u16)> {
        self.members.get(&WorkerId(id)).copied()
    }

    /// Register: starts one mock engine per shape and registers each of its
    /// ranks, pending: only a probe's verdict makes a rank ready. The check
    /// interval and the timeout are the harness's dialer's own, and both
    /// thresholds are one, so one probe turn moves a rank between ready and
    /// not ready; the prober steps a rank that stays not ready on to failed
    /// three failures later. Returns the engines' indexes, in the shapes'
    /// order.
    pub async fn register(&mut self, shapes: &[Shape]) -> Result<Vec<usize>, String> {
        let mut started = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let running = start_engine(shape.ranks, shape.runtime).await?;
            let endpoint = running.endpoint.clone();
            let engine = self.engines.len();
            let mut ids = Vec::with_capacity(usize::from(shape.ranks));
            for rank in 0..shape.ranks {
                let id = self.member(&endpoint, shape, rank).await?;
                // The registration is in force at its answer: a decision
                // asked right behind it reads the row.
                self.members.insert(id, (engine, rank));
                ids.push(id);
            }
            let probed = Probed {
                engine,
                runtime: shape.runtime,
                endpoint,
                ids,
            };
            if self.feeding && !counts_resident(shape.runtime) {
                self.subscriber(probed.clone());
            }
            self.probed.lock().push(probed);
            self.engines.push(running);
            started.push(engine);
        }
        Ok(started)
    }

    /// One rank's registration. An engine of one rank is an operator's add
    /// on the control listener. The call makes one rank, so a rank of a
    /// wider engine is the store's membership write.
    async fn member(
        &mut self,
        endpoint: &str,
        shape: &Shape,
        rank: u16,
    ) -> Result<WorkerId, String> {
        if shape.ranks == 1 {
            return self.add(endpoint, shape).await;
        }
        written(&self.replica, endpoint, shape, rank)
            .ok_or_else(|| format!("the store took no write of rank {rank} at {endpoint}"))
    }

    /// An operator's add of a one-rank engine. The answer is the row the
    /// store holds, under the id a sink names it by: registered and pending.
    /// The call reads its answer behind its write, so a controller that
    /// probes by itself may have readied the row by then.
    async fn add(&mut self, endpoint: &str, shape: &Shape) -> Result<WorkerId, String> {
        let mut request = Request::new({
            let mut register_worker_request = proto::RegisterWorkerRequest::default();
            register_worker_request.spec = Some({
                let mut worker_spec = proto::WorkerSpec::default();
                endpoint.clone_into(&mut worker_spec.url);
                worker_spec.wire = proto::WireMode::Grpc.into();
                worker_spec.role = wire_role(shape.role).into();
                shape.runtime.as_str().clone_into(&mut worker_spec.runtime);
                worker_spec.models = vec![shape.model.to_owned()];
                worker_spec.health_policy = Some(wire_health(health_policy()));
                worker_spec.signals = Some({
                    let mut signals = proto::Signals::default();
                    signals.events = !counts_resident(shape.runtime);
                    signals
                });
                worker_spec.demand_facts = self.stating;
                worker_spec.vision = self.seeing;
                worker_spec
            });
            register_worker_request.mode = Mode::Add.into();
            register_worker_request.wait_ready = false;
            register_worker_request
        });
        request
            .metadata_mut()
            .insert(PRINCIPAL, AsciiMetadataValue::from_static(OPERATOR));
        let answer = bounded(
            "the registration call answers",
            ROOM,
            self.operator.register_worker(request),
        )
        .await?
        .map_err(|status| {
            format!(
                "the add of {endpoint} was refused: {:?}: {}",
                status.code(),
                status.message()
            )
        })?
        .into_inner();
        match answer.event {
            Some(Event::Registered(row))
                if row.status() == proto::WorkerStatus::Pending
                    || row.status() == proto::WorkerStatus::Ready =>
            {
                Ok(WorkerId(row.id))
            }
            other => Err(format!("the add of {endpoint} answered {other:?}")),
        }
    }

    /// Feed: starts the dialer and one subscriber an engine, over every
    /// engine registered now and later. Neither writes to the controller:
    /// each keeps what an engine said, for a case to read. Loads need no
    /// start: the controller's own load monitor polls every ready engine.
    pub fn feed(&mut self) {
        self.feeds.spawn(probe(
            Arc::clone(&self.probed),
            Arc::clone(&self.turns),
            self.stop_feeds.subscribe(),
        ));
        let engines = self.probed.lock().clone();
        for engine in engines {
            if !counts_resident(engine.runtime) {
                self.subscriber(engine);
            }
        }
        self.feeding = true;
    }

    /// Patches the overload thresholds of every rank of the engine at
    /// `engine` on the control listener, each under the revision its row
    /// stands at: an operator's patch. The engine's next overload verdict
    /// reads the thresholds it left.
    pub async fn patch_overload(
        &mut self,
        engine: usize,
        overload: proto::OverloadThresholds,
    ) -> Result<(), String> {
        let ids: Vec<WorkerId> = self
            .members
            .iter()
            .filter(|(_, (of, _))| *of == engine)
            .map(|(id, _)| *id)
            .collect();
        if ids.is_empty() {
            return Err(format!("engine {engine} holds no rank to patch"));
        }
        for id in ids {
            let row = self
                .replica
                .row(id)
                .ok_or("a rank of the engine holds no row")?;
            let mut request = Request::new({
                let mut patch_worker_request = proto::PatchWorkerRequest::default();
                patch_worker_request.worker_id = id.0;
                patch_worker_request.overload = Some(overload);
                patch_worker_request.revision = row.revision;
                patch_worker_request
            });
            request
                .metadata_mut()
                .insert(PRINCIPAL, AsciiMetadataValue::from_static(OPERATOR));
            bounded(
                "the patch call answers",
                ROOM,
                self.operator.patch_worker(request),
            )
            .await?
            .map_err(|status| {
                format!(
                    "the patch was refused: {:?}: {}",
                    status.code(),
                    status.message()
                )
            })?;
        }
        Ok(())
    }

    /// Whether the controller's load monitor has published, for every row
    /// of each of `engines`, a report sampled at or after `since`. A
    /// decision is given the monitor's snapshot, and [`Self::pool`] reads
    /// the same one: the monitor polls on its own clock.
    pub fn monitored(&self, engines: &[usize], since: Instant) -> bool {
        let snapshot = self.replica.loads();
        let mut rows = self.members.iter();
        rows.all(|(id, (engine, _))| {
            if !engines.contains(engine) {
                return true;
            }
            let row = self.replica.row(*id);
            row.is_some_and(|row| {
                let report = snapshot.report(&row.facts.key);
                report.is_some_and(|(_, sampled)| sampled >= since)
            })
        })
    }

    /// The pool serving `model` in `role` at this instant, each row named
    /// by its engine: the rows of the replica's first copy that serve the
    /// model in that role. A row's models are the ones its worker object
    /// serves, and its status is the one the store was told.
    ///
    /// A row is healthy where its status is ready, and its load is the
    /// load monitor's newest report of it, as a decision's record states
    /// it. The rows come in the copy's order, by registration key: no case
    /// reads their order. The overload verdict is no part of a row here: a
    /// case reads a veto in the picks the service answers.
    pub fn pool(&self, model: &str, role: Role) -> Result<Vec<Seen>, String> {
        let mut rows = self.replica.rows();
        rows.retain(|row| {
            row.facts.role == role && row.facts.models.iter().any(|served| served == model)
        });
        let reports = self.replica.loads();
        rows.iter()
            .map(|row| {
                let (engine, rank) = *self.members.get(&row.id).ok_or_else(|| {
                    format!("the store holds a row no registration made: {:?}", row.id)
                })?;
                let load = reports.report(&row.facts.key).map(|(report, sampled)| {
                    load_row(report, row.facts.role, sampled, sampled, SignalSource::Poll)
                });
                Ok(Seen {
                    engine,
                    rank,
                    healthy: row.status == WorkerStatus::Ready,
                    load,
                })
            })
            .collect()
    }

    /// Holds `count` requests in flight on the engine at `engine`, on the
    /// engine's own wire: its reports then say so by themselves. A held
    /// stream is never read and is dropped with the harness.
    pub async fn hold(&mut self, engine: usize, count: usize) -> Result<(), String> {
        let (endpoint, runtime) = self
            .engines
            .get(engine)
            .map(|engine| (engine.endpoint.clone(), engine.runtime))
            .ok_or_else(|| format!("no engine {engine}"))?;
        if counts_resident(runtime) {
            return self.hold_counting(engine, &endpoint, count).await;
        }
        let client = bounded(
            "the holder connects to its engine",
            ROOM,
            VllmEngineClient::connect(&endpoint),
        )
        .await?
        .map_err(|error| error.to_string())?;
        for request in 0..count {
            let asked = client.generate(vllm_proto::GenerateRequest {
                request_id: format!("held-{engine}-{request}"),
                input: Some(vllm_proto::generate_request::Input::Tokenized(
                    vllm_proto::TokenizedInput {
                        original_text: String::new(),
                        input_ids: vec![1; 64],
                    },
                )),
                sampling_params: Some(vllm_proto::SamplingParams {
                    max_tokens: Some(HELD_TOKENS),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            });
            let stream = bounded("an engine accepts a held request", ROOM, asked)
                .await?
                .map_err(|status| status.to_string())?;
            self.held.push(Box::new(stream));
        }
        Ok(())
    }

    /// [`Harness::hold`] on the wire whose load report counts resident
    /// tokens: the same requests in that wire's form.
    async fn hold_counting(
        &mut self,
        engine: usize,
        endpoint: &str,
        count: usize,
    ) -> Result<(), String> {
        let client = bounded(
            "the holder connects to its engine",
            ROOM,
            TokenSpeedSchedulerClient::connect(endpoint),
        )
        .await?
        .map_err(|error| error.to_string())?;
        for request in 0..count {
            let asked = client.generate_framed(tokenspeed_proto::GenerateRequest {
                request_id: format!("held-{engine}-{request}"),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: vec![1; 64],
                    ..Default::default()
                }),
                sampling_params: Some(tokenspeed_proto::SamplingParams {
                    max_new_tokens: Some(HELD_TOKENS),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            });
            let stream = bounded("an engine accepts a held request", ROOM, asked)
                .await?
                .map_err(|status| status.to_string())?;
            self.held.push(Box::new(stream));
        }
        Ok(())
    }

    /// Sends a request on the worker's own wire and reads it to its end,
    /// the whole under `bound`: [`ROOM`] for an engine that answers.
    pub async fn serve_request(
        &self,
        engine: usize,
        id: String,
        bound: Duration,
    ) -> Result<(Class, u32), String> {
        let worker = self
            .engines
            .get(engine)
            .ok_or_else(|| format!("no engine {engine}"))?;
        Ok(sent(&worker.endpoint, id, bound).await)
    }

    /// Sends one short request to the engine at `engine` on the engine's own
    /// wire and reads it to its end, as a gateway that decided by itself
    /// sends one, the whole under `bound`: [`ROOM`] for an engine that
    /// answers or refuses, and [`DIAL_TIMEOUT`] for one that answers
    /// nothing. Then it reports the
    /// request on the client's session: a `Dispatched`, and a `Completed`
    /// for the engine's first rank under the class the transport read: a
    /// stream read to its end, a connection refused, or the bound run out.
    /// The lease is the harness's own number: no leader issued it. Returns
    /// the class.
    pub async fn send(&mut self, engine: usize, bound: Duration) -> Result<Class, String> {
        let served = self.worker(engine)?;
        self.sent += 1;
        let lease_id = self.sent;
        let started = Instant::now();
        let (class, frames) = self
            .serve_request(engine, format!("sent-{engine}-{lease_id}"), bound)
            .await?;
        let side = Side::Single.into();
        let mut dispatched = Dispatched::default();
        dispatched.lease_id = lease_id;
        dispatched.target_index = 0;
        dispatched.side = side;
        dispatched.since_decision_micros = 0;
        bounded(
            "the client reports a dispatch",
            ROOM,
            self.client.dispatched(dispatched),
        )
        .await?
        .map_err(|error| error.to_string())?;
        let mut completed = Completed::default();
        completed.lease_id = lease_id;
        completed.side = side;
        completed.served = served.0;
        // The gRPC code the request ended with.
        completed.status = match class {
            Class::Ok => 0,
            Class::Timeout => 4,
            Class::ConnectFailed => 14,
            _ => 2,
        };
        completed.class = class.into();
        completed.ttft_micros = 0;
        completed.tokens_in = 8;
        completed.tokens_out = frames;
        completed.duration_micros =
            u32::try_from(started.elapsed().as_micros()).unwrap_or(u32::MAX);
        completed.tokens_cached = 0;
        bounded(
            "the client reports a completion",
            ROOM,
            self.client.completed(completed),
        )
        .await?
        .map_err(|error| error.to_string())?;
        Ok(class)
    }

    /// The client: a case reports what the harness has no form for.
    pub fn client(&mut self) -> &mut Client {
        &mut self.client
    }

    /// The leases the store holds for the gateway named `gateway`, issued
    /// or dispatched: each books a request in flight on its worker.
    pub fn leases(&self, gateway: &str) -> usize {
        let gateway = GatewayId(fingerprint(gateway.as_bytes()));
        // By the trait's path: in scope, its `get` would meet the rows' own.
        MemoryStore::live(self.store.as_ref(), gateway)
    }

    /// Names the dispatch of the client's lease `lease` on its session, to
    /// the pick's first target, and waits until the store reads the lease
    /// dispatched: no dispatch deadline ends it then, so it books its
    /// worker until its gateway gives it up.
    pub async fn dispatch(&mut self, lease: u64) -> Result<(), String> {
        self.dispatch_at(lease, 0).await
    }

    /// As [`Harness::dispatch`], on the target at `target` of the lease's
    /// pick, best first: a gateway that sent its request past the first
    /// target names the one it sent to.
    pub async fn dispatch_at(&mut self, lease: u64, target: u32) -> Result<(), String> {
        let mut dispatched = Dispatched::default();
        dispatched.lease_id = lease;
        dispatched.target_index = target;
        dispatched.side = Side::Single.into();
        dispatched.since_decision_micros = 0;
        bounded(
            "the client reports a dispatch",
            ROOM,
            self.client.dispatched(dispatched),
        )
        .await?
        .map_err(|error| error.to_string())?;
        within("the store reads the lease dispatched", ROOM, || {
            self.dispatched(GATEWAY, lease)
        })
        .await
        .map(|_| ())
    }

    /// Whether the store reads the lease `lease` of the gateway named
    /// `gateway` dispatched: no dispatch deadline ends it then.
    pub fn dispatched(&self, gateway: &str, lease: u64) -> bool {
        let gateway = GatewayId(fingerprint(gateway.as_bytes()));
        let store = self.store.as_ref();
        // By the trait's path, as `leases` reads the file.
        MemoryStore::get(store, gateway, LeaseId(lease))
            .is_some_and(|record| matches!(record.state, LeaseState::Dispatched { .. }))
    }

    /// The row id of the first rank of the engine at `engine`.
    pub fn worker(&self, engine: usize) -> Result<WorkerId, String> {
        self.members
            .iter()
            .find(|(_, member)| **member == (engine, 0))
            .map(|(id, _)| *id)
            .ok_or_else(|| format!("engine {engine} has no registered first rank"))
    }

    /// Kills the engine at `engine`: its runtime is dropped and the call
    /// returns once its thread has ended and a connection the harness held
    /// to it read its end, so every socket of the engine closed. A hung
    /// engine is let go first. The thread is never joined: a thread that
    /// did not end would hold the test process at its exit.
    pub async fn kill(&mut self, engine: usize) -> Result<Death, String> {
        let slot = self
            .engines
            .get_mut(engine)
            .ok_or_else(|| format!("no engine {engine}"))?;
        // Read before a hung engine is let go: its release runs the thread
        // to its end.
        let at = Instant::now();
        if !slot.die().await? {
            return Err(format!("engine {engine} is dead already"));
        }
        Ok(Death { at })
    }

    /// Hangs the engine at `engine`: its thread stops, so nothing of it
    /// answers, and every socket of it stays open. A kill ends the hang.
    pub fn hang(&mut self, engine: usize) -> Result<(), String> {
        let slot = self
            .engines
            .get_mut(engine)
            .ok_or_else(|| format!("no engine {engine}"))?;
        let hang = slot
            .hang
            .take()
            .ok_or_else(|| format!("engine {engine} hangs already, or is dead"))?;
        let (release, released) = mpsc::channel();
        hang.send(released)
            .map_err(|_| format!("engine {engine} ended before it hung"))?;
        slot.release = Some(release);
        Ok(())
    }

    /// The first turn, from `turn` on, whose dial of the engine at `engine`
    /// heard it unhealthy.
    pub fn first_unhealthy(&self, engine: usize, turn: u64) -> Option<u64> {
        self.turns
            .dialed
            .lock()
            .iter()
            .find(|dial| dial.engine == engine && dial.turn >= turn && !dial.end.healthy())
            .map(|dial| dial.turn)
    }

    /// The dials of the turn numbered `turn` so far, in the order dialed:
    /// each engine, and how its dial ended.
    pub fn dialed(&self, turn: u64) -> Vec<(usize, DialEnd)> {
        self.turns
            .dialed
            .lock()
            .iter()
            .filter(|dial| dial.turn == turn)
            .map(|dial| (dial.engine, dial.end))
            .collect()
    }

    /// How the dials of the engine at `engine` ended, from the turn
    /// numbered `turn` on, in the order dialed.
    pub fn ends(&self, engine: usize, turn: u64) -> Vec<DialEnd> {
        self.turns
            .dialed
            .lock()
            .iter()
            .filter(|dial| dial.engine == engine && dial.turn >= turn)
            .map(|dial| dial.end)
            .collect()
    }

    /// Opens a connection to the engine at `engine` and closes it: an
    /// engine that listens takes it, though it answers nothing.
    pub async fn connect(&self, engine: usize) -> Result<(), String> {
        let slot = self
            .engines
            .get(engine)
            .ok_or_else(|| format!("no engine {engine}"))?;
        bounded(
            "an engine takes a connection",
            ROOM,
            TcpStream::connect(slot.addr),
        )
        .await?
        .map(drop)
        .map_err(|error| error.to_string())
    }

    /// A place in the controller's membership log, for [`Harness::moved`].
    pub fn mark(&self) -> Position {
        self.replica.log_head()
    }

    /// Each status of a fleet's row the store moved since `mark`, in the
    /// order written: the controller's log of it, whoever probes. It reads
    /// to the log's head as the call finds it, and no write behind that.
    pub fn moved(&self, mark: Position) -> Result<Vec<Moved>, String> {
        let head = self.mark();
        let (mut at, mut moved, mut batch) = (mark, Vec::new(), Vec::new());
        while at != head {
            let read = self.replica.log_after(at, &mut batch);
            read.map_err(|_| format!("the controller's log no longer holds {at:?}"))?;
            if batch.is_empty() {
                break;
            }
            for entry in &batch {
                if let Logged::Status { id, from, to, .. } = entry.event {
                    if let Some(&(engine, _)) = self.members.get(&id) {
                        moved.push(Moved { engine, from, to });
                    }
                }
                at = entry.at;
                if at == head {
                    break;
                }
            }
        }
        Ok(moved)
    }

    /// Ends the feeds, the held requests, the engines and the controller,
    /// each under a bound; the serve must end clean.
    pub async fn stop(mut self) -> Result<(), String> {
        self.stop_feeds.send_replace(true);
        while let Some(joined) = bounded("a feed ends", ROOM, self.feeds.join_next()).await? {
            joined.map_err(|error| error.to_string())?;
        }
        self.held.clear();
        for engine in 0..self.engines.len() {
            if self
                .engines
                .get(engine)
                .is_some_and(|slot| slot.kill.is_some())
            {
                self.kill(engine).await?;
            }
        }
        self.replica.stop().await
    }
}

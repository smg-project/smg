//! In-process end-to-end tests use [`Harness`] to register mock engines with a loopback
//! controller and ask for decisions through the reference client. Include this module
//! by path alongside `engines`, `net` and `pair`.
//!
//! The controller's prober updates health, its monitor publishes loads and its feed alone
//! writes its KV tables. [`Harness::feed`] records independent observations for comparison
//! without writing any of these to the controller.

// A plain `mod` would look in `tests/common/` because this module is included by path.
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
    engine::{fingerprint, LoadRow, Role, WireModes, WorkerId},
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

/// Distinct addresses let replicas share a replication port. Linux routes the second without
/// an alias. Cases that need it skip where it is unavailable.
const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
pub const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));

/// Interval between harness probe turns.
pub const PROBE_INTERVAL: Duration = Duration::from_millis(500);

/// Maximum time per engine in a probe turn, including connection time.
pub const DIAL_TIMEOUT: Duration = Duration::from_secs(1);

/// The controller's configured load polling interval.
pub const POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Room for a loaded host on top of a wait's own timing.
pub const ROOM: Duration = Duration::from_secs(30);

const PRINCIPAL: &str = "x-smg-principal";

const OPERATOR: &str = "fleet-operator";

/// At 10 ms per decode step regardless of batch size, a held request outlasts the test.
const HELD_TOKENS: u32 = 1 << 20;

const SENT_TOKENS: u32 = 4;

/// The name the harness's client states as its gateway id.
pub const GATEWAY: &str = "fleet-gateway";

/// One mock engine with `ranks` data-parallel ranks. The registered runtime selects its wire.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub model: &'static str,
    pub role: Role,
    pub ranks: u16,
    pub runtime: RuntimeType,
}

#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// The engine's index in the harness, in registration order.
    pub engine: usize,
    pub rank: u16,
    pub healthy: bool,
    /// The load monitor's newest report of the row, where it has one.
    pub load: Option<LoadRow>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Moved {
    pub engine: usize,
    pub from: WorkerStatus,
    pub to: WorkerStatus,
}

#[derive(Clone, Copy, Debug)]
pub struct Death {
    /// Time of the kill request, before any sockets close or a hung engine is released.
    pub at: Instant,
}

/// Each engine runs on its own thread. Dropping its runtime closes all its sockets together.
struct Engine {
    endpoint: String,
    runtime: RuntimeType,
    addr: SocketAddr,
    kill: Option<oneshot::Sender<()>>,
    /// Sender drop after runtime shutdown signals thread exit. A join could block the test forever.
    ended: Option<oneshot::Receiver<()>>,
    /// Opened at startup and never written to, so we can watch for the engine to close its end.
    witness: Option<TcpStream>,
    hang: Option<oneshot::Sender<mpsc::Receiver<()>>>,
    /// Dropping this sender lets a hung thread exit.
    release: Option<mpsc::Sender<()>>,
}

impl Engine {
    /// Returns `false` for an already dead engine.
    async fn die(&mut self) -> Result<bool, String> {
        let (Some(kill), Some(ended), Some(mut witness)) =
            (self.kill.take(), self.ended.take(), self.witness.take())
        else {
            return Ok(false);
        };
        self.hang = None;
        self.release = None;
        drop(kill);
        let _ = bounded("a killed engine's thread ends", ROOM, ended).await?;
        // A reset also counts as the end of the connection.
        let _ = bounded(
            "a killed engine's sockets close",
            ROOM,
            copy(&mut witness, &mut sink()),
        )
        .await?;
        Ok(true)
    }
}

#[derive(Default)]
struct Turns {
    begun: AtomicU64,
    dialed: Mutex<Vec<Dialed>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialEnd {
    /// The engine's wire answered: healthy or not.
    Answered(bool),
    /// No health reply because the connection or RPC failed within the dial limit.
    Failed,
    TimedOut,
}

impl DialEnd {
    fn healthy(self) -> bool {
        self == Self::Answered(true)
    }
}

#[derive(Clone, Copy, Debug)]
struct Dialed {
    engine: usize,
    turn: u64,
    end: DialEnd,
}

/// One health answer covers all ranks of an engine.
#[derive(Clone)]
struct Probed {
    engine: usize,
    runtime: RuntimeType,
    endpoint: String,
    ids: Vec<WorkerId>,
}

/// The gateway and control listeners use ephemeral ports and accept caller-supplied
/// names. The reference client states its gateway ID on each call.
pub struct Replica {
    gateway: SocketAddr,
    control: SocketAddr,
    replication: SocketAddr,
    store: Arc<MemoryStore>,
    tables: Arc<KvTables>,
    workers: Arc<Objects<Members>>,
    loads: LoadReceiver,
    readiness: Readiness,
    stop: Option<oneshot::Sender<()>>,
    serve: JoinSet<Result<(), Error>>,
}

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
    feeding: bool,
    stating: Option<proto::DemandFacts>,
    seeing: Option<bool>,
    held: Vec<Box<dyn std::any::Any>>,
    sent: u64,
    generation: u64,
    stop_feeds: watch::Sender<bool>,
    feeds: JoinSet<()>,
    /// A controller elected over a lease file can briefly lose leadership.
    elects: bool,
}

/// Returns elapsed time on success and names the expired bound on timeout.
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

/// Every registration requests `PROBE_INTERVAL` and `DIAL_TIMEOUT`. The controller rounds
/// both up to whole seconds, so its probe interval is one second.
fn health_policy() -> HealthPolicy {
    HealthPolicy {
        failure_threshold: 1,
        success_threshold: 1,
        check_interval_ms: millis(PROBE_INTERVAL),
        timeout_ms: millis(DIAL_TIMEOUT),
        probes: true,
    }
}

fn wire_health(policy: HealthPolicy) -> proto::HealthPolicy {
    let mut health_policy = proto::HealthPolicy::default();
    health_policy.failure_threshold = policy.failure_threshold;
    health_policy.success_threshold = policy.success_threshold;
    health_policy.check_interval_ms = policy.check_interval_ms;
    health_policy.timeout_ms = policy.timeout_ms;
    health_policy.disabled = !policy.probes;
    health_policy
}

fn wire_role(role: Role) -> proto::Role {
    match role {
        Role::Single => proto::Role::Single,
        Role::Prefill => proto::Role::Prefill,
        Role::Decode => proto::Role::Decode,
        Role::Encode => proto::Role::Encode,
    }
}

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

/// Use the full mock load report for TokenSpeed.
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

/// TokenSpeed reports resident tokens. Its registrations set the events signal to false
/// because the harness subscribes to KV events only over vLLM.
fn counts_resident(runtime: RuntimeType) -> bool {
    runtime == RuntimeType::TokenSpeed
}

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
        // Keep the listener across a hang. `select!` drops branch futures before the arm runs.
        let mut serving = std::pin::pin!(mock_worker::grpc::serve_with_listener_until(
            config,
            listener,
            std::future::pending(),
        ));
        tokio::select! {
            () = &mut serving => {}
            _ = killed => {}
            Ok(release) = hung => {
                let _ = release.recv();
            }
        }
    });
}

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

#[derive(Clone)]
enum EngineClient {
    First(VllmEngineClient),
    Counting(TokenSpeedSchedulerClient),
}

impl EngineClient {
    async fn connect(runtime: RuntimeType, endpoint: &str) -> Option<Self> {
        if counts_resident(runtime) {
            let client = TokenSpeedSchedulerClient::connect(endpoint).await.ok()?;
            Some(Self::Counting(client))
        } else {
            let client = VllmEngineClient::connect(endpoint).await.ok()?;
            Some(Self::First(client))
        }
    }

    async fn healthy(&self) -> Option<bool> {
        match self {
            Self::First(client) => Some(client.health_check().await.ok()?.healthy),
            Self::Counting(client) => Some(client.health_check().await.ok()?.healthy),
        }
    }
}

/// Reuse the connection across turns even for an unhealthy answer. Redial after failure or timeout.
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

    /// Like [`Self::start`] with a supplied stage registry and optional spec file.
    /// The controller validates and applies the file itself. A host stage named in the spec
    /// must be in this registry.
    pub async fn start_over(
        id: &str,
        lease: Option<&Path>,
        catalog: StageRegistry,
        spec: Option<&Path>,
    ) -> Result<Self, String> {
        Self::serve(id, lease, loopback().ip(), 0, false, (Some(catalog), spec)).await
    }

    /// Like [`Self::start`] with all listeners on `ip` and replication on `port`. Replicas
    /// sharing a lease use the same replication port on distinct addresses so the standby
    /// can find its leader's stream. The leader accepts the standby's stated name.
    ///
    /// With `port` zero, try ports from `pair::ports` to avoid ephemeral binds. Take the first
    /// free on `ip`, checking the standby address too when binding the leader address.
    pub async fn start_at(
        id: &str,
        lease: Option<&Path>,
        ip: IpAddr,
        port: u16,
    ) -> Result<Self, String> {
        Self::serve(id, lease, ip, port, true, (None, None)).await
    }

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
        // Binding consumes the registry, so retry only when we can rebuild it from built-ins.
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
                Err(Error::Bind { source, .. })
                    if drawn && source.kind() == ErrorKind::AddrInUse => {}
                // A standby may still hold the port after its leader exits.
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

    /// If serving ends before the requested state is reached, report how it ended.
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

    async fn ended(&mut self) -> String {
        match bounded("the serve ends", ROOM, self.serve.join_next()).await {
            Ok(Some(Ok(Ok(())))) => "the serve ended clean".to_owned(),
            Ok(Some(Ok(Err(error)))) => format!("the serve ended with: {error}"),
            Ok(Some(Err(error))) => format!("the serve's task ended with: {error}"),
            Ok(None) => "the serve's task is gone".to_owned(),
            Err(bound) => bound,
        }
    }

    pub fn gateway(&self) -> SocketAddr {
        self.gateway
    }

    fn replication_port(&self) -> u16 {
        self.replication.port()
    }

    /// Take both handles from the same replica at startup and handover. A test could otherwise
    /// read another controller's KV tables alongside this controller's store.
    fn handles(&self) -> (Arc<MemoryStore>, Arc<KvTables>) {
        (Arc::clone(&self.store), Arc::clone(&self.tables))
    }

    /// Checkpoint rows combine worker objects' models with the status published to the store.
    fn rows(&self) -> Vec<WorkerRow> {
        self.workers.checkpoint(&self.store).rows
    }

    fn row(&self, id: WorkerId) -> Option<WorkerRow> {
        self.workers.read_row(id)
    }

    /// Returns the row ID or `None` if the store took no write.
    fn write(&self, stated: WorkerFacts) -> Option<WorkerId> {
        let written = self
            .workers
            .upsert(&self.store, stated, Registrant::Control)?;
        Some(written.id())
    }

    /// Decisions that read load use this snapshot. Release the channel borrow before scanning it.
    fn loads(&self) -> Arc<LoadSnapshot> {
        Arc::clone(&self.loads.borrow())
    }

    fn log_head(&self) -> Position {
        self.readiness.log_head()
    }

    /// One batch at most, oldest first. Resume after the last entry until the batch is empty.
    fn log_after(&self, at: Position, batch: &mut Vec<Entry>) -> Result<(), LogPositionLost> {
        self.readiness.log_after(at, Log::BATCH, batch)
    }

    /// Requires a clean shutdown within the bound. An early exit fails even if it was clean.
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
    /// Starts a single controller and connects once it leads.
    pub async fn start() -> Result<Self, String> {
        let replica = Replica::start("fleet-controller", None).await?;
        Self::around(replica).await
    }

    /// The controller applies the file via [`Replica::start_over`]. The test supplies no
    /// separate generation.
    #[cfg(feature = "wasm")]
    pub async fn start_hosting(catalog: StageRegistry, spec: &Path) -> Result<Self, String> {
        let replica = Replica::start_over("fleet-controller", None, catalog, Some(spec)).await?;
        Self::around(replica).await
    }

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

    /// Returns the harness for the first controller once it leads and the second follows.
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

    /// Counts ready ranks in the standby's checkpoint. Every row must belong to the fleet.
    /// The leader sends no load reports to the standby and the standby polls no engines.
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

    /// A planned stop releases the lease. The standby retains worker IDs, so registrations
    /// survive promotion. It starts probing when it takes over. Reconnect both clients
    /// only once it leads.
    pub async fn hand_over(&mut self, standby: Replica) -> Result<(), String> {
        let stopped = std::mem::replace(&mut self.replica, standby);
        // Switch both handles before the first wait so even a failed handover keeps them
        // paired with the replica.
        (self.store, self.tables) = self.replica.handles();
        stopped.stop().await?;
        self.replica.reaches(State::Leader).await?;
        let (client, operator) = Self::clients(&self.replica).await?;
        self.client = client;
        self.operator = operator;
        Ok(())
    }

    /// Whether the controller elects over a lease file.
    pub const fn elects(&self) -> bool {
        self.elects
    }

    /// Retry a closed session until welcomed or a dial fails with [`ROOM`] exhausted.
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

    pub async fn leader(&mut self) -> Result<LeaderInfo, String> {
        bounded("the leader call answers", ROOM, self.client.leader())
            .await?
            .map_err(|error| error.to_string())
    }

    pub fn welcome(&self) -> &Welcome {
        self.client.welcome()
    }

    pub fn term_floor(&self) -> u64 {
        self.client.term_floor()
    }

    pub fn gateway(&self) -> SocketAddr {
        self.replica.gateway()
    }

    /// Sets hard demand facts for subsequent single-rank registrations. `None` omits them.
    pub fn states(&mut self, stated: Option<proto::DemandFacts>) {
        self.stating = stated;
    }

    /// Sets image support for subsequent single-rank registrations. `None` leaves it unspecified.
    pub fn sees(&mut self, vision: Option<bool>) {
        self.seeing = vision;
    }

    /// Applies a named preset via [`Self::apply_document`].
    pub fn apply(&mut self, preset: &str) -> Result<(), String> {
        let document = PolicySpec::preset(preset).map_err(|error| error.to_string())?;
        self.apply_document(document)
    }

    /// Sets the next generation in process and applies the spec directly to the store.
    pub fn apply_document(&mut self, mut document: PolicySpec) -> Result<(), String> {
        self.generation += 1;
        document.generation = self.generation;
        let spec = AppliedSpec::validate(&document).map_err(|error| error.to_string())?;
        self.store.apply(spec).map_err(|error| error.to_string())
    }

    /// Maps a decision's worker ID to its fleet engine index and rank, if registered.
    pub fn named(&self, id: u64) -> Option<(usize, u16)> {
        self.members.get(&WorkerId(id)).copied()
    }

    /// Starts one engine per shape and returns engine indices in shape order.
    /// Ranks start pending. Only a probe can make them ready. Both thresholds are one.
    /// A failure takes a ready rank to `NotReady`. One success restores it, but three
    /// more consecutive failures take it to `Failed`.
    pub async fn register(&mut self, shapes: &[Shape]) -> Result<Vec<usize>, String> {
        let mut started = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let running = start_engine(shape.ranks, shape.runtime).await?;
            let endpoint = running.endpoint.clone();
            let engine = self.engines.len();
            let mut ids = Vec::with_capacity(usize::from(shape.ranks));
            for rank in 0..shape.ranks {
                let id = self.member(&endpoint, shape, rank).await?;
                // The row is visible to decisions as soon as registration returns.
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

    /// The operator's add creates one rank, so multi-rank engines need direct membership writes.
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

    /// The controller reads the row after writing it. A probe may have made it ready by then.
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

    /// Observe health once per engine per turn and KV events on one stream per vLLM engine.
    /// This covers existing and later registrations. Load monitoring starts independently.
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

    /// Patch each rank at its current revision. The next overload verdict uses the new thresholds.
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

    /// Checks one load snapshot for a report sampled at or after `since` for every registered
    /// rank of the selected engines.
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

    /// A rank is healthy when the store reports it ready. Rows are in registration key order,
    /// but tests should not depend on that order. Read overload vetoes from the service's
    /// picks, since these rows omit them.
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
                    load_row(
                        report,
                        row.facts.role,
                        sampled,
                        sampled,
                        report.source.into(),
                    )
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

    /// Leave streams unread until teardown so the engine itself reports the in-flight requests.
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

    /// Keep TokenSpeed requests equivalent to the vLLM requests in [`Self::hold`].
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

    /// For vLLM engines. Returns the transport class and frame count (zero on timeout).
    /// `bound` covers connection through stream end. Use [`ROOM`] for an answer or refusal,
    /// since a busy host may take longer than one dial. Use [`DIAL_TIMEOUT`] for silence.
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

    /// Models a gateway's own decision. After [`Self::serve_request`], report dispatch and
    /// completion on the session using a harness-issued lease. Completion names the first
    /// rank and carries the transport class.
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

    pub fn client(&mut self) -> &mut Client {
        &mut self.client
    }

    /// Issued and dispatched leases each book a request on their worker.
    pub fn leases(&self, gateway: &str) -> usize {
        let gateway = GatewayId(fingerprint(gateway.as_bytes()));
        MemoryStore::live(self.store.as_ref(), gateway)
    }

    /// Calls [`Self::dispatch_at`] for the first target.
    pub async fn dispatch(&mut self, lease: u64) -> Result<(), String> {
        self.dispatch_at(lease, 0).await
    }

    /// Name the target actually used, indexed best first. Wait for the store to record
    /// dispatch so the dispatch deadline can no longer end the lease. The worker stays
    /// booked until the gateway gives up the lease.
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

    pub fn dispatched(&self, gateway: &str, lease: u64) -> bool {
        let gateway = GatewayId(fingerprint(gateway.as_bytes()));
        let store = self.store.as_ref();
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

    /// Releases a hung engine first. Success requires both the thread's exit signal and the
    /// end of the witness connection, each under a bound.
    pub async fn kill(&mut self, engine: usize) -> Result<Death, String> {
        let slot = self
            .engines
            .get_mut(engine)
            .ok_or_else(|| format!("no engine {engine}"))?;
        let at = Instant::now();
        if !slot.die().await? {
            return Err(format!("engine {engine} is dead already"));
        }
        Ok(Death { at })
    }

    /// Requests a hang. The thread stops answering with sockets open until [`Self::kill`].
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

    /// First turn at or after `turn` with an unhealthy reply, dial failure or timeout.
    pub fn first_unhealthy(&self, engine: usize, turn: u64) -> Option<u64> {
        self.turns
            .dialed
            .lock()
            .iter()
            .find(|dial| dial.engine == engine && dial.turn >= turn && !dial.end.healthy())
            .map(|dial| dial.turn)
    }

    /// Completed dials so far in this turn, in dial order.
    pub fn dialed(&self, turn: u64) -> Vec<(usize, DialEnd)> {
        self.turns
            .dialed
            .lock()
            .iter()
            .filter(|dial| dial.turn == turn)
            .map(|dial| (dial.engine, dial.end))
            .collect()
    }

    /// Outcomes in dial order, starting with `turn` inclusive.
    pub fn ends(&self, engine: usize, turn: u64) -> Vec<DialEnd> {
        self.turns
            .dialed
            .lock()
            .iter()
            .filter(|dial| dial.engine == engine && dial.turn >= turn)
            .map(|dial| dial.end)
            .collect()
    }

    /// A TCP connection may succeed even when the engine answers no requests.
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

    /// Fleet status changes after `mark` in log order, whoever probed. Stop at the head
    /// observed on entry, excluding later writes.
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

    /// Shutdown bounds apply per wait. The controller must stop cleanly.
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

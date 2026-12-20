//! What the crate's tests, and the tests of a crate that hosts the runtime,
//! build their workers with, behind `test-util`: a health-check configuration
//! that leaves a worker as the test built it, a ready worker, a worker under
//! its model's aliases, a removed worker and its witness, and the registry,
//! the load monitor and the builder a test of this crate names
//! ([`WorkerRegistry`] and [`WorkerMonitor`] over [`Members`],
//! [`BasicWorkerBuilder`] with no connector). [`LoadReaders`] is the routing
//! side a load monitor's test stands beside it. [`RefusedAddress`]
//! is the loopback address nothing answers at: a dead worker's port, held for
//! as long as the test needs it. [`NoEngine`] is an engine connection with no
//! engine behind it, and [`CountingConnector`] the connector that hands those
//! out; [`ScriptedEngine`] is one whose two pushed streams follow a
//! [`Script`]. [`ScriptedAnswers`] is a connection whose health call, model
//! labels and server labels answer as a case scripts them, and [`ScriptedConnector`] the
//! connector that hands such connections out by runtime. A test of a metric
//! renders its scrape with
//! [`render_with_recorder`] and reads it with [`assert_metric`] and
//! [`sorted_series`].

use std::{
    any::Any,
    collections::HashMap,
    io::ErrorKind,
    net::{Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Weak,
    },
    time::Duration,
};

use async_trait::async_trait;
use metrics_exporter_prometheus::PrometheusBuilder;
use parking_lot::Mutex;
use tokio::net::{TcpListener, TcpSocket};

use crate::{
    common_proto::KvEventBatch,
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, LoadSource,
        ZmqLink,
    },
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{ConnectionMode, Worker, WorkerMetadata},
        builder,
        error::WorkerResult,
    },
    load::monitor::{self, LoadConsumer},
    model_card::ModelCard,
    registry,
    registry::Generation,
    runtime::WorkerRuntime,
    worker::{
        EngineDial, HealthCheckConfig, ProfileOptions, RuntimeType, WorkerLoadResponse,
        WorkerStatus, WorkerType,
    },
};

mod scripted_engine;
pub use scripted_engine::{Script, ScriptedEngine};

/// The members alone: the value of a generation for a test that derives
/// nothing from one.
#[derive(Debug)]
pub struct Members(Arc<[Arc<dyn Worker>]>);

impl Generation for Members {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.0
    }
}

/// The registry a test of this crate builds: its generations keep their
/// members and nothing else.
pub type WorkerRegistry = registry::WorkerRegistry<Members>;

/// The builder a test of this crate names: the one with no connector.
pub type BasicWorkerBuilder = builder::BasicWorkerBuilder;

/// The load monitor a test of this crate builds, over the same generations.
pub type WorkerMonitor = monitor::WorkerMonitor<Members>;

/// The routing side a test stands beside the load monitor: it says whether
/// a reader wants worker loads, and reconciles nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadReaders {
    /// No reader wants loads, as under a policy that reads none.
    Blind,
    /// A reader wants loads, as under a load-aware policy.
    Aware,
}

impl LoadConsumer for LoadReaders {
    fn needs_loads(&self) -> bool {
        matches!(self, Self::Aware)
    }

    fn reconcile_in_flight(&self, _worker: &dyn Worker) {}
}

/// The health checker disabled, everything else default: a test's worker
/// keeps the state it was built with, with no probe behind it.
pub fn no_health_check() -> HealthCheckConfig {
    HealthCheckConfig {
        disable_health_check: true,
        ..Default::default()
    }
}

/// A ready HTTP worker at `url` serving `model`, with no health checker
/// behind it.
pub fn ready_worker(url: &str, model: &str) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(model))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

/// A worker of `worker_type` at `url` serving `canonical_id` under `aliases`
/// too, with no health checker behind it.
pub fn worker_with_model_aliases(
    url: &str,
    canonical_id: &str,
    aliases: &[&str],
    worker_type: WorkerType,
) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(canonical_id).with_aliases(aliases.iter().copied()))
            .worker_type(worker_type)
            .health_config(no_health_check())
            .build(),
    )
}

/// A loopback address that refuses every connection at once, as a dead
/// worker's port does, for as long as this value lives: it holds both ends
/// of a connection to the port, and nothing listens there. No bind to port 0
/// draws the port meanwhile. Keep the value in a named binding: a `_` pattern
/// or a temporary drops it.
#[must_use = "the address is refused only while this value lives"]
pub struct RefusedAddress {
    _connection: (std::net::TcpStream, std::net::TcpStream),
    addr: SocketAddr,
}

impl RefusedAddress {
    /// Reserve a loopback port of the system's choice, and refuse it.
    #[expect(
        clippy::expect_used,
        reason = "a test fixture: a loopback connection the system cannot give is a test failure"
    )]
    pub fn reserve() -> Self {
        // The accepted end holds the port: it keeps the `SO_REUSEADDR` std sets on a Unix
        // listener, and Linux binds `listen`'s socket beside it only then.
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback port of the system's choice");
        let addr = listener.local_addr().expect("the bound address");
        let dialed = std::net::TcpStream::connect(addr).expect("the listener answers");
        let (accepted, _) = listener.accept().expect("the listener accepts");
        close_listener(listener);
        Self {
            _connection: (dialed, accepted),
            addr,
        }
    }

    /// Listen on the address, as a dead worker's port does when the worker
    /// comes up. The address refuses again once the listener is gone. One
    /// listener at a time: the one before must be dropped first.
    #[expect(
        clippy::expect_used,
        reason = "a test fixture: a held port that takes no listener is a test failure"
    )]
    pub fn listen(&self) -> TcpListener {
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket
            .set_reuseaddr(true)
            .expect("a socket that binds beside the held connection");
        socket
            .bind(self.addr)
            .expect("the held port takes one listener at a time");
        socket.listen(1024).expect("the listener listens")
    }

    /// The address, `127.0.0.1:<port>`.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The port alone, for a worker registered with a bootstrap port.
    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    /// The address as a plain HTTP URL, `http://127.0.0.1:<port>`.
    pub fn http_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

/// Close `listener` and return once its port refuses a dial. A child process
/// started while it was open holds a copy from its fork to its exec, and the
/// copy answers.
#[expect(
    clippy::expect_used,
    reason = "a test fixture: a port a copy keeps answering is a test failure"
)]
fn close_listener(listener: std::net::TcpListener) {
    let addr = listener.local_addr().expect("the listener's address");
    drop(listener);
    let error = (0..10_000)
        .find_map(|_| match std::net::TcpStream::connect(addr) {
            Ok(_) => {
                std::thread::sleep(Duration::from_millis(1));
                None
            }
            Err(error) => Some(error),
        })
        .expect("the copy closes within ten seconds");
    assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
}

/// A removed worker nothing holds any more: a dead witness for the series
/// store's `retire`.
pub fn gone(url: &str) -> Weak<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    Arc::downgrade(&worker)
}

/// A removed worker a handle still holds: the worker and its witness.
pub fn held(url: &str) -> (Arc<dyn Worker>, Weak<dyn Worker>) {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    let witness = Arc::downgrade(&worker);
    (worker, witness)
}

/// Run `f` under a thread-local Prometheus recorder and return the rendered
/// scrape, the text a metrics endpoint serves.
pub fn render_with_recorder(f: impl FnOnce()) -> String {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, f);
    handle.render()
}

/// Assert the rendered scrape has a line for `name` carrying every label in
/// `labels` and ending in `value`. Label order is exporter-defined, so this
/// matches on substrings rather than a fixed label set.
#[expect(
    clippy::panic,
    reason = "a test assertion: a missing series is a test failure"
)]
pub fn assert_metric(rendered: &str, name: &str, labels: &[&str], value: &str) {
    let line = rendered
        .lines()
        .find(|l| l.starts_with(&format!("{name}{{")))
        .unwrap_or_else(|| panic!("metric {name} missing; rendered:\n{rendered}"));
    for label in labels {
        assert!(line.contains(label), "{name} missing label {label}: {line}");
    }
    assert!(
        line.ends_with(&format!(" {value}")),
        "{name} expected value {value}: {line}"
    );
}

/// The lines of a scrape that are series (not `# HELP` or `# TYPE`),
/// sorted, for comparing two recorders' output.
pub fn sorted_series(rendered: &str) -> Vec<&str> {
    let mut series: Vec<&str> = rendered
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .collect();
    series.sort_unstable();
    series
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, io::ErrorKind, net::Ipv4Addr};

    use tokio::net::TcpSocket;

    use super::{close_listener, RefusedAddress};

    /// Refused at once, and no bind without `SO_REUSEADDR` takes the port.
    #[tokio::test]
    async fn the_address_refuses_connections_and_keeps_its_port() {
        let refused = RefusedAddress::reserve();
        let error = tokio::net::TcpStream::connect(refused.addr())
            .await
            .expect_err("nothing answers there");
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
        let taken = TcpSocket::new_v4()
            .expect("a TCP socket")
            .bind(refused.addr())
            .expect_err("the port is held");
        assert_eq!(taken.kind(), ErrorKind::AddrInUse, "{taken}");
        assert_eq!(
            refused.http_url(),
            format!("http://127.0.0.1:{}", refused.port())
        );
    }

    /// Held after a listener, refused before each and after the last, answered while one is up.
    #[tokio::test]
    async fn the_address_is_refused_between_its_listeners() {
        let refused = RefusedAddress::reserve();
        let addr = refused.addr();
        // Before any dial is answered: an answered dial's TIME_WAIT refuses this bind on its own.
        drop(refused.listen());
        let taken = TcpSocket::new_v4()
            .expect("a TCP socket")
            .bind(addr)
            .expect_err("the port is held");
        assert_eq!(taken.kind(), ErrorKind::AddrInUse, "{taken}");
        for life in 0..2 {
            let error = tokio::net::TcpStream::connect(addr)
                .await
                .expect_err("nothing listens there");
            assert_eq!(
                error.kind(),
                ErrorKind::ConnectionRefused,
                "before life {life}: {error}"
            );
            let listener = refused.listen();
            assert_eq!(listener.local_addr().expect("the listener's address"), addr);
            let (accepted, connected) =
                tokio::join!(listener.accept(), tokio::net::TcpStream::connect(addr));
            accepted.expect("the listener accepts");
            connected.expect("the connection is answered");
        }
        let error = tokio::net::TcpStream::connect(addr)
            .await
            .expect_err("nothing listens there");
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
    }

    /// A copy of a closed listener, as a child process holds until its exec, is waited out.
    #[test]
    fn closing_a_listener_waits_out_a_copy_of_it() {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a listener");
        let addr = listener.local_addr().expect("the listener's address");
        let copy = listener.try_clone().expect("a copy of the listener");
        let child = std::thread::spawn(move || copy.accept().map(drop));
        close_listener(listener);
        let error = std::net::TcpStream::connect(addr).expect_err("nothing listens there");
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
        child
            .join()
            .expect("the copy's thread")
            .expect("the copy answers one dial and closes");
    }

    #[test]
    fn a_bind_to_port_zero_draws_no_held_port() {
        let held: Vec<RefusedAddress> = (0..64).map(|_| RefusedAddress::reserve()).collect();
        let ports: HashSet<u16> = held.iter().map(RefusedAddress::port).collect();
        assert_eq!(ports.len(), held.len(), "two reservations hold one port");
        for _ in 0..4096 {
            let stub = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a stub");
            let port = stub.local_addr().expect("the stub's address").port();
            assert!(!ports.contains(&port), "a stub drew the held port {port}");
        }
    }
}

/// An engine connection with no engine behind it: alive, without admin
/// calls, every call refused as unavailable and its two streams as
/// unimplemented. What a test hands a worker whose connection only has to
/// exist.
#[derive(Debug, Default)]
pub struct NoEngine;

fn no_engine<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unavailable(
        "no engine behind the test's connection",
    ))
}

fn no_stream<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unimplemented(
        "the test's connection carries no event stream",
    ))
}

#[async_trait]
impl EngineConnection for NoEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        no_engine()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        no_engine()
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        no_engine()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        no_engine()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        no_engine()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        no_engine()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        no_engine()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        no_stream()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        no_stream()
    }
}

/// A pending endpoint whose connected engines each take a rank pin.
#[cfg(feature = "workflow")]
pub fn connected_zmq_group(url: &str, ranks: usize) -> Arc<dyn Worker> {
    use crate::identity::basic::ZmqRankDiscovery;
    Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Zmq)
            .engine_connection(ScriptedAnswers::reporting_zmq_ranks(ranks))
            .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
            .build(),
    )
}

/// A connector that hands out [`NoEngine`] connections, counts the connects
/// it was asked for and keeps the API key each keyed gRPC connect brought.
#[derive(Debug, Default)]
pub struct CountingConnector {
    connects: AtomicUsize,
    keys: Mutex<Vec<Option<String>>>,
}

impl CountingConnector {
    /// How many connects it was asked for.
    pub fn connects(&self) -> usize {
        self.connects.load(Ordering::SeqCst)
    }

    /// The API key of each gRPC connect made through
    /// [`EngineConnector::connect_grpc_with`], in order.
    pub fn keys(&self) -> Vec<Option<String>> {
        self.keys.lock().clone()
    }
}

#[async_trait]
impl EngineConnector for CountingConnector {
    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.keys.lock().push(dial.api_key().map(str::to_owned));
        self.connect_grpc(base_url, runtime).await
    }

    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(NoEngine))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(NoEngine))
    }

    /// A dial makes no connection, so it is not counted.
    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

/// An engine connection with scripted health and label answers.
/// A case may change the health answer while a connection is held.
#[derive(Debug)]
pub struct ScriptedAnswers {
    health: Mutex<Result<HealthAnswer, tonic::Code>>,
    model: Result<HashMap<String, String>, tonic::Code>,
    server: Result<HashMap<String, String>, tonic::Code>,
    #[cfg(test)]
    loads: Option<WorkerLoadResponse>,
    #[cfg(feature = "workflow")]
    ranks: Option<usize>,
}

impl ScriptedAnswers {
    /// A connection that answers its health call as `health` says, and
    /// refuses the read of its server labels.
    pub fn answering_health(health: Result<HealthAnswer, tonic::Code>) -> Self {
        Self {
            health: Mutex::new(health),
            model: Err(tonic::Code::Unimplemented),
            server: Err(tonic::Code::Unimplemented),
            #[cfg(test)]
            loads: None,
            #[cfg(feature = "workflow")]
            ranks: None,
        }
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn reporting_zmq_ranks(ranks: usize) -> Self {
        Self {
            ranks: Some(ranks),
            ..Self::answering_health(Err(tonic::Code::Unimplemented))
        }
    }

    /// A connection that returns the given load report.
    #[cfg(test)]
    pub(crate) fn answering_loads(loads: WorkerLoadResponse) -> Self {
        Self {
            loads: Some(loads),
            ..Self::answering_health(Err(tonic::Code::Unimplemented))
        }
    }

    /// A connection whose server reports the labels of `server`, or refuses
    /// their read with its code, and that refuses its health call.
    pub fn reporting(server: Result<&[(&str, &str)], tonic::Code>) -> Self {
        Self::describing(Err(tonic::Code::Unimplemented), server)
    }

    /// A connection whose engine reports the model labels of `model` and the
    /// server labels of `server`, or refuses either read with its code, and
    /// that refuses its health call.
    pub fn describing(
        model: Result<&[(&str, &str)], tonic::Code>,
        server: Result<&[(&str, &str)], tonic::Code>,
    ) -> Self {
        Self {
            health: Mutex::new(Err(tonic::Code::Unimplemented)),
            model: model.map(labels_of),
            server: server.map(labels_of),
            #[cfg(test)]
            loads: None,
            #[cfg(feature = "workflow")]
            ranks: None,
        }
    }

    /// The health answer from now on.
    pub fn set_health(&self, health: Result<HealthAnswer, tonic::Code>) {
        *self.health.lock() = health;
    }
}

/// The label map `pairs` spell, each name and value owned.
pub fn labels_of(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
        .collect()
}

fn not_scripted<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unimplemented(
        "the case scripts no such call",
    ))
}

fn scripted<T>(answer: Result<T, tonic::Code>) -> Result<T, tonic::Status> {
    answer.map_err(|code| tonic::Status::new(code, "scripted"))
}

#[async_trait]
impl EngineConnection for ScriptedAnswers {
    #[cfg(feature = "workflow")]
    fn routable_zmq_ranks(&self) -> Option<usize> {
        self.ranks
    }

    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        let answer = self.health.lock().clone();
        scripted(answer)
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        #[cfg(test)]
        if let Some(loads) = &self.loads {
            return Ok(loads.clone());
        }
        not_scripted()
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        scripted(self.model.clone())
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        scripted(self.server.clone())
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        not_scripted()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        not_scripted()
    }
}

/// A connector a case scripts. Its dial passes, or fails with a reason. A
/// connect as a runtime it was given an engine for is answered by that
/// engine. A connect as any other runtime gets a connection that refuses its
/// health call as unimplemented, as an engine refuses a service it does not
/// serve. It counts the connects it was asked for. It keeps a load source
/// for an HTTP worker where a case says so, and none otherwise.
#[derive(Debug, Default)]
pub struct ScriptedConnector {
    dial_refusal: Option<String>,
    engines: Vec<(RuntimeType, Arc<ScriptedAnswers>)>,
    connects: AtomicUsize,
    keeps_load_source: bool,
}

/// The load source of a host whose load service is down: every call fails.
struct DownLoadSource;

#[async_trait]
impl LoadSource for DownLoadSource {
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        Err(tonic::Status::unavailable("the load service is down"))
    }
}

impl ScriptedConnector {
    /// The same connector with a dial that fails with `reason`.
    #[must_use]
    pub fn refusing_the_dial(mut self, reason: &str) -> Self {
        self.dial_refusal = Some(reason.to_string());
        self
    }

    /// The same connector with `engine` answering as `runtime`.
    #[must_use]
    pub fn with_engine(mut self, runtime: RuntimeType, engine: Arc<ScriptedAnswers>) -> Self {
        self.engines.push((runtime, engine));
        self
    }

    /// The same connector keeping a load source for every HTTP worker, as
    /// a host with its own load service does. Its calls fail: that service
    /// is down.
    #[must_use]
    pub fn keeping_a_load_source(mut self) -> Self {
        self.keeps_load_source = true;
        self
    }

    /// How many connects it was asked for.
    pub fn connects(&self) -> usize {
        self.connects.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl EngineConnector for ScriptedConnector {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        let scripted = self
            .engines
            .iter()
            .find(|(served, _)| *served == runtime)
            .map(|(_, engine)| Arc::clone(engine));
        let engine: Arc<dyn EngineConnection> = match scripted {
            Some(engine) => engine,
            None => Arc::new(ScriptedAnswers::answering_health(Err(
                tonic::Code::Unimplemented,
            ))),
        };
        Ok(engine)
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("the case scripts no ZMQ link".to_string())
    }

    /// A dial makes no connection, so it is not counted.
    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        match &self.dial_refusal {
            Some(reason) => Err(reason.clone()),
            None => Ok(()),
        }
    }

    async fn http_load_source(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Option<Arc<dyn LoadSource>> {
        self.keeps_load_source
            .then(|| Arc::new(DownLoadSource) as Arc<dyn LoadSource>)
    }
}

/// A custom [`Worker`] wrapper around `inner`, in one of three modes:
/// - [`without_runtime_state`] hides [`Worker::runtime_state`] (`None`: no
///   `WorkerRuntime` load observer), to exercise fallback paths for
///   non-`BasicWorker` implementations.
/// - [`counting_url_reads`] counts the calls of [`Worker::url`].
/// - [`count_worker_reads`] counts the calls of
///   [`Worker::published_available`] and [`Worker::load`], and answers the
///   first as `inner` does.
///
/// In the first two modes [`Worker::published_available`] is the trait's
/// `false`. In every mode [`Worker::routing_state`] and the overload and stall
/// accessors are the trait's defaults.
#[derive(Debug)]
struct UnobservableWorker {
    inner: Arc<dyn Worker>,
    url_reads: Option<Arc<AtomicUsize>>,
    hide_runtime: bool,
    reads: Option<Arc<AtomicUsize>>,
}

/// Wraps `worker` in a [`Worker`] implementation whose
/// [`Worker::runtime_state`] returns `None`.
pub fn without_runtime_state(worker: Arc<dyn Worker>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        hide_runtime: true,
        reads: None,
    })
}

/// Wraps `worker` in a [`Worker`] implementation that increments `reads` on
/// every [`Worker::url`] call.
pub fn counting_url_reads(worker: Arc<dyn Worker>, reads: Arc<AtomicUsize>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: Some(reads),
        hide_runtime: false,
        reads: None,
    })
}

/// Wraps `worker` in a [`Worker`] implementation that answers
/// [`Worker::published_available`] as `worker` does, and increments `reads`
/// on every such call and on every [`Worker::load`] call.
pub fn count_worker_reads(worker: Arc<dyn Worker>, reads: Arc<AtomicUsize>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        hide_runtime: false,
        reads: Some(reads),
    })
}

#[async_trait]
impl Worker for UnobservableWorker {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn url(&self) -> &str {
        if let Some(reads) = &self.url_reads {
            reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.url()
    }

    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }

    fn worker_type(&self) -> &WorkerType {
        self.inner.worker_type()
    }

    fn connection_mode(&self) -> &ConnectionMode {
        self.inner.connection_mode()
    }

    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }

    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }

    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        if self.hide_runtime {
            None
        } else {
            self.inner.runtime_state()
        }
    }

    fn published_available(&self) -> bool {
        self.reads.as_ref().is_some_and(|reads| {
            reads.fetch_add(1, Ordering::Relaxed);
            self.inner.published_available()
        })
    }

    fn load(&self) -> usize {
        if let Some(reads) = &self.reads {
            reads.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.load()
    }

    fn increment_load(&self) {
        self.inner.increment_load();
    }

    fn decrement_load(&self) {
        self.inner.decrement_load();
    }

    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }

    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.inner.routing_key_inflight(routing_key)
    }

    fn increment_routing_key_load(&self, routing_key: &str) {
        self.inner.increment_routing_key_load(routing_key);
    }

    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.inner.decrement_routing_key_load(routing_key);
    }

    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }

    fn increment_processed(&self) {
        self.inner.increment_processed();
    }

    fn metadata(&self) -> &WorkerMetadata {
        self.inner.metadata()
    }

    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }

    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }

    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }

    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }

    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }

    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}

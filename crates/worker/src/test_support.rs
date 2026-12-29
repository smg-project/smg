use std::{
    any::Any,
    collections::HashMap,
    fmt,
    io::ErrorKind,
    net::{Ipv4Addr, SocketAddr},
    panic::panic_any,
    sync::{
        atomic::{AtomicU8, AtomicUsize, Ordering},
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
        AdminAnswer, EngineConnectError, EngineConnection, EngineConnector, HealthAnswer,
        LoadRecordStream, LoadSource, ZmqLink,
    },
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{BasicWorker, ConnectionMode, RoutingState, Worker, WorkerMetadata},
        builder,
        error::WorkerResult,
    },
    load::monitor::{self, LoadConsumer},
    model_card::ModelCard,
    registry,
    registry::Generation,
    runtime::{StallReason, WorkerRuntime},
    worker::{
        EngineDial, HealthCheckConfig, ProfileOptions, RuntimeType, WorkerLoadResponse,
        WorkerStatus, WorkerType,
    },
};

mod scripted_engine;
pub use scripted_engine::{Script, ScriptedEngine};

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

pub type WorkerRegistry = registry::WorkerRegistry<Members>;

pub type BasicWorkerBuilder = builder::BasicWorkerBuilder;

pub type WorkerMonitor = monitor::WorkerMonitor<Members>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadReaders {
    Blind,
    Aware,
}

impl LoadConsumer for LoadReaders {
    fn needs_loads(&self) -> bool {
        matches!(self, Self::Aware)
    }

    fn reconcile_in_flight(&self, _worker: &dyn Worker) {}
}

pub fn no_health_check() -> HealthCheckConfig {
    HealthCheckConfig {
        disable_health_check: true,
        ..Default::default()
    }
}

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

/// Refuses connections and keeps its port taken: it holds both ends of a connection to it, and
/// nothing listens there. Keep it in a named binding: a `_` pattern or a temporary frees the port.
#[must_use = "the address is refused only while this value lives"]
pub struct RefusedAddress {
    _connection: (std::net::TcpStream, std::net::TcpStream),
    addr: SocketAddr,
}

impl RefusedAddress {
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

    /// Listens on the held port; the listener before must be dropped first.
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

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn port(&self) -> u16 {
        self.addr.port()
    }

    pub fn http_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

/// A child process started while `listener` was open holds a copy until its exec, and the copy
/// answers: this returns once the port refuses.
#[expect(
    clippy::expect_used,
    reason = "a test fixture: a port a copy keeps answering is a test failure"
)]
fn close_listener(listener: std::net::TcpListener) {
    let addr = listener.local_addr().expect("the listener's address");
    drop(listener);
    let error = (0..10_000)
        .find_map(|_| {
            let error = final_error(std::net::TcpStream::connect(addr));
            if error.is_none() {
                std::thread::sleep(Duration::from_millis(1));
            }
            error
        })
        .expect("the copy closes within ten seconds");
    assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
}

/// `None` while a copy answers the dial or closes around it, which Linux reports as either kind.
fn final_error<T>(dialed: std::io::Result<T>) -> Option<std::io::Error> {
    dialed.err().filter(|error| {
        !matches!(
            error.kind(),
            ErrorKind::ConnectionReset | ErrorKind::BrokenPipe
        )
    })
}

pub fn gone(url: &str) -> Weak<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    Arc::downgrade(&worker)
}

pub fn held(url: &str) -> (Arc<dyn Worker>, Weak<dyn Worker>) {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    let witness = Arc::downgrade(&worker);
    (worker, witness)
}

pub fn render_with_recorder(f: impl FnOnce()) -> String {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, f);
    handle.render()
}

/// Label order is exporter-defined, so labels match as substrings.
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

    use super::{close_listener, final_error, RefusedAddress};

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

    #[test]
    fn closing_a_listener_waits_out_a_copy_of_it() {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a listener");
        let addr = listener.local_addr().expect("the listener's address");
        // Keeps a bind to port zero or without `SO_REUSEADDR` from taking the port.
        let _held = (
            std::net::TcpStream::connect(addr).expect("the listener answers"),
            listener.accept().expect("the listener accepts"),
        );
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
    fn a_copy_that_answers_or_resets_a_dial_does_not_end_the_dials() {
        assert!(final_error(Ok(())).is_none());
        for kind in [ErrorKind::ConnectionReset, ErrorKind::BrokenPipe] {
            assert!(final_error::<()>(Err(kind.into())).is_none(), "{kind}");
        }
        for kind in [ErrorKind::ConnectionRefused, ErrorKind::PermissionDenied] {
            let error = final_error::<()>(Err(kind.into())).expect("no copy gives this error");
            assert_eq!(error.kind(), kind);
        }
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

    #[test]
    fn wrapped_worker_forwards_overload_and_stall_vetoes_in_all_modes() {
        use std::sync::{atomic::AtomicUsize, Arc};

        use super::{count_worker_reads, counting_url_reads, ready_worker, without_runtime_state};
        use crate::runtime::StallReason;

        let make = |mode: &str| {
            let inner = ready_worker("http://wrap-veto:8000", "m");
            let wrapped = match mode {
                "without_runtime_state" => without_runtime_state(Arc::clone(&inner)),
                "counting_url_reads" => {
                    counting_url_reads(Arc::clone(&inner), Arc::new(AtomicUsize::new(0)))
                }
                "count_worker_reads" => {
                    count_worker_reads(Arc::clone(&inner), Arc::new(AtomicUsize::new(0)))
                }
                other => panic!("unexpected mode {other}"),
            };
            (inner, wrapped)
        };

        for mode in [
            "without_runtime_state",
            "counting_url_reads",
            "count_worker_reads",
        ] {
            let (inner, wrapped) = make(mode);
            assert!(wrapped.is_available(), "{mode}: starts available");
            assert!(!wrapped.is_overloaded(), "{mode}: starts not overloaded");
            assert_eq!(wrapped.stall_reason(), None, "{mode}: starts with no stall");

            assert!(inner.set_overloaded(true));
            assert!(wrapped.is_overloaded(), "{mode}: sees inner overload");
            assert!(
                !wrapped.is_available(),
                "{mode}: unavailable while overloaded"
            );
            assert!(
                wrapped.routing_state().overloaded,
                "{mode}: routing_state sees overload"
            );
            assert!(
                wrapped.set_overloaded(false),
                "{mode}: setter clears overload"
            );
            assert!(!inner.is_overloaded(), "{mode}: inner cleared");
            assert!(
                wrapped.is_available(),
                "{mode}: available after clearing overload"
            );

            assert!(
                wrapped.set_stall(Some(StallReason::Wedged)),
                "{mode}: setter sets stall"
            );
            assert_eq!(inner.stall_reason(), Some(StallReason::Wedged));
            assert_eq!(wrapped.stall_reason(), Some(StallReason::Wedged));
            assert!(!wrapped.is_available(), "{mode}: unavailable while stalled");
            assert!(
                wrapped.routing_state().stalled,
                "{mode}: routing_state sees stall"
            );
            assert!(inner.set_stall(None));
            assert_eq!(wrapped.stall_reason(), None, "{mode}: stall cleared");
            assert!(
                wrapped.is_available(),
                "{mode}: available after clearing stall"
            );
        }
    }

    #[test]
    fn panicking_reads_status_bit_does_not_trip_routing_state() {
        use std::{
            panic::{catch_unwind, AssertUnwindSafe},
            sync::{
                atomic::{AtomicU8, Ordering},
                Arc,
            },
        };

        use super::{panicking_reads, ready_worker, PANIC_ROUTING_STATE, PANIC_STATUS};
        use crate::worker::WorkerStatus;

        let inner = ready_worker("http://panic-status:8000", "m");
        inner.set_status(WorkerStatus::NotReady);
        let mask = Arc::new(AtomicU8::new(PANIC_STATUS));
        let wrapped = panicking_reads(inner, Arc::clone(&mask));

        let state = wrapped.routing_state();
        assert!(!state.healthy);
        assert!(catch_unwind(AssertUnwindSafe(|| wrapped.status())).is_err());

        mask.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
        assert!(catch_unwind(AssertUnwindSafe(|| wrapped.routing_state())).is_err());
    }
}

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

#[derive(Debug, Default)]
pub struct CountingConnector {
    connects: AtomicUsize,
    keys: Mutex<Vec<Option<String>>>,
    #[cfg(test)]
    tls: bool,
}

impl CountingConnector {
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_tls(mut self) -> Self {
        self.tls = true;
        self
    }

    pub fn connects(&self) -> usize {
        self.connects.load(Ordering::SeqCst)
    }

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
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.keys.lock().push(dial.api_key().map(str::to_owned));
        self.connect_grpc(base_url, runtime).await
    }

    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(NoEngine))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        self.connects.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(NoEngine))
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }

    #[cfg(test)]
    fn supports_tls(&self) -> bool {
        self.tls
    }
}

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

    #[cfg(test)]
    pub(crate) fn answering_loads(loads: WorkerLoadResponse) -> Self {
        Self {
            loads: Some(loads),
            ..Self::answering_health(Err(tonic::Code::Unimplemented))
        }
    }

    pub fn reporting(server: Result<&[(&str, &str)], tonic::Code>) -> Self {
        Self::describing(Err(tonic::Code::Unimplemented), server)
    }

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

    pub fn set_health(&self, health: Result<HealthAnswer, tonic::Code>) {
        *self.health.lock() = health;
    }
}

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

#[derive(Debug, Default)]
pub struct ScriptedConnector {
    dial_refusal: Option<String>,
    engines: Vec<(RuntimeType, Arc<ScriptedAnswers>)>,
    connects: AtomicUsize,
    keeps_load_source: bool,
    #[cfg(all(test, feature = "workflow"))]
    tls: bool,
    #[cfg(all(test, feature = "workflow"))]
    dials: Mutex<Vec<(String, Option<String>)>>,
}

struct DownLoadSource;

#[async_trait]
impl LoadSource for DownLoadSource {
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        Err(tonic::Status::unavailable("the load service is down"))
    }
}

impl ScriptedConnector {
    #[cfg(all(test, feature = "workflow"))]
    #[must_use]
    pub(crate) fn with_tls(mut self) -> Self {
        self.tls = true;
        self
    }

    #[must_use]
    pub fn refusing_the_dial(mut self, reason: &str) -> Self {
        self.dial_refusal = Some(reason.to_string());
        self
    }

    #[must_use]
    pub fn with_engine(mut self, runtime: RuntimeType, engine: Arc<ScriptedAnswers>) -> Self {
        self.engines.push((runtime, engine));
        self
    }

    #[must_use]
    pub fn keeping_a_load_source(mut self) -> Self {
        self.keeps_load_source = true;
        self
    }

    pub fn connects(&self) -> usize {
        self.connects.load(Ordering::SeqCst)
    }

    #[cfg(all(test, feature = "workflow"))]
    pub(crate) fn dials(&self) -> Vec<(String, Option<String>)> {
        self.dials.lock().clone()
    }
}

#[async_trait]
impl EngineConnector for ScriptedConnector {
    #[cfg(all(test, feature = "workflow"))]
    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.dials
            .lock()
            .push((base_url.to_owned(), dial.api_key().map(str::to_owned)));
        self.connect_grpc(base_url, runtime).await
    }

    async fn connect_grpc(
        &self,
        _base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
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

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        match &self.dial_refusal {
            Some(reason) => Err(reason.clone()),
            None => Ok(()),
        }
    }

    #[cfg(all(test, feature = "workflow"))]
    fn supports_tls(&self) -> bool {
        self.tls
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

pub const PANIC_URL: u8 = 1 << 0;
pub const PANIC_ROUTING_STATE: u8 = 1 << 1;
pub const PANIC_STATUS: u8 = 1 << 2;
pub const PANIC_METADATA: u8 = 1 << 3;

struct PanicDropHook(Arc<dyn Fn() + Send + Sync>);

impl fmt::Debug for PanicDropHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PanicDropHook")
    }
}

struct DropPayload(Arc<dyn Fn() + Send + Sync>);

impl Drop for DropPayload {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// Test wrapper over an inner worker. Answers `published_available` with `false` (except
/// `count_worker_reads`) and builds `routing_state` field by field (except `count_worker_reads`
/// and `panicking_reads*`). Each constructor's doc says what else it hides, counts, or panics on.
#[derive(Debug)]
struct UnobservableWorker {
    inner: Arc<dyn Worker>,
    url_reads: Option<Arc<AtomicUsize>>,
    metadata_reads: Option<Arc<AtomicUsize>>,
    hide_runtime: bool,
    reads: Option<Arc<AtomicUsize>>,
    overload_reads: Option<Arc<AtomicUsize>>,
    noop_overload_setter: bool,
    panic_on: Option<Arc<AtomicU8>>,
    on_panic_drop: Option<PanicDropHook>,
}

impl UnobservableWorker {
    fn panics(&self, bit: u8) -> bool {
        self.panic_on
            .as_ref()
            .is_some_and(|mask| mask.load(Ordering::SeqCst) & bit != 0)
    }

    #[expect(clippy::panic, reason = "test helper injects custom worker panics")]
    fn check_panic(&self, bit: u8, msg: &'static str) {
        if self.panics(bit) {
            if let Some(hook) = &self.on_panic_drop {
                panic_any(DropPayload(Arc::clone(&hook.0)));
            }
            panic_any(msg);
        }
    }
}

/// Hides `runtime_state`.
pub fn without_runtime_state(worker: Arc<dyn Worker>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        metadata_reads: None,
        hide_runtime: true,
        reads: None,
        overload_reads: None,
        noop_overload_setter: false,
        panic_on: None,
        on_panic_drop: None,
    })
}

/// Counts `url` reads.
pub fn counting_url_reads(worker: Arc<dyn Worker>, reads: Arc<AtomicUsize>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: Some(reads),
        metadata_reads: None,
        hide_runtime: false,
        reads: None,
        overload_reads: None,
        noop_overload_setter: false,
        panic_on: None,
        on_panic_drop: None,
    })
}

/// Counts `url` and `metadata` reads.
pub fn counting_url_and_metadata_reads(
    worker: Arc<dyn Worker>,
    url_reads: Arc<AtomicUsize>,
    metadata_reads: Arc<AtomicUsize>,
) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: Some(url_reads),
        metadata_reads: Some(metadata_reads),
        hide_runtime: false,
        reads: None,
        overload_reads: None,
        noop_overload_setter: false,
        panic_on: None,
        on_panic_drop: None,
    })
}

/// Counts `routing_state`, `published_available` and `load` reads.
pub fn count_worker_reads(worker: Arc<dyn Worker>, reads: Arc<AtomicUsize>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        metadata_reads: None,
        hide_runtime: false,
        reads: Some(reads),
        overload_reads: None,
        noop_overload_setter: false,
        panic_on: None,
        on_panic_drop: None,
    })
}

/// Hides `runtime_state`; counts `is_overloaded` reads and answers `true`.
pub fn counting_overload_reads(
    worker: Arc<dyn Worker>,
    reads: Arc<AtomicUsize>,
) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        metadata_reads: None,
        hide_runtime: true,
        reads: None,
        overload_reads: Some(reads),
        noop_overload_setter: false,
        panic_on: None,
        on_panic_drop: None,
    })
}

/// `set_overloaded` returns `false` without reaching the inner worker.
pub fn without_overload_setter(worker: Arc<dyn Worker>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        metadata_reads: None,
        hide_runtime: false,
        reads: None,
        overload_reads: None,
        noop_overload_setter: true,
        panic_on: None,
        on_panic_drop: None,
    })
}

/// Panics on reads matching `mask` (`PANIC_*`); forwards `routing_state` to the inner worker.
pub fn panicking_reads(worker: Arc<dyn Worker>, mask: Arc<AtomicU8>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        metadata_reads: None,
        hide_runtime: false,
        reads: None,
        overload_reads: None,
        noop_overload_setter: false,
        panic_on: Some(mask),
        on_panic_drop: None,
    })
}

/// Like `panicking_reads`, running `on_drop` when the panic payload drops.
pub fn panicking_reads_with(
    worker: Arc<dyn Worker>,
    mask: Arc<AtomicU8>,
    on_drop: Arc<dyn Fn() + Send + Sync>,
) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        metadata_reads: None,
        hide_runtime: false,
        reads: None,
        overload_reads: None,
        noop_overload_setter: false,
        panic_on: Some(mask),
        on_panic_drop: Some(PanicDropHook(on_drop)),
    })
}

#[async_trait]
impl Worker for UnobservableWorker {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn url(&self) -> &str {
        self.check_panic(PANIC_URL, "custom worker url() panicked");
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
        self.check_panic(PANIC_STATUS, "custom worker status() panicked");
        self.inner.status()
    }

    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }

    fn is_overloaded(&self) -> bool {
        if let Some(reads) = &self.overload_reads {
            reads.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        self.inner.is_overloaded()
    }

    fn set_overloaded(&self, overloaded: bool) -> bool {
        !self.noop_overload_setter && self.inner.set_overloaded(overloaded)
    }

    fn stall_reason(&self) -> Option<StallReason> {
        self.inner.stall_reason()
    }

    fn set_stall(&self, reason: Option<StallReason>) -> bool {
        self.inner.set_stall(reason)
    }

    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        if self.hide_runtime {
            None
        } else {
            self.inner.runtime_state()
        }
    }

    fn routing_state(&self) -> RoutingState {
        self.check_panic(
            PANIC_ROUTING_STATE,
            "custom worker routing_state() panicked",
        );
        if let Some(reads) = &self.reads {
            reads.fetch_add(1, Ordering::Relaxed);
            return self.inner.routing_state();
        }
        // Answer from the inner so `PANIC_STATUS` trips only a caller's own `status()` read,
        // not the `is_healthy()` call in the field-by-field build below.
        if self.panic_on.is_some() {
            return self.inner.routing_state();
        }
        RoutingState {
            healthy: self.is_healthy(),
            can_execute: self.circuit_breaker_can_execute(),
            load: self.load(),
            processed: self.processed_requests(),
            overloaded: self.is_overloaded(),
            stalled: self.stall_reason().is_some(),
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
        self.check_panic(PANIC_METADATA, "custom worker metadata() panicked");
        if let Some(reads) = &self.metadata_reads {
            reads.fetch_add(1, Ordering::Relaxed);
        }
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

#[derive(Debug)]
struct BareCustomWorker {
    metadata: WorkerMetadata,
    resilience: ResolvedResilience,
    client: Arc<reqwest::Client>,
}

/// Drops `worker` after copying its metadata so no `BasicWorker` runtime or `LoadKey` remains live.
pub fn bare_custom_worker(worker: BasicWorker) -> Arc<dyn Worker> {
    let metadata = worker.metadata().clone();
    let resilience = worker.resilience().clone();
    let client = worker.http_client();
    drop(worker);
    Arc::new(BareCustomWorker {
        metadata,
        resilience,
        client,
    })
}

#[async_trait]
impl Worker for BareCustomWorker {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn url(&self) -> &str {
        &self.metadata.spec.url
    }

    fn api_key(&self) -> Option<&String> {
        None
    }

    fn worker_type(&self) -> &WorkerType {
        &self.metadata.spec.worker_type
    }

    fn connection_mode(&self) -> &ConnectionMode {
        &self.metadata.spec.connection_mode
    }

    fn status(&self) -> WorkerStatus {
        WorkerStatus::Ready
    }

    fn set_status(&self, _: WorkerStatus) {}

    fn load(&self) -> usize {
        0
    }

    fn increment_load(&self) {}

    fn decrement_load(&self) {}

    fn routing_key_load(&self) -> usize {
        0
    }

    fn routing_key_inflight(&self, _: &str) -> usize {
        0
    }

    fn increment_routing_key_load(&self, _: &str) {}

    fn decrement_routing_key_load(&self, _: &str) {}

    fn processed_requests(&self) -> usize {
        0
    }

    fn increment_processed(&self) {}

    fn metadata(&self) -> &WorkerMetadata {
        &self.metadata
    }

    fn circuit_breaker_state(&self) -> CircuitState {
        CircuitState::Closed
    }

    fn circuit_breaker_can_execute(&self) -> bool {
        true
    }

    fn record_circuit_breaker_outcome(&self, _: bool) {}

    fn resilience(&self) -> &ResolvedResilience {
        &self.resilience
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        Arc::clone(&self.client)
    }

    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        Some(Arc::clone(&self.client))
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        Ok(())
    }

    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        Ok(None)
    }
}

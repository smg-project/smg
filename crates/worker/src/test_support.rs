use std::{
    any::Any,
    collections::HashMap,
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

/// Bound but never listening: connections are refused and the port stays taken. Keep it in a named
/// binding; a `_` pattern or temporary drops it and frees the port.
#[must_use = "the address is refused only while this value lives"]
pub struct RefusedAddress {
    reservation: TcpSocket,
    addr: SocketAddr,
}

impl RefusedAddress {
    #[expect(
        clippy::expect_used,
        reason = "a test fixture: a loopback socket the system cannot give is a test failure"
    )]
    pub fn reserve() -> Self {
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("a loopback port of the system's choice");
        let addr = socket.local_addr().expect("the bound address");
        Self {
            reservation: socket,
            addr,
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "a test fixture: a reserved socket that cannot listen is a test failure"
    )]
    pub fn listen(self) -> TcpListener {
        self.reservation
            .listen(1024)
            .expect("the reserved socket listens")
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

#[cfg(unix)]
impl RefusedAddress {
    #[expect(
        clippy::expect_used,
        reason = "a test fixture: a loopback socket the system cannot give is a test failure"
    )]
    pub fn reserve_shared() -> Self {
        let socket = Self::sharing_socket();
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("a loopback port of the system's choice");
        let addr = socket.local_addr().expect("the bound address");
        Self {
            reservation: socket,
            addr,
        }
    }

    /// The previous listener must be dropped first: two alive at once are not refused and share the
    /// connections.
    #[expect(
        clippy::expect_used,
        reason = "a test fixture: a shared port that takes no listener is a test failure"
    )]
    pub fn listen_shared(&self) -> TcpListener {
        let socket = Self::sharing_socket();
        socket
            .bind(self.addr)
            .expect("a port reserved by `reserve_shared`");
        socket.listen(1024).expect("the sharing socket listens")
    }

    #[expect(
        clippy::expect_used,
        reason = "a test fixture: a socket the system cannot give is a test failure"
    )]
    fn sharing_socket() -> TcpSocket {
        let socket = TcpSocket::new_v4().expect("a TCP socket");
        socket
            .set_reuseport(true)
            .expect("a socket that shares its port");
        socket
    }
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
    use std::io::ErrorKind;

    use super::RefusedAddress;

    #[tokio::test]
    async fn the_address_refuses_connections_and_keeps_its_port() {
        let refused = RefusedAddress::reserve();
        let error = tokio::net::TcpStream::connect(refused.addr())
            .await
            .expect_err("nothing answers there");
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");
        let taken = std::net::TcpListener::bind(refused.addr()).expect_err("the port is held");
        assert_eq!(taken.kind(), ErrorKind::AddrInUse, "{taken}");
        assert_eq!(
            refused.http_url(),
            format!("http://127.0.0.1:{}", refused.port())
        );
    }

    #[tokio::test]
    async fn the_reserved_socket_listens_on_its_own_address() {
        let refused = RefusedAddress::reserve();
        let addr = refused.addr();
        let error = tokio::net::TcpStream::connect(addr)
            .await
            .expect_err("nothing answers there yet");
        assert_eq!(error.kind(), ErrorKind::ConnectionRefused, "{error}");

        let listener = refused.listen();
        assert_eq!(listener.local_addr().expect("the listener's address"), addr);
        let (accepted, connected) =
            tokio::join!(listener.accept(), tokio::net::TcpStream::connect(addr));
        accepted.expect("the listener accepts");
        connected.expect("the connection is answered");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_shared_reservation_is_refused_between_its_listeners() {
        let reserved = RefusedAddress::reserve_shared();
        let addr = reserved.addr();
        for life in 0..2 {
            let error = tokio::net::TcpStream::connect(addr)
                .await
                .expect_err("nothing listens there");
            assert_eq!(
                error.kind(),
                ErrorKind::ConnectionRefused,
                "before life {life}: {error}"
            );
            let taken = std::net::TcpListener::bind(addr).expect_err("the port is held");
            assert_eq!(
                taken.kind(),
                ErrorKind::AddrInUse,
                "before life {life}: {taken}"
            );

            let listener = reserved.listen_shared();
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

    #[cfg(unix)]
    #[test]
    fn shared_reservations_alive_together_hold_distinct_ports() {
        let reserved: Vec<RefusedAddress> =
            (0..256).map(|_| RefusedAddress::reserve_shared()).collect();
        let ports: std::collections::HashSet<u16> =
            reserved.iter().map(RefusedAddress::port).collect();
        assert_eq!(
            ports.len(),
            reserved.len(),
            "two reservations hold one port"
        );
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

/// [`NoEngine`] behind a certificate this side refuses
/// ([`EngineConnection::peer_refusal`]): what a test hands a worker that the
/// rules for its engine's certificate turn away.
#[derive(Debug, Default)]
pub struct RefusedEngine;

#[async_trait]
impl EngineConnection for RefusedEngine {
    fn carries_admin_calls(&self) -> bool {
        NoEngine.carries_admin_calls()
    }

    fn is_alive(&self) -> bool {
        NoEngine.is_alive()
    }

    fn peer_refusal(&self) -> Option<&'static str> {
        Some("denied")
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        NoEngine.health_answer().await
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        NoEngine.get_loads().await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.flush_cache(timeout_s).await
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.start_profile(options).await
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        NoEngine.stop_profile().await
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        NoEngine.model_labels().await
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        NoEngine.server_labels().await
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        NoEngine.subscribe_kv_events(start_seq).await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        NoEngine.subscribe_load_records().await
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
}

impl CountingConnector {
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

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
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
}

struct DownLoadSource;

#[async_trait]
impl LoadSource for DownLoadSource {
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        Err(tonic::Status::unavailable("the load service is down"))
    }
}

impl ScriptedConnector {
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

#[derive(Debug)]
struct UnobservableWorker {
    inner: Arc<dyn Worker>,
    url_reads: Option<Arc<AtomicUsize>>,
    hide_runtime: bool,
    reads: Option<Arc<AtomicUsize>>,
}

pub fn without_runtime_state(worker: Arc<dyn Worker>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: None,
        hide_runtime: true,
        reads: None,
    })
}

pub fn counting_url_reads(worker: Arc<dyn Worker>, reads: Arc<AtomicUsize>) -> Arc<dyn Worker> {
    Arc::new(UnobservableWorker {
        inner: worker,
        url_reads: Some(reads),
        hide_runtime: false,
        reads: None,
    })
}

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

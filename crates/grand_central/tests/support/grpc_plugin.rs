//! Each in-process `PolicyPlugin` has its own runtime so the test thread can make decisions.
//! Change the [`Script`] between decisions and inspect received messages in [`Seen`].

use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use rustls::crypto::ring;
use smg_grand_central::service::proto::{
    self,
    decline::Reason,
    policy_plugin_server::{PolicyPlugin, PolicyPluginServer},
};
use tokio::{
    net::{TcpListener, UnixListener},
    sync::{mpsc, Semaphore},
    task::JoinSet,
};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream, UnixListenerStream};
use tonic::{
    transport::{Certificate, Identity, Server, ServerTlsConfig},
    Request, Response, Status, Streaming,
};

pub const FILTER: u32 = proto::Stage::Filter as u32;
pub const SCORE: u32 = proto::Stage::Score as u32;
pub const PICK: u32 = proto::Stage::Pick as u32;
pub const ALL: u32 = FILTER | SCORE | PICK;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Behaviour {
    /// Filter for health, score lower as in-flight counts rise and pick the least busy survivor.
    /// For pick alone, take the lowest nonnegative combined score to differ from the native picker.
    #[default]
    Honest,
    /// Keep and pick only row 0, the busiest here. With all stages native, the least busy row wins.
    KeepFirst,
    /// More in-flight requests score higher, reversing the built-in scorer's preference.
    ScoreMostLoaded,
    /// Honest scores with a tie band in thousandths.
    ScoreBand(u16),
    /// Declines these stages for this reason and answers the rest.
    Decline { stages: u32, reason: i32 },
    /// Send a reply with no stage answers.
    Unanswered,
    /// Leave the stream open without replying to the frame.
    Silent,
    /// Name the first position past the pool and omit the pick.
    SurvivorOutOfRange,
    /// Repeat position 0 and omit the pick.
    SurvivorTwice,
    /// One score too few.
    ScoreCount,
    /// Replace only the first score with NaN, if present.
    ScoreNan,
    /// Pair honest scores with a NaN tie band.
    BandNan,
    /// A finite tie band above the maximum of 1.
    BandAboveOne,
    /// A finite tie band below the minimum of 0.
    BandBelowZero,
    /// Send a tie band even though the scorer declined as not applicable.
    BandWithScoreDecline,
    /// Send a tie band without scores or a decline.
    BandWithoutScores,
    /// Keep row 0 alone but pick row 1.
    PickOutsideOwnSurvivors,
    /// Asked for the pick alone: a row the frame marked as dropped.
    PickDroppedRow,
    /// Asked at the open: always position 0, whatever the filters do later.
    PickFirst,
    /// Declines the filter and fills its field too.
    DeclinedAndAnswered,
    /// End the response stream in place of a decision. See `Script::end_status`.
    EndStream,
}

/// Hold hello acks so the test controls which stream settles first, even under load.
#[derive(Clone, Debug)]
pub struct Gate(Arc<Semaphore>);

impl Default for Gate {
    fn default() -> Self {
        Self(Arc::new(Semaphore::new(0)))
    }
}

impl Gate {
    /// Every ack that waits here goes, and a later one does not wait.
    pub fn open(&self) {
        self.0.close();
    }

    async fn opened(&self) {
        // Opening the gate closes the semaphore, waking waiters without granting permits.
        let _ = self.0.acquire().await;
    }
}

#[derive(Clone, Debug)]
pub struct Script {
    pub behaviour: Behaviour,
    /// Delay before a decision reply or `EndStream`.
    pub delay: Duration,
    /// Delay before the hello ack, followed by any wait on `hello_gate`.
    pub hello_delay: Duration,
    pub hello_gate: Option<Gate>,
    pub ack_ok: bool,
    pub ack_error: String,
    pub ack_protocol: u32,
    pub implements: u32,
    /// Counter increments every answer carries.
    pub counters: Vec<(u32, u64)>,
    /// Skip frames and events in `Seen` but keep hellos. Benchmarks can send millions of frames.
    pub forget: bool,
    /// With `EndStream`, send this error on `Decide` if nonempty, else end cleanly.
    pub end_status: String,
    /// If nonempty, return these words in the `Observe` Ack on the next message.
    pub observe_ack: String,
}

impl Default for Script {
    fn default() -> Self {
        Self {
            behaviour: Behaviour::Honest,
            delay: Duration::ZERO,
            hello_delay: Duration::ZERO,
            hello_gate: None,
            ack_ok: true,
            ack_error: String::new(),
            ack_protocol: 1,
            implements: ALL,
            counters: Vec::new(),
            forget: false,
            end_status: String::new(),
            observe_ack: String::new(),
        }
    }
}

#[derive(Debug, Default)]
pub struct Seen {
    pub hellos: Vec<proto::PluginHello>,
    pub frames: Vec<proto::PluginDecide>,
    pub observe_hellos: Vec<proto::PluginHello>,
    pub events: Vec<proto::LifecycleEvent>,
    /// `Decide` tasks that exit the loop, excluding the early return for `EndStream`.
    pub ended_streams: u32,
    /// `Observe` calls acknowledged at end of input, excluding early error Acks.
    pub acked_observes: u32,
}

#[derive(Clone, Default)]
struct Shared {
    script: Arc<Mutex<Script>>,
    seen: Arc<Mutex<Seen>>,
    /// One task per `Decide` stream, gone with the served plugin.
    streams: Arc<Mutex<JoinSet<()>>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn healthy(c: &proto::Candidate) -> bool {
    c.health & (proto::HealthFlag::Healthy as u32) != 0
}

fn honest(frame: &proto::PluginDecide) -> proto::PluginDecision {
    let asked = frame.stages;
    let pick_only = !frame.scores_in.is_empty();
    let survivors: Vec<u32> = frame
        .candidates
        .iter()
        .enumerate()
        .filter(|(i, c)| {
            if pick_only {
                frame.scores_in.get(*i).is_some_and(|s| *s >= 0.0)
            } else {
                asked & FILTER == 0 || healthy(c)
            }
        })
        .map(|(i, _)| i as u32)
        .collect();
    let pick = if pick_only {
        survivors
            .iter()
            .copied()
            .min_by(|a, b| frame.scores_in[*a as usize].total_cmp(&frame.scores_in[*b as usize]))
    } else {
        survivors
            .iter()
            .copied()
            .min_by_key(|i| frame.candidates[*i as usize].in_flight)
    };
    let mut plugin_decision = proto::PluginDecision::default();
    plugin_decision.decision_id = frame.decision_id;
    plugin_decision.survivors = (asked & FILTER != 0).then_some({
        let mut built = proto::Survivors::default();
        built.positions = survivors;
        built
    });
    plugin_decision.scores = if asked & SCORE != 0 {
        frame
            .candidates
            .iter()
            .map(|c| 1.0 / (1.0 + c.in_flight as f32))
            .collect()
    } else {
        Vec::new()
    };
    plugin_decision.pick = if asked & PICK != 0 { pick } else { None };
    plugin_decision.decline = None;
    plugin_decision.counters = Vec::new();
    plugin_decision.tie_band = None;
    plugin_decision
}

fn answer(frame: &proto::PluginDecide, script: &Script) -> Option<proto::PluginDecision> {
    let count = frame.candidates.len() as u32;
    let mut out = honest(frame);
    match script.behaviour {
        Behaviour::Honest => {}
        Behaviour::KeepFirst => {
            if out.survivors.is_some() {
                out.survivors = Some({
                    let mut survivors = proto::Survivors::default();
                    survivors.positions = vec![0];
                    survivors
                });
            }
            if out.pick.is_some() {
                out.pick = Some(0);
            }
        }
        Behaviour::ScoreMostLoaded => {
            let most = frame
                .candidates
                .iter()
                .map(|c| c.in_flight)
                .max()
                .unwrap_or(1)
                .max(1);
            for (score, c) in out.scores.iter_mut().zip(&frame.candidates) {
                *score = c.in_flight as f32 / most as f32;
            }
        }
        Behaviour::ScoreBand(band) => out.tie_band = Some(f32::from(band) / 1_000.0),
        Behaviour::Decline { stages, reason } => {
            if stages & FILTER != 0 {
                out.survivors = None;
            }
            if stages & SCORE != 0 {
                out.scores.clear();
            }
            if stages & PICK != 0 {
                out.pick = None;
            }
            out.decline = Some({
                let mut decline = proto::Decline::default();
                decline.stage = stages;
                decline.reason = reason;
                "scripted".clone_into(&mut decline.detail);
                decline
            });
        }
        Behaviour::Unanswered => {
            out.survivors = None;
            out.scores.clear();
            out.pick = None;
        }
        Behaviour::Silent | Behaviour::EndStream => return None,
        Behaviour::SurvivorOutOfRange => {
            out.survivors = Some({
                let mut survivors = proto::Survivors::default();
                survivors.positions = vec![count];
                survivors
            });
            out.pick = None;
        }
        Behaviour::SurvivorTwice => {
            out.survivors = Some({
                let mut survivors = proto::Survivors::default();
                survivors.positions = vec![0, 0];
                survivors
            });
            out.pick = None;
        }
        Behaviour::ScoreCount => {
            out.scores.pop();
        }
        Behaviour::ScoreNan => {
            if let Some(first) = out.scores.first_mut() {
                *first = f32::NAN;
            }
        }
        Behaviour::BandNan => out.tie_band = Some(f32::NAN),
        Behaviour::BandAboveOne => out.tie_band = Some(1.375),
        Behaviour::BandBelowZero => out.tie_band = Some(-0.375),
        Behaviour::BandWithScoreDecline => {
            out.scores.clear();
            out.tie_band = Some(0.0625);
            out.decline = Some({
                let mut decline = proto::Decline::default();
                decline.stage = SCORE;
                decline.reason = Reason::NotApplicable as i32;
                decline.detail = String::new();
                decline
            });
        }
        Behaviour::BandWithoutScores => {
            out.scores.clear();
            out.tie_band = Some(0.8125);
        }
        Behaviour::PickOutsideOwnSurvivors => {
            out.survivors = Some({
                let mut survivors = proto::Survivors::default();
                survivors.positions = vec![0];
                survivors
            });
            out.pick = Some(1);
        }
        Behaviour::PickDroppedRow => {
            out.pick = frame
                .scores_in
                .iter()
                .position(|s| *s < 0.0)
                .map(|i| i as u32);
        }
        Behaviour::PickFirst => {
            out.pick = Some(0);
        }
        Behaviour::DeclinedAndAnswered => {
            out.decline = Some({
                let mut decline = proto::Decline::default();
                decline.stage = FILTER;
                decline.reason = Reason::NotApplicable as i32;
                decline.detail = String::new();
                decline
            });
        }
    }
    out.counters = script
        .counters
        .iter()
        .map(|(id, by)| {
            let mut counter_delta = proto::CounterDelta::default();
            counter_delta.id = *id;
            counter_delta.by = *by;
            counter_delta
        })
        .collect();
    Some(out)
}

/// The timer rounds up to whole milliseconds, so even a zero sleep could cost 1 ms.
async fn pause(delay: Duration) {
    if !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
}

#[tonic::async_trait]
impl PolicyPlugin for Shared {
    type DecideStream = ReceiverStream<Result<proto::PluginResponse, Status>>;

    async fn decide(
        &self,
        request: Request<Streaming<proto::PluginRequest>>,
    ) -> Result<Response<Self::DecideStream>, Status> {
        let mut inbound = request.into_inner();
        let (tx, rx) = mpsc::channel(16);
        let shared = self.clone();
        lock(&self.streams).spawn(async move {
            while let Ok(Some(message)) = inbound.message().await {
                let script = lock(&shared.script).clone();
                match message.request {
                    Some(proto::plugin_request::Request::Hello(hello)) => {
                        lock(&shared.seen).hellos.push(hello);
                        pause(script.hello_delay).await;
                        if let Some(gate) = &script.hello_gate {
                            gate.opened().await;
                        }
                        let mut ack = proto::PluginHelloAck::default();
                        ack.protocol = script.ack_protocol;
                        ack.ok = script.ack_ok;
                        ack.error = script.ack_error.clone();
                        ack.stages = script.implements;
                        let response = {
                            let mut built = proto::PluginResponse::default();
                            built.response = Some(proto::plugin_response::Response::Hello(ack));
                            built
                        };
                        if tx.send(Ok(response)).await.is_err() {
                            break;
                        }
                    }
                    Some(proto::plugin_request::Request::Decide(frame)) => {
                        let answered = answer(&frame, &script);
                        if !script.forget {
                            lock(&shared.seen).frames.push(frame);
                        }
                        if script.behaviour == Behaviour::EndStream {
                            // Dropping the sender ends the response stream.
                            pause(script.delay).await;
                            if !script.end_status.is_empty() {
                                let status = Status::internal(script.end_status);
                                let _ = tx.send(Err(status)).await;
                            }
                            return;
                        }
                        let Some(decision) = answered else {
                            continue;
                        };
                        pause(script.delay).await;
                        let response = {
                            let mut built = proto::PluginResponse::default();
                            built.response =
                                Some(proto::plugin_response::Response::Decision(decision));
                            built
                        };
                        if tx.send(Ok(response)).await.is_err() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            lock(&shared.seen).ended_streams += 1;
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }

    async fn observe(
        &self,
        request: Request<Streaming<proto::ObserveRequest>>,
    ) -> Result<Response<proto::Ack>, Status> {
        let mut inbound = request.into_inner();
        let mut frames = 0;
        while let Some(message) = inbound.message().await? {
            frames += 1;
            match message.request {
                Some(proto::observe_request::Request::Hello(hello)) => {
                    lock(&self.seen).observe_hellos.push(hello);
                }
                Some(proto::observe_request::Request::Event(event))
                    if !lock(&self.script).forget =>
                {
                    lock(&self.seen).events.push(event);
                }
                _ => {}
            }
            let words = lock(&self.script).observe_ack.clone();
            if !words.is_empty() {
                return Ok(Response::new({
                    let mut ack = proto::Ack::default();
                    ack.frames = frames;
                    ack.accepted = frames;
                    ack.error = words;
                    ack
                }));
            }
        }
        lock(&self.seen).acked_observes += 1;
        Ok(Response::new({
            let mut ack = proto::Ack::default();
            ack.frames = frames;
            ack.accepted = frames;
            ack.error = String::new();
            ack
        }))
    }
}

/// Server identity and the CA that signs client certificates, all in PEM.
pub struct ServerTls {
    pub cert_pem: String,
    pub key_pem: String,
    pub client_ca_pem: String,
}

/// One served plugin; dropped, its server and every stream go.
pub struct TestPlugin {
    /// The Unix socket's path (empty for the TLS server).
    pub socket: PathBuf,
    /// The TLS server's address.
    pub address: Option<SocketAddr>,
    shared: Shared,
    _dir: tempfile::TempDir,
    runtime: Option<tokio::runtime::Runtime>,
}

impl TestPlugin {
    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("the test plugin's runtime")
    }

    /// Serves a plugin on a Unix socket in a fresh directory.
    pub fn serve() -> Self {
        let dir = tempfile::tempdir().expect("a directory for the socket");
        let socket = dir.path().join("plugin.sock");
        let runtime = Self::runtime();
        let shared = Shared::default();
        let listener = {
            let _guard = runtime.enter();
            UnixListener::bind(&socket).expect("the socket binds")
        };
        let service = PolicyPluginServer::new(shared.clone());
        runtime.spawn(async move {
            let _ = Server::builder()
                .add_service(service)
                .serve_with_incoming(UnixListenerStream::new(listener))
                .await;
        });
        Self {
            socket,
            address: None,
            shared,
            _dir: dir,
            runtime: Some(runtime),
        }
    }

    /// Serves a plugin on a loopback port under mutual TLS.
    pub fn serve_tls(tls: &ServerTls) -> Self {
        // The process TLS provider, as a served plugin installs its own.
        let _ = ring::default_provider().install_default();
        let dir = tempfile::tempdir().expect("a directory");
        let runtime = Self::runtime();
        let shared = Shared::default();
        let listener = runtime
            .block_on(TcpListener::bind("127.0.0.1:0"))
            .expect("a loopback port");
        let address = listener.local_addr().expect("the bound address");
        let config = ServerTlsConfig::new()
            .identity(Identity::from_pem(&tls.cert_pem, &tls.key_pem))
            .client_ca_root(Certificate::from_pem(&tls.client_ca_pem));
        let service = PolicyPluginServer::new(shared.clone());
        runtime.spawn(async move {
            let _ = Server::builder()
                .tls_config(config)
                .expect("the server's TLS configuration")
                .add_service(service)
                .serve_with_incoming(TcpListenerStream::new(listener))
                .await;
        });
        Self {
            socket: PathBuf::new(),
            address: Some(address),
            shared,
            _dir: dir,
            runtime: Some(runtime),
        }
    }

    /// Changes how the plugin answers from the next frame on.
    pub fn script(&self, change: impl FnOnce(&mut Script)) {
        change(&mut lock(&self.shared.script));
    }

    pub fn behave(&self, behaviour: Behaviour) {
        self.script(|s| s.behaviour = behaviour);
    }

    pub fn seen(&self) -> MutexGuard<'_, Seen> {
        lock(&self.shared.seen)
    }

    pub fn frames(&self) -> usize {
        self.seen().frames.len()
    }

    /// Stops the server: every stream ends and the socket refuses.
    pub fn stop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
        if !self.socket.as_os_str().is_empty() {
            let _ = std::fs::remove_file(&self.socket);
        }
    }
}

impl Drop for TestPlugin {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Requested sleeps total at most five seconds. Elapsed time may be longer.
pub fn eventually(mut ready: impl FnMut() -> bool) -> bool {
    for _ in 0..5_000 {
        if ready() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    ready()
}

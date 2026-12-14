//! The processes of a fault case, each ended when it is dropped.

use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs::File,
    future::Future,
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener},
    os::unix::process::ExitStatusExt,
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::Bytes,
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode, Uri},
    routing::{get, post},
    Router,
};
use openai_protocol::worker::RuntimeType;
use parking_lot::Mutex;
use prost_types::Timestamp;
use rustix::process::Signal;
use serde_json::{json, Value};
use smg_grand_central::{
    engine::fingerprint,
    service::{
        elector::ElectionSettings,
        proto::{
            self, explain_request::Key, grand_central_client::GrandCentralClient,
            register_worker_request::Mode, snapshot_request::Slice,
            worker_event::Event as WorkerEvent,
        },
    },
};
use smg_worker::connection::client_factory::worker_client_builder;
use tokio::{
    net::TcpListener as Listener, sync::oneshot, task::JoinSet, time::Instant as TokioInstant,
};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Request};

use crate::{
    load::MODEL,
    net::{http_get, loopback},
    pair,
    replicas::{lease_dir, Lease, Record, Replica, ROOM},
};

/// The leader's address and the standby's: replicas of one lease listen on
/// one replication port, each at an address of its own.
const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));

const OPERATOR: &str = "faults-operator";

/// A wait's step.
pub const PACE: Duration = Duration::from_millis(10);

/// A proxy, and the keys a gateway would ask its callers for.
const NOT_HANDED: [&str; 10] = [
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "SMG_API_KEY",
    "SMG_API_KEY_FILE",
    "SMG_TENANT_API_KEYS",
    "SMG_TENANT_API_KEYS_FILE",
];

/// A program's port is picked free and bound by the program a moment later.
/// Another process can take it between the two: the program then fails its
/// bind with these words, and starts again on another port, this many times.
const PORT_TAKEN: &str = "Address already in use";
const START_TRIES: u32 = 3;

/// The gateway and the mock worker: the programs `SMG_GATEWAY_BIN` and
/// `SMG_MOCK_WORKER_BIN` name, or else `smg` and `mock-worker` beside this
/// package's controller binary, where `cargo build -p smg -p mock-worker`
/// puts them.
pub struct Programs {
    gateway: PathBuf,
    mock_worker: PathBuf,
}

impl Programs {
    pub fn find() -> Result<Self, String> {
        let built = Path::new(env!("CARGO_BIN_EXE_smg-grand-central"))
            .parent()
            .ok_or("the controller binary stands in no folder")?;
        let program = |variable: &str, name: &str| {
            let path = std::env::var_os(variable).map_or_else(|| built.join(name), PathBuf::from);
            if path.is_file() {
                Ok(path)
            } else {
                Err(format!(
                    "no {name} at {}: build it (cargo build -p smg -p mock-worker) or name it in {variable}",
                    path.display()
                ))
            }
        };
        Ok(Self {
            gateway: program("SMG_GATEWAY_BIN", "smg")?,
            mock_worker: program("SMG_MOCK_WORKER_BIN", "mock-worker")?,
        })
    }
}

struct Process {
    child: Child,
    log: PathBuf,
}

impl Process {
    fn spawn(mut command: Command, log: &Path) -> Result<Self, String> {
        let out = File::create(log).map_err(|error| format!("{}: {error}", log.display()))?;
        let err = out.try_clone().map_err(|error| error.to_string())?;
        for variable in NOT_HANDED {
            command.env_remove(variable);
        }
        let child = command
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .spawn()
            .map_err(|error| format!("{:?}: {error}", command.get_program()))?;
        Ok(Self {
            child,
            log: log.to_owned(),
        })
    }

    fn tail(&self) -> String {
        let text = std::fs::read_to_string(&self.log).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        lines[lines.len().saturating_sub(20)..].join("\n")
    }

    async fn until(
        &mut self,
        addr: SocketAddr,
        path: &str,
        mut ready: impl FnMut(u16, &str) -> bool,
    ) -> Result<(), String> {
        let started = Instant::now();
        loop {
            if let Ok((status, body)) = http_get(addr, path).await {
                if ready(status, &body) {
                    return Ok(());
                }
            }
            if let Ok(Some(status)) = self.child.try_wait() {
                return Err(format!(
                    "{} ended ({status}):\n{}",
                    self.log.display(),
                    self.tail()
                ));
            }
            if started.elapsed() > ROOM {
                return Err(format!(
                    "{path} at {addr} not ready in {ROOM:?}:\n{}",
                    self.tail()
                ));
            }
            tokio::time::sleep(PACE).await;
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> Result<u16, String> {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .map_err(|error| format!("a free port: {error}"))
}

/// `start` once, and again where its program found its port taken.
async fn on_free_ports<T, F>(mut start: impl FnMut() -> F) -> Result<T, String>
where
    F: Future<Output = Result<T, String>>,
{
    let mut tries = 1;
    loop {
        match start().await {
            Err(error) if error.contains(PORT_TAKEN) && tries < START_TRIES => tries += 1,
            started => return started,
        }
    }
}

/// An HTTP worker that holds each request for a fixed time.
pub struct MockWorker {
    addr: SocketAddr,
    url: String,
    admin: SocketAddr,
    name_on_admin: String,
    hold: Duration,
    _process: Process,
}

impl MockWorker {
    /// Returns once the worker's own admin API names its port, which it does
    /// only once bound: a process on a taken port is not taken for it.
    pub async fn start(programs: &Programs, hold: Duration, log: &Path) -> Result<Self, String> {
        on_free_ports(|| async {
            let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, free_port()?));
            let admin = SocketAddr::from((Ipv4Addr::LOCALHOST, free_port()?));
            Self::start_at(programs, hold, addr, admin, log).await
        })
        .await
    }

    async fn start_at(
        programs: &Programs,
        hold: Duration,
        addr: SocketAddr,
        admin: SocketAddr,
        log: &Path,
    ) -> Result<Self, String> {
        let mut command = Command::new(&programs.mock_worker);
        command
            .args(["--host", "127.0.0.1"])
            .args([
                "--http-base-port",
                &addr.port().to_string(),
                "--http-count",
                "1",
            ])
            .args(["--admin-port", &admin.port().to_string()])
            .args(["--gen-ms", &hold.as_millis().to_string()]);
        let mut process = Process::spawn(command, log)?;
        let name_on_admin = format!("http:{}", addr.port());
        let named = format!("\"{name_on_admin}\"");
        process
            .until(admin, "/admin/fleet", |status, body| {
                status == 200 && body.contains(&named)
            })
            .await?;
        process
            .until(addr, "/health", |status, _| status == 200)
            .await?;
        Ok(Self {
            addr,
            url: format!("http://{addr}"),
            admin,
            name_on_admin,
            hold,
            _process: process,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    async fn records(&self) -> Result<Vec<Value>, String> {
        let path = format!("/admin/received/{}", self.name_on_admin);
        let (status, body) = http_get(self.admin, &path).await?;
        if status != 200 {
            return Err(format!("{path} answered {status}: {body}"));
        }
        #[derive(serde::Deserialize)]
        struct Page {
            records: Vec<Value>,
        }
        serde_json::from_str::<Page>(&body)
            .map(|page| page.records)
            .map_err(|error| format!("{path}: {error}"))
    }

    async fn receipts(&self, started_micros: Option<i64>) -> Result<Vec<(usize, i64)>, String> {
        let started = started_micros.ok_or("worker has no registration")?;
        dated_receipts(&self.records().await?, started)
    }

    /// When each request reached the worker, by its receipts.
    pub async fn arrivals(&self) -> Result<Arrivals, String> {
        let records = self.records().await?;
        let at = records
            .iter()
            .map(|receipt| {
                receipt["arrived_unix_ns"]
                    .as_u64()
                    .map(|nanos| UNIX_EPOCH + Duration::from_nanos(nanos))
                    .ok_or_else(|| format!("a receipt with no arrival: {receipt}"))
            })
            .collect::<Result<_, _>>()?;
        Ok(Arrivals {
            at,
            hold: self.hold,
        })
    }
}

fn dated_receipts(records: &[Value], started_micros: i64) -> Result<Vec<(usize, i64)>, String> {
    records
        .iter()
        .map(|receipt| {
            let arrived = receipt["arrived_unix_ns"]
                .as_i64()
                .ok_or_else(|| format!("an undated request: {receipt}"))?
                / 1_000;
            if arrived < started_micros {
                return Err(format!(
                    "request before registration at {started_micros}: {receipt}"
                ));
            }
            let id = receipt["x_request_id"]
                .as_str()
                .and_then(|id| id.parse().ok())
                .ok_or_else(|| format!("an unnumbered request: {receipt}"))?;
            Ok((id, arrived))
        })
        .collect()
}

/// The requests that reached one worker, each held there for `hold`.
pub struct Arrivals {
    at: Vec<SystemTime>,
    hold: Duration,
}

impl Arrivals {
    /// The requests of workers that hold each for one time, as one worker's.
    pub fn of_fleet(workers: Vec<Self>) -> Self {
        let hold = workers.first().map_or(Duration::ZERO, |worker| worker.hold);
        let at = workers.into_iter().flat_map(|worker| worker.at).collect();
        Self { at, hold }
    }

    /// The most requests held at once between `from` and `to`: those that
    /// arrived within one hold, less any still writing its answer past it.
    pub fn peak(&self, from: SystemTime, to: SystemTime) -> usize {
        let held_at = |instant: SystemTime| {
            self.at
                .iter()
                .filter(|arrived| **arrived <= instant && instant < **arrived + self.hold)
                .count()
        };
        self.at
            .iter()
            .copied()
            .filter(|arrived| (from..to).contains(arrived))
            .chain([from])
            .map(held_at)
            .max()
            .unwrap_or(0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Arrive(usize),
    Answer(usize),
    Overload,
    Change,
    Listed(usize),
    Left(usize),
}

#[derive(Clone, Copy)]
pub enum Receipt {
    FirstSince(usize),
    Held(usize),
}

pub trait LoadClient {
    fn gateway(&self, request: usize) -> &str;
    fn received(&self, request: usize, worker: &str) -> bool;
}

#[derive(Default)]
pub struct History {
    events: Vec<Event>,
    receipts: Vec<(usize, i64)>,
    running: usize,
    failure: Option<String>,
    paused: Option<HashMap<usize, oneshot::Sender<()>>>,
}

impl History {
    fn start_registration(&self, now: impl FnOnce() -> i64) -> Result<i64, String> {
        if let Some(id) = self.request_ids().next() {
            return Err(format!("request {id} arrived before registration started"));
        }
        Ok(now())
    }

    pub fn receipts(&self) -> &[(usize, i64)] {
        &self.receipts
    }

    fn request_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.events.iter().filter_map(|event| match event {
            Event::Arrive(id) => Some(*id),
            _ => None,
        })
    }

    fn running(&self) -> usize {
        self.running
    }

    fn pending(&self) -> Result<usize, String> {
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        Ok(self.running())
    }

    // Returning a body frees the worker slot. Only the client can confirm delivery.
    fn settled(
        &self,
        held: Option<usize>,
        received: impl Fn(usize) -> bool,
    ) -> Result<bool, String> {
        let missing = self.request_ids().filter(|&id| !received(id));
        Ok(self.pending()? == usize::from(held.is_some()) && missing.eq(held))
    }

    fn arrive(&mut self, id: usize) -> Option<oneshot::Receiver<()>> {
        self.running += 1;
        self.events.push(Event::Arrive(id));
        let paused = self.paused.as_mut()?;
        let (release, wait) = oneshot::channel();
        paused.insert(id, release);
        Some(wait)
    }

    fn finish(&mut self, id: usize, failure: Option<String>) {
        self.running -= 1;
        if let Some(paused) = &mut self.paused {
            paused.remove(&id);
        }
        if let Some(cause) = failure {
            self.failure
                .get_or_insert_with(|| format!("request {id} failed: {cause}"));
        } else {
            self.events.push(Event::Answer(id));
        }
    }

    fn pause(&mut self) {
        self.paused = Some(HashMap::new());
    }

    fn accepts(&self, id: usize, receipt: Receipt) -> bool {
        match receipt {
            Receipt::FirstSince(first) => id >= first,
            Receipt::Held(_) => self
                .paused
                .as_ref()
                .is_some_and(|held| held.contains_key(&id)),
        }
    }

    fn take_held(&mut self, id: usize) -> Result<oneshot::Sender<()>, String> {
        self.pending()?;
        self.paused
            .as_mut()
            .and_then(|held| held.remove(&id))
            .ok_or_else(|| format!("no answer held for request {id}"))
    }

    fn release(&mut self, id: usize) -> Result<(), String> {
        self.take_held(id)?
            .send(())
            .map_err(|()| format!("request {id} ended while its answer was held"))
    }

    fn release_except(&mut self, last: usize) -> Result<oneshot::Sender<()>, String> {
        let last = self.take_held(last)?;
        for (id, release) in self.paused.take().expect("answers held across departure") {
            release
                .send(())
                .map_err(|()| format!("request {id} ended while its answer was held"))?;
        }
        Ok(last)
    }

    // The controller limit holds from the first request to the last answer.
    // Only the overload before we pause replies can prove the load filled a worker.
    pub fn peaks(&self, local: &HashSet<usize>) -> Result<(usize, usize), String> {
        self.pending()?;
        let mut held = HashSet::new();
        let mut controller_running = 0;
        let mut departed = false;
        let mut needs_pick = None;
        let mut measuring = false;
        let mut peaks = (0, 0);
        for event in &self.events {
            match *event {
                Event::Overload => {
                    measuring = true;
                    peaks.0 = controller_running;
                }
                Event::Change => measuring = false,
                Event::Listed(next) => needs_pick = Some(next),
                Event::Left(request) => {
                    if !held.contains(&request) || local.contains(&request) {
                        return Err(format!(
                            "controller request {request} did not span deregistration"
                        ));
                    }
                    departed = true;
                }
                Event::Arrive(id) => {
                    let controller = !local.contains(&id);
                    if departed && held.is_empty() {
                        return Err(format!("request {id} arrived after the worker emptied"));
                    }
                    if departed && controller {
                        return Err(format!(
                            "controller request {id} arrived after deregistration"
                        ));
                    }
                    if controller && needs_pick.is_some_and(|next| id >= next) {
                        needs_pick = None;
                    }
                    held.insert(id);
                    controller_running += usize::from(controller);
                    if measuring {
                        peaks.0 = peaks.0.max(controller_running);
                    }
                    peaks.1 = peaks.1.max(controller_running);
                }
                Event::Answer(id) => {
                    if !held.remove(&id) {
                        return Err(format!("answer for an absent request {id}"));
                    }
                    controller_running -= usize::from(!local.contains(&id));
                }
            }
        }
        if let Some(next) = needs_pick {
            return Err(format!(
                "no controller request since registration at {next}"
            ));
        }
        if !held.is_empty() {
            return Err(format!("requests without answers: {held:?}"));
        }
        Ok(peaks)
    }
}

// A cancelled handler leaves through Drop too. Its receipt must stop counting
// toward /v1/loads even if no gateway is left to read the error.
struct Forward<'a> {
    history: &'a Mutex<History>,
    id: usize,
    failure: Option<String>,
}

impl<'a> Forward<'a> {
    fn start(history: &'a Mutex<History>, id: usize) -> (Self, Option<oneshot::Receiver<()>>) {
        let release = history.lock().arrive(id);
        let forward = Self {
            history,
            id,
            failure: Some("cancelled".to_owned()),
        };
        (forward, release)
    }

    fn failed(&mut self, cause: String) -> StatusCode {
        self.failure = Some(cause);
        StatusCode::BAD_GATEWAY
    }

    fn answered(mut self) {
        self.failure = None;
    }
}

impl Drop for Forward<'_> {
    fn drop(&mut self) {
        self.history.lock().finish(self.id, self.failure.take());
    }
}

/// The mock records arrivals only. Its registered endpoint counts a request
/// until it releases the mock's answer to the gateway.
pub struct CountedWorker {
    worker: MockWorker,
    address: SocketAddr,
    url: String,
    registration_started: Option<i64>,
    history: Arc<Mutex<History>>,
    stop: oneshot::Sender<()>,
    serving: JoinSet<std::io::Result<()>>,
}

fn counted_routes(addr: SocketAddr, history: &Arc<Mutex<History>>) -> Result<Router, String> {
    let client = worker_client_builder()
        .no_proxy()
        .build()
        .map_err(|e| e.to_string())?;
    let requests = Arc::clone(history);
    let chat = move |headers: HeaderMap, body: Bytes| {
        let client = client.clone();
        let requests = Arc::clone(&requests);
        async move {
            let id = headers
                .get("x-request-id")
                .and_then(|value| value.to_str().ok())
                .and_then(|id| id.parse::<usize>().ok())
                .ok_or(StatusCode::BAD_REQUEST)?;
            let (mut forward, release) = Forward::start(&requests, id);
            let answer = client
                .post(format!("http://{addr}/v1/chat/completions"))
                .header("x-request-id", id.to_string())
                .header(CONTENT_TYPE, "application/json")
                .body(body)
                .send()
                .await
                .map_err(|error| forward.failed(format!("send: {error}")))?;
            let status = answer.status();
            let body = answer
                .bytes()
                .await
                .map_err(|error| forward.failed(format!("body: {error}")))?;
            if let Some(wait) = release {
                wait.await
                    .map_err(|error| forward.failed(format!("held answer: {error}")))?;
            }
            forward.answered();
            Ok::<_, StatusCode>((status, [(CONTENT_TYPE, "application/json")], body))
        }
    };
    let reports = Arc::clone(history);
    let report = move |uri: Uri| {
        let reports = Arc::clone(&reports);
        async move {
            let (code, mut body) = http_get(addr, &uri.to_string())
                .await
                .map_err(|_| StatusCode::BAD_GATEWAY)?;
            let status = StatusCode::from_u16(code).map_err(|_| StatusCode::BAD_GATEWAY)?;
            if uri.path() == "/v1/loads" && status == StatusCode::OK {
                let mut page: Value =
                    serde_json::from_str(&body).map_err(|_| StatusCode::BAD_GATEWAY)?;
                let held = reports.lock().running();
                page["loads"][0]["num_running_reqs"] = json!(held);
                page["loads"][0]["num_total_reqs"] = json!(held);
                body = page.to_string();
            }
            Ok::<_, StatusCode>((status, [(CONTENT_TYPE, "application/json")], body))
        }
    };
    Ok(Router::new()
        .route("/v1/chat/completions", post(chat))
        .fallback_service(get(report)))
}

impl CountedWorker {
    pub async fn start(programs: &Programs, hold: Duration, log: &Path) -> Result<Self, String> {
        let worker = MockWorker::start(programs, hold, log).await?;
        Self::listen(worker, loopback()).await
    }

    async fn listen(worker: MockWorker, address: SocketAddr) -> Result<Self, String> {
        let listener = Listener::bind(address).await.map_err(|e| e.to_string())?;
        let address = listener.local_addr().map_err(|e| e.to_string())?;
        let history = Arc::new(Mutex::new(History::default()));
        let app = counted_routes(worker.addr, &history)?;
        let (stop, stopped) = oneshot::channel();
        let mut serving = JoinSet::new();
        serving.spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = stopped.await;
                })
                .await
        });
        Ok(Self {
            worker,
            address,
            url: format!("http://{address}"),
            registration_started: None,
            history,
            stop,
            serving,
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn begin_overload(&self) {
        self.history.lock().events.push(Event::Overload);
    }

    pub fn begin_change(&self) {
        self.history.lock().events.push(Event::Change);
    }

    pub fn listed(&self, next: &AtomicUsize) -> usize {
        let mut history = self.history.lock();
        let first = next.load(Ordering::SeqCst);
        history.events.push(Event::Listed(first));
        first
    }

    fn settled(&self, client: &impl LoadClient, held: Option<usize>) -> Result<bool, String> {
        self.history
            .lock()
            .settled(held, |id| client.received(id, self.url()))
    }

    pub async fn restart(
        self,
        programs: &Programs,
        log: &Path,
        client: &impl LoadClient,
    ) -> Result<(Self, History), String> {
        let (addr, admin, hold) = (self.worker.addr, self.worker.admin, self.worker.hold);
        let address = self.address;
        let old = self.finish(client).await?;
        let new = MockWorker::start_at(programs, hold, addr, admin, log).await?;
        Ok((Self::listen(new, address).await?, old))
    }

    pub async fn finish(mut self, client: &impl LoadClient) -> Result<History, String> {
        // Stopping the listener drains open connections. It must never do the drain's job.
        if !self.settled(client, None)? {
            return Err(format!(
                "{} still had outstanding replies at shutdown",
                self.url
            ));
        }
        let _ = self.stop.send(());
        self.serving
            .join_next()
            .await
            .expect("a worker listener")
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mut history = std::mem::take(&mut *self.history.lock());
        let mut ids: Vec<_> = history.request_ids().collect();
        let mut receipts = self.worker.receipts(self.registration_started).await?;
        receipts.sort_unstable();
        ids.sort_unstable();
        if ids.iter().ne(receipts.iter().map(|(id, _)| id)) {
            return Err(format!(
                "{} receipts {receipts:?} differ from requests {ids:?}",
                self.url
            ));
        }
        history.receipts = receipts;
        let path = format!("/admin/ops/{}", self.worker.name_on_admin);
        let (status, body) = http_get(self.worker.admin, &path).await?;
        let page: Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
        if status != 200 || page["aborts"]["count"] != 0 {
            return Err(format!("expected zero aborts at {path}: {status} {body}"));
        }
        Ok(history)
    }

    pub async fn until_placed(
        &self,
        receipt: Receipt,
        by_controller: impl AsyncFn(usize, i64) -> Result<bool, String>,
    ) -> Result<usize, String> {
        let mut needed = match receipt {
            Receipt::FirstSince(_) => 1,
            Receipt::Held(limit) => {
                self.history.lock().pause();
                limit
            }
        };
        let mut checked = 0;
        let what = format!("a matching controller receipt on {}", self.url);
        wait_for(&what, async || {
            self.history.lock().pending()?;
            let receipts = self.worker.receipts(self.registration_started).await?;
            for &(id, arrived) in receipts[checked..].iter().rev() {
                if !self.history.lock().accepts(id, receipt) {
                    continue;
                }
                if !by_controller(id, arrived).await? {
                    if let Receipt::Held(_) = receipt {
                        self.history.lock().release(id)?;
                    }
                    continue;
                }
                needed -= 1;
                if needed == 0 {
                    return Ok(Some(id));
                }
            }
            checked = receipts.len();
            Ok(None)
        })
        .await
    }
}

pub fn gateway_for(id: usize, count: usize) -> usize {
    id % count
}

pub struct Explanations {
    controller: GrandCentralClient<Channel>,
    gateways: Vec<(SocketAddr, String)>,
}

impl Explanations {
    pub fn gateway(&self, id: usize) -> &str {
        &self.gateways[gateway_for(id, self.gateways.len())].1
    }

    pub async fn local(&self, id: usize) -> Result<(u16, Value), String> {
        let (address, _) = self.gateways[gateway_for(id, self.gateways.len())];
        let path = format!("/policy/explain/{id}");
        let (status, body) = http_get(address, &path).await?;
        let page = serde_json::from_str(&body).map_err(|error| format!("{path}: {error}"))?;
        Ok((status, page))
    }

    pub async fn controller(&self, id: usize) -> Result<Option<proto::DecisionRecord>, String> {
        let name = self.gateway(id);
        let mut ask = proto::ExplainRequest::default();
        name.clone_into(&mut ask.gateway_id);
        ask.key = Some(Key::RequestId(id.to_string().into_bytes()));
        match self.controller.clone().explain(stating(ask)).await {
            Ok(answer) => Ok(Some(answer.into_inner())),
            Err(status) if status.code() == tonic::Code::NotFound => Ok(None),
            Err(status) => Err(format!("Explain {name} request {id}: {status}")),
        }
    }
}

async fn wait_for<T>(
    state: &str,
    mut read: impl AsyncFnMut() -> Result<Option<T>, String>,
) -> Result<T, String> {
    tokio::time::timeout(ROOM, async {
        loop {
            if let Some(value) = read().await? {
                return Ok(value);
            }
            tokio::time::sleep(PACE).await;
        }
    })
    .await
    .map_err(|_| format!("waited {ROOM:?} for {state}"))?
}

/// A local send's reason explains a selection already counted in the worker allowance.
#[derive(Clone, Copy, Debug, Default)]
pub struct Decisions {
    by_controller: u64,
    alone: u64,
    sent_instead_of_retrying: u64,
}

impl Decisions {
    fn from_metrics(page: &str) -> Result<Self, String> {
        let mut decisions = Self::default();
        for line in page.lines() {
            let counter = match line.split_once('{') {
                Some(("smg_worker_selection_total", labels)) => {
                    if labels.contains("policy=\"controller\"") {
                        &mut decisions.by_controller
                    } else {
                        &mut decisions.alone
                    }
                }
                Some(("smg_policy_placed_without_controller_total", labels)) => {
                    let (reason, _) = labels
                        .split_once("reason=\"")
                        .and_then(|(_, value)| value.split_once('"'))
                        .ok_or_else(|| format!("no reason in {line:?}"))?;
                    match reason {
                        "busy" | "no-session" | "late" | "no-credit" | "in-flight" => {
                            &mut decisions.sent_instead_of_retrying
                        }
                        _ => continue,
                    }
                }
                _ => continue,
            };
            *counter += line
                .rsplit_once(' ')
                .and_then(|(_, value)| value.parse::<u64>().ok())
                .ok_or_else(|| format!("no count in {line:?}"))?;
        }
        Ok(decisions)
    }

    /// Without a copied list a pick can name a worker the gateway has yet to see.
    /// A retryable failure gives no pick, so the gateway must keep the request queued.
    pub fn held_until(self, promoted: Self, answer: Self, replication: Replication) -> bool {
        let end = if replication == Replication::Copying {
            answer
        } else {
            promoted
        };
        end.alone == self.alone && answer.sent_instead_of_retrying == self.sent_instead_of_retrying
    }

    pub fn by_controller(self) -> u64 {
        self.by_controller
    }

    pub fn alone(self) -> u64 {
        self.alone
    }

    /// The placements made after `earlier` was read.
    pub fn since(self, earlier: Self) -> Self {
        Self {
            by_controller: self.by_controller - earlier.by_controller,
            alone: self.alone - earlier.alone,
            sent_instead_of_retrying: self.sent_instead_of_retrying
                - earlier.sent_instead_of_retrying,
        }
    }
}

/// Whether a gateway sends a failed request again, to another worker.
#[derive(Clone, Copy, Debug)]
pub enum Retries {
    On,
    Off,
}

/// One real gateway under a controller.
pub struct Gateway {
    address: SocketAddr,
    metrics: SocketAddr,
    process: Process,
}

fn lists_workers(body: &str, workers: &[&str], draining: Option<&str>) -> bool {
    let Ok(page) = serde_json::from_str::<Value>(body) else {
        return false;
    };
    page["workers"].as_array().is_some_and(|rows| {
        let mut expected: HashSet<_> = workers.iter().copied().chain(draining).collect();
        rows.len() == expected.len()
            && rows.iter().all(|row| {
                row["url"].as_str().is_some_and(|url| {
                    expected.remove(url) && (Some(url) != draining || row["status"] == "draining")
                })
            })
    })
}

pub fn decision_not_kept(status: u16, page: &Value) -> bool {
    status == 404 && page["code"] == "DECISION_NOT_KEPT"
}

impl Gateway {
    /// Starts the gateway under the controller whose gateway listener is at
    /// `controller`, and returns once it is ready and lists every one of
    /// `workers`: a process that answers on a taken port lists none of them.
    pub async fn start(
        programs: &Programs,
        controller: SocketAddr,
        workers: &[&str],
        retries: Retries,
        log: &Path,
    ) -> Result<Self, String> {
        on_free_ports(|| async {
            let (port, metrics_port) = (free_port()?, free_port()?);
            let mut command = Command::new(&programs.gateway);
            command
                .arg("launch")
                .args(["--host", "127.0.0.1", "--port", &port.to_string()])
                .args(["--prometheus-host", "127.0.0.1"])
                .args(["--prometheus-port", &metrics_port.to_string()])
                .args(["--grand-central", "on"])
                .args(["--grand-central-address", &controller.to_string()])
                .arg("--debug-headers")
                .env("TOKIO_WORKER_THREADS", "4");
            if let Retries::Off = retries {
                command.arg("--disable-retries");
            }
            let mut process = Process::spawn(command, log)?;
            let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
            process
                .until(address, "/readiness", |status, _| status == 200)
                .await?;
            let mut gateway = Self {
                address,
                metrics: SocketAddr::from((Ipv4Addr::LOCALHOST, metrics_port)),
                process,
            };
            gateway.until_workers(workers, None).await?;
            Ok(gateway)
        })
        .await
    }

    pub fn address(&self) -> SocketAddr {
        self.address
    }

    pub async fn until_workers(
        &mut self,
        workers: &[&str],
        draining: Option<&str>,
    ) -> Result<(), String> {
        self.process
            .until(self.address, "/workers", |status, body| {
                status == 200 && lists_workers(body, workers, draining)
            })
            .await
    }

    async fn sampling_name(&mut self) -> Result<String, String> {
        let mut name = None;
        self.process
            .until(self.address, "/policy/explain/unused", |status, body| {
                let Ok(page) = serde_json::from_str::<Value>(body) else {
                    return false;
                };
                if decision_not_kept(status, &page) {
                    // The gateway's 404 ends with the name it states to the leader.
                    name = page["error"]
                        .as_str()
                        .and_then(|s| s.rsplit_once("gateway_id ").map(|(_, name)| name))
                        .map(str::to_owned);
                }
                name.is_some()
            })
            .await?;
        name.ok_or_else(|| "no gateway name on the explanation".to_owned())
    }

    pub async fn decisions(&self) -> Result<Decisions, String> {
        let (status, page) = http_get(self.metrics, "/metrics").await?;
        if status != 200 {
            return Err(format!("the gateway's metrics page answered {status}"));
        }
        Decisions::from_metrics(&page)
    }
}

/// A leader and a standby over one lease file, under the lease's default
/// settings, each running the spec file the case wrote, and the record of
/// who said it led.
pub struct Controllers {
    /// The leader, then the standby.
    replicas: Vec<Replica>,
    record: Record,
    /// The place in `replicas` of the replica that leads, and its term.
    leads: usize,
    term: u64,
    election: ElectionSettings,
    lease_file: PathBuf,
    _lease: tempfile::TempDir,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Departure {
    Drain,
    Remove,
    RemoveDrained,
}

impl Departure {
    fn request(self, row: &proto::WorkerRow) -> Result<proto::DeregisterWorkerRequest, String> {
        let expected = match self {
            Self::RemoveDrained => proto::WorkerStatus::Draining,
            Self::Drain | Self::Remove => proto::WorkerStatus::Ready,
        };
        if row.status() != expected {
            return Err(format!(
                "{self:?} expected worker {} to be {expected:?}, found {:?}",
                row.id,
                row.status()
            ));
        }
        let mut ask = proto::DeregisterWorkerRequest::default();
        ask.worker_id = row.id;
        ask.revision = row.revision;
        ask.drain = self == Self::Drain;
        Ok(ask)
    }

    fn confirm(self, id: u64, event: Option<&WorkerEvent>) -> Result<(), String> {
        match (self, event) {
            (Self::Drain, Some(WorkerEvent::Status(change)))
                if change.worker_id == id
                    && change.old == i32::from(proto::WorkerStatus::Ready)
                    && change.new == i32::from(proto::WorkerStatus::Draining) =>
            {
                Ok(())
            }
            (Self::Remove | Self::RemoveDrained, Some(WorkerEvent::Removed(row)))
                if row.worker_id == id && row.draining == (self == Self::RemoveDrained) =>
            {
                Ok(())
            }
            _ => Err(format!("{self:?} of worker {id} answered {event:?}")),
        }
    }
}

// The controller and gateways date Explain records on this host's wall clock.
pub fn now_micros() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("a time since the epoch")
        .as_micros()
        .try_into()
        .expect("a timestamp in microseconds")
}

fn departure_micros(log: &str, term: u64, seq: u64, worker: u64) -> Result<Option<i64>, String> {
    let worker = format!("{worker:016x}");
    for line in log.lines() {
        let Ok(entry) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let fields = &entry["fields"];
        if fields["message"] == "membership write"
            && fields["call"] == "DeregisterWorker"
            && fields["worker"] == worker
            && fields["term"] == term
            && fields["seq"] == seq
        {
            let time = entry["timestamp"]
                .as_str()
                .ok_or_else(|| format!("undated departure: {line}"))?
                .parse::<Timestamp>()
                .map_err(|error| format!("departure time: {error}"))?;
            return Ok(Some(
                time.seconds * 1_000_000 + i64::from(time.nanos) / 1_000,
            ));
        }
    }
    Ok(None)
}

// A full row could be skipped for its load alone, even if the drain had no effect.
fn draining_with_room(view: &proto::Snapshot, worker: u64, held: usize, gateway: &str) -> bool {
    let mut leases = view.leases.iter().filter(|lease| lease.worker_id == worker);
    !view.truncated
        && view
            .workers
            .iter()
            .any(|row| row.id == worker && row.status() == proto::WorkerStatus::Draining)
        && leases.next().is_some_and(|lease| {
            lease.dispatched
                && lease.gateway_id == gateway
                && lease.request_id == fingerprint(held.to_string().as_bytes()).to_be_bytes()
        })
        && leases.next().is_none()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Replication {
    Copying,
    Off,
    /// The standby follows, but the leader refuses its replication calls.
    Refused,
}

/// Where a kill lands in the leader's renew cycle.
#[derive(Clone, Copy, Debug)]
pub enum KillAt {
    /// As soon as the test can date a renewal in the lease file.
    AfterRenewal,
    /// `AHEAD_OF_RENEWAL` before the next renewal is due.
    BeforeRenewal,
}

impl KillAt {
    fn delay(self, lease: ElectionSettings) -> Duration {
        match self {
            Self::AfterRenewal => Duration::ZERO,
            Self::BeforeRenewal => lease.renew_period - AHEAD_OF_RENEWAL,
        }
    }
}

const AHEAD_OF_RENEWAL: Duration = Duration::from_millis(50);
const LEASE_LOOK: Duration = Duration::from_millis(1);
const KILL_TOLERANCE: Duration = Duration::from_millis(20);

struct LeaseRead {
    started: TokioInstant,
    bytes: Vec<u8>,
}

impl LeaseRead {
    /// A renewal can land as the previous read starts. From then through
    /// SIGKILL, allow only the intended delay plus `KILL_TOLERANCE`.
    async fn try_kill(
        &mut self,
        delay: Duration,
        deadline: TokioInstant,
        mut read: impl FnMut() -> Result<Self, String>,
        kill: impl Future<Output = Result<(), String>>,
    ) -> Result<Option<(Instant, SystemTime, Duration)>, String> {
        // Keep rejected reads so a retry must see a fresh renewal.
        let previous = std::mem::replace(self, read()?);
        let due = TokioInstant::now() + delay;
        let latest = deadline.min(previous.started + delay + KILL_TOLERANCE);
        if self.bytes == previous.bytes || due > latest {
            return Ok(None);
        }
        if !delay.is_zero() {
            tokio::time::sleep_until(due).await;
        }
        // The next tick dates from the start of the last tick. A slow
        // write can leave less than a period between visible renewals.
        let renewed = std::mem::replace(self, read()?);
        if renewed.bytes != self.bytes {
            return Ok(None);
        }
        // The controller log and worker receipts share this host's wall clock.
        let wall = SystemTime::now();
        let killed = TokioInstant::now();
        if killed > latest {
            return Ok(None);
        }
        kill.await?;
        let sent = TokioInstant::now();
        if sent > latest {
            return Err(format!(
                "SIGKILL returned {:?} past the deadline",
                sent - latest
            ));
        }
        Ok(Some((killed.into_std(), wall, killed - previous.started)))
    }
}

fn check_exit(status: ExitStatus, renewed: &[u8], after: &[u8]) -> Result<(), String> {
    // A signal to a child that exited but has not been reaped may succeed.
    if status.signal() != Some(Signal::KILL.as_raw()) {
        return Err(format!("expected SIGKILL, the leader exited with {status}"));
    }
    if after != renewed {
        return Err("the lease changed between the final read and the exit check".to_owned());
    }
    Ok(())
}

/// How many of the pairs' own numbers a leader's start tries.
const NUMBERS: usize = 16;

/// The controllers' load polls: a load limit reads each worker's report.
const LOAD_POLL_MS: &str = "100";

impl Controllers {
    /// Plaintext replication needs both replicas to accept stated identities.
    pub async fn start(spec: &Path, replication: Replication) -> Result<Self, String> {
        let lease = lease_dir();
        let file = lease.path().join("lease");
        let election = ElectionSettings::default();
        let with_replication = "control,replication";
        let (leader_told, standby_told) = match replication {
            Replication::Copying => (with_replication, with_replication),
            Replication::Off => (with_replication, "control"),
            Replication::Refused => ("control", with_replication),
        };
        let leader_flags = flags(spec, leader_told);
        let mut started = Err("no number was tried".to_owned());
        for port in pair::ports(LEADER).take(NUMBERS) {
            started = Replica::start_on(
                "faults-leader",
                (LEADER, port),
                Lease::File(&file),
                election,
                &leader_flags,
            )
            .and_then(|leader| match pair::free(STANDBY, port) {
                Ok(true) => Ok((leader, port)),
                Ok(false) => Err(format!("{port} is held on the standby's address")),
                Err(error) => Err(format!("the look at {port}: {error}")),
            });
            if started.is_ok() {
                break;
            }
        }
        let (mut leader, port) = started?;
        // Started beside an empty lease, the standby could take it first.
        let asked = Instant::now();
        while !leader.leader().await.is_some_and(|info| info.is_leader) {
            if asked.elapsed() > ROOM {
                return Err(format!("the leader did not lead in {ROOM:?}"));
            }
            tokio::time::sleep(PACE).await;
        }
        let standby = Replica::start_on(
            "faults-standby",
            (STANDBY, port),
            Lease::File(&file),
            election,
            &flags(spec, standby_told),
        )?;
        let mut replicas = vec![leader, standby];
        let mut record = Record::default();
        let (leads, term) = record.agreed(&mut replicas).await?;
        if leads != 0 {
            return Err("the replica started second leads".to_owned());
        }
        Ok(Self {
            replicas,
            record,
            leads,
            term,
            election,
            lease_file: file,
            _lease: lease,
        })
    }

    pub fn election(&self) -> ElectionSettings {
        self.election
    }

    /// Where a gateway dials, as it would dial a service's address: the
    /// standby names its leader, and after the leader's death it leads.
    pub fn standby_address(&self) -> SocketAddr {
        self.replicas[1].gateway
    }

    pub async fn explanations(&self, gateways: &mut [Gateway]) -> Result<Explanations, String> {
        let mut sources = Vec::new();
        for gateway in gateways {
            sources.push((gateway.address(), gateway.sampling_name().await?));
        }
        Ok(Explanations {
            controller: self.door().await?,
            gateways: sources,
        })
    }

    /// Registers each of `urls` at the replica that leads as a worker of
    /// the load's model, its checks off so it is ready at its registration,
    /// and returns the ids.
    pub async fn register(&self, urls: &[&str]) -> Result<Vec<u64>, String> {
        let mut door = self.door().await?;
        let mut ids = Vec::with_capacity(urls.len());
        for url in urls {
            ids.push(Self::register_on(&mut door, url).await?);
        }
        Ok(ids)
    }

    async fn register_on(door: &mut GrandCentralClient<Channel>, url: &str) -> Result<u64, String> {
        let mut ask = proto::RegisterWorkerRequest::default();
        ask.spec = Some({
            let mut spec = proto::WorkerSpec::default();
            url.clone_into(&mut spec.url);
            spec.wire = proto::WireMode::Http.into();
            spec.role = proto::Role::Single.into();
            RuntimeType::Sglang.as_str().clone_into(&mut spec.runtime);
            spec.models = vec![MODEL.to_owned()];
            spec.health_policy = Some({
                let mut health = proto::HealthPolicy::default();
                health.disabled = true;
                health
            });
            spec
        });
        ask.mode = Mode::Add.into();
        let answer = door
            .register_worker(stating(ask))
            .await
            .map_err(|status| format!("the door took no registration of {url}: {status}"))?
            .into_inner();
        match answer.event {
            Some(WorkerEvent::Registered(row)) if row.url == url => Ok(row.id),
            other => Err(format!("a registration of {url} answered {other:?}")),
        }
    }

    pub async fn register_counted(&self, worker: &mut CountedWorker) -> Result<(u64, i64), String> {
        let mut door = self.door().await?;
        let started = worker.history.lock().start_registration(now_micros)?;
        let id = Self::register_on(&mut door, worker.url()).await?;
        worker.registration_started = Some(started);
        Ok((id, started))
    }

    pub async fn leave_under_load(
        &self,
        worker: &CountedWorker,
        id: u64,
        drain: bool,
        active: usize,
        client: &impl LoadClient,
        while_leaving: impl AsyncFnOnce(i64) -> Result<(), String>,
    ) -> Result<(), String> {
        let door = self.door().await?;
        let deregister = async |step: Departure, ask: proto::DeregisterWorkerRequest| {
            let answer = door
                .clone()
                .deregister_worker(stating(ask))
                .await
                .map_err(|status| format!("the door took no deregistration: {status}"))?
                .into_inner();
            step.confirm(id, answer.event.as_ref())?;
            Ok::<_, String>((answer.term, answer.seq))
        };
        let step = if drain {
            Departure::Drain
        } else {
            Departure::Remove
        };
        let request = self.deregistration(id, step).await?;
        let (term, seq) = deregister(step, request).await?;
        let last = {
            let mut history = worker.history.lock();
            history.events.push(Event::Left(active));
            history.release_except(active)?
        };
        let leader = &self.replicas[self.leads];
        let what = format!("DeregisterWorker of {id} at ({term}, {seq})");
        let at = wait_for(&what, async || {
            departure_micros(&leader.log(), term, seq, id)
        })
        .await?;
        let gateway = client.gateway(active);
        let until_settled = async |held: Option<usize>| {
            let what = format!(
                "{} replies read after {step:?}, held {held:?} on {gateway}",
                worker.url()
            );
            wait_for(&what, async || {
                if !worker.settled(client, held)? {
                    return Ok(None);
                }
                if drain && held.is_some() {
                    let mut ask = proto::SnapshotRequest::default();
                    ask.slices = vec![Slice::Workers.into(), Slice::Leases.into()];
                    let view = door
                        .clone()
                        .get_snapshot(stating(ask))
                        .await
                        .map_err(|e| format!("reading the drain: {e}"))?
                        .into_inner();
                    if !draining_with_room(&view, id, active, gateway) {
                        return Ok(None);
                    }
                }
                Ok(Some(()))
            })
            .await
        };
        until_settled(Some(active)).await?;
        while_leaving(at).await?;
        until_settled(Some(active)).await?;
        if last.send(()).is_err() {
            worker.history.lock().pending()?;
            return Err(format!("request {active} cancelled during departure"));
        }
        until_settled(None).await?;
        if drain {
            // A drain needs a later removal (`docs/service.md`).
            let request = self.deregistration(id, Departure::RemoveDrained).await?;
            deregister(Departure::RemoveDrained, request).await?;
        }
        self.gone(id).await
    }

    async fn deregistration(
        &self,
        worker: u64,
        step: Departure,
    ) -> Result<proto::DeregisterWorkerRequest, String> {
        let leader = &self.replicas[self.leads];
        let row = rows_at(leader)
            .await?
            .into_iter()
            .find(|row| row.id == worker)
            .ok_or_else(|| format!("the leader holds no worker {worker:016x}"))?;
        step.request(&row)
    }

    /// Waits until the replica that leads no longer holds `worker`.
    async fn gone(&self, worker: u64) -> Result<(), String> {
        let started = Instant::now();
        while rows_at(&self.replicas[self.leads])
            .await?
            .iter()
            .any(|row| row.id == worker)
        {
            if started.elapsed() > ROOM {
                return Err(format!("worker {worker:016x} still held after {ROOM:?}"));
            }
            tokio::time::sleep(PACE).await;
        }
        Ok(())
    }

    /// A client of the control listener of the replica that leads.
    async fn door(&self) -> Result<GrandCentralClient<Channel>, String> {
        let control = self.replicas[self.leads].control;
        let channel = Channel::from_shared(format!("http://{control}"))
            .map_err(|error| error.to_string())?
            .connect()
            .await
            .map_err(|error| format!("the control listener: {error}"))?;
        Ok(GrandCentralClient::new(channel))
    }

    /// Waits until the standby holds every one of `workers`: a watch it
    /// serves, which it does once synced with its leader's log, opens with
    /// a snapshot of them.
    pub async fn caught_up(&self, workers: &[u64]) -> Result<(), String> {
        let started = Instant::now();
        loop {
            match rows_at(&self.replicas[1]).await {
                Ok(held)
                    if workers
                        .iter()
                        .all(|id| held.iter().any(|row| row.id == *id)) =>
                {
                    return Ok(())
                }
                Ok(_) | Err(_) if started.elapsed() < ROOM => tokio::time::sleep(PACE).await,
                other => {
                    return Err(format!(
                        "the standby did not catch up in {ROOM:?}: {other:?}"
                    ))
                }
            }
        }
    }

    /// Return the signal time and the oldest the last renewal could be then.
    /// A missed window can be retried only before sending SIGKILL.
    pub async fn kill_leader(
        &mut self,
        at: KillAt,
    ) -> Result<(Instant, SystemTime, Duration), String> {
        let delay = at.delay(self.election);
        let file = &self.lease_file;
        let read = || {
            let started = TokioInstant::now();
            let bytes =
                std::fs::read(file).map_err(|error| format!("{}: {error}", file.display()))?;
            Ok(LeaseRead { started, bytes })
        };
        let mut last = read()?;
        let deadline = last.started + ROOM;
        let leader = &mut self.replicas[0];
        while TokioInstant::now() < deadline {
            tokio::time::sleep(LEASE_LOOK).await;
            if let Some(sample) = last
                .try_kill(delay, deadline, read, async { leader.kill() })
                .await?
            {
                check_exit(leader.exited()?, &last.bytes, &read()?.bytes)?;
                return Ok(sample);
            }
        }
        Err(format!(
            "no renewal in {ROOM:?} allowed a kill within {KILL_TOLERANCE:?} of {at:?}"
        ))
    }

    /// The RPC proves the new term is live. Polling and delivery take time.
    pub async fn wait_for_leader(&mut self) -> Result<(), String> {
        let answer = self
            .record
            .promoted(&mut self.replicas[1..], self.term, ROOM)
            .await?;
        self.leads = 1;
        self.term = answer.info.term;
        Ok(())
    }

    /// The time and sync state must come from the same term's first leading line.
    pub async fn promotion_after(&self, killed: SystemTime) -> Result<(Duration, bool), String> {
        let replica = &self.replicas[self.leads];
        let term = self.term;
        if !replica.logs(|r| r.takes().contains(&term)).await {
            return Err(format!("no leading line for term {term}"));
        }
        promotion_after(&replica.log(), term, killed)
            .ok_or_else(|| format!("invalid promotion time or took_unsynced for term {term}"))
    }

    /// No two replicas answered as the leader at once over the run.
    pub fn check(&self) -> Result<(), String> {
        self.record.check()
    }
}

fn promotion_after(log: &str, term: u64, killed: SystemTime) -> Option<(Duration, bool)> {
    let entry = log
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|entry| entry["fields"]["message"] == "leading" && entry["fields"]["term"] == term)?;
    let stamp = entry["timestamp"].as_str()?.parse::<Timestamp>().ok()?;
    let led = SystemTime::try_from(stamp).ok()?;
    let unsynced = entry["fields"]["took_unsynced"].as_bool()?;
    Some((led.duration_since(killed).ok()?, unsynced))
}

fn flags<'a>(spec: &'a Path, told: &'a str) -> [&'a OsStr; 6] {
    [
        OsStr::new("--spec-file"),
        spec.as_os_str(),
        OsStr::new("--identity-as-told"),
        OsStr::new(told),
        OsStr::new("--load-monitor-interval-ms"),
        OsStr::new(LOAD_POLL_MS),
    ]
}

fn stating<T>(message: T) -> Request<T> {
    let mut call = Request::new(message);
    call.metadata_mut()
        .insert("x-smg-principal", AsciiMetadataValue::from_static(OPERATOR));
    call
}

/// The first snapshot of a watch at `replica`.
async fn rows_at(replica: &Replica) -> Result<Vec<proto::WorkerRow>, String> {
    let channel = Channel::from_shared(format!("http://{}", replica.gateway))
        .map_err(|error| error.to_string())?
        .connect()
        .await
        .map_err(|error| error.to_string())?;
    let mut events = GrandCentralClient::new(channel)
        .watch_workers(stating(proto::WatchWorkersRequest::default()))
        .await
        .map_err(|status| status.to_string())?
        .into_inner();
    let first = tokio::time::timeout(ROOM, events.message())
        .await
        .map_err(|_| "no event".to_owned())?
        .map_err(|status| status.to_string())?;
    match first.and_then(|event| event.event) {
        Some(WorkerEvent::Snapshot(rows)) => Ok(rows.workers),
        other => Err(format!("a watch opened with {other:?}")),
    }
}

fn lease_read(value: u8) -> LeaseRead {
    LeaseRead {
        started: TokioInstant::now(),
        bytes: vec![value],
    }
}

#[test]
fn a_gateway_holds_retryable_requests_through_its_first_controller_placement() {
    let sample = |controller: u64, local: u64, reason: &str, sent: u64| {
        Decisions::from_metrics(&format!(
            r#"smg_worker_selection_total{{policy="controller",model="m"}} {controller}
smg_worker_selection_total{{model="m",policy="default"}} {local}
smg_policy_placed_without_controller_total{{reason="{reason}"}} {sent}"#
        ))
        .expect("a metrics page")
    };
    for replication in [Replication::Copying, Replication::Off, Replication::Refused] {
        let without_copy = replication != Replication::Copying;
        for (reason, at_promotion, at_answer, held) in [
            ("busy", 0, 1, false),
            ("no-session", 0, 1, false),
            ("late", 0, 1, false),
            ("no-credit", 0, 1, false),
            ("in-flight", 0, 1, false),
            ("busy", 1, 1, false),
            ("no-target-held", 1, 1, false),
            ("no-target-held", 0, 1, without_copy),
            ("past-deadline", 0, 1, without_copy),
            ("not-asked", 0, 1, without_copy),
            ("unsent", 0, 1, without_copy),
            ("no-session", 0, 0, true),
        ] {
            let before = sample(10, 5, reason, 2);
            let promoted = sample(12, 5 + at_promotion, reason, 2 + at_promotion);
            let answer = sample(13, 5 + at_answer, reason, 2 + at_answer);
            assert_eq!(
                before.held_until(promoted, answer, replication),
                held,
                "{replication:?}, {reason}, at promotion {at_promotion}, at answer {at_answer}"
            );
            assert_eq!(answer.since(before).alone(), at_answer);
            assert_eq!(answer.since(promoted).by_controller(), 1);
        }
    }
}

#[test]
fn the_promoted_term_dates_the_take_across_midnight() {
    let killed = UNIX_EPOCH + Duration::from_secs(86_399);
    let log = r#"{"timestamp":"1970-01-01T23:59:59Z","fields":{"message":"leading","term":1,"took_unsynced":true}}
{"timestamp":"1970-01-02T00:00:01Z","fields":{"message":"following","term":2,"took_unsynced":true}}
{"timestamp":"1970-01-02T00:00:02.998000Z","fields":{"message":"leading","term":2,"took_unsynced":false}}
{"timestamp":"1970-01-02T00:00:05.000001Z","fields":{"message":"leading","term":3,"took_unsynced":true}}"#;
    for (term, micros, unsynced) in [(2, 3_998_000, false), (3, 6_000_001, true)] {
        let observed = promotion_after(log, term, killed);
        assert_eq!(observed, Some((Duration::from_micros(micros), unsynced)));
    }
}

#[test]
fn a_promotion_needs_a_time_after_the_kill_and_a_sync_state() {
    let log = r#"{"fields":{"message":"leading","term":2,"took_unsynced":false}}
{"timestamp":"bad","fields":{"message":"leading","term":3,"took_unsynced":true}}
{"timestamp":"1970-01-01T00:00:05Z","fields":{"message":"leading","term":4}}
{"timestamp":"1970-01-01T00:00:00Z","fields":{"message":"leading","term":5,"took_unsynced":false}}"#;
    let killed = UNIX_EPOCH + Duration::from_secs(1);
    for term in 1..=5 {
        assert_eq!(promotion_after(log, term, killed), None, "term {term}");
    }
}

#[test]
fn only_sigkill_with_the_same_lease_counts_as_the_fault() {
    for (exit, lease, valid) in [
        (9, 1, true),
        (9, 2, false),
        (0, 1, false),
        (1 << 8, 1, false),
        (137 << 8, 1, false),
        (15, 1, false),
    ] {
        let status = ExitStatus::from_raw(exit);
        let result = check_exit(status, &[1], &[lease]);
        assert_eq!(result.is_ok(), valid, "{status}, lease {lease}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_late_or_superseded_read_requires_a_new_renewal_before_either_kill() {
    let ms = Duration::from_millis;
    for at in [KillAt::AfterRenewal, KillAt::BeforeRenewal] {
        let mut last = lease_read(0);
        let delay = at.delay(ElectionSettings::default());
        let deadline = last.started + ROOM;
        for (gap, reading, value, confirmed, allowed) in [
            (800, 0, 1, 1, false),
            (1, 0, 1, 1, false),
            (3_500, 0, 2, 2, false),
            (1, 0, 2, 2, false),
            (1, 20, 3, 3, false),
            (1, 0, 4, 4, false),
            (1, 0, 5, 6, false),
            (1, 0, 6, 6, false),
            (2, 1, 7, 7, true),
        ] {
            tokio::time::advance(ms(gap)).await;
            let mut next = Some(lease_read(value));
            tokio::time::advance(ms(reading)).await;
            let mut sent = false;
            let read = || Ok(next.take().unwrap_or_else(|| lease_read(confirmed)));
            let sample = last
                .try_kill(delay, deadline, read, async {
                    sent = true;
                    Ok(())
                })
                .await
                .expect("the signal fits");
            assert_eq!(sent, allowed, "{at:?}, lease {value}, gap {gap} ms");
            assert_eq!(
                sample.map(|(_, _, age)| age),
                allowed.then_some(ms(gap + reading) + delay)
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn the_lease_reads_wakeup_and_signal_share_one_timing_budget() {
    let ms = Duration::from_millis;
    for (at, target) in [(KillAt::AfterRenewal, 0), (KillAt::BeforeRenewal, 950)] {
        let delay = at.delay(ElectionSettings::default());
        assert_eq!(delay, ms(target));
        for (gap, late, signal, remaining, expected) in [
            (20, 0, 0, 1_000, Ok(Some(20))),
            (21, 0, 0, 1_000, Ok(None)),
            (5, 15, 0, 1_000, Ok(Some(20))),
            (5, 16, 0, 1_000, Ok(None)),
            (1, 3_500, 0, 5_000, Ok(None)),
            (1, 0, 19, 1_000, Ok(Some(1))),
            (1, 0, 20, 1_000, Err(())),
            (2, 0, 0, 1, Ok(None)),
        ] {
            if delay.is_zero() && late != 0 {
                continue;
            }
            let mut last = lease_read(0);
            let deadline = last.started + ms(remaining);
            tokio::time::advance(ms(gap)).await;
            let mut sent = false;
            let kill = async {
                sent = true;
                tokio::time::advance(ms(signal)).await;
                Ok(())
            };
            let (result, ()) = tokio::join!(biased;
                last.try_kill(delay, deadline, || Ok(lease_read(1)), kill),
                tokio::time::advance(delay + ms(late))
            );
            assert_eq!(sent, expected != Ok(None));
            assert_eq!(
                result
                    .map_err(|_| ())
                    .map(|kill| kill.map(|(_, _, age)| age)),
                expected.map(|age| age.map(|age| ms(age) + delay)),
                "{at:?}, gap {gap}, late {late}, signal {signal}"
            );
        }
    }
}

mod tests;

//! A fault case owns its controllers, gateways and HTTP workers until it drops them.

use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs::File,
    future::{ready, Future},
    io::{self, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener},
    ops::{AsyncFnMut, Range},
    os::unix::process::ExitStatusExt,
    path::{Path, PathBuf},
    pin::pin,
    process::{Child, Command, ExitStatus, Stdio},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use mock_worker::drain::{InFlight, WorkerInFlight};
use openai_protocol::worker::RuntimeType;
use parking_lot::Mutex;
use prost_types::Timestamp;
use rustix::process::Signal;
use serde_json::{json, Value};
use smg_grand_central::service::{
    elector::{ElectionSettings, FileLease, LeaseBackend, LeaseRecord},
    proto::{
        self, decision::Outcome, explain_request::Key, grand_central_client::GrandCentralClient,
        register_worker_request::Mode, worker_event::Event,
    },
};
use tokio::{net::TcpListener as Listener, task::JoinSet, time};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Code, Request, Status};

use crate::{
    load::{gateway_index, WriteTimes, MODEL},
    net::{http_get, loopback},
    pair,
    replicas::{lease_dir, Lease, Record, Replica, ROOM},
};

/// The leader's address and the standby's: replicas of one lease listen on
/// one replication port, each at an address of its own.
const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));

const OPERATOR: &str = "faults-operator";
const GATEWAY_HOST: &str = "faults";

/// A wait's step.
pub const PACE: Duration = Duration::from_millis(10);

/// The harness calls the gateway's data and control routes without credentials.
const NOT_HANDED: [&str; 15] = [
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
    "CONTROL_PLANE_API_KEYS",
    "CONTROL_PLANE_API_KEYS_FILE",
    "JWT_ISSUER",
    "JWT_AUDIENCE",
    "JWT_JWKS_URI",
];

/// A program's port is picked free and bound by the program a moment later.
/// Another process can take it between the two: the program then fails its
/// bind with these words, and starts again on another port, this many times.
const PORT_TAKEN: &str = "Address already in use";
const START_TRIES: u32 = 3;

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
        deadline: time::Instant,
        ready: impl Fn(u16, &str) -> bool,
    ) -> Result<(), String> {
        let mut probe = pin!(async {
            loop {
                if matches!(http_get(addr, path).await, Ok((status, body)) if ready(status, &body))
                {
                    break;
                }
                time::sleep(PACE).await;
            }
        });
        // A different listener can take the port and never close its connection.
        loop {
            let check = deadline.min(time::Instant::now() + PACE);
            let result = time::timeout_at(check, &mut probe).await;
            if let Some(status) = self.child.try_wait().map_err(|error| error.to_string())? {
                return Err(format!(
                    "{} ended ({status}):\n{}",
                    self.log.display(),
                    self.tail()
                ));
            }
            if time::Instant::now() >= deadline {
                return Err(format!(
                    "{path} at {addr} not ready in {ROOM:?}:\n{}",
                    self.tail()
                ));
            }
            if result.is_ok() {
                return Ok(());
            }
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn gateway_ports() -> io::Result<(SocketAddr, SocketAddr, [TcpListener; 2])> {
    let http = TcpListener::bind(loopback())?;
    let metrics = TcpListener::bind(loopback())?;
    Ok((http.local_addr()?, metrics.local_addr()?, [http, metrics]))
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

pub struct Fleet {
    urls: Vec<String>,
    requests: Arc<Mutex<Vec<Receipt>>>,
    servers: JoinSet<io::Result<()>>,
}

struct Worker {
    number: usize,
    hold: Duration,
    running: WorkerInFlight,
    requests: Arc<Mutex<Vec<Receipt>>>,
    log: File,
}

#[derive(Clone, Copy)]
struct Receipt {
    worker: usize,
    id: usize,
    entered: Instant,
    left: Option<Instant>,
}

impl Worker {
    fn loads(&self) -> Json<Value> {
        let running = self.running.get();
        Json(json!({"dp_rank_count": 1, "loads": [{
            "dp_rank": 0, "num_running_reqs": running, "num_total_reqs": running
        }]}))
    }

    async fn chat(State(worker): State<Arc<Self>>, headers: HeaderMap, _: Bytes) -> Response {
        let Some(id) = headers
            .get("x-request-id")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<usize>().ok())
        else {
            return StatusCode::BAD_REQUEST.into_response();
        };
        // Guard changes and timestamps must have the same order across the fleet.
        let (slot, guard) = {
            let mut requests = worker.requests.lock();
            let guard = InFlight::enter_on(&worker.running);
            let slot = requests.len();
            requests.push(Receipt {
                worker: worker.number,
                id,
                entered: time::Instant::now().into_std(),
                left: None,
            });
            (slot, guard)
        };
        time::sleep(worker.hold).await;
        let response = Json(json!({
            "id": format!("chatcmpl-{id}"), "object": "chat.completion", "created": 0,
            "model": MODEL, "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "mock"}}]
        }))
        .into_response();
        let (entered, left) = {
            let mut requests = worker.requests.lock();
            drop(guard);
            let left = time::Instant::now().into_std();
            requests[slot].left = Some(left);
            (requests[slot].entered, left)
        };
        writeln!(&worker.log, "{id} {entered:?} {left:?}").expect("worker log");
        response
    }
}

impl Fleet {
    pub async fn start(count: usize, hold: Duration, dir: &Path) -> io::Result<Self> {
        let mut fleet = Self {
            urls: Vec::with_capacity(count),
            requests: Arc::default(),
            servers: JoinSet::new(),
        };
        for number in 0..count {
            let listener = Listener::bind(loopback()).await?;
            fleet
                .urls
                .push(format!("http://{}", listener.local_addr()?));
            let info = || async { Json(json!({"model_path": MODEL, "is_generation": true})) };
            let models = || async { Json(json!({"data": [{"id": MODEL, "owned_by": "sglang"}]})) };
            let loads = |State(worker): State<Arc<Worker>>| ready(worker.loads());
            let routes = Router::new()
                .route("/health", get(|| async { "OK" }))
                .route("/v1/models", get(models))
                .route("/model_info", get(info))
                .route("/server_info", get(info))
                .route("/v1/loads", get(loads))
                .route("/v1/chat/completions", post(Worker::chat))
                .with_state(Arc::new(Worker {
                    number,
                    hold,
                    running: WorkerInFlight::default(),
                    requests: Arc::clone(&fleet.requests),
                    log: File::create(dir.join(format!("worker-{number}.log")))?,
                }));
            fleet
                .servers
                .spawn(async move { axum::serve(listener, routes).await });
        }
        Ok(fleet)
    }

    pub fn urls(&self) -> Vec<&str> {
        self.urls.iter().map(String::as_str).collect()
    }

    /// A pre-kill pick can reach a worker on either side of promotion. Only a pick
    /// in the new term for this request and worker, with no local send, counts.
    pub async fn first_placements(
        &self,
        promoted: Instant,
        gateways: [SocketAddr; 2],
        mut picked: impl AsyncFnMut(SocketAddr, usize, usize) -> PickTime,
    ) -> Result<[Instant; 2], String> {
        let mut next = self
            .requests
            .lock()
            .partition_point(|row| row.entered < promoted);
        let mut first = [None; 2];
        let deadline = time::Instant::now() + ROOM;
        while time::Instant::now() < deadline {
            let receipt = self.requests.lock().get(next).copied();
            let Some(Receipt {
                id,
                worker,
                entered,
                ..
            }) = receipt
            else {
                time::sleep(PACE).await;
                continue;
            };
            next += 1;
            let n = gateway_index(id);
            if first[n].is_some() {
                continue;
            }
            let gateway = gateways[n];
            if picked(gateway, id, worker).await?.is_some()
                && local_pick(gateway, id, &self.urls[worker]).await?.is_none()
            {
                first[n] = Some(entered);
                if let [Some(left), Some(right)] = first {
                    return Ok([left, right]);
                }
            }
        }
        Err(format!(
            "missing a placement from the new leader in {ROOM:?}: {first:?}"
        ))
    }

    pub async fn usage(
        self,
        mut routes: HashMap<usize, (SocketAddr, &str, WriteTimes)>,
        killed: Instant,
        killed_wall: SystemTime,
        after_exit: Range<Instant>,
        recovery: &mut [Recovery; 2],
        mut picked: impl AsyncFnMut(SocketAddr, usize, usize) -> PickTime,
    ) -> Result<Usage, String> {
        let requests = std::mem::take(&mut *self.requests.lock());
        let mut intervals = Vec::with_capacity(requests.len());
        for Receipt {
            worker,
            id,
            entered,
            left,
        } in requests
        {
            let (gateway, named, write) = routes
                .remove(&id)
                .ok_or_else(|| format!("unexpected or repeated request {id}"))?;
            // A write begun before exit can carry an old pick even if write_all returns later.
            let sent = *write.start();
            if sent >= after_exit.start && entered < after_exit.end {
                return Err(format!(
                    "request {id} to {gateway} started at {sent:?} after leader exit and \
                     reached worker {worker} at {entered:?} before promotion at {:?}",
                    after_exit.end
                ));
            }
            if named != self.urls[worker] {
                return Err(format!(
                    "request {id} reached {} but named {named}",
                    self.urls[worker]
                ));
            }
            let left = left.ok_or_else(|| format!("request {id} still in flight"))?;
            let counts = &mut recovery[gateway_index(id)];
            // A selection in the baseline can fall on either side of SIGKILL.
            let local = if entered >= killed && counts.drained.alone > 0 {
                local_pick(gateway, id, named).await?
            } else {
                None
            };
            // The decision lies between the write and receipt. Only a request
            // spanning recovery needs the controller's timestamp to count.
            let stamp = match local {
                None if sent < counts.first && entered >= counts.first => {
                    picked(gateway, id, worker).await?
                }
                _ => local,
            };
            let decided = stamp.and_then(|at| at.duration_since(killed_wall).ok());
            let local = local.is_some() && decided.is_some();
            let at = decided.map_or(sent, |age| killed + age);
            if local && at < after_exit.end {
                return Err(format!(
                    "{gateway} placed request {id} locally at {at:?} without a leader"
                ));
            }
            counts.record(at, local);
            intervals.push(Interval {
                worker,
                entered,
                left,
                local,
            });
        }
        if !routes.is_empty() || recovery.iter().any(|counts| !counts.reconciled()) {
            return Err(format!(
                "unmatched answers {routes:?}, gateway placements {recovery:?}"
            ));
        }
        Ok(Usage {
            killed,
            workers: self.urls.len(),
            intervals,
        })
    }
}

type PickTime = Result<Option<SystemTime>, String>;

fn pick_time(id: usize, micros: Option<u64>) -> PickTime {
    let micros = micros
        .filter(|&at| at > 0)
        .ok_or_else(|| format!("no decision time for request {id}"))?;
    Ok(Some(UNIX_EPOCH + Duration::from_micros(micros)))
}

fn leader_picks(
    ids: Vec<u64>,
    mut explain: impl AsyncFnMut(proto::ExplainRequest) -> Result<proto::DecisionRecord, Status>,
) -> impl AsyncFnMut(SocketAddr, usize, usize) -> PickTime {
    async move |gateway: SocketAddr, id: usize, worker: usize| {
        let mut ask = proto::ExplainRequest::default();
        ask.gateway_id = format!("{GATEWAY_HOST}-{}", gateway.port());
        ask.key = Some(Key::RequestId(id.to_string().into_bytes()));
        let record = match explain(ask).await {
            Ok(record) => record,
            Err(status) if status.code() == Code::NotFound => return Ok(None),
            Err(status) => return Err(format!("explain request {id} from {gateway}: {status}")),
        };
        let Some(Outcome::Pick(pick)) = record.decision.and_then(|decision| decision.outcome)
        else {
            return Ok(None);
        };
        if pick.targets.iter().any(|target| target.id == ids[worker]) {
            pick_time(id, record.at_unix_micros.try_into().ok())
        } else {
            Ok(None)
        }
    }
}

// Only local decisions enter the gateway's ring.
async fn local_pick(gateway: SocketAddr, id: usize, worker: &str) -> PickTime {
    let (status, body) = http_get(gateway, &format!("/policy/explain/{id}")).await?;
    let record: Value =
        serde_json::from_str(&body).map_err(|error| format!("request {id}: {error}"))?;
    let target = record["decision"]["pick"]["targets"][0]["url"]
        .as_str()
        .map(|url| url.trim_end_matches('/'));
    match status {
        200 if target == Some(worker) => pick_time(
            id,
            record["at_unix_micros"]
                .as_str()
                .and_then(|stamp| stamp.parse().ok()),
        ),
        404 if record["code"] == "DECISION_NOT_KEPT" => Ok(None),
        _ => Err(format!(
            "unexpected explanation for {id} at {worker}: {status} {body}"
        )),
    }
}

struct Interval {
    worker: usize,
    entered: Instant,
    left: Instant,
    local: bool,
}

pub struct Usage {
    killed: Instant,
    workers: usize,
    intervals: Vec<Interval>,
}

impl Usage {
    /// Count each guard from entry until release. Only a local send still active
    /// on that worker can account for an excess, and only after the kill.
    pub fn peaks(&self, window: Range<Instant>, limit: usize) -> Result<(usize, usize), String> {
        let mut edges = Vec::with_capacity(self.intervals.len() * 2);
        for request in &self.intervals {
            let start = request.entered.max(window.start);
            let end = request.left.min(window.end);
            if start < end {
                edges.push((start, true, request.worker, request.local));
                edges.push((end, false, request.worker, request.local));
            }
        }
        // A departure frees its place before an arrival at the same instant.
        edges.sort_unstable();
        let mut active = vec![(0, 0); self.workers];
        let (mut fleet, mut controlled) = (0, 0);
        let (mut peak, mut fleet_peak) = (0, 0);
        for (at, entering, worker, local) in edges {
            let (total, by_controller) = &mut active[worker];
            let charged = usize::from(!local);
            if entering {
                *total += 1;
                *by_controller += charged;
                fleet += 1;
                controlled += charged;
                peak = peak.max(*total);
                fleet_peak = fleet_peak.max(fleet);
                if *by_controller > limit || controlled > self.workers * limit {
                    let (sign, offset) = if at < self.killed {
                        ("-", self.killed - at)
                    } else {
                        ("+", at - self.killed)
                    };
                    return Err(format!(
                        "at {at:?} (SIGKILL{sign}{offset:?}), worker {worker} held {by_controller} controller requests \
                         out of {total} (limit {limit}), fleet held {controlled} out of {fleet}"
                    ));
                }
            } else {
                *total -= 1;
                *by_controller -= charged;
                fleet -= 1;
                controlled -= charged;
            }
        }
        Ok((peak, fleet_peak))
    }
}

/// A local send's reason explains a selection already counted by the gateway.
#[derive(Clone, Copy, Debug, Default)]
pub struct Decisions {
    by_controller: u64,
    alone: u64,
    sent_instead_of_retrying: u64,
    nonretryable: u64,
}

impl Decisions {
    pub fn from_metrics(page: &str) -> Result<Self, String> {
        let mut decisions = Self::default();
        for line in page.lines() {
            let counter = match line.split_once(['{', ' ']) {
                Some(("smg_worker_selection_total", labels)) => {
                    if labels.contains("policy=\"controller\"") {
                        &mut decisions.by_controller
                    } else {
                        &mut decisions.alone
                    }
                }
                Some(("smg_policy_placed_without_controller_total", labels)) => {
                    let (reason, _) = labels
                        .strip_prefix("reason=\"")
                        .and_then(|value| value.split_once("\"} "))
                        .ok_or_else(|| format!("no reason in {line:?}"))?;
                    match reason {
                        "busy" | "no-session" | "late" | "no-credit" | "in-flight" => {
                            &mut decisions.sent_instead_of_retrying
                        }
                        "not-asked" | "unsent" | "past-deadline" | "no-target-held" => {
                            &mut decisions.nonretryable
                        }
                        _ => return Err(format!("unknown local placement reason in {line:?}")),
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

    /// Without a copied list, a pick can precede the gateway's new worker list.
    /// The queue covers the client timeout, so retryable sends must stay flat.
    /// Reasons count at send, after selection. Only the drained totals must agree.
    fn held(self, drained: Self, alone_during: u64, replication: Replication) -> bool {
        drained.sent_instead_of_retrying == self.sent_instead_of_retrying
            && drained.sent_instead_of_retrying + drained.nonretryable == drained.alone
            && (replication != Replication::Copying || alone_during == 0)
    }

    pub fn by_controller(self) -> u64 {
        self.by_controller
    }

    pub fn alone(self) -> u64 {
        self.alone
    }
}

/// The first confirmed receipt marks recovery for one gateway. Both local and
/// controller picks count by decision time, even when a receipt comes later.
#[derive(Clone, Copy, Debug)]
pub struct Recovery {
    first: Instant,
    before: Decisions,
    drained: Decisions,
    alone_during: u64,
    alone_after: u64,
    controller_after: u64,
}

impl Recovery {
    pub fn new(first: Instant, before: Decisions, drained: Decisions) -> Self {
        Self {
            first,
            before,
            drained,
            alone_during: 0,
            alone_after: 0,
            controller_after: 0,
        }
    }

    fn record(&mut self, at: Instant, local: bool) {
        match (local, at >= self.first) {
            (true, false) => self.alone_during += 1,
            (true, true) => self.alone_after += 1,
            (false, true) => self.controller_after += 1,
            (false, false) => {}
        }
    }

    fn reconciled(&self) -> bool {
        self.before.alone + self.alone_during + self.alone_after == self.drained.alone
    }

    pub fn held(&self, replication: Replication) -> bool {
        self.before
            .held(self.drained, self.alone_during, replication)
    }

    pub fn alone_during(&self) -> u64 {
        self.alone_during
    }

    pub fn after(&self) -> (u64, u64) {
        (self.controller_after, self.alone_after)
    }
}

/// One real gateway under a controller.
pub struct Gateway {
    address: SocketAddr,
    metrics: SocketAddr,
    _process: Process,
}

impl Gateway {
    /// Starts the gateway under the controller whose gateway listener is at
    /// `controller`, and returns once it is ready and lists every one of
    /// `workers`: a process that answers on a taken port lists none of them.
    pub async fn start(
        controller: SocketAddr,
        workers: &[&str],
        log: &Path,
    ) -> Result<Self, String> {
        let built = Path::new(env!("CARGO_BIN_EXE_smg-grand-central")).with_file_name("smg");
        let program = std::env::var_os("SMG_GATEWAY_BIN").map_or(built, PathBuf::from);
        on_free_ports(|| async {
            let (address, metrics, listeners) =
                gateway_ports().map_err(|error| format!("gateway ports: {error}"))?;
            let mut command = Command::new(&program);
            command
                .arg("launch")
                .args(["--host", "127.0.0.1", "--port", &address.port().to_string()])
                .args(["--prometheus-host", "127.0.0.1"])
                .args(["--prometheus-port", &metrics.port().to_string()])
                .args(["--grand-central", "on"])
                .args(["--grand-central-address", &controller.to_string()])
                // A retry could leave a local pick for a controller's receipt.
                .arg("--disable-retries")
                .arg("--debug-headers")
                .env("HOSTNAME", GATEWAY_HOST)
                .env("TOKIO_WORKER_THREADS", "4");
            drop(listeners);
            let mut process = Process::spawn(command, log)?;
            let deadline = time::Instant::now() + ROOM;
            process
                .until(address, "/readiness", deadline, |status, _| status == 200)
                .await?;
            process
                .until(address, "/workers", deadline, |status, body| {
                    status == 200 && workers.iter().all(|url| body.contains(url))
                })
                .await?;
            Ok(Self {
                address,
                metrics,
                _process: process,
            })
        })
        .await
    }

    pub fn address(&self) -> SocketAddr {
        self.address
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
    /// The place in `replicas` of the replica that leads.
    leads: usize,
    election: ElectionSettings,
    lease_file: FileLease,
    latest: LeaseRead,
    _lease: tempfile::TempDir,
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
    started: time::Instant,
    record: LeaseRecord,
}

impl LeaseRead {
    fn read(file: &mut FileLease) -> Result<Self, String> {
        let started = time::Instant::now();
        let record = file
            .read()
            .map_err(|error| error.to_string())?
            .ok_or_else(|| format!("no lease at {}", file.path().display()))?;
        Ok(Self { started, record })
    }

    fn agreed(file: &mut FileLease, holder: &str, term: u64) -> Result<Self, String> {
        let sample = Self::read(file)?;
        if sample.record.holder != holder || sample.record.term != term {
            return Err(format!(
                "expected {holder} in term {term}, read {:?}",
                sample.record
            ));
        }
        Ok(sample)
    }

    fn promoted(&self, file: &mut FileLease, holder: &str, term: u64) -> Result<Self, String> {
        let previous = self.record.term;
        if term != previous + 1 {
            return Err(format!(
                "expected one takeover from term {previous}, saw term {term}"
            ));
        }
        Self::agreed(file, holder, term)
    }

    // From agreement through exit only the renewal stamp may advance.
    fn advance(&mut self, next: Self) -> Result<bool, String> {
        let old = self.record.renewed_at_micros;
        let new = next.record.renewed_at_micros;
        let mut expected = self.record.clone();
        expected.renewed_at_micros = new;
        if next.record != expected || new < old {
            return Err(format!(
                "unexpected lease change from {:?} to {:?}",
                self.record, next.record
            ));
        }
        *self = next;
        Ok(new > old)
    }

    /// A renewal can land as the previous read starts. From then through
    /// SIGKILL, allow only the intended delay plus `KILL_TOLERANCE`.
    async fn try_kill(
        &mut self,
        delay: Duration,
        deadline: time::Instant,
        mut read: impl FnMut() -> Result<Self, String>,
        kill: impl Future<Output = Result<(), String>>,
    ) -> Result<Option<(Instant, SystemTime, Duration)>, String> {
        // Keep rejected reads so a retry must see a fresh renewal.
        let previous = self.started;
        let renewed = self.advance(read()?)?;
        let due = time::Instant::now() + delay;
        let latest = deadline.min(previous + delay + KILL_TOLERANCE);
        if !renewed || due > latest {
            return Ok(None);
        }
        if !delay.is_zero() {
            time::sleep_until(due).await;
        }
        // The next tick dates from the start of the last tick. A slow
        // write can leave less than a period between visible renewals.
        if self.advance(read()?)? {
            return Ok(None);
        }
        // The controller log uses this host's wall clock.
        let wall = SystemTime::now();
        let killed = time::Instant::now();
        if killed > latest {
            return Ok(None);
        }
        kill.await?;
        let sent = time::Instant::now();
        if sent > latest {
            return Err(format!(
                "SIGKILL returned {:?} past the deadline",
                sent - latest
            ));
        }
        Ok(Some((killed.into_std(), wall, killed - previous)))
    }
}

fn check_exit(
    status: ExitStatus,
    renewed: &LeaseRecord,
    after: &LeaseRecord,
) -> Result<(), String> {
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

fn start_leader<T>(
    mut start: impl FnMut(u16) -> Result<T, String>,
    mut standby_free: impl FnMut(u16) -> io::Result<bool>,
) -> Result<(T, u16), String> {
    for port in pair::ports(LEADER).take(NUMBERS) {
        let conflict = format!("listener replication on {LEADER}:{port}: {PORT_TAKEN}");
        let leader = match start(port) {
            Err(error) if error.contains(&conflict) => continue,
            started => started?,
        };
        // Hold the leader's port while checking for a surviving standby.
        if standby_free(port).map_err(|error| format!("{STANDBY}:{port}: {error}"))? {
            return Ok((leader, port));
        }
    }
    Err(format!("no free replication port in {NUMBERS} attempts"))
}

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
        let (mut leader, port) = start_leader(
            |port| {
                Replica::start_on(
                    "faults-leader",
                    (LEADER, port),
                    Lease::File(&file),
                    election,
                    &leader_flags,
                )
            },
            |port| pair::free(STANDBY, port),
        )?;
        // Started beside an empty lease, the standby could take it first.
        let asked = Instant::now();
        while !leader.leader().await.is_some_and(|info| info.is_leader) {
            if asked.elapsed() > ROOM {
                return Err(format!("the leader did not lead in {ROOM:?}"));
            }
            time::sleep(PACE).await;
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
        let mut lease_file = FileLease::new(file);
        let latest = LeaseRead::agreed(&mut lease_file, &replicas[leads].identity(), term)?;
        Ok(Self {
            replicas,
            record,
            leads,
            election,
            lease_file,
            latest,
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

    async fn control(&self) -> Result<GrandCentralClient<Channel>, String> {
        let control = self.replicas[self.leads].control;
        let channel = Channel::from_shared(format!("http://{control}"))
            .map_err(|error| error.to_string())?
            .connect()
            .await
            .map_err(|error| format!("the control listener: {error}"))?;
        Ok(GrandCentralClient::new(channel))
    }

    /// Explain serves records from the replica's current term only.
    pub async fn picks(
        &self,
        ids: Vec<u64>,
    ) -> Result<impl AsyncFnMut(SocketAddr, usize, usize) -> PickTime, String> {
        snapshot_at(&self.replicas[self.leads], &ids).await?;
        let mut door = self.control().await?;
        let explain = async move |ask: proto::ExplainRequest| {
            door.explain(stating(ask))
                .await
                .map(tonic::Response::into_inner)
        };
        Ok(leader_picks(ids, explain))
    }

    /// Registers each of `urls` at the replica that leads as a worker of
    /// the load's model, its checks off so it is ready at its registration,
    /// and returns the ids.
    pub async fn register(&self, urls: &[&str]) -> Result<Vec<u64>, String> {
        let mut door = self.control().await?;
        let mut ids = Vec::with_capacity(urls.len());
        for url in urls {
            let mut ask = proto::RegisterWorkerRequest::default();
            ask.spec = Some({
                let mut spec = proto::WorkerSpec::default();
                (*url).clone_into(&mut spec.url);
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
                .map_err(|status| format!("the door took no registration of {url}: {status}"))?;
            match answer.into_inner().event {
                Some(Event::Registered(row)) => ids.push(row.id),
                other => return Err(format!("a registration answered {other:?}")),
            }
        }
        Ok(ids)
    }

    /// Waits until the standby holds every one of `workers`: a watch it
    /// serves, which it does once synced with its leader's log, opens with
    /// a snapshot of them.
    pub async fn caught_up(&self, workers: &[u64]) -> Result<(), String> {
        let started = Instant::now();
        loop {
            match snapshot_at(&self.replicas[1], workers).await {
                Ok(()) => return Ok(()),
                Err(_) if started.elapsed() < ROOM => time::sleep(PACE).await,
                Err(error) => return Err(format!("standby still behind in {ROOM:?}: {error}")),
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
        let mut read = || LeaseRead::read(&mut self.lease_file);
        let last = &mut self.latest;
        last.advance(read()?)?;
        let deadline = last.started + ROOM;
        let leader = &mut self.replicas[0];
        while time::Instant::now() < deadline {
            time::sleep(LEASE_LOOK).await;
            if let Some(sample) = last
                .try_kill(delay, deadline, &mut read, async { leader.kill() })
                .await?
            {
                check_exit(leader.exited()?, &last.record, &read()?.record)?;
                return Ok(sample);
            }
        }
        Err(format!(
            "no renewal in {ROOM:?} allowed a kill within {KILL_TOLERANCE:?} of {at:?}"
        ))
    }

    /// The RPC proves the new term is live. Polling and delivery take time.
    pub async fn wait_for_leader(&mut self) -> Result<(), String> {
        let term = self.latest.record.term;
        let answer = self
            .record
            .promoted(&mut self.replicas[1..], term, ROOM)
            .await?;
        self.latest = self.latest.promoted(
            &mut self.lease_file,
            &self.replicas[1].identity(),
            answer.info.term,
        )?;
        self.leads = 1;
        Ok(())
    }

    /// The time and sync state must come from the same term's first leading line.
    pub async fn promotion_after(&self, killed: SystemTime) -> Result<(Duration, bool), String> {
        let replica = &self.replicas[self.leads];
        let term = self.latest.record.term;
        if !replica.logs(|r| r.takes().contains(&term)).await {
            return Err(format!("no leading line for term {term}"));
        }
        promotion_after(&replica.log(), term, killed)
            .ok_or_else(|| format!("invalid promotion time or took_unsynced for term {term}"))
    }

    /// No two replicas answered as the leader at once over the run.
    pub fn check(&mut self) -> Result<(), String> {
        self.latest
            .advance(LeaseRead::read(&mut self.lease_file)?)?;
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

// This fleet fits on one page. Its order can change across promotion.
fn same_fleet(registered: &[u64], page: &proto::WorkerSnapshot) -> bool {
    let mut expected: HashSet<_> = registered.iter().copied().collect();
    page.last
        && page.workers.len() == registered.len()
        && page.workers.iter().all(|row| expected.remove(&row.id))
}

async fn snapshot_at(replica: &Replica, registered: &[u64]) -> Result<(), String> {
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
    let first = time::timeout(ROOM, events.message())
        .await
        .map_err(|_| "no event".to_owned())?
        .map_err(|status| status.to_string())?;
    match first.and_then(|event| event.event) {
        Some(Event::Snapshot(rows)) if same_fleet(registered, &rows) => Ok(()),
        Some(Event::Snapshot(rows)) => {
            Err(format!("expected worker IDs {registered:?}, got {rows:?}"))
        }
        other => Err(format!("a watch opened with {other:?}")),
    }
}

fn lease_read(value: u64) -> LeaseRead {
    let mut record = LeaseRecord::default();
    "leader".clone_into(&mut record.holder);
    record.term = 1;
    record.acquired_at_micros = 10;
    record.renewed_at_micros = 10 + value;
    record.duration_ms = 3_000;
    LeaseRead {
        started: time::Instant::now(),
        record,
    }
}

#[test]
fn a_gateway_inherits_neither_proxies_nor_caller_authentication() {
    let dir = tempfile::tempdir().expect("gateway log");
    let mut command = Command::new("env");
    command.env_clear().env("TOKIO_WORKER_THREADS", "4");
    for setting in [
        "HTTP_PROXY",
        "SMG_API_KEY",
        "SMG_TENANT_API_KEYS_FILE",
        "CONTROL_PLANE_API_KEYS",
        "CONTROL_PLANE_API_KEYS_FILE",
        "JWT_ISSUER",
        "JWT_AUDIENCE",
        "JWT_JWKS_URI",
    ] {
        command.env(setting, "test");
    }
    let mut process = Process::spawn(command, &dir.path().join("env.log")).expect("env");
    assert!(process.child.wait().expect("env exits").success());
    assert_eq!(process.tail(), "TOKIO_WORKER_THREADS=4");
}

#[test]
fn both_gateway_ports_stay_reserved_until_the_pair_is_chosen() {
    let (http, metrics, _listeners) = gateway_ports().expect("gateway ports");
    assert_ne!(http, metrics);
    for address in [http, metrics] {
        let result = TcpListener::bind(address);
        assert_eq!(
            result.expect_err("reserved").kind(),
            io::ErrorKind::AddrInUse
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_stalled_startup_probe_still_reports_a_bind_failure_or_the_deadline() {
    let listener = Listener::bind(loopback()).await.expect("a silent listener");
    let address = listener.local_addr().expect("the taken port");
    let dir = tempfile::tempdir().expect("gateway log");
    for (path, exited, remaining) in [("/readiness", true, ROOM), ("/workers", false, PACE * 3)] {
        let log = dir.path().join(path.trim_start_matches('/'));
        let child = Command::new("cat")
            .stdin(Stdio::piped())
            .spawn()
            .expect("a child waiting on stdin");
        let mut process = Process { child, log };
        if exited {
            std::fs::write(&process.log, PORT_TAKEN).expect("the bind error");
            process.child.wait().expect("child exits on EOF");
        }
        let deadline = time::Instant::now() + remaining;
        let probe = process.until(address, path, deadline, |_, _| true);
        let error = time::timeout(PACE * 4, probe)
            .await
            .expect("a silent peer cannot hide an exit or consume a new budget")
            .expect_err("no response");
        assert_eq!(error.contains("not ready"), !exited, "{error}");
        assert_eq!(time::Instant::now() < deadline, exited);
        let mut first = Some(error);
        let started = on_free_ports(|| ready(first.take().map_or(Ok(()), Err))).await;
        assert_eq!(started.is_ok(), exited, "only a bind failure retries");
    }
}

#[test]
fn the_standby_must_keep_the_registered_fleet_through_promotion() {
    let registered = [1, 2, 3, 4];
    for (ids, last, expected) in [
        (vec![2, 3, 4, 1], true, true),
        (vec![1, 2, 3], true, false),
        (vec![1, 2, 3, 3], true, false),
        (vec![1, 2, 3, 5], true, false),
        (vec![1, 2, 3, 4, 5], true, false),
        (vec![1, 2, 3, 4], false, false),
    ] {
        let mut page = proto::WorkerSnapshot::default();
        page.last = last;
        for &id in &ids {
            let mut row = proto::WorkerRow::default();
            row.id = id;
            page.workers.push(row);
        }
        assert_eq!(
            same_fleet(&registered, &page),
            expected,
            "{ids:?}, last={last}"
        );
    }
}

#[test]
fn only_a_conflict_on_the_pairs_port_retries_controller_startup() {
    let taken = "listener replication on 127.0.0.1:PORT: Address already in use (os error 98)";
    let other = "listener gateway on 127.0.0.1:PORT: Address already in use (os error 98)";
    for (mut failures, mut probe, attempts, succeeds) in [
        (vec![taken], Ok(true), 2, true),
        (vec![], Ok(false), 2, true),
        (vec![taken; NUMBERS], Ok(true), NUMBERS, false),
        (vec![], Err(io::ErrorKind::PermissionDenied), 1, false),
        (vec!["controller exited at its start"], Ok(true), 1, false),
        (vec!["controller bound nothing in 30s"], Ok(true), 1, false),
        (vec![other], Ok(true), 1, false),
    ] {
        let mut starts = 0;
        let result = start_leader(
            |port| {
                starts += 1;
                match failures.pop() {
                    Some(error) => Err(error.replace("PORT", &port.to_string())),
                    None => Ok(()),
                }
            },
            |_| std::mem::replace(&mut probe, Ok(true)).map_err(io::Error::from),
        );
        assert_eq!((starts, result.is_ok()), (attempts, succeeds), "{result:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_late_wakeup_counts_in_both_the_worker_report_and_the_receipt() {
    use std::task::{Context, Waker};

    let worker = Arc::new(Worker {
        number: 0,
        hold: Duration::from_millis(400),
        running: WorkerInFlight::default(),
        requests: Arc::default(),
        log: tempfile::tempfile().expect("worker log"),
    });
    let mut headers = HeaderMap::new();
    headers.insert("x-request-id", "17".parse().expect("an id"));
    let mut request = pin!(Worker::chat(
        State(Arc::clone(&worker)),
        headers,
        Bytes::new()
    ));
    assert!(request
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_pending());
    let elapsed = Duration::from_millis(410);
    time::advance(elapsed).await;
    assert_eq!(worker.loads().0["loads"][0]["num_running_reqs"], 1);
    assert_eq!(request.await.status(), StatusCode::OK);
    assert_eq!(worker.loads().0["loads"][0]["num_running_reqs"], 0);
    let recorded = worker.requests.lock();
    let request = &recorded[0];
    assert_eq!(request.id, 17);
    assert_eq!(request.left, Some(request.entered + elapsed));
}

fn received(url: &str, arrivals: impl IntoIterator<Item = (usize, Instant)>) -> Fleet {
    let mut requests: Vec<_> = arrivals
        .into_iter()
        .map(|(id, entered)| Receipt {
            worker: 0,
            id,
            entered,
            left: Some(entered + Duration::from_millis(400)),
        })
        .collect();
    requests.sort_by_key(|row| row.entered);
    Fleet {
        urls: vec![url.to_owned()],
        requests: Arc::new(Mutex::new(requests)),
        servers: JoinSet::new(),
    }
}

#[tokio::test(start_paused = true)]
async fn only_requests_sent_before_exit_can_reach_a_worker_before_promotion() {
    let url = "http://127.0.0.1:9010";
    let killed = time::Instant::now().into_std();
    let ms = Duration::from_millis;
    let exited = killed + ms(5);
    let promoted = killed + ms(3_000);
    for (issued, completed, arrival, allowed) in [
        (4, 4, 1_000, true),
        (4, 6, 1_000, true),
        (5, 5, 1_000, false),
        (6, 7, 2_999, false),
        (6, 7, 3_000, true),
        (6, 7, 3_001, true),
    ] {
        let fleet = received(url, [(7, killed + ms(arrival))]);
        let write = killed + ms(issued)..=killed + ms(completed);
        let routes = HashMap::from([(7, (loopback(), url, write))]);
        let empty = Decisions::default();
        let mut recovery = [Recovery::new(promoted, empty, empty); 2];
        let result = fleet
            .usage(
                routes,
                killed,
                UNIX_EPOCH,
                exited..promoted,
                &mut recovery,
                async |_, _, _| Ok(None),
            )
            .await;
        assert_eq!(
            result.is_ok(),
            allowed,
            "request 7 issued at +{issued} ms, exit {exited:?}, arrived at +{arrival} ms"
        );
    }
}

fn pick_at(target: &str, at: &str) -> Value {
    json!({
        "at_unix_micros": at,
        "decision": {"pick": {"targets": [{"url": target}]}}
    })
}

async fn explain_gateway(servers: &mut JoinSet<io::Result<()>>, router: Router) -> SocketAddr {
    let listener = Listener::bind(loopback()).await.expect("the gateway port");
    let gateway = listener.local_addr().expect("the gateway");
    let router = router.fallback(|| async {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"code": "DECISION_NOT_KEPT"})),
        )
    });
    servers.spawn(async move { axum::serve(listener, router).await });
    gateway
}

fn explained_id(ask: &proto::ExplainRequest) -> Option<usize> {
    let Key::RequestId(key) = ask.key.as_ref()? else {
        return None;
    };
    std::str::from_utf8(key).ok()?.parse().ok()
}

fn controller_pick(worker: u64, micros: i64) -> proto::DecisionRecord {
    let mut target = proto::Target::default();
    target.id = worker;
    let mut pick = proto::Pick::default();
    pick.targets.push(target);
    let mut decision = proto::Decision::default();
    decision.outcome = Some(Outcome::Pick(pick));
    let mut record = proto::DecisionRecord::default();
    record.decision = Some(decision);
    record.at_unix_micros = micros;
    record
}

#[tokio::test(start_paused = true)]
async fn only_a_receipt_explained_by_the_promoted_leader_dates_recovery() {
    let url = "http://worker";
    let mut gateways = [loopback(); 2];
    let mut servers = JoinSet::new();
    for gateway in &mut gateways {
        let local = get(move || async move { Json(pick_at(url, "1")) });
        let router = Router::new().route("/policy/explain/3", local);
        *gateway = explain_gateway(&mut servers, router).await;
    }
    let promoted = time::Instant::now().into_std();
    for (old, first) in [(0, 2), (1, 3), (3, 4), (4, 3)] {
        let arrivals = [(1, 0), (2, old), (3, 1), (5, 2), (7, 3), (4, first), (6, 5)];
        let fleet = received(
            url,
            arrivals.map(|(id, step)| (id, promoted + PACE * step - PACE)),
        );
        let explain = async |ask: proto::ExplainRequest| {
            let id = explained_id(&ask).expect("numeric request ID");
            assert_eq!(
                ask.gateway_id,
                format!("faults-{}", gateways[id % 2].port())
            );
            assert_ne!(id, 1, "the worker received this request before promotion");
            if id == 2 {
                return Err(Status::not_found("old leader"));
            }
            Ok(controller_pick(if id == 5 { 99 } else { 42 }, 1))
        };
        let actual = fleet
            .first_placements(promoted, gateways, leader_picks(vec![42], explain))
            .await;
        assert_eq!(
            actual,
            Ok([promoted + PACE * (first - 1), promoted + PACE * 2]),
            "old pick at step {old}, first new pick at {first}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_local_send_needs_the_gateways_pick_for_that_request_and_worker() {
    let url = "http://127.0.0.1:9010";
    let missing = json!({"code": "DECISION_NOT_KEPT"});
    let sent = time::Instant::now().into_std();
    // Request 9 can use the last counted send before the earlier pick for 7 arrives.
    let signal = sent + Duration::from_secs(1);
    let killed = UNIX_EPOCH + Duration::from_secs(1);
    let promoted = signal + Duration::from_secs(3);
    let arrival = promoted + Duration::from_millis(1);
    for (named, status, record, count, expected) in [
        (url, StatusCode::OK, pick_at(url, "999999"), 1, Some(false)),
        (url, StatusCode::OK, pick_at(url, "1000000"), 1, None),
        (url, StatusCode::OK, pick_at(url, "3999999"), 2, None),
        (url, StatusCode::OK, pick_at(url, "4000000"), 2, Some(true)),
        (url, StatusCode::OK, pick_at(url, "4000000"), 1, None),
        (url, StatusCode::OK, pick_at(url, "bad"), 2, None),
        (url, StatusCode::NOT_FOUND, missing.clone(), 1, Some(false)),
        (url, StatusCode::NOT_FOUND, missing, 2, None),
        (
            url,
            StatusCode::NOT_FOUND,
            json!({"code": "EXPLAIN_SAMPLE_OFF"}),
            1,
            None,
        ),
        ("other", StatusCode::OK, pick_at(url, "4000001"), 2, None),
        (url, StatusCode::OK, pick_at("other", "4000001"), 2, None),
        (
            url,
            StatusCode::OK,
            json!({"decision": {"shed": {}}}),
            2,
            None,
        ),
    ] {
        let explain = get(move || async move { (status, Json(record)) });
        let router = Router::new().route("/policy/explain/7", explain).route(
            "/policy/explain/9",
            get(move || async move { Json(pick_at(url, "4000002")) }),
        );
        let mut servers = JoinSet::new();
        let gateway = explain_gateway(&mut servers, router).await;
        let fleet = received(url, [(9, arrival), (7, arrival)]);
        let routes = HashMap::from([
            (7, (gateway, named, sent..=sent)),
            (9, (gateway, url, sent..=sent)),
        ]);
        let empty = Decisions::default();
        let mut recovery = [Recovery::new(arrival, empty, empty); 2];
        recovery[1].drained.alone = count;
        let result = fleet
            .usage(
                routes,
                signal,
                killed,
                signal..promoted,
                &mut recovery,
                async |_, _, _| Ok(None),
            )
            .await
            .map(|usage| {
                assert!(usage.intervals[0].local);
                usage.intervals[1].local
            });
        assert_eq!(result.ok(), expected, "request 7 named {named}, {status}");
    }
}

#[tokio::test(start_paused = true)]
async fn both_gateways_count_decisions_at_recovery_even_when_receipts_and_scrapes_lag() {
    let killed = time::Instant::now().into_std();
    let at = |ms| killed + Duration::from_millis(ms);
    let url = "http://worker";
    for (placed, [left, right], after) in [
        (4, [10, 10], [0, 0]),
        (5, [5, 7], [1, 0]),
        (5, [10, 10], [1, 0]),
        (6, [10, 10], [1, 0]),
        (7, [7, 7], [1, 1]),
        (7, [10, 10], [1, 1]),
        (9, [10, 10], [1, 1]),
    ] {
        let mut servers = JoinSet::new();
        let mut gateways = [loopback(); 2];
        for (n, gateway) in gateways.iter_mut().enumerate() {
            let decision = pick_at(url, &(placed * 1000).to_string());
            let local = get(move || async move { Json(decision) });
            let router = Router::new().route(&format!("/policy/explain/{n}"), local);
            *gateway = explain_gateway(&mut servers, router).await;
        }
        let arrivals = [12, 12, 5, 7, left, right, 9, 9, 11, 11, 12, 12].map(at);
        let fleet = received(url, arrivals.into_iter().enumerate());
        let routes = (0..arrivals.len())
            .map(|id| {
                let sent = match id {
                    0..=5 => at(1),
                    6..=9 => killed,
                    _ => at(8),
                };
                (id, (gateways[gateway_index(id)], url, sent..=sent))
            })
            .collect();
        // 4 and 5 started after exit. Only 8 and 9 of the older requests were reissued.
        let mut picked = leader_picks(vec![42], async |ask| {
            let ms = match explained_id(&ask).expect("numeric request ID") {
                2 => 4,
                3 => 6,
                4 | 5 | 8 | 9 => placed,
                6 | 7 => return Err(Status::not_found("old leader")),
                _ => return Err(Status::invalid_argument("no controller timestamp needed")),
            };
            Ok(controller_pick(42, ms * 1_000))
        });
        let first = fleet
            .first_placements(at(3), gateways, &mut picked)
            .await
            .expect("a new placement for each gateway");
        assert_eq!(first, [at(5), at(7)]);
        let final_counts = Decisions::from_metrics(
            "smg_worker_selection_total{policy=\"controller\"} 5\n\
             smg_worker_selection_total{policy=\"default\"} 1\n\
             smg_policy_placed_without_controller_total{reason=\"no-target-held\"} 1",
        )
        .expect("drained gateway");
        let mut recovery =
            first.map(|entry| Recovery::new(entry, Decisions::default(), final_counts));
        fleet
            .usage(
                routes,
                killed,
                UNIX_EPOCH,
                at(1)..at(3),
                &mut recovery,
                picked,
            )
            .await
            .expect("all placements match");
        for (counts, local) in recovery.iter().zip(after) {
            assert_eq!(
                counts.after(),
                (1 + 2 * local, local),
                "picks at +{placed} ms, receipts at +{left} and +{right} ms"
            );
            assert_eq!(counts.alone_during(), 1 - local);
            assert_eq!(counts.held(Replication::Copying), local == 1);
            assert!(counts.held(Replication::Off));
            assert!(counts.held(Replication::Refused));
        }
    }
}

fn measured(
    requests: &[(usize, u64, u64, bool)],
    window: Range<u64>,
    limit: usize,
) -> Result<(usize, usize), String> {
    let origin = time::Instant::now().into_std();
    let at = |ms| origin + Duration::from_millis(ms);
    let intervals = requests
        .iter()
        .map(|&(worker, start, end, local)| Interval {
            worker,
            entered: at(start),
            left: at(end),
            local,
        })
        .collect();
    Usage {
        killed: at(window.start),
        workers: 2,
        intervals,
    }
    .peaks(at(window.start)..at(window.end), limit)
}

#[tokio::test(start_paused = true)]
async fn an_excess_dates_the_first_overlap_from_the_kill() {
    let killed = time::Instant::now().into_std();
    let step = Duration::from_millis(10);
    let end = killed + step * 2;
    for (entered, offset) in [
        (killed - step, "-10ms"),
        (killed, "+0ns"),
        (killed + step, "+10ms"),
    ] {
        let usage = Usage {
            killed,
            workers: 1,
            intervals: vec![Interval {
                worker: 0,
                entered,
                left: end,
                local: false,
            }],
        };
        let excess = usage.peaks(killed - step..end, 0).expect_err("over limit");
        assert!(excess.contains(&format!("SIGKILL{offset}")), "{excess}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_request_counts_until_its_worker_finishes_it() {
    for (end, fifth, peak) in [(410, 401, 5), (401, 401, 4), (400, 401, 4)] {
        let requests = [
            (0, 0, end, false),
            (0, 10, 420, false),
            (0, 20, 430, false),
            (0, 30, 440, false),
            (0, fifth, 810, false),
            (1, 350, 760, false),
        ];
        assert_eq!(
            measured(&requests, 400..500, 5),
            Ok((peak, peak + 1)),
            "first ends at {end}, fifth starts at {fifth}"
        );
        assert_eq!(measured(&requests, 400..500, 4).is_ok(), peak <= 4);
    }
}

#[tokio::test(start_paused = true)]
async fn only_a_local_request_still_on_that_worker_can_explain_an_excess() {
    for (worker, start, end, fifth_by_controller, allowed) in [
        (1, 200, 610, true, false),
        (0, 0, 400, true, false),
        (0, 0, 401, true, false),
        (0, 810, 1_210, true, false),
        (0, 200, 610, true, false),
        (0, 200, 610, false, true),
    ] {
        let mut requests = vec![
            (0, 300, 700, false),
            (0, 320, 720, false),
            (0, 340, 740, false),
            (0, 360, 760, false),
            (worker, start, end, true),
        ];
        if fifth_by_controller {
            requests.push((0, 401, 801, false));
        }
        assert_eq!(
            measured(&requests, 100..1_300, 4).is_ok(),
            allowed,
            "local request on {worker} from {start} to {end}"
        );
    }
}

#[test]
fn every_drained_local_selection_needs_one_known_reason() {
    let reasons = |reason, n| {
        format!("smg_policy_placed_without_controller_total{{reason=\"{reason}\"}} {n}\n")
    };
    let first = Decisions::default();
    for (local, recorded, expected) in [
        (0, String::new(), true),
        (
            0,
            "smg_policy_placed_without_controller_total 1".to_owned(),
            false,
        ),
        (0, reasons("unknown", 0), false),
        (1, String::new(), false),
        (1, reasons("unknown", 1), false),
        (
            1,
            "smg_policy_placed_without_controller_total{other_reason=\"unsent\"} 1".to_owned(),
            false,
        ),
        (
            1,
            "smg_policy_placed_without_controller_total{} 1".to_owned(),
            false,
        ),
        (1, reasons("unsent", 2), false),
        (2, reasons("no-target-held", 1), false),
        (
            2,
            reasons("no-target-held", 1) + &reasons("unsent", 1),
            true,
        ),
        (2, reasons("past-deadline", 1) + &reasons("busy", 1), false),
    ] {
        let page = format!("smg_worker_selection_total{{policy=\"default\"}} {local}\n{recorded}");
        let held = Decisions::from_metrics(&page)
            .is_ok_and(|drained| first.held(drained, 0, Replication::Off));
        assert_eq!(held, expected, "{page}");
    }
}

#[test]
fn a_gateway_holds_retryable_requests_through_its_first_controller_placement() {
    let sample = |local: u64, reason: &str, sent: u64| {
        Decisions::from_metrics(&format!(
            r#"smg_worker_selection_total{{model="m",policy="default"}} {local}
smg_policy_placed_without_controller_total{{reason="{reason}"}} {sent}"#
        ))
        .expect("a metrics page")
    };
    for replication in [Replication::Copying, Replication::Off, Replication::Refused] {
        for (reason, retry) in [
            ("busy", true),
            ("no-session", true),
            ("late", true),
            ("no-credit", true),
            ("in-flight", true),
            ("no-target-held", false),
            ("past-deadline", false),
            ("not-asked", false),
            ("unsent", false),
        ] {
            let before = sample(2, reason, 2);
            let allowed = !retry && replication != Replication::Copying;
            for (baseline, during, drained, expected) in [
                (before, 0, before, true),
                (before, 1, sample(3, reason, 3), allowed),
                (before, 0, sample(3, reason, 3), !retry),
                (sample(3, reason, 2), 0, sample(3, reason, 3), !retry),
                (before, 0, sample(3, reason, 2), false),
                (before, 1, sample(3, reason, 4), false),
            ] {
                assert_eq!(
                    baseline.held(drained, during, replication),
                    expected,
                    "{replication:?}, {reason}, before {baseline:?}, during {during}, drained {drained:?}"
                );
            }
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
        let result = check_exit(status, &lease_read(1).record, &lease_read(lease).record);
        assert_eq!(result.is_ok(), valid, "{status}, lease {lease}");
    }
}

#[test]
fn the_lease_file_must_match_the_leader_rpc_on_both_sides_of_the_kill() {
    let dir = tempfile::tempdir().expect("lease directory");
    let mut file = FileLease::new(dir.path().join("lease"));
    assert!(LeaseRead::agreed(&mut file, "leader", 1).is_err());
    let initial = lease_read(1);
    for (holder, term, agreed, promoted) in [
        ("leader", 1, true, false),
        ("standby", 1, false, false),
        ("leader", 2, false, false),
        ("", 1, false, false),
        ("standby", 2, false, true),
        ("standby", 3, false, false),
    ] {
        let mut record = lease_read(1).record;
        holder.clone_into(&mut record.holder);
        record.term = term;
        std::fs::write(
            file.path(),
            serde_json::to_vec(&record).expect("lease JSON"),
        )
        .expect("a lease file");
        let result = LeaseRead::agreed(&mut file, "leader", 1);
        assert_eq!(result.is_ok(), agreed, "{record:?}");
        let result = initial.promoted(&mut file, "standby", term);
        assert_eq!(result.is_ok(), promoted, "{record:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn only_the_agreed_lease_can_renew_before_the_kill() {
    for (holder, term, acquired, renewed, expected) in [
        ("leader", 1, 10, 21, Ok(true)),
        ("leader", 1, 10, 20, Ok(false)),
        ("leader", 1, 10, 19, Err(())),
        ("standby", 1, 10, 21, Err(())),
        ("", 1, 10, 21, Err(())),
        ("leader", 3, 10, 21, Err(())),
        ("leader", 1, 11, 21, Err(())),
    ] {
        let mut last = lease_read(10);
        let read = || {
            let mut sample = lease_read(0);
            holder.clone_into(&mut sample.record.holder);
            sample.record.term = term;
            sample.record.acquired_at_micros = acquired;
            sample.record.renewed_at_micros = renewed;
            Ok(sample)
        };
        let deadline = last.started + ROOM;
        let mut sent = false;
        let result = last
            .try_kill(Duration::ZERO, deadline, read, async {
                sent = true;
                Ok(())
            })
            .await;
        assert_eq!(
            result.map(|kill| kill.is_some()).map_err(|_| ()),
            expected,
            "{holder} {term} acquired {acquired} renewed {renewed}"
        );
        assert_eq!(sent, expected == Ok(true));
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
            time::advance(ms(gap)).await;
            let mut next = Some(lease_read(value));
            time::advance(ms(reading)).await;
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
            time::advance(ms(gap)).await;
            let mut sent = false;
            let kill = async {
                sent = true;
                time::advance(ms(signal)).await;
                Ok(())
            };
            let (result, ()) = tokio::join!(biased;
                last.try_kill(delay, deadline, || Ok(lease_read(1)), kill),
                time::advance(delay + ms(late))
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

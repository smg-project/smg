//! A fault case owns its controllers, gateways and HTTP workers until it drops them.

use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs::File,
    future::{ready, Future},
    io::{self, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener},
    ops::Range,
    os::unix::process::ExitStatusExt,
    path::{Path, PathBuf},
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
    elector::ElectionSettings,
    proto::{
        self, grand_central_client::GrandCentralClient, register_worker_request::Mode,
        worker_event::Event,
    },
};
use tokio::{net::TcpListener as Listener, task::JoinSet, time};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Request};

use crate::{
    load::MODEL,
    net::{http_get, loopback},
    pair,
    replicas::{lease_dir, Lease, Record, Replica, ROOM},
};

pub mod churn;

/// The leader's address and the standby's: replicas of one lease listen on
/// one replication port, each at an address of its own.
const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));

const OPERATOR: &str = "faults-operator";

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
            time::sleep(PACE).await;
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

    pub async fn usage(
        self,
        mut routes: HashMap<usize, (SocketAddr, &str, Instant)>,
        killed: Instant,
        killed_wall: SystemTime,
        after_exit: Range<Instant>,
        mut local_sends: HashMap<SocketAddr, u64>,
    ) -> Result<Usage, String> {
        let leaderless = killed_wall..killed_wall + (after_exit.end - killed);
        let requests = std::mem::take(&mut *self.requests.lock());
        let mut intervals = Vec::with_capacity(requests.len());
        for Receipt {
            worker,
            id,
            entered,
            left,
        } in requests
        {
            let (gateway, named, sent) = routes
                .remove(&id)
                .ok_or_else(|| format!("unexpected or repeated request {id}"))?;
            // Only requests already sent when the leader exited can carry an old pick.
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
            let mut local = false;
            if let Some(remaining) = local_sends.get_mut(&gateway) {
                local = entered >= killed && local_pick(gateway, id, named, &leaderless).await?;
                if local {
                    *remaining = remaining
                        .checked_sub(1)
                        .ok_or_else(|| format!("{gateway} did not count local request {id}"))?;
                }
            }
            intervals.push(Interval {
                worker,
                entered,
                left,
                local,
            });
        }
        if !routes.is_empty() || local_sends.values().any(|count| *count > 0) {
            return Err(format!(
                "unmatched answers {routes:?}, unexplained local sends {local_sends:?}"
            ));
        }
        Ok(Usage {
            workers: self.urls.len(),
            intervals,
        })
    }
}

// Only local decisions enter the gateway's ring. A pre-kill pick can arrive after SIGKILL.
async fn local_pick(
    gateway: SocketAddr,
    id: usize,
    worker: &str,
    leaderless: &Range<SystemTime>,
) -> Result<bool, String> {
    let (status, body) = http_get(gateway, &format!("/policy/explain/{id}")).await?;
    let record: Value =
        serde_json::from_str(&body).map_err(|error| format!("request {id}: {error}"))?;
    let target = record["decision"]["pick"]["targets"][0]["url"]
        .as_str()
        .map(|url| url.trim_end_matches('/'));
    match status {
        200 if target == Some(worker) => {
            let micros = record["at_unix_micros"]
                .as_str()
                .and_then(|stamp| stamp.parse().ok())
                .ok_or_else(|| format!("no decision time for request {id}: {body}"))?;
            let at = UNIX_EPOCH + Duration::from_micros(micros);
            if leaderless.contains(&at) {
                return Err(format!(
                    "{gateway} placed request {id} locally at {at:?} without a leader"
                ));
            }
            Ok(at >= leaderless.end)
        }
        404 if record["code"] == "DECISION_NOT_KEPT" => Ok(false),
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
                    return Err(format!(
                        "at {at:?}, worker {worker} held {by_controller} controller requests \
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
}

impl Decisions {
    pub fn from_metrics(page: &str) -> Result<Self, String> {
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

    /// Without a copied list, a pick can precede the gateway's new worker list.
    /// The send records its reason after selection. The queue covers the client
    /// timeout, so retryable sends must stay flat through the final drain.
    pub fn held_until(self, first: Self, drained: Self, replication: Replication) -> bool {
        drained.sent_instead_of_retrying == self.sent_instead_of_retrying
            && (replication != Replication::Copying || first.alone == self.alone)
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
        controller: SocketAddr,
        workers: &[&str],
        retries: Retries,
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
                .arg("--debug-headers")
                .env("TOKIO_WORKER_THREADS", "4");
            if let Retries::Off = retries {
                command.arg("--disable-retries");
            }
            drop(listeners);
            let mut process = Process::spawn(command, log)?;
            process
                .until(address, "/readiness", |status, _| status == 200)
                .await?;
            let mut gateway = Self {
                address,
                metrics,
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
    bytes: Vec<u8>,
}

impl LeaseRead {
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
        let previous = std::mem::replace(self, read()?);
        let due = time::Instant::now() + delay;
        let latest = deadline.min(previous.started + delay + KILL_TOLERANCE);
        if self.bytes == previous.bytes || due > latest {
            return Ok(None);
        }
        if !delay.is_zero() {
            time::sleep_until(due).await;
        }
        // The next tick dates from the start of the last tick. A slow
        // write can leave less than a period between visible renewals.
        let renewed = std::mem::replace(self, read()?);
        if renewed.bytes != self.bytes {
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
            Some(Event::Registered(row)) if row.url == url => Ok(row.id),
            other => Err(format!("a registration of {url} answered {other:?}")),
        }
    }

    fn leader(&self) -> &Replica {
        &self.replicas[self.leads]
    }

    /// A client of the control listener of the replica that leads.
    async fn door(&self) -> Result<GrandCentralClient<Channel>, String> {
        let control = self.leader().control;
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
            let snapshot = rows_at(&self.replicas[1])
                .await
                .map(|rows| rows.into_iter().map(|row| row.id).collect::<HashSet<_>>());
            match snapshot {
                Ok(held) if workers.iter().all(|id| held.contains(id)) => return Ok(()),
                Ok(_) | Err(_) if started.elapsed() < ROOM => time::sleep(PACE).await,
                other => {
                    return Err(format!(
                        "the standby did not catch up in {ROOM:?}: {other:?}"
                    ));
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
            let started = time::Instant::now();
            let bytes =
                std::fs::read(file).map_err(|error| format!("{}: {error}", file.display()))?;
            Ok(LeaseRead { started, bytes })
        };
        let mut last = read()?;
        let deadline = last.started + ROOM;
        let leader = &mut self.replicas[0];
        while time::Instant::now() < deadline {
            time::sleep(LEASE_LOOK).await;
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
    let first = time::timeout(ROOM, events.message())
        .await
        .map_err(|_| "no event".to_owned())?
        .map_err(|status| status.to_string())?;
    match first.and_then(|event| event.event) {
        Some(Event::Snapshot(rows)) => Ok(rows.workers),
        other => Err(format!("a watch opened with {other:?}")),
    }
}

fn lease_read(value: u8) -> LeaseRead {
    LeaseRead {
        started: time::Instant::now(),
        bytes: vec![value],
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
    use std::{
        pin::pin,
        task::{Context, Waker},
    };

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

#[tokio::test(start_paused = true)]
async fn only_requests_sent_before_exit_can_reach_a_worker_before_promotion() {
    let url = "http://127.0.0.1:9010";
    let killed = time::Instant::now().into_std();
    let ms = Duration::from_millis;
    let exited = killed + ms(5);
    let promoted = killed + ms(3_000);
    for (issued, arrival, allowed) in [
        (4, 1_000, true),
        (5, 1_000, false),
        (6, 2_999, false),
        (6, 3_000, true),
        (6, 3_001, true),
    ] {
        let receipt = |id, entered| Receipt {
            worker: 0,
            id,
            entered,
            left: Some(entered + ms(400)),
        };
        let fleet = Fleet {
            urls: vec![url.to_owned()],
            requests: Arc::new(Mutex::new(vec![
                receipt(7, killed + ms(arrival)),
                receipt(8, promoted + ms(10)),
            ])),
            servers: JoinSet::new(),
        };
        let routes = HashMap::from([
            (7, (loopback(), url, killed + ms(issued))),
            (8, (loopback(), url, promoted)),
        ]);
        let result = fleet
            .usage(routes, killed, UNIX_EPOCH, exited..promoted, HashMap::new())
            .await;
        assert_eq!(
            result.is_ok(),
            allowed,
            "request 7 issued at +{issued} ms, exit {exited:?}, arrived at +{arrival} ms"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_local_send_needs_the_gateways_pick_for_that_request_and_worker() {
    let url = "http://127.0.0.1:9010";
    let pick = |target: &str, at: &str| {
        json!({
            "at_unix_micros": at, "decision": {"pick": {"targets": [{"url": target}]}}
        })
    };
    let missing = json!({"code": "DECISION_NOT_KEPT"});
    let sent = time::Instant::now().into_std();
    // Request 8 can use the last counted send before the earlier pick for 7 arrives.
    let signal = sent + Duration::from_secs(1);
    let killed = UNIX_EPOCH + Duration::from_secs(1);
    let promoted = signal + Duration::from_secs(3);
    let arrival = promoted + Duration::from_millis(1);
    for (named, status, record, count, expected) in [
        (url, StatusCode::OK, pick(url, "999999"), 1, Some(false)),
        (url, StatusCode::OK, pick(url, "1000000"), 1, None),
        (url, StatusCode::OK, pick(url, "3999999"), 2, None),
        (url, StatusCode::OK, pick(url, "4000000"), 2, Some(true)),
        (url, StatusCode::OK, pick(url, "4000000"), 1, None),
        (url, StatusCode::OK, pick(url, "bad"), 2, None),
        (url, StatusCode::NOT_FOUND, missing.clone(), 1, Some(false)),
        (url, StatusCode::NOT_FOUND, missing, 2, None),
        (
            url,
            StatusCode::NOT_FOUND,
            json!({"code": "EXPLAIN_SAMPLE_OFF"}),
            1,
            None,
        ),
        ("other", StatusCode::OK, pick(url, "4000001"), 2, None),
        (url, StatusCode::OK, pick("other", "4000001"), 2, None),
        (
            url,
            StatusCode::OK,
            json!({"decision": {"shed": {}}}),
            2,
            None,
        ),
    ] {
        let listener = Listener::bind(loopback()).await.expect("the gateway port");
        let gateway = listener.local_addr().expect("the gateway");
        let explain = get(move || async move { (status, Json(record)) });
        let router = Router::new().route("/policy/explain/7", explain).route(
            "/policy/explain/8",
            get(move || async move { Json(pick(url, "4000002")) }),
        );
        let mut servers = JoinSet::new();
        servers.spawn(async move { axum::serve(listener, router).await });
        let receipt = |id| Receipt {
            worker: 0,
            id,
            entered: arrival,
            left: Some(arrival + Duration::from_secs(1)),
        };
        let fleet = Fleet {
            urls: vec![url.to_owned()],
            requests: Arc::new(Mutex::new(vec![receipt(8), receipt(7)])),
            servers,
        };
        let routes = HashMap::from([(7, (gateway, named, sent)), (8, (gateway, url, sent))]);
        let local = HashMap::from([(gateway, count)]);
        let result = fleet
            .usage(routes, signal, killed, signal..promoted, local)
            .await
            .map(|usage| {
                assert!(usage.intervals[0].local);
                usage.intervals[1].local
            });
        assert_eq!(result.ok(), expected, "request 7 named {named}, {status}");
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
        workers: 2,
        intervals,
    }
    .peaks(at(window.start)..at(window.end), limit)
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
            let before = sample(10, 5, reason, 2);
            let allowed = !retry && replication != Replication::Copying;
            for (selected, sent, final_selections, final_sends, expected) in [
                (0, 0, 0, 0, true),
                (1, 1, 1, 1, allowed),
                (1, 0, 1, 1, allowed),
                (0, 1, 0, 1, !retry),
                (0, 0, 1, 1, !retry),
            ] {
                let answer = sample(11, 5 + selected, reason, 2 + sent);
                let total = sample(12, 5 + final_selections, reason, 2 + final_sends);
                let during = answer.since(before);
                assert_eq!(
                    before.held_until(answer, total, replication),
                    expected,
                    "{replication:?}, {reason}, first {answer:?}, drained {total:?}"
                );
                assert_eq!(during.alone(), selected);
                assert_eq!(during.by_controller(), 1);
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

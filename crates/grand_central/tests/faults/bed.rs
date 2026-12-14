//! A fault case owns its controllers, gateways and HTTP workers until it drops them.

use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs::File,
    future::{ready, Future},
    io::{self, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener},
    ops::{AsyncFnMut, Range, RangeInclusive},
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
use tokio::{net::TcpListener as Listener, sync::Notify, task::JoinSet, time};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Code, Request, Status};

use crate::{
    by_deadline,
    load::{gateway_index, WriteTimes, MODEL, REPLY},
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
const GATEWAY_HOST: &str = "faults";
const DECISION_PRECISION: Duration = Duration::from_micros(1);
const ASKS_FOR_A_DATE: u32 = 3;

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
        mut ready: impl FnMut(u16, &str) -> bool,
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
    requests: Arc<Receipts>,
    servers: JoinSet<io::Result<()>>,
}

struct Worker {
    number: usize,
    hold: Duration,
    running: WorkerInFlight,
    requests: Arc<Receipts>,
    log: File,
}

#[derive(Default)]
struct Receipts {
    rows: Mutex<Vec<Receipt>>,
    arrived: Notify,
}

impl Receipts {
    async fn next(&self, slot: usize, drained: bool) -> Option<Receipt> {
        loop {
            let row = self.rows.lock().get(slot).cloned();
            if row.is_some() || drained {
                return row;
            }
            self.arrived.notified().await;
        }
    }
}

#[derive(Clone)]
struct Receipt {
    worker: usize,
    id: usize,
    entered: Instant,
    left: Option<Instant>,
    pick: Result<Option<Pick>, String>,
}

#[derive(Clone, Copy, Debug)]
enum Pick {
    Local(SystemTime),
    Controller(SystemTime),
}

impl Receipt {
    async fn lookup(
        &self,
        source: &str,
        deadline: time::Instant,
        reply: impl Future<Output = PickTime>,
    ) -> Result<PickTime, String> {
        by_deadline(deadline, reply)
            .await
            .ok_or_else(|| format!("{source} explanation timed out for request {}", self.id))
    }

    /// A server's two clock reads can only date a pick late: re-ask past entry, keep the earliest.
    async fn earliest(
        &self,
        source: &str,
        deadline: time::Instant,
        date: impl Fn(SystemTime) -> Instant,
        mut ask: impl AsyncFnMut() -> PickTime,
    ) -> Result<PickTime, String> {
        let mut answer = self.lookup(source, deadline, ask()).await?;
        for _ in 1..ASKS_FOR_A_DATE {
            let Ok(Some(at)) = answer else { break };
            if date(at) <= self.entered + DECISION_PRECISION {
                break;
            }
            if let Ok(Ok(Some(again))) = self.lookup(source, deadline, ask()).await {
                answer = Ok(Some(at.min(again)));
            }
        }
        Ok(answer)
    }

    async fn explain(
        &mut self,
        kill_to_acquisition: &Range<Instant>,
        killed_wall: SystemTime,
        deadline: time::Instant,
        local: impl AsyncFnMut() -> PickTime,
        controller: impl AsyncFnMut() -> PickTime,
    ) -> Result<(), String> {
        let date = |at| on_receipts_clock(at, kill_to_acquisition.start, killed_wall);
        self.pick = match self.earliest("gateway", deadline, date, local).await? {
            Ok(None) if self.entered >= kill_to_acquisition.end => self
                .earliest("controller", deadline, date, controller)
                .await?
                .map(|at| at.map(Pick::Controller)),
            local => local.map(|at| at.map(Pick::Local)),
        };
        Ok(())
    }

    // Only a pre-exit write can carry a pick from the baseline, and no decision may contradict it.
    fn record_interval(
        self,
        write: WriteTimes,
        killed: Instant,
        killed_wall: SystemTime,
        outage: &Range<Instant>,
        recovery: &mut Recovery,
    ) -> Result<Interval, String> {
        let Self {
            worker,
            id,
            entered,
            left,
            pick,
        } = self;
        let left = left.ok_or_else(|| format!("request {id} still in flight"))?;
        let start = *write.start();
        if start > entered {
            return Err(format!("request {id} reached {worker} before its write"));
        }
        let pick = pick?;
        let decision = pick.map(|source| {
            let (at, local) = match source {
                Pick::Local(at) => (at, true),
                Pick::Controller(at) => (at, false),
            };
            (on_receipts_clock(at, killed, killed_wall), local)
        });
        let local = match decision {
            Some((at, _))
                if at + DECISION_PRECISION < start || at > entered + DECISION_PRECISION =>
            {
                return Err(format!(
                    "request {id} picked at {at:?} outside write start {start:?} to worker entry {entered:?}"
                ));
            }
            Some((at, local)) if entered >= outage.end && at >= outage.end => {
                recovery.record(at.clamp(start, entered), local);
                local
            }
            Some((at, true)) if at < killed && start < killed => false,
            None if start < outage.start => false,
            _ => {
                return Err(format!(
                    "request {id} reached worker {worker} at {entered:?} without a valid pick \
                     (write {write:?}, exit to lease acquisition {outage:?}, decision {pick:?})"
                ));
            }
        };
        Ok(Interval {
            worker,
            entered,
            left,
            local,
        })
    }
}

fn on_receipts_clock(at: SystemTime, killed: Instant, killed_wall: SystemTime) -> Instant {
    match at.duration_since(killed_wall) {
        Ok(age) => killed + age,
        Err(earlier) => killed - earlier.duration(),
    }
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
            let mut requests = worker.requests.rows.lock();
            let guard = InFlight::enter_on(&worker.running);
            let slot = requests.len();
            requests.push(Receipt {
                worker: worker.number,
                id,
                entered: time::Instant::now().into_std(),
                left: None,
                pick: Ok(None),
            });
            (slot, guard)
        };
        worker.requests.arrived.notify_one();
        time::sleep(worker.hold).await;
        let response = Json(json!({
            "id": format!("chatcmpl-{id}"), "object": "chat.completion", "created": 0,
            "model": MODEL, "choices": [{"index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": REPLY}}]
        }))
        .into_response();
        let (entered, left) = {
            let mut requests = worker.requests.rows.lock();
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

    /// Capture picks through drain before the shared decision history evicts them.
    pub async fn observe<T>(
        &self,
        kill_to_acquisition: Range<Instant>,
        killed_wall: SystemTime,
        gateways: [SocketAddr; 2],
        mut local: impl AsyncFnMut(SocketAddr, usize, &str) -> PickTime,
        mut picked: impl AsyncFnMut(SocketAddr, usize, usize) -> PickTime,
        drain: impl Future<Output = Result<T, String>>,
    ) -> Result<([Instant; 2], T), String> {
        let mut next = self
            .requests
            .rows
            .lock()
            .partition_point(|row| row.entered < kill_to_acquisition.start);
        let mut first = [None; 2];
        let mut first_error = None;
        let deadline = time::Instant::now() + ROOM;
        let mut drain = pin!(drain);
        let mut drained = None;
        loop {
            let waiting = first.contains(&None);
            let receipt = tokio::select! {
                biased;
                () = time::sleep_until(deadline), if waiting => {
                    return Err(first_error.unwrap_or_else(|| {
                        format!("missing a placement from the new leader in {ROOM:?}: {first:?}")
                    }));
                }
                result = &mut drain, if !waiting && drained.is_none() => {
                    drained = Some(result?);
                    continue;
                }
                row = self.requests.next(next, drained.is_some()) => row,
            };
            let Some(mut row) = receipt else {
                return Ok((
                    first.map(|at| at.expect("both gateways recovered")),
                    drained.expect("load drained"),
                ));
            };
            let n = gateway_index(row.id);
            let gateway = gateways[n];
            let until = if waiting {
                deadline
            } else {
                time::Instant::now() + ROOM
            };
            let (id, worker) = (row.id, row.worker);
            let url = self.urls[worker].as_str();
            row.explain(
                &kill_to_acquisition,
                killed_wall,
                until,
                async || local(gateway, id, url).await,
                async || picked(gateway, id, worker).await,
            )
            .await?;
            match &row.pick {
                Ok(Some(Pick::Controller(_))) => {
                    first[n].get_or_insert(row.entered);
                }
                Err(error) if waiting && first_error.is_none() => first_error = Some(error.clone()),
                _ => {}
            }
            // The handler may have filled in the release time during the lookups.
            self.requests.rows.lock()[next].pick = row.pick;
            next += 1;
        }
    }

    pub fn usage(
        self,
        mut routes: HashMap<usize, (SocketAddr, &str, WriteTimes)>,
        killed: Instant,
        killed_wall: SystemTime,
        after_exit: Range<Instant>,
        recovery: &mut [Recovery; 2],
    ) -> Result<Usage, String> {
        let requests = std::mem::take(&mut *self.requests.rows.lock());
        let mut intervals = Vec::with_capacity(requests.len());
        for receipt in requests {
            let id = receipt.id;
            let (gateway, named, write) = routes
                .remove(&id)
                .ok_or_else(|| format!("unexpected or repeated request {id}"))?;
            let url = &self.urls[receipt.worker];
            if named != url {
                return Err(format!(
                    "request {id} to {gateway} reached {url} but named {named}"
                ));
            }
            let counts = &mut recovery[gateway_index(id)];
            intervals.push(receipt.record_interval(
                write,
                killed,
                killed_wall,
                &after_exit,
                counts,
            )?);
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
        match record.decision.and_then(|decision| decision.outcome) {
            Some(Outcome::Pick(pick))
                if pick.targets.iter().any(|target| target.id == ids[worker]) =>
            {
                pick_time(id, record.at_unix_micros.try_into().ok())
            }
            other => Err(format!(
                "request {id} from {gateway} reached worker {}, controller decision {other:?}",
                ids[worker]
            )),
        }
    }
}

// Only local decisions enter the gateway's ring.
pub async fn local_pick(gateway: SocketAddr, id: usize, worker: &str) -> PickTime {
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
    pub fn busy_through(&self, signal: RangeInclusive<Instant>) -> bool {
        self.intervals
            .iter()
            .any(|request| request.entered < *signal.start() && *signal.end() < request.left)
    }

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
    process: Process,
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
                process,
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

/// Both replicas share the case's spec and a default file lease.
pub struct Controllers {
    processes: ControllerProcesses,
    record: Record,
    /// Index of the leader in the order the replicas started.
    leads: usize,
    election: ElectionSettings,
    lease_file: FileLease,
    latest: LeaseRead,
    _lease: tempfile::TempDir,
}

// Keep logs even if the replicas never agree on the first term.
struct ControllerProcesses {
    replicas: Vec<Replica>,
    log_dir: PathBuf,
}

impl Drop for ControllerProcesses {
    fn drop(&mut self) {
        for (n, replica) in self.replicas.iter_mut().enumerate() {
            let path = self.log_dir.join(format!("controller-{n}.log"));
            if let Err(error) = replica.kill().and_then(|()| replica.exited()) {
                let _ = writeln!(io::stderr(), "closing {}: {error}", path.display());
            }
            if let Err(error) = std::fs::write(&path, replica.log()) {
                let _ = writeln!(io::stderr(), "{}: {error}", path.display());
            }
        }
    }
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

    fn confirm(&self, answer: Option<&proto::LeaderInfo>) -> Result<(), String> {
        let lease = &self.record;
        if answer.is_some_and(|info| {
            info.is_leader
                && info.term == lease.term
                && format!("{}@{}", info.controller_id, info.address) == lease.holder
        }) {
            return Ok(());
        }
        Err(format!(
            "expected a live leader for {lease:?}, got {answer:?}"
        ))
    }

    // The fence can open between the lease write and the leading log.
    fn acquired_after(&self, killed: SystemTime) -> Result<Duration, String> {
        let acquired = UNIX_EPOCH + Duration::from_micros(self.record.acquired_at_micros);
        acquired.duration_since(killed).map_err(|_| {
            format!(
                "lease {:?} acquired before SIGKILL at {killed:?}",
                self.record
            )
        })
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

    /// A renewal can land as the previous read starts, so the kill budget starts there.
    async fn try_kill(
        &mut self,
        delay: Duration,
        deadline: time::Instant,
        mut read: impl FnMut() -> Result<Self, String>,
        overload: impl Future<Output = Result<(), String>>,
        wall: impl Future<Output = SystemTime>,
        kill: impl Future<Output = Result<(), String>>,
    ) -> Result<Option<(RangeInclusive<Instant>, SystemTime, Duration)>, String> {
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
        let Some(checked) = by_deadline(latest, overload).await else {
            return Ok(None);
        };
        checked?;
        // The next tick dates from the start of the last tick. A slow
        // write can leave less than a period between visible renewals.
        if self.advance(read()?)? {
            return Ok(None);
        }
        // The log and Explain use wall time. Bound the conversion error before signaling.
        let before = time::Instant::now();
        let wall = wall.await;
        let killed = time::Instant::now();
        if killed > latest || killed - before > DECISION_PRECISION {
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
        Ok(Some((
            killed.into_std()..=sent.into_std(),
            wall,
            killed - previous,
        )))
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
        let (leader, port) = start_leader(
            |port| {
                Replica::start_on(
                    "faults-leader",
                    (LEADER, port),
                    Lease::File(&file),
                    election,
                    &flags(spec, leader_told),
                )
            },
            |port| pair::free(STANDBY, port),
        )?;
        let mut processes = ControllerProcesses {
            replicas: vec![leader],
            log_dir: spec.parent().expect("the policy directory").to_owned(),
        };
        let replicas = &mut processes.replicas;
        // Started beside an empty lease, the standby could take it first.
        let leader = &mut replicas[0];
        let asked = Instant::now();
        while !leader.leader().await.is_some_and(|info| info.is_leader) {
            if asked.elapsed() > ROOM {
                return Err(format!("the leader did not lead in {ROOM:?}"));
            }
            time::sleep(PACE).await;
        }
        replicas.push(Replica::start_on(
            "faults-standby",
            (STANDBY, port),
            Lease::File(&file),
            election,
            &flags(spec, standby_told),
        )?);
        let mut record = Record::default();
        let (leads, term) = record.agreed(replicas).await?;
        if leads != 0 {
            return Err("the replica started second leads".to_owned());
        }
        let mut lease_file = FileLease::new(file);
        let latest = LeaseRead::agreed(&mut lease_file, &replicas[leads].identity(), term)?;
        Ok(Self {
            processes,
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
        self.processes.replicas[1].gateway
    }

    async fn control(&self) -> Result<GrandCentralClient<Channel>, String> {
        let control = self.processes.replicas[self.leads].control;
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
        snapshot_at(&self.processes.replicas[self.leads], &ids).await?;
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

    /// Waits until the standby holds every one of `workers`: a watch it
    /// serves, which it does once synced with its leader's log, opens with
    /// a snapshot of them.
    pub async fn caught_up(&self, workers: &[u64]) -> Result<(), String> {
        let started = Instant::now();
        loop {
            match snapshot_at(&self.processes.replicas[1], workers).await {
                Ok(()) => return Ok(()),
                Err(_) if started.elapsed() < ROOM => time::sleep(PACE).await,
                Err(error) => return Err(format!("standby still behind in {ROOM:?}: {error}")),
            }
        }
    }

    /// Bracket the signal and date the oldest the last renewal could be then.
    /// A missed window can be retried only before sending SIGKILL.
    pub async fn kill_leader(
        &mut self,
        at: KillAt,
        mut overload: impl AsyncFnMut(SocketAddr) -> Result<(), String>,
    ) -> Result<(RangeInclusive<Instant>, SystemTime, Duration), String> {
        let delay = at.delay(self.election);
        let mut read = || LeaseRead::read(&mut self.lease_file);
        let last = &mut self.latest;
        last.advance(read()?)?;
        let deadline = last.started + ROOM;
        let leader = &mut self.processes.replicas[0];
        while time::Instant::now() < deadline {
            time::sleep(LEASE_LOOK).await;
            let busy = overload(leader.admin);
            let wall = async { SystemTime::now() };
            let kill = async { leader.kill() };
            if let Some(sample) = last
                .try_kill(delay, deadline, &mut read, busy, wall, kill)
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
    pub async fn wait_for_leader(&mut self, killed: SystemTime) -> Result<Duration, String> {
        let term = self.latest.record.term;
        let answer = self
            .record
            .promoted(&mut self.processes.replicas[1..], term, ROOM)
            .await?;
        self.latest = self.latest.promoted(
            &mut self.lease_file,
            &self.processes.replicas[1].identity(),
            answer.info.term,
        )?;
        self.latest.confirm(Some(&answer.info))?;
        self.leads = 1;
        self.latest.acquired_after(killed)
    }

    /// The time and sync state must come from the same term's first leading line.
    pub async fn promotion_after(&self, killed: SystemTime) -> Result<(Duration, bool), String> {
        let replica = &self.processes.replicas[self.leads];
        let term = self.latest.record.term;
        if !replica.logs(|r| r.takes().contains(&term)).await {
            return Err(format!("no leading line for term {term}"));
        }
        promotion_after(&replica.log(), term, killed)
            .ok_or_else(|| format!("invalid promotion time or took_unsynced for term {term}"))
    }

    /// A crashed controller leaves its lease in place, so ask again after drain.
    pub async fn check(&mut self) -> Result<(), String> {
        let answers = self
            .record
            .sample(&mut self.processes.replicas[self.leads..])
            .await;
        self.latest
            .confirm(answers.first().map(|answer| &answer.info))?;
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

// The fleet fits on one page in any order. Registration and Ready are separate writes.
fn same_fleet(registered: &[u64], page: &proto::WorkerSnapshot) -> bool {
    let mut expected: HashSet<_> = registered.iter().copied().collect();
    page.last
        && page.workers.len() == registered.len()
        && page
            .workers
            .iter()
            .all(|row| row.status() == proto::WorkerStatus::Ready && expected.remove(&row.id))
}

async fn snapshot_at(replica: &Replica, registered: &[u64]) -> Result<(), String> {
    let page = first_snapshot(replica).await?;
    if same_fleet(registered, &page) {
        return Ok(());
    }
    Err(format!(
        "expected Ready worker IDs {registered:?}, got {page:?}"
    ))
}

/// The first snapshot of a watch at `replica`.
async fn first_snapshot(replica: &Replica) -> Result<proto::WorkerSnapshot, String> {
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
        Some(Event::Snapshot(page)) => Ok(page),
        other => Err(format!("a watch opened with {other:?}")),
    }
}

fn lease_read(value: u64) -> LeaseRead {
    lease_at(10, 10 + value)
}

fn lease_at(acquired: u64, renewed: u64) -> LeaseRead {
    let mut record = LeaseRecord::default();
    "leader".clone_into(&mut record.holder);
    record.term = 1;
    record.acquired_at_micros = acquired;
    record.renewed_at_micros = renewed;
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
    time::timeout(PACE, worker.requests.arrived.notified())
        .await
        .expect("guard entry must wake the observer");
    let elapsed = Duration::from_millis(410);
    time::advance(elapsed).await;
    assert_eq!(worker.loads().0["loads"][0]["num_running_reqs"], 1);
    assert_eq!(request.await.status(), StatusCode::OK);
    assert_eq!(worker.loads().0["loads"][0]["num_running_reqs"], 0);
    let recorded = worker.requests.rows.lock();
    let request = &recorded[0];
    assert_eq!(request.id, 17);
    assert_eq!(request.left, Some(request.entered + elapsed));
}

fn receipt((id, entered): (usize, Instant)) -> Receipt {
    Receipt {
        worker: 0,
        id,
        entered,
        left: Some(entered + Duration::from_millis(400)),
        pick: Ok(None),
    }
}

fn received(url: &str, arrivals: impl IntoIterator<Item = (usize, Instant)>) -> Fleet {
    let mut requests: Vec<_> = arrivals.into_iter().map(receipt).collect();
    requests.sort_by_key(|row| row.entered);
    Fleet {
        urls: vec![url.to_owned()],
        requests: Arc::new(Receipts {
            rows: Mutex::new(requests),
            arrived: Notify::new(),
        }),
        servers: JoinSet::new(),
    }
}

#[tokio::test(start_paused = true)]
async fn receipts_keep_their_explanations_through_history_rollover_and_drain() {
    use std::cell::Cell;

    let url = "http://worker";
    let killed = time::Instant::now().into_std();
    let led = killed + PACE;
    for batch in [1, 1_024] {
        let fleet = received(url, [(0, led), (2, led), (1, led)]);
        fleet.requests.rows.lock()[0].left = None;
        let oldest = Cell::new(0);
        let read = Notify::new();
        let picked = async |_, id: usize, _| {
            if id == 0 {
                fleet.requests.rows.lock()[0].left = Some(led + PACE);
            }
            if id == 2 + batch {
                read.notify_one();
            }
            Ok((id >= oldest.get()).then_some(UNIX_EPOCH + PACE))
        };
        let drain = async {
            oldest.set(3);
            let rows = (3..3 + batch).map(|id| receipt((id, led)));
            fleet.requests.rows.lock().extend(rows);
            fleet.requests.arrived.notify_one();
            read.notified().await;
            oldest.set(3 + batch);
            fleet.requests.rows.lock().push(receipt((3 + batch, led)));
            Ok(())
        };
        let observe = fleet.observe(
            killed..led,
            UNIX_EPOCH,
            [loopback(); 2],
            async |_, _, _: &str| Ok(None),
            picked,
            drain,
        );
        let (first, ()) = time::timeout(ROOM, observe)
            .await
            .expect("the observer keeps reading during drain")
            .expect("both gateways recovered");
        let routes = (0..batch + 4)
            .map(|id| (id, (loopback(), url, led..=led)))
            .collect();
        let empty = Decisions::default();
        let mut recovery = first.map(|at| Recovery::new(at, empty, empty));
        fleet
            .usage(routes, killed, UNIX_EPOCH, killed..led, &mut recovery)
            .expect("an expired decision was captured at receipt");
        let count: u64 = recovery.iter().map(|result| result.after().0).sum();
        assert_eq!(usize::try_from(count), Ok(batch + 4));
    }
}

mod receipts;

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
fn a_lease_alone_cannot_prove_the_leader_survived_drain() {
    let mut lease = lease_read(1);
    "standby@127.0.0.2:9000".clone_into(&mut lease.record.holder);
    lease.record.term = 2;
    assert!(lease.confirm(None).is_err());
    for (id, address, term, leads, valid) in [
        ("standby", "127.0.0.2:9000", 2, true, true),
        ("standby", "127.0.0.2:9000", 2, false, false),
        ("standby", "127.0.0.2:9000", 1, true, false),
        ("standby", "127.0.0.2:9000", 3, true, false),
        ("other", "127.0.0.2:9000", 2, true, false),
        ("standby", "127.0.0.1:9000", 2, true, false),
    ] {
        let mut info = proto::LeaderInfo::default();
        id.clone_into(&mut info.controller_id);
        address.clone_into(&mut info.address);
        info.term = term;
        info.is_leader = leads;
        assert_eq!(lease.confirm(Some(&info)).is_ok(), valid, "{info:?}");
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
async fn the_kill_requires_both_overload_and_a_renewal_of_the_agreed_lease() {
    for (holder, term, acquired, renewed, busy, expected) in [
        ("leader", 1, 10, 21, true, Ok(true)),
        ("leader", 1, 10, 21, false, Err(())),
        ("leader", 1, 10, 20, true, Ok(false)),
        ("leader", 1, 10, 19, true, Err(())),
        ("standby", 1, 10, 21, true, Err(())),
        ("", 1, 10, 21, true, Err(())),
        ("leader", 3, 10, 21, true, Err(())),
        ("leader", 1, 11, 21, true, Err(())),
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
        let overload = ready(busy.then_some(()).ok_or_else(|| "empty queue".to_owned()));
        let wall = ready(UNIX_EPOCH);
        let kill = async {
            sent = true;
            Ok(())
        };
        let result = last
            .try_kill(Duration::ZERO, deadline, read, overload, wall, kill)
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
            let wall = ready(UNIX_EPOCH);
            let kill = async {
                sent = true;
                Ok(())
            };
            let sample = last
                .try_kill(delay, deadline, read, ready(Ok(())), wall, kill)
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
        for (gap, late, scrape, signal, remaining, expected) in [
            (20, 0, 0, 0, 1_000, Ok(Some(20))),
            (21, 0, 0, 0, 1_000, Ok(None)),
            (5, 15, 0, 0, 1_000, Ok(Some(20))),
            (5, 16, 0, 0, 1_000, Ok(None)),
            (1, 3_500, 0, 0, 5_000, Ok(None)),
            (5, 0, 14, 0, 1_000, Ok(Some(19))),
            (5, 0, 16, 0, 1_000, Ok(None)),
            (1, 0, 0, 19, 1_000, Ok(Some(1))),
            (1, 0, 0, 20, 1_000, Err(())),
            (2, 0, 0, 0, 1, Ok(None)),
        ] {
            if delay.is_zero() && late != 0 {
                continue;
            }
            let mut last = lease_read(0);
            let deadline = last.started + ms(remaining);
            time::advance(ms(gap)).await;
            let overload = async {
                if scrape > 0 {
                    time::advance(ms(scrape)).await;
                }
                Ok(())
            };
            let mut sent = false;
            let wall = ready(UNIX_EPOCH);
            let kill = async {
                sent = true;
                time::advance(ms(signal)).await;
                Ok(())
            };
            let (result, ()) = tokio::join!(biased;
                last.try_kill(delay, deadline, || Ok(lease_read(1)), overload, wall, kill),
                time::advance(delay + ms(late))
            );
            assert_eq!(sent, expected != Ok(None));
            if let Ok(Some((call, _, _))) = &result {
                assert_eq!(*call.end() - *call.start(), ms(signal));
            }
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

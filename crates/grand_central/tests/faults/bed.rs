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
use rustix::process::{kill_process, waitid, Pid, Signal, WaitId, WaitIdOptions};
use serde_json::{json, Value};
use smg_grand_central::service::{
    elector::{ElectionSettings, FileLease, LeaseBackend, LeaseRecord},
    proto::{
        self, decision::Outcome, explain_request::Key, grand_central_client::GrandCentralClient,
        register_worker_request::Mode, snapshot_request::Slice, worker_event::Event,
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
mod receipts;
mod takeover;
mod unit;

pub use takeover::{check_takeover, leads_between, spec_text, Takeover, LIMIT};

const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));

pub const OPERATOR: &str = "faults-operator";
const GATEWAY_HOST: &str = "faults";
const DECISION_PRECISION: Duration = Duration::from_micros(1);
const ASKS_FOR_A_DATE: u32 = 3;

pub const PACE: Duration = Duration::from_millis(10);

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

/// A program's port is picked free and bound later, so another process can take it; the program
/// then fails its bind with this text and is started again on another port, up to this many times.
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
    /// The row of the request that stays open until `release`.
    kept: Mutex<Option<usize>>,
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
            let reply = self.lookup(source, deadline, ask()).await?;
            answer = reply.map(|dated| Some(dated.map_or(at, |again| again.min(at))));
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
        while *worker.requests.kept.lock() == Some(slot) {
            time::sleep(PACE).await;
        }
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

    #[cfg_attr(
        not(feature = "discovery"),
        expect(dead_code, reason = "only the discovery case reads arrivals")
    )]
    pub async fn arrival(&self, slot: usize) -> (usize, Instant) {
        let receipt = self
            .requests
            .next(slot, false)
            .await
            .expect("a wait for a request that has not arrived ends on its receipt");
        (receipt.worker, receipt.entered)
    }

    pub async fn keep_next(&self) -> usize {
        let slot = {
            let rows = self.requests.rows.lock();
            *self.requests.kept.lock().insert(rows.len())
        };
        self.requests.next(slot, false).await.expect("a row").id
    }

    pub fn release(&self) {
        *self.requests.kept.lock() = None;
    }

    /// Waits until a request entered less than `age` ago is still held; callers must bound the wait.
    pub async fn busy_within(&self, age: Duration) {
        loop {
            let mut arrived = pin!(self.requests.arrived.notified());
            arrived.as_mut().enable();
            let fresh = {
                let rows = self.requests.rows.lock();
                let now = time::Instant::now().into_std();
                rows.iter()
                    .rev()
                    .take_while(|row| now.saturating_duration_since(row.entered) < age)
                    .any(|row| row.left.is_none())
            };
            if fresh {
                return;
            }
            arrived.await;
        }
    }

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

    /// A woken leader can answer again, so the new leader must know each pick that a worker sees
    /// from then on.
    pub fn explained_since(&self, woken: Instant) -> Result<(), String> {
        let rows = self.requests.rows.lock();
        let unknown = |row: &&Receipt| row.entered >= woken && matches!(row.pick, Ok(None));
        match rows.iter().find(unknown) {
            Some(row) => Err(format!(
                "request {} reached worker {}, and the new leader did not pick it",
                row.id, row.worker
            )),
            None => Ok(()),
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
    pub fn busy_through(&self, signal: RangeInclusive<Instant>) -> Result<(), String> {
        let (sent, returned) = signal.into_inner();
        let before = self
            .intervals
            .iter()
            .filter(|request| request.entered < sent);
        match before.map(|request| request.left).max() {
            Some(left) if returned < left => Ok(()),
            Some(left) => {
                let (sign, offset) = if left < sent {
                    ("-", sent - left)
                } else {
                    ("+", left - sent)
                };
                Err(format!(
                    "no worker request spanned the signal, which took {:?}: the last one in before it left at signal{sign}{offset:?}",
                    returned - sent
                ))
            }
            None => Err("no worker request entered before the signal".to_owned()),
        }
    }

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
                        "at {at:?} (signal{sign}{offset:?}), worker {worker} held {by_controller} controller requests \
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

pub struct Gateway {
    address: SocketAddr,
    metrics: SocketAddr,
    process: Process,
}

impl Gateway {
    /// Two starts at once may pick the same port and both take the gateway that binds it, so
    /// gateways of one fleet start one at a time.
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

pub struct Controllers {
    processes: ControllerProcesses,
    record: Record,
    leads: usize,
    election: ElectionSettings,
    lease_file: FileLease,
    latest: LeaseRead,
    _lease: tempfile::TempDir,
}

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
    Refused,
}

#[derive(Clone, Copy, Debug)]
pub enum KillAt {
    AfterRenewal,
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

const LEASE_LOOK: Duration = Duration::from_millis(1);
pub const OUTLASTS_SIGNAL: Duration = Duration::from_millis(70);
/// Covers a phase-locked fleet's empty gap (`OUTLASTS_SIGNAL` plus one load poll).
const IN_FLIGHT_WAIT: Duration = OUTLASTS_SIGNAL.saturating_add(LOAD_POLL);
/// Bounds lease read and wakeup so a stall retries on the next renewal.
const KILL_TOLERANCE: Duration = Duration::from_millis(30);
/// Bounds post-wait overload check, final lease read, and clock sample before `kill`.
const SIGNAL_TOLERANCE: Duration = Duration::from_millis(35);
/// Ends 50 ms before the next renewal.
const AHEAD_OF_RENEWAL: Duration = KILL_TOLERANCE
    .saturating_add(IN_FLIGHT_WAIT)
    .saturating_add(SIGNAL_TOLERANCE)
    .saturating_add(Duration::from_millis(50));
const _: () = assert!(OUTLASTS_SIGNAL.as_micros() > SIGNAL_TOLERANCE.as_micros());
/// Terms count whole seconds from 2026-01-01T00:00:00Z.
const TERMS_FROM: Duration = Duration::from_secs(1_767_225_600);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum KillSkip {
    ReadLate,
    Idle,
    OverloadUnread,
    SampledLate,
}

#[derive(Debug)]
enum KillAttempt {
    Unchanged,
    Skipped(KillSkip),
    Killed(Signaled),
}

/// The signal's span, its start on the wall clock, and the lease's age then.
type Signaled = (RangeInclusive<Instant>, SystemTime, Duration);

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

    fn promoted(
        &self,
        file: &mut FileLease,
        holder: &str,
        term: u64,
        killed: SystemTime,
    ) -> Result<Self, String> {
        let previous = self.record.term;
        let second = killed
            .duration_since(UNIX_EPOCH + TERMS_FROM)
            .map_err(|_| format!("the signal at {killed:?} precedes the first term"))?
            .as_secs();
        if term <= previous || term < second {
            return Err(format!(
                "expected a take above term {previous} at second {second} or later, saw term {term}"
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
                "lease {:?} acquired before the signal at {killed:?}",
                self.record
            )
        })
    }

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
    /// Ends at `kill`: dying leader threads can delay its return past the budget.
    async fn try_kill<G>(
        &mut self,
        delay: Duration,
        deadline: time::Instant,
        mut read: impl FnMut() -> Result<Self, String>,
        (overload, in_flight): (
            impl Future<Output = Result<G, String>>,
            impl Future<Output = ()>,
        ),
        wall: impl Future<Output = SystemTime>,
        kill: impl Future<Output = Result<(), String>>,
    ) -> Result<KillAttempt, String> {
        // Keep rejected reads so a retry must see a fresh renewal.
        let previous = self.started;
        let renewed = self.advance(read()?)?;
        if !renewed {
            return Ok(KillAttempt::Unchanged);
        }
        let due = time::Instant::now() + delay;
        let latest = deadline.min(previous + delay + KILL_TOLERANCE);
        if due > latest {
            return Ok(KillAttempt::Skipped(KillSkip::ReadLate));
        }
        if !delay.is_zero() {
            time::sleep_until(due).await;
        }
        if time::Instant::now() > latest {
            return Ok(KillAttempt::Skipped(KillSkip::ReadLate));
        }
        let latest_flight = deadline.min(latest + IN_FLIGHT_WAIT);
        let Some(returned) = by_deadline(latest_flight, async {
            in_flight.await;
            time::Instant::now()
        })
        .await
        else {
            return Ok(KillAttempt::Skipped(KillSkip::Idle));
        };
        let latest_signal = deadline.min(returned + SIGNAL_TOLERANCE);
        let Some(checked) = by_deadline(latest_signal, overload).await else {
            return Ok(KillAttempt::Skipped(KillSkip::OverloadUnread));
        };
        let _held_past_the_signal = checked?;
        // The next tick dates from the start of the last tick. A slow
        // write can leave less than a period between visible renewals.
        if self.advance(read()?)? {
            return Ok(KillAttempt::Skipped(KillSkip::SampledLate));
        }
        // The log and Explain use wall time. Bound the conversion error before signaling.
        let before = time::Instant::now();
        let wall = wall.await;
        let killed = time::Instant::now();
        if killed > latest_signal || killed - before > DECISION_PRECISION {
            return Ok(KillAttempt::Skipped(KillSkip::SampledLate));
        }
        kill.await?;
        let sent = time::Instant::now();
        Ok(KillAttempt::Killed((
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

/// A leader stopped with the lease file's lock would keep the standby from the lease.
async fn lease_lock(path: &Path) -> Result<File, String> {
    let file = File::open(path).map_err(|error| error.to_string())?;
    loop {
        match file.try_lock() {
            Err(std::fs::TryLockError::WouldBlock) => time::sleep(LEASE_LOOK).await,
            locked => return locked.map(|()| file).map_err(|error| error.to_string()),
        }
    }
}

fn stop(leader: &mut Replica) -> Result<(), String> {
    let pid = pid_of(leader.pid())?;
    kill_process(pid, Signal::STOP).map_err(|error| format!("SIGSTOP: {error}"))?;
    let sent = Instant::now();
    // A parent hears of the stop once every thread has stopped.
    let either = WaitIdOptions::STOPPED | WaitIdOptions::EXITED | WaitIdOptions::NOWAIT;
    loop {
        match waitid(WaitId::Pid(pid), either | WaitIdOptions::NOHANG) {
            Ok(Some(status)) if status.stopped() => return Ok(()),
            Ok(None) if sent.elapsed() < ROOM => std::thread::sleep(LEASE_LOOK),
            other => return Err(format!("the leader did not stop: {other:?}")),
        }
    }
}

fn pid_of(pid: u32) -> Result<Pid, String> {
    let pid = i32::try_from(pid).ok().and_then(Pid::from_raw);
    pid.ok_or_else(|| "no process id".to_owned())
}

async fn leases(door: &mut GrandCentralClient<Channel>) -> Result<Vec<proto::LeaseRow>, String> {
    let mut ask = proto::SnapshotRequest::default();
    ask.slices = vec![Slice::Leases.into()];
    let page = door.get_snapshot(stating(ask)).await;
    let page = page.map_err(|status| status.to_string())?.into_inner();
    if page.truncated {
        return Err("the snapshot left leases out".to_owned());
    }
    leased_once(&page.leases).map(|()| page.leases)
}

/// A request that holds two leases counts twice against its worker. One gateway sends each id.
fn leased_once(rows: &[proto::LeaseRow]) -> Result<(), String> {
    let mut seen = HashSet::new();
    match rows.iter().find(|row| !seen.insert(&row.request_id)) {
        Some(twice) => Err(format!("a second lease of one request: {twice:?}")),
        None => Ok(()),
    }
}

/// A gateway reports an end right after its answer.
const LEASES_END_WITHIN: Duration = Duration::from_secs(5);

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

const LOAD_POLL_MS: &str = "100";
pub const LOAD_POLL: Duration = Duration::from_millis(100);

impl Controllers {
    pub async fn start(spec: &Path, replication: Replication) -> Result<Self, String> {
        Self::start_with(spec, replication, &[]).await
    }

    pub async fn start_with(
        spec: &Path,
        replication: Replication,
        extra: &[&OsStr],
    ) -> Result<Self, String> {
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
                    &flags(spec, leader_told, extra),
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
            &flags(spec, standby_told, extra),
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

    pub fn leader_address(&self) -> SocketAddr {
        self.processes.replicas[self.leads].gateway
    }

    pub fn lease_path(&self) -> &Path {
        self.lease_file.path()
    }

    pub fn standby_address(&self) -> SocketAddr {
        self.processes.replicas[1].gateway
    }

    pub fn pids(&self) -> [u32; 2] {
        let replicas = &self.processes.replicas;
        [replicas[self.leads].pid(), replicas[1 - self.leads].pid()]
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

    pub async fn kill_leader(
        &mut self,
        at: KillAt,
        overload: impl AsyncFnMut(SocketAddr) -> Result<(), String>,
        in_flight: impl AsyncFnMut(),
    ) -> Result<(Signaled, [u32; 4]), String> {
        let sent = self
            .signal_leader(at, overload, in_flight, Replica::kill)
            .await?;
        let status = self.processes.replicas[0].exited()?;
        let after = LeaseRead::read(&mut self.lease_file)?;
        check_exit(status, &self.latest.record, &after.record)?;
        Ok(sent)
    }

    /// Stops the leader just after a renewal. Its drop kills it, stopped or not.
    pub async fn pause_leader(
        &mut self,
        mut overload: impl AsyncFnMut(SocketAddr) -> Result<(), String>,
        in_flight: impl AsyncFnMut(),
    ) -> Result<(Signaled, [u32; 4]), String> {
        let lock = self.lease_file.path().with_added_extension("lock");
        let locked = async |admin| {
            overload(admin).await?;
            lease_lock(&lock).await
        };
        self.signal_leader(KillAt::AfterRenewal, locked, in_flight, stop)
            .await
    }

    /// Both replicas must name the leader and the term of the last takeover.
    pub async fn rejoined(&mut self) -> Result<(), String> {
        let agreed = self.record.agreed(&mut self.processes.replicas).await?;
        let led = (self.leads, self.latest.record.term);
        if agreed != led {
            return Err(format!("the replicas name {agreed:?}, not {led:?}"));
        }
        // An answer that disagreed before the replicas agreed is on record too.
        self.record.check()
    }

    /// The lease and the worker of a request, once the leader lists it as dispatched.
    pub async fn lease_of(&self, id: usize, sender: SocketAddr) -> Result<(u64, u64), String> {
        let asked = Instant::now();
        while asked.elapsed() < ROOM {
            if let Some(lease) = self.lease_now(id, sender).await? {
                return Ok(lease);
            }
            time::sleep(PACE).await;
        }
        Err(format!("no lease of request {id} in {ROOM:?}"))
    }

    /// Reads one snapshot: `None` where it does not list the request as dispatched.
    pub async fn lease_now(
        &self,
        id: usize,
        sender: SocketAddr,
    ) -> Result<Option<(u64, u64)>, String> {
        let mut door = self.control().await?;
        let sender = format!("{GATEWAY_HOST}-{}", sender.port());
        let request =
            smg_grand_central::engine::fingerprint(id.to_string().as_bytes()).to_be_bytes();
        let mut rows = leases(&mut door).await?.into_iter();
        let row = rows.find(|row| row.request_id == request);
        if let Some(other) = row.as_ref().filter(|row| row.gateway_id != sender) {
            return Err(format!("{sender} sent request {id}, leased as {other:?}"));
        }
        let row = row.filter(|row| row.dispatched);
        Ok(row.and_then(|row| Some((row.lease?.id, row.worker_id))))
    }

    /// Wakes the paused leader. It must answer a Leader call, and not as the leader.
    pub async fn resume_leader(&mut self) -> Result<Instant, String> {
        let woken = Instant::now();
        kill_process(pid_of(self.processes.replicas[0].pid())?, Signal::CONT)
            .map_err(|error| format!("SIGCONT: {error}"))?;
        self.deposed().await.map(|_| woken)
    }

    /// The old leader answers within one renew period, and a call made after it, never as the leader.
    pub async fn stays_deposed(&mut self) -> Result<(), String> {
        let period = self.election.renew_period;
        let until = Instant::now() + period;
        let (mut sent, returned) = self.deposed().await?;
        if returned > until {
            return Err(format!("the old leader answered no call in {period:?}"));
        }
        while sent <= until {
            time::sleep(PACE).await;
            (sent, _) = self.deposed().await?;
        }
        self.record.check()
    }

    async fn deposed(&mut self) -> Result<(Instant, Instant), String> {
        let old = &mut self.processes.replicas[..1];
        let asked = Instant::now();
        while asked.elapsed() < ROOM {
            if let [answer] = &self.record.sample(old).await[..] {
                if answer.info.is_leader {
                    return Err(format!("the old leader still leads: {answer:?}"));
                }
                if answer.info.controller_id == answer.replica {
                    return Err(format!(
                        "the old leader names itself the leader: {answer:?}"
                    ));
                }
                return Ok((answer.sent, answer.returned));
            }
            time::sleep(PACE).await;
        }
        Err(format!("the old leader answered no call in {ROOM:?}"))
    }

    async fn signal_leader<G>(
        &mut self,
        at: KillAt,
        mut overload: impl AsyncFnMut(SocketAddr) -> Result<G, String>,
        mut in_flight: impl AsyncFnMut(),
        mut signal: impl FnMut(&mut Replica) -> Result<(), String>,
    ) -> Result<(Signaled, [u32; 4]), String> {
        let delay = at.delay(self.election);
        let mut read = || LeaseRead::read(&mut self.lease_file);
        let last = &mut self.latest;
        last.advance(read()?)?;
        let deadline = last.started + ROOM;
        let leader = &mut self.processes.replicas[0];
        let admin = leader.admin;
        let mut unused = [0_u32; 4];
        while time::Instant::now() < deadline {
            time::sleep(LEASE_LOOK).await;
            let check = overload(admin);
            let wait = in_flight();
            let wall = async { SystemTime::now() };
            let kill = async { signal(leader) };
            match last
                .try_kill(delay, deadline, &mut read, (check, wait), wall, kill)
                .await?
            {
                KillAttempt::Killed(sample) => return Ok((sample, unused)),
                KillAttempt::Skipped(why) => {
                    let slot = match why {
                        KillSkip::ReadLate => 0,
                        KillSkip::Idle => 1,
                        KillSkip::OverloadUnread => 2,
                        KillSkip::SampledLate => 3,
                    };
                    unused[slot] += 1;
                }
                KillAttempt::Unchanged => {}
            }
        }
        let [read_late, idle, overload_unread, sampled_late] = unused;
        Err(format!(
            "no renewal in {ROOM:?} allowed a kill within {:?} of {at:?}: {read_late} were read late, \
             {idle} with no worker request in flight, {overload_unread} passed with the leader's overload unread or the lease locked \
             and {sampled_late} at the clock sample or a new renewal",
            KILL_TOLERANCE + IN_FLIGHT_WAIT + SIGNAL_TOLERANCE
        ))
    }

    /// While `work` runs, no request holds two leases. Soon after it, no lease is left.
    pub async fn leases_through<T>(
        &self,
        work: impl Future<Output = Result<T, String>>,
    ) -> Result<T, String> {
        let mut door = self.control().await?;
        let mut work = pin!(work);
        let done = loop {
            leases(&mut door).await?;
            if let Ok(done) = time::timeout(PACE, &mut work).await {
                break done?;
            }
        };
        let ended = Instant::now();
        loop {
            let left = leases(&mut door).await?;
            if left.is_empty() {
                return Ok(done);
            }
            if ended.elapsed() > LEASES_END_WITHIN {
                return Err(format!("leases left over: {left:?}"));
            }
            time::sleep(PACE).await;
        }
    }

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
            killed,
        )?;
        self.latest.confirm(Some(&answer.info))?;
        self.leads = 1;
        self.latest.acquired_after(killed)
    }

    pub async fn promotion_after(&self, killed: SystemTime) -> Result<(Duration, bool), String> {
        let replica = &self.processes.replicas[self.leads];
        let term = self.latest.record.term;
        if !replica.logs(|r| r.takes().contains(&term)).await {
            return Err(format!("no leading line for term {term}"));
        }
        let takes = replica.takes();
        if takes.iter().any(|&taken| taken != term) {
            return Err(format!(
                "expected one takeover, to term {term}; the standby led terms {takes:?}"
            ));
        }
        promotion_after(&replica.log(), term, killed)
            .ok_or_else(|| format!("invalid promotion time or took_unsynced for term {term}"))
    }

    pub fn proven_after(&self, killed: SystemTime) -> Option<Duration> {
        let log = self.processes.replicas[self.leads].log();
        let (proven, _) = logged_after(&log, killed, |fields| fields["message"] == PROVEN)?;
        Some(proven)
    }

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

const PROVEN: &str = "the list of workers is proven: a held watch is told to start again";

fn logged_after(
    log: &str,
    killed: SystemTime,
    said: impl Fn(&Value) -> bool,
) -> Option<(Duration, Value)> {
    let mut entry = log
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|entry| said(&entry["fields"]))?;
    let stamp = entry["timestamp"].as_str()?.parse::<Timestamp>().ok()?;
    let written = SystemTime::try_from(stamp).ok()?;
    Some((written.duration_since(killed).ok()?, entry["fields"].take()))
}

fn promotion_after(log: &str, term: u64, killed: SystemTime) -> Option<(Duration, bool)> {
    let leading = |fields: &Value| fields["message"] == "leading" && fields["term"] == term;
    let (led, fields) = logged_after(log, killed, leading)?;
    Some((led, fields["took_unsynced"].as_bool()?))
}

fn flags<'a>(spec: &'a Path, told: &'a str, extra: &[&'a OsStr]) -> Vec<&'a OsStr> {
    let mut flags = vec![
        OsStr::new("--spec-file"),
        spec.as_os_str(),
        OsStr::new("--identity-as-told"),
        OsStr::new(told),
        OsStr::new("--load-monitor-interval-ms"),
        OsStr::new(LOAD_POLL_MS),
    ];
    flags.extend_from_slice(extra);
    flags
}

pub fn stating<T>(message: T) -> Request<T> {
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

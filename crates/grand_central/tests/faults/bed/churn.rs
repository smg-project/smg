//! Receipts and membership changes for the worker churn cases.

use std::{
    collections::{HashMap, HashSet},
    net::{Ipv4Addr, SocketAddr, TcpListener},
    ops::{AsyncFnMut, AsyncFnOnce},
    path::{Path, PathBuf},
    process::Command,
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
use parking_lot::Mutex;
use prost_types::Timestamp;
use serde_json::{json, Value};
use smg_grand_central::{
    engine::fingerprint,
    service::proto::{
        self, explain_request::Key, grand_central_client::GrandCentralClient,
        snapshot_request::Slice, worker_event::Event as WorkerEvent,
    },
};
use smg_worker::connection::client_factory::worker_client_builder;
use tokio::{net::TcpListener as Listener, sync::oneshot, task::JoinSet, time};
use tonic::transport::Channel;

use super::{first_snapshot, on_free_ports, stating, Controllers, Gateway, Process, PACE};
use crate::{
    load::held_over_room,
    net::{http_get, loopback},
    replicas::{Replica, ROOM},
};

fn free_port() -> Result<u16, String> {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .and_then(|listener| listener.local_addr())
        .map(|addr| addr.port())
        .map_err(|error| format!("a free port: {error}"))
}

/// An HTTP worker that holds each request for a fixed time.
struct MockWorker {
    addr: SocketAddr,
    admin: SocketAddr,
    name_on_admin: String,
    hold: Duration,
    _process: Process,
}

impl MockWorker {
    /// Returns once the worker's own admin API names its port, which it does
    /// only once bound: a process on a taken port is not taken for it.
    async fn start(hold: Duration, log: &Path) -> Result<Self, String> {
        on_free_ports(|| async {
            let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, free_port()?));
            let admin = SocketAddr::from((Ipv4Addr::LOCALHOST, free_port()?));
            Self::start_at(hold, addr, admin, log).await
        })
        .await
    }

    async fn start_at(
        hold: Duration,
        addr: SocketAddr,
        admin: SocketAddr,
        log: &Path,
    ) -> Result<Self, String> {
        let built =
            Path::new(env!("CARGO_BIN_EXE_smg-grand-central")).with_file_name("mock-worker");
        let program = std::env::var_os("SMG_MOCK_WORKER_BIN").map_or(built, PathBuf::from);
        let mut command = Command::new(program);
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
        let deadline = time::Instant::now() + ROOM;
        process
            .until(admin, "/admin/fleet", deadline, |status, body| {
                status == 200 && body.contains(&named)
            })
            .await?;
        process
            .until(addr, "/health", deadline, |status, _| status == 200)
            .await?;
        Ok(Self {
            addr,
            admin,
            name_on_admin,
            hold,
            _process: process,
        })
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

#[derive(Clone, Debug, Eq, PartialEq)]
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
    pub async fn start(hold: Duration, log: &Path) -> Result<Self, String> {
        let worker = MockWorker::start(hold, log).await?;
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
        log: &Path,
        client: &impl LoadClient,
    ) -> Result<(Self, History), String> {
        let (addr, admin, hold) = (self.worker.addr, self.worker.admin, self.worker.hold);
        let address = self.address;
        let old = self.finish(client).await?;
        let new = MockWorker::start_at(hold, addr, admin, log).await?;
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
    time::timeout(ROOM, async {
        loop {
            if let Some(value) = read().await? {
                return Ok(value);
            }
            time::sleep(PACE).await;
        }
    })
    .await
    .map_err(|_| format!("waited {ROOM:?} for {state}"))?
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

async fn rows_at(replica: &Replica) -> Result<Vec<proto::WorkerRow>, String> {
    first_snapshot(replica).await.map(|page| page.workers)
}

impl Gateway {
    pub async fn until_workers(
        &mut self,
        workers: &[&str],
        draining: Option<&str>,
    ) -> Result<(), String> {
        self.process
            .until(
                self.address,
                "/workers",
                time::Instant::now() + ROOM,
                |status, body| status == 200 && lists_workers(body, workers, draining),
            )
            .await
    }

    async fn sampling_name(&mut self) -> Result<String, String> {
        let mut name = None;
        self.process
            .until(
                self.address,
                "/policy/explain/unused",
                time::Instant::now() + ROOM,
                |status, body| {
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
                },
            )
            .await?;
        name.ok_or_else(|| "no gateway name on the explanation".to_owned())
    }
}

impl Controllers {
    fn leader(&self) -> &Replica {
        &self.processes.replicas[self.leads]
    }

    pub async fn explanations(&self, gateways: &mut [Gateway]) -> Result<Explanations, String> {
        let mut sources = Vec::new();
        for gateway in gateways {
            sources.push((gateway.address(), gateway.sampling_name().await?));
        }
        Ok(Explanations {
            controller: self.control().await?,
            gateways: sources,
        })
    }

    pub async fn register_counted(&self, worker: &mut CountedWorker) -> Result<(u64, i64), String> {
        let mut door = self.control().await?;
        let started = worker.history.lock().start_registration(now_micros)?;
        let id = Self::register_on(&mut door, worker.url()).await?;
        worker.registration_started = Some(started);
        Ok((id, started))
    }

    /// The requests the leader's `admission` holds now, which must be some.
    pub async fn holding(&self, admission: &str) -> Result<u32, String> {
        let (status, page) = http_get(self.leader().admin, "/metrics").await?;
        if status != 200 {
            return Err(format!("the leader's metrics page answered {status}"));
        }
        held_over_room(&page, admission)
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
        let door = self.control().await?;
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
        let leader = self.leader();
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
        let leader = self.leader();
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
        while rows_at(self.leader())
            .await?
            .iter()
            .any(|row| row.id == worker)
        {
            if started.elapsed() > ROOM {
                return Err(format!("worker {worker:016x} still held after {ROOM:?}"));
            }
            time::sleep(PACE).await;
        }
        Ok(())
    }
}

#[path = "tests.rs"]
mod tests;

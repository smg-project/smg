//! The processes of a fault case, each ended when it is dropped.

use std::{
    ffi::OsStr,
    fs::File,
    future::Future,
    net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use openai_protocol::worker::RuntimeType;
use smg_grand_central::service::{
    elector::ElectionSettings,
    proto::{
        self, grand_central_client::GrandCentralClient, register_worker_request::Mode,
        worker_event::Event,
    },
};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Request};

use crate::{
    load::MODEL,
    net::http_get,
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
        ready: impl Fn(u16, &str) -> bool,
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

    /// Ends this worker's process and starts a new one on its two ports.
    pub async fn restart(self, programs: &Programs, log: &Path) -> Result<Self, String> {
        let (addr, admin, hold) = (self.addr, self.admin, self.hold);
        drop(self);
        Self::start_at(programs, hold, addr, admin, log).await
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

    /// Waits until the worker's own load report reads no request running,
    /// and returns when it asked for that report.
    pub async fn until_idle(&self) -> Result<SystemTime, String> {
        let started = Instant::now();
        loop {
            let asked = SystemTime::now();
            let (status, body) = http_get(self.addr, "/v1/loads").await?;
            if status != 200 {
                return Err(format!("/v1/loads answered {status}: {body}"));
            }
            let page: serde_json::Value =
                serde_json::from_str(&body).map_err(|error| format!("/v1/loads: {error}"))?;
            let running = page["loads"][0]["num_running_reqs"]
                .as_u64()
                .ok_or_else(|| format!("/v1/loads states no running count: {body}"))?;
            if running == 0 {
                return Ok(asked);
            }
            if started.elapsed() > ROOM {
                return Err(format!(
                    "{} still runs {running} requests after {ROOM:?}",
                    self.url
                ));
            }
            tokio::time::sleep(PACE).await;
        }
    }

    /// When each request reached the worker, by its receipts.
    pub async fn arrivals(&self) -> Result<Arrivals, String> {
        let path = format!("/admin/received/{}", self.name_on_admin);
        let (status, body) = http_get(self.admin, &path).await?;
        if status != 200 {
            return Err(format!("{path} answered {status}: {body}"));
        }
        let page: serde_json::Value =
            serde_json::from_str(&body).map_err(|error| format!("{path}: {error}"))?;
        let at = page["records"]
            .as_array()
            .ok_or_else(|| format!("{path} lists no records: {body}"))?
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

    /// When the first request arrived, if any did.
    pub fn first(&self) -> Option<SystemTime> {
        self.at.iter().min().copied()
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

/// A gateway's placements by who decided them: `smg_worker_selection_total`
/// under `policy="controller"`, and under every other name.
#[derive(Clone, Copy, Debug, Default)]
pub struct Decisions {
    by_controller: u64,
    alone: u64,
}

impl Decisions {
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
    _process: Process,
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
            process
                .until(address, "/workers", |status, body| {
                    status == 200 && workers.iter().all(|url| body.contains(url))
                })
                .await?;
            Ok(Self {
                address,
                metrics: SocketAddr::from((Ipv4Addr::LOCALHOST, metrics_port)),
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
        let mut decisions = Decisions::default();
        for line in page.lines() {
            let Some(labels) = line.strip_prefix("smg_worker_selection_total{") else {
                continue;
            };
            let count = line
                .rsplit(' ')
                .next()
                .and_then(|value| value.parse::<f64>().ok())
                .ok_or_else(|| format!("no count in {line:?}"))?;
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a counter's value is a whole number at or above zero"
            )]
            let count = count as u64;
            if labels.contains("policy=\"controller\"") {
                decisions.by_controller += count;
            } else {
                decisions.alone += count;
            }
        }
        Ok(decisions)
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

/// Where a kill lands in the leader's renew cycle.
#[derive(Clone, Copy, Debug)]
pub enum KillAt {
    /// At the test's first sight of a renewal in the lease file.
    AfterRenewal,
    /// [`AHEAD_OF_RENEWAL`] before the renewal after that one is due.
    BeforeRenewal,
}

/// A renewal is seen a look after its write; the next comes a renew period on, or later.
const AHEAD_OF_RENEWAL: Duration = Duration::from_millis(50);
const LEASE_LOOK: Duration = Duration::from_millis(1);

/// How many of the pairs' own numbers a leader's start tries.
const NUMBERS: usize = 16;

/// The controllers' load polls: a load limit reads each worker's report.
const LOAD_POLL_MS: &str = "100";

impl Controllers {
    /// Starts the leader, then the standby on the leader's replication
    /// port at an address of its own, and waits until both name the first
    /// as the leader. A standby that `copies` follows the leader's log; one
    /// that does not takes callers' names as told without `replication`,
    /// and follows no leader.
    pub async fn start(spec: &Path, copies: bool) -> Result<Self, String> {
        let lease = lease_dir();
        let file = lease.path().join("lease");
        let election = ElectionSettings::default();
        let leader_flags = flags(spec, "control,replication");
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
        let told = if copies {
            "control,replication"
        } else {
            "control"
        };
        let standby = Replica::start_on(
            "faults-standby",
            (STANDBY, port),
            Lease::File(&file),
            election,
            &flags(spec, told),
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

    /// Deregisters `worker` at the replica that leads, at the revision it
    /// stands at: removed at once, or drained where `drain` says so.
    pub async fn deregister(&self, worker: u64, drain: bool) -> Result<(), String> {
        let leader = &self.replicas[self.leads];
        let revision = rows_at(leader)
            .await?
            .into_iter()
            .find_map(|(id, revision)| (id == worker).then_some(revision))
            .ok_or_else(|| format!("the leader holds no worker {worker:016x}"))?;
        let mut ask = proto::DeregisterWorkerRequest::default();
        ask.worker_id = worker;
        ask.revision = revision;
        ask.drain = drain;
        self.door()
            .await?
            .deregister_worker(stating(ask))
            .await
            .map_err(|status| format!("the door took no deregistration: {status}"))?;
        Ok(())
    }

    /// Waits until the replica that leads no longer holds `worker`.
    pub async fn gone(&self, worker: u64) -> Result<(), String> {
        let started = Instant::now();
        while rows_at(&self.replicas[self.leads])
            .await?
            .iter()
            .any(|(id, _)| *id == worker)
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
                Ok(held) if workers.iter().all(|id| held.iter().any(|row| row.0 == *id)) => {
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

    /// SIGKILL to the leader where `at` places it, and its exit waited for:
    /// the instant of the kill, or an error where a renewal came first.
    pub async fn kill_leader(&mut self, at: KillAt) -> Result<Instant, String> {
        let (renewed, seen) = self.renewal().await?;
        if let KillAt::BeforeRenewal = at {
            let due = seen + self.election.renew_period - AHEAD_OF_RENEWAL;
            tokio::time::sleep_until(due.into()).await;
        }
        let killed = Instant::now();
        self.replicas[0].kill()?;
        self.replicas[0].exited()?;
        if self.lease()? != renewed {
            return Err(format!(
                "a renewal landed ahead of the kill, {:?} after the one seen",
                killed - seen
            ));
        }
        Ok(killed)
    }

    /// The lease file as the next renewal wrote it, and when it was seen.
    async fn renewal(&self) -> Result<(Vec<u8>, Instant), String> {
        let started = Instant::now();
        let last = self.lease()?;
        loop {
            let now = self.lease()?;
            if now != last {
                return Ok((now, Instant::now()));
            }
            if started.elapsed() > ROOM {
                return Err(format!("the lease was not renewed in {ROOM:?}"));
            }
            tokio::time::sleep(LEASE_LOOK).await;
        }
    }

    fn lease(&self) -> Result<Vec<u8>, String> {
        std::fs::read(&self.lease_file)
            .map_err(|error| format!("{}: {error}", self.lease_file.display()))
    }

    /// Asks the standby who leads until it answers that it does, above the
    /// dead leader's term, inside `within`: the instant that answer
    /// returned.
    pub async fn promoted(&mut self, within: Duration) -> Result<Instant, String> {
        let answer = self
            .record
            .promoted(&mut self.replicas[1..], self.term, within)
            .await?;
        self.leads = 1;
        self.term = answer.info.term;
        Ok(answer.returned)
    }

    /// No two replicas answered as the leader at once over the run.
    pub fn check(&self) -> Result<(), String> {
        self.record.check()
    }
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

/// The worker ids and revisions of the first snapshot a watch at `replica`
/// tells.
async fn rows_at(replica: &Replica) -> Result<Vec<(u64, u64)>, String> {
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
        Some(Event::Snapshot(rows)) => Ok(rows
            .workers
            .iter()
            .map(|row| (row.id, row.revision))
            .collect()),
        other => Err(format!("a watch opened with {other:?}")),
    }
}

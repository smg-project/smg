//! A leader paused with SIGSTOP past its lease and resumed with SIGCONT (#11397):
//! the synced standby takes over inside its bound, the resumed old leader fences
//! itself with no stale-term decision, and gateways follow the new leader cleanly.
#![cfg(target_os = "linux")]

use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs::{File, OpenOptions, TryLockError},
    future::Future,
    io::{self, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    ops::{AsyncFnMut, Range, RangeInclusive},
    path::{Path, PathBuf},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use openai_protocol::worker::RuntimeType;
use prost_types::Timestamp;
use rustix::process::{kill_process, Pid, Signal};
use serde_json::Value;
use smg_grand_central::service::{
    elector::{ElectionSettings, FileLease, LeaseBackend, LeaseRecord},
    proto::{
        self, busy, controller_frame, decide_answer, decision::Outcome, explain_request::Key,
        gateway_frame, grand_central_client::GrandCentralClient, register_worker_request::Mode,
        snapshot_request::Slice, worker_event::Event,
    },
};
use tokio::{sync::mpsc, time};
use tonic::{
    codegen::tokio_stream::{wrappers::ReceiverStream, Stream, StreamExt},
    metadata::AsciiMetadataValue,
    transport::Channel,
    Code, Request, Status, Streaming,
};

use crate::{
    bed::{local_pick, Decisions, Fleet, Gateway, Recovery, Replication, PACE},
    by_deadline,
    load::{Load, WriteTimes, MODEL, REQUEST_WAIT},
    pair,
    replicas::{lease_dir, not_leader, Lease, Record, Replica, ROOM},
};

const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
const OPERATOR: &str = "faults-operator";
const GATEWAY_HOST: &str = "faults";
const PROBE_GATEWAY: &str = "faults-pause-probe";
const PORT_TAKEN: &str = "Address already in use";
const LOAD_POLL_MS: &str = "100";
const NUMBERS: usize = 16;

const UNSYNCED_EXTRA_PERIODS: u32 = 2;
const SYNC_ATTEMPTS: u32 = 3;
const LEASE_LOOK: Duration = Duration::from_millis(1);
const PAUSE_TOLERANCE: Duration = Duration::from_millis(50);
const DECISION_PRECISION: Duration = Duration::from_micros(1);
const STOP_WAIT: Duration = Duration::from_secs(2);
const DRAIN_WAIT: Duration = Duration::from_secs(5);
const TERMS_FROM: Duration = Duration::from_secs(1_767_225_600);

const BUFFERED_PROBES: usize = 16;
const POST_RESUME_PROBES: usize = 4;

// LinkKeeper quick-retry ceiling (1 s + up to 1 s spread) plus held-ask pause (1 s).
const REDIALS_WITHIN: Duration = Duration::from_secs(2);
const ASK_PAUSE: Duration = Duration::from_secs(1);
const ALONE_AFTER_ALLOWED: u64 = 10;
const LEADER_PERCENT_AFTER: u64 = 95;

const LIMIT: usize = 4;
const WORKERS: usize = 4;
const HOLD: Duration = Duration::from_millis(400);
const MAX_WRITE_GAP: Duration = Duration::from_millis(800);
const STEADY_RATE: u32 = 20;
const STEADY_ANSWERS: usize = 40;
const AFTER_ANSWERS: usize = 40;
const HELD: usize = 2000;
const SEND_LAG_MS: u32 = 50;
const CASE: Duration = Duration::from_secs(180);

fn spec_text() -> String {
    let timeout_ms = REQUEST_WAIT.as_millis();
    format!(
        r#"apiVersion: smg.policy/v1
explain: {{ sample: 1 }}
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter: [healthy, has-capacity]
    score: [least-load]
    pick: best
    sent_report_delay_ms: {SEND_LAG_MS}
admissions:
  gate:
    load_limits:
      single:
        - limit: {LIMIT}
          metrics: [{{ name: load.running }}, {{ name: sent.requests }}]
    scheduler:
      mode: enforce
      retry_after_s: {{ min: 1, max: 5 }}
      queues:
        - size: {HELD}
          timeout_ms: {timeout_ms}
bindings:
  - match: {{ model: "*" }}
    profile: default
    admission: gate
"#
    )
}

fn pid_of(raw: u32) -> Result<Pid, String> {
    let signed = i32::try_from(raw).map_err(|error| format!("pid {raw}: {error}"))?;
    Pid::from_raw(signed).ok_or_else(|| format!("invalid pid {raw}"))
}

fn process_state(stat: &str) -> Option<&str> {
    let (_, fields) = stat.rsplit_once(") ")?;
    fields.split(' ').next()
}

fn all_threads_stopped(raw_pid: u32) -> Result<bool, String> {
    let tasks = std::fs::read_dir(format!("/proc/{raw_pid}/task"))
        .map_err(|error| format!("read /proc/{raw_pid}/task: {error}"))?;
    let mut saw_any = false;
    for entry in tasks {
        let entry = entry.map_err(|error| format!("task entry for {raw_pid}: {error}"))?;
        let stat = match std::fs::read_to_string(entry.path().join("stat")) {
            Ok(stat) => stat,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("read {}: {error}", entry.path().display())),
        };
        saw_any = true;
        if !matches!(process_state(&stat), Some("T" | "t")) {
            return Ok(false);
        }
    }
    Ok(saw_any)
}

/// Sends SIGSTOP on creation and guarantees SIGCONT on drop so no stopped child survives a panic.
struct PauseGuard {
    pid: Pid,
    paused: bool,
}

impl PauseGuard {
    async fn pause(raw_pid: u32) -> Result<(Self, RangeInclusive<Instant>), String> {
        Self::pause_from(raw_pid, Instant::now()).await
    }

    async fn pause_from(
        raw_pid: u32,
        started: Instant,
    ) -> Result<(Self, RangeInclusive<Instant>), String> {
        let pid = pid_of(raw_pid)?;
        kill_process(pid, Signal::STOP)
            .map_err(|error| format!("SIGSTOP pid {raw_pid}: {error}"))?;
        let guard = Self { pid, paused: true };
        let deadline = Instant::now() + STOP_WAIT;
        loop {
            if all_threads_stopped(raw_pid)? {
                return Ok((guard, started..=Instant::now()));
            }
            if Instant::now() >= deadline {
                return Err(format!(
                    "pid {raw_pid} did not stop all threads in {STOP_WAIT:?}"
                ));
            }
            time::sleep(LEASE_LOOK).await;
        }
    }

    fn resume(mut self) -> Result<Instant, String> {
        let resumed = Instant::now();
        kill_process(self.pid, Signal::CONT).map_err(|error| format!("SIGCONT: {error}"))?;
        self.paused = false;
        Ok(resumed)
    }
}

impl Drop for PauseGuard {
    fn drop(&mut self) {
        if self.paused {
            let _ = kill_process(self.pid, Signal::CONT);
            self.paused = false;
        }
    }
}

fn leads_between(
    lease: ElectionSettings,
    took_unsynced: bool,
    renewal_age: Duration,
) -> Result<RangeInclusive<Duration>, &'static str> {
    let remaining = lease
        .duration
        .checked_sub(renewal_age)
        .filter(|left| !left.is_zero())
        .ok_or("the lease expired before SIGSTOP")?;
    let extra = if took_unsynced {
        lease.renew_period * UNSYNCED_EXTRA_PERIODS
    } else {
        Duration::ZERO
    };
    Ok(remaining + extra..=lease.duration + lease.renew_period + extra)
}

#[derive(Debug, Eq, PartialEq)]
enum Takeover {
    Confirmed,
    Retry,
}

fn check_takeover(
    lease: ElectionSettings,
    took_unsynced: bool,
    renewal_age: Duration,
    acquisition_to_log: RangeInclusive<Duration>,
    attempt: u32,
) -> Result<(Duration, Takeover), String> {
    let bounds = leads_between(lease, took_unsynced, renewal_age)?;
    if acquisition_to_log.is_empty()
        || !bounds.contains(acquisition_to_log.start())
        || !bounds.contains(acquisition_to_log.end())
    {
        return Err(format!(
            "standby takeover outside {bounds:?} after SIGSTOP, acquisition to leading log {acquisition_to_log:?}"
        ));
    }
    let fence_closed = lease.renew_deadline.saturating_sub(renewal_age);
    if *acquisition_to_log.start() < fence_closed {
        return Err(format!(
            "standby acquired at {:?} before old leader's fence closed at {fence_closed:?}",
            acquisition_to_log.start()
        ));
    }
    let outcome = if took_unsynced {
        if attempt < SYNC_ATTEMPTS {
            Takeover::Retry
        } else {
            return Err(format!("no synced takeover in {attempt} attempts"));
        }
    } else {
        Takeover::Confirmed
    };
    Ok((*bounds.end(), outcome))
}

fn meets_recovery_limits(controller: u64, local: u64) -> bool {
    controller > 0
        && local <= ALONE_AFTER_ALLOWED
        && controller * 100 >= (controller + local) * LEADER_PERCENT_AFTER
}

fn check_resumed_decide_answer(
    answer: &proto::DecideAnswer,
    old_term: u64,
    new_term: Option<u64>,
) -> Result<bool, String> {
    let req_id = String::from_utf8_lossy(&answer.request_id);
    match &answer.answer {
        Some(decide_answer::Answer::Credit(_)) => Ok(false),
        Some(decide_answer::Answer::Busy(busy)) if busy.reason() == busy::Reason::NotLeader => {
            Ok(true)
        }
        Some(decide_answer::Answer::Decision(decision)) => {
            let context = new_term.map_or_else(
                || format!("old_term={old_term}, renew_deadline elapsed"),
                |term| format!("old_term={old_term}, new_term={term}"),
            );
            Err(format!(
                "resumed old leader answered stale-term decision under term {} ({context}) \
                 for request {req_id:?}: {:?}",
                answer.term, decision.outcome
            ))
        }
        other => Err(format!(
            "resumed old leader answered unexpected frame under term {} for request {req_id:?}: {other:?}",
            answer.term
        )),
    }
}

fn check_unique_leases(rows: &[proto::LeaseRow]) -> Result<(), String> {
    let mut lease_ids = HashSet::with_capacity(rows.len());
    let mut request_keys = HashSet::with_capacity(rows.len());
    for row in rows {
        let lease = row
            .lease
            .as_ref()
            .ok_or_else(|| format!("lease row without lease: {row:?}"))?;
        if !lease_ids.insert((lease.id, lease.side)) {
            return Err(format!(
                "lease ({}, side {}) booked twice in controller snapshot",
                lease.id, lease.side
            ));
        }
        if !request_keys.insert((
            row.gateway_id.as_str(),
            row.request_id.as_slice(),
            lease.side,
        )) {
            return Err(format!(
                "request {:?} from {} booked twice in controller snapshot",
                row.request_id, row.gateway_id
            ));
        }
    }
    Ok(())
}

fn lease_lock_path(lease_path: &Path) -> Result<PathBuf, String> {
    let mut name = lease_path
        .file_name()
        .ok_or_else(|| format!("lease path has no file name: {}", lease_path.display()))?
        .to_os_string();
    name.push(".lock");
    Ok(lease_path.with_file_name(name))
}

// Acquire FileLease's write lock nonblockingly so SIGSTOP never freezes a lock holder.
fn try_lock_lease(lease_path: &Path) -> Result<Option<File>, String> {
    let lock_path = lease_lock_path(lease_path)?;
    let file = OpenOptions::new()
        .write(true)
        .open(&lock_path)
        .map_err(|error| format!("open {}: {error}", lock_path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(format!("lock {}: {error}", lock_path.display())),
    }
}

async fn acquire_lock_by<T>(
    latest: time::Instant,
    mut try_lock: impl FnMut() -> Result<Option<T>, String>,
) -> Result<Option<T>, String> {
    loop {
        let now = time::Instant::now();
        if now > latest {
            return Ok(None);
        }
        if let Some(lock) = try_lock()? {
            return Ok((time::Instant::now() <= latest).then_some(lock));
        }
        if now == latest {
            return Ok(None);
        }
        time::sleep(LEASE_LOOK.min(latest - now)).await;
    }
}

async fn bracket_wall(
    latest: time::Instant,
    read_wall: impl Future<Output = SystemTime>,
) -> Option<(time::Instant, SystemTime)> {
    let before = time::Instant::now();
    let wall = read_wall.await;
    let after = time::Instant::now();
    (after <= latest && after - before <= DECISION_PRECISION).then_some((after, wall))
}

async fn bracket_wall_by(
    latest: time::Instant,
    mut read_wall: impl FnMut() -> SystemTime,
) -> Option<(time::Instant, SystemTime)> {
    while time::Instant::now() <= latest {
        if let Some(sample) = bracket_wall(latest, async { read_wall() }).await {
            return Some(sample);
        }
    }
    None
}

fn check_traffic(
    gateways: [SocketAddr; 2],
    paused: Instant,
    outage: Range<Instant>,
    writes: impl Iterator<Item = (SocketAddr, WriteTimes)>,
    totals: &[Decisions; 2],
) -> Result<(), String> {
    let span = paused - MAX_WRITE_GAP..outage.end;
    let windows = [
        ("before SIGSTOP", span.start..paused),
        ("during the outage", outage),
    ];
    let mut traffic: HashMap<_, (u64, [u32; 2], Vec<Instant>)> = HashMap::new();
    for (gateway, write) in writes {
        let (total, requests, times) = traffic.entry(gateway).or_default();
        *total += 1;
        if span.contains(write.end()) {
            times.push(*write.end());
        }
        for ((_, window), count) in windows.iter().zip(requests) {
            if window.contains(write.start()) && window.contains(write.end()) {
                *count += 1;
            }
        }
    }
    let mut counts = [[0u32; 2]; 2];
    for (n, gateway) in gateways.into_iter().enumerate() {
        let (total, requests, mut times) = traffic.remove(&gateway).unwrap_or_default();
        counts[n] = requests;
        let selections = totals[n].by_controller() + totals[n].alone();
        if total != selections {
            return Err(format!(
                "{gateway} made {selections} selections for {total} requests"
            ));
        }
        times.extend([span.start, span.end]);
        times.sort_unstable();
        if let Some(gap) = times
            .windows(2)
            .find(|pair| pair[1] - pair[0] >= MAX_WRITE_GAP)
        {
            return Err(format!(
                "{gateway} had no completed write for {:?} from {:?}",
                gap[1] - gap[0],
                gap[0]
            ));
        }
    }
    let per_gateway_rate = STEADY_RATE / 2;
    for (index, (phase, window)) in windows.into_iter().enumerate() {
        let requests = counts.map(|gateway| gateway[index]);
        let elapsed = window.end.saturating_duration_since(window.start);
        let below_floor = requests.iter().any(|&count| {
            count == 0 || Duration::from_secs(1) * count * 2 < elapsed * per_gateway_rate
        });
        if below_floor {
            return Err(format!(
                "{phase}: gateway writes {requests:?} in {elapsed:?} (steady share {per_gateway_rate}/s each)"
            ));
        }
    }
    Ok(())
}

fn check_live_session_event(
    event: Option<Result<proto::ControllerFrame, Status>>,
) -> Result<(), String> {
    match event {
        Some(Ok(frame)) => match frame.frame {
            Some(controller_frame::Frame::NotLeader(info)) => Err(format!(
                "active session received NotLeader during lease drain: {info:?}"
            )),
            _ => Ok(()),
        },
        Some(Err(status)) => Err(format!(
            "active session rejected report or failed during lease drain: {status}"
        )),
        None => Err("active session closed unexpectedly during lease drain".to_owned()),
    }
}

async fn drain_leases_on_live_session(
    session_rx: &mut (impl Stream<Item = Result<proto::ControllerFrame, Status>> + Unpin),
    mut read_leases: impl AsyncFnMut() -> Result<Vec<proto::LeaseRow>, String>,
) -> Result<(), String> {
    let deadline = time::Instant::now() + DRAIN_WAIT;
    loop {
        let rows = by_deadline(deadline, read_leases())
            .await
            .ok_or_else(|| format!("new leader did not drain leases in {DRAIN_WAIT:?}"))??;
        check_unique_leases(&rows)?;
        if rows.is_empty() {
            let check_until = time::Instant::now() + PACE;
            while let Some(event) = by_deadline(check_until, session_rx.next()).await {
                check_live_session_event(event)?;
            }
            return Ok(());
        }
        if time::Instant::now() >= deadline {
            return Err(format!(
                "new leader did not drain leases in {DRAIN_WAIT:?}: {rows:?}"
            ));
        }
        let next_poll = deadline.min(time::Instant::now() + PACE);
        tokio::select! {
            biased;
            event = session_rx.next() => check_live_session_event(event)?,
            () = time::sleep_until(next_poll) => {}
        }
    }
}

async fn expect_fenced_session_end(
    session_rx: &mut (impl Stream<Item = Result<proto::ControllerFrame, Status>> + Unpin),
) -> Result<(), String> {
    let deadline = time::Instant::now() + ROOM;
    let mut saw_not_leader = false;
    loop {
        let Some(next) = by_deadline(deadline, session_rx.next()).await else {
            return Err("resumed old leader did not end Session after SIGCONT".to_owned());
        };
        match next {
            Some(Ok(frame)) => {
                if matches!(frame.frame, Some(controller_frame::Frame::NotLeader(_))) {
                    saw_not_leader = true;
                }
            }
            None => {
                return Err(format!(
                    "Session closed cleanly without Aborted status after SIGCONT (saw_not_leader={saw_not_leader})"
                ));
            }
            Some(Err(status)) if status.code() == Code::Aborted => {
                if saw_not_leader {
                    return Ok(());
                }
                return Err(format!(
                    "Session aborted without NotLeader after SIGCONT: {status}"
                ));
            }
            Some(Err(status)) => {
                return Err(format!("unexpected Session end after SIGCONT: {status}"));
            }
        }
    }
}

fn stating<T>(message: T, principal: &str) -> Result<Request<T>, String> {
    let mut call = Request::new(message);
    let value = AsciiMetadataValue::try_from(principal).map_err(|error| error.to_string())?;
    call.metadata_mut().insert("x-smg-principal", value);
    Ok(call)
}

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

    fn acquired_after(&self, paused: SystemTime) -> Result<Duration, String> {
        let acquired = UNIX_EPOCH + Duration::from_micros(self.record.acquired_at_micros);
        acquired.duration_since(paused).map_err(|_| {
            format!(
                "lease {:?} acquired before SIGSTOP at {paused:?}",
                self.record
            )
        })
    }
}

struct PairProcesses {
    replicas: Vec<Replica>,
    log_dir: PathBuf,
}

impl Drop for PairProcesses {
    fn drop(&mut self) {
        for (n, replica) in self.replicas.iter_mut().enumerate() {
            if let Ok(pid) = pid_of(replica.pid()) {
                let _ = kill_process(pid, Signal::CONT);
            }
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

struct Paused {
    guard: PauseGuard,
    signal: RangeInclusive<Instant>,
    paused_wall: SystemTime,
    renewal_age: Duration,
    old_term: u64,
}

struct TakeoverInfo {
    term: u64,
    acquired_after: Duration,
    led_after: Duration,
    took_unsynced: bool,
}

struct FenceCheck {
    resumed: Instant,
    fenced_answers: usize,
    fenced_log_after_resume: Duration,
}

struct PausedPair {
    processes: PairProcesses,
    record: Record,
    leads: usize,
    election: ElectionSettings,
    lease_file: FileLease,
    latest: LeaseRead,
    _lease: tempfile::TempDir,
}

impl PausedPair {
    async fn start(spec: &Path) -> Result<Self, String> {
        Self::start_mode(spec, true).await
    }

    async fn start_leader_only(spec: &Path) -> Result<Self, String> {
        Self::start_mode(spec, false).await
    }

    async fn start_mode(spec: &Path, with_standby: bool) -> Result<Self, String> {
        let lease = lease_dir();
        let file = lease.path().join("lease");
        let election = ElectionSettings::default();
        let flags = [
            OsStr::new("--spec-file"),
            spec.as_os_str(),
            OsStr::new("--identity-as-told"),
            OsStr::new("gateway,control,replication"),
            OsStr::new("--load-monitor-interval-ms"),
            OsStr::new(LOAD_POLL_MS),
        ];
        let mut started = None;
        for port in pair::ports(LEADER).take(NUMBERS) {
            let conflict = format!("listener replication on {LEADER}:{port}: {PORT_TAKEN}");
            let leader = match Replica::start_on(
                "faults-pause-leader",
                (LEADER, port),
                Lease::File(&file),
                election,
                &flags,
            ) {
                Err(error) if error.contains(&conflict) => continue,
                outcome => outcome?,
            };
            if !with_standby
                || pair::free(STANDBY, port)
                    .map_err(|error| format!("{STANDBY}:{port}: {error}"))?
            {
                started = Some((leader, port));
                break;
            }
        }
        let (leader, port) =
            started.ok_or_else(|| format!("no free replication port in {NUMBERS} attempts"))?;
        let mut processes = PairProcesses {
            replicas: vec![leader],
            log_dir: spec.parent().expect("policy directory").to_owned(),
        };
        let replicas = &mut processes.replicas;
        let asked = Instant::now();
        while !replicas[0]
            .leader()
            .await
            .is_some_and(|info| info.is_leader)
        {
            if asked.elapsed() > ROOM {
                return Err(format!("the initial leader did not lead in {ROOM:?}"));
            }
            time::sleep(PACE).await;
        }
        if !replicas[0].logs(|r| r.logged("policy spec applied")).await {
            return Err(format!("the initial leader applied no spec in {ROOM:?}"));
        }
        if with_standby {
            replicas.push(Replica::start_on(
                "faults-pause-standby",
                (STANDBY, port),
                Lease::File(&file),
                election,
                &flags,
            )?);
        }
        let mut record = Record::default();
        let (leads, term) = record.agreed(replicas).await?;
        if leads != 0 {
            return Err("the replica started second leads".to_owned());
        }
        let mut lease_file = FileLease::new(file);
        let latest = LeaseRead::agreed(&mut lease_file, &replicas[0].identity(), term)?;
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

    fn lease_path(&self) -> &Path {
        self.lease_file.path()
    }

    fn leader_replica(&self) -> &Replica {
        &self.processes.replicas[self.leads]
    }

    fn standby_address(&self) -> SocketAddr {
        self.processes.replicas[1].gateway
    }

    fn old_term(&self) -> u64 {
        self.latest.record.term
    }

    async fn control_at(addr: SocketAddr) -> Result<GrandCentralClient<Channel>, String> {
        let channel = Channel::from_shared(format!("http://{addr}"))
            .map_err(|error| error.to_string())?
            .connect_timeout(ROOM)
            .connect()
            .await
            .map_err(|error| format!("control listener {addr}: {error}"))?;
        Ok(GrandCentralClient::new(channel))
    }

    async fn register(&self, urls: &[&str]) -> Result<Vec<u64>, String> {
        let mut door = Self::control_at(self.leader_replica().control).await?;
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
                .register_worker(stating(ask, OPERATOR)?)
                .await
                .map_err(|status| format!("register {url}: {status}"))?
                .into_inner();
            match answer.event {
                Some(Event::Registered(row)) if row.url == *url => ids.push(row.id),
                other => return Err(format!("register {url} answered {other:?}")),
            }
        }
        Ok(ids)
    }

    async fn caught_up(&self, workers: &[u64]) -> Result<(), String> {
        let started = Instant::now();
        loop {
            match snapshot_at(&self.processes.replicas[1], workers).await {
                Ok(()) => return Ok(()),
                Err(_) if started.elapsed() < ROOM => time::sleep(PACE).await,
                Err(error) => return Err(format!("standby still behind in {ROOM:?}: {error}")),
            }
        }
    }

    async fn leases_on(&self, index: usize) -> Result<Vec<proto::LeaseRow>, String> {
        let mut door = Self::control_at(self.processes.replicas[index].control).await?;
        let mut ask = proto::SnapshotRequest::default();
        ask.slices = vec![Slice::Leases.into()];
        let snapshot = door
            .get_snapshot(stating(ask, OPERATOR)?)
            .await
            .map_err(|status| format!("get_snapshot(Leases): {status}"))?
            .into_inner();
        Ok(snapshot.leases)
    }

    async fn picks(
        &self,
        ids: Vec<u64>,
    ) -> Result<
        impl AsyncFnMut(SocketAddr, usize, usize) -> Result<Option<SystemTime>, String>,
        String,
    > {
        snapshot_at(self.leader_replica(), &ids).await?;
        let mut door = Self::control_at(self.leader_replica().control).await?;
        Ok(async move |gateway: SocketAddr, id: usize, worker: usize| {
            let mut ask = proto::ExplainRequest::default();
            ask.gateway_id = format!("{GATEWAY_HOST}-{}", gateway.port());
            ask.key = Some(Key::RequestId(id.to_string().into_bytes()));
            let record = match door.explain(stating(ask, OPERATOR)?).await {
                Ok(answer) => answer.into_inner(),
                Err(status) if status.code() == Code::NotFound => return Ok(None),
                Err(status) => return Err(format!("explain {id} from {gateway}: {status}")),
            };
            match record.decision.and_then(|decision| decision.outcome) {
                Some(Outcome::Pick(pick))
                    if pick.targets.iter().any(|target| target.id == ids[worker]) =>
                {
                    let micros: u64 = record
                        .at_unix_micros
                        .try_into()
                        .ok()
                        .filter(|&at| at > 0)
                        .ok_or_else(|| format!("no decision time for request {id}"))?;
                    Ok(Some(UNIX_EPOCH + Duration::from_micros(micros)))
                }
                other => Err(format!(
                    "request {id} from {gateway} reached worker {}, controller decision {other:?}",
                    ids[worker]
                )),
            }
        })
    }

    async fn pause_leader(
        &mut self,
        mut ready_check: impl AsyncFnMut(SocketAddr) -> Result<(), String>,
    ) -> Result<Paused, String> {
        self.latest
            .advance(LeaseRead::read(&mut self.lease_file)?)?;
        let deadline = self.latest.started + ROOM;
        let leader_pid = self.processes.replicas[0].pid();
        let leader_admin = self.processes.replicas[0].admin;
        let old_term = self.latest.record.term;
        while time::Instant::now() < deadline {
            time::sleep(LEASE_LOOK).await;
            let previous = self.latest.started;
            let renewed = self
                .latest
                .advance(LeaseRead::read(&mut self.lease_file)?)?;
            let latest = deadline.min(previous + PAUSE_TOLERANCE);
            if !renewed || time::Instant::now() > latest {
                continue;
            }
            let Some(checked) = by_deadline(latest, ready_check(leader_admin)).await else {
                continue;
            };
            checked?;
            let Some(lease_lock) =
                acquire_lock_by(latest, || try_lock_lease(self.lease_file.path())).await?
            else {
                continue;
            };
            if self
                .latest
                .advance(LeaseRead::read(&mut self.lease_file)?)?
            {
                continue;
            }
            let Some((paused_at, paused_wall)) = bracket_wall_by(latest, SystemTime::now).await
            else {
                continue;
            };
            let (guard, signal) = PauseGuard::pause_from(leader_pid, paused_at.into_std()).await?;
            let after_stop = LeaseRead::read(&mut self.lease_file)?;
            if after_stop.record != self.latest.record {
                return Err(format!(
                    "lease changed between final read and SIGSTOP: {:?} -> {:?}",
                    self.latest.record, after_stop.record
                ));
            }
            drop(lease_lock);
            self.latest = after_stop;
            let renewal_age = paused_at.saturating_duration_since(previous);
            return Ok(Paused {
                guard,
                signal,
                paused_wall,
                renewal_age,
                old_term,
            });
        }
        Err(format!(
            "no renewal in {ROOM:?} allowed SIGSTOP within {PAUSE_TOLERANCE:?}"
        ))
    }

    async fn wait_for_standby_takeover(&mut self, paused: &Paused) -> Result<TakeoverInfo, String> {
        let answer = self
            .record
            .promoted(&mut self.processes.replicas[1..], paused.old_term, ROOM)
            .await?;
        let second = paused
            .paused_wall
            .duration_since(UNIX_EPOCH + TERMS_FROM)
            .map_err(|_| {
                format!(
                    "SIGSTOP at {:?} precedes the first term",
                    paused.paused_wall
                )
            })?
            .as_secs();
        let new_term = answer.info.term;
        if new_term <= paused.old_term || new_term < second {
            return Err(format!(
                "expected term above {} and at least {second}, got {new_term}",
                paused.old_term
            ));
        }
        let standby_id = self.processes.replicas[1].identity();
        self.latest = LeaseRead::agreed(&mut self.lease_file, &standby_id, new_term)?;
        let acquired_after = self.latest.acquired_after(paused.paused_wall)?;
        self.leads = 1;
        let standby = &self.processes.replicas[1];
        if !standby.logs(|r| r.takes().contains(&new_term)).await {
            return Err(format!("no leading line for term {new_term}"));
        }
        let takes = standby.takes();
        if takes.iter().any(|&taken| taken != new_term) {
            return Err(format!(
                "expected one takeover to term {new_term}, standby led {takes:?}"
            ));
        }
        let (led_after, took_unsynced) =
            promotion_after(&standby.log(), new_term, paused.paused_wall)
                .ok_or_else(|| format!("invalid promotion log for term {new_term}"))?;
        Ok(TakeoverInfo {
            term: new_term,
            acquired_after,
            led_after,
            took_unsynced,
        })
    }

    async fn resume_and_verify_fenced(
        &mut self,
        paused: Paused,
        takeover: &TakeoverInfo,
        probe: &mut ProbeClient,
    ) -> Result<FenceCheck, String> {
        for n in 0..BUFFERED_PROBES {
            probe.send_decide(&format!("buffered-{n}")).await?;
        }
        // Flush frames into the stopped leader's kernel socket buffer before SIGCONT.
        time::sleep(Duration::from_millis(50)).await;
        let resumed = paused.guard.resume()?;
        for n in 0..POST_RESUME_PROBES {
            let _ = probe.send_decide(&format!("post-resume-{n}")).await;
        }
        let expected_replies = BUFFERED_PROBES + POST_RESUME_PROBES;
        let (fenced_answers, stream_ended) = probe
            .drain_fenced_decisions(paused.old_term, Some(takeover.term), expected_replies)
            .await?;
        if fenced_answers == 0 && !stream_ended {
            return Err(
                "resumed old leader neither returned Busy(NotLeader) nor ended Decide".to_owned(),
            );
        }
        probe.expect_session_ended().await?;

        let standby_id = self.processes.replicas[1].id.clone();
        let old_leader = &mut self.processes.replicas[0];
        let immediate = self.record.sample(std::slice::from_mut(old_leader)).await;
        for answer in &immediate {
            if answer.info.is_leader {
                return Err(format!(
                    "resumed old leader still claimed leadership under term {} after SIGCONT",
                    answer.info.term
                ));
            }
        }
        let hello_result = old_leader.hello("probe-after-resume").await;
        if hello_result != Err("NotLeader".to_owned()) {
            return Err(format!(
                "resumed old leader must refuse fresh Session with NotLeader, got {hello_result:?}"
            ));
        }
        let mut old_control = Self::control_at(old_leader.control).await?;
        let mut explain = proto::ExplainRequest::default();
        PROBE_GATEWAY.clone_into(&mut explain.gateway_id);
        explain.key = Some(Key::RequestId(b"probe-warm-0".to_vec()));
        match old_control.explain(stating(explain, OPERATOR)?).await {
            Ok(record) => {
                return Err(format!(
                    "resumed old leader served Explain after SIGCONT: {record:?}"
                ));
            }
            Err(status) => {
                if status.code() != Code::FailedPrecondition {
                    return Err(format!(
                        "expected FailedPrecondition NotLeader from resumed old leader Explain, got {status}"
                    ));
                }
                let _ = not_leader(&status);
            }
        }
        let saw_loss = old_leader
            .logs(|r| r.losses().contains(&paused.old_term))
            .await;
        if !saw_loss {
            return Err(format!(
                "resumed old leader did not log lease loss for term {}",
                paused.old_term
            ));
        }
        let fenced_log_after_resume = resumed.elapsed();
        let poll_started = Instant::now();
        loop {
            let answers = self.record.sample(&mut self.processes.replicas[0..1]).await;
            if answers.iter().any(|answer| answer.info.is_leader) {
                return Err(format!(
                    "resumed old leader claimed leadership while polling: {answers:?}"
                ));
            }
            if answers.iter().any(|answer| {
                !answer.info.is_leader
                    && answer.info.term == takeover.term
                    && answer.info.controller_id == standby_id
            }) {
                break;
            }
            if poll_started.elapsed() > ROOM {
                return Err(format!(
                    "resumed old leader did not observe new leader {standby_id} term {} in {ROOM:?}: {answers:?}",
                    takeover.term
                ));
            }
            time::sleep(PACE).await;
        }
        Ok(FenceCheck {
            resumed,
            fenced_answers,
            fenced_log_after_resume,
        })
    }

    async fn check_final(&mut self, expected_term: u64) -> Result<(), String> {
        let answers = self.record.sample(&mut self.processes.replicas).await;
        if answers.len() != 2 {
            return Err(format!(
                "expected answers from both replicas, got {answers:?}"
            ));
        }
        if answers[0].info.is_leader {
            return Err(format!(
                "old leader claims leadership at end of run: {:?}",
                answers[0]
            ));
        }
        if !answers[1].info.is_leader || answers[1].info.term != expected_term {
            return Err(format!(
                "standby must lead term {expected_term}, got {:?}",
                answers[1]
            ));
        }
        self.latest
            .advance(LeaseRead::read(&mut self.lease_file)?)?;
        self.record.check()
    }
}

struct IssuedLease {
    lease: proto::Lease,
    request_id: Vec<u8>,
    worker_id: u64,
    dp_rank: u32,
}

struct ProbeClient {
    gateway_id: String,
    session_tx: mpsc::Sender<proto::GatewayFrame>,
    session_rx: Streaming<proto::ControllerFrame>,
    decide_tx: mpsc::Sender<proto::DecideRequest>,
    decide_rx: Streaming<proto::DecideAnswer>,
    next_seq: u64,
    term: u64,
    leases_restored: u32,
}

fn gateway_frame(seq: u64, term_floor: u64, frame: gateway_frame::Frame) -> proto::GatewayFrame {
    let mut built = proto::GatewayFrame::default();
    built.seq = seq;
    built.term_floor = term_floor;
    built.frame = Some(frame);
    built
}

impl ProbeClient {
    async fn connect(
        addr: SocketAddr,
        gateway_id: &str,
        term_floor: u64,
        restore: Option<&IssuedLease>,
    ) -> Result<Self, String> {
        let channel = Channel::from_shared(format!("http://{addr}"))
            .map_err(|error| error.to_string())?
            .connect_timeout(ROOM)
            .connect()
            .await
            .map_err(|error| format!("probe connect {addr}: {error}"))?;
        let mut client = GrandCentralClient::new(channel);
        let (session_tx, session_in) = mpsc::channel(32);
        let mut session_rx = client
            .session(stating(ReceiverStream::new(session_in), gateway_id)?)
            .await
            .map_err(|status| format!("probe Session open: {status}"))?
            .into_inner();
        let mut hello = proto::Hello::default();
        gateway_id.clone_into(&mut hello.gateway_id);
        hello.protocol_min = 3;
        hello.protocol_max = 3;
        hello.term_seen = term_floor;
        hello.lease_count = u32::from(restore.is_some());
        hello.resume = true;
        session_tx
            .send(gateway_frame(
                0,
                term_floor,
                gateway_frame::Frame::Hello(hello),
            ))
            .await
            .map_err(|_| "probe Hello send failed".to_owned())?;
        let mut next_seq = 1;
        if let Some(held) = restore {
            let mut assertion = proto::LeaseAssertion::default();
            assertion.lease = Some(held.lease);
            assertion.request_id.clone_from(&held.request_id);
            assertion.worker_id = held.worker_id;
            assertion.dp_rank = held.dp_rank;
            assertion.dispatched = true;
            let mut page = proto::HelloPage::default();
            page.leases.push(assertion);
            page.last = true;
            session_tx
                .send(gateway_frame(
                    next_seq,
                    term_floor,
                    gateway_frame::Frame::HelloPage(page),
                ))
                .await
                .map_err(|_| "probe HelloPage send failed".to_owned())?;
            next_seq += 1;
        }
        let first = time::timeout(ROOM, session_rx.message())
            .await
            .map_err(|_| "probe Welcome timed out".to_owned())?
            .map_err(|status| format!("probe Welcome status: {status}"))?
            .ok_or_else(|| "probe Session closed before Welcome".to_owned())?;
        let welcome = match first.frame {
            Some(controller_frame::Frame::Welcome(welcome)) => welcome,
            other => return Err(format!("expected Welcome, got {other:?}")),
        };
        let (decide_tx, decide_in) = mpsc::channel(64);
        let decide_rx = client
            .decide(stating(ReceiverStream::new(decide_in), gateway_id)?)
            .await
            .map_err(|status| format!("probe Decide open: {status}"))?
            .into_inner();
        Ok(Self {
            gateway_id: gateway_id.to_owned(),
            session_tx,
            session_rx,
            decide_tx,
            decide_rx,
            next_seq,
            term: first.term,
            leases_restored: welcome.leases_restored,
        })
    }

    async fn send_decide(&self, request_id: &str) -> Result<(), String> {
        let mut facts = proto::RequestFacts::default();
        MODEL.clone_into(&mut facts.model);
        facts.budget_micros = 5_000_000;
        let mut ask = proto::DecideRequest::default();
        ask.request_id = request_id.as_bytes().to_vec();
        ask.facts = Some(facts);
        self.decide_tx
            .send(ask)
            .await
            .map_err(|_| format!("probe Decide send {request_id} closed"))
    }

    async fn pick(&mut self, request_id: &str) -> Result<(u64, IssuedLease), String> {
        self.send_decide(request_id).await?;
        let deadline = time::Instant::now() + ROOM;
        loop {
            let frame = by_deadline(deadline, self.decide_rx.message())
                .await
                .ok_or_else(|| format!("probe pick {request_id} timed out"))?
                .map_err(|status| format!("probe pick {request_id} status: {status}"))?
                .ok_or_else(|| format!("probe Decide closed before {request_id}"))?;
            match frame.answer {
                Some(decide_answer::Answer::Credit(_)) => continue,
                Some(decide_answer::Answer::Decision(decision)) => {
                    let (Some(Outcome::Pick(pick)), [lease]) =
                        (decision.outcome, decision.leases.as_slice())
                    else {
                        return Err(format!("expected single pick for {request_id}"));
                    };
                    let target = pick
                        .targets
                        .first()
                        .ok_or_else(|| format!("empty pick targets for {request_id}"))?;
                    return Ok((
                        frame.term,
                        IssuedLease {
                            lease: *lease,
                            request_id: request_id.as_bytes().to_vec(),
                            worker_id: target.id,
                            dp_rank: target.dp_rank,
                        },
                    ));
                }
                other => {
                    return Err(format!("expected Decision for {request_id}, got {other:?}"));
                }
            }
        }
    }

    async fn send_dispatched(&mut self, issued: &IssuedLease) -> Result<(), String> {
        let mut dispatched = proto::Dispatched::default();
        dispatched.lease_id = issued.lease.id;
        dispatched.target_index = 0;
        dispatched.side = issued.lease.side;
        dispatched.since_decision_micros = 0;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.session_tx
            .send(gateway_frame(
                seq,
                self.term,
                gateway_frame::Frame::Dispatched(dispatched),
            ))
            .await
            .map_err(|_| format!("{} Dispatched send failed", self.gateway_id))
    }

    async fn send_completed(&mut self, issued: &IssuedLease) -> Result<(), String> {
        let mut completed = proto::Completed::default();
        completed.lease_id = issued.lease.id;
        completed.side = issued.lease.side;
        completed.class = proto::completed::Class::Ok.into();
        let seq = self.next_seq;
        self.next_seq += 1;
        self.session_tx
            .send(gateway_frame(
                seq,
                self.term,
                gateway_frame::Frame::Completed(completed),
            ))
            .await
            .map_err(|_| format!("{} Completed send failed", self.gateway_id))
    }

    async fn drain_fenced_decisions(
        &mut self,
        old_term: u64,
        new_term: Option<u64>,
        expected: usize,
    ) -> Result<(usize, bool), String> {
        let mut fenced = 0;
        let deadline = time::Instant::now() + ROOM;
        while fenced < expected {
            let Some(next) = by_deadline(deadline, self.decide_rx.message()).await else {
                return Err(format!(
                    "timed out waiting for fenced Decide replies ({fenced}/{expected})"
                ));
            };
            match next {
                Ok(Some(answer)) => {
                    if check_resumed_decide_answer(&answer, old_term, new_term)? {
                        fenced += 1;
                    }
                }
                Ok(None) => return Ok((fenced, true)),
                Err(status)
                    if matches!(status.code(), Code::FailedPrecondition | Code::Aborted) =>
                {
                    return Ok((fenced, true));
                }
                Err(status) => {
                    return Err(format!("unexpected Decide status after SIGCONT: {status}"));
                }
            }
        }
        Ok((fenced, false))
    }

    async fn expect_session_ended(&mut self) -> Result<(), String> {
        expect_fenced_session_end(&mut self.session_rx).await
    }

    async fn drain_leases(
        &mut self,
        read_leases: impl AsyncFnMut() -> Result<Vec<proto::LeaseRow>, String>,
    ) -> Result<(), String> {
        drain_leases_on_live_session(&mut self.session_rx, read_leases).await
    }
}

fn promotion_after(log: &str, term: u64, paused: SystemTime) -> Option<(Duration, bool)> {
    let entry = log
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|entry| entry["fields"]["message"] == "leading" && entry["fields"]["term"] == term)?;
    let stamp = entry["timestamp"].as_str()?.parse::<Timestamp>().ok()?;
    let led = SystemTime::try_from(stamp).ok()?;
    let unsynced = entry["fields"]["took_unsynced"].as_bool()?;
    Some((led.duration_since(paused).ok()?, unsynced))
}

async fn snapshot_at(replica: &Replica, registered: &[u64]) -> Result<(), String> {
    let channel = Channel::from_shared(format!("http://{}", replica.gateway))
        .map_err(|error| error.to_string())?
        .connect_timeout(ROOM)
        .connect()
        .await
        .map_err(|error| error.to_string())?;
    let mut events = GrandCentralClient::new(channel)
        .watch_workers(stating(proto::WatchWorkersRequest::default(), OPERATOR)?)
        .await
        .map_err(|status| status.to_string())?
        .into_inner();
    let first = time::timeout(ROOM, events.message())
        .await
        .map_err(|_| "no snapshot event".to_owned())?
        .map_err(|status| status.to_string())?;
    let Some(Event::Snapshot(page)) = first.and_then(|event| event.event) else {
        return Err("watch did not open with Snapshot".to_owned());
    };
    let mut expected: HashSet<_> = registered.iter().copied().collect();
    if page.last
        && page.workers.len() == registered.len()
        && page
            .workers
            .iter()
            .all(|row| row.status() == proto::WorkerStatus::Ready && expected.remove(&row.id))
    {
        return Ok(());
    }
    Err(format!(
        "expected Ready worker IDs {registered:?}, got {page:?}"
    ))
}

async fn decisions(gateways: &[Gateway; 2]) -> [Decisions; 2] {
    let (left, right) = tokio::try_join!(gateways[0].decisions(), gateways[1].decisions())
        .expect("both gateways' metrics");
    [left, right]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paused_leader_fences_itself_past_renew_deadline_without_lease_access() {
    let case = async {
        let mut dir = tempfile::tempdir().expect("temp dir");
        dir.disable_cleanup(true);
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, spec_text()).expect("policy spec");

        let mut pair = PausedPair::start_leader_only(&spec)
            .await
            .expect("single leader starts");
        let workers = Fleet::start(WORKERS, HOLD, dir.path())
            .await
            .expect("mock workers");
        pair.register(&workers.urls())
            .await
            .expect("worker registrations");

        let old_term = pair.old_term();
        let mut probe = ProbeClient::connect(pair.leader_replica().gateway, PROBE_GATEWAY, 0, None)
            .await
            .expect("probe connects to leader");
        let (warm_term, warm) = probe
            .pick("probe-warm-0")
            .await
            .expect("pick before SIGSTOP");
        assert_eq!(warm_term, old_term);
        probe.send_dispatched(&warm).await.expect("dispatch");
        probe.send_completed(&warm).await.expect("complete");

        let paused = pair
            .pause_leader(async |_| Ok(()))
            .await
            .expect("SIGSTOP leader");
        let paused_start = *paused.signal.start();
        // Force read errors on wake so only the renew-deadline fence can reject stale-term asks.
        std::fs::write(pair.lease_path(), b"{").expect("corrupt lease file");
        let past_deadline = pair.election.renew_deadline + Duration::from_millis(150);
        if let Some(remaining) = past_deadline.checked_sub(paused_start.elapsed()) {
            time::sleep(remaining).await;
        }
        for n in 0..BUFFERED_PROBES {
            probe
                .send_decide(&format!("deadline-buffered-{n}"))
                .await
                .expect("buffer decide");
        }
        time::sleep(Duration::from_millis(50)).await;
        let resumed = paused.guard.resume().expect("SIGCONT leader");
        for n in 0..POST_RESUME_PROBES {
            let _ = probe.send_decide(&format!("deadline-post-{n}")).await;
        }
        let expected = BUFFERED_PROBES + POST_RESUME_PROBES;
        let (fenced_answers, stream_ended) = probe
            .drain_fenced_decisions(old_term, None, expected)
            .await
            .expect("resumed leader past renew deadline rejects all stale-term decisions");
        assert!(
            fenced_answers > 0 || stream_ended,
            "resumed leader must fence Decide requests past renew deadline"
        );
        probe
            .expect_session_ended()
            .await
            .expect("Session ends once renew deadline has passed");

        let old_leader = &mut pair.processes.replicas[0];
        let sampled = pair.record.sample(std::slice::from_mut(old_leader)).await;
        assert!(
            sampled.iter().all(|answer| !answer.info.is_leader),
            "fenced leader claimed leadership after SIGCONT: {sampled:?}"
        );
        assert_eq!(
            old_leader.hello("probe-after-deadline").await,
            Err("NotLeader".to_owned())
        );
        let mut control = PausedPair::control_at(old_leader.control)
            .await
            .expect("control client");
        let mut explain = proto::ExplainRequest::default();
        PROBE_GATEWAY.clone_into(&mut explain.gateway_id);
        explain.key = Some(Key::RequestId(b"probe-warm-0".to_vec()));
        let status = control
            .explain(stating(explain, OPERATOR).expect("explain request"))
            .await
            .expect_err("fenced leader must refuse Explain");
        assert_eq!(status.code(), Code::FailedPrecondition, "{status}");
        let _ = not_leader(&status);
        let saw_step_error = old_leader
            .logs(|r| {
                r.logged(
                    "an election step failed; the fence closes at the renew deadline unless a later step lands",
                )
            })
            .await;
        assert!(saw_step_error, "leader logged failed election step");
        writeln!(
            io::stdout().lock(),
            "LEADER_PAUSED_DEADLINE old_term={old_term} paused_ms={} fenced_answers={} step_err_ms={}",
            resumed.saturating_duration_since(paused_start).as_millis(),
            fenced_answers,
            resumed.elapsed().as_millis(),
        )
        .expect("stdout");
        dir.disable_cleanup(false);
    };
    time::timeout(CASE, case)
        .await
        .expect("renew-deadline fence case ends inside bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paused_leader_fences_itself_on_resume_while_standby_leads() {
    let run = |attempt| async move {
        let mut dir = tempfile::tempdir().expect("temp dir");
        dir.disable_cleanup(true);
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, spec_text()).expect("policy spec");

        let mut pair = PausedPair::start(&spec)
            .await
            .expect("controller pair starts");
        let workers = Fleet::start(WORKERS, HOLD, dir.path())
            .await
            .expect("mock workers");
        let ids = pair
            .register(&workers.urls())
            .await
            .expect("worker registrations");
        pair.caught_up(&ids).await.expect("standby caught up");

        let old_term = pair.old_term();
        let mut old_probe =
            ProbeClient::connect(pair.leader_replica().gateway, PROBE_GATEWAY, 0, None)
                .await
                .expect("probe connects to leader");
        assert_eq!(old_probe.term, old_term);
        let (pick_term, in_flight) = old_probe
            .pick("probe-warm-0")
            .await
            .expect("initial pick from leader");
        assert_eq!(pick_term, old_term);
        old_probe
            .send_dispatched(&in_flight)
            .await
            .expect("report dispatched");
        let wait_dispatched = Instant::now();
        loop {
            let rows = pair.leases_on(0).await.expect("leader lease snapshot");
            if rows.iter().any(|row| {
                row.lease
                    .as_ref()
                    .is_some_and(|l| l.id == in_flight.lease.id)
                    && row.dispatched
            }) {
                check_unique_leases(&rows).expect("unique leases before SIGSTOP");
                break;
            }
            assert!(
                wait_dispatched.elapsed() < ROOM,
                "leader recorded dispatched lease before SIGSTOP"
            );
            time::sleep(PACE).await;
        }

        let paused = pair
            .pause_leader(async |_| Ok(()))
            .await
            .expect("SIGSTOP leader");
        let takeover = pair
            .wait_for_standby_takeover(&paused)
            .await
            .expect("standby takes over");
        let (_, outcome) = check_takeover(
            pair.election,
            takeover.took_unsynced,
            paused.renewal_age,
            takeover.acquired_after..=takeover.led_after,
            attempt,
        )
        .expect("standby takeover within documented bounds");

        // Restore the in-flight lease on the new leader before resuming the old leader.
        let mut new_probe = ProbeClient::connect(
            pair.standby_address(),
            PROBE_GATEWAY,
            old_term,
            Some(&in_flight),
        )
        .await
        .expect("probe connects to new leader");
        assert_eq!(new_probe.term, takeover.term);
        assert_eq!(new_probe.leases_restored, 1);

        let restored = pair.leases_on(1).await.expect("new leader leases");
        check_unique_leases(&restored).expect("no double-booked lease after restore");
        assert_eq!(restored.len(), 1, "exactly the restored lease stands");
        assert_eq!(
            restored[0].lease.as_ref().map(|lease| lease.id),
            Some(in_flight.lease.id)
        );

        let mut issued_ids = HashSet::from([in_flight.lease.id]);
        for n in 0..4 {
            let (term, issued) = new_probe
                .pick(&format!("new-leader-{n}"))
                .await
                .expect("new leader decides");
            assert_eq!(term, takeover.term);
            assert!(
                issued_ids.insert(issued.lease.id),
                "duplicate lease id {} issued by new leader",
                issued.lease.id
            );
            new_probe.send_dispatched(&issued).await.expect("dispatch");
            new_probe.send_completed(&issued).await.expect("complete");
        }

        let fence = pair
            .resume_and_verify_fenced(paused, &takeover, &mut old_probe)
            .await
            .expect("resumed old leader fences itself with no stale-term decision");

        new_probe
            .send_completed(&in_flight)
            .await
            .expect("complete restored lease");
        new_probe
            .drain_leases(async || pair.leases_on(1).await)
            .await
            .expect("new leader drained all leases on live session");
        pair.check_final(takeover.term)
            .await
            .expect("final cluster state");

        writeln!(
            io::stdout().lock(),
            "LEADER_PAUSED_CTRL attempt={attempt} old_term={old_term} new_term={} \
             took_unsynced={} acquired_ms={} led_ms={} fenced_answers={} fenced_log_ms={}",
            takeover.term,
            takeover.took_unsynced,
            takeover.acquired_after.as_millis(),
            takeover.led_after.as_millis(),
            fence.fenced_answers,
            fence.fenced_log_after_resume.as_millis(),
        )
        .expect("stdout");
        dir.disable_cleanup(false);
        outcome
    };
    let case = async {
        let mut attempt = 1;
        while Box::pin(run(attempt)).await == Takeover::Retry {
            attempt += 1;
        }
    };
    time::timeout(CASE, case)
        .await
        .expect("controller pause case ends inside bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn a_synced_standby_takes_over_a_paused_leader_and_resumed_leader_fences_under_load() {
    let run = |attempt| async move {
        let mut dir = tempfile::tempdir().expect("temp dir");
        dir.disable_cleanup(true);
        writeln!(
            io::stdout().lock(),
            "LEADER_PAUSED attempt={attempt} logs={}",
            dir.path().display()
        )
        .expect("stdout");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, spec_text()).expect("policy spec");

        let mut pair = PausedPair::start(&spec)
            .await
            .expect("controller pair starts");
        let workers = Fleet::start(WORKERS, HOLD, dir.path())
            .await
            .expect("mock workers");
        let fleet = workers.urls();
        let ids = pair.register(&fleet).await.expect("worker registrations");
        pair.caught_up(&ids).await.expect("standby caught up");

        let start_gateway = async |n| {
            let log = dir.path().join(format!("gateway-{n}.log"));
            Gateway::start(pair.standby_address(), &fleet, &log)
                .await
                .expect("gateway starts")
        };
        let gateways = [start_gateway(0).await, start_gateway(1).await];
        let addresses = gateways.each_ref().map(Gateway::address);
        let load = Load::start(addresses, STEADY_RATE);

        let started = Instant::now();
        while !decisions(&gateways)
            .await
            .iter()
            .all(|decided| decided.by_controller() > 0)
        {
            assert!(started.elapsed() < ROOM, "leader decides for every gateway");
            time::sleep(PACE).await;
        }
        load.until_answered(STEADY_ANSWERS)
            .await
            .expect("steady warmup traffic");
        let before_check = decisions(&gateways).await;
        load.until_answered(STEADY_ANSWERS)
            .await
            .expect("steady traffic before SIGSTOP");

        let old_term = pair.old_term();
        let mut old_probe =
            ProbeClient::connect(pair.leader_replica().gateway, PROBE_GATEWAY, 0, None)
                .await
                .expect("probe connects to leader");
        let (warm_term, warm_lease) = old_probe
            .pick("probe-warm-0")
            .await
            .expect("probe pick before SIGSTOP");
        assert_eq!(warm_term, old_term);
        old_probe
            .send_dispatched(&warm_lease)
            .await
            .expect("probe dispatch");
        old_probe
            .send_completed(&warm_lease)
            .await
            .expect("probe complete");

        let active_check = async |_| {
            let now = decisions(&gateways).await;
            let both_advanced = before_check.into_iter().zip(now).all(|(old, cur)| {
                old.by_controller() > 0 && cur.by_controller() > old.by_controller()
            });
            if both_advanced {
                Ok(())
            } else {
                Err(format!(
                    "expected both gateways advancing under controller: {before_check:?} -> {now:?}"
                ))
            }
        };
        let paused = pair
            .pause_leader(active_check)
            .await
            .expect("SIGSTOP leader under steady load");
        let paused_start = *paused.signal.start();
        let stopped_at = *paused.signal.end();
        let paused_wall = paused.paused_wall;
        let renewal_age = paused.renewal_age;
        let signal = paused.signal.clone();

        let earliest = *leads_between(pair.election, false, renewal_age)
            .expect("lease live at SIGSTOP")
            .start();
        let before = decisions(&gateways).await;
        assert!(
            Instant::now() < paused_start + earliest,
            "baseline read preceded earliest takeover"
        );

        let takeover = pair
            .wait_for_standby_takeover(&paused)
            .await
            .expect("standby takes over");
        let outage = stopped_at..paused_start + takeover.acquired_after;
        let fence = pair
            .resume_and_verify_fenced(paused, &takeover, &mut old_probe)
            .await
            .expect("resumed old leader fences itself with no stale-term decision");

        let picked = pair
            .picks(ids)
            .await
            .expect("new leader serves Explain for fleet");
        let (first, outcomes) = workers
            .observe(
                paused_start..outage.end,
                paused_wall,
                addresses,
                local_pick,
                picked,
                load.stop_after(AFTER_ANSWERS),
            )
            .await
            .expect("new leader places requests for both gateways through drain");
        let ended = Instant::now();
        let totals = decisions(&gateways).await;
        let mut recovery = [0, 1].map(|n| Recovery::new(first[n], before[n], totals[n]));
        let failed = outcomes.failed();
        assert!(
            failed.is_empty(),
            "{} requests failed across leader pause/resume: {:?}",
            failed.len(),
            &failed[..failed.len().min(5)]
        );
        let routes = outcomes.routes();
        check_traffic(
            addresses,
            paused_start,
            outage.clone(),
            routes
                .values()
                .map(|(gateway, _, write)| (*gateway, write.clone())),
            &totals,
        )
        .expect("steady traffic reached both gateways before SIGSTOP and across the outage");
        let usage = workers
            .usage(routes, paused_start, paused_wall, outage, &mut recovery)
            .expect("every request matched one receipt and valid placement");
        assert!(
            usage.busy_through(signal),
            "at least one worker request spanned SIGSTOP"
        );
        let (peak_total, fleet_peak) = usage
            .peaks(started..ended, LIMIT)
            .expect("no worker exceeded controller concurrency limit across pause and resume");

        let (takeover_deadline, outcome) = check_takeover(
            pair.election,
            takeover.took_unsynced,
            renewal_age,
            takeover.acquired_after..=takeover.led_after,
            attempt,
        )
        .expect("standby takeover within documented bounds");

        // Gateways see NotLeader on SIGCONT, redial within REDIALS_WITHIN, and wake held asks.
        let resumed_after = fence.resumed.saturating_duration_since(paused_start);
        let answered_within = resumed_after.max(takeover_deadline) + REDIALS_WITHIN + ASK_PAUSE;
        for entry in first {
            let answered = entry.saturating_duration_since(paused_start);
            assert!(
                (takeover.acquired_after..=answered_within).contains(&answered),
                "first new-leader placement at {answered:?}, expected {:?}..={answered_within:?}",
                takeover.acquired_after
            );
        }
        let held = recovery.each_ref().map(|r| r.held(Replication::Copying));
        assert!(
            held.iter().all(|kept| *kept),
            "gateway placed a held request locally during pause: {recovery:?}"
        );
        for (controller, local) in recovery.each_ref().map(Recovery::after) {
            assert!(
                meets_recovery_limits(controller, local),
                "post-recovery placements: {controller} controller, {local} local"
            );
        }

        let remaining_leases = pair.leases_on(1).await.expect("leases after drain");
        check_unique_leases(&remaining_leases).expect("no duplicate leases after drain");
        pair.check_final(takeover.term)
            .await
            .expect("final cluster state");

        writeln!(
            io::stdout().lock(),
            "LEADER_PAUSED attempt={attempt} old_term={old_term} new_term={} \
             took_unsynced={} acquired_ms={} led_ms={} resumed_ms={} fenced_answers={} \
             fenced_log_ms={} answered_ms={:?} requests={} failed=0 peak={peak_total} \
             fleet_peak={fleet_peak} totals={totals:?}",
            takeover.term,
            takeover.took_unsynced,
            takeover.acquired_after.as_millis(),
            takeover.led_after.as_millis(),
            resumed_after.as_millis(),
            fence.fenced_answers,
            fence.fenced_log_after_resume.as_millis(),
            first.map(|at| at.saturating_duration_since(paused_start).as_millis()),
            outcomes.len(),
        )
        .expect("stdout");
        dir.disable_cleanup(false);
        outcome
    };
    let case = async {
        let mut attempt = 1;
        while Box::pin(run(attempt)).await == Takeover::Retry {
            attempt += 1;
        }
    };
    time::timeout(CASE, case)
        .await
        .expect("gateway pause case ends inside bound");
}

#[test]
fn process_state_reads_linux_proc_stat_even_with_parentheses_in_name() {
    for (line, expected) in [
        ("12 (smg-grand-centr) T 1 12 12", Some("T")),
        ("12 (a ) S b) T 1 12 12", Some("T")),
        ("12 (smg-grand-centr) S 1 12 12", Some("S")),
        ("malformed", None),
    ] {
        assert_eq!(process_state(line), expected, "{line}");
    }
}

#[test]
fn pause_takeover_bounds_hold_synced_and_unsynced_margins() {
    let lease = ElectionSettings::default();
    let ms = Duration::from_millis;
    assert_eq!(
        check_takeover(lease, false, ms(20), ms(3_100)..=ms(3_120), 1).ok(),
        Some((ms(4_000), Takeover::Confirmed))
    );
    assert!(check_takeover(lease, false, ms(20), ms(2_979)..=ms(3_010), 1).is_err());
    assert!(check_takeover(lease, false, ms(20), ms(3_900)..=ms(4_001), 1).is_err());
    assert_eq!(
        check_takeover(lease, true, ms(20), ms(5_200)..=ms(5_250), 1).ok(),
        Some((ms(6_000), Takeover::Retry))
    );
    assert!(check_takeover(lease, true, ms(20), ms(5_200)..=ms(5_250), SYNC_ATTEMPTS).is_err());
}

#[test]
fn stale_term_decision_is_rejected_while_not_leader_busy_is_accepted() {
    let mut credit_inner = proto::Credit::default();
    credit_inner.window = 8;
    let mut credit = proto::DecideAnswer::default();
    credit.term = 10;
    credit.answer = Some(decide_answer::Answer::Credit(credit_inner));
    assert_eq!(
        check_resumed_decide_answer(&credit, 10, Some(14)),
        Ok(false)
    );

    let mut busy_not_leader = proto::Busy::default();
    busy_not_leader.reason = busy::Reason::NotLeader.into();
    let mut not_leader_busy = proto::DecideAnswer::default();
    not_leader_busy.request_id = b"r1".to_vec();
    not_leader_busy.term = 10;
    not_leader_busy.answer = Some(decide_answer::Answer::Busy(busy_not_leader));
    assert_eq!(
        check_resumed_decide_answer(&not_leader_busy, 10, Some(14)),
        Ok(true)
    );

    let mut stale_pick = proto::DecideAnswer::default();
    stale_pick.request_id = b"r2".to_vec();
    stale_pick.term = 10;
    stale_pick.answer = Some(decide_answer::Answer::Decision(proto::Decision::default()));
    let err =
        check_resumed_decide_answer(&stale_pick, 10, Some(14)).expect_err("stale decision fails");
    assert!(err.contains("stale-term decision under term 10"), "{err}");
    let deadline_err =
        check_resumed_decide_answer(&stale_pick, 10, None).expect_err("stale decision fails");
    assert!(
        deadline_err.contains("renew_deadline elapsed"),
        "{deadline_err}"
    );

    let mut busy_queue = proto::Busy::default();
    busy_queue.reason = busy::Reason::QueueDepth.into();
    let mut other_busy = proto::DecideAnswer::default();
    other_busy.request_id = b"r3".to_vec();
    other_busy.term = 10;
    other_busy.answer = Some(decide_answer::Answer::Busy(busy_queue));
    assert!(check_resumed_decide_answer(&other_busy, 10, Some(14)).is_err());
}

#[test]
fn duplicate_lease_rows_are_rejected() {
    let row = |id: u64, req: &[u8]| {
        let mut lease = proto::Lease::default();
        lease.id = id;
        lease.side = proto::Side::Single.into();
        let mut built = proto::LeaseRow::default();
        built.lease = Some(lease);
        built.gateway_id = PROBE_GATEWAY.to_owned();
        built.request_id = req.to_vec();
        built
    };
    assert!(check_unique_leases(&[row(1, b"a"), row(2, b"b")]).is_ok());
    assert!(check_unique_leases(&[row(1, b"a"), row(1, b"b")]).is_err());
    assert!(check_unique_leases(&[row(1, b"a"), row(2, b"a")]).is_err());
}

#[tokio::test]
async fn pause_guard_resumes_a_stopped_child_on_drop() {
    let mut child = std::process::Command::new("sleep")
        .arg("60")
        .spawn()
        .expect("spawn sleep");
    let pid = child.id();
    let (guard, _) = PauseGuard::pause(pid).await.expect("SIGSTOP sleep");
    assert!(all_threads_stopped(pid).expect("stopped state"));
    drop(guard);
    let deadline = Instant::now() + STOP_WAIT;
    while all_threads_stopped(pid).expect("resumed state") {
        assert!(
            Instant::now() < deadline,
            "dropped PauseGuard did not resume child"
        );
        time::sleep(LEASE_LOOK).await;
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn try_lock_lease_retries_while_file_lease_lock_is_held() {
    let dir = tempfile::tempdir().expect("temp dir");
    let lease_path = dir.path().join("lease");
    assert!(
        try_lock_lease(&lease_path).is_err(),
        "missing FileLease lock file must error instead of creating an unused file"
    );

    let mut file_lease = FileLease::new(&lease_path);
    let mut record = LeaseRecord::default();
    "leader@127.0.0.1:1".clone_into(&mut record.holder);
    record.term = 1;
    record.acquired_at_micros = 10;
    record.renewed_at_micros = 10;
    record.duration_ms = 3_000;
    file_lease
        .write(None, &record)
        .expect("FileLease creates its lock file");

    let lock_path = lease_lock_path(&lease_path).expect("lock path");
    let held = OpenOptions::new()
        .write(true)
        .open(&lock_path)
        .expect("open FileLease lock");
    held.lock().expect("hold flock");
    assert!(
        try_lock_lease(&lease_path)
            .expect("nonblocking try_lock")
            .is_none(),
        "held lease lock must report busy"
    );
    drop(held);
    let acquired = try_lock_lease(&lease_path)
        .expect("nonblocking try_lock after release")
        .expect("lock available after drop");
    drop(acquired);
}

#[tokio::test(start_paused = true)]
async fn acquire_lock_by_retries_busy_lock_until_deadline() {
    let start = time::Instant::now();
    let mut tries = 0u32;
    let got = acquire_lock_by(start + Duration::from_millis(5), || {
        tries += 1;
        Ok((tries >= 4).then_some(tries))
    })
    .await
    .expect("no lock error");
    assert_eq!(got, Some(4));
    assert_eq!(time::Instant::now(), start + Duration::from_millis(3));

    let second = time::Instant::now();
    let mut busy_tries = 0u32;
    let timed_out = acquire_lock_by(second + Duration::from_millis(3), || {
        busy_tries += 1;
        Ok::<Option<()>, String>(None)
    })
    .await
    .expect("no lock error");
    assert_eq!(timed_out, None);
    assert_eq!(busy_tries, 4);
    assert_eq!(time::Instant::now(), second + Duration::from_millis(3));
}

#[tokio::test(start_paused = true)]
async fn bracket_wall_rejects_skew_past_one_microsecond_or_deadline() {
    for (delay_us, within_deadline, expected) in [
        (0, true, true),
        (1, true, true),
        (2, true, false),
        (1, false, false),
    ] {
        let base = time::Instant::now();
        let cap = if within_deadline {
            base + Duration::from_micros(10)
        } else {
            base
        };
        let sample = bracket_wall(cap, async {
            time::advance(Duration::from_micros(delay_us)).await;
            UNIX_EPOCH
        })
        .await;
        assert_eq!(
            sample.is_some(),
            expected,
            "delay={delay_us}us within_deadline={within_deadline}"
        );
        if let Some((at, _)) = sample {
            assert_eq!(at, base + Duration::from_micros(delay_us));
        }
    }
}

#[tokio::test(start_paused = true)]
async fn steady_traffic_check_requires_writes_on_both_gateways_through_the_outage() {
    let gateways = [1, 2].map(|port| SocketAddr::from(([127, 0, 0, 1], port)));
    let start = time::Instant::now().into_std();
    let paused = start + MAX_WRITE_GAP;
    let stopped = paused + PACE;
    let led = stopped + Duration::from_secs(3);
    let paced = |gateway: SocketAddr, window: Range<Instant>, count: u32| {
        let step = (window.end - window.start) / (count + 1);
        (1..=count).map(move |n| {
            let at = window.start + step * n;
            (gateway, at..=at)
        })
    };
    let selections = |count: u32| {
        Decisions::from_metrics(&format!(
            "smg_worker_selection_total{{policy=\"controller\"}} {count}"
        ))
        .expect("decisions")
    };
    for (before, during, expected) in [
        ([8, 8], [30, 30], true),
        ([4, 4], [15, 15], true),
        ([8, 8], [0, 30], false),
        ([8, 8], [30, 0], false),
        ([8, 8], [14, 30], false),
        ([0, 8], [30, 30], false),
        ([3, 8], [30, 30], false),
        ([8, 8], [3, 30], false),
    ] {
        let writes = [0, 1].into_iter().flat_map(|i| {
            paced(gateways[i], start..paused, before[i]).chain(paced(
                gateways[i],
                stopped..led,
                during[i],
            ))
        });
        let totals = [0, 1].map(|i| selections(before[i] + during[i]));
        let result = check_traffic(gateways, paused, stopped..led, writes, &totals);
        assert_eq!(
            result.is_ok(),
            expected,
            "before={before:?} during={during:?}: {result:?}"
        );
    }
    let gap_writes = [0, 1].into_iter().flat_map(|i| {
        let before = paced(gateways[i], start..paused, 8);
        let outage_writes: Vec<_> = if i == 0 {
            paced(gateways[0], stopped..stopped + Duration::from_secs(1), 20).collect()
        } else {
            paced(gateways[1], stopped..led, 30).collect()
        };
        before.chain(outage_writes)
    });
    let totals = [selections(28), selections(38)];
    let gap_err = check_traffic(gateways, paused, stopped..led, gap_writes, &totals)
        .expect_err("long silence during outage must fail");
    assert!(gap_err.contains("no completed write"), "{gap_err}");
    let mismatched_writes = [0, 1].into_iter().flat_map(|i| {
        paced(gateways[i], start..paused, 8).chain(paced(gateways[i], stopped..led, 30))
    });
    let mismatch_err = check_traffic(
        gateways,
        paused,
        stopped..led,
        mismatched_writes,
        &[selections(39), selections(38)],
    )
    .expect_err("mismatched selection count must fail");
    assert!(mismatch_err.contains("selections for"), "{mismatch_err}");
}

#[tokio::test(start_paused = true)]
async fn drain_leases_fails_if_session_closes_or_rejects_even_behind_a_frame() {
    let lease_row = || {
        let mut lease = proto::Lease::default();
        lease.id = 1;
        lease.side = proto::Side::Single.into();
        let mut row = proto::LeaseRow::default();
        row.lease = Some(lease);
        PROBE_GATEWAY.clone_into(&mut row.gateway_id);
        row.request_id = b"r1".to_vec();
        row
    };
    let (tx, rx) = mpsc::channel(4);
    tx.send(Ok(proto::ControllerFrame::default()))
        .await
        .expect("queue harmless frame");
    let mut stream = ReceiverStream::new(rx);
    let mut polls = 0usize;
    let ok = drain_leases_on_live_session(&mut stream, async || {
        polls += 1;
        Ok(if polls < 2 { vec![lease_row()] } else { vec![] })
    })
    .await;
    assert!(
        ok.is_ok(),
        "live session with harmless frame drains: {ok:?}"
    );
    drop(tx);

    for (label, still_held, close_sender, events, expected_err) in [
        (
            "rejected behind frame after empty",
            false,
            false,
            vec![
                Ok(proto::ControllerFrame::default()),
                Err(Status::invalid_argument("bad Completed")),
            ],
            "bad Completed",
        ),
        (
            "rejected while lease still held",
            true,
            false,
            vec![Err(Status::invalid_argument("bad Completed"))],
            "bad Completed",
        ),
        (
            "unexpected close",
            false,
            true,
            vec![],
            "closed unexpectedly",
        ),
        (
            "not leader",
            true,
            false,
            vec![Ok({
                let mut frame = proto::ControllerFrame::default();
                frame.frame = Some(controller_frame::Frame::NotLeader(
                    proto::NotLeader::default(),
                ));
                frame
            })],
            "received NotLeader",
        ),
        ("drain timeout", true, false, vec![], "did not drain leases"),
    ] {
        let (tx, rx) = mpsc::channel(4);
        for event in events {
            tx.send(event).await.expect("queue event");
        }
        let _keep_open = (!close_sender).then_some(tx);
        let mut stream = ReceiverStream::new(rx);
        let err = drain_leases_on_live_session(&mut stream, async || {
            Ok(if still_held {
                vec![lease_row()]
            } else {
                vec![]
            })
        })
        .await
        .expect_err("expected drain failure");
        assert!(
            err.contains(expected_err),
            "{label}: expected {expected_err:?}, got {err:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn fenced_session_end_requires_not_leader_before_aborted() {
    let not_leader_frame = || {
        let mut frame = proto::ControllerFrame::default();
        frame.frame = Some(controller_frame::Frame::NotLeader(
            proto::NotLeader::default(),
        ));
        frame
    };
    for (label, events, expected_err) in [
        (
            "not leader then aborted",
            vec![
                Ok(not_leader_frame()),
                Err(Status::aborted("no longer leads")),
            ],
            None,
        ),
        (
            "not leader then clean close",
            vec![Ok(not_leader_frame())],
            Some("without Aborted status"),
        ),
        (
            "bare aborted without not leader",
            vec![Err(Status::aborted("replaced"))],
            Some("aborted without NotLeader"),
        ),
        (
            "other frame then bare aborted",
            vec![
                Ok(proto::ControllerFrame::default()),
                Err(Status::aborted("replaced")),
            ],
            Some("aborted without NotLeader"),
        ),
        (
            "not leader then internal",
            vec![Ok(not_leader_frame()), Err(Status::internal("boom"))],
            Some("unexpected Session end"),
        ),
    ] {
        let (tx, rx) = mpsc::channel(4);
        for event in events {
            tx.send(event).await.expect("queue event");
        }
        drop(tx);
        let mut stream = ReceiverStream::new(rx);
        let result = expect_fenced_session_end(&mut stream).await;
        match expected_err {
            None => assert!(result.is_ok(), "{label}: {result:?}"),
            Some(substr) => {
                let err = result.expect_err("expected fenced session failure");
                assert!(
                    err.contains(substr),
                    "{label}: expected {substr:?}, got {err:?}"
                );
            }
        }
    }
}

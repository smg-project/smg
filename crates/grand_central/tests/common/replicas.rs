//! The replica and failover tests run real controllers and read bound ports from their logs.
//! Keep one [`Record`] across the run so [`Record::check`] covers changes of leader.

use std::{
    ffi::OsStr,
    io::{BufRead, BufReader, Write},
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::Path,
    process::{Child, Command, ExitStatus, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use prost::Message as _;
use smg_grand_central::service::{
    elector::ElectionSettings,
    proto::{
        controller_frame, gateway_frame, grand_central_client::GrandCentralClient, GatewayFrame,
        Hello, LeaderInfo, LeaderRequest, NotLeader,
    },
};
use tokio::sync::mpsc;
use tonic::{
    codegen::tokio_stream::wrappers::ReceiverStream, metadata::AsciiMetadataValue,
    transport::Channel, Request, Status,
};

const BIN: &str = env!("CARGO_BIN_EXE_smg-grand-central");

/// Wire layout of `google.rpc.Status` for decoding refusal details.
#[derive(Clone, PartialEq, prost::Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<prost_types::Any>,
}

/// A `NotLeader` refusal must repeat its code and message in `google.rpc.Status` and carry
/// exactly one detail under the `NotLeader` type URL.
pub fn not_leader(refused: &Status) -> NotLeader {
    let details = RpcStatus::decode(refused.details()).expect("a google.rpc.Status");
    assert_eq!(
        (details.code, details.message.as_str()),
        (refused.code() as i32, refused.message())
    );
    assert_eq!(details.details.len(), 1, "one detail: {details:?}");
    let detail = details.details.first().expect("one detail");
    assert_eq!(
        detail.type_url,
        "type.googleapis.com/smg.policy.v1.NotLeader"
    );
    NotLeader::decode(detail.value.as_slice()).expect("a NotLeader")
}

/// How long a start may take before its listeners are in its log.
const START: Duration = Duration::from_secs(30);

/// A killed replica refuses at once. A stopping one can answer until its listeners close.
const CALL: Duration = Duration::from_millis(500);

/// Room for a loaded host on top of a lease's own timing.
pub const ROOM: Duration = Duration::from_secs(30);

const PACE: Duration = Duration::from_millis(5);

/// Keep replicas on test addresses by removing ambient cluster and proxy settings.
const AMBIENT: [&str; 9] = [
    "KUBECONFIG",
    "KUBERNETES_SERVICE_HOST",
    "KUBERNETES_SERVICE_PORT",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
];

#[derive(Clone, Copy, Debug)]
pub enum Lease<'a> {
    File(&'a Path),
    /// Pass only this `kubeconfig` for the `Lease` object's API server and namespace.
    Object {
        name: &'a str,
        kubeconfig: &'a Path,
    },
    /// A standalone controller defaults to a process-local lease with no lease flags.
    Own,
}

/// Lease writes sync the file and directory. A sync past the renew deadline can cost the
/// leader its fence at both the default deadline and a fifth of it. Prefer `/dev/shm` to
/// keep disk latency out of election tests. With the temp directory fallback, sync time
/// counts toward the deadline. Dropping the result removes the directory.
pub fn lease_dir() -> tempfile::TempDir {
    tempfile::tempdir_in("/dev/shm")
        .or_else(|_| tempfile::tempdir())
        .expect("a temp dir")
}

/// Print the timings used for the measurement. `SMG_REPLICAS_TIMINGS_MS` overrides `default`
/// with duration, renew period and renew deadline in milliseconds, in that order.
pub fn timings(default: ElectionSettings, out: &mut impl Write) -> ElectionSettings {
    let settings = match std::env::var("SMG_REPLICAS_TIMINGS_MS") {
        Err(_) => default,
        Ok(given) => {
            let counts: Vec<u64> = given
                .split(',')
                .map(|part| part.trim().parse().expect("a count of milliseconds"))
                .collect();
            let [duration, renew_period, renew_deadline] =
                <[u64; 3]>::try_from(counts).expect("SMG_REPLICAS_TIMINGS_MS takes three counts");
            let mut timing = ElectionSettings::default();
            timing.duration = Duration::from_millis(duration);
            timing.renew_period = Duration::from_millis(renew_period);
            timing.renew_deadline = Duration::from_millis(renew_deadline);
            timing
        }
    };
    writeln!(
        out,
        "TIMINGS_MS duration={} renew_period={} renew_deadline={}",
        settings.duration.as_millis(),
        settings.renew_period.as_millis(),
        settings.renew_deadline.as_millis()
    )
    .expect("stdout");
    settings
}

/// UTC microseconds since midnight from an RFC 3339 timestamp ending in `Z`.
fn micros_of_day(stamp: &str) -> Option<u64> {
    let time = stamp.split_once('T')?.1.trim_end_matches('Z');
    let mut parts = time.splitn(3, ':');
    let hours: u64 = parts.next()?.parse().ok()?;
    let minutes: u64 = parts.next()?.parse().ok()?;
    let seconds = parts.next()?;
    let (seconds, fraction) = seconds.split_once('.').unwrap_or((seconds, "0"));
    let seconds: u64 = seconds.parse().ok()?;
    let micros: u64 = format!("{fraction:0<6}").get(..6)?.parse().ok()?;
    Some(((hours * 60 + minutes) * 60 + seconds) * 1_000_000 + micros)
}

pub struct Replica {
    pub id: String,
    advertised: Option<String>,
    child: Child,
    lines: Arc<Mutex<Vec<String>>>,
    reader: Option<thread::JoinHandle<()>>,
    pub gateway: SocketAddr,
    pub control: SocketAddr,
    pub replication: SocketAddr,
    pub admin: SocketAddr,
    client: Option<GrandCentralClient<Channel>>,
    /// Keep the generated spec source alive for the lifetime of the process.
    _spec: Option<tempfile::TempDir>,
    /// [`Record::agreed`] waits for this helper's shared-lease spec file to take effect.
    filed: bool,
}

const LOOPBACK: (IpAddr, u16) = (IpAddr::V4(Ipv4Addr::LOCALHOST), 0);

const PLAIN_SPEC: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

impl Replica {
    /// Wait for all four ephemeral loopback addresses in the log. The gateway address identifies
    /// the holder alongside `id` when no address is advertised. On stop, listeners stay open for
    /// `settle_secs`. Grace is five seconds or twice the settle window, whichever is longer,
    /// to meet the binary's minimum.
    pub fn start(
        id: &str,
        lease: Lease<'_>,
        settings: ElectionSettings,
        settle_secs: u64,
    ) -> Result<Self, String> {
        Self::start_as(id, None, lease, settings, settle_secs, &[], LOOPBACK)
    }

    /// Like [`Replica::start`], but `id` and the advertised `host:port` identify the holder.
    /// Reusing both counts as a restart even if the bound addresses change.
    pub fn start_at(
        id: &str,
        advertise: &str,
        lease: Lease<'_>,
        settings: ElectionSettings,
        settle_secs: u64,
    ) -> Result<Self, String> {
        Self::start_as(
            id,
            Some(advertise),
            lease,
            settings,
            settle_secs,
            &[],
            LOOPBACK,
        )
    }

    /// [`Replica::start`] with `flags` after its own on the command line.
    pub fn start_with(
        id: &str,
        lease: Lease<'_>,
        settings: ElectionSettings,
        settle_secs: u64,
        flags: &[&OsStr],
    ) -> Result<Self, String> {
        Self::start_as(id, None, lease, settings, settle_secs, flags, LOOPBACK)
    }

    /// Like [`Replica::start_with`] with no settle delay. Bind all listeners on `place.0`
    /// and replication on `place.1` (zero selects a port). A standby dials the leader's host
    /// at its own replication port, so use distinct IPs and the same replication port.
    pub fn start_on(
        id: &str,
        place: (IpAddr, u16),
        lease: Lease<'_>,
        settings: ElectionSettings,
        flags: &[&OsStr],
    ) -> Result<Self, String> {
        Self::start_as(id, None, lease, settings, 0, flags, place)
    }

    fn start_as(
        id: &str,
        advertise: Option<&str>,
        lease: Lease<'_>,
        settings: ElectionSettings,
        settle_secs: u64,
        flags: &[&OsStr],
        (ip, replication): (IpAddr, u16),
    ) -> Result<Self, String> {
        let at = |port: u16| SocketAddr::new(ip, port).to_string();
        let millis = |duration: Duration| duration.as_millis().to_string();
        let grace_secs = (2 * settle_secs).max(5);
        let mut command = Command::new(BIN);
        for variable in AMBIENT {
            command.env_remove(variable);
        }
        let alone = matches!(lease, Lease::Own);
        match lease {
            Lease::File(path) => {
                command.arg("--lease-file").arg(path);
            }
            Lease::Object { name, kubeconfig } => {
                command
                    .args(["--lease-name", name])
                    .env("KUBECONFIG", kubeconfig);
            }
            Lease::Own => {}
        }
        if let Some(address) = advertise {
            command.args(["--advertise-address", address]);
        }
        // A spec source is required. Default to an empty store when alone. A shared lease
        // rules out a store, so supply a file with one plain profile there.
        let named = flags.iter().any(|flag| {
            ["--spec-file", "--spec-store"]
                .map(OsStr::new)
                .contains(flag)
        });
        let spec = if named {
            None
        } else {
            let dir =
                tempfile::tempdir().map_err(|error| format!("{id}: a spec directory: {error}"))?;
            if alone {
                command.arg("--spec-store").arg(dir.path());
            } else {
                let file = dir.path().join("policy.yaml");
                std::fs::write(&file, PLAIN_SPEC)
                    .map_err(|error| format!("{id}: a spec file: {error}"))?;
                command.arg("--spec-file").arg(file);
            }
            Some(dir)
        };
        command
            .args(["--controller-id", id])
            .args(["--gateway-listen", &at(0)])
            .args(["--control-listen", &at(0)])
            .args(["--replication-listen", &at(replication)])
            .args(["--admin-listen", &at(0)])
            .args(["--lease-duration-ms", &millis(settings.duration)])
            .args(["--lease-renew-period-ms", &millis(settings.renew_period)])
            .args([
                "--lease-renew-deadline-ms",
                &millis(settings.renew_deadline),
            ])
            .args(["--shutdown-settle-secs", &settle_secs.to_string()])
            .args(["--shutdown-grace-period-secs", &grace_secs.to_string()])
            .args(["--runtime-worker-threads", "2"])
            // Sessions need a principal even though these replicas have no certificates.
            .args(["--identity-as-told", "gateway"])
            .args(["--log-level", "info", "--log-json"])
            .args(flags)
            .env_remove("RUST_LOG")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = command
            .spawn()
            .map_err(|error| format!("start {id}: {error}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("{id}: no stdout pipe"))?;
        let lines = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&lines);
        let reader = thread::Builder::new()
            .name(format!("log-{id}"))
            .spawn(move || {
                for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                    sink.lock().push(line);
                }
            })
            .map_err(|error| format!("{id}: the log reader: {error}"))?;

        let mut replica = Self {
            id: id.to_owned(),
            advertised: advertise.map(str::to_owned),
            child,
            lines,
            reader: Some(reader),
            gateway: unbound(),
            control: unbound(),
            replication: unbound(),
            admin: unbound(),
            client: None,
            filed: spec.is_some() && !alone,
            _spec: spec,
        };
        let started = Instant::now();
        loop {
            let bound = replica.bound();
            if let [Some(gateway), Some(control), Some(replication), Some(admin)] = bound {
                replica.gateway = gateway;
                replica.control = control;
                replica.replication = replication;
                replica.admin = admin;
                return Ok(replica);
            }
            if let Ok(Some(status)) = replica.child.try_wait() {
                return Err(format!(
                    "{id} exited at its start ({status}): {}",
                    replica.log()
                ));
            }
            if started.elapsed() > START {
                return Err(format!(
                    "{id} bound nothing in {START:?}: {}",
                    replica.log()
                ));
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn bound(&self) -> [Option<SocketAddr>; 4] {
        let mut bound = [None; 4];
        for line in self.lines.lock().iter() {
            let Ok(entry) = serde_json::from_str::<serde_json::Value>(line) else {
                continue;
            };
            let fields = &entry["fields"];
            let addr = fields["addr"].as_str().and_then(|addr| addr.parse().ok());
            let slot = match (fields["message"].as_str(), fields["listener"].as_str()) {
                (Some("listener bound"), Some("gateway")) => 0,
                (Some("listener bound"), Some("control")) => 1,
                (Some("listener bound"), Some("replication")) => 2,
                (Some("admin listener bound"), _) => 3,
                _ => continue,
            };
            bound[slot] = addr;
        }
        bound
    }

    pub fn identity(&self) -> String {
        match &self.advertised {
            Some(address) => format!("{}@{address}", self.id),
            None => format!("{}@{}", self.id, self.gateway),
        }
    }

    pub fn log(&self) -> String {
        self.lines.lock().join("\n")
    }

    /// Terms in log order. Only a step ending inside the fence logs a take. A stall past
    /// the renew deadline prevents that step from logging one.
    pub fn takes(&self) -> Vec<u64> {
        self.terms_of("leading")
    }

    /// Lost terms in log order. After a stall past the lease duration, the next step
    /// can find the lease under another name.
    pub fn losses(&self) -> Vec<u64> {
        self.terms_of("the lease moved; the fence is closed")
    }

    fn terms_of(&self, message: &str) -> Vec<u64> {
        self.lines
            .lock()
            .iter()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|entry| entry["fields"]["message"] == message)
            .filter_map(|entry| entry["fields"]["term"].as_u64())
            .collect()
    }

    pub fn logged(&self, message: &str) -> bool {
        self.lines
            .lock()
            .iter()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .any(|entry| entry["fields"]["message"] == message)
    }

    /// A logged loss after the last take leaves no lease to release on stop.
    pub fn lost_its_lease(&self) -> bool {
        let lines = self.lines.lock();
        let last = |message: &str| {
            lines.iter().rposition(|line| {
                serde_json::from_str::<serde_json::Value>(line)
                    .is_ok_and(|entry| entry["fields"]["message"] == message)
            })
        };
        last("the lease moved; the fence is closed") > last("leading")
    }

    /// First matching line's UTC time of day in microseconds, by this replica's clock.
    pub fn logged_at_micros(&self, message: &str) -> Option<u64> {
        self.lines
            .lock()
            .iter()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .find(|entry| entry["fields"]["message"] == message)
            .and_then(|entry| entry["timestamp"].as_str().and_then(micros_of_day))
    }

    /// Wait up to [`ROOM`] for `met` on a live replica. The pipe and reader thread can lag
    /// the action. After [`Replica::exited`] succeeds the log is complete.
    pub async fn logs(&self, met: impl Fn(&Self) -> bool) -> bool {
        let started = Instant::now();
        while !met(self) {
            if started.elapsed() > ROOM {
                return false;
            }
            tokio::time::sleep(PACE).await;
        }
        true
    }

    /// Connection and `Leader` call each have a timeout. Failure of either yields `None`.
    pub async fn leader(&mut self) -> Option<LeaderInfo> {
        if self.client.is_none() {
            let endpoint = Channel::from_shared(format!("http://{}", self.gateway))
                .ok()?
                .connect_timeout(CALL);
            self.client = Some(GrandCentralClient::new(
                tokio::time::timeout(CALL, endpoint.connect())
                    .await
                    .ok()?
                    .ok()?,
            ));
        }
        let client = self.client.as_mut()?;
        match tokio::time::timeout(CALL, client.leader(LeaderRequest::default())).await {
            Ok(Ok(answer)) => Some(answer.into_inner()),
            _ => {
                // A broken channel is dialed again at the next call.
                self.client = None;
                None
            }
        }
    }

    /// Open a fresh gateway session with term floor zero. Return the `Welcome` term or
    /// describe the failure or other response.
    pub async fn hello(&self, gateway: &str) -> Result<u64, String> {
        self.hello_under(gateway, 0).await
    }

    /// The same with the gateway's term floor on the frame.
    pub async fn hello_under(&self, gateway: &str, term_floor: u64) -> Result<u64, String> {
        let endpoint = Channel::from_shared(format!("http://{}", self.gateway))
            .map_err(|error| error.to_string())?
            .connect_timeout(CALL);
        let channel = tokio::time::timeout(CALL, endpoint.connect())
            .await
            .map_err(|_| "no connection".to_owned())?
            .map_err(|_| "no connection".to_owned())?;
        let (frames, sent) = mpsc::channel(1);
        let mut request = Request::new(ReceiverStream::new(sent));
        let name = AsciiMetadataValue::try_from(gateway).map_err(|error| error.to_string())?;
        request.metadata_mut().insert("x-smg-principal", name);
        let mut answers =
            tokio::time::timeout(CALL, GrandCentralClient::new(channel).session(request))
                .await
                .map_err(|_| "no answer".to_owned())?
                .map_err(|status| format!("{:?}", status.code()))?
                .into_inner();
        let mut hello = Hello::default();
        hello.gateway_id = gateway.to_owned();
        hello.protocol_min = 2;
        hello.protocol_max = 2;
        frames
            .send({
                let mut built = GatewayFrame::default();
                built.seq = 0;
                built.term_floor = term_floor;
                built.frame = Some(gateway_frame::Frame::Hello(hello));
                built
            })
            .await
            .map_err(|_| "the stream closed".to_owned())?;
        let answer = tokio::time::timeout(CALL, answers.message())
            .await
            .map_err(|_| "no answer".to_owned())?
            .map_err(|status| format!("{:?}", status.code()))?
            .ok_or_else(|| "the stream's end".to_owned())?;
        match answer.frame {
            Some(controller_frame::Frame::Welcome(_)) => Ok(answer.term),
            Some(controller_frame::Frame::NotLeader(_)) => Err("NotLeader".to_owned()),
            _ => Err("another frame".to_owned()),
        }
    }

    /// SIGKILL: the process is gone with its lease unreleased.
    pub fn kill(&mut self) -> Result<(), String> {
        self.child
            .kill()
            .map_err(|error| format!("kill {}: {error}", self.id))
    }

    /// SIGTERM, the way an orchestrator stops a pod.
    pub fn terminate(&self) -> Result<(), String> {
        let status = Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()
            .map_err(|error| format!("signal {}: {error}", self.id))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!("kill -TERM {}: {status}", self.id))
        }
    }

    /// Process exit and log drain share one [`ROOM`] deadline. On timeout, try to kill a
    /// still-running child and report which wait expired. Success includes the final log lines.
    pub fn exited(&mut self) -> Result<ExitStatus, String> {
        let waited = Instant::now();
        let status = loop {
            let exited = self
                .child
                .try_wait()
                .map_err(|error| format!("wait {}: {error}", self.id))?;
            if let Some(status) = exited {
                break status;
            }
            if waited.elapsed() >= ROOM {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return Err(format!("{} did not exit in {ROOM:?}", self.id));
            }
            thread::sleep(PACE);
        };
        if let Some(reader) = self.reader.take() {
            while !reader.is_finished() {
                if waited.elapsed() >= ROOM {
                    return Err(format!(
                        "{}: its log did not end in {ROOM:?} of its exit's wait",
                        self.id
                    ));
                }
                thread::sleep(PACE);
            }
            reader
                .join()
                .map_err(|_| format!("{}: the log reader panicked", self.id))?;
        }
        Ok(status)
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Sum readable per-thread CPU times in nanoseconds from `/proc`, or zero if none.
    pub fn cpu_nanos(&self) -> u64 {
        let tasks = format!("/proc/{}/task", self.child.id());
        let Ok(entries) = std::fs::read_dir(tasks) else {
            return 0;
        };
        entries
            .filter_map(Result::ok)
            .filter_map(|task| std::fs::read_to_string(task.path().join("schedstat")).ok())
            .filter_map(|stat| {
                stat.split(' ')
                    .next()
                    .and_then(|ran| ran.parse::<u64>().ok())
            })
            .sum()
    }

    /// Resident size in KiB, or zero if `/proc` has no answer.
    pub fn rss_kib(&self) -> u64 {
        std::fs::read_to_string(format!("/proc/{}/status", self.child.id()))
            .ok()
            .and_then(|status| {
                status.lines().find_map(|line| {
                    line.strip_prefix("VmRSS:")
                        .and_then(|rest| rest.trim().split(' ').next())
                        .and_then(|kib| kib.parse().ok())
                })
            })
            .unwrap_or(0)
    }
}

impl Drop for Replica {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn unbound() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 0))
}

#[derive(Clone, Debug)]
pub struct Answer {
    pub replica: String,
    pub sent: Instant,
    pub returned: Instant,
    pub info: LeaderInfo,
}

/// Every answer of a run, in the order the calls returned.
#[derive(Default)]
pub struct Record {
    answers: Vec<Answer>,
}

impl Record {
    /// Skip unanswered calls. [`Record::check`] needs each call's own send and return times.
    pub async fn sample(&mut self, replicas: &mut [Replica]) -> Vec<Answer> {
        let mut answers = Vec::with_capacity(replicas.len());
        for replica in replicas.iter_mut() {
            let sent = Instant::now();
            if let Some(info) = replica.leader().await {
                answers.push(Answer {
                    replica: replica.id.clone(),
                    sent,
                    returned: Instant::now(),
                    info,
                });
            }
        }
        self.answers.extend(answers.iter().cloned());
        answers
    }

    /// Return the leader's index and term once all replicas agree on one leader, address and term.
    /// A leader given a file by this helper can start leading before it applies the spec. Wait
    /// for its application log line because it cannot decide requests until then.
    pub async fn agreed(&mut self, replicas: &mut [Replica]) -> Result<(usize, u64), String> {
        let started = Instant::now();
        loop {
            let answers = self.sample(replicas).await;
            let leaders: Vec<&Answer> = answers.iter().filter(|a| a.info.is_leader).collect();
            if let ([leader], true) = (&leaders[..], answers.len() == replicas.len()) {
                let named = answers.iter().all(|answer| {
                    answer.info.controller_id == leader.info.controller_id
                        && answer.info.address == leader.info.address
                        && answer.info.term == leader.info.term
                });
                let place = replicas.iter().position(|r| r.id == leader.replica);
                if let (true, Some(place)) = (named, place) {
                    let leads = &replicas[place];
                    if !leads.filed || leads.logged("policy spec applied") {
                        return Ok((place, leader.info.term));
                    }
                }
            }
            if started.elapsed() > ROOM {
                return Err(format!(
                    "the replicas did not agree on a leader in {ROOM:?}: {answers:?}"
                ));
            }
            tokio::time::sleep(PACE).await;
        }
    }

    pub async fn promoted(
        &mut self,
        replicas: &mut [Replica],
        term: u64,
        within: Duration,
    ) -> Result<Answer, String> {
        let started = Instant::now();
        loop {
            let answers = self.sample(replicas).await;
            if let Some(answer) = answers
                .into_iter()
                .find(|answer| answer.info.is_leader && answer.info.term > term)
            {
                return Ok(answer);
            }
            if started.elapsed() > within {
                return Err(format!("no replica led above term {term} in {within:?}"));
            }
            tokio::time::sleep(PACE).await;
        }
    }

    pub fn len(&self) -> usize {
        self.answers.len()
    }

    /// Report the first violation among recorded replies. Two replicas must never answer as
    /// leader in the same term. A call sent after a leader's reply must not claim leadership
    /// in a lower term, which would imply two open fences. Each replica's terms must also
    /// never decrease, including in follower replies.
    pub fn check(&self) -> Result<(), String> {
        let leaders: Vec<&Answer> = self
            .answers
            .iter()
            .filter(|answer| answer.info.is_leader)
            .collect();
        for later in &leaders {
            for earlier in &leaders {
                if earlier.info.term > later.info.term && later.sent > earlier.returned {
                    return Err(format!(
                        "{} answered as the leader under term {} to a call sent after {} had answered as the leader under term {}",
                        later.replica, later.info.term, earlier.replica, earlier.info.term
                    ));
                }
                if earlier.info.term == later.info.term && earlier.replica != later.replica {
                    return Err(format!(
                        "{} and {} both answered as the leader under term {}",
                        earlier.replica, later.replica, later.info.term
                    ));
                }
            }
        }
        let mut last: Vec<(&str, u64)> = Vec::new();
        for answer in &self.answers {
            match last
                .iter_mut()
                .find(|(replica, _)| *replica == answer.replica)
            {
                Some((replica, term)) => {
                    if answer.info.term < *term {
                        return Err(format!(
                            "{replica} answered term {} after term {term}",
                            answer.info.term
                        ));
                    }
                    *term = answer.info.term;
                }
                None => last.push((&answer.replica, answer.info.term)),
            }
        }
        Ok(())
    }
}

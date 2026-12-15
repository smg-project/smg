//! Replication tests use the generated client and the controller's own server in one process.
//! Standbys recover on `Replicate`. The operator's `GetSnapshot` carries no log position.
#![expect(
    clippy::expect_used,
    reason = "the case's helpers run inside the test; a failure there is the test's failure"
)]

#[expect(
    dead_code,
    reason = "this binary dials loopback; the other helpers are the listeners' tests'"
)]
#[path = "../common/net.rs"]
mod net;
#[path = "../common/pair.rs"]
mod pair;

use std::{
    collections::BTreeMap,
    future::Future,
    io::ErrorKind,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use net::loopback;
use prost::Message as _;
use smg_grand_central::{
    engine::WorkerId,
    service::{
        controller::{Config, Controller, Error, LeasePlace, Listener, Scope, State},
        elector::{ElectionSettings, Elector, FileLease, TickOutcome},
        proto::{
            self, grand_central_client::GrandCentralClient, replica_frame::Frame,
            replication_event::Event as Sent, worker_event::Event,
        },
    },
    store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts, WorkerStatus},
    worker_host::{HealthAdapter, Members, Objects, SoleLead},
};
use smg_worker::health::port::{HealthSink, ProbeAnswer};
use tokio::sync::{mpsc, oneshot};
use tonic::{
    codegen::tokio_stream::wrappers::ReceiverStream, metadata::AsciiMetadataValue,
    transport::Channel, Code, Request, Status, Streaming,
};

#[path = "replication_cases/measurement.rs"]
mod measurement;
#[path = "replication_cases/recovery.rs"]
mod recovery;
#[path = "replication_cases/replica.rs"]
mod replica;
#[path = "replication_cases/stream.rs"]
mod stream;

/// Long timings help the leader keep its lease on a busy host. After stepping down
/// on a shared lease it waits a lease duration before taking again. Check refusals
/// within that interval.
fn settings() -> ElectionSettings {
    let mut settings = ElectionSettings::default();
    settings.duration = Duration::from_secs(60);
    settings.renew_period = Duration::from_millis(500);
    settings.renew_deadline = Duration::from_secs(40);
    settings
}

fn listener(name: &str, scopes: &[Scope]) -> Listener {
    Listener::of(name.to_owned(), loopback(), scopes.to_vec(), None)
}

struct Leader {
    replication: SocketAddr,
    control: SocketAddr,
    gateway: SocketAddr,
    store: Arc<MemoryStore>,
    workers: Arc<Objects<Members>>,
}

/// Draw from `pair::ports`. A standby may outlive its leader, so when given
/// its address, check it with `pair::free` while holding the leader's bind.
async fn bind_drawn(
    ip: IpAddr,
    standby: Option<IpAddr>,
    config: impl Fn(u16) -> Config,
) -> Controller {
    let mut bound = None;
    for drawn in pair::ports(ip) {
        match Controller::bind(config(drawn)).await {
            Err(Error::Bind { source, .. }) if source.kind() == ErrorKind::AddrInUse => {}
            Ok(_) if standby.is_some_and(|ip| !pair::free(ip, drawn).expect("the look's bind")) => {
            }
            other => {
                bound = Some(other.expect("bind"));
                break;
            }
        }
    }
    bound.expect("a free port among the pairs' own")
}

/// Run the case only after the controller leads.
async fn with_leader<Run>(place: LeasePlace, case: impl FnOnce(Leader) -> Run)
where
    Run: Future<Output = ()>,
{
    // A replica on a shared lease must name its replication port to follow.
    let config = |port| {
        let mut configuration = Config::of(
            "replication-0".to_owned(),
            vec![
                listener("gateway", &[Scope::Gateway]),
                listener("control", &[Scope::Control]),
                {
                    let mut listening = listener("replication", &[Scope::Replication]);
                    listening.addr = SocketAddr::new(LEADER, port);
                    listening
                },
            ],
            loopback(),
        );
        configuration.shutdown_settle = Duration::from_millis(50);
        configuration.shutdown_grace = Duration::from_secs(5);
        configuration.decide_shards = 2;
        configuration.election.lease = place.clone();
        configuration.election.settings = settings();
        configuration.election.advertise = None;
        configuration
    };
    let mut controller = bind_drawn(LEADER, None, config).await;
    for name in ["gateway", "control", "replication"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let addresses = controller.addresses();
    let of = |scope| addresses.of(scope).expect("every scope is mounted");
    let leader = Leader {
        replication: of(Scope::Replication),
        control: of(Scope::Control),
        gateway: of(Scope::Gateway),
        store: controller.store(),
        workers: controller.workers(),
    };
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let run = async {
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(30), readiness.wait_for(State::Leader)).await,
            Ok(Some(State::Leader)),
            "the lone replica leads within 30 s"
        );
        case(leader).await;
        stop.send(()).expect("the serve still runs");
    };
    // Box the join so the controller's serve future doesn't enlarge each case's future.
    let (served, ()) = Box::pin(tokio::time::timeout(Duration::from_secs(120), async {
        tokio::join!(serve, run)
    }))
    .await
    .expect("the case and the drain end within 120 s");
    served.expect("a clean drain");
}

/// Seed the shared file once with a release so the test replica can lead at acquisition.
/// On a missing file the fence waits a renew deadline. Releasing during that wait
/// passes it on, so the initial holder must lead before releasing.
fn shared(dir: &tempfile::TempDir) -> LeasePlace {
    let path = dir.path().join("lease");
    if !path.exists() {
        let lease = Box::new(FileLease::new(&path));
        let mut before = Elector::new(lease, "replication-9@127.0.0.1:9", settings())
            .expect("the settings are in order");
        let took = before.tick(Instant::now());
        assert!(matches!(took, Ok(TickOutcome::Acquired { .. })), "{took:?}");
        let led = Instant::now() + settings().renew_deadline;
        let renewed = before.tick(led);
        assert!(
            matches!(renewed, Ok(TickOutcome::Renewed { .. })),
            "{renewed:?}"
        );
        assert!(before.fence().leader_term(led).is_some(), "{led:?}");
        assert!(before.release().expect("the release's write"));
    }
    LeasePlace::File(path)
}

async fn client(addr: SocketAddr) -> GrandCentralClient<Channel> {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    GrandCentralClient::new(channel)
}

/// Bound the wait for stream termination even on a loaded host.
const STANDING: Duration = Duration::from_secs(120);

/// The standby every case is: the name its calls state and its hello's id.
const STANDBY: &str = "replication-1";

fn stated<T>(message: T) -> Request<T> {
    let mut request = Request::new(message);
    request
        .metadata_mut()
        .insert("x-smg-principal", AsciiMetadataValue::from_static(STANDBY));
    request
}

struct Standby {
    frames: mpsc::Sender<proto::ReplicaFrame>,
    batches: Streaming<proto::ReplicationBatch>,
    /// The bytes of each part of the last snapshot read.
    parts: Vec<usize>,
}

fn place(seq: u64, term: u64) -> proto::ReplicaHello {
    let mut replica_hello = proto::ReplicaHello::default();
    STANDBY.clone_into(&mut replica_hello.replica_id);
    replica_hello.last_applied_seq = seq;
    replica_hello.term_seen = term;
    replica_hello.max_backlog = 0;
    replica_hello.last_applied_term = term;
    replica_hello
}

async fn replicate(addr: SocketAddr, hello: proto::ReplicaHello) -> Result<Standby, Status> {
    let (frames, sent) = mpsc::channel(16);
    frames
        .send({
            let mut replica_frame = proto::ReplicaFrame::default();
            replica_frame.frame = Some(Frame::Hello(hello));
            replica_frame
        })
        .await
        .expect("the stream's own channel");
    let batches = client(addr)
        .await
        .replicate(stated(ReceiverStream::new(sent)))
        .await?
        .into_inner();
    Ok(Standby {
        frames,
        batches,
        parts: Vec::new(),
    })
}

impl Standby {
    async fn next(&mut self) -> Result<Option<proto::ReplicationBatch>, Status> {
        tokio::time::timeout(Duration::from_secs(20), self.batches.message())
            .await
            .expect("the leader answers within 20 s")
    }

    async fn frame(&mut self) -> proto::ReplicationBatch {
        self.next()
            .await
            .expect("a batch, not a status")
            .expect("a batch, not the stream's end")
    }

    /// Expect events or a resync notice within five frames, skipping heartbeats.
    /// Snapshot parts require a prior notice. Use `Standby::snapshot` for a full read.
    async fn batch(&mut self) -> proto::ReplicationBatch {
        let mut found = None;
        for _ in 0..5 {
            let batch = self.frame().await;
            assert!(batch.snapshot.is_none(), "a part no word announced");
            if batch.resync_required || !batch.events.is_empty() {
                found = Some(batch);
                break;
            }
        }
        found.expect("a batch within five heartbeats")
    }

    /// Expect a heartbeat within 64 frames. As in `batch`, snapshot parts are unexpected.
    async fn beat(&mut self) -> proto::ReplicationBatch {
        let mut found = None;
        for _ in 0..64 {
            let batch = self.frame().await;
            assert!(batch.snapshot.is_none(), "a part no word announced");
            if !batch.resync_required && batch.events.is_empty() {
                found = Some(batch);
                break;
            }
        }
        found.expect("a heartbeat within 64 batches")
    }

    /// A slow host may delay the leader's lease or log check across many heartbeats.
    /// Drain pending batches, failing on a batch at or past `STANDING` or the 4,096th
    /// batch. A clean end returns `None`.
    async fn ended(&mut self) -> Option<Code> {
        let started = Instant::now();
        let mut end = None;
        for _ in 0..4_096 {
            match self.next().await {
                Ok(Some(_)) if started.elapsed() < STANDING => {}
                Ok(Some(_)) => break,
                Ok(None) => {
                    end = Some(None);
                    break;
                }
                Err(status) => {
                    end = Some(Some(status.code()));
                    break;
                }
            }
        }
        end.expect("the stream's end within two minutes")
    }

    /// Return events through `seq` in order, discarding any later events in the last batch.
    async fn until(&mut self, seq: u64) -> Vec<proto::ReplicationEvent> {
        let mut events = Vec::new();
        let mut next = None;
        loop {
            let batch = self.batch().await;
            assert!(!batch.resync_required, "a batch of events");
            assert_eq!(
                next.unwrap_or(batch.first_seq),
                batch.first_seq,
                "a batch starts where the last ended"
            );
            let last = batch.first_seq + batch.events.len() as u64 - 1;
            next = Some(last + 1);
            events.extend(batch.events);
            if last >= seq {
                let past = usize::try_from(last - seq).expect("a batch's length");
                events.truncate(events.len() - past);
                return events;
            }
        }
    }

    /// For a position outside the log, expect a resync notice then a snapshot on this stream.
    async fn restored(&mut self) -> Result<proto::Snapshot, Status> {
        let word = self.batch().await;
        assert!(word.resync_required, "the word to re-sync");
        assert!(word.events.is_empty() && word.snapshot.is_none());
        assert_eq!((word.first_seq, word.term), (0, 0));
        self.snapshot().await
    }

    /// All parts must agree on position and epoch. Collect any load rows the parts
    /// carry. The log continues on this stream from the snapshot position.
    async fn snapshot(&mut self) -> Result<proto::Snapshot, Status> {
        let mut whole = proto::Snapshot::default();
        self.parts.clear();
        loop {
            let batch = self.next().await?.expect("a part, not the stream's end");
            let bytes = batch.encoded_len();
            assert!(batch.events.is_empty() && !batch.resync_required);
            let part = batch.snapshot.expect("a part of the snapshot");
            assert_eq!(part.part as usize, self.parts.len(), "the parts in order");
            let at = (batch.first_seq - 1, batch.term, part.membership_epoch);
            if self.parts.is_empty() {
                whole.replication_seq = at.0;
                whole.replication_term = at.1;
                whole.membership_epoch = at.2;
            }
            let said = (
                whole.replication_seq,
                whole.replication_term,
                whole.membership_epoch,
            );
            assert_eq!(said, at, "every part at the snapshot's place");
            self.parts.push(bytes);
            whole.workers.extend(part.workers);
            whole.loads.extend(part.loads);
            if part.last {
                return Ok(whole);
            }
        }
    }
}

/// These workers don't answer probes. Disable automatic checks so their results can't
/// add writes to a counted sequence. Thresholds of one let `probed` flip status in one step.
fn facts(key: &str, incarnation: u64, max_running: u32) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        max_running: (max_running != 0).then_some(max_running),
        health: HealthPolicy {
            probes: false,
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    }
}

/// Write worker facts through the replica's worker objects so the first copy
/// includes the test's registrations.
trait Hands {
    fn workers(&self) -> &Arc<Objects<Members>>;
    fn store(&self) -> &Arc<MemoryStore>;
}

impl Hands for Leader {
    fn workers(&self) -> &Arc<Objects<Members>> {
        &self.workers
    }

    fn store(&self) -> &Arc<MemoryStore> {
        &self.store
    }
}

impl Hands for (Arc<Objects<Members>>, Arc<MemoryStore>) {
    fn workers(&self) -> &Arc<Objects<Members>> {
        &self.0
    }

    fn store(&self) -> &Arc<MemoryStore> {
        &self.1
    }
}

fn lays(replica: &impl Hands, stated: WorkerFacts) -> WorkerId {
    let workers = replica.workers();
    let laid = workers.upsert(replica.store(), stated, Registrant::Control);
    laid.expect("the store took the registration").id()
}

/// Simulate a leader's probe through the health adapter so the object and store
/// receive the outcome. A probe for a departed worker is stale.
fn probed(replica: &impl Hands, id: WorkerId, passed: bool) -> ProbeAnswer {
    let workers = replica.workers();
    let Some(object) = workers.object(id) else {
        return ProbeAnswer::Stale;
    };
    let Some(stands) = workers.registry().get(&object) else {
        return ProbeAnswer::Stale;
    };
    let (store, lead) = (Arc::clone(replica.store()), Arc::new(SoleLead));
    let health = HealthAdapter::new(Arc::clone(workers), store, lead, SoleLead::TERM);
    health.probe_outcome(&object, passed, stands.revision(), stands.status())
}

fn writes(leader: &impl Hands, more: u32) -> WorkerId {
    let id = lays(leader, facts("http://a:8000", 1, 0));
    for count in 0..more {
        turn(leader, id, count);
    }
    id
}

/// Use even counts for ready and odd for unready. Each turn must produce a watched write.
fn turn(leader: &impl Hands, id: WorkerId, count: u32) {
    let moved = probed(leader, id, count.is_multiple_of(2));
    assert!(
        matches!(moved, ProbeAnswer::Moved { .. }),
        "the probe moved the worker: {moved:?}"
    );
}

fn cases(events: &[proto::ReplicationEvent]) -> Vec<&'static str> {
    events
        .iter()
        .map(|event| match &event.event {
            Some(Sent::Membership(_)) => "membership",
            Some(Sent::Load(_)) => "load",
            Some(Sent::TermStart(_)) => "term",
            Some(_) => "another",
            None => "unset",
        })
        .collect()
}

/// No log holds sequence 1 under term zero, so this requests restoration.
async fn snapshot(addr: SocketAddr) -> Result<proto::Snapshot, Status> {
    replicate(addr, place(1, 0)).await?.restored().await
}

/// Replay follows store rules. Status changes leave the revision intact.
/// This build's leader sends no load rows in snapshots or log events.
#[derive(Debug, Default, PartialEq)]
struct Twin {
    rows: BTreeMap<u64, proto::WorkerRow>,
    epoch: u64,
}

fn brief(row: &proto::WorkerRow) -> String {
    format!(
        "incarnation {} status {} health {} revision {} max_running {}",
        row.incarnation, row.status, row.health, row.revision, row.max_running
    )
}

impl Twin {
    fn of(snapshot: &proto::Snapshot) -> Self {
        assert!(snapshot.loads.is_empty(), "a snapshot with a load row");
        Self {
            // A row's admission age is each send's own.
            rows: snapshot
                .workers
                .iter()
                .map(|row| {
                    let row = {
                        let mut worker_row = row.clone();
                        worker_row.admitted_age_ms = 0;
                        worker_row
                    };
                    (row.id, row)
                })
                .collect(),
            epoch: snapshot.membership_epoch,
        }
    }

    fn apart(&self, other: &Self) -> Vec<String> {
        let mut apart = Vec::new();
        if self.epoch != other.epoch {
            apart.push(format!("epoch {} here, {} there", self.epoch, other.epoch));
        }
        for (id, row) in &self.rows {
            match other.rows.get(id) {
                None => apart.push(format!("row {id} only here")),
                Some(theirs) if theirs != row => apart.push(format!(
                    "row {id}: here {}, there {}",
                    brief(row),
                    brief(theirs)
                )),
                Some(_) => {}
            }
        }
        for id in other.rows.keys() {
            if !self.rows.contains_key(id) {
                apart.push(format!("row {id} only there"));
            }
        }
        apart
    }

    fn apply(&mut self, event: &proto::ReplicationEvent) -> Result<(), String> {
        if let Some(Sent::Membership(told)) = &event.event {
            if told.membership_epoch != self.epoch + 1 {
                return Err(format!(
                    "epoch {} after {}",
                    told.membership_epoch, self.epoch
                ));
            }
            self.epoch = told.membership_epoch;
        }
        match event.event.as_ref().expect("an event this build knows") {
            Sent::Membership(told) => match told.event.as_ref().expect("a case") {
                Event::Registered(row) | Event::Relabelled(row) => {
                    self.rows.insert(row.id, row.clone());
                }
                Event::Replaced(replaced) => {
                    let old = replaced.old.as_ref().expect("the old row");
                    self.rows.remove(&old.id);
                    let new = replaced.new.clone().expect("the new row");
                    self.rows.insert(new.id, new);
                }
                Event::Removed(removed) => {
                    self.rows.remove(&removed.worker_id);
                }
                Event::Status(status) => {
                    let row = self
                        .rows
                        .get_mut(&status.worker_id)
                        .expect("a status of a row the standby holds");
                    row.status = status.new;
                    row.health = status.health;
                }
                other => return Err(format!("no membership event: {other:?}")),
            },
            Sent::TermStart(_) => {}
            other => return Err(format!("a kind the leader does not journal: {other:?}")),
        }
        Ok(())
    }
}

fn churn(leader: &impl Hands, stop: &AtomicBool) -> u32 {
    let (workers, store) = (leader.workers(), leader.store());
    let mut state = 7u64;
    let mut draw = |below: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % below
    };
    let mut lives = [0u64; 4];
    let mut rounds = 0;
    while !stop.load(Ordering::Relaxed) {
        rounds += 1;
        let index = draw(4) as usize;
        let name = format!("http://w{index}:8000");
        match (workers.read_row_under(&name), draw(8)) {
            (None, _) | (Some(_), 0) => {
                lives[index] += 1;
                lays(leader, facts(&name, lives[index], 0));
            }
            (Some(row), 1) => {
                workers.remove(store, row.id, row.revision);
            }
            (Some(row), 2) => {
                let more = row.facts.max_running.unwrap_or(0) + 1;
                lays(leader, facts(&name, lives[index], more));
            }
            (Some(row), 3) => {
                // The object's status can lead the store's. Flip the stored status
                // from the checkpoint, which excludes rows absent from the store.
                let cut = workers.checkpoint(store).rows;
                let told = cut.iter().find(|told| told.id == row.id);
                let told = told.expect("the store holds the row").status;
                probed(leader, row.id, told != WorkerStatus::Ready);
            }
            (Some(_), _) => {}
        }
        thread::sleep(Duration::from_micros(100));
    }
    rounds
}

/// Wait for writes by sequence. Elapsed time cannot establish writer progress.
async fn written_past(replica: &impl Hands, seq: u64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while replica.workers().checkpoint(replica.store()).at.seq <= seq {
        assert!(Instant::now() < deadline, "no write past {seq} in 20 s");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

fn count(n: usize) -> u64 {
    u64::try_from(n).expect("a count")
}

/// The pair shares a port across two loopback addresses. Linux routes both without
/// an alias. Elsewhere, a missing second address skips the pair tests.
const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1));
const FOLLOWER: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
